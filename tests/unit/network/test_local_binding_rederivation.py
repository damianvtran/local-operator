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


def _notices(directory: Path) -> list[str]:
    """The re-derivation notices as a COLD reader (viewer, desktop) replays them."""
    from local_operator.harness.message_types import (
        TEAM_REDERIVATION_NOTICE_MESSAGE_TYPE,
    )
    from local_operator.session.replay_cache import build_cold_replay

    replay = build_cold_replay(
        directory, key=None, want_checkpoint=False, through_id=None, strict_cut=False
    )
    return [
        str(message.details["text"])
        for message in replay.messages
        if getattr(message, "custom_type", None) == TEAM_REDERIVATION_NOTICE_MESSAGE_TYPE
    ]


def _edit_binding(directory: Path, **changes: Any) -> None:
    path = directory / LOCAL_BINDING_NAME
    raw = json.loads(path.read_text())
    for key, value in changes.items():
        if value is None:
            raw[KEY].pop(key, None)
        else:
            raw[KEY][key] = value
    path.write_text(json.dumps(raw))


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
        await reopened.async_init()  # the boot step that journals the notice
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
    assert row["team"] == TEAM
    assert row["reason"] == "local definition changed (role definitions, same permissions)"
    # R4: the team-level digests are named as such, and every change carries
    # its own old/new digest, so "old == new" at team level is not ambiguous.
    assert (row["team_old_digest"], row["team_new_digest"]) == (before["digest"], after["digest"])
    assert row["changes"] == [
        {
            "what": "role",
            "name": "lead",
            "id": before["manager"]["id"],
            "old_digest": before["manager"]["digest"],
            "new_digest": after["manager"]["digest"],
            "ceiling": "same",
        }
    ]
    assert row["verified"] and all(isinstance(check, str) for check in row["verified"])
    (notice,) = _notices(directory)
    assert notice.startswith(f"Team '{TEAM}' now uses its current local definition"), notice
    assert "definition changed for lead (same permissions)" in notice
    # S3: the "not widened" clause lists exactly the checks the journal says ran.
    assert "Checked and not widened: " + "; ".join(row["verified"]) in notice
    assert REDERIVATION_JOURNAL_NAME in notice

    # Second open: the binding now matches, so no notice and no second row.
    again = await _reopen(tmp_path)
    try:
        assert again.active_team_name == TEAM and not again.attachment_restore_notice
        await again.async_init()
    finally:
        await again.dispose()
    assert len(_journal(directory)) == 1
    assert len(_notices(directory)) == 1


def test_mixed_member_and_manager_prose_drift_restores(tmp_path: Path) -> None:
    """The pergamondev shape: manager plus member prose drift together."""
    _, directory = _bound(tmp_path, extra=("qa-tester", "iac-engineer"))
    agents = AgentRegistry(tmp_path)
    for name in ("lead", "designer", "iac-engineer"):
        _prose(agents, name, f"Rewritten {name} brief.")
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    changed = {row["name"] for row in authority.rederived["changes"] if row["what"] == "role"}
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
    changes = authority.rederived["changes"]
    assert [row["name"] for row in changes if row["what"] == "role"] == ["lead"]
    (roster,) = [row for row in changes if row["what"] == "roster"]
    assert roster["removed_roles"] == ["qa-tester"]
    assert roster["old_structure"] != roster["new_structure"]
    assert authority.rederived["reason"] == (
        "local definition changed (role definitions, same permissions; roster contracted)"
    )
    assert "qa-tester" not in _binding(directory)["delegation"]["roles"]
    notice = move_team.rederivation_notice(authority.rederived)
    assert "definition changed for lead" in notice and "removed qa-tester" in notice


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
        "delegation": {
            "teams": {"t": {"id": "i", "structure": "s"}},
            "roles": {},
            "max_depth": 2,
        },
    }
    actual = {
        **expected,
        "delegation": {
            "teams": {"t": {"id": "i", "structure": "s"}},
            "roles": {},
            "max_depth": 3,
        },
    }
    snapshot = cast(
        Any, SimpleNamespace(teams={}, roles={}, manager=(expected["manager"], None, ""))
    )
    assert move_team._rederivation_widening(expected, snapshot, actual) == (
        "delegation depth rose to 3",
        [],
    )
    assert move_team._rederivation_widening(expected, snapshot, expected)[0] is None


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
        # R1: the same reason rides the owner's admission refusal (exec,
        # desktop and attached viewers decode it from ``error_detail``). The
        # owner's notice leads with the typed cause sentence (PR #5032), then
        # carries that exact, undated detail as its last line.
        cause, _, detail = notice.partition("\n")
        assert cause.startswith(f"Team {TEAM} changed") and "gained tool pins" not in cause
        assert refused.attachment_refusal_detail == detail
        team = refused.team_registry.get_team_by_name(TEAM)
        refused.attach_team(team)  # what /team <name> calls
        assert refused.active_team_name == TEAM
    finally:
        await refused.dispose()
    assert "web_fetch" in _binding(directory)["delegation"]["roles"]["reviewer"]["pins"]
    repaired = await _reopen(tmp_path)
    try:
        assert repaired.active_team_name == TEAM and not repaired.attachment_restore_notice
        assert not repaired.attachment_refusal_detail
    finally:
        await repaired.dispose()


# ---------------------------------------------------------------------------
# Round 1 remediation: team-row authority (S1/R2/R3), older efforts (S2), and
# cross-process visibility (R1/S4).
# ---------------------------------------------------------------------------


def _slots(root: Path, team: Any, **per_role: dict[str, Any] | None) -> None:
    """Rewrite the roster with per-role slot overrides (``None`` drops a slot)."""
    members = []
    for slot in team.members:
        update = per_role.get(slot.role, {})
        if update is None:
            continue
        members.append(slot.model_copy(update=update))
    TeamRegistry(root).update_team(team.id, TeamEditFields(members=members))


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda root, team: _slots(root, team, designer={"saver": True}), id="saver"),
        pytest.param(lambda root, team: _slots(root, team, reviewer={"count": 8}), id="count"),
        pytest.param(
            lambda root, team: _slots(root, team, designer={"saver": True}, **{"qa-tester": None}),
            id="saver-with-contraction",
        ),
        pytest.param(
            lambda root, team: _slots(root, team, reviewer={"count": 8}, **{"qa-tester": None}),
            id="count-with-contraction",
        ),
    ],
)
def test_team_slot_settings_never_widen_through_rederivation(tmp_path: Path, edit: Any) -> None:
    """S1/R2/R3: slot saver and count are attested only by the team structure
    digest. With prose drift alongside (so the exact path refuses and the
    re-derivation runs), each still refuses -- with or without a contraction."""
    team, directory = _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    edit(tmp_path, team)
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    text = str(refused.value)
    assert f"team '{TEAM.casefold()}' changed its roster or slot settings" in text, text
    assert text.endswith(f"run /team {TEAM} in this session to accept the current definition")
    assert refused.value.widening is True
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


def test_slot_tier_with_no_tier_journal_refuses(tmp_path: Path) -> None:
    """S1: a binding without ``member_tiers`` cannot re-substitute the attested
    tier, so a live tier edit stays in the structure digest and refuses."""
    team, directory = _bound(tmp_path)
    _edit_binding(directory, member_tiers=None)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    _slots(tmp_path, team, reviewer={"tier": "hi"})
    with pytest.raises(TeamIdentityRefused, match="changed its roster or slot settings"):
        _restore(tmp_path, directory)
    assert _journal(directory) == []


def test_slot_tier_under_contraction_keeps_the_recorded_tier(tmp_path: Path) -> None:
    """S1/R2 (the F1 repro): a contraction plus a live slot tier edit. The
    contraction is authenticated with the RECORDED pairs, and the adopted
    snapshot carries those -- the live ``hi`` is never journaled as attested;
    it can only reach a launch through ``live_member_roster``'s provider gate."""
    team, directory = _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    _slots(tmp_path, team, reviewer={"tier": "hi"}, **{"qa-tester": None})
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    assert [(m.role, m.tier) for m in authority.team.members] == [
        ("reviewer", None),
        ("designer", None),
    ]
    assert _binding(directory)["member_tiers"] == {TEAM.casefold(): [[None, None], [None, None]]}
    # The live ``hi`` reaches a launch only through the provider gate, which
    # (no configured tier to compare: fail closed) keeps the attested tier.
    live = TeamRegistry(tmp_path).get_team_by_name(TEAM)
    assert live is not None and live.members[0].tier == "hi"
    launch, held = move_team.live_member_roster(authority, authority.team, live)
    assert launch is not None and launch.members[0].tier is None
    assert held, "a provider-crossing tier must be held back with a reason"


def _bound_nested(root: Path) -> tuple[Any, Any, Path]:
    """``TEAM`` = lead over [reviewer, team:sub]; ``sub`` = sub-lead over [designer]."""
    agents = AgentRegistry(root)
    for name in ("lead", "reviewer", "designer", "sub-lead"):
        _role(agents, name, f"Original {name} brief.")
    _tags(agents, "lead", ["role", "tools:read,bash,todo", "delegate:yes"])
    _tags(agents, "reviewer", ["role", "tools:read,grep"])
    registry = TeamRegistry(root)
    sub = registry.create_team(
        TeamEditFields(name="sub", manager="sub-lead", members=[TeamMember(role="designer")])
    )
    team = registry.create_team(
        TeamEditFields(
            name=TEAM,
            manager="lead",
            members=[TeamMember(role="reviewer"), TeamMember(role="sub", kind="team")],
        )
    )
    session, _ = _session_with_stored_attachment(root, scoped_profiles=True)
    session.attach_team(team)
    return team, sub, root / "sessions" / SID


@pytest.mark.parametrize(
    ("edit", "named"),
    [
        pytest.param(
            # The nested manager moves to a role already in the recorded key
            # set; the role keys only CONTRACT (sub-lead drops out).
            lambda registry, sub: registry.update_team(sub.id, TeamEditFields(manager="designer")),
            "team 'sub' changed its roster or slot settings",
            id="nested-manager",
        ),
        pytest.param(
            # A nested member re-wired to another recorded role.
            lambda registry, sub: registry.update_team(
                sub.id, TeamEditFields(members=[TeamMember(role="reviewer")])
            ),
            "team 'sub' changed its roster or slot settings",
            id="member-moved-role",
        ),
    ],
)
def test_nested_team_structure_changes_refuse(tmp_path: Path, edit: Any, named: str) -> None:
    _, sub, directory = _bound_nested(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    edit(TeamRegistry(tmp_path), sub)
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    assert named in str(refused.value), refused.value
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


@pytest.mark.asyncio
async def test_nested_team_refusal_notice_names_the_cause_and_what_widened(
    tmp_path: Path,
) -> None:
    """PR #5032 M1: the typed cause sentence must not replace the widening detail.

    The owner is told to review the definition before re-accepting it, so the
    notice keeps naming WHICH nested team changed, after the cause, and agrees
    with the admission detail every other surface decodes.
    """
    from local_operator.i18n.keys import session_attachment as copy
    from local_operator.i18n.messages import render_resolved

    _, sub, _ = _bound_nested(tmp_path)
    TeamRegistry(tmp_path).update_team(sub.id, TeamEditFields(manager="designer"))
    refused = await _reopen(tmp_path)
    try:
        assert refused.active_team is None and refused._unresolved_team == TEAM
        notice = refused.attachment_restore_notice
        cause, newline, detail = notice.partition("\n")
        assert newline, notice
        assert cause == render_resolved(copy.team_definition_changed(team=TEAM))
        assert "team 'sub' changed its roster or slot settings" in detail, notice
        assert detail.endswith(f"run /team {TEAM} in this session to accept the current definition")
        assert refused.attachment_refusal_detail == detail
    finally:
        await refused.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("structure", [None, "not-a-digest"])
async def test_an_unverifiable_binding_says_authority_only_not_that_the_team_changed(
    tmp_path: Path, structure: str | None
) -> None:
    """PR #5032 M2: a real authority fault must not also claim a roster edit.

    A binding whose root team row lacks a valid ``structure`` (the shape before
    the structure digest existed, or a damaged one) fails the restore record
    shape, so the cause is ``team_authority_missing``; the re-derivation still
    compares against that record and reports a roster change although NOTHING
    was edited. The owner notice is the authority sentence alone.
    """
    from local_operator.i18n.keys import session_attachment as copy
    from local_operator.i18n.messages import render_resolved

    _, directory = _bound(tmp_path)
    raw = json.loads((directory / LOCAL_BINDING_NAME).read_text())
    rows = raw[KEY]["delegation"]["teams"]
    [root_key] = [key for key, row in rows.items() if row.get("structure")]
    if structure is None:
        rows[root_key].pop("structure")
    else:
        rows[root_key]["structure"] = structure
    (directory / LOCAL_BINDING_NAME).write_text(json.dumps(raw))
    refused = await _reopen(tmp_path)
    try:
        assert refused.active_team is None and refused._unresolved_team == TEAM
        # The refusal itself still widens (the admission detail is unchanged
        # and pre-existing); only the owner's notice drops the false claim.
        assert "changed its roster" in refused.attachment_refusal_detail
        notice = refused.attachment_restore_notice
        assert notice == render_resolved(copy.team_authority_missing(team=TEAM)), notice
        assert "changed its roster" not in notice and "\n" not in notice
    finally:
        await refused.dispose()


def test_prose_only_drift_in_a_nested_team_still_restores(tmp_path: Path) -> None:
    """Prose never moves a team's structure digest (it excludes briefs), so a
    rewritten nested lead plus rewritten team instructions still re-derive."""
    team, sub, directory = _bound_nested(tmp_path)
    before = _binding(directory)
    _prose(AgentRegistry(tmp_path), "sub-lead", "Rewritten sub-lead brief.")
    registry = TeamRegistry(tmp_path)
    registry.update_team(sub.id, TeamEditFields(instructions="New sub instructions."))
    registry.update_team(team.id, TeamEditFields(instructions="New root instructions."))
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    after = _binding(directory)
    for key in (TEAM.casefold(), "sub"):
        assert (
            after["delegation"]["teams"][key]["structure"]
            == before["delegation"]["teams"][key]["structure"]
        )
    assert [c["name"] for c in authority.rederived["changes"]] == ["sub-lead"]


def test_contraction_with_unchanged_surviving_slots_restores(tmp_path: Path) -> None:
    team, directory = _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    _slots(tmp_path, team, **{"qa-tester": None})
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    assert [m.role for m in authority.team.members] == ["reviewer", "designer"]


def test_an_older_binding_without_role_efforts_refuses_an_effort_tag(tmp_path: Path) -> None:
    """S2: without ``role_efforts`` nothing restores the attested tag, so a
    changed role must hold ``effort`` at its floor."""
    _, directory = _bound(tmp_path)
    _edit_binding(directory, role_efforts=None)
    _tags(AgentRegistry(tmp_path), "designer", ["role", "effort:hi"])
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    assert "role 'designer' changed and it sets effort hi" in str(refused.value), refused.value
    assert _journal(directory) == []


def test_an_older_binding_without_role_efforts_still_follows_prose(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    _edit_binding(directory, role_efforts=None)
    _prose(AgentRegistry(tmp_path), "designer", "Rewritten designer brief.")
    assert _restore(tmp_path, directory).rederived is not None


def test_the_widening_reason_rides_the_admission_refusal_across_the_wire() -> None:
    """R1: the owner frame carries ``error_detail``; the decoder every surface
    uses (attach client: exec, TUI viewer, desktop) rebuilds the sentence with
    it, sanitised and capped; an older frame without it stays bare."""
    from local_operator.session.errors import (
        ATTACHMENT_DETAIL_LIMIT,
        AttachmentUnavailable,
        admission_error,
    )

    reason = (
        "drift-team: role 'reviewer' gained tool pins: browser; "
        "run /team drift-team in this session to accept the current definition"
    )
    bare = str(AttachmentUnavailable())
    decoded = admission_error(AttachmentUnavailable.code, detail=reason + "\x1b[31m")
    assert isinstance(decoded, AttachmentUnavailable)
    assert str(decoded) == f"{bare} ({reason}[31m)"
    assert str(admission_error(AttachmentUnavailable.code)) == bare
    long = admission_error(AttachmentUnavailable.code, detail="x" * 5000)
    assert isinstance(long, AttachmentUnavailable)
    assert len(long.detail) == ATTACHMENT_DETAIL_LIMIT


@pytest.mark.asyncio
async def test_the_serving_refusal_names_the_widening(tmp_path: Path) -> None:
    """R1: the owner's admission path (``serving.check_attachment``) raises the
    refusal WITH the widening reason, which exec and the desktop print."""
    from local_operator.session.errors import AttachmentUnavailable
    from local_operator.session.runtime.serving import ServingSessionHandle

    _bound(tmp_path)
    _tags(AgentRegistry(tmp_path), "reviewer", ["role", "tools:read,grep,browser"])
    refused = await _reopen(tmp_path)
    try:
        serving = ServingSessionHandle.__new__(ServingSessionHandle)
        serving._session = refused
        error = serving._unresolved_attachment_error()
        assert isinstance(error, AttachmentUnavailable)
        text = str(error)
        assert "role 'reviewer' gained tool pins: browser" in text, text
        assert f"run /team {TEAM} in this session to accept the current definition" in text
    finally:
        await refused.dispose()


@pytest.mark.asyncio
async def test_a_viewer_keeps_rederivation_in_the_journal_but_does_not_paint_it(
    tmp_path: Path,
) -> None:
    """A cold terminal viewer never paints a routine re-derivation record."""
    from local_operator.harness.types import CustomMessage, Message
    from local_operator.session.replay_cache import build_cold_replay
    from local_operator.tui.app import OperatorApp
    from tests.unit.tui.conftest import await_session_boot
    from tests.unit.tui.test_app_pilot import FakeSession, _factory, _transcript_text

    _, directory = _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    owner = await _reopen(tmp_path)
    try:
        await owner.async_init()
    finally:
        await owner.dispose()
    (expected,) = _notices(directory)

    replay = build_cold_replay(
        directory, key=None, want_checkpoint=False, through_id=None, strict_cut=False
    )
    viewer = FakeSession()
    assert any(
        isinstance(row, CustomMessage)
        and row.custom_type == "team_rederivation_notice"
        and row.details["text"] == expected
        for row in replay.messages
    )
    quote = f"I saw Team '{TEAM}' now uses its current local definition in the log."
    viewer._history = [*replay.messages, Message.user(quote)]  # type: ignore[attr-defined]
    app = OperatorApp(lambda: _factory(viewer))
    async with app.run_test(size=(200, 40)) as pilot:
        await await_session_boot(app)
        await pilot.pause()
        app._project_settled_rows(list(viewer._history))  # type: ignore[attr-defined]
        await pilot.pause()
        shown = " ".join(_transcript_text(app).split())
    assert quote in shown
    assert " ".join(expected.split())[:80] not in shown


# ---------------------------------------------------------------------------
# X1: operator-approved roster changes (accepted team proposals) are adopted.
# ---------------------------------------------------------------------------


def _propose_members(root: Path, members: list[TeamMember], *, actor: str) -> str:
    """File and APPLY a team proposal changing the roster, decided by ``actor``."""
    from local_operator import profile_approval, profile_proposals

    team = TeamRegistry(root).get_team_by_name(TEAM)
    assert team is not None
    before = profile_approval.snapshot(root, "team", team.id)
    assert before is not None
    after = {**before, "members": [m.model_dump(mode="json") for m in members]}
    proposal = profile_proposals.file(
        root,
        profile_kind="team",
        operation="update",
        target_id=team.id,
        name=team.name,
        before=before,
        after=after,
        session_id=SID,
    )
    profile_proposals.apply(root, proposal["id"], actor=actor)
    return str(proposal["id"])


def _with_added(root: Path, *names: str) -> list[TeamMember]:
    team = TeamRegistry(root).get_team_by_name(TEAM)
    assert team is not None
    return [*team.members, *(TeamMember(role=name) for name in names)]


def test_an_operator_approved_roster_addition_restores(tmp_path: Path) -> None:
    """X1 (the lopdev shape): the operator accepted a team proposal in the
    desktop app that ADDED a role. The chain from the recorded structure to the
    live one is approved, so the session restores, adopts the added role, and
    the journal names the proposal."""
    _, directory = _bound(tmp_path)
    _role(AgentRegistry(tmp_path), "translator", "Translate.")
    pid = _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    assert authority.rederived["reason"] == (
        f"local definition changed (operator-approved roster change {pid})"
    )
    added = [c for c in authority.rederived["changes"] if c.get("ceiling") == "added"]
    assert [c["name"] for c in added] == ["translator"] and added[0]["approved_by"] == [pid]
    assert "translator" in _binding(directory)["delegation"]["roles"]
    assert [m.role for m in authority.team.members][-1] == "translator"
    notice = move_team.rederivation_notice(authority.rederived)
    assert f"Roster widened with operator approval ({pid})." in notice
    assert "added translator" in notice
    checked = notice.split("Checked and not widened: ", 1)[1]
    assert "approved by the operator" not in checked, notice
    # Re-journaled: the next open matches exactly.
    assert _restore(tmp_path, directory).rederived is None


@pytest.mark.parametrize("actor", [f"agent:{SID}", f"conversation:{SID}"])
def test_an_agent_or_conversation_decided_addition_refuses(tmp_path: Path, actor: str) -> None:
    _, directory = _bound(tmp_path)
    _role(AgentRegistry(tmp_path), "translator", "Translate.")
    _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor=actor)
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    with pytest.raises(TeamIdentityRefused, match="roles added to the roster: translator"):
        _restore(tmp_path, directory)
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


def test_an_unapproved_edit_before_the_approved_one_refuses(tmp_path: Path) -> None:
    """A gap: the roster changed directly (no proposal) and only the LATER
    change was approved, so no approved chain starts at the recorded structure."""
    team, directory = _bound(tmp_path)
    _role(AgentRegistry(tmp_path), "translator", "Translate.")
    _slots(tmp_path, team, designer={"saver": True})  # unapproved, direct
    _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    with pytest.raises(TeamIdentityRefused, match="changed its roster or slot settings"):
        _restore(tmp_path, directory)
    assert _journal(directory) == []


def test_an_approved_chain_of_two_proposals_restores(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    agents = AgentRegistry(tmp_path)
    _role(agents, "translator", "Translate.")
    _role(agents, "auditor", "Audit.")
    first = _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    second = _propose_members(tmp_path, _with_added(tmp_path, "auditor"), actor="desktop")
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    assert f"{first}, {second}" in authority.rederived["reason"]


@pytest.mark.parametrize(
    ("tags", "named"),
    [
        (["role", "class:proactive"], "its class is proactive"),
        (["role", "effort:hi"], "it sets effort hi"),
    ],
)
def test_an_approved_added_role_above_the_floors_refuses(
    tmp_path: Path, tags: list[str], named: str
) -> None:
    _, directory = _bound(tmp_path)
    agents = AgentRegistry(tmp_path)
    _role(agents, "translator", "Translate.")
    _tags(agents, "translator", tags)
    _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    assert f"role 'translator' changed and {named}" in str(refused.value), refused.value
    assert _journal(directory) == []


def test_an_approved_added_role_with_a_hosting_pin_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    _role(AgentRegistry(tmp_path), "translator", "Translate.")
    _hosting(tmp_path, "translator", "openai")
    _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    with pytest.raises(TeamIdentityRefused, match="'translator' changed and it pins hosting"):
        _restore(tmp_path, directory)


# ---------------------------------------------------------------------------
# Round 2 (#4983): an approved ADDED role is pinned to its approved definition
# and to the recorded ceiling; an added nested team refuses.
# ---------------------------------------------------------------------------


def _agent_proposes_tags(root: Path, name: str, tags: list[str]) -> str:
    """An AGENT's own autonomous agent-profile proposal, applied (S2-1's path)."""
    from local_operator import profile_approval, profile_proposals

    row = AgentRegistry(root).get_agent_by_name(name)
    assert row is not None
    before = profile_approval.snapshot(root, "agent", row.id)
    assert before is not None
    proposal = profile_proposals.file(
        root,
        profile_kind="agent",
        operation="update",
        target_id=row.id,
        name=name,
        before=before,
        after={**before, "tags": tags},
        session_id=SID,
    )
    profile_proposals.apply(root, proposal["id"], actor=f"agent:{SID}")
    return str(proposal["id"])


def test_an_approved_added_role_widened_by_a_later_agent_proposal_refuses(
    tmp_path: Path,
) -> None:
    """S2-1 repro: the operator approved a READ-ONLY translator; an agent's own
    proposal later flipped it to unrestricted + delegating. Without the pin the
    widened role was adopted and journaled as operator-approved."""
    _, directory = _bound(tmp_path)
    agents = AgentRegistry(tmp_path)
    _role(agents, "translator", "Translate.")
    _tags(agents, "translator", ["role", "tools:read"])
    pid = _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    later = _agent_proposes_tags(tmp_path, "translator", ["role", "delegate:yes"])
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    text = str(refused.value)
    assert f"added role 'translator' changed after the operator approved it ({pid})" in text, text
    assert later in text, text
    # S3-3: the proposal is cited once, never next to its own transaction stem.
    assert f"{later}-" not in text, text
    assert f"run /team {TEAM} in this session" in text
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


def test_an_approved_added_role_edited_directly_afterwards_refuses(tmp_path: Path) -> None:
    """No proposal at all: a direct registry write after the approval moves the
    definition file's times past ``decided_at``."""
    import time

    _, directory = _bound(tmp_path)
    agents = AgentRegistry(tmp_path)
    _role(agents, "translator", "Translate.")
    _tags(agents, "translator", ["role", "tools:read"])
    pid = _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    time.sleep(0.05)  # Past any coarse filesystem clock tick (Linux CI).
    _tags(agents, "translator", ["role"])  # unrestricted now
    with pytest.raises(
        TeamIdentityRefused, match=rf"changed after the operator approved it \({pid}\)"
    ):
        _restore(tmp_path, directory)
    assert _journal(directory) == []


def test_an_untouched_pinned_added_role_restores(tmp_path: Path) -> None:
    """Control for the two above: the same read-only translator, untouched."""
    _, directory = _bound(tmp_path)
    agents = AgentRegistry(tmp_path)
    _role(agents, "translator", "Translate.")
    _tags(agents, "translator", ["role", "tools:read"])
    _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    assert _binding(directory)["delegation"]["roles"]["translator"]["pins"] == ["read"]
    assert move_team._CHECK_ADDED in authority.rederived["verified"]


def _read_only_translator(root: Path) -> tuple[Path, Path]:
    """The S3-1 setup: a bound session and a READ-ONLY translator, not yet
    approved. Returns (session dir, its ``agents/<id>``)."""
    _, directory = _bound(root)
    agents = AgentRegistry(root)
    _role(agents, "translator", "Translate.")
    _tags(agents, "translator", ["role", "tools:read"])
    row = agents.get_agent_by_name("translator")
    assert row is not None
    return directory, root / "agents" / row.id


def _widened_manifest(agent_dir: Path) -> str:
    import yaml

    data = yaml.safe_load((agent_dir / "agent.yml").read_text())
    data["tags"] = ["role", "delegate:yes"]  # unrestricted + delegating
    return yaml.safe_dump(data)


@pytest.mark.parametrize("shadow", ["aaa-shadow", "m-shadow", "zzz-shadow"])
def test_an_approved_added_role_shadowed_by_another_directory_refuses(
    tmp_path: Path, shadow: str
) -> None:
    """S3-1 (b2): after the approval, a NEW directory whose ``agent.yml`` claims
    the translator's id with wider tags. The original files keep their times;
    the registry keys rows by the id inside each file (last read wins), so the
    time check alone adopted the shadow whenever it iterated later. Several
    names cover both iteration orders: the refusal must not depend on which
    one the registry happens to load."""
    import time

    directory, agent_dir = _read_only_translator(tmp_path)
    pid = _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    time.sleep(0.05)
    widened = _widened_manifest(agent_dir)
    (tmp_path / "agents" / shadow).mkdir()
    (tmp_path / "agents" / shadow / "agent.yml").write_text(widened)
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    text = str(refused.value)
    assert f"added role 'translator' changed after the operator approved it ({pid})" in text, text
    assert f"another definition claims its id (agents/{shadow})" in text, text
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


def test_an_approved_added_role_swapped_in_by_rename_refuses(tmp_path: Path) -> None:
    """S3-1 (a2): a widened copy staged BEFORE the approval, renamed into
    ``agents/<id>`` after it. The inner files keep their pre-approval times; the
    directory's own ctime moves with the rename."""
    import time

    directory, agent_dir = _read_only_translator(tmp_path)
    staged = tmp_path / "staged" / agent_dir.name
    staged.mkdir(parents=True)
    (staged / "agent.yml").write_text(_widened_manifest(agent_dir))
    (staged / "system_prompt.md").write_text("Translate.")
    time.sleep(0.05)
    pid = _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    time.sleep(0.05)
    files = {name: (staged / name).stat().st_ctime for name in ("agent.yml", "system_prompt.md")}
    agent_dir.rename(tmp_path / "staged" / "original")
    staged.rename(agent_dir)
    # The premise of the bypass: the swapped-in files did NOT move.
    assert {name: (agent_dir / name).stat().st_ctime for name in files} == files
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    with pytest.raises(
        TeamIdentityRefused, match=rf"changed after the operator approved it \({pid}\)"
    ):
        _restore(tmp_path, directory)
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


def test_an_added_role_loaded_from_another_row_than_its_directory_refuses(
    tmp_path: Path,
) -> None:
    """S3-1, the comparison behind the directory scan: whatever row the registry
    LOADED must equal ``agents/<id>/agent.yml`` field for field (here a stub
    registry hands back a widened row with no shadow directory on disk), and an
    unreadable loaded row refuses too."""
    _, agent_dir = _read_only_translator(tmp_path)
    real = AgentRegistry(tmp_path)
    role_id = agent_dir.name
    assert move_team._loaded_elsewhere(tmp_path, real, role_id, agent_dir) is None
    widened = real.get_agent(role_id).model_copy(update={"tags": ["role", "delegate:yes"]})
    stub = SimpleNamespace(get_agent=lambda _id: widened)
    assert move_team._loaded_elsewhere(tmp_path, stub, role_id, agent_dir) == (
        f"the loaded definition is not agents/{role_id}/agent.yml"
    )

    def missing(_id: str) -> Any:
        raise KeyError(_id)

    for registry in (None, SimpleNamespace(get_agent=missing)):
        assert move_team._loaded_elsewhere(tmp_path, registry, role_id, agent_dir) == (
            "its loaded definition cannot be read"
        )


@pytest.mark.parametrize(
    ("tags", "named"),
    [
        (
            ["role"],
            "added role 'translator' has unrestricted tools, wider than every recorded role",
        ),
        (
            ["role", "tools:read,browser"],
            "added role 'translator' pins tools no recorded role has: browser",
        ),
    ],
)
def test_an_approved_added_role_wider_than_every_recorded_role_refuses(
    tmp_path: Path, tags: list[str], named: str
) -> None:
    """The added role's ceiling stays within the union of the recorded roles:
    here every recorded role is pinned, so unrestricted tools or a new pin is
    a widening even though the operator approved the slot."""
    _, directory = _bound(tmp_path)
    agents = AgentRegistry(tmp_path)
    for member in ("designer", "qa-tester"):
        _tags(agents, member, ["role", "tools:read"])
    _restore(tmp_path, directory)  # narrowing re-derivation: now nothing is unrestricted
    assert not any(
        role["unrestricted_tools"] for role in _binding(directory)["delegation"]["roles"].values()
    )
    _role(agents, "translator", "Translate.")
    _tags(agents, "translator", tags)
    _propose_members(tmp_path, _with_added(tmp_path, "translator"), actor="desktop")
    rows = len(_journal(directory))
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    assert named in str(refused.value), refused.value
    assert len(_journal(directory)) == rows


def test_an_approved_added_nested_team_refuses(tmp_path: Path) -> None:
    """R2-1: a nested team's own slot settings are not in the parent's proposal
    image, so an approved addition of one is never adopted (here its slot was
    even edited after the approval); S2-2: the reason names it as a team."""
    _, directory = _bound(tmp_path)
    agents = AgentRegistry(tmp_path)
    for name in ("sub-lead", "sub-worker"):
        _role(agents, name, f"{name} brief.")
    registry = TeamRegistry(tmp_path)
    sub = registry.create_team(
        TeamEditFields(name="sub", manager="sub-lead", members=[TeamMember(role="sub-worker")])
    )
    team = registry.get_team_by_name(TEAM)
    assert team is not None
    _propose_members(
        tmp_path, [*team.members, TeamMember(role="sub", kind="team")], actor="desktop"
    )
    registry.update_team(
        sub.id,
        TeamEditFields(members=[TeamMember(role="sub-worker", tier="hi", saver=True)]),
    )
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    text = str(refused.value)
    assert "added nested team 'sub' needs /team re-attach" in text, text
    assert "has no readable definition" not in text, text
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


def test_a_long_widening_reason_keeps_its_repair_on_the_wire() -> None:
    """R2-3: the cap elides the middle of the reason list, never the repair."""
    from local_operator.session.errors import (
        ATTACHMENT_DETAIL_LIMIT,
        AttachmentUnavailable,
        admission_error,
        cap_attachment_detail,
    )

    repair = f"; run /team {TEAM} in this session to accept the current definition"
    reasons = "; ".join(f"role 'role-{n:02d}' gained tool pins: browser" for n in range(30))
    detail = f"{TEAM}: {reasons}{repair}"
    assert len(detail) > ATTACHMENT_DETAIL_LIMIT
    capped = cap_attachment_detail(detail)
    assert len(capped) <= ATTACHMENT_DETAIL_LIMIT
    assert capped.endswith(repair) and capped.startswith(f"{TEAM}: role 'role-00'")
    assert "…" in capped
    decoded = admission_error(AttachmentUnavailable.code, detail=detail)
    assert isinstance(decoded, AttachmentUnavailable)
    assert decoded.detail.endswith(repair) and len(decoded.detail) <= ATTACHMENT_DETAIL_LIMIT
    assert cap_attachment_detail("short") == "short"


@pytest.mark.asyncio
async def test_a_failed_notice_write_stays_armed_and_lands_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-4: the pending notice is cleared only after its row is written."""
    _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    directory = tmp_path / "sessions" / SID
    reopened = await _reopen(tmp_path)
    try:
        assert reopened._pending_team_rederivation is not None
        real = reopened._transcript.append_message
        calls = {"n": 0}

        async def flaky(message: Any, **kwargs: Any) -> Any:
            if getattr(message, "custom_type", None) == "team_rederivation_notice":
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OSError("disk full")
            return await real(message, **kwargs)

        monkeypatch.setattr(reopened._transcript, "append_message", flaky)
        await reopened._journal_team_rederivation()
        assert reopened._pending_team_rederivation is not None  # still armed
        assert _notices(directory) == []
        await reopened._journal_team_rederivation()
        assert reopened._pending_team_rederivation is None
        await reopened._journal_team_rederivation()  # no-op now
    finally:
        await reopened.dispose()
    assert calls["n"] == 2
    assert len(_notices(directory)) == 1


@pytest.mark.asyncio
async def test_a_notice_lost_before_any_write_is_recovered_from_the_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-4: the host exited after the binding was re-recorded but before any
    caller wrote the notice. The next open matches exactly (nothing re-derives)
    yet re-arms the notice from ``team-rederivations.jsonl``, once."""
    from local_operator.session.session import Session

    _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    directory = tmp_path / "sessions" / SID

    async def lost(self: Any) -> None:
        return None

    with monkeypatch.context() as patch:
        patch.setattr(Session, "_journal_team_rederivation", lost)
        first = await _reopen(tmp_path)
        try:
            await first.async_init()
        finally:
            await first.dispose()
    assert len(_journal(directory)) == 1 and _notices(directory) == []

    for _ in range(2):
        again = await _reopen(tmp_path)
        try:
            assert again.active_team_name == TEAM
            assert again._pending_team_rederivation is None  # exact match: nothing re-derived
            await again.async_init()
        finally:
            await again.dispose()
    assert len(_journal(directory)) == 1
    (notice,) = _notices(directory)
    assert notice.startswith(f"Team '{TEAM}' now uses its current local definition"), notice
