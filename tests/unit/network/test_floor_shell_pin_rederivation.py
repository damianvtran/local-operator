"""A confined role's floor-shell ``bash`` pin is not a widening on local restore.

Regression for 24 local team sessions (one Mac, 2026-12-10) that refused
"role 'scout' gained tool pins: bash; run /team <team> ..." after seed sync
rewrote the installed scout row from seed 1.2.0 (no ``bash`` pin) to 1.3.0
(``bash`` pinned). Since PR #2987 (v0.90.17) the launch floor gives a confined
scout the same kernel-sandboxed, write-confined ``bash`` whether or not its
allowlist names it, so the effective capability did not move: only the pin
list the binding compares did (``move_team._floor_shell_pin_only``).

The bound shape is the real one, built with synthetic ids through the code's
own APIs: an installed ``seed:scout`` row whose ``tools:`` tag is the literal
1.2.0 list, a pinned delegating manager, bound locally; then the row is put
back to the packaged starter (the seed-sync rewrite) and the session restored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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

TEAM = "scout-team"
#: The installed scout's ``tools:`` tag at seed 1.2.0, spelled literally so it
#: cannot track the packaged seed (the 24 refused bindings record exactly it).
PRE_SHELL_SCOUT_TOOLS = "read,glob,grep,list_variables,read_variable,web_search,web_fetch"
RECORDED_PINS = sorted(PRE_SHELL_SCOUT_TOOLS.split(","))


def _row(root: Path, name: str) -> Any:
    row = AgentRegistry(root).get_agent_by_name(name)
    assert row is not None
    return row


def _set_tags(root: Path, name: str, tags: list[str]) -> None:
    AgentRegistry(root).update_agent(
        _row(root, name).id, AgentEditFields.model_validate({"tags": tags})
    )


def _with_tools(tags: list[str], tools: str) -> list[str]:
    return [f"tools:{tools}" if tag.startswith("tools:") else tag for tag in tags]


def _bound_scout(
    root: Path,
    *,
    old_prose: bool = True,
    lead_tools: str = "read,bash,todo",
    reviewer_tools: str | None = "read,grep",
    pre_shell: bool = True,
) -> tuple[Path, list[str], str]:
    """Bind ``TEAM`` (manager ``lead``; members ``reviewer`` and the scout)
    while the scout row is at the 1.2.0 shape (``pre_shell=False``: bound
    fresh at the packaged 1.3.0 shape); return the session directory and the
    PACKAGED tags/prompt the seed-sync rewrite puts back."""
    from local_operator.agent_profiles import install_seed, seed_origin

    agents = AgentRegistry(root)
    assert install_seed("scout", registry=agents, scope="global") is not None
    scout = _row(root, "scout")
    assert seed_origin(scout) == "scout"
    packaged_tags = list(scout.tags)
    packaged_prompt = agents.get_agent_system_prompt(scout.id) or ""
    assert any(tag.startswith("tools:") and "bash" in tag for tag in packaged_tags)
    if pre_shell:
        _set_tags(root, "scout", _with_tools(packaged_tags, PRE_SHELL_SCOUT_TOOLS))
    if old_prose and pre_shell:
        agents.set_agent_system_prompt(scout.id, "Scout 1.2.0 brief (synthetic).")
    for name in ("lead", "reviewer"):
        _role(agents, name, f"Original {name} brief.")
    _set_tags(root, "lead", ["role", f"tools:{lead_tools}", "delegate:yes"])
    reviewer_tags = ["role"] if reviewer_tools is None else ["role", f"tools:{reviewer_tools}"]
    _set_tags(root, "reviewer", reviewer_tags)
    team = TeamRegistry(root).create_team(
        TeamEditFields(
            name=TEAM,
            manager="lead",
            members=[TeamMember(role="reviewer"), TeamMember(role="scout")],
        )
    )
    session, _ = _session_with_stored_attachment(root, scoped_profiles=True)
    session.attach_team(team)
    directory = root / "sessions" / SID
    recorded = _binding(directory)
    assert recorded["explicit_local"]
    assert recorded["delegation"]["roles"]["scout"] == {
        **recorded["delegation"]["roles"]["scout"],
        "pins": RECORDED_PINS if pre_shell else _packaged_pins(packaged_tags),
        "readonly_shell": True,
        "unrestricted_tools": False,
        "may_delegate": False,
    }
    return directory, packaged_tags, packaged_prompt


def _packaged_pins(tags: list[str]) -> list[str]:
    (tools,) = [tag[len("tools:") :] for tag in tags if tag.startswith("tools:")]
    return sorted(tools.split(","))


def _seed_sync(root: Path, tags: list[str], prompt: str) -> None:
    """What the seed auto-update wrote: the packaged 1.3.0 tags and prompt."""
    _set_tags(root, "scout", tags)
    AgentRegistry(root).set_agent_system_prompt(_row(root, "scout").id, prompt)


def _restore(root: Path, directory: Path, *, scoped: bool = True) -> move_team.TeamAuthority:
    team = TeamRegistry(root).get_team_by_name(TEAM)
    assert team is not None
    # ``scoped=False``: the bare account registry, which ``eligible()`` also
    # admits (``scope_dir is None``) and which has no ``scope_of``.
    agents: Any = AgentRegistry(root)
    if scoped:
        agents = scope_agent_registry(agents, directory)
    return move_team.bind_runtime_authority(
        directory, team, TeamRegistry(root), agents, restoring=True
    )


def _binding(directory: Path) -> dict[str, Any]:
    return json.loads((directory / LOCAL_BINDING_NAME).read_text())[KEY]


def _journal(directory: Path) -> list[dict[str, Any]]:
    path = directory / REDERIVATION_JOURNAL_NAME
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("old_prose", [True, False], ids=["prose-and-pin", "pin-only"])
def test_the_seed_sync_bash_pin_on_a_confined_scout_restores(
    tmp_path: Path, old_prose: bool
) -> None:
    """The refused census shape restores once, journaled and announced as no
    new capability; the next resume is exact (no second row). ``pin-only``:
    the pin is outside the role digest, so it must still get its own row."""
    from local_operator.agent_profiles import match_seed_revision

    directory, tags, prompt = _bound_scout(tmp_path, old_prose=old_prose)
    _seed_sync(tmp_path, tags, prompt)
    authority = _restore(tmp_path, directory)
    profile = authority.roles["scout"][1]
    assert profile is not None and match_seed_revision("scout", profile) is not None
    record = authority.rederived
    assert record is not None
    (row,) = [c for c in record["changes"] if c["what"] == "role"]
    assert (row["name"], row["ceiling"], row["pins_added"]) == ("scout", "floor-shell", ["bash"])
    # The prose changed too (``prose-and-pin``): the bash clause covers only
    # the pin, so "definition changed" is still disclosed (review minor 1).
    definition = "role definitions, same permissions; " if old_prose else ""
    assert record["reason"] == (
        f"local definition changed ({definition}bash pin matches an existing read-only "
        "shell, no new capability)"
    )
    assert move_team._CHECK_FLOOR_SHELL in record["verified"]
    notice = move_team.rederivation_notice(record)
    assert "scout's bash pin matches its existing read-only shell; no new capability" in notice
    assert ("definition changed for scout (same permissions)" in notice) is old_prose, notice
    assert "narrowed" not in notice
    assert "withheld" not in notice and "not granted" not in notice
    # The binding records the live pins (see _floor_shell_pin_only): still
    # confined, nothing else gained.
    scout = _binding(directory)["delegation"]["roles"]["scout"]
    assert scout["pins"] == sorted([*RECORDED_PINS, "bash"])
    assert (scout["readonly_shell"], scout["unrestricted_tools"], scout["may_delegate"]) == (
        True,
        False,
        False,
    )
    assert len(_journal(directory)) == 1
    again = _restore(tmp_path, directory)
    assert again.rederived is None
    assert len(_journal(directory)) == 1


def test_the_bare_account_registry_restores_the_same_shape(tmp_path: Path) -> None:
    directory, tags, prompt = _bound_scout(tmp_path)
    _seed_sync(tmp_path, tags, prompt)
    authority = _restore(tmp_path, directory, scoped=False)
    assert authority.rederived is not None
    assert [c["ceiling"] for c in authority.rederived["changes"]] == ["floor-shell"]


def _refuses(root: Path, directory: Path, named: str) -> str:
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    rows = _journal(directory)
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(root, directory)
    text = str(refused.value)
    assert named in text, text
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == rows  # nothing journaled by the refusal
    return text


def test_a_confined_role_gaining_another_pin_refuses(tmp_path: Path) -> None:
    directory, tags, prompt = _bound_scout(tmp_path)
    _seed_sync(tmp_path, _with_tools(tags, PRE_SHELL_SCOUT_TOOLS + ",bash,write"), prompt)
    _refuses(tmp_path, directory, "role 'scout' gained tool pins: bash, write")


def test_a_locally_edited_scout_gaining_bash_refuses(tmp_path: Path) -> None:
    """Same shell, but not a published seed revision: no normalisation."""
    directory, tags, _ = _bound_scout(tmp_path)
    _seed_sync(tmp_path, tags, "Locally edited scout brief.")
    _refuses(tmp_path, directory, "role 'scout' gained tool pins: bash")


def test_a_scout_without_its_seed_origin_refuses(tmp_path: Path) -> None:
    """A self-authored (or tag-stripped) row is not provably the seed."""
    directory, tags, prompt = _bound_scout(tmp_path)
    _seed_sync(tmp_path, [tag for tag in tags if not tag.startswith("seed:")], prompt)
    _refuses(tmp_path, directory, "role 'scout' gained tool pins: bash")


def test_a_recorded_unconfined_entry_refuses(tmp_path: Path) -> None:
    """Recorded ``readonly_shell: false`` with a live confined scout: the
    record never attested the confined shell, so the pin is not excused."""
    directory, tags, prompt = _bound_scout(tmp_path)
    path = directory / LOCAL_BINDING_NAME
    raw = json.loads(path.read_text())
    raw[KEY]["delegation"]["roles"]["scout"]["readonly_shell"] = False
    path.write_text(json.dumps(raw))
    _seed_sync(tmp_path, tags, prompt)
    _refuses(tmp_path, directory, "role 'scout' gained tool pins: bash")


def test_an_unconfined_role_gaining_bash_refuses(tmp_path: Path) -> None:
    directory, _, _ = _bound_scout(tmp_path)
    _set_tags(tmp_path, "reviewer", ["role", "tools:read,grep,bash"])
    _refuses(tmp_path, directory, "role 'reviewer' gained tool pins: bash")


@pytest.mark.parametrize("shadow", ["aaa-shadow", "zzz-shadow"])
def test_a_shadow_claiming_the_scout_id_refuses(tmp_path: Path, shadow: str) -> None:
    """Ambiguous load: another directory claims the scout's id (identical
    content, so only the claim itself can refuse it)."""
    directory, tags, prompt = _bound_scout(tmp_path)
    _seed_sync(tmp_path, tags, prompt)
    agent_dir = tmp_path / "agents" / _row(tmp_path, "scout").id
    (tmp_path / "agents" / shadow).mkdir()
    (tmp_path / "agents" / shadow / "agent.yml").write_text((agent_dir / "agent.yml").read_text())
    _refuses(tmp_path, directory, "role 'scout' gained tool pins: bash")


@pytest.mark.parametrize("marker", ["mesh", "non-explicit"])
def test_an_arrival_or_inherited_binding_stays_strict(tmp_path: Path, marker: str) -> None:
    from local_operator.session.placement import MESH_STAMP_NAME

    directory, tags, prompt = _bound_scout(tmp_path)
    if marker == "mesh":
        (directory / MESH_STAMP_NAME).write_text("{}")
    else:
        path = directory / LOCAL_BINDING_NAME
        raw = json.loads(path.read_text())
        raw[KEY]["explicit_local"] = False
        path.write_text(json.dumps(raw))
    _seed_sync(tmp_path, tags, prompt)
    text = _refuses(tmp_path, directory, "")
    assert "accept the current definition" not in text, text


def test_the_exact_ceiling_still_refuses_the_pin() -> None:
    """Arrivals, moves and replicas compare through ``_ceiling``, unchanged."""
    allowed = {
        "name": "scout",
        "id": "r1",
        "kind": "role",
        "digest": "d",
        "pins": RECORDED_PINS,
        "unrestricted_tools": False,
        "may_delegate": False,
        "readonly_shell": True,
    }
    actual = {**allowed, "pins": sorted([*RECORDED_PINS, "bash"])}
    with pytest.raises(TeamIdentityRefused, match="would grant tool pins: bash"):
        move_team._ceiling("t", allowed, actual)


def test_a_pin_dropped_with_the_bash_pin_reads_as_narrowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review minor 2: a pin removed in the same edit that adds ``bash`` is a
    narrowing plus the floor shell -- named as both, never hidden behind the
    bash clause. No published scout revision drops a pin (the ledger only
    grows), so the seed proof is stubbed to reach the shape."""
    monkeypatch.setattr(move_team, "_unedited_seed_role", lambda *_args: True)
    directory, tags, prompt = _bound_scout(tmp_path, old_prose=False)
    pins = [pin for pin in RECORDED_PINS if pin != "web_fetch"]
    _seed_sync(tmp_path, _with_tools(tags, ",".join([*pins, "bash"])), prompt)
    record = _restore(tmp_path, directory).rederived
    assert record is not None
    (row,) = [c for c in record["changes"] if c["what"] == "role"]
    assert (row["ceiling"], row["pins_added"], row["pins_removed"]) == (
        "floor-shell",
        ["bash"],
        ["web_fetch"],
    )
    assert record["reason"] == (
        "local definition changed (bash pin matches an existing read-only shell, "
        "no new capability; role permissions narrowed)"
    )
    notice = move_team.rederivation_notice(record)
    assert "permissions narrowed for scout" in notice, notice
    assert "scout's bash pin matches its existing read-only shell" in notice, notice
    assert _binding(directory)["delegation"]["roles"]["scout"]["pins"] == sorted([*pins, "bash"])
    assert _restore(tmp_path, directory).rederived is None


# ---------------------------------------------------------------------------
# S-1 (security round 1): a CONFINED row's bash never licenses an UNCONFINED
# added role's host shell.
# ---------------------------------------------------------------------------


def _approve_added(root: Path, name: str, tools: str | None, *, remove: str | None = None) -> str:
    """Create role ``name`` and APPLY an operator-decided team proposal adding
    it to ``TEAM`` (the desktop accept path), optionally replacing a slot."""
    from local_operator import profile_approval, profile_proposals

    agents = AgentRegistry(root)
    _role(agents, name, f"{name} brief.")
    _set_tags(root, name, ["role"] if tools is None else ["role", f"tools:{tools}"])
    team = TeamRegistry(root).get_team_by_name(TEAM)
    assert team is not None
    before = profile_approval.snapshot(root, "team", team.id)
    assert before is not None
    members = [m for m in team.members if m.role != remove] + [TeamMember(role=name)]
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
    profile_proposals.apply(root, proposal["id"], actor="desktop")
    return str(proposal["id"])


@pytest.mark.parametrize("shape", ["1.2.0-kept", "normalized", "fresh-1.3.0"])
def test_an_added_unconfined_role_cannot_ride_the_scouts_bash_pin(
    tmp_path: Path, shape: str
) -> None:
    """The security repro: manager ``lead`` = ``tools:read,todo`` (no shell),
    then an approved ``builder`` = ``tools:read,bash`` (unconfined). Only the
    scout records ``bash``, confined, so the builder's host shell is beyond
    the record in every shape -- the 1.2.0 row kept, the floor-shell
    normalised record, and a binding first recorded at 1.3.0."""
    directory, tags, prompt = _bound_scout(
        tmp_path, lead_tools="read,todo", pre_shell=shape != "fresh-1.3.0"
    )
    if shape == "normalized":
        _seed_sync(tmp_path, tags, prompt)
        assert _restore(tmp_path, directory).rederived is not None
    if shape != "1.2.0-kept":
        assert "bash" in _binding(directory)["delegation"]["roles"]["scout"]["pins"]
    _approve_added(tmp_path, "builder", "read,bash")
    _refuses(tmp_path, directory, "added role 'builder' pins tools no recorded role has: bash")


def test_an_unconfined_recorded_shell_still_licenses_the_added_role(tmp_path: Path) -> None:
    """Control: ``lead`` records an UNCONFINED ``bash``, so the approved
    builder's shell is within the record and the roster change restores."""
    directory, tags, prompt = _bound_scout(tmp_path)
    _seed_sync(tmp_path, tags, prompt)
    _restore(tmp_path, directory)
    pid = _approve_added(tmp_path, "builder", "read,bash")
    record = _restore(tmp_path, directory).rederived
    assert record is not None and pid in record["reason"]
    builder = _binding(directory)["delegation"]["roles"]["builder"]
    assert (builder["pins"], builder["readonly_shell"]) == (["bash", "read"], False)


@pytest.mark.parametrize(
    ("tools", "fields", "refusal"),
    [
        pytest.param(
            "read,bash",
            {"readonly_shell": None},
            "pins tools no recorded role has: bash",
            id="missing-confinement-pin",
        ),
        pytest.param(
            None,
            {"readonly_shell": "unknown"},
            "has unrestricted tools",
            id="unknown-confinement-unrestricted",
        ),
        pytest.param(
            "read,write",
            {"may_delegate": None},
            "pins tools no recorded role has: write",
            id="incomplete-row-non-shell-pin",
        ),
        pytest.param(
            None, {"kind": "unknown"}, "has unrestricted tools", id="unknown-kind-unrestricted"
        ),
        pytest.param("read,bash", {}, None, id="valid-explicit-unconfined-pin"),
        pytest.param(None, {}, None, id="valid-explicit-unconfined-unrestricted"),
    ],
)
def test_added_role_requires_well_formed_recorded_authority(
    tmp_path: Path, tools: str | None, fields: dict[str, str | None], refusal: str | None
) -> None:
    directory, _, _ = _bound_scout(tmp_path, lead_tools="read,todo", reviewer_tools=tools)
    path = directory / LOCAL_BINDING_NAME
    envelope = json.loads(path.read_text())
    reviewer = envelope[KEY]["delegation"]["roles"]["reviewer"]
    assert reviewer["readonly_shell"] is False
    assert reviewer["unrestricted_tools"] == (tools is None)
    # A removed role has no live comparison, so its persisted row is the only
    # evidence that can license its permissions for the replacement.
    for key, value in fields.items():
        if value is None:
            del reviewer[key]
        else:
            reviewer[key] = value
    if fields:
        path.write_text(json.dumps(envelope))

    pid = _approve_added(tmp_path, "builder", tools, remove="reviewer")
    if refusal is not None:
        _refuses(tmp_path, directory, f"added role 'builder' {refusal}")
        return

    record = _restore(tmp_path, directory).rederived
    assert record is not None and pid in record["reason"]
    roles = _binding(directory)["delegation"]["roles"]
    assert "reviewer" not in roles
    builder = roles["builder"]
    assert builder["pins"] == reviewer["pins"]
    assert builder["readonly_shell"] is False
    assert builder["unrestricted_tools"] == reviewer["unrestricted_tools"]


def _ceiling_row(name: str, pins: list[str], *, confined: bool, unrestricted: bool = False) -> Any:
    return {
        "name": name,
        "id": f"fixture-{name}",
        "kind": "role",
        "digest": "0" * 64,
        "pins": pins,
        "unrestricted_tools": unrestricted,
        "may_delegate": False,
        "readonly_shell": confined,
    }


@pytest.mark.parametrize(
    ("added", "named"),
    [
        # A confined added role keeps its floor shell: a confined row vouches for it.
        (_ceiling_row("scout", ["bash", "read"], confined=True), None),
        (
            _ceiling_row("builder", ["bash", "read"], confined=False),
            "added role 'builder' pins tools no recorded role has: bash",
        ),
        (_ceiling_row("builder", ["read"], confined=False), None),
    ],
    ids=["confined-added", "unconfined-added", "unconfined-no-shell"],
)
def test_the_added_role_ceiling_counts_a_confined_bash_only_for_a_confined_role(
    added: Any, named: str | None
) -> None:
    recorded = [
        _ceiling_row("lead", ["read", "todo"], confined=False),
        _ceiling_row("scout", sorted([*RECORDED_PINS, "bash"]), confined=True),
    ]
    assert move_team._added_role_beyond_record(added, recorded) == named


@pytest.mark.parametrize(
    ("added", "named"),
    [
        (_ceiling_row("scout", [], confined=True, unrestricted=True), None),
        (
            _ceiling_row("builder", [], confined=False, unrestricted=True),
            "added role 'builder' has unrestricted tools, wider than every recorded role",
        ),
        (
            _ceiling_row("builder", ["bash", "read"], confined=False),
            "added role 'builder' pins tools no recorded role has: bash",
        ),
        # Non-shell tools stay licensed by the confined row's unrestricted tools.
        (_ceiling_row("builder", ["read", "write"], confined=False), None),
    ],
    ids=["confined-unrestricted", "unconfined-unrestricted", "unconfined-bash", "unconfined-write"],
)
def test_a_confined_unrestricted_row_never_licenses_a_host_shell(
    added: Any, named: str | None
) -> None:
    """Same class through unrestricted tools: a confined row's unrestricted
    surface includes only a confined shell."""
    recorded = [
        _ceiling_row("lead", ["read"], confined=False),
        _ceiling_row("scout", [], confined=True, unrestricted=True),
    ]
    assert move_team._added_role_beyond_record(added, recorded) == named
