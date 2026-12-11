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


def _bound_scout(root: Path, *, old_prose: bool = True) -> tuple[Path, list[str], str]:
    """Bind ``TEAM`` (manager ``lead``; members ``reviewer`` and the scout)
    while the scout row is at the 1.2.0 shape; return the session directory
    and the PACKAGED tags/prompt the seed-sync rewrite puts back."""
    from local_operator.agent_profiles import install_seed, seed_origin

    agents = AgentRegistry(root)
    assert install_seed("scout", registry=agents, scope="global") is not None
    scout = _row(root, "scout")
    assert seed_origin(scout) == "scout"
    packaged_tags = list(scout.tags)
    packaged_prompt = agents.get_agent_system_prompt(scout.id) or ""
    assert any(tag.startswith("tools:") and "bash" in tag for tag in packaged_tags)
    _set_tags(root, "scout", _with_tools(packaged_tags, PRE_SHELL_SCOUT_TOOLS))
    if old_prose:
        agents.set_agent_system_prompt(scout.id, "Scout 1.2.0 brief (synthetic).")
    for name in ("lead", "reviewer"):
        _role(agents, name, f"Original {name} brief.")
    _set_tags(root, "lead", ["role", "tools:read,bash,todo", "delegate:yes"])
    _set_tags(root, "reviewer", ["role", "tools:read,grep"])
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
        "pins": RECORDED_PINS,
        "readonly_shell": True,
        "unrestricted_tools": False,
        "may_delegate": False,
    }
    return directory, packaged_tags, packaged_prompt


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
    assert record["reason"] == (
        "local definition changed (bash pin matches an existing read-only shell, "
        "no new capability)"
    )
    assert move_team._CHECK_FLOOR_SHELL in record["verified"]
    notice = move_team.rederivation_notice(record)
    assert "scout's bash pin matches its existing read-only shell; no new capability" in notice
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
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(root, directory)
    text = str(refused.value)
    assert named in text, text
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert not (directory / REDERIVATION_JOURNAL_NAME).exists()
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
