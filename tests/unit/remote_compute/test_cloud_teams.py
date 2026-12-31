"""Exercise the actual desktop definition builder and gated cloud ASGI receiver."""

import copy
import json
from pathlib import Path

import httpx
import pytest

from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.network import definitions
from local_operator.remote_compute import runner
from local_operator.remote_compute.cloud_teams import (
    MAX_BYTES,
    cloud_team_bundle,
    cloud_team_choices,
    install_cloud_team,
)
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry


@pytest.fixture
def desktop(tmp_path: Path) -> Path:
    root = tmp_path / "desktop"
    root.mkdir()
    agents = AgentRegistry(root)
    for name in ("developer", "other"):
        row = agents.create_agent(
            AgentEditFields.model_validate(
                dict(
                    name=name,
                    tags=["role"],
                    description="Role",
                    last_message="PRIVATE_HISTORY",
                    current_working_directory="/private/path",
                    security_prompt="PRIVATE_POLICY",
                )
            )
        )
        agents.set_agent_system_prompt(row.id, f"Instructions for {name}")
    teams = TeamRegistry(root)
    for name, role in (("build", "developer"), ("secret", "other")):
        teams.create_team(
            TeamEditFields(
                name=name,
                manager="manager",
                members=[TeamMember(role=role, count=2, effort="high", tier="med", saver=True)],
                instructions=f"Instructions for {name}",
            )
        )
    teams.create_team(
        TeamEditFields(
            name="org", manager="manager", members=[TeamMember(role="build", kind="team")]
        )
    )
    return root


def test_selected_graph_only_and_no_overwrites(desktop: Path, tmp_path: Path) -> None:
    bundle = cloud_team_bundle(desktop, "org")
    assert [r["name"] for r in bundle["agents"]] == ["developer"]
    assert [r["name"] for r in bundle["teams"]] == ["build", "org"]
    assert "PRIVATE_" not in json.dumps(bundle)
    assert "/private/path" not in json.dumps(bundle)
    assert "Instructions" not in json.dumps(cloud_team_choices(desktop))
    root = tmp_path / "runner"
    root.mkdir()
    install_cloud_team(root, "org", bundle)
    install_cloud_team(root, "org", bundle)
    assert not cloud_team_choices(root)  # no re-export of mirrors
    team = TeamRegistry(root).get_team_by_name("build")
    assert team and team.members[0].count == 2
    assert (team.members[0].tier, team.members[0].effort, team.members[0].saver) == (
        "med",
        "high",
        True,
    )
    role = AgentRegistry(root).get_agent_by_name("developer")
    assert role
    assert AgentRegistry(root).get_agent_system_prompt(role.id) == "Instructions for developer"
    bundle["agents"][0]["system_prompt"] = "changed"
    with pytest.raises(ValueError):
        install_cloud_team(root, "org", bundle)
    assert AgentRegistry(root).get_agent_system_prompt(role.id) == "Instructions for developer"


def test_untrusted_graph_rejected_before_install(desktop: Path, tmp_path: Path) -> None:
    root = tmp_path / "runner"
    root.mkdir()
    original = cloud_team_bundle(desktop, "build")
    more = cloud_team_bundle(desktop, "secret")
    poison = "sk_live_" + "A" * 40
    for mutate in (
        lambda b: b.update(operator_instructions="never"),
        lambda b: b["agents"].extend(more["agents"]),
        lambda b: b["teams"].extend(more["teams"]),
        lambda b: b["agents"][0].update(origin_id="../../escape"),
        lambda b: b["teams"][0].update(id="../escape"),
        lambda b: b["agents"][0].update(system_prompt=poison),
        lambda b: b["teams"][0].update(instructions=poison),
        lambda b: b["agents"][0]["fields"].update(security_prompt="never"),
        lambda b: b["teams"][0].update(manager="nonexistent-role"),
        lambda b: b["teams"][0]["members"][0].update(role="build", kind="team"),
        lambda b: b["teams"][0].update(description="界" * MAX_BYTES),
    ):
        bundle = copy.deepcopy(original)
        mutate(bundle)
        with pytest.raises(ValueError):
            install_cloud_team(root, "build", bundle)
    assert not list(root.iterdir())
    assert not (tmp_path / "escape").exists()
    (root / "agents").symlink_to(desktop / "agents")
    with pytest.raises(ValueError):
        install_cloud_team(root, "build", original)
    AgentRegistry(desktop).set_agent_system_prompt(original["agents"][0]["origin_id"], poison)
    with pytest.raises(ValueError):
        cloud_team_bundle(desktop, "org")
    assert [row["name"] for row in cloud_team_choices(desktop)] == ["secret"]
    definitions.index_path(desktop).parent.mkdir(exist_ok=True)
    definitions.index_path(desktop).write_text("{")
    assert not cloud_team_choices(desktop)


@pytest.mark.asyncio
async def test_pinned_daemon_assignment(
    desktop: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runner"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    daemon, app = runner.build_mobile_daemon("test-only")
    headers = runner.loopback_headers("test-only")
    path = "/api/cloud/team"
    payload = dict(
        session_id="assigned", team="build", team_bundle=cloud_team_bundle(desktop, "build")
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=headers["Origin"]
    ) as client:
        assert (await client.post(path, json=payload)).status_code == 401
        client.headers.update(headers)
        assert (await client.post(path, json=payload)).status_code == 403
        daemon.cloud_team_target = lambda: ("assigned", root)
        catalogue = (await client.get("/api/start-targets")).json()
        assert catalogue["cloud_team_import"] and not catalogue["teams"]
        assert (
            await client.post(path, json=payload, headers={"Origin": "https://elsewhere.invalid"})
        ).status_code == 403
        assert (await client.post(path, json=payload | {"session_id": "other"})).status_code == 400
        assert (await client.post(path, content=b"x" * (MAX_BYTES + 4097))).status_code == 413
        assert (await client.post(path, json=payload)).json() == {"ok": True}
        catalogue = (await client.get("/api/start-targets")).json()
        assert [r["name"] for r in catalogue["teams"]] == ["build"]
        daemon.cloud_team_target = None
        assert (await client.post(path, json=payload)).status_code == 403


def test_incomplete_install_rolls_back_and_retry_works(
    desktop: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runner"
    root.mkdir()
    original = cloud_team_bundle(desktop, "org")

    def interrupted(*args, **kwargs):
        raise OSError

    with monkeypatch.context() as patch:
        patch.setattr(TeamRegistry, "update_team", interrupted)
        with pytest.raises(OSError):
            install_cloud_team(root, "org", original)
    assert not TeamRegistry(root).list_teams()
    assert not AgentRegistry(root).list_agents()
    install_cloud_team(root, "org", original)
    assert TeamRegistry(root).get_team_by_name("org")


def test_packaged_roles_do_not_carry_private_namesakes(desktop: Path, tmp_path: Path) -> None:
    registry = AgentRegistry(desktop)
    agent = registry.create_agent(AgentEditFields.model_validate({"name": "manager"}))
    registry.set_agent_system_prompt(agent.id, "PRIVATE CHAT")
    TeamRegistry(desktop).create_team(
        TeamEditFields(
            name="standard",
            manager="manager",
            members=[TeamMember(role="coder"), TeamMember(role="reviewer")],
        )
    )
    payload = cloud_team_bundle(desktop, "standard")
    assert payload["agents"] == []
    root = tmp_path / "runner"
    root.mkdir()
    install_cloud_team(root, "standard", payload)
    assert TeamRegistry(root).get_team_by_name("standard")
