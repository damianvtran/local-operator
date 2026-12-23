"""One automatic writer per row: the hub runner beside the mesh definition mirror.

WHY THESE CELLS EXIST: a team on a node was both a mirror of the operator's device
and a subscribed hub link. The runner merged the hub's text into the row, the mirror
read that as a local edit and refused every later update, for weeks. The runner now
leaves a row alone while the device it is mirrored from is an active member of the
network. The two syncs are the real ones here: ``HubSyncRunner`` against a scripted
hub, and ``push_to_peer`` through the real ``net_definitions`` handler.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from local_operator.agents import AgentRegistry
from local_operator.config import ConfigManager
from local_operator.hub_sync import provenance as prov
from local_operator.hub_sync import service as svc
from local_operator.hub_sync import store as st
from local_operator.hub_sync.runner import MESH_MIRROR_SKIP, HubSyncRunner
from local_operator.network import definitions, mirror_authority
from local_operator.network import store as net_store
from local_operator.network.types import MemberRecord, NetworkRecord
from local_operator.teams import TeamEditFields, TeamRegistry
from tests.unit.hub_sync.test_service import Hub

HEAD = "d_" + "a" * 32
NODE = "d_" + "b" * 32
BRIEF = "## Brief\nShip it."


def _doc(text: str) -> dict[str, Any]:
    return {
        "id": "ht1",
        "tenant_id": "org-1",
        "name": "writers",
        "description": "d",
        "manager": "lead",
        "members": [{"role": "coder", "kind": "agent", "count": 1}],
        "instructions": text,
        "project": "",
        "version": "1.0.0",
    }


class _Device:
    """One install: its own config root, registries and hub runner."""

    def __init__(self, root: Path, hub: Hub, me: str) -> None:
        self.root = root
        root.mkdir(parents=True)
        config = ConfigManager(root)
        self.ctx = svc.HubSyncContext(
            config_dir=root,
            config_manager=config,
            client_for_tenant=lambda _t: hub.client(),
            agent_registry=AgentRegistry(root),
        )
        self.runner = HubSyncRunner(
            config_manager=config, build_ctx=lambda: self.ctx, startup_delay=0
        )
        record = NetworkRecord(network_id="n_test", name="mesh", self_device_id=me, trust="active")
        record.members = [
            MemberRecord(device_id=HEAD, name="mac"),
            MemberRecord(device_id=NODE, name="cloud-node"),
        ]
        net_store.save(record, root)

    @property
    def teams(self) -> TeamRegistry:
        """Read fresh: the mirror writes through a registry of its own."""
        return TeamRegistry(self.root)

    def link(self) -> None:
        """The row this device holds is a subscribed copy of the hub's team."""
        team = self.teams.get_team_by_name("writers")
        assert team is not None
        prov.record_team_pull(self.root, team, _doc(BRIEF), tenant_id="org-1")

    def text(self) -> str:
        team = TeamRegistry(self.root).get_team_by_name("writers")
        assert team is not None
        return str(team.instructions)

    async def hub_tick(self) -> Any:
        """One timer tick with the pull interval already elapsed."""

        def elapse(doc: dict[str, Any]) -> None:
            for item in doc["items"].values():
                item["last_pulled_at"] = (
                    datetime.now(timezone.utc) - timedelta(days=2)
                ).isoformat()

        st.StatusStore(self.root).mutate(elapse)
        return await self.runner.tick(reason="timer")

    def backups(self) -> list[Path]:
        return list((self.root / "network" / "profile-backups").glob("*.json"))


class _Fleet:
    def __init__(self, tmp_path: Path) -> None:
        self.hub = Hub()
        self.hub.teams["ht1"] = _doc(BRIEF)
        self.head = _Device(tmp_path / "head", self.hub, HEAD)
        self.node = _Device(tmp_path / "node", self.hub, NODE)
        self.audited: list[dict[str, Any]] = []
        self.handle = definitions.make_handler(
            SimpleNamespace(  # type: ignore[arg-type]
                root=self.node.root,
                audit=SimpleNamespace(record=lambda event: self.audited.append(event.detail)),
            )
        )

    def mirror(self) -> dict[str, Any]:
        link = SimpleNamespace(device_id=HEAD, network_id="n_test", epoch=1)
        wire = SimpleNamespace(
            request=lambda frame, timeout=0: {"op": "ok", "detail": self.handle(link, frame)}
        )
        server = SimpleNamespace(
            root=self.head.root,
            _ensure_link=lambda _d: wire,
            _next_relay_req=lambda: 1,
            _member_name=lambda _d: "cloud-node",
            _own_label=lambda: "mac",
        )
        return definitions.push_to_peer(server, NODE)  # type: ignore[arg-type]


@pytest_asyncio.fixture
async def fleet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Fleet:
    monkeypatch.setattr(
        mirror_authority,
        "_resolve",
        lambda root: mirror_authority.Authority(key_id="k_op", signs=Path(root).name == "head"),
    )
    mirror_authority.reset_cache()
    fleet = _Fleet(tmp_path)
    fleet.head.teams.create_team(
        TeamEditFields(
            name="writers",
            **{
                key: value
                for key, value in _doc(BRIEF).items()
                if key in ("description", "manager", "members", "instructions", "project")
            },
        )
    )
    fleet.head.link()
    assert fleet.mirror()["ok"]
    fleet.node.link()
    # The first tick of an install never applies (``_first_run_grace``).
    await fleet.head.runner.tick(reason="startup")
    await fleet.node.runner.tick(reason="startup")
    return fleet


def _policy_files(device: _Device) -> dict[str, bytes]:
    """Everything that records the hub link and its subscription."""
    return {
        str(path.relative_to(device.root)): path.read_bytes()
        for path in [device.root / "config.yml", *(device.root / "hub").rglob("*.json")]
        if path.is_file() and "status" not in path.name and "state" not in path.name
    }


@pytest.mark.asyncio
async def test_a_mirrored_row_is_left_to_the_device_it_came_from(
    fleet: _Fleet, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="local_operator.hub_sync.runner")
    link = _policy_files(fleet.node)
    fleet.hub.teams["ht1"] = _doc(BRIEF + "\n\n## New\nFrom the hub.")

    for _ in range(3):
        report = await fleet.node.hub_tick()
        assert (report.available, report.applied, report.failed) == (1, 0, 0)
        [skip] = report.reports
        assert (skip.outcome, skip.skipped_reason) == ("skipped", MESH_MIRROR_SKIP)

    assert fleet.node.text() == BRIEF
    said = [r for r in caplog.records if "mirrored from" in r.getMessage()]
    assert len(said) == 1 and said[0].levelno == logging.INFO
    assert _policy_files(fleet.node) == link


@pytest.mark.asyncio
async def test_the_operators_own_device_still_takes_the_update(fleet: _Fleet) -> None:
    fleet.hub.teams["ht1"] = _doc(BRIEF + "\n\n## New\nFrom the hub.")
    assert (await fleet.head.hub_tick()).applied == 1
    assert "From the hub." in fleet.head.text()


@pytest.mark.asyncio
async def test_a_row_whose_origin_left_the_network_updates_from_the_hub_again(
    fleet: _Fleet,
) -> None:
    [record] = net_store.list_networks(fleet.node.root)
    head = record.member(HEAD)
    assert head is not None
    head.removed_at = 1.0
    net_store.save(record, fleet.node.root)
    fleet.hub.teams["ht1"] = _doc(BRIEF + "\n\n## New\nFrom the hub.")

    assert (await fleet.node.hub_tick()).applied == 1
    assert "From the hub." in fleet.node.text()


@pytest.mark.asyncio
async def test_a_pull_the_user_asks_for_still_works_on_a_mirrored_row(fleet: _Fleet) -> None:
    fleet.hub.teams["ht1"] = _doc(BRIEF + "\n\n## New\nFrom the hub.")
    report = await fleet.node.runner.run_exclusive(
        lambda ctx: svc.apply_items(ctx, kind="team", names=["writers"], auto=True)
    )
    assert [item.outcome for item in report.reports] == ["merged"]
    assert "From the hub." in fleet.node.text()


@pytest.mark.asyncio
@pytest.mark.parametrize("same_case", [True, False])
async def test_a_row_made_here_keeps_its_hub_updates_whatever_a_push_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_case: bool
) -> None:
    """Only a row that was mirrored here is left to its origin. An incoming row carrying
    the id of one made here gets an id of its own, so the hub link is not affected."""
    hub = Hub()
    hub.teams["ht1"] = _doc(BRIEF)
    node = _Device(tmp_path / "node", hub, NODE)
    fields = {k: _doc(BRIEF)[k] for k in ("description", "manager", "members", "project")}
    own = node.teams.create_team(TeamEditFields(name="writers", instructions=BRIEF, **fields))
    node.link()
    await node.runner.tick(reason="startup")
    server = SimpleNamespace(root=node.root, audit=SimpleNamespace(record=lambda _event: None))
    handle = definitions.make_handler(server)  # type: ignore[arg-type]
    row = definitions.local_bundle(node.root)["teams"][0]
    row["id"] = own.id if same_case else own.id.swapcase()
    for name in ("drafts", "writers"):
        handle(
            SimpleNamespace(device_id=HEAD, network_id="n_test", epoch=1),
            {
                "phase": "apply",
                "bundle": {
                    "kind": definitions.BUNDLE_KIND,
                    "version": definitions.BUNDLE_VERSION,
                    "teams": [{**row, "name": name}],
                },
            },
        )
    assert ("team", own.id) not in definitions.rows_kept_by_an_active_origin(node.root)
    assert {team.name for team in node.teams.list_teams()} == {"writers", "drafts"}

    hub.teams["ht1"] = _doc(BRIEF + "\n\n## New\nFrom the hub.")
    assert (await node.hub_tick()).applied == 1
    assert "From the hub." in node.text()


@pytest.mark.asyncio
async def test_hub_and_mirror_take_turns_and_the_operators_text_stays(fleet: _Fleet) -> None:
    """Several rounds of both syncs, with an operator edit in each."""
    for turn in range(4):
        fleet.hub.teams["ht1"] = _doc(f"## Brief\nShip it.\n\n## Hub\nround {turn}")
        head_row = fleet.head.teams.get_team_by_name("writers")
        assert head_row is not None
        fleet.head.teams.update_team(head_row.id, TeamEditFields(project=f"operator {turn}"))
        for step in (fleet.node.hub_tick, fleet.head.hub_tick, fleet.node.hub_tick):
            assert (await step()).failed == 0
        result = fleet.mirror()
        assert result["ok"] and result["conflicts"] == [], result
        await fleet.node.hub_tick()
        assert fleet.node.text() == fleet.head.text()
        assert f"round {turn}" in fleet.node.text()
        mirrored = TeamRegistry(fleet.node.root).get_team_by_name("writers")
        assert mirrored is not None and mirrored.project == f"operator {turn}"
    assert fleet.node.backups() == []
    assert all(row["conflicts"] == [] for row in fleet.audited)


@pytest.mark.asyncio
async def test_a_hub_update_while_the_head_is_offline_waits_for_it(fleet: _Fleet) -> None:
    """A node already holding hub text (frozen by an older build) plus an update that
    arrives while the head is away: the node keeps what it has, then ends on the
    head's text with one backup and no refusal."""
    node_row = fleet.node.teams.get_team_by_name("writers")
    assert node_row is not None
    frozen = BRIEF + "\n\n## Hub\nmerged here by the older build"
    fleet.node.teams.update_team(node_row.id, TeamEditFields(instructions=frozen))

    # The head is offline: nothing arrives from it, and the hub moves on.
    fleet.hub.teams["ht1"] = _doc(BRIEF + "\n\n## Hub\npublished while the head was away")
    for _ in range(3):
        assert (await fleet.node.hub_tick()).applied == 0
    assert fleet.node.text() == frozen

    # It comes back, takes the hub update itself, and the mirror carries it on.
    assert (await fleet.head.hub_tick()).applied == 1
    for _ in range(3):
        result = fleet.mirror()
        assert result["ok"], result["message"]
        await fleet.node.hub_tick()
    assert fleet.node.text() == fleet.head.text()
    assert "published while the head was away" in fleet.node.text()
    assert len(fleet.node.backups()) == 1
    assert all(row["conflicts"] == [] for row in fleet.audited)
