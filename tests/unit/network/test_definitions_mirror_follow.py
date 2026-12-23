"""A mirrored agent or team keeps following the device it came from.

WHY THESE CELLS EXIST: a node's mirrored rows had a second automatic writer (its hub
subscription), and the mirror read that text as a local edit and froze the row for
good. Every later update was refused, every create naming the row was refused, and
nothing said so. The policy pinned here, for BOTH kinds:

* the operator's device replaces a copy that changed on the node, after the node's
  version is saved in the account-save backup format, and the tool's own
  ``op=revert`` restores it; no backup, no overwrite;
* a row authored on the node, another device's row, and a sender that is not this
  node's operator device still conflict;
* a stale record heals without touching a row file;
* a row is never offered back to its author by the cadence;
* an older sender and an older receiver behave as before;
* a stuck row is said once, recorded once, and names what fixes it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.agents import AgentRegistry
from local_operator.harness.types import ToolContext
from local_operator.network import definitions, mirror_authority
from local_operator.teams import TeamEditFields, TeamRegistry
from tests.unit.network.test_definitions import _edit_fields

HEAD = "d_" + "a" * 32
NODE = "d_" + "b" * 32
OTHER = "d_" + "c" * 32
OP_KEY = "k_" + "0" * 16
NAME = "writers"

pytestmark = pytest.mark.parametrize("kind", ["agent", "team"])


@pytest.fixture(autouse=True)
def _operator_anchor(monkeypatch: pytest.MonkeyPatch) -> None:
    """``head`` signs for the operator, every other root holds the anchor verify-only."""
    monkeypatch.setattr(
        mirror_authority,
        "_resolve",
        lambda root: mirror_authority.Authority(key_id=OP_KEY, signs=Path(root).name == "head"),
    )
    mirror_authority.reset_cache()


def _write(root: Path, kind: str, text: str) -> str:
    """Create or edit the row the way this device's own user would; its id."""
    root.mkdir(parents=True, exist_ok=True)
    if kind == "team":
        teams = TeamRegistry(root)
        row = teams.get_team_by_name(NAME)
        if row is None:
            return str(
                teams.create_team(TeamEditFields(name=NAME, manager="lead", instructions=text)).id
            )
        teams.update_team(row.id, TeamEditFields(instructions=text))
        return str(row.id)
    agents = AgentRegistry(root)
    agent = agents.get_agent_by_name(NAME)
    if agent is None:
        agent = agents.create_agent(_edit_fields(name=NAME, description="d", tags=["role"]))
    agents.set_agent_system_prompt(agent.id, text)
    return str(agent.id)


def _text(root: Path, kind: str) -> str:
    if kind == "team":
        team = TeamRegistry(root).get_team_by_name(NAME)
        assert team is not None
        return str(team.instructions)
    agents = AgentRegistry(root)
    agent = agents.get_agent_by_name(NAME)
    assert agent is not None
    return agents.get_agent_system_prompt(agent.id) or ""


def _entry(root: Path, kind: str) -> dict[str, Any]:
    return dict(definitions.read_index(root)[f"{kind}s"].get(NAME) or {})


def _backups(root: Path) -> list[Path]:
    return sorted((root / "network" / "profile-backups").glob("*.json"))


class _Mesh:
    """One sender and one receiver joined by the REAL ``net_definitions`` handler."""

    def __init__(self, sender: Path, receiver: Path, *, as_device: str = HEAD) -> None:
        self.root = sender
        self.audited: list[dict[str, Any]] = []
        self.bundles: list[dict[str, Any]] = []
        #: Rewrites a frame or a reply, to play an older build on either end.
        self.old_sender = False
        self.old_receiver = False
        self._as = as_device
        audit = SimpleNamespace(record=lambda event: self.audited.append(event.detail))
        self._handle = definitions.make_handler(
            SimpleNamespace(root=receiver, audit=audit)  # type: ignore[arg-type]
        )

    def request(self, frame: dict[str, Any], timeout: float = 0) -> dict[str, Any]:
        if frame["phase"] == "apply":
            if self.old_sender:
                frame["bundle"].pop(definitions.AUTHORITY_KEY, None)
            self.bundles.append(frame["bundle"])
        link = SimpleNamespace(device_id=self._as, network_id="n_1", epoch=1)
        detail = self._handle(link, frame)
        if self.old_receiver and frame["phase"] == "state":
            detail.pop(definitions.SUBAGENT_TIERS_KIND)
        return {"op": "ok", "detail": detail}

    def push(self, to: str = NODE, **kwargs: Any) -> dict[str, Any]:
        return definitions.push_to_peer(self, to, **kwargs)  # type: ignore[arg-type]

    def _ensure_link(self, device_id: str) -> Any:
        return self

    def _next_relay_req(self) -> int:
        return 1

    def _member_name(self, device_id: str) -> str:
        return "cloud-node"

    def _own_label(self) -> str:
        return "laptop"


@pytest.fixture
def pair(tmp_path: Path, kind: str) -> tuple[Path, Path, _Mesh]:
    """A head whose row is already mirrored on a node."""
    head, node = tmp_path / "head", tmp_path / "node"
    node.mkdir()
    _write(head, kind, "one")
    mesh = _Mesh(head, node)
    assert mesh.push()["ok"]
    assert _text(node, kind) == "one"
    return head, node, mesh


def _revert(root: Path, kind: str, backup_id: str) -> Any:
    """The tool's own ``op=revert``, from a conversation that never made the backup."""
    from local_operator.tools import agent_tool, team_tool

    async def grant(_intent: Any) -> str:
        return "owner-prompt:test"

    session = root / "sessions" / "elsewhere"
    session.mkdir(parents=True, exist_ok=True)
    context = ToolContext(
        agent_registry=AgentRegistry(root),
        team_registry=TeamRegistry(root),
        session_dir=str(session),
        authorize_durable_write=grant,
    )
    run: Callable[..., Any] = agent_tool._op_revert if kind == "agent" else team_tool._op_revert
    return asyncio.run(run(context, "call-r", backup_id))


# -- rule 1: the operator's device replaces a changed copy, and keeps it ------------


def test_a_changed_mirror_takes_the_operators_text_and_the_backup_reverts(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    """The main case: frozen for good before this change."""
    head, node, mesh = pair
    _write(node, kind, "changed on the node")
    _write(head, kind, "two")

    result = mesh.push()

    assert result["ok"], result["message"]
    assert _text(node, kind) == "two"
    assert [row["name"] for row in result["updated"]] == [NAME]
    [kept] = result["superseded"]
    assert (kept["kind"], kept["name"]) == (kind, NAME)
    assert mesh.audited[-1]["superseded"] == [NAME]
    assert "changed on the node" not in str(mesh.audited)

    # An ordinary later update moves the row; the same backup still reverts.
    _write(head, kind, "three")
    assert mesh.push()["superseded"] == []
    assert _text(node, kind) == "three"
    assert definitions.replaced_versions(node)[f"{kind}s"][NAME]["backup_id"] == kept["backup_id"]
    reverted = _revert(node, kind, kept["backup_id"])
    assert not reverted.is_error, reverted.content
    assert _text(node, kind) == "changed on the node"


def test_the_same_text_put_back_again_and_again_is_kept_once(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, node, mesh = pair
    for turn in range(4):
        _write(node, kind, "changed on the node")
        _write(head, kind, f"turn {turn}")
        assert mesh.push()["ok"]
        assert _text(node, kind) == f"turn {turn}"
    assert len(_backups(node)) == 1


def test_a_failed_backup_leaves_the_row_alone(
    kind: str, pair: tuple[Path, Path, _Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    head, node, mesh = pair
    _write(node, kind, "changed on the node")
    _write(head, kind, "two")

    def full_disk(*_a: Any, **_k: Any) -> str:
        raise OSError("no space left on device")

    monkeypatch.setattr("local_operator.profile_scope.save_profile_backup", full_disk)
    result = mesh.push()

    assert not result["ok"] and result["updated"] == []
    [conflict] = result["conflicts"]
    assert "local edits" in conflict["reason"]
    assert conflict["code"] == definitions.CONFLICT_BACKUP_FAILED
    assert _text(node, kind) == "changed on the node"

    monkeypatch.undo()
    _operator_anchor.__wrapped__(monkeypatch)  # type: ignore[attr-defined]
    assert mesh.push()["ok"] and _text(node, kind) == "two"


def test_a_write_that_fails_after_the_backup_does_not_pile_up_backups(
    kind: str, pair: tuple[Path, Path, _Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    head, node, mesh = pair
    _write(node, kind, "changed on the node")
    _write(head, kind, "two")
    owner, method = (
        (TeamRegistry, "update_team") if kind == "team" else (AgentRegistry, "save_agent")
    )

    def broken(*_a: Any, **_k: Any) -> None:
        raise OSError("disk went away")

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, broken)
        for _ in range(3):
            assert not mesh.push()["ok"]
    assert _text(node, kind) == "changed on the node"
    assert len(_backups(node)) == 1
    assert mesh.push()["ok"] and _text(node, kind) == "two"
    assert len(_backups(node)) == 1


def test_a_row_the_origin_made_again_settles_instead_of_being_replaced_every_tick(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    """Deleted and re-created at home, the row has a new id there and the old one here,
    so its digest never matches. That must not read as an edit on every tick."""
    head, node, mesh = pair
    if kind == "team":
        teams = TeamRegistry(head)
        teams.delete_team(teams.get_team_by_name(NAME).id)  # type: ignore[union-attr]
    else:
        agents = AgentRegistry(head)
        agents.delete_agent(agents.get_agent_by_name(NAME).id)  # type: ignore[union-attr]
    _write(head, kind, "made again")
    for _ in range(4):
        assert mesh.push()["ok"]
    assert _text(node, kind) == "made again"
    assert _backups(node) == []


# -- rule 2: what still conflicts ---------------------------------------------------


def test_a_row_authored_on_the_node_is_kept(tmp_path: Path, kind: str) -> None:
    head, node = tmp_path / "head", tmp_path / "node"
    _write(head, kind, "the operator's")
    _write(node, kind, "the node's own")
    result = _Mesh(head, node).push()
    assert [row["code"] for row in result["conflicts"]] == [definitions.CONFLICT_OWN]
    assert _text(node, kind) == "the node's own" and _backups(node) == []


def test_another_devices_mirror_is_kept(kind: str, pair: tuple[Path, Path, _Mesh]) -> None:
    """Even from a sender carrying the claim: the recorded origin decides."""
    head, node, _mesh = pair
    _write(node, kind, "changed on the node")
    _write(head, kind, "two")
    result = _Mesh(head, node, as_device=OTHER).push()
    assert [row["code"] for row in result["conflicts"]] == [definitions.CONFLICT_OTHER_ORIGIN]
    assert _text(node, kind) == "changed on the node"


def test_a_row_made_again_on_the_node_is_the_nodes_own(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, node, mesh = pair
    if kind == "team":
        TeamRegistry(node).delete_team(_entry(node, kind)["id"])
    else:
        AgentRegistry(node).delete_agent(_entry(node, kind)["id"])
    _write(node, kind, "the node's own now")
    _write(head, kind, "two")
    result = mesh.push()
    assert [row["code"] for row in result["conflicts"]] == [definitions.CONFLICT_OWN]
    assert _text(node, kind) == "the node's own now"


def test_the_operators_device_never_takes_a_nodes_copy(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, node, _mesh = pair
    _write(node, kind, "changed on the node")
    row = definitions.local_bundle(node)[f"{kind}s"][0]
    summary = definitions.apply_bundle(
        head,
        {
            "kind": definitions.BUNDLE_KIND,
            "version": definitions.BUNDLE_VERSION,
            f"{kind}s": [row],
            # The node knows the key id it verifies against, so it could write it.
            definitions.AUTHORITY_KEY: OP_KEY,
        },
        origin_device=NODE,
    )
    assert summary["updated"] == [] and len(summary["conflicts"]) == 1
    assert _text(head, kind) == "one"


# -- rule 3: a stale record heals ---------------------------------------------------


def test_equal_text_heals_the_record_and_writes_no_row(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, node, mesh = pair
    _write(node, kind, "two")
    _write(head, kind, "two")
    rows = node / f"{kind}s"

    def written() -> dict[Path, int]:
        files = [*rows.rglob("*.yml"), *rows.rglob("*.md")]
        return {path: path.stat().st_mtime_ns for path in files}

    before = written()
    assert before
    bundle = definitions.local_bundle(head)

    # No claim: nothing is replaced, so nothing has to be allowed.
    summary = definitions.apply_bundle(node, bundle, origin_device=HEAD)

    assert [row["name"] for row in summary["unchanged"]] == [NAME]
    assert _entry(node, kind)["digest"] == definitions.digest_of(bundle[f"{kind}s"][0])
    assert before == written()
    assert _backups(node) == []
    # The next edit at home is an ordinary update again.
    _write(head, kind, "three")
    assert mesh.push()["superseded"] == [] and _text(node, kind) == "three"


def test_state_says_a_version_was_replaced_and_how_to_get_it_back(
    kind: str,
    pair: tuple[Path, Path, _Mesh],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from local_operator.network import cli as network_cli

    head, node, mesh = pair
    _write(node, kind, "changed on the node")
    _write(head, kind, "two")
    [kept] = mesh.push()["superseded"]

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(node))
    args = SimpleNamespace(definitions_command="state", json=False, peer=None, all=False)
    assert network_cli._cmd_definitions(args) == 0  # type: ignore[arg-type]
    out = capsys.readouterr().out
    assert "a different version here was replaced by that device's" in out
    assert f"{kind} op=revert backup_id={kept['backup_id']}" in out
    # Nothing is offered once the kept copy is gone.
    _backups(node)[0].unlink()
    assert network_cli._cmd_definitions(args) == 0  # type: ignore[arg-type]
    assert "op=revert" not in capsys.readouterr().out


# -- rule 4: a row is not offered back to its author --------------------------------


def test_the_cadence_never_offers_a_row_back_but_a_named_push_does(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, node, _mesh = pair
    _write(node, kind, "changed on the node")
    back = _Mesh(node, head, as_device=NODE)

    result = back.push(HEAD)
    assert result["code"] == "in_sync" and NAME in result["message"]
    assert back.bundles == [] and back.audited == []

    # A third device never sent it, so it is offered there as before.
    third = head.parent / "third"
    third.mkdir()
    assert _Mesh(node, third, as_device=NODE).push(OTHER)["ok"]
    assert _text(third, kind) == "changed on the node"

    named = back.push(HEAD, names={f"{k}s": [NAME] if k == kind else [] for k in ("agent", "team")})
    assert not named["ok"] and len(named["conflicts"]) == 1
    assert _text(head, kind) == "one"


# -- rule 6: older builds -----------------------------------------------------------


def test_an_older_sender_still_conflicts(kind: str, pair: tuple[Path, Path, _Mesh]) -> None:
    head, node, mesh = pair
    mesh.old_sender = True
    _write(node, kind, "changed on the node")
    _write(head, kind, "two")
    result = mesh.push()
    assert [row["code"] for row in result["conflicts"]] == [definitions.CONFLICT_EDITED]
    assert _text(node, kind) == "changed on the node" and _backups(node) == []


def test_an_older_receiver_is_sent_the_bundle_it_always_was(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, _node, mesh = pair
    mesh.old_receiver = True
    _write(head, kind, "two")
    assert mesh.push()["ok"]
    assert set(mesh.bundles[-1]) == {"kind", "version", "origin_device", "agents", "teams"}


# -- rules 9 and 10: said once, recorded once, and with something to do ------------


def _stuck_notices(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if NAME in r.getMessage()]


def test_a_stuck_row_is_said_once_and_recorded_once(
    tmp_path: Path, kind: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    head, node = tmp_path / "head", tmp_path / "node"
    _write(head, kind, "the operator's")
    row_id = _write(node, kind, "the node's own")
    caplog.set_level(logging.WARNING, logger=definitions.logger.name)
    monkeypatch.setattr(definitions, "active_peer_ids", lambda _root: frozenset({NODE}))
    mesh = _Mesh(head, node)

    for _ in range(5):
        assert not mesh.push()["ok"]
    # A restarted relay reads the record instead of saying it again.
    assert not _Mesh(head, node).push()["ok"]
    [said] = _stuck_notices(caplog)
    assert said in f"definitions: {definitions.refusal_lines(head)[0]}"
    assert len(mesh.audited) == 1 and mesh.audited[0]["conflicts"] == [NAME]

    # What the notice names clears it, and only then can it be said again.
    assert f"lop {kind}s delete --name {NAME}" in said and "cloud-node" in said
    if kind == "team":
        TeamRegistry(node).delete_team(row_id)
    else:
        AgentRegistry(node).delete_agent(row_id)
    assert mesh.push()["ok"]
    assert definitions.refusal_lines(head) == []
    assert _text(node, kind) == "the operator's"
    assert len(mesh.audited) == 2


@pytest.mark.parametrize(
    ("code", "why"),
    [
        (definitions.CONFLICT_OWN, "made there"),
        (definitions.CONFLICT_OTHER_ORIGIN, "from another device"),
        (definitions.CONFLICT_EDITED, "does not recognize this device as its operator's"),
    ],
)
def test_a_refused_create_says_which_case_it_is_and_what_ends_it(
    kind: str, code: str, why: str
) -> None:
    refusal = definitions.create_refusal(
        {"conflicts": [{"kind": kind, "name": "my writers", "reason": "internal", "code": code}]},
        peer_label="cloud-node",
    )
    assert "the session was not created" in refusal and why in refusal
    assert f"run `lop {kind}s delete --name 'my writers'` on cloud-node" in refusal


def test_a_row_refused_outright_is_never_answered_with_delete_it(kind: str) -> None:
    """Nothing on the peer is in the way, so removing its row could only lose work."""
    said = definitions.row_conflict_notice(
        {"kind": kind, "name": NAME, "reason": "its text is shaped like a credential"},
        peer_label="cloud-node",
    )
    assert "shaped like a credential" in said and "delete" not in said
    # An older peer that KEPT its own row says so without a code.
    kept = {"kind": kind, "name": NAME, "reason": "local edits", "local_id": "x"}
    assert "delete --name" in definitions.row_conflict_notice(kept, peer_label="cloud-node")
