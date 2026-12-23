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
import os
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


def _write(root: Path, kind: str, text: str, name: str = NAME) -> str:
    """Create or edit the row the way this device's own user would; its id."""
    root.mkdir(parents=True, exist_ok=True)
    if kind == "team":
        teams = TeamRegistry(root)
        row = teams.get_team_by_name(name)
        if row is None:
            return str(
                teams.create_team(TeamEditFields(name=name, manager="lead", instructions=text)).id
            )
        teams.update_team(row.id, TeamEditFields(instructions=text))
        return str(row.id)
    agents = AgentRegistry(root)
    agent = agents.get_agent_by_name(name)
    if agent is None:
        agent = agents.create_agent(_edit_fields(name=name, description="d", tags=["role"]))
    agents.set_agent_system_prompt(agent.id, text)
    return str(agent.id)


def _rename(root: Path, kind: str, name: str, *, row_id: str = "") -> None:
    """Rename this device's ``NAME`` row, and give it ``row_id`` when one is named."""
    registry: Any = TeamRegistry(root) if kind == "team" else AgentRegistry(root)
    get = registry.get_team_by_name if kind == "team" else registry.get_agent_by_name
    row = get(NAME)
    assert row is not None
    if not row_id:
        if kind == "team":
            registry.update_team(row.id, TeamEditFields(name=name))
        else:
            registry.update_agent(row.id, _edit_fields(name=name))
        return
    text = _text(root, kind)
    if kind == "team":
        registry.get_team(row.id)
        registry.delete_team(row.id)
        registry.save_team(row.model_copy(update={"id": row_id, "name": name}))
    else:
        registry.delete_agent(row.id)
        registry.save_agent(row.model_copy(update={"id": row_id, "name": name}))
    _write(root, kind, text, name)


def _delete(root: Path, kind: str, name: str = NAME) -> None:
    if kind == "team":
        teams = TeamRegistry(root)
        teams.delete_team(teams.get_team_by_name(name).id)  # type: ignore[union-attr]
    else:
        agents = AgentRegistry(root)
        agents.delete_agent(agents.get_agent_by_name(name).id)  # type: ignore[union-attr]


def _inbox(root: Path, state: str = "all") -> list[dict[str, Any]]:
    from local_operator.notifications.store import NotificationStore

    rows, _cursor = NotificationStore(root).list_items(state=state)
    return [row for row in rows if row["session_title"] == "lop network definitions"]


def _create_answer(head: Path, node: Path, kind: str, name: str = NAME) -> str:
    """What the node says to a create naming the row: ``""`` when it would run."""
    names: dict[str, Any] = {"agent_names": [], "team_names": [], f"{kind}_names": [name]}
    pins = definitions.create_pins(head, **names)
    assert pins
    return definitions.check_expected(node, pins, requester=HEAD, here="cloud-node")


def _text(root: Path, kind: str, name: str = NAME) -> str:
    if kind == "team":
        team = TeamRegistry(root).get_team_by_name(name)
        assert team is not None
        return str(team.instructions)
    agents = AgentRegistry(root)
    agent = agents.get_agent_by_name(name)
    assert agent is not None
    return agents.get_agent_system_prompt(agent.id) or ""


def _entry(root: Path, kind: str, name: str = NAME) -> dict[str, Any]:
    return dict(definitions.read_index(root)[f"{kind}s"].get(name) or {})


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
        self.rewrite: Callable[[dict[str, Any]], None] | None = None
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
        if self.rewrite is not None and frame["phase"] == "apply":
            self.rewrite(detail)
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
    _delete(head, kind)
    _write(head, kind, "made again")
    for _ in range(4):
        assert mesh.push()["ok"]
    assert _text(node, kind) == "made again"
    assert _backups(node) == []


# -- a row keeps its own id, and a record says only what is on disk ------------------


@pytest.mark.parametrize("respell", [str, str.upper], ids=["same-case", "other-case"])
def test_a_row_made_here_keeps_its_id_name_and_text(
    tmp_path: Path, kind: str, respell: Callable[[str], str]
) -> None:
    """A row arriving under an id this device already uses is installed beside it. The id
    is a directory name, so another letter case is the same id on most disks."""
    head, node = tmp_path / "head", tmp_path / "node"
    own_id = "ab12cd34"
    _write(node, kind, "made on the node")
    _rename(node, kind, "mine", row_id=own_id)
    _write(head, kind, "one")
    _rename(head, kind, NAME, row_id=respell(own_id))
    mesh = _Mesh(head, node)

    for text in ("one", "two", "three"):
        _write(head, kind, text)
        assert mesh.push()["ok"]
        assert _text(node, kind) == text
        assert _text(node, kind, "mine") == "made on the node"
    assert _entry(node, kind)["id"].casefold() != own_id
    assert (NAME in definitions.read_index(node)[f"{kind}s"]) and _backups(node) == []
    assert _create_answer(head, node, kind) == ""


def test_a_mirror_renamed_and_rewritten_here_keeps_its_text(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, node, mesh = pair
    _rename(node, kind, "mine")
    _write(node, kind, "rewritten on the node", "mine")
    for text in ("one", "two"):
        _write(head, kind, text)
        assert mesh.push()["ok"]
        assert _text(node, kind) == text
    assert _text(node, kind, "mine") == "rewritten on the node"


def test_a_rename_at_home_leaves_the_changed_copy_under_the_old_name(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, node, mesh = pair
    _write(node, kind, "changed on the node")
    _rename(head, kind, "authors")
    for text in ("two", "three"):
        _write(head, kind, text, "authors")
        assert mesh.push()["ok"]
        assert _text(node, kind, "authors") == text
    assert _text(node, kind) == "changed on the node"


def test_text_that_did_not_land_as_sent_is_kept_before_it_is_replaced(
    kind: str, pair: tuple[Path, Path, _Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record must not call other text "what the mirror wrote"."""
    head, node, mesh = pair
    owner: Any = TeamRegistry if kind == "team" else AgentRegistry
    method = "update_team" if kind == "team" else "set_agent_system_prompt"
    real = getattr(owner, method)

    def lands_differently(self: Any, row_id: str, value: Any) -> Any:
        other = "somebody else's text"
        return real(self, row_id, TeamEditFields(instructions=other) if kind == "team" else other)

    _write(head, kind, "two")
    with monkeypatch.context() as patch:
        patch.setattr(owner, method, lands_differently)
        mesh.push()
    assert _text(node, kind) == "somebody else's text"
    assert "held" not in _entry(node, kind)
    assert "changed on cloud-node" in _create_answer(head, node, kind)

    _write(head, kind, "three")
    assert [row["name"] for row in mesh.push()["superseded"]] == [NAME]
    assert _text(node, kind) == "three"
    assert "somebody else's text" in _backups(node)[0].read_text(encoding="utf-8")


@pytest.mark.parametrize("old_sender", [False, True])
@pytest.mark.parametrize("how", ["made-again", "renamed-and-edited"])
def test_a_create_runs_after_the_row_was_made_again_or_renamed_at_home(
    kind: str, pair: tuple[Path, Path, _Mesh], how: str, old_sender: bool
) -> None:
    """Pushes said ``applied`` while every create was refused for good."""
    head, node, mesh = pair
    mesh.old_sender = old_sender
    name = NAME
    if how == "made-again":
        _delete(head, kind)
    else:
        name = "authors"
        _rename(head, kind, name)
    _write(head, kind, "two", name)

    names = {f"{k}s": [name] if k == kind else [] for k in ("agent", "team")}
    for _ in range(3):
        pushed = mesh.push(names=names)
        assert pushed["ok"] and definitions.create_refusal(pushed, peer_label="cloud-node") == ""
        assert _create_answer(head, node, kind, name) == ""
    assert _text(node, kind, name) == "two"

    # Agreeing is about the text on disk: once that changes here the create stops again.
    _write(node, kind, "changed on the node", name)
    assert "changed on cloud-node" in _create_answer(head, node, kind, name)


def test_a_refused_create_and_the_state_command_name_the_cause_and_the_fix(
    kind: str,
    pair: tuple[Path, Path, _Mesh],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from local_operator.network import cli as network_cli

    head, node, mesh = pair
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(node))
    args: Any = SimpleNamespace(definitions_command="state", json=False, peer=None, all=False)
    delete = f"run `lop {kind}s delete --name {NAME}` "

    _write(head, kind, "two")
    assert "does not have your latest version yet" in _create_answer(head, node, kind)
    assert network_cli._cmd_definitions(args) == 0
    assert "changed here" not in capsys.readouterr().out

    _write(node, kind, "changed on the node")
    refused = _create_answer(head, node, kind)
    assert "The next sync replaces it" in refused and f"{delete}on cloud-node" in refused
    assert "this device" not in refused
    assert network_cli._cmd_definitions(args) == 0
    out = capsys.readouterr().out
    assert "this copy changed here after the last sync" in out and f"{delete}here" in out

    names: dict[str, Any] = {"agent_names": [], "team_names": [], f"{kind}_names": [NAME]}
    pins = definitions.create_pins(head, **names)
    other = definitions.check_expected(node, pins, requester=OTHER, here="cloud-node")
    assert "from another device" in other and f"{delete}on cloud-node" in other
    _delete(node, kind)
    assert "The next sync installs it" in _create_answer(head, node, kind)
    _write(node, kind, "the node's own")
    index = definitions.read_index(node)
    index[f"{kind}s"].pop(NAME)
    definitions.write_index(node, index)
    assert f"to use yours, {delete}on cloud-node" in _create_answer(head, node, kind)
    assert mesh.push()["conflicts"][0]["code"] == definitions.CONFLICT_OWN


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_a_kept_version_stays_readable_by_this_user_only(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, node, mesh = pair
    _write(node, kind, "changed on the node")
    for text in ("two", "three"):  # the second push updates the backup in place
        _write(head, kind, text)
        assert mesh.push()["ok"]
        [backup] = _backups(node)
        assert backup.stat().st_mode & 0o777 == 0o600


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
    # The claim is needed although nothing is replaced: it decides the NEXT update.
    bundle = {**definitions.local_bundle(head), definitions.AUTHORITY_KEY: OP_KEY}

    summary = definitions.apply_bundle(node, bundle, origin_device=HEAD)

    assert [row["name"] for row in summary["unchanged"]] == [NAME]
    assert _entry(node, kind)["digest"] == definitions.digest_of(bundle[f"{kind}s"][0])
    assert before == written()
    assert _backups(node) == []
    # The next edit at home is an ordinary update again.
    _write(head, kind, "three")
    assert mesh.push()["superseded"] == [] and _text(node, kind) == "three"


def _row_on(root: Path, kind: str) -> dict[str, Any]:
    read = definitions._read_teams if kind == "team" else definitions._read_agents  # noqa: SLF001
    [row] = [row for row in read(root) if row["name"] == NAME]
    return row


@pytest.mark.parametrize("claim", ["", OP_KEY])
@pytest.mark.parametrize("how", ["edited", "made-again"])
def test_sending_the_same_text_first_does_not_make_a_local_row_replaceable(
    kind: str, pair: tuple[Path, Path, _Mesh], how: str, claim: str
) -> None:
    """The other device already holds this row's exact text, sends it, then sends new
    text. Only the operator's device may correct the record, and only for the same row."""
    _head, node, _mesh = pair
    if how == "made-again":
        _delete(node, kind)
    _write(node, kind, "written here")
    before = _entry(node, kind)
    same = _row_on(node, kind)
    newer = {**same, ("instructions" if kind == "team" else "system_prompt"): "newer"}

    def send(row: dict[str, Any]) -> dict[str, Any]:
        bundle: dict[str, Any] = {
            "kind": definitions.BUNDLE_KIND,
            "version": definitions.BUNDLE_VERSION,
            f"{kind}s": [row],
        }
        if claim:
            bundle[definitions.AUTHORITY_KEY] = claim
        return definitions.apply_bundle(node, bundle, origin_device=HEAD)

    healed = bool(claim) and how == "edited"
    assert [row["name"] for row in send(same)["unchanged"]] == [NAME]
    assert (_entry(node, kind) == before) is not healed
    answer = send(newer)
    if healed:
        assert _text(node, kind) == "newer"
        return
    assert answer["updated"] == [] and len(answer["conflicts"]) == 1
    assert _text(node, kind) == "written here"


def test_an_untouched_mirror_follows_an_older_sender_as_before(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, node, mesh = pair
    mesh.old_sender = True
    for text in ("two", "three"):
        _write(head, kind, text)
        assert mesh.push()["ok"] and _text(node, kind) == text
        assert mesh.push()["ok"]
    assert _backups(node) == []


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

    # And once in the inbox, on the operator's device.
    [item] = _inbox(head)
    assert item["title"] == f"cloud-node can't use your latest {kind} {NAME}"
    assert item["body_md"] == (
        "New sessions on `cloud-node` that use it can't start until this is fixed.\n\n"
        f"- `{NAME}` ({kind}): `cloud-node` has its own version. To use yours, run "
        f"`lop {kind}s delete --name {NAME}` on `cloud-node`. That deletes its version."
    )
    assert item["revision"] == 1 and _inbox(node) == []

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
    assert _inbox(head, "unread") == []

    _delete(node, kind)
    _write(node, kind, "the node's own again")
    _write(head, kind, "the operator's, newer")
    for _ in range(3):
        assert not mesh.push()["ok"]
    assert _inbox(head, "unread") == [] and len(_stuck_notices(caplog)) == 2
    _an_hour_later(head)
    for _ in range(3):
        assert not _Mesh(head, node).push()["ok"]
    assert len(_inbox(head, "unread")) == 1 and len(_stuck_notices(caplog)) == 2


def _an_hour_later(root: Path) -> None:
    index = definitions.read_index(root)
    index[definitions.REFUSALS_TOLD_KEY][NODE] -= definitions.NEW_ITEM_INTERVAL_S
    definitions.write_index(root, index)


def test_a_reason_that_keeps_changing_updates_one_item(
    tmp_path: Path, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    head, node = tmp_path / "head", tmp_path / "node"
    _write(head, kind, "the operator's")
    _write(node, kind, "the node's own")
    caplog.set_level(logging.WARNING, logger=definitions.logger.name)
    mesh = _Mesh(head, node)
    codes = iter(["new-word", "newer-word", "newest-word", definitions.CONFLICT_BACKUP_FAILED])

    def reworded(detail: dict[str, Any]) -> None:
        detail["conflicts"] = [{"kind": kind, "name": NAME, "code": next(codes)}]

    mesh.rewrite = reworded
    for _ in range(3):
        mesh.push()
    # Words this build does not know are one and the same to it.
    [item] = _inbox(head)
    assert item["revision"] == 1 and len(_stuck_notices(caplog)) == 1
    mesh.push()
    [updated] = _inbox(head)
    assert updated["id"] == item["id"] and "couldn't save it" in updated["body_md"]


def test_names_are_shown_as_they_are_spelled(kind: str) -> None:
    from local_operator.network import definitions_inbox

    row = {"kind": kind, "name": "[a](https://x.test) `b`", "code": definitions.CONFLICT_OWN}
    _title, body = definitions_inbox.notice([row], peer_label="**box**\n# one")
    assert "New sessions on `**box** # one` that" in body
    assert f"- `` [a](https://x.test) `b` `` ({kind}):" in body
    assert f"`` lop {kind}s delete --name '[a](https://x.test) `b`' ``" in body


def test_a_backup_id_from_a_peer_is_bounded_like_the_rest(
    kind: str, pair: tuple[Path, Path, _Mesh]
) -> None:
    head, _node, mesh = pair

    def loud(detail: dict[str, Any]) -> None:
        detail["superseded"] = [
            {"kind": kind, "name": NAME, "backup_id": "20260101-ab\x1b[2J\n" + "x" * 5000},
            {"kind": kind, "name": "never-sent", "backup_id": "1"},
        ]

    mesh.rewrite = loud
    _write(head, kind, "two")
    [kept] = mesh.push()["superseded"]
    assert kept["name"] == NAME and kept["backup_id"].startswith("20260101-ab")
    assert kept["backup_id"].isprintable()
    assert len(kept["backup_id"]) <= definitions.MAX_PEER_TEXT_CHARS


def test_rows_stuck_in_one_pass_share_one_item(tmp_path: Path, kind: str) -> None:
    head, node = tmp_path / "head", tmp_path / "node"
    names = [f"row-{n}" for n in range(3)]
    for name in names:
        _write(head, kind, "the operator's", name)
        _write(node, kind, "the node's own", name)
    mesh = _Mesh(head, node)
    for _ in range(3):
        mesh.push()
    [item] = _inbox(head)
    assert item["title"] == f"cloud-node can't use your latest 3 {kind}s"
    assert all(f"--name {name}`" in item["body_md"] for name in names)

    # A row that gets stuck later is news of its own, but not within the hour; the first
    # item is left as it was, and the state command lists the row at once.
    _write(head, kind, "the operator's", "late")
    _write(node, kind, "the node's own", "late")
    mesh.push()
    assert len(_inbox(head)) == 1
    assert f"{kind}:late" in definitions.read_index(head)[definitions.PEER_REFUSALS_KEY][NODE]
    _an_hour_later(head)
    mesh.push()
    assert sorted(row["title"] for row in _inbox(head, "unread")) == [
        f"cloud-node can't use your latest 3 {kind}s",
        f"cloud-node can't use your latest {kind} late",
    ]
    # The shared item goes when the last of its rows does.
    for name in names:
        assert len(_inbox(head, "unread")) == 2
        _delete(node, kind, name)
        mesh.push()
    assert [row["title"] for row in _inbox(head, "unread")] == [
        f"cloud-node can't use your latest {kind} late"
    ]


def test_a_dismissed_item_stays_dismissed_while_the_row_is_stuck(tmp_path: Path, kind: str) -> None:
    from local_operator.notifications.store import NotificationStore

    head, node = tmp_path / "head", tmp_path / "node"
    _write(head, kind, "the operator's")
    _write(node, kind, "the node's own")
    _Mesh(head, node).push()
    [item] = _inbox(head)
    NotificationStore(head).apply("dismiss", ids=[(item["id"], item["revision"])])
    for text in ("edited", "edited again"):
        _write(head, kind, text)
        _Mesh(head, node).push()
    assert len(_inbox(head, "dismissed")) == 1 and _inbox(head) == []


def test_an_item_that_could_not_be_written_is_tried_again(
    tmp_path: Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.notifications.store import NotificationStore

    def busy(*_a: Any, **_k: Any) -> None:
        raise OSError("the store is busy")

    head, node = tmp_path / "head", tmp_path / "node"
    _write(head, kind, "the operator's")
    _write(node, kind, "the node's own")
    mesh = _Mesh(head, node)
    with monkeypatch.context() as patch:
        patch.setattr(NotificationStore, "notify", busy)
        assert mesh.push()["code"] == "conflict"
    assert _inbox(head) == []
    mesh.push()
    assert len(_inbox(head)) == 1


@pytest.mark.skipif(
    os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs a directory this user cannot write",
)
def test_a_write_that_keeps_failing_is_recorded_and_said_once(
    kind: str, pair: tuple[Path, Path, _Mesh], caplog: pytest.LogCaptureFixture
) -> None:
    """The error quotes a new temporary file on every retry."""
    head, node, mesh = pair
    caplog.set_level(logging.WARNING, logger=definitions.logger.name)
    folder = node / f"{kind}s"
    closed = [folder, folder / _entry(node, kind)["id"]]
    _write(head, kind, "two")
    before = len(mesh.audited)
    for path in closed:
        path.chmod(0o500)
    try:
        for _ in range(5):
            result = mesh.push()
            [refused] = result["refused"]
            assert refused["code"] == definitions.REFUSED_WRITE_FAILED
            assert refused["reason"] == "it could not be saved there: Permission denied"
    finally:
        for path in closed:
            path.chmod(0o700)
    assert _text(node, kind) == "one"
    assert len(mesh.audited) == before + 1
    assert len(_stuck_notices(caplog)) == 1 and "delete" not in _stuck_notices(caplog)[0]
    [item] = _inbox(head)
    assert "couldn't save it" in item["body_md"] and "delete" not in item["body_md"]

    assert mesh.push()["ok"] and _text(node, kind) == "two"
    assert _inbox(head, "unread") == []


def test_an_older_peers_changing_reason_is_still_one_refusal(
    tmp_path: Path, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    """It sends no code, and quotes a temporary file name in the reason."""
    caplog.set_level(logging.WARNING, logger=definitions.logger.name)
    head, node = tmp_path / "head", tmp_path / "node"
    _write(head, kind, "the operator's")
    _write(node, kind, "the node's own")
    mesh = _Mesh(head, node)
    turns = iter(range(100))

    def older(detail: dict[str, Any]) -> None:
        detail["refused"] = [
            {"kind": kind, "name": NAME, "reason": f"cannot write .row.{next(turns)}.tmp"}
        ]
        detail["conflicts"] = []

    mesh.rewrite = older
    for _ in range(4):
        assert not mesh.push()["ok"]
    assert len(_stuck_notices(caplog)) == 1 and len(_inbox(head)) == 1


def test_only_what_was_offered_is_kept_from_an_answer(
    tmp_path: Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answer is another device's text and lands in this one's record and inbox."""
    head, node = tmp_path / "head", tmp_path / "node"
    _write(head, kind, "the operator's")
    _write(head, kind, "the operator's", "second")
    for name in (NAME, "second"):
        _write(node, kind, "the node's own", name)
    mesh = _Mesh(head, node)

    def loud(detail: dict[str, Any]) -> None:
        reason = "line one\nline two\x1b[2J\u202e " + "x" * 5000
        rows = [{"kind": kind, "name": f"never-{n}", "reason": reason} for n in range(400)]
        rows += [{"kind": kind, "name": n, "reason": reason} for n in (NAME, NAME, "second")]
        detail["refused"] = [*rows, "not a row"]
        detail["conflicts"] = []

    mesh.rewrite = loud
    refused = mesh.push()["refused"]
    assert [row["name"] for row in refused] == ["second", NAME]
    [kept] = [
        row
        for key, row in definitions.read_index(head)[definitions.PEER_REFUSALS_KEY][NODE].items()
        if key == f"{kind}:{NAME}"
    ]
    assert kept["reason"].startswith("line one line two")
    assert len(kept["reason"]) <= definitions.MAX_PEER_TEXT_CHARS and kept["reason"].isprintable()
    assert "never-" not in str(_inbox(head)) and "line one" not in str(_inbox(head))

    monkeypatch.setattr(definitions, "MAX_ANSWERED_ROWS", 1)
    assert len(mesh.push()["refused"]) == 1


@pytest.mark.parametrize(
    ("code", "why"),
    [
        (definitions.CONFLICT_OWN, "made there"),
        (definitions.CONFLICT_OTHER_ORIGIN, "from another device"),
        (definitions.CONFLICT_EDITED, "could not confirm this device as its operator's"),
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
