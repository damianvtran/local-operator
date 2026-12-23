"""A moved session keeps working through edits to its team, and says why when it can't.

The operator edits a team on their own device and the definitions sync carries
the edit to the device a conversation moved to. The binding check there refused
every such edit to a role's text or roster for any session holding ``mesh.json``,
and the refusal was RAISED while the conversation was being opened. So the first
edit after a move left it unopenable: no message route worked, ``/team`` (the
refusal's own remedy) could not be reached, and moving it back was refused too.

Two temporary config roots stand in for the two devices. Definitions travel
through the real bundle, and the arrival through the real offer and check.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.harness import wake as wake_module
from local_operator.harness.types import CustomMessage
from local_operator.harness.wake_types import WakeSchedule
from local_operator.monitors.spec import MonitorSpec
from local_operator.network import definitions, identity, move_team, store
from local_operator.network.move_team import KEY, LOCAL_BINDING_NAME
from local_operator.network.sync import NEVER_COPIED
from local_operator.network.types import MemberRecord, NetworkRecord
from local_operator.resume import bind_session_attachment, read_session_attachment
from local_operator.session.errors import AttachmentUnavailable
from local_operator.session.placement import (
    MeshStamp,
    SessionPlacement,
    write_stamp_into,
)
from local_operator.session.runtime.server import RuntimeServer
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from tests.unit.network.test_move_parity import _role, _session_with_stored_attachment

TEAM = "travelling"
SID = "0000000000a1"


class Devices(NamedTuple):
    source: Path
    here: Path
    source_id: str
    here_id: str
    network: str

    @property
    def directory(self) -> Path:
        return self.here / "sessions" / SID

    def sync(self) -> None:
        definitions.apply_bundle(
            self.here, definitions.local_bundle(self.source), origin_device=self.source_id
        )


def _agent_id(root: Path, name: str) -> str:
    row = AgentRegistry(root).get_agent_by_name(name)
    assert row is not None
    return row.id


def _tags(root: Path, name: str, *tags: str) -> None:
    AgentRegistry(root).update_agent(
        _agent_id(root, name), AgentEditFields.model_validate({"tags": ["role", *tags]})
    )


def _prose(root: Path, name: str) -> None:
    AgentRegistry(root).set_agent_system_prompt(_agent_id(root, name), f"Rewritten {name} text.")


def _edit_team(root: Path, **fields: Any) -> None:
    team = TeamRegistry(root).get_team_by_name(TEAM)
    assert team is not None
    TeamRegistry(root).update_team(team.id, TeamEditFields(**fields))


@pytest.fixture
def devices(tmp_path: Path) -> Devices:
    source, here = tmp_path / "source", tmp_path / "here"
    author, owner = identity.mint(source), identity.mint(here)
    network = NetworkRecord(
        network_id=store.new_network_id(),
        name="synthetic",
        self_device_id=owner.device_id,
        members=[
            MemberRecord(device_id=device.device_id, public_key=device.public_key)
            for device in (owner, author)
        ],
    )
    store.save(network, here)
    for name in ("lead", "coder", "reviewer", "designer"):
        _role(AgentRegistry(source), name, f"Original {name} text.")
    _tags(source, "lead", "tools:read,bash,todo", "delegate:yes")
    _tags(source, "reviewer", "tools:read,grep")
    TeamRegistry(source).create_team(
        TeamEditFields(
            name=TEAM,
            manager="lead",
            members=[TeamMember(role="coder"), TeamMember(role="reviewer")],
        )
    )
    result = Devices(source, here, author.device_id, owner.device_id, network.network_id)
    result.sync()
    return result


def _open(root: Path) -> tuple[Any, Any]:
    stored = read_session_attachment(root / "sessions" / SID)
    return _session_with_stored_attachment(
        root,
        team=stored.team if stored else "",
        agent=stored.agent if stored else "",
        session_id=SID,
        scoped_profiles=True,
    )


async def _answer_once(root: Path, *, attach: bool = False) -> None:
    session, _ = _open(root)
    if attach:
        session.attach_team(TeamRegistry(root).get_team_by_name(TEAM))
    await session.prompt("a turn")
    await session.dispose()


def _stamp(devices: Devices, kind: str, **origin: Any) -> None:
    write_stamp_into(
        devices.directory,
        MeshStamp(
            session_id=SID,
            network_id=devices.network,
            home_device=devices.here_id,
            placement=SessionPlacement(
                mode="peer", network_id=devices.network, home_device=devices.here_id
            ),
            origin={"kind": kind, "source_device": devices.source_id, **origin},
        ),
    )


async def _move(devices: Devices) -> None:
    """The conversation arrives with exactly what a promote leaves beside it."""
    await _answer_once(devices.source, attach=True)
    source = devices.source / "sessions" / SID
    offer = move_team.source_offer(devices.source, source, supported=True)
    shutil.copytree(source, devices.directory, ignore=shutil.ignore_patterns(*NEVER_COPIED))
    checked = move_team.check_arrival(devices.here, devices.directory, offer)
    assert checked is not None and "explicit_local" not in checked
    _stamp(devices, "moved", source_session_id=SID, **{KEY: checked})


def _create_for_peer(devices: Devices) -> None:
    devices.directory.mkdir(parents=True)
    _stamp(devices, "user", source_session_id="")
    assert bind_session_attachment(devices.directory, team=TEAM, agent="", root=devices.here)


def _binding(directory: Path) -> dict[str, Any]:
    return json.loads((directory / LOCAL_BINDING_NAME).read_text("utf-8"))[KEY]


async def _send(session: Any, tmp_path: Path) -> None:
    """The ``--send`` route: the runtime's own prompt admission."""
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    await RuntimeServer(handle)._dispatch(
        "prompt",
        {"op": "prompt", "text": "go", "command_id": str(uuid.uuid4()), "wait_complete": True},
    )


async def _mailbox(session: Any, stream: Any, tmp_path: Path) -> None:
    """The mailbox route: a peer message that wakes the session."""
    from tests.unit.session.test_session import wait_for

    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    before = len(stream.requests)
    await handle.receive_peer_message("peer opening", mode="mailbox", wake=True)
    await wait_for(lambda: len(stream.requests) > before and not session.is_streaming)


async def _assert_works(devices: Devices, tmp_path: Path) -> None:
    session, stream = _open(devices.here)
    try:
        assert session.active_team_name == TEAM, session.attachment_restore_notice
        await _send(session, tmp_path)
        await _mailbox(session, stream, tmp_path)
        assert len(stream.requests) >= 2
    finally:
        await session.dispose()


async def _assert_held(
    devices: Devices, tmp_path: Path, *reasons: str, arrived: bool = True
) -> None:
    """It opens for reading; neither route runs a turn, and both say the same thing."""
    before = (
        (devices.directory / LOCAL_BINDING_NAME).read_bytes()
        if (devices.directory / LOCAL_BINDING_NAME).exists()
        else None
    )
    session, stream = _open(devices.here)
    try:
        assert session.active_team is None
        assert session.attachment_restore_notice
        for route in (_send(session, tmp_path), _mailbox(session, stream, tmp_path)):
            with pytest.raises(AttachmentUnavailable) as refused:
                await route
            for reason in reasons:
                assert reason in str(refused.value)
        if arrived:  # Nor does an opener that skips both, such as a wake.
            with pytest.raises(AttachmentUnavailable):
                await session.prompt("a direct turn")
        assert stream.requests == []
    finally:
        await session.dispose()
    after = (
        (devices.directory / LOCAL_BINDING_NAME).read_bytes()
        if (devices.directory / LOCAL_BINDING_NAME).exists()
        else None
    )
    assert after == before, "a refusal must not rewrite the recorded limits"


FOLLOWED: dict[str, Callable[[Path], None]] = {
    "manager-text": lambda root: _prose(root, "lead"),
    "member-text": lambda root: _prose(root, "coder"),
    "team-brief": lambda root: _edit_team(root, instructions="Rewritten brief."),
    "narrower-tools": lambda root: _tags(root, "reviewer", "tools:read"),
    "removed-role": lambda root: _edit_team(root, members=[TeamMember(role="coder")]),
    "role-effort": lambda root: _tags(root, "coder", "effort:hi"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("opened_here", [False, True], ids=["unopened", "opened"])
@pytest.mark.parametrize("edit", list(FOLLOWED))
async def test_a_moved_session_follows_a_synced_edit_that_widens_nothing(
    devices: Devices, tmp_path: Path, edit: str, opened_here: bool
) -> None:
    await _move(devices)
    if opened_here:
        await _answer_once(devices.here)
    FOLLOWED[edit](devices.source)
    devices.sync()

    await _assert_works(devices, tmp_path)

    binding = _binding(devices.directory)
    assert binding["explicit_local"] is False, "following is not a local choice"
    if edit == "role-effort":
        return  # The recorded effort stays in force, so the revision offered differs.
    # The binding was re-recorded, so the conversation can also move on.
    assert move_team.source_offer(devices.here, devices.directory, supported=True) is not None


WIDENED: dict[str, tuple[Callable[[Path], None], str]] = {
    "member-tools": (
        lambda root: _tags(root, "reviewer", "tools:read,grep,bash"),
        "role 'reviewer' gained tool pins: bash",
    ),
    "manager-tools": (
        lambda root: _tags(root, "lead", "tools:read,bash,todo,edit", "delegate:yes"),
        "role 'lead' gained tool pins: edit",
    ),
    "unrestricted": (lambda root: _tags(root, "reviewer"), "role 'reviewer'"),
    "delegation": (
        lambda root: _tags(root, "reviewer", "tools:read,grep", "delegate:yes"),
        "role 'reviewer'",
    ),
    "added-role": (
        lambda root: _edit_team(
            root, members=[TeamMember(role=name) for name in ("coder", "reviewer", "designer")]
        ),
        "roles added to the roster: designer",
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("opened_here", [False, True], ids=["unopened", "opened"])
@pytest.mark.parametrize("edit", list(WIDENED))
async def test_a_synced_edit_that_widens_a_moved_session_is_held_with_its_reason(
    devices: Devices, tmp_path: Path, edit: str, opened_here: bool
) -> None:
    await _move(devices)
    if opened_here:
        await _answer_once(devices.here)
    apply, reason = WIDENED[edit]
    apply(devices.source)
    devices.sync()

    await _assert_held(devices, tmp_path, reason, f"run /team {TEAM} in this session")


@pytest.mark.asyncio
async def test_the_named_step_cures_a_held_session_and_it_follows_from_then_on(
    devices: Devices, tmp_path: Path
) -> None:
    """``/team`` in a moved session used to be undone by the next edit to a role's text."""
    await _move(devices)
    WIDENED["added-role"][0](devices.source)
    devices.sync()
    session, _ = _open(devices.here)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    result = await handle.run_slash_authoritative("team", TEAM, locality="local")
    assert result["data"]["type"] == "team_attached"
    await _send(session, tmp_path)
    await session.dispose()

    _prose(devices.source, "lead")
    devices.sync()
    await _assert_works(devices, tmp_path)


def _undo(devices: Devices) -> None:
    _tags(devices.source, "reviewer", "tools:read,grep")
    devices.sync()


def _widen(devices: Devices, *tools: str) -> None:
    _tags(devices.source, "reviewer", f"tools:{','.join(('read', 'grep', *tools))}")
    devices.sync()


def _times_recorded(devices: Devices, text: str) -> int:
    """How many delivered rows carry ``text`` (the armed schedule's own row is not one)."""
    rows = (devices.directory / "transcript.jsonl").read_text("utf-8").splitlines()
    return sum('"kind":"custom"' in row and text in row for row in rows)


def _turns(stream: Any) -> int:
    """Requests that ran a turn; naming the conversation asks the model separately."""
    return sum(not request.isolated for request in stream.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["send", "mailbox"])
@pytest.mark.parametrize("arrived", [True, False], ids=["moved", "created-for-peer"])
async def test_undoing_the_edit_releases_a_held_session_that_is_still_running(
    devices: Devices, tmp_path: Path, arrived: bool, route: str
) -> None:
    """The next message re-reads the team. It never lets a widening edit through."""
    await _move(devices) if arrived else _create_for_peer(devices)
    _widen(devices, "bash")
    session, stream = _open(devices.here)

    async def deliver() -> None:
        if route == "send":
            await _send(session, tmp_path)
        else:
            await _mailbox(session, stream, tmp_path)

    async def refused_for(tool: str) -> None:
        with pytest.raises(AttachmentUnavailable, match=f"gained tool pins: {tool};"):
            await deliver()
        assert session.active_team is None and stream.requests == []

    try:
        await refused_for("bash")
        await refused_for("bash")
        # A different widening is compared too, and is still a widening.
        _widen(devices, "edit")
        await refused_for("edit")

        _undo(devices)
        await deliver()
        assert session.active_team_name == TEAM
        assert _turns(stream) == 1
        assert not session.attachment_restore_notice and not session.attachment_refusal_detail
        assert _binding(devices.directory)["delegation"]["roles"]["reviewer"]["pins"] == [
            "grep",
            "read",
        ]
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_team_that_arrives_late_reaches_a_running_session_created_for_a_peer(
    devices: Devices, tmp_path: Path
) -> None:
    """The refusal says to wait for the sync and try again, so trying again must work."""
    _create_for_peer(devices)
    team = TeamRegistry(devices.here).get_team_by_name(TEAM)
    assert team is not None
    held_back = tmp_path / "held-back"
    shutil.move(devices.here / "teams" / team.id, held_back)
    session, _ = _open(devices.here)
    try:
        with pytest.raises(AttachmentUnavailable):
            await _send(session, tmp_path)
        shutil.move(held_back, devices.here / "teams" / team.id)
        await _send(session, tmp_path)
        assert session.active_team_name == TEAM
    finally:
        await session.dispose()


def _wake(wake_id: str, text: str, *, every_ms: int | None = None, ago_ms: int) -> WakeSchedule:
    now = int(time.time() * 1000)
    return WakeSchedule(
        id=wake_id,
        message=text,
        next_due_at=now - ago_ms,
        every_ms=every_ms,
        created_at=now - ago_ms,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("restarted", [False, True], ids=["same-process", "restarted"])
@pytest.mark.parametrize("every_ms", [None, 60_000], ids=["once", "repeating"])
async def test_a_wake_due_while_held_runs_once_after_the_hold(
    devices: Devices,
    monkeypatch: pytest.MonkeyPatch,
    every_ms: int | None,
    restarted: bool,
) -> None:
    from local_operator.session import session as session_module
    from tests.unit.session.test_session import wait_for

    monkeypatch.setattr(wake_module, "SUSPENDED_RECHECK_MS", 30)
    monkeypatch.setattr(wake_module, "LOAD_GRACE_MS", 30)
    monkeypatch.setattr(session_module, "LOAD_GRACE_MS", 30)
    await _move(devices)
    _widen(devices, "bash")
    session, stream = _open(devices.here)
    text = "check the synthetic build"
    try:
        # Five minutes late: a repeating wake has missed several occurrences.
        await session._wake.update([_wake("w1", text, every_ms=every_ms, ago_ms=300_000)])
        await asyncio.sleep(0.3)  # Several re-checks.
        assert stream.requests == [] and _times_recorded(devices, text) == 0
        assert [row.id for row in session._wake.schedules] == ["w1"]
        assert session._wake.schedules[0].fired_count == 0
        if restarted:
            await session.dispose()
            session, stream = _open(devices.here)
            await session.async_init()
            await asyncio.sleep(0.3)
            assert stream.requests == [] and _times_recorded(devices, text) == 0

        _undo(devices)
        # No message is needed: the wake asks again by itself.
        await wait_for(lambda: _turns(stream) == 1 and not session.is_streaming)
        await asyncio.sleep(0.3)
        await session._wake.pump()
        assert _turns(stream) == 1
        assert _times_recorded(devices, text) == 1
        assert session.active_team_name == TEAM
        assert [row.fired_count for row in session._wake.schedules] == ([1] if every_ms else [])
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_catchup_due_at_grace_while_held_runs_once_after_the_hold(
    devices: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The restart's fold is not spent on a turn the hold refuses."""
    from local_operator.session import session as session_module
    from tests.unit.session.test_session import wait_for

    monkeypatch.setattr(wake_module, "SUSPENDED_RECHECK_MS", 30)
    monkeypatch.setattr(wake_module, "LOAD_GRACE_MS", 40)
    monkeypatch.setattr(session_module, "LOAD_GRACE_MS", 40)
    await _move(devices)
    _widen(devices, "bash")
    text = "the alarm from before the restart"
    session, _ = _open(devices.here)
    try:
        await session._wake.update([_wake("w1", text, ago_ms=300_000)])
    finally:
        await session.dispose()

    session, stream = _open(devices.here)
    try:
        await session.async_init()
        # Held past the grace deadline: the fold is due and no turn may run.
        await asyncio.sleep(0.5)
        assert _turns(stream) == 0 and _times_recorded(devices, text) == 0
        _undo(devices)
        await wait_for(lambda: _turns(stream) == 1 and not session.is_streaming)
        await asyncio.sleep(0.3)
        await session._wake.pump()
        assert _turns(stream) == 1
        assert _times_recorded(devices, text) == 1
        assert session.active_team_name == TEAM
        assert [row.id for row in session._wake.schedules] == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_monitor_does_not_check_while_held_and_reports_the_change_once(
    devices: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.session.test_session import wait_for

    await _move(devices)
    output, checks = "state one", 0

    async def check(_spec: MonitorSpec) -> Any:
        nonlocal checks
        checks += 1
        return {"text": output}

    def watched() -> tuple[Any, Any]:
        session, stream = _open(devices.here)
        monkeypatch.setattr(session._monitors, "_check_runner", check)
        monkeypatch.setattr(session._monitors, "_classify", None)
        return session, stream

    later = int(time.time() * 1000)
    spec = MonitorSpec(id="m1", name="synthetic", tool="bash", arguments={}, every_ms=60_000)
    session, _ = watched()
    await session._monitors.update([spec])
    await session._monitors.pump(later := later + 100_000)
    await wait_for(lambda: checks == 1 and not session._monitors._inflight)
    await session.dispose()

    _widen(devices, "bash")
    output = "state two"
    session, stream = watched()
    try:
        for _ in range(3):
            assert await session._monitors.pump(later := later + 100_000) == 0
        assert checks == 1 and stream.requests == []

        _undo(devices)
        assert await session._monitors.pump(later + 100_000) == 1
        await wait_for(lambda: _turns(stream) == 1 and not session.is_streaming)
        assert checks == 2
        assert "state two" in (devices.directory / "transcript.jsonl").read_text("utf-8")
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_delivery_that_cannot_stay_armed_is_kept_for_the_next_turn(
    devices: Devices, tmp_path: Path
) -> None:
    """An answered card or a finished job has no schedule to leave due."""
    await _move(devices)
    _widen(devices, "bash")
    session, stream = _open(devices.here)
    try:
        text = "the synthetic job finished"
        row = CustomMessage(
            custom_type="monitor_prompt", attribution="user", details={"text": text}
        )
        await session._prompt_messages([row], opener="job_result")
        assert stream.requests == [] and _times_recorded(devices, text) == 1
        _undo(devices)
        await _send(session, tmp_path)
        assert _turns(stream) == 1
        assert [str(r).count(text) for r in stream.requests if not r.isolated] == [1]
        assert _times_recorded(devices, text) == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", list(FOLLOWED))
async def test_a_refused_move_names_the_step_that_unblocks_it(devices: Devices, edit: str) -> None:
    """A move offers the recorded revision exactly, so say when opening is enough."""
    await _move(devices)
    FOLLOWED[edit](devices.source)
    devices.sync()
    before = (devices.directory / "mesh.json").read_bytes()
    try:
        move_team.source_offer(devices.here, devices.directory, supported=True)
    except move_team.TeamIdentityRefused as refusal:
        promised = move_team.OPEN_THEN_MOVE in str(refusal)
        assert promised is (edit != "role-effort"), str(refusal)
        assert "re-attach via /team" not in str(refusal) or not promised
    else:
        promised = True
        assert edit in {"team-brief", "narrower-tools"}
    assert (devices.directory / "mesh.json").read_bytes() == before
    assert not (devices.directory / LOCAL_BINDING_NAME).exists(), "asking writes nothing"
    if not promised:
        return

    await _answer_once(devices.here)
    offer = move_team.source_offer(devices.here, devices.directory, supported=True)
    back = devices.source / "sessions" / SID
    assert move_team.check_arrival(devices.source, back, offer) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", list(WIDENED))
async def test_a_widening_edit_blocks_the_next_move_without_that_advice(
    devices: Devices, edit: str
) -> None:
    await _move(devices)
    WIDENED[edit][0](devices.source)
    devices.sync()
    with pytest.raises(move_team.TeamIdentityRefused) as refused:
        move_team.source_offer(devices.here, devices.directory, supported=True)
    assert move_team.OPEN_THEN_MOVE not in str(refused.value)


@pytest.mark.asyncio
async def test_a_quiet_drop_on_a_held_session_is_kept_for_its_next_turn(
    devices: Devices,
) -> None:
    await _move(devices)
    WIDENED["member-tools"][0](devices.source)
    devices.sync()
    session, stream = _open(devices.here)
    try:
        await session.receive_peer_message("read this later", wake=False)
        assert "read this later" in (devices.directory / "transcript.jsonl").read_text("utf-8")
        assert stream.requests == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded_owner", [True, False], ids=["current", "before-owner-field"])
async def test_a_session_created_here_for_a_peer_follows_an_edit(
    devices: Devices, tmp_path: Path, recorded_owner: bool
) -> None:
    """The reported case: created on the node, then its manager's text was edited."""
    _create_for_peer(devices)
    if not recorded_owner:
        raw = {KEY: _binding(devices.directory)}
        del raw[KEY]["prose_owner_session_id"]
        (devices.directory / LOCAL_BINDING_NAME).write_text(json.dumps(raw), "utf-8")
    _prose(devices.source, "lead")
    devices.sync()
    await _assert_works(devices, tmp_path)

    WIDENED["member-tools"][0](devices.source)
    devices.sync()
    await _assert_held(devices, tmp_path, WIDENED["member-tools"][1], arrived=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("evidence", ["another-device", "no-identity", "fork", "claimed-local"])
async def test_only_an_arrival_this_device_admitted_follows(
    devices: Devices, evidence: str
) -> None:
    await _move(devices)
    await _answer_once(devices.here)
    path = devices.directory / LOCAL_BINDING_NAME
    binding = _binding(devices.directory)
    if evidence == "another-device":
        stamp = json.loads((devices.directory / "mesh.json").read_text("utf-8"))
        stamp["home_device"] = stamp["placement"]["home_device"] = devices.source_id
        (devices.directory / "mesh.json").write_text(json.dumps(stamp), "utf-8")
    elif evidence == "no-identity":
        _stamp(devices, "moved", source_session_id=SID)
    elif evidence == "fork":
        path.write_text(json.dumps({KEY: {**binding, "prose_owner_session_id": None}}), "utf-8")
    else:
        # A flag without the owner a fresh bind here records proves no choice.
        path.write_text(json.dumps({KEY: {**binding, "explicit_local": True}}), "utf-8")
    before = path.read_bytes()
    _prose(devices.source, "coder")
    devices.sync()
    teams = TeamRegistry(devices.here)
    team = teams.get_team_by_name(TEAM)
    assert team is not None

    with pytest.raises(move_team.TeamIdentityRefused):
        move_team.bind_runtime_authority(
            devices.directory, team, teams, AgentRegistry(devices.here), restoring=True
        )
    assert path.read_bytes() == before


@pytest.mark.asyncio
async def test_an_approved_added_role_is_consent_only_for_a_team_chosen_here(
    devices: Devices, tmp_path: Path
) -> None:
    """This device's approval widens its own sessions, never one that arrived."""
    from local_operator import profile_approval, profile_proposals

    await _move(devices)
    await _answer_once(devices.here)
    team = TeamRegistry(devices.here).get_team_by_name(TEAM)
    assert team is not None
    before = profile_approval.snapshot(devices.here, "team", team.id)
    assert before is not None
    members = [*team.members, TeamMember(role="designer")]
    proposal = profile_proposals.file(
        devices.here,
        profile_kind="team",
        operation="update",
        target_id=team.id,
        name=team.name,
        before=before,
        after={**before, "members": [member.model_dump(mode="json") for member in members]},
        session_id=SID,
    )
    profile_proposals.apply(devices.here, proposal["id"], actor="desktop")

    await _assert_held(devices, tmp_path, "roles added to the roster: designer")


@pytest.mark.asyncio
async def test_a_moved_subagent_follows_the_same_rule_as_its_parent(
    devices: Devices, tmp_path: Path
) -> None:
    """A child travels with its own stamp and an ``origin.json`` naming its parent."""
    await _move(devices)
    (devices.directory / "origin.json").write_text(
        json.dumps({"origin": "subagent", "parent": "0000000000b2"}), "utf-8"
    )
    _prose(devices.source, "coder")
    devices.sync()
    await _assert_works(devices, tmp_path)

    WIDENED["delegation"][0](devices.source)
    devices.sync()
    await _assert_held(devices, tmp_path, WIDENED["delegation"][1])


@pytest.mark.asyncio
async def test_a_renamed_team_names_the_new_name_instead_of_a_sync_to_wait_for(
    devices: Devices, tmp_path: Path
) -> None:
    await _answer_once(devices.source, attach=True)
    _edit_team(devices.source, name="renamed-team")
    session, stream = _open(devices.source)
    try:
        with pytest.raises(AttachmentUnavailable, match="run /team renamed-team in this session"):
            await _send(session, tmp_path)
        assert stream.requests == []
    finally:
        await session.dispose()
