"""Team follow and session MOVES: follow state never travels (#5060 review R6).

Two real relays paired over loopback (``test_relay_e2e``'s ``devices``) and the
real ``mobility.request_move`` path. Device B doubles as the team's HEAD; A is
the enrolled home. Disposable keys, synthetic network, no live mesh.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from local_operator import teams as teams_module
from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.harness.types import StreamEndEvent
from local_operator.network import move_team
from local_operator.network import team_follow_adoption as follow
from local_operator.network.team_follow_publisher import (
    OUTBOX_FILE,
    OwnerSaveEvidence,
    TeamFollowRefused,
)
from local_operator.network.team_follow_records import (
    FollowBaseline,
    FollowGrant,
    FollowImage,
    FollowScope,
    PublicationOutbox,
    SignedFollowGrant,
    canonical,
    commitment,
)
from local_operator.network.wire import b64u
from local_operator.resume import (
    TEAM_STATE_SIDECAR_NAME,
    bind_session_attachment,
    team_attachment_verdicts,
)
from local_operator.session.errors import AttachmentUnavailable
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import Team, TeamEditFields, TeamMember, TeamRegistry
from tests.unit.network.test_mobility import (  # noqa: F401
    SESSION,
    _move,
    _owned_session,
    pair,
)
from tests.unit.network.test_relay_e2e import _pair_settled, devices  # noqa: F401
from tests.unit.session.test_session import MODEL, ScriptedStream

TEAM_ID = "team-fixed"
CREATE_KEY = "move-create-key"


def _fields(**overrides: Any) -> AgentEditFields:
    base: dict[str, Any] = dict.fromkeys(
        (
            "name description tags categories security_prompt hosting model last_message "
            "temperature top_p top_k max_tokens stop frequency_penalty presence_penalty seed "
            "current_working_directory"
        ).split()
    )
    base.update(overrides)
    return AgentEditFields(**base)


def _team() -> Team:
    return Team(
        id=TEAM_ID,
        name="audit",
        created_date=datetime(2026, 1, 2, tzinfo=timezone.utc),
        description="Before",
        manager="lead",
        members=[TeamMember(role="writer"), TeamMember(role="reviewer")],
        instructions="Keep this brief.\n",
        project="Original project.\n",
    )


def _enrolled(pair_: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, OwnerSaveEvidence]:
    server_a, server_b, _host, _port = pair_
    record, _h, _p = _pair_settled(pair_, monkeypatch, role="admin")
    monkeypatch.setenv("LOP_LANG", "en")
    head = server_b.identity
    monkeypatch.setattr(teams_module, "_TEAM_FOLLOW_PUBLICATION_ENABLED", True)
    monkeypatch.setattr(follow, "HANDOFF_ORDERING", None)
    monkeypatch.setattr(
        follow,
        "HEAD_DESIGNATION",
        lambda _root, scope: scope.head_device_id == head.device_id,
        raising=False,
    )
    for root in (server_a.root, server_b.root):
        TeamRegistry(root).save_team(_team())
        agents = AgentRegistry(root)
        for role in ("lead", "writer", "reviewer"):
            agents.create_agent(_fields(name=role, description=role, tags=["role"]))
    team = TeamRegistry(server_b.root).get_team_by_name("audit")
    assert team is not None
    scope = FollowScope(
        network_id=record.network_id,
        trust_incarnation="fixture",
        team_id=TEAM_ID,
        head_device_id=head.device_id,
        head_public_key=head.public_key,
        head_key_epoch="fixture",
    )
    closure = {role: commitment(role) for role in ("lead", "writer", "reviewer")}
    baseline = FollowBaseline(
        scope=scope,
        seed_receipt=commitment("fixture-seed"),
        image=FollowImage(
            team=team.model_dump(mode="json"),
            dependencies=closure,
            policy_commitment=commitment("fixture-policy"),
        ),
    )
    evidence = OwnerSaveEvidence(
        scope=scope,
        baseline=baseline,
        seed_signature=b64u(head.sign(baseline.signing_bytes())),
        dependencies=closure,
        policy_commitment=baseline.image.policy_commitment,
    )
    empty = PublicationOutbox(baseline_id=baseline.predecessor_id(), publications=[])
    (server_b.root / "teams" / TEAM_ID / OUTBOX_FILE).write_bytes(canonical(empty.model_dump()))
    grant = FollowGrant(
        scope=scope,
        baseline_id=baseline.predecessor_id(),
        authorization_receipt=commitment("fixture-start"),
        requester_device_id=head.device_id,
        home_device_id=server_a.identity.device_id,
        custody_epoch="fixture",
        session_id=CREATE_KEY,
        binding_id="move-binding",
        envelope_commitment=follow.envelope_commitment(baseline.image),
    )
    offer = follow.FollowOffer(
        grant=SignedFollowGrant(grant=grant, signature=b64u(head.sign(grant.signing_bytes()))),
        baseline=baseline,
        seed_signature=evidence.seed_signature,
    ).model_dump(mode="json")
    source = _owned_session(server_a)
    assert bind_session_attachment(
        source,
        agent="",
        team="audit",
        root=server_a.root,
        follow_offer={"offer": offer, "create_key": CREATE_KEY, "requester": head.device_id},
    )
    return server_a, server_b, evidence


def _session(root: Path, directory: Path, stream: ScriptedStream) -> Session:
    return Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(directory),
        cwd=str(root),
        system_blocks_provider=lambda: [],
        agent_registry=AgentRegistry(root),
        team_registry=TeamRegistry(root),
    )


def _assert_listed_detached(server_b: Any) -> None:
    """B's relay row AND its local ``sessions`` verdict say detached before any open.

    #5060 round 2 MINOR-1: a moved follower used to list as ``team: audit`` with
    no claim until its first open journalled the refusal.
    """
    assert server_b._row_binding(SESSION) == {
        "agent": None,
        "team": "audit",
        "team_attached": False,
    }
    rows = {row["session_id"]: row for row in server_b.local_session_rows()}
    assert rows[SESSION]["binding"]["team_attached"] is False
    assert team_attachment_verdicts(server_b.root, {SESSION: "audit"}) == {SESSION: False}


async def _assert_denied_on_b(server_b: Any) -> None:
    """The arrival holds only the rebind marker and runs no managed work."""
    arrived = server_b.root / "sessions" / SESSION
    assert arrived.is_dir()
    binding = move_team._local_binding(arrived)
    # No proofs, grant or baseline travel: only the rebind-required marker.
    assert not (isinstance(binding, dict) and follow.FOLLOW_KEY in binding)
    assert isinstance(binding, dict) and binding.get("team_follow_rebind") is True
    assert move_team.managed_binding(arrived) is not None
    assert not (server_b.root / follow.STATE_DIR).exists()
    _assert_listed_detached(server_b)
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]] * 4)
    moved = _session(server_b.root, arrived, stream)
    try:
        with pytest.raises(AttachmentUnavailable):
            await moved.prompt("managed work on B")
        assert stream.requests == []
        assert moved.active_team is None
    finally:
        await moved.dispose()
    # Opening it changes nothing about the listing: still detached.
    _assert_listed_detached(server_b)


async def _assert_moved_and_denied(server_a: Any, server_b: Any) -> None:
    await _assert_denied_on_b(server_b)
    # The source retired its chain: no longer advertised, and tombstoned.
    assert follow.interest(server_a.root) == {}
    states = [
        follow.load_chain(server_a.root, path.stem)
        for path in (server_a.root / follow.STATE_DIR).glob("*.json")
    ]
    assert states and all(state is not None and state.denied == "retired" for state in states)


@pytest.mark.asyncio
async def test_move_does_not_carry_follow_state(pair, monkeypatch):  # noqa: F811
    server_a, server_b, _evidence = _enrolled(pair, monkeypatch)
    result = _move(server_b, SESSION, monkeypatch=monkeypatch)
    assert result["ok"] is True, result
    await _assert_moved_and_denied(server_a, server_b)


@pytest.mark.asyncio
async def test_move_after_adoption_offers_the_accepted_image(pair, monkeypatch):  # noqa: F811
    server_a, server_b, evidence = _enrolled(pair, monkeypatch)
    TeamRegistry(server_b.root, _follow_owner_lookup=lambda _id: evidence).update_team(
        TEAM_ID, TeamEditFields(description="After"), _ordinary_owner_save=True
    )
    outbox = PublicationOutbox.model_validate_json(
        (server_b.root / "teams" / TEAM_ID / OUTBOX_FILE).read_bytes()
    )
    assert follow.observe(server_a.root, outbox.publications[0].model_dump(mode="json")) == (
        "accepted"
    )
    source = server_a.root / "sessions" / SESSION
    adopted = _session(server_a.root, source, ScriptedStream([[]]))
    try:
        assert adopted.active_team is not None and adopted.active_team.description == "After"
    finally:
        await adopted.dispose()
    result = _move(server_b, SESSION, monkeypatch=monkeypatch)
    assert result["ok"] is True, result
    await _assert_moved_and_denied(server_a, server_b)


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["designation_withdrawn", "chain_refused"])
async def test_move_with_an_unverifiable_chain_still_carries_the_marker(
    pair, monkeypatch, cause  # noqa: F811
):
    """#5060 round 2 MINOR-1 / security MINOR-7: the error path fails CLOSED.

    When the home cannot verify the follow chain at move time, the offer used
    to be ``None``: B received no marker and ran the team's conversation
    unmanaged (prompt ran, provider requests made), MORE permissive than the
    healthy move. Now B holds the marker and is denied exactly as there.
    """
    server_a, server_b, _evidence = _enrolled(pair, monkeypatch)
    if cause == "designation_withdrawn":
        monkeypatch.setattr(follow, "HEAD_DESIGNATION", lambda _root, _scope: False)
    else:

        def refuse(*_args: Any, **_kwargs: Any) -> Any:
            raise TeamFollowRefused("team follow chain is denied")

        monkeypatch.setattr(follow, "accepted_team", refuse)
    source = server_a.root / "sessions" / SESSION
    offered = move_team.source_offer(server_a.root, source, supported=True)
    result = _move(server_b, SESSION, monkeypatch=monkeypatch)
    assert result["ok"] is True, result
    await _assert_denied_on_b(server_b)
    assert offered == {"name": "audit", "team_follow_rebind": True}
    arrived = server_b.root / "sessions" / SESSION
    assert move_team._local_binding(arrived) == {"name": "audit", "team_follow_rebind": True}
    # A marker-only arrival can move on again: it offers the marker, never nothing.
    assert move_team.source_offer(server_b.root, arrived, supported=True) == {
        "name": "audit",
        "team_follow_rebind": True,
    }


@pytest.mark.asyncio
async def test_switch_off_unmanaged_team_move_is_unchanged(pair, monkeypatch):  # noqa: F811
    """With the team-follow switch OFF an ordinary team move is exactly main's.

    No marker, no ``team-state.json`` written on landing, and the listing row
    carries no ``team_attached`` claim until the runtime observes the team.
    """
    server_a, server_b, _host, _port = pair
    _pair_settled(pair, monkeypatch, role="admin")
    monkeypatch.setenv("LOP_LANG", "en")
    assert teams_module._TEAM_FOLLOW_PUBLICATION_ENABLED is False
    for root in (server_a.root, server_b.root):
        TeamRegistry(root).save_team(_team())
        agents = AgentRegistry(root)
        for role in ("lead", "writer", "reviewer"):
            agents.create_agent(_fields(name=role, description=role, tags=["role"]))
    source = _owned_session(server_a)
    assert bind_session_attachment(source, agent="", team="audit", root=server_a.root)
    offered = move_team.source_offer(server_a.root, source, supported=True)
    assert isinstance(offered, dict) and "team_follow_rebind" not in offered
    result = _move(server_b, SESSION, monkeypatch=monkeypatch)
    assert result["ok"] is True, result
    arrived = server_b.root / "sessions" / SESSION
    binding = move_team._local_binding(arrived)
    assert isinstance(binding, dict) and "delegation" in binding
    assert "team_follow_rebind" not in binding
    assert move_team.managed_binding(arrived) is None
    assert not (arrived / TEAM_STATE_SIDECAR_NAME).exists()
    assert server_b._row_binding(SESSION) == {"agent": None, "team": "audit"}
