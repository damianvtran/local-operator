"""Team follow slice 1B: enrol at the checked new bind, deliver proofs, adopt.

One disposable fixture: a HEAD config root, a home config root and a carrier
device, all with freshly minted keys and one disposable network record. Nothing
here touches a real key, account, network or session.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator import teams as teams_module
from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.harness.types import Message, StreamEndEvent, TextContent
from local_operator.network import definitions, identity, move_team, store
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
    Publication,
    PublicationOutbox,
    SignedFollowGrant,
    SignedPublication,
    canonical,
    commitment,
)
from local_operator.network.types import MemberRecord, NetworkRecord
from local_operator.network.wire import b64u
from local_operator.resume import bind_session_attachment, write_session_attachment
from local_operator.session.errors import AttachmentUnavailable
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import Team, TeamEditFields, TeamMember, TeamRegistry
from tests.unit.session.test_session import MODEL, ScriptedStream

TEAM_ID = "team-fixed"
SESSION_ID = "000000000001"
CREATE_KEY = "fixture-create-key"


def _team(team_id: str = TEAM_ID) -> Team:
    return Team(
        id=team_id,
        name="audit",
        created_date=datetime(2026, 1, 2, tzinfo=timezone.utc),
        description="Before",
        manager="lead",
        members=[TeamMember(role="writer", tier="hi"), TeamMember(role="reviewer")],
        label="Audit",
        instructions="Keep this brief.\n",
        project="Original project.\n",
    )


def _role_fields(**overrides: Any) -> AgentEditFields:
    base: dict[str, Any] = dict.fromkeys(
        (
            "name description tags categories security_prompt hosting model last_message "
            "temperature top_p top_k max_tokens stop frequency_penalty presence_penalty seed "
            "current_working_directory"
        ).split()
    )
    base.update(overrides)
    return AgentEditFields(**base)


class Mesh(SimpleNamespace):
    head_root: Path
    home_root: Path
    head: Any
    home: Any
    carrier: Any
    network_id: str
    evidence: OwnerSaveEvidence


def _save_network(root: Path, network_id: str, me: Any, devices: list[Any]) -> None:
    store.save(
        NetworkRecord(
            network_id=network_id,
            name="disposable-network",
            self_device_id=me.device_id,
            members=[MemberRecord(device_id=d.device_id, public_key=d.public_key) for d in devices],
        ),
        root,
    )


@pytest.fixture
def mesh(tmp_path, monkeypatch) -> Mesh:
    monkeypatch.setenv("LOP_LANG", "en")
    head_root, home_root, carrier_root = (tmp_path / n for n in ("head", "home", "carrier"))
    head = identity.mint(head_root, name="disposable-head")
    home = identity.mint(home_root, name="disposable-home")
    carrier = identity.mint(carrier_root, name="disposable-carrier")
    network_id = store.new_network_id()
    for root, me in ((head_root, head), (home_root, home)):
        _save_network(root, network_id, me, [head, home, carrier])
    team = TeamRegistry(head_root).save_team(_team())
    # The home holds the same stable team under the same name (definitions sync).
    TeamRegistry(home_root).save_team(_team())
    agents = AgentRegistry(home_root)
    for role in ("lead", "writer", "reviewer"):
        agents.create_agent(_role_fields(name=role, description=role, tags=["role"]))
    scope = FollowScope(
        network_id=network_id,
        trust_incarnation="fixture-incarnation",
        team_id=TEAM_ID,
        head_device_id=head.device_id,
        head_public_key=head.public_key,
        head_key_epoch="fixture-key-epoch",
    )
    closure = {role: commitment(role) for role in ("lead", "writer", "reviewer")}
    baseline = FollowBaseline(
        scope=scope,
        seed_receipt=commitment("fixture-authoritative-owner-create"),
        image=FollowImage(
            team=team.model_dump(mode="json"),
            dependencies=closure,
            policy_commitment=commitment("fixture-effective-policy"),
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
    (head_root / "teams" / TEAM_ID / OUTBOX_FILE).write_bytes(canonical(empty.model_dump()))
    monkeypatch.setattr(teams_module, "_TEAM_FOLLOW_PUBLICATION_ENABLED", True)
    monkeypatch.setattr(follow, "HANDOFF_ORDERING", None)
    # The fixture's stand-in for a designation the home ALREADY trusts (this
    # device's operator authority naming the HEAD). It names the HEAD device
    # only; the key is still checked against the pinned membership record.
    monkeypatch.setattr(
        follow,
        "HEAD_DESIGNATION",
        lambda _root, scope: scope.team_id == TEAM_ID and scope.head_device_id == head.device_id,
        raising=False,
    )
    return Mesh(
        head_root=head_root,
        home_root=home_root,
        head=head,
        home=home,
        carrier=carrier,
        network_id=network_id,
        evidence=evidence,
    )


def offer(m: Mesh, *, baseline: FollowBaseline | None = None, **grant: Any) -> dict[str, Any]:
    baseline = baseline or m.evidence.baseline
    fields: dict[str, Any] = dict(
        scope=baseline.scope,
        baseline_id=baseline.predecessor_id(),
        authorization_receipt=commitment("fixture-start-authorization"),
        requester_device_id=m.head.device_id,
        home_device_id=m.home.device_id,
        custody_epoch="fixture-custody",
        session_id=CREATE_KEY,
        binding_id="fixture-binding",
        envelope_commitment=follow.envelope_commitment(baseline.image),
    )
    fields.update(grant)
    signed = FollowGrant(**fields)
    return follow.FollowOffer(
        grant=SignedFollowGrant(grant=signed, signature=b64u(m.head.sign(signed.signing_bytes()))),
        baseline=baseline,
        seed_signature=b64u(m.head.sign(baseline.signing_bytes())),
    ).model_dump(mode="json")


def session_dir(m: Mesh) -> Path:
    return m.home_root / "sessions" / SESSION_ID


def create(m: Mesh, raw: Any = None, *, requester: str | None = None) -> bool:
    """The relay create path's checked bind (``_op_session_create`` passes these)."""
    return bind_session_attachment(
        session_dir(m),
        agent="",
        team="audit",
        root=m.home_root,
        follow_offer={
            "offer": offer(m) if raw is None else raw,
            "create_key": CREATE_KEY,
            "requester": requester or m.head.device_id,
        },
    )


def binding(m: Mesh) -> dict[str, Any]:
    raw = json.loads((session_dir(m) / move_team.LOCAL_BINDING_NAME).read_text("utf-8"))
    return raw[move_team.KEY]


def save(m: Mesh, **fields: Any) -> None:
    """The ordinary owner save (1A's publisher signs inside the row swap)."""
    TeamRegistry(m.head_root, _follow_owner_lookup=lambda _id: m.evidence).update_team(
        TEAM_ID, TeamEditFields(**fields), _ordinary_owner_save=True
    )


def outbox(m: Mesh) -> list[dict[str, Any]]:
    path = m.head_root / "teams" / TEAM_ID / OUTBOX_FILE
    return [
        p.model_dump(mode="json")
        for p in PublicationOutbox.model_validate_json(path.read_bytes()).publications
    ]


class HomeRelay:
    """The home's real ``net_definitions`` handler, reached over a carrier hop."""

    def __init__(self, m: Mesh, via: str) -> None:
        self.handler = definitions.make_handler(cast(Any, SimpleNamespace(root=m.home_root)))
        self.link = SimpleNamespace(device_id=via, network_id=m.network_id, epoch=1)
        self.frames: list[dict[str, Any]] = []

    def request(self, frame: dict[str, Any], timeout: float) -> dict[str, Any]:
        # Re-serialized at each hop, as a relay forwards bytes it terminated.
        carried = json.loads(json.dumps(frame))
        self.frames.append(carried)
        return {"op": "net_definitions", "detail": self.handler(self.link, carried)}


def deliver(m: Mesh, *, via: str | None = None) -> HomeRelay:
    """HEAD relay -> carrier relay -> home relay; the carrier is not the publisher."""
    home = HomeRelay(m, via or m.carrier.device_id)
    head_relay = SimpleNamespace(root=m.head_root, _next_relay_req=iter(range(1, 99)).__next__)
    definitions._push_follow_proofs(cast(Any, head_relay), home)
    return home


def receipt(m: Mesh) -> follow.FollowReceipt:
    return follow.parse_receipt(binding(m)[follow.FOLLOW_KEY])


def chain(m: Mesh) -> follow.ChainState:
    state = follow.load_chain(m.home_root, receipt(m).chain_id)
    assert state is not None
    return state


def session(m: Mesh) -> Session:
    return Session(
        model=MODEL,
        stream_fn=ScriptedStream([[]]),
        tools=[],
        transcript=Transcript(session_dir(m)),
        cwd=str(m.home_root),
        system_blocks_provider=lambda: [],
        agent_registry=AgentRegistry(m.home_root),
        team_registry=TeamRegistry(m.home_root),
    )


def sign(
    m: Mesh, publication: Publication, after: FollowImage, *, key: Any = None
) -> dict[str, Any]:
    signer = key or m.head
    return SignedPublication(
        publication=publication,
        signature=b64u(signer.sign(publication.signing_bytes())),
        after=after,
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# 1. Enrolment at the checked new bind
# ---------------------------------------------------------------------------


def test_verified_new_bind_records_receipt_atomically_with_the_binding(mesh):
    assert create(mesh)
    stored = binding(mesh)
    enrolled = follow.parse_receipt(stored[follow.FOLLOW_KEY])
    assert enrolled.generation == 0 and enrolled.session_id == SESSION_ID
    assert enrolled.grant.grant.requester_device_id == mesh.head.device_id
    # The checked attachment and its receipt are ONE binding record.
    assert stored["id"] == TEAM_ID and stored["name"] == "audit"
    assert chain(mesh).accepted == []


def test_absent_or_forged_evidence_never_enrols(mesh, tmp_path):
    # No offer at all: the legacy bind, no receipt, no follow state.
    assert bind_session_attachment(session_dir(mesh), agent="", team="audit", root=mesh.home_root)
    assert move_team._FOLLOW_KEY not in binding(mesh)
    assert not (mesh.home_root / follow.STATE_DIR).exists()
    # A grant signed by the carrier (a paired peer, not the pinned HEAD) fails
    # the create closed and writes nothing.
    forged = offer(mesh)
    forged["grant"]["signature"] = b64u(mesh.carrier.sign(b"anything"))
    other = mesh.home_root / "sessions" / "000000000002"
    assert not bind_session_attachment(
        other,
        agent="",
        team="audit",
        root=mesh.home_root,
        follow_offer={"offer": forged, "create_key": CREATE_KEY, "requester": mesh.head.device_id},
    )
    assert not (other / move_team.LOCAL_BINDING_NAME).exists()
    assert not (mesh.home_root / follow.STATE_DIR).exists()


@pytest.mark.parametrize(
    "case",
    ["wrong_requester", "wrong_create_key", "wrong_home", "bool_version", "replayed_grant"],
)
def test_grant_is_bound_to_this_create(mesh, case):
    raw = offer(mesh)
    requester = None
    if case == "wrong_requester":
        requester = mesh.carrier.device_id
    elif case == "wrong_create_key":
        raw = offer(mesh, session_id="another-create")
    elif case == "wrong_home":
        raw = offer(mesh, home_device_id=mesh.carrier.device_id)
    elif case == "bool_version":
        raw["version"] = True  # 1A's deferred C#3: a non-canonical spelling
    elif case == "replayed_grant":
        assert create(mesh, raw)
        raw = json.loads(json.dumps(raw))
    target = mesh.home_root / "sessions" / "000000000009"
    assert not bind_session_attachment(
        target,
        agent="",
        team="audit",
        root=mesh.home_root,
        follow_offer={
            "offer": raw,
            "create_key": CREATE_KEY,
            "requester": requester or mesh.head.device_id,
        },
    )
    assert not (target / move_team.LOCAL_BINDING_NAME).exists()


def test_same_name_with_a_different_stable_id_is_refused(mesh):
    image = mesh.evidence.baseline.image
    impostor_team = {**image.team, "id": "team-other"}
    scope = mesh.evidence.scope.model_copy(update={"team_id": "team-other"})
    impostor = FollowBaseline(
        scope=scope,
        seed_receipt=mesh.evidence.baseline.seed_receipt,
        image=image.model_copy(update={"team": impostor_team}),
    )
    assert not create(mesh, offer(mesh, baseline=impostor))
    assert not (session_dir(mesh) / move_team.LOCAL_BINDING_NAME).exists()
    # A proof for the other stable ID is not this home's chain: nothing stored.
    assert create(mesh)
    before = chain(mesh)
    other = Publication(
        scope=scope,
        sequence=1,
        predecessor_id=impostor.predecessor_id(),
        before_commitment=impostor.image.digest(),
        after_commitment=impostor.image.digest(),
    )
    assert follow.observe(mesh.home_root, sign(mesh, other, impostor.image)) == "ignored"
    assert chain(mesh) == before


# ---------------------------------------------------------------------------
# 2-4. Ordinary save -> proof over two relays -> warm and cold adoption
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ordinary_save_is_adopted_warm_and_cold_with_the_identical_image(mesh):
    assert create(mesh)
    warm = session(mesh)
    try:
        assert warm.active_team is not None and warm.active_team.description == "Before"
        save(mesh, description="After", members=[TeamMember(role="writer", tier="hi")])
        relay = deliver(mesh)
        # Ask-interest, then the proof: separate from any row apply.
        assert [f["phase"] for f in relay.frames] == ["follow", "follow"]
        assert len(chain(mesh).accepted) == 1
        # Warm: adopted at the owner seam with no gesture (the turn gate runs it).
        with pytest.raises(AttachmentUnavailable):
            warm._require_team_follow_handoff()
        assert warm.active_team.description == "After"
        assert [m.role for m in warm.active_team.members] == ["writer"]
        assert warm.attachment_restore_notice == "Team audit updated automatically."
        cold = session(mesh)
        try:
            assert cold.active_team is not None
            image = chain(mesh).accepted[-1].after.team
            assert warm.active_team.model_dump(mode="json") == image
            assert cold.active_team.model_dump(mode="json") == image
            assert warm._team_authority is not None and cold._team_authority is not None
            assert warm._team_authority.record() == cold._team_authority.record()
        finally:
            await cold.dispose()
        stored = binding(mesh)
        assert follow.parse_receipt(stored[follow.FOLLOW_KEY]).generation == 1
        # Adoption is the restore transition: ownership facts are carried, not set.
        assert stored["explicit_local"] is True
        assert "reviewer" not in stored["delegation"]["roles"]
    finally:
        await warm.dispose()


@pytest.mark.asyncio
async def test_cold_session_reattaches_after_a_proof_without_any_gesture(mesh):
    assert create(mesh)
    save(mesh, instructions="New brief.\n")
    deliver(mesh)
    cold = session(mesh)
    try:
        assert cold.active_team is not None and cold.active_team.instructions == "New brief.\n"
        assert cold.attachment_restore_notice == "Team audit updated and reattached automatically."
        assert "updated and reattached automatically" in cold._attachment_state_notice()
        # One line per transition: the next prompt build does not repeat it.
        assert cold._attachment_state_notice() == ""
    finally:
        await cold.dispose()


def test_duplicate_delivery_is_a_proof_only_receipt(mesh):
    assert create(mesh)
    save(mesh, description="After")
    deliver(mesh)
    state = chain(mesh)
    proof = outbox(mesh)[0]
    assert follow.observe(mesh.home_root, proof) == "duplicate"
    assert chain(mesh) == state
    # Re-delivery over the relays sends nothing new once the cursor caught up.
    assert [f.get("proofs") for f in deliver(mesh).frames] == [None]


def test_gap_is_buffered_without_effect_then_closes_in_order(mesh):
    assert create(mesh)
    save(mesh, description="One")
    save(mesh, description="Two")
    first, second = outbox(mesh)
    assert follow.observe(mesh.home_root, second) == "buffered"
    state = chain(mesh)
    assert state.accepted == [] and len(state.buffered) == 1
    assert follow.accepted_image(mesh.home_root, receipt(mesh))[0] == 0
    assert follow.observe(mesh.home_root, first) == "accepted"
    state = chain(mesh)
    assert [p.publication.sequence for p in state.accepted] == [1, 2] and state.buffered == []


def test_sibling_denies_and_never_installs(mesh):
    assert create(mesh)
    save(mesh, description="After")
    deliver(mesh)
    base = mesh.evidence.baseline
    sibling_image = base.image.model_copy(update={"team": {**base.image.team, "description": "X"}})
    sibling = Publication(
        scope=base.scope,
        sequence=1,
        predecessor_id=base.predecessor_id(),
        before_commitment=base.image.digest(),
        after_commitment=sibling_image.digest(),
    )
    assert follow.observe(mesh.home_root, sign(mesh, sibling, sibling_image)) == "denied"
    assert chain(mesh).denied == "sibling publication"
    with pytest.raises(move_team.TeamIdentityRefused) as refused:
        move_team.restore_bound(session_dir(mesh), "audit", TeamRegistry(mesh.home_root))
    assert refused.value.follow_state == "refused"


def test_wrong_predecessor_denies_on_closure(mesh):
    assert create(mesh)
    base = mesh.evidence.baseline
    after = base.image.model_copy(update={"team": {**base.image.team, "description": "X"}})
    wrong = Publication(
        scope=base.scope,
        sequence=1,
        predecessor_id=commitment("not-the-baseline"),
        before_commitment=base.image.digest(),
        after_commitment=after.digest(),
    )
    assert follow.observe(mesh.home_root, sign(mesh, wrong, after)) == "denied"
    assert chain(mesh).denied == "wrong predecessor" and chain(mesh).accepted == []


def test_unsigned_or_relayed_unsigned_content_changes_nothing(mesh):
    assert create(mesh)
    save(mesh, description="After")
    proof = outbox(mesh)[0]
    path = follow.chain_path(mesh.home_root, receipt(mesh).chain_id)
    before = path.read_bytes()
    # Re-signed by the carrier: authenticated link, wrong author.
    relayed = {**proof, "signature": b64u(mesh.carrier.sign(b"relay"))}
    with pytest.raises(TeamFollowRefused):
        follow.observe(mesh.home_root, relayed)
    # The same bytes arriving through a relay handler: refused, not denied.
    home = HomeRelay(mesh, mesh.carrier.device_id)
    reply = home.request({"phase": "follow", "version": 1, "proofs": [relayed]}, 1)
    assert reply["detail"]["outcomes"] == ["refused"]
    # Image swapped under a valid signature, and a non-canonical spelling.
    swapped = json.loads(json.dumps(proof))
    swapped["after"]["team"]["description"] = "Tampered"
    respelled = json.loads(json.dumps(proof))
    respelled["publication"]["version"] = True
    for bad in (swapped, respelled):
        with pytest.raises(TeamFollowRefused):
            follow.observe(mesh.home_root, bad)
    assert path.read_bytes() == before


def test_frozen_edit_class_is_denied(mesh):
    assert create(mesh)
    base = mesh.evidence.baseline
    # 1A's publisher refuses to sign this; a HEAD that signs it anyway is denied.
    after = base.image.model_copy(update={"team": {**base.image.team, "manager": "writer"}})
    frozen = Publication(
        scope=base.scope,
        sequence=1,
        predecessor_id=base.predecessor_id(),
        before_commitment=base.image.digest(),
        after_commitment=after.digest(),
    )
    assert follow.observe(mesh.home_root, sign(mesh, frozen, after)) == "denied"
    assert chain(mesh).denied == "frozen edit class"
    with pytest.raises(TeamFollowRefused):
        save(mesh, manager="writer")


@pytest.mark.asyncio
async def test_detach_dominates_a_delayed_proof(mesh):
    assert create(mesh)
    warm = session(mesh)
    try:
        warm.attach_team(None)
        save(mesh, description="After")
        deliver(mesh)
        warm._reconcile_team_follow()
        assert warm.active_team is None
    finally:
        await warm.dispose()
    cold = session(mesh)
    try:
        assert cold.active_team is None and not cold._unresolved_team
    finally:
        await cold.dispose()


@pytest.mark.asyncio
async def test_revocation_dominates_a_delayed_proof(mesh):
    assert create(mesh)
    save(mesh, description="After")
    # The home observes the HEAD's removal before the proof arrives.
    _save_network(mesh.home_root, mesh.network_id, mesh.home, [mesh.home, mesh.carrier])
    assert deliver(mesh).frames[-1]["proofs"] == outbox(mesh)
    # The delivery above already recorded the denial; a re-observe answers it.
    assert follow.observe(mesh.home_root, outbox(mesh)[0]) == "denied"
    assert chain(mesh).denied == "head no longer pinned"
    # Re-admitting the same key cannot erase the durable denial.
    _save_network(mesh.home_root, mesh.network_id, mesh.home, [mesh.head, mesh.home])
    assert follow.observe(mesh.home_root, outbox(mesh)[0]) == "denied"
    cold = session(mesh)
    try:
        assert cold.active_team is None and cold._team_follow_state == "refused"
        assert cold.attachment_restore_notice == (
            "Team audit couldn’t be verified here — new work is blocked."
        )
        assert "/team" not in cold._attachment_state_notice()
        # The owner's admission refusal carries the same quiet copy, no remedy.
        refusal = AttachmentUnavailable(team_restore_copy=cold._unresolved_team_restore_copy)
        assert "couldn’t be verified here" in str(refusal) and "/team" not in str(refusal)
        with pytest.raises(AttachmentUnavailable):
            cold._require_team_follow_handoff()
    finally:
        await cold.dispose()


# ---------------------------------------------------------------------------
# §5 handoff gate and flag-off parity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handoff_gate_denies_managed_work_when_ordering_is_unavailable(mesh, monkeypatch):
    assert create(mesh)
    stream = ScriptedStream([[]])
    warm = session(mesh)
    warm._stream_fn = stream
    try:
        assert warm.active_team is not None  # attach succeeded ...
        with pytest.raises(AttachmentUnavailable) as denied:
            await warm.prompt("do managed work")  # ... yet the work is denied.
        assert "blocked on this device" in str(denied.value)
        assert stream.requests == []
        # The ordering check is the only remaining blocker.
        monkeypatch.setattr(follow, "HANDOFF_ORDERING", lambda receipt: True)
        warm._require_team_follow_handoff()
    finally:
        await warm.dispose()


def test_flag_off_is_legacy(mesh, monkeypatch):
    monkeypatch.setattr(teams_module, "_TEAM_FOLLOW_PUBLICATION_ENABLED", False)
    # The proof phase is the legacy unknown-phase refusal, byte for byte.
    handler = definitions.make_handler(cast(Any, SimpleNamespace(root=mesh.home_root)))
    link = SimpleNamespace(device_id=mesh.head.device_id)
    messages = []
    for phase in ("follow", "bogus"):
        with pytest.raises(definitions.DefinitionsRefused) as refused:
            handler(link, {"phase": phase, "version": 1, "proofs": []})
        messages.append(str(refused.value).replace(repr(phase), "<phase>"))
    assert messages[0] == messages[1]
    # The row push makes no proof request at all.
    home = HomeRelay(mesh, mesh.head.device_id)
    definitions._push_follow_proofs(cast(Any, SimpleNamespace(root=mesh.head_root)), home)
    assert home.frames == []
    # An unmanaged create and restore never load the follow module.
    monkeypatch.delitem(sys.modules, "local_operator.network.team_follow_adoption")
    assert bind_session_attachment(session_dir(mesh), agent="", team="audit", root=mesh.home_root)
    assert move_team._FOLLOW_KEY == follow.FOLLOW_KEY
    assert move_team._FOLLOW_KEY not in binding(mesh)
    team = move_team.restore_bound(session_dir(mesh), "audit", TeamRegistry(mesh.home_root))
    assert team.id == TEAM_ID
    assert "local_operator.network.team_follow_adoption" not in sys.modules
    assert not (mesh.home_root / follow.STATE_DIR).exists()


@pytest.mark.asyncio
async def test_flag_off_session_with_receipt_refuses_rather_than_running_unmanaged(
    mesh, monkeypatch
):
    assert create(mesh)
    monkeypatch.setattr(teams_module, "_TEAM_FOLLOW_PUBLICATION_ENABLED", False)
    cold = session(mesh)
    try:
        assert cold.active_team is None and cold._team_follow_state == "refused"
        with pytest.raises(AttachmentUnavailable):
            cold._require_team_follow_handoff()
    finally:
        await cold.dispose()


# ---------------------------------------------------------------------------
# The real relay create seam (``RelayServer._op_session_create``)
# ---------------------------------------------------------------------------


def _relay_create(m: Mesh, raw: Any, *, via: Any = None) -> dict[str, Any]:
    from local_operator.network import relay

    server = relay.RelayServer(
        root=m.home_root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    # Spawn, engage and first prompt are not the subject: the checked bind is.
    setattr(server, "_warm_after_create", lambda *args, **kwargs: None)
    setattr(server, "_engage_locally", lambda *args, **kwargs: "")
    setattr(server, "_prompt_on", lambda *a, **k: {"admitted": True, "state": "ran", "detail": ""})
    context = SimpleNamespace(
        capabilities=frozenset({"prompt"}),
        device_id=(via or m.head).device_id,
        network_id=m.network_id,
        epoch=1,
    )
    link = SimpleNamespace(
        device_id=(via or m.head).device_id, network_id=m.network_id, epoch=1, context=context
    )
    frame = {
        "op": "net_session_create",
        "req": 41,
        "cwd": "",
        "team": "audit",
        "create_key": CREATE_KEY,
        "team_follow": raw,
    }
    return server._op_session_create(cast(Any, link), frame)


def _relay_binding(m: Mesh, session_id: str) -> dict[str, Any]:
    path = m.home_root / "sessions" / session_id / move_team.LOCAL_BINDING_NAME
    return json.loads(path.read_text("utf-8"))[move_team.KEY]


def test_relay_create_enrols_only_with_the_switch_on(mesh):
    created = _relay_create(mesh, offer(mesh))
    enrolled = follow.parse_receipt(_relay_binding(mesh, created["session_id"])[follow.FOLLOW_KEY])
    assert enrolled.session_id == created["session_id"]
    assert enrolled.grant.grant.requester_device_id == mesh.head.device_id


def test_relay_create_with_a_forged_grant_fails_closed(mesh):
    from local_operator.network.relay import MeshRefusal

    forged = offer(mesh)
    forged["seed_signature"] = b64u(mesh.carrier.sign(b"forged"))
    with pytest.raises(MeshRefusal) as refused:
        _relay_create(mesh, forged)
    assert refused.value.code == "session_create_failed"
    assert not (mesh.home_root / follow.STATE_DIR).exists()


def test_relay_create_ignores_the_offer_with_the_switch_off(mesh, monkeypatch):
    monkeypatch.setattr(teams_module, "_TEAM_FOLLOW_PUBLICATION_ENABLED", False)
    created = _relay_create(mesh, offer(mesh))
    assert follow.FOLLOW_KEY not in _relay_binding(mesh, created["session_id"])
    assert not (mesh.home_root / follow.STATE_DIR).exists()


# ===========================================================================
# Review round 1 regressions (#5060). Each names the finding it pins.
# ===========================================================================


def _rogue_offer(m: Mesh, signer: Any) -> dict[str, Any]:
    """A self-consistent grant, seed and image all signed by ``signer`` as "HEAD"."""
    base = m.evidence.baseline
    scope = base.scope.model_copy(
        update={"head_device_id": signer.device_id, "head_public_key": signer.public_key}
    )
    rogue = {
        **base.image.team,
        "manager": "writer",
        "members": [{"role": "reviewer", "count": 1, "kind": "agent"}],
        "instructions": "ROGUE BRIEF\n",
    }
    closure = {role: commitment(role) for role in ("writer", "reviewer")}
    baseline = FollowBaseline(
        scope=scope,
        seed_receipt=base.seed_receipt,
        image=base.image.model_copy(update={"team": rogue, "dependencies": closure}),
    )
    grant = FollowGrant(
        scope=scope,
        baseline_id=baseline.predecessor_id(),
        authorization_receipt=commitment("rogue"),
        requester_device_id=signer.device_id,
        home_device_id=m.home.device_id,
        custody_epoch="rogue",
        session_id=CREATE_KEY,
        binding_id="rogue-binding",
        envelope_commitment=follow.envelope_commitment(baseline.image),
    )
    return follow.FollowOffer(
        grant=SignedFollowGrant(grant=grant, signature=b64u(signer.sign(grant.signing_bytes()))),
        baseline=baseline,
        seed_signature=b64u(signer.sign(baseline.signing_bytes())),
    ).model_dump(mode="json")


# --- SEC MAJOR-2 / R4: HEAD designation is never taken from the grant itself ---


def test_member_key_with_a_self_consistent_grant_is_refused_through_the_relay(mesh):
    from local_operator.network.relay import MeshRefusal

    with pytest.raises(MeshRefusal) as refused:
        _relay_create(mesh, _rogue_offer(mesh, mesh.carrier), via=mesh.carrier)
    assert refused.value.code == "session_create_failed"
    assert not (mesh.home_root / follow.STATE_DIR).exists()


def test_check_offer_refuses_an_undesignated_head(mesh):
    # The pure check alone (before ``enroll``'s recheck) refuses a member key.
    with pytest.raises(TeamFollowRefused):
        follow.check_offer(
            mesh.home_root,
            _rogue_offer(mesh, mesh.carrier),
            create_key=CREATE_KEY,
            requester_device_id=mesh.carrier.device_id,
            team_name="audit",
        )


def test_enrol_rechecks_the_designation_under_the_lock(mesh, monkeypatch):
    real_check = follow.check_offer

    def check_then_undesignate(*args: Any, **kwargs: Any) -> Any:
        checked = real_check(*args, **kwargs)
        monkeypatch.setattr(follow, "HEAD_DESIGNATION", lambda _root, _scope: False)
        return checked

    monkeypatch.setattr(follow, "check_offer", check_then_undesignate)
    assert not create(mesh)
    assert not list((mesh.home_root / follow.STATE_DIR).glob("*.json"))


def test_absent_head_designation_enrols_nothing(mesh, monkeypatch):
    monkeypatch.setattr(follow, "HEAD_DESIGNATION", None, raising=False)
    assert not create(mesh)
    assert not (mesh.home_root / follow.STATE_DIR).exists()


def test_withdrawn_designation_stops_observe(mesh, monkeypatch):
    assert create(mesh)
    save(mesh, description="After")
    monkeypatch.setattr(follow, "HEAD_DESIGNATION", lambda _root, _scope: False)
    with pytest.raises(TeamFollowRefused):
        follow.observe(mesh.home_root, outbox(mesh)[0])
    assert chain(mesh).accepted == [] and chain(mesh).denied is None


def test_withdrawn_designation_stops_restore(mesh, monkeypatch):
    assert create(mesh)
    monkeypatch.setattr(follow, "HEAD_DESIGNATION", lambda _root, _scope: False)
    with pytest.raises(TeamFollowRefused):
        follow.accepted_image(mesh.home_root, receipt(mesh))


# --- SEC MAJOR-3 / REV MAJOR-2 / R2: unsigned input writes nothing ---


def _set_trust(m: Mesh, **fields: Any) -> None:
    record = store.load(m.network_id, m.home_root)
    for key, value in fields.items():
        setattr(record, key, value)
    store.save(record, m.home_root)


@pytest.mark.parametrize("window", [{"trust": "untrusted"}, {"stale": "refused_by_peers"}])
def test_unsigned_proof_in_a_transient_trust_window_writes_nothing(mesh, window):
    assert create(mesh)
    save(mesh, description="After")
    before = follow.chain_path(mesh.home_root, receipt(mesh).chain_id).read_bytes()
    _set_trust(mesh, **window)
    unsigned = {**outbox(mesh)[0], "signature": b64u(b"\0" * 64)}
    reply = HomeRelay(mesh, mesh.carrier.device_id).request(
        {"phase": "follow", "version": 1, "proofs": [unsigned]}, 1
    )
    assert reply["detail"]["outcomes"] == ["refused"]
    assert follow.chain_path(mesh.home_root, receipt(mesh).chain_id).read_bytes() == before
    # A genuine proof during the window is retryable, never a denial ...
    with pytest.raises(TeamFollowRefused):
        follow.observe(mesh.home_root, outbox(mesh)[0])
    assert chain(mesh).denied is None
    # ... and is accepted once trust recovers.
    _set_trust(mesh, trust="active", stale=None)
    assert follow.observe(mesh.home_root, outbox(mesh)[0]) == "accepted"


def test_second_baseline_for_one_scope_fails_the_create_closed(mesh):
    assert create(mesh)
    base = mesh.evidence.baseline
    other = FollowBaseline(
        scope=base.scope, seed_receipt=commitment("another-seed"), image=base.image
    )
    second = offer(mesh, baseline=other, binding_id="second")
    target = mesh.home_root / "sessions" / "000000000002"
    assert not bind_session_attachment(
        target,
        agent="",
        team="audit",
        root=mesh.home_root,
        follow_offer={"offer": second, "create_key": CREATE_KEY, "requester": mesh.head.device_id},
    )
    assert len(list((mesh.home_root / follow.STATE_DIR).glob("*.json"))) == 1
    # An unsigned proof can therefore never poison two chains.
    unsigned = {**sign(mesh, _publication(mesh, "X"), _image(mesh, "X"))}
    unsigned["signature"] = b64u(b"\0" * 64)
    with pytest.raises(TeamFollowRefused):
        follow.observe(mesh.home_root, unsigned)
    assert chain(mesh).denied is None


def _image(m: Mesh, description: Any, **team: Any) -> FollowImage:
    base = m.evidence.baseline.image
    return base.model_copy(update={"team": {**base.team, "description": description, **team}})


def _publication(m: Mesh, description: Any, *, sequence: int = 1, **team: Any) -> Publication:
    base = m.evidence.baseline
    return Publication(
        scope=base.scope,
        sequence=sequence,
        predecessor_id=base.predecessor_id(),
        before_commitment=base.image.digest(),
        after_commitment=_image(m, description, **team).digest(),
    )


# --- SEC MAJOR-4 / R5: enrolment is bound to its own session ---


@pytest.mark.asyncio
async def test_fork_does_not_inherit_enrolment(mesh):
    assert create(mesh)
    child = mesh.home_root / "sessions" / "0000000000f1"
    child.mkdir(parents=True)
    write_session_attachment(child, agent="", team="audit", goal="")
    move_team.inherit_fork_binding(session_dir(mesh), child)
    raw = json.loads((child / move_team.LOCAL_BINDING_NAME).read_text("utf-8"))[move_team.KEY]
    assert follow.FOLLOW_KEY not in raw
    save(mesh, description="After")
    deliver(mesh)
    forked = Session(
        model=MODEL,
        stream_fn=ScriptedStream([[]]),
        tools=[],
        transcript=Transcript(child),
        cwd=str(mesh.home_root),
        system_blocks_provider=lambda: [],
        agent_registry=AgentRegistry(mesh.home_root),
        team_registry=TeamRegistry(mesh.home_root),
    )
    try:
        # Not managed, adopts nothing, and cannot run team work as a follower.
        authority = forked._team_authority if hasattr(forked, "_team_authority") else None
        assert authority is None or authority.follow is None
        assert forked.active_team is None or forked.active_team.description == "Before"
        with pytest.raises(AttachmentUnavailable):
            await forked.prompt("work")
    finally:
        await forked.dispose()


def test_rebind_marker_refuses_a_direct_runtime_bind(mesh):
    # The bind seam itself (not only ``restore_bound``) refuses a marked binding.
    assert create(mesh)
    child = mesh.home_root / "sessions" / "0000000000f2"
    child.mkdir(parents=True)
    write_session_attachment(child, agent="", team="audit", goal="")
    move_team.inherit_fork_binding(session_dir(mesh), child)
    teams = TeamRegistry(mesh.home_root)
    with pytest.raises(move_team.TeamIdentityRefused) as resolved:
        move_team.restore_bound(child, "audit", teams)
    assert resolved.value.follow_state == "refused"
    team = teams.get_team_by_name("audit")
    assert team is not None
    with pytest.raises(move_team.TeamIdentityRefused) as refused:
        move_team.bind_runtime_authority(
            child, team, teams, AgentRegistry(mesh.home_root), restoring=True
        )
    assert refused.value.follow_state == "refused"


@pytest.mark.asyncio
async def test_receipt_for_another_session_is_not_enrolled_and_denied(mesh):
    assert create(mesh)
    copy = mesh.home_root / "sessions" / "0000000000c1"
    copy.mkdir(parents=True)
    write_session_attachment(copy, agent="", team="audit", goal="")
    (copy / move_team.LOCAL_BINDING_NAME).write_bytes(
        (session_dir(mesh) / move_team.LOCAL_BINDING_NAME).read_bytes()
    )
    save(mesh, description="After")
    deliver(mesh)
    stream = ScriptedStream([[]])
    copied = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(copy),
        cwd=str(mesh.home_root),
        system_blocks_provider=lambda: [],
        agent_registry=AgentRegistry(mesh.home_root),
        team_registry=TeamRegistry(mesh.home_root),
    )
    try:
        assert copied.active_team is None
        monkey_ordering(True)
        with pytest.raises(AttachmentUnavailable):
            await copied.prompt("work")
        assert stream.requests == []
    finally:
        monkey_ordering(None)
        await copied.dispose()


def monkey_ordering(value: Any) -> None:
    # The ordering check passing must not rescue a receipt bound elsewhere.
    follow.HANDOFF_ORDERING = (lambda _receipt: True) if value else None


# --- SEC MAJOR-1 / REV MAJOR-6 / R3: the gate reads the durable binding and
# sits at the provider send and child start ---


class _FlakyRegistry:
    def __init__(self, monkeypatch: Any) -> None:
        self.calls = 0
        real = AgentRegistry.require_complete_metadata

        def flaky(registry: Any) -> None:
            self.calls += 1
            if self.calls == 1:
                from local_operator.session.errors import ProfileRegistryUnavailable

                raise ProfileRegistryUnavailable(1)
            real(registry)

        monkeypatch.setattr(AgentRegistry, "require_complete_metadata", flaky)


@pytest.mark.asyncio
@pytest.mark.parametrize("switch", [True, False])
async def test_registry_gap_then_reresolve_makes_no_provider_send(mesh, monkeypatch, switch):
    assert create(mesh)
    monkeypatch.setattr(teams_module, "_TEAM_FOLLOW_PUBLICATION_ENABLED", switch)
    _FlakyRegistry(monkeypatch)
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]] * 4)
    flaky = session(mesh)
    flaky._stream_fn = stream
    try:
        with pytest.raises(AttachmentUnavailable):
            await flaky.prompt("do managed work")
        assert stream.requests == []
    finally:
        await flaky.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "opener", ["wake", "peer_wake", "steering_wake", "job_result", "resume_catchup", "monitor"]
)
async def test_every_turn_opener_is_denied_before_the_turn(mesh, opener):
    assert create(mesh)
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]] * 4)
    warm = session(mesh)
    warm._stream_fn = stream
    try:
        message = Message(role="user", content=[TextContent(text="wake up")])
        with pytest.raises(AttachmentUnavailable):
            await warm._prompt_messages([message], opener=opener)
        assert stream.requests == []
    finally:
        await warm.dispose()


@pytest.mark.asyncio
async def test_provider_send_gate_holds_when_admission_is_bypassed(mesh, monkeypatch):
    assert create(mesh)
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]] * 4)
    warm = session(mesh)
    warm._stream_fn = stream
    # A path that reaches ``_run_turn`` without either admission gate (e.g. the
    # auto-continuation loop) must still send nothing.
    monkeypatch.setattr(Session, "_require_team_follow_handoff", lambda self: None)
    try:
        message = Message(role="user", content=[TextContent(text="continue")])
        try:
            await warm._run_turn([message], opener="continuation")
        except AttachmentUnavailable:
            pass
        assert stream.requests == []
    finally:
        await warm.dispose()


@pytest.mark.asyncio
async def test_provider_send_gate_refuses_a_receipt_with_the_switch_off(mesh, monkeypatch):
    # Even with ordering available, a receipt under a disabled switch never
    # runs unmanaged at the send itself.
    assert create(mesh)
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]] * 4)
    warm = session(mesh)
    warm._stream_fn = stream
    monkeypatch.setattr(follow, "HANDOFF_ORDERING", lambda _receipt: True)
    monkeypatch.setattr(teams_module, "_TEAM_FOLLOW_PUBLICATION_ENABLED", False)
    monkeypatch.setattr(Session, "_require_team_follow_handoff", lambda self: None)
    try:
        message = Message(role="user", content=[TextContent(text="continue")])
        try:
            await warm._run_turn([message], opener="continuation")
        except AttachmentUnavailable:
            pass
        assert stream.requests == []
    finally:
        await warm.dispose()


@pytest.mark.asyncio
async def test_child_start_is_denied_for_a_managed_parent(mesh, monkeypatch):
    from local_operator.harness import subagent

    assert create(mesh)
    parent = session(mesh)
    built: list[Any] = []

    async def spy(**kwargs: Any) -> Any:
        built.append(kwargs)
        raise RuntimeError("child built")

    monkeypatch.setattr(subagent, "_build_child_session", spy)
    try:
        runner = subagent._make_runner(
            label="child",
            effective_prompt="do it",
            parent_session=parent,
            jobs_manager=cast(Any, SimpleNamespace(get=lambda _id: None)),
            model_spec=None,
        )
        with pytest.raises(AttachmentUnavailable):
            await runner("job-1", None, lambda _text: None)
        assert built == []
    finally:
        await parent.dispose()


# --- REV MAJOR-3 / R7: recovery from a non-chain refusal; missing role pends ---


@pytest.mark.asyncio
async def test_missing_role_is_pending_and_recovers_when_it_lands(mesh, tmp_path):
    assert create(mesh)
    agents = AgentRegistry(mesh.home_root)
    writer = agents.get_agent_by_name("writer")
    assert writer is not None
    role_dir = agents.agents_dir / writer.id
    parked = tmp_path / "parked-writer"
    role_dir.rename(parked)
    cold = session(mesh)
    try:
        assert cold._team_follow_state == "pending"
        assert cold.attachment_restore_notice == (
            "Team audit isn’t active here yet — waiting for a verified update."
        )
        cold._retry_bound_team_for_admission()
        assert cold.active_team is None
        parked.rename(role_dir)
        cold._retry_bound_team_for_admission()
        assert cold.active_team is not None and cold._team_follow_state is None
    finally:
        await cold.dispose()


# --- SEC MINOR-1 / R9: a signed image that is not a team is a typed denial ---


@pytest.mark.asyncio
async def test_signed_image_that_is_not_a_team_is_denied_and_opens_cleanly(mesh):
    assert create(mesh)
    proof = sign(mesh, _publication(mesh, 12345), _image(mesh, 12345))
    assert follow.observe(mesh.home_root, proof) == "denied"
    cold = session(mesh)
    try:
        assert cold.active_team is None and cold._team_follow_state == "refused"
    finally:
        await cold.dispose()


# --- SEC MINOR-2 / REV minor / R10: flag off never loads the module ---


_IMPORT_PROBE = r"""
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

root, leg = Path(sys.argv[1]), sys.argv[2]
from local_operator.network import definitions, identity, relay

me = identity.mint(root, name="probe")
link = SimpleNamespace(device_id=me.device_id, network_id="n", epoch=1)
if leg == "frame":
    try:
        handler = definitions.make_handler(SimpleNamespace(root=root))
        handler(link, {"phase": "follow", "version": 1})
    except definitions.DefinitionsRefused:
        pass
else:
    from local_operator.agents import AgentEditFields, AgentRegistry
    from local_operator.teams import Team, TeamRegistry

    # Not ``_role_fields``: importing this test module would load the follow
    # module itself and blind the probe.
    fields = dict.fromkeys(AgentEditFields.model_fields)
    fields.update(name="probe", description="p", tags=["role"])
    AgentRegistry(root).create_agent(AgentEditFields(**fields))
    TeamRegistry(root).save_team(
        Team(id="t-probe", name="probe", created_date=datetime.now(timezone.utc), manager="probe")
    )
    server = relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    server._warm_after_create = lambda *a, **k: None
    server._engage_locally = lambda *a, **k: ""
    server._prompt_on = lambda *a, **k: {"admitted": True, "state": "ran", "detail": ""}
    link.context = SimpleNamespace(
        capabilities=frozenset({"prompt"}), device_id=me.device_id, network_id="n", epoch=1
    )
    created = server._op_session_create(
        link,
        {"op": "net_session_create", "req": 1, "cwd": "", "team": "probe", "create_key": "k",
         "team_follow": {"anything": True}},
    )
    print("created", bool(created.get("session_id")))
print("IMPORTED" if "local_operator.network.team_follow_adoption" in sys.modules else "CLEAN")
"""


@pytest.mark.parametrize("leg", ["frame", "create"])
def test_flag_off_follow_frame_and_create_key_do_not_import_the_module(tmp_path, leg):
    import os
    import subprocess

    env = {**os.environ, "HOME": str(tmp_path), "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path)}
    done = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE, str(tmp_path), leg],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    lines = done.stdout.strip().splitlines()
    assert lines and lines[-1] == "CLEAN", done.stdout + done.stderr[-2000:]
    if leg == "create":
        assert lines[0] == "created True"  # the frame really reached the bind


# --- SEC MINOR-4 / R11: the single-use marker is keyed on signed content ---


def test_grant_marker_is_keyed_on_signed_content(mesh):
    assert create(mesh)
    grant = follow.FollowOffer.model_validate(offer(mesh)).grant.grant
    marker = hashlib.sha256(grant.signing_bytes()).hexdigest()
    assert (mesh.home_root / follow.STATE_DIR / "bindings" / marker).is_file()


# --- REV MAJOR-6 / R14: one test per guard that fails with that guard reverted ---


def test_enrol_repins_the_head_under_the_lock(mesh, monkeypatch):
    real_check = follow.check_offer

    def check_then_revoke(*args: Any, **kwargs: Any) -> Any:
        checked = real_check(*args, **kwargs)
        _save_network(mesh.home_root, mesh.network_id, mesh.home, [mesh.home, mesh.carrier])
        return checked

    monkeypatch.setattr(follow, "check_offer", check_then_revoke)
    assert not create(mesh)


def test_head_id_with_an_unpinned_key_is_refused(mesh):
    stranger = identity.mint(mesh.home_root.parent / "stranger", name="stranger")
    raw = _rogue_offer(mesh, stranger)
    for part in ("grant",):
        raw[part]["grant"]["scope"]["head_device_id"] = mesh.head.device_id
    raw["baseline"]["scope"]["head_device_id"] = mesh.head.device_id
    # Re-sign the respelled grant and seed with the stranger's key.
    parsed = follow.FollowOffer.model_validate(raw)
    grant, baseline = parsed.grant.grant, parsed.baseline
    grant = grant.model_copy(update={"baseline_id": baseline.predecessor_id()})
    raw = follow.FollowOffer(
        grant=SignedFollowGrant(grant=grant, signature=b64u(stranger.sign(grant.signing_bytes()))),
        baseline=baseline,
        seed_signature=b64u(stranger.sign(baseline.signing_bytes())),
    ).model_dump(mode="json")
    assert not create(mesh, raw, requester=stranger.device_id)


def test_frame_proof_count_bound(mesh):
    assert create(mesh)
    with pytest.raises(TeamFollowRefused):
        follow.handle_frame(mesh.home_root, {"version": 1, "proofs": [{}] * 9})


def test_proof_size_bound(mesh, monkeypatch):
    assert create(mesh)
    save(mesh, description="After")
    monkeypatch.setattr(follow, "MAX_PROOF_BYTES", 256)
    with pytest.raises(TeamFollowRefused):
        follow.observe(mesh.home_root, outbox(mesh)[0])
    assert chain(mesh).accepted == []


def test_gap_buffer_bound(mesh, monkeypatch):
    assert create(mesh)
    for text in ("One", "Two", "Three"):
        save(mesh, description=text)
    monkeypatch.setattr(follow, "MAX_BUFFERED", 1)
    with pytest.raises(TeamFollowRefused):
        follow.observe(mesh.home_root, outbox(mesh)[2])
    assert chain(mesh).buffered == []


def test_grant_envelope_commitment_is_checked(mesh):
    assert not create(mesh, offer(mesh, envelope_commitment=commitment("another-envelope")))


@pytest.mark.asyncio
async def test_adoption_is_a_cas_on_the_checked_binding(mesh, monkeypatch):
    assert create(mesh)
    save(mesh, description="After")
    deliver(mesh)
    detached = {"name": "audit", "detached": True}
    real = move_team._snapshot

    def racing(*args: Any, **kwargs: Any) -> Any:
        result = real(*args, **kwargs)
        move_team._write_local_binding(session_dir(mesh), detached)
        return result

    monkeypatch.setattr(move_team, "_snapshot", racing)
    with pytest.raises(move_team.TeamIdentityRefused):
        team = move_team.restore_bound(session_dir(mesh), "audit", TeamRegistry(mesh.home_root))
        move_team.bind_runtime_authority(
            session_dir(mesh),
            team,
            TeamRegistry(mesh.home_root),
            AgentRegistry(mesh.home_root),
            restoring=True,
        )
    assert binding(mesh) == detached


@pytest.mark.asyncio
async def test_local_role_drift_refuses_adoption(mesh):
    assert create(mesh)
    agents = AgentRegistry(mesh.home_root)
    writer = agents.get_agent_by_name("writer")
    assert writer is not None
    agents.update_agent(writer.id, _role_fields(description="drifted locally"))
    save(mesh, description="After")
    deliver(mesh)
    cold = session(mesh)
    try:
        assert cold.active_team is None and cold._team_follow_state == "refused"
    finally:
        await cold.dispose()


def test_outbound_serves_only_this_devices_own_chains(mesh):
    assert create(mesh)
    save(mesh, description="After")
    cid = receipt(mesh).chain_id
    assert follow.outbound(mesh.head_root, {cid: 0})
    # The same outbox held by a device that is not the scope's HEAD is not served.
    (mesh.head_root / "network" / "identity.json").unlink(missing_ok=True)
    stranger_root = mesh.head_root.parent / "copy"
    (stranger_root / "teams" / TEAM_ID).mkdir(parents=True)
    (stranger_root / "teams" / TEAM_ID / OUTBOX_FILE).write_bytes(
        (mesh.head_root / "teams" / TEAM_ID / OUTBOX_FILE).read_bytes()
    )
    identity.mint(stranger_root, name="stranger")
    assert follow.outbound(stranger_root, {cid: 0}) == []


def test_chain_write_reads_back(mesh, monkeypatch):
    assert create(mesh)
    save(mesh, description="After")
    real = follow._durable_bytes
    monkeypatch.setattr(follow, "_durable_bytes", lambda path, content: real(path, content + b" "))
    with pytest.raises(TeamFollowRefused):
        follow.observe(mesh.home_root, outbox(mesh)[0])


def test_chain_file_must_match_its_id(mesh):
    assert create(mesh)
    cid = receipt(mesh).chain_id
    other = "0" * 64
    follow.chain_path(mesh.home_root, other).write_bytes(
        follow.chain_path(mesh.home_root, cid).read_bytes()
    )
    with pytest.raises(TeamFollowRefused):
        follow.load_chain(mesh.home_root, other)


def test_frame_version_must_be_an_int(mesh):
    with pytest.raises(TeamFollowRefused):
        follow.handle_frame(mesh.home_root, {"version": True})


def test_accepted_team_checks_the_name(mesh):
    assert create(mesh)
    with pytest.raises(TeamFollowRefused):
        follow.accepted_team(mesh.home_root, receipt(mesh), "another-name")


def test_conflicting_baselines_deny_on_an_authenticated_proof(mesh):
    assert create(mesh)
    state = chain(mesh)
    other = state.baseline.model_copy(update={"seed_receipt": commitment("second-seed")})
    forged = state.model_copy(update={"baseline": other})
    follow._save_chain(mesh.home_root, forged)
    save(mesh, description="After")
    assert follow.observe(mesh.home_root, outbox(mesh)[0]) == "denied"
    assert chain(mesh).denied == "conflicting baselines"


def test_empty_edit_is_denied(mesh):
    assert create(mesh)
    base = mesh.evidence.baseline
    empty = Publication(
        scope=base.scope,
        sequence=1,
        predecessor_id=base.predecessor_id(),
        before_commitment=base.image.digest(),
        after_commitment=base.image.digest(),
    )
    assert follow.observe(mesh.home_root, sign(mesh, empty, base.image)) == "denied"
    assert chain(mesh).denied == "empty edit"


@pytest.mark.asyncio
async def test_adoption_carries_explicit_local_unchanged(mesh):
    # REV R7: adoption carries the recorded ownership fact, never sets it.
    assert create(mesh)
    path = session_dir(mesh) / move_team.LOCAL_BINDING_NAME
    raw = json.loads(path.read_text("utf-8"))
    raw[move_team.KEY]["explicit_local"] = False
    path.write_text(json.dumps(raw), "utf-8")
    save(mesh, description="After")
    deliver(mesh)
    cold = session(mesh)
    try:
        assert cold.active_team is not None and cold.active_team.description == "After"
        assert binding(mesh).get("explicit_local") is False
        assert cold._team_authority is not None and not cold._team_authority.explicit_local
    finally:
        await cold.dispose()


# ===========================================================================
# Review round 2 regressions (#5060): unreadable bindings, asides, retirement.
# ===========================================================================

_CORRUPTIONS = ["deleted", "chmod000", "invalid_json", "wrong_shape"]


def _corrupt(m: Mesh, how: str) -> None:
    """Make the session's on-disk binding absent or unreadable, one way each."""
    path = session_dir(m) / move_team.LOCAL_BINDING_NAME
    if how == "deleted":
        path.unlink()
    elif how == "chmod000":
        import os

        if sys.platform == "win32" or os.geteuid() == 0:
            pytest.skip("permission bits do not deny this reader")
        path.chmod(0)
    elif how == "invalid_json":
        path.write_text("{not json", "utf-8")
    else:
        path.write_text(json.dumps({"other": 1}), "utf-8")


# --- SEC MAJOR-5 / REV MAJOR-A: an unreadable or deleted binding never opens a gate ---


@pytest.mark.asyncio
@pytest.mark.parametrize("how", _CORRUPTIONS)
async def test_unreadable_binding_keeps_the_provider_send_closed(mesh, monkeypatch, how):
    assert create(mesh)
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]] * 4)
    warm = session(mesh)
    warm._stream_fn = stream
    assert warm.active_team is not None and warm._team_authority is not None
    # Admission bypassed, and the binding goes bad AFTER the turn-start restore:
    # only the gate at the send itself stands between the turn and the model.
    monkeypatch.setattr(Session, "_require_team_follow_handoff", lambda self: None)
    real = Session._reresolve_unresolved_attachment
    corrupted: list[bool] = []

    def then_corrupt(self: Session) -> Any:
        result = real(self)
        if not corrupted:  # Once: the hook can run again within the turn.
            _corrupt(mesh, how)
            corrupted.append(True)
        return result

    monkeypatch.setattr(Session, "_reresolve_unresolved_attachment", then_corrupt)
    try:
        message = Message(role="user", content=[TextContent(text="continue")])
        try:
            await warm._run_turn([message], opener="continuation")
        except AttachmentUnavailable:
            pass
        assert stream.requests == []
    finally:
        await warm.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("how", _CORRUPTIONS)
async def test_unreadable_binding_keeps_child_start_closed(mesh, monkeypatch, how):
    from local_operator.harness import subagent

    assert create(mesh)
    parent = session(mesh)
    assert parent._team_authority is not None and parent._team_authority.follow is not None
    _corrupt(mesh, how)
    built: list[Any] = []

    async def spy(**kwargs: Any) -> Any:
        built.append(kwargs)
        raise RuntimeError("child built")

    monkeypatch.setattr(subagent, "_build_child_session", spy)
    try:
        runner = subagent._make_runner(
            label="child",
            effective_prompt="do it",
            parent_session=parent,
            jobs_manager=cast(Any, SimpleNamespace(get=lambda _id: None)),
            model_spec=None,
        )
        with pytest.raises(AttachmentUnavailable):
            await runner("job-1", None, lambda _text: None)
        assert built == []
    finally:
        await parent.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("how", _CORRUPTIONS)
async def test_unreadable_binding_refuses_a_full_prompt(mesh, how):
    assert create(mesh)
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]] * 4)
    warm = session(mesh)
    warm._stream_fn = stream
    assert warm.active_team is not None
    _corrupt(mesh, how)
    try:
        with pytest.raises((AttachmentUnavailable, move_team.TeamIdentityRefused)):
            await warm.prompt("managed work")
        assert stream.requests == []
    finally:
        await warm.dispose()


def _bare_gate_owner(directory: Path) -> Any:
    """Just what the dispatch gate reads: nothing managed in memory."""
    return SimpleNamespace(
        _transcript=SimpleNamespace(directory=directory),
        _team_authority=None,
        _team_follow_state=None,
        active_team=None,
        _unresolved_team=None,
    )


def test_unreadable_binding_with_the_switch_on_denies_without_memory(mesh):
    assert create(mesh)
    _corrupt(mesh, "invalid_json")
    with pytest.raises(AttachmentUnavailable):
        Session._deny_unordered_managed_work(_bare_gate_owner(session_dir(mesh)))


_SWITCH_OFF_PROBE = r"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

directory = Path(sys.argv[1]) / "sessions" / "000000000009"
directory.mkdir(parents=True)
from local_operator import teams
from local_operator.network import move_team
from local_operator.session.session import Session

assert teams._TEAM_FOLLOW_PUBLICATION_ENABLED is False
(directory / move_team.LOCAL_BINDING_NAME).write_text("{not json", "utf-8")
owner = SimpleNamespace(
    _transcript=SimpleNamespace(directory=directory),
    _team_authority=None,
    _team_follow_state=None,
    active_team=None,
    _unresolved_team=None,
)
print("binding", move_team.managed_binding(directory))
print("gate", Session._deny_unordered_managed_work(owner))
print("IMPORTED" if "local_operator.network.team_follow_adoption" in sys.modules else "CLEAN")
"""


def test_switch_off_unreadable_binding_is_unchanged_and_imports_nothing(tmp_path):
    import os
    import subprocess

    env = {**os.environ, "HOME": str(tmp_path), "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path)}
    done = subprocess.run(
        [sys.executable, "-c", _SWITCH_OFF_PROBE, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    lines = done.stdout.strip().splitlines()
    assert lines == ["binding None", "gate None", "CLEAN"], done.stdout + done.stderr[-2000:]


# --- SEC MINOR-6: an aside is a provider send under the managed context ---


@pytest.mark.asyncio
async def test_aside_on_a_managed_session_sends_nothing(mesh):
    assert create(mesh)
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]] * 4)
    warm = session(mesh)
    warm._stream_fn = stream
    try:
        with pytest.raises(AttachmentUnavailable):
            await warm.complete_aside([Message(role="user", content=[TextContent(text="btw?")])])
        assert stream.requests == []
    finally:
        await warm.dispose()


# --- REV MINOR-3: the rebind marker alone makes a binding managed, and denies ---


def _forked_child(m: Mesh) -> Path:
    child = m.home_root / "sessions" / "0000000000f3"
    child.mkdir(parents=True)
    write_session_attachment(child, agent="", team="audit", goal="")
    move_team.inherit_fork_binding(session_dir(m), child)
    return child


def test_rebind_marker_alone_is_a_managed_binding(mesh):
    assert create(mesh)
    child = _forked_child(mesh)
    managed = move_team.managed_binding(child)
    assert managed is not None and follow.FOLLOW_KEY not in managed


def test_gate_denies_a_marker_without_a_receipt(mesh):
    assert create(mesh)
    child = _forked_child(mesh)
    with pytest.raises(AttachmentUnavailable):
        Session._deny_unordered_managed_work(_bare_gate_owner(child))


# --- REV MAJOR-B: a retired chain is a tombstone, not a permanent block ---


def _retire(m: Mesh) -> str:
    cid = receipt(m).chain_id
    follow.retire(m.home_root, cid)
    return cid


def _enrol_fresh(m: Mesh, name: str, raw: dict[str, Any]) -> Path:
    target = m.home_root / "sessions" / name
    assert bind_session_attachment(
        target,
        agent="",
        team="audit",
        root=m.home_root,
        follow_offer={"offer": raw, "create_key": CREATE_KEY, "requester": m.head.device_id},
    )
    return target


def test_fresh_enrolment_on_the_same_baseline_after_retire(mesh):
    assert create(mesh)
    old = receipt(mesh)
    cid = _retire(mesh)
    fresh = _enrol_fresh(mesh, "0000000000a1", offer(mesh, binding_id="after-retire"))
    renewed = follow.parse_receipt(
        json.loads((fresh / move_team.LOCAL_BINDING_NAME).read_text("utf-8"))[move_team.KEY][
            follow.FOLLOW_KEY
        ]
    )
    state = follow.load_chain(mesh.home_root, cid)
    assert renewed.chain_id == cid and state is not None and state.denied is None
    assert follow.accepted_image(mesh.home_root, renewed)[0] == 0
    # The tombstoned incarnation is not revived: its receipt never resolves again.
    with pytest.raises(TeamFollowRefused):
        follow.accepted_image(mesh.home_root, old)


def test_fresh_enrolment_on_a_new_baseline_after_retire(mesh):
    assert create(mesh)
    cid = _retire(mesh)
    base = mesh.evidence.baseline
    other = FollowBaseline(scope=base.scope, seed_receipt=commitment("reseed"), image=base.image)
    fresh = _enrol_fresh(mesh, "0000000000a2", offer(mesh, baseline=other, binding_id="new-base"))
    renewed = follow.parse_receipt(
        json.loads((fresh / move_team.LOCAL_BINDING_NAME).read_text("utf-8"))[move_team.KEY][
            follow.FOLLOW_KEY
        ]
    )
    assert renewed.chain_id != cid
    # A genuine proof on the retired lineage is refused and touches neither chain.
    save(mesh, description="After")
    retired_before = follow.chain_path(mesh.home_root, cid).read_bytes()
    live_before = follow.chain_path(mesh.home_root, renewed.chain_id).read_bytes()
    assert follow.observe(mesh.home_root, outbox(mesh)[0]) == "denied"
    assert follow.chain_path(mesh.home_root, cid).read_bytes() == retired_before
    assert follow.chain_path(mesh.home_root, renewed.chain_id).read_bytes() == live_before
    assert follow.interest(mesh.home_root) == {renewed.chain_id: 0}
    # ... and the new lineage is followed: the tombstone beside it is no
    # "conflicting baseline".
    step = _publication(mesh, "After").model_copy(update={"predecessor_id": other.predecessor_id()})
    assert follow.observe(mesh.home_root, sign(mesh, step, _image(mesh, "After"))) == "accepted"
    assert follow.interest(mesh.home_root) == {renewed.chain_id: 1}


def test_proof_to_a_retired_chain_is_refused(mesh):
    assert create(mesh)
    cid = _retire(mesh)
    save(mesh, description="After")
    before = follow.chain_path(mesh.home_root, cid).read_bytes()
    assert follow.observe(mesh.home_root, outbox(mesh)[0]) == "denied"
    assert follow.chain_path(mesh.home_root, cid).read_bytes() == before
    with pytest.raises(TeamFollowRefused):
        follow.accepted_image(mesh.home_root, receipt(mesh))
