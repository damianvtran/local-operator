"""The authorisation chokepoint: the tables' totality and every refusal path."""

from __future__ import annotations

from typing import Any, get_args

import pytest

from local_operator.network import authorizer as az
from local_operator.network import types

NETWORK = "n_0123456789abcdef01234567"


def control_ops() -> tuple[str, ...]:
    """The session plane's op names, read from the ONE declaration of them.

    Imported here rather than re-listed, because a hand-kept copy of the session
    vocabulary would be the second spelling that makes the totality test agree with
    itself while disagreeing with the wire.
    """
    from local_operator.mobile.types import ControlOp

    return get_args(ControlOp)


class FakeState(az.NetworkState):
    def __init__(self, *, epoch: int = 1, sessions: set[str] | None = None, present: bool = True):
        self.epoch = epoch
        self.sessions = sessions or set()
        self.present = present

    def network(self, network_id: str) -> types.NetworkRecord | None:
        if not self.present:
            return None
        return types.NetworkRecord(network_id=network_id, name="home-net", epoch=self.epoch)

    def local_session_ids(self) -> set[str]:
        return self.sessions


class FakeAudit:
    def __init__(self) -> None:
        self.events: list[Any] = []

    def record(self, event: Any) -> None:
        self.events.append(event)

    def names(self) -> list[str]:
        return [event.event for event in self.events]


def link(
    *,
    capabilities: set[str] | None = None,
    phase: str = "member",
    epoch: int = 1,
    device_id: str = "d_" + "b" * 32,
) -> types.LinkContext:
    return types.LinkContext(
        link_id="l1",
        device_id=device_id,
        instance_id="i_1",
        network_id=NETWORK,
        epoch=epoch,
        capabilities=frozenset(capabilities if capabilities is not None else {"list", "view"}),
        phase=phase,  # type: ignore[arg-type]
        peer_addr="127.0.0.1:1",
    )


def make(
    *, state: FakeState | None = None, audit: FakeAudit | None = None
) -> tuple[az.Authorizer, FakeAudit]:
    audit = audit or FakeAudit()
    return az.Authorizer(state or FakeState(), audit), audit


# ---------------------------------------------------------------------------
# Totality — the guard that makes a chokepoint worth having
# ---------------------------------------------------------------------------


def test_the_op_capability_tables_are_total() -> None:
    """Fails BY NAME, and the failure it prevents is a *permissive default*.

    Every session-plane op (``ControlOp``), every peer-scope op (``NET_OPS``) and
    every pair op must have a decided authorisation. A new op added without one is
    refused at runtime AND named here.
    """
    missing = az.op_tables_are_total()
    assert missing == [], f"ops with no capability decision: {missing}"


def test_the_totality_check_fails_by_name_when_an_entry_is_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PROVE THE TEST CAN FAIL: drop one entry and the guard names it."""
    monkeypatch.delitem(types.OP_CAPABILITY, "net_catalog")
    assert "net_catalog" in az.op_tables_are_total()


def test_a_local_op_in_the_peer_table_is_a_bug_not_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(types.OP_CAPABILITY, "net_status", "view")
    reported = az.op_tables_are_total()
    assert any("net_status" in entry for entry in reported)


def test_the_vocabulary_is_the_one_agreed_set() -> None:
    """The agreed set, and the rejected draft names are absent.

    ``approve`` and ``unattended`` joined in the remote-onboarding slice (a),
    and ``update`` joined in S1 of the mesh rolling updates (a per-member,
    receiver-side grant — no role carries it); this pin is deliberately a
    full-set equality so a FOURTEENTH name cannot appear without moving it, and
    so the three shipped additions are visible in the diff rather than implied.
    """
    assert types.CAPABILITIES == frozenset(
        {
            "broker_credential",
            "admin",
            "list",
            "view",
            "prompt",
            "steer",
            "stop",
            "slash",
            "delete",
            "move",
            "approve",
            "unattended",
            "update",
            "workset_import",
        }
    )
    for rejected in ("broker:request", "broker:grant", "member:admin", "trust"):
        assert rejected not in types.CAPABILITIES


def test_every_table_value_is_a_real_capability() -> None:
    for op, capability in types.OP_CAPABILITY.items():
        if capability is not None:
            assert capability in types.CAPABILITIES, op
    for op, capability in types.INNER_OP_CAPABILITY.items():
        assert capability in types.CAPABILITIES, op


def test_every_control_op_has_an_inner_capability() -> None:
    for name in control_ops():
        assert name in types.INNER_OP_CAPABILITY, name


def test_roles_are_the_documented_sets() -> None:
    assert types.ROLE_CAPABILITIES["read"] == frozenset({"list", "view"})
    assert "prompt" not in types.ROLE_CAPABILITIES["read"]
    assert "admin" in types.ROLE_CAPABILITIES["admin"]
    # Everything but ``workset_import`` (security-lead ruling, #4245): accepting a
    # peer's working files is granted per member on the receiving device, never by role.
    assert types.ROLE_CAPABILITIES["admin"] == types.CAPABILITIES - {"workset_import"}


# ---------------------------------------------------------------------------
# The refusals
# ---------------------------------------------------------------------------


def test_read_role_cannot_prompt_steer_stop_or_slash() -> None:
    """Four refusals, four audit records — and the read member never gets past the
    chokepoint, which is the point of having one.

    The ops travel as ``net_forward`` carriers, which is the only shape in which a
    session-plane op can arrive over a link — so this is the real request, not a
    stand-in for it.
    """
    authorizer, audit = make(state=FakeState(sessions={"s_local"}))
    read_link = link(capabilities={"list", "view"})
    for op in ("prompt", "steer", "abort", "slash"):
        with pytest.raises(types.Refusal) as excinfo:
            authorizer.check(
                read_link,
                {"op": "net_forward", "req": 1, "frame": {"op": op, "session_id": "s_local"}},
            )
        assert excinfo.value.code == "not_authorised"
    assert audit.names().count("authorisation_refused") == 4
    assert all(event.cause == "capability_denied" for event in audit.events)


def test_read_role_may_list_and_view() -> None:
    authorizer, _audit = make()
    read_link = link(capabilities={"list", "view"})
    assert authorizer.check(read_link, {"op": "net_catalog", "req": 1}).action == "net_catalog"
    assert authorizer.check(read_link, {"op": "net_member_list", "req": 2}).action == (
        "net_member_list"
    )


def test_net_forward_resolves_to_the_inner_op_capability() -> None:
    """A carrier is not an authorisation bypass: the inner op's capability is what
    is required, and a read member carrying ``prompt`` is refused."""
    authorizer, _audit = make()
    read_link = link(capabilities={"list", "view"})
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(
            read_link,
            {"op": "net_forward", "req": 1, "frame": {"op": "prompt", "session_id": "s1"}},
        )
    assert excinfo.value.code == "not_authorised"
    assert authorizer.effective_op(read_link, {"op": "net_forward", "frame": {"op": "abort"}}) == (
        "abort"
    )


def test_a_forwarded_op_with_no_decision_is_refused_rather_than_carried() -> None:
    authorizer, _audit = make()
    drive_link = link(capabilities=set(types.ROLE_CAPABILITIES["drive"]))
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(drive_link, {"op": "net_forward", "req": 1, "frame": {"op": "teleport"}})
    assert excinfo.value.code == "unknown_op"


def test_an_unknown_op_is_refused() -> None:
    authorizer, _audit = make()
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(), {"op": "net_do_everything", "req": 1})
    assert excinfo.value.code == "unknown_op"


def test_a_frame_with_no_op_is_a_protocol_error() -> None:
    authorizer, _audit = make()
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(), {"req": 1})
    assert excinfo.value.code == "protocol_error"


def test_a_frame_claiming_local_locality_is_a_protocol_error() -> None:
    """The spine's rule: a command that arrives over a peer link claiming ``local``
    is a protocol error, not a softer path."""
    authorizer, _audit = make()
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(), {"op": "net_catalog", "req": 1, "locality": "local"})
    assert excinfo.value.code == "protocol_error"


def test_a_frame_that_omits_locality_is_read_as_remote() -> None:
    authorizer, _audit = make()
    assert authorizer.check(link(), {"op": "net_catalog", "req": 1}).action == "net_catalog"


def test_a_local_op_over_a_peer_link_is_refused() -> None:
    authorizer, _audit = make()
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(), {"op": "net_init", "req": 1})
    assert excinfo.value.code == "unknown_op"


def test_a_stale_epoch_is_refused() -> None:
    authorizer, _audit = make(state=FakeState(epoch=5))
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(epoch=4), {"op": "net_catalog", "req": 1, "epoch": 4})
    assert excinfo.value.code == "epoch_stale"


def test_a_rotation_is_admitted_by_the_epoch_gate() -> None:
    """A ``net_epoch`` frame carries the epoch we do NOT have yet, and that is the point.

    Measured on a real link, before this rule: a rotation to epoch 2 reached a peer at
    epoch 1 and was refused ``epoch_stale`` by this gate — the check required the
    frame's own epoch to equal the receiver's, which no rotation can ever satisfy.
    The consequence was that NO member removal propagated over a live link to anyone,
    so a removed device was never told it had been removed (QA round 3, Q-R3-2).

    The gate keeps its purpose: the LINK must be at the epoch the record holds. What a
    rotation's epoch means is the apply path's rule (§8.1 step 4), and the two used to
    be two copies of one rule that disagreed.
    """
    authorizer, _audit = make(state=FakeState(epoch=1))
    granted = authorizer.check(
        link(epoch=1, capabilities={"admin"}), {"op": "net_epoch", "req": 1, "epoch": 2}
    )
    assert granted.action == "net_epoch"


def test_a_rotation_on_a_link_that_is_not_at_our_epoch_is_still_refused() -> None:
    """The half that must NOT move: a rotation arriving on a link authenticated against
    an epoch this record no longer holds is refused before the frame is read."""
    authorizer, _audit = make(state=FakeState(epoch=5))
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(
            link(epoch=4, capabilities={"admin"}), {"op": "net_epoch", "req": 1, "epoch": 6}
        )
    assert excinfo.value.code == "epoch_stale"


@pytest.mark.parametrize("op", sorted(az.EPOCH_ANNOUNCING_OPS))
def test_every_epoch_announcing_frame_is_admitted_while_one_epoch_ahead(op: str) -> None:
    """WALKED OVER THE SET, because this defect has now shipped TWICE.

    The rotation was the first (QA round 3, Q-R3-2) and the admin panic the second
    (QA round 1 trust & operations, Q-R1-1: every peer refused it ``epoch_stale``
    while the receipt said ``ok: true``). Both are frames whose own ``epoch`` field
    is the one the receiver does not hold yet, so the equality rule refuses them by
    construction — and the fix for the first was written as a name-by-name exception,
    which is exactly how the second arrived unnoticed. Parametrizing over
    ``EPOCH_ANNOUNCING_OPS`` means the next frame of this class is covered by adding
    one name where the rule lives, and that a name removed from the set fails HERE.
    """
    authorizer, _audit = make(state=FakeState(epoch=1))
    granted = authorizer.check(
        link(epoch=1, capabilities={"admin", "list"}), {"op": op, "req": 1, "epoch": 2}
    )
    assert granted.action == op


@pytest.mark.parametrize("op", sorted(az.EPOCH_ANNOUNCING_OPS))
def test_an_epoch_announcing_frame_on_a_stale_link_is_refused(op: str) -> None:
    """The gate keeps its teeth for the whole class: the LINK must be at the epoch the
    record holds, whatever the frame announces. This is what stops a frame from a
    link established against an older key from acting on this device."""
    authorizer, _audit = make(state=FakeState(epoch=5))
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(
            link(epoch=4, capabilities={"admin", "list"}), {"op": op, "req": 1, "epoch": 6}
        )
    assert excinfo.value.code == "epoch_stale"


def test_a_network_this_device_left_refuses_the_link() -> None:
    authorizer, _audit = make(state=FakeState(present=False))
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(), {"op": "net_catalog", "req": 1})
    assert excinfo.value.code == "not_a_member"


def test_a_session_on_a_third_device_is_refused_not_forwarded() -> None:
    authorizer, _audit = make(state=FakeState(sessions={"s_local"}))
    admin_link = link(capabilities=set(types.ROLE_CAPABILITIES["admin"]))
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(
            admin_link,
            {"op": "net_forward", "req": 1, "frame": {"op": "prompt", "session_id": "s_other"}},
        )
    assert excinfo.value.code == "not_authorised"
    granted = authorizer.check(
        admin_link,
        {"op": "net_forward", "req": 2, "frame": {"op": "prompt", "session_id": "s_local"}},
    )
    assert granted.session_id == "s_local"


@pytest.mark.parametrize("op", ["net_session_peek", "net_session_history"])
def test_a_stray_inner_frame_cannot_launder_the_outer_session_id(op: str) -> None:
    """PR #3831 review: the scope check read an inner ``frame`` dict for EVERY op,
    while these handlers read the OUTER ``session_id`` — so an owned inner id
    granted a frame whose outer id escaped ``sessions/``. Only the carriers are
    judged by their inner frame now."""
    authorizer, _audit = make(state=FakeState(sessions={"s_local"}))
    viewer = link(capabilities={"list", "view"})
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(
            viewer,
            {
                "op": op,
                "req": 1,
                "session_id": "../outside",
                "frame": {"session_id": "s_local"},
            },
        )
    assert excinfo.value.code == "not_authorised"
    granted = authorizer.check(
        viewer, {"op": op, "req": 2, "session_id": "s_local", "frame": {"session_id": "x"}}
    )
    assert granted.session_id == "s_local"


@pytest.mark.parametrize("shape", [{"head": 1}, {"query": "q", "regex": True}, {"digest": True}])
def test_remote_peek_shapes_need_view_and_an_owned_session(shape: dict[str, Any]) -> None:
    authorizer, _audit = make(state=FakeState(sessions={"s_local"}))
    frame = {"op": "net_session_peek", "req": 1, "session_id": "s_local", **shape}
    with pytest.raises(types.Refusal) as no_view:
        authorizer.check(link(capabilities={"list"}), frame)
    assert no_view.value.code == "not_authorised"

    viewer = link(capabilities={"list", "view"})
    with pytest.raises(types.Refusal) as wrong_owner:
        authorizer.check(viewer, {**frame, "session_id": "s_elsewhere"})
    assert wrong_owner.value.code == "not_authorised"
    assert authorizer.check(viewer, frame).session_id == "s_local"


def test_a_stream_send_is_still_scoped_by_the_frame_it_carries() -> None:
    """The other carrier keeps its inner read: a stream's ``send`` names no
    outer session, and the frame it forwards is what reaches the owner."""
    authorizer, _audit = make(state=FakeState(sessions={"s_local"}))
    viewer = link(capabilities={"list", "view"})
    frame = {"op": "net_stream", "req": 1, "action": "send", "stream": "st1"}
    with pytest.raises(types.Refusal):
        authorizer.check(viewer, {**frame, "frame": {"op": "x", "session_id": "s_other"}})
    granted = authorizer.check(viewer, {**frame, "frame": {"op": "x", "session_id": "s_local"}})
    assert granted.session_id == "s_local"


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------


def test_pair_ops_are_refused_on_a_member_link_and_member_ops_on_a_pair_link() -> None:
    """The rule asserted in BOTH directions, so a pair op cannot become a
    pre-membership general-purpose op."""
    authorizer, _audit = make()
    for op in types.NET_PAIR_OPS:
        with pytest.raises(types.Refusal) as excinfo:
            authorizer.check(link(), {"op": op, "req": 1})
        assert excinfo.value.code == "phase_forbidden"
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(phase="pair"), {"op": "net_catalog", "req": 1})
    assert excinfo.value.code == "phase_forbidden"
    # A pair op IS dispatchable in the pair phase, with no capability required.
    granted = authorizer.check(link(phase="pair"), {"op": "net_pair_ready", "req": 1})
    assert granted.capability is None


def test_reconcile_phase_admits_only_two_ops() -> None:
    authorizer, _audit = make(state=FakeState(epoch=8))
    reconcile = link(phase="reconcile", epoch=7, capabilities=set(types.ROLE_CAPABILITIES["admin"]))
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(
            reconcile,
            {
                "op": "net_forward",
                "req": 1,
                "epoch": 7,
                "frame": {"op": "prompt", "session_id": "s"},
            },
        )
    assert excinfo.value.code == "phase_forbidden"
    assert authorizer.check(reconcile, {"op": "net_reconcile", "req": 2, "epoch": 7}).action == (
        "net_reconcile"
    )
    assert authorizer.check(reconcile, {"op": "ping", "req": 3, "epoch": 7}).action == "ping"


def test_net_bye_needs_a_member_but_no_capability() -> None:
    authorizer, _audit = make()
    granted = authorizer.check(link(capabilities=set()), {"op": "net_bye", "req": 1})
    assert granted.action == "net_bye"
    assert granted.capability is None


def test_the_wire_only_ever_gets_a_sentence() -> None:
    """The peer is told that it was refused, never which of membership, epoch or
    capability failed; the real cause is in the local audit record."""
    authorizer, audit = make()
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(
            link(capabilities={"view"}), {"op": "net_forward", "req": 1, "frame": {"op": "prompt"}}
        )
    sentence = excinfo.value.sentence
    assert "prompt" in sentence  # the peer may know what IT asked for
    assert NETWORK not in sentence
    assert audit.events[-1].detail["capability"] == "prompt"


# ---------------------------------------------------------------------------
# The move carve-outs (mesh build plan §1.3, P0)
# ---------------------------------------------------------------------------

DEST = "d_" + "d" * 32
THIRD = "d_" + "e" * 32
#: The device a replica on this one was synced FROM (the push's sender).
OWNER = "d_" + "f" * 32


class TombstoneState(FakeState):
    """A source that has handed ``s_moved`` to :data:`DEST`."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tombstones = {"s_moved": {"device_id": DEST, "moved_at": 1.0}}

    def session_tombstones(self) -> dict[str, dict[str, Any]]:
        return self.tombstones


def _move(phase: str, session_id: str = "s_moved") -> dict[str, Any]:
    return {"op": "net_session_move", "req": 1, "phase": phase, "session_id": session_id}


@pytest.mark.parametrize("phase", sorted(types.MOVE_PHASES_AFTER_HANDOFF))
def test_the_taker_may_ask_about_a_session_this_device_handed_it(phase: str) -> None:
    """``status``/``ready``/``done`` reach a source that no longer lists the id —
    the §6.5 recovery is exactly "ask the source what happened"."""
    authorizer, _audit = make(state=TombstoneState())
    granted = authorizer.check(link(capabilities={"move"}, device_id=DEST), _move(phase))
    assert granted.session_id == "s_moved"


def test_a_third_device_may_not_ask_about_a_handed_away_session() -> None:
    authorizer, audit = make(state=TombstoneState())
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(capabilities={"move"}, device_id=THIRD), _move("status"))
    assert excinfo.value.code == "not_authorised"
    assert "authorisation_refused" in audit.names()


def test_prepare_is_never_carved_out_even_for_the_taker() -> None:
    """Preparing a session this device no longer holds would make two writers."""
    authorizer, _audit = make(state=TombstoneState())
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(capabilities={"move"}, device_id=DEST), _move("prepare"))
    assert excinfo.value.code == "not_authorised"


def test_the_carve_out_still_requires_the_move_capability() -> None:
    """Scope is decided AFTER capability: a drive member is refused first."""
    authorizer, _audit = make(state=TombstoneState())
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(
            link(capabilities=set(types.ROLE_CAPABILITIES["drive"]), device_id=DEST),
            _move("status"),
        )
    assert excinfo.value.code == "not_authorised"
    assert "move" in excinfo.value.sentence


def test_an_invite_reaches_the_destination_that_does_not_own_the_id_yet() -> None:
    authorizer, _audit = make(state=FakeState(sessions=set()))
    granted = authorizer.check(link(capabilities={"move"}), _move("invite", "s_elsewhere"))
    assert granted.session_id == "s_elsewhere"


def test_the_carve_out_is_for_the_move_op_only() -> None:
    """A lifecycle op on a tombstoned id is still "does not live on this device"."""
    authorizer, _audit = make(state=TombstoneState())
    with pytest.raises(types.Refusal):
        authorizer.check(
            link(capabilities={"delete"}, device_id=DEST),
            {"op": "net_session_lifecycle", "req": 1, "action": "delete", "session_id": "s_moved"},
        )


class ReplicaState(FakeState):
    """A HOLDER: this device has synced ``s_replica`` from :data:`OWNER`."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.owners = {"s_replica": OWNER}

    def replica_owner(self, session_id: str) -> str:
        return self.owners.get(session_id, "")


def _push(session_id: str = "s_replica") -> dict[str, Any]:
    return {
        "op": "net_sync",
        "req": 1,
        "phase": "available",
        "session_id": session_id,
        "reason": "idle-exit",
    }


def test_the_owner_may_push_a_holder_that_does_not_own_the_id() -> None:
    """THE ONE FRAME A DEVICE ACCEPTS ABOUT A SESSION IT DOES NOT OWN.

    A push travels OWNER -> HOLDER and says "your copy is behind". The holder is by
    definition not the owner, so the ordinary ownership rule refused it — measured on
    the real path, where the holder's relay answered its owner's push with "session …
    does not live on this device", and no replica ever refreshed (review round 1,
    M-4). The reviewer's probe had called the handler directly, so it saw the ack
    without seeing this refusal.
    """
    authorizer, _audit = make(state=ReplicaState(sessions=set()))
    granted = authorizer.check(link(capabilities={"view"}, device_id=OWNER), _push())
    assert granted.session_id == "s_replica"


def test_a_third_device_may_not_push_a_holder() -> None:
    """Only the device the replica was SYNCED FROM may tell it to pull.

    Otherwise any member could use the phase to make this device copy bytes from
    somewhere, which is a capability the push does not carry.
    """
    authorizer, audit = make(state=ReplicaState(sessions=set()))
    with pytest.raises(types.Refusal) as excinfo:
        authorizer.check(link(capabilities={"view"}, device_id=THIRD), _push())
    assert excinfo.value.code == "not_authorised"
    assert "authorisation_refused" in audit.names()


def test_a_holder_of_nothing_refuses_the_push() -> None:
    """No VERIFIED replica (no cursor) means the ordinary rule applies."""
    authorizer, _audit = make(state=ReplicaState(sessions=set()))
    with pytest.raises(types.Refusal):
        authorizer.check(link(capabilities={"view"}, device_id=OWNER), _push("s_never_synced"))


def test_the_replica_carve_out_is_for_the_available_phase_only() -> None:
    """A fetch/verify/plan frame is not a notification: it stays ownership-scoped.

    Those phases are the HOLDER asking the owner, so the receiving device is the
    owner and the ordinary rule already admits them; a holder receiving one is
    refused, which is the direction that matters — otherwise a peer could make this
    device serve bytes for a session it does not hold.
    """
    authorizer, _audit = make(state=ReplicaState(sessions=set()))
    for phase in ("plan", "fetch", "verify"):
        with pytest.raises(types.Refusal):
            authorizer.check(
                link(capabilities={"view"}, device_id=OWNER),
                {"op": "net_sync", "req": 1, "phase": phase, "session_id": "s_replica"},
            )


def test_a_state_without_replicas_refuses_closed() -> None:
    """The protocol's default body answers "no verified replica"."""
    authorizer, _audit = make(state=FakeState(sessions=set()))
    with pytest.raises(types.Refusal):
        authorizer.check(link(capabilities={"view"}, device_id=OWNER), _push())


def test_a_state_without_tombstones_refuses_closed() -> None:
    """The protocol's default body answers "nothing handed away"."""
    authorizer, _audit = make(state=FakeState(sessions=set()))
    with pytest.raises(types.Refusal):
        authorizer.check(link(capabilities={"move"}, device_id=DEST), _move("status"))


def test_the_new_local_verbs_are_total_and_never_peer_ops() -> None:
    for name in ("net_member_caps", "session_move", "session_sync", "credential_grant"):
        assert name in types.LOCAL_OPS
        assert name not in types.OP_CAPABILITY
    assert az.op_tables_are_total() == []
    assert "broker_credential" not in types.ROLE_CAPABILITIES["drive"]
    assert "broker_credential" not in types.ROLE_CAPABILITIES["read"]


#: The operator→subagent family and the PARENT verb each one mirrors
#: (docs/SUBAGENT_COMPOSER.md §3.3). The invariant the rows encode: a peer may
#: never do THROUGH a child what it could not do to the parent with the
#: equivalent verb, so each child op rides exactly its sibling's capability.
CHILD_OP_PARENT_SIBLING: dict[str, str] = {
    "child_input": "prompt",  # operator-grade input; ``resume: true`` relaunches
    "child_set_model": "set_model",
    "child_recall": "recall_steer",
    "child_pause": "job_cancel",
    "child_status": "job_trajectory",  # read-only snapshot of one child
}


def test_the_composer_ops_ride_exactly_their_parent_verbs_capability() -> None:
    """Pinned BY SIBLING rather than by literal so a future re-tiering of a parent
    verb carries its child op along, and so a weaker child row fails by name."""
    from local_operator.mobile.types import CHILD_OPS

    assert set(CHILD_OP_PARENT_SIBLING) == set(CHILD_OPS)
    for child_op, parent_op in CHILD_OP_PARENT_SIBLING.items():
        assert types.INNER_OP_CAPABILITY[child_op] == types.INNER_OP_CAPABILITY[parent_op], (
            child_op,
            parent_op,
        )
    # The literal tiers, so the diff shows the decision rather than implying it.
    assert types.INNER_OP_CAPABILITY["child_input"] == "prompt"
    assert types.INNER_OP_CAPABILITY["child_set_model"] == "prompt"
    assert types.INNER_OP_CAPABILITY["child_recall"] == "steer"
    assert types.INNER_OP_CAPABILITY["child_pause"] == "stop"
    assert types.INNER_OP_CAPABILITY["child_status"] == "view"
    # None of the five is a local-only or network-plane op.
    for child_op in CHILD_OP_PARENT_SIBLING:
        assert child_op not in types.LOCAL_OPS
        assert child_op not in types.OP_CAPABILITY


def test_a_view_member_reaches_child_status_and_nothing_else_in_the_family() -> None:
    """The real request shape: a ``read``-role member forwarding each child op to a
    session this device owns. ``child_status`` is admitted; the four writes are
    refused ``not_authorised`` with an audit record each, never carried."""
    authorizer, audit = make(state=FakeState(sessions={"s_local"}))
    read_link = link(capabilities=set(types.ROLE_CAPABILITIES["read"]))
    admitted = authorizer.check(
        read_link,
        {
            "op": "net_forward",
            "req": 1,
            "frame": {"op": "child_status", "session_id": "s_local", "job_id": "j1"},
        },
    )
    assert admitted.action == "child_status"
    for req, op in enumerate(("child_input", "child_set_model", "child_recall", "child_pause"), 2):
        with pytest.raises(types.Refusal) as excinfo:
            authorizer.check(
                read_link,
                {
                    "op": "net_forward",
                    "req": req,
                    "frame": {"op": op, "session_id": "s_local", "job_id": "j1"},
                },
            )
        assert excinfo.value.code == "not_authorised", op
    assert audit.names().count("authorisation_refused") == 4
    assert all(event.cause == "capability_denied" for event in audit.events)


def test_each_composer_write_needs_exactly_its_siblings_capability() -> None:
    """A member holding ONLY the sibling's capability reaches the child op, and a
    member holding every OTHER grantable capability does not — so no child op is
    reachable at a tier weaker than (or merely different from) its parent verb."""
    writes = {k: v for k, v in CHILD_OP_PARENT_SIBLING.items() if k != "child_status"}
    for child_op, parent_op in writes.items():
        needed = types.INNER_OP_CAPABILITY[parent_op]
        authorizer, _audit = make(state=FakeState(sessions={"s_local"}))
        frame = {
            "op": "net_forward",
            "req": 1,
            "frame": {"op": child_op, "session_id": "s_local", "job_id": "j1"},
        }
        assert authorizer.check(link(capabilities={needed}), frame).action == child_op
        everything_else = set(types.GRANTABLE_CAPABILITIES) - {needed, "admin"}
        with pytest.raises(types.Refusal) as excinfo:
            authorizer.check(link(capabilities=everything_else), frame)
        assert excinfo.value.code == "not_authorised", child_op


def test_a_composer_write_demoted_to_view_is_caught_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEGATIVE CONTROL: prove the sibling pin can fail. Re-tier ``child_input`` to
    ``view`` and both the pin and the real-request check turn red — a read member
    would then reach a relaunching write through the family."""
    monkeypatch.setitem(types.INNER_OP_CAPABILITY, "child_input", "view")
    with pytest.raises(AssertionError):
        test_the_composer_ops_ride_exactly_their_parent_verbs_capability()
    authorizer, _audit = make(state=FakeState(sessions={"s_local"}))
    read_link = link(capabilities=set(types.ROLE_CAPABILITIES["read"]))
    # The demoted table admits the write: this is the hole the pin exists to name.
    assert (
        authorizer.check(
            read_link,
            {
                "op": "net_forward",
                "req": 1,
                "frame": {"op": "child_input", "session_id": "s_local", "job_id": "j1"},
            },
        ).action
        == "child_input"
    )
    # ``pytest.raises`` reports a missing refusal as ``Failed``, not AssertionError.
    with pytest.raises(pytest.fail.Exception):
        test_a_view_member_reaches_child_status_and_nothing_else_in_the_family()


def test_profile_action_status_is_exactly_a_session_view_not_local_or_approval_authority():
    from local_operator.network.types import (
        INNER_OP_CAPABILITY,
        LOCAL_OPS,
        OP_CAPABILITY,
    )

    assert INNER_OP_CAPABILITY["profile_action_status"] == "view"
    assert "profile_action_status" not in LOCAL_OPS
    assert "profile_action_status" not in OP_CAPABILITY
    # Activation keeps its existing independent owner/operator checks; a status
    # read must not invent an approval capability or broaden the outer plane.
    assert INNER_OP_CAPABILITY["approval_answer"] == "prompt"
