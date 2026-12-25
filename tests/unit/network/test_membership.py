"""Membership: admission, revocation, rotation, reconcile and the panic rules."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import audit as audit_mod
from local_operator.network import identity, relay, store, types, wire

NETWORK = "n_0123456789abcdef01234567"
SELF = "d_" + "a" * 32
PEER = "d_" + "b" * 32


def _record(root: Path | None = None) -> tuple[types.NetworkRecord, types.SecretState]:
    record = types.NetworkRecord(
        network_id=NETWORK,
        name="home-net",
        epoch=1,
        self_device_id=SELF,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
    )
    record.members.append(
        types.MemberRecord(
            device_id=SELF,
            public_key=wire.b64u(b"a" * 32),
            role="admin",
            capabilities=sorted(types.capabilities_for_role("admin")),
            added_via="self",
        )
    )
    state = types.SecretState(network_id=NETWORK, epoch=1, secret=wire.b64u(b"s" * 32))
    return record, state


def _admit_peer(record: types.NetworkRecord, *, role: str = "drive") -> types.MemberRecord:
    return relay.admit(
        record,
        device_id=PEER,
        public_key=wire.b64u(b"b" * 32),
        name="laptop",
        role=role,
        capabilities=sorted(types.capabilities_for_role(role)),
        added_by=SELF,
        added_via="invite",
        root=None,
        persist=False,
    )


def test_read_peer_cannot_mint_an_unknown_admin() -> None:
    """The authenticated reader must not turn a table answer into an admission."""
    record, _state = _record()
    _admit_peer(record, role="read")
    forged = types.MemberRecord(
        device_id="d_" + "c" * 32,
        public_key=wire.b64u(b"c" * 32),
        role="admin",
        capabilities=sorted(types.capabilities_for_role("admin")),
        added_by=SELF,
    ).to_json()
    # Exact net_member_list answer rows: even a forged added_by is not evidence
    # that the authenticated link's reader may speak for an unknown identity.
    assert relay.adopt_members(record, [forged], sender_device_id=PEER, supplier_verified=True) == (
        False,
        [],
    )
    assert record.member(forged["device_id"]) is None


@pytest.mark.parametrize("role", ["read", "drive"])
def test_member_cannot_promote_its_own_row(role: str) -> None:
    record, _state = _record()
    peer = _admit_peer(record, role=role)
    forged = peer.to_json()
    forged.update(role="admin", capabilities=sorted(types.capabilities_for_role("admin")))
    forged["endpoints"] = ["127.0.0.1:43210"]
    assert relay.adopt_members(record, [forged], sender_device_id=PEER, supplier_verified=True) == (
        False,
        [],
    )
    assert peer.role == role
    assert peer.endpoints == []


def test_self_capability_increase_cannot_bootstrap_a_later_third_party_row() -> None:
    record, _state = _record()
    peer = _admit_peer(record, role="read")
    forged_self = peer.to_json()
    forged_self["capabilities"] = sorted(types.capabilities_for_role("admin"))
    forged_other = dict(forged_self, device_id="d_" + "c" * 32)
    assert relay.adopt_members(
        record, [forged_self, forged_other], sender_device_id=PEER, supplier_verified=True
    ) == (
        False,
        [],
    )
    assert peer.capabilities == sorted(types.capabilities_for_role("read"))
    assert record.member(forged_other["device_id"]) is None


def test_local_capability_revoke_does_not_block_owned_metadata_updates() -> None:
    """A receiver-local revoke must not make a legitimate peer unreachable."""
    record, _state = _record()
    peer = _admit_peer(record, role="drive")
    own = peer.to_json()
    assert "prompt" in own["capabilities"]
    relay.set_member_capabilities(record, device_id=PEER, revoke=["prompt"])
    local_capabilities = list(peer.capabilities)
    local_key = peer.public_key
    own["name"] = "renamed-peer"
    own["endpoints"] = ["127.0.0.1:43210"]
    # The peer still declares its originally admitted capabilities. Accept its
    # owned metadata, not its stale capability claim or a subsequent new identity.
    forged = dict(own, device_id="d_" + "c" * 32)
    assert relay.adopt_members(
        record, [own, forged], sender_device_id=PEER, supplier_verified=True
    ) == (True, [])
    assert peer.name == "renamed-peer"
    assert peer.endpoints == own["endpoints"]
    assert peer.role == "drive"
    assert peer.public_key == local_key
    assert peer.capabilities == local_capabilities
    assert "prompt" not in peer.capabilities
    assert record.member(forged["device_id"]) is None


THIRD = "d_" + "c" * 32
_REFUSAL = "Refused member row"


def _admit_third(record: types.NetworkRecord) -> types.MemberRecord:
    third = relay.admit(
        record,
        device_id=THIRD,
        public_key=wire.b64u(b"c" * 32),
        name="phone",
        role="read",
        capabilities=sorted(types.capabilities_for_role("read")),
        added_by=SELF,
        added_via="invite",
        root=None,
        persist=False,
    )
    third.endpoints = ["10.0.0.1:4100"]
    return third


def _refusals(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "local_operator.network.relay" and r.getMessage().startswith(_REFUSAL)
    ]


def test_a_drive_supplier_relays_only_a_known_members_endpoint(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A relayed row for a known device moves its address and nothing that grants standing."""
    record, _state = _record()
    _admit_peer(record, role="drive")
    third = _admit_third(record)
    before = third.to_json()
    forged = dict(
        before,
        endpoints=["10.0.0.2:4200"],
        name="renamed-by-relay",
        role="admin",
        capabilities=sorted(types.capabilities_for_role("admin")),
        public_key=wire.b64u(b"x" * 32),
        previous_ids=[PEER],
        added_by=PEER,
        added_via="relay",
    )
    caplog.set_level("WARNING", logger="local_operator.network.relay")
    assert relay.adopt_members(record, [forged], sender_device_id=PEER, supplier_verified=True) == (
        True,
        [],
    )
    after = third.to_json()
    assert after["endpoints"] == ["10.0.0.2:4200"]
    # Everything except the address is exactly what this device held before.
    assert {k: v for k, v in after.items() if k != "endpoints"} == {
        k: v for k, v in before.items() if k != "endpoints"
    }
    supplier = record.member(PEER)
    assert supplier is not None and supplier.active
    assert _refusals(caplog) == []


def test_the_receivers_own_row_from_a_drive_supplier_is_ignored_silently(
    caplog: pytest.LogCaptureFixture,
) -> None:
    record, _state = _record()
    _admit_peer(record, role="drive")
    own = record.member(SELF)
    assert own is not None
    before = own.to_json()
    relayed = dict(before, endpoints=["10.9.9.9:1"], role="read", name="not-me")
    caplog.set_level("WARNING", logger="local_operator.network.relay")
    assert relay.adopt_members(
        record, [relayed], sender_device_id=PEER, supplier_verified=True
    ) == (False, [])
    assert own.to_json() == before
    assert _refusals(caplog) == []


def test_an_unknown_third_row_from_a_drive_supplier_is_refused_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    record, _state = _record()
    peer = _admit_peer(record, role="drive")
    unknown = types.MemberRecord(
        device_id=THIRD,
        public_key=wire.b64u(b"c" * 32),
        role="read",
        capabilities=sorted(types.capabilities_for_role("read")),
        endpoints=["10.0.0.2:4200"],
    ).to_json()
    caplog.set_level("WARNING", logger="local_operator.network.relay")
    own = record.member(SELF)
    assert own is not None
    # A whole table, as a pull carries it: only the unknown row is a refusal.
    rows = [own.to_json(), peer.to_json(), unknown]
    assert relay.adopt_members(record, rows, sender_device_id=PEER, supplier_verified=True) == (
        False,
        [],
    )
    assert record.member(THIRD) is None
    assert _refusals(caplog) == [
        "Refused member row: third-device assertion requires admin standing"
    ]


def test_joined_member_can_assert_its_own_admitted_row() -> None:
    record, _state = _record()
    peer = _admit_peer(record, role="read")
    own = peer.to_json()
    own["endpoints"] = ["127.0.0.1:43210"]
    assert relay.adopt_members(record, [own], sender_device_id=PEER, supplier_verified=True) == (
        True,
        [],
    )
    assert peer.endpoints == own["endpoints"]


def test_admin_can_introduce_a_genuine_third_device_grant() -> None:
    record, _state = _record()
    _admit_peer(record, role="admin")
    newcomer = types.MemberRecord(
        device_id="d_" + "c" * 32,
        public_key=wire.b64u(b"c" * 32),
        role="drive",
        capabilities=sorted(types.capabilities_for_role("drive")),
    ).to_json()
    # An unsolicited notification is not an answered membership pull, even from
    # an admin. The subsequent pull may introduce this exact authorised row.
    assert relay.adopt_members(
        record, [newcomer], sender_device_id=PEER, allow_new=False, supplier_verified=True
    ) == (
        False,
        [],
    )
    assert relay.adopt_members(
        record, [newcomer], sender_device_id=PEER, supplier_verified=True
    ) == (
        True,
        [newcomer["device_id"]],
    )
    adopted = record.member(newcomer["device_id"])
    assert adopted is not None
    assert adopted.role == "drive"


def test_member_rows_without_authenticated_supplier_are_not_admissions() -> None:
    record, _state = _record()
    row = types.MemberRecord(device_id=PEER, role="admin").to_json()
    assert relay.adopt_members(record, [row], supplier_verified=True) == (False, [])
    assert record.member(PEER) is None


# ---------------------------------------------------------------------------
# Admission
# ---------------------------------------------------------------------------


def test_admission_stores_the_resolved_capability_set() -> None:
    """Stored, not derived at read time: a later change to ``ROLE_CAPABILITIES``
    must not retroactively widen an existing member."""
    record, _state = _record()
    member = _admit_peer(record, role="drive")
    assert set(member.capabilities) == set(types.capabilities_for_role("drive"))
    assert "delete" not in member.capabilities
    del record  # the row is the thing under test


def test_a_burned_id_can_never_be_admitted_again() -> None:
    """R5's teeth: a removed device must not be able to wait for a re-admission."""
    record, _state = _record()
    record.removed_ids.append(PEER)
    with pytest.raises(types.MeshRefusal) as excinfo:
        _admit_peer(record)
    assert excinfo.value.code == "device_id_conflict"
    assert record.member(PEER) is None


def test_the_same_id_with_a_different_key_is_refused() -> None:
    """An id is a name; two keys claiming one name is either a collision or an
    attack, and neither may be absorbed silently."""
    record, _state = _record()
    _admit_peer(record)
    with pytest.raises(types.MeshRefusal) as excinfo:
        relay.admit(
            record,
            device_id=PEER,
            public_key=wire.b64u(b"c" * 32),
            role="read",
            root=None,
            persist=False,
        )
    assert excinfo.value.code == "device_id_conflict"


def test_re_admitting_the_same_row_is_idempotent() -> None:
    record, _state = _record()
    _admit_peer(record)
    again = _admit_peer(record)
    assert len(record.members) == 2
    assert again.device_id == PEER


# ---------------------------------------------------------------------------
# Revocation
# ---------------------------------------------------------------------------


def test_removing_a_member_tombstones_rotates_and_bumps_the_epoch(root: Path) -> None:
    record, state = _record()
    _admit_peer(record)
    store.save(record, root)
    store.save_secrets(state, root)
    outcome = relay.remove_member(record, state, device_id=PEER, by=SELF, root=root)
    assert outcome.epoch == 2
    assert outcome.removed == [PEER]
    peer_row = record.member(PEER)
    assert peer_row is not None
    assert peer_row.active is False
    assert peer_row.removed_at is not None
    assert record.is_burned(PEER)
    assert record.rotations["2"] == SELF
    # The secret changed and the old one is retained for reconcile, and nothing more.
    reloaded = store.load_secrets(NETWORK, root)
    assert reloaded.epoch == 2
    assert reloaded.secret != wire.b64u(b"s" * 32)
    assert reloaded.previous_epoch == 1


def test_one_rotation_write_advances_the_sequence_by_one(root: Path) -> None:
    """ONE WRITE, ONE NUMBER: the manual bump beside the rotation's ``save`` is gone.

    ``save`` derives the sequence from the file it is about to replace
    (``max(caller, on-disk) + 1``), so ``rotate_epoch`` incrementing it by hand first
    stepped the number TWICE for one write. The sequence is not decoration: an epoch
    broadcast carries it so a receiver can tell "I already have this" from "this is
    newer", and two writers of one value is exactly the shape this PR removes. The
    cell pins what replaces it — one rotation, one number — and it fails against the
    manual bump (which stamped 3 where the file it replaced held 1).
    """
    record, state = _record()
    _admit_peer(record)
    store.save(record, root)
    store.save_secrets(state, root)
    assert store.load(NETWORK, root).sequence == 1
    relay.rotate_epoch(record, state, by=SELF, reason="member_removed", root=root)
    on_disk = store.load(NETWORK, root)
    assert on_disk.epoch == 2
    assert on_disk.sequence == 2, "one write moved the sequence by more than one"
    # And the copy a broadcaster reads (``panic_frame``, ``epoch_frame``) is the copy
    # on disk, which is what made the second bump redundant rather than harmless.
    assert record.sequence == on_disk.sequence


def test_a_rotation_inside_the_lock_is_refused() -> None:
    record, state = _record()
    relay.rotate_epoch(record, state, by=SELF, reason="member_removed", persist=False)
    with pytest.raises(types.MeshRefusal) as excinfo:
        relay.rotate_epoch(record, state, by=SELF, reason="panic", persist=False)
    assert excinfo.value.code == "rotation_in_progress"


def test_the_lowest_id_active_admin_rotates_after_a_leave() -> None:
    """Deterministic, so three peers receiving one leave do not produce three epochs
    and no election round trip is needed.

    Three steps, each of which the rule could get wrong on its own: ROLE qualifies
    (a read member is never the rotator), and among the admins the LOWEST ID wins.
    """
    record, _state = _record()
    relay.admit(
        record,
        device_id="d_" + "c" * 32,
        public_key=wire.b64u(b"c" * 32),
        role="admin",
        persist=False,
    )
    relay.admit(
        record,
        device_id=PEER,
        public_key=wire.b64u(b"b" * 32),
        role="read",
        persist=False,
    )
    # SELF is the only… no: SELF and d_c are admins; d_b is not, despite sorting
    # between them — role first, then id.
    assert relay.lowest_id_admin(record) == SELF
    self_row = record.member(SELF)
    assert self_row is not None
    self_row.role = "read"
    self_row.capabilities = sorted(types.capabilities_for_role("read"))
    assert relay.lowest_id_admin(record) == "d_" + "c" * 32
    # Promote the read member and the lower id wins again, ahead of d_c.
    peer_row = record.member(PEER)
    assert peer_row is not None
    peer_row.role = "admin"
    peer_row.capabilities = sorted(types.capabilities_for_role("admin"))
    assert relay.lowest_id_admin(record) == PEER
    relay.leave(record, device_id=PEER, persist=False)
    left_row = record.member(PEER)
    assert left_row is not None
    assert left_row.active is False
    assert relay.lowest_id_admin(record) == "d_" + "c" * 32


def test_leaving_marks_the_row_and_burns_the_id() -> None:
    record, _state = _record()
    _admit_peer(record)
    relay.leave(record, device_id=PEER, persist=False)
    assert record.is_burned(PEER)
    removed_row = record.member(PEER)
    assert removed_row is not None
    assert removed_row.removed_by == PEER


# ---------------------------------------------------------------------------
# The epoch frame, and the convergence rule
# ---------------------------------------------------------------------------


def test_the_epoch_frame_omits_the_secret_for_a_removed_recipient() -> None:
    """CONVERGENCE RULE: the frame itself must not carry the secret to a device the
    same rotation removed — a rotation that leaked its new key would be theatre."""
    record, state = _record()
    _admit_peer(record)
    relay.remove_member(record, state, device_id=PEER, by=SELF, persist=False)
    for_removed = relay.epoch_frame(record, state, reason="member_removed", target_device_id=PEER)
    assert "secret" not in for_removed
    assert for_removed["removed"] == [PEER]
    # A member that is still a member gets it.
    other = "d_" + "e" * 32
    relay.admit(
        record,
        device_id=other,
        public_key=wire.b64u(b"e" * 32),
        role="read",
        capabilities=sorted(types.capabilities_for_role("read")),
        persist=False,
    )
    for_member = relay.epoch_frame(record, state, reason="member_removed", target_device_id=other)
    assert for_member["secret"] == state.secret
    # A BROADCAST (no target) keeps the secret: that is the panic path.
    broadcast = relay.epoch_frame(record, state, reason="operator_panic")
    assert broadcast["secret"] == state.secret


def test_the_member_digest_moves_only_with_membership() -> None:
    """A digest that moved on every heartbeat would make "did your list match mine"
    unanswerable, so liveness fields are excluded from it."""
    record, _state = _record()
    digest = relay.members_digest_of(record)
    self_row = record.member(SELF)
    assert self_row is not None
    self_row.last_seen_at = 12345.0
    self_row.duplicate_count = 4
    assert relay.members_digest_of(record) == digest
    _admit_peer(record)
    assert relay.members_digest_of(record) != digest


# ---------------------------------------------------------------------------
# Applying a received rotation
# ---------------------------------------------------------------------------


def _epoch_frame(
    record: types.NetworkRecord, state: types.SecretState, *, epoch: int
) -> dict[str, Any]:
    frame = relay.epoch_frame(record, state, reason="member_removed", target_device_id=SELF)
    frame["epoch"] = epoch
    frame["rotation_id"] = PEER
    return frame


def test_a_rotation_from_an_active_admin_is_applied(root: Path) -> None:
    record, state = _record()
    _admit_peer(record, role="admin")
    incoming = _epoch_frame(record, state, epoch=2)
    incoming["secret"] = wire.b64u(b"n" * 32)
    outcome = relay.apply_epoch(record, state, incoming, sender_device_id=PEER, root=root)
    assert outcome.applied is True
    assert record.epoch == 2
    assert state.secret == wire.b64u(b"n" * 32)
    assert state.previous_secret == wire.b64u(b"s" * 32)
    assert record.rotations["2"] == PEER
    assert store.load(NETWORK, root).epoch == 2


@pytest.mark.parametrize("role", ["read", "drive"])
def test_a_non_admin_rotation_frame_is_refused_and_changes_nothing(role: str, root: Path) -> None:
    """The admin gate on ``net_epoch`` cannot be bypassed through ``net_panic``.

    ``net_panic`` is ``list``-gated so any member can raise the alarm, but the
    alarm must not let a non-admin choose the next epoch, secret or member table.
    A well-formed rotation frame (strictly greater epoch, matching rotation id,
    consistent members, valid digest, secret present) from a list-capable
    non-admin is refused before any write.
    """
    record, state = _record()
    _admit_peer(record, role=role)
    store.save(record, root)
    store.save_secrets(state, root)
    attacker_secret = wire.b64u(b"n" * 32)
    incoming = _epoch_frame(record, state, epoch=2)
    incoming["secret"] = attacker_secret
    members_before = [row.to_json() for row in record.members]
    outcome = relay.apply_epoch(record, state, incoming, sender_device_id=PEER, root=root)
    assert outcome.applied is False
    assert outcome.detail == "sender_not_admin"
    assert record.epoch == 1
    assert state.secret != attacker_secret
    assert state.secret == wire.b64u(b"s" * 32)
    assert record.rotations == {}
    assert [row.to_json() for row in record.members] == members_before
    assert store.load(NETWORK, root).epoch == 1
    assert store.load_secrets(NETWORK, root).secret == wire.b64u(b"s" * 32)


def test_a_pool_row_cannot_rotate_even_with_admin_in_its_capabilities(root: Path) -> None:
    """A pool member is never a rotator whatever its row says (the same belt as
    ``lowest_id_admin``)."""
    record, state = _record()
    peer = _admit_peer(record, role="drive")
    peer.kind = "pool"
    # A pool row without a stop is inactive, so it would be refused as
    # not_a_member before the admin gate is reached.
    peer.expires_at = time.time() + 3600.0
    peer.capabilities = sorted({*peer.capabilities, "admin"})
    incoming = _epoch_frame(record, state, epoch=2)
    incoming["secret"] = wire.b64u(b"n" * 32)
    outcome = relay.apply_epoch(record, state, incoming, sender_device_id=PEER, root=root)
    assert outcome.applied is False
    assert outcome.detail == "sender_not_admin"
    assert record.epoch == 1
    assert state.secret == wire.b64u(b"s" * 32)


def test_an_old_epoch_is_absorbed() -> None:
    """Duplicate deliveries and the ordinary race where both sides announce the same
    rotation must be idempotent, not an error."""
    record, state = _record()
    _admit_peer(record, role="admin")
    frame = _epoch_frame(record, state, epoch=1)
    outcome = relay.apply_epoch(record, state, frame, sender_device_id=PEER, persist=False)
    assert outcome.detail == "already_at_epoch"
    assert record.epoch == 1


def test_a_rotation_attributed_to_another_device_is_refused() -> None:
    record, state = _record()
    _admit_peer(record, role="admin")
    frame = _epoch_frame(record, state, epoch=2)
    frame["rotation_id"] = SELF
    outcome = relay.apply_epoch(record, state, frame, sender_device_id=PEER, persist=False)
    assert outcome.detail == "rotation_id_mismatch"
    assert record.epoch == 1


def test_a_member_list_that_drops_self_is_refused() -> None:
    record, state = _record()
    _admit_peer(record, role="admin")
    frame = _epoch_frame(record, state, epoch=2)
    peer_row = record.member(PEER)
    assert peer_row is not None
    frame["members"] = [peer_row.to_json()]
    frame["members_digest"] = ""
    outcome = relay.apply_epoch(record, state, frame, sender_device_id=PEER, persist=False)
    assert outcome.detail == "self_absent_from_members"


def test_the_rotation_that_removes_this_device_never_awards_it_the_new_secret(
    root: Path,
) -> None:
    """A removed device must not learn the key that would let it keep reading — even
    though the frame carrying the removal is the one that would have told it."""
    record, state = _record()
    _admit_peer(record, role="admin")
    frame = _epoch_frame(record, state, epoch=2)
    frame["removed"] = [SELF, PEER]
    frame["secret"] = wire.b64u(b"n" * 32)
    outcome = relay.apply_epoch(record, state, frame, sender_device_id=PEER, root=root)
    assert outcome.applied is False
    assert outcome.detail == "removed_by_this_rotation"
    assert state.secret == wire.b64u(b"s" * 32)  # unchanged
    assert record.stale == "refused_by_peers"
    assert record.is_burned(SELF)


def test_a_digest_that_does_not_match_the_members_is_refused() -> None:
    record, state = _record()
    _admit_peer(record, role="admin")
    frame = _epoch_frame(record, state, epoch=2)
    frame["members_digest"] = "0" * 64
    outcome = relay.apply_epoch(record, state, frame, sender_device_id=PEER, persist=False)
    assert outcome.detail == "members_digest_mismatch"


# ---------------------------------------------------------------------------
# Panic and trust
# ---------------------------------------------------------------------------


def test_an_admin_panic_rotates_and_broadcasts_the_secret() -> None:
    record, state = _record()
    frame = relay.panic(record, state, by=SELF, is_admin=True, persist=False)
    assert record.epoch == 2
    assert frame["secret"] == state.secret
    assert frame["rotation_id"] == SELF
    assert frame["members"]


def test_a_non_admin_panic_raises_the_alarm_and_rotates_nothing() -> None:
    """The safe half of the same signal: receivers go untrusted, and no peer chooses
    a new secret for anybody."""
    record, state = _record()
    frame = relay.panic(record, state, by=PEER, is_admin=False, persist=False)
    assert record.epoch == 1
    assert "secret" not in frame
    assert frame["rotation_id"] == PEER


def test_a_received_panic_marks_the_network_untrusted(root: Path) -> None:
    record, state = _record()
    outcome = relay.apply_panic(record, state, {"epoch": 9}, sender_device_id=PEER, root=root)
    assert outcome.applied is True
    assert record.trust == "untrusted"
    assert PEER in record.untrusted_reason
    assert store.load(NETWORK, root).trust == "untrusted"


def test_a_received_admin_panic_adopts_the_rotation_it_carries(root: Path) -> None:
    """The receiver ends the panic at the SENDER's epoch, not an epoch behind.

    QA round 1, Q-R1-1: with the trust half applied and the rotation dropped, the
    documented recovery (`lop network trust --active` on each device) left the two
    devices at different epochs with `trust: active` and still unable to talk. The
    incident design's §3.1 counts on this: "the network is coherent again
    immediately, because the panic's ``net_epoch`` already gave every receiver the
    new epoch, the new secret and the member list".
    """
    record, state = _record()
    _admit_peer(record, role="admin")
    sender_record, sender_state = _record()
    _admit_peer(sender_record, role="admin")
    frame = relay.panic(sender_record, sender_state, by=PEER, is_admin=True, persist=False)
    outcome = relay.apply_panic(record, state, frame, sender_device_id=PEER, root=root)
    assert outcome.detail == "untrusted:applied"
    assert record.trust == "untrusted"
    assert record.epoch == sender_record.epoch == 2
    assert state.secret == sender_state.secret
    assert store.load_secrets(NETWORK, root).secret == sender_state.secret


def test_a_received_panic_with_a_torn_rotation_still_goes_untrusted(root: Path) -> None:
    """The trust half is unconditional; the rotation half is not.

    A malformed alarm is still an alarm — the safe direction is to distrust — but a
    frame that fails :func:`relay.apply_epoch`'s rules must not move this device's
    epoch or hand it a secret it cannot verify, and the row says which rule
    refused.
    """
    record, state = _record()
    _admit_peer(record, role="admin")
    sender_record, sender_state = _record()
    _admit_peer(sender_record, role="admin")
    frame = relay.panic(sender_record, sender_state, by=PEER, is_admin=True, persist=False)
    frame["members_digest"] = "0" * 64
    outcome = relay.apply_panic(record, state, frame, sender_device_id=PEER, root=root)
    assert outcome.detail == "untrusted:members_digest_mismatch"
    assert record.trust == "untrusted"
    assert record.epoch == 1
    assert state.secret != sender_state.secret


def test_a_non_admin_panic_only_raises_the_alarm(root: Path) -> None:
    """A list-capable member's crafted panic cannot take the epoch or the secret.

    The trust half still applies — every panic goes untrusted, the safe direction —
    but the rotation the frame carries is refused: epoch, secret, rotations and the
    member table are untouched.
    """
    record, state = _record()
    _admit_peer(record, role="drive")
    store.save(record, root)
    store.save_secrets(state, root)
    attacker_secret = wire.b64u(b"n" * 32)
    frame = {
        "op": "net_panic",
        "epoch": 2,
        "sequence": record.sequence,
        "rotation_id": PEER,
        "secret": attacker_secret,
        "reason": "hostile",
        "members": [row.to_json() for row in record.members],
        "members_digest": relay.members_digest_of(record),
    }
    members_before = [row.to_json() for row in record.members]
    outcome = relay.apply_panic(record, state, frame, sender_device_id=PEER, root=root)
    assert outcome.detail == "untrusted:sender_not_admin"
    assert record.trust == "untrusted"
    assert record.epoch == 1
    assert state.secret == wire.b64u(b"s" * 32)
    assert record.rotations == {}
    assert [row.to_json() for row in record.members] == members_before
    assert store.load(NETWORK, root).epoch == 1
    assert store.load_secrets(NETWORK, root).secret == wire.b64u(b"s" * 32)


def test_a_non_admin_rotation_cannot_remove_this_device(root: Path) -> None:
    """The removal arm is a rotation consequence and needs the same authority."""
    record, state = _record()
    _admit_peer(record, role="drive")
    store.save(record, root)
    store.save_secrets(state, root)
    rows = [row for row in record.members if row.device_id != SELF]
    rows_json = [row.to_json() for row in rows]
    clone = types.NetworkRecord(network_id=NETWORK, name="home-net", epoch=1, members=rows)
    incoming = {
        "op": "net_panic",
        "epoch": 2,
        "rotation_id": PEER,
        "secret": wire.b64u(b"n" * 32),
        "removed": [SELF],
        "members": rows_json,
        "members_digest": relay.members_digest_of(clone),
    }
    outcome = relay.apply_epoch(record, state, incoming, sender_device_id=PEER, root=root)
    assert outcome.applied is False
    assert outcome.detail == "sender_not_admin"
    assert record.epoch == 1
    assert record.stale == ""
    assert not record.is_burned(SELF)
    self_row = record.member(SELF)
    assert self_row is not None and self_row.active
    assert store.load(NETWORK, root).epoch == 1


def test_trust_can_be_restored_and_is_stored(root: Path) -> None:
    record, _state = _record()
    relay.set_trust(record, trust="untrusted", reason="panic", root=root)
    relay.set_trust(record, trust="active", root=root)
    assert store.load(NETWORK, root).trust == "active"
    assert store.load(NETWORK, root).untrusted_reason == ""
    with pytest.raises(types.MeshRefusal):
        relay.set_trust(record, trust="whenever", root=root)


# ---------------------------------------------------------------------------
# Device-key rotation
# ---------------------------------------------------------------------------


def test_a_device_rotation_rewrites_the_row_in_place(root: Path) -> None:
    record, _state = _record()
    _admit_peer(record)
    lane = root / "peer"
    old = identity.mint(lane, name="peer")
    # The ROW is the identity: an id is a key fingerprint, so a row carrying one
    # device's id with another's key is the conflict the admission path refuses.
    lane_row = record.member(PEER)
    assert lane_row is not None
    lane_row.device_id = old.device_id
    lane_row.public_key = old.public_key
    new, previous = identity.rotate(lane, name="peer")
    statement = identity.rotation_statement(old, new, NETWORK)
    outcome = relay.apply_device_rotation(record, statement, root=root)
    assert outcome.applied is True, "a first application is what the audit line records"
    member = outcome.member
    assert member.device_id == new.device_id
    assert member.public_key == new.public_key
    # The old id is kept for a bounded window, so an in-flight link is not cut.
    assert old.device_id in member.previous_ids
    assert record.member(old.device_id) is member  # resolvable by the old id too
    assert previous.device_id == old.device_id


def test_a_rotation_statement_that_arrives_after_the_pull_is_a_no_op(root: Path) -> None:
    """The frame and the table can arrive in EITHER order, and both are normal.

    The rotation is queued to every member while the member table can be pulled at any
    moment, so the same statement arrives on a record whose row a pull already
    retired (``adopt_members``). Re-applying it must be a no-op rather than a refusal:
    once the retirement has happened, the statement's ``old_device_id`` resolves to the
    SUCCESSOR, whose key is the new one — so the ordinary path fails its own "the old
    id is the fingerprint of the old key" check and answers a legitimate rotation with
    an error. Nothing is written; the row is already what the statement asks for.
    """
    record, _state = _record()
    _admit_peer(record)
    lane = root / "peer"
    old = identity.mint(lane, name="peer")
    lane_row = record.member(PEER)
    assert lane_row is not None
    lane_row.device_id = old.device_id
    lane_row.public_key = old.public_key
    new, _previous = identity.rotate(lane, name="peer")
    statement = identity.rotation_statement(old, new, NETWORK)

    # THE PULL'S HALF, first: the row the rotated device publishes, adopted while the
    # old row is still held, which is what retires it.
    published = types.MemberRecord(
        device_id=new.device_id,
        public_key=new.public_key,
        name="peer",
        role="read",
        capabilities=sorted(types.capabilities_for_role("read")),
        previous_ids=[old.device_id],
        rotation_proof=statement,
        rotated_at=time.time(),
        added_via="invite",
    )
    assert relay.adopt_members(
        record, [published.to_json()], sender_device_id=SELF, supplier_verified=True
    ) == (
        True,
        [new.device_id],
    )
    assert record.member(old.device_id) is record.member(new.device_id)

    # NOW THE FRAME ARRIVES, exactly as it was queued, and finds its work already done.
    duplicate = relay.apply_device_rotation(record, statement)

    # ``applied`` is FALSE here and the caller's audit line is what reads it: this
    # delivery rewrote nothing and verified nothing, so a ``device_rotated`` entry
    # for it would be a false row on the log an incident is reconstructed from.
    assert duplicate.applied is False
    member = duplicate.member
    assert member.device_id == new.device_id
    assert record.member(old.device_id) is member
    assert [row.device_id for row in record.active_members()] == [SELF, new.device_id]
    # ...and the first application, with nothing retired yet, still rewrites in place.
    fresh, _state = _record()
    _admit_peer(fresh)
    fresh_row = fresh.member(PEER)
    assert fresh_row is not None
    fresh_row.device_id = old.device_id
    fresh_row.public_key = old.public_key
    first = relay.apply_device_rotation(fresh, statement)
    assert first.applied is True
    assert first.member.device_id == new.device_id
    assert [row.device_id for row in fresh.active_members()] == [SELF, new.device_id]


def test_a_rotation_statement_without_the_old_key_is_refused(root: Path) -> None:
    record, _state = _record()
    _admit_peer(record)
    lane = root / "peer"
    old = identity.mint(lane, name="peer")
    lane_row = record.member(PEER)
    assert lane_row is not None
    lane_row.device_id = old.device_id
    lane_row.public_key = old.public_key
    new, _previous = identity.rotate(lane)
    statement = identity.rotation_statement(old, new, NETWORK)
    statement["sig_old"] = wire.b64u(b"0" * 64)
    with pytest.raises(Exception) as excinfo:
        relay.apply_device_rotation(record, statement, persist=False)
    assert getattr(excinfo.value, "code", "") == "bad_rotation_statement"


def test_a_frame_signed_for_another_network_is_refused_and_moves_no_row(root: Path) -> None:
    """A statement names ONE network, and the FRAME path must enforce that too.

    THE TABLE PATH'S TWIN of this is ``test_endpoint_probe``'s
    ``test_a_rotation_claim_this_record_cannot_verify_retires_nothing`` with
    ``tamper == "another_network"``, which proves ``adopt_members`` refuses these
    bytes. This is the OTHER route to the same row, and it must answer identically —
    the same comparison, the same refusal code — or the two paths disagree about one
    member: the peer that learned the rotation from the frame holds the device's new
    key while the peer that learned it from the table refused it, and the peer holding
    the table never sees the genuine successor at all.

    The trigger is ordinary rather than hostile. An admin who is a member of another
    network signs one statement PER network and broadcasts each to that network's
    members, so a device in both receives a perfectly valid statement — the signature
    verifies and every field is right — whose only wrong field is the network it names.
    """
    record, _state = _record()
    _admit_peer(record)
    lane = root / "peer"
    old = identity.mint(lane, name="peer")
    lane_row = record.member(PEER)
    assert lane_row is not None
    lane_row.device_id = old.device_id
    lane_row.public_key = old.public_key
    new, _previous = identity.rotate(lane, name="peer")
    statement = identity.rotation_statement(old, new, "n_ffffffffffffffffffffffff")
    before = lane_row.to_json()

    with pytest.raises(types.MeshRefusal) as excinfo:
        relay.apply_device_rotation(record, statement, root=root)

    assert excinfo.value.code == "bad_rotation_statement"
    # THE ROW IS UNTOUCHED — no id, no key, no proof — and nothing reached the disk.
    assert record.member(old.device_id) is lane_row
    assert lane_row.to_json() == before
    assert lane_row.rotation_proof == {}
    assert record.member(new.device_id) is None
    assert not store.record_path(NETWORK, root).exists()


def test_another_network_is_refused_even_when_this_one_already_applied_it(root: Path) -> None:
    """The network check runs BEFORE the duplicate-delivery no-op, and the order is the rule.

    The no-op branch trusts a statement's ids and public key WITHOUT verifying anything
    — it answers "already done" — so a foreign statement that happens to name the same
    old and new ids for the same new key would be answered "already applied" and kept
    as the row's ``rotation_proof`` if the network check ran after it. Same bytes, same
    trigger as the test above: only the network named is wrong, and no path may believe
    it. The row here is left exactly as this network's OWN statement left it.
    """
    record, _state = _record()
    _admit_peer(record)
    lane = root / "peer"
    old = identity.mint(lane, name="peer")
    lane_row = record.member(PEER)
    assert lane_row is not None
    lane_row.device_id = old.device_id
    lane_row.public_key = old.public_key
    new, _previous = identity.rotate(lane, name="peer")
    statement = identity.rotation_statement(old, new, NETWORK)
    # The pull's half: adopt the row the rotated device publishes, which is the state
    # the no-op branch is written for.
    published = types.MemberRecord(
        device_id=new.device_id,
        public_key=new.public_key,
        name="peer",
        role="read",
        capabilities=sorted(types.capabilities_for_role("read")),
        previous_ids=[old.device_id],
        rotation_proof=statement,
        rotated_at=time.time(),
        added_via="invite",
    )
    assert relay.adopt_members(
        record, [published.to_json()], sender_device_id=SELF, supplier_verified=True
    ) == (
        True,
        [new.device_id],
    )
    survivor = record.member(new.device_id)
    assert survivor is not None and survivor.rotation_proof == statement
    foreign = identity.rotation_statement(old, new, "n_ffffffffffffffffffffffff")

    with pytest.raises(types.MeshRefusal) as excinfo:
        relay.apply_device_rotation(record, foreign, root=root)

    assert excinfo.value.code == "bad_rotation_statement"
    assert survivor.rotation_proof == statement, "the row must keep THIS network's proof"


# ---------------------------------------------------------------------------
# The handlers' own record: the audit line, and what the record lock does NOT cover
# ---------------------------------------------------------------------------

#: The third device the rehandshake test removes. It cannot be either end of the link —
#: the sender authors the rotation, and THIS device must stay an active member for the
#: frame to be applicable at all (``_members_inconsistent``, ``expect_self_active``).
_THIRD = "d_" + "c" * 32

#: How long the modelled slow peer below may wait for its release. Deliberately longer
#: than the bound the test gives the concurrent writer, so a writer that only got in
#: AFTER the peer wait ended cannot be mistaken for one that overlapped it.
_PEER_WAIT_PATIENCE_S = 60.0

#: The bound the concurrent record write is given. A BOUND, NOT A LATENCY MEASUREMENT:
#: what is asserted is that the write completed while the peer wait was still open, so
#: the reading does not move with this host's load — the failure it catches is a lock
#: held for the whole peer wait, which is a deadlock-shaped failure, not a slow one.
_CONCURRENT_WRITE_BOUND_S = 10.0


def _handler_link(network_id: str, device_id: str) -> relay.PeerLink:
    """A real ``PeerLink`` carrying exactly the two fields these handlers read.

    ``__new__`` RATHER THAN ``__init__``: a link is built from a completed handshake
    over a live socket, and neither handler under test touches the wire — both read
    ``network_id`` (which record to edit), and they audit from DIFFERENT fields:
    ``_op_epoch`` names ``device_id`` (who dialled), while ``_op_identity_rotate`` names
    ``rotation.member.device_id`` — the device the statement rotates the row TO — and
    never reads the link's own. The object is a ``PeerLink`` BY TYPE
    (rather than a duck of one, which the type checker rightly refuses), so the handlers
    are driven for real and these tests are about the audit line and the lock instead of
    about a fake of either. It is never started, sent on, or closed, so every other
    attribute is unset ON PURPOSE: a handler that grows a third read off the link has to
    extend this helper rather than assume one.
    """
    link = relay.PeerLink.__new__(relay.PeerLink)
    link.network_id = network_id
    link.device_id = device_id
    return link


def test_the_device_rotated_audit_line_counts_only_the_rotations_that_applied(
    root: Path,
) -> None:
    """``device_rotated`` is one line per row that MOVED — pinned as a COUNT, not a presence.

    The audit log is what an incident is reconstructed from, so a line for a row that
    did not move is worse than a missing one: it is a false entry on the record. Three
    deliveries of the SAME statement are driven through the real ``_op_identity_rotate``
    and the count is asserted after each — a genuine apply, the duplicate delivery the
    queued frame becomes once the member table has overtaken it, and a statement signed
    for another network (the ordinary case: an admin who is also in another network signs
    one statement PER network).

    Presence alone would not catch the failure this guards: with ``applied`` inverted,
    the duplicate adds a line while the first still leaves one, so a ``>= 1`` assertion
    passes on the broken code.
    """
    record, _state = _record()
    _admit_peer(record)
    lane = root / "peer"
    old = identity.mint(lane, name="peer")
    lane_row = record.member(PEER)
    assert lane_row is not None
    lane_row.device_id = old.device_id
    lane_row.public_key = old.public_key
    new, _previous = identity.rotate(lane, name="peer")
    statement = identity.rotation_statement(old, new, NETWORK)
    foreign = identity.rotation_statement(old, new, "n_ffffffffffffffffffffffff")
    store.save(record, root)
    log = audit_mod.AuditLog(root)
    server = relay.RelayServer(root=root, audit=log)
    link = _handler_link(NETWORK, PEER)
    frame: dict[str, Any] = {"op": "net_identity_rotate", "req": 1, "statement": statement}

    def lines() -> list[dict[str, Any]]:
        return [row for row in log.tail(limit=100) if row.get("event") == "device_rotated"]

    assert lines() == [], "the log starts with no rotation on this network"

    # THE GENUINE DELIVERY: the row moves to the successor, and that is one line.
    first = server._op_identity_rotate(link, frame)
    assert first["detail"]["device_id"] == new.device_id
    recorded = lines()
    assert len(recorded) == 1, "a rotation that moved a row is exactly one line"
    # The line is pinned to the hop it claims, so the count cannot be satisfied by a
    # line about something else on the same network.
    assert recorded[0]["network_id"] == NETWORK
    assert recorded[0]["detail"]["old_device"] == old.device_id
    assert recorded[0]["detail"]["new_device"] == new.device_id

    # THE DUPLICATE DELIVERY: the row is already the successor, so nothing moved —
    # not even the verifier ran — and a second line would be the false entry.
    duplicate = server._op_identity_rotate(link, frame)
    assert duplicate["detail"]["device_id"] == new.device_id
    assert len(lines()) == 1, "a delivery that rewrote nothing must not add a line"

    # THE FOREIGN REFUSAL: signed for another network, refused before anything moved.
    with pytest.raises(types.MeshRefusal) as excinfo:
        server._op_identity_rotate(link, {**frame, "statement": foreign})
    assert excinfo.value.code == "bad_rotation_statement"
    assert len(lines()) == 1, "a refused delivery moved no row, so it is not an event"


def test_the_record_lock_is_not_held_across_the_epoch_rehandshake(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A concurrent write on the same network gets in WHILE the peer wait is running.

    ``_op_epoch``'s applied branch closes and redials every link of the network, and
    both halves of that wait on a socket (``link.send`` up to ``op_wait_s`` and
    ``link.close`` up to ``CLOSE_FLUSH_S``, per link). Held inside the record's
    read-modify-write, that wait serialises every other writer of the network — the
    heartbeat, the membership pull, the CLI — behind one peer's socket. The move is
    therefore load-bearing, and this test is the one that enters the branch it lives in:
    every other ``_ctl_member_rm``-shaped test removes the peer it is linked to, so the
    receiver takes ``removed_by_this_rotation`` (``applied=False``) and never rehandshakes.

    THE SLOW PEER IS A MODELLED STUB, and it has to be: a real socket cannot be made to
    block deterministically at these frame sizes, so a real one would make the test a
    race rather than a proof. What the stub owes the test is that its wait is still OPEN
    while the concurrent write runs, and the cell's own sequencing gives it that: the
    writer is started only once the stub is inside the wait, and the stub is released only
    after both joins. The wait's openness is therefore NOT asserted (R7-2) — such an
    assertion cannot fail — and the cell reads two facts about the writer instead: that a
    SECOND thread took the record lock inside the bound (a lock held across the wait is
    what stops it, a deadlock-shaped failure rather than a slow one), and that the epoch
    it read is the rotation's.
    """
    record, state = _record()
    _admit_peer(record, role="admin")
    relay.admit(
        record,
        device_id=_THIRD,
        public_key=wire.b64u(b"c" * 32),
        name="tablet",
        role="read",
        capabilities=sorted(types.capabilities_for_role("read")),
        added_by=SELF,
        added_via="invite",
        root=None,
        persist=False,
    )
    store.save(record, root)
    store.save_secrets(state, root)
    log = audit_mod.AuditLog(root)
    server = relay.RelayServer(root=root, audit=log)
    # The sender's own copy of the network, advanced to epoch 2 by removing the third
    # device. It is NEVER saved here: this device must still be at epoch 1 when the
    # frame arrives, and the frame has to be strictly greater than our epoch.
    sender_record = types.NetworkRecord.from_json(record.to_json())
    sender_state = types.SecretState.from_json(state.to_json())
    outcome = relay.remove_member(
        sender_record, sender_state, device_id=_THIRD, by=PEER, persist=False
    )
    assert outcome.epoch == 2
    frame = relay.epoch_frame(sender_record, sender_state, reason="member_removed")
    frame["req"] = 1

    entered = threading.Event()
    release = threading.Event()

    def slow_peer_wait(network_id: str, *, reason: str) -> None:
        assert network_id == NETWORK
        assert reason == "epoch_stale"
        entered.set()
        release.wait(_PEER_WAIT_PATIENCE_S)

    monkeypatch.setattr(server, "_rehandshake_network", slow_peer_wait)
    reply: dict[str, Any] = {}

    def serve() -> None:
        reply.update(server._op_epoch(_handler_link(NETWORK, PEER), frame))

    epochs_seen: list[int] = []
    write_error: list[BaseException] = []

    def write_record() -> None:
        try:
            with store.mutate(NETWORK, root) as live:
                # The epoch read INSIDE the lock is this thread's whole reading: the writer
                # gets in at all only because the peer wait is not holding the record lock,
                # and what it finds there is the record the rotation applied.
                epochs_seen.append(live.epoch)
        except BaseException as exc:  # noqa: BLE001 — reported through ``write_error``
            write_error.append(exc)

    worker = threading.Thread(target=serve, name="mesh-epoch-apply", daemon=True)
    writer = threading.Thread(target=write_record, name="mesh-record-write", daemon=True)
    worker.start()
    try:
        assert entered.wait(_CONCURRENT_WRITE_BOUND_S), "the applied branch must rehandshake"
        writer.start()
        writer.join(_CONCURRENT_WRITE_BOUND_S)
        assert not writer.is_alive(), (
            "a record write on the same network must not wait for this peer's socket: "
            "the rehandshake belongs OUTSIDE the record's read-modify-write"
        )
        assert write_error == [], f"the concurrent write failed: {write_error!r}"
        # NOTHING HERE ASSERTS THAT THE PEER WAIT WAS STILL OPEN, deliberately (R7-2): the
        # cell's own sequencing settles it (the writer starts only after ``entered``, and
        # ``release`` is set only in the ``finally`` below, after both joins), so such an
        # assertion would read as evidence while being unable to fail. The falsifiable
        # guard is the pair around this line — the join bound above, which the
        # lock-held-across-the-wait fault trips, and the epoch read below. A SECOND thread
        # is the only witness that can see that fault at all: the store's RLock is
        # re-entrant for the thread holding it, so a probe from inside the peer wait — the
        # same thread — would take it happily.
        # The applied record is on disk BEFORE the wait starts, so the concurrent writer
        # reads the epoch the rotation wrote rather than the one it replaced.
        assert epochs_seen == [2]
    finally:
        release.set()
        worker.join(_CONCURRENT_WRITE_BOUND_S)

    assert not worker.is_alive(), "the epoch frame must be answered once the peer is back"
    assert reply["detail"]["applied"] is True
    assert audit_mod.events_logged(log).count("epoch_rotated") == 1


# ---------------------------------------------------------------------------
# A name after the join: Rule N1, and the row it belongs to
# ---------------------------------------------------------------------------


def _renamable(root: Path) -> tuple[Any, types.NetworkRecord]:
    """A network whose own row belongs to a REAL minted identity.

    ``relay.rename_self`` writes the identity file and then the row of the device it
    names, so the record's ``self_device_id`` has to be that device's id — a
    hand-typed one would silently rename nothing and pass a weaker test.
    """
    me = identity.mint(root, name="ip-172-31-18-0")
    record = types.NetworkRecord(
        network_id=NETWORK,
        name="home-net",
        epoch=1,
        self_device_id=me.device_id,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
    )
    record.members.append(
        types.MemberRecord(
            device_id=me.device_id,
            public_key=me.public_key,
            name=me.name,
            role="admin",
            capabilities=sorted(types.capabilities_for_role("admin")),
            added_via="self",
        )
    )
    record.members.append(
        types.MemberRecord(
            device_id=PEER,
            public_key=wire.b64u(b"b" * 32),
            name="laptop",
            role="drive",
            capabilities=sorted(types.capabilities_for_role("drive")),
            added_via="invite",
        )
    )
    store.save(record, root)
    return me, record


def test_rename_self_moves_only_the_row_it_owns(root: Path) -> None:
    """The write is scoped to the renaming device: a peer's name is that peer's
    statement about itself, and a local edit of it would be overwritten on the
    next pull (Rule N1) and would be a lie in the meantime."""
    me, record = _renamable(root)
    digest_before = relay.members_digest_of(record)
    receipt = relay.rename_self("build-box", root=root)
    assert receipt.device_id == me.device_id
    assert receipt.previous == "ip-172-31-18-0"
    assert receipt.name == "build-box"
    assert receipt.networks == (NETWORK,)
    after = next(row for row in store.list_networks(root) if row.network_id == NETWORK)
    own_row = after.member(me.device_id)
    peer_row = after.member(PEER)
    assert own_row is not None and peer_row is not None
    assert own_row.name == "build-box"
    assert peer_row.name == "laptop"
    # THE DIGEST DOES NOT MOVE, and that is what makes a cosmetic rename safe: a
    # digest that changed on a name would turn "did your list match mine" into a
    # false mismatch, which is why ``members_digest_of`` excludes it by design.
    assert relay.members_digest_of(after) == digest_before


def test_rename_self_refuses_a_name_another_member_already_has(root: Path) -> None:
    """The collision this design exists to stop is a WRITE mistarget, and the M1
    finding on the resolver fix added the tombstone half: a row this device can
    still be asked about holds its name even after it was removed."""
    me, record = _renamable(root)
    record.members.append(
        types.MemberRecord(
            device_id="d_" + "c" * 32,
            public_key=wire.b64u(b"c" * 32),
            name="removed-box",
            lifecycle="expired",
            removed_at=time.time(),
        )
    )
    store.save(record, root)
    with pytest.raises(types.MeshRefusal) as taken:
        relay.rename_self("LAPTOP", root=root)  # case-folded: a display duplicate
    assert taken.value.code == "name_taken"
    assert PEER[:8] in taken.value.sentence
    with pytest.raises(types.MeshRefusal) as tombstoned:
        relay.rename_self("removed-box", root=root)
    assert tombstoned.value.code == "name_taken"
    # A name shaped like a REMOVED device's id is refused by the name rule itself,
    # which is the blanket form of the same guard.
    with pytest.raises(types.MeshRefusal) as as_id:
        relay.rename_self("d_" + "c" * 32, root=root)
    assert as_id.value.code == "invalid_device_name"
    # Nothing moved: a refusal is not a partial write.
    loaded = identity.load(root)
    assert loaded is not None
    assert loaded.name == "ip-172-31-18-0"


def test_a_name_is_believed_only_from_the_device_it_names() -> None:
    """Rule N1 at its own seam. The sender is the link's authenticated device id, so
    the device's own row may move its name and a third party relaying the same row
    may not — which is the whole reason no new wire op is needed."""
    record, _state = _record()
    _admit_peer(record)
    peer_row = record.member(PEER)
    assert peer_row is not None
    own = peer_row.to_json()
    own["name"] = "build-box"
    changed, added = relay.adopt_members(
        record, [own], sender_device_id=PEER, supplier_verified=True
    )
    assert (changed, added) == (True, [])
    assert peer_row.name == "build-box"
    # A DIFFERENT device relays the same row with an invented name.
    third_party = peer_row.to_json()
    third_party["name"] = "impostor"
    changed, added = relay.adopt_members(
        record, [third_party], sender_device_id=SELF, supplier_verified=True
    )
    assert (changed, added) == (False, [])
    assert peer_row.name == "build-box"


def test_a_rotation_frame_may_not_revert_a_rename() -> None:
    """The other half of Rule N1: an epoch frame is a THIRD PARTY's table, and the
    rotation statement it carries signs ids and the new key — never a name."""
    record, _state = _record()
    peer = _admit_peer(record)
    peer.name = "build-box"
    stale = peer.to_json()
    stale["name"] = "laptop"  # the name this record admitted the device under
    rows = [types.MemberRecord.from_json(stale)]
    relay._keep_local_authority(record, rows)  # noqa: SLF001 — the rule's own seam
    assert rows[0].name == "build-box"
    # And the successor rule prefers the local name for a rotated row.
    successor = types.MemberRecord.from_json(stale)
    relay._take_over_standing(peer, successor)  # noqa: SLF001
    assert successor.name == "build-box"


def test_a_peer_cannot_store_an_invalid_label_as_its_name() -> None:
    """The RECEIVING half of the guard (review round 1, F1). A signature proves who
    sent a name, never that the text is usable — so a hostile or buggy build cannot
    park another member's id in a row and make a later name query answer the wrong
    device. The ROW IS KEPT: a cosmetic label is not a reason to drop a member."""
    record, _state = _record()
    _admit_peer(record)
    peer_row = record.member(PEER)
    assert peer_row is not None
    hostile = peer_row.to_json()
    hostile["name"] = "d_" + "a" * 32  # this record's OWN id, as a "name"
    changed, added = relay.adopt_members(
        record, [hostile], sender_device_id=PEER, supplier_verified=True
    )
    assert (changed, added) == (False, [])
    assert peer_row.name == "laptop"

    # A NEWCOMER is still adopted — with no name at all when the frame's is invalid.
    newcomer_id = "d_" + "d" * 32
    newcomer = types.MemberRecord(
        device_id=newcomer_id,
        public_key=wire.b64u(b"d" * 32),
        name="bad#name",
        role="read",
        capabilities=sorted(types.capabilities_for_role("read")),
    ).to_json()
    changed, added = relay.adopt_members(
        record, [newcomer], sender_device_id=SELF, supplier_verified=True
    )
    assert added == [newcomer_id]
    newcomer_row = record.member(newcomer_id)
    assert newcomer_row is not None
    assert newcomer_row.name == ""

    # The admission path applies the same rule to the join name.
    joiner = "d_" + "e" * 32
    row = relay.admit(
        record,
        device_id=joiner,
        public_key=wire.b64u(b"e" * 32),
        name="line\u2028sep",
        added_by=SELF,
        persist=False,
    )
    assert row.name == ""


def test_a_row_write_that_fails_is_reported_as_a_partial_rename(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round 1, F3. When the identity write lands and a row write does not,
    the two surfaces disagree — ``identity show`` says the new name and every member
    listing says the old one. That state is raised and named, never reported as a
    success, so the operator knows to retry instead of believing the rename landed."""
    me, _record = _renamable(root)
    second = types.NetworkRecord(
        network_id="n_ffffffffffffffffffffffff",
        name="second-net",
        epoch=1,
        self_device_id=me.device_id,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
    )
    second.members.append(
        types.MemberRecord(
            device_id=me.device_id,
            public_key=me.public_key,
            name=me.name,
            role="admin",
            capabilities=sorted(types.capabilities_for_role("admin")),
            added_via="self",
        )
    )
    store.save(second, root)

    real_mutate = store.mutate

    def refuse_one(network_id: str, root: Path | None = None) -> Any:
        if network_id == second.network_id:
            raise RuntimeError("the record's lock is unavailable")
        return real_mutate(network_id, root)

    monkeypatch.setattr(store, "mutate", refuse_one)
    with pytest.raises(types.MeshRefusal) as partial:
        relay.rename_self("build-box", root=root)
    assert partial.value.code == "rename_partial"
    assert "build-box" in partial.value.sentence
    assert "second-net" in partial.value.sentence
    assert "NOT updated" in partial.value.sentence
    # THE HALF THAT DID LAND IS REAL, and that is exactly why it must be reported:
    # the identity file already carries the new name.
    monkeypatch.setattr(store, "mutate", real_mutate)
    loaded = identity.load(root)
    assert loaded is not None
    assert loaded.name == "build-box"
    reread = next(row for row in store.list_networks(root) if row.network_id == second.network_id)
    reread_row = reread.member(me.device_id)
    assert reread_row is not None
    assert reread_row.name == "ip-172-31-18-0"


def test_a_rotation_frame_cannot_install_an_invalid_name(root: Path) -> None:
    """Convergence round, F1 residual: the epoch install is a SECOND DOOR.

    ``apply_epoch`` replaces the member table wholesale rather than merging row by
    row, so the first receive-time guard did not cover it. A frame that could plant a
    never-held row NAMED after a tombstoned id would make ``_resolve_device`` answer
    that row for the burned id — ``member rm <stale-id>`` would remove the bystander
    and ``credential share --with <stale-id>`` would hand it a credential.
    """
    record, state = _record()
    peer = _admit_peer(record, role="admin")
    peer.name = ""  # a held row with NO local name: the frame's value would survive
    tombstoned = "d_" + "c" * 32
    record.removed_ids.append(tombstoned)
    stranger = "d_" + "f" * 32
    record.members.append(
        types.MemberRecord(
            device_id=stranger,
            public_key=wire.b64u(b"f" * 32),
            name="",
            role="read",
            capabilities=sorted(types.capabilities_for_role("read")),
        )
    )
    incoming = relay.epoch_frame(record, state, reason="member_removed", target_device_id=SELF)
    incoming["epoch"] = 2
    incoming["rotation_id"] = PEER
    incoming["secret"] = wire.b64u(b"n" * 32)
    # NAMES ARE NOT IN THE DIGEST, so a hostile frame can carry any label it likes and
    # still pass the digest check — which is exactly why the install must sanitise.
    for row in incoming["members"]:
        if row["device_id"] == stranger:
            row["name"] = tombstoned  # (a) never-held row named after a tombstone
        if row["device_id"] == PEER:
            row["name"] = "d_" + "b" * 32  # (b) held row, empty local name
    outcome = relay.apply_epoch(record, state, incoming, sender_device_id=PEER, root=root)
    assert outcome.applied is True
    # The ROWS SURVIVE — a cosmetic label never costs a member or refuses a frame.
    stranger_row = record.member(stranger)
    peer_row = record.member(PEER)
    assert stranger_row is not None and peer_row is not None
    # Neither invalid label is stored.
    assert stranger_row.name == ""
    assert peer_row.name == ""
    stored = store.load(NETWORK, root)
    stored_stranger = stored.member(stranger)
    assert stored_stranger is not None
    assert stored_stranger.name == ""


def test_a_name_held_only_in_another_network_is_accepted(root: Path) -> None:
    """QA round 1, Q1 — the narrowing the docstring promised, now implemented.

    The collision check filtered only on ``self_device_id``, so a peer's name in a
    record this device holds NO row in — a record ``rename_self`` never writes —
    refused a rename that could not have collided with anything. This is the
    two-network shape QA reproduced: the second record carries the device id but no
    self row, and its peer's name must be accepted; a same-network collision must
    still refuse.
    """
    me, _record = _renamable(root)
    other = types.NetworkRecord(
        network_id="n_ffffffffffffffffffffffff",
        name="other-net",
        epoch=1,
        self_device_id=me.device_id,
        self_role="read",
        self_capabilities=sorted(types.capabilities_for_role("read")),
    )
    elsewhere = "d_" + "f" * 32
    other.members.append(
        types.MemberRecord(
            device_id=elsewhere,
            public_key=wire.b64u(b"f" * 32),
            name="elsewhere-box",
            role="drive",
            capabilities=sorted(types.capabilities_for_role("drive")),
            added_via="invite",
        )
    )
    store.save(other, root)

    # CROSS-NETWORK: accepted, because other-net has no row of this device to rename.
    receipt = relay.rename_self("elsewhere-box", root=root)
    assert receipt.networks == (NETWORK,)
    home = next(row for row in store.list_networks(root) if row.network_id == NETWORK)
    home_row = home.member(me.device_id)
    assert home_row is not None
    assert home_row.name == "elsewhere-box"

    # SAME-NETWORK: still refused, and the sentence names the colliding row.
    with pytest.raises(types.MeshRefusal) as taken:
        relay.rename_self("laptop", root=root)
    assert taken.value.code == "name_taken"
    assert PEER[:8] in taken.value.sentence
