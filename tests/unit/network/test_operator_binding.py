"""The operator binding: a node forwards node-started asks/notices only to the
device the operator's OWN onboarding signature names (``network/operator_binding``).

Real file-only operator keys, real ``onboard_approvals.request_device`` filing and
real ``approvals.approve`` signatures; the only seam is the node's installed
anchor (``trust.load_anchor``, patched to return a ROOT-OWNED load of the given
anchor, as the onboarding runner's privileged install would leave it). Every
negative row starts from one valid binding and changes one cause, and asserts
both the verdict and that a node-started row reaches nobody.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network import approvals as A
from local_operator.network import enrollment
from local_operator.network import operator_binding as ob
from local_operator.network import store as net_store
from local_operator.network import wire
from local_operator.network.identity import load_or_mint
from local_operator.network.types import MemberRecord, NetworkRecord
from local_operator.notifications import remote_attention as ra
from local_operator.notifications.store import NotificationStore
from local_operator.operator import trust
from tests.unit.network.test_approvals_store import _make_key, _sign_decision

NET = "n_test"
NODE = "d_node"
CO = "d_comember"
SID = "s_node_started"
CAPS = frozenset({wire.OPERATOR_BINDING_V1, wire.REMOTE_ATTENTION_V1})


@dataclasses.dataclass
class Rig:
    mac: Path
    node: Path
    mac_id: str
    anchor: Any
    monkeypatch: pytest.MonkeyPatch

    def install_anchor(self, anchor: Any, *, root_owned: bool = True) -> None:
        """What the onboarding runner's privileged step leaves on the node."""

        def load(uid: Any = None) -> Any:
            return trust.AnchorLoad(
                anchor=anchor,
                path=trust.anchor_path(uid),
                root_owned=root_owned,
                reason="test-installed",
                exists=True,
            )

        self.monkeypatch.setattr(trust, "load_anchor", load)
        ob._reset_caches()

    def link(self, device_id: str, network_id: str = NET, caps: frozenset[str] = CAPS) -> Any:
        return SimpleNamespace(device_id=device_id, network_id=network_id, capabilities=caps)


def _network(root: Path, self_id: str, members: tuple[str, ...], network_id: str = NET) -> None:
    record = NetworkRecord(network_id=network_id, name="mesh", self_device_id=self_id)
    record.members = [MemberRecord(device_id=d, name=f"{d}-box") for d in members]
    net_store.save(record, root)


def _onboard(
    rig: Rig,
    *,
    network: str = NET,
    host: str = "node.test",
    at: float = 0.0,
    admitted: str = NODE,
) -> dict[str, Any]:
    """The operator files and SIGNS one onboarding card on the Mac (real path).

    ``admitted`` is the mesh id the onboarding RUNNER records once it admits the
    node (``onboard._record_operator_binding_target``); ``""`` records nothing.
    """
    from local_operator.network.onboard_approvals import request_device

    record = request_device(
        host=host,
        user="ec2-user",
        host_key_fp="SHA256:fixture",
        network=network,
        credential_ref="ssh-node-ref",
        root=rig.mac,
    )
    decided_at = at or time.time()
    sig = _sign_decision(rig.mac, record, "approve", decided_at)
    approved = A.approve(
        record["approval_id"], signature_hex=sig, decided_at=decided_at, root=rig.mac
    )
    if admitted:
        assert ob.record_onboarded(
            rig.mac, approval_id=record["approval_id"], network_id=network, device_id=admitted
        )
    return approved


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    mac = tmp_path / "mac"
    node = tmp_path / "node"
    mac.mkdir()
    node.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(mac))
    anchor = _make_key(mac)
    mac_id = load_or_mint(mac).device_id
    _network(mac, mac_id, (mac_id, NODE, CO))
    _network(node, NODE, (NODE, mac_id, CO))
    r = Rig(mac=mac, node=node, mac_id=mac_id, anchor=anchor, monkeypatch=monkeypatch)
    r.install_anchor(anchor)
    return r


def _bind(rig: Rig) -> dict[str, Any]:
    _onboard(rig)
    proofs = ob.own_proofs(rig.mac, NET, for_device=NODE)
    assert len(proofs) == 1
    reply = ob.accept_presented(rig.node, rig.link(rig.mac_id), {"proofs": proofs})
    assert reply == {"accepted": True, "reason": ""}
    return proofs[0]


def _node_started_session(node: Path, *, origin: dict[str, Any] | None = None) -> None:
    """A session started ON the node with one open ask and one notify."""
    from local_operator.asks import store as ask_store
    from local_operator.session.placement import (
        MeshStamp,
        SessionPlacement,
        write_stamp,
    )

    (node / "sessions" / SID).mkdir(parents=True, exist_ok=True)
    if origin is not None:
        write_stamp(
            node,
            MeshStamp(
                session_id=SID,
                network_id="",
                home_device=NODE,
                placement=SessionPlacement(
                    mode="local", network_id="", home_device=NODE, stamp_revision=1
                ),
                origin=origin,
            ),
        )
    now = ask_store.now_ms()
    ask_store.append_event(
        ask_store.session_dir(node, SID),
        {
            "v": ask_store.EVENT_SCHEMA,
            "kind": ask_store.EVENT_QUEUED,
            "at": now,
            "ask_id": "ask_site_card",
            "expires_at": now + 3_600_000,
            "questions": [{"id": "q0", "question": "Allow example.com?", "options": []}],
        },
    )
    NotificationStore(node).notify(SID, title="Build done", priority="high", key="build")


def _listing(rig: Rig, viewer: str, *, origin: dict[str, Any] | None = None) -> dict[str, Any]:
    """The node's catalogue row for ``viewer``, exactly as ``_rows_for_viewer`` stamps it."""
    row = {"session_id": SID, "state": "stored", "origin": origin}
    link = rig.link(viewer)
    ra.stamp_rows_for_viewer(
        rig.node,
        [row],
        viewer,
        operator_viewer=ob.is_operator_link(rig.node, link),
        self_device_id=NODE,
    )
    return row


def _reaches_nobody(rig: Rig, viewer: str) -> None:
    _node_started_session(rig.node)
    row = _listing(rig, viewer)
    assert "notices" not in row and "attention" not in row


# ---------------------------------------------------------------------------
# Positive rows
# ---------------------------------------------------------------------------


def test_an_ask_a_site_card_and_a_notify_reach_the_bound_operator_only(rig: Rig) -> None:
    _bind(rig)
    _node_started_session(rig.node)
    assert ob.is_operator_link(rig.node, rig.link(rig.mac_id))
    row = _listing(rig, rig.mac_id)
    keys = [n["key"] for n in row["notices"]]
    assert any(k.startswith("remote-ask:") for k in keys), keys
    assert "build" in keys
    # Notices only: a node-started session's completion is not paged.
    assert "attention" not in row and "attention_unknown" not in row
    # The co-member sees the row without either field.
    co_row = _listing(rig, CO)
    assert "notices" not in co_row and "attention" not in co_row
    # The notify result says FORWARDED, to the operator's device, by name.
    assert ra.notice_forwarding(rig.node, SID) == (ra.FORWARDED, rig.mac_id)
    assert ra.forwarded_notice_sentence(rig.node, SID) == (
        f" Posted on {NODE}-box; it will be forwarded to {rig.mac_id}-box, the operator's device."
    )


@pytest.mark.parametrize(
    ("marker", "stamp_origin"),
    [
        # Local ``origin.json`` markers an AGENT's path writes on the node.
        ('{"origin": "agent-workstream"}', None),
        ('{"origin": "agent-shell"}', None),
        ('{"origin": "subagent"}', None),
        ('{"origin": "agent-config"}', None),
        # A future value, and one that cannot be parsed: default-deny (#4001).
        ('{"origin": "scheduled"}', None),
        ('{"origin": "agent-wor', None),
        # A stamp started on this node that says an agent asked for it.
        (None, {"kind": "agent", "source_device": "", "source_session_id": ""}),
        (None, {"kind": "user", "source_device": "", "started_by": "agent"}),
    ],
)
def test_an_agent_started_node_session_keeps_notify_here_but_its_ask_travels(
    rig: Rig, marker: str | None, stamp_origin: dict[str, Any] | None
) -> None:
    """Manager rule 2026-11-15: ``notify`` from an AGENT-started session stays on the
    node (#4001, and "child/reviewer/QA sessions never notify the operator
    directly", 2026-11-13); its ask still reaches the bound Mac; the result says so."""
    _bind(rig)
    _node_started_session(rig.node, origin=stamp_origin)
    if marker is not None:
        (rig.node / "sessions" / SID / "origin.json").write_text(marker, encoding="utf-8")
    row = _listing(rig, rig.mac_id, origin=stamp_origin)
    keys = [n["key"] for n in row.get("notices") or ()]
    if stamp_origin is not None and stamp_origin.get("kind") == "agent":
        # A ``kind: agent`` stamp the operator's own device did not place (here:
        # started on the node, no source): the narrow gate (security review P1,
        # ``ra.agent_child_forwards_ordinary_asks``) keeps its ordinary ask here,
        # exactly as before; only an operator-placed agent child's asks travel.
        assert keys == [], keys
    else:
        assert keys and all(k.startswith(ra.ASK_NOTICE_PREFIX) for k in keys), keys
    assert "build" not in keys
    assert ra.notice_forwarding(rig.node, SID) == (ra.LOCAL_ONLY, "")
    assert ra.forwarded_notice_sentence(rig.node, SID) == (
        f" Shown on {NODE}-box only; it was not forwarded to your other devices."
    )


def test_a_forked_node_session_is_the_humans_and_its_notify_travels(rig: Rig) -> None:
    """``fork`` is the operator's own branch (``resume.USER_ORIGINS``): not an agent's."""
    _bind(rig)
    _node_started_session(rig.node)
    (rig.node / "sessions" / SID / "origin.json").write_text(
        '{"origin": "fork", "parent": "abc"}', encoding="utf-8"
    )
    keys = [n["key"] for n in _listing(rig, rig.mac_id)["notices"]]
    assert "build" in keys
    assert ra.notice_forwarding(rig.node, SID) == (ra.FORWARDED, rig.mac_id)


def test_the_mac_raises_a_started_on_owner_notify_only_from_a_node_it_onboarded() -> None:
    """Mac half (``peer_rows._attested_notices``): a stampless row's ``notify`` passes
    only from a bound node and only if nothing on it says an agent started it;
    asks always pass; a co-member it never onboarded raises only asks."""
    from local_operator.session.peer_rows import _attested_notices

    ask = (f"{ra.ASK_NOTICE_PREFIX}k1", 1, "high", "Which branch?", 5)
    note = ("build", 1, "high", "Build done", 5)
    bound = frozenset({NODE})
    assert _attested_notices(SimpleNamespace(notices=(note, ask), origin={}), NODE, bound) == (
        note,
        ask,
    )
    self_origin = {"kind": "user", "source_device": NODE, "source_session_id": ""}
    row = SimpleNamespace(notices=(note, ask), origin=self_origin)
    assert _attested_notices(row, NODE, bound) == (note, ask)
    # A co-member the Mac never onboarded: asks only.
    assert _attested_notices(SimpleNamespace(notices=(note, ask), origin={}), CO, bound) == (ask,)
    # Agent-started, even from the bound node: asks only.
    for origin in (
        {"kind": "agent", "source_device": NODE},
        {"kind": "user", "started_by": "agent"},
    ):
        row = SimpleNamespace(notices=(note, ask), origin=origin)
        assert _attested_notices(row, NODE, bound) == (ask,), origin
    # A session another device placed on the node keeps #4001's rule untouched.
    placed = {"kind": "user", "source_device": "d_elsewhere", "source_session_id": ""}
    row = SimpleNamespace(notices=(note, ask), origin=placed)
    assert _attested_notices(row, NODE, bound) == (ask,)


def test_the_network_only_kind_is_a_proof_too(rig: Rig) -> None:
    from local_operator.network.onboard_approvals import request_device

    record = request_device(
        host="node.test",
        user="ec2-user",
        host_key_fp="SHA256:fixture",
        network=NET,
        credential_ref="ssh-node-ref",
        network_only=True,
        root=rig.mac,
    )
    A.approve_network_enrollment(
        record["approval_id"],
        authority_version=1,
        scope="network_only",
        digest=record["request_digest"],
        root=rig.mac,
    )
    # FIELD PATH (manager question): the on-disk enrollment file wraps the record,
    # so ``jq`` reads ``.record.what.network_id``; the SIGNED preimage carries it
    # flat at ``what.network_id``, which is the path the binding reads.
    raw = json.loads(A.record_path(record["approval_id"], rig.mac).read_text())
    assert raw["record"]["what"]["network_id"] == NET
    assert ob.own_proofs(rig.mac, NET, for_device=NODE) == []
    ob.record_onboarded(rig.mac, approval_id=record["approval_id"], network_id=NET, device_id=NODE)
    proofs = ob.own_proofs(rig.mac, NET, for_device=NODE)
    assert proofs and proofs[0]["kind"] == enrollment.KIND
    assert proofs[0]["request"]["what"]["network_id"] == NET
    assert ob.verify_proof(rig.node, proofs[0], network_id=NET, device_id=rig.mac_id) == (True, "")


def test_each_onboarded_node_gets_exactly_its_own_proof(rig: Rig) -> None:
    """S1: the decision that onboarded THAT node, and no other node's, ever."""
    _network(rig.mac, rig.mac_id, (rig.mac_id, NODE, CO, "d_other"))
    other = _onboard(rig, host="other.test", at=time.time() + 5, admitted="d_other")
    mine = _onboard(rig, host="node.test")
    [proof] = ob.own_proofs(rig.mac, NET, for_device=NODE)
    assert proof["approval_id"] == mine["approval_id"]
    assert proof["request"]["device"]["host"] == "node.test"
    [theirs] = ob.own_proofs(rig.mac, NET, for_device="d_other")
    assert theirs["approval_id"] == other["approval_id"]
    # No fallback to the newest proof for the network: an un-onboarded peer, the
    # wrong network or no device at all gets nothing.
    assert ob.own_proofs(rig.mac, NET, for_device=CO) == []
    assert ob.own_proofs(rig.mac, "n_other", for_device=NODE) == []
    assert ob.own_proofs(rig.mac, NET) == []


class _WireLink:
    """A link whose ``request`` records every frame the Mac would put on the wire."""

    def __init__(self, device_id: str, caps: frozenset[str] = CAPS) -> None:
        self.device_id = device_id
        self.network_id = NET
        self.capabilities = caps
        self.frames: list[dict[str, Any]] = []

    def request(self, frame: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        self.frames.append(frame)
        return {"op": "ack", "detail": {}}


def _mac_server(rig: Rig) -> Any:
    return SimpleNamespace(root=rig.mac, _next_relay_req=lambda: 7)


def test_s1_a_co_member_is_sent_no_proof_even_for_a_device_id_less_card(rig: Rig) -> None:
    """S1: ``request_device`` files ``device.device_id`` empty; no fallback reaches CO."""
    approved = _onboard(rig)
    assert approved["device"]["device_id"] == ""  # the filing shape this guards
    co = _WireLink(CO)
    assert ob.present(_mac_server(rig), co) is None
    assert co.frames == []
    # Not even with NOTHING recorded at all (a pre-upgrade onboarding).
    _onboard(rig, host="legacy.test", at=time.time() + 5, admitted="")
    assert ob.present(_mac_server(rig), co) is None
    assert co.frames == []
    # The onboarded node gets one frame carrying exactly its own proof.
    node = _WireLink(NODE)
    ob.present(_mac_server(rig), node)
    [frame] = node.frames
    assert frame["op"] == ob.OP
    assert [p["approval_id"] for p in frame["proofs"]] == [approved["approval_id"]]


def test_r1_n1_a_node_without_the_capability_is_sent_nothing(rig: Rig) -> None:
    _onboard(rig)
    old = _WireLink(NODE, caps=frozenset({wire.REMOTE_ATTENTION_V1}))
    assert ob.present(_mac_server(rig), old) is None
    assert old.frames == []


def test_record_onboarded_refuses_path_shaped_ids(rig: Rig) -> None:
    for bad in ("..", "../x", "a/b", ""):
        assert not ob.record_onboarded(rig.mac, approval_id="ap_x", network_id=NET, device_id=bad)
        assert not ob.record_onboarded(rig.mac, approval_id=bad, network_id=NET, device_id=NODE)
    assert ob.onboarded_devices(rig.mac) == {}


def test_the_binding_proof_in_use_survives_the_30_day_prune(rig: Rig) -> None:
    """M1: the decision presented to each onboarded node is exempt; others prune."""
    old = _onboard(rig, host="old.test", at=time.time() - 1000)
    new = _onboard(rig, host="new.test")
    unrecorded = _onboard(rig, host="never.test", at=time.time() + 5, admitted="")
    for record in (old, new, unrecorded):
        path = A.record_path(record["approval_id"], rig.mac)
        raw = json.loads(path.read_text())
        raw["state"] = A.STATE_CONNECTED  # terminal
        raw["decided_at"] = time.time() - A.TERMINAL_PRUNE_AGE_S - (100 if record is new else 200)
        path.write_text(json.dumps(raw))
    A.sweep(root=rig.mac)
    assert not A.record_path(old["approval_id"], rig.mac).exists()
    assert not A.record_path(unrecorded["approval_id"], rig.mac).exists()
    assert A.record_path(new["approval_id"], rig.mac).exists()
    assert [p["approval_id"] for p in ob.own_proofs(rig.mac, NET, for_device=NODE)] == [
        new["approval_id"]
    ]


# ---------------------------------------------------------------------------
# Negative rows: each yields no forwarding and the honest node-only sentence
# ---------------------------------------------------------------------------


def _node_only(rig: Rig, viewer: str) -> None:
    _reaches_nobody(rig, viewer)
    ra.record_forwarding_origin(rig.node, viewer)
    assert ra.notice_forwarding(rig.node, SID) == (ra.LOCAL_ONLY, "")
    assert "only" in ra.forwarded_notice_sentence(rig.node, SID)


def test_a_forged_admin_role_binds_nothing(rig: Rig) -> None:
    record = net_store.load(NET, rig.node)
    for member in record.members:
        if member.device_id == CO:
            member.role = "admin"
    net_store.save(record, rig.node)
    assert not ob.is_operator_link(rig.node, rig.link(CO))
    _node_only(rig, CO)


def test_a_proof_replayed_on_another_network_is_refused(rig: Rig) -> None:
    proof = _bind(rig)
    _network(rig.node, NODE, (NODE, rig.mac_id), network_id="n_other")
    reply = ob.accept_presented(rig.node, rig.link(rig.mac_id, "n_other"), {"proofs": [proof]})
    assert reply == {"accepted": False, "reason": "network_mismatch"}
    # Planted by a same-uid writer under the other network's name: still refused.
    source = ob._stored_path(rig.node, NET, rig.mac_id)
    planted = ob._stored_path(rig.node, "n_other", rig.mac_id)
    assert source is not None and planted is not None
    planted.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, planted)
    assert not ob.is_operator_link(rig.node, rig.link(rig.mac_id, "n_other"))


@pytest.mark.parametrize("how", ["removed", "burned"])
def test_a_removed_or_burned_mac_binds_nothing(rig: Rig, how: str) -> None:
    """S3: network membership is THE revocation lever, read live on every use."""
    _bind(rig)
    record = net_store.load(NET, rig.node)
    if how == "burned":
        record.removed_ids.append(rig.mac_id)
    else:
        for member in record.members:
            if member.device_id == rig.mac_id:
                member.lifecycle = "expired"
                member.removed_at = time.time()
    net_store.save(record, rig.node)
    assert not ob.is_operator_link(rig.node, rig.link(rig.mac_id))
    _node_only(rig, rig.mac_id)


def test_s3_the_anchor_device_list_is_not_consulted(rig: Rig) -> None:
    """The anchor's ``devices`` holds operator KEY ids, never mesh ids: not a lever."""
    proof = _bind(rig)
    listed = dataclasses.replace(rig.anchor, devices=({"device_id": rig.mac_id, "revoked": True},))
    rig.install_anchor(listed)
    # Same verdict as without the entry; revocation goes through membership above.
    assert ob.verify_proof(rig.node, proof, network_id=NET, device_id=rig.mac_id) == (True, "")


def test_an_old_signer_is_refused_after_a_re_anchor(rig: Rig, tmp_path: Path) -> None:
    _bind(rig)
    rig.install_anchor(_make_key(tmp_path / "other-operator"))
    assert ob.verify_proof(
        rig.node, ob.load_stored(rig.node, NET, rig.mac_id), network_id=NET, device_id=rig.mac_id
    ) == (False, "old_signer")
    _node_only(rig, rig.mac_id)


def test_a_tampered_stored_proof_is_refused_on_next_use(rig: Rig) -> None:
    _bind(rig)
    path = ob._stored_path(rig.node, NET, rig.mac_id)
    assert path is not None and oct(path.stat().st_mode & 0o777) == "0o600"
    proof = json.loads(path.read_text())
    proof["request"]["device"]["host"] = "elsewhere.test"
    path.write_text(json.dumps(proof))
    assert not ob.is_operator_link(rig.node, rig.link(rig.mac_id))
    _node_only(rig, rig.mac_id)


def test_a_co_member_cannot_claim_the_macs_proof(rig: Rig) -> None:
    """Presented by CO: ``requested_by`` names the Mac, and editing it breaks the digest."""
    _onboard(rig)
    proof = ob.own_proofs(rig.mac, NET, for_device=NODE)[0]
    reply = ob.accept_presented(rig.node, rig.link(CO), {"proofs": [proof]})
    assert reply == {"accepted": False, "reason": "device_mismatch"}
    forged = json.loads(json.dumps(proof))
    forged["request"]["requested_by"]["device_id"] = CO
    reply = ob.accept_presented(rig.node, rig.link(CO), {"proofs": [forged]})
    assert reply == {"accepted": False, "reason": "signature_invalid"}
    _node_only(rig, CO)


def test_a_node_holding_the_anchor_key_has_no_approver(rig: Rig) -> None:
    from local_operator.operator.keychain import default_file_path

    proof = _bind(rig)
    target = default_file_path(rig.node)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(default_file_path(rig.mac), target)
    assert ob.verify_proof(rig.node, proof, network_id=NET, device_id=rig.mac_id) == (
        False,
        "no_approver",
    )
    _node_only(rig, rig.mac_id)


def test_a_non_root_owned_anchor_is_never_trusted(rig: Rig) -> None:
    proof = _bind(rig)
    rig.install_anchor(rig.anchor, root_owned=False)
    assert ob.verify_proof(rig.node, proof, network_id=NET, device_id=rig.mac_id) == (
        False,
        "no_installed_anchor",
    )


def test_an_old_mac_without_the_capability_gets_node_only(rig: Rig) -> None:
    _bind(rig)
    old = rig.link(rig.mac_id, caps=frozenset({wire.REMOTE_ATTENTION_V1}))
    assert not ob.is_operator_link(rig.node, old)


def test_r1_m1_a_downgraded_mac_gets_the_node_only_sentence(rig: Rig) -> None:
    """Bound and collecting, then back as an older build: tool text follows the catalogue."""
    _bind(rig)
    _node_started_session(rig.node)
    assert "notices" in _listing(rig, rig.mac_id)
    assert ra.notice_forwarding(rig.node, SID) == (ra.FORWARDED, rig.mac_id)
    old = rig.link(rig.mac_id, caps=frozenset({wire.REMOTE_ATTENTION_V1}))
    row = {"session_id": SID, "state": "stored", "origin": None}
    ra.stamp_rows_for_viewer(
        rig.node,
        [row],
        rig.mac_id,
        operator_viewer=ob.is_operator_link(rig.node, old),
        self_device_id=NODE,
    )
    assert "notices" not in row
    assert ra.notice_forwarding(rig.node, SID) == (ra.LOCAL_ONLY, "")
    assert "only" in ra.forwarded_notice_sentence(rig.node, SID)
    # Upgraded again: forwarding (and the sentence) come back.
    assert "notices" in _listing(rig, rig.mac_id)
    assert ra.notice_forwarding(rig.node, SID) == (ra.FORWARDED, rig.mac_id)


def test_r1_m2_two_bound_devices_keep_separate_slots(rig: Rig, tmp_path: Path) -> None:
    """Each device's link-up stores into its own slot; neither displaces the other."""
    _bind(rig)
    assert ob.unique_operator_device(rig.node, NET) == rig.mac_id
    second = tmp_path / "second"
    second.mkdir()
    rig.monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(second))
    from tests.unit.network.test_approvals_store import _sign_decision as sign

    second_id = load_or_mint(second).device_id
    shutil.copytree(rig.mac / "operator", second / "operator", dirs_exist_ok=True)
    _network(second, second_id, (second_id, NODE, rig.mac_id))
    record = net_store.load(NET, rig.node)
    record.members.append(MemberRecord(device_id=second_id, name="second-box"))
    net_store.save(record, rig.node)
    from local_operator.network.onboard_approvals import request_device

    card = request_device(
        host="node.test", user="ec2-user", host_key_fp="SHA256:fixture", network=NET, root=second
    )
    at = time.time()
    A.approve(
        card["approval_id"],
        signature_hex=sign(second, card, "approve", at),
        decided_at=at,
        root=second,
    )
    ob.record_onboarded(second, approval_id=card["approval_id"], network_id=NET, device_id=NODE)
    proofs = ob.own_proofs(second, NET, for_device=NODE)
    reply = ob.accept_presented(rig.node, rig.link(second_id), {"proofs": proofs})
    assert reply == {"accepted": True, "reason": ""}
    # Both stay bound, whatever order their links come up in.
    for _ in range(2):
        assert ob.is_operator_link(rig.node, rig.link(rig.mac_id))
        assert ob.is_operator_link(rig.node, rig.link(second_id))
    assert ob.load_stored(rig.node, NET, rig.mac_id) is not None
    assert ob.load_stored(rig.node, NET, second_id) is not None
    # Typed delivery never ranks the two valid candidates by proof time.
    assert ob.unique_operator_device(rig.node, NET) == ""
    record.removed_ids.append(second_id)
    net_store.save(record, rig.node)
    assert ob.unique_operator_device(rig.node, NET) == rig.mac_id


def test_r1_m3_concurrent_stores_never_collide(rig: Rig) -> None:
    import threading

    proof = _bind(rig)
    errors: list[BaseException] = []

    def write() -> None:
        try:
            for _ in range(25):
                ob._store(rig.node, NET, rig.mac_id, proof)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=write) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert ob.load_stored(rig.node, NET, rig.mac_id) == proof
    leftovers = list(ob._bindings_dir(rig.node).rglob("*.tmp"))
    assert leftovers == []


def test_agent_children_and_co_member_placed_rows_are_unchanged(rig: Rig) -> None:
    _bind(rig)
    agent = {"kind": ra.AGENT_ORIGIN_KIND, "source_device": NODE, "source_session_id": "s_p"}
    _node_started_session(rig.node, origin=agent)
    # Started on the node (source NODE, not the operator's device): the narrow
    # gate (security review P1) keeps its ordinary ask here, as before.
    assert "notices" not in _listing(rig, rig.mac_id, origin=agent)
    assert "notices" not in _listing(rig, CO, origin=agent)
    assert ra.notice_forwarding(rig.node, SID)[0] == ra.LOCAL_ONLY
    placed = {"kind": "user", "source_device": CO, "source_session_id": ""}
    assert "notices" not in _listing(rig, rig.mac_id, origin=placed)
    assert "notices" in _listing(rig, CO, origin=placed)


@pytest.mark.parametrize("placed_by", ["mac", "node"])
def test_an_agent_childs_site_card_rides_the_verified_binding_only(
    rig: Rig, placed_by: str
) -> None:
    """Manager rule 2026-11-15: a site card only the operator can sign reaches the
    bound Mac even from an agent's child (the live repro: placed by an agent on the
    Mac), over ``is_operator_link`` — never to a co-member, never before binding."""
    from local_operator.asks import store as ask_store
    from local_operator.browser_bridge import site_approval

    source = rig.mac_id if placed_by == "mac" else NODE
    agent = {"kind": ra.AGENT_ORIGIN_KIND, "source_device": source, "source_session_id": "s_p"}
    _node_started_session(rig.node, origin=agent)
    now = ask_store.now_ms()
    ask_store.append_event(
        ask_store.session_dir(rig.node, SID),
        {
            "v": ask_store.EVENT_SCHEMA,
            "kind": ask_store.EVENT_QUEUED,
            "at": now,
            "ask_id": "a-site",
            "expires_at": now + 3_600_000,
            "questions": [
                site_approval.site_ask_question(
                    origin="https://example.com",
                    node_name="node",
                    node_device_id=NODE,
                    entry_id="e-1",
                )
            ],
        },
    )
    # Before binding: even the Mac that placed the child gets nothing.
    assert "notices" not in _listing(rig, rig.mac_id, origin=agent)
    _bind(rig)
    keys = [n["key"] for n in _listing(rig, rig.mac_id, origin=agent)["notices"]]
    if placed_by == "mac":
        # Operator-placed: the site card, after the child's ordinary ask (oldest
        # first, one list).
        assert keys == [f"{ra.ASK_NOTICE_PREFIX}ask_site_card", f"{ra.ASK_NOTICE_PREFIX}a-site"]
    else:
        # Not operator-placed: the signed-only leg, the site card alone (as base).
        assert keys == [f"{ra.ASK_NOTICE_PREFIX}a-site"]
    assert "notices" not in _listing(rig, CO, origin=agent)
    assert ra.notice_forwarding(rig.node, SID)[0] == ra.LOCAL_ONLY


@pytest.mark.parametrize("placed_by", ["mac", "node", "co"])
def test_an_agent_childs_ordinary_ask_reaches_the_verified_operator_only(
    rig: Rig, placed_by: str
) -> None:
    """Remote parity (2026-11-21; live repro d83f5525a563's a-e9c5): an agent-started
    node session the OPERATOR'S OWN device placed sends its ORDINARY ask to the
    bound Mac like a local agent child's reaches the local inbox — over
    ``is_operator_link`` only: never before binding, never to a co-member, and
    never its notify item. Placed by anyone else (security review P1: a co-member
    picks ``origin.kind`` itself), the ordinary ask reaches nobody."""
    source = {"mac": rig.mac_id, "node": NODE, "co": CO}[placed_by]
    agent = {"kind": ra.AGENT_ORIGIN_KIND, "source_device": source, "source_session_id": "s_p"}
    _node_started_session(rig.node, origin=agent)
    # No verified operator binding yet: nothing for anyone.
    assert "notices" not in _listing(rig, rig.mac_id, origin=agent)
    assert "notices" not in _listing(rig, CO, origin=agent)
    _bind(rig)
    row = _listing(rig, rig.mac_id, origin=agent)
    if placed_by == "mac":
        keys = [n["key"] for n in row["notices"]]
        assert keys == [f"{ra.ASK_NOTICE_PREFIX}ask_site_card"]  # the ordinary ask, no "build"
    else:
        assert "notices" not in row
    assert "notices" not in _listing(rig, CO, origin=agent)
    assert ra.notice_forwarding(rig.node, SID)[0] == ra.LOCAL_ONLY


def test_only_the_onboarding_kinds_and_approvals_are_proofs(rig: Rig) -> None:
    approved = _onboard(rig)
    for change in ({"kind": "operator_device_pair"}, {"kind": "profile_save"}):
        assert ob.proof_from_record({**approved, **change}, own_device_id=rig.mac_id) is None
    assert ob.proof_from_record({**approved, "state": "denied"}, own_device_id=rig.mac_id) is None
    assert ob.proof_from_record(approved, own_device_id=CO) is None
    proof = ob.proof_from_record(approved, own_device_id=rig.mac_id)
    assert proof is not None
    relabelled = {**proof, "kind": "operator_device_pair"}
    assert ob.verify_proof(rig.node, relabelled, network_id=NET, device_id=rig.mac_id) == (
        False,
        "kind_not_allowed",
    )


def test_s2_a_credential_share_shaped_device_onboard_is_no_proof(rig: Rig) -> None:
    """``device_onboard`` filed by the credential flows: refused by SHAPE on both sides.

    Worst case on purpose: the card names the network (what keeps it out today
    is only that it does not), carries the Mac as requester, and the operator
    really signed it.
    """
    from local_operator.network.approvals import _immutable_request

    trio = A.local_anchor_trio(rig.mac)
    assert trio is not None
    now = time.time()
    card = A.create_request(
        kind=A.KIND_DEVICE_ONBOARD,
        request_id=A.new_request_id(),
        requested_by={"device_id": rig.mac_id, "session_id": "", "surface": "cli"},
        device={"device_id": CO, "name": "co", "fingerprint": "fp"},
        what={
            "credential_finite_share": {"ref": "x"},
            "anchor": {k: trio[k] for k in ("key_id", "spki_fp", "statement_digest")},
            "network_id": NET,
        },
        credential_ref=None,
        created_at=now,
        expires_at=now + 3600,
        root=rig.mac,
    )
    approved = A.approve(
        card["approval_id"],
        signature_hex=_sign_decision(rig.mac, card, "approve", now),
        decided_at=now,
        root=rig.mac,
    )
    ob.record_onboarded(rig.mac, approval_id=card["approval_id"], network_id=NET, device_id=NODE)
    # The Mac never selects it ...
    assert ob.proof_from_record(approved, own_device_id=rig.mac_id) is None
    assert ob.own_proofs(rig.mac, NET, for_device=NODE) == []
    # ... and a node handed it anyway (a validly signed proof) refuses it.
    forged = {
        "v": ob.PROOF_VERSION,
        "kind": approved["kind"],
        "approval_id": approved["approval_id"],
        "request_id": approved["request_id"],
        "request": _immutable_request(approved),
        "decided_at": now,
        "sig": approved["signature"]["sig"],
        "key_id": approved["signature"]["key_id"],
    }
    assert ob.verify_proof(rig.node, forged, network_id=NET, device_id=rig.mac_id) == (
        False,
        "not_onboarding",
    )
    reply = ob.accept_presented(rig.node, rig.link(rig.mac_id), {"proofs": [forged]})
    assert reply == {"accepted": False, "reason": "not_onboarding"}
    assert not ob.is_operator_link(rig.node, rig.link(rig.mac_id))


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


def test_r1_the_onboarding_requester_is_computed_not_a_parameter(rig: Rig) -> None:
    """The provenance the binding rests on: no caller can name ``requested_by``."""
    import inspect

    from local_operator.network.onboard_approvals import request_device

    params = set(inspect.signature(request_device).parameters)
    assert not {"requested_by", "requester", "requester_device_id"} & params
    record = _onboard(rig)
    assert record["requested_by"]["device_id"] == rig.mac_id
    assert ob.PROOF_KINDS == {A.KIND_DEVICE_ONBOARD, enrollment.KIND}


def test_r5_the_signature_is_verified_once_not_per_listing(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.operator import verify

    _bind(rig)
    ob._reset_caches()
    calls = []
    real = verify.verify_signature

    def counting(**kwargs: Any) -> bool:
        calls.append(1)
        return real(**kwargs)

    monkeypatch.setattr(verify, "verify_signature", counting)
    for _ in range(20):
        assert ob.is_operator_link(rig.node, rig.link(rig.mac_id))
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Backfill: onboardings that predate the runner's ``operator-onboarded`` record
# ---------------------------------------------------------------------------


def _legacy_onboarding(
    rig: Rig, invites: dict[str, str], *, outcome: str = "admitted", host: str = "node.test"
) -> dict[str, Any]:
    """A pre-feature onboarding: signed approval, the runner's ``invite`` receipts
    and the Mac's own invite rows (``redeemed_by`` from the handshake) — but no
    ``operator-onboarded`` record, exactly what an older build left behind."""
    from local_operator.network.types import InviteRecord

    approved = _onboard(rig, host=host, admitted="")
    path = A.record_path(approved["approval_id"], rig.mac)
    record = json.loads(path.read_text(encoding="utf-8"))
    record.setdefault("receipts", [])
    for invite_id in invites:
        record["receipts"].append(
            {
                "run_id": "run_1",
                "step": "invite",
                "at": time.time(),
                "ok": True,
                "detail": f"invite {invite_id} minted for role drive; the approval"
                " pre-answered the pairing confirm",
                "digest": "",
            }
        )
    # The node's OWN claim, which the backfill must never read: it names CO.
    record["receipts"].append(
        {
            "run_id": "run_1",
            "step": "join",
            "at": time.time(),
            "ok": True,
            "detail": f"joined mesh as {CO}",
            "digest": "",
        }
    )
    path.write_text(json.dumps(record), encoding="utf-8")
    network = net_store.load(NET, rig.mac)
    for invite_id, redeemed_by in invites.items():
        network.invites.append(
            InviteRecord(
                invite_id=invite_id, state="consumed", outcome=outcome, redeemed_by=redeemed_by
            )
        )
    net_store.save(network, rig.mac)
    return approved


def test_backfill_ties_a_pre_feature_onboarding_to_its_node_only(rig: Rig) -> None:
    approved = _legacy_onboarding(rig, {"abcd2345": NODE})
    aid = approved["approval_id"]
    assert ob.own_proofs(rig.mac, NET, for_device=NODE) == [], "nothing presented before"
    dry = ob.backfill(rig.mac, dry_run=True)
    assert dry["networks"][NET] == [
        {"approval_id": aid, "kind": "device_onboard", "result": "resolved", "device_id": NODE}
    ]
    assert ob.onboarded_devices(rig.mac) == {}, "a dry run writes nothing"
    # No SSH host, user or credential reference in the printable report.
    text = json.dumps(dry)
    assert "node.test" not in text and "ssh-node-ref" not in text and "ec2-user" not in text
    real = ob.backfill(rig.mac)
    assert real["networks"][NET][0]["result"] == "recorded"
    assert ob.onboarded_devices(rig.mac) == {aid: (NET, NODE)}
    [proof] = ob.own_proofs(rig.mac, NET, for_device=NODE)
    assert proof["approval_id"] == aid
    assert ob.own_proofs(rig.mac, NET, for_device=CO) == [], "the co-member still gets nothing"
    # Idempotent.
    again = ob.backfill(rig.mac)
    assert again["networks"][NET][0]["result"] == "already_recorded"
    assert ob.onboarded_devices(rig.mac) == {aid: (NET, NODE)}


def test_backfill_runs_lazily_on_link_up_and_presents_to_that_node_only(rig: Rig) -> None:
    approved = _legacy_onboarding(rig, {"abcd2345": NODE})
    co = _WireLink(CO)
    assert ob.present(_mac_server(rig), co) is None and co.frames == []
    node = _WireLink(NODE)
    ob.present(_mac_server(rig), node)
    [frame] = node.frames
    assert [p["approval_id"] for p in frame["proofs"]] == [approved["approval_id"]]


def test_backfill_records_nothing_for_an_ambiguous_onboarding(rig: Rig) -> None:
    approved = _legacy_onboarding(rig, {"abcd2345": NODE, "efgh6789": CO})
    report = ob.backfill(rig.mac)
    [entry] = report["networks"][NET]
    assert entry["result"] == "skipped" and entry["reason"] == "ambiguous"
    assert entry["approval_id"] == approved["approval_id"]
    assert ob.onboarded_devices(rig.mac) == {}
    assert ob.own_proofs(rig.mac, NET, for_device=NODE) == []
    assert ob.own_proofs(rig.mac, NET, for_device=CO) == []


@pytest.mark.parametrize(
    ("invites", "outcome", "reason"),
    [
        # Only the node's own "joined … as <id>" claim: never read.
        ({}, "admitted", "no_invite_receipt"),
        # The invite was never admitted (a declined / wrong-device ceremony).
        ({"abcd2345": NODE}, "declined", "no_admitted_invite"),
        # Admitted, but that device is no member any more.
        ({"abcd2345": "d_gone"}, "admitted", "not_an_active_member"),
    ],
)
def test_backfill_skips_what_it_cannot_prove(
    rig: Rig, invites: dict[str, str], outcome: str, reason: str
) -> None:
    _legacy_onboarding(rig, invites, outcome=outcome)
    [entry] = ob.backfill(rig.mac)["networks"][NET]
    assert (entry["result"], entry["reason"]) == ("skipped", reason)
    assert ob.onboarded_devices(rig.mac) == {}


def test_backfill_never_overwrites_a_recorded_node(rig: Rig) -> None:
    approved = _legacy_onboarding(rig, {"abcd2345": CO})
    aid = approved["approval_id"]
    assert ob.record_onboarded(rig.mac, approval_id=aid, network_id=NET, device_id=NODE)
    [entry] = ob.backfill(rig.mac)["networks"][NET]
    assert entry["result"] == "conflict"
    assert entry["recorded_device_id"] == NODE and entry["device_id"] == CO
    assert ob.onboarded_devices(rig.mac) == {aid: (NET, NODE)}


# ---------------------------------------------------------------------------
# Credential cards as binding proofs (PR #4030 R2-M1, security ruling (a)-(g))
# ---------------------------------------------------------------------------

#: A recipient key fingerprint in the shape both credential flows sign.
CARD_FP = "sha256:" + "ab" * 32
#: Values that must never reach a dry-run report (credential name, provider, account).
CARD_SECRETS = ("secret:fixture-card", "openai", "acct_fixture")


def file_card(
    root: Path,
    *,
    owner: str,
    recipient: str,
    network: str = NET,
    family: str = "finite_share",
    at: float = 0.0,
) -> dict[str, Any]:
    """The operator files and SIGNS one credential card on ``root`` (real store path).

    Built to the EXACT shape each flow mints, and asserted against that flow's
    own predicate (``finite_share.exact_shape`` / ``inheritance._parse``, via
    ``_card_target``), so the fixture cannot drift from what the flows sign.
    """
    from local_operator.network.credentials import finite_share, inheritance

    trio = A.local_anchor_trio(root)
    assert trio is not None
    anchor = {k: trio[k] for k in A.ANCHOR_KEYS}
    if family == "finite_share":
        data: dict[str, Any] = {
            "owner_device": owner,
            "network_id": network,
            "recipient_device": recipient,
            "public_key_fingerprint": CARD_FP,
            "key": "secret:fixture-card",
            "scope": "device",
            "denies": [
                {
                    "selector": {"credential_key": "secret:" + "fixture-card"},
                    "revision": 1,
                    "reason": "withdrawn",
                    "approval_ref": "ap_fixture",
                }
            ],
            "policy_revision": 1,
            "guard": None,
        }
        what = {finite_share.OP: data, "anchor": anchor}
    else:
        data = {
            "action": "grant",
            "owner_device": owner,
            "network_id": network,
            "recipient_device": recipient,
            "public_key_fingerprint": CARD_FP,
            "inherit": {
                "providers": {"ids": ["openai"], "future_logins": True},
                "mcp": {"urls": [], "future_logins": False},
                "origin": "owner-native-login",
            },
            "scope": {"principal_ref": anchor["key_id"], "account_id": "acct_fixture"},
        }
        what = {inheritance.OP: data, "anchor": anchor}
    now = time.time()
    card = A.create_request(
        kind=A.KIND_DEVICE_ONBOARD,
        request_id=A.new_request_id(),
        requested_by={"device_id": owner, "session_id": "", "surface": "cli"},
        device={"device_id": recipient, "fingerprint": CARD_FP, "name": "node-box"},
        what=what,
        credential_ref=None,
        created_at=now,
        expires_at=now + 3600,
        root=root,
    )
    assert ob._card_target(card) == (family, network, recipient)
    decided_at = at or now
    return A.approve(
        card["approval_id"],
        signature_hex=_sign_decision(root, card, "approve", decided_at),
        decided_at=decided_at,
        root=root,
    )


def _card(rig: Rig, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("owner", rig.mac_id)
    kwargs.setdefault("recipient", NODE)
    return file_card(rig.mac, **kwargs)


@pytest.mark.parametrize("family", ["finite_share", "inheritance"])
def test_a_signed_credential_card_binds_its_recipient_with_no_onboarding_record(
    rig: Rig, family: str
) -> None:
    """The Mac's real case: node2 joined by invite, no SSH onboarding, but cards for it."""
    card = _card(rig, family=family)
    assert ob.onboarded_devices(rig.mac) == {}, "no onboarding record or backfill involved"
    [proof] = ob.own_proofs(rig.mac, NET, for_device=NODE)
    assert proof["approval_id"] == card["approval_id"]
    reply = ob.accept_presented(rig.node, rig.link(rig.mac_id), {"proofs": [proof]})
    assert reply == {"accepted": True, "reason": ""}
    # Q3: the verdict is recorded at acceptance, so ``notify`` says "forwarded"
    # before the Mac's first listing on this link.
    assert ob.operator_device(rig.node) == (rig.mac_id, NET)
    assert ob.is_operator_link(rig.node, rig.link(rig.mac_id))
    _node_started_session(rig.node)
    row = _listing(rig, rig.mac_id)
    assert "notices" in row
    co = _listing(rig, CO)
    assert "notices" not in co


def test_a_co_member_is_presented_no_card(rig: Rig) -> None:
    """Ruling (b): a card goes to its recipient only; every other link gets 0 frames."""
    _card(rig)
    co = _WireLink(CO)
    assert ob.present(_mac_server(rig), co) is None
    assert co.frames == []
    node = _WireLink(NODE)
    ob.present(_mac_server(rig), node)
    [frame] = node.frames
    assert len(frame["proofs"]) == 1


def test_a_card_for_another_recipient_is_refused_by_the_node(rig: Rig) -> None:
    """Ruling (c): a card the operator signed for CO, presented to NODE, binds nothing."""
    from local_operator.network.approvals import _immutable_request

    card = _card(rig, recipient=CO)
    assert ob.own_proofs(rig.mac, NET, for_device=NODE) == []
    [for_co] = ob.own_proofs(rig.mac, NET, for_device=CO)
    assert for_co["request"] == _immutable_request(card)
    reply = ob.accept_presented(rig.node, rig.link(rig.mac_id), {"proofs": [for_co]})
    assert reply == {"accepted": False, "reason": "not_recipient"}
    assert ob.load_stored(rig.node, NET, rig.mac_id) is None
    assert not ob.is_operator_link(rig.node, rig.link(rig.mac_id))


def test_a_card_replayed_on_another_network_is_refused(rig: Rig) -> None:
    """Ruling (c): the network comes from the signed ``what.credential_*.network_id``."""
    _network(rig.mac, rig.mac_id, (rig.mac_id, NODE), network_id="n_other")
    _network(rig.node, NODE, (NODE, rig.mac_id), network_id="n_other")
    _card(rig, network="n_other")
    [proof] = ob.own_proofs(rig.mac, "n_other", for_device=NODE)
    assert ob.own_proofs(rig.mac, NET, for_device=NODE) == []
    reply = ob.accept_presented(rig.node, rig.link(rig.mac_id), {"proofs": [proof]})
    assert reply == {"accepted": False, "reason": "network_mismatch"}
    # Only an unsigned top-level field could have said NET; there is none to read.
    proof["request"]["what"]["network_id"] = NET
    reply = ob.accept_presented(rig.node, rig.link(rig.mac_id), {"proofs": [proof]})
    assert reply["accepted"] is False


def test_a_tampered_card_owner_fails_the_signature(rig: Rig) -> None:
    """Ruling (d)/(g): rewriting owner + requested_by consistently keeps the shape, not the sig."""
    import copy

    _card(rig)
    [proof] = ob.own_proofs(rig.mac, NET, for_device=NODE)
    forged = copy.deepcopy(proof)
    forged["request"]["what"]["credential_finite_share"]["owner_device"] = CO
    forged["request"]["requested_by"]["device_id"] = CO
    assert ob._card_target(forged["request"]) is not None, "still the exact shape"
    assert ob.verify_proof(rig.node, forged, network_id=NET, device_id=CO) == (
        False,
        "signature_invalid",
    )
    reply = ob.accept_presented(rig.node, rig.link(CO), {"proofs": [forged]})
    assert reply == {"accepted": False, "reason": "signature_invalid"}


def test_a_hybrid_card_shape_is_no_proof(rig: Rig) -> None:
    """Ruling (a): an exact-card ``what`` plus onboarding keys is neither shape."""
    import copy

    _card(rig)
    [proof] = ob.own_proofs(rig.mac, NET, for_device=NODE)
    hybrid = copy.deepcopy(proof)
    hybrid["request"]["what"].update(connect=True, install=True)
    assert ob._card_target(hybrid["request"]) is None
    assert ob.verify_proof(rig.node, hybrid, network_id=NET, device_id=rig.mac_id) == (
        False,
        "not_onboarding",
    )


def test_an_old_node_is_sent_no_card(rig: Rig) -> None:
    """Ruling (g): a node without ``operator-binding-v1`` gets nothing, fail-closed."""
    _card(rig)
    old = _WireLink(NODE, caps=frozenset({wire.REMOTE_ATTENTION_V1}))
    assert ob.present(_mac_server(rig), old) is None
    assert old.frames == []


def test_one_card_per_recipient_is_kept_newest_wins(rig: Rig) -> None:
    """Ruling (f): the newest card per (network, recipient) is presented and retained."""
    old = _card(rig, at=time.time() - 60)
    new = _card(rig, family="inheritance")
    [proof] = ob.own_proofs(rig.mac, NET, for_device=NODE)
    assert proof["approval_id"] == new["approval_id"]
    retained = ob.retained_approval_ids(rig.mac)
    assert new["approval_id"] in retained and old["approval_id"] not in retained
    # Alongside an onboarding proof for the same node, both families travel
    # (newest first), so a node that refuses one still binds by the other.
    onboarding = _onboard(rig, at=time.time() + 5)
    ids = [p["approval_id"] for p in ob.own_proofs(rig.mac, NET, for_device=NODE)]
    assert ids == [onboarding["approval_id"], new["approval_id"]]


@pytest.mark.parametrize("how", ["removed", "burned"])
def test_s5_a_removed_node_is_presented_and_retained_nothing(rig: Rig, how: str) -> None:
    """S5: membership is re-checked at presentation AND in the prune-retained set."""
    onboarding = _onboard(rig)
    card = _card(rig)
    assert len(ob.own_proofs(rig.mac, NET, for_device=NODE)) == 2
    record = net_store.load(NET, rig.mac)
    if how == "removed":
        record.members = [m for m in record.members if m.device_id != NODE]
    else:
        record.removed_ids.append(NODE)
    net_store.save(record, rig.mac)
    assert ob.own_proofs(rig.mac, NET, for_device=NODE) == []
    retained = ob.retained_approval_ids(rig.mac)
    assert onboarding["approval_id"] not in retained and card["approval_id"] not in retained


def test_the_dry_run_reports_card_proofs_by_id_only(rig: Rig) -> None:
    old = _card(rig, at=time.time() - 60)
    new = _card(rig, family="inheritance")
    for_co = _card(rig, recipient=CO)
    gone = _card(rig, recipient="d_gone")
    dry = ob.backfill(rig.mac, dry_run=True)
    cards = dry["credential_cards"][NET]
    assert sorted(cards[NODE], key=lambda e: e["approval_id"]) == sorted(
        [
            {"approval_id": old["approval_id"], "family": "finite_share", "result": "superseded"},
            {"approval_id": new["approval_id"], "family": "inheritance", "result": "presented"},
        ],
        key=lambda e: e["approval_id"],
    )
    assert cards[CO] == [
        {"approval_id": for_co["approval_id"], "family": "finite_share", "result": "presented"}
    ]
    assert cards["d_gone"] == [
        {
            "approval_id": gone["approval_id"],
            "family": "finite_share",
            "result": "skipped",
            "reason": "not_an_active_member",
        }
    ]
    assert dry["networks"] == {}, "cards need no backfill"
    text = json.dumps(dry)
    for value in CARD_SECRETS:
        assert value not in text


def test_the_invite_prune_keeps_an_admitted_invite_a_retained_onboarding_names(
    rig: Rig,
) -> None:
    """R2-M1(b): the 24 h invite prune no longer strands an onboarding's backfill chain."""
    from local_operator.network.types import InviteRecord

    approved = _legacy_onboarding(rig, {"abcd2345": NODE})
    network = net_store.load(NET, rig.mac)
    old = time.time() - 3 * 24 * 3600
    for invite in network.invites:
        invite.minted_at = old
        invite.redeemed_at = old
    # Controls: an unnamed admitted invite, and a named one whose node is gone.
    network.invites.append(
        InviteRecord(
            invite_id="zzzz9999",
            state="consumed",
            outcome="admitted",
            redeemed_by=CO,
            minted_at=old,
            redeemed_at=old,
        )
    )
    net_store.save(network, rig.mac)
    assert net_store.binding_invite_ids(rig.mac) == frozenset({"abcd2345"})
    assert net_store.sweep_invites(rig.mac) == 1
    kept = {i.invite_id for i in net_store.load(NET, rig.mac).invites}
    assert kept == {"abcd2345"}
    report = ob.backfill(rig.mac, dry_run=True)
    assert report["networks"][NET][0]["result"] == "resolved"
    assert report["networks"][NET][0]["approval_id"] == approved["approval_id"]
    # The node leaves: its admitted row is no longer worth keeping.
    network = net_store.load(NET, rig.mac)
    network.members = [m for m in network.members if m.device_id != NODE]
    net_store.save(network, rig.mac)
    assert net_store.sweep_invites(rig.mac) == 1
    assert net_store.load(NET, rig.mac).invites == []


def test_s6_the_lineage_registry_outranks_a_missing_origin_marker(rig: Rig) -> None:
    """S6: an agent-opened session stays an agent's even with ``origin.json`` deleted."""
    from local_operator.guardrails import provenance
    from local_operator.resume import ORIGIN_NAME

    _bind(rig)
    _node_started_session(rig.node)
    marker = rig.node / "sessions" / SID / ORIGIN_NAME
    assert not marker.exists()
    assert ra.is_non_agent_session(rig.node, SID, None, started_here=True)
    provenance.record_lineage(SID, origin="subagent", parent="s_parent", state_root=rig.node)
    assert not ra.is_non_agent_session(rig.node, SID, None, started_here=True)
    row = _listing(rig, rig.mac_id)
    assert "build" not in json.dumps(row.get("notices", {})), "its notify stays here"
    assert "remote-ask:" in json.dumps(row.get("notices", {})), "its ask still travels"
    # A fork is the human's own branch: the registry never records one.
    provenance.record_lineage("s_forked_one", origin="fork", state_root=rig.node)
    assert "s_forked_one" not in provenance.read_lineage(rig.node)


def test_the_dry_run_names_a_card_it_could_not_check(rig: Rig) -> None:
    """A dry run must not read "no card" when the check itself could not run.

    Measured: under a bare ``python3`` without the runtime's dependencies,
    ``inheritance._parse`` -> ``reconcile.provider_ok`` raises
    ``ModuleNotFoundError: pydantic``; the card was silently missing.
    """
    from local_operator.network.credentials import reconcile

    card = _card(rig, family="inheritance")

    def unavailable(_provider: str) -> bool:
        raise ModuleNotFoundError("No module named 'pydantic'")

    rig.monkeypatch.setattr(reconcile, "provider_ok", unavailable)
    dry = ob.backfill(rig.mac, dry_run=True)
    assert dry["credential_cards"] == {}
    assert dry["credential_cards_refused"] == [
        {
            "approval_id": card["approval_id"],
            "family": "inheritance",
            "reason": "check_failed:ModuleNotFoundError",
        }
    ]
    assert ob.own_proofs(rig.mac, NET, for_device=NODE) == [], "fails closed"


# ---------------------------------------------------------------------------
# Round 3: the Mac's trusted-node set (Q4) and a tampered registry (S6-r3)
# ---------------------------------------------------------------------------


def _mac_listing(rig: Rig, owner: str, row: dict[str, Any]) -> list[Any]:
    """The Mac's REAL listing path (``peer_rows.peer_session_rows``) over ``row``.

    Only the relay catalogue is a double; the Mac's ``bound_nodes`` read runs
    against its own root, as in production.
    """
    from local_operator.network.projection import PeerRow
    from local_operator.session import peer_rows

    class _Peer:
        device_id = owner
        name = "node"
        network_id = NET
        reachable = True
        reason = ""

    class _Catalog:
        def peers(self) -> list[Any]:
            return [_Peer()]

        def rows(self) -> list[Any]:
            return [PeerRow.from_json(row, device_id=owner)]

    return list(peer_rows.peer_session_rows(rig.mac, ttl_s=0, catalog=_Catalog()))


def _notice_keys(rows: list[Any]) -> list[str]:
    [row] = rows
    return [str(claim[0]) for claim in (row.remote_notices or ())]


def test_q4_a_card_bound_nodes_notify_passes_the_macs_real_listing(rig: Rig) -> None:
    """Q4: a node bound only by a signed card (no onboarding record) gets its notify raised.

    Before the fix the Mac's filter read ``onboarded_devices`` alone, so the
    node said "will be forwarded" (it accepted the card) while the Mac dropped
    the notify.
    """
    _card(rig)
    assert ob.onboarded_devices(rig.mac) == {}
    [proof] = ob.own_proofs(rig.mac, NET, for_device=NODE)
    assert ob.accept_presented(rig.node, rig.link(rig.mac_id), {"proofs": [proof]})["accepted"]
    assert ob.bound_devices(rig.mac) == frozenset({NODE})
    assert ob.bound_devices(rig.mac, NET) == frozenset({NODE})
    assert ob.bound_devices(rig.mac, "n_other") == frozenset()
    _node_started_session(rig.node)
    assert ob.operator_device(rig.node) == (rig.mac_id, NET), "the node's side says bound"
    keys = _notice_keys(_mac_listing(rig, NODE, _listing(rig, rig.mac_id)))
    assert "build" in keys, "the node said forwarded; the Mac must raise it"
    assert any(key.startswith(ra.ASK_NOTICE_PREFIX) for key in keys)


def test_q4_a_co_members_notify_does_not_pass_the_macs_filter(rig: Rig) -> None:
    """A co-member with no card and no onboarding record raises asks only."""
    _card(rig)  # NODE is bound; CO is not
    [proof] = ob.own_proofs(rig.mac, NET, for_device=NODE)
    assert ob.accept_presented(rig.node, rig.link(rig.mac_id), {"proofs": [proof]})["accepted"]
    assert CO not in ob.bound_devices(rig.mac)
    _node_started_session(rig.node)
    # The bytes a (hostile or misconfigured) co-member could put on its own row:
    # the bound node's own listing, replayed as CO's.
    forged = _listing(rig, rig.mac_id)
    keys = _notice_keys(_mac_listing(rig, CO, forged))
    assert "build" not in keys
    assert any(key.startswith(ra.ASK_NOTICE_PREFIX) for key in keys), "asks still travel"


@pytest.mark.parametrize("bound_by", ["card", "onboarding"])
def test_q4_a_removed_nodes_notify_does_not_pass_the_macs_filter(rig: Rig, bound_by: str) -> None:
    """Membership is the revocation lever on the Mac's side too, for either binding."""
    if bound_by == "card":
        _card(rig)
    else:
        _onboard(rig)
    assert NODE in ob.bound_devices(rig.mac)
    [proof, *_] = ob.own_proofs(rig.mac, NET, for_device=NODE)
    assert ob.accept_presented(rig.node, rig.link(rig.mac_id), {"proofs": [proof]})["accepted"]
    _node_started_session(rig.node)
    row = _listing(rig, rig.mac_id)
    assert "build" in _notice_keys(_mac_listing(rig, NODE, row)), "bound: raised"
    network = net_store.load(NET, rig.mac)
    for member in network.members:
        if member.device_id == NODE:
            member.lifecycle = "expired"
            member.removed_at = time.time()
    net_store.save(network, rig.mac)
    assert NODE not in ob.bound_devices(rig.mac)
    assert "build" not in _notice_keys(_mac_listing(rig, NODE, row))


def _agent_classification_after(rig: Rig, tamper: Any) -> None:
    """A recorded agent session, ``origin.json`` absent, registry tampered by ``tamper``."""
    from local_operator.guardrails import provenance
    from local_operator.resume import ORIGIN_NAME

    _bind(rig)
    _node_started_session(rig.node)
    assert not (rig.node / "sessions" / SID / ORIGIN_NAME).exists()
    provenance.record_lineage(SID, origin="subagent", parent="s_parent", state_root=rig.node)
    assert not ra.is_non_agent_session(rig.node, SID, None, started_here=True)  # memo primed
    tamper(provenance.lineage_path(rig.node))
    assert not ra.is_non_agent_session(rig.node, SID, None, started_here=True)
    # Any session, not only the one the registry named: the rows are gone.
    assert not ra.is_non_agent_session(rig.node, "s_unrecorded", None, started_here=True)
    row = _listing(rig, rig.mac_id)
    assert "build" not in json.dumps(row.get("notices", {})), "notify stays node-only"
    assert "remote-ask:" in json.dumps(row.get("notices", {})), "its ask still travels"


@pytest.mark.skipif(
    hasattr(__import__("os"), "geteuid") and __import__("os").geteuid() == 0,
    reason="root reads a mode-000 file",
)
def test_s6_r3_an_unreadable_registry_fails_closed(rig: Rig) -> None:
    import os

    path_holder: list[Path] = []

    def lock(path: Path) -> None:
        path_holder.append(path)
        os.chmod(path, 0)

    try:
        _agent_classification_after(rig, lock)
    finally:
        for path in path_holder:
            os.chmod(path, 0o600)


@pytest.mark.parametrize("how", ["emptied", "garbage"])
def test_s6_r3_an_emptied_or_unparseable_registry_fails_closed(rig: Rig, how: str) -> None:
    def tamper(path: Path) -> None:
        path.write_text("" if how == "emptied" else "not json\n{\n", encoding="utf-8")

    _agent_classification_after(rig, tamper)


def test_s6_r3_an_absent_registry_keeps_the_round_2_baseline(rig: Rig) -> None:
    from local_operator.guardrails import provenance

    _bind(rig)
    _node_started_session(rig.node)
    assert not provenance.lineage_path(rig.node).exists()
    assert ra.is_non_agent_session(rig.node, SID, None, started_here=True)
    assert "build" in json.dumps(_listing(rig, rig.mac_id).get("notices", {}))
