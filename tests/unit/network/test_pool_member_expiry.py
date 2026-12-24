"""Pool-grant expiry: the stop a pool member is admitted with is stored, enforced and shown.

WHY THIS FILE EXISTS. ``mesh-compute-pool.md`` §3.2/§3.3: a pool device may join
without a person confirming it BECAUSE its access expires on its own. The model
this file pins: the grant's stop IS the minted invite's own ``expires_at``
(``InviteRecord.expires_at`` = ``minted_at + ttl_s``, on the admitting device's
clock) — the invite the human already times is the grant, and the admitted member
row carries that absolute moment. No second clock is introduced: enforcement runs
on the owner's device, the one that minted the invite, so no cross-host comparison
enters. A DEVICE member is unchanged: a person admitted it with a code and its row
carries no expiry.

Each cell names the acceptance criterion it holds:

* before expiry — a pool member admitted from a pool invite is active, its row's
  ``expires_at`` equals the SAVED invite's, and authorisation still works;
* after expiry — ``MemberRecord.active`` is False the moment the stop passes (the
  seam every capability check reads, including an already-open link), and the
  owner's sweep writes ``lifecycle = "expired"`` plus exactly ONE
  ``pool_member_expired`` audit row, never a second;
* an open connection is CUT — the sweep closes the member's live link (a real
  two-relay link below) and touches no other link;
* device membership is unchanged — no expiry, never swept.

ISOLATION: the admission rig is the one ``test_pool_attestation_admission`` already
runs (real loopback relays, the pinned attestation vector, the CLI's own join
half). Time is driven by the sweep's ``now`` and by a scoped clock patch where the
property itself is what is under test.
"""

from __future__ import annotations

import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network import cli as net_cli
from local_operator.network import relay, store, types
from tests.unit.network import conftest as net_fixtures
from tests.unit.network.test_pool_attestation_admission import (
    _NETWORK_ID,
    _attestation_frame,
    _audit_rows,
    _init_pool_network,
    _join_as_pool,
    _join_body,
    _mint_pool_invite,
    _write_attestation,
)
from tests.unit.network.test_pool_attestation_admission import (
    pool_devices as _pool_devices_fixture,
)

# The fixture is IMPORTED (pytest resolves a fixture by the name in this module's
# namespace) without binding the import name directly, which pyflakes reads as a
# redefinition in every test that takes it as a parameter.
pool_devices = _pool_devices_fixture


def _admit_pool_member(
    server_a: relay.RelayServer,
    server_b: relay.RelayServer,
    host: str,
    port: int,
    tmp_path: Path,
) -> tuple[types.NetworkRecord, types.MemberRecord, types.InviteRecord]:
    """Run the REAL pool ceremony once and return the owner's record, the admitted
    row, and the SAVED invite row the grant's stop must come from."""
    record = _init_pool_network(server_a)
    token, envelope = _mint_pool_invite(server_a, record, role="drive")
    path = _write_attestation(tmp_path, _attestation_frame())
    _join_body(
        _join_as_pool(
            server_b, host=host, port=port, token=token, envelope=envelope, attestation_path=path
        )
    )
    refreshed = store.load(_NETWORK_ID, server_a.root)
    pod = refreshed.member(server_b.identity.device_id)
    assert pod is not None, refreshed.members
    invite = refreshed.invites[0]
    return refreshed, pod, invite


def _record_at(
    server_a: relay.RelayServer, pod: types.MemberRecord, *, now: float
) -> dict[str, Any] | None:
    """The member's row as the store holds it, read at ``now``."""
    fresh = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    if fresh is None:
        return None
    return {
        "lifecycle": fresh.lifecycle,
        "active": fresh.active,
        "expired": fresh.is_expired(now),
        "expires_at": fresh.expires_at,
    }


def _authorizer(server: relay.RelayServer, record: types.NetworkRecord) -> Any:
    from local_operator.network import authorizer as authorizer_mod

    state = SimpleNamespace(
        network=lambda network_id: record,
        local_session_ids=lambda: set(),
    )
    return authorizer_mod.Authorizer(state, server.audit)  # type: ignore[arg-type]


def _context(record: types.NetworkRecord, pod: types.MemberRecord, capabilities: set[str]) -> Any:
    return types.LinkContext(
        link_id="l_pool",
        device_id=pod.device_id,
        instance_id="i_pool",
        network_id=record.network_id,
        epoch=record.epoch,
        capabilities=frozenset(capabilities),
        phase="member",
    )


class _RecordingLink:
    """A link that records what the sweep asked it to do (shape double, no socket)."""

    def __init__(self, link_id: str, network_id: str, device_id: str) -> None:
        self.link_id = link_id
        self.network_id = network_id
        self.device_id = device_id
        self.sent: list[dict[str, Any]] = []
        self.closed: list[str] = []

    def send(self, frame: dict[str, Any]) -> bool:
        self.sent.append(dict(frame))
        return True

    def close(self, reason: str = "we-closed") -> None:
        self.closed.append(reason)


# ---------------------------------------------------------------------------
# Before expiry: stored at admission, active, authorisation still works
# ---------------------------------------------------------------------------


def test_a_pool_member_is_admitted_with_the_saved_invites_expiry(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Criterion 1: the expiry is STORED when the member is admitted, from the saved
    invite row — not from the token's claim — and the member is active before it."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)

    assert pod.kind == "pool"
    assert invite.member_kind == "pool"
    assert pod.expires_at is not None
    assert pod.expires_at == invite.expires_at, (pod.expires_at, invite.expires_at)
    assert pod.expires_at > time.time()
    assert pod.active
    # THE AUDIT ROW CARRIES THE SAME STOP, so an incident review can answer "how
    # long was this member admitted for" from the log alone.
    admitted = _audit_rows(server_a, "member_admitted")[-1]
    assert admitted["detail"]["member_kind"] == "pool"
    assert admitted["detail"]["expires_at"] == invite.expires_at

    # AUTHORISATION STILL WORKS BEFORE THE STOP: the capability set admission
    # wrote is what the authoriser grants from (the same seam the relay dispatches
    # through), and a pool-allowed list op passes.
    authorizer = _authorizer(server_a, record)
    granted = authorizer.check(
        _context(record, pod, set(pod.capabilities)), {"op": "net_member_list", "req": 1}
    )
    assert granted.action == "net_member_list"

    # THE SWEEP IS A NO-OP BEFORE THE STOP: one second earlier, nothing is retired.
    before = server_a._expire_pool_members(now=invite.expires_at - 1.0)  # noqa: SLF001
    assert before == []
    assert _record_at(server_a, pod, now=invite.expires_at - 1.0) == {
        "lifecycle": "active",
        "active": True,
        "expired": False,
        "expires_at": invite.expires_at,
    }
    assert _audit_rows(server_a, "pool_member_expired") == []


# ---------------------------------------------------------------------------
# After expiry: inactive at the seam, retired once by the sweep
# ---------------------------------------------------------------------------


def test_after_expiry_the_member_is_not_active_until_and_after_the_sweep_retires_it_once(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criteria 2 and 3: the stop is enforced at ``MemberRecord.active`` the moment
    it passes, and the sweep writes the ``expired`` lifecycle with ONE audit row."""
    server_a, server_b, host, port = pool_devices
    _, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None

    # THE PROPERTY IS THE SEAM: with the wall clock past the stop, a row nothing has
    # swept yet (lifecycle still ``active``) already reads inactive — every
    # ``member.active`` check in the relay (capabilities, handshake admission, ...)
    # stops granting from this moment, before the sweep has run.
    with monkeypatch.context() as scoped:
        scoped.setattr(types.time, "time", lambda: deadline + 0.5)
        row = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
        assert row is not None
        assert row.lifecycle == "active"
        assert row.is_expired() is True
        assert row.active is False
        # The authoriser's own capability source is ``member.active`` (the live link's
        # ``role_capabilities``) — asserted over a real link in
        # ``test_the_sweep_cuts_the_expired_pool_members_open_link``.

    # THE SWEEP: moves the row to ``expired`` and records exactly one audit row.
    retired = server_a._expire_pool_members(now=deadline + 1.0)  # noqa: SLF001
    assert retired == [pod.device_id]
    after = _record_at(server_a, pod, now=deadline + 1.0)
    assert after == {
        "lifecycle": "expired",
        "active": False,
        "expired": True,
        "expires_at": deadline,
    }
    rows = _audit_rows(server_a, "pool_member_expired")
    assert len(rows) == 1, rows
    assert rows[0]["actor"] == server_a.identity.device_id
    assert rows[0]["subject"] == pod.device_id
    assert rows[0]["network_id"] == _NETWORK_ID
    assert rows[0]["detail"] == {"member": pod.device_id, "sessions": [], "cut": []}

    # IDEMPOTENT: a second sweep (the next heartbeat) on an already-expired row
    # retires nothing and records nothing.
    again = server_a._expire_pool_members(now=deadline + 2.0)  # noqa: SLF001
    assert again == []
    assert len(_audit_rows(server_a, "pool_member_expired")) == 1


# ---------------------------------------------------------------------------
# The open connection is cut
# ---------------------------------------------------------------------------


def test_the_sweep_cuts_the_expired_pool_members_open_link(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Criterion 4: a link that is ALREADY OPEN when the grant expires is cut.

    A real two-relay link: the pod's own relay dials the owner and holds a member
    link. Before the stop the owner's link resolves capabilities from the member
    row; past the stop the same link resolves none, and the sweep is what actually
    closes it (sending ``net_bye`` with the reason, like ``_rehandshake_network``).
    """
    server_a, server_b, host, port = pool_devices
    _, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None

    # The pod's relay comes up and dials the owner: the owner holds an INBOUND link.
    server_b.start()
    dialled, reason = server_b.dial(
        _NETWORK_ID,
        host=f"{host}:{port}",
        epoch=1,
        expected_device=server_a.identity.device_id,
    )
    assert dialled is not None, reason

    def _inbound() -> Any:
        return server_a._link_for(server_b.identity.device_id)  # noqa: SLF001

    assert net_fixtures.wait_for(lambda: _inbound() is not None), "the owner never held the link"
    link = _inbound()
    assert link is not None and link.alive

    # BEFORE THE STOP: the live link's context is resolved from the member row and
    # grants the pool-allowed ops.
    assert link.context.capabilities == frozenset(pod.capabilities)

    # PAST THE STOP, BEFORE THE SWEEP: the same live link resolves NO capability —
    # ``role_capabilities`` reads ``member.active`` per use, so an open connection
    # loses its authority the moment the stop passes.
    with pytest.MonkeyPatch.context() as scoped:
        scoped.setattr(types.time, "time", lambda: deadline + 0.5)
        assert link.context.capabilities == frozenset()

    # THE SWEEP CUTS IT: the owner's link for the pod is closed, and so is the pod's
    # side of the same connection (net_bye then close).
    retired = server_a._expire_pool_members(now=deadline + 1.0)  # noqa: SLF001
    assert retired == [pod.device_id]
    assert net_fixtures.wait_for(lambda: _inbound() is None), "the owner still routes to the pod"
    assert net_fixtures.wait_for(lambda: not dialled.alive), "the pod's link stayed open"
    assert len(_audit_rows(server_a, "pool_member_expired")) == 1


def test_the_cut_touches_only_that_members_link_in_that_network(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """The cut is SCOPED: only the expired member's link in the same network closes.

    A shape double for the server (no sockets, no threads): the sweep runs against
    the real admitted record on disk, with three recording links. Another device's
    link in this network and the same device's link in another network must be
    untouched.
    """
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None

    pod_link = _RecordingLink("l_pod", record.network_id, pod.device_id)
    other_link = _RecordingLink("l_other", record.network_id, "d_" + "9" * 32)
    elsewhere = _RecordingLink("l_elsewhere", "n_" + "f" * 22, pod.device_id)
    sweeper: Any = SimpleNamespace(
        root=server_a.root,
        links={link.link_id: link for link in (pod_link, other_link, elsewhere)},
        audit=server_a.audit,
    )

    retired = relay.RelayServer._expire_pool_members(  # noqa: SLF001 — the sweep itself
        sweeper, now=deadline + 1.0
    )

    assert retired == [pod.device_id]
    assert pod_link.sent == [{"op": "net_bye", "reason": "member_expired"}]
    assert pod_link.closed == ["member_expired"]
    assert other_link.sent == [] and other_link.closed == []
    assert elsewhere.sent == [] and elsewhere.closed == []


# ---------------------------------------------------------------------------
# A device member is unchanged
# ---------------------------------------------------------------------------


def test_a_device_member_has_no_expiry_and_is_never_swept(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
) -> None:
    """A device is admitted by a person comparing a code; its row carries no stop."""
    server_a, _server_b, _host, _port = pool_devices
    record = _init_pool_network(server_a)
    guest_id = "d_" + "e" * 32
    guest_key = "k_" + "e" * 40
    relay.admit(
        record,
        device_id=guest_id,
        public_key=guest_key,
        name="laptop",
        role="drive",
        kind="device",
        added_by=record.self_device_id,
        root=server_a.root,
    )
    row = store.load(_NETWORK_ID, server_a.root).member(guest_id)
    assert row is not None and row.kind == "device"
    assert row.expires_at is None
    assert row.is_expired(now=time.time() + 10**9) is False

    # Even a sweep far past any imaginable stop leaves it active and records nothing.
    assert server_a._expire_pool_members(now=time.time() + 10**9) == []  # noqa: SLF001
    after = store.load(_NETWORK_ID, server_a.root).member(guest_id)
    assert after is not None and after.active and after.lifecycle == "active"
    assert _audit_rows(server_a, "pool_member_expired") == []


# ---------------------------------------------------------------------------
# Display: the invite receipt, the relay's detail, and the CLI table
# ---------------------------------------------------------------------------


def test_the_invite_receipt_and_network_detail_show_the_grant_expiry(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Criterion 3, relay side: the mint reply names the grant expiry explicitly, the
    member table row carries it, and a device invite's answer says ``None``."""
    server_a, server_b, host, port = pool_devices
    _init_pool_network(server_a)

    pool_reply = server_a._ctl_invite(  # noqa: SLF001 — the control op itself
        {"network": _NETWORK_ID, "role": "drive", "ttl_s": 600.0}, member_kind="pool"
    )
    assert pool_reply["member_kind"] == "pool"
    assert pool_reply["member_expires_at"] == pool_reply["expires_at"]
    assert pool_reply["member_expires_at"] > time.time()

    device_reply = server_a._ctl_invite(  # noqa: SLF001
        {"network": _NETWORK_ID, "role": "drive", "ttl_s": 600.0}
    )
    assert device_reply["member_kind"] == "device"
    assert device_reply["member_expires_at"] is None

    # The member table carries the stop once a pool member is admitted, beside the
    # invite row that already carried its own expiry.
    _, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    detail = server_a.network_detail(_NETWORK_ID)
    rows = {row["device_id"]: row for row in detail["members_detail"]}
    assert rows[pod.device_id]["expires_at"] == invite.expires_at
    assert rows[server_a.identity.device_id]["expires_at"] is None
    invites = {row["invite_id"]: row for row in detail["invites"]}
    assert invites[invite.invite_id]["expires_at"] == invite.expires_at


def test_the_cli_table_shows_the_expiry_on_member_and_invite_rows() -> None:
    """Criterion 3, CLI side: the table appends ``expires=<UTC ISO-8601>`` in its
    existing label style, only when the value is present, and an expired pool member
    reads ``EXPIRED`` rather than ``REMOVED``."""
    deadline = 1_800_000_000.0
    shown = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(deadline))
    payload = {
        "name": "devmesh",
        "network_id": "n_" + "a" * 22,
        "epoch": 3,
        "trust": "active",
        "members": 2,
        "membership": {"table": {}},
        "members_detail": [
            {
                "device_id": "d_" + "1" * 32,
                "name": "laptop",
                "role": "drive",
                "capabilities": ["list"],
                "active": True,
                "lifecycle": "active",
                "expires_at": None,
                "removed_at": None,
                "endpoints": [],
                "suspect": False,
            },
            {
                "device_id": "d_" + "2" * 32,
                "name": "pod",
                "role": "drive",
                "capabilities": ["list"],
                "active": True,
                "lifecycle": "active",
                "expires_at": deadline,
                "removed_at": None,
                "endpoints": [],
                "suspect": False,
            },
            {
                "device_id": "d_" + "3" * 32,
                "name": "pod-old",
                "role": "drive",
                "capabilities": ["list"],
                "active": False,
                "lifecycle": "expired",
                "expires_at": deadline,
                "removed_at": None,
                "endpoints": [],
                "suspect": False,
            },
        ],
        "invites": [
            {
                "invite_id": "inv_1",
                "state": "minted",
                "listed_state": "minted",
                "role": "drive",
                "expires_at": deadline,
            }
        ],
    }
    # A pool member a PERSON removed carries the same ``expired`` lifecycle — the
    # label must not call that an expiry.
    revoked = dict(payload["members_detail"][2])
    revoked["device_id"] = "d_" + "4" * 32
    revoked["name"] = "pod-revoked"
    revoked["removed_at"] = deadline - 10.0
    payload["members_detail"].append(revoked)
    lines = net_cli._show_lines(payload)  # noqa: SLF001
    joined = "\n".join(lines)
    laptop = next(line for line in lines if "d_" + "1" * 32 in line)
    pod = next(line for line in lines if "d_" + "2" * 32 in line)
    assert "expires=" not in laptop, laptop
    assert f"expires={shown}" in pod, pod
    assert "invite inv_1  drive  minted" in joined
    assert f"invite inv_1  drive  minted  expires={shown}" in joined
    # An expired pool member is retired, not hidden as "removed" by default and
    # labelled EXPIRED when --all lists it.
    assert "pod-old" not in joined and "pod-revoked" not in joined
    assert "2 removed device(s) not shown" in joined
    with_all = "\n".join(net_cli._show_lines(payload, show_removed=True))  # noqa: SLF001
    assert "EXPIRED" in with_all and "pod-old" in with_all
    revoked_line = next(line for line in with_all.splitlines() if "pod-revoked" in line)
    assert "EXPIRED" not in revoked_line and "  REMOVED " in revoked_line, revoked_line


def test_the_cli_local_show_payload_carries_the_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The offline fallback (no relay answering) carries the same fields the relay's
    ``net_show`` does, so ``--json`` shows the stop either way."""
    import json

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    record = types.NetworkRecord(
        network_id="n_" + "b" * 22,
        name="home",
        created_by="d_" + "1" * 32,
        self_device_id="d_" + "1" * 32,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
    )
    expires_at = time.time() + 3600.0
    record.members.append(
        types.MemberRecord(
            device_id="d_" + "2" * 32, name="pod", kind="pool", expires_at=expires_at
        )
    )
    record.invites.append(types.InviteRecord(invite_id="inv_1", ttl_s=600.0, member_kind="pool"))
    store.save(record, tmp_path)
    monkeypatch.setattr(net_cli, "_relay_call", lambda *a, **k: None)
    assert net_cli._cmd_show(Namespace(network=record.network_id, json=True)) == 0  # noqa: SLF001
    payload = json.loads(capsys.readouterr().out)
    members = {row["device_id"]: row for row in payload["members_detail"]}
    pod = members["d_" + "2" * 32]
    assert pod["expires_at"] == expires_at
    assert pod["lifecycle"] == "active"
    assert payload["invites"][0]["expires_at"] == record.invites[0].expires_at
