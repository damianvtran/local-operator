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

import json
import logging
import threading
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network import cli as net_cli
from local_operator.network import identity, relay, store, types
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
    # THE CUT RUNS OFF THE HEARTBEAT (a daemon thread per retired device), so the
    # sweep returns before the link is touched: wait on the effect, not the clock.
    assert net_fixtures.wait_for(lambda: pod_link.closed == ["member_expired"])
    assert pod_link.sent == [{"op": "net_bye", "reason": "member_expired"}]
    assert pod_link.closed == ["member_expired"]
    assert other_link.sent == [] and other_link.closed == []
    assert elsewhere.sent == [] and elsewhere.closed == []


def test_the_cut_covers_a_link_authenticated_under_a_rotated_away_alias(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Review round 6: ``_cut_expired_member_links`` matched ``link.device_id``
    exactly, so a link authenticated under an id the row rotated away from
    (``previous_ids``) lived on after the stop. The sweep now cuts the row's own id AND
    its aliases; another device's link here is still untouched."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    alias = "d_" + "7" * 32
    with store.mutate(_NETWORK_ID, server_a.root) as fresh:
        row = fresh.member(pod.device_id)
        assert row is not None
        row.previous_ids = [alias]
        store.save(fresh, server_a.root)
    alias_link = _RecordingLink("l_alias", record.network_id, alias)
    other_link = _RecordingLink("l_other", record.network_id, "d_" + "9" * 32)
    sweeper: Any = SimpleNamespace(
        root=server_a.root,
        links={link.link_id: link for link in (alias_link, other_link)},
        audit=server_a.audit,
    )
    assert relay.RelayServer._expire_pool_members(sweeper, now=deadline + 1.0) == [  # noqa: SLF001
        pod.device_id
    ]
    assert net_fixtures.wait_for(lambda: alias_link.closed == ["member_expired"])
    assert alias_link.sent == [{"op": "net_bye", "reason": "member_expired"}]
    assert other_link.sent == [] and other_link.closed == []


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


# ---------------------------------------------------------------------------
# Round-4 independent review: rotations, malformed rows, drain, refusal, cut
# ---------------------------------------------------------------------------


def _rewrite_pod_row(rows: list[dict[str, Any]], pod_id: str, **changes: Any) -> None:
    """Edit the ROTATOR'S copy of one member row (the frame's table), not the store."""
    row = next(item for item in rows if item.get("device_id") == pod_id)
    row.update(changes)


def _rotate_owner_record(server: relay.RelayServer, *, epoch: int, mutate_rows: Any) -> None:
    """Apply a real epoch rotation frame over the owner's saved record.

    The frame is built from a copy of the owner's own table with ``mutate_rows``
    applied — the rotator's copy — and reaches the product through the real
    ``apply_epoch``, which persists both the record and the rotated secret.
    """
    record = store.load(_NETWORK_ID, server.root)
    state = store.load_secrets(_NETWORK_ID, server.root)
    rows = [row.to_json() for row in record.members]
    mutate_rows(rows)
    frame = {
        "epoch": epoch,
        "rotation_id": server.identity.device_id,
        "members": rows,
        "secret": f"rotated-secret-{epoch}",
    }
    outcome = relay.apply_epoch(
        record, state, frame, sender_device_id=server.identity.device_id, root=server.root
    )
    assert outcome.applied, outcome


def test_a_rotation_cannot_clear_extend_or_flip_a_pool_members_hard_stop(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Security round 4 S1: an epoch rotation carries the ROTATOR's copy of the
    member table, and its row for a pool member can lack the field (an older build,
    a device that never learned it), name a later stop, or declare ``kind: device``.
    The stop and the kind are admission-fixed on this device, so none of them moves —
    and the sweep still retires the member at the ORIGINAL stop."""
    server_a, server_b, host, port = pool_devices
    _record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None

    def cleared(rows: list[dict[str, Any]]) -> None:
        _rewrite_pod_row(rows, pod.device_id, expires_at=None, kind="device")

    _rotate_owner_record(server_a, epoch=2, mutate_rows=cleared)
    row = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    assert row is not None
    assert row.expires_at == deadline, "a rotation with no stop wiped the hard stop"
    assert row.kind == "pool", "a rotation flipped a pool row to device"

    def later(rows: list[dict[str, Any]]) -> None:
        _rewrite_pod_row(rows, pod.device_id, expires_at=deadline + 10_000.0, kind="device")

    _rotate_owner_record(server_a, epoch=3, mutate_rows=later)
    row = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    assert row is not None
    assert row.expires_at == deadline, "a rotation with a later stop extended the hard stop"
    assert row.kind == "pool"

    assert server_a._expire_pool_members(now=deadline + 1.0) == [pod.device_id]  # noqa: SLF001
    after = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    assert after is not None and after.lifecycle == "expired" and not after.active


def test_a_rotation_does_not_resurrect_an_expiry_retired_pool_member(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Security round 4 S1, second half: a row the sweep retired (``lifecycle =
    "expired"``, ``removed_at`` None) is inactive, so it took the frame's word for
    its lifecycle and a rotation's ``lifecycle: "active"`` put a finished grant back
    into service."""
    server_a, server_b, host, port = pool_devices
    _record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    assert server_a._expire_pool_members(now=deadline + 1.0) == [pod.device_id]  # noqa: SLF001
    retired = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    assert retired is not None and retired.lifecycle == "expired" and retired.removed_at is None

    def resurrect(rows: list[dict[str, Any]]) -> None:
        _rewrite_pod_row(
            rows, pod.device_id, lifecycle="active", expires_at=None, removed_at=None, kind="pool"
        )

    _rotate_owner_record(server_a, epoch=2, mutate_rows=resurrect)
    row = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    assert row is not None
    assert row.lifecycle == "expired", "a rotation frame resurrected an expired pool member"
    assert not row.active
    assert row.expires_at == deadline
    # Idempotent across the resurrection attempt: no second audit row, no second retire.
    assert server_a._expire_pool_members(now=deadline + 5.0) == []  # noqa: SLF001
    assert len(_audit_rows(server_a, "pool_member_expired")) == 1


def test_a_pool_member_cannot_clear_its_stop_with_a_rotation_claim(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Code review round 4 MAJOR 1: the adopted rotation successor inherits the
    predecessor's standing. A pool member signing a rotation to a fresh key answers
    with a row for the new id declaring ``kind: device`` and ``expires_at: null`` —
    both are admission-fixed and now cross the hop from the row this record holds."""
    server_a, _server_b, _host, _port = pool_devices
    me = "d_" + "a" * 32
    record = types.NetworkRecord(network_id="n_pool_rot", name="pool-rot", self_device_id=me)
    relay.admit(
        record,
        device_id=me,
        public_key="k" + "a" * 43,
        name="owner",
        role="admin",
        capabilities=sorted(types.capabilities_for_role("admin")),
        added_by=me,
        added_via="self",
        persist=False,
    )
    lane = tmp_path / "pool-lane"
    old = identity.mint(lane, name="pod")
    deadline = time.time() + 3600.0
    relay.admit(
        record,
        device_id=old.device_id,
        public_key=old.public_key,
        name="pod",
        role="drive",
        capabilities=sorted(types.capabilities_for_role("drive")),
        kind="pool",
        expires_at=deadline,
        added_by=me,
        added_via="invite:pool",
        persist=False,
    )
    new, _previous = identity.rotate(lane, name="pod")
    statement = identity.rotation_statement(old, new, record.network_id)
    claim = types.MemberRecord(
        device_id=new.device_id,
        public_key=new.public_key,
        name="pod",
        role="drive",
        capabilities=sorted(types.capabilities_for_role("drive")),
        kind="device",
        expires_at=None,
        previous_ids=[old.device_id],
        rotation_proof=statement,
        rotated_at=time.time(),
        added_via="invite",
    )
    changed, added = relay.adopt_members(
        record, [claim.to_json()], sender_device_id=old.device_id, supplier_verified=True
    )
    assert changed and added == [new.device_id], (changed, added)
    successor = record.member(new.device_id)
    assert successor is not None
    assert successor.kind == "pool", "the rotation claim flipped the successor to device"
    assert successor.expires_at == deadline, "the rotation claim cleared the successor's stop"
    assert successor.active
    with pytest.MonkeyPatch.context() as scoped:
        scoped.setattr(types.time, "time", lambda: deadline + 0.5)
        assert successor.active is False

    store.save(record, tmp_path)
    sweeper: Any = SimpleNamespace(root=tmp_path, links={}, audit=server_a.audit)
    retired = relay.RelayServer._expire_pool_members(sweeper, now=deadline + 1.0)  # noqa: SLF001
    assert retired == [new.device_id]
    after = store.load(record.network_id, tmp_path).member(new.device_id)
    assert after is not None and after.lifecycle == "expired" and not after.active


def test_apply_device_rotation_preserves_a_pool_members_stop_and_kind(
    tmp_path: Path,
) -> None:
    """The frame path (``net_identity_rotate`` → ``apply_device_rotation``) rewrites
    the row in place, so the admission-fixed stop and kind survive; pinned here so a
    future rewrite of that path cannot silently drop them."""
    me = "d_" + "a" * 32
    record = types.NetworkRecord(network_id="n_pool_rot", name="pool-rot", self_device_id=me)
    lane = tmp_path / "pool-lane"
    old = identity.mint(lane, name="pod")
    deadline = time.time() + 3600.0
    relay.admit(
        record,
        device_id=old.device_id,
        public_key=old.public_key,
        name="pod",
        role="drive",
        capabilities=sorted(types.capabilities_for_role("drive")),
        kind="pool",
        expires_at=deadline,
        added_by=me,
        added_via="invite:pool",
        persist=False,
    )
    new, _previous = identity.rotate(lane, name="pod")
    statement = identity.rotation_statement(old, new, record.network_id)
    outcome = relay.apply_device_rotation(record, statement, persist=False)
    assert outcome.applied
    rotated = record.member(new.device_id)
    assert rotated is not None
    assert rotated.kind == "pool"
    assert rotated.expires_at == deadline
    assert rotated.active


@pytest.mark.parametrize("raw", ["soon", ["x"], None, 0, -1, float("nan"), float("inf"), True])
def test_a_malformed_expires_at_never_raises_from_json_or_active(raw: Any) -> None:
    """Security round 4 S2: a peer row with ``"expires_at": "soon"`` made
    ``MemberRecord.active`` raise for every caller (and the sweep's scan ran outside
    its per-row guard, so one row stopped the heartbeat for every network). Parsing
    normalises an unreadable stop, and ``active`` never raises. ``None`` fails closed
    on a pool row too (review round 6): no stop is not a live grant."""
    pool = types.MemberRecord.from_json(
        {"device_id": "d_" + "1" * 32, "kind": "pool", "expires_at": raw}
    )
    assert isinstance(pool.active, bool)
    assert pool.is_expired() is True
    assert pool.active is False, f"a pool row with {raw!r} read active"
    if raw is None:
        assert pool.expires_at is None
    else:
        if raw not in (0, -1):
            # Garbage is normalised to an already-past, JSON-valid 0.0 (never NaN/-inf).
            assert pool.expires_at == 0.0
        assert json.loads(json.dumps(pool.to_json()))["expires_at"] == pool.expires_at

    # A device's expiry is meaningless: a peer's stray field must not brick the row.
    device = types.MemberRecord.from_json(
        {"device_id": "d_" + "2" * 32, "kind": "device", "expires_at": raw}
    )
    assert device.is_expired() is False
    assert device.active is True


def test_a_pool_row_with_no_stop_reads_expired() -> None:
    """Review round 6: ``is_expired`` used to fail OPEN for a ``kind="pool"`` row
    whose ``expires_at`` is ``None``, so a pool row without a stop stayed active
    forever. It fails closed now; a device row still has no expiry."""
    bare = types.MemberRecord(device_id="d_" + "1" * 32, kind="pool")
    assert bare.expires_at is None
    assert bare.is_expired() is True
    assert bare.active is False
    parsed = types.MemberRecord.from_json(
        {"device_id": "d_" + "1" * 32, "kind": "pool", "expires_at": None}
    )
    assert parsed.is_expired() is True and parsed.active is False
    device = types.MemberRecord(device_id="d_" + "2" * 32, kind="device")
    assert device.is_expired() is False and device.active is True


def test_active_fails_closed_for_a_pool_row_whose_stop_is_not_a_number() -> None:
    """A malformed value that got in by another route (not through ``from_json``)
    still never raises: a pool row fails closed, a device row is unaffected."""
    for bad in ("soon", ["x"], float("nan"), float("inf"), True):
        pool = types.MemberRecord(
            device_id="d_" + "1" * 32, kind="pool", expires_at=bad  # type: ignore[arg-type]
        )
        assert pool.is_expired() is True
        assert pool.active is False
    device = types.MemberRecord(device_id="d_" + "2" * 32, kind="device", expires_at=12345.0)
    assert device.is_expired() is False
    assert device.active is True


def test_the_sweep_survives_a_malformed_row_and_still_retires_later_rows(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Security round 4 S2: the sweep's ``due`` scan sits outside the per-row guard,
    so one row whose stop could not be read stopped the heartbeat (publish and the
    audit flush with it) for every network. Over a record holding such a row the
    sweep returns, fails the row closed and still retires the rows and links after it."""
    server_a, _server_b, _host, _port = pool_devices
    now = time.time()
    bad = types.MemberRecord(
        device_id="d_" + "9" * 32, kind="pool", expires_at="soon"  # type: ignore[arg-type]
    )
    due = types.MemberRecord(device_id="d_" + "8" * 32, kind="pool", expires_at=now - 5.0)
    record = types.NetworkRecord(
        network_id="n_sweep_bad",
        name="bad-sweep",
        self_device_id="d_" + "a" * 32,
        self_role="admin",
        self_capabilities=["admin"],
    )
    record.members.extend([bad, due])
    store.save(record, tmp_path)
    link = _RecordingLink("l_due", record.network_id, due.device_id)
    sweeper: Any = SimpleNamespace(root=tmp_path, links={link.link_id: link}, audit=server_a.audit)

    retired = relay.RelayServer._expire_pool_members(sweeper, now=now)  # noqa: SLF001
    assert set(retired) == {bad.device_id, due.device_id}
    assert net_fixtures.wait_for(lambda: link.closed == ["member_expired"])
    after = store.load(record.network_id, tmp_path)
    for device_id in (bad.device_id, due.device_id):
        row = after.member(device_id)
        assert row is not None and row.lifecycle == "expired" and not row.active


def test_the_heartbeat_loop_survives_a_non_oserror_from_publish_and_from_the_sweep() -> None:
    """The loop's guard used to catch only ``OSError``, so a ``RuntimeError``/
    ``TypeError`` ended the relay's only re-publisher and audit flusher for good."""

    class _Stop:
        def __init__(self, beats: int) -> None:
            self.beats = beats
            self.waits = 0

        def wait(self, _timeout: float) -> bool:
            self.waits += 1
            return self.waits > self.beats

    beats: list[str] = []
    state = {"beat": 0}

    class _Audit:
        def flush(self) -> None:
            beats.append("flush")

    def publish() -> None:
        state["beat"] += 1
        beats.append(f"publish{state['beat']}")
        if state["beat"] == 1:
            raise RuntimeError("a non-OSError must not kill the heartbeat")

    def sweep(now: float | None = None) -> list[str]:
        beats.append("sweep")
        if state["beat"] == 2:
            raise TypeError("one bad row must not kill the heartbeat")
        return []

    fake: Any = SimpleNamespace(
        _stop=_Stop(3), publish=publish, _expire_pool_members=sweep, audit=_Audit()
    )
    relay.RelayServer._heartbeat_loop(fake)  # noqa: SLF001
    # Beat 1: publish raised → sweep/flush skipped, the loop lived. Beat 2: the sweep
    # raised → no flush. Beat 3: a full beat reached the flush.
    assert beats == ["publish1", "publish2", "sweep", "publish3", "sweep", "flush"]


def test_the_sweep_skips_a_row_a_drain_is_holding(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Code review round 4 MINOR 2: the drain coordinator owns a ``draining`` row's
    ending and its own ``pool_member_expired``. The sweep skips it in both the scan
    and the re-check; once the row is released to ``active`` the sweep retires it."""
    server_a, server_b, host, port = pool_devices
    _record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    with store.mutate(_NETWORK_ID, server_a.root) as record:
        row = record.member(pod.device_id)
        assert row is not None
        row.lifecycle = "draining"
        store.save(record, server_a.root)

    assert server_a._expire_pool_members(now=deadline + 1.0) == []  # noqa: SLF001
    held = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    assert held is not None and held.lifecycle == "draining"
    assert _audit_rows(server_a, "pool_member_expired") == []

    with store.mutate(_NETWORK_ID, server_a.root) as record:
        row = record.member(pod.device_id)
        assert row is not None
        row.lifecycle = "active"
        store.save(record, server_a.root)
    assert server_a._expire_pool_members(now=deadline + 2.0) == [pod.device_id]  # noqa: SLF001


def test_a_pool_admission_refuses_an_invite_row_whose_stop_cannot_be_read() -> None:
    """Code review round 4 NIT 1: ``None`` on a ``kind="pool"`` admission would mean
    "never expires". An unreadable invite row's expiry now refuses with the existing
    ``invite_invalid`` code rather than admitting an unbounded pool member."""
    record = types.NetworkRecord(
        network_id="n_nostop", name="nostop", self_device_id="d_" + "1" * 32
    )
    with pytest.raises(types.PairingRefusal) as missing:
        relay._invite_expires_at(record, "inv_missing")  # noqa: SLF001
    assert missing.value.code == "invite_invalid"
    assert missing.value.code not in relay._RETRYABLE_PAIRING_REASONS  # noqa: SLF001

    record.invites.append(
        types.InviteRecord(
            invite_id="inv_bad", ttl_s=float("nan"), minted_at=1.0, member_kind="pool"
        )
    )
    with pytest.raises(types.PairingRefusal) as bad:
        relay._invite_expires_at(record, "inv_bad")  # noqa: SLF001
    assert bad.value.code == "invite_invalid"

    live = types.InviteRecord(invite_id="inv_ok", ttl_s=600.0, minted_at=100.0, member_kind="pool")
    record.invites.append(live)
    assert relay._invite_expires_at(record, "inv_ok") == 700.0  # noqa: SLF001


def test_the_cli_expiry_suffix_refuses_unprintable_and_non_finite_values() -> None:
    """Security round 4 MINOR 3: the type guard did not stop ``inf``/``NaN``/``1e30``,
    which raise out of ``time.gmtime``. And the shape ``_age_words`` fixed."""
    for bad in (float("inf"), float("-inf"), float("nan"), 1e30, 10**400, True, "soon", None):
        assert net_cli._expires_suffix(bad) == "", bad  # noqa: SLF001
    deadline = 1_800_000_000.0
    shown = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(deadline))
    assert net_cli._expires_suffix(deadline) == f"  expires={shown}"  # noqa: SLF001


def test_the_sweep_does_not_block_the_heartbeat_on_a_wedged_links_send(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Security round 4 NIT 5: ``link.send``/``link.close`` inline in the heartbeat
    blocked ``publish``/``audit.flush`` for ~11 s per wedged peer. The cut now runs on
    a daemon thread; the sweep returns while the peer is still wedged and the cut
    completes once the socket unblocks."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    release = threading.Event()

    class _WedgedLink(_RecordingLink):
        def send(self, frame: dict[str, Any]) -> bool:
            release.wait(5.0)
            return super().send(frame)

    link = _WedgedLink("l_pod", record.network_id, pod.device_id)
    sweeper: Any = SimpleNamespace(
        root=server_a.root, links={link.link_id: link}, audit=server_a.audit
    )
    started = time.monotonic()
    retired = relay.RelayServer._expire_pool_members(sweeper, now=deadline + 1.0)  # noqa: SLF001
    elapsed = time.monotonic() - started
    try:
        assert retired == [pod.device_id]
        assert elapsed < 1.0, f"the sweep waited {elapsed:.2f}s on a wedged link's send"
        assert link.closed == [], "the cut was inline on the heartbeat"
    finally:
        release.set()
    assert net_fixtures.wait_for(lambda: link.closed == ["member_expired"])
    assert link.sent == [{"op": "net_bye", "reason": "member_expired"}]


# ---------------------------------------------------------------------------
# Round-5 independent review: a rotation successor inherits the held grant
# ---------------------------------------------------------------------------


def _successor_claim(pod: types.MemberRecord, new_id: str, **changes: Any) -> dict[str, Any]:
    """The rotator's copy of a held row renamed to a successor id.

    The defaults ARE the escape the round-5 reviews described: a rotation successor
    claiming the held row as its predecessor, declaring ``kind: device`` and no stop.
    """
    row = pod.to_json()
    row.update(
        device_id=new_id,
        public_key="k" + "5" * 43,
        previous_ids=[pod.device_id],
        kind="device",
        expires_at=None,
        lifecycle="active",
        removed_at=None,
        rotation_proof={},
        rotated_at=None,
    )
    row.update(changes)
    return row


def _rotation_frame(*, epoch: int, rotation_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "rotation_id": rotation_id,
        "members": rows,
        "secret": f"rotated-secret-{epoch}",
    }


def _record_view(record: types.NetworkRecord, state: types.SecretState) -> dict[str, Any]:
    """The fields a refused epoch frame must leave exactly as they were."""
    return {
        "epoch": record.epoch,
        "sequence": record.sequence,
        "rotations": dict(record.rotations),
        "members": [row.to_json() for row in record.members],
        "removed_ids": list(record.removed_ids),
        "stale": record.stale,
        "trust": record.trust,
        "secret": state.secret,
    }


def _pool_sender_is_refused_before_any_work(
    server: relay.RelayServer, frame: dict[str, Any], *, sender_device_id: str
) -> None:
    """Drive ``frame`` as a pool member: the admin gate answers and nothing moves.

    ``apply_epoch`` checks ``_may_rotate_epoch`` before the member rows, the epoch or
    the secret are touched, so a pool member's epoch frame is refused
    ``sender_not_admin`` with the record and secret exactly as they were. The record
    object the call is handed is the witness (the relays' heartbeat writes the stored
    copy concurrently), and the durable epoch, removed ids and secret are read back
    from the store as well.
    """
    record = store.load(_NETWORK_ID, server.root)
    state = store.load_secrets(_NETWORK_ID, server.root)
    before = _record_view(record, state)
    outcome = relay.apply_epoch(
        record, state, frame, sender_device_id=sender_device_id, root=server.root
    )
    assert outcome.applied is False and outcome.detail == "sender_not_admin", outcome
    assert _record_view(record, state) == before, "a refused epoch frame changed the record"
    persisted = store.load(_NETWORK_ID, server.root)
    assert persisted.epoch == before["epoch"], "a refused epoch frame wrote the epoch"
    assert list(persisted.removed_ids) == before["removed_ids"]
    assert store.load_secrets(_NETWORK_ID, server.root).secret == before["secret"]


def test_a_pool_members_own_epoch_frame_cannot_move_its_grant_to_a_successor_row(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Review round 6 (reworking round 5 M1 = N1): a frame row claiming a held row
    through ``previous_ids`` with NO verified rotation statement is not that device.

    (a) Sent as the pool member's own epoch frame, main's admin gate refuses it first
    (``sender_not_admin``) and the record is untouched: no successor row, the held
    pool row still at its id with its kind and stop, epoch, ids and secret as they
    were. (b) The same frame driven by the owner's admin: the row guard is what refuses
    the unproven claim — a never-held row is an introduction only an active admin may
    make — so again no successor row appears and the held row keeps kind and stop."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    successor_id = "d_" + "c" * 32
    rows = [member.to_json() for member in record.members]
    rows.append(_successor_claim(pod, successor_id))  # rotation_proof={} — unproven
    _pool_sender_is_refused_before_any_work(
        server_a,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows),
        sender_device_id=pod.device_id,
    )
    assert store.load(_NETWORK_ID, server_a.root).member(successor_id) is None

    # The guard on its own merit: an admin's frame carries the same unproven claim.
    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    after = store.load(_NETWORK_ID, server_a.root)
    assert after.member(successor_id) is None, "an unproven predecessor claim installed a row"
    held = after.member(pod.device_id)
    assert held is not None
    assert held.kind == "pool" and held.expires_at == deadline
    assert held.active


def test_a_pool_members_verified_rotation_keeps_kind_and_stop_at_its_successor(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """The verified half of round 6: a real signed statement from the pool member's
    own key makes the successor row ITS successor (``_rotation_retirements``), and it
    inherits the admission-fixed kind and stop — rotating cannot shed a pool grant,
    and the sweep retires it at the new id.

    (a) As the pool member's own epoch frame the rotation is refused outright
    (``sender_not_admin``): the grant stays at the old id and nothing it sent landed.
    (b) Driven by the owner's admin frame the proven successor is admitted, and the
    inheritance is what keeps the kind and stop across the hop."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    new, old = identity.rotate(server_b.root, name="pod")
    assert old.device_id == pod.device_id
    statement = identity.rotation_statement(old, new, _NETWORK_ID)
    successor_id = new.device_id
    rows = [
        (
            _successor_claim(
                pod,
                successor_id,
                public_key=new.public_key,
                rotation_proof=statement,
                name="frame-name",
                role="admin",
                capabilities=sorted(types.capabilities_for_role("admin")),
            )
            if row.device_id == pod.device_id
            else row.to_json()
        )
        for row in record.members
    ]
    _pool_sender_is_refused_before_any_work(
        server_a,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows),
        sender_device_id=pod.device_id,
    )
    untouched = store.load(_NETWORK_ID, server_a.root)
    assert untouched.member(successor_id) is None
    assert untouched.member(pod.device_id) is not None

    # The proven rotation driven by the admin: the successor row is admitted and the
    # held row's admission-fixed kind and stop cross the hop.
    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    moved = store.load(_NETWORK_ID, server_a.root).member(successor_id)
    assert moved is not None
    assert moved.kind == "pool", "an epoch frame flipped the rotated grant to a device row"
    assert moved.expires_at == deadline, "an epoch frame cleared the stop on its way to a new id"
    assert moved.role == pod.role, "the successor took the frame's role over the held row's"
    assert sorted(moved.capabilities) == sorted(pod.capabilities)
    assert moved.name == pod.name
    assert moved.active
    with pytest.MonkeyPatch.context() as scoped:
        scoped.setattr(types.time, "time", lambda: deadline + 0.5)
        assert moved.active is False, "the successor is still active past the held stop"
    assert server_a._expire_pool_members(now=deadline + 1.0) == [successor_id]  # noqa: SLF001
    retired = store.load(_NETWORK_ID, server_a.root).member(successor_id)
    assert retired is not None and retired.lifecycle == "expired" and not retired.active


def test_a_claimless_fresh_row_in_a_pool_members_epoch_frame_is_refused(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Review round 6 BLOCKER (a): a pool member's own epoch frame dropped its pool
    row and carried a fresh device id with ``previous_ids: []``, ``kind: device`` and
    ``expires_at: null``; nothing matched it, so it landed as an active row that never
    expires.

    (a) From the pool member's own epoch frame main's admin gate refuses it first
    (``sender_not_admin``) and nothing of it lands. (b) The guard on its own merit,
    driven by the owner's admin: a claimless row claims nothing this record knows, so
    ``_rotation_retirements`` reports it an ordinary introduction an active admin may
    carry — the row lands as the frame has it, which is the one route a never-held
    row may arrive by."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    fresh_id = "d_" + "c" * 32
    fresh = _successor_claim(pod, fresh_id, previous_ids=[], rotation_proof={})
    assert fresh["kind"] == "device" and fresh["expires_at"] is None
    rows = [fresh if row.device_id == pod.device_id else row.to_json() for row in record.members]
    _pool_sender_is_refused_before_any_work(
        server_a,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows),
        sender_device_id=pod.device_id,
    )
    after = store.load(_NETWORK_ID, server_a.root)
    assert after.member(fresh_id) is None, "a pool member's frame installed a fresh device row"
    assert {row.device_id for row in after.members} == {
        server_a.identity.device_id,
        pod.device_id,
    }
    held = after.member(pod.device_id)
    assert held is not None and held.kind == "pool" and held.expires_at == deadline

    # The admin's copy of the same frame: the guard keeps the claimless introduction.
    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    landed = store.load(_NETWORK_ID, server_a.root).member(fresh_id)
    assert landed is not None, "an admin frame could not introduce a claimless row"
    assert landed.kind == "device" and landed.expires_at is None
    assert landed.role == pod.role
    assert sorted(landed.capabilities) == sorted(pod.capabilities)


def test_a_frame_row_claiming_a_held_device_row_copies_nothing(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Review round 6 BLOCKER (b): a fresh id with ``previous_ids: [<owner id>]``
    matched the owner's held row (unproven) and copied its admin role, capabilities
    and name.

    (a) The pool member's own epoch frame is refused at the admin gate
    (``sender_not_admin``) with the record untouched. (b) Driven by the owner's admin
    the unproven claim matches no held row and the guard drops it: it copies
    nothing."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    owner = record.member(server_a.identity.device_id)
    assert owner is not None and owner.role == "admin"
    stranger_id = "d_" + "b" * 32
    rows = [member.to_json() for member in record.members]
    rows.append(_successor_claim(pod, stranger_id, previous_ids=[owner.device_id]))
    _pool_sender_is_refused_before_any_work(
        server_a,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows),
        sender_device_id=pod.device_id,
    )
    assert store.load(_NETWORK_ID, server_a.root).member(stranger_id) is None

    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    after = store.load(_NETWORK_ID, server_a.root)
    assert after.member(stranger_id) is None, "an unproven claim copied a held row's standing"
    kept = after.member(owner.device_id)
    assert kept is not None and kept.role == "admin" and kept.active
    held = after.member(pod.device_id)
    assert held is not None and held.kind == "pool" and held.expires_at == deadline


def test_a_pool_members_frame_row_claiming_its_own_id_is_refused(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """A never-held row that lists its OWN device id in ``previous_ids`` proves nothing
    either.

    (a) From the pool member's own frame main's admin gate refuses the frame outright
    (``sender_not_admin``) with nothing changed. (b) Driven by the owner's admin the
    guard is exercised on its own merit: an id this record never knew is no claim on
    anything held here (``_rotation_retirements`` reports it an ordinary newcomer), so
    the row lands as an introduction that copies no held row's standing."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    self_claim_id = "d_" + "d" * 32
    rows = [member.to_json() for member in record.members]
    rows.append(_successor_claim(pod, self_claim_id, previous_ids=[self_claim_id]))
    _pool_sender_is_refused_before_any_work(
        server_a,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows),
        sender_device_id=pod.device_id,
    )
    assert store.load(_NETWORK_ID, server_a.root).member(self_claim_id) is None

    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    after = store.load(_NETWORK_ID, server_a.root)
    landed = after.member(self_claim_id)
    assert landed is not None, "an admin frame could not introduce a claimless id"
    assert landed.role == pod.role and sorted(landed.capabilities) == sorted(pod.capabilities)
    held = after.member(pod.device_id)
    assert held is not None and held.kind == "pool" and held.expires_at == deadline


def test_a_removal_frame_drops_an_unproven_claim_and_admits_a_claimless_row(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """The ``removing_us`` branch installs the frame's table WITHOUT
    ``_keep_local_authority``, so the refusal runs there too: a frame that removes this
    device cannot plant a row claiming a held id with no proof.

    (a) As the pool member's frame the admin gate refuses it before the branch is
    reached (``sender_not_admin``): this device is not removed, not burned and not
    marked stale. (b) Driven by the owner's admin the branch runs and the guard
    distinguishes: the unproven claim on the held pool id is dropped, and the claimless
    row — an introduction an active admin may carry — is kept."""
    server_a, server_b, host, port = pool_devices
    record, pod, _invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    fresh_id = "d_" + "c" * 32
    claim_id = "d_" + "b" * 32
    rows = [row.to_json() for row in record.members]
    rows.append(_successor_claim(pod, fresh_id, previous_ids=[], rotation_proof={}))
    rows.append(_successor_claim(pod, claim_id, previous_ids=[pod.device_id]))
    frame = _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows)
    frame["removed"] = [server_a.identity.device_id]
    _pool_sender_is_refused_before_any_work(server_a, frame, sender_device_id=pod.device_id)
    untouched = store.load(_NETWORK_ID, server_a.root)
    assert untouched.member(fresh_id) is None and untouched.member(claim_id) is None
    assert server_a.identity.device_id not in untouched.removed_ids
    own = untouched.member(server_a.identity.device_id)
    assert own is not None and own.active

    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    admin_frame = _rotation_frame(
        epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows
    )
    admin_frame["removed"] = [server_a.identity.device_id]
    outcome = relay.apply_epoch(
        record,
        state,
        admin_frame,
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.detail == "removed_by_this_rotation", outcome
    after = store.load(_NETWORK_ID, server_a.root)
    assert after.member(claim_id) is None, "the removal branch installed an unproven claim"
    assert after.member(fresh_id) is not None, "the removal branch refused an introduction"


def test_an_expiry_retired_grant_stays_expired_at_a_successor_row(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """The other half of M1, reworked to a VERIFIED rotation statement (round 6): a
    successor row claiming a grant the sweep has already retired (``lifecycle =
    "expired"``, ``removed_at`` None) must not come back at a fresh id."""
    server_a, server_b, host, port = pool_devices
    _record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    assert server_a._expire_pool_members(now=deadline + 1.0) == [pod.device_id]  # noqa: SLF001
    record = store.load(_NETWORK_ID, server_a.root)
    retired_pod = record.member(pod.device_id)
    assert retired_pod is not None and retired_pod.lifecycle == "expired"

    new, old = identity.rotate(server_b.root, name="pod")
    assert old.device_id == pod.device_id
    statement = identity.rotation_statement(old, new, _NETWORK_ID)
    successor_id = new.device_id
    rows = [
        (
            _successor_claim(
                retired_pod, successor_id, public_key=new.public_key, rotation_proof=statement
            )
            if row["device_id"] == pod.device_id
            else row
        )
        for row in (member.to_json() for member in record.members)
    ]
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    # The owner (an admin) sends it: the retired row itself is no longer a live sender.
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    moved = store.load(_NETWORK_ID, server_a.root).member(successor_id)
    assert moved is not None
    assert moved.lifecycle == "expired", "a rotation frame resurrected an expired grant at a new id"
    assert moved.kind == "pool" and moved.expires_at == deadline
    assert not moved.active
    # Idempotent across the resurrection attempt: no second retire, no second row.
    assert server_a._expire_pool_members(now=deadline + 5.0) == []  # noqa: SLF001
    assert len(_audit_rows(server_a, "pool_member_expired")) == 1


def test_a_device_rotation_successor_row_keeps_its_own_kind_and_standing(tmp_path: Path) -> None:
    """The other direction of M1's fix, reworked to a VERIFIED statement (round 6): a
    DEVICE row rotated to a successor id by an epoch frame keeps the no-stop device
    shape and the standing this record already held for it — a proven predecessor
    must not invent a stop or widen it."""
    me = "d_" + "a" * 32
    record = types.NetworkRecord(
        network_id="n_rot_succ", name="rot-succ", self_device_id=me, epoch=1
    )
    relay.admit(
        record,
        device_id=me,
        public_key="k" + "a" * 43,
        name="owner",
        role="admin",
        capabilities=sorted(types.capabilities_for_role("admin")),
        added_by=me,
        added_via="self",
        persist=False,
    )
    lane = tmp_path / "laptop-lane"
    old = identity.mint(lane, name="laptop")
    relay.admit(
        record,
        device_id=old.device_id,
        public_key=old.public_key,
        name="laptop",
        role="drive",
        capabilities=sorted(types.capabilities_for_role("drive")),
        added_by=me,
        added_via="invite",
        persist=False,
    )
    held = record.member(old.device_id)
    assert held is not None
    new, _previous = identity.rotate(lane, name="laptop")
    statement = identity.rotation_statement(old, new, record.network_id)
    rows = [row.to_json() for row in record.members if row.device_id != old.device_id]
    rows.append(
        _successor_claim(
            held,
            new.device_id,
            public_key=new.public_key,
            rotation_proof=statement,
            name="frame-name",
            role="admin",
            capabilities=sorted(types.capabilities_for_role("admin")),
        )
    )
    state = types.SecretState(network_id=record.network_id, epoch=1, secret="old-secret")
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=2, rotation_id=me, rows=rows),
        sender_device_id=me,
        persist=False,
    )
    assert outcome.applied, outcome
    moved = record.member(new.device_id)
    assert moved is not None
    assert moved.kind == "device" and moved.expires_at is None
    assert moved.role == "drive" and sorted(moved.capabilities) == sorted(held.capabilities)
    assert moved.name == held.name
    assert moved.active


def test_a_rotation_frame_does_not_lift_a_drain_hold(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Code review round 5 MINOR 1: ``draining`` is active, so a held row in that
    lifecycle took the active branch and kept the frame's ``lifecycle`` — whose
    ``active`` lifted the hold the drain coordinator owns."""
    server_a, server_b, host, port = pool_devices
    _record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    with store.mutate(_NETWORK_ID, server_a.root) as record:
        row = record.member(pod.device_id)
        assert row is not None
        row.lifecycle = "draining"
        store.save(record, server_a.root)

    def activate(rows: list[dict[str, Any]]) -> None:
        _rewrite_pod_row(rows, pod.device_id, lifecycle="active")

    _rotate_owner_record(server_a, epoch=2, mutate_rows=activate)
    held = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    assert held is not None and held.lifecycle == "draining"


def test_the_cut_logs_a_failing_teardown_and_still_closes_the_next_link(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Security review N2: the cut runs on a daemon thread nothing joins, so an
    exception out of ``send``/``close`` reached ``threading.excepthook`` unread and
    skipped every link after it. One failing link is logged; the next is closed."""
    server_a, server_b, host, port = pool_devices
    record, pod, _invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)

    class _BrokenLink(_RecordingLink):
        def send(self, frame: dict[str, Any]) -> bool:
            raise RuntimeError("the socket is already gone")

    broken = _BrokenLink("l_broken", record.network_id, pod.device_id)
    working = _RecordingLink("l_working", record.network_id, pod.device_id)
    with caplog.at_level(logging.DEBUG, logger=relay.logger.name):
        relay._cut_expired_member_links(  # noqa: SLF001
            [broken, working], record.network_id, pod.device_id
        )
    assert working.closed == ["member_expired"]
    assert working.sent == [{"op": "net_bye", "reason": "member_expired"}]
    assert any("pool expiry cut failed" in r.getMessage() for r in caplog.records)


def test_the_heartbeat_loop_warns_once_a_minute_while_beats_keep_failing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Code review round 5 NIT 2 = security review N3: the widened guard logged only
    at debug, so a persistent fault stopped ``publish``/``audit.flush`` without a word
    at the default level. The first failed beat warns, repeats inside the minute do
    not, one a minute later does, and a good beat clears the gate."""

    class _Stop:
        def __init__(self, beats: int) -> None:
            self.beats = beats
            self.waits = 0

        def wait(self, _timeout: float) -> bool:
            self.waits += 1
            return self.waits > self.beats

    beats: list[str] = []
    state = {"beat": 0}

    class _Audit:
        def flush(self) -> None:
            beats.append("flush")

    def publish() -> None:
        state["beat"] += 1
        beats.append(f"publish{state['beat']}")
        if state["beat"] in (1, 2, 3, 4, 6):
            raise RuntimeError("publish is broken")

    clock = iter([100.0, 110.0, 120.0, 200.0, 210.0])
    monkeypatch.setattr(relay, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    fake: Any = SimpleNamespace(
        _stop=_Stop(6),
        publish=publish,
        _expire_pool_members=lambda now=None: [],
        audit=_Audit(),
    )
    with caplog.at_level(logging.WARNING, logger=relay.logger.name):
        relay.RelayServer._heartbeat_loop(fake)  # noqa: SLF001
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 3, [r.getMessage() for r in caplog.records]
    assert beats == [
        "publish1",
        "publish2",
        "publish3",
        "publish4",
        "publish5",
        "flush",
        "publish6",
    ]


# ---------------------------------------------------------------------------
# Round-7 independent review: identity, tombstone, malformed field, removal branch
# ---------------------------------------------------------------------------


def test_a_pool_members_frame_cannot_rewrite_a_held_rows_ids_or_key(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Round 7 R1: ``_keep_local_authority`` restored role/capabilities/stop but not
    ``previous_ids``/``public_key``, so a pool member's own frame wrote another held
    member's id into its aliases — and the expiry sweep cut that member's live link.

    (a) As the pool member's own frame the admin gate refuses it first
    (``sender_not_admin``) with ids, key, epoch and secret untouched. (b) Driven by
    the owner's admin the held row's local ``previous_ids`` and ``public_key`` are
    restored, so the sweep still cuts only the pool member's link."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    owner = record.member(server_a.identity.device_id)
    assert owner is not None and owner.role == "admin"
    rows = [row.to_json() for row in record.members]
    _rewrite_pod_row(rows, pod.device_id, previous_ids=[owner.device_id], public_key="k" + "9" * 43)
    _pool_sender_is_refused_before_any_work(
        server_a,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows),
        sender_device_id=pod.device_id,
    )
    untouched = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    assert untouched is not None
    assert untouched.previous_ids == pod.previous_ids == []
    assert untouched.public_key == pod.public_key

    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    held = store.load(_NETWORK_ID, server_a.root).member(pod.device_id)
    assert held is not None
    assert held.previous_ids == pod.previous_ids == []
    assert held.public_key == pod.public_key
    pod_link = _RecordingLink("l_pod", _NETWORK_ID, pod.device_id)
    owner_link = _RecordingLink("l_owner", _NETWORK_ID, owner.device_id)
    sweeper: Any = SimpleNamespace(
        root=server_a.root,
        links={pod_link.link_id: pod_link, owner_link.link_id: owner_link},
        audit=server_a.audit,
    )
    retired = relay.RelayServer._expire_pool_members(sweeper, now=deadline + 1.0)  # noqa: SLF001
    assert retired == [pod.device_id]
    assert net_fixtures.wait_for(lambda: pod_link.closed == ["member_expired"])
    assert owner_link.closed == [] and owner_link.sent == [], "the sweep cut an innocent link"


def test_a_verified_successor_takes_only_the_proven_alias_chain(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Round 7 R1: a row matched as a VERIFIED predecessor kept the frame's whole
    ``previous_ids``, so an id the frame invented resolved ``record.member()`` to it.

    (a) As the pool member's own frame the admin gate refuses it first
    (``sender_not_admin``) with no successor row and the grant still at the old id.
    (b) Driven by the owner's admin the proven successor is admitted and takes only
    the alias chain the proof covers."""
    server_a, server_b, host, port = pool_devices
    record, pod, _invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    new, old = identity.rotate(server_b.root, name="pod")
    assert old.device_id == pod.device_id
    statement = identity.rotation_statement(old, new, _NETWORK_ID)
    extra_id = "d_" + "e" * 32
    rows = [
        (
            _successor_claim(
                pod,
                new.device_id,
                public_key=new.public_key,
                rotation_proof=statement,
                previous_ids=[pod.device_id, extra_id],
            )
            if row.device_id == pod.device_id
            else row.to_json()
        )
        for row in record.members
    ]
    _pool_sender_is_refused_before_any_work(
        server_a,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows),
        sender_device_id=pod.device_id,
    )
    untouched = store.load(_NETWORK_ID, server_a.root)
    assert untouched.member(new.device_id) is None
    still = untouched.member(pod.device_id)
    assert still is not None and still.previous_ids == []

    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    after = store.load(_NETWORK_ID, server_a.root)
    moved = after.member(new.device_id)
    assert moved is not None
    assert moved.previous_ids == [pod.device_id], "the successor carried an unproven alias"
    assert after.member(extra_id) is None


def test_a_frame_cannot_revive_a_tombstoned_held_device(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Round 7 R2: a held row with ``removed_at`` set took the else branch, so a pool
    member's frame turned the removed device back into an active admin.

    (a) As the pool member's own frame the admin gate refuses it first
    (``sender_not_admin``) and the tombstone is untouched. (b) Driven by the owner's
    admin the held row's tombstone is restored over the frame's ``active`` admin copy."""
    server_a, server_b, host, port = pool_devices
    _record, pod, _invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    gone_id = "d_" + "e" * 32
    with store.mutate(_NETWORK_ID, server_a.root) as record:
        record.members.append(
            types.MemberRecord(
                device_id=gone_id,
                public_key="k" + "7" * 43,
                name="gone",
                role="drive",
                capabilities=sorted(types.capabilities_for_role("drive")),
                added_by=server_a.identity.device_id,
                lifecycle="expired",
                removed_at=1.0,
                removed_by=server_a.identity.device_id,
            )
        )
        record.removed_ids = sorted(set(record.removed_ids) | {gone_id})
        store.save(record, server_a.root)
    record = store.load(_NETWORK_ID, server_a.root)
    rows = [row.to_json() for row in record.members]
    _rewrite_pod_row(
        rows,
        gone_id,
        lifecycle="active",
        removed_at=None,
        removed_by=None,
        role="admin",
        capabilities=sorted(types.capabilities_for_role("admin")),
    )
    _pool_sender_is_refused_before_any_work(
        server_a,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows),
        sender_device_id=pod.device_id,
    )
    untouched = store.load(_NETWORK_ID, server_a.root).member(gone_id)
    assert untouched is not None and untouched.removed_at is not None
    assert untouched.role == "drive" and "admin" not in untouched.capabilities

    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    after = store.load(_NETWORK_ID, server_a.root)
    gone = after.member(gone_id)
    assert gone is not None
    assert gone.removed_at is not None and gone.removed_by == server_a.identity.device_id
    assert gone.lifecycle == "expired" and not gone.active
    assert gone.role == "drive" and "admin" not in gone.capabilities
    assert gone_id in after.removed_ids


def test_a_previous_ids_null_row_does_not_skip_the_panic_trust_half(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Round 7 R3: a row carrying ``previous_ids: null`` raised ``TypeError`` out of
    ``_rotation_retirements``; in ``apply_panic`` that skipped ``set_trust(untrusted)``."""
    server_a, server_b, host, port = pool_devices
    record, pod, _invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    fresh_id = "d_" + "c" * 32
    rows = [row.to_json() for row in record.members]
    rows.append(_successor_claim(pod, fresh_id, previous_ids=None))
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    frame = _rotation_frame(
        epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows
    )
    outcome = relay.apply_epoch(
        record, state, frame, sender_device_id=server_a.identity.device_id, root=server_a.root
    )
    assert outcome.applied, outcome
    landed = store.load(_NETWORK_ID, server_a.root).member(fresh_id)
    assert landed is not None and landed.previous_ids == []
    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    panicked = relay.apply_panic(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert panicked.detail.startswith("untrusted:"), panicked
    assert store.load(_NETWORK_ID, server_a.root).trust == "untrusted"


def test_a_removal_frame_keeps_a_held_rows_standing_and_kind(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Round 7 R4: the ``removing_us`` branch never called ``_keep_local_authority``,
    so a verified-rotation successor row there landed with the frame's role and kind.

    (a) As the pool member's own frame the admin gate refuses it first
    (``sender_not_admin``): the successor row never appears and the held grant stays
    at its id with its kind, stop and role. (b) Driven by the owner's admin the
    removal branch runs, and the held row's kind, stop, role and capabilities win
    over the frame's."""
    server_a, server_b, host, port = pool_devices
    record, pod, invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    deadline = invite.expires_at
    assert deadline is not None
    new, old = identity.rotate(server_b.root, name="pod")
    statement = identity.rotation_statement(old, new, _NETWORK_ID)
    rows = [
        (
            _successor_claim(
                pod,
                new.device_id,
                public_key=new.public_key,
                rotation_proof=statement,
                role="admin",
                capabilities=sorted(types.capabilities_for_role("admin")),
            )
            if row.device_id == pod.device_id
            else row.to_json()
        )
        for row in record.members
    ]
    frame = _rotation_frame(epoch=record.epoch + 1, rotation_id=pod.device_id, rows=rows)
    frame["removed"] = [server_a.identity.device_id]
    _pool_sender_is_refused_before_any_work(server_a, frame, sender_device_id=pod.device_id)
    untouched = store.load(_NETWORK_ID, server_a.root)
    assert untouched.member(new.device_id) is None
    still = untouched.member(pod.device_id)
    assert still is not None and still.kind == "pool" and still.expires_at == deadline
    assert still.role == pod.role

    record = store.load(_NETWORK_ID, server_a.root)
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    admin_frame = _rotation_frame(
        epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows
    )
    admin_frame["removed"] = [server_a.identity.device_id]
    outcome = relay.apply_epoch(
        record,
        state,
        admin_frame,
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.detail == "removed_by_this_rotation", outcome
    moved = store.load(_NETWORK_ID, server_a.root).member(new.device_id)
    assert moved is not None
    assert moved.kind == "pool" and moved.expires_at == deadline
    assert moved.role == pod.role and sorted(moved.capabilities) == sorted(pod.capabilities)


def test_an_admin_frame_introduces_a_claimless_row_and_refuses_a_claim_on_a_held_id(
    pool_devices: tuple[relay.RelayServer, relay.RelayServer, str, int],
    tmp_path: Path,
) -> None:
    """Round 7: the admin-sender branch of ``_refuse_unheld_frame_rows`` is the one
    route a never-held row may land by, and an unproven claim is refused there too."""
    server_a, server_b, host, port = pool_devices
    record, pod, _invite = _admit_pool_member(server_a, server_b, host, port, tmp_path)
    owner = record.member(server_a.identity.device_id)
    assert owner is not None
    claim_id = "d_" + "b" * 32
    fresh_id = "d_" + "c" * 32
    rows = [row.to_json() for row in record.members]
    rows.append(_successor_claim(pod, claim_id, previous_ids=[owner.device_id]))
    rows.append(_successor_claim(pod, fresh_id, previous_ids=[], rotation_proof={}))
    state = store.load_secrets(_NETWORK_ID, server_a.root)
    outcome = relay.apply_epoch(
        record,
        state,
        _rotation_frame(epoch=record.epoch + 1, rotation_id=server_a.identity.device_id, rows=rows),
        sender_device_id=server_a.identity.device_id,
        root=server_a.root,
    )
    assert outcome.applied, outcome
    after = store.load(_NETWORK_ID, server_a.root)
    assert after.member(claim_id) is None, "an admin frame landed an unproven claim on a held id"
    assert after.member(fresh_id) is not None, "an admin frame could not introduce a member"
