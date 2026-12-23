"""Owner-side View admission and transport retirement, with no peer processes."""

from __future__ import annotations

import json
import socket
import threading
import time
from argparse import Namespace
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.network import audit, cli, identity, relay, store, types, wire

NET = "n_" + "1" * 32
OTHER_NET = "n_" + "2" * 32
AFFECTED = "d_" + "a" * 32
PREVIOUS = "d_" + "b" * 32
OTHER = "d_" + "c" * 32
KEYS = wire.LinkKeys(b"l" * 16, b"k" * 32, b"j" * 32, b"i" * 4, b"h" * 4)
WAIT = 3.0


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[relay.RelayServer]:
    # Exercise actual admission and control dispatch, but start no relay or link
    # threads. Individual tests drive the writer with benign records explicitly.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(relay.PeerLink, "start", lambda self: None)
    log = audit.AuditLog(tmp_path)
    owner = identity.mint(tmp_path, name="synthetic owner")
    server = relay.RelayServer(root=tmp_path, identity=owner, audit=log)
    for network, name in ((NET, "test-net"), (OTHER_NET, "other-net")):
        record = types.NetworkRecord(
            network_id=network,
            name=name,
            self_device_id=owner.device_id,
            members=[
                types.MemberRecord(device_id=owner.device_id, capabilities=["admin"]),
                types.MemberRecord(
                    device_id=AFFECTED,
                    name="affected",
                    previous_ids=[PREVIOUS],
                    capabilities=["list", "prompt", "view"],
                ),
                types.MemberRecord(device_id=OTHER, capabilities=["list", "view"]),
            ],
        )
        store.save(record, tmp_path)
    try:
        yield server
    finally:
        for link in list(server.links.values()):
            link.close(flush_s=0)
        log.close()


class _Socket:
    """Count lifecycle actions without a network, optionally holding one handoff."""

    def __init__(self, *, hold_write: bool = False) -> None:
        self.shutdowns = 0
        self.closes = 0
        self.writes: list[bytes] = []
        self.writing = threading.Event()
        self.stopping = threading.Event()
        self.release = threading.Event()
        if not hold_write:
            self.release.set()

    def sendall(self, data: bytes) -> None:
        self.writing.set()
        assert self.release.wait(WAIT)
        if self.stopping.is_set():
            raise ConnectionError("synthetic transport retired")
        self.writes.append(data)

    def shutdown(self, how: int) -> None:
        assert how == socket.SHUT_RDWR
        self.shutdowns += 1
        self.stopping.set()

    def close(self) -> None:
        self.closes += 1


def _link(
    server: relay.RelayServer,
    sock: _Socket | socket.socket,
    *,
    link_id: str = "l_synthetic",
    network: str = NET,
    device: str = AFFECTED,
) -> relay.PeerLink:
    return relay.PeerLink(
        server=server,
        sock=cast(socket.socket, sock),
        result=types.HandshakeResult(
            role="listener",
            peer_device_id=device,
            peer_instance_id="i_synthetic",
            peer_public_key="",
            network_id=network,
            epoch=1,
            phase="member",
            link_id=link_id,
            keys=KEYS,
            sas="",
            transcript_hash="",
            peer_verified=True,
        ),
        codec=wire.LinkCrypto(KEYS, role="listener"),
        settings=server.settings,
        peer_verified=True,
    )


def _revoke(
    server: relay.RelayServer, *, device: str = AFFECTED, grant: str = "view"
) -> dict[str, Any]:
    result = server.control_dispatch(
        "net_member_caps", {"req": 1, "network": NET, "device_id": device, "revoke": [grant]}
    )
    assert result["op"] == "ack", result
    return result["detail"]


def _finish_authorized_handoff(link: relay.PeerLink) -> None:
    # This handoff entered with an allowed ordinary keepalive before any change.
    link._writer = threading.current_thread()
    with pytest.raises(ConnectionError):
        link._drain()


def test_withdrawal_resets_only_the_affected_members_old_transports(
    server: relay.RelayServer,
) -> None:
    sockets = [_Socket() for _ in range(4)]
    current = _link(server, sockets[0], link_id="l_current")
    previous = _link(server, sockets[1], link_id="l_previous", device=PREVIOUS)
    other = _link(server, sockets[2], link_id="l_other", device=OTHER)
    other_net = _link(server, sockets[3], link_id="l_other_net", network=OTHER_NET)
    for link in (current, previous, other, other_net):
        assert server._admit_link(link) == ""
    affected_stream = relay._Stream("s1", "session1", current.device_id, link=current)
    other_stream = relay._Stream("s2", "session2", other.device_id, link=other)
    other_net_stream = relay._Stream("s3", "session3", other_net.device_id, link=other_net)
    server._streams.update(s1=affected_stream, s2=other_stream, s3=other_net_stream)

    assert _revoke(server, grant="prompt")["removed"] == ["prompt"]
    assert all(s.shutdowns == 0 for s in sockets)
    receipt = _revoke(server, device=PREVIOUS)
    assert receipt["device_id"] == AFFECTED
    assert receipt["removed"] == ["view"] and receipt["capabilities"] == ["list"]
    assert receipt["view_retirement_verified"] is True
    assert [s.shutdowns for s in sockets] == [1, 1, 0, 0]
    assert set(server.links) == {other.link_id, other_net.link_id}
    assert set(server._transports) == {id(other), id(other_net)}
    assert affected_stream.closed and not other_stream.closed and not other_net_stream.closed
    assert server._streams == {"s2": other_stream, "s3": other_net_stream}

    new_sock = _Socket()
    new = _link(server, new_sock, link_id="l_new")
    assert server._admit_link(new) == ""
    assert new.context.capabilities == {"list"}
    assert _revoke(server)["view_retirement_verified"] is True
    assert new.alive and new_sock.shutdowns == 0


def test_same_withdrawal_joins_across_admission_during_a_flush(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_sock = _Socket(hold_write=True)
    old = _link(server, old_sock, link_id="l_old")
    replacing = _link(server, _Socket(), link_id="l_replacing")
    fresh_sock = _Socket()
    fresh = _link(server, fresh_sock, link_id="l_fresh")
    assert server._admit_link(old, outbound=True) == ""
    assert old.send(wire.keepalive_frame(1))
    flushing = threading.Event()
    original_wait = old._flushed.wait

    def flush_wait(timeout: float | None = None) -> bool:
        flushing.set()
        return original_wait(timeout)

    def no_revoke_wait_on_own_writer(deadline: float) -> bool:
        # Invoked only from test/revoke workers below, never from the writer.
        assert threading.current_thread() is not old._writer
        with joining:
            entered.append(deadline)
            joining.notify_all()
        return original_settle_wait(deadline)

    original_settle_wait = old.wait_settled
    joining = threading.Condition()
    entered: list[float] = []
    monkeypatch.setattr(old._flushed, "wait", flush_wait)
    monkeypatch.setattr(old, "wait_settled", no_revoke_wait_on_own_writer)
    with ThreadPoolExecutor(max_workers=4) as pool:
        writer = pool.submit(_finish_authorized_handoff, old)
        try:
            assert old_sock.writing.wait(WAIT)
            replace = pool.submit(server._admit_link, replacing, outbound=True)
            assert flushing.wait(WAIT)
            first = pool.submit(_revoke, server)
            assert old_sock.stopping.wait(WAIT)
            assert server._admit_link(fresh, outbound=True) == ""
            repeat = pool.submit(_revoke, server)
            with joining:
                assert joining.wait_for(lambda: len(entered) == 2, timeout=WAIT)
            assert not first.done() and not repeat.done()
            assert fresh.context.capabilities == {"list", "prompt"}
        finally:
            old_sock.release.set()
        writer.result(WAIT)
        assert replace.result(WAIT) == ""
        assert first.result(WAIT)["removed"] == ["view"]
        repeated = repeat.result(WAIT)
        assert repeated["removed"] == [] and repeated["view_retirement_verified"] is True
    assert old_sock.shutdowns == old_sock.closes == 1
    assert not old_sock.writes and not fresh_sock.writes  # no replay
    assert not replacing.alive and fresh.alive
    assert id(old) not in server._transports


def test_receipt_stays_incomplete_for_an_unsettled_terminal_transport(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    sock = _Socket(hold_write=True)
    old = _link(server, sock, link_id="l_old")
    assert server._admit_link(old) == ""
    assert old.send(wire.keepalive_frame(1))
    monkeypatch.setattr(relay, "EGRESS_QUIESCE_S", 0.0)
    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(_finish_authorized_handoff, old)
        try:
            assert sock.writing.wait(WAIT)
            old.close("replaced", flush_s=0)
            assert old.link_id not in server.links and id(old) in server._transports
            assert _revoke(server)["view_retirement_verified"] is False
            assert _revoke(server)["view_retirement_verified"] is False
            assert sock.shutdowns == 1
        finally:
            sock.release.set()
        writer.result(WAIT)
    assert _revoke(server)["view_retirement_verified"] is True
    assert id(old) not in server._transports


def test_authorized_fifo_tail_and_terminal_lifecycle_over_socketpair(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Dial:
        eof = False

        def recv(self, timeout: float) -> dict[str, str] | None:
            if self.eof:
                return None
            self.eof = True
            return {"part": "last"}

        def close(self) -> None:
            pass

    done = threading.Event()
    record = server.audit.record

    def note(event: audit.AuditEvent) -> None:
        record(event)
        if event.event == "session_stream_closed":
            done.set()

    monkeypatch.setattr(server.audit, "record", note)
    monkeypatch.setattr(
        relay.session_dial, "dial_owner", lambda *a, **kw: (Dial(), {"part": "welcome"})
    )
    owner, peer = socket.socketpair()
    with owner, peer:
        link = _link(server, owner)
        assert server._admit_link(link) == ""
        assert server._accept_stream(link, {"session_id": "synthetic"}, "s_fifo")["opened"]
        assert done.wait(WAIT)
        frames = [
            {"op": "net_stream", "action": "push", "stream": "s_fifo", "frame": {"part": part}}
            for part in ("welcome", "last")
        ]
        frames.append(
            {"op": "net_stream", "action": "closed", "stream": "s_fifo", "reason": "owner-gone"}
        )
        assert not link.register_egress("s_fifo")  # the queued tail still owns the id
        assert link._drain()
        reader = wire.FrameReader(peer)
        codec = wire.LinkCrypto(KEYS, role="dialer")
        received = [codec.open(reader.read_record_payload(time.monotonic() + WAIT)) for _ in frames]
        assert received == frames
        assert link.register_egress("s_fifo")  # released only after the tail was written
        assert link.send(wire.keepalive_frame(2))
        assert _revoke(server)["view_retirement_verified"] is True
        assert not link._drain()
        assert server.redial.snapshot(AFFECTED)["state"] == "reconnecting"
        peer.settimeout(WAIT)
        assert peer.recv(1) == b""


@pytest.mark.parametrize(
    "overrides,member_overrides,expected",
    [
        ({}, {}, True),
        ({"network_id": OTHER_NET}, {}, False),
        ({"network_id": None}, {}, False),
        ({"epoch": True}, {}, False),
        ({"epoch": 2}, {}, False),
        ({"members": [None]}, {}, False),
        ({"removed_ids": [AFFECTED]}, {}, False),
        ({}, {"lifecycle": None}, False),
        ({}, {"removed_at": True}, False),
        ({}, {"capabilities": ["list"]}, False),
        ({}, {"capabilities": "view"}, False),
        ({}, {"previous_ids": [False]}, False),
    ],
)
def test_view_admission_requires_strict_raw_authority(
    server: relay.RelayServer,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, Any],
    member_overrides: dict[str, Any],
    expected: bool,
) -> None:
    sock = _Socket()
    link = _link(server, sock)
    raw = store.load(NET, server.root).to_json()
    raw["members"][1].update(member_overrides)
    raw.update(overrides)
    monkeypatch.setattr(server.store_view, "raw_network", lambda network: raw)
    assert server._egress_admitted(link) is expected
    assert link.alive and sock.shutdowns == 0


def test_unreadable_view_authority_does_not_reset_the_transport(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    sock = _Socket()
    link = _link(server, sock)

    def unreadable(network: str) -> None:
        raise OSError("synthetic unreadable record")

    monkeypatch.setattr(server.store_view, "raw_network", unreadable)
    assert not server._egress_admitted(link)
    assert link.alive and not sock.stopping.is_set()


def test_open_audit_precedes_publication_and_enqueue_failure_is_balanced(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Dial:
        closed = False

        def close(self) -> None:
            self.closed = True

    dial = Dial()
    link = _link(server, _Socket())
    assert server._admit_link(link) == ""
    events: list[str] = []

    def note(event: audit.AuditEvent) -> None:
        assert "s_welcome" not in server._streams
        events.append(event.event)

    monkeypatch.setattr(server.audit, "record", note)
    monkeypatch.setattr(relay.session_dial, "dial_owner", lambda *args, **kwargs: (dial, {}))
    monkeypatch.setattr(link, "send", lambda *args, **kwargs: False)
    with pytest.raises(types.MeshRefusal, match="could not be opened"):
        server._accept_stream(link, {"session_id": "synthetic"}, "s_welcome")
    assert events == ["session_stream_opened", "session_stream_closed"]
    assert dial.closed and not server._streams
    assert link.register_egress("s_welcome")


class _EndedDial:
    """An owner dial whose session ends at once: the pump goes straight to teardown."""

    eof = True

    def recv(self, timeout: float) -> None:
        return None

    def close(self) -> None:
        pass


def _pump_to_unqueued_notice(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch, link: relay.PeerLink
) -> None:
    """Open one owner stream whose terminal ``closed`` notice cannot be queued."""
    monkeypatch.setattr(
        relay.session_dial, "dial_owner", lambda *a, **kw: (_EndedDial(), {"part": "welcome"})
    )
    send = link.send

    def refuse_notice(frame: dict[str, Any], **kwargs: Any) -> bool:
        # The reliable FIFO stayed full past op_wait_s, or the link began closing.
        if frame.get("action") == "closed":
            return False
        return send(frame, **kwargs)

    monkeypatch.setattr(link, "send", refuse_notice)
    assert server._accept_stream(link, {"session_id": "synthetic"}, "s_unqueued")["opened"]
    for thread in threading.enumerate():
        if thread.name == "mesh-stream-s_unqueued":
            thread.join(WAIT)
    assert "s_unqueued" not in server._streams


def test_unqueued_terminal_notice_releases_the_stream_and_ends_a_live_transport(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    sock = _Socket()
    link = _link(server, sock)
    assert server._admit_link(link) == ""
    _pump_to_unqueued_notice(server, monkeypatch, link)
    # Without the release the id stayed reserved on a transport that kept running,
    # and the far side was never told its stream ended.
    assert "s_unqueued" not in link._egress_live
    assert not link.alive and sock.shutdowns == 1
    assert link.link_id not in server.links and id(link) not in server._transports
    assert server.redial.snapshot(AFFECTED)["state"] == "reconnecting"


def test_unqueued_terminal_notice_on_a_closing_link_keeps_its_flush(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    sock = _Socket()
    link = _link(server, sock)
    assert server._admit_link(link) == ""
    monkeypatch.setattr(relay.session_dial, "dial_owner", lambda *a, **kw: (_EndedDial(), {}))
    flushing = link._flushing
    original_send = link.send

    def close_after_welcome(frame: dict[str, Any], **kwargs: Any) -> bool:
        queued = original_send(frame, **kwargs)
        flushing.set()  # a graceful close began once the welcome was queued
        return queued

    monkeypatch.setattr(link, "send", close_after_welcome)
    assert server._accept_stream(link, {"session_id": "synthetic"}, "s_closing")["opened"]
    for thread in threading.enumerate():
        if thread.name == "mesh-stream-s_closing":
            thread.join(WAIT)
    assert "s_closing" not in link._egress_live
    # The close in progress still owns termination: no abort cut its flush short.
    assert link.alive and link.closing and sock.shutdowns == 0
    assert link.link_id in server.links


def test_admission_is_one_stat_per_push_until_the_record_changes(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = _link(server, _Socket())
    reads: list[str] = []
    raw_network = server.store_view.raw_network

    def counted(network: str) -> dict[str, Any] | None:
        reads.append(network)
        return raw_network(network)

    monkeypatch.setattr(server.store_view, "raw_network", counted)
    assert all(server._egress_admitted(link) for _ in range(50))
    assert len(reads) == 1  # one validated read; every later push is a stat
    # A save by another process withdraws View: the next push re-reads and refuses.
    with store.mutate(NET, server.root) as record:
        relay.set_member_capabilities(record, device_id=AFFECTED, revoke=["view"])
        store.save(record, server.root)
    assert not server._egress_admitted(link)
    assert not server._egress_admitted(link)
    assert len(reads) == 3  # a refusal is never remembered
    with store.mutate(NET, server.root) as record:
        relay.set_member_capabilities(record, device_id=AFFECTED, grant=["view"])
        store.save(record, server.root)
    assert server._egress_admitted(link) and server._egress_admitted(link)
    assert len(reads) == 4
    # Another link starts cold, whatever this one remembered.
    assert server._egress_admitted(_link(server, _Socket(), link_id="l_other"))
    assert len(reads) == 5


def test_admission_remembers_a_racing_replace_under_the_identity_it_replaced(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = _link(server, _Socket())
    raw_network = server.store_view.raw_network
    stale = raw_network(NET)
    reads: list[str] = []

    def replaced_during_read(network: str) -> dict[str, Any] | None:
        reads.append(network)
        if len(reads) == 1:
            # The withdrawal lands after the stat and before this read returns the
            # older bytes, which still grant View.
            with store.mutate(NET, server.root) as record:
                relay.set_member_capabilities(record, device_id=AFFECTED, revoke=["view"])
                store.save(record, server.root)
            return stale
        return raw_network(network)

    monkeypatch.setattr(server.store_view, "raw_network", replaced_during_read)
    assert server._egress_admitted(link)  # decided on the bytes it read
    assert not server._egress_admitted(link)  # the next push sees a new identity
    assert len(reads) == 2


@pytest.mark.parametrize("withdrawal", ["view_revoked", "member_removed"])
def test_the_writer_drops_a_push_once_the_saved_record_stops_granting_view(
    server: relay.RelayServer, withdrawal: str
) -> None:
    """The writer's own check, with no stream retirement to hide behind.

    A member removal, or a revoke saved while the CLI could not reach the relay,
    changes the record before anything ends the peer's streams. Until something does,
    the check in ``_write_push`` is all that keeps frames from that peer.
    """
    sock = _Socket()
    link = _link(server, sock)
    assert link.register_egress("s_x")
    push = {"op": "net_stream", "action": "push", "stream": "s_x", "frame": {"n": 1}}
    assert link.send(push)
    link._drain()
    assert len(sock.writes) == 1  # positive control: a granted push is written

    with store.mutate(NET, server.root) as record:
        if withdrawal == "view_revoked":
            relay.set_member_capabilities(record, device_id=AFFECTED, revoke=["view"])
        else:
            state = types.SecretState(network_id=NET, epoch=1, secret=wire.b64u(b"s" * 32))
            owner = server.identity.device_id
            relay.remove_member(record, state, device_id=AFFECTED, by=owner, root=server.root)
        store.save(record, server.root)
    assert link.send(push)
    link._drain()
    assert len(sock.writes) == 1
    # Dropped by the check: the stream and its transport are both still up.
    assert "s_x" in link._egress_live and link.alive and sock.shutdowns == 0


@pytest.mark.parametrize(
    "reply,code",
    [
        (None, "relay_control_failed"),
        ({"op": "ack", "detail": {}}, "relay_restart_required"),
        ({"op": "ack", "detail": {"view_retirement_verified": False}}, "view_revoke_incomplete"),
    ],
)
def test_cli_does_not_replay_a_contacted_relay_mutation(
    server: relay.RelayServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reply: dict[str, Any] | None,
    code: str,
) -> None:
    monkeypatch.setattr(store, "find_own_relay", lambda: server.peer_record())
    calls: list[str] = []

    def control_request(record: types.PeerRecord, op: str, **fields: Any) -> dict[str, Any] | None:
        calls.append(op)
        assert fields["report_unsent"] is True
        return reply

    monkeypatch.setattr(relay, "control_request", control_request)
    assert cli.main(_cli_args()) == 1
    assert json.loads(capsys.readouterr().out)["code"] == code
    assert calls == ["net_member_caps"]
    member = store.load(NET, server.root).member(AFFECTED)
    assert member is not None and "view" in member.capabilities


def test_cli_receipt_timeout_over_a_local_socketpair_does_not_replay(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client, control = socket.socketpair()
    record = server.peer_record()
    request = relay.control_request

    def no_receipt(record: types.PeerRecord, op: str, **fields: Any) -> dict[str, Any] | None:
        fields["timeout"] = 0.02  # keep this local transport test bounded
        return request(record, op, **fields)

    with client, control:
        monkeypatch.setattr(store, "find_own_relay", lambda: record)
        monkeypatch.setattr(socket, "create_connection", lambda *a, **kwargs: client)
        monkeypatch.setattr(relay, "control_request", no_receipt)
        assert cli.main(_cli_args()) == 1
        assert json.loads(capsys.readouterr().out)["code"] == "relay_control_failed"
        stream = control.makefile("rb")
        with stream:
            assert json.loads(stream.readline())["client"] == "cli"
            assert json.loads(stream.readline())["op"] == "net_member_caps"
            assert stream.read() == b""
    member = store.load(NET, server.root).member(AFFECTED)
    assert member is not None and "view" in member.capabilities


def test_cli_distinguishes_a_wedged_relay_from_offline(
    server: relay.RelayServer, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(store, "find_own_relay", lambda: None)
    monkeypatch.setattr(store, "scan_own_relay", lambda: (server.peer_record(), "wedged"))
    assert cli.main(_cli_args()) == 1
    assert json.loads(capsys.readouterr().out)["code"] == "relay_unavailable"
    monkeypatch.setattr(store, "scan_own_relay", lambda: (None, ""))
    assert cli.main(_cli_args()) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["removed"] == ["view"] and result["applied"] == "locally (relay not running)"


def _cli_args() -> Namespace:
    return Namespace(
        network_command="member",
        member_command="revoke",
        network=NET,
        device=AFFECTED,
        capabilities=["view"],
        json=True,
    )
