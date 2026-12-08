"""A peer that loses ``view`` stops receiving session frames, on every path.

``member revoke`` is a receiver-local edit of one peer's member row: the owner
device saves the reduced grant and does not rotate keys or drop the link. A fresh
read (``net_session_history``, a new ``stream_open``) re-reads the live row and is
refused, but a stream the peer ALREADY held was authorised once, at open. These
cells pin the owner relay's half over the real two-relay path (a paired link, a
live runtime socket on the owner, the viewer's own relay in front of its client):

* frames the owner's runtime emits AFTER the revoke never reach the old stream;
* the stream is closed (so the viewer's client sees the end, instead of a silent
  pipe), and does NOT take the link or any other peer's stream down with it;
* a revoke of something that is not ``view`` leaves the stream alone — no
  reconnect storm for a device whose viewing grant did not change.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.harness.types import NoticeEvent
from tests.unit.network.test_relay_e2e import _pair, devices  # noqa: F401 — fixtures
from tests.unit.network.test_session_plane import (
    SESSION,
    Devices,
    _call,
    _dial_to,
    _seed,
    _serve,
    _stop_all,
    _StreamClient,
    _viewer,
    _warm,
)


@pytest.fixture()
def peer_pair(request: pytest.FixtureRequest) -> Devices:
    """The shared two-relay fixture under a name a test signature can take (F811)."""
    pair: Devices = request.getfixturevalue("devices")
    return pair


BEFORE = "SENTINEL-before-revoke"
AFTER = "SENTINEL-after-revoke"


def _drain(
    client: _StreamClient, *, quiet_s: float = 1.0, cap_s: float = 15.0
) -> list[dict[str, Any]]:
    """Every frame the viewer's client receives until it goes quiet or the pipe ends."""
    frames: list[dict[str, Any]] = []
    deadline = time.monotonic() + cap_s
    while time.monotonic() < deadline:
        frame = client.recv(timeout=quiet_s)
        if frame is None:
            break
        frames.append(frame)
    return frames


def _saw(frames: list[dict[str, Any]], needle: str) -> bool:
    return any(needle in json.dumps(frame) for frame in frames)


def _revoke(server_a: Any, record: Any, device_id: str, *caps: str) -> None:
    server_a._ctl_member_caps(  # noqa: SLF001 — the handler `lop network member revoke` drives
        {"network": record.network_id, "device_id": device_id, "revoke": list(caps)}
    )


def _owner_streams(server: Any) -> list[Any]:
    return [s for s in server._streams.values() if s.dial is not None]  # noqa: SLF001


def test_revoking_view_ends_the_stream_the_peer_already_holds(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="read")
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    peer_id = server_b.identity.device_id
    owner_id = server_a.identity.device_id
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        _dial_to(server_b, record, host_a, port_a)
        client = _StreamClient(server_b.root)
        try:
            opened = client.open_stream(owner_id, SESSION, frontend_state=True, events=True)
            assert opened["op"] == "ack", opened
            _drain(client)  # the welcome and the bind settle

            # CONTROL: while VIEW is held the stream carries what the owner emits.
            served[SESSION].handle.emit_event(NoticeEvent(text=BEFORE, kind="info"))
            assert _saw(_drain(client), BEFORE), "the stream was not delivering before the revoke"

            _revoke(server_a, record, peer_id, "view")

            # THE FRESH PATHS ARE DENIED (they re-read the live row) ...
            history = _call(
                server_b.root, "peer_session_history", peer=owner_id, session_id=SESSION, limit=2
            )
            assert history.get("op") == "error", history
            second = _StreamClient(server_b.root)
            try:
                assert second.open_stream(owner_id, SESSION)["op"] == "error"
            finally:
                second.close()

            # ... and the OLD stream must not be the way around them.
            served[SESSION].handle.emit_event(NoticeEvent(text=AFTER, kind="info"))
            leaked = _drain(client, quiet_s=2.0, cap_s=8.0)
            assert not _saw(leaked, AFTER), f"a revoked viewer still received: {leaked}"

            # THE PIPE IS GONE from the owner's table, and the LINK is not: the peer
            # keeps what else it was granted (list), so nothing reconnects.
            assert not _owner_streams(server_a)
            link = server_a._link_for(peer_id)  # noqa: SLF001
            assert link is not None and link.alive
        finally:
            client.close()
    finally:
        _stop_all(served)


def test_a_grant_change_that_keeps_view_leaves_the_stream_delivering(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No reconnect storm: only losing ``view`` itself ends a stream."""
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="read")
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        _dial_to(server_b, record, host_a, port_a)
        client = _StreamClient(server_b.root)
        try:
            assert (
                client.open_stream(
                    server_a.identity.device_id, SESSION, frontend_state=True, events=True
                )["op"]
                == "ack"
            )
            _drain(client)
            _revoke(server_a, record, server_b.identity.device_id, "list")
            served[SESSION].handle.emit_event(NoticeEvent(text=AFTER, kind="info"))
            assert _saw(_drain(client), AFTER), "an unrelated revoke cut a healthy stream"
            assert len(_owner_streams(server_a)) == 1
        finally:
            client.close()
    finally:
        _stop_all(served)


def test_a_row_edited_behind_the_relays_back_still_stops_the_pump(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The per-push recheck is the backstop for any writer, not only ``member revoke``."""
    from local_operator.network import store
    from local_operator.network.relay import set_member_capabilities

    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="read")
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        _dial_to(server_b, record, host_a, port_a)
        client = _StreamClient(server_b.root)
        try:
            assert (
                client.open_stream(
                    server_a.identity.device_id, SESSION, frontend_state=True, events=True
                )["op"]
                == "ack"
            )
            _drain(client)
            served[SESSION].handle.emit_event(NoticeEvent(text=BEFORE, kind="info"))
            assert _saw(_drain(client), BEFORE)
            # Written straight to the store: no ``_ctl_member_caps``, so no fence call.
            with store.mutate(record.network_id, server_a.root) as live:
                set_member_capabilities(
                    live, device_id=server_b.identity.device_id, grant=[], revoke=["view"]
                )
                store.save(live, server_a.root)
            served[SESSION].handle.emit_event(NoticeEvent(text=AFTER, kind="info"))
            assert not _saw(_drain(client, quiet_s=2.0, cap_s=8.0), AFTER)
        finally:
            client.close()
    finally:
        _stop_all(served)


def test_a_peer_that_never_granted_us_view_still_learns_the_stream_ended(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's teardown notice does not depend on a reciprocal grant.

    Grants are receiver-local: the viewer's own record of the OWNER may hold no
    ``view`` at all. A ``close`` request would then be refused on the viewer and it
    would stay attached to a dead pipe; the link-bound ``closed`` notification is not.
    """
    from local_operator.network import store

    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="read")
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        _dial_to(server_b, record, host_a, port_a)
        client = _StreamClient(server_b.root)
        try:
            assert (
                client.open_stream(
                    server_a.identity.device_id, SESSION, frontend_state=True, events=True
                )["op"]
                == "ack"
            )
            _drain(client)
            with store.mutate(record.network_id, server_b.root) as theirs:
                row = theirs.member(server_a.identity.device_id)
                assert row is not None
                row.capabilities = []
                store.save(theirs, server_b.root)

            _revoke(server_a, record, server_b.identity.device_id, "view")

            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and server_b._streams:  # noqa: SLF001
                time.sleep(0.1)
            leftover = dict(server_b._streams)  # noqa: SLF001
            assert not leftover, "the viewer relay kept a stream the owner ended"
        finally:
            client.close()
    finally:
        _stop_all(served)


class _Sock:
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)


def _writer_link(*, admitted: bool) -> tuple[Any, list[tuple[Any, str]]]:
    """A bare ``PeerLink`` whose writer is real and whose server is a recording stub."""
    from local_operator.network.relay import PeerLink

    ended: list[tuple[Any, str]] = []
    link = object.__new__(PeerLink)
    link._closed = threading.Event()  # noqa: SLF001
    link._fenced_streams = {}  # noqa: SLF001
    link._egress_cs = threading.Lock()  # noqa: SLF001
    link.codec = cast(Any, SimpleNamespace(seal=lambda frame: json.dumps(frame).encode()))
    link.sock = cast(Any, _Sock())
    link.bytes_out = 0
    link.frames_out = 0
    link.server = cast(
        Any,
        SimpleNamespace(
            _egress_admitted=lambda _link: admitted,
            _schedule_stream_end=lambda lnk, sid: ended.append((lnk, sid)),
        ),
    )
    return link, ended


def _written(link: Any) -> list[dict[str, Any]]:
    return [json.loads(chunk) for chunk in link.sock.sent]


PUSH = {"op": "net_stream", "action": "push", "stream": "s1", "frame": {"x": 1}}
CLOSED = {"op": "net_stream", "action": "closed", "stream": "s1", "reason": "view-revoked"}


def test_the_writer_drops_a_push_when_the_grant_lapsed_while_it_was_queued() -> None:
    """Admission is decided at the socket, not when the frame was queued."""
    link, ended = _writer_link(admitted=False)

    link._write(PUSH)  # noqa: SLF001

    assert _written(link) == []
    assert [sid for _link, sid in ended] == ["s1"]
    assert "s1" in link._fenced_streams  # noqa: SLF001


def test_the_writer_sends_an_admitted_push_and_keeps_the_streams_close_notice() -> None:
    link, ended = _writer_link(admitted=True)

    link._write(PUSH)  # noqa: SLF001
    link.fence_stream("s1", wait_s=0.5)
    link._write(PUSH)  # noqa: SLF001 — fenced now: dropped
    link._write(CLOSED)  # noqa: SLF001 — control frame: written, and retires the fence

    assert _written(link) == [PUSH, CLOSED]
    assert not ended
    assert "s1" not in link._fenced_streams  # noqa: SLF001


def test_a_fence_waits_out_a_handoff_already_in_progress() -> None:
    link, _ended = _writer_link(admitted=True)
    entered, release = threading.Event(), threading.Event()
    done = threading.Event()

    def slow_handoff() -> None:
        with link._egress_cs:  # noqa: SLF001
            entered.set()
            release.wait(5)

    threading.Thread(target=slow_handoff, daemon=True).start()
    assert entered.wait(5)

    def fence() -> None:
        link.fence_stream("s1", wait_s=5.0)
        done.set()

    threading.Thread(target=fence, daemon=True).start()
    assert not done.wait(0.3), "the fence returned while a handoff was still in progress"
    release.set()
    assert done.wait(5)


def _record(**row: Any) -> Any:
    member = SimpleNamespace(
        device_id="d_peer", previous_ids=[], active=True, capabilities=["list", "view"]
    )
    for key, value in row.items():
        setattr(member, key, value)
    return SimpleNamespace(epoch=3, members=[member])


def _link_double(**fields: Any) -> Any:
    base: dict[str, Any] = {
        "alive": True,
        "phase": "member",
        "network_id": "n1",
        "device_id": "d_peer",
        "epoch": 3,
    }
    base.update(fields)
    return SimpleNamespace(**base)


def _decide(record: Any, link: Any) -> bool:
    from local_operator.network.relay import RelayServer

    def load(_network_id: str) -> Any:
        if isinstance(record, BaseException):
            raise record
        return record

    stub = SimpleNamespace(store_view=SimpleNamespace(network=load))
    return RelayServer._egress_admitted(stub, link)  # type: ignore[arg-type]


def test_the_egress_decision_admits_only_a_well_formed_current_view_grant() -> None:
    assert _decide(_record(), _link_double()) is True
    # A rotated device: the link still carries the PREVIOUS id.
    rotated = _record(device_id="d_new", previous_ids=["d_peer"])
    assert _decide(rotated, _link_double()) is True

    refused = {
        "no view": _record(capabilities=["list"]),
        "inactive": _record(active=False),
        "caps not a list": _record(capabilities="view"),
        "caps hold a non-string": _record(capabilities=["view", 7]),
        "alias not iterable": _record(previous_ids=None),
        "no such member": _record(device_id="d_other"),
        "unreadable record": RuntimeError("torn"),
        "no record": None,
    }
    for label, record in refused.items():
        assert _decide(record, _link_double()) is False, label

    ambiguous = _record()
    ambiguous.members.append(SimpleNamespace(**vars(ambiguous.members[0])))
    assert _decide(ambiguous, _link_double()) is False, "two rows answer to one id"

    for label, link in {
        "epoch behind": _link_double(epoch=2),
        "bool epoch": _link_double(epoch=True),
        "reconcile link": _link_double(phase="reconcile"),
        "closed link": _link_double(alive=False),
        "empty device id": _link_double(device_id=""),
    }.items():
        assert _decide(_record(), link) is False, label
    assert _decide(SimpleNamespace(epoch=True, members=_record().members), _link_double()) is False


def test_the_fence_targets_the_canonical_member_not_only_the_link_id() -> None:
    """A link that still carries a rotated device's PREVIOUS id is the same member."""
    from local_operator.network.relay import RelayServer

    ended: list[str] = []
    successor = SimpleNamespace(device_id="d_new", previous_ids=["d_old"])
    record = SimpleNamespace(member=lambda did: successor if did in ("d_new", "d_old") else None)
    old_link = SimpleNamespace(network_id="n1", device_id="d_old")
    new_link = SimpleNamespace(network_id="n1", device_id="d_new")
    other_link = SimpleNamespace(network_id="n1", device_id="d_other")
    streams = {
        "a": SimpleNamespace(stream_id="a", dial=object(), link=old_link),
        "b": SimpleNamespace(stream_id="b", dial=object(), link=new_link),
        "c": SimpleNamespace(stream_id="c", dial=object(), link=other_link),
        "v": SimpleNamespace(stream_id="v", dial=None, link=new_link),
    }
    stub = SimpleNamespace(
        store_view=SimpleNamespace(network=lambda _nid: record),
        _streams=streams,
        _streams_lock=threading.Lock(),
        _end_fenced_stream=lambda stream: ended.append(stream.stream_id),
    )

    count = RelayServer._fence_view_streams(stub, "n1", "d_new")  # type: ignore[arg-type]

    assert sorted(ended) == ["a", "b"] and count == 2


def test_the_owner_answers_the_view_probe_explicitly_before_and_after_the_revoke(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The data-free probe a viewer's desktop asks: a boolean, and an explicit ``false``.

    The op is gated on ``list`` so a peer that lost ``view`` but kept ``list`` is TOLD,
    not merely refused.
    """
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="read")
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    owner_id = server_a.identity.device_id
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        _dial_to(server_b, record, host_a, port_a)

        before = _call(server_b.root, "peer_session_view", peer=owner_id, session_id=SESSION)
        assert before.get("op") == "ack" and before["detail"] == {"view": True}, before

        _revoke(server_a, record, server_b.identity.device_id, "view")

        after = _call(server_b.root, "peer_session_view", peer=owner_id, session_id=SESSION)
        assert after.get("op") == "ack" and after["detail"] == {"view": False}, after
    finally:
        _stop_all(served)
