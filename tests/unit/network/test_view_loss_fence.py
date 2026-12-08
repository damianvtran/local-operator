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


def _writer_link(*, admitted: bool, sock: Any = None) -> tuple[Any, list[str], Any]:
    """A bare ``PeerLink`` whose writer is real and whose server is a recording stub.

    Returns ``(link, ids the server was asked to tear down, the stream registered)``.
    """
    from local_operator.network.relay import PeerLink

    denied: list[str] = []
    link = object.__new__(PeerLink)
    link._closed = threading.Event()  # noqa: SLF001
    link._flushing = threading.Event()  # noqa: SLF001
    link._wake = threading.Event()  # noqa: SLF001
    link._reader = None  # noqa: SLF001
    link._egress_live = {}  # noqa: SLF001
    link._egress_cs = threading.Lock()  # noqa: SLF001
    link.codec = cast(Any, SimpleNamespace(seal=lambda frame: json.dumps(frame).encode()))
    link.sock = cast(Any, sock if sock is not None else _Sock())
    link.bytes_out = 0
    link.frames_out = 0

    def fence(stream: Any) -> None:
        stream.fenced = True
        denied.append(stream.stream_id)

    link.server = cast(
        Any,
        SimpleNamespace(
            _egress_admitted=lambda _link: admitted,
            _fence_denied_stream=fence,
            link_closed=lambda *_a, **_k: None,
        ),
    )
    stream = SimpleNamespace(stream_id="s1", fenced=False)
    link.register_egress(stream)
    return link, denied, stream


def _written(link: Any) -> list[dict[str, Any]]:
    return [json.loads(chunk) for chunk in link.sock.sent]


PUSH = {"op": "net_stream", "action": "push", "stream": "s1", "frame": {"x": 1}}
CLOSED = {"op": "net_stream", "action": "closed", "stream": "s1", "reason": "view-revoked"}


def test_the_writer_drops_a_push_when_the_grant_lapsed_while_it_was_queued() -> None:
    """Admission is decided at the socket, not when the frame was queued."""
    link, denied, stream = _writer_link(admitted=False)

    link._write(PUSH)  # noqa: SLF001

    assert _written(link) == []
    assert denied == ["s1"] and stream.fenced
    link._write(PUSH)  # noqa: SLF001 — now dropped on the flag, without asking again
    assert denied == ["s1"]


def test_an_orderly_streams_last_frames_are_written_before_its_generation_is_retired() -> None:
    """Authorized data queued behind the owner's last frame is still owed to the peer."""
    link, denied, _stream = _writer_link(admitted=True)

    link._write(PUSH)  # noqa: SLF001
    link._write(PUSH)  # noqa: SLF001 — the owner's last frames...
    link._write(CLOSED)  # noqa: SLF001 — ...then its notice retires the generation
    link._write(PUSH)  # noqa: SLF001 — behind the notice: unknown generation, dropped

    assert _written(link) == [PUSH, PUSH, CLOSED]
    assert not denied and "s1" not in link._egress_live  # noqa: SLF001


def test_a_push_for_a_stream_that_was_never_registered_is_dropped() -> None:
    link, denied, _stream = _writer_link(admitted=True)

    link._write({**PUSH, "stream": "never-opened"})  # noqa: SLF001

    assert _written(link) == [] and not denied


def test_a_fenced_stream_stays_dropped_through_its_close_notice() -> None:
    link, _denied, stream = _writer_link(admitted=True)
    link._write(PUSH)  # noqa: SLF001
    stream.fenced = True

    link._write(PUSH)  # noqa: SLF001 — fenced: dropped
    link._write(CLOSED)  # noqa: SLF001 — the notice itself is control traffic: written
    link._write(PUSH)  # noqa: SLF001 — raced in behind it: dropped

    assert _written(link) == [PUSH, CLOSED]


def test_quiescence_is_reported_false_while_a_handoff_is_stuck_and_true_once_it_ends() -> None:
    link, _denied, _stream = _writer_link(admitted=True)
    entered, release = threading.Event(), threading.Event()

    def slow_handoff() -> None:
        with link._egress_cs:  # noqa: SLF001
            entered.set()
            release.wait(5)

    threading.Thread(target=slow_handoff, daemon=True).start()
    assert entered.wait(5)

    assert link.quiesce_egress(wait_s=0.2) is False, "a handoff was still in progress"
    release.set()
    assert link.quiesce_egress(wait_s=5.0) is True


def test_an_abort_unblocks_a_handoff_stuck_on_a_peer_that_does_not_read() -> None:
    """The explicit transport abort, on a REAL socket: it must free the stuck writer.

    The peer never reads, so ``sendall`` of a large frame blocks in the kernel with the
    egress section held. ``quiesce_egress`` cannot succeed; ``abort`` must shut the socket
    down (failing that ``sendall``), and only report True once the section is verifiably
    free -- and no later push may begin.
    """
    import socket

    mine, theirs = socket.socketpair()
    mine.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    theirs.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    try:
        link, _denied, _stream = _writer_link(admitted=True, sock=mine)
        link.codec = cast(Any, SimpleNamespace(seal=lambda frame: frame["frame"]["blob"]))
        big = {**PUSH, "frame": {"blob": b"x" * (16 * 1024 * 1024)}}
        outcome: list[BaseException | None] = []

        def writer() -> None:
            try:
                link._write(big)  # noqa: SLF001
                outcome.append(None)
            except OSError as exc:
                outcome.append(exc)

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        deadline = time.monotonic() + 5
        while link._egress_cs.acquire(blocking=False):  # noqa: SLF001
            link._egress_cs.release()  # noqa: SLF001 — writer not inside the section yet
            assert time.monotonic() < deadline, "the writer never entered its handoff"
            time.sleep(0.01)

        assert link.quiesce_egress(wait_s=0.2) is False

        assert link.abort("test-abort", wait_s=5.0) is True
        thread.join(5)
        assert not thread.is_alive() and outcome, "the stuck handoff was not released"
        assert not link.alive
        link._write(PUSH)  # noqa: SLF001 — nothing may begin after the abort
        assert link.abort("again", wait_s=1.0) is True, "abort is idempotent"
    finally:
        mine.close()
        theirs.close()


class _TeardownLink:
    def __init__(self, *, quiescent: bool, abort_verified: bool = True, accepts: bool = True):
        self.quiescent = quiescent
        self.abort_verified = abort_verified
        self.accepts = accepts
        self.sent: list[dict[str, Any]] = []
        self.aborted: list[str] = []

    def quiesce_egress(self, **_kwargs: Any) -> bool:
        return self.quiescent

    def abort(self, reason: str, **_kwargs: Any) -> bool:
        self.aborted.append(reason)
        return self.abort_verified

    def send(self, frame: dict[str, Any], **_kwargs: Any) -> bool:
        self.sent.append(frame)
        return self.accepts


def _teardown(link: Any) -> tuple[Any, Any, list[str]]:
    from local_operator.network.relay import RelayServer, _Stream

    closed: list[str] = []
    stream = _Stream(
        stream_id="s9",
        session_id=SESSION,
        peer_device_id="d",
        link=cast(Any, link),
        dial=cast(Any, object()),
    )
    stub = SimpleNamespace(_close_stream=lambda sid, **_kw: closed.append(sid))
    return RelayServer._end_fenced_stream, (stub, stream), closed


def test_a_teardown_that_cannot_quiesce_aborts_and_reports_what_the_abort_proved() -> None:
    link = _TeardownLink(quiescent=False, abort_verified=True)
    end, (stub, stream), closed = _teardown(link)

    assert end(stub, stream) is True
    assert link.aborted == ["egress-not-quiescent"] and stream.aborted
    assert not link.sent, "the peer is not told over a transport that was aborted"
    assert closed == ["s9"] and stream.fenced and stream.ended.is_set()


def test_a_teardown_whose_abort_is_not_verified_reports_incomplete_not_success() -> None:
    link = _TeardownLink(quiescent=False, abort_verified=False)
    end, (stub, stream), closed = _teardown(link)

    assert end(stub, stream) is False
    assert stream.quiesced is False and closed == ["s9"], "resources are still released"


def test_a_quiescent_teardown_tells_the_peer_and_a_second_caller_joins_it() -> None:
    link = _TeardownLink(quiescent=True)
    end, (stub, stream), closed = _teardown(link)

    assert end(stub, stream) is True
    assert end(stub, stream) is True  # joined, not repeated
    assert [f["action"] for f in link.sent] == ["closed"]
    assert closed == ["s9"] and not link.aborted


def test_a_close_notice_that_cannot_be_queued_still_releases_the_stream() -> None:
    link = _TeardownLink(quiescent=True, accepts=False)
    end, (stub, stream), closed = _teardown(link)

    assert end(stub, stream) is True
    assert closed == ["s9"], "the stream's own resources must not wait on the notice"


def test_a_second_teardown_waits_for_the_first_to_finish() -> None:
    from local_operator.network.relay import RelayServer, _Stream

    gate = threading.Event()

    class _Slow(_TeardownLink):
        def quiesce_egress(self, **_kwargs: Any) -> bool:
            gate.wait(5)
            return True

    link = _Slow(quiescent=True)
    stream = _Stream(
        stream_id="s9",
        session_id=SESSION,
        peer_device_id="d",
        link=cast(Any, link),
        dial=cast(Any, object()),
    )
    stub = SimpleNamespace(_close_stream=lambda *_a, **_k: None)
    results: list[bool] = []
    first = threading.Thread(
        target=lambda: results.append(RelayServer._end_fenced_stream(stub, stream)), daemon=True
    )
    first.start()
    time.sleep(0.2)
    second = threading.Thread(
        target=lambda: results.append(RelayServer._end_fenced_stream(stub, stream)), daemon=True
    )
    second.start()
    time.sleep(0.2)
    assert results == [], "neither caller may report before the egress is verified idle"
    gate.set()
    first.join(5)
    second.join(5)
    assert results == [True, True]


def _raw(**row: Any) -> dict[str, Any]:
    """A network record as STORED (raw JSON), with one member row for ``d_peer``."""
    member: dict[str, Any] = {
        "device_id": "d_peer",
        "previous_ids": [],
        "lifecycle": "active",
        "removed_at": None,
        "capabilities": ["list", "view"],
    }
    member.update(row)
    return {"epoch": 3, "members": [member], "removed_ids": []}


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


def _decide(raw: Any, link: Any) -> str:
    from local_operator.network.relay import RelayServer

    def load(_network_id: str) -> Any:
        if isinstance(raw, BaseException):
            raise raw
        return raw

    stub = SimpleNamespace(store_view=SimpleNamespace(raw_network=load))
    return RelayServer._view_decision(stub, link)  # type: ignore[arg-type]


def test_the_decision_separates_allow_deny_and_unknown_from_the_raw_record() -> None:
    assert _decide(_raw(), _link_double()) == "allow"
    rotated = _raw(device_id="d_new", previous_ids=["d_peer"])
    assert _decide(rotated, _link_double()) == "allow", "a rotated device's old id still resolves"
    assert _decide(_raw(lifecycle="draining"), _link_double()) == "allow"

    # A record that validated and says no: a definitive denial.
    burned = _raw()
    burned["removed_ids"] = ["d_peer"]
    for label, record in {
        "no view": _raw(capabilities=["list"]),
        "no capability at all": _raw(capabilities=[]),
        "removed": _raw(removed_at=1700000000.0),
        "expired": _raw(lifecycle="expired"),
        "no such member": _raw(device_id="d_other"),
        "burned id": burned,
    }.items():
        assert _decide(record, _link_double()) == "deny", label

    # Everything this relay cannot vouch for: unavailable, never "no" and never "yes".
    # Each of these is a shape the DECODER would have repaired into a confident answer.
    def without(key: str) -> dict[str, Any]:
        record = _raw()
        del record["members"][0][key]
        return record

    junk_row = _raw()
    junk_row["members"].append("not-an-object")
    no_device_id = _raw()
    no_device_id["members"].append({"capabilities": ["view"]})
    bad_burned = _raw()
    bad_burned["removed_ids"] = "d_peer"
    unknowns: dict[str, Any] = {
        "caps absent (decoder default: none)": without("capabilities"),
        "lifecycle absent (decoder default: active)": without("lifecycle"),
        "removed_at absent (decoder default: live)": without("removed_at"),
        "lifecycle of an unknown value": _raw(lifecycle="whatever"),
        "removed_at a string": _raw(removed_at="never"),
        "removed_at a bool": _raw(removed_at=False),
        "caps not a list": _raw(capabilities="view"),
        "caps hold a non-string": _raw(capabilities=["view", 7]),
        "alias not a list": _raw(previous_ids=None),
        "alias holds a non-string": _raw(previous_ids=[1]),
        "a row that is not an object (decoder drops it)": junk_row,
        "a row without a device id": no_device_id,
        "removed_ids not a list": bad_burned,
        "members not a list": {"epoch": 3, "members": {}},
        "record not an object": ["x"],
        "unreadable record": RuntimeError("torn"),
        "no record": None,
        "bool epoch on the record": {**_raw(), "epoch": True},
        "epoch missing": {"members": _raw()["members"]},
    }
    for label, record in unknowns.items():
        assert _decide(record, _link_double()) == "unknown", label

    ambiguous = _raw()
    ambiguous["members"].append(dict(ambiguous["members"][0]))
    assert _decide(ambiguous, _link_double()) == "unknown", "two rows answer to one id"

    for label, link in {
        "epoch behind": _link_double(epoch=2),
        "bool epoch": _link_double(epoch=True),
        "reconcile link": _link_double(phase="reconcile"),
        "closed link": _link_double(alive=False),
        "empty device id": _link_double(device_id=""),
    }.items():
        assert _decide(_raw(), link) == "unknown", label


def test_the_fence_targets_the_canonical_member_not_only_the_link_id() -> None:
    """A link that still carries a rotated device's PREVIOUS id is the same member."""
    from local_operator.network.relay import RelayServer

    ended: list[str] = []
    successor = SimpleNamespace(device_id="d_new", previous_ids=["d_old"])
    record = SimpleNamespace(member=lambda did: successor if did in ("d_new", "d_old") else None)
    old_link = SimpleNamespace(network_id="n1", device_id="d_old", alive=True)
    new_link = SimpleNamespace(network_id="n1", device_id="d_new", alive=True)
    other_link = SimpleNamespace(network_id="n1", device_id="d_other", alive=True)
    streams = {
        "a": SimpleNamespace(stream_id="a", dial=object(), link=old_link, aborted=False),
        "b": SimpleNamespace(stream_id="b", dial=object(), link=new_link, aborted=False),
        "c": SimpleNamespace(stream_id="c", dial=object(), link=other_link),
        "v": SimpleNamespace(stream_id="v", dial=None, link=new_link),
    }
    stub = SimpleNamespace(
        store_view=SimpleNamespace(network=lambda _nid: record),
        _streams=streams,
        _streams_lock=threading.Lock(),
        _end_fenced_stream=lambda stream: ended.append(stream.stream_id) or True,
    )

    count = RelayServer._fence_view_streams(stub, "n1", "d_new")  # type: ignore[arg-type]

    assert sorted(ended) == ["a", "b"] and count == (2, 0, 0)


def test_the_owner_answers_the_view_probe_explicitly_even_when_nothing_is_granted(
    peer_pair: Devices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The data-free probe: one boolean, a DEFINITIVE ``false``, and no ``list`` prerequisite.

    Nothing in this PR asks it yet; it is the owner-side half a later, separately reviewed
    viewer change will use. The link advertises it, so that change can check before asking.
    """
    from local_operator.network import wire

    assert wire.SESSION_VIEW_V1 in wire.LINK_CAPABILITIES
    server_a, server_b, host_a, port_a = peer_pair
    record, _host, _port = _pair(peer_pair, monkeypatch, role="read")
    _seed(server_a.root, SESSION)
    served = _serve(monkeypatch, server_a.root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_b.root))
    try:
        _warm(server_a.root, SESSION)
        _viewer(server_b)
        link = _dial_to(server_b, record, host_a, port_a)

        def ask(req: int) -> dict[str, Any]:
            reply = link.request(
                {"op": "net_session_view", "req": req, "locality": "remote", "session_id": SESSION},
                timeout=10.0,
            )
            assert reply is not None
            return reply

        assert ask(1).get("detail") == {"view": True}
        _revoke(server_a, record, server_b.identity.device_id, "view", "list")
        assert ask(2).get("detail") == {"view": False}, "no capability is still answered"
    finally:
        _stop_all(served)
