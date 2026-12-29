"""Real-socket tests for post-miss buffered-FIN detection (``_peer_eof_probe``).

Regression coverage for macOS ``503 peer_uid_unknown`` refusals on loopback
clients that write HTTP request bytes and immediately ``close()`` while
``PeerCheckedProtocol.connection_made`` has reading paused:

* ``MSG_PEEK | MSG_DONTWAIT`` returns the unread request byte (``b"G"``), so
  ``_peer_gone_probe`` returns ``False``.
* ``_peer_eof_probe`` uses ``kqueue(EVFILT_READ)`` (``KQ_EV_EOF``) on macOS/BSD
  or ``poll(POLLHUP | POLLERR | POLLNVAL | POLLRDHUP)`` on Linux to detect peer
  FIN without consuming any buffered bytes.
* Checked STRICTLY AFTER a full-scan miss so legitimate half-closing clients
  (``sendall`` + ``shutdown(SHUT_WR)``) still resolve and are admitted, while
  aborted buffered-FIN clients close quietly without burning rescans or logging
  a bogus ``503 peer_uid_unknown``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import itertools
import logging
import os
import socket
import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.server import peer_check as pc

LOGGER = "local_operator.server.peer_check"
MY_UID = os.getuid() if hasattr(os, "getuid") else -1
SAMPLE_REQ = b"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"


class _SocketTransportStub:
    """Minimal transport exposing a real socket to ``_peer_gone_probe`` / ``_peer_eof_probe``."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._closing = False

    def is_closing(self) -> bool:
        return self._closing

    def get_extra_info(self, name: str, default: Any = None) -> Any:
        if name == "socket":
            return self._sock
        if name == "sockname":
            return self._sock.getsockname()
        if name == "peername":
            return self._sock.getpeername()
        return default


class _CountingLookup:
    mechanism = "fake"
    admits_root = False

    def __init__(self, answer: Any) -> None:
        self._answer = answer
        self.calls: list[tuple[pc.Endpoint, pc.Endpoint]] = []

    def owner_uid(self, client: pc.Endpoint, server: pc.Endpoint) -> int | None:
        self.calls.append((client, server))
        if callable(self._answer):
            ans: Any = self._answer(len(self.calls))
            return ans
        ans_val: Any = self._answer
        return ans_val


def _loopback_pair() -> tuple[socket.socket, socket.socket]:
    """Open a real connected IPv4 loopback TCP pair ``(client, server)``."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    port = listener.getsockname()[1]
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client.connect(("127.0.0.1", port))
        server, _ = listener.accept()
    finally:
        listener.close()
    return client, server


def _wait_for_probe(probe: Any, *, expected: bool = True, timeout_s: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if bool(probe()) is expected:
            return True
        time.sleep(0.005)
    return bool(probe()) is expected


def _open_fd_count() -> int:
    for fd_dir in ("/dev/fd", "/proc/self/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    pytest.skip("no /dev/fd or /proc/self/fd available on this platform")


def _enforcing_gate(lookup: pc.PeerLookup) -> pc.PeerGate:
    return pc.PeerGate(pc.GateStatus("enforcing", mechanism="fake"), lookup)


def _shutdown_gate(gate: pc.PeerGate) -> None:
    for attr in ("_executor", "_hint_executor"):
        pool = getattr(gate, attr, None)
        if pool is not None:
            pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_buffered_fin_after_close_stops_after_first_miss_without_503_or_rescan(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Client sends GET bytes then closes while reading is paused:
    ``_peer_gone_probe`` sees ``b'G'`` (False), ``_peer_eof_probe`` detects FIN
    (True), and ``PeerGate.check`` closes quietly after 1 scan with 0 rescans
    and zero ``peer_uid_unknown`` warnings."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    client, server = _loopback_pair()
    try:
        client_ep = pc.normalize_endpoint(*client.getsockname()[:2])
        server_ep = pc.normalize_endpoint(*server.getsockname()[:2])
        transport = _SocketTransportStub(server)
        peer_gone = pc._peer_gone_probe(transport)
        peer_eof = pc._peer_eof_probe(transport)
        assert peer_gone is not None
        assert peer_eof is not None

        # Write full HTTP request and close immediately while server has not read.
        client.sendall(SAMPLE_REQ)
        client.close()

        assert _wait_for_probe(peer_eof, expected=True)
        # Reproduces the macOS bug: MSG_PEEK sees unread b"G", so peer_gone is False!
        assert peer_gone() is False
        assert peer_eof() is True
        # Strictly non-destructive: buffered bytes remain intact in so_rcv.
        assert server.recv(len(SAMPLE_REQ), socket.MSG_PEEK) == SAMPLE_REQ

        lookup = _CountingLookup(None)
        gate = _enforcing_gate(lookup)
        try:
            decision = await gate.check(
                client_ep, server_ep, peer_gone=peer_gone, peer_eof=peer_eof
            )
        finally:
            _shutdown_gate(gate)

        assert decision.admit is False
        assert decision.response == b""
        assert len(lookup.calls) == 1  # initial scan only; 0 rescans!
        assert "peer_uid_unknown" not in caplog.text
        assert "refused a loopback connection" not in caplog.text
    finally:
        client.close()
        server.close()


@pytest.mark.asyncio
async def test_legitimate_half_close_shutdown_wr_is_still_admitted() -> None:
    """A legitimate client sending a request + ``shutdown(SHUT_WR)`` while
    waiting for the response STILL hits lookup and is admitted with all bytes
    intact (``peer_eof`` is strictly post-miss, never pre-lookup)."""
    client, server = _loopback_pair()
    try:
        client_ep = pc.normalize_endpoint(*client.getsockname()[:2])
        server_ep = pc.normalize_endpoint(*server.getsockname()[:2])
        transport = _SocketTransportStub(server)
        peer_gone = pc._peer_gone_probe(transport)
        peer_eof = pc._peer_eof_probe(transport)
        assert peer_gone is not None
        assert peer_eof is not None

        client.sendall(SAMPLE_REQ)
        client.shutdown(socket.SHUT_WR)

        assert _wait_for_probe(peer_eof, expected=True)
        assert peer_gone() is False
        assert peer_eof() is True

        lookup = _CountingLookup(MY_UID)
        gate = _enforcing_gate(lookup)
        try:
            decision = await gate.check(
                client_ep, server_ep, peer_gone=peer_gone, peer_eof=peer_eof
            )
        finally:
            _shutdown_gate(gate)

        assert decision.admit is True
        assert decision.response == b""
        assert len(lookup.calls) == 1
        # Confirm peer_eof consumed zero bytes from the receive buffer.
        server.settimeout(1.0)
        assert server.recv(len(SAMPLE_REQ)) == SAMPLE_REQ
    finally:
        client.close()
        server.close()


@pytest.mark.asyncio
async def test_open_unattributed_socket_runs_all_rescans_and_refuses_503_unknown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A live open unattributed socket has ``peer_eof() == False``, completes
    initial + 2 rescans (3 total), answers ``503 peer_uid_unknown``, and logs."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    client, server = _loopback_pair()
    try:
        client_ep = pc.normalize_endpoint(*client.getsockname()[:2])
        server_ep = pc.normalize_endpoint(*server.getsockname()[:2])
        transport = _SocketTransportStub(server)
        peer_gone = pc._peer_gone_probe(transport)
        peer_eof = pc._peer_eof_probe(transport)
        assert peer_gone is not None
        assert peer_eof is not None

        client.sendall(SAMPLE_REQ)
        # Wait until the request byte has arrived on the server side.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            try:
                if server.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b"G":
                    break
            except BlockingIOError:
                await asyncio.sleep(0.005)

        assert peer_gone() is False
        assert peer_eof() is False

        lookup = _CountingLookup(None)
        gate = _enforcing_gate(lookup)
        try:
            decision = await gate.check(
                client_ep, server_ep, peer_gone=peer_gone, peer_eof=peer_eof
            )
        finally:
            _shutdown_gate(gate)

        assert decision.admit is False
        assert decision.response == pc._RESPONSE_503_UNKNOWN
        assert b"503" in decision.response and b"peer_uid_unknown" in decision.response
        assert len(lookup.calls) == 3  # initial + 2 rescans
        assert "peer_uid_unknown" in caplog.text
    finally:
        client.close()
        server.close()


@pytest.mark.asyncio
async def test_buffered_fin_arriving_during_rescan_exits_quietly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """If the client sends buffered bytes and closes between scan 1 and scan 2,
    ``peer_eof()`` short-circuits the rescan loop with quiet ``Decision(False)``."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    client, server = _loopback_pair()
    try:
        client_ep = pc.normalize_endpoint(*client.getsockname()[:2])
        server_ep = pc.normalize_endpoint(*server.getsockname()[:2])
        transport = _SocketTransportStub(server)
        peer_gone = pc._peer_gone_probe(transport)
        peer_eof = pc._peer_eof_probe(transport)
        assert peer_gone is not None
        assert peer_eof is not None

        client.sendall(SAMPLE_REQ)

        def close_on_second_scan(call_num: int) -> None:
            if call_num == 2:
                client.close()
                _wait_for_probe(peer_eof, expected=True)

        lookup = _CountingLookup(close_on_second_scan)
        gate = _enforcing_gate(lookup)
        try:
            decision = await gate.check(
                client_ep, server_ep, peer_gone=peer_gone, peer_eof=peer_eof
            )
        finally:
            _shutdown_gate(gate)

        assert decision.admit is False
        assert decision.response == b""
        assert len(lookup.calls) == 2  # stopped before 3rd scan!
        assert "peer_uid_unknown" not in caplog.text
    finally:
        client.close()
        server.close()


def test_peer_eof_probe_zero_fd_leak_across_50_calls() -> None:
    """Repeated ``_peer_eof_probe`` calls (opening/closing ``kqueue`` each time
    on macOS/BSD) leak zero file descriptors."""
    client, server = _loopback_pair()
    try:
        transport = _SocketTransportStub(server)
        peer_eof = pc._peer_eof_probe(transport)
        assert peer_eof is not None

        # Warm one call so any lazy runtime fds are established before baseline.
        assert peer_eof() is False
        fds_open_before = _open_fd_count()
        for _ in range(50):
            assert peer_eof() is False
        fds_open_after = _open_fd_count()
        assert (
            fds_open_after == fds_open_before
        ), f"leaked {fds_open_after - fds_open_before} fd(s) on open socket"

        client.sendall(SAMPLE_REQ)
        client.close()
        assert _wait_for_probe(peer_eof, expected=True)

        fds_eof_before = _open_fd_count()
        for _ in range(50):
            assert peer_eof() is True
        fds_eof_after = _open_fd_count()
        assert (
            fds_eof_after == fds_eof_before
        ), f"leaked {fds_eof_after - fds_eof_before} fd(s) on buffered-FIN socket"
    finally:
        client.close()
        server.close()


@pytest.mark.asyncio
async def test_gated_protocol_handles_buffered_fin_and_half_close_on_asyncio_transport(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """End-to-end check on real asyncio ``TransportSocket`` + ``PeerCheckedProtocol``:
    1) buffered-FIN + close + lookup miss -> 1 scan, quiet close, no 503, no warning;
    2) legitimate ``sendall`` + ``shutdown(SHUT_WR)`` + lookup hit -> admitted and
       protocol receives the full intact HTTP request."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    loop = asyncio.get_running_loop()

    # Scenario 1: buffered-FIN + close with unattributed lookup -> quiet close, 1 scan.
    miss_lookup = _CountingLookup(None)
    miss_gate = _enforcing_gate(miss_lookup)
    miss_fut: concurrent.futures.Future[pc.PeerGate] = concurrent.futures.Future()
    miss_fut.set_result(miss_gate)
    miss_closed = asyncio.Event()
    miss_received: list[bytes] = []

    class _BaseMissProto(asyncio.Protocol):
        def connection_made(self, transport: asyncio.BaseTransport) -> None:
            self.transport = transport

        def data_received(self, data: bytes) -> None:
            miss_received.append(data)

        def connection_lost(self, exc: Exception | None) -> None:
            miss_closed.set()

    MissGated = pc.make_gated_protocol(_BaseMissProto, gate_source=lambda: miss_fut)
    srv1 = await loop.create_server(MissGated, "127.0.0.1", 0)
    try:
        port1 = srv1.sockets[0].getsockname()[1]
        c1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        c1.connect(("127.0.0.1", port1))
        c1.sendall(SAMPLE_REQ)
        c1.close()

        await asyncio.wait_for(miss_closed.wait(), timeout=2.0)
        assert miss_received == []
        # 0 calls if peer_gone/EOF caught fast, or 1 call after initial miss; NEVER 3!
        assert len(miss_lookup.calls) <= 1
        assert "peer_uid_unknown" not in caplog.text
    finally:
        srv1.close()
        await srv1.wait_closed()
        _shutdown_gate(miss_gate)

    # Scenario 2: legitimate half-close (sendall + SHUT_WR) with same-UID hit -> admitted!
    hit_lookup = _CountingLookup(MY_UID)
    hit_gate = _enforcing_gate(hit_lookup)
    hit_fut: concurrent.futures.Future[pc.PeerGate] = concurrent.futures.Future()
    hit_fut.set_result(hit_gate)
    hit_done = asyncio.Event()
    hit_buf = bytearray()

    class _BaseHitProto(asyncio.Protocol):
        transport: Any

        def connection_made(self, transport: asyncio.BaseTransport) -> None:
            self.transport = transport

        def data_received(self, data: bytes) -> None:
            hit_buf.extend(data)
            if len(hit_buf) >= len(SAMPLE_REQ):
                self.transport.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                self.transport.close()
                hit_done.set()

    HitGated = pc.make_gated_protocol(_BaseHitProto, gate_source=lambda: hit_fut)
    srv2 = await loop.create_server(HitGated, "127.0.0.1", 0)
    try:
        port2 = srv2.sockets[0].getsockname()[1]
        c2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            c2.connect(("127.0.0.1", port2))
            c2.sendall(SAMPLE_REQ)
            c2.shutdown(socket.SHUT_WR)
            c2.settimeout(2.0)
            resp = await asyncio.to_thread(c2.recv, 1024)
        finally:
            c2.close()

        await asyncio.wait_for(hit_done.wait(), timeout=2.0)
        assert bytes(hit_buf) == SAMPLE_REQ
        assert resp.startswith(b"HTTP/1.1 200 OK")
        assert len(hit_lookup.calls) == 1
    finally:
        srv2.close()
        await srv2.wait_closed()
        _shutdown_gate(hit_gate)


def test_peer_eof_probe_platform_is_supported() -> None:
    """Sanity check that the native kernel EOF probe is active on macOS/Linux."""
    if sys.platform != "darwin" and not sys.platform.startswith("linux"):
        pytest.skip("POSIX kqueue/poll platform check")
    client, server = _loopback_pair()
    try:
        probe = pc._peer_eof_probe(_SocketTransportStub(server))
        assert probe is not None
    finally:
        client.close()
        server.close()


def test_peer_eof_probe_handles_kq_ev_error_ebadf_vs_other_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``kq.control`` returning ``KQ_EV_ERROR`` reports ``True`` ONLY when
    ``ev.data == errno.EBADF`` and ``False`` for non-EBADF errors (even if the
    EOF flag bit is also present)."""
    kq_ev_error = 0x4000
    kq_ev_eof = 0x8000
    returned_events: list[Any] = []
    closed_count = 0

    class _FakeKqueue:
        def control(self, _changelist: Any, _max_events: int, _timeout: Any) -> list[Any]:
            return list(returned_events)

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    fake_select = SimpleNamespace(
        kqueue=lambda: _FakeKqueue(),
        kevent=lambda fd, filter=0, flags=0: (fd, filter, flags),
        KQ_FILTER_READ=-1,
        KQ_EV_ADD=0x1,
        KQ_EV_ONESHOT=0x10,
        KQ_EV_EOF=kq_ev_eof,
        KQ_EV_ERROR=kq_ev_error,
    )
    monkeypatch.setattr(pc, "select", fake_select)

    class _FakeSock:
        def fileno(self) -> int:
            return 42

    class _FakeTransport:
        def is_closing(self) -> bool:
            return False

        def get_extra_info(self, name: str, default: Any = None) -> Any:
            return _FakeSock() if name == "socket" else default

    probe = pc._peer_eof_probe(_FakeTransport())
    assert probe is not None

    # KQ_EV_ERROR + EBADF -> True (fd raced closed).
    returned_events[:] = [SimpleNamespace(flags=kq_ev_error, data=errno.EBADF)]
    assert probe() is True

    # KQ_EV_ERROR + non-EBADF -> False (even if KQ_EV_EOF bit were also set).
    returned_events[:] = [SimpleNamespace(flags=kq_ev_error | kq_ev_eof, data=errno.EINVAL)]
    assert probe() is False

    returned_events[:] = [SimpleNamespace(flags=kq_ev_error, data=errno.ENOMEM)]
    assert probe() is False

    # Normal KQ_EV_EOF without KQ_EV_ERROR -> True.
    returned_events[:] = [SimpleNamespace(flags=kq_ev_eof, data=0)]
    assert probe() is True

    assert closed_count == 4


@pytest.mark.asyncio
async def test_open_unattributed_socket_does_not_call_peer_eof_back_to_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On an open unattributed socket, ``PeerGate.check`` never invokes
    ``peer_eof()`` back-to-back before sleeping or after the final rescan."""
    trace: list[str] = []
    real_sleep = asyncio.sleep

    async def recording_sleep(delay: float, *args: Any, **kwargs: Any) -> None:
        trace.append("sleep")
        await real_sleep(0, *args, **kwargs)

    monkeypatch.setattr(pc.asyncio, "sleep", recording_sleep)

    def lookup_fn(_call_num: int) -> None:
        trace.append("scan")

    def peer_eof() -> bool:
        trace.append("eof")
        return False

    lookup = _CountingLookup(lookup_fn)
    gate = _enforcing_gate(lookup)
    try:
        decision = await gate.check(
            pc.normalize_endpoint("127.0.0.1", 50001),
            pc.normalize_endpoint("127.0.0.1", 1111),
            peer_gone=lambda: False,
            peer_eof=peer_eof,
        )
    finally:
        _shutdown_gate(gate)

    assert decision.admit is False
    assert decision.response == pc._RESPONSE_503_UNKNOWN
    assert trace == [
        "scan",
        "eof",
        "sleep",
        "eof",
        "scan",
        "eof",
        "sleep",
        "eof",
        "scan",
        "eof",
    ]
    assert not any(a == "eof" and b == "eof" for a, b in itertools.pairwise(trace))
