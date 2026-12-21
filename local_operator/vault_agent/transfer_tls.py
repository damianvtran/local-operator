"""Private Transfer Inbox HTTPS. No app transport, proxy, cookies or redirect path."""

from __future__ import annotations

import selectors
import socket
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final, Literal, TypeVar

import h11
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.x509.oid import ExtendedKeyUsageOID
from OpenSSL import SSL, crypto

from local_operator.team_bridge.client import REQUEST_TIMEOUT_S

from .transfer_wire import digest, require
from .wire import MAX_RESOLVE_RESPONSE_BYTES

_ISSUER = "transfer-device.radienthq.com"
_SCREEN = "transfer-screen.radienthq.com"


@dataclass(frozen=True, repr=False)
class PrivateTrust:
    deployment: str
    issuer_leaf: bytes
    screen_leaf: bytes
    device_ca: bytes


# Only a reviewed release can bind the two exact service leaves and device CA. In particular
# a valid app bootstrap, device challenge or system CA must never enable this.
PRIVATE_TRUST: Final[PrivateTrust | None] = None


def _context(host: str, pinned: bytes) -> SSL.Context:
    context = SSL.Context(SSL.TLS_CLIENT_METHOD)
    context.set_min_proto_version(SSL.TLS1_3_VERSION)
    store = context.get_cert_store()
    assert store is not None
    # Trust *only* this exact leaf, not any other certificate from its CA.
    leaf = x509.load_der_x509_certificate(pinned)
    store.set_flags(crypto.X509StoreFlags.PARTIAL_CHAIN)
    store.add_cert(crypto.X509.from_cryptography(leaf))

    def verify(_conn: SSL.Connection, cert: crypto.X509, _err: int, depth: int, valid: int) -> bool:
        # Match the exact service SAN *during* chain verification, before a
        # client certificate could be disclosed to a different server.
        if not valid or depth:
            return bool(valid)
        names = cert.to_cryptography().extensions.get_extension_for_class(
            x509.SubjectAlternativeName
        )
        return cert.to_cryptography() == leaf and host in names.value.get_values_for_type(
            x509.DNSName
        )

    context.set_verify(SSL.VERIFY_PEER, verify)
    return context


_T = TypeVar("_T")


_Phase = Literal["deliver-v1", "ready-v1", "ack-v1"]
_Post = Callable[[str, bytes, _Phase | None], bytes]


@contextmanager
def _connection(context: SSL.Context, host: str, check: Callable[[], None]) -> Iterator[_Post]:
    """One socket and deadline, even for a multi-step receipt. Never retry a POST."""
    wire = h11.Connection(h11.CLIENT)
    check()
    deadline = time.monotonic() + REQUEST_TIMEOUT_S
    with (
        socket.create_connection((host, 443), timeout=REQUEST_TIMEOUT_S) as sock,
        selectors.DefaultSelector() as selector,
    ):
        sock.setblocking(False)
        selector.register(sock, selectors.EVENT_READ)
        conn = SSL.Connection(context, sock)
        conn.set_connect_state()
        conn.set_tlsext_host_name(host.encode("ascii"))

        def io(action: Callable[[], _T]) -> _T:
            while True:
                require(time.monotonic() < deadline)
                try:
                    return action()
                except SSL.WantReadError:
                    selector.modify(sock, selectors.EVENT_READ)
                except SSL.WantWriteError:
                    selector.modify(sock, selectors.EVENT_WRITE)
                require(bool(selector.select(deadline - time.monotonic())))

        io(conn.do_handshake)

        def idle(*, terminal: bool) -> None:
            # h11 only knows what was in the last read. Also reject a second
            # response queued separately in OpenSSL or on the socket. recv is
            # nonblocking; unlike pending(), it processes unread TLS records.
            require(not wire.trailing_data[0])
            try:
                conn.recv(1)
            except SSL.WantReadError:
                return
            except SSL.ZeroReturnError:
                require(terminal)
                return
            require(False)

        def post(path: str, data: bytes, phase: _Phase | None) -> bytes:
            headers = [
                ("Host", host),
                ("Content-Type", "application/json"),
                ("Cache-Control", "no-store"),
                ("Content-Length", str(len(data))),
            ]
            if phase is None:
                headers.append(("Connection", "close"))
            else:
                require(conn.get_protocol_version_name() == "TLSv1.3")
                headers.append(("X-Radient-Classification", phase))
            request = b"".join(
                wire.send(event) or b""
                for event in (
                    h11.Request(
                        method="POST", target="/v1/bridge-delivery/" + path, headers=headers
                    ),
                    h11.Data(data=data),
                    h11.EndOfMessage(),
                )
            )
            check()
            sent = 0
            while sent < len(request):
                if phase is not None:
                    idle(terminal=False)
                chunk = request[sent:]
                size = io(lambda: conn.send(chunk))
                require(size > 0)
                sent += size
            result = _response(
                wire, lambda: io(lambda: conn.recv(MAX_RESOLVE_RESPONSE_BYTES)), phase
            )
            check()
            if phase is not None:
                terminal = phase == "ack-v1" or (phase == "deliver-v1" and result == _COMMITTED)
                idle(terminal=terminal)
                if not terminal:
                    # A close after delivery or readiness cannot be repaired by
                    # reconnecting, even with the very same registered leaf.
                    wire.start_next_cycle()
            require(time.monotonic() < deadline)
            return result

        yield post


def _response(wire: h11.Connection, read: Callable[[], bytes], phase: _Phase | None) -> bytes:
    response = bytearray()
    received = False
    framed = 0
    while True:
        event = wire.next_event()
        if event is h11.NEED_DATA:
            buf = read()
            require(bool(buf))
            if phase is not None:
                # Include framing in the existing Inbox budget. A chunked peer
                # must not buy unlimited extensions using an empty payload.
                framed += len(buf)
                require(framed <= MAX_RESOLVE_RESPONSE_BYTES)
            wire.receive_data(buf)
        elif isinstance(event, h11.Response):
            headers = list(event.headers)
            require(event.status_code == 200 and not received)
            require([v for k, v in headers if k == b"content-type"] == [b"application/json"])
            require([v for k, v in headers if k == b"cache-control"] == [b"no-store"])
            require(not any(k == b"content-encoding" for k, _ in headers))
            if phase is not None:
                require(event.http_version == b"1.1")
                require(
                    sum(k in {b"content-length", b"transfer-encoding"} for k, _ in headers) == 1
                )
                require(not any(k in {b"upgrade", b"trailer"} for k, _ in headers))
            received = True
        elif isinstance(event, h11.Data):
            response.extend(event.data)
            require(len(response) <= MAX_RESOLVE_RESPONSE_BYTES)
        elif isinstance(event, h11.EndOfMessage):
            require(received and not event.headers)
            return bytes(response)
        else:
            require(False)


_COMMITTED = b'{"ok":true,"committed":true}'


def issue(
    trust: PrivateTrust,
    verb: Literal["challenge", "enroll"],
    data: bytes,
    check: Callable[[], None],
) -> bytes:
    with _connection(_context(_ISSUER, trust.issuer_leaf), _ISSUER, check) as post:
        return post("device/" + verb, data, None)


class ScreenChannel:
    """Only a fresh, issuer-signed clientAuth leaf matching this in-memory key."""

    def __init__(self, trust: PrivateTrust, key: Ed25519PrivateKey, der: bytes, expires_at: int):
        ca = x509.load_der_x509_certificate(trust.device_ca)
        leaf = x509.load_der_x509_certificate(der)
        leaf.verify_directly_issued_by(ca)
        now = time.time()
        require(
            ca.not_valid_before_utc.timestamp()
            <= now
            < expires_at
            <= ca.not_valid_after_utc.timestamp()
        )
        require(
            leaf.not_valid_before_utc.timestamp() <= now
            and leaf.not_valid_after_utc.timestamp() == expires_at
        )
        require(expires_at - leaf.not_valid_before_utc.timestamp() <= 300)
        require(
            ca.extensions.get_extension_for_class(x509.BasicConstraints).value
            == x509.BasicConstraints(True, 0)
        )
        require(ca.extensions.get_extension_for_class(x509.KeyUsage).value.key_cert_sign)
        require(
            leaf.extensions.get_extension_for_class(x509.KeyUsage).value
            == x509.KeyUsage(True, False, False, False, False, False, False, False, False)
        )
        require(not leaf.extensions.get_extension_for_class(x509.BasicConstraints).value.ca)
        require(
            list(leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value)
            == [ExtendedKeyUsageOID.CLIENT_AUTH]
        )
        ctx = _context(_SCREEN, trust.screen_leaf)
        ctx.use_certificate(leaf)
        # stdlib load_cert_chain requires a key file. Never write a TLS key,
        # or return one to the connector, store, session or enrollment service.
        ctx.use_privatekey(key)
        ctx.check_privatekey()
        self._context = ctx
        self.leaf_digest = digest(der).hex()
        self.expires_at = expires_at

    def deliver(
        self,
        lookup: bytes,
        pill: bytes,
        acknowledge: Callable[[bytes], bytes],
        check: Callable[[], None],
    ) -> None:
        """Only the protected screen host can attest a prior exact commit."""

        def live() -> None:
            check()
            require(time.time() < self.expires_at)

        with _connection(self._context, _SCREEN, live) as post:
            result = post("screen/fetch", lookup, "deliver-v1")
            if result == _COMMITTED:
                return
            require(result == b'{"ok":true,"pill":' + pill + b"}")
            # Readiness is a post-EOM observation, not a pipelined request.
            ready = post("screen/fetch", b"{}", "ready-v1")
            receipt = acknowledge(ready)
            require(post("screen/fetch", receipt, "ack-v1") == b'{"ok":true}')

    def post(
        self, verb: Literal["fetch", "return"], data: bytes, check: Callable[[], None]
    ) -> bytes:
        def live() -> None:
            check()
            require(time.time() < self.expires_at)

        with _connection(self._context, _SCREEN, live) as post:
            return post("screen/" + verb, data, None)
