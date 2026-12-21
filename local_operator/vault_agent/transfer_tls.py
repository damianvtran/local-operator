"""Private Transfer Inbox HTTPS. No app transport, proxy, cookies or redirect path."""

from __future__ import annotations

import selectors
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal, TypeVar

import h11
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.x509.oid import ExtendedKeyUsageOID
from OpenSSL import SSL, crypto

from local_operator.team_bridge.client import REQUEST_TIMEOUT_S

from .transfer_wire import require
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


def _post(
    context: SSL.Context, host: str, path: str, data: bytes, check: Callable[[], None]
) -> bytes:
    """One bounded request, one verified connection. Never automatically replay a POST."""
    wire = h11.Connection(h11.CLIENT)
    headers = [
        ("Host", host),
        ("Content-Type", "application/json"),
        ("Cache-Control", "no-store"),
        ("Content-Length", str(len(data))),
        ("Connection", "close"),
    ]
    request = b"".join(
        wire.send(event) or b""
        for event in (
            h11.Request(method="POST", target="/v1/bridge-delivery/" + path, headers=headers),
            h11.Data(data=data),
            h11.EndOfMessage(),
        )
    )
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
        check()
        sent = 0
        while sent < len(request):
            chunk = request[sent:]
            size = io(lambda: conn.send(chunk))
            require(size > 0)
            sent += size
        response = bytearray()
        received = False
        while True:
            event = wire.next_event()
            if event is h11.NEED_DATA:
                buf = io(lambda: conn.recv(MAX_RESOLVE_RESPONSE_BYTES))
                require(bool(buf))
                wire.receive_data(buf)
            elif isinstance(event, h11.Response):
                headers_in = list(event.headers)
                require(event.status_code == 200 and not received)
                require([v for k, v in headers_in if k == b"content-type"] == [b"application/json"])
                require([v for k, v in headers_in if k == b"cache-control"] == [b"no-store"])
                require(not any(k == b"content-encoding" for k, _ in headers_in))
                received = True
            elif isinstance(event, h11.Data):
                response.extend(event.data)
                require(len(response) <= MAX_RESOLVE_RESPONSE_BYTES)
            elif isinstance(event, h11.EndOfMessage):
                require(received and not event.headers)
                check()
                return bytes(response)
            else:
                require(False)


def issue(
    trust: PrivateTrust,
    verb: Literal["challenge", "enroll"],
    data: bytes,
    check: Callable[[], None],
) -> bytes:
    return _post(_context(_ISSUER, trust.issuer_leaf), _ISSUER, "device/" + verb, data, check)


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
        self.expires_at = expires_at

    def post(
        self, verb: Literal["fetch", "return"], data: bytes, check: Callable[[], None]
    ) -> bytes:
        def live() -> None:
            check()
            require(time.time() < self.expires_at)

        return _post(self._context, _SCREEN, "screen/" + verb, data, live)
