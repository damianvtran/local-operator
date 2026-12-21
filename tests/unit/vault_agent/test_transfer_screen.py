"""Private device proof: independent issuer vector and real, synthetic TLS peers."""

from __future__ import annotations

import json
import socket
import ssl
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import h11
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.x509.oid import ExtendedKeyUsageOID as EKU

from local_operator.vault_agent import crypto
from local_operator.vault_agent import transfer_screen as screen
from local_operator.vault_agent import transfer_tls as tls
from local_operator.vault_agent.transfer_wire import (
    Party,
    TransferError,
    digest,
    signing_message,
)

from .test_transfer import B64, RAW, _key

TEAM = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
NONCE = "vdc_" + "d" * 32


def test_device_issuer_known_answer():
    # Frozen with agent-server's dedicated issuer. Synthetic keys, never credentials.
    device, ephemeral = _key(bytes([1]) * 32), _key(bytes([2]) * 32)
    actor = Party(
        TEAM,
        "b" * 64,
        3,
        "vid_" + "c" * 32,
        digest(device.public_key().public_bytes_raw()),
        4,
        5,
        6,
        7,
        "acct_1",
        "bep_1",
    )
    body = screen._enrollment_body(
        "deployment-test",
        actor,
        ephemeral.public_key().public_bytes_raw(),
        NONCE,
        1900000000,
        1900000060,
    )
    assert digest(body).hex() == "371097b1b45a94883e99ea2570417ebe0762b7b28c7693460ae5350f4613acc5"
    assert (
        digest(device.sign(signing_message("device-enroll", body))).hex()
        == "dccc0b5fb3cb73179b68b60529fd26a4ab7b2366052f3aa6a2e7980b47701ed3"
    )
    assert (
        digest(ephemeral.sign(signing_message("device-tls", body))).hex()
        == "ca266386b0aa7b4641fe70bf12492f459d7a480acb4027903180a3b48ef38315"
    )


def _cert(public, signer, *, parent=None, dns=None, seconds=300):
    subject = x509.Name(
        [
            x509.NameAttribute(
                x509.NameOID.COMMON_NAME,
                dns
                or (
                    "transfer-screen-device"
                    if parent
                    else "synthetic-" + digest(public.public_bytes_raw()).hex()[:16]
                ),
            )
        ]
    )
    now = datetime.now(UTC).replace(microsecond=0)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(parent.subject if parent else subject)
        .public_key(public)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + timedelta(seconds=seconds))
        .add_extension(
            x509.BasicConstraints(ca=parent is None, path_length=None if parent else 0),
            critical=True,
        )
    )
    builder = builder.add_extension(
        x509.KeyUsage(
            parent is not None, False, False, False, False, parent is None, False, False, False
        ),
        critical=True,
    )
    if parent:
        builder = builder.add_extension(
            x509.ExtendedKeyUsage([EKU.SERVER_AUTH if dns else EKU.CLIENT_AUTH]), critical=False
        )
    if dns:
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.DNSName(dns)]), critical=False
        )
    return builder.sign(signer, None)


def _ca():
    key = Ed25519PrivateKey.generate()
    return _cert(key.public_key(), key, seconds=600), key


@contextmanager
def _server(root, domain, ca, device_ca, respond):
    key = Ed25519PrivateKey.generate()
    leaf = _cert(key.public_key(), ca[1], parent=ca[0], dns=domain)
    # Only the synthetic server uses a PEM file. The receiver has no key file.
    pem = root / (domain + ".pem")
    pem.write_bytes(
        leaf.public_bytes(ser.Encoding.PEM)
        + key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption())
    )
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(pem)
    if device_ca:
        ctx.load_verify_locations(cadata=device_ca.public_bytes(ser.Encoding.DER))
        ctx.verify_mode = ssl.CERT_REQUIRED

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            assert self.request_version == "HTTP/1.1"
            assert self.connection.version() == "TLSv1.3"
            assert self.headers["Host"] == domain
            assert not self.headers.get("Authorization") and not self.headers.get("Cookie")
            assert self.headers["Cache-Control"] == "no-store"
            assert self.headers["Content-Type"] == "application/json"
            data = self.rfile.read(int(self.headers["Content-Length"]))
            assert json.dumps(json.loads(data), separators=(",", ":")).encode() == data
            response = respond(
                self.path, json.loads(data), self.connection.getpeercert(binary_form=True), self
            )
            if response is None:  # Fault injection wrote an incomplete or unsolicited frame.
                return
            status, result = response
            raw = json.dumps(result, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield ("127.0.0.1", server.server_port), leaf.public_bytes(ser.Encoding.DER)
        finally:
            server.shutdown()
            thread.join()


def test_private_enrollment_and_mtls(tmp_path, monkeypatch):
    device = Ed25519PrivateKey.generate()
    device_pk = device.public_key().public_bytes_raw()
    actor = Party(
        TEAM, "b" * 64, 3, "vid_" + "c" * 32, digest(device_pk), 4, 5, 6, 7, "acct_1", "bep_1"
    )
    issuer_ca, screen_ca, device_ca = _ca(), _ca(), _ca()
    calls = []
    leaves = []
    now = int(time.time())
    challenge = dict(nonce=NONCE, issued_at=now, expires_at=now + 60)
    fault = ""

    def reply(path, data, peer, handler):
        assert "X-Radient-Classification" not in handler.headers
        calls.append(path)
        if path.startswith("/v1/bridge-delivery/device/"):
            assert peer is None
            assert data["team"] == TEAM and data["device_id"] == actor.device_id
            public = RAW(data["tls_public_key"])
            assert len(public) == 32 and public != device_pk
            if path.endswith("/challenge"):
                assert list(data) == ["team", "device_id", "tls_public_key"]
                if fault == "redirect":
                    return 307, dict(ok=True, **challenge)
                if fault == "stale":
                    return 200, dict(ok=True, nonce=NONCE, issued_at=now - 60, expires_at=now)
                return 200, dict(ok=True, **challenge)
            assert path.endswith("/enroll") and list(data) == [
                "team",
                "device_id",
                "tls_public_key",
                *challenge,
                "device_signature",
                "tls_signature",
            ]
            body = screen._enrollment_body(trust.deployment, actor, public, NONCE, now, now + 60)
            assert crypto.verify_ed25519_strict(
                device_pk, signing_message("device-enroll", body), RAW(data["device_signature"])
            )
            assert crypto.verify_ed25519_strict(
                public, signing_message("device-tls", body), RAW(data["tls_signature"])
            )
            key = ed25519.Ed25519PublicKey.from_public_bytes(public)
            leaf = _cert(
                key if fault != "substitute" else device.public_key(),
                device_ca[1],
                parent=device_ca[0],
            )
            leaves.append(leaf.public_bytes(ser.Encoding.DER))
            return 200, dict(
                ok=True,
                certificate=B64(leaves[-1]),
                expires_at=int(leaf.not_valid_after_utc.timestamp()),
            )
        assert peer == leaves[-1] and data == {"team": TEAM}
        return 200, {"ok": True}

    connect = socket.create_connection
    with (
        _server(tmp_path, "transfer-device.radienthq.com", issuer_ca, None, reply) as issuer,
        _server(
            tmp_path, "transfer-screen.radienthq.com", screen_ca, device_ca[0], reply
        ) as receiver,
    ):
        trust = tls.PrivateTrust(
            "deployment-test", issuer[1], receiver[1], device_ca[0].public_bytes(ser.Encoding.DER)
        )
        targets = {
            ("transfer-device.radienthq.com", 443): issuer[0],
            ("transfer-screen.radienthq.com", 443): receiver[0],
        }
        monkeypatch.setattr(
            socket, "create_connection", lambda addr, **kw: connect(targets[addr], **kw)
        )

        def enroll():
            return screen._enroll(trust, actor, device_pk, device.sign, lambda: None)

        data = json.dumps({"team": TEAM}, separators=(",", ":")).encode()
        channel = enroll()
        assert channel.post("fetch", data, lambda: None) == b'{"ok":true}'
        assert channel.post("return", data, lambda: None) == b'{"ok":true}'
        assert calls == [
            "/v1/bridge-delivery/" + suffix
            for suffix in ("device/challenge", "device/enroll", "screen/fetch", "screen/return")
        ]
        enroll()
        assert len(leaves) == 2 and leaves[0] != leaves[1]
        for fault in ("redirect", "stale", "substitute"):
            calls.clear()
            with pytest.raises((tls.SSL.Error, TransferError)):
                enroll()
            assert len(calls) == (2 if fault == "substitute" else 1)
        calls.clear()
        targets[("transfer-device.radienthq.com", 443)] = receiver[0]
        with pytest.raises(tls.SSL.Error):
            enroll()
        assert not calls


def test_receipt_requires_one_ordered_framed_connection(tmp_path, monkeypatch):
    service, device_ca = _ca(), _ca()
    device = Ed25519PrivateKey.generate()
    client = _cert(device.public_key(), device_ca[1], parent=device_ca[0])
    der = client.public_bytes(ser.Encoding.DER)
    phases = ["deliver-v1", "ready-v1", "ack-v1"]
    replies = [b'{"ok":true,"pill":{}}', b"{}", b'{"ok":true}']
    seen, signed = [], []
    frame = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store\r\n"

    def respond(path, data, peer, handler):
        assert peer == der and path == "/v1/bridge-delivery/screen/fetch"
        [phase] = handler.headers.get_all("X-Radient-Classification")
        seen.append(phase)
        step = phases.index(phase)
        if step < stop:
            return 200, json.loads(replies[step])
        handler.close_connection = True
        handler.wfile.write(bad)

    def acknowledge(ready):
        signed.append(ready)
        return b"{}"

    connect = socket.create_connection
    with _server(tmp_path, tls._SCREEN, service, device_ca[0], respond) as server:
        pins = tls.PrivateTrust(
            "synthetic", b"", server[1], device_ca[0].public_bytes(ser.Encoding.DER)
        )
        channel = tls.ScreenChannel(pins, device, der, int(client.not_valid_after_utc.timestamp()))
        targets = {(tls._SCREEN, 443): server[0]}
        monkeypatch.setattr(
            socket, "create_connection", lambda addr, **kw: connect(targets[addr], **kw)
        )
        for stop, body in enumerate(replies):
            size = str(len(body)).encode()
            packet = frame + b"Content-Length: " + size + b"\r\n\r\n" + body
            for bad in (
                packet[:-1],
                packet + b"HTTP/1.1 200 OK\r\n",
                b"HTTP/1.1 100 Continue\r\n\r\n" + packet,
                packet.replace(b"200 OK", b"403 Denied"),
                packet.replace(b"no-store", b"public"),
                packet.replace(b"application/json", b"text/plain"),
                packet.replace(b"HTTP/1.1", b"HTTP/1.0"),
                frame
                + b"Transfer-Encoding: chunked\r\n\r\n"
                + b"%x\r\n" % len(body)
                + body
                + b"\r\n",
                frame + b"Content-Length: 32769\r\n\r\n" + b"x" * 32769,
                *(
                    [packet.replace(b"Content-Length", b"Connection: close\r\nContent-Length")]
                    if stop < 2
                    else []
                ),
            ):
                seen.clear()
                signed.clear()
                with pytest.raises((TransferError, tls.SSL.Error, h11.ProtocolError)):
                    channel.deliver(b"{}", b"{}", acknowledge, lambda: None)
                assert seen == phases[: stop + 1]
                assert signed == ([b"{}"] if stop == 2 else [])
