"""One-shot native Vault grant pickup. The receipt is a selector, never authority."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import html
import http.server
import json
import os
import re
import threading
import time
from collections.abc import Mapping
from typing import Any, Literal

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256

from local_operator.i18n.keys import cli_vault as _v
from local_operator.i18n.resolve import locale_direction
from local_operator.i18n.text import active_locale, tr
from local_operator.vault_agent import _handoff_brand, crypto, eligibility, keys
from local_operator.vault_agent.enroll import _LoopbackHTTPServer

DOMAIN = "radient-vault-agent-handoff-v1"
HOST = "127.0.0.1"
CALLBACK_PATH = "/radient-vault/agent-connect"
MAX_INTENT_SECONDS = 600  # The existing interactive approval window; also verified by Console.
# 16 rows with 16 28-byte vault refs each fit well below this Vault wire budget after base64url.
MAX_RECEIPT_BYTES = 32_768
RSA_BITS = 3072
Mode = Literal["sync"]
SYNC_COMMAND = "lop vault connect --sync"
_CONTEXT = ("mode", "tenant", "eid", "ae", "tm_inc")
_SIGNED_FIELDS = (*_CONTEXT, "port", "state", "expires_at", "recipient_spki")
_JWE_HEADER = {
    "alg": "RSA-OAEP-256",
    "enc": "A256GCM",
    "typ": "radient-vault-agent-grant-handoff+jwe",
}
_TENANT = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_JS_SAFE_INT = (1 << 53) - 1
_render = tr("cli.vault")

# A navigation, not a cross-origin fetch or form. The fragment never reaches the
# HTTP server as part of the request URL; strip it before the local POST, even on error.
_CALLBACK_JS = f"""(async () => {{
  const fragment = location.hash;
  history.replaceState(null, '', '{CALLBACK_PATH}');
  const prefix = '#vault_agent_receipt=';
  const opaque = fragment.startsWith(prefix) ? fragment.slice(prefix.length) : '';
  const status = document.getElementById('receipt-status');
  const show = (id) => status.replaceChildren(document.getElementById(id).content.cloneNode(true));
  try {{
    if (opaque.length > {MAX_RECEIPT_BYTES} || !/^[A-Za-z0-9_.-]+$/.test(opaque)) throw new Error();
    const receipt = await fetch('{CALLBACK_PATH}', {{
      method: 'POST', body: opaque, credentials: 'omit', cache: 'no-store', redirect: 'error',
      headers: {{'Content-Type': 'application/jose'}},
    }});
    if (receipt.status === 204) show('sync-received');
    else if (receipt.status === 200) show('sync-empty');
    else throw new Error();
  }} catch {{ show('sync-failed'); }}
}})();"""
_SCRIPT_HASH = base64.b64encode(hashlib.sha256(_CALLBACK_JS.encode()).digest()).decode("ascii")
# Only these stylesheet bytes and the embedded image need permission; keep the
# rest of the receipt page isolated from both remote and local asset requests.
_STYLE_HASH = base64.b64encode(hashlib.sha256(_handoff_brand.CSS.encode()).digest()).decode("ascii")
_CSP = (
    f"default-src 'none'; script-src 'sha256-{_SCRIPT_HASH}'; connect-src 'self'; "
    f"style-src 'sha256-{_STYLE_HASH}'; img-src data:; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
)

_STATUS_PATHS = {
    "pending": "M12 7v5l3 2",
    "success": "m8 12 2.5 2.5 5.5-5.5",
    "empty": "M8 12h8",
    "error": "M12 8v4m0 4h.01",
}


def _readout(state: Literal["pending", "success", "empty", "error"], message_html: str) -> str:
    # Shapes reinforce the state without relying on colour; only the already
    # escaped locale message is announced when the script swaps the readout.
    return (
        f'<span class="readout readout--{state}">'
        '<svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true" focusable="false" '
        'fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        f'<circle cx="12" cy="12" r="9"/><path d="{_STATUS_PATHS[state]}"/></svg>'
        f"<span>{message_html}</span></span>"
    )


def _page() -> bytes:
    # Messages stay out of the fixed hashed script. The command is a technical
    # placeholder, rendered as a code element even when its position varies by locale.
    locale = active_locale()
    title = html.escape(_render(_v.sync_title()))
    waiting = html.escape(_render(_v.sync_receiving()))
    received = html.escape(_render(_v.sync_received()))
    command = f'<code dir="ltr">{SYNC_COMMAND}</code>'
    empty = command.join(
        html.escape(part)
        for part in _render(_v.sync_empty(command=SYNC_COMMAND)).split(SYNC_COMMAND)
    )
    failed = command.join(
        html.escape(part)
        for part in _render(_v.sync_receiver_failed(command=SYNC_COMMAND)).split(SYNC_COMMAND)
    )
    return (
        f'<!doctype html><html lang="{html.escape(locale)}" dir="{locale_direction(locale)}">'
        '<head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title><style>{_handoff_brand.CSS}</style></head><body><main>"
        f'<img src="{_handoff_brand.MARK_URI}" alt="" width="24" height="24">'
        f"<h1>{title}</h1>"
        '<output id="receipt-status" role="status" aria-atomic="true">'
        f'{_readout("pending", waiting)}</output>'
        f'<template id="sync-received">{_readout("success", received)}</template>'
        f'<template id="sync-empty">{_readout("empty", empty)}</template>'
        f'<template id="sync-failed">{_readout("error", failed)}</template>'
        f"</main><script>{_CALLBACK_JS}</script></body></html>"
    ).encode("utf-8")


def _compact_json(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode(
        "ascii"
    )


def signed_intent_bytes(request: Mapping[str, Any]) -> bytes:
    """Fixed ASCII array shared with Console; never sign an object or the URL."""
    return _compact_json([DOMAIN, *(request[field] for field in _SIGNED_FIELDS)])


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate receipt field")
        result[key] = value
    return result


def _decrypt(key: rsa.RSAPrivateKey, compact: bytes) -> Any:
    parts = compact.decode("ascii").split(".")
    if len(parts) != 5:
        raise ValueError("invalid compact JWE")
    protected, wrapped, iv, ciphertext, tag = (crypto.b64url_decode_strict(p) for p in parts)
    if (
        len(wrapped) != RSA_BITS // 8
        or len(iv) != 12
        or len(tag) != 16
        or json.loads(protected.decode("utf-8"), object_pairs_hook=_object) != _JWE_HEADER
    ):
        raise ValueError("invalid compact JWE")
    cek = key.decrypt(
        wrapped, padding.OAEP(mgf=padding.MGF1(SHA256()), algorithm=SHA256(), label=None)
    )
    if len(cek) != 32:
        raise ValueError("invalid content key")
    plaintext = AESGCM(cek).decrypt(iv, ciphertext + tag, parts[0].encode("ascii"))
    return json.loads(plaintext.decode("utf-8"), object_pairs_hook=_object)


class AgentHandoff:
    """Ephemeral CLI-owned key, bound socket and pending nonce, scoped to one command."""

    def __init__(self, gate: eligibility.Gate, seed: bytes, *, mode: Mode, timeout: int) -> None:
        if (
            not gate.is_gen2
            or gate.generation != 2
            or not _TENANT.fullmatch(gate.tenant_id)
            or gate.tenant_id == "00000000-0000-0000-0000-000000000000"
            or not 1 <= gate.ae <= _JS_SAFE_INT
            or not 0 <= gate.tm_inc <= _JS_SAFE_INT
            or keys.fingerprint_for_seed(seed) != gate.key_fingerprint
            or mode != "sync"
            or timeout <= 0
        ):
            raise ValueError("invalid native handoff context")
        self._gate = gate
        self._timeout = min(timeout, MAX_INTENT_SECONDS)
        self._private: rsa.RSAPrivateKey | None = rsa.generate_private_key(
            public_exponent=65537, key_size=RSA_BITS
        )
        spki = self._private.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._result: list[eligibility.Grant] | None = None
        self._server = _LoopbackHTTPServer((HOST, 0), self._handler())
        # A partly sent HTTP request cannot outlive the command's listening window.
        self._server.daemon_threads = True
        self._server.block_on_close = False
        self._host = f"{HOST}:{self._server.server_port}"
        self._origin = f"http://{self._host}"
        self._expires_at = int(time.time()) + self._timeout
        self._deadline = time.monotonic() + self._timeout
        self._pending = {
            "mode": mode,
            "tenant": gate.tenant_id,
            "eid": gate.endpoint_id,
            "ae": gate.ae,
            "tm_inc": gate.tm_inc,
            "state": crypto.b64url_encode(os.urandom(32)),
        }
        request = {
            **self._pending,
            "port": self._server.server_port,
            "expires_at": self._expires_at,
            "recipient_spki": crypto.b64url_encode(spki),
            "pk": crypto.b64url_encode(keys.public_key_from_seed(seed)),
        }
        request["sig"] = keys.sign_proof(seed, signed_intent_bytes(request))
        self.fragment = "#vault_agent_handoff=" + crypto.b64url_encode(_compact_json(request))
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )

    def __enter__(self) -> AgentHandoff:
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        with self._lock:
            self._private = None
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def _remaining(self) -> float:
        # A wall-clock correction must not lengthen the listening window.
        return min(self._expires_at - time.time(), self._deadline - time.monotonic())

    def wait(self) -> list[eligibility.Grant] | None:
        """None means no context-matching, well-formed handoff arrived before expiry."""
        self._event.wait(timeout=max(0, self._remaining()))
        with self._lock:
            return self._result

    def _accept(self, compact: bytes) -> int:
        with self._lock:
            if self._result is not None:
                return 409
            now = time.time()
            if self._private is None or self._remaining() <= 0:
                return 400
            try:
                receipt = _decrypt(self._private, compact)
                expected = {"v": 1, **self._pending}
                if (
                    not isinstance(receipt, dict)
                    or receipt.keys() != expected.keys() | {"grants"}
                    or any(
                        type(receipt[k]) is not type(v) or receipt[k] != v
                        for k, v in expected.items()
                    )
                ):
                    return 400
                result = eligibility.decode_native_grants(
                    receipt["grants"], gate=self._gate, now=now
                )
            except (InvalidTag, ValueError, OverflowError, RecursionError):
                # Do not distinguish unwrap, tag, nonce or metadata failures to the sender.
                return 400
            self._result = result
            self._private = None
            # A valid empty snapshot completes the transport but conveys no access.
            return 204 if result else 200

    def _handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def setup(self) -> None:
                super().setup()
                self.connection.settimeout(max(0.1, parent._remaining()))

            def log_message(self, format: str, *args: Any) -> None:
                # Never log a request URL, headers, payload, or error body.
                pass

            def _correct_destination(self) -> bool:
                return (
                    self.path == CALLBACK_PATH
                    and self.requestline.split()[1:2] == [CALLBACK_PATH]
                    and self.headers.get_all("Host") == [parent._host]
                )

            def _reply(self, status: int, body: bytes = b"") -> None:
                with contextlib.suppress(OSError):
                    self.send_response(status)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Content-Security-Policy", _CSP)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def do_GET(self) -> None:
                if not self._correct_destination() or parent._remaining() <= 0:
                    self._reply(400)
                    return
                self._reply(200, _page())

            def do_POST(self) -> None:
                lengths = self.headers.get_all("Content-Length", [])
                if (
                    not self._correct_destination()
                    or self.headers.get_all("Origin") != [parent._origin]
                    or self.headers.get_all("Content-Type") != ["application/jose"]
                    or self.headers.get_all("Transfer-Encoding") is not None
                    or len(lengths) != 1
                    or not re.fullmatch(r"[1-9][0-9]{0,4}", lengths[0])
                    or not 1 <= (length := int(lengths[0])) <= MAX_RECEIPT_BYTES
                ):
                    self._reply(400)
                    return
                try:
                    body = self.rfile.read(length)
                except OSError:
                    self._reply(400)
                    return
                status = parent._accept(body) if len(body) == length else 400
                self._reply(status)
                if status in (200, 204):
                    parent._event.set()

        return Handler
