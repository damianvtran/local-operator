"""The shared signed handoff vector and the real one-shot loopback HTTP path."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.serialization import load_der_public_key

from local_operator.i18n import text
from local_operator.vault_agent import crypto, eligibility, handoff, keys

from ._v21_harness import DLG_V2, EID_V2, TENANT_V2, VAULT_V2, FixtureAuthority


def test_signed_request_matches_shared_console_vector() -> None:
    vector = json.loads(
        (Path(__file__).parent / "fixtures" / "vault-agent-handoff-v1.json").read_text()
    )
    request = vector["request"]
    signed = handoff.signed_intent_bytes(request)
    assert signed.decode("ascii") == vector["signed_ascii"]
    seed = FixtureAuthority().dev_seed
    assert keys.sign_proof(seed, signed) == request["sig"]
    assert keys.fingerprint_for_seed(seed) == vector["fingerprint"]


def seal(request, grants, *, payload_fields=None, header_fields=None):
    """Synthetic Console receipt using the JOSE compact encoding independently."""
    protected = crypto.b64url_encode(
        json.dumps(
            {
                "alg": "RSA-OAEP-256",
                "enc": "A256GCM",
                "typ": "radient-vault-agent-grant-handoff+jwe",
                **(header_fields or {}),
            },
            separators=(",", ":"),
        ).encode()
    )
    pub = load_der_public_key(crypto.b64url_decode_strict(request["recipient_spki"]))
    assert isinstance(pub, rsa.RSAPublicKey)
    cek, iv = os.urandom(32), os.urandom(12)
    wrapped = pub.encrypt(
        cek, padding.OAEP(mgf=padding.MGF1(SHA256()), algorithm=SHA256(), label=None)
    )
    raw = json.dumps(
        {
            "v": 1,
            **{key: request[key] for key in ("mode", "tenant", "eid", "ae", "tm_inc", "state")},
            "grants": grants,
            **(payload_fields or {}),
        },
        separators=(",", ":"),
    ).encode()
    encrypted = AESGCM(cek).encrypt(iv, raw, protected.encode("ascii"))
    return ".".join(
        [protected, *map(crypto.b64url_encode, (wrapped, iv, encrypted[:-16], encrypted[-16:]))]
    )


@pytest.fixture
def sync_context() -> tuple[eligibility.Gate, bytes]:
    seed = FixtureAuthority().dev_seed
    gate = eligibility.Gate(
        TENANT_V2,
        EID_V2,
        "Acme",
        generation=2,
        ae=2,
        tm_inc=3,
        key_fingerprint=keys.fingerprint_for_seed(seed),
    )
    return gate, seed


def _get_callback_page(sync_context: tuple[eligibility.Gate, bytes]) -> httpx.Response:
    gate, seed = sync_context
    with handoff.AgentHandoff(gate, seed, mode="sync", timeout=30) as transfer:
        request = json.loads(crypto.b64url_decode_strict(transfer.fragment.split("=", 1)[1]))
        with httpx.Client(trust_env=False) as client:
            return client.get(f"http://127.0.0.1:{request['port']}/radient-vault/agent-connect")


@pytest.fixture
def callback_page(sync_context: tuple[eligibility.Gate, bytes]) -> httpx.Response:
    page = _get_callback_page(sync_context)
    assert page.status_code == 200
    return page


def test_callback_serves_radient_auth_markup(callback_page: httpx.Response) -> None:
    page = callback_page.text
    mark = re.search(r'<img\b[^>]*src="data:image/png;base64,([A-Za-z0-9+/=]+)"[^>]*>', page)
    assert mark is not None
    assert 'alt=""' in mark[0]
    assert 'width="24"' in mark[0] and 'height="24"' in mark[0]
    png = base64.b64decode(mark[1], validate=True)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert png[16:24] == b"\0\0\0H\0\0\0H"  # 72 × 72 source for the 24px mark
    assert hashlib.sha256(png).hexdigest() == (
        "80707e247ffc8486440a2b276a6b040eff888d301ca03f68001e43ead0ba8cd6"
    )
    assert "<h1>Sync approved Vault access</h1>" in page
    for container, variant, message in (
        (
            'output id="receipt-status" role="status" aria-atomic="true"',
            "pending",
            "Waiting for approved access to be sent to Local Operator…",
        ),
        ('template id="sync-received"', "success", "Access was sent to Local Operator."),
        ('template id="sync-empty"', "empty", "No approved access was synced."),
        ('template id="sync-failed"', "error", "Access wasn’t sent to Local Operator."),
    ):
        _, opening, state = page.partition(f"<{container}>")
        assert opening, container
        state = state.split(f"</{container.split()[0]}>", 1)[0]
        assert f'class="readout readout--{variant}"' in state
        assert re.search(r'<svg\b[^>]*aria-hidden="true"', state)
        assert message in state


def test_callback_serves_canonical_auth_styles(callback_page: httpx.Response) -> None:
    style = re.search(rb"<style>(.*?)</style>", callback_page.content, re.DOTALL)
    assert style is not None
    css = style[1]
    for token in (b"#090d13", b"400px", b"text-align: start", b"margin-inline: auto"):
        assert token in css
    for token in (b"#112418", b"#29200d", b"#321614"):
        assert token in css
    assert b"@import" not in css and b"url(" not in css


def test_callback_allows_only_exact_inline_assets(callback_page: httpx.Response) -> None:
    headers, body = callback_page.headers, callback_page.content
    assert headers["cache-control"] == "no-store"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["content-type"] == "text/html; charset=utf-8"
    (script,) = re.findall(rb"<script>(.*?)</script>", body, re.DOTALL)
    script_hash = hashlib.sha256(script)
    # Base 572dd8bf81: includes the fragment scrub, same-origin POST and state dispatch.
    assert script_hash.hexdigest() == (
        "7ce17c598dd6e5395398569b6b3382d9e9c31b40e810b0c657c5c8bcc9d0d3df"
    )
    styles = re.findall(rb"<style>(.*?)</style>", body, re.DOTALL)
    assert len(styles) == 1
    style_hash = base64.b64encode(hashlib.sha256(styles[0]).digest()).decode("ascii")
    script_digest = base64.b64encode(script_hash.digest()).decode("ascii")
    assert {directive.strip() for directive in headers["content-security-policy"].split(";")} == {
        "default-src 'none'",
        f"script-src 'sha256-{script_digest}'",
        f"style-src 'sha256-{style_hash}'",
        "img-src data:",
        "connect-src 'self'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
        "form-action 'none'",
    }


def test_callback_preserves_rtl_and_ltr_command(
    config_dir: Path, sync_context: tuple[eligibility.Gate, bytes]
) -> None:
    previous = text.active_locale()
    try:
        text.set_active_locale("ur")
        page = _get_callback_page(sync_context)
    finally:
        text.set_active_locale(previous)
    assert page.status_code == 200
    assert '<html lang="ur" dir="rtl">' in page.text
    assert "کوئی منظور شدہ رسائی سنک نہیں ہوئی۔" in page.text
    assert page.text.count('<code dir="ltr">lop vault connect --sync</code>') == 2
    command_style = re.search(r"\bcode\s*\{([^}]+)\}", page.text)
    assert command_style is not None
    assert {"display: inline-block", "max-inline-size: 100%", "overflow-wrap: anywhere"} <= {
        declaration.strip() for declaration in command_style[1].split(";")
    }


@pytest.mark.parametrize("empty", [False, True])
def test_real_loopback_accepts_one_bound_sync_receipt(
    config_dir: Path, empty: bool, sync_context: tuple[eligibility.Gate, bytes]
) -> None:
    gate, seed = sync_context
    # An unpublished grant-creating intent must not be accepted as a native mode.
    with pytest.raises(ValueError):
        handoff.AgentHandoff(gate, seed, mode="connect", timeout=30)  # type: ignore[arg-type]
    with handoff.AgentHandoff(gate, seed, mode="sync", timeout=30) as transfer:
        request = json.loads(crypto.b64url_decode_strict(transfer.fragment.split("=", 1)[1]))
        assert request["mode"] == "sync"
        now = int(time.time())
        row = {
            "id": DLG_V2,
            "eid": EID_V2,
            "ae": 2,
            "tm_inc": 3,
            "fingerprint": gate.key_fingerprint,
            "vaults": [VAULT_V2],
            "write": True,
            "max_ttl": 600,
            "state": "active",
            "created_at": now - 60,
            "expires_at": now + 3600,
        }
        grants = [] if empty else [row]
        sealed = seal(request, grants)
        origin = f"http://127.0.0.1:{request['port']}"
        url = f"{origin}/radient-vault/agent-connect"
        headers = {"Origin": origin, "Content-Type": "application/jose"}
        with httpx.Client(trust_env=False) as client:
            page = client.get(url)
            assert page.status_code == 200
            assert page.headers["cache-control"] == "no-store"
            assert "connect-src 'self'" in page.headers["content-security-policy"]
            assert "history.replaceState" in page.text
            assert '<html lang="en"' in page.text
            assert '<meta name="viewport"' in page.text
            assert 'role="status"' in page.text
            assert "Access was sent to Local Operator." in page.text
            assert "No approved access was synced." in page.text
            assert "Access wasn’t sent to Local Operator." in page.text
            assert "<code" in page.text
            assert client.get(url, headers={"Host": "localhost"}).status_code == 400
            assert client.post(url + "?x=1", content=sealed, headers=headers).status_code == 400
            assert (
                client.post(
                    url,
                    content=sealed,
                    headers={**headers, "Origin": "https://console.example.test"},
                ).status_code
                == 400
            )
            assert client.post(url, content="x" * 32_769, headers=headers).status_code == 400
            wrong_state = seal(request, grants, payload_fields={"state": "a" * 43})
            assert client.post(url, content=wrong_state, headers=headers).status_code == 400
            wrong_header = seal(request, grants, header_fields={"zip": "DEF"})
            assert client.post(url, content=wrong_header, headers=headers).status_code == 400
            wrong_mode = seal(request, grants, payload_fields={"mode": "connect"})
            assert client.post(url, content=wrong_mode, headers=headers).status_code == 400
            assert client.post(url, content=sealed, headers=headers).status_code == (
                200 if empty else 204
            )
            assert client.post(url, content=sealed, headers=headers).status_code == 409
        accepted = transfer.wait()
        assert accepted is not None
        assert [g.delegation_id for g in accepted] == ([] if empty else [DLG_V2])
        assert not (eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME).exists()
    with httpx.Client(trust_env=False) as client, pytest.raises(httpx.ConnectError):
        client.get(url)
