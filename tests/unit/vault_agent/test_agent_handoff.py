"""The shared signed handoff vector and the real one-shot loopback HTTP path."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.serialization import load_der_public_key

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


@pytest.mark.parametrize("empty", [False, True])
def test_real_loopback_accepts_one_bound_sync_receipt(config_dir: Path, empty: bool) -> None:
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
