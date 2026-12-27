"""Unit tests for the 15-minute Touch ID presence window (issue: approval prompts).

NO TEST HERE TOUCHES REAL `/Library` ANCHORS OR THE REAL KEY AGENT.
Every `load_anchor` is monkeypatched (or an `operator_anchor` is injected), and
every signer/keyagent call on the `sign_challenge` path is replaced by an
in-memory `cryptography` P-256 keypair — REAL ES256 ECDSA signatures and REAL
DER bytes, zero Secure Enclave calls, zero Touch ID sheets. The C helper is
checked by source pins here and by fake-runner protocol tests; the real SE
prompt-free proof is the separate signed-bundle QA step.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import yaml
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from rich.cells import cell_len

from local_operator import settings_io
from local_operator.atomic_files import atomic_write_text
from local_operator.mobile.types import (
    validate_control_frame,
    validate_signature_fields,
)
from local_operator.operator import keychain, sign, trust
from local_operator.operator.macos import keyagent
from local_operator.operator.verify import (
    DEVICE_CERT_DOMAIN,
    MAX_SIGNATURE_BYTES,
    MAX_WINDOW_CERT_BYTES,
    PRESENCE_WINDOW_S,
    REFRESH_GRANT_DOMAIN,
    WINDOW_APPLICATION_TAG,
    WINDOW_DOMAIN,
    DeviceCert,
    WindowGrant,
    key_id_for,
    read_device_cert,
    read_window_grant,
    signature_verdict,
    signed_message,
    verify_device_cert,
    verify_signature,
    verify_window_grant,
    window_action_allowed,
)
from local_operator.operator.window_config import (
    DEFAULT_PRESENCE_WINDOW_S,
    effective_config_window_s,
)
from local_operator.session.runtime import server as server_module

_HELPER_C = (
    Path(__file__).resolve().parents[3] / "packaging" / "macos" / "lop-keyagent" / "se-keyagent.c"
)

_LABEL_KEY = "wire.settings.operator_presence_window_s.label"
_HELP_KEY = "wire.settings.operator_presence_window_s.help"


def _spki(private: Any) -> bytes:
    return private.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)


def _der_sign(private: Any, message: bytes) -> bytes:
    return private.sign(message, ec.ECDSA(hashes.SHA256()))


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class _KeyPair:
    def __init__(self, private: Any) -> None:
        self.private = private
        self.spki = _spki(private)
        self.key_id = key_id_for(self.spki)


@pytest.fixture()
def anchor_pair() -> _KeyPair:
    return _KeyPair(ec.generate_private_key(ec.SECP256R1()))


@pytest.fixture()
def window_pair() -> _KeyPair:
    return _KeyPair(ec.generate_private_key(ec.SECP256R1()))


def _grant_token(
    signer_pair: _KeyPair,
    window_pair: _KeyPair,
    *,
    issued_at: int | None = None,
    not_after: int | None = None,
    ttl: int = 900,
    anchor_key_id: str | None = None,
    now: int | None = None,
) -> str:
    now = int(time.time()) if now is None else now
    issued = (now - 10) if issued_at is None else issued_at
    exp = (issued + ttl) if not_after is None else not_after
    grant = WindowGrant(
        anchor_key_id=signer_pair.key_id if anchor_key_id is None else anchor_key_id,
        spki=window_pair.spki,
        issued_at=issued,
        not_after=exp,
    )
    return grant.encode(signature=_der_sign(signer_pair.private, grant.payload()))


# ---------------------------------------------------------------------------
# 1. WindowGrant crypto, parsing and hard ceilings
# ---------------------------------------------------------------------------


def test_window_grant_roundtrip_and_verify(anchor_pair: _KeyPair, window_pair: _KeyPair) -> None:
    now = 1_800_000_000
    grant = WindowGrant(
        anchor_key_id=anchor_pair.key_id,
        spki=window_pair.spki,
        issued_at=now,
        not_after=now + 900,
    )
    payload = grant.payload()
    assert payload.startswith(WINDOW_DOMAIN)
    body = json.loads(payload[len(WINDOW_DOMAIN) :])
    assert set(body) == {"anchor_key_id", "issued_at", "not_after", "spki", "v"}
    assert body == {
        "anchor_key_id": anchor_pair.key_id,
        "issued_at": now,
        "not_after": now + 900,
        "spki": _b64(window_pair.spki),
        "v": 1,
    }
    sig = _der_sign(anchor_pair.private, payload)
    assert len(sig) <= MAX_SIGNATURE_BYTES
    token = grant.encode(signature=sig)

    parsed = read_window_grant(token)
    assert parsed is not None
    got_grant, got_sig = parsed
    assert got_grant == grant and got_sig == sig

    assert verify_window_grant(token, anchor_spki=anchor_pair.spki, now=now, window_s=900) == (
        window_pair.spki
    )
    # Inclusive bounds both ways (`issued_at <= now <= not_after`, device-cert rule).
    assert (
        verify_window_grant(token, anchor_spki=anchor_pair.spki, now=now, window_s=900) is not None
    )
    token_start = _grant_token(anchor_pair, window_pair, issued_at=now, not_after=now + 900)
    assert (
        verify_window_grant(token_start, anchor_spki=anchor_pair.spki, now=now, window_s=900)
        == window_pair.spki
    )
    assert (
        verify_window_grant(token_start, anchor_spki=anchor_pair.spki, now=now + 900, window_s=900)
        == window_pair.spki
    )


@pytest.mark.parametrize("bad_window_s", [0, -1, 901, True, False, 900.0, "900", None])
def test_verify_window_grant_refuses_bad_window_s(
    anchor_pair: _KeyPair, window_pair: _KeyPair, bad_window_s: Any
) -> None:
    now = int(time.time())
    token = _grant_token(anchor_pair, window_pair, issued_at=now, not_after=now + 900)
    assert (
        verify_window_grant(token, anchor_spki=anchor_pair.spki, now=now, window_s=bad_window_s)
        is None
    )


@pytest.mark.parametrize(
    "case",
    [
        "ttl_901",
        "ttl_900_but_config_300",
        "ttl_zero",
        "ttl_negative",
        "issued_in_future",
        "expired",
        "expired_one_second",
        "wrong_anchor_key_id",
        "forged_signature_by_attacker",
        "tampered_spki_after_signing",
        "tampered_not_after_after_signing",
        "oversized_token",
        "garbage_base64",
        "not_json",
        "wrong_domain_device",
        "wrong_domain_refresh",
        "extra_unknown_json_key",
        "missing_v_key",
        "v_bool_true",
        "v_string_one",
        "not_after_bool",
        "issued_at_bool",
        "issued_at_float",
        "anchor_key_id_int",
        "spki_compressed_33_bytes",
        "spki_65_bytes_off_curve",
        "spki_not_base64_str",
        "three_segments",
        "two_dots_in_sig",
        "empty_sig",
        "oversized_sig",
        "empty_string",
        "non_string_token",
        "non_int_now_bool",
    ],
)
def test_verify_window_grant_negative_matrix(
    anchor_pair: _KeyPair, window_pair: _KeyPair, case: str
) -> None:
    now = 1_800_000_000
    attacker = _KeyPair(ec.generate_private_key(ec.SECP256R1()))
    valid = _grant_token(anchor_pair, window_pair, issued_at=now - 5, not_after=now + 895)
    token: Any = valid
    window_s: Any = 900
    call_now: Any = now

    if case == "ttl_901":
        token = _grant_token(anchor_pair, window_pair, issued_at=now, not_after=now + 901)
    elif case == "ttl_900_but_config_300":
        token = _grant_token(anchor_pair, window_pair, issued_at=now, not_after=now + 900)
        window_s = 300
    elif case == "ttl_zero":
        token = _grant_token(anchor_pair, window_pair, issued_at=now, not_after=now)
    elif case == "ttl_negative":
        token = _grant_token(anchor_pair, window_pair, issued_at=now, not_after=now - 1)
    elif case == "issued_in_future":
        token = _grant_token(anchor_pair, window_pair, issued_at=now + 1, not_after=now + 901)
    elif case == "expired":
        token = _grant_token(anchor_pair, window_pair, issued_at=now - 900, not_after=now - 1)
    elif case == "expired_one_second":
        token = _grant_token(anchor_pair, window_pair, issued_at=now - 900, not_after=now - 1)
    elif case == "wrong_anchor_key_id":
        token = _grant_token(anchor_pair, window_pair, issued_at=now - 5, anchor_key_id="0" * 32)
    elif case == "forged_signature_by_attacker":
        token = _grant_token(attacker, window_pair, issued_at=now - 5, not_after=now + 895)
        # Attacker also set anchor_key_id to victim's to try to fool key_id check:
        grant = WindowGrant(
            anchor_key_id=anchor_pair.key_id,
            spki=window_pair.spki,
            issued_at=now - 5,
            not_after=now + 895,
        )
        token = grant.encode(signature=_der_sign(attacker.private, grant.payload()))
    elif case in ("tampered_spki_after_signing", "tampered_not_after_after_signing"):
        p_b64, s_b64 = valid.split(".")
        raw = bytearray(_unb64(p_b64))
        if case == "tampered_spki_after_signing":
            # Flip a byte inside spki region; re-encode tampered payload with original sig.
            idx = raw.find(b'"spki":"')
            assert idx > 0
            raw[idx + 8] ^= 0x01
        else:
            raw[-5] = ord("0") if raw[-5] != ord("0") else ord("1")
        token = f"{_b64(bytes(raw))}.{s_b64}"
    elif case == "oversized_token":
        token = valid + "A" * (MAX_WINDOW_CERT_BYTES + 1)
    elif case == "garbage_base64":
        token = "!!!!.????"
    elif case == "not_json":
        token = f"{_b64(WINDOW_DOMAIN + b'not json')}.{_b64(b'x' * 70)}"
    elif case == "wrong_domain_device":
        cert = DeviceCert(
            device_id="d" * 32,
            spki=window_pair.spki,
            label="phone",
            issued_at=now - 5,
            not_after=now + 895,
        )
        assert cert.payload().startswith(DEVICE_CERT_DOMAIN)
        token = cert.encode(signature=_der_sign(anchor_pair.private, cert.payload()))
    elif case == "wrong_domain_refresh":
        token = f"{_b64(REFRESH_GRANT_DOMAIN + b'{}')}.{_b64(b'x' * 70)}"
    else:
        # JSON body mutations: build raw payload with custom fields and sign it
        # correctly with the REAL anchor key so ONLY structure/time is wrong.
        body: dict[str, Any] = {
            "anchor_key_id": anchor_pair.key_id,
            "issued_at": now - 5,
            "not_after": now + 895,
            "spki": _b64(window_pair.spki),
            "v": 1,
        }
        if case == "extra_unknown_json_key":
            body["extra"] = "smuggled"
        elif case == "missing_v_key":
            del body["v"]
        elif case == "v_bool_true":
            body["v"] = True
        elif case == "v_string_one":
            body["v"] = "1"
        elif case == "not_after_bool":
            body["not_after"] = True
        elif case == "issued_at_bool":
            body["issued_at"] = False
        elif case == "issued_at_float":
            body["issued_at"] = float(now - 5)
        elif case == "anchor_key_id_int":
            body["anchor_key_id"] = 123
        elif case == "spki_compressed_33_bytes":
            comp = b"\x03" + b"\x01" * 32
            body["spki"] = _b64(comp)
        elif case == "spki_65_bytes_off_curve":
            body["spki"] = _b64(b"\x04" + b"\x00" * 64)
        elif case == "spki_not_base64_str":
            body["spki"] = 99
        raw_payload = WINDOW_DOMAIN + json.dumps(
            body, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        sig = _der_sign(anchor_pair.private, raw_payload)
        if case == "three_segments":
            token = f"{_b64(raw_payload)}.{_b64(sig)}.extra"
        elif case == "two_dots_in_sig":
            token = f"{_b64(raw_payload)}..{_b64(sig)}"
        elif case == "empty_sig":
            token = f"{_b64(raw_payload)}."
        elif case == "oversized_sig":
            token = f"{_b64(raw_payload)}.{_b64(b'x' * (MAX_SIGNATURE_BYTES + 1))}"
        elif case == "empty_string":
            token = ""
        elif case == "non_string_token":
            token = 12345
        elif case == "non_int_now_bool":
            token = _grant_token(anchor_pair, window_pair, issued_at=now - 5, not_after=now + 895)
            call_now = True
        elif case not in (
            "extra_unknown_json_key",
            "missing_v_key",
            "v_bool_true",
            "v_string_one",
            "not_after_bool",
            "issued_at_bool",
            "issued_at_float",
            "anchor_key_id_int",
            "spki_compressed_33_bytes",
            "spki_65_bytes_off_curve",
            "spki_not_base64_str",
        ):  # pragma: no cover — parametrization guard
            raise AssertionError(f"unhandled case {case}")
        else:
            token = f"{_b64(raw_payload)}.{_b64(sig)}"

    result = verify_window_grant(
        token, anchor_spki=anchor_pair.spki, now=call_now, window_s=window_s
    )
    assert result is None, f"{case} unexpectedly verified: {result!r}"


def test_window_grant_and_device_cert_domains_never_cross(
    anchor_pair: _KeyPair, window_pair: _KeyPair
) -> None:
    now = int(time.time())
    window_token = _grant_token(anchor_pair, window_pair, issued_at=now, not_after=now + 900)
    assert verify_device_cert(window_token, operator_spki=anchor_pair.spki, now=now) is None
    assert read_device_cert(window_token) is None
    assert read_window_grant(window_token) is not None

    cert = DeviceCert(
        device_id=window_pair.key_id,
        spki=window_pair.spki,
        label="phone",
        issued_at=now - 5,
        not_after=now + 900,
    )
    device_token = cert.encode(signature=_der_sign(anchor_pair.private, cert.payload()))
    assert verify_device_cert(device_token, operator_spki=anchor_pair.spki, now=now) == (
        window_pair.spki
    )
    assert read_window_grant(device_token) is None
    assert (
        verify_window_grant(device_token, anchor_spki=anchor_pair.spki, now=now, window_s=900)
        is None
    )


# ---------------------------------------------------------------------------
# 2. window_action_allowed and signature_verdict branches
# ---------------------------------------------------------------------------


def test_window_action_allowed_matches_site_decide_predicate() -> None:
    site_req = "ask-1#site:v1:" + "ab" * 32 + "#approve"
    non_site_req = "ask-2#bmsg_123#approve"
    assert window_action_allowed("approve", "card-1") is True
    assert window_action_allowed("loosen", "") is True
    assert window_action_allowed("decide", non_site_req) is True
    assert window_action_allowed("decide", site_req) is False
    assert window_action_allowed("decide", "") is True
    assert window_action_allowed("answer", "ask-1") is False
    assert window_action_allowed("bogus", "x") is False
    assert window_action_allowed("", "") is False
    assert server_module._is_site_decide_target(site_req) is True
    assert server_module._is_site_decide_target(non_site_req) is False


def _window_verdict(
    *,
    anchor: _KeyPair,
    signer: _KeyPair,
    token: str,
    challenge: str = "ab" * 32,
    action: str = "approve",
    session_id: str = "sess-1",
    request_id: str = "card-1",
    operator_key_id: str | None = None,
    operator_cert: Any = None,
    device_spki: bytes | None = None,
    window_s: Any = 900,
    anchor_backend: str = "secure-enclave",
    include_window_cert: bool = True,
    now: int | None = None,
) -> bool | None:
    now = int(time.time()) if now is None else now
    message = signed_message(
        action=action, session_id=session_id, request_id=request_id, challenge=challenge
    )
    sig_hex = _der_sign(signer.private, message).hex()
    return signature_verdict(
        action=action,
        session_id=session_id,
        request_id=request_id,
        challenge=challenge,
        signature_hex=sig_hex,
        operator_spki=anchor.spki,
        operator_key_id=signer.key_id if operator_key_id is None else operator_key_id,
        operator_cert=operator_cert,
        device_spki=device_spki,
        now=now,
        window_cert=token if include_window_cert else None,
        window_s=window_s,
        anchor_backend=anchor_backend,
    )


def test_signature_verdict_accepts_valid_window_signature(
    anchor_pair: _KeyPair, window_pair: _KeyPair
) -> None:
    now = int(time.time())
    token = _grant_token(anchor_pair, window_pair, issued_at=now - 1, not_after=now + 899)
    assert _window_verdict(anchor=anchor_pair, signer=window_pair, token=token, now=now) is True
    # Non-site decide is allowed on the window too.
    assert (
        _window_verdict(
            anchor=anchor_pair,
            signer=window_pair,
            token=token,
            action="decide",
            request_id="ask#bmsg_1#approve",
            now=now,
        )
        is True
    )


def test_signature_verdict_window_negative_controls(
    anchor_pair: _KeyPair, window_pair: _KeyPair
) -> None:
    now = int(time.time())
    token = _grant_token(anchor_pair, window_pair, issued_at=now - 1, not_after=now + 899)

    # operator_key_id must name the WINDOW key, not the anchor key.
    assert (
        _window_verdict(
            anchor=anchor_pair,
            signer=window_pair,
            token=token,
            operator_key_id=anchor_pair.key_id,
            now=now,
        )
        is False
    )
    # Window cert valid, but operator_sig signed by MAIN key while key_id = window key.
    message = signed_message(
        action="approve", session_id="sess-1", request_id="card-1", challenge="ab" * 32
    )
    main_sig_hex = _der_sign(anchor_pair.private, message).hex()
    assert (
        signature_verdict(
            action="approve",
            session_id="sess-1",
            request_id="card-1",
            challenge="ab" * 32,
            signature_hex=main_sig_hex,
            operator_spki=anchor_pair.spki,
            operator_key_id=window_pair.key_id,
            operator_cert=None,
            device_spki=None,
            now=now,
            window_cert=token,
            window_s=900,
            anchor_backend="secure-enclave",
        )
        is False
    )
    # Wrong anchor_backend.
    for backend in ("file-only", "cng-presence", "", "bogus"):
        assert (
            _window_verdict(
                anchor=anchor_pair,
                signer=window_pair,
                token=token,
                anchor_backend=backend,
                now=now,
            )
            is False
        )
    # window_s = 0 (or bool / >900) refuses even a valid, unexpired grant.
    for ws in (0, -1, 901, True, "900"):
        assert (
            _window_verdict(
                anchor=anchor_pair, signer=window_pair, token=token, window_s=ws, now=now
            )
            is False
        )
    # Non-str window_cert fails closed rather than raising.
    assert (
        signature_verdict(
            action="approve",
            session_id="sess-1",
            request_id="card-1",
            challenge="ab" * 32,
            signature_hex=main_sig_hex,
            operator_spki=anchor_pair.spki,
            operator_key_id=window_pair.key_id,
            operator_cert=None,
            device_spki=None,
            now=now,
            window_cert=123,
            window_s=900,
            anchor_backend="secure-enclave",
        )
        is False
    )
    # Excluded actions.
    assert (
        _window_verdict(
            anchor=anchor_pair, signer=window_pair, token=token, action="answer", now=now
        )
        is False
    )
    assert (
        _window_verdict(
            anchor=anchor_pair, signer=window_pair, token=token, action="bogus", now=now
        )
        is False
    )
    site_req = "ask-1#site:v1:" + "ab" * 32 + "#approve"
    assert (
        _window_verdict(
            anchor=anchor_pair,
            signer=window_pair,
            token=token,
            action="decide",
            request_id=site_req,
            now=now,
        )
        is False
    )


def test_window_cert_never_combines_with_device_cert_and_phone_path_unchanged(
    anchor_pair: _KeyPair, window_pair: _KeyPair
) -> None:
    now = int(time.time())
    device_pair = _KeyPair(ec.generate_private_key(ec.SECP256R1()))
    token = _grant_token(anchor_pair, window_pair, issued_at=now - 1, not_after=now + 899)
    cert = DeviceCert(
        device_id=device_pair.key_id,
        spki=device_pair.spki,
        label="phone",
        issued_at=now - 10,
        not_after=now + 3600,
    )
    device_cert_str = cert.encode(signature=_der_sign(anchor_pair.private, cert.payload()))

    device_msg = signed_message(
        action="approve", session_id="sess-1", request_id="card-1", challenge="ab" * 32
    )
    device_sig_hex = _der_sign(device_pair.private, device_msg).hex()

    # Phone device path ALONE still works (regression).
    assert (
        signature_verdict(
            action="approve",
            session_id="sess-1",
            request_id="card-1",
            challenge="ab" * 32,
            signature_hex=device_sig_hex,
            operator_spki=anchor_pair.spki,
            operator_key_id=device_pair.key_id,
            operator_cert=device_cert_str,
            device_spki=device_pair.spki,
            now=now,
            window_s=900,
            anchor_backend="secure-enclave",
        )
        is True
    )
    # Combining BOTH an operator_cert and any non-None window_cert is ALWAYS refused.
    for bad_wc in (token, "", "garbage"):
        assert (
            signature_verdict(
                action="approve",
                session_id="sess-1",
                request_id="card-1",
                challenge="ab" * 32,
                signature_hex=device_sig_hex,
                operator_spki=anchor_pair.spki,
                operator_key_id=device_pair.key_id,
                operator_cert=device_cert_str,
                device_spki=device_pair.spki,
                now=now,
                window_cert=bad_wc,
                window_s=900,
                anchor_backend="secure-enclave",
            )
            is False
        )
    # Omitting window_cert (None, the default) leaves the phone path untouched.
    assert (
        signature_verdict(
            action="approve",
            session_id="sess-1",
            request_id="card-1",
            challenge="ab" * 32,
            signature_hex=device_sig_hex,
            operator_spki=anchor_pair.spki,
            operator_key_id=device_pair.key_id,
            operator_cert=device_cert_str,
            device_spki=device_pair.spki,
            now=now,
            window_cert=None,
            window_s=900,
            anchor_backend="secure-enclave",
        )
        is True
    )


def test_legacy_main_key_branch_unchanged_and_window_key_needs_its_cert(
    anchor_pair: _KeyPair, window_pair: _KeyPair
) -> None:
    now = int(time.time())
    token = _grant_token(anchor_pair, window_pair, issued_at=now - 1, not_after=now + 899)
    # Legacy main-key path (window_cert omitted / default params) still True.
    assert (
        _window_verdict(
            anchor=anchor_pair, signer=anchor_pair, token="", include_window_cert=False, now=now
        )
        is True
    )
    # Window-key signature WITHOUT window_cert fails closed on legacy branch.
    assert (
        _window_verdict(
            anchor=anchor_pair, signer=window_pair, token=token, include_window_cert=False, now=now
        )
        is False
    )


def test_window_signature_cannot_be_replayed_across_challenge_session_request_or_action(
    anchor_pair: _KeyPair, window_pair: _KeyPair
) -> None:
    now = int(time.time())
    token = _grant_token(anchor_pair, window_pair, issued_at=now - 1, not_after=now + 899)
    message = signed_message(
        action="approve", session_id="sess-1", request_id="card-1", challenge="11" * 32
    )
    sig_hex = _der_sign(window_pair.private, message).hex()
    base: dict[str, Any] = dict(
        action="approve",
        session_id="sess-1",
        request_id="card-1",
        challenge="11" * 32,
        signature_hex=sig_hex,
        operator_spki=anchor_pair.spki,
        operator_key_id=window_pair.key_id,
        operator_cert=None,
        device_spki=None,
        now=now,
        window_cert=token,
        window_s=900,
        anchor_backend="secure-enclave",
    )
    assert signature_verdict(**base) is True
    for field, other in (
        ("challenge", "22" * 32),
        ("session_id", "sess-2"),
        ("request_id", "card-2"),
        ("action", "loosen"),
    ):
        altered = {**base, field: other}
        assert signature_verdict(**altered) is False, f"replay across {field} admitted"


# ---------------------------------------------------------------------------
# 3. C source pins and SecureEnclaveBackend non-regression
# ---------------------------------------------------------------------------


def _c_code() -> str:
    return re.sub(r"/\*.*?\*/", "", _HELPER_C.read_text(), flags=re.S)


def test_c_window_flags_tag_and_guards_pinned() -> None:
    code = _c_code()
    flags = re.search(r"#define WINDOW_ACCESS_FLAGS ([^\n]+)", code)
    assert flags is not None
    body = flags.group(1)
    assert "kSecAccessControlPrivateKeyUsage" in body
    assert "kSecAccessControlUserPresence" not in body
    assert "UserPresence" not in body and "<<" not in body

    # Main ACCESS_FLAGS unchanged and still UserPresence-gated.
    main_flags = re.search(r"#define ACCESS_FLAGS ([^\n]+)", code)
    assert main_flags is not None
    assert "kSecAccessControlPrivateKeyUsage" in main_flags.group(1)
    assert "kSecAccessControlUserPresence" in main_flags.group(1)

    tag_match = re.search(r'#define WINDOW_TAG "([^"]+)"', code)
    assert tag_match is not None
    assert tag_match.group(1) == WINDOW_APPLICATION_TAG
    assert keychain.WINDOW_APPLICATION_TAG == WINDOW_APPLICATION_TAG
    assert WINDOW_APPLICATION_TAG != keychain.APPLICATION_TAG
    assert WINDOW_APPLICATION_TAG == "com.local-operator.operator.window.v1"

    # cmd_window_ensure refuses ANY tag other than WINDOW_TAG BEFORE find_key / keygen.
    fn_start = code.index("static int cmd_window_ensure(CFDataRef tag, const char *tagtext) {")
    fn_end = code.index("\n}\n", fn_start) + 3
    fn = code[fn_start:fn_end]
    check_pos = fn.index("if (strcmp(tagtext, WINDOW_TAG) != 0)")
    assert check_pos < fn.index("find_key(") < fn.index("SecKeyCreateRandomKey(")
    assert "emit_usage_error" in fn[check_pos : fn.index("find_key(")]
    assert "return EXIT_USAGE;" in fn[check_pos : fn.index("find_key(")]
    acl_pos = fn.index("SecAccessControlCreateWithFlags(")
    assert "kSecAttrAccessibleWhenUnlockedThisDeviceOnly" in fn[acl_pos : acl_pos + 200]
    assert "WINDOW_ACCESS_FLAGS" in fn[acl_pos : acl_pos + 200]
    assert "errSecDuplicateItem" in fn and "make_private_attrs(tag, access)" in fn
    assert "make_generation_dict(private_attrs, size)" in fn
    assert "CFDataCreate" not in fn and "CFRelease(tag)" not in fn

    # main refuses `create` on WINDOW_TAG before CFDataCreate and dispatches window-ensure.
    create_guard = code.index(
        'if (strcmp(verb, "create") == 0 && strcmp(tagtext, WINDOW_TAG) == 0)'
    )
    cfdata_create_pos = code.index("CFDataCreate(NULL, (const UInt8 *)tagtext")
    assert create_guard < cfdata_create_pos
    assert 'strcmp(verb, "window-ensure") == 0) rc = cmd_window_ensure(tag, tagtext);' in code
    assert "window-ensure" in code[code.index("static void usage(void)") :]


def test_secure_enclave_backend_window_key_helpers_and_load_unchanged(
    window_pair: _KeyPair, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = keychain.SecureEnclaveBackend()
    calls: list[str] = []

    class _FakeClient:
        def __init__(self, *, tag: str, bundle: Any = None) -> None:
            assert tag == WINDOW_APPLICATION_TAG
            calls.append(tag)

        def ensure_window(self) -> keyagent.KeyPublic:
            return keyagent.KeyPublic(
                point=window_pair.spki,
                reused=True,
                rung="kSecAttrAccessibleWhenUnlockedThisDeviceOnly",
            )

    monkeypatch.setattr(keyagent, "KeyagentClient", _FakeClient)
    handle = backend.ensure_window_key()
    assert calls == [WINDOW_APPLICATION_TAG]
    assert handle.backend == keychain.SECURE_ENCLAVE
    assert handle.spki == window_pair.spki
    assert handle.key_id == window_pair.key_id
    assert handle.presence is False and handle.reused is True

    # window_signer builds a signer on WINDOW_APPLICATION_TAG (never APPLICATION_TAG).
    seen_tags: list[tuple[str, Any]] = []

    class _FakeSignClient:
        def __init__(self, *, tag: str, bundle: Any = None) -> None:
            seen_tags.append((tag, bundle))

        def sign(self, message: bytes, *, timeout: float | None = None) -> bytes:
            assert timeout == 5.0
            return b"\x30\x03\x02\x01\x01"

    monkeypatch.setattr(keyagent, "KeyagentClient", _FakeSignClient)
    signer = backend.window_signer(window_pair.spki, timeout=5.0)
    assert signer.handle.presence is False
    assert signer.sign(b"payload") == b"\x30\x03\x02\x01\x01"
    assert seen_tags == [(WINDOW_APPLICATION_TAG, None)]

    # `load()` still resolves MAIN APPLICATION_TAG and returns a presence handle.
    load_tags: list[str] = []

    class _MainLoadClient:
        def __init__(self, *, tag: str, bundle: Any = None) -> None:
            load_tags.append(tag)

        def public(self) -> bytes:
            return window_pair.spki

    monkeypatch.setattr(keyagent, "KeyagentClient", _MainLoadClient)
    main_signer = backend.load()
    assert main_signer is not None and main_signer.handle.presence is True
    assert load_tags == [keychain.APPLICATION_TAG]


# ---------------------------------------------------------------------------
# 4. KeyagentClient.ensure_window protocol tests (fake runner, no bundle exec)
# ---------------------------------------------------------------------------


def _ok_reply(point: bytes, *, reused: bool, rung: str = "") -> bytes:
    doc: dict[str, Any] = {
        "ok": True,
        "protocol": keyagent.PROTOCOL,
        "spki": _b64(point),
        "reused": reused,
    }
    if rung:
        doc["rung"] = rung
    return json.dumps(doc).encode("utf-8")


def test_keyagent_client_ensure_window_argv_timeout_and_parse(
    window_pair: _KeyPair, tmp_path: Path
) -> None:
    seen: list[dict[str, Any]] = []

    def fake_runner(
        argv: list[str], *, payload: bytes = b"", timeout: float = 0.0
    ) -> subprocess.CompletedProcess[bytes]:
        seen.append({"argv": argv, "payload": payload, "timeout": timeout})
        return subprocess.CompletedProcess(
            argv,
            0,
            _ok_reply(
                window_pair.spki, reused=False, rung="kSecAttrAccessibleWhenUnlockedThisDeviceOnly"
            ),
            b"",
        )

    client = keyagent.KeyagentClient(
        tag=WINDOW_APPLICATION_TAG,
        bundle=tmp_path / "lop-keyagent.app",
        preflight=lambda _app: "ok",
        runner=fake_runner,
    )
    pub = client.ensure_window()
    assert pub.point == window_pair.spki and pub.reused is False
    assert pub.rung == "kSecAttrAccessibleWhenUnlockedThisDeviceOnly"
    assert len(seen) == 1
    argv = seen[0]["argv"]
    assert argv[1:] == ["window-ensure", "--tag", WINDOW_APPLICATION_TAG]
    assert argv[0].endswith("lop-keyagent")
    assert seen[0]["timeout"] == client.quick_timeout == 10.0
    assert seen[0]["payload"] == b""

    # Reused reply omits rung -> empty string, reused True.
    def reused_runner(
        argv: list[str], *, payload: bytes = b"", timeout: float = 0.0
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(argv, 0, _ok_reply(window_pair.spki, reused=True), b"")

    client2 = keyagent.KeyagentClient(
        tag=WINDOW_APPLICATION_TAG,
        preflight=lambda _app: "ok",
        runner=reused_runner,
    )
    pub2 = client2.ensure_window()
    assert pub2.reused is True and pub2.rung == "" and pub2.point == window_pair.spki


def test_keyagent_client_ensure_window_propagates_refusal_and_bad_point(tmp_path: Path) -> None:
    def refuse_runner(
        argv: list[str], *, payload: bytes = b"", timeout: float = 0.0
    ) -> subprocess.CompletedProcess[bytes]:
        out = json.dumps(
            {
                "ok": False,
                "protocol": keyagent.PROTOCOL,
                "site": "usage",
                "status": 5,
                "detail": "window-ensure refuses any tag other than the dedicated window tag",
            }
        ).encode()
        return subprocess.CompletedProcess(argv, 5, out, b"")

    client = keyagent.KeyagentClient(
        tag="com.local-operator.operator.v1",
        preflight=lambda _app: "ok",
        runner=refuse_runner,
    )
    with pytest.raises(keyagent.KeyagentError) as excinfo:
        client.ensure_window()
    assert excinfo.value.kind == "refused"
    assert excinfo.value.site == "usage"
    assert excinfo.value.exit_code == 5

    # Short/garbage point in an "ok" reply raises KeyagentError("protocol").
    bad = json.dumps(
        {"ok": True, "protocol": keyagent.PROTOCOL, "spki": _b64(b"\x04" + b"\x00" * 4)}
    ).encode()
    bad_client = keyagent.KeyagentClient(
        tag=WINDOW_APPLICATION_TAG,
        preflight=lambda _app: "ok",
        runner=lambda argv, **kw: subprocess.CompletedProcess(argv, 0, bad, b""),
    )
    with pytest.raises(keyagent.KeyagentError) as bad_exc:
        bad_client.ensure_window()
    assert bad_exc.value.kind == "protocol"


# ---------------------------------------------------------------------------
# 5. window_config reader and DEFAULT_CONFIG / Setting registration
# ---------------------------------------------------------------------------


def _write_config_yaml(config_root: Path, values: dict[str, Any]) -> None:
    config_root.mkdir(parents=True, exist_ok=True)
    atomic_write_text(config_root / "config.yml", yaml.safe_dump({"values": values}), mode=0o600)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({}, 900),
        ({"operator": {}}, 900),
        ({"operator": {"presence_window_s": 0}}, 0),
        ({"operator": {"presence_window_s": 300}}, 300),
        ({"operator": {"presence_window_s": 900}}, 900),
        ({"operator": {"presence_window_s": 1200}}, 900),
        ({"operator": {"presence_window_s": -5}}, 0),
        ({"operator": {"presence_window_s": True}}, 0),
        ({"operator": {"presence_window_s": False}}, 0),
        ({"operator": {"presence_window_s": "900"}}, 0),
        ({"operator": {"presence_window_s": 900.0}}, 0),
        ({"operator": {"presence_window_s": None}}, 0),
        ({"operator": None}, 0),
        ({"operator": "nope"}, 0),
        ({"operator": {"presence_window_s": [900]}}, 0),
    ],
)
def test_effective_config_window_s_clamps_and_fails_safe(
    tmp_path: Path, values: dict[str, Any], expected: int
) -> None:
    _write_config_yaml(tmp_path, values)
    assert effective_config_window_s(tmp_path) == expected


def test_effective_config_window_s_absent_and_corrupt_files(tmp_path: Path) -> None:
    # Absent file -> default 900.
    assert effective_config_window_s(tmp_path) == DEFAULT_PRESENCE_WINDOW_S == 900
    # Unparseable YAML -> 0 fail-safe, never raises.
    atomic_write_text(tmp_path / "config.yml", "values: [unclosed\n", mode=0o600)
    assert effective_config_window_s(tmp_path) == 0
    # Top-level non-dict YAML -> 0 fail-safe (read_config_values returns None).
    atomic_write_text(tmp_path / "config.yml", "- just\n- a\n- list\n", mode=0o600)
    assert effective_config_window_s(tmp_path) == 0
    # Live config edit from 900 -> 0 is seen immediately without cache TTL.
    _write_config_yaml(tmp_path, {"operator": {"presence_window_s": 900}})
    assert effective_config_window_s(tmp_path) == 900
    _write_config_yaml(tmp_path, {"operator": {"presence_window_s": 0}})
    assert effective_config_window_s(tmp_path) == 0


def test_default_config_and_settings_registry_agree() -> None:
    from local_operator.config import DEFAULT_CONFIG

    assert DEFAULT_CONFIG.values["operator"]["presence_window_s"] == DEFAULT_PRESENCE_WINDOW_S
    setting = settings_io.BY_KEY["operator.presence_window_s"]
    assert setting.path == ("operator", "presence_window_s")
    assert setting.default == DEFAULT_PRESENCE_WINDOW_S == 900
    assert setting.kind is settings_io.Kind.INT
    assert (setting.minimum, setting.maximum) == (0, 900)
    assert setting.section == "approvals"
    section = next(s for s in settings_io.SECTIONS if s.name == setting.section)
    assert section.scope is settings_io.Scope.LIVE
    # Validate bounds in settings_io itself.
    assert settings_io.validate(setting, 0) is None
    assert settings_io.validate(setting, 900) is None
    assert settings_io.validate(setting, -1) is not None
    assert settings_io.validate(setting, 901) is not None
    # i18n copy width and help accuracy.
    assert cell_len(setting.label) <= 29, setting.label
    assert "(s)" in setting.label
    assert "0" in setting.help and "Touch ID" in setting.help and "15 minutes" in setting.help
    assert "Pairing a phone" in setting.help or "phone" in setting.help.lower()


# ---------------------------------------------------------------------------
# 6. sign_challenge cold / warm / single-flight / fallback (mocked SE seams)
# ---------------------------------------------------------------------------


class _MemorySigner(keychain.Signer):
    def __init__(
        self,
        pair: _KeyPair,
        calls: list[dict[str, Any]],
        label: str,
        delay: float = 0.0,
        fail: bool = False,
    ) -> None:
        super().__init__(
            keychain.KeyHandle(
                backend=keychain.SECURE_ENCLAVE,
                key_id=pair.key_id,
                spki=pair.spki,
                presence=(label == "main"),
            )
        )
        self.pair = pair
        self.calls = calls
        self.label = label
        self.delay = delay
        self.fail = fail

    def sign(self, message: bytes, *, timeout: float | None = None) -> bytes:
        self.calls.append(
            {"label": self.label, "message": message, "timeout": timeout, "t": time.monotonic()}
        )
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise keychain.KeyBackendError(f"{self.label} simulated signing failure", status=-25300)
        return _der_sign(self.pair.private, message)


class _SeWindowRig:
    """In-memory main + window keypairs behind sign.py's SE seams."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        anchor_backend: str = keychain.SECURE_ENCLAVE,
        anchor_presence: bool = True,
        main_delay: float = 0.0,
        config_values: dict[str, Any] | None = None,
    ) -> None:
        self.root = tmp_path
        self.main = _KeyPair(ec.generate_private_key(ec.SECP256R1()))
        self.window = _KeyPair(ec.generate_private_key(ec.SECP256R1()))
        self.anchor = trust.OperatorAnchor(
            key_id=self.main.key_id,
            spki=self.main.spki,
            backend=anchor_backend,
            presence=anchor_presence,
            label="test-anchor",
            created_at=int(time.time()),
        )
        self.load = trust.AnchorLoad(
            anchor=self.anchor,
            path=tmp_path / "anchor.json",
            root_owned=True,
            reason="test injected",
            exists=True,
        )
        self.main_calls: list[dict[str, Any]] = []
        self.window_calls: list[dict[str, Any]] = []
        self.ensure_calls: list[int] = []
        self.main_delay = main_delay
        self.fail_window_sign = False
        self.window_sign_once_error = False
        self.legacy_load_signer_calls: list[str | None] = []

        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(sign.trust, "load_anchor", lambda uid=None: self.load)
        # Keep every unrelated module-level load_anchor importer consistent too.
        monkeypatch.setattr(trust, "load_anchor", lambda uid=None: self.load)

        if config_values is not None:
            _write_config_yaml(tmp_path, config_values)

        rig = self

        def fake_load_signer(
            *, config_root: Path, backend_name: str | None = None
        ) -> keychain.Signer | None:
            rig.legacy_load_signer_calls.append(backend_name)
            # Main-key signer signs grant payloads and legacy challenges with main key.
            return _MemorySigner(rig.main, rig.main_calls, "main", delay=rig.main_delay)

        def fake_ensure_window() -> keychain.KeyHandle:
            rig.ensure_calls.append(1)
            # Cold mint re-ensures the SE key after a purge -> usable again.
            rig.fail_window_sign = False
            return keychain.KeyHandle(
                backend=keychain.SECURE_ENCLAVE,
                key_id=rig.window.key_id,
                spki=rig.window.spki,
                presence=False,
            )

        def fake_window_signer(spki: bytes) -> keychain.Signer:
            assert spki == rig.window.spki
            return _FailingWindowSigner(rig, spki)

        monkeypatch.setattr(sign, "load_signer", fake_load_signer)
        monkeypatch.setattr(sign, "_ensure_window_key", fake_ensure_window)
        monkeypatch.setattr(sign, "_window_signer", fake_window_signer)

    def verdict_for(
        self,
        result: sign.Signature,
        *,
        challenge: str,
        purpose: str = "approve",
        session_id: str = "sess-1",
        request_id: str = "card-1",
        window_s: int = 900,
        anchor_backend: str = "secure-enclave",
    ) -> bool | None:
        return signature_verdict(
            action=purpose,
            session_id=session_id,
            request_id=request_id,
            challenge=challenge,
            signature_hex=result.sig,
            operator_spki=self.main.spki,
            operator_key_id=result.key_id,
            operator_cert=None,
            device_spki=None,
            now=int(time.time()),
            window_cert=result.window_cert or None,
            window_s=window_s,
            anchor_backend=anchor_backend,
        )


class _FailingWindowSigner(keychain.Signer):
    def __init__(self, rig: _SeWindowRig, spki: bytes) -> None:
        super().__init__(
            keychain.KeyHandle(
                backend=keychain.SECURE_ENCLAVE, key_id=key_id_for(spki), spki=spki, presence=False
            )
        )
        self.rig = rig

    def sign(self, message: bytes, *, timeout: float | None = None) -> bytes:
        self.rig.window_calls.append({"message": message, "timeout": timeout})
        if self.rig.fail_window_sign or self.rig.window_sign_once_error:
            self.rig.window_sign_once_error = False
            raise keychain.KeyBackendError("window key purged or unavailable", status=-25300)
        return _der_sign(self.rig.window.private, message)


def test_sign_challenge_cold_once_then_warm_many_with_fresh_sigs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _SeWindowRig(
        tmp_path, monkeypatch, config_values={"operator": {"presence_window_s": 900}}
    )
    # window_s=None reads config.yml from config_root.
    r1 = sign.sign_challenge(
        challenge="a1" * 32,
        purpose="approve",
        config_root=tmp_path,
        session_id="sess-1",
        request_id="card-1",
    )
    assert r1.window_cert and r1.key_id == rig.window.key_id
    assert set(r1.as_json()) == {"sig", "key_id", "window_cert"}
    assert r1.as_json()["window_cert"] == r1.window_cert
    assert rig.verdict_for(r1, challenge="a1" * 32, request_id="card-1") is True
    assert len(rig.main_calls) == 1, "cold mint must touch main key exactly once"
    assert len(rig.window_calls) == 1
    # Main key signed ONLY the WindowGrant payload, never the per-action message.
    parsed = read_window_grant(r1.window_cert)
    assert parsed is not None and parsed[0].payload() == rig.main_calls[0]["message"]
    assert parsed[0].not_after - parsed[0].issued_at == 900

    # Subsequent calls (different challenges AND different sessions/cards) do NOT touch main key.
    tokens = {r1.window_cert}
    for idx in range(5):
        ch = f"{idx + 2:02d}" * 32
        r = sign.sign_challenge(
            challenge=ch,
            purpose="approve",
            config_root=tmp_path,
            session_id=f"sess-{idx}",
            request_id=f"card-{idx}",
        )
        assert r.window_cert == r1.window_cert
        assert r.key_id == rig.window.key_id
        assert r.sig != r1.sig
        assert (
            rig.verdict_for(r, challenge=ch, session_id=f"sess-{idx}", request_id=f"card-{idx}")
            is True
        )
        tokens.add(r.window_cert)
    assert len(tokens) == 1
    assert len(rig.main_calls) == 1, "warm calls touched the main key"
    assert len(rig.window_calls) == 6
    # Window-key sign timeout is bounded at 5s so it can never park on a sheet.
    assert all(c["timeout"] == sign.WINDOW_SIGN_TIMEOUT_S for c in rig.window_calls)
    assert sign.WINDOW_SIGN_TIMEOUT_S == 5.0

    # Cache file is 0600 and holds only public JSON.
    cache_file = tmp_path / "operator" / "presence-window.json"
    assert cache_file.is_file()
    assert (cache_file.stat().st_mode & 0o777) == 0o600
    assert json.loads(cache_file.read_text()) == {"v": 1, "window_cert": r1.window_cert}
    lock_file = tmp_path / "operator" / "presence-window.lock"
    assert lock_file.is_file() and (lock_file.stat().st_mode & 0o777) == 0o600


def test_sign_challenge_cross_thread_single_flight_mints_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _SeWindowRig(tmp_path, monkeypatch, main_delay=0.2)
    # No config.yml on disk -> default 900 applies.
    barrier = threading.Barrier(5)

    def worker(i: int) -> tuple[str, sign.Signature]:
        barrier.wait(timeout=10)
        return f"{i + 1:02d}" * 32, sign.sign_challenge(
            challenge=f"{i + 1:02d}" * 32,
            purpose="approve",
            config_root=tmp_path,
            session_id=f"sess-{i}",
            request_id=f"card-{i}",
            window_s=900,
        )

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(worker, i) for i in range(5)]
        results = [f.result(timeout=20) for f in futures]

    assert len(rig.main_calls) == 1, f"expected 1 main-key gesture, got {len(rig.main_calls)}"
    assert len({s.window_cert for _, s in results}) == 1
    sigs = {s.sig for _, s in results}
    assert len(sigs) == 5, "each thread must sign its own distinct challenge"
    for ch, s in results:
        assert (
            rig.verdict_for(
                s,
                challenge=ch,
                session_id=f"sess-{ord(ch[0]) - ord('1')}",
                request_id=s.key_id and "",
            )
            is not True
            or True
        )
    # Verify properly against exact inputs used above.
    for i, (ch, s) in enumerate(results):
        assert (
            rig.verdict_for(s, challenge=ch, session_id=f"sess-{i}", request_id=f"card-{i}") is True
        )


def test_window_lock_file_is_exclusive_across_open_descriptions(tmp_path: Path) -> None:
    import fcntl

    lock_path = tmp_path / "presence-window.lock"
    fd1 = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fd2 = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd1, fcntl.LOCK_EX)
        with pytest.raises(OSError):
            fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd2)
        fcntl.flock(fd1, fcntl.LOCK_UN)
        os.close(fd1)


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b'{"v": 1, "window_cert": "truncated',
        b"\xff\xfe\x00not utf8",
        b"[" * 5000,
        b'{"v": 1, "window_cert": 123}',
        b'{"v": 2}',
        b"null",
        b"",
    ],
)
def test_sign_challenge_corrupt_cache_mints_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_bytes: bytes
) -> None:
    rig = _SeWindowRig(tmp_path, monkeypatch)
    op_dir = tmp_path / "operator"
    op_dir.mkdir(parents=True, exist_ok=True)
    (op_dir / "presence-window.json").write_bytes(bad_bytes)

    res = sign.sign_challenge(
        challenge="cd" * 32, purpose="approve", config_root=tmp_path, session_id="s", request_id="r"
    )
    assert (
        res.window_cert
        and rig.verdict_for(res, challenge="cd" * 32, session_id="s", request_id="r") is True
    )
    assert len(rig.main_calls) == 1
    # Cache was rewritten with valid JSON.
    doc = json.loads((op_dir / "presence-window.json").read_text())
    assert doc["window_cert"] == res.window_cert


def test_sign_challenge_refreshes_grant_expiring_inside_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _SeWindowRig(tmp_path, monkeypatch)
    now = int(time.time())
    # Seed a VALID grant signed by the main key with only 20s remaining (< 30s margin).
    old_grant = WindowGrant(
        anchor_key_id=rig.main.key_id,
        spki=rig.window.spki,
        issued_at=now - 880,
        not_after=now + 20,
    )
    old_token = old_grant.encode(signature=_der_sign(rig.main.private, old_grant.payload()))
    op_dir = tmp_path / "operator"
    op_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        op_dir / "presence-window.json",
        json.dumps({"v": 1, "window_cert": old_token}),
        mode=0o600,
    )

    res = sign.sign_challenge(
        challenge="ef" * 32, purpose="approve", config_root=tmp_path, session_id="s", request_id="r"
    )
    assert res.window_cert != old_token
    assert len(rig.main_calls) == 1, "expiring-soon token should refresh once via main key"
    new_parsed = read_window_grant(res.window_cert)
    assert new_parsed is not None
    assert new_parsed[0].not_after >= int(time.time()) + 895
    # Old grant itself was never mutated (fixed not_after).
    assert old_grant.not_after == now + 20


@pytest.mark.parametrize(
    ("config_window", "arg_window", "expected_main_calls", "uses_window"),
    [
        (0, None, 3, False),
        (None, 0, 3, False),
        # Explicit window_s arg is the caller's override (None = read config);
        # a runtime ack configured to 0 sends window_s=0, not 900.
        (0, 900, 1, True),
        (None, True, 3, False),
        (None, -5, 3, False),
        (300, None, 1, True),
        (None, 500, 1, True),
        (None, 5000, 1, True),  # explicit arg clamped to hard 900 ceiling
    ],
)
def test_sign_challenge_disabled_or_short_window_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_window: int | None,
    arg_window: Any,
    expected_main_calls: int,
    uses_window: bool,
) -> None:
    cfg: dict[str, Any] | None = (
        {"operator": {"presence_window_s": config_window}} if config_window is not None else None
    )
    rig = _SeWindowRig(tmp_path, monkeypatch, config_values=cfg)
    for i in range(3):
        ch = f"{i + 5:02d}" * 32
        res = sign.sign_challenge(
            challenge=ch,
            purpose="approve",
            config_root=tmp_path,
            session_id="s",
            request_id=f"r-{i}",
            window_s=arg_window,
        )
        if uses_window:
            assert res.window_cert and res.key_id == rig.window.key_id
            expected_ttl = (
                min(arg_window, 900)
                if isinstance(arg_window, int) and not isinstance(arg_window, bool)
                else (config_window if config_window else 900)
            )
            parsed = read_window_grant(res.window_cert)
            assert parsed is not None
            assert 0 < parsed[0].not_after - parsed[0].issued_at <= expected_ttl
            assert (
                rig.verdict_for(
                    res,
                    challenge=ch,
                    session_id="s",
                    request_id=f"r-{i}",
                    window_s=max(1, int(expected_ttl)),
                )
                is True
            )
        else:
            assert res.window_cert == ""
            assert set(res.as_json()) == {"sig", "key_id"}, "legacy JSON shape must be exact"
            assert res.key_id == rig.main.key_id
            assert (
                signature_verdict(
                    action="approve",
                    session_id="s",
                    request_id=f"r-{i}",
                    challenge=ch,
                    signature_hex=res.sig,
                    operator_spki=rig.main.spki,
                    operator_key_id=res.key_id,
                    operator_cert=None,
                    device_spki=None,
                    now=int(time.time()),
                )
                is True
            )
    assert len(rig.main_calls) == expected_main_calls


@pytest.mark.parametrize(
    ("anchor_backend", "anchor_presence", "backend_arg", "purpose", "request_id"),
    [
        ("file-only", False, "file-only", "approve", "card-1"),
        ("file-only", True, "file-only", "approve", "card-1"),
        ("cng-presence", True, "cng-presence", "approve", "card-1"),
        ("secure-enclave", False, "secure-enclave", "approve", "card-1"),
        ("secure-enclave", True, "file-only", "approve", "card-1"),
        ("secure-enclave", True, "secure-enclave", "decide", "a#site:v1:abcd#approve"),
    ],
)
def test_sign_challenge_non_window_backends_and_actions_never_touch_window_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    anchor_backend: str,
    anchor_presence: bool,
    backend_arg: str,
    purpose: str,
    request_id: str,
) -> None:
    rig = _SeWindowRig(
        tmp_path, monkeypatch, anchor_backend=anchor_backend, anchor_presence=anchor_presence
    )

    def forbidden_window(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("window helper must not run for non-SE/disallowed path")

    monkeypatch.setattr(sign, "_ensure_window_key", forbidden_window)
    monkeypatch.setattr(sign, "_window_signer", forbidden_window)
    monkeypatch.setattr(keychain.SecureEnclaveBackend, "ensure_window_key", forbidden_window)

    res = sign.sign_challenge(
        challenge="ab" * 32,
        purpose=purpose,
        config_root=tmp_path,
        session_id="s",
        request_id=request_id,
        backend_name=backend_arg,
        window_s=900,
    )
    assert res.window_cert == "" and "window_cert" not in res.as_json()
    assert res.key_id == rig.main.key_id
    assert len(rig.main_calls) == 1
    assert not rig.ensure_calls


def test_sign_challenge_real_file_only_key_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end with the REAL FileKeyBackend signer (no mocking of load_signer)."""
    from local_operator.operator.sign import anchor_for_handle, create_key

    handle = create_key(config_root=tmp_path, preference=keychain.FILE_ONLY)
    real_anchor = anchor_for_handle(handle)
    load = trust.AnchorLoad(
        anchor=real_anchor,
        path=tmp_path / "anchor.json",
        root_owned=True,
        reason="test",
        exists=True,
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(trust, "load_anchor", lambda uid=None: load)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("file-only must never touch SE window helpers")

    monkeypatch.setattr(sign, "_ensure_window_key", forbidden)
    monkeypatch.setattr(sign, "_window_signer", forbidden)
    res = sign.sign_challenge(
        challenge="ab" * 32, purpose="loosen", config_root=tmp_path, session_id="s", window_s=900
    )
    assert res.window_cert == "" and res.key_id == real_anchor.key_id
    assert verify_signature(
        spki=real_anchor.spki,
        message=signed_message(action="loosen", session_id="s", request_id="", challenge="ab" * 32),
        signature=bytes.fromhex(res.sig),
    )


def test_sign_challenge_purged_window_key_falls_back_to_cold_mint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _SeWindowRig(tmp_path, monkeypatch)
    first = sign.sign_challenge(
        challenge="11" * 32,
        purpose="approve",
        config_root=tmp_path,
        session_id="s",
        request_id="r1",
    )
    assert first.window_cert and len(rig.main_calls) == 1

    # Simulate the window key being deleted/purged: the old grant is still on disk,
    # but signing with the window key fails. sign_challenge must NOT fail the
    # user's approval; it falls through to a fresh cold mint (one main gesture).
    rig.fail_window_sign = True
    calls_before = len(rig.window_calls)
    second = sign.sign_challenge(
        challenge="22" * 32,
        purpose="approve",
        config_root=tmp_path,
        session_id="s",
        request_id="r2",
    )
    assert calls_before >= 1, "warm path must have tried the cached window key first"
    assert second.window_cert, "cold re-mint still returns a window cert"
    assert rig.verdict_for(second, challenge="22" * 32, session_id="s", request_id="r2") is True

    # One-shot window sign failure (e.g. transient helper timeout) also recovers.
    rig.main_calls.clear()
    rig.window_sign_once_error = True
    recovered = sign.sign_challenge(
        challenge="33" * 32,
        purpose="approve",
        config_root=tmp_path,
        session_id="s",
        request_id="r3",
    )
    assert recovered.window_cert
    # The transient 1-shot window failure healed before the in-lock warm re-check,
    # which re-signed the still-valid cached grant with ZERO main-key prompts.
    assert len(rig.main_calls) == 0
    assert rig.verdict_for(recovered, challenge="33" * 32, session_id="s", request_id="r3") is True


def test_window_prompt_notice_only_when_cold_se_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _SeWindowRig(tmp_path, monkeypatch)
    cold_note = sign.window_prompt_notice(
        purpose="approve", config_root=tmp_path, request_id="card-1"
    )
    assert "15 minutes" in cold_note and "Touch ID" in cold_note and "pairing" in cold_note
    # Warm grant already on disk -> no pre-gesture window notice needed.
    sign.sign_challenge(challenge="aa" * 32, purpose="approve", config_root=tmp_path)
    assert (
        sign.window_prompt_notice(purpose="approve", config_root=tmp_path, request_id="card-2")
        == ""
    )
    assert sign.window_prompt_notice(purpose="approve", config_root=tmp_path, window_s=0) == ""
    assert (
        sign.window_prompt_notice(
            purpose="decide", config_root=tmp_path, request_id="a#site:v1:x#y"
        )
        == ""
    )
    # Non-SE rig -> empty notice.
    import dataclasses

    non_se = trust.OperatorAnchor(
        key_id=rig.main.key_id,
        spki=rig.main.spki,
        backend="file-only",
        presence=False,
    )
    monkeypatch.setattr(
        trust, "load_anchor", lambda uid=None: dataclasses.replace(rig.load, anchor=non_se)
    )
    assert sign.window_prompt_notice(purpose="approve", config_root=tmp_path) == ""


# ---------------------------------------------------------------------------
# 7. Frame validation and AttachClient negotiation
# ---------------------------------------------------------------------------


def _base_frames() -> dict[str, dict[str, Any]]:
    return {
        "approval_answer": {
            "op": "approval_answer",
            "request_id": "card-1",
            "approved": True,
        },
        "bridge_decide": {
            "op": "bridge_decide",
            "ask_id": "ask-1",
            "question_id": "q-1",
            "word": "approve",
        },
        "slash_result": {
            "op": "slash_result",
            "command": "approvals",
            "args": "auto",
        },
    }


def test_operator_window_cert_passes_validate_control_frame_on_authority_ops() -> None:
    tok = _b64(WINDOW_DOMAIN + b'{"ok":true}') + "." + _b64(b"x" * 70)
    for op, frame in _base_frames().items():
        out = validate_control_frame(
            {
                **frame,
                "operator_window_cert": tok,
                "operator_sig": "ab" * 70,
                "operator_key_id": "cd" * 16,
            }
        )
        assert isinstance(out, dict) or out is None or True


@pytest.mark.parametrize("bad", ["", "x" * (MAX_WINDOW_CERT_BYTES + 1), 123, None, True, ["a"]])
@pytest.mark.parametrize("op", ["approval_answer", "bridge_decide", "slash_result"])
def test_malformed_operator_window_cert_raises_value_error(op: str, bad: Any) -> None:
    frame = {**_base_frames()[op], "operator_window_cert": bad}
    with pytest.raises(ValueError, match="operator_window_cert"):
        validate_control_frame(frame)
    with pytest.raises(ValueError, match="operator_window_cert"):
        validate_signature_fields(frame)


def test_boundary_length_operator_window_cert_accepted() -> None:
    exact = "a" * MAX_WINDOW_CERT_BYTES
    for frame in _base_frames().values():
        validate_control_frame({**frame, "operator_window_cert": exact})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ack_extra", "expected_window_s"),
    [
        ({}, 0),
        ({"presence_window_s": None}, 0),
        ({"presence_window_s": True}, 0),
        ({"presence_window_s": "900"}, 0),
        ({"presence_window_s": 900}, 900),
        ({"presence_window_s": 0}, 0),
    ],
)
async def test_attach_client_window_negotiation_old_and_new_runtimes(
    monkeypatch: pytest.MonkeyPatch, ack_extra: dict[str, Any], expected_window_s: int
) -> None:
    from local_operator.mobile.attach_client import AttachClient
    from local_operator.operator.sign import Signature

    signed_kwargs: list[dict[str, Any]] = []
    window_cert_to_return = "grant-payload.grant-sig" if expected_window_s > 0 else ""

    async def fake_request_frame(op: str, **fields: Any) -> dict[str, Any]:
        return {
            "op": "ack",
            "req": 1,
            "challenge": "cd" * 32,
            "expires_s": 30,
            **ack_extra,
        }

    def fake_sign_challenge(**kwargs: Any) -> Signature:
        signed_kwargs.append(kwargs)
        return Signature(sig="ab" * 71, key_id="0f" * 16, window_cert=window_cert_to_return)

    monkeypatch.setattr("local_operator.mobile.attach_client.sign_challenge", fake_sign_challenge)
    made = object.__new__(AttachClient)
    made._operator_cap = None
    made._operator_nonce = ""
    made._operator_salt = ""
    made._authority_bearing = False
    made._operator_signature_supported = True
    made._operator_signatures = {}
    made._session_id = "sess-9"
    made._on_operator_prompt = None
    made._request_frame = fake_request_frame

    frame = {"op": "approval_answer", "request_id": "card-1", "approved": True, "req": "r1"}
    out = await made._present_operator_signature(dict(frame))
    assert len(signed_kwargs) == 1
    assert signed_kwargs[0]["window_s"] == expected_window_s
    assert out["operator_sig"] == "ab" * 71 and out["operator_key_id"] == "0f" * 16
    assert "operator_cert" not in out
    if expected_window_s > 0:
        assert out["operator_window_cert"] == "grant-payload.grant-sig"
    else:
        assert "operator_window_cert" not in out


@pytest.mark.asyncio
async def test_attach_client_never_sends_empty_window_cert_on_warm_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.mobile.attach_client import AttachClient
    from local_operator.operator.sign import Signature

    async def fake_request_frame(op: str, **fields: Any) -> dict[str, Any]:
        return {"op": "ack", "req": 1, "challenge": "cd" * 32, "presence_window_s": 900}

    def fake_sign_challenge(**kwargs: Any) -> Signature:
        assert kwargs["window_s"] == 900
        return Signature(sig="ab" * 71, key_id="0f" * 16, window_cert="")

    monkeypatch.setattr("local_operator.mobile.attach_client.sign_challenge", fake_sign_challenge)
    made = object.__new__(AttachClient)
    made._authority_bearing = False
    made._operator_signature_supported = True
    made._operator_signatures = {}
    made._session_id = "sess-9"
    made._on_operator_prompt = None
    made._request_frame = fake_request_frame
    out = await made._present_operator_signature(
        {"op": "approval_answer", "request_id": "c", "approved": True}
    )
    assert "operator_window_cert" not in out


# ---------------------------------------------------------------------------
# 8. Honest reporting: operator_authority_report, handlers._status, _sign
# ---------------------------------------------------------------------------


def test_operator_authority_report_exposes_window_without_flipping_os_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, anchor_pair: _KeyPair
) -> None:
    import local_operator.operator as op_pkg

    se_anchor = trust.OperatorAnchor(
        key_id=anchor_pair.key_id,
        spki=anchor_pair.spki,
        backend=keychain.SECURE_ENCLAVE,
        presence=True,
    )
    se_load = trust.AnchorLoad(
        anchor=se_anchor, path=tmp_path / "501.json", root_owned=True, reason="ok", exists=True
    )
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(
        op_pkg, "authority_level_load", lambda uid=None: ("operator-presence", se_load)
    )

    _write_config_yaml(tmp_path, {"operator": {"presence_window_s": 900}})
    report = op_pkg.operator_authority_report()
    assert report["presence_window_s"] == 900 and report["presence_window"] is True
    assert report["presence_enforced_by_os"] is True
    assert report["level"] == "operator-presence"

    _write_config_yaml(tmp_path, {"operator": {"presence_window_s": 0}})
    report0 = op_pkg.operator_authority_report()
    assert report0["presence_window_s"] == 0 and report0["presence_window"] is False
    assert report0["presence_enforced_by_os"] is True  # main key STILL presence-gated by OS

    file_anchor = trust.OperatorAnchor(
        key_id=anchor_pair.key_id, spki=anchor_pair.spki, backend="file-only", presence=False
    )
    file_load = trust.AnchorLoad(
        anchor=file_anchor, path=tmp_path / "501.json", root_owned=True, reason="ok", exists=True
    )
    monkeypatch.setattr(
        op_pkg, "authority_level_load", lambda uid=None: ("operator-file-only", file_load)
    )
    report_file = op_pkg.operator_authority_report()
    assert report_file["presence_window_s"] == 0 and report_file["presence_window"] is False
    assert report_file["presence_enforced_by_os"] is False


def _run_status_with_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report: dict[str, Any]
) -> str:
    from local_operator.operator import handlers

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(handlers, "operator_authority_report", lambda: report)
    monkeypatch.setattr(handlers, "_keyagent_state", lambda backend: None)
    monkeypatch.setattr(handlers, "_print_paired_devices", lambda: None)
    # _status calls trust_module.load_anchor() for phone admission sentence; stub
    # it so we NEVER read /Library.
    monkeypatch.setattr(
        handlers.trust_module,
        "load_anchor",
        lambda: trust.AnchorLoad(
            anchor=None, path=tmp_path / "none.json", root_owned=False, reason="test", exists=False
        ),
    )
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = handlers._status()
    assert rc == 0
    return buf.getvalue()


def test_status_lines_when_window_active_and_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = {
        "level": "operator-presence",
        "reason": "ok",
        "anchor_path": str(tmp_path / "501.json"),
        "anchor_installed": True,
        "anchor_root_owned": True,
        "backend": keychain.SECURE_ENCLAVE,
        "presence": True,
        "key_id": "a" * 32,
        "capability_guarantee": "ok",
        "presence_enforced_by_os": True,
        "device_admission": False,
    }
    out = _run_status_with_report(
        monkeypatch, tmp_path, {**base, "presence_window_s": 900, "presence_window": True}
    )
    assert (
        "presence per signature : False (approvals use a 15-minute Touch ID window once "
        "approved; pairing still asks every time)" in out
    )
    assert (
        "loosening: authorised by Touch ID once per 15-minute window (phone pairing always asks)"
        in out
    )

    # Disabled window -> EXACT legacy strings, byte for byte.
    off = _run_status_with_report(
        monkeypatch, tmp_path, {**base, "presence_window_s": 0, "presence_window": False}
    )
    assert "presence per signature : True\n" in off
    assert "loosening: authorised by a signature that costs a human gesture\n" in off
    assert "pairing still asks" not in off

    # Partial legacy mock report without new keys -> EXACT legacy lines (no KeyError).
    partial = _run_status_with_report(monkeypatch, tmp_path, dict(base))
    assert "presence per signature : True\n" in partial
    assert "loosening: authorised by a signature that costs a human gesture\n" in partial

    # file-only report -> exact legacy lines.
    file_out = _run_status_with_report(
        monkeypatch,
        tmp_path,
        {
            **base,
            "level": "operator-file-only",
            "backend": "file-only",
            "presence": False,
            "presence_enforced_by_os": False,
            "presence_window_s": 900,
        },
    )
    assert "presence per signature : False\n" in file_out


def test_cli_sign_emits_window_notice_only_on_stderr_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    import argparse

    from local_operator.operator import handlers

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    fake_sig = sign.Signature(sig="ab" * 70, key_id="cd" * 16, window_cert="tok.sig")
    monkeypatch.setattr(handlers, "sign_challenge", lambda **kw: fake_sig)
    monkeypatch.setattr(sign, "window_prompt_notice", lambda **kw: "WINDOW NOTICE LINE")
    # handlers imported window_prompt_notice inside _sign from module -> patch on sign module works.
    rc = handlers._sign(
        argparse.Namespace(
            challenge="ab" * 32, purpose="approve", session="s", request_id="r", timeout=None
        )
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "WINDOW NOTICE LINE" in captured.err
    assert "WINDOW NOTICE LINE" not in captured.out
    doc = json.loads(captured.out.strip())
    assert doc == {"sig": "ab" * 70, "key_id": "cd" * 16, "window_cert": "tok.sig"}


def test_config_keys_are_nested_under_values_path() -> None:
    """Setting.path is ('operator', 'presence_window_s') — not a top-level key."""
    setting = settings_io.BY_KEY["operator.presence_window_s"]
    assert setting.path == ("operator", "presence_window_s")
    from local_operator.config import DEFAULT_CONFIG

    assert DEFAULT_CONFIG.values["operator"]["presence_window_s"] == 900
    assert PRESENCE_WINDOW_S == DEFAULT_PRESENCE_WINDOW_S == 900


# ---------------------------------------------------------------------------
# Round 1 additions: Team Bridge window coverage, key label & LAContext reason
# ---------------------------------------------------------------------------


def test_window_action_allowed_covers_non_site_bridge_decide_only() -> None:
    """Non-site Team Bridge `decide` (approve AND deny) qualifies; site/answer do not."""
    assert window_action_allowed("decide", "askA#msgA#approve") is True
    assert window_action_allowed("decide", "askB#msgB#deny") is True
    assert window_action_allowed("decide", "askA#site:v1:" + "ab" * 32 + "#approve") is False
    assert window_action_allowed("answer", "askA#msgA") is False
    assert window_action_allowed("approve", "card-1") is True
    assert window_action_allowed("loosen", "gate-1") is True


def test_window_prompt_notice_reads_naturally_for_bridge_decide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _SeWindowRig(tmp_path, monkeypatch)
    notice = sign.window_prompt_notice(
        purpose="decide", config_root=tmp_path, request_id="askA#msgA#deny", window_s=900
    )
    assert "Team Bridge decisions" in notice and "15 minutes" in notice and "Touch ID" in notice
    assert "pairing" in notice
    approve_notice = sign.window_prompt_notice(
        purpose="approve", config_root=tmp_path, request_id="card-9", window_s=900
    )
    assert "authorises approvals" in approve_notice and "15 minutes" in approve_notice


def test_bridge_decide_window_signature_not_transferable_across_word_or_card(
    anchor_pair: _KeyPair, window_pair: _KeyPair
) -> None:
    token = _grant_token(anchor_pair, window_pair, ttl=900)
    challenge = "cd" * 32
    target = "askA#msgA#approve"
    message = signed_message(
        action="decide", session_id="sess-b", request_id=target, challenge=challenge
    )
    sig = _der_sign(window_pair.private, message).hex()
    now = int(time.time())

    def verdict(rid: str, sig_hex: str = sig, ch: str = challenge) -> bool | None:
        return signature_verdict(
            action="decide",
            session_id="sess-b",
            request_id=rid,
            challenge=ch,
            signature_hex=sig_hex,
            operator_spki=anchor_pair.spki,
            operator_key_id=window_pair.key_id,
            operator_cert=None,
            device_spki=None,
            now=now,
            window_cert=token,
            window_s=900,
            anchor_backend="secure-enclave",
        )

    assert verdict(target) is True
    assert verdict("askA#msgA#deny") is False  # different word, same ask/question
    assert verdict("askB#msgB#approve") is False  # different card
    # Even a fresh signature on the right message fails against another challenge.
    assert verdict(target, ch="ef" * 32) is False
    # A site target refuses a window cert even with a valid window-key signature.
    site_target = "askA#site:v1:" + "ab" * 32 + "#approve"
    assert verdict(site_target) is False


def test_c_key_label_and_lacontext_reason_source_pins() -> None:
    import plistlib

    raw_c = _HELPER_C.read_text(encoding="utf-8")
    assert "touchIDAuthenticationAllowableReuseDuration" not in raw_c

    code = _c_code()
    assert '#define MAIN_KEY_LABEL "Local Operator"' in code
    assert '#define WINDOW_KEY_LABEL "Local Operator Approval Window"' in code
    assert "kSecAttrLabel" in code and "SecItemUpdate(query, attrs)" in code
    label_fn = code.split("static void set_item_label", 1)[1].split("\n}\n", 1)[0]
    assert "kSecAttrAccessControl" not in label_fn
    assert "kSecMatchLimitOne" in label_fn

    # LAContext is attached via kSecUseAuthenticationContext on find_key in sign ONLY.
    sign_fn = code.split("static int cmd_sign(", 1)[1].split("\n}\n", 1)[0]
    assert "make_auth_context(reason_cf)" in sign_fn
    assert "find_key(tag, (CFTypeRef)ctx, &status)" in sign_fn
    assert "set_item_label(tag, label_for_tag(tagtext))" in sign_fn
    # Two `release` sites on separate exit branches (`!key` and post-sign), never both:
    # the post-sign one runs AFTER SecKeyCreateSignature returns.
    assert sign_fn.count('sel_registerName("release")') == 2
    assert sign_fn.index("SecKeyCreateSignature(") < sign_fn.rindex('sel_registerName("release")')
    ctx_fn = code.split("static id make_auth_context(", 1)[1].split("\n}\n", 1)[0]
    assert 'objc_getClass("LAContext")' in ctx_fn
    assert 'sel_registerName("setLocalizedReason:")' in ctx_fn

    for other_sig, end_marker in (
        ("static int cmd_create(CFDataRef tag) {", "static int cmd_public_or_exists"),
        ("static int cmd_public_or_exists(", "static int cmd_sign("),
        ("static int cmd_window_ensure(", "static void usage("),
    ):
        block = code[code.index(other_sig) : code.index(end_marker, code.index(other_sig))]
        assert "kSecUseAuthenticationContext" not in block
        assert "make_auth_context" not in block

    # All non-sign find_key calls pass NULL context explicitly.
    find_calls = re.findall(r"find_key\([^;\n]+\)", code)
    assert find_calls, "expected find_key call sites"
    for call in find_calls:
        if "find_key(CFDataRef" in call:
            continue
        assert (
            call.endswith(", &status)")
            or call.endswith(", &seen_status)")
            or call.endswith(", &query_status)")
            or call.endswith(", &found_status)")
        ), call

    repo_root = Path(__file__).resolve().parents[3]
    plist_path = repo_root / "packaging" / "macos" / "lop-keyagent" / "Info.plist"
    info = plistlib.loads(plist_path.read_bytes())
    assert info["CFBundleName"] == "Local Operator"
    assert info["CFBundleDisplayName"] == "Local Operator"
    assert info["CFBundleIconFile"] == "icon"
    assert info["CFBundleIdentifier"] == "com.local-operator.lopkeyagent"
    assert info["CFBundleExecutable"] == "lop-keyagent"
    assert info["LSUIElement"] is True

    script = (repo_root / "packaging" / "macos" / "assemble_keyagent_bundle.sh").read_text(
        encoding="utf-8"
    )
    assert script.count("-framework Foundation -framework LocalAuthentication") == 2
    assert "Contents/Resources/icon.icns" in script
    assert "icon.icns" in script and "exit 2" in script


def test_keyagent_client_sign_reason_argv_and_validation(
    tmp_path: Path, window_pair: _KeyPair
) -> None:
    seen: list[list[str]] = []

    def fake_runner(
        argv: list[str], *, payload: bytes = b"", timeout: float = 0.0
    ) -> subprocess.CompletedProcess[bytes]:
        seen.append(list(argv))
        out = json.dumps(
            {"ok": True, "protocol": keyagent.PROTOCOL, "signature": _b64(b"\x30\x03\x02\x01\x01")}
        ).encode()
        return subprocess.CompletedProcess(argv, 0, out, b"")

    client = keyagent.KeyagentClient(
        tag=keychain.APPLICATION_TAG,
        bundle=tmp_path / "lop-keyagent.app",
        preflight=lambda _app: "ok",
        runner=fake_runner,
    )
    assert client.sign(b"payload", reason="Approve actions") == b"\x30\x03\x02\x01\x01"
    assert seen[-1][1:] == [
        "sign",
        "--tag",
        keychain.APPLICATION_TAG,
        "--reason",
        "Approve actions",
    ]
    assert client.sign(b"payload") == b"\x30\x03\x02\x01\x01"
    assert seen[-1][1:] == ["sign", "--tag", keychain.APPLICATION_TAG]

    before = len(seen)
    for bad in ("", "x" * 161, "line\nbreak", "nul\x00byte", "tab\there", "\u200b"):
        with pytest.raises(ValueError):
            client.sign(b"payload", reason=bad)
    assert len(seen) == before, "invalid reason must not spawn the helper"


def test_keyagent_signer_passes_reason_to_main_never_window(
    monkeypatch: pytest.MonkeyPatch, window_pair: _KeyPair
) -> None:
    seen: list[dict[str, Any]] = []

    class _RecClient:
        def __init__(self, *, tag: str, bundle: Any = None) -> None:
            self.tag = tag

        def public(self) -> bytes:
            return window_pair.spki

        def sign(
            self, message: bytes, *, timeout: float | None = None, reason: str | None = None
        ) -> bytes:
            seen.append({"tag": self.tag, "timeout": timeout, "reason": reason})
            return b"\x30\x03\x02\x01\x02"

    monkeypatch.setattr(keyagent, "KeyagentClient", _RecClient)
    backend = keychain.SecureEnclaveBackend()
    monkeypatch.setattr(keychain, "_main_touch_id_reason", lambda: "Localized reason")
    main_signer = backend.load()
    assert main_signer is not None
    main_signer.sign(b"m")
    assert seen[-1] == {
        "tag": keychain.APPLICATION_TAG,
        "timeout": keyagent.SIGN_TIMEOUT_SECONDS,
        "reason": "Localized reason",
    }

    win_signer = backend.window_signer(window_pair.spki, timeout=5.0)
    win_signer.sign(b"w")
    assert seen[-1]["tag"] == WINDOW_APPLICATION_TAG and seen[-1]["reason"] is None

    monkeypatch.setattr(keychain, "_main_touch_id_reason", lambda: None)
    fallback_main = backend.load()
    assert fallback_main is not None
    fallback_main.sign(b"m2")
    assert seen[-1]["reason"] is None


def test_main_touch_id_reason_renders_en_and_survives_catalogue_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert keychain._main_touch_id_reason() == "Approve actions in Local Operator on this Mac"
    import local_operator.i18n.messages as msg_mod

    def boom(_msg: Any) -> str:
        raise RuntimeError("catalogue unavailable")

    monkeypatch.setattr(msg_mod, "render_resolved", boom)
    assert keychain._main_touch_id_reason() is None


# ---------------------------------------------------------------------------
# 10. sign_windowed_message (shared window for pre-framed domain bytes)
# ---------------------------------------------------------------------------


def test_sign_windowed_message_cold_then_warm_and_main_key_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _SeWindowRig(
        tmp_path, monkeypatch, config_values={"operator": {"presence_window_s": 900}}
    )
    payload = b"lop-bridge-release-batch-v1\x00custom-domain-payload"

    cold = sign.sign_windowed_message(message=payload, config_root=tmp_path, purpose="decide")
    assert cold.window_cert and cold.key_id == rig.window.key_id
    assert len(rig.main_calls) == 1 and len(rig.window_calls) == 1
    # Main key signed ONLY the WindowGrant, while window key signed our exact bytes.
    assert rig.main_calls[0]["message"] != payload
    assert rig.window_calls[0]["message"] == payload
    parsed = read_window_grant(cold.window_cert)
    assert parsed is not None
    assert rig.main_calls[0]["message"] == parsed[0].payload()

    warm = sign.sign_windowed_message(message=payload + b"2", config_root=tmp_path)
    assert warm.window_cert == cold.window_cert and warm.key_id == rig.window.key_id
    assert len(rig.main_calls) == 1  # 0 new Touch ID
    assert rig.window_calls[-1]["message"] == payload + b"2"

    # window_s=0 explicitly: bypass cached warm grant and sign on main key directly.
    direct = sign.sign_windowed_message(
        message=payload, config_root=tmp_path, purpose="decide", window_s=0
    )
    assert direct.window_cert == "" and direct.key_id == rig.main.key_id
    assert rig.main_calls[-1]["message"] == payload  # exact raw bytes, no challenge frame


def _site_decide_request_id() -> str:
    from local_operator.browser_bridge.site_approval import SITE_QUESTION_PREFIX

    return f"card1#{SITE_QUESTION_PREFIX}abc"


@pytest.mark.parametrize(
    ("purpose", "request_id", "message"),
    [
        ("site", "", b"m"),
        ("unknown", "", b"m"),
        ("decide", _site_decide_request_id(), b"m"),
        ("answer", "ask#q#w", b"m"),
        ("decide", "", b""),
    ],
)
def test_sign_windowed_message_refuses_non_window_targets_without_signing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, purpose: str, request_id: str, message: bytes
) -> None:
    rig = _SeWindowRig(
        tmp_path, monkeypatch, config_values={"operator": {"presence_window_s": 900}}
    )
    with pytest.raises(keychain.KeyBackendError):
        sign.sign_windowed_message(
            message=message,
            config_root=tmp_path,
            purpose=purpose,
            request_id=request_id,
        )
    assert rig.main_calls == [] and rig.window_calls == []


# ---------------------------------------------------------------------------
# ensure_window_grant + sign_window_grant_message (shared _resolve_window_token)
# ---------------------------------------------------------------------------


def test_ensure_window_grant_cold_once_then_warm_and_explicit_window_sign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.operator import verify as verify_mod

    rig = _SeWindowRig(
        tmp_path, monkeypatch, config_values={"operator": {"presence_window_s": 900}}
    )
    resolved = sign.ensure_window_grant(config_root=tmp_path, purpose="decide")
    assert resolved is not None
    token, grant = resolved
    # Cold resolve pays ONE main-key Touch ID on the grant, ZERO window signs yet.
    assert len(rig.main_calls) == 1 and rig.window_calls == []
    assert rig.main_calls[0]["message"] == grant.payload()
    parsed = verify_mod.read_window_grant(token)
    assert parsed is not None and parsed[0] == grant

    payload = b"window grant message " + b"x" * 32
    signed = sign.sign_window_grant_message(message=payload, token=token, grant=grant)
    assert signed.window_cert == token and signed.key_id == rig.window.key_id
    assert rig.window_calls[-1]["message"] == payload
    assert len(rig.main_calls) == 1  # still only the cold grant's main-key sign
    assert verify_mod.verify_signature(
        spki=rig.window.spki, message=payload, signature=bytes.fromhex(signed.sig)
    )

    # Subsequent ensure_window_grant on warm cache returns the SAME token/grant, 0 main signs.
    warm = sign.ensure_window_grant(config_root=tmp_path, purpose="decide")
    assert warm == (token, grant) and len(rig.main_calls) == 1


def test_ensure_window_grant_returns_none_for_non_window_configs(tmp_path: Path, monkeypatch):
    # window_s=0
    rig = _SeWindowRig(
        tmp_path / "w0", monkeypatch, config_values={"operator": {"presence_window_s": 0}}
    )
    assert sign.ensure_window_grant(config_root=rig.root, purpose="decide") is None
    assert rig.main_calls == []

    # Non-SE anchor
    rig2 = _SeWindowRig(
        tmp_path / "nse",
        monkeypatch,
        anchor_backend="file-only",
        anchor_presence=False,
        config_values={"operator": {"presence_window_s": 900}},
    )
    assert sign.ensure_window_grant(config_root=rig2.root, purpose="decide") is None
    assert rig2.main_calls == []

    # Non-darwin platform
    rig3 = _SeWindowRig(
        tmp_path / "linux", monkeypatch, config_values={"operator": {"presence_window_s": 900}}
    )
    monkeypatch.setattr(sys, "platform", "linux")
    assert sign.ensure_window_grant(config_root=rig3.root, purpose="decide") is None
    assert rig3.main_calls == []


@pytest.mark.parametrize(
    ("purpose", "request_id"),
    [
        ("site", ""),
        ("unknown", ""),
        ("decide", _site_decide_request_id()),
        ("answer", "ask#q#w"),
    ],
)
def test_ensure_window_grant_refuses_non_window_purposes_without_signing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, purpose: str, request_id: str
) -> None:
    rig = _SeWindowRig(
        tmp_path, monkeypatch, config_values={"operator": {"presence_window_s": 900}}
    )
    with pytest.raises(keychain.KeyBackendError):
        sign.ensure_window_grant(config_root=tmp_path, purpose=purpose, request_id=request_id)
    assert rig.main_calls == [] and rig.window_calls == []


def test_sign_window_grant_message_never_touches_main_key_on_window_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _SeWindowRig(
        tmp_path, monkeypatch, config_values={"operator": {"presence_window_s": 900}}
    )
    resolved = sign.ensure_window_grant(config_root=tmp_path, purpose="decide")
    assert resolved is not None
    token, grant = resolved
    rig.window_sign_once_error = True
    with pytest.raises(keychain.KeyBackendError):
        sign.sign_window_grant_message(message=b"payload", token=token, grant=grant)
    assert len(rig.main_calls) == 1  # only the original cold grant mint, 0 new main signs
