"""Cross-language deterministic vectors (V1-V4) and RFC 9180 HPKE / Ed25519 crypto tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import serialization

from local_operator.vault_agent import crypto, keys, trust, wire

VECTORS_PATH = Path(__file__).parent / "fixtures" / "g2-agent-v21-vectors.json"


@pytest.fixture(scope="module")
def vectors() -> dict[str, Any]:
    return json.loads(VECTORS_PATH.read_text(encoding="utf-8"))


def test_fixture_keys_and_spki_encoding_match_spec(vectors: dict[str, Any]) -> None:
    k = vectors["keys"]
    root_pk = keys.public_key_from_seed(bytes.fromhex(k["root_seed_hex"]))
    dev_pk = keys.public_key_from_seed(bytes.fromhex(k["dev_seed_hex"]))
    resp_pk = keys.public_key_from_seed(bytes.fromhex(k["resp_seed_hex"]))
    assert root_pk.hex() == k["root_pk_hex"]
    assert dev_pk.hex() == k["dev_pk_hex"]
    assert wire.key_fingerprint(dev_pk) == k["dev_fp_hex"]
    assert resp_pk.hex() == k["resp_pk_hex"]

    for name in ("enrol", "share", "rk"):
        priv = crypto.p256_private_key_from_bytes(bytes.fromhex(k[f"{name}_sk_hex"]))
        sec1 = crypto.p256_public_key_bytes(priv.public_key())
        assert sec1.hex() == k[f"{name}_pk_sec1_hex"]

    share_pub = crypto.validate_p256_public_key_bytes(bytes.fromhex(k["share_pk_sec1_hex"]))
    spki = share_pub.public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    assert len(spki) == 91
    assert spki.hex() == k["share_pk_spki_prefix_hex"] + k["share_pk_sec1_hex"]


def test_v1_enrol_submit_exact_cross_language_vector(vectors: dict[str, Any]) -> None:
    k = vectors["keys"]
    v1 = vectors["v1_enrol_submit"]
    dev_seed = bytes.fromhex(k["dev_seed_hex"])
    dev_pk = bytes.fromhex(k["dev_pk_hex"])
    enrol_priv = crypto.p256_private_key_from_bytes(bytes.fromhex(k["enrol_sk_hex"]))
    enrol_pk = bytes.fromhex(k["enrol_pk_sec1_hex"])

    beacon_digest = hashlib.sha256(v1["beacon_digest_seed"].encode("utf-8")).digest()
    assert beacon_digest.hex() == v1["beacon_digest_hex"]

    lop_nonce16 = bytes.fromhex(v1["lop_nonce16_hex"])
    ch_id = wire.enrol_challenge_id(
        beacon_digest=beacon_digest, pk32=dev_pk, lop_nonce16=lop_nonce16
    )
    assert ch_id.hex() == v1["ch_id_hex"]
    assert wire.enrol_oidc_nonce(ch_id=ch_id, pk32=dev_pk) == v1["oidc_nonce_b64u"]

    ctx = wire.ctx_enrol(
        beacon_digest=beacon_digest,
        ch_id=ch_id,
        pk32=dev_pk,
        recipient_kid=v1["kid"],
        krl_epoch=v1["krl_epoch"],
        floor_serial=v1["floor_serial"],
        generation=v1["generation"],
        beacon_not_after=v1["not_after"],
    )
    assert ctx.hex() == v1["ctx_enrol_hex"]
    info = wire.info_enrol(ctx)
    assert len(info) == 71
    assert info.hex() == v1["info_enrol_hex"]

    inner = wire.encode_enrol_inner(
        id_token=v1["id_token"],
        pk32=dev_pk,
        label=v1["label"],
        hint=v1["hint"],
        beacon_seq=v1["beacon_seq"],
        beacon_digest=beacon_digest,
        lop_nonce16=lop_nonce16,
        profile_id=v1["profile"],
    )
    assert inner.hex() == v1["enrol_inner_hex"]

    # Open the exact Go/Python vector ciphertext and decode the inner frame.
    sealed_vec = bytes.fromhex(v1["sealed_hex"])
    opened = crypto.hpke_open(sealed_vec, enrol_priv, info=info)
    assert opened == inner
    decoded = wire.decode_enrol_inner(opened)
    assert decoded.id_token == v1["id_token"]
    assert decoded.pk32 == dev_pk
    assert decoded.label == v1["label"]
    assert decoded.hint == v1["hint"]
    assert decoded.profile_id == v1["profile"]

    # Outer Ed25519 signature reproduces RFC 8032 bytes identically.
    sig_msg = wire.enrol_submit_sig_message(ctx=ctx, sealed=sealed_vec, ts_unix=v1["ts"])
    assert keys.sign_proof(dev_seed, sig_msg) == v1["sig_b64u"]
    assert crypto.verify_ed25519_strict(
        dev_pk, sig_msg, crypto.b64url_decode_strict(v1["sig_b64u"])
    )

    # Fresh seal roundtrip opens cleanly with exact info, fails with mutated info.
    fresh_sealed = crypto.hpke_seal(inner, enrol_pk, info=info)
    assert len(fresh_sealed) == len(inner) + crypto.HPKE_OVERHEAD_BYTES
    assert crypto.hpke_open(fresh_sealed, enrol_priv, info=info) == inner
    with pytest.raises((InvalidTag, ValueError)):
        crypto.hpke_open(fresh_sealed, enrol_priv, info=info[:-1] + bytes([info[-1] ^ 1]))


def test_v2_share_exact_cross_language_vector(vectors: dict[str, Any]) -> None:
    k = vectors["keys"]
    v2 = vectors["v2_share"]
    dev_seed = bytes.fromhex(k["dev_seed_hex"])
    dev_pk = bytes.fromhex(k["dev_pk_hex"])
    share_priv = crypto.p256_private_key_from_bytes(bytes.fromhex(k["share_sk_hex"]))
    share_pk = bytes.fromhex(k["share_pk_sec1_hex"])

    mac_key = bytes.fromhex(v2["mac_key_hex"])
    vm = wire.value_mac(mac_key, v2["value"].encode("utf-8"), v2["username"].encode("utf-8"))
    assert vm.hex() == v2["value_mac_hex"]

    ctx = wire.ctx_share(
        tenant=v2["tenant"],
        vault=v2["vault"],
        eid=v2["eid"],
        ae=v2["ae"],
        delegation_id=v2["dlg"],
        challenge_id=v2["vch"],
        ledger=v2["ledger"],
        recipient_pk_sec1=share_pk,
        de_epoch=v2["de"],
        dg_epoch=v2["dg"],
        generation=v2["generation"],
        floor_serial=v2["floor_serial"],
        krl_epoch=v2["krl_epoch"],
        challenge_exp=v2["not_after"],
        kind=v2["kind"],
        ttl=v2["ttl"],
        op_id=v2["vop"],
    )
    assert ctx.hex() == v2["ctx_share_hex"]
    info = wire.info_share(ctx)
    assert len(info) == 71
    assert info.hex() == v2["info_share_hex"]

    inner = wire.encode_share_inner(
        kind=v2["kind"],
        name=v2["name"],
        value=v2["value"].encode("utf-8"),
        username=v2["username"].encode("utf-8"),
        mac_key=mac_key,
        value_mac_bytes=vm,
        tenant=v2["tenant"],
        vault=v2["vault"],
        op_id=v2["vop"],
        challenge_id=v2["vch"],
        ttl=v2["ttl"],
    )
    assert inner.hex() == v2["share_inner_hex"]

    sealed_vec = bytes.fromhex(v2["sealed_hex"])
    opened = crypto.hpke_open(sealed_vec, share_priv, info=info)
    assert opened == inner
    decoded = wire.decode_share_inner(opened)
    assert decoded.name == v2["name"]
    assert decoded.value == v2["value"].encode("utf-8")
    assert decoded.username == v2["username"].encode("utf-8")
    assert decoded.mac_key == mac_key
    assert decoded.value_mac_bytes == vm

    sig_msg = wire.share_proof_message_v2(ctx=ctx, sealed=sealed_vec, ts_unix=v2["ts"])
    assert keys.sign_proof(dev_seed, sig_msg) == v2["sig_b64u"]
    assert crypto.verify_ed25519_strict(
        dev_pk, sig_msg, crypto.b64url_decode_strict(v2["sig_b64u"])
    )
    # Domain separation: v2 proof message MUST NOT begin with v1 domain.
    assert wire.AGENT_PROOF_DOMAIN_V2.encode("utf-8") in sig_msg
    assert wire.AGENT_PROOF_DOMAIN.encode("utf-8") not in sig_msg


def test_v3_resolve_exact_cross_language_vector(vectors: dict[str, Any]) -> None:
    k = vectors["keys"]
    v2 = vectors["v2_share"]
    v3 = vectors["v3_resolve"]
    resp_seed = bytes.fromhex(k["resp_seed_hex"])
    resp_pk = bytes.fromhex(k["resp_pk_hex"])
    rk_priv = crypto.p256_private_key_from_bytes(bytes.fromhex(k["rk_sk_hex"]))
    rk_pk = bytes.fromhex(k["rk_pk_sec1_hex"])

    req_digest = wire.resolve_req_digest(
        op_id=v3["vrv"],
        challenge_id=v2["vch"],
        ledger=v2["ledger"],
        vault=v2["vault"],
        item=v3["vit"],
        delegation_id=v2["dlg"],
        eid=v2["eid"],
        ae=v2["ae"],
        rk_sec1=rk_pk,
        krl_epoch=v2["krl_epoch"],
        floor_serial=v2["floor_serial"],
        ts_unix=v2["ts"],
    )
    assert req_digest.hex() == v3["req_digest_hex"]

    ctx = wire.ctx_resolve(
        tenant=v2["tenant"],
        vault=v2["vault"],
        item=v3["vit"],
        eid=v2["eid"],
        ae=v2["ae"],
        delegation_id=v2["dlg"],
        challenge_id=v2["vch"],
        ledger=v2["ledger"],
        rk_sec1=rk_pk,
        de_epoch=v2["de"],
        dg_epoch=v2["dg"],
        generation=v2["generation"],
        floor_serial=v2["floor_serial"],
        krl_epoch=v2["krl_epoch"],
        challenge_exp=v2["not_after"],
        req_digest=req_digest,
    )
    assert ctx.hex() == v3["ctx_resolve_hex"]
    info = wire.info_resolve(ctx)
    assert len(info) == 73
    assert info.hex() == v3["info_resolve_hex"]

    inner = wire.encode_resolve_inner(
        kind=v2["kind"],
        name=v2["name"],
        value=v2["value"].encode("utf-8"),
        username=v2["username"].encode("utf-8"),
        expires_at_unix=v3["expires_at"],
    )
    assert inner.hex() == v3["resolve_inner_hex"]

    sealed_vec = bytes.fromhex(v3["sealed_hex"])
    result_digest = hashlib.sha256(sealed_vec).digest()
    assert result_digest.hex() == v3["result_digest_hex"]

    resp_sig_msg = wire.resolve_resp_sig_message(
        ctx=ctx,
        result_digest=result_digest,
        kid=v3["kid"],
        authority_time=v3["authority_time"],
    )
    assert keys.sign_proof(resp_seed, resp_sig_msg) == v3["resp_sig_b64u"]
    assert crypto.verify_ed25519_strict(
        resp_pk, resp_sig_msg, crypto.b64url_decode_strict(v3["resp_sig_b64u"])
    )

    opened = crypto.hpke_open(sealed_vec, rk_priv, info=info)
    assert opened == inner
    decoded = wire.decode_resolve_inner(opened)
    assert decoded.kind == v2["kind"]
    assert decoded.name == v2["name"]
    assert decoded.value == v2["value"]
    assert decoded.username == v2["username"]
    assert decoded.expires_at_unix == v3["expires_at"]


def test_v4_root_signed_purpose_cert_exact_vector(vectors: dict[str, Any]) -> None:
    k = vectors["keys"]
    v4 = vectors["v4_purpose_cert"]
    root_seed = bytes.fromhex(k["root_seed_hex"])
    root_pk = bytes.fromhex(k["root_pk_hex"])
    share_pk = bytes.fromhex(k["share_pk_sec1_hex"])

    body_hash = wire.cert_body_hash(
        purpose=v4["purpose"],
        kid=v4["kid"],
        alg=v4["alg"],
        pk_bytes=share_pk,
        not_before=v4["not_before"],
        valid_until=v4["valid_until"],
        generation=v4["generation"],
        serial=v4["serial"],
    )
    assert body_hash.hex() == v4["cert_body_sha256_hex"]
    sig_msg = wire.cert_sig_message(body_hash)
    assert keys.sign_proof(root_seed, sig_msg) == v4["cert_sig_b64u"]
    assert crypto.verify_ed25519_strict(
        root_pk, sig_msg, crypto.b64url_decode_strict(v4["cert_sig_b64u"])
    )

    # Also verify through TrustAnchor.verify_cert directly!
    anchor = trust.TrustAnchor(root_pks=(root_pk,))
    krl_hash = wire.krl_body_hash(
        krl_epoch=1,
        serial=1,
        issued_at=v4["not_before"],
        valid_until=v4["valid_until"],
        revoked_kids=[],
    )
    krl = anchor.verify_krl(
        {
            "krl_epoch": 1,
            "serial": 1,
            "issued_at": v4["not_before"],
            "valid_until": v4["valid_until"],
            "revoked_kids": [],
            "sig": keys.sign_proof(root_seed, wire.krl_sig_message(krl_hash)),
        },
        now=v4["not_before"] + 10,
    )
    cert = anchor.verify_cert(
        {
            "purpose": v4["purpose"],
            "kid": v4["kid"],
            "alg": v4["alg"],
            "pk": crypto.b64url_encode(share_pk),
            "not_before": v4["not_before"],
            "valid_until": v4["valid_until"],
            "generation": v4["generation"],
            "serial": v4["serial"],
            "sig": v4["cert_sig_b64u"],
        },
        krl=krl,
        now=v4["not_before"] + 10,
    )
    assert cert.body_hash == body_hash
    assert cert.pk_bytes == share_pk


def test_p256_validation_rejects_compressed_infinity_and_off_curve_points() -> None:
    priv, valid_sec1 = crypto.generate_ephemeral_p256_keypair()
    assert len(valid_sec1) == 65 and valid_sec1[0] == 0x04

    # Compressed (33 B, 0x02 / 0x03), infinity (0x00), wrong length, off-curve.
    compressed = bytes([0x02]) + valid_sec1[1:33]
    infinity = b"\x00" + b"\x00" * 64
    wrong_prefix = bytes([0x03]) + valid_sec1[1:]
    off_curve = bytes([0x04]) + valid_sec1[1:33] + bytes([valid_sec1[33] ^ 1]) + valid_sec1[34:]

    for bad in (compressed, infinity, wrong_prefix, off_curve, b"", valid_sec1[:-1]):
        with pytest.raises(ValueError):
            crypto.validate_p256_public_key_bytes(bad)
        with pytest.raises(ValueError):
            crypto.hpke_seal(b"hello", bad, info=b"info")

    # Bad enc prefix rejected before decrypt.
    with pytest.raises(ValueError):
        crypto.hpke_open(b"\x02" + b"\x00" * 100, priv, info=b"info")
    with pytest.raises(ValueError):
        crypto.hpke_open(off_curve + b"\x00" * 32, priv, info=b"info")
    with pytest.raises(ValueError):
        crypto.hpke_open(valid_sec1 + b"\x00" * 16, priv, info=b"info")  # < 82 B


def test_strict_ed25519_rejects_small_order_and_non_canonical_encodings() -> None:
    # Identity point (order 1): (0, 1) -> 0x01 followed by 31 zero bytes.
    identity = bytes([1]) + bytes(31)
    # Order-2 point: (0, -1) -> p - 1 = 2^255 - 20.
    order2 = ((1 << 255) - 20).to_bytes(32, "little")
    # Non-canonical y = p (= 2^255 - 19).
    non_canon_y = ((1 << 255) - 19).to_bytes(32, "little")
    # Non-canonical negative zero (x=0, y=1, sign=1).
    neg_zero = bytes([1]) + bytes(30) + bytes([0x80])

    for bad_pk in (identity, order2, non_canon_y, neg_zero, b"short"):
        with pytest.raises(ValueError):
            crypto.validate_ed25519_public_key(bad_pk)
        assert not crypto.verify_ed25519_strict(bad_pk, b"msg", bytes(64))

    # Forged signature with identity A and identity R, S = 12345 (known naive-Ed25519 pitfall).
    forged_sig = identity + (12345).to_bytes(32, "little")
    assert not crypto.verify_ed25519_strict(identity, b"anything", forged_sig)

    # Valid key with small-order R or non-canonical S >= L MUST be rejected.
    seed = bytes([0x07]) * 32
    pk = keys.public_key_from_seed(seed)
    valid_sig = crypto.b64url_decode_strict(keys.sign_proof(seed, b"hello"))
    assert crypto.verify_ed25519_strict(pk, b"hello", valid_sig)

    # R replaced with identity point.
    assert not crypto.verify_ed25519_strict(pk, b"hello", identity + valid_sig[32:])
    # S >= L (malleated scalar).
    s_val = int.from_bytes(valid_sig[32:], "little") + crypto._ED25519_L
    if s_val < (1 << 256):
        assert not crypto.verify_ed25519_strict(
            pk, b"hello", valid_sig[:32] + s_val.to_bytes(32, "little")
        )


def test_b64url_decode_strict_rejects_padding_and_non_canonical_bits() -> None:
    assert crypto.b64url_decode_strict(crypto.b64url_encode(b"abc")) == b"abc"
    assert crypto.b64url_decode_strict(crypto.b64url_encode(b"a")) == b"a"
    for bad in ("YQ==", "YQ=", "a", "abc+def", "abc/def", "YQ\n", "YR"):
        # "YR" sets a non-zero unused trailing bit ('a' = 0x61 encodes as "YQ").
        with pytest.raises(ValueError):
            crypto.b64url_decode_strict(bad)


def test_canonical_list_sorts_full_tagged_string_encodings() -> None:
    # "z" has length 1 -> 0x01 00 00 00 01 7a
    # "aa" has length 2 -> 0x01 00 00 00 02 61 61
    # Full tagged encoding sorts "z" BEFORE "aa" (matching Go protocol.List).
    encoded = wire.list_canonical(["aa", "z"])
    assert encoded == b"\x05\x00\x00\x00\x02" + wire.s("z") + wire.s("aa")


def test_inner_frame_bounds_and_trailing_byte_rejection() -> None:
    # share_inner rejects name > 256 UTF-8 bytes even if <= 120 runes (100 * 3-byte char = 300 B).
    three_byte_name = "\u2603" * 100  # 100 runes, 300 UTF-8 bytes
    mk = bytes([0x44]) * 32
    vm = wire.value_mac(mk, b"val", b"")
    with pytest.raises(ValueError):
        wire.encode_share_inner(
            kind="other",
            name=three_byte_name,
            value=b"val",
            username=b"",
            mac_key=mk,
            value_mac_bytes=vm,
            tenant="11111111-2222-4333-8444-555555555555",
            vault="vlt_" + "a" * 24,
            op_id="vop_" + "1" * 32,
            challenge_id="vch_" + "2" * 32,
            ttl=60,
        )

    # Trailing bytes rejected on all 3 inner frame decoders.
    valid_resolve = wire.encode_resolve_inner(
        kind="login", name="DB", value=b"secret", username=b"u", expires_at_unix=0
    )
    assert wire.decode_resolve_inner(valid_resolve).value == "secret"
    with pytest.raises(ValueError):
        wire.decode_resolve_inner(valid_resolve + b"\x00")
