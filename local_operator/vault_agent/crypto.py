"""RFC 9180 HPKE (P-256) and strict RFC 8032 Ed25519 primitives for Vault v2.1.

CIPHERSUITE (Spec §1.1, uniform across ``enrol_submit``, ``share``, ``resolve``):
* Mode: ``mode_base`` (0x00)
* KEM:  ``DHKEM(P-256, HKDF-SHA256)`` (0x0010) — 65 B uncompressed SEC1 keys
* KDF:  ``HKDF-SHA256`` (0x0001)
* AEAD: ``AES-256-GCM`` (0x0002)
* AAD:  empty (``b""``); full context is bound via RFC 9180 ``info``
* Wire: ``enc(65 B) ‖ ct(len(pt) + 16 B)`` single-shot, unpadded base64url

STRICT VALIDATION BEFORE ANY CRYPTO OPERATION:
* P-256 public keys and HPKE ``enc`` headers MUST be 65-byte uncompressed SEC1
  points (``0x04 ‖ X(32) ‖ Y(32)``) on NIST P-256. Compressed points
  (``0x02``/``0x03``), point at infinity (``0x00``), wrong lengths, and
  off-curve points are rejected before ECDH / HPKE.
* Ed25519 verification enforces strict RFC 8032 parity with
  ``vault-unseal-authority`` ``internal/signature/ed25519.go``: rejects
  non-canonical ``A`` or ``R``, small-order torsion points on ``A`` or ``R``,
  and non-canonical ``S >= L``.
"""

from __future__ import annotations

import base64
import re
from typing import Final

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hpke, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

#: RFC 9180 DHKEM(P-256, HKDF-SHA256) / HKDF-SHA256 / AES-256-GCM sizes.
P256_SEC1_UNCOMPRESSED_BYTES: Final[int] = 65
P256_PRIVATE_SCALAR_BYTES: Final[int] = 32
HPKE_ENC_BYTES: Final[int] = P256_SEC1_UNCOMPRESSED_BYTES
HPKE_TAG_BYTES: Final[int] = 16
HPKE_OVERHEAD_BYTES: Final[int] = HPKE_ENC_BYTES + HPKE_TAG_BYTES
#: Minimum sealed length for a non-empty inner frame (65 B enc + 1 B pt + 16 B tag).
HPKE_MIN_SEALED_BYTES: Final[int] = HPKE_OVERHEAD_BYTES + 1

#: NIST P-256 (secp256r1) group order ``n``.
_P256_ORDER: Final[int] = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551

#: Ed25519 field prime ``p = 2^255 - 19``, curve parameter ``d``, and prime subgroup order ``L``.
_ED25519_P: Final[int] = (1 << 255) - 19
_ED25519_D: Final[int] = (-121665 * pow(121666, _ED25519_P - 2, _ED25519_P)) % _ED25519_P
_ED25519_L: Final[int] = (1 << 252) + 27742317777372353535851937790883648493
#: sqrt(-1) mod p used by RFC 8032 §5.1.3 point decompression.
_ED25519_I: Final[int] = pow(2, (_ED25519_P - 1) // 4, _ED25519_P)

_B64URL_STRICT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]*$")

#: Single-shot RFC 9180 Base-mode suite (Spec §1.1).
_HPKE_SUITE: Final[hpke.Suite] = hpke.Suite(
    hpke.KEM.P256,
    hpke.KDF.HKDF_SHA256,
    hpke.AEAD.AES_256_GCM,
)


def b64url_encode(raw: bytes | bytearray | memoryview) -> str:
    """Unpadded URL-safe base64 encoding."""

    return base64.urlsafe_b64encode(bytes(raw)).rstrip(b"=").decode("ascii")


def b64url_decode_strict(text: object) -> bytes:
    """Strict unpadded URL-safe base64 decoder matching Go ``RawURLEncoding.Strict()``.

    Rejects padding (``=``), whitespace, invalid characters, impossible length
    mod 4 == 1, and non-canonical trailing bits.
    """

    if not isinstance(text, str) or not _B64URL_STRICT_RE.fullmatch(text):
        raise ValueError("invalid unpadded base64url string")
    if len(text) % 4 == 1:
        raise ValueError("invalid base64url length")
    padded = text + "=" * (-len(text) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
    except ValueError as exc:
        raise ValueError("invalid base64url encoding") from exc
    # Re-encode check catches non-zero unused trailing bits (RFC 4648 §3.5).
    if b64url_encode(decoded) != text:
        raise ValueError("non-canonical base64url encoding")
    return decoded


# -- P-256 & RFC 9180 HPKE --------------------------------------------------


def validate_p256_public_key_bytes(
    raw: bytes | bytearray | memoryview,
) -> ec.EllipticCurvePublicKey:
    """Validate and decode a 65-byte uncompressed SEC1 NIST P-256 public key.

    Rejects compressed points (0x02/0x03), point at infinity (0x00), wrong
    lengths, and off-curve coordinates before any ECDH or HPKE call.
    """

    data = bytes(raw)
    if len(data) != P256_SEC1_UNCOMPRESSED_BYTES or data[0] != 0x04:
        raise ValueError("P-256 public key must be a 65-byte uncompressed SEC1 point (0x04 prefix)")
    try:
        pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), data)
    except ValueError as exc:
        raise ValueError("invalid P-256 curve point") from exc
    return pub


def p256_public_key_bytes(pub: ec.EllipticCurvePublicKey) -> bytes:
    """Encode a P-256 public key as a 65-byte uncompressed SEC1 point."""

    raw = pub.public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    if len(raw) != P256_SEC1_UNCOMPRESSED_BYTES or raw[0] != 0x04:  # pragma: no cover
        raise ValueError("unexpected P-256 public key encoding")
    return raw


def p256_private_key_from_bytes(sk32: bytes | bytearray | memoryview) -> ec.EllipticCurvePrivateKey:
    """Derive a P-256 private key from a 32-byte big-endian scalar (for deterministic vectors)."""

    data = bytes(sk32)
    if len(data) != P256_PRIVATE_SCALAR_BYTES:
        raise ValueError("P-256 private scalar must be 32 bytes")
    scalar = int.from_bytes(data, "big")
    if not 1 <= scalar < _P256_ORDER:
        raise ValueError("P-256 private scalar out of range")
    return ec.derive_private_key(scalar, ec.SECP256R1())


def generate_ephemeral_p256_keypair() -> tuple[ec.EllipticCurvePrivateKey, bytes]:
    """Generate a fresh per-operation ephemeral P-256 keypair ``(priv, sec1_65)``."""

    priv = ec.generate_private_key(ec.SECP256R1())
    return priv, p256_public_key_bytes(priv.public_key())


def hpke_seal(
    plaintext: bytes | bytearray | memoryview,
    recipient_pk_sec1: bytes | bytearray | memoryview,
    *,
    info: bytes,
) -> bytes:
    """Single-shot RFC 9180 HPKE seal (DHKEM-P256 / HKDF-SHA256 / AES-256-GCM, aad='').

    Returns ``enc(65 B) ‖ ct(len(pt) + 16 B)``.
    """

    pub = validate_p256_public_key_bytes(recipient_pk_sec1)
    pt = bytes(plaintext)
    if not pt:
        raise ValueError("HPKE plaintext must be non-empty")
    return _HPKE_SUITE.encrypt(pt, pub, info=bytes(info))


def hpke_open(
    sealed: bytes | bytearray | memoryview,
    recipient_priv: ec.EllipticCurvePrivateKey,
    *,
    info: bytes,
) -> bytes:
    """Single-shot RFC 9180 HPKE open (DHKEM-P256 / HKDF-SHA256 / AES-256-GCM, aad='').

    Validates the 65-byte uncompressed SEC1 ``enc`` prefix before decrypting.
    """

    raw = bytes(sealed)
    if len(raw) < HPKE_MIN_SEALED_BYTES or raw[0] != 0x04:
        raise ValueError("HPKE ciphertext too short or missing uncompressed P-256 enc prefix")
    # Reject compressed/infinity/off-curve ephemeral points before HPKE decap.
    validate_p256_public_key_bytes(raw[:HPKE_ENC_BYTES])
    return _HPKE_SUITE.decrypt(raw, recipient_priv, info=bytes(info))


# -- Strict RFC 8032 Pure Ed25519 -------------------------------------------


def _ed25519_decode_point(raw: bytes) -> tuple[int, int] | None:
    """Strictly decode a canonical 32-byte RFC 8032 Edwards25519 point.

    Returns ``(x, y)`` or ``None`` if ``y >= p``, not on curve, or uses the
    non-canonical ``(x=0, sign=1)`` encoding.
    """

    if len(raw) != 32:
        return None
    val = int.from_bytes(raw, "little")
    sign = (val >> 255) & 1
    y = val & ((1 << 255) - 1)
    if y >= _ED25519_P:
        return None
    y2 = (y * y) % _ED25519_P
    u = (y2 - 1) % _ED25519_P
    v = (_ED25519_D * y2 + 1) % _ED25519_P
    # x = sqrt(u / v) mod p using RFC 8032 §5.1.3 formula: x = (u * v^3) * (u * v^7)^((p-5)/8)
    v3 = (v * v * v) % _ED25519_P
    v7 = (v3 * v3 * v) % _ED25519_P
    x = (u * v3 * pow((u * v7) % _ED25519_P, (_ED25519_P - 5) // 8, _ED25519_P)) % _ED25519_P
    check = (v * x * x) % _ED25519_P
    if check == u:
        pass
    elif check == (-u) % _ED25519_P:
        x = (x * _ED25519_I) % _ED25519_P
    else:
        return None
    if x == 0 and sign == 1:
        # Non-canonical negative zero encoding.
        return None
    if (x & 1) != sign:
        x = _ED25519_P - x
    return x, y


def _ed25519_double(pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Extended twisted Edwards point doubling ``(X, Y, Z, T)`` mod p (a = -1)."""

    x1, y1, z1, _t1 = pt
    a = (x1 * x1) % _ED25519_P
    b = (y1 * y1) % _ED25519_P
    c = (2 * z1 * z1) % _ED25519_P
    h = (a + b) % _ED25519_P
    xy = (x1 + y1) % _ED25519_P
    e = (h - (xy * xy) % _ED25519_P) % _ED25519_P
    g = (a - b) % _ED25519_P
    f = (c + g) % _ED25519_P
    x3 = (e * f) % _ED25519_P
    y3 = (g * h) % _ED25519_P
    t3 = (e * h) % _ED25519_P
    z3 = (f * g) % _ED25519_P
    return x3, y3, z3, t3


def _ed25519_is_small_order(x: int, y: int) -> bool:
    """Return True iff ``(x, y)`` lies in the order-8 torsion subgroup (``[8]P == (0, 1)``)."""

    pt = (x, y, 1, (x * y) % _ED25519_P)
    for _ in range(3):
        pt = _ed25519_double(pt)
    x8, y8, z8, _ = pt
    # Projective identity (0 : Z : Z) with Z != 0.
    return x8 == 0 and (y8 - z8) % _ED25519_P == 0


def validate_ed25519_public_key(public_key: bytes | bytearray | memoryview) -> bytes:
    """Validate a canonical 32-byte Ed25519 public key outside the small-order subgroup."""

    pk = bytes(public_key)
    decoded = _ed25519_decode_point(pk)
    if decoded is None or _ed25519_is_small_order(*decoded):
        raise ValueError("invalid or small-order Ed25519 public key")
    return pk


def verify_ed25519_strict(
    public_key: bytes | bytearray | memoryview,
    message: bytes | bytearray | memoryview,
    signature: bytes | bytearray | memoryview,
) -> bool:
    """Strict RFC 8032 pure Ed25519 verification matching Go ``internal/signature/ed25519.go``.

    Rejects:
    * non-canonical or small-order public key ``A``;
    * non-canonical or small-order commitment ``R``;
    * non-canonical scalar ``S >= L``.
    """

    pk = bytes(public_key)
    sig = bytes(signature)
    if len(pk) != 32 or len(sig) != 64:
        return False
    a_pt = _ed25519_decode_point(pk)
    if a_pt is None or _ed25519_is_small_order(*a_pt):
        return False
    r_pt = _ed25519_decode_point(sig[:32])
    if r_pt is None or _ed25519_is_small_order(*r_pt):
        return False
    s_scalar = int.from_bytes(sig[32:], "little")
    if s_scalar >= _ED25519_L:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(pk).verify(sig, bytes(message))
    except (InvalidSignature, ValueError):
        return False
    return True
