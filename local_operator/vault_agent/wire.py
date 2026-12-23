"""Byte encodings for the Vault agent arm. Pure: no I/O, no clock, no store.

Every function here reproduces a frozen contract encoding exactly, and the unit
suite pins it to the Unseal Authority's own cross-repo vector
(``internal/protocol/testdata/wire-v2/agent-resolve-vector.json`` at
vault-unseal-authority ``0794dee2``) plus VAULT.md's V5 and FP1/FP2. Change
nothing here without a contract change: the authority verifies these bytes, and
an encoding that differs by one byte is a ``403`` on every resolve with no hint
as to why.

THE TYPED ENCODING (VAULT.md §4.1). Each field carries a one-byte tag and a
big-endian length or width, so two lanes cannot produce different bytes for the
same fact and no field can bleed into its neighbour:

* ``s(text)``  = ``0x01 ‖ u32be(len) ‖ utf-8 bytes``
* ``n(int)``   = ``0x02 ‖ u64be(value)``
* ``b(bool)``  = ``0x03 ‖ (0x00 | 0x01)``
* ``y(bytes)`` = ``0x04 ‖ u32be(len) ‖ bytes``
* ``absent``   = ``0x00`` (omitted optional id, e.g. ``item_id`` on ``item.create``)

ENDPOINT BYTES ARE NEVER NORMALISED. The proof binds the endpoint id the request
supplies, byte for byte; the authority compares it to the grant's exactly. A
lower-cased or trimmed endpoint is a different message and fails verification
(the vector deliberately uses ``bep_Raw-Mixed_123``).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import struct
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

#: Outer domain of the operation commitment (VAULT.md §4.1, "radient-vault-op-v2").
OP_DOMAIN = "radient-vault-op-v2"
#: Outer domain of the Gen 1 agent proof; deliberately NOT the op domain, so a
#: proof can never be replayed as a human operation signature or vice versa.
AGENT_PROOF_DOMAIN = "radient-vault-agent-proof-v1"
#: Outer domain of the Gen 2 v2.1 agent proof (cannot verify as Gen 1 v1).
AGENT_PROOF_DOMAIN_V2 = "radient-vault-agent-proof-v2"
#: Domain of the delegation-key fingerprint (VAULT.md §6.20 item 2, unchanged in v2.1).
FINGERPRINT_DOMAIN = "radient-vault-delegation-key-v1"

#: Agent Delegate v2.1 canonical domains (Spec §1.3 & §4.3).
ENROL_CH_DOMAIN = "radient-vault-enrol-ch-v1"
ENROL_NONCE_DOMAIN = "radient-vault-enrol-nonce-v1"
CTX_ENROL_DOMAIN = "radient-vault-ctx-enrol-v2.1"
HPKE_ENROL_DOMAIN = "radient-vault-hpke-enrol-v2.1"
ENROL_SUBMIT_DOMAIN = "radient-vault-enrol-submit-v2.1"
ENROL_STATUS_REQ_DOMAIN = "radient-vault-enrol-status-req-v2.1"

CTX_SHARE_DOMAIN = "radient-vault-ctx-share-v2.1"
HPKE_SHARE_DOMAIN = "radient-vault-hpke-share-v2.1"
RESP_SHARE_DOMAIN = "radient-vault-resp-share-v2.1"

REQ_RESOLVE_DOMAIN = "radient-vault-req-resolve-v2.1"
CTX_RESOLVE_DOMAIN = "radient-vault-ctx-resolve-v2.1"
HPKE_RESOLVE_DOMAIN = "radient-vault-hpke-resolve-v2.1"
RESP_RESOLVE_DOMAIN = "radient-vault-resp-resolve-v2.1"

OP_CHALLENGE_REQ_DOMAIN = "radient-vault-op-challenge-req-v2.1"
OP_CHALLENGE_RESP_DOMAIN = "radient-vault-op-challenge-v2.1"
OP_STATUS_REQ_DOMAIN = "radient-vault-op-status-req-v2.1"
OP_STATUS_RESP_DOMAIN = "radient-vault-op-status-v2.1"

ENDPOINT_RECEIPT_DOMAIN = "radient-vault-endpoint-receipt-v2.1"
#: Vault session setup v1 (VAULT-SESSION-SETUP-V1.md §3). The receipt has the endpoint
#: receipt's fields under its own domain, so neither can be used as the other.
DEVICE_ENROL_DOMAIN = "radient-vault-device-enrol-v1"
PAIR_OPEN_DOMAIN = "radient-vault-pair-open-v1"
DEVICE_RECEIPT_DOMAIN = "radient-vault-device-receipt-v1"
INTAKE_RECEIPT_DOMAIN = "radient-vault-intake-receipt-v2.1"

CERT_BODY_DOMAIN = "radient-vault-cert-v2.1"
CERT_SIG_DOMAIN = "radient-vault-root-cert-sig-v2.1"
KRL_BODY_DOMAIN = "radient-vault-krl-v2.1"
KRL_SIG_DOMAIN = "radient-vault-root-krl-sig-v2.1"
FLOOR_BODY_DOMAIN = "radient-vault-floor-v2.1"
FLOOR_SIG_DOMAIN = "radient-vault-root-floor-sig-v2.1"
BEACON_BODY_DOMAIN = "radient-vault-beacon-v2.1"
BEACON_SIG_DOMAIN = "radient-vault-beacon-sig-v2.1"

#: Item kind byte codes matching ``vault-unseal-authority`` ``g2_payload.go:24``.
ITEM_KIND_CODES: dict[str, int] = {
    "login": 1,
    "api_key": 2,
    "token": 3,
    "note": 4,
    "other": 5,
}
ITEM_CODE_KINDS: dict[int, str] = {code: kind for kind, code in ITEM_KIND_CODES.items()}

#: Agent Delegate v2.1 identifier grammars (Spec §3.1 & §5.1).
ENDPOINT_ID_V2_RE = re.compile(r"^vep_[0-9a-f]{32}$")
INTAKE_ID_RE = re.compile(r"^vei_[0-9a-f]{32}$")
OP_SHARE_ID_RE = re.compile(r"^vop_[0-9a-f]{32}$")
OP_RESOLVE_ID_RE = re.compile(r"^vrv_[0-9a-f]{32}$")
CHALLENGE_ID_V2_RE = re.compile(r"^vch_[0-9a-f]{32}$")
DELEGATION_ID_V2_RE = re.compile(r"^vdl_[0-9a-f]{32}$")
BRIDGE_HINT_RE = re.compile(r"^bep_[0-9A-Za-z_-]{1,124}$")

#: Exact §A5 wire caps (Spec §1.4).
MAX_RESOLVE_RESPONSE_BYTES = 32_768
MAX_SHARE_REQUEST_BYTES = 40_960
MAX_ENROL_SUBMIT_REQUEST_BYTES = 32_768
MAX_BEACON_WIRE_BYTES = 512
MAX_CERT_WIRE_BYTES = 512
MAX_KRL_WIRE_BYTES = 4_096
MAX_KRL_REVOKED_KIDS = 64
MAX_FLOOR_WIRE_BYTES = 2_048

#: Inner frame field bounds (Spec §1.3 & §1.4).
MAX_ID_TOKEN_BYTES = 16_384
MAX_LABEL_BYTES = 160
MAX_LABEL_RUNES = 40
MAX_HINT_BYTES = 128
MAX_PROFILE_ID_BYTES = 32
MAX_AGENT_SHARE_NAME_BYTES = 256
MAX_AGENT_SHARE_NAME_RUNES = 120
MAX_RESOLVE_NAME_BYTES = 1_024
MAX_SECRET_VALUE_BYTES = 16_384
MAX_USERNAME_BYTES = 1_024
MAX_USERNAME_RUNES = 256

#: ``ledger_version`` is a u64 on the wire. It arrives as a DECIMAL STRING because
#: a JSON number above 2^53 rounds silently (the authority's vector uses 2^53+1).
_U64_MAX = (1 << 64) - 1
_DECIMAL = re.compile(r"^(0|[1-9][0-9]{0,19})$")

#: SHA-256 of the empty parameter encoding: ``resolve`` carries no op parameters,
#: and the commitment still binds their (empty) hash so the shape is uniform.
_EMPTY_PARAMS_HASH = hashlib.sha256(b"").digest()


def s(text: str) -> bytes:
    """Tagged UTF-8 string field. Refuses a string that is not already NFC.

    VAULT.md's canonical encoding is UTF-8 NFC, and the authority's
    ``protocol.String`` normalises before it counts bytes. Normalising HERE
    would silently sign different bytes than the id the server stores (the
    endpoint id in particular must stay byte-exact), so a non-NFC input is
    refused instead: a clear local error rather than a confusing
    ``delegation_required`` from a proof that can never verify.
    """

    if unicodedata.normalize("NFC", text) != text:
        raise ValueError("s() takes NFC text only")
    raw = text.encode("utf-8")
    return b"\x01" + struct.pack(">I", len(raw)) + raw


def n(value: int) -> bytes:
    """Tagged unsigned 64-bit integer field. Refuses a value outside u64."""

    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _U64_MAX:
        raise ValueError("n() takes an unsigned 64-bit integer")
    return b"\x02" + struct.pack(">Q", value)


def b(flag: bool) -> bytes:
    """Tagged boolean field (VAULT.md §4.1: ``0x03 ‖ 0x00|0x01``)."""

    if not isinstance(flag, bool):
        raise ValueError("b() takes a bool")
    return b"\x03\x01" if flag else b"\x03\x00"


def y(raw: bytes | bytearray | memoryview) -> bytes:
    """Tagged byte-string field."""

    data = bytes(raw)
    return b"\x04" + struct.pack(">I", len(data)) + data


def value_mac(
    key: bytes | bytearray | memoryview,
    value: bytes | bytearray | memoryview,
    username: bytes | bytearray | memoryview = b"",
) -> bytes:
    """ck-v1 ``ValueMAC``: ``HMAC-SHA256(key, u32be(len v) ‖ v ‖ u32be(len u) ‖ u)``.

    Matches ``vault-unseal-authority`` ``protocol.ValueMAC`` byte for byte so the
    authority can verify the agent's commitment over encrypted/blind-wrapped
    item values without trusting ``agent-server`` in transit.
    """

    if len(key) != 32:
        raise ValueError("value_mac key must be 32 bytes")
    hmac_key: bytes | bytearray = bytes(key) if isinstance(key, memoryview) else key
    mac = hmac.new(hmac_key, digestmod=hashlib.sha256)
    mac.update(struct.pack(">I", len(value)))
    mac.update(value)
    mac.update(struct.pack(">I", len(username)))
    mac.update(username)
    return mac.digest()


def item_create_scalars(
    ttl: int,
    kind: str,
    has_username: bool,
    name: str,
    mac: bytes | bytearray | memoryview,
) -> tuple[bytes, bytes, bytes, bytes, bytes]:
    """Five canonical ck-v1 scalars for ``item.create`` (``protocol.CreateParams``)."""

    mac_bytes = bytes(mac)
    if len(mac_bytes) != 32:
        raise ValueError("value mac must be 32 bytes")
    return (n(ttl), s(kind), b(has_username), s(name), y(mac_bytes))


def item_create_typed_params(
    ttl: int,
    kind: str,
    has_username: bool,
    name: str,
    mac: bytes | bytearray | memoryview,
) -> list[str]:
    """Route-27 ``typed_params`` for ``item.create``: five unpadded base64url scalars."""

    return [b64url(scalar) for scalar in item_create_scalars(ttl, kind, has_username, name, mac)]


def hash_params(scalars: Sequence[bytes]) -> bytes:
    """SHA-256 over the concatenation of canonical parameter scalars (32 bytes)."""

    h = hashlib.sha256()
    for scalar in scalars:
        h.update(scalar)
    return h.digest()


def parse_ledger_version(text: object) -> int:
    """Parse route 27's ``ledger_version`` (a canonical decimal STRING) as a u64.

    A JSON number is refused outright, not coerced: the server sends a string on
    purpose, and a float that came through any JSON layer may already be the
    wrong epoch, which would sign a different commitment.
    """

    if not isinstance(text, str) or not _DECIMAL.fullmatch(text):
        raise ValueError("ledger_version must be a canonical decimal string")
    value = int(text)
    if value > _U64_MAX:
        raise ValueError("ledger_version exceeds 2^64-1")
    return value


def resolve_operation_encoding(
    *,
    tenant_id: str,
    vault_id: str,
    item_id: str,
    authority_challenge_id: str,
    ledger_version: int,
) -> bytes:
    """The full typed preimage of a ``resolve`` commitment.

    ``authority_challenge_id`` is the AUTHORITY's 32-hex row id from route 27,
    never the 64-hex local ``challenge_id`` that rides in ``X-Vault-Challenge``:
    the authority id is "the ONLY id inside the commitment header" (VAULT.md
    §4.1, the ceremony-ordering amendment).
    """

    return (
        s(OP_DOMAIN)
        + s("resolve")
        + s(tenant_id)
        + s(vault_id)
        + s(item_id)
        + s(authority_challenge_id)
        + n(ledger_version)
        + y(_EMPTY_PARAMS_HASH)
    )


def resolve_commitment(
    *,
    tenant_id: str,
    vault_id: str,
    item_id: str,
    authority_challenge_id: str,
    ledger_version: int,
) -> bytes:
    """SHA-256 of :func:`resolve_operation_encoding` (32 bytes)."""

    return hashlib.sha256(
        resolve_operation_encoding(
            tenant_id=tenant_id,
            vault_id=vault_id,
            item_id=item_id,
            authority_challenge_id=authority_challenge_id,
            ledger_version=ledger_version,
        )
    ).digest()


def item_create_operation_encoding(
    *,
    tenant_id: str,
    vault_id: str,
    authority_challenge_id: str,
    ledger_version: int,
    params_hash: bytes,
) -> bytes:
    """The full typed preimage of an ``item.create`` commitment.

    ``item_id`` is absent (``0x00``) because the item id is minted by the server
    at Seal time after the commitment is verified.
    """

    if len(params_hash) != 32:
        raise ValueError("params_hash must be 32 bytes")
    return (
        s(OP_DOMAIN)
        + s("item.create")
        + s(tenant_id)
        + s(vault_id)
        + b"\x00"
        + s(authority_challenge_id)
        + n(ledger_version)
        + y(params_hash)
    )


def item_create_commitment(
    *,
    tenant_id: str,
    vault_id: str,
    authority_challenge_id: str,
    ledger_version: int,
    params_hash: bytes,
) -> bytes:
    """SHA-256 of :func:`item_create_operation_encoding` (32 bytes)."""

    return hashlib.sha256(
        item_create_operation_encoding(
            tenant_id=tenant_id,
            vault_id=vault_id,
            authority_challenge_id=authority_challenge_id,
            ledger_version=ledger_version,
            params_hash=params_hash,
        )
    ).digest()


def agent_proof_message(
    *, commitment: bytes, delegation_id: str, endpoint_id: str, timestamp: int
) -> bytes:
    """The bytes the delegation key signs (VAULT.md §4.1 step 4).

    ``endpoint_id`` is used EXACTLY as supplied; see the module docstring.
    ``timestamp`` is Unix seconds; the authority accepts ±60 s inclusive.
    """

    if len(commitment) != 32:
        raise ValueError("commitment must be 32 bytes")
    return s(AGENT_PROOF_DOMAIN) + y(commitment) + s(delegation_id) + s(endpoint_id) + n(timestamp)


def b64url(raw: bytes) -> str:
    """Unpadded base64url, the wire form of the public key and the proof."""

    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def key_fingerprint(public_key: bytes) -> str:
    """64 lowercase hex: SHA-256 over the domain-tagged raw public key.

    For DISPLAY and route-29 SELECTION only, never evidence: the authority
    verifies a proof against the stored raw key, not against this string.
    """

    if len(public_key) != 32:
        raise ValueError("an Ed25519 public key is 32 bytes")
    return hashlib.sha256(s(FINGERPRINT_DOMAIN) + y(public_key)).hexdigest()


def fingerprint_grid(fingerprint: str) -> list[str]:
    """The fingerprint as 4 lines of 4 four-hex groups (VAULT.md §6.20 item 2).

    The same grouping the trusted approval page and the console show, so a person
    compares like with like across three surfaces.
    """

    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("fingerprint must be 64 lowercase hex characters")
    groups = [fingerprint[i : i + 4] for i in range(0, 64, 4)]
    return [" ".join(groups[row * 4 : row * 4 + 4]) for row in range(4)]


# -- Agent Delegate v2.1 canonical helpers & binary frames (Spec §1.3 & §4.3) --


def list_canonical(items: Sequence[str]) -> bytes:
    """Canonical sorted string list matching Go ``protocol.List`` (tag ``0x05``).

    Sorts the FULL tagged ``s(item)`` byte encodings (length prefix included),
    not plain host-language strings, matching ``internal/protocol/canonical.go``.
    """

    entries = sorted(s(item) for item in items)
    return b"\x05" + struct.pack(">I", len(entries)) + b"".join(entries)


def has_forbidden_display_chars(text: str) -> bool:
    """Return True if ``text`` contains Cc, Cf, Zl, or Zp characters."""

    return any(unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") for ch in text)


def _check_len(raw: bytes | bytearray | memoryview, expected: int, name: str) -> bytes:
    data = bytes(raw)
    if len(data) != expected:
        raise ValueError(f"{name} must be {expected} bytes")
    return data


def _check_u64(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _U64_MAX:
        raise ValueError(f"{name} must be an unsigned 64-bit integer")
    return value


def _pack_u32_bytes(data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + data


def _unpack_u32_bytes(
    buf: bytes, offset: int, *, min_len: int, max_len: int, name: str
) -> tuple[bytes, int]:
    if offset + 4 > len(buf):
        raise ValueError(f"truncated {name} length")
    (length,) = struct.unpack(">I", buf[offset : offset + 4])
    offset += 4
    if not min_len <= length <= max_len:
        raise ValueError(f"{name} length {length} outside [{min_len}, {max_len}]")
    if offset + length > len(buf):
        raise ValueError(f"truncated {name} payload")
    return buf[offset : offset + length], offset + length


def _validate_nfc_display_bytes(text: str, *, max_bytes: int, max_runes: int, name: str) -> bytes:
    if not isinstance(text, str) or unicodedata.normalize("NFC", text) != text:
        raise ValueError(f"{name} must be UTF-8 NFC")
    if not text or len(text) > max_runes:
        raise ValueError(f"{name} must be 1..{max_runes} runes")
    if has_forbidden_display_chars(text):
        raise ValueError(f"{name} contains forbidden control or format characters")
    raw = text.encode("utf-8")
    if not 1 <= len(raw) <= max_bytes:
        raise ValueError(f"{name} must be 1..{max_bytes} UTF-8 bytes")
    return raw


@dataclass(frozen=True)
class EnrolInner:
    """Decoded ``enrol_inner`` binary frame (Spec §1.3 #1)."""

    id_token: str
    pk32: bytes
    label: str
    hint: str
    beacon_seq: int
    beacon_digest: bytes
    lop_nonce16: bytes
    profile_id: str


@dataclass(frozen=True)
class ShareInner:
    """Decoded ``share_inner`` binary frame (Spec §1.3 #2)."""

    kind: str
    name: str
    value: bytes
    username: bytes
    mac_key: bytes
    value_mac_bytes: bytes
    tenant: str
    vault: str
    op_id: str
    challenge_id: str
    ttl: int


@dataclass(frozen=True)
class ResolveInner:
    """Decoded ``resolve_inner`` binary frame (Spec §1.3 #3)."""

    kind: str
    name: str
    value: str
    username: str
    expires_at_unix: int


# -- 1. Enrolment (enrol_submit / enrol_status) -----------------------------


def enrol_challenge_id(*, beacon_digest: bytes, pk32: bytes, lop_nonce16: bytes) -> bytes:
    """Enrolment challenge digest ``ch_id`` (Spec §1.3 #1)."""

    bd = _check_len(beacon_digest, 32, "beacon_digest")
    pk = _check_len(pk32, 32, "pk32")
    nonce = _check_len(lop_nonce16, 16, "lop_nonce16")
    pk_digest = hashlib.sha256(pk).digest()
    return hashlib.sha256(s(ENROL_CH_DOMAIN) + y(bd) + y(pk_digest) + y(nonce)).digest()


def enrol_oidc_nonce(*, ch_id: bytes, pk32: bytes) -> str:
    """OIDC ``nonce`` bound to ``ch_id`` and ``pk_digest`` (Spec §1.3 #1)."""

    ch = _check_len(ch_id, 32, "ch_id")
    pk = _check_len(pk32, 32, "pk32")
    pk_digest = hashlib.sha256(pk).digest()
    digest = hashlib.sha256(s(ENROL_NONCE_DOMAIN) + y(ch) + y(pk_digest)).digest()
    return b64url(digest)


def ctx_enrol(
    *,
    beacon_digest: bytes,
    ch_id: bytes,
    pk32: bytes,
    recipient_kid: str,
    krl_epoch: int,
    floor_serial: int,
    generation: int,
    beacon_not_after: int,
) -> bytes:
    """Canonical 32-byte ``ctx_enrol`` digest (Spec §1.3 #1)."""

    bd = _check_len(beacon_digest, 32, "beacon_digest")
    ch = _check_len(ch_id, 32, "ch_id")
    pk = _check_len(pk32, 32, "pk32")
    pk_digest = hashlib.sha256(pk).digest()
    return hashlib.sha256(
        s(CTX_ENROL_DOMAIN)
        + s("enrol_submit")
        + y(bd)
        + y(ch)
        + y(pk_digest)
        + s(recipient_kid)
        + n(krl_epoch)
        + n(floor_serial)
        + n(generation)
        + n(beacon_not_after)
    ).digest()


def info_enrol(ctx: bytes) -> bytes:
    """71-byte HPKE ``info`` for ``enrol_submit``."""

    return s(HPKE_ENROL_DOMAIN) + y(_check_len(ctx, 32, "ctx_enrol"))


def encode_enrol_inner(
    *,
    id_token: str,
    pk32: bytes,
    label: str,
    hint: str,
    beacon_seq: int,
    beacon_digest: bytes,
    lop_nonce16: bytes,
    profile_id: str,
) -> bytes:
    """Encode ``enrol_inner`` binary frame (Spec §1.3 #1)."""

    token_bytes = id_token.encode("utf-8")
    if not 1 <= len(token_bytes) <= MAX_ID_TOKEN_BYTES:
        raise ValueError(f"id_token must be 1..{MAX_ID_TOKEN_BYTES} bytes")
    pk = _check_len(pk32, 32, "pk32")
    label_bytes = _validate_nfc_display_bytes(
        label, max_bytes=MAX_LABEL_BYTES, max_runes=MAX_LABEL_RUNES, name="label"
    )
    if hint and not BRIDGE_HINT_RE.fullmatch(hint):
        raise ValueError("hint must be empty or a valid bep_... identifier")
    hint_bytes = hint.encode("utf-8")
    if len(hint_bytes) > MAX_HINT_BYTES:
        raise ValueError(f"hint exceeds {MAX_HINT_BYTES} bytes")
    seq = _check_u64(beacon_seq, "beacon_seq")
    bd = _check_len(beacon_digest, 32, "beacon_digest")
    nonce = _check_len(lop_nonce16, 16, "lop_nonce16")
    profile_bytes = profile_id.encode("utf-8")
    if not 1 <= len(profile_bytes) <= MAX_PROFILE_ID_BYTES:
        raise ValueError(f"profile_id must be 1..{MAX_PROFILE_ID_BYTES} bytes")
    return (
        b"\x01"
        + _pack_u32_bytes(token_bytes)
        + pk
        + _pack_u32_bytes(label_bytes)
        + _pack_u32_bytes(hint_bytes)
        + struct.pack(">Q", seq)
        + bd
        + nonce
        + _pack_u32_bytes(profile_bytes)
    )


def decode_enrol_inner(frame: bytes) -> EnrolInner:
    """Strictly decode ``enrol_inner`` binary frame; rejects trailing bytes."""

    if len(frame) < 1 or frame[0] != 0x01:
        raise ValueError("invalid enrol_inner frame version")
    off = 1
    token_b, off = _unpack_u32_bytes(
        frame, off, min_len=1, max_len=MAX_ID_TOKEN_BYTES, name="id_token"
    )
    if off + 32 > len(frame):
        raise ValueError("truncated pk32")
    pk32 = frame[off : off + 32]
    off += 32
    label_b, off = _unpack_u32_bytes(frame, off, min_len=1, max_len=MAX_LABEL_BYTES, name="label")
    hint_b, off = _unpack_u32_bytes(frame, off, min_len=0, max_len=MAX_HINT_BYTES, name="hint")
    if off + 8 + 32 + 16 > len(frame):
        raise ValueError("truncated beacon_seq/beacon_digest/lop_nonce16")
    (beacon_seq,) = struct.unpack(">Q", frame[off : off + 8])
    off += 8
    beacon_digest = frame[off : off + 32]
    off += 32
    lop_nonce16 = frame[off : off + 16]
    off += 16
    profile_b, off = _unpack_u32_bytes(
        frame, off, min_len=1, max_len=MAX_PROFILE_ID_BYTES, name="profile_id"
    )
    if off != len(frame):
        raise ValueError("unexpected trailing bytes in enrol_inner")
    label = label_b.decode("utf-8", "strict")
    _validate_nfc_display_bytes(
        label, max_bytes=MAX_LABEL_BYTES, max_runes=MAX_LABEL_RUNES, name="label"
    )
    hint = hint_b.decode("utf-8", "strict")
    if hint and not BRIDGE_HINT_RE.fullmatch(hint):
        raise ValueError("invalid claimed_bridge_hint in enrol_inner")
    return EnrolInner(
        id_token=token_b.decode("utf-8", "strict"),
        pk32=pk32,
        label=label,
        hint=hint,
        beacon_seq=beacon_seq,
        beacon_digest=beacon_digest,
        lop_nonce16=lop_nonce16,
        profile_id=profile_b.decode("utf-8", "strict"),
    )


def enrol_submit_sig_message(*, ctx: bytes, sealed: bytes, ts_unix: int) -> bytes:
    """Outer device Ed25519 signature preimage for ``enrol_submit`` (Spec §1.3 #1)."""

    return (
        s(ENROL_SUBMIT_DOMAIN)
        + y(_check_len(ctx, 32, "ctx_enrol"))
        + y(hashlib.sha256(sealed).digest())
        + n(ts_unix)
    )


def enrol_status_req_sig_message(*, intake_id: str, pk32: bytes, ts_unix: int) -> bytes:
    """Device-signed request preimage for ``enrol_status``."""

    return s(ENROL_STATUS_REQ_DOMAIN) + s(intake_id) + y(_check_len(pk32, 32, "pk32")) + n(ts_unix)


# -- 2. Agent Share v2.1 (share) --------------------------------------------


def ctx_share(
    *,
    tenant: str,
    vault: str,
    eid: str,
    ae: int,
    delegation_id: str,
    challenge_id: str,
    ledger: int,
    recipient_pk_sec1: bytes,
    de_epoch: int,
    dg_epoch: int,
    generation: int,
    floor_serial: int,
    krl_epoch: int,
    challenge_exp: int,
    kind: str,
    ttl: int,
    op_id: str,
) -> bytes:
    """Canonical 32-byte ``ctx_share`` digest (Spec §1.3 #2)."""

    pk = _check_len(recipient_pk_sec1, 65, "recipient_pk_sec1")
    recipient_pk_digest = hashlib.sha256(pk).digest()
    return hashlib.sha256(
        s(CTX_SHARE_DOMAIN)
        + s("share")
        + s(tenant)
        + s(vault)
        + s(eid)
        + n(ae)
        + s(delegation_id)
        + s(challenge_id)
        + n(ledger)
        + y(recipient_pk_digest)
        + n(de_epoch)
        + n(dg_epoch)
        + n(generation)
        + n(floor_serial)
        + n(krl_epoch)
        + n(challenge_exp)
        + s(kind)
        + n(ttl)
        + s(op_id)
    ).digest()


def info_share(ctx: bytes) -> bytes:
    """71-byte HPKE ``info`` for ``share``."""

    return s(HPKE_SHARE_DOMAIN) + y(_check_len(ctx, 32, "ctx_share"))


def encode_share_inner(
    *,
    kind: str,
    name: str,
    value: bytes | bytearray | memoryview,
    username: bytes | bytearray | memoryview,
    mac_key: bytes | bytearray | memoryview,
    value_mac_bytes: bytes | bytearray | memoryview,
    tenant: str,
    vault: str,
    op_id: str,
    challenge_id: str,
    ttl: int,
) -> bytes:
    """Encode ``share_inner`` binary frame (Spec §1.3 #2).

    Classifies ``name`` as SECRET (sealed inside HPKE ciphertext only; never
    placed in outer JSON or receipt). Enforces ``name <= 256 B`` UTF-8 NFC
    (≤120 runes, no Cc/Cf/Zl/Zp), ``value <= 16,384 B``, ``username <= 1,024 B``
    (≤256 runes).
    """

    kind_code = ITEM_KIND_CODES.get(kind)
    if kind_code is None:
        raise ValueError(f"unsupported item kind: {kind!r}")
    name_b = _validate_nfc_display_bytes(
        name,
        max_bytes=MAX_AGENT_SHARE_NAME_BYTES,
        max_runes=MAX_AGENT_SHARE_NAME_RUNES,
        name="name",
    )
    value_b = bytes(value)
    if not 1 <= len(value_b) <= MAX_SECRET_VALUE_BYTES:
        raise ValueError(f"value must be 1..{MAX_SECRET_VALUE_BYTES} bytes")
    value_b.decode("utf-8", "strict")
    username_b = bytes(username)
    if len(username_b) > MAX_USERNAME_BYTES:
        raise ValueError(f"username exceeds {MAX_USERNAME_BYTES} bytes")
    username_str = username_b.decode("utf-8", "strict")
    if len(username_str) > MAX_USERNAME_RUNES:
        raise ValueError(f"username exceeds {MAX_USERNAME_RUNES} runes")
    mk = _check_len(mac_key, 32, "mac_key")
    vm = _check_len(value_mac_bytes, 32, "value_mac")
    if not hmac.compare_digest(value_mac(mk, value_b, username_b), vm):
        raise ValueError("value_mac does not match mac_key/value/username")
    tenant_b = tenant.encode("utf-8")
    vault_b = vault.encode("utf-8")
    op_b = op_id.encode("utf-8")
    ch_b = challenge_id.encode("utf-8")
    ttl_u64 = _check_u64(ttl, "ttl")
    return (
        bytes((0x02, kind_code))
        + _pack_u32_bytes(name_b)
        + _pack_u32_bytes(value_b)
        + _pack_u32_bytes(username_b)
        + mk
        + vm
        + _pack_u32_bytes(tenant_b)
        + _pack_u32_bytes(vault_b)
        + _pack_u32_bytes(op_b)
        + _pack_u32_bytes(ch_b)
        + struct.pack(">Q", ttl_u64)
    )


def decode_share_inner(frame: bytes) -> ShareInner:
    """Strictly decode ``share_inner`` binary frame; rejects trailing bytes."""

    if len(frame) < 2 or frame[0] != 0x02:
        raise ValueError("invalid share_inner frame version")
    kind = ITEM_CODE_KINDS.get(frame[1])
    if kind is None:
        raise ValueError(f"unknown kind_code {frame[1]}")
    off = 2
    name_b, off = _unpack_u32_bytes(
        frame, off, min_len=1, max_len=MAX_AGENT_SHARE_NAME_BYTES, name="name"
    )
    value_b, off = _unpack_u32_bytes(
        frame, off, min_len=1, max_len=MAX_SECRET_VALUE_BYTES, name="value"
    )
    username_b, off = _unpack_u32_bytes(
        frame, off, min_len=0, max_len=MAX_USERNAME_BYTES, name="username"
    )
    if off + 64 > len(frame):
        raise ValueError("truncated mac_key/value_mac")
    mk = frame[off : off + 32]
    vm = frame[off + 32 : off + 64]
    off += 64
    tenant_b, off = _unpack_u32_bytes(frame, off, min_len=1, max_len=128, name="tenant")
    vault_b, off = _unpack_u32_bytes(frame, off, min_len=1, max_len=128, name="vault")
    op_b, off = _unpack_u32_bytes(frame, off, min_len=1, max_len=128, name="op_id")
    ch_b, off = _unpack_u32_bytes(frame, off, min_len=1, max_len=128, name="challenge_id")
    if off + 8 != len(frame):
        raise ValueError("truncated or trailing bytes in share_inner")
    (ttl,) = struct.unpack(">Q", frame[off : off + 8])
    name_str = name_b.decode("utf-8", "strict")
    _validate_nfc_display_bytes(
        name_str,
        max_bytes=MAX_AGENT_SHARE_NAME_BYTES,
        max_runes=MAX_AGENT_SHARE_NAME_RUNES,
        name="name",
    )
    value_b.decode("utf-8", "strict")
    if len(username_b.decode("utf-8", "strict")) > MAX_USERNAME_RUNES:
        raise ValueError("username exceeds rune cap")
    return ShareInner(
        kind=kind,
        name=name_str,
        value=value_b,
        username=username_b,
        mac_key=mk,
        value_mac_bytes=vm,
        tenant=tenant_b.decode("utf-8", "strict"),
        vault=vault_b.decode("utf-8", "strict"),
        op_id=op_b.decode("utf-8", "strict"),
        challenge_id=ch_b.decode("utf-8", "strict"),
        ttl=ttl,
    )


def share_proof_message_v2(*, ctx: bytes, sealed: bytes, ts_unix: int) -> bytes:
    """Outer device Ed25519 proof preimage for Gen 2 ``share`` (proof-v2)."""

    return (
        s(AGENT_PROOF_DOMAIN_V2)
        + y(_check_len(ctx, 32, "ctx_share"))
        + y(hashlib.sha256(sealed).digest())
        + n(ts_unix)
    )


def share_receipt_sig_message(
    *,
    ctx: bytes,
    op_id: str,
    item_id: str,
    state: str,
    row_rev: int,
    value_mac_digest: bytes,
    kid: str,
    authority_time: int,
) -> bytes:
    """Authority ``share-op`` receipt signature preimage (carries NO ``name``)."""

    return (
        s(RESP_SHARE_DOMAIN)
        + y(_check_len(ctx, 32, "ctx_share"))
        + s(op_id)
        + s(item_id)
        + s(state)
        + n(row_rev)
        + y(_check_len(value_mac_digest, 32, "value_mac_digest"))
        + s(kid)
        + n(authority_time)
    )


# -- 3. Agent Resolve v2.1 (resolve) ----------------------------------------


def resolve_req_digest(
    *,
    op_id: str,
    challenge_id: str,
    ledger: int,
    vault: str,
    item: str,
    delegation_id: str,
    eid: str,
    ae: int,
    rk_sec1: bytes,
    krl_epoch: int,
    floor_serial: int,
    ts_unix: int,
) -> bytes:
    """Canonical 32-byte ``req_digest`` for Gen 2 ``resolve`` (Spec §1.3 #3)."""

    rk = _check_len(rk_sec1, 65, "rk_sec1")
    return hashlib.sha256(
        s(REQ_RESOLVE_DOMAIN)
        + s(op_id)
        + s(challenge_id)
        + n(ledger)
        + s(vault)
        + s(item)
        + s(delegation_id)
        + s(eid)
        + n(ae)
        + y(rk)
        + n(krl_epoch)
        + n(floor_serial)
        + n(ts_unix)
    ).digest()


def ctx_resolve(
    *,
    tenant: str,
    vault: str,
    item: str,
    eid: str,
    ae: int,
    delegation_id: str,
    challenge_id: str,
    ledger: int,
    rk_sec1: bytes,
    de_epoch: int,
    dg_epoch: int,
    generation: int,
    floor_serial: int,
    krl_epoch: int,
    challenge_exp: int,
    req_digest: bytes,
) -> bytes:
    """Canonical 32-byte ``ctx_resolve`` digest (Spec §1.3 #3)."""

    rk = _check_len(rk_sec1, 65, "rk_sec1")
    rk_digest = hashlib.sha256(rk).digest()
    rd = _check_len(req_digest, 32, "req_digest")
    return hashlib.sha256(
        s(CTX_RESOLVE_DOMAIN)
        + s("resolve")
        + s(tenant)
        + s(vault)
        + s(item)
        + s(eid)
        + n(ae)
        + s(delegation_id)
        + s(challenge_id)
        + n(ledger)
        + y(rk_digest)
        + n(de_epoch)
        + n(dg_epoch)
        + n(generation)
        + n(floor_serial)
        + n(krl_epoch)
        + n(challenge_exp)
        + y(rd)
    ).digest()


def info_resolve(ctx: bytes) -> bytes:
    """73-byte HPKE ``info`` for ``resolve``."""

    return s(HPKE_RESOLVE_DOMAIN) + y(_check_len(ctx, 32, "ctx_resolve"))


def resolve_proof_message_v2(*, ctx: bytes, req_digest: bytes, ts_unix: int) -> bytes:
    """Outer device Ed25519 proof preimage for Gen 2 ``resolve`` (proof-v2)."""

    return (
        s(AGENT_PROOF_DOMAIN_V2)
        + y(_check_len(ctx, 32, "ctx_resolve"))
        + y(_check_len(req_digest, 32, "req_digest"))
        + n(ts_unix)
    )


def encode_resolve_inner(
    *,
    kind: str,
    name: str,
    value: bytes | bytearray | memoryview,
    username: bytes | bytearray | memoryview,
    expires_at_unix: int,
) -> bytes:
    """Encode ``resolve_inner`` binary frame (Spec §1.3 #3)."""

    kind_code = ITEM_KIND_CODES.get(kind)
    if kind_code is None:
        raise ValueError(f"unsupported item kind: {kind!r}")
    name_b = name.encode("utf-8")
    if not 1 <= len(name_b) <= MAX_RESOLVE_NAME_BYTES:
        raise ValueError(f"name must be 1..{MAX_RESOLVE_NAME_BYTES} bytes")
    value_b = bytes(value)
    if not 1 <= len(value_b) <= MAX_SECRET_VALUE_BYTES:
        raise ValueError(f"value must be 1..{MAX_SECRET_VALUE_BYTES} bytes")
    value_b.decode("utf-8", "strict")
    username_b = bytes(username)
    if len(username_b) > MAX_USERNAME_BYTES:
        raise ValueError(f"username exceeds {MAX_USERNAME_BYTES} bytes")
    username_b.decode("utf-8", "strict")
    exp_u64 = _check_u64(expires_at_unix, "expires_at_unix")
    return (
        bytes((0x02, kind_code))
        + _pack_u32_bytes(name_b)
        + _pack_u32_bytes(value_b)
        + _pack_u32_bytes(username_b)
        + struct.pack(">Q", exp_u64)
    )


def decode_resolve_inner(frame: bytes) -> ResolveInner:
    """Strictly decode ``resolve_inner`` binary frame; rejects trailing bytes."""

    if len(frame) < 2 or frame[0] != 0x02:
        raise ValueError("invalid resolve_inner frame version")
    kind = ITEM_CODE_KINDS.get(frame[1])
    if kind is None:
        raise ValueError(f"unknown kind_code {frame[1]}")
    off = 2
    name_b, off = _unpack_u32_bytes(
        frame, off, min_len=1, max_len=MAX_RESOLVE_NAME_BYTES, name="name"
    )
    value_b, off = _unpack_u32_bytes(
        frame, off, min_len=1, max_len=MAX_SECRET_VALUE_BYTES, name="value"
    )
    username_b, off = _unpack_u32_bytes(
        frame, off, min_len=0, max_len=MAX_USERNAME_BYTES, name="username"
    )
    if off + 8 != len(frame):
        raise ValueError("truncated or trailing bytes in resolve_inner")
    (expires_at_unix,) = struct.unpack(">Q", frame[off : off + 8])
    return ResolveInner(
        kind=kind,
        name=name_b.decode("utf-8", "strict"),
        value=value_b.decode("utf-8", "strict"),
        username=username_b.decode("utf-8", "strict"),
        expires_at_unix=expires_at_unix,
    )


def resolve_resp_sig_message(
    *, ctx: bytes, result_digest: bytes, kid: str, authority_time: int
) -> bytes:
    """Authority ``resolve-op`` response signature preimage (verified BEFORE HPKE open)."""

    return (
        s(RESP_RESOLVE_DOMAIN)
        + y(_check_len(ctx, 32, "ctx_resolve"))
        + y(_check_len(result_digest, 32, "result_digest"))
        + s(kid)
        + n(authority_time)
    )


# -- 4. Device-signed challenge & op_status (Spec §1.3 #4) ------------------


def challenge_req_sig_message(
    *, op_kind: str, vault: str, delegation_id: str, eid: str, ts_unix: int
) -> bytes:
    return (
        s(OP_CHALLENGE_REQ_DOMAIN) + s(op_kind) + s(vault) + s(delegation_id) + s(eid) + n(ts_unix)
    )


def challenge_resp_sig_message(
    *,
    challenge_id: str,
    op_kind: str,
    tenant: str,
    vault: str,
    ledger: int,
    eid: str,
    ae: int,
    de_epoch: int,
    dg_epoch: int,
    krl_epoch: int,
    floor_serial: int,
    generation: int,
    exp_unix: int,
    kid: str,
) -> bytes:
    return (
        s(OP_CHALLENGE_RESP_DOMAIN)
        + s(challenge_id)
        + s(op_kind)
        + s(tenant)
        + s(vault)
        + n(ledger)
        + s(eid)
        + n(ae)
        + n(de_epoch)
        + n(dg_epoch)
        + n(krl_epoch)
        + n(floor_serial)
        + n(generation)
        + n(exp_unix)
        + s(kid)
    )


def op_status_req_sig_message(*, op_id: str, eid: str, ts_unix: int) -> bytes:
    return s(OP_STATUS_REQ_DOMAIN) + s(op_id) + s(eid) + n(ts_unix)


def op_status_resp_sig_message(
    *,
    op_id: str,
    state: str,
    row_rev: int,
    krl_epoch: int,
    floor_serial: int,
    generation: int,
    authority_time: int,
    kid: str,
) -> bytes:
    return (
        s(OP_STATUS_RESP_DOMAIN)
        + s(op_id)
        + s(state)
        + n(row_rev)
        + n(krl_epoch)
        + n(floor_serial)
        + n(generation)
        + n(authority_time)
        + s(kid)
    )


# -- 5. Endpoint & intake receipts (Spec §1.3 #5) ---------------------------


def endpoint_receipt_sig_message(
    *,
    tenant: str,
    eid: str,
    state: str,
    ae: int,
    row_rev: int,
    tm_inc: int,
    pk32: bytes,
    generation: int,
    floor_serial: int,
    krl_epoch: int,
    authority_time: int,
    kid: str,
    domain: str = ENDPOINT_RECEIPT_DOMAIN,
) -> bytes:
    return (
        s(domain)
        + s(tenant)
        + s(eid)
        + s(state)
        + n(ae)
        + n(row_rev)
        + n(tm_inc)
        + y(_check_len(pk32, 32, "pk32"))
        + n(generation)
        + n(floor_serial)
        + n(krl_epoch)
        + n(authority_time)
        + s(kid)
    )


def device_enrol_sig_message(
    *, tenant: str, account_id: str, pk32: bytes, label: str, ts_unix: int
) -> bytes:
    """What the device key signs to add itself to its owner's Team."""

    return (
        s(DEVICE_ENROL_DOMAIN)
        + s(tenant)
        + s(account_id)
        + y(_check_len(pk32, 32, "pk32"))
        + s(label)
        + n(ts_unix)
    )


def pair_open_sig_message(
    *,
    tenant: str,
    eid: str,
    grant_id: str,
    peer_account_id: str,
    vault_id: str,
    write: bool,
    ts_unix: int,
) -> bytes:
    """What the device key signs to open a two-person vault. Empty strings are signed too."""

    return (
        s(PAIR_OPEN_DOMAIN)
        + s(tenant)
        + s(eid)
        + s(grant_id)
        + s(peer_account_id)
        + s(vault_id)
        + b(write)
        + n(ts_unix)
    )


def intake_receipt_sig_message(
    *,
    intake_id: str,
    ch_id: bytes,
    pk32: bytes,
    state: str,
    exp_unix: int,
    generation: int,
    floor_serial: int,
    krl_epoch: int,
    authority_time: int,
    kid: str,
) -> bytes:
    return (
        s(INTAKE_RECEIPT_DOMAIN)
        + s(intake_id)
        + y(_check_len(ch_id, 32, "ch_id"))
        + y(_check_len(pk32, 32, "pk32"))
        + s(state)
        + n(exp_unix)
        + n(generation)
        + n(floor_serial)
        + n(krl_epoch)
        + n(authority_time)
        + s(kid)
    )


# -- 6. Trust anchor objects (Spec §4.3) ------------------------------------


def cert_body_hash(
    *,
    purpose: str,
    kid: str,
    alg: str,
    pk_bytes: bytes,
    not_before: int,
    valid_until: int,
    generation: int,
    serial: int,
) -> bytes:
    """SHA-256 over canonical Purpose Cert body (Spec §4.3 & Vector V4)."""

    return hashlib.sha256(
        s(CERT_BODY_DOMAIN)
        + s(purpose)
        + s(kid)
        + s(alg)
        + y(pk_bytes)
        + n(not_before)
        + n(valid_until)
        + n(generation)
        + n(serial)
    ).digest()


def cert_sig_message(body_hash: bytes) -> bytes:
    return s(CERT_SIG_DOMAIN) + y(_check_len(body_hash, 32, "cert_body_hash"))


def krl_body_hash(
    *,
    krl_epoch: int,
    serial: int,
    issued_at: int,
    valid_until: int,
    revoked_kids: Sequence[str],
) -> bytes:
    """SHA-256 over canonical KRL body (Spec §4.3)."""

    if len(revoked_kids) > MAX_KRL_REVOKED_KIDS:
        raise ValueError(f"KRL revoked_kids exceeds {MAX_KRL_REVOKED_KIDS}")
    return hashlib.sha256(
        s(KRL_BODY_DOMAIN)
        + n(krl_epoch)
        + n(serial)
        + n(issued_at)
        + n(valid_until)
        + list_canonical(revoked_kids)
    ).digest()


def krl_sig_message(body_hash: bytes) -> bytes:
    return s(KRL_SIG_DOMAIN) + y(_check_len(body_hash, 32, "krl_body_hash"))


def floor_body_hash(
    *,
    serial: int,
    global_generation: int,
    ledger_epoch: int,
    issued_at: int,
    valid_until: int,
    legacy_allowlist: Sequence[str],
) -> bytes:
    """SHA-256 over canonical Floor GF body (Spec §4.3)."""

    return hashlib.sha256(
        s(FLOOR_BODY_DOMAIN)
        + n(serial)
        + n(global_generation)
        + n(ledger_epoch)
        + n(issued_at)
        + n(valid_until)
        + list_canonical(legacy_allowlist)
    ).digest()


def floor_sig_message(body_hash: bytes) -> bytes:
    return s(FLOOR_SIG_DOMAIN) + y(_check_len(body_hash, 32, "floor_body_hash"))


def beacon_body_hash(
    *,
    beacon_seq: int,
    not_before: int,
    valid_until: int,
    random32: bytes,
    provider_profiles: Sequence[str],
    krl_epoch: int,
    floor_serial: int,
    generation: int,
    kid: str,
) -> bytes:
    """SHA-256 over canonical Enrolment Beacon body (Spec §4.3)."""

    return hashlib.sha256(
        s(BEACON_BODY_DOMAIN)
        + n(beacon_seq)
        + n(not_before)
        + n(valid_until)
        + y(_check_len(random32, 32, "random32"))
        + list_canonical(provider_profiles)
        + n(krl_epoch)
        + n(floor_serial)
        + n(generation)
        + s(kid)
    ).digest()


def beacon_sig_message(body_hash: bytes) -> bytes:
    return s(BEACON_SIG_DOMAIN) + y(_check_len(body_hash, 32, "beacon_body_hash"))
