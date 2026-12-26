"""Cross-language location digest & signed-message vectors (shared with mobile TS).

Vectors are pinned identically in mobile's ``crypto.ts`` vitest suite
(``location-crosslang-vectors.json`` — 5 digest vectors + 1 signed-message
vector). Keeping them literal here avoids any dependency on files outside
the repository. The JS float product is normative: Python's ``Decimal``
rounded 68.84622015 * 1e7 to ...202 while IEEE-754 gives ...199999 → ...201,
which made ~0.62% of real GPS fixes hash differently across languages.
"""

from __future__ import annotations

import hashlib
import math

import pytest

from local_operator.operator import verify as ov
from local_operator.places.broker import (
    compute_location_digest,
    valid_location_digest_inputs,
)

_DIGEST_VECTORS = [
    pytest.param(
        43.653225,
        -79.383186,
        12.5,
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        1766000000000,
        "aac6dbfba83b19da2a5853a22c5fc943860d689ca91e42ff7834baf7d513941f",
        id="toronto",
    ),
    pytest.param(
        -33.868815,
        151.209296,
        8.4,
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        1766000001234,
        "f508fdb13f69e72caa40cd5a70a8e11babb3400cbc576cd48331833ad5160c38",
        id="sydney",
    ),
    pytest.param(
        68.84622015,
        -68.84622015,
        5.05,
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        1766000000001,
        "a5ef96de6100dabeb4b18e7d7fbe176ba2d32bdbe03e31705976c8dc3177b752",
        id="tie_pos_8dp",
    ),
    pytest.param(
        -33.86881505,
        -79.3831855,
        0.15,
        "0000000000000000000000000000000000000000000000000000000000000000",
        1700000000999,
        "2977bf32256d7be9008fdbd0ccc1cfa2e76963c7a9d8d4dea9876e5dfa508f20",
        id="tie_neg",
    ),
    pytest.param(
        90.0,
        -180.0,
        0.0,
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        1700000000000,
        "b3c8a7bbeb2fb92dd8a4f98ae9af347e839c1701d2e1d5e9e83ef355d6ea9f76",
        id="boundary",
    ),
]


@pytest.mark.parametrize("lat,lng,am,nonce,rm,expected", _DIGEST_VECTORS)
def test_location_digest_matches_cross_language_vectors(
    lat: float, lng: float, am: float, nonce: str, rm: int, expected: str
) -> None:
    got = compute_location_digest(
        lat=lat, lng=lng, accuracy_m=am, nonce=nonce, recorded_at_ms=rm
    )
    assert got == expected


def test_ieee754_scale_matches_mobile_half_away_from_zero_formula() -> None:
    # 68.84622015 * 10_000_000.0 in IEEE-754 is 688462201.4999999 (below .5).
    f = float(68.84622015) * 10_000_000.0
    assert f == 688462201.4999999
    js_int = math.floor(f + 0.5) if f >= 0 else -math.floor(-f + 0.5)
    assert js_int == 688462201
    # Canonical payload order matches mobile's template: am, la, ln, nonce, rm.
    import json

    payload = {"am": 50, "la": 688462201, "ln": -688462201, "nonce": "0" * 64, "rm": 1}
    expected = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert (
        compute_location_digest(
            lat=68.84622015, lng=-68.84622015, accuracy_m=5.0, nonce="0" * 64, recorded_at_ms=1
        )
        == expected
    )


def test_location_signed_message_vector_and_extra_equivalence() -> None:
    digest_hex = "aac6dbfba83b19da2a5853a22c5fc943860d689ca91e42ff7834baf7d513941f"
    def _lp(s: str) -> bytes:
        b = s.encode("utf-8")
        return len(b).to_bytes(4, "big") + b

    expected_hex = (
        b"lop-operator-v1\x00"
        + _lp("location")
        + _lp("sess-location-vec-1")
        + _lp("req-location-vec-0001")
        + _lp("c" * 64)
        + _lp(digest_hex)
    ).hex()
    # Build with exact sessionId from the vector file (no line-wrap ambiguity).
    m_extra = ov.signed_message(
        action="location",
        session_id="sess-location-vec-1",
        request_id="req-location-vec-0001",
        challenge="c" * 64,
        extra=digest_hex,
    )
    m_loc = ov.location_signed_message(
        session_id="sess-location-vec-1",
        request_id="req-location-vec-0001",
        challenge="c" * 64,
        location_digest=digest_hex,
    )
    assert m_extra == m_loc
    assert m_loc.hex() == expected_hex
    assert (
        hashlib.sha256(m_loc).hexdigest()
        == "8fa096bf293ed6b1b742501921b333253d3d94d120e905b9bf0fa0b981d28af7"
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"lat": True},
        {"lat": 91.0},
        {"lng": -181.0},
        {"accuracy_m": -0.1},
        {"nonce": "short"},
        {"nonce": "z" * 64},
        {"recorded_at_ms": 0},
        {"recorded_at_ms": True},
    ],
)
def test_valid_location_digest_inputs_rejects_bad_fields(overrides: dict[str, object]) -> None:
    base: dict[str, object] = {
        "lat": 43.65,
        "lng": -79.38,
        "accuracy_m": 12.5,
        "nonce": "a" * 64,
        "recorded_at_ms": 1766000000000,
    }
    base.update(overrides)
    assert valid_location_digest_inputs(**base) is False
