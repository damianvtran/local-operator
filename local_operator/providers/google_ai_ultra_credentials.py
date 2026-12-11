"""Bind each Ultra grant to its own non-exportable, provider-owned proof key."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric import ec

REF_FIELD = "dpop_secret_ref"
_REF_PREFIX = "GOOGLE_AI_ULTRA_DPOP_"
REF_PATTERN = re.compile(r"GOOGLE_AI_ULTRA_DPOP_[a-f0-9]{32}")
_SCALAR = re.compile(r"[a-f0-9]{64}")


def seal_credential(credential: dict[str, Any], base: Path) -> dict[str, Any]:
    from local_operator.providers.oauth.google_ai_ultra import _exchange_error
    from local_operator.providers.registry import store_provider_key

    scalar = credential.get("dpop_private")
    if (
        not isinstance(scalar, str)
        or not _SCALAR.fullmatch(scalar)
        or credential.get("type") != "oauth"
        or not all(
            credential.get(k) for k in ("account_id", "email", "client_id", "access", "refresh")
        )
    ):
        raise _exchange_error()
    ref = _REF_PREFIX + uuid.uuid4().hex
    # Fresh reference per enrollment: never overwrite a live key before the
    # auth row's new grant has committed. No raw token response enters auth.db.
    store_provider_key(ref, scalar, description="Google AI Ultra DPoP private key", base=base)
    return {
        REF_FIELD: ref,
        **{
            name: credential[name]
            for name in (
                "type",
                "account_id",
                "email",
                "access",
                "refresh",
                "expires",
                "refresh_expires",
                "client_id",
                "dpop_nonce",
            )
            if name in credential
        },
    }


def load_key(credential: dict[str, Any], base: Path | None) -> ec.EllipticCurvePrivateKey | None:
    from cryptography.hazmat.primitives.asymmetric import ec

    from local_operator.providers.registry import provider_secret_value

    ref = credential.get(REF_FIELD)
    # Never reinterpret an imported/modified row as an arbitrary secret lookup.
    if not isinstance(ref, str) or not REF_PATTERN.fullmatch(ref):
        return None
    value = provider_secret_value(ref, base=base)
    if not value or not _SCALAR.fullmatch(value):
        return None
    try:
        return ec.derive_private_key(int(value, 16), ec.SECP256R1())
    except ValueError:
        return None


def delete_key(credential: dict[str, Any], base: Path) -> None:
    from local_operator.secrets.access import open_store, session_id
    from local_operator.secrets.errors import SecretNotFound
    from local_operator.secrets.store import provider_secret_name

    ref = credential.get(REF_FIELD)
    if isinstance(ref, str) and REF_PATTERN.fullmatch(ref):
        try:
            open_store(base).delete(
                provider_secret_name(ref), role="provider", session_id=session_id()
            )
        except SecretNotFound:
            pass
