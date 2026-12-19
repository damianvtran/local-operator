"""Encrypt native plugin OAuth tokens at rest in Local Operator's SecretStore.

Follows the ``google_ai_ultra_credentials.py`` / ``bedrock/store.py`` precedent:
non-secret account metadata (``account_id``, ``email``, ``label``, ``bundles``,
``scopes``, ``expires``, ``has_refresh``, ``tokens_secret_ref``) remains in
``auth.db`` so account listing and status checks stay strictly token-free and
never touch the secret store, while ``access``, ``refresh``, and ``id_token``
values live exclusively in ``secrets/store.db`` under a regex-pinned
``PLUGIN_OAUTH_TOKENS_<uuid4 hex>`` provider-role reference.

Pinning ``REF_PATTERN`` guarantees that a tampered or imported ``auth.db`` row
can never redirect token reads or deletes onto an arbitrary operator secret.
Legacy rows without ``tokens_secret_ref`` remain readable for backward
compatibility and upgrade automatically on the next refresh or re-auth.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from local_operator.mcp import redaction as mcp_redaction

REF_FIELD = "tokens_secret_ref"
_REF_PREFIX = "PLUGIN_OAUTH_TOKENS_"
REF_PATTERN = re.compile(r"PLUGIN_OAUTH_TOKENS_[a-f0-9]{32}")
_PLAINTEXT_TOKEN_FIELDS: tuple[str, ...] = ("access", "refresh", "refresh_token", "id_token")
_SEALED_TOKEN_FIELDS: tuple[str, ...] = ("access", "refresh", "id_token")


def is_plugin_oauth_provider(provider: str) -> bool:
    """Return True when ``provider`` is a built-in native plugin OAuth bucket."""
    return provider.startswith("plugin:")


def is_valid_token_ref(ref: object) -> bool:
    """Return True iff ``ref`` matches the pinned plugin token secret ref shape."""
    return isinstance(ref, str) and bool(REF_PATTERN.fullmatch(ref))


def seal_plugin_tokens(credential: Mapping[str, Any], base: Path) -> dict[str, Any]:
    """Seal OAuth token fields into ``SecretStore`` and return a token-free row dict.

    Mints a fresh ``PLUGIN_OAUTH_TOKENS_<uuid4 hex>`` reference per write so an
    uncommitted or failed SQLite transaction never overwrites a live secret.
    """
    from local_operator.providers.registry import store_provider_key

    row = dict(credential)
    tokens: dict[str, str] = {}
    for key in _SEALED_TOKEN_FIELDS:
        raw = row.get(key)
        if isinstance(raw, str) and raw.strip():
            tokens[key] = raw.strip()
    if "refresh" not in tokens:
        raw_rt = row.get("refresh_token")
        if isinstance(raw_rt, str) and raw_rt.strip():
            tokens["refresh"] = raw_rt.strip()

    if not tokens:
        if is_valid_token_ref(row.get(REF_FIELD)):
            return dict(credential)
        for key in _PLAINTEXT_TOKEN_FIELDS:
            row.pop(key, None)
        row["has_refresh"] = bool(row.get("has_refresh") is True)
        return row

    for val in tokens.values():
        mcp_redaction.register(val)

    ref = _REF_PREFIX + uuid.uuid4().hex
    store_provider_key(
        ref,
        json.dumps(tokens, separators=(",", ":")),
        description="Native plugin OAuth tokens",
        base=base,
    )

    for key in _PLAINTEXT_TOKEN_FIELDS:
        row.pop(key, None)
    row[REF_FIELD] = ref
    row["has_refresh"] = bool(tokens.get("refresh"))
    return row


def unseal_plugin_tokens(credential: Mapping[str, Any], base: Path | None) -> dict[str, Any]:
    """Return an in-memory copy of ``credential`` with sealed tokens decrypted.

    Fail-closed on malformed, missing, or unreadable ``tokens_secret_ref``:
    never falls back to arbitrary secret names or stray plaintext fields.
    Legacy rows without ``tokens_secret_ref`` pass through unchanged.
    """
    from local_operator.providers.registry import provider_secret_value

    row = dict(credential)
    if REF_FIELD not in row:
        for key in _PLAINTEXT_TOKEN_FIELDS:
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                mcp_redaction.register(val.strip())
        return row

    # Never allow stray plaintext alongside a ref field to bypass SecretStore.
    for key in _PLAINTEXT_TOKEN_FIELDS:
        row.pop(key, None)

    ref = row.get(REF_FIELD)
    if not is_valid_token_ref(ref):
        return row

    assert isinstance(ref, str)
    raw = provider_secret_value(ref, base=base)
    if not raw:
        return row

    try:
        parsed = json.loads(raw)
    except ValueError:
        return row
    if not isinstance(parsed, dict):
        return row

    for key in _SEALED_TOKEN_FIELDS:
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            cleaned = val.strip()
            row[key] = cleaned
            mcp_redaction.register(cleaned)
    return row


def delete_plugin_tokens(credential: Mapping[str, Any], base: Path) -> None:
    """Delete the encrypted token bundle referenced by ``credential``, if valid."""
    from local_operator.secrets.access import open_store, session_id
    from local_operator.secrets.errors import SecretNotFound
    from local_operator.secrets.keys import store_path
    from local_operator.secrets.store import provider_secret_name

    ref = credential.get(REF_FIELD)
    if not is_valid_token_ref(ref):
        return
    if not store_path(base).exists():
        return
    assert isinstance(ref, str)
    try:
        open_store(base).delete(provider_secret_name(ref), role="provider", session_id=session_id())
    except (SecretNotFound, FileNotFoundError):
        pass


__all__ = [
    "REF_FIELD",
    "REF_PATTERN",
    "delete_plugin_tokens",
    "is_plugin_oauth_provider",
    "is_valid_token_ref",
    "seal_plugin_tokens",
    "unseal_plugin_tokens",
]
