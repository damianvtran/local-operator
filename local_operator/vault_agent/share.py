"""Blind agent-delegated ``item.create`` (``secret(op="vault_share")``, S-10).

Reads an existing credential directly inside Python (session ``VariableStore``
first, falling back to the local encrypted store ``lop secret``), computes the
ck-v1 ``ValueMAC`` and canonical scalars, mints a pinned route-27 ``item.create``
challenge, verifies ``op_params_digest``, signs ``AgentProofMessage`` with the
endpoint's Ed25519 delegation key, and executes a single-shot ``POST
/v1/vaults/:vaultid/items?as=agent&endpoint_id=...``.

No plaintext secret value ever enters LLM context, tool arguments, tool
receipts, logs, or transcripts. Mutable ``bytearray`` working buffers (``r``,
value bytes, username bytes) are overwritten with zeros in ``finally:``.
Honest residual (S-10): immutable CPython ``str``/``bytes`` intermediates
created during JSON/HTTP encoding cannot be deterministically erased in pure
Python; containment relies on the process boundary, ``register_redaction``, and
``VaultClient`` error-text scrubbing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Callable, Literal, Mapping

from local_operator.vault_agent import crypto, eligibility, keys, trust, wire
from local_operator.vault_agent.client import ITEM_ID_RE, VaultClient
from local_operator.vault_agent.resolve import (
    ENROLL_GUIDANCE,
    GATE_CLOSED,
    INVALID_ID,
    KEY_UNREADABLE,
    LOCAL_STOPPED,
    NATIVE_APPROVAL_GUIDANCE,
    NATIVE_EPOCH_GUIDANCE,
    NATIVE_KEY_UNREADABLE,
    NATIVE_NOT_CONNECTED,
    NOT_CONNECTED,
    VaultAgentRefusal,
    _code,
    _validated_mint,
    default_client_factory,
    is_ambiguous_transport_error,
    pick_up_all,
    refusal_for,
    refusal_for_ambiguous_op,
)

#: Strict hex vault id shape enforced on ``vault_share`` (S-10).
STRICT_VAULT_ID_RE = re.compile(r"^vlt_[0-9a-f]{24}$")

#: Closed set of Vault item kinds accepted by UA and agent-server.
VALID_ITEM_KINDS = ("login", "api_key", "token", "note", "other")

#: Wire payload size limits matching Spec §1.4 & agent-server ``custody/client.go``.
MAX_VALUE_BYTES = 16_384
MAX_USERNAME_BYTES = 1_024
MAX_USERNAME_CHARS = 256
MAX_NAME_CHARS = 120
MAX_NAME_BYTES = 256

SourceStore = Literal["session", "lop_secret"]


@dataclass(frozen=True)
class SharedItem:
    """Metadata-only receipt returned by :func:`share_item`. Never carries secret bytes."""

    vault_id: str
    item_id: str
    expires_at: str | None


@dataclass(frozen=True)
class ShareDraft:
    """A validated share that has no vault or grant yet (no secret bytes read)."""

    gate: eligibility.Gate
    name: str
    kind: str
    source_secret: str
    source_store: SourceStore
    session_value_key: str | None
    source_username_secret: str | None
    username_source_store: SourceStore | None
    session_username_key: str | None
    literal_username: str | None

    @property
    def uses_persistent_store(self) -> bool:
        """Whether any credential being shared comes from persistent ``lop secret``."""
        return self.source_store == "lop_secret" or self.username_source_store == "lop_secret"


@dataclass(frozen=True)
class PreparedShare(ShareDraft):
    """Validated, pre-confirmation share plan (no secret bytes read yet)."""

    grant: eligibility.Grant
    vault_id: str
    ttl_seconds: int


def format_ttl_short(ttl_seconds: int) -> str:
    """Concise human duration label for confirmation metadata and CLI display."""

    if ttl_seconds <= 0:
        return "no expiry (durable)"
    if ttl_seconds % 86_400 == 0:
        days = ttl_seconds // 86_400
        return f"{days}d"
    if ttl_seconds % 3_600 == 0:
        hours = ttl_seconds // 3_600
        return f"{hours}h"
    if ttl_seconds % 60 == 0:
        minutes = ttl_seconds // 60
        return f"{minutes}m"
    return f"{ttl_seconds}s"


MAX_SOURCE_NAME_CHARS = 256


def _has_forbidden_display_chars(text: str) -> bool:
    """Reject control (Cc, including CR/LF/ESC/TAB/C1), line/paragraph separator
    (Zl/Zp), and Unicode Cf format/BiDi characters so confirmation cards can
    never be spoofed (S-3)."""

    return any(unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") for ch in text)


def _validate_item_name(raw_name: str | None) -> str:
    text = unicodedata.normalize("NFC", (raw_name or "").strip())
    if not text or len(text) > MAX_NAME_CHARS or len(text.encode("utf-8")) > MAX_NAME_BYTES:
        raise VaultAgentRefusal(
            "invalid_request",
            f"vault_share requires a display name between 1 and {MAX_NAME_CHARS} characters "
            f"(max {MAX_NAME_BYTES} UTF-8 bytes).",
        )
    if _has_forbidden_display_chars(text):
        raise VaultAgentRefusal(
            "invalid_request",
            "vault_share item name must not contain control or invisible format characters.",
        )
    return text


def _validate_ttl(ttl_seconds: int | None) -> int | None:
    if ttl_seconds is None:
        return None
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int):
        raise VaultAgentRefusal("invalid_request", "ttl_seconds must be an integer.")
    if ttl_seconds == 0:
        return 0
    if not (eligibility.MIN_ITEM_TTL_SECONDS <= ttl_seconds <= eligibility.MAX_ITEM_TTL_SECONDS):
        raise VaultAgentRefusal(
            "invalid_request",
            f"ttl_seconds must be 0 (durable) or between "
            f"{eligibility.MIN_ITEM_TTL_SECONDS} and {eligibility.MAX_ITEM_TTL_SECONDS} seconds.",
        )
    return ttl_seconds


def _validate_source_name(raw: str | None, *, field_name: str) -> str:
    from local_operator.secrets.store import is_reserved_secret_name

    # S-3: NFKC-normalize BEFORE checking reserved prefixes so fullwidth
    # lookalikes (e.g. ``ＬＯＰ_ＶＡＵＬＴ_ＤＥＬＥＧＡＴＩＯＮ_...``) are
    # rejected before any confirmation card is displayed, and reject control/Cf
    # characters + overly long names.
    ref = unicodedata.normalize("NFKC", (raw or "").strip())
    if not ref:
        raise VaultAgentRefusal("invalid_request", f"vault_share requires {field_name}.")
    if len(ref) > MAX_SOURCE_NAME_CHARS:
        raise VaultAgentRefusal(
            "invalid_request",
            f"{field_name} exceeds maximum length ({MAX_SOURCE_NAME_CHARS} characters).",
        )
    if _has_forbidden_display_chars(ref):
        raise VaultAgentRefusal(
            "invalid_request",
            f"{field_name} must not contain control or invisible format characters.",
        )
    if is_reserved_secret_name(ref):
        raise VaultAgentRefusal(
            "reserved_secret",
            f"{ref} is a harness-managed credential and cannot be shared to Radient Vault.",
        )
    return ref


def classify_secret_source(
    ref: str, session_credentials: Mapping[str, str] | None
) -> tuple[SourceStore, str | None]:
    """Identify whether ``ref`` lives in session credentials or persistent ``lop secret``.

    Matches ``_browser_secret_ref``'s exact session-first precedence: exact key
    first, then ``normalize_credential_key(ref)``, else ``lop_secret``.
    """

    if session_credentials:
        if ref in session_credentials:
            return "session", ref
        from local_operator.variables import normalize_credential_key

        normalized = normalize_credential_key(ref)
        if normalized is not None and normalized in session_credentials:
            return "session", normalized
    return "lop_secret", None


def _no_any_write_grant_refusal(*, native: bool = False) -> VaultAgentRefusal:
    """Refusal when ``vault_id`` was omitted and no live write grant exists."""

    return VaultAgentRefusal(
        "delegation_required",
        "This agent has no live share (write) grant for any Radient Vault. "
        + (
            NATIVE_APPROVAL_GUIDANCE
            if native
            else "Ask the user to run `lop vault connect` to approve share (write) "
            "access for a vault."
        ),
    )


def _ambiguous_write_vault_refusal(vault_ids: tuple[str, ...]) -> VaultAgentRefusal:
    """Refusal when ``vault_id`` was omitted and multiple write vaults are granted."""

    listed = ", ".join(vault_ids)
    return VaultAgentRefusal(
        "ambiguous_vault",
        f"vault_share needs a vault_id because this agent has share (write) access to "
        f"multiple vaults: {listed}. Pass one of those vault_id values and retry.",
    )


def _no_write_grant_refusal(
    grants: list[eligibility.Grant], *, vault_id: str, ttl_seconds: int | None, native: bool = False
) -> VaultAgentRefusal:
    """Build an actionable refusal explaining why no live grant covers this share."""

    vault_write_grants = [
        g
        for g in grants
        if not eligibility.grant_expired(g)
        and g.write
        and not g.tenant_wide
        and vault_id in g.vault_ids
    ]
    if vault_write_grants:
        caps = sorted(
            g.max_share_ttl_seconds for g in vault_write_grants if g.max_share_ttl_seconds
        )
        cap_hint = (
            f" (max allowed TTL: {format_ttl_short(caps[-1])}; durable ttl_seconds=0 is disallowed)"
            if caps
            else ""
        )
        if native:
            return VaultAgentRefusal(
                "delegation_required",
                f"The cached share (write) grant for {vault_id} does not allow this TTL{cap_hint}. "
                "Use a compatible TTL or ask the user for a new approval. "
                + NATIVE_APPROVAL_GUIDANCE,
            )
        if ttl_seconds is None:
            return VaultAgentRefusal(
                "delegation_required",
                f"This agent's share grant for {vault_id} has a max share expiry that cannot "
                "accept items. Ask the user to run `lop vault connect` to approve a share "
                "grant with a valid max expiry.",
            )
        return VaultAgentRefusal(
            "delegation_required",
            f"This agent's share grant for {vault_id} does not allow ttl_seconds={ttl_seconds}"
            f"{cap_hint}. Pass a shorter ttl_seconds or ask the user to run `lop vault connect` "
            "to approve a grant with a longer max expiry.",
        )
    other_vaults = eligibility.live_write_vault_ids(grants)
    other_hint = f" Granted write vaults: {', '.join(other_vaults)}." if other_vaults else ""
    return VaultAgentRefusal(
        "delegation_required",
        f"This agent has no live share (write) grant covering vault {vault_id}.{other_hint} "
        + (
            NATIVE_APPROVAL_GUIDANCE
            if native
            else "Ask the user to run `lop vault connect` to approve share (write) "
            "access for that vault."
        ),
    )


def _resolve_share_target(
    grants: list[eligibility.Grant],
    *,
    raw_vault: str,
    requested_ttl: int | None,
    expected_ae: int | None = None,
    min_generation: int = 1,
) -> tuple[str | None, eligibility.Grant | None, int | None, tuple[str, ...]]:
    """Resolve ``(vault_id, grant, effective_ttl, available_write_vaults)`` from ``grants``.

    When ``raw_vault`` is empty and the agent holds write access to exactly one
    unique vault across its live write grants, defaults to that vault. When
    ``requested_ttl`` is ``None``, defaults to the matching write grant's
    ``max_share_ttl_seconds`` (``0`` if durable is permitted).
    """

    write_vaults = eligibility.live_write_vault_ids(
        grants, expected_ae=expected_ae, min_generation=min_generation
    )
    vault = raw_vault
    if not vault:
        if len(write_vaults) != 1:
            return None, None, None, write_vaults
        vault = write_vaults[0]
    if requested_ttl is None:
        picked = eligibility.select_default_write_grant(
            grants, vault_id=vault, expected_ae=expected_ae, min_generation=min_generation
        )
        if picked is None:
            return vault, None, None, write_vaults
        return vault, picked[0], picked[1], write_vaults
    grant = eligibility.select_write_grant(
        grants,
        vault_id=vault,
        ttl_seconds=requested_ttl,
        expected_ae=expected_ae,
        min_generation=min_generation,
    )
    if grant is None:
        return vault, None, None, write_vaults
    return vault, grant, requested_ttl, write_vaults


def draft_share(
    config_dir: Path,
    *,
    source_secret: str,
    name: str,
    kind: str = "other",
    source_username_secret: str | None = None,
    username: str | None = None,
    session_credentials: Mapping[str, str] | None = None,
) -> tuple[ShareDraft, str]:
    """Validate everything but the vault: ``(draft, key fingerprint)``. No network."""

    ref = _validate_source_name(source_secret, field_name="source_secret")
    normalized_name = _validate_item_name(name)
    item_kind = (kind or "other").strip()
    if item_kind not in VALID_ITEM_KINDS:
        raise VaultAgentRefusal(
            "invalid_request",
            f"vault_share kind must be one of {', '.join(VALID_ITEM_KINDS)}.",
        )

    user_ref: str | None = None
    literal_user: str | None = None
    if source_username_secret is not None and username is not None:
        raise VaultAgentRefusal(
            "invalid_request",
            "Pass either source_username_secret or username, not both.",
        )
    if source_username_secret is not None:
        user_ref = _validate_source_name(
            source_username_secret, field_name="source_username_secret"
        )
    elif username is not None:
        if _has_forbidden_display_chars(username):
            raise VaultAgentRefusal(
                "invalid_request",
                "username must not contain control or invisible format characters.",
            )
        if len(username) > MAX_USERNAME_CHARS or len(username.encode("utf-8")) > MAX_USERNAME_BYTES:
            raise VaultAgentRefusal(
                "invalid_request",
                f"username exceeds maximum length ({MAX_USERNAME_CHARS} chars / "
                f"{MAX_USERNAME_BYTES} UTF-8 bytes).",
            )
        literal_user = username if username else None

    if eligibility.is_locally_stopped(config_dir):
        raise VaultAgentRefusal("locally_stopped", LOCAL_STOPPED)

    gate = eligibility.gate(config_dir)
    if gate is None:
        raise VaultAgentRefusal("not_available", GATE_CLOSED)
    if not gate.is_gen2 and eligibility.is_floor_pinned_gen2(config_dir):
        raise VaultAgentRefusal(
            "floor_unavailable",
            "This device is pinned to Vault Generation 2; refusing Gen 1 fallback. "
            + ENROLL_GUIDANCE,
        )
    try:
        seed = keys.load_seed(gate.endpoint_id, config_dir)
    except Exception:  # noqa: BLE001 - damaged key or store failure
        raise VaultAgentRefusal(
            "key_unreadable", NATIVE_KEY_UNREADABLE if gate.is_gen2 else KEY_UNREADABLE
        ) from None
    if seed is None:
        raise VaultAgentRefusal(
            "not_connected", NATIVE_NOT_CONNECTED if gate.is_gen2 else NOT_CONNECTED
        )
    fingerprint = keys.fingerprint_for_seed(seed)
    if gate.is_gen2 and fingerprint != gate.key_fingerprint:
        raise VaultAgentRefusal("key_unreadable", NATIVE_KEY_UNREADABLE)

    source_store, session_value_key = classify_secret_source(ref, session_credentials)
    username_source_store: SourceStore | None = None
    session_username_key: str | None = None
    if user_ref is not None:
        username_source_store, session_username_key = classify_secret_source(
            user_ref, session_credentials
        )
    draft = ShareDraft(
        gate=gate,
        name=normalized_name,
        kind=item_kind,
        source_secret=ref,
        source_store=source_store,
        session_value_key=session_value_key,
        source_username_secret=user_ref,
        username_source_store=username_source_store,
        session_username_key=session_username_key,
        literal_username=literal_user,
    )
    return draft, fingerprint


def bind_share(
    draft: ShareDraft, grant: eligibility.Grant, *, vault_id: str, ttl_seconds: int
) -> PreparedShare:
    fields = {item.name: getattr(draft, item.name) for item in dataclass_fields(ShareDraft)}
    return PreparedShare(**fields, grant=grant, vault_id=vault_id, ttl_seconds=ttl_seconds)


def pair_ttl(ttl_seconds: int | None) -> int:
    """How long an item in a two-person vault lasts: seven days, or less if asked."""

    from local_operator.vault_agent.auto import PAIR_ITEM_TTL_SECONDS

    ttl = _validate_ttl(ttl_seconds)
    if ttl is None:
        return PAIR_ITEM_TTL_SECONDS
    if not 0 < ttl <= PAIR_ITEM_TTL_SECONDS:
        raise VaultAgentRefusal(
            "invalid_request",
            "A credential sent to one person lasts at most 7 days. Leave ttl_seconds out for "
            f"7 days, or pass 60 to {PAIR_ITEM_TTL_SECONDS}. Nothing was sent.",
        )
    return ttl


def prepare_share(
    config_dir: Path,
    *,
    source_secret: str,
    vault_id: str | None = None,
    name: str,
    kind: str = "other",
    ttl_seconds: int | None = None,
    source_username_secret: str | None = None,
    username: str | None = None,
    session_credentials: Mapping[str, str] | None = None,
    client_factory: Callable[[Path], VaultClient | None] = default_client_factory,
) -> PreparedShare:
    """Validate arguments, gate, seed, and write grant BEFORE operator confirmation.

    Reads ZERO secret bytes from ``lop secret``. Gen 2 uses only locally synced
    Console candidates. Gen 1 may perform one metadata-only route-29 refresh
    if ``agent_access.json`` predates scope caching or holds no
    cached write grant for ``(vault_id, ttl_seconds)``. When ``vault_id`` is
    omitted and the agent has write access to exactly one vault, defaults to it.
    When ``ttl_seconds`` is ``None``, defaults to the selected grant's
    ``max_share_ttl_seconds`` (``0`` for uncapped/durable grants).
    """

    config_dir = Path(config_dir)
    raw_vault = (vault_id or "").strip()
    if raw_vault and not STRICT_VAULT_ID_RE.fullmatch(raw_vault):
        raise VaultAgentRefusal(
            "invalid_request",
            "vault_share requires a valid vault_id (vlt_<24 lowercase hex chars>).",
        )
    requested_ttl = _validate_ttl(ttl_seconds)
    draft, fingerprint = draft_share(
        config_dir,
        source_secret=source_secret,
        name=name,
        kind=kind,
        source_username_secret=source_username_secret,
        username=username,
        session_credentials=session_credentials,
    )
    gate = draft.gate

    expected_ae = gate.ae if gate.is_gen2 else None
    min_gen = 2 if gate.is_gen2 else 1
    cache_revision = None
    if gate.is_gen2:
        from local_operator.vault_agent import native_grants

        views = native_grants.read_views(config_dir, gate)
        cached = [*views.current, *views.retained]
        batches = (views.current, views.retained)
    else:
        cache_revision = eligibility.grant_cache_revision(config_dir)
        cached = eligibility.read_grants(
            config_dir,
            tenant_id=gate.tenant_id,
            endpoint_id=gate.endpoint_id,
            fingerprint=fingerprint,
        )
        batches = (cached,) if eligibility.has_cached_scope(config_dir) else ()
    vault: str | None = None
    grant: eligibility.Grant | None = None
    effective_ttl: int | None = None
    for batch in batches:
        # A unique current default stays the target even if its TTL needs a
        # retained hint. An unrelated old vault must not replace that default.
        target = vault or raw_vault
        vault, grant, effective_ttl, cached_write_vaults = _resolve_share_target(
            batch,
            raw_vault=target,
            requested_ttl=requested_ttl,
            expected_ae=expected_ae,
            min_generation=min_gen,
        )
        if not target and len(cached_write_vaults) > 1:
            raise _ambiguous_write_vault_refusal(cached_write_vaults)
        if grant is not None:
            break

    if grant is None or vault is None or effective_ttl is None:
        if gate.is_gen2:
            if not cached:
                raise VaultAgentRefusal("not_connected", NATIVE_NOT_CONNECTED)
            if not raw_vault and not eligibility.live_write_vault_ids(cached):
                raise _no_any_write_grant_refusal(native=True)
            raise _no_write_grant_refusal(
                cached, vault_id=vault or raw_vault, ttl_seconds=requested_ttl, native=True
            )
        # Refresh route-29 delegations when the cache predates S-10 scope fields
        # or does not carry a matching write grant yet.
        try:
            client = client_factory(config_dir)
        except Exception:  # noqa: BLE001
            client = None
        if client is None:
            raise VaultAgentRefusal(
                "identity_required",
                "The user is not signed in to Radient on this machine. Ask them to run "
                "`lop login radient`.",
            )
        try:
            refreshed = pick_up_all(
                client,
                tenant_id=gate.tenant_id,
                endpoint_id=gate.endpoint_id,
                fingerprint=fingerprint,
                expected_ae=expected_ae,
                min_generation=min_gen,
            )
        except Exception as exc:  # noqa: BLE001
            raise refusal_for(
                config_dir, exc, operation="share", cache_revision=cache_revision
            ) from None
        if not refreshed:
            eligibility.clear_grant(config_dir, expected_revision=cache_revision)
            raise VaultAgentRefusal("not_connected", NOT_CONNECTED)
        if not eligibility.write_grant(
            config_dir, refreshed[0], grants=refreshed, expected_revision=cache_revision
        ):
            raise VaultAgentRefusal("not_connected", NOT_CONNECTED)
        vault, grant, effective_ttl, refreshed_write_vaults = _resolve_share_target(
            refreshed,
            raw_vault=raw_vault,
            requested_ttl=requested_ttl,
            expected_ae=expected_ae,
            min_generation=min_gen,
        )
        if not raw_vault and len(refreshed_write_vaults) > 1:
            raise _ambiguous_write_vault_refusal(refreshed_write_vaults)
        if not raw_vault and len(refreshed_write_vaults) == 0:
            raise _no_any_write_grant_refusal()
        if grant is None or vault is None or effective_ttl is None:
            raise _no_write_grant_refusal(
                refreshed,
                vault_id=vault or raw_vault,
                ttl_seconds=requested_ttl,
            )

    if not STRICT_VAULT_ID_RE.fullmatch(vault):
        raise VaultAgentRefusal(
            "invalid_request",
            "vault_share requires a valid vault_id (vlt_<24 lowercase hex chars>).",
        )

    ids = (gate.tenant_id, gate.endpoint_id, grant.delegation_id, vault, draft.name)
    if any(unicodedata.normalize("NFC", item) != item for item in ids):
        raise VaultAgentRefusal("invalid_id", INVALID_ID)

    return bind_share(draft, grant, vault_id=vault, ttl_seconds=effective_ttl)


def _read_persistent_secret(
    ref: str,
    config_dir: Path,
    *,
    secret_reader: Callable[[str, Path], bytes] | None,
) -> str:
    from local_operator.secrets.access import retrieve_secret
    from local_operator.secrets.errors import SecretNotFound, SecretStoreError

    try:
        raw = secret_reader(ref, config_dir) if secret_reader else retrieve_secret(ref, config_dir)
    except SecretNotFound:
        raise VaultAgentRefusal(
            "secret_not_found",
            f"No secret named {ref!r} exists in this session or the local secret store.",
        ) from None
    except SecretStoreError as exc:
        raise VaultAgentRefusal("secret_store_error", str(exc)) from None
    if isinstance(raw, (bytes, bytearray)):
        try:
            return bytes(raw).decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            raise VaultAgentRefusal(
                "invalid_request",
                f"Secret {ref!r} is not valid UTF-8 text and cannot be stored in Radient Vault.",
            ) from None
    return str(raw)


def _seed_and_client(
    config_dir: Path,
    prepared: PreparedShare,
    client_factory: Callable[[Path], VaultClient | None],
) -> tuple[bytes, VaultClient]:
    """This device's key and the signed-in person's client, or a refusal."""
    if eligibility.is_locally_stopped(config_dir):
        raise VaultAgentRefusal("locally_stopped", LOCAL_STOPPED)
    if not prepared.gate.is_gen2 and eligibility.is_floor_pinned_gen2(config_dir):
        raise VaultAgentRefusal(
            "floor_unavailable",
            "This device is pinned to Vault Generation 2; refusing Gen 1 fallback. "
            + ENROLL_GUIDANCE,
        )

    try:
        seed = keys.load_seed(prepared.gate.endpoint_id, config_dir)
    except Exception:  # noqa: BLE001
        raise VaultAgentRefusal("key_unreadable", KEY_UNREADABLE) from None
    if seed is None:
        raise VaultAgentRefusal("not_connected", NOT_CONNECTED)
    try:
        client = client_factory(config_dir)
    except Exception:  # noqa: BLE001
        client = None
    if client is None:
        raise VaultAgentRefusal(
            "identity_required",
            "The user is not signed in to Radient on this machine. Ask them to run "
            "`lop login radient`.",
        )
    return seed, client


class ChallengeRefused(VaultAgentRefusal):
    """This challenge can no longer be used, and nothing was stored under it.

    The Authority binds a challenge to the vault's member epoch, so this is also
    how a share learns that someone was added after the challenge was issued.
    """


def _challenge_refused(exc: BaseException) -> bool:
    """A definite answer about the challenge itself, never a lost response."""
    status, code, details = _code(exc)
    reason = details.get("reason")
    return status in (403, 409) and (
        code == "delegation_required"
        or (code == "assertion_invalid" and reason == "proof_invalid")
        or (code == "invalid_state" and reason == "op_expired")
    )


@dataclass(frozen=True)
class ShareChallenge:
    """One verified Gen 2 share challenge, and the client that obtained it.

    Held apart from the share so a caller can ask who can read the vault AFTER
    the challenge exists: anyone added later moves the epoch and the share is
    refused. Asking before it would let that person in unseen.
    """

    prepared: PreparedShare
    client: VaultClient = field(repr=False)
    anchor: trust.TrustAnchor = field(repr=False)
    verified: trust.VerifiedChallenge = field(repr=False)


def _open_share_v2(
    config_dir: Path,
    prepared: PreparedShare,
    *,
    seed: bytes,
    client: VaultClient,
    trust_anchor: trust.TrustAnchor | None,
    clock: Callable[[], float],
) -> ShareChallenge:
    gate = prepared.gate
    grant = prepared.grant
    if not gate.is_gen2 or not grant.is_gen2 or grant.tenant_wide or grant.ae != gate.ae:
        raise VaultAgentRefusal("delegation_required", NATIVE_NOT_CONNECTED)

    try:
        anchor = trust_anchor if trust_anchor is not None else trust.TrustAnchor.default()
    except trust.TrustError as exc:
        raise VaultAgentRefusal(exc.code, str(exc)) from None

    # 1. Fetch & verify bootstrap (KRL, Floor GF, share-recipient & share-op certs).
    try:
        raw_bootstrap = client.agent_bootstrap()
    except Exception as exc:  # noqa: BLE001
        raise refusal_for(config_dir, exc, operation="share", native=True) from None
    try:
        bootstrap = anchor.verify_bootstrap(
            raw_bootstrap,
            config_dir=config_dir,
            now=clock(),
            required_purposes=("share-recipient", "share-op"),
        )
    except trust.TrustError as exc:
        raise VaultAgentRefusal(exc.code, str(exc)) from None

    # 2. Mint device-signed share challenge & verify Authority-signed challenge.
    ts_ch = int(clock())
    ch_sig = keys.sign_proof(
        seed,
        wire.challenge_req_sig_message(
            op_kind="share",
            vault=prepared.vault_id,
            delegation_id=grant.delegation_id,
            eid=gate.endpoint_id,
            ts_unix=ts_ch,
        ),
    )
    try:
        raw_chal = client.agent_challenge(
            {
                "op_kind": "share",
                "vault": prepared.vault_id,
                "delegation": grant.delegation_id,
                "eid": gate.endpoint_id,
                "ts": ts_ch,
                "sig": ch_sig,
            }
        )
    except Exception as exc:  # noqa: BLE001
        raise refusal_for(config_dir, exc, operation="share", native=True) from None

    try:
        chal = anchor.verify_challenge_response(
            raw_chal,
            bootstrap=bootstrap,
            expected_op_kind="share",
            expected_tenant=gate.tenant_id,
            expected_vault=prepared.vault_id,
            expected_eid=gate.endpoint_id,
            expected_ae=gate.ae,
            config_dir=config_dir,
            now=clock(),
        )
    except trust.TrustError as exc:
        message = NATIVE_EPOCH_GUIDANCE if exc.code == "trust_endpoint_epoch_mismatch" else str(exc)
        raise VaultAgentRefusal(exc.code, message) from None
    return ShareChallenge(prepared=prepared, client=client, anchor=anchor, verified=chal)


def open_share(
    config_dir: Path,
    prepared: PreparedShare,
    *,
    client_factory: Callable[[Path], VaultClient | None] = default_client_factory,
    clock: Callable[[], float] = time.time,
    trust_anchor: trust.TrustAnchor | None = None,
) -> ShareChallenge:
    """Get the Gen 2 challenge for one share. Reads no secret and uploads nothing."""
    config_dir = Path(config_dir)
    seed, client = _seed_and_client(config_dir, prepared, client_factory)
    return _open_share_v2(
        config_dir, prepared, seed=seed, client=client, trust_anchor=trust_anchor, clock=clock
    )


def _execute_share_v2(
    config_dir: Path,
    prepared: PreparedShare,
    *,
    seed: bytes,
    challenge: ShareChallenge,
    value_buf: bytearray,
    username_buf: bytearray,
    r_buf: bytearray,
    raw_value: str,
    raw_username: str | None,
    clock: Callable[[], float],
    op_id_override: str | None,
) -> SharedItem:
    """Gen 2 v2.1 blind share: outer Ed25519 v2 proof + inner P-256 HPKE ciphertext."""

    gate = prepared.gate
    grant = prepared.grant
    client, anchor, chal = challenge.client, challenge.anchor, challenge.verified
    if clock() >= chal.exp_unix:
        raise ChallengeRefused(
            "challenge_expired", "Radient Vault's challenge expired. Nothing was uploaded."
        )
    try:
        share_cert = chal.bootstrap.cert_for("share-recipient")
        chal.bootstrap.check_valid_at(clock(), cert=share_cert)
    except trust.TrustError as exc:
        raise VaultAgentRefusal(exc.code, str(exc)) from None
    op_id = op_id_override or f"vop_{os.urandom(16).hex()}"
    mac = wire.value_mac(r_buf, value_buf, username_buf)
    value_mac_digest = hashlib.sha256(mac).digest()

    inner_buf = bytearray()
    try:
        ctx = wire.ctx_share(
            tenant=gate.tenant_id,
            vault=prepared.vault_id,
            eid=gate.endpoint_id,
            ae=gate.ae,
            delegation_id=grant.delegation_id,
            challenge_id=chal.challenge_id,
            ledger=chal.ledger,
            recipient_pk_sec1=share_cert.pk_bytes,
            de_epoch=chal.de_epoch,
            dg_epoch=chal.dg_epoch,
            generation=chal.generation,
            floor_serial=chal.bootstrap.floor.serial,
            krl_epoch=chal.bootstrap.krl.krl_epoch,
            challenge_exp=chal.exp_unix,
            kind=prepared.kind,
            ttl=prepared.ttl_seconds,
            op_id=op_id,
        )
        info = wire.info_share(ctx)
        inner_buf = bytearray(
            wire.encode_share_inner(
                kind=prepared.kind,
                name=prepared.name,
                value=value_buf,
                username=username_buf,
                mac_key=r_buf,
                value_mac_bytes=mac,
                tenant=gate.tenant_id,
                vault=prepared.vault_id,
                op_id=op_id,
                challenge_id=chal.challenge_id,
                ttl=prepared.ttl_seconds,
            )
        )
        sealed = crypto.hpke_seal(inner_buf, share_cert.pk_bytes, info=info)
        ts_op = int(clock())
        proof_msg = wire.share_proof_message_v2(ctx=ctx, sealed=sealed, ts_unix=ts_op)
    except ValueError:
        raise VaultAgentRefusal("invalid_id", INVALID_ID) from None
    finally:
        for idx in range(len(inner_buf)):
            inner_buf[idx] = 0

    sig = keys.sign_proof(seed, proof_msg)
    # Outer request carries ZERO cleartext name, value, username, or mac_key (Spec §5.1).
    payload = {
        "op": op_id,
        "challenge": chal.challenge_id,
        "ledger": str(chal.ledger),
        "vault": prepared.vault_id,
        "delegation": grant.delegation_id,
        "eid": gate.endpoint_id,
        "ae": gate.ae,
        "kind": prepared.kind,
        "ttl": prepared.ttl_seconds,
        "kid": share_cert.kid,
        "krl_epoch": chal.bootstrap.krl.krl_epoch,
        "floor_serial": chal.bootstrap.floor.serial,
        "ts": ts_op,
        "sealed": crypto.b64url_encode(sealed),
        "sig": sig,
    }
    wire_bytes = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    if wire_bytes > wire.MAX_SHARE_REQUEST_BYTES:
        raise VaultAgentRefusal(
            "payload_too_large",
            f"Sealed share request ({wire_bytes} B) exceeds {wire.MAX_SHARE_REQUEST_BYTES} B cap.",
        )

    try:
        body = client.agent_share(
            payload,
            extra_secrets=[prepared.name, raw_value, raw_username, wire.b64url(bytes(r_buf))],
        )
    except Exception as exc:  # noqa: BLE001 - single-shot; never auto-resubmit
        # Any 5xx: a server that failed after storing the item can't say that it did.
        if is_ambiguous_transport_error(exc) or (_code(exc)[0] or 0) >= 500:
            raise refusal_for_ambiguous_op(
                client,
                anchor=anchor,
                bootstrap=chal.bootstrap,
                seed=seed,
                op_id=op_id,
                eid=gate.endpoint_id,
                challenge_exp=chal.exp_unix,
                operation="share",
                config_dir=config_dir,
                clock=clock,
            ) from None
        refusal = refusal_for(config_dir, exc, operation="share", native=True)
        if _challenge_refused(exc):
            raise ChallengeRefused(refusal.code, str(refusal)) from None
        raise refusal from None

    try:
        receipt = anchor.verify_share_receipt(
            body,
            bootstrap=chal.bootstrap,
            ctx=ctx,
            expected_op_id=op_id,
            expected_value_mac_digest=value_mac_digest,
            eid=gate.endpoint_id,
            expected_krl_epoch=chal.bootstrap.krl.krl_epoch,
            expected_floor_serial=chal.bootstrap.floor.serial,
            expected_generation=chal.generation,
            config_dir=config_dir,
            now=clock(),
        )
    except trust.TrustError as exc:
        raise VaultAgentRefusal(exc.code, str(exc)) from None

    if not ITEM_ID_RE.fullmatch(receipt.item_id):
        raise VaultAgentRefusal(
            "protocol_error",
            "Radient Vault returned an invalid item id in share_receipt.",
        )
    return SharedItem(
        vault_id=prepared.vault_id,
        item_id=receipt.item_id,
        expires_at=receipt.expires_at,
    )


def execute_prepared_share(
    config_dir: Path,
    prepared: PreparedShare,
    *,
    session_credentials: Mapping[str, str] | None = None,
    register_redaction: Callable[[str], None] | None = None,
    client_factory: Callable[[Path], VaultClient | None] = default_client_factory,
    clock: Callable[[], float] = time.time,
    secret_reader: Callable[[str, Path], bytes] | None = None,
    trust_anchor: trust.TrustAnchor | None = None,
    op_id_override: str | None = None,
    mac_key_override: bytes | None = None,
    challenge: ShareChallenge | None = None,
) -> SharedItem:
    """Execute the blind wrap + single-shot share AFTER confirmation."""

    config_dir = Path(config_dir)
    cache_revision = None if prepared.gate.is_gen2 else eligibility.grant_cache_revision(config_dir)
    if challenge is not None and challenge.prepared is not prepared:
        raise VaultAgentRefusal("invalid_request", "That challenge is for another share.")
    seed, client = _seed_and_client(
        config_dir,
        prepared,
        # The person who got the challenge also makes the share.
        client_factory if challenge is None else lambda _root: challenge.client,
    )

    # Read secret value directly inside Python (never entering LLM context).
    if prepared.source_store == "session":
        value = (session_credentials or {}).get(prepared.session_value_key or "")
        if value is None:
            raise VaultAgentRefusal(
                "secret_not_found",
                f"Session credential {prepared.source_secret!r} is no longer available.",
            )
    else:
        value = _read_persistent_secret(
            prepared.source_secret, config_dir, secret_reader=secret_reader
        )

    if not value:
        raise VaultAgentRefusal(
            "invalid_request",
            f"Secret {prepared.source_secret!r} is empty and cannot be shared to Radient Vault.",
        )
    if register_redaction is not None:
        register_redaction(value)

    resolved_username: str | None = prepared.literal_username
    if prepared.source_username_secret is not None:
        if prepared.username_source_store == "session":
            resolved_username = (session_credentials or {}).get(prepared.session_username_key or "")
            if resolved_username is None:
                raise VaultAgentRefusal(
                    "secret_not_found",
                    f"Session credential {prepared.source_username_secret!r} is no longer "
                    "available.",
                )
        else:
            resolved_username = _read_persistent_secret(
                prepared.source_username_secret, config_dir, secret_reader=secret_reader
            )
        if resolved_username and register_redaction is not None:
            register_redaction(resolved_username)
        if resolved_username == "":
            resolved_username = None

    value_bytes_raw = value.encode("utf-8")
    if len(value_bytes_raw) > MAX_VALUE_BYTES:
        raise VaultAgentRefusal(
            "payload_too_large",
            f"Secret {prepared.source_secret!r} exceeds Radient Vault's "
            f"{MAX_VALUE_BYTES}-byte limit.",
        )
    username_bytes_raw = (resolved_username or "").encode("utf-8")
    if resolved_username is not None and (
        len(resolved_username) > MAX_USERNAME_CHARS or len(username_bytes_raw) > MAX_USERNAME_BYTES
    ):
        raise VaultAgentRefusal(
            "payload_too_large",
            f"Username exceeds Radient Vault's {MAX_USERNAME_CHARS}-char / "
            f"{MAX_USERNAME_BYTES}-byte limit.",
        )

    if mac_key_override is not None and len(mac_key_override) != 32:
        raise VaultAgentRefusal("invalid_request", "mac_key_override must be 32 bytes.")
    r_buf = bytearray(mac_key_override if mac_key_override is not None else os.urandom(32))
    value_buf = bytearray(value_bytes_raw)
    username_buf = bytearray(username_bytes_raw)
    try:
        # Gen 2 v2.1 blind HPKE share (never silently downgrades to Gen 1).
        if prepared.gate.is_gen2:
            return _execute_share_v2(
                config_dir,
                prepared,
                seed=seed,
                challenge=challenge
                or _open_share_v2(
                    config_dir,
                    prepared,
                    seed=seed,
                    client=client,
                    trust_anchor=trust_anchor,
                    clock=clock,
                ),
                value_buf=value_buf,
                username_buf=username_buf,
                r_buf=r_buf,
                raw_value=value,
                raw_username=resolved_username,
                clock=clock,
                op_id_override=op_id_override,
            )

        # Explicit Gen 1 fallback path (only when gate.generation == 1 and not floor-pinned).
        mac = wire.value_mac(r_buf, value_buf, username_buf)
        scalars = wire.item_create_scalars(
            prepared.ttl_seconds,
            prepared.kind,
            bool(username_buf),
            prepared.name,
            mac,
        )
        typed_params = [wire.b64url(sc) for sc in scalars]
        params_hash_bytes = wire.hash_params(scalars)
        expected_digest = wire.b64url(params_hash_bytes)

        try:
            answer = client.mint_item_create(
                tenant_id=prepared.gate.tenant_id,
                vault_id=prepared.vault_id,
                typed_params=typed_params,
            )
        except VaultAgentRefusal:
            raise
        except Exception as exc:  # noqa: BLE001
            raise refusal_for(
                config_dir, exc, operation="share", cache_revision=cache_revision
            ) from None

        challenge_id, authority_id, ledger = _validated_mint(
            answer, tenant_id=prepared.gate.tenant_id
        )
        server_digest = answer.get("op_params_digest")
        if not isinstance(server_digest, str) or not hmac.compare_digest(
            server_digest, expected_digest
        ):
            raise VaultAgentRefusal(
                "protocol_error",
                "Radient Vault's challenge digest did not match the item parameters; "
                "nothing was uploaded.",
            )

        timestamp = int(clock())
        try:
            commitment = wire.item_create_commitment(
                tenant_id=prepared.gate.tenant_id,
                vault_id=prepared.vault_id,
                authority_challenge_id=authority_id,
                ledger_version=ledger,
                params_hash=params_hash_bytes,
            )
            message = wire.agent_proof_message(
                commitment=commitment,
                delegation_id=prepared.grant.delegation_id,
                endpoint_id=prepared.gate.endpoint_id,
                timestamp=timestamp,
            )
        except ValueError:
            raise VaultAgentRefusal("invalid_id", INVALID_ID) from None

        proof = keys.sign_proof(seed, message)
        value_mac_key_wire = wire.b64url(bytes(r_buf))
        try:
            body = client.create_item_as_agent(
                vault_id=prepared.vault_id,
                endpoint_id=prepared.gate.endpoint_id,
                challenge_id=challenge_id,
                delegation_id=prepared.grant.delegation_id,
                timestamp=timestamp,
                proof=proof,
                name=prepared.name,
                kind=prepared.kind,
                value=value,
                value_mac_key=value_mac_key_wire,
                username=resolved_username,
                ttl_seconds=prepared.ttl_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - single-shot; never auto-retried
            raise refusal_for(
                config_dir, exc, operation="share", cache_revision=cache_revision
            ) from None

        item = body.get("item") if isinstance(body.get("item"), dict) else body
        item_id = item.get("id") if isinstance(item, dict) else None
        if not isinstance(item_id, str) or not ITEM_ID_RE.fullmatch(item_id):
            raise VaultAgentRefusal(
                "protocol_error",
                "Radient Vault did not return an item id for the shared credential.",
            )
        resp_vault = item.get("vault_id") if isinstance(item, dict) else None
        expires_at = item.get("expires_at") if isinstance(item, dict) else None
        return SharedItem(
            vault_id=(
                resp_vault if isinstance(resp_vault, str) and resp_vault else prepared.vault_id
            ),
            item_id=item_id,
            expires_at=expires_at if isinstance(expires_at, str) and expires_at else None,
        )
    finally:
        # Overwrite mutable working buffers in place. Note: immutable CPython
        # str/bytes intermediates created during JSON/HTTP encoding cannot be
        # deterministically zeroed in pure Python; process isolation,
        # register_redaction, and VaultClient error scrubbing carry containment.
        for buf in (r_buf, value_buf, username_buf):
            for idx in range(len(buf)):
                buf[idx] = 0


def share_item(
    config_dir: Path,
    *,
    source_secret: str,
    vault_id: str | None = None,
    name: str,
    kind: str = "other",
    ttl_seconds: int | None = None,
    source_username_secret: str | None = None,
    username: str | None = None,
    session_credentials: Mapping[str, str] | None = None,
    register_redaction: Callable[[str], None] | None = None,
    client_factory: Callable[[Path], VaultClient | None] = default_client_factory,
    clock: Callable[[], float] = time.time,
    secret_reader: Callable[[str, Path], bytes] | None = None,
    trust_anchor: trust.TrustAnchor | None = None,
    op_id_override: str | None = None,
    mac_key_override: bytes | None = None,
) -> SharedItem:
    """Convenience wrapper combining :func:`prepare_share` and :func:`execute_prepared_share`."""

    prepared = prepare_share(
        config_dir,
        source_secret=source_secret,
        vault_id=vault_id,
        name=name,
        kind=kind,
        ttl_seconds=ttl_seconds,
        source_username_secret=source_username_secret,
        username=username,
        session_credentials=session_credentials,
        client_factory=client_factory,
    )
    return execute_prepared_share(
        config_dir,
        prepared,
        session_credentials=session_credentials,
        register_redaction=register_redaction,
        client_factory=client_factory,
        clock=clock,
        secret_reader=secret_reader,
        trust_anchor=trust_anchor,
        op_id_override=op_id_override,
        mac_key_override=mac_key_override,
    )
