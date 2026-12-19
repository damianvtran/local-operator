"""Multi-account credential store and disambiguation for built-in native plugins.

Built-in native plugins (Google Workspace, Microsoft 365) store multiple
parallel OAuth accounts inside Local Operator's existing ``~/.local-operator/auth.db``
SQLite store with zero schema migration under dedicated provider buckets:

- ``"plugin:google-workspace"`` (deduped strictly by JWKS-verified Google ``sub``)
- ``"plugin:microsoft-365"`` (deduped strictly by JWKS-verified ``"{tid}:{oid}"``)

Keeping these buckets outside ``providers/registry.py`` ensures zero bleed into
LLM model discovery, routing, or ``account.json`` provenance while reusing
``AuthStore``'s battle-tested per-credential cross-process refresh leases
(``auth_credential_refresh_leases``), write-ahead send markers
(``REFRESH_SEND_UNCONFIRMED_KEY``), and per-row dead-grant tombstones
(``GRANT_DEAD_AT_KEY``).

Security contract: :class:`PluginAccountSummary` uses ``extra="forbid"`` and
strictly excludes all secret material (``access``, ``refresh``, ``id_token``,
``client_secret``) so summaries are always safe to pass across HTTP, IPC, UI,
TUI, CLI, and tool outputs.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from local_operator.mcp import redaction as mcp_redaction
from local_operator.paths import config_dir
from local_operator.providers.auth_store import (
    GRANT_DEAD_REASON_KEY,
    AuthStore,
    StoredCredential,
    shared_auth_store,
)

GOOGLE_WORKSPACE_PLUGIN_ID = "google-workspace"
MICROSOFT_365_PLUGIN_ID = "microsoft-365"
GOOGLE_WORKSPACE_AUTH_PROVIDER = "plugin:google-workspace"
MICROSOFT_365_AUTH_PROVIDER = "plugin:microsoft-365"

#: Well-known Microsoft consumer (Personal MSA / Outlook.com / Live.com) tenant GUID.
MICROSOFT_PERSONAL_TENANT_ID = "9188040d-6c67-4c5b-b112-36a304b66dad"

_PROVIDER_ALIASES: dict[str, str] = {
    "google-workspace": GOOGLE_WORKSPACE_AUTH_PROVIDER,
    "google_workspace": GOOGLE_WORKSPACE_AUTH_PROVIDER,
    "google": GOOGLE_WORKSPACE_AUTH_PROVIDER,
    GOOGLE_WORKSPACE_AUTH_PROVIDER: GOOGLE_WORKSPACE_AUTH_PROVIDER,
    "microsoft-365": MICROSOFT_365_AUTH_PROVIDER,
    "microsoft_365": MICROSOFT_365_AUTH_PROVIDER,
    "microsoft": MICROSOFT_365_AUTH_PROVIDER,
    "m365": MICROSOFT_365_AUTH_PROVIDER,
    MICROSOFT_365_AUTH_PROVIDER: MICROSOFT_365_AUTH_PROVIDER,
}

_AUTH_PROVIDER_TO_PLUGIN_ID: dict[str, str] = {
    GOOGLE_WORKSPACE_AUTH_PROVIDER: GOOGLE_WORKSPACE_PLUGIN_ID,
    MICROSOFT_365_AUTH_PROVIDER: MICROSOFT_365_PLUGIN_ID,
}

_LABEL_MAX_LEN = 64
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

PluginAccountStatus = Literal["connected", "needs_reauth", "expired"]
PluginAccountType = Literal["workspace", "personal", "work_school", "unknown"]


class PluginAccountError(ValueError):
    """Structured error raised for missing, ambiguous, or invalid plugin accounts."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "account_error",
        candidates: tuple[PluginAccountSummary, ...] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.candidates = candidates


class PluginAccountSummary(BaseModel):
    """Strictly token-free summary of one connected built-in plugin account.

    Safe to return over Desktop HTTP APIs, IPC, TUI, CLI, and tool outputs.
    ``extra="forbid"`` guarantees secret keys cannot sneak in via dict spreads.
    """

    model_config = ConfigDict(extra="forbid")

    account_id: str
    provider: str
    plugin_id: str
    credential_id: int
    email: str
    display_name: str = ""
    label: str = ""
    is_default: bool = False
    domain: str | None = None
    tenant_id: str | None = None
    account_type: PluginAccountType = "unknown"
    bundles: list[str] = Field(default_factory=list)
    scopes: list[str] = Field(default_factory=list)
    status: PluginAccountStatus = "connected"
    dead_reason: str | None = None
    client_mode: str = "broker"
    created_at: int = 0
    updated_at: int = 0

    @property
    def display_tag(self) -> str:
        """Human-readable account identifier such as ``Work <alice@acme.com>``."""
        identity = self.email or self.account_id
        if self.label and identity:
            return f"{self.label} <{identity}>"
        return self.label or identity


@dataclass(frozen=True)
class PluginAccountAddition:
    """Token-free result of the store's add-only identity decision."""

    summary: PluginAccountSummary
    added: bool
    disabled: bool


@dataclass(frozen=True)
class ResolvedPluginAccount:
    """Result of resolving a tool call's optional ``account`` parameter."""

    summary: PluginAccountSummary
    credential_id: int
    other_accounts: tuple[PluginAccountSummary, ...] = ()
    default_used: bool = False


def normalize_plugin_auth_provider(provider: str) -> str:
    """Normalize a plugin ID or auth provider alias to ``"plugin:<slug>"``."""
    cleaned = provider.strip().lower()
    canonical = _PROVIDER_ALIASES.get(cleaned)
    if canonical is None:
        raise PluginAccountError(
            f"Unsupported built-in OAuth plugin provider {provider!r} "
            "(expected 'google-workspace' or 'microsoft-365').",
            code="invalid_provider",
        )
    return canonical


def plugin_id_for_auth_provider(provider: str) -> str:
    """Return the canonical plugin slug (``"google-workspace"`` / ``"microsoft-365"``)."""
    canonical = normalize_plugin_auth_provider(provider)
    return _AUTH_PROVIDER_TO_PLUGIN_ID[canonical]


def _validate_label(label: str) -> str:
    cleaned = _CONTROL_CHAR_RE.sub("", label).strip()
    if len(cleaned) > _LABEL_MAX_LEN:
        raise PluginAccountError(
            f"Account label must be at most {_LABEL_MAX_LEN} characters.",
            code="invalid_label",
        )
    return cleaned


def _default_label_for_account(
    *,
    email: str,
    account_type: PluginAccountType,
    domain: str | None,
) -> str:
    if account_type == "personal":
        return "Personal"
    if account_type in ("workspace", "work_school") and domain:
        stem = domain.split(".", 1)[0].strip()
        if stem:
            return stem[:1].upper() + stem[1:]
        return "Work"
    if "@" in email:
        host = email.split("@", 1)[1].lower()
        if host in ("gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com"):
            return "Personal"
        stem = host.split(".", 1)[0].strip()
        if stem:
            return stem[:1].upper() + stem[1:]
    return "Account"


def open_plugin_auth_store(
    config_root: Path | None = None,
    *,
    create_if_missing: bool = True,
) -> AuthStore | None:
    """Return the shared :class:`AuthStore` for ``config_root``.

    When ``create_if_missing=False`` and ``auth.db`` does not exist yet,
    returns ``None`` without touching disk so passive status checks never
    bootstrap an empty database.
    """
    root = (config_root if config_root is not None else config_dir()).expanduser()
    db_path = root / "auth.db"
    if not create_if_missing and not db_path.is_file():
        return None
    return shared_auth_store(db_path, config_dir=root)


def _store_for_read(
    *,
    config_root: Path | None,
    auth_store: AuthStore | None,
) -> AuthStore | None:
    if auth_store is not None:
        return auth_store
    return open_plugin_auth_store(config_root, create_if_missing=False)


def _store_for_write(
    *,
    config_root: Path | None,
    auth_store: AuthStore | None,
) -> AuthStore:
    if auth_store is not None:
        return auth_store
    store = open_plugin_auth_store(config_root, create_if_missing=True)
    assert store is not None
    return store


def _register_tokens_for_redaction(data: Mapping[str, Any]) -> None:
    for key in ("access", "refresh"):
        val = data.get(key)
        if isinstance(val, str) and val:
            mcp_redaction.register(val)


def _account_status_from_data(
    data: Mapping[str, Any],
    *,
    now_ms: int,
) -> tuple[PluginAccountStatus, str | None]:
    if AuthStore._grant_dead_at(dict(data)) is not None:
        raw_reason = data.get(GRANT_DEAD_REASON_KEY)
        reason = raw_reason if isinstance(raw_reason, str) and raw_reason else None
        return "needs_reauth", reason

    refresh_expires = data.get("refresh_expires")
    if (
        not isinstance(refresh_expires, bool)
        and isinstance(refresh_expires, (int, float))
        and int(refresh_expires) <= now_ms
    ):
        return "expired", None

    has_refresh = data.get("has_refresh") is True or (
        isinstance(data.get("refresh"), str) and bool(str(data.get("refresh")).strip())
    )
    if not has_refresh:
        expires = data.get("expires")
        if (
            not isinstance(expires, bool)
            and isinstance(expires, (int, float))
            and int(expires) <= now_ms
        ):
            return "expired", None

    return "connected", None


def _coerce_str_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        return [tok for tok in raw.split() if tok]
    if isinstance(raw, (list, tuple, set)):
        out: list[str] = []
        seen: set[str] = set()
        for item in raw:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    out.append(cleaned)
        return out
    return []


def _coerce_account_type(raw: Any) -> PluginAccountType:
    if raw in ("workspace", "personal", "work_school", "unknown"):
        return raw
    return "unknown"


def summarize_credential_row(
    row: StoredCredential,
    *,
    now_ms: int | None = None,
) -> PluginAccountSummary:
    """Project one ``auth_credentials`` row into a strictly token-free summary."""
    data = row.data if isinstance(row.data, dict) else {}
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    status, dead_reason = _account_status_from_data(data, now_ms=now)
    if row.disabled_cause is not None or row.credential_type != "oauth":
        status = "needs_reauth"

    raw_account_id = data.get("account_id") or row.identity_key or str(row.id)
    account_id = str(raw_account_id).strip()
    email = str(data.get("email") or "").strip()
    display_name = str(data.get("display_name") or "").strip()
    label = str(data.get("label") or "").strip()
    domain_raw = data.get("domain")
    domain = str(domain_raw).strip().lower() if isinstance(domain_raw, str) and domain_raw else None
    tenant_raw = data.get("tenant_id")
    tenant_id = str(tenant_raw).strip() if isinstance(tenant_raw, str) and tenant_raw else None
    account_type = _coerce_account_type(data.get("account_type"))
    bundles = _coerce_str_list(data.get("bundles"))
    scopes = _coerce_str_list(data.get("scopes"))
    client_mode = str(data.get("client_mode") or "broker").strip() or "broker"

    return PluginAccountSummary(
        account_id=account_id,
        provider=row.provider,
        plugin_id=plugin_id_for_auth_provider(row.provider),
        credential_id=row.id,
        email=email,
        display_name=display_name,
        label=label,
        is_default=bool(data.get("is_default") is True),
        domain=domain,
        tenant_id=tenant_id,
        account_type=account_type,
        bundles=bundles,
        scopes=scopes,
        status=status,
        dead_reason=dead_reason,
        client_mode=client_mode,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _list_plugin_rows(
    provider: str,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> list[StoredCredential]:
    canonical = normalize_plugin_auth_provider(provider)
    store = _store_for_read(config_root=config_root, auth_store=auth_store)
    if store is None:
        return []
    rows = store.list_credentials(canonical)
    return [row for row in rows if row.credential_type == "oauth"]


def list_accounts(
    provider: str,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> list[PluginAccountSummary]:
    """Return all connected/stored accounts for ``provider`` (default account first)."""
    rows = _list_plugin_rows(provider, config_root=config_root, auth_store=auth_store)
    now_ms = int(time.time() * 1000)
    summaries = [summarize_credential_row(row, now_ms=now_ms) for row in rows]
    summaries.sort(key=lambda a: (not a.is_default, a.created_at, a.credential_id))
    return summaries


def get_account(
    provider: str,
    account_id: str,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> PluginAccountSummary | None:
    """Return the token-free summary for a single ``account_id``, or ``None``."""
    target = account_id.strip()
    if not target:
        return None
    for summary in list_accounts(provider, config_root=config_root, auth_store=auth_store):
        if summary.account_id == target:
            return summary
    return None


def get_account_row(
    provider: str,
    account_id: str,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> StoredCredential | None:
    """Return the raw :class:`StoredCredential` row for ``(provider, account_id)``."""
    target = account_id.strip()
    if not target:
        return None
    for row in _list_plugin_rows(provider, config_root=config_root, auth_store=auth_store):
        row_account_id = str((row.data or {}).get("account_id") or row.identity_key or "").strip()
        if row_account_id == target:
            return row
    return None


def has_connected_account(
    provider: str,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> bool:
    """True when at least one account for ``provider`` currently has ``status == 'connected'``."""
    return any(
        acct.status == "connected"
        for acct in list_accounts(provider, config_root=config_root, auth_store=auth_store)
    )


def _account_payload(canonical: str, credential: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(credential)
    payload["type"] = "oauth"
    raw_account_id = payload.get("account_id")
    if not isinstance(raw_account_id, str) or not raw_account_id.strip():
        raise PluginAccountError(
            f"Cannot store account for '{canonical}' without a verified account_id.",
            code="invalid_account",
        )
    payload["account_id"] = raw_account_id.strip()
    payload["bundles"] = _coerce_str_list(payload.get("bundles"))
    payload["scopes"] = _coerce_str_list(payload.get("scopes"))
    return payload


def add_plugin_account(
    provider: str,
    credential: Mapping[str, Any],
    *,
    required_bundle: str,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> PluginAccountAddition:
    """Persist only a usable new account. Never repair the selected identity."""
    canonical = normalize_plugin_auth_provider(provider)
    payload = _account_payload(canonical, credential)
    payload["label"] = _default_label_for_account(
        email=str(payload.get("email") or "").strip(),
        account_type=_coerce_account_type(payload.get("account_type")),
        domain=str(payload.get("domain") or "").strip().lower() or None,
    )
    _register_tokens_for_redaction(payload)

    def validate_new() -> None:
        if (
            required_bundle not in payload["bundles"]
            or _account_status_from_data(payload, now_ms=int(time.time() * 1000))[0] != "connected"
        ):
            raise PluginAccountError(
                "The new grant does not have usable minimum mail access.",
                code="insufficient_mail_grant",
            )

    store = _store_for_write(config_root=config_root, auth_store=auth_store)
    row, added = store.add_plugin_oauth_credential(canonical, payload, validate_new=validate_new)
    return PluginAccountAddition(
        summary=summarize_credential_row(row), added=added, disabled=row.disabled_cause is not None
    )


def upsert_plugin_account(
    provider: str,
    credential: Mapping[str, Any],
    *,
    label: str | None = None,
    make_default: bool | None = None,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> PluginAccountSummary:
    """Persist or update a plugin OAuth account inside ``auth.db``.

    Preserves existing ``label`` and ``is_default`` on reauth/scope upgrade of
    the same ``account_id`` unless explicitly overridden. Automatically sets
    ``is_default=True`` on the first connected account for ``provider``.
    """
    canonical = normalize_plugin_auth_provider(provider)
    store = _store_for_write(config_root=config_root, auth_store=auth_store)
    payload = _account_payload(canonical, credential)
    account_id = payload["account_id"]
    existing_rows = [r for r in store.list_credentials(canonical) if r.credential_type == "oauth"]
    existing_same = next(
        (
            r
            for r in existing_rows
            if str((r.data or {}).get("account_id") or r.identity_key or "").strip() == account_id
        ),
        None,
    )

    email = str(payload.get("email") or "").strip()
    account_type = _coerce_account_type(payload.get("account_type"))
    domain_raw = payload.get("domain")
    domain = str(domain_raw).strip().lower() if isinstance(domain_raw, str) and domain_raw else None

    if label is not None:
        cleaned_label = _validate_label(label)
        payload["label"] = cleaned_label or _default_label_for_account(
            email=email, account_type=account_type, domain=domain
        )
    elif existing_same is not None and isinstance(existing_same.data.get("label"), str):
        existing_label = existing_same.data["label"].strip()
        payload["label"] = existing_label or _default_label_for_account(
            email=email, account_type=account_type, domain=domain
        )
    elif isinstance(payload.get("label"), str) and payload["label"].strip():
        payload["label"] = _validate_label(payload["label"])
    else:
        payload["label"] = _default_label_for_account(
            email=email, account_type=account_type, domain=domain
        )

    other_rows = [r for r in existing_rows if existing_same is None or r.id != existing_same.id]
    has_other_default = any(bool((r.data or {}).get("is_default") is True) for r in other_rows)

    if make_default is True:
        target_default = True
    elif make_default is False:
        target_default = not other_rows
    elif existing_same is not None:
        target_default = bool(existing_same.data.get("is_default") is True) or (
            not has_other_default
        )
    else:
        target_default = not other_rows or not has_other_default

    payload["is_default"] = target_default
    _register_tokens_for_redaction(payload)
    stored = store.upsert_credential(canonical, payload)

    if target_default:
        for sibling in other_rows:
            if (sibling.data or {}).get("is_default") is True:

                def _clear_default(data: dict[str, Any]) -> bool:
                    if data.get("is_default") is not True:
                        return False
                    data["is_default"] = False
                    return True

                store.update_credential_payload(sibling.id, _clear_default, moves_write_stamp=False)

    return summarize_credential_row(stored)


def rename_account(
    provider: str,
    account_id: str,
    label: str,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> PluginAccountSummary:
    """Update the display label for a connected plugin account."""
    canonical = normalize_plugin_auth_provider(provider)
    cleaned = _validate_label(label)
    if not cleaned:
        raise PluginAccountError("Account label must be non-empty.", code="invalid_label")

    store = _store_for_write(config_root=config_root, auth_store=auth_store)
    row = get_account_row(canonical, account_id, config_root=config_root, auth_store=store)
    if row is None:
        raise PluginAccountError(
            f"Account {account_id!r} not found for {plugin_id_for_auth_provider(canonical)}.",
            code="not_found",
        )

    def _mutate(data: dict[str, Any]) -> bool:
        data["label"] = cleaned
        return True

    store.update_credential_payload(row.id, _mutate, moves_write_stamp=True)
    refreshed = store.get_credential(row.id)
    assert refreshed is not None
    return summarize_credential_row(refreshed)


def set_default_account(
    provider: str,
    account_id: str,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> PluginAccountSummary:
    """Mark one connected account as the default for ``provider``."""
    canonical = normalize_plugin_auth_provider(provider)
    store = _store_for_write(config_root=config_root, auth_store=auth_store)
    rows = [r for r in store.list_credentials(canonical) if r.credential_type == "oauth"]
    target_row = next(
        (
            r
            for r in rows
            if str((r.data or {}).get("account_id") or r.identity_key or "").strip()
            == account_id.strip()
        ),
        None,
    )
    if target_row is None:
        raise PluginAccountError(
            f"Account {account_id!r} not found for {plugin_id_for_auth_provider(canonical)}.",
            code="not_found",
        )

    def _set_true(data: dict[str, Any]) -> bool:
        if data.get("is_default") is True:
            return False
        data["is_default"] = True
        return True

    def _set_false(data: dict[str, Any]) -> bool:
        if data.get("is_default") is not True:
            return False
        data["is_default"] = False
        return True

    store.update_credential_payload(target_row.id, _set_true, moves_write_stamp=True)
    for other in rows:
        if other.id != target_row.id:
            store.update_credential_payload(other.id, _set_false, moves_write_stamp=False)

    refreshed = store.get_credential(target_row.id)
    assert refreshed is not None
    return summarize_credential_row(refreshed)


def disconnect_account(
    provider: str,
    account_id: str,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> bool:
    """Remove a connected plugin account and promote the next account if it was default."""
    canonical = normalize_plugin_auth_provider(provider)
    store = _store_for_read(config_root=config_root, auth_store=auth_store)
    if store is None:
        return False

    rows = [r for r in store.list_credentials(canonical) if r.credential_type == "oauth"]
    target_row = next(
        (
            r
            for r in rows
            if str((r.data or {}).get("account_id") or r.identity_key or "").strip()
            == account_id.strip()
        ),
        None,
    )
    if target_row is None:
        return False

    was_default = bool((target_row.data or {}).get("is_default") is True)
    store.delete_credential(target_row.id)

    remaining = [r for r in rows if r.id != target_row.id]
    if remaining and (
        was_default or not any(bool((r.data or {}).get("is_default") is True) for r in remaining)
    ):
        next_default = remaining[0]

        def _promote(data: dict[str, Any]) -> bool:
            data["is_default"] = True
            return True

        store.update_credential_payload(next_default.id, _promote, moves_write_stamp=True)

    return True


def _format_candidate_list(accounts: Iterable[PluginAccountSummary]) -> str:
    return ", ".join(acct.display_tag for acct in accounts)


def resolve_account(
    provider: str,
    account: str | None = None,
    *,
    require_explicit_when_multiple: bool = False,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> ResolvedPluginAccount:
    """Resolve an optional ``account`` selector to one connected plugin account.

    Matching precedence when ``account`` is provided:
    1. Exact ``account_id``
    2. Case-insensitive exact ``email``
    3. Case-insensitive exact ``label``
    4. Case-insensitive exact ``domain``
    5. Unambiguous case-insensitive substring match against ``label``, ``email``,
       or ``domain``

    When ``account`` is omitted:
    - 0 accounts -> raises ``PluginAccountError(code="not_connected")``
    - 1 account -> returns it
    - >=2 accounts with ``require_explicit_when_multiple=True`` -> raises
      ``PluginAccountError(code="explicit_account_required")`` listing all
      connected accounts so send/share/delete actions never fire from the wrong
      account.
    - >=2 accounts on read/non-destructive tools -> picks the ``is_default``
      account and populates ``other_accounts`` so tools announce sibling
      accounts in their output header.
    """
    canonical = normalize_plugin_auth_provider(provider)
    plugin_id = plugin_id_for_auth_provider(canonical)
    accounts = list_accounts(canonical, config_root=config_root, auth_store=auth_store)

    if not accounts:
        raise PluginAccountError(
            f"No {plugin_id} accounts are connected. Sign in via /plugins or run "
            f"`lop plugins auth {plugin_id} add`.",
            code="not_connected",
        )

    query = (account or "").strip()
    if not query:
        if len(accounts) == 1:
            chosen = accounts[0]
            return ResolvedPluginAccount(
                summary=chosen,
                credential_id=chosen.credential_id,
                other_accounts=(),
                default_used=False,
            )
        if require_explicit_when_multiple:
            candidates_text = _format_candidate_list(accounts)
            raise PluginAccountError(
                f"Multiple {plugin_id} accounts are connected ({candidates_text}). "
                "Pass the `account` parameter (label, email, or account_id) explicitly for "
                "send, share, delete, or external-invite actions.",
                code="explicit_account_required",
                candidates=tuple(accounts),
            )
        chosen = next((a for a in accounts if a.is_default), accounts[0])
        others = tuple(a for a in accounts if a.account_id != chosen.account_id)
        return ResolvedPluginAccount(
            summary=chosen,
            credential_id=chosen.credential_id,
            other_accounts=others,
            default_used=True,
        )

    folded = query.casefold()

    def _finish(match: PluginAccountSummary) -> ResolvedPluginAccount:
        others = tuple(a for a in accounts if a.account_id != match.account_id)
        return ResolvedPluginAccount(
            summary=match,
            credential_id=match.credential_id,
            other_accounts=others,
            default_used=False,
        )

    def _pick_unique(
        matches: list[PluginAccountSummary],
    ) -> ResolvedPluginAccount | None:
        if len(matches) == 1:
            return _finish(matches[0])
        if len(matches) > 1:
            raise PluginAccountError(
                f"Account selector {query!r} is ambiguous for {plugin_id}; matches: "
                f"{_format_candidate_list(matches)}. Specify an exact email, label, or account_id.",
                code="ambiguous_account",
                candidates=tuple(matches),
            )
        return None

    # 1. Exact account_id
    for acct in accounts:
        if acct.account_id == query:
            return _finish(acct)

    # 2. Case-insensitive exact email
    res = _pick_unique([a for a in accounts if a.email and a.email.casefold() == folded])
    if res is not None:
        return res

    # 3. Case-insensitive exact label
    res = _pick_unique([a for a in accounts if a.label and a.label.casefold() == folded])
    if res is not None:
        return res

    # 4. Case-insensitive exact domain
    res = _pick_unique([a for a in accounts if a.domain and a.domain.casefold() == folded])
    if res is not None:
        return res

    # 5. Unambiguous substring match across label, email, domain
    substring_matches = [
        a
        for a in accounts
        if (a.label and folded in a.label.casefold())
        or (a.email and folded in a.email.casefold())
        or (a.domain and folded in a.domain.casefold())
    ]
    res = _pick_unique(substring_matches)
    if res is not None:
        return res

    raise PluginAccountError(
        f"No connected {plugin_id} account matches {query!r}. Connected accounts: "
        f"{_format_candidate_list(accounts)}.",
        code="not_found",
        candidates=tuple(accounts),
    )


def format_account_header(resolved: ResolvedPluginAccount) -> str:
    """Format the account attribution header prefixed to multi-account tool outputs."""
    if resolved.other_accounts:
        others = ", ".join(acct.display_tag for acct in resolved.other_accounts)
        return f"Account: {resolved.summary.display_tag} (other accounts: {others})"
    return f"Account: {resolved.summary.display_tag}"


def normalize_scope_token(scope: str) -> str:
    """Normalize a Google or Microsoft Graph scope token for comparison."""
    cleaned = scope.strip()
    if cleaned.lower().startswith("https://graph.microsoft.com/"):
        cleaned = cleaned[len("https://graph.microsoft.com/") :]
    return cleaned.lower()


def account_has_any_scope(
    summary: PluginAccountSummary,
    acceptable_scopes: Iterable[str],
) -> bool:
    """True when ``summary.scopes`` satisfies at least one scope in ``acceptable_scopes``."""
    granted = {normalize_scope_token(s) for s in summary.scopes if s}
    if not granted:
        return False
    needed = {normalize_scope_token(s) for s in acceptable_scopes if s}
    return bool(granted & needed)


__all__ = [
    "GOOGLE_WORKSPACE_AUTH_PROVIDER",
    "GOOGLE_WORKSPACE_PLUGIN_ID",
    "MICROSOFT_365_AUTH_PROVIDER",
    "MICROSOFT_365_PLUGIN_ID",
    "MICROSOFT_PERSONAL_TENANT_ID",
    "PluginAccountError",
    "PluginAccountStatus",
    "PluginAccountSummary",
    "PluginAccountType",
    "ResolvedPluginAccount",
    "account_has_any_scope",
    "disconnect_account",
    "format_account_header",
    "get_account",
    "get_account_row",
    "has_connected_account",
    "list_accounts",
    "normalize_plugin_auth_provider",
    "normalize_scope_token",
    "open_plugin_auth_store",
    "plugin_id_for_auth_provider",
    "rename_account",
    "resolve_account",
    "set_default_account",
    "summarize_credential_row",
    "upsert_plugin_account",
]
