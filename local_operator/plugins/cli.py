"""``lop plugins`` — user-facing native plugin account management and deletion CLI.

Stdlib-only at module scope so ``local_operator/cli.py`` pays zero startup cost
on ``lop --version`` and ordinary commands (pinned by ``tests/unit/test_import_graph.py``).
Plugin store, SQLite, and SecretStore helpers are imported lazily when a verb runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_GOOGLE_PERMISSIONS_URL = "https://myaccount.google.com/permissions"
_ALL_PROVIDERS: tuple[str, ...] = ("google-workspace", "microsoft-365")


def add_parser(
    subparsers: Any, parent_parser: Any = None, *, help_locale: str | None = None
) -> None:
    """Register ``lop plugins`` and its verbs (stdlib-only)."""
    _ = help_locale
    parents = [parent_parser] if parent_parser is not None else []
    parser = subparsers.add_parser(
        "plugins",
        help="List or disconnect built-in native plugin accounts (Google Workspace, Microsoft 365)",
        parents=parents,
    )
    actions = parser.add_subparsers(dest="plugins_command")

    accounts_parser = actions.add_parser(
        "accounts",
        help="List connected built-in plugin accounts (token-free)",
        parents=parents,
    )
    accounts_parser.add_argument(
        "provider",
        nargs="?",
        default=None,
        help="Optional provider filter: google-workspace or microsoft-365 (omit for both)",
    )
    accounts_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output machine-readable JSON",
    )

    disconnect_parser = actions.add_parser(
        "disconnect",
        help="Disconnect a built-in plugin account and delete its encrypted local OAuth tokens",
        parents=parents,
    )
    disconnect_parser.add_argument(
        "provider",
        help="Provider to disconnect: google-workspace or microsoft-365",
    )
    disconnect_parser.add_argument(
        "--account",
        default=None,
        help="Account selector (email, label, domain, or account_id) when multiple accounts exist",
    )
    disconnect_parser.add_argument(
        "--all",
        action="store_true",
        dest="disconnect_all",
        help="Disconnect all connected accounts for this provider",
    )
    disconnect_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output machine-readable JSON",
    )


def _summary_to_dict(summary: Any) -> dict[str, Any]:
    return {
        "plugin_id": summary.plugin_id,
        "provider": summary.provider,
        "account_id": summary.account_id,
        "email": summary.email,
        "display_name": summary.display_name,
        "label": summary.label,
        "is_default": summary.is_default,
        "domain": summary.domain,
        "account_type": summary.account_type,
        "status": summary.status,
        "bundles": list(summary.bundles),
    }


def _storage_error_detail(exc: Exception) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def _run_accounts(args: argparse.Namespace, *, config_root: Path | None) -> int:
    import sqlite3

    from local_operator.plugins.accounts import (
        PluginAccountError,
        list_accounts,
        plugin_id_for_auth_provider,
    )
    from local_operator.providers.auth_store import AuthStoreError
    from local_operator.secrets.errors import SecretStoreError

    provider_arg = getattr(args, "provider", None)
    if provider_arg:
        try:
            providers = (plugin_id_for_auth_provider(provider_arg),)
        except PluginAccountError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    else:
        providers = _ALL_PROVIDERS

    all_accounts: list[Any] = []
    try:
        for slug in providers:
            all_accounts.extend(list_accounts(slug, config_root=config_root))
    except (AuthStoreError, SecretStoreError, sqlite3.Error) as exc:
        print(
            f"Error: could not read local plugin account storage ({_storage_error_detail(exc)}).",
            file=sys.stderr,
        )
        return 1

    if getattr(args, "as_json", False):
        print(json.dumps([_summary_to_dict(a) for a in all_accounts], indent=2))
        return 0

    if not all_accounts:
        scope_label = providers[0] if len(providers) == 1 else "built-in plugin"
        print(f"No connected {scope_label} accounts found.")
        return 0

    for acct in all_accounts:
        default_mark = " (default)" if acct.is_default else ""
        bundles_str = ", ".join(acct.bundles) if acct.bundles else "none"
        label_part = f" [{acct.label}]" if acct.label else ""
        identity = acct.email or acct.account_id
        print(
            f"{acct.plugin_id}: {identity}{label_part}{default_mark} "
            f"— status={acct.status} · bundles={bundles_str}"
        )
    return 0


def _run_disconnect(args: argparse.Namespace, *, config_root: Path | None) -> int:
    import sqlite3

    from local_operator.plugins.accounts import (
        GOOGLE_WORKSPACE_PLUGIN_ID,
        PluginAccountError,
        disconnect_account,
        list_accounts,
        normalize_plugin_auth_provider,
        plugin_id_for_auth_provider,
        resolve_account,
    )
    from local_operator.providers.auth_store import AuthStoreError
    from local_operator.secrets.errors import SecretStoreError

    provider_arg = getattr(args, "provider", "")
    raw_selector = getattr(args, "account", None)
    disconnect_all = bool(getattr(args, "disconnect_all", False))
    as_json = bool(getattr(args, "as_json", False))

    try:
        canonical = normalize_plugin_auth_provider(provider_arg)
        plugin_slug = plugin_id_for_auth_provider(canonical)
    except PluginAccountError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if raw_selector is not None and not str(raw_selector).strip():
        print("Error: --account must be a non-empty account selector.", file=sys.stderr)
        return 2
    selector = str(raw_selector).strip() if raw_selector is not None else None

    if selector is not None and disconnect_all:
        print("Error: pass either --account or --all, not both.", file=sys.stderr)
        return 2

    try:
        accounts = list_accounts(canonical, config_root=config_root)
    except (AuthStoreError, SecretStoreError, sqlite3.Error) as exc:
        print(
            f"Error: could not read local plugin account storage ({_storage_error_detail(exc)}).",
            file=sys.stderr,
        )
        return 1

    if not accounts:
        if selector is not None:
            print(
                f"Error: no connected {plugin_slug} accounts match {selector!r}.",
                file=sys.stderr,
            )
            return 1
        if as_json:
            print(
                json.dumps(
                    {
                        "plugin_id": plugin_slug,
                        "disconnected": [],
                        "revoke_url": (
                            _GOOGLE_PERMISSIONS_URL
                            if plugin_slug == GOOGLE_WORKSPACE_PLUGIN_ID
                            else None
                        ),
                    },
                    indent=2,
                )
            )
        else:
            print(f"No connected {plugin_slug} accounts found.")
        return 0

    targets: list[Any]
    if disconnect_all:
        targets = list(accounts)
    elif selector is not None:
        try:
            resolved = resolve_account(
                canonical,
                selector,
                require_explicit_when_multiple=True,
                config_root=config_root,
            )
        except PluginAccountError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        except (AuthStoreError, SecretStoreError, sqlite3.Error) as exc:
            print(
                "Error: could not read local plugin account storage "
                f"({_storage_error_detail(exc)}).",
                file=sys.stderr,
            )
            return 1
        targets = [resolved.summary]
    elif len(accounts) == 1:
        targets = [accounts[0]]
    else:
        candidates = ", ".join(acct.display_tag for acct in accounts)
        print(
            f"Error: multiple {plugin_slug} accounts are connected ({candidates}). "
            "Pass --account <email|label|account_id> to disconnect one, or --all for all.",
            file=sys.stderr,
        )
        return 2

    removed: list[Any] = []
    try:
        for target in targets:
            if disconnect_account(canonical, target.account_id, config_root=config_root):
                removed.append(target)
    except (AuthStoreError, SecretStoreError, sqlite3.Error) as exc:
        print(
            f"Error: could not update local plugin account storage ({_storage_error_detail(exc)}).",
            file=sys.stderr,
        )
        return 1

    revoke_url = _GOOGLE_PERMISSIONS_URL if plugin_slug == GOOGLE_WORKSPACE_PLUGIN_ID else None
    if as_json:
        print(
            json.dumps(
                {
                    "plugin_id": plugin_slug,
                    "disconnected": [_summary_to_dict(a) for a in removed],
                    "revoke_url": revoke_url,
                },
                indent=2,
            )
        )
        return 0

    for acct in removed:
        print(
            f"Disconnected {plugin_slug} account {acct.display_tag} and deleted its encrypted "
            "local OAuth tokens."
        )
    if revoke_url is not None and removed:
        print(
            "To also revoke Google's server-side grant, remove Local Operator / Radient Cloud at: "
            f"{revoke_url}"
        )
    return 0


def main(args: argparse.Namespace, *, config_root: Path | None = None) -> int:
    """Dispatch ``lop plugins`` subcommands."""
    command = getattr(args, "plugins_command", None)
    if command == "accounts":
        return _run_accounts(args, config_root=config_root)
    if command == "disconnect":
        return _run_disconnect(args, config_root=config_root)
    print(
        "Usage: lop plugins {accounts|disconnect} ... (run `lop plugins --help` for details)",
        file=sys.stderr,
    )
    return 2


__all__ = ["add_parser", "main"]
