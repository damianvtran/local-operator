"""Unified plugins and connectors layer for Local Operator.

Strictly lazy-loaded: importing ``local_operator.plugins`` pulls no heavy
runtime modules and reads no catalog or disk state until a submodule or symbol
is explicitly requested. This keeps ``local_operator.cli``,
``local_operator.session_factory``, and ``local_operator.model.configure`` free
of startup overhead (pinned by ``tests/unit/test_import_graph.py``).
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from local_operator.plugins.accounts import (
        GOOGLE_WORKSPACE_AUTH_PROVIDER,
        MICROSOFT_365_AUTH_PROVIDER,
        PluginAccountError,
        PluginAccountSummary,
        ResolvedPluginAccount,
        disconnect_account,
        get_account,
        list_accounts,
        rename_account,
        resolve_account,
        set_default_account,
    )
    from local_operator.plugins.builtins import (
        create_builtin_virtual_server,
        resolve_builtin_virtual_servers,
    )
    from local_operator.plugins.catalog import (
        get_curated_plugin,
        load_curated_catalog,
        match_server_to_catalog,
        search_curated_catalog,
    )
    from local_operator.plugins.google_workspace import GoogleWorkspaceVirtualServer
    from local_operator.plugins.manifest import (
        PluginAuthMode,
        PluginBuiltinSpec,
        PluginCategory,
        PluginConfigField,
        PluginKind,
        PluginManifest,
        PluginMcpSpec,
        PluginVerification,
        load_plugin_manifest_from_dir,
        parse_plugin_manifest,
    )
    from local_operator.plugins.marketplaces import MarketplaceEntry, MarketplaceStore
    from local_operator.plugins.microsoft_365 import Microsoft365VirtualServer
    from local_operator.plugins.migration import (
        SUPPORTED_HARNESSES,
        HarnessScanSummary,
        MigrationApplyResult,
        MigrationCandidate,
        MigrationOAuthItem,
        MigrationScanResult,
        MigrationSecretHint,
        apply_harness_migration,
        scan_harness_integrations,
    )
    from local_operator.plugins.oauth import (
        connect_plugin_account,
        get_valid_access_token,
        refresh_plugin_oauth_credential,
    )
    from local_operator.plugins.store import (
        BuiltinPluginState,
        InstalledBundleState,
        InstalledPlugin,
        McpServerProvenance,
        PluginsState,
        PluginStore,
    )
    from local_operator.plugins.ui_schema import (
        MAX_PLUGIN_UI_BYTES,
        McpAppDescriptor,
        PluginUiAttribution,
        PluginUiBudgetError,
        PluginUiViewSpec,
        ResolvedPluginUi,
        UiExpressionError,
        evaluate_ui_view,
        match_ui_view,
        render_plugin_ui_markdown,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # manifest
    "PluginAuthMode": ("local_operator.plugins.manifest", "PluginAuthMode"),
    "PluginBuiltinSpec": ("local_operator.plugins.manifest", "PluginBuiltinSpec"),
    "PluginCategory": ("local_operator.plugins.manifest", "PluginCategory"),
    "PluginConfigField": ("local_operator.plugins.manifest", "PluginConfigField"),
    "PluginKind": ("local_operator.plugins.manifest", "PluginKind"),
    "PluginManifest": ("local_operator.plugins.manifest", "PluginManifest"),
    "PluginMcpSpec": ("local_operator.plugins.manifest", "PluginMcpSpec"),
    "PluginVerification": ("local_operator.plugins.manifest", "PluginVerification"),
    "load_plugin_manifest_from_dir": (
        "local_operator.plugins.manifest",
        "load_plugin_manifest_from_dir",
    ),
    "parse_plugin_manifest": ("local_operator.plugins.manifest", "parse_plugin_manifest"),
    # catalog
    "get_curated_plugin": ("local_operator.plugins.catalog", "get_curated_plugin"),
    "load_curated_catalog": ("local_operator.plugins.catalog", "load_curated_catalog"),
    "match_server_to_catalog": ("local_operator.plugins.catalog", "match_server_to_catalog"),
    "search_curated_catalog": ("local_operator.plugins.catalog", "search_curated_catalog"),
    # store
    "BuiltinPluginState": ("local_operator.plugins.store", "BuiltinPluginState"),
    "InstalledBundleState": ("local_operator.plugins.store", "InstalledBundleState"),
    "InstalledPlugin": ("local_operator.plugins.store", "InstalledPlugin"),
    "McpServerProvenance": ("local_operator.plugins.store", "McpServerProvenance"),
    "PluginStore": ("local_operator.plugins.store", "PluginStore"),
    "PluginsState": ("local_operator.plugins.store", "PluginsState"),
    # marketplaces
    "MarketplaceEntry": ("local_operator.plugins.marketplaces", "MarketplaceEntry"),
    "MarketplaceStore": ("local_operator.plugins.marketplaces", "MarketplaceStore"),
    # accounts & oauth
    "GOOGLE_WORKSPACE_AUTH_PROVIDER": (
        "local_operator.plugins.accounts",
        "GOOGLE_WORKSPACE_AUTH_PROVIDER",
    ),
    "MICROSOFT_365_AUTH_PROVIDER": (
        "local_operator.plugins.accounts",
        "MICROSOFT_365_AUTH_PROVIDER",
    ),
    "PluginAccountError": ("local_operator.plugins.accounts", "PluginAccountError"),
    "PluginAccountSummary": ("local_operator.plugins.accounts", "PluginAccountSummary"),
    "ResolvedPluginAccount": ("local_operator.plugins.accounts", "ResolvedPluginAccount"),
    "disconnect_account": ("local_operator.plugins.accounts", "disconnect_account"),
    "get_account": ("local_operator.plugins.accounts", "get_account"),
    "list_accounts": ("local_operator.plugins.accounts", "list_accounts"),
    "rename_account": ("local_operator.plugins.accounts", "rename_account"),
    "resolve_account": ("local_operator.plugins.accounts", "resolve_account"),
    "set_default_account": ("local_operator.plugins.accounts", "set_default_account"),
    "connect_plugin_account": ("local_operator.plugins.oauth", "connect_plugin_account"),
    "get_valid_access_token": ("local_operator.plugins.oauth", "get_valid_access_token"),
    "refresh_plugin_oauth_credential": (
        "local_operator.plugins.oauth",
        "refresh_plugin_oauth_credential",
    ),
    # built-in native plugins
    "GoogleWorkspaceVirtualServer": (
        "local_operator.plugins.google_workspace",
        "GoogleWorkspaceVirtualServer",
    ),
    "Microsoft365VirtualServer": (
        "local_operator.plugins.microsoft_365",
        "Microsoft365VirtualServer",
    ),
    "create_builtin_virtual_server": (
        "local_operator.plugins.builtins",
        "create_builtin_virtual_server",
    ),
    "resolve_builtin_virtual_servers": (
        "local_operator.plugins.builtins",
        "resolve_builtin_virtual_servers",
    ),
    # migration
    "HarnessScanSummary": ("local_operator.plugins.migration", "HarnessScanSummary"),
    "MigrationApplyResult": ("local_operator.plugins.migration", "MigrationApplyResult"),
    "MigrationCandidate": ("local_operator.plugins.migration", "MigrationCandidate"),
    "MigrationOAuthItem": ("local_operator.plugins.migration", "MigrationOAuthItem"),
    "MigrationScanResult": ("local_operator.plugins.migration", "MigrationScanResult"),
    "MigrationSecretHint": ("local_operator.plugins.migration", "MigrationSecretHint"),
    "SUPPORTED_HARNESSES": ("local_operator.plugins.migration", "SUPPORTED_HARNESSES"),
    "apply_harness_migration": ("local_operator.plugins.migration", "apply_harness_migration"),
    "scan_harness_integrations": ("local_operator.plugins.migration", "scan_harness_integrations"),
    # ui_schema
    "MAX_PLUGIN_UI_BYTES": ("local_operator.plugins.ui_schema", "MAX_PLUGIN_UI_BYTES"),
    "McpAppDescriptor": ("local_operator.plugins.ui_schema", "McpAppDescriptor"),
    "PluginUiAttribution": ("local_operator.plugins.ui_schema", "PluginUiAttribution"),
    "PluginUiBudgetError": ("local_operator.plugins.ui_schema", "PluginUiBudgetError"),
    "PluginUiViewSpec": ("local_operator.plugins.ui_schema", "PluginUiViewSpec"),
    "ResolvedPluginUi": ("local_operator.plugins.ui_schema", "ResolvedPluginUi"),
    "UiExpressionError": ("local_operator.plugins.ui_schema", "UiExpressionError"),
    "evaluate_ui_view": ("local_operator.plugins.ui_schema", "evaluate_ui_view"),
    "match_ui_view": ("local_operator.plugins.ui_schema", "match_ui_view"),
    "render_plugin_ui_markdown": ("local_operator.plugins.ui_schema", "render_plugin_ui_markdown"),
}

__all__ = [
    "BuiltinPluginState",
    "GOOGLE_WORKSPACE_AUTH_PROVIDER",
    "GoogleWorkspaceVirtualServer",
    "HarnessScanSummary",
    "InstalledBundleState",
    "InstalledPlugin",
    "MAX_PLUGIN_UI_BYTES",
    "MICROSOFT_365_AUTH_PROVIDER",
    "MarketplaceEntry",
    "MarketplaceStore",
    "McpAppDescriptor",
    "McpServerProvenance",
    "Microsoft365VirtualServer",
    "MigrationApplyResult",
    "MigrationCandidate",
    "MigrationOAuthItem",
    "MigrationScanResult",
    "MigrationSecretHint",
    "PluginAccountError",
    "PluginAccountSummary",
    "PluginAuthMode",
    "PluginBuiltinSpec",
    "PluginCategory",
    "PluginConfigField",
    "PluginKind",
    "PluginManifest",
    "PluginMcpSpec",
    "PluginStore",
    "PluginUiAttribution",
    "PluginUiBudgetError",
    "PluginUiViewSpec",
    "PluginVerification",
    "PluginsState",
    "ResolvedPluginAccount",
    "ResolvedPluginUi",
    "SUPPORTED_HARNESSES",
    "UiExpressionError",
    "apply_harness_migration",
    "connect_plugin_account",
    "create_builtin_virtual_server",
    "disconnect_account",
    "evaluate_ui_view",
    "get_account",
    "get_curated_plugin",
    "get_valid_access_token",
    "list_accounts",
    "load_curated_catalog",
    "load_plugin_manifest_from_dir",
    "match_server_to_catalog",
    "match_ui_view",
    "parse_plugin_manifest",
    "refresh_plugin_oauth_credential",
    "rename_account",
    "render_plugin_ui_markdown",
    "resolve_account",
    "resolve_builtin_virtual_servers",
    "scan_harness_integrations",
    "search_curated_catalog",
    "set_default_account",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name)
    return getattr(module, attr_name)
