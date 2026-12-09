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
    from local_operator.plugins.catalog import (
        get_curated_plugin,
        load_curated_catalog,
        match_server_to_catalog,
        search_curated_catalog,
    )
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
    from local_operator.plugins.store import (
        BuiltinPluginState,
        InstalledBundleState,
        InstalledPlugin,
        McpServerProvenance,
        PluginsState,
        PluginStore,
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
}

__all__ = [
    "BuiltinPluginState",
    "InstalledBundleState",
    "InstalledPlugin",
    "MarketplaceEntry",
    "MarketplaceStore",
    "McpServerProvenance",
    "PluginAuthMode",
    "PluginBuiltinSpec",
    "PluginCategory",
    "PluginConfigField",
    "PluginKind",
    "PluginManifest",
    "PluginMcpSpec",
    "PluginStore",
    "PluginVerification",
    "PluginsState",
    "get_curated_plugin",
    "load_curated_catalog",
    "load_plugin_manifest_from_dir",
    "match_server_to_catalog",
    "parse_plugin_manifest",
    "search_curated_catalog",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name)
    return getattr(module, attr_name)
