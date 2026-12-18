"""Lazy built-in native ``VirtualMcpServer`` registration and resolution.

Called strictly on-demand from :func:`local_operator.mcp.virtual.resolve_virtual_servers`
so importing ``cli``, ``session_factory``, or ``mcp`` never pulls
``local_operator.plugins.*`` onto the startup import graph.

Mounting rule for each first-party built-in plugin (``google-workspace``,
``microsoft-365``):
- Explicitly disabled in ``plugins.json`` (``enabled: false``) -> never mounted.
- Explicitly enabled in ``plugins.json`` (``enabled: true``) -> mounted
  (``status()`` is ``"connected"`` when at least one connected account exists,
  otherwise ``"auth-required"``).
- Not mentioned in ``plugins.json`` -> mounted automatically when at least one
  connected account exists in ``auth.db``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_operator.mcp.virtual import VirtualMcpServer
from local_operator.paths import config_dir
from local_operator.providers.auth_store import AuthStore

if TYPE_CHECKING:
    from local_operator.plugins.store import PluginStore

BUILTIN_PLUGIN_IDS: tuple[str, ...] = ("google-workspace", "microsoft-365")

_BUILTIN_AUTH_PROVIDERS: dict[str, str] = {
    "google-workspace": "plugin:google-workspace",
    "microsoft-365": "plugin:microsoft-365",
}


def _read_builtin_enable_flags(plugins_json: Path) -> dict[str, bool]:
    """Read ``builtins.<id>.enabled`` without importing Pydantic/catalog modules."""
    if not plugins_json.is_file():
        return {}
    try:
        raw = json.loads(plugins_json.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    builtins_obj = raw.get("builtins")
    if not isinstance(builtins_obj, dict):
        return {}
    flags: dict[str, bool] = {}
    for pid, entry in builtins_obj.items():
        if (
            isinstance(pid, str)
            and isinstance(entry, dict)
            and isinstance(entry.get("enabled"), bool)
        ):
            flags[pid.strip().lower()] = entry["enabled"]
    return flags


def create_builtin_virtual_server(
    plugin_id: str,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> VirtualMcpServer:
    """Instantiate a first-party built-in ``VirtualMcpServer`` by plugin ID."""
    key = plugin_id.strip().lower()
    if key == "google-workspace":
        from local_operator.plugins.google_workspace import GoogleWorkspaceVirtualServer

        return GoogleWorkspaceVirtualServer(config_root=config_root, auth_store=auth_store)
    if key == "microsoft-365":
        from local_operator.plugins.microsoft_365 import Microsoft365VirtualServer

        return Microsoft365VirtualServer(config_root=config_root, auth_store=auth_store)
    raise ValueError(f"Unknown built-in plugin virtual server {plugin_id!r}")


def builtin_virtual_server_store(server: VirtualMcpServer) -> PluginStore | None:
    """Use the real native server's own profile, never policy by name alone."""
    if server.name == "google-workspace":
        from local_operator.plugins.google_workspace import GoogleWorkspaceVirtualServer

        if not isinstance(server, GoogleWorkspaceVirtualServer):
            return None
    elif server.name == "microsoft-365":
        from local_operator.plugins.microsoft_365 import Microsoft365VirtualServer

        if not isinstance(server, Microsoft365VirtualServer):
            return None
    else:
        return None
    from local_operator.plugins.store import PluginStore

    return PluginStore(server.config_root)


def resolve_builtin_virtual_servers(
    cwd: Path,
    boundary: Path | None = None,
    *,
    config_root: Path | None = None,
    auth_store: AuthStore | None = None,
) -> list[VirtualMcpServer]:
    """Return active built-in ``VirtualMcpServer`` instances for the current config root.

    Fast-paths cleanly when neither ``plugins.json`` nor ``auth.db`` exists so
    unconfigured sessions pay zero SQLite or plugin module import overhead.
    """
    _ = cwd, boundary
    root = (config_root if config_root is not None else config_dir()).expanduser()
    plugins_json = root / "plugins.json"
    auth_db = root / "auth.db"

    has_plugins_file = plugins_json.is_file()
    has_auth_db = auth_store is not None or auth_db.is_file()
    if not has_plugins_file and not has_auth_db:
        return []

    flags = _read_builtin_enable_flags(plugins_json) if has_plugins_file else {}
    servers: list[VirtualMcpServer] = []

    list_accounts_fn: Any = None
    for plugin_id in BUILTIN_PLUGIN_IDS:
        explicit_flag = flags.get(plugin_id)
        if explicit_flag is False:
            continue
        should_mount = explicit_flag is True
        if not should_mount and has_auth_db:
            if list_accounts_fn is None:
                from local_operator.plugins.accounts import list_accounts

                list_accounts_fn = list_accounts
            # Mount whenever ANY stored account exists (including needs_reauth
            # or expired) so the server stays visible as "auth-required" rather
            # than silently vanishing when a grant expires.
            should_mount = bool(
                list_accounts_fn(
                    _BUILTIN_AUTH_PROVIDERS[plugin_id],
                    config_root=root,
                    auth_store=auth_store,
                )
            )
        if should_mount:
            servers.append(
                create_builtin_virtual_server(
                    plugin_id,
                    config_root=root,
                    auth_store=auth_store,
                )
            )

    return servers


__all__ = [
    "BUILTIN_PLUGIN_IDS",
    "create_builtin_virtual_server",
    "resolve_builtin_virtual_servers",
]
