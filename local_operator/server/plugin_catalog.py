"""Release-owned desktop shelf; never install manifests supplied by the caller."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from local_operator.atomic_files import is_link
from local_operator.mcp.config import load_all_mcp_configs, mcp_config_write_transaction
from local_operator.mcp.desktop import MCPRefusal
from local_operator.plugins.catalog import get_curated_plugin
from local_operator.plugins.manifest import PluginManifest, PluginMcpSpec
from local_operator.plugins.store import PluginsState, PluginStore, PluginStoreError

logger = logging.getLogger(__name__)

PluginSetupAction = Literal["native_google", "native_microsoft", "oauth", "token", "provider_setup"]

# Order is part of the shelf. Being official, featured, or present in an external
# marketplace is not permission to install through this small surface.
_SETUP: dict[str, PluginSetupAction] = {
    "google-workspace": "native_google",
    "microsoft-365": "native_microsoft",
    "slack": "provider_setup",
    "linear": "oauth",
    "github": "token",
    "gitlab": "oauth",
    "posthog": "oauth",
    "hubspot": "provider_setup",
    "minerva": "oauth",
    "pergamon": "oauth",
    "notion": "oauth",
    "atlassian": "oauth",
    "sentry": "oauth",
    "stripe": "oauth",
    # These providers require a project/scope choice, an approved OAuth client,
    # or their own authentication setup. Do not install their generic manifests.
    "supabase": "provider_setup",
    "vercel": "provider_setup",
    "figma": "provider_setup",
    "google-developer-knowledge": "provider_setup",
    "cloudflare": "oauth",
    "datadog": "oauth",
    "asana": "provider_setup",
    "canva": "oauth",
    "dropbox": "oauth",
    "box": "provider_setup",
    "intercom": "oauth",
    "zapier": "oauth",
    "salesforce": "provider_setup",
    "zoom": "provider_setup",
    "airtable": "oauth",
    "monday": "oauth",
    "clickup": "oauth",
    "trello": "oauth",
    "granola": "oauth",
    "fireflies": "oauth",
    "miro": "oauth",
    "docusign": "provider_setup",
    "paypal": "oauth",
    "square": "oauth",
    "shopify": "provider_setup",
    "plaid": "provider_setup",
    "webflow": "oauth",
    "netlify": "oauth",
    "wix": "oauth",
    "grafana-cloud": "oauth",
    "pagerduty": "provider_setup",
    "snowflake": "provider_setup",
    "databricks": "provider_setup",
    "amplitude": "oauth",
}


class DesktopPlugin(BaseModel):
    id: str
    name: str
    kind: Literal["builtin", "mcp"]
    description: str
    category: str | None = None
    installed: bool
    enabled: bool
    server_name: str | None
    setup_action: PluginSetupAction
    docs_url: str | None


class DesktopPlugins(BaseModel):
    items: list[DesktopPlugin]


def _select_template_urls(spec: PluginMcpSpec) -> tuple[str, frozenset[str]] | None:
    """Resolve a single ``select`` ``url_template`` field into ``(default_url, allowed_urls)``.

    Used for regional connectors such as Datadog whose curated manifest ships a
    select-backed URL template (e.g. ``https://${DATADOG_MCP_HOST}/v1/mcp``):
    desktop installs write the default regional URL, while installed-state
    matching still recognizes any official regional option edited into
    ``mcp.json`` and refuses arbitrary third-party hosts.
    """
    if not spec.url or "${" not in spec.url or len(spec.config_fields) != 1:
        return None
    field = spec.config_fields[0]
    if (
        field.kind != "select"
        or field.target != "url_template"
        or not field.default
        or field.default not in field.options
    ):
        return None
    token = f"${{{field.key}}}"
    if token not in spec.url:
        return None
    default_url = spec.url.replace(token, field.default)
    allowed = frozenset(spec.url.replace(token, option) for option in field.options)
    if any("${" in candidate for candidate in allowed):
        return None
    return default_url, allowed


def _spec(plugin_id: str) -> PluginManifest:
    manifest = get_curated_plugin(plugin_id)
    if manifest is None:
        raise RuntimeError(f"Missing packaged desktop plugin {plugin_id}")
    if plugin_id == "github":
        # Keep legacy imports as-is. Generic desktop clients have no registered
        # GitHub OAuth app; the Integrations key write fills this reference.
        return manifest.model_copy(
            update={
                "auth_mode": "api_key",
                "mcp": PluginMcpSpec(
                    server_name="github",
                    url="https://api.githubcopilot.com/mcp/",
                    headers={"Authorization": "Bearer ${GITHUB_MCP_TOKEN}"},
                ),
            }
        )
    if plugin_id == "paypal":
        # Keep catalog_data.json's legacy SSE spec untouched for existing CLI/store
        # callers; the desktop shelf installs PayPal's Streamable HTTP OAuth endpoint.
        return manifest.model_copy(
            update={
                "mcp": PluginMcpSpec(
                    server_name="paypal",
                    transport="http",
                    url="https://mcp.paypal.com/mcp",
                    oauth=True,
                ),
            }
        )
    if manifest.mcp is not None and (resolved := _select_template_urls(manifest.mcp)) is not None:
        default_url, _ = resolved
        return manifest.model_copy(
            update={
                "mcp": manifest.mcp.model_copy(update={"url": default_url, "config_fields": []}),
            }
        )
    return manifest


def _allowed_urls(plugin_id: str, spec: PluginMcpSpec) -> frozenset[str]:
    # Prefer official regional variants from the packaged curated manifest when
    # the desktop shelf resolved a select-backed URL template (e.g. Datadog).
    curated = get_curated_plugin(plugin_id)
    if curated is not None and curated.mcp is not None:
        resolved = _select_template_urls(curated.mcp)
        if resolved is not None and spec.url in resolved[1]:
            return resolved[1]
    return frozenset({spec.url}) if spec.url is not None else frozenset()


def _matches(raw: Any, spec: PluginMcpSpec, *, allowed_urls: frozenset[str] | None = None) -> bool:
    # Match the endpoint and auth identity, not mutable enablement/tool filters.
    # A name, or even a name and URL, is insufficient evidence of ownership.
    urls = (
        allowed_urls
        if allowed_urls is not None
        else (frozenset({spec.url}) if spec.url is not None else frozenset())
    )
    return (
        isinstance(raw, dict)
        and raw.get("type") == spec.transport
        and isinstance(url := raw.get("url"), str)
        and url in urls
        and raw.get("headers", {}) == spec.headers
        and raw.get("auth") == {"type": "oauth" if spec.oauth else "apikey"}
        and raw.get("oauth") is None
    )


class _Shelf:
    def __init__(self, store: PluginStore, state: PluginsState, cwd: str) -> None:
        self.state = state
        self.global_path = store.config_root / "mcp.json"
        project = Path(cwd).expanduser()
        self.project_sources = {
            str(project / ".local-operator" / "mcp.json"),
            str(project / ".mcp.json"),
        }
        self.declarations: dict[str, dict[str, Any]] = {}
        _, self.sources = load_all_mcp_configs(
            cwd, config_root=store.config_root, declarations=self.declarations
        )

    def has_provenance(self, plugin_id: str, server_name: str) -> bool:
        row = self.state.mcp_provenance.get(server_name)
        return (
            row is not None
            and row.plugin_id == plugin_id
            and row.marketplace_id == "local-operator-curated"
            and row.scope == "global"
        )

    def _is_global_source(self, source: str | None) -> bool:
        if source == str(self.global_path):
            return True
        if source is None or source not in self.project_sources:
            return False
        # Compare only known workspace paths to the exact profile file. A
        # project alias is not a shadow, but a foreign config with the same
        # bytes, or a symlink to one, never gains profile ownership.
        try:
            return Path(source).resolve() == self.global_path.parent.resolve() / "mcp.json"
        except (OSError, RuntimeError):
            return False

    def has_shadow(self, name: str) -> bool:
        source = self.sources.get(name)
        if source is not None and not self._is_global_source(source):
            return True
        # Disabled and malformed project rows reserve the same name as active
        # ones even when the merged catalog has no effective source for them.
        return any(
            not self._is_global_source(path)
            for path in self.project_sources.intersection(self.declarations.get(name, {}))
        )

    def installed(self, plugin_id: str, spec: PluginMcpSpec) -> bool:
        raw = self.declarations.get(spec.server_name, {}).get(str(self.global_path))
        return self.has_provenance(plugin_id, spec.server_name) and _matches(
            raw, spec, allowed_urls=_allowed_urls(plugin_id, spec)
        )

    def document(self) -> DesktopPlugins:
        items = []
        for plugin_id, action in _SETUP.items():
            manifest = _spec(plugin_id)
            installed = enabled = False
            name = None
            if action in ("native_google", "native_microsoft"):
                state = self.state.builtins.get(plugin_id)
                installed = state is not None
                enabled = state is not None and state.enabled
            elif action in ("oauth", "token") and (spec := manifest.mcp) is not None:
                installed = self.installed(plugin_id, spec)
                enabled = installed and self._is_global_source(self.sources.get(spec.server_name))
                # An Integrations action must never target another workspace's
                # same-named server, even if OUR definition is installed globally.
                name = spec.server_name if enabled else None
            # Provider-setup entries are docs only. Legacy configs remain managed
            # directly in Integrations; no generic Connect action fits them.
            items.append(
                DesktopPlugin(
                    id=plugin_id,
                    name=manifest.name,
                    kind="builtin" if manifest.kind == "builtin" else "mcp",
                    description=manifest.description,
                    category=manifest.category,
                    installed=installed,
                    enabled=enabled,
                    server_name=name,
                    setup_action=action,
                    docs_url=manifest.docs_url,
                )
            )
        return DesktopPlugins(items=items)


def desktop_plugins(cwd: str, config_root: Path) -> DesktopPlugins:
    store = PluginStore(config_root)
    return _Shelf(store, store.load_state(), cwd).document()


def install_desktop_plugin(plugin_id: str, cwd: str, config_root: Path) -> DesktopPlugins:
    action = _SETUP.get(plugin_id)
    if action not in ("oauth", "token"):
        raise MCPRefusal("operation_unavailable")
    manifest = _spec(plugin_id)
    spec = manifest.mcp
    if spec is None:
        raise MCPRefusal("invalid_config")
    store = PluginStore(config_root)
    name = spec.server_name
    with mcp_config_write_transaction(store.config_root):
        # The discovery read is deliberately tolerant. A mutation must not
        # treat a damaged or linked state file as permission to replace it.
        if is_link(store.state_path) or (store.config_root / "mcp.json").is_symlink():
            raise MCPRefusal("write_failed")
        try:
            state = PluginsState.model_validate_json(store.state_path.read_bytes())
        except FileNotFoundError:
            state = PluginsState()
        except (OSError, ValueError):
            raise MCPRefusal("write_failed") from None
        shelf = _Shelf(store, state, cwd)
        if shelf.installed(plugin_id, spec):
            if shelf.has_shadow(name):
                raise MCPRefusal("exists")
            return shelf.document()
        if (
            name in shelf.sources
            or name in shelf.declarations
            or (name in state.mcp_provenance and not shelf.has_provenance(plugin_id, name))
        ):
            raise MCPRefusal("exists")
        # A global write must not displace a server in the default workspace
        # either. Other workspaces retain precedence over the global definition.
        if Path(cwd).resolve() != Path.home().resolve():
            home = _Shelf(store, state, str(Path.home()))
            if name in home.sources or name in home.declarations:
                raise MCPRefusal("exists")
        try:
            store.install_catalog_plugin(
                plugin_id,
                manifest=manifest,
                cwd=cwd,
                auth_type="apikey" if action == "token" else None,
            )
        except PluginStoreError as error:
            if error.code == "already_installed":
                raise MCPRefusal("exists") from None
            if error.code == "rollback_failed":
                # The wire error must not expose paths or config values. The
                # daemon log distinguishes failed compensation from a refusal.
                logger.error("%s", error)
            raise MCPRefusal("write_failed") from None
        return desktop_plugins(cwd, config_root)


def desktop_plugin_exists(plugin_id: str) -> bool:
    return plugin_id in _SETUP
