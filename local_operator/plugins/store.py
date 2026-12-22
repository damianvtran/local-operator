"""Plugin state persistence, local bundle discovery, and single-source MCP installs.

Storage layout:
- ``~/.local-operator/plugins.json`` (mode ``0600``, written atomically via
  :func:`~local_operator.atomic_files.atomic_write_text`) tracks ONLY:
  1. Built-in plugin state and safety/OAuth settings (``builtins``).
  2. Catalog/marketplace provenance for MCP servers written to ``mcp.json``
     (``mcp_provenance``: ``server_name -> plugin_id, marketplace_id``).
  3. Installed local/Git bundle state and enablement (``bundles``).
- MCP servers themselves ALWAYS live in ``~/.local-operator/mcp.json`` (or
  project ``<cwd>/.local-operator/mcp.json``) via
  :func:`~local_operator.mcp.config.add_server` — never in a parallel MCP file.
- Local and project plugin folders are discovered from
  ``<cwd>/.local-operator/plugins/<id>/`` and
  ``~/.local-operator/plugins/<id>/`` with symlink-safe containment inside each
  root and optional world-boundary clipping.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from local_operator.atomic_files import atomic_write_text, is_link
from local_operator.config_writer import config_write_lock
from local_operator.mcp.config import (
    MCPConfigWriteError,
    MCPServerConfig,
    _coerce_server_config,
    add_server,
    load_all_mcp_configs,
    mcp_scope_savepoint,
    remove_server,
    set_server_enabled,
)
from local_operator.paths import config_dir
from local_operator.plugins.catalog import get_curated_plugin
from local_operator.plugins.manifest import (
    _SAFE_MCP_NAME_RE,
    PluginKind,
    PluginManifest,
    PluginManifestError,
    load_plugin_manifest_from_dir,
)

logger = logging.getLogger(__name__)

_SECRET_REF_RE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]{0,127}\}$")
_TEMPLATE_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SAFE_KEY_CHARS_RE = re.compile(r"[^A-Za-z0-9_]+")
_UNSET = object()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PluginStoreError(ValueError):
    """Raised when a plugin install, uninstall, or settings mutation is refused."""

    def __init__(self, message: str, code: str = "plugin_error") -> None:
        super().__init__(message)
        self.code = code


class BuiltinPluginState(BaseModel):
    """Persisted state and safety settings for a first-party built-in plugin."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    enabled: bool = False
    # Even an explicit repeat disable must take precedence over a pending OAuth
    # activation that saw the same disabled value at its start.
    enablement_revision: str | None = None
    confirm_before_send: bool = False
    allow_unattended_send: bool = True
    oauth_client_override: dict[str, Any] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class McpServerProvenance(BaseModel):
    """Provenance linking an ``mcp.json`` server back to its catalog/marketplace plugin."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    plugin_id: str
    marketplace_id: str = "local-operator-curated"
    scope: Literal["global", "project"] = "global"
    installed_at: str = Field(default_factory=_utc_now_iso)
    # Non-secret config values or ``${SECRET_VAR}`` references only — never raw secrets.
    config_values: dict[str, str] = Field(default_factory=dict)


class InstalledBundleState(BaseModel):
    """Persisted enablement and provenance for a local or Git-cloned plugin bundle."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    plugin_id: str
    path: str
    scope: Literal["global", "project", "external"] = "global"
    enabled: bool = True
    marketplace_id: str | None = None
    source_url: str | None = None
    installed_at: str = Field(default_factory=_utc_now_iso)


class PluginsState(BaseModel):
    """Root document persisted at ``~/.local-operator/plugins.json``."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    schema_version: int = 1
    builtins: dict[str, BuiltinPluginState] = Field(default_factory=dict)
    mcp_provenance: dict[str, McpServerProvenance] = Field(default_factory=dict)
    bundles: dict[str, InstalledBundleState] = Field(default_factory=dict)


class InstalledPlugin(BaseModel):
    """Unified view of an installed or locally discovered plugin."""

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    kind: PluginKind
    enabled: bool
    scope: Literal["builtin", "global", "project", "external"]
    marketplace_id: str | None = None
    server_name: str | None = None
    path: str | None = None
    manifest: PluginManifest | None = None
    builtin_state: BuiltinPluginState | None = None
    provenance: McpServerProvenance | None = None
    bundle_state: InstalledBundleState | None = None


def _is_within_root(candidate: Path, root: Path) -> bool:
    """True when ``candidate`` resolves inside ``root`` (symlink-safe containment)."""
    try:
        resolved_root = root.expanduser().resolve()
        resolved_candidate = candidate.expanduser().resolve()
    except OSError:
        return False
    return resolved_candidate == resolved_root or resolved_candidate.is_relative_to(resolved_root)


_HOSTNAME_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


def _validate_remote_url(url: str) -> None:
    cleaned = url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise PluginStoreError(
            f"MCP URL contains invalid whitespace: {url!r}", code="invalid_config"
        )
    # Reject double-scheme URLs such as ``https://https://host/mcp`` or embedded userinfo.
    if cleaned.count("://") != 1:
        raise PluginStoreError(
            f"MCP URL must contain a single scheme: {url!r}", code="invalid_config"
        )
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port  # Validates numeric port range when present.
    except ValueError as exc:
        raise PluginStoreError(f"invalid MCP URL {url!r}: {exc}", code="invalid_config") from exc
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise PluginStoreError(
            f"MCP URL must not embed credentials: {url!r}", code="invalid_config"
        )
    host = (parsed.hostname or "").strip().lower()
    if not host or "://" in parsed.path or "://" in parsed.netloc:
        raise PluginStoreError(f"MCP URL has an invalid host: {url!r}", code="invalid_config")
    if parsed.scheme == "http":
        if host in ("localhost", "127.0.0.1", "::1"):
            return
        raise PluginStoreError(
            f"MCP URL must use https:// (or loopback http://): {url!r}",
            code="invalid_config",
        )
    if parsed.scheme != "https":
        raise PluginStoreError(
            f"MCP URL must use https:// (or loopback http://): {url!r}",
            code="invalid_config",
        )
    # Reject bare scheme tokens (e.g. host == "https") and malformed labels on non-IP hosts.
    if host in ("http", "https"):
        raise PluginStoreError(f"MCP URL has an invalid hostname: {url!r}", code="invalid_config")
    if ":" not in host:
        labels = host.split(".")
        if any(not _HOSTNAME_LABEL_RE.fullmatch(label) for label in labels):
            raise PluginStoreError(
                f"MCP URL has an invalid hostname: {url!r}", code="invalid_config"
            )


def _secret_key_for_field(server_name: str, field_key: str) -> str:
    prefix = _SAFE_KEY_CHARS_RE.sub("_", server_name.upper()).strip("_") or "MCP"
    suffix = _SAFE_KEY_CHARS_RE.sub("_", field_key.upper()).strip("_") or "KEY"
    if suffix.startswith(f"{prefix}_"):
        candidate = suffix
    else:
        candidate = f"{prefix}_{suffix}"
    if not candidate[0].isalpha() and candidate[0] != "_":
        candidate = f"MCP_{candidate}"
    return candidate[:128]


class PluginStore:
    """Manage ``plugins.json`` state, local plugin folders, and MCP installs."""

    def __init__(self, config_root: Path | None = None) -> None:
        self._config_root = config_root

    @property
    def config_root(self) -> Path:
        return (self._config_root if self._config_root is not None else config_dir()).expanduser()

    @property
    def state_path(self) -> Path:
        return self.config_root / "plugins.json"

    def _read_state(self, *, strict: bool) -> tuple[PluginsState, dict[str, Any]]:
        path = self.state_path
        if strict and is_link(path):
            raise PluginStoreError("plugins.json is a symlink", code="read_failed")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return PluginsState.model_validate(raw), raw
        except FileNotFoundError:
            return PluginsState(), {}
        except (OSError, ValueError) as exc:
            # Tolerant discovery must not become permission to rewrite an
            # unreadable file (potentially including existing OAuth settings).
            if strict:
                raise PluginStoreError("plugins.json is unreadable", code="read_failed") from None
            logger.debug("Unreadable plugins.json at %s (%s)", path, type(exc).__name__)
            return PluginsState(), {}

    def load_state(self, *, strict: bool = False) -> PluginsState:
        return self._read_state(strict=strict)[0]

    def builtin_disabled(self, plugin_id: str) -> bool:
        """Read a built-in's persisted veto; no row leaves legacy mounting alone."""
        flag = self.load_state(strict=True).builtins.get(plugin_id)
        return flag is not None and "enabled" in flag.model_fields_set and not flag.enabled

    @contextmanager
    def _edit_state(self) -> Iterator[PluginsState]:
        # Always rebase on the committed document inside the common profile
        # lock. Preserve untouched rows and fields a newer version may own.
        with config_write_lock(self.config_root):
            state, document = self._read_state(strict=True)
            before = state.model_dump(mode="json")
            yield state
            after = state.model_dump(mode="json")
            if before == after:
                return
            for section in ("builtins", "bundles", "mcp_provenance"):
                old, new = before[section], after[section]
                if old == new:
                    continue
                rows = document.setdefault(section, {})
                for key in old.keys() - new.keys():
                    del rows[key]
                for key, fields in new.items():
                    if key not in old:
                        rows[key] = fields
                    elif old[key] != fields:
                        for field in old[key].keys() - fields.keys():
                            rows[key].pop(field, None)
                        for field, value in fields.items():
                            if field not in old[key] or old[key][field] != value:
                                rows[key][field] = value
            self._save_document(document)

    def record_mcp_provenance(self, server: str, provenance: McpServerProvenance) -> None:
        # Patch just this row under the reentrant profile lock shared with MCP
        # savepoints, so a nested write preserves other committed plugin state.
        with self._edit_state() as state:
            state.mcp_provenance[server] = provenance

    def _save_document(self, document: dict[str, Any]) -> Path:
        path = self.state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
        try:
            atomic_write_text(path, payload, mode=0o600)
        except OSError as exc:
            raise PluginStoreError(f"could not write {path}: {exc}", code="write_failed") from exc
        return path

    def discover_local_bundles(
        self,
        cwd: Path | str | None = None,
        *,
        boundary: Path | None = None,
    ) -> dict[str, tuple[PluginManifest, Path, Literal["project", "global"]]]:
        """Discover plugin folders under project and user ``plugins/`` directories.

        Every discovered entry is checked for symlink-safe containment inside
        its ``plugins/`` root (and inside ``boundary`` when provided), and
        loaded with ``release_owned=False`` so local manifests cannot inject
        routing hints or forge official verification.
        """
        world = Path(boundary).expanduser().resolve() if boundary is not None else None
        roots: list[tuple[Path, Literal["project", "global"]]] = []
        if cwd is not None:
            project_plugins = Path(cwd).expanduser() / ".local-operator" / "plugins"
            roots.append((project_plugins, "project"))
        user_plugins = self.config_root / "plugins"
        roots.append((user_plugins, "global"))

        discovered: dict[str, tuple[PluginManifest, Path, Literal["project", "global"]]] = {}
        seen_realpaths: set[Path] = set()
        for root, scope in roots:
            if not root.is_dir():
                continue
            try:
                resolved_root = root.resolve()
            except OSError:
                continue
            if world is not None and not _is_within_root(resolved_root, world):
                continue
            if resolved_root in seen_realpaths:
                continue
            seen_realpaths.add(resolved_root)

            try:
                children = sorted(root.iterdir(), key=lambda p: p.name.casefold())
            except OSError:
                continue
            for child in children:
                if child.name.startswith("."):
                    continue
                if not _is_within_root(child, resolved_root):
                    # Refuse symlinks escaping the plugins root directory.
                    logger.debug("Skipping symlink escaping plugin root: %s", child)
                    continue
                try:
                    resolved_child = child.resolve()
                except OSError:
                    continue
                if not resolved_child.is_dir():
                    continue
                if world is not None and not _is_within_root(resolved_child, world):
                    continue
                try:
                    manifest = load_plugin_manifest_from_dir(
                        resolved_child,
                        release_owned=False,
                        untrusted_verification="local",
                    )
                except PluginManifestError:
                    logger.debug(
                        "Skipping invalid local plugin dir %s", resolved_child, exc_info=True
                    )
                    continue
                # Project scope wins over global scope on ID collision.
                discovered.setdefault(manifest.id, (manifest, resolved_child, scope))

        return discovered

    def _effective_bundles(
        self,
        cwd: Path | str | None = None,
        *,
        boundary: Path | None = None,
    ) -> list[
        tuple[
            PluginManifest,
            Path,
            Literal["project", "global", "external"],
            bool,
            InstalledBundleState | None,
        ]
    ]:
        """Merge discovered local/project folders with ``plugins.json`` bundle records."""
        state = self.load_state()
        world = Path(boundary).expanduser().resolve() if boundary is not None else None
        discovered = self.discover_local_bundles(cwd=cwd, boundary=boundary)
        result: list[
            tuple[
                PluginManifest,
                Path,
                Literal["project", "global", "external"],
                bool,
                InstalledBundleState | None,
            ]
        ] = []
        seen_ids: set[str] = set()

        for pid, (manifest, resolved_path, scope) in discovered.items():
            seen_ids.add(pid)
            bstate = state.bundles.get(pid)
            is_enabled = bstate.enabled if bstate is not None else True
            result.append((manifest, resolved_path, scope, is_enabled, bstate))

        for pid, bstate in sorted(state.bundles.items()):
            if pid in seen_ids:
                continue
            bundle_path = Path(bstate.path).expanduser()
            if not bundle_path.is_dir():
                continue
            try:
                resolved = bundle_path.resolve()
            except OSError:
                continue
            if world is not None and not _is_within_root(resolved, world):
                continue
            try:
                manifest = load_plugin_manifest_from_dir(
                    resolved,
                    release_owned=False,
                    untrusted_verification=(
                        "local" if bstate.marketplace_id is None else "community"
                    ),
                )
            except PluginManifestError:
                continue
            seen_ids.add(pid)
            result.append((manifest, resolved, bstate.scope, bstate.enabled, bstate))

        return result

    def list_installed(
        self,
        cwd: Path | str | None = None,
        *,
        boundary: Path | None = None,
    ) -> list[InstalledPlugin]:
        """List all installed builtins, catalog-backed MCP servers, and bundles."""
        state = self.load_state()
        installed: list[InstalledPlugin] = []

        # 1. Built-in plugins tracked in plugins.json
        for pid, bstate in sorted(state.builtins.items()):
            manifest = get_curated_plugin(pid)
            installed.append(
                InstalledPlugin(
                    id=pid,
                    name=manifest.name if manifest is not None else pid,
                    kind="builtin",
                    enabled=bstate.enabled,
                    scope="builtin",
                    marketplace_id="local-operator-curated",
                    server_name=pid,
                    manifest=manifest,
                    builtin_state=bstate,
                )
            )

        # 2. Catalog/marketplace MCP servers tracked via provenance
        effective_configs: dict[str, MCPServerConfig] = {}
        try:
            effective_configs, _ = load_all_mcp_configs(
                cwd if cwd is not None else ".",
                boundary=boundary,
                config_root=self._config_root,
            )
        except Exception:  # noqa: BLE001
            effective_configs = {}

        for server_name, prov in sorted(state.mcp_provenance.items()):
            manifest = get_curated_plugin(prov.plugin_id)
            enabled = server_name in effective_configs
            installed.append(
                InstalledPlugin(
                    id=prov.plugin_id,
                    name=manifest.name if manifest is not None else server_name,
                    kind="mcp",
                    enabled=enabled,
                    scope=prov.scope,
                    marketplace_id=prov.marketplace_id,
                    server_name=server_name,
                    manifest=manifest,
                    provenance=prov,
                )
            )

        # 3. Discovered and registered local/Git bundles
        for manifest, resolved_path, scope, is_enabled, bstate in self._effective_bundles(
            cwd=cwd,
            boundary=boundary,
        ):
            installed.append(
                InstalledPlugin(
                    id=manifest.id,
                    name=manifest.name,
                    kind="bundle",
                    enabled=is_enabled,
                    scope=scope,
                    marketplace_id=bstate.marketplace_id if bstate is not None else None,
                    path=str(resolved_path),
                    manifest=manifest,
                    bundle_state=bstate,
                )
            )

        return installed

    def get_installed(
        self,
        plugin_id: str,
        cwd: Path | str | None = None,
        *,
        boundary: Path | None = None,
    ) -> InstalledPlugin | None:
        key = plugin_id.strip().lower()
        for item in self.list_installed(cwd=cwd, boundary=boundary):
            if item.id.lower() == key or (item.server_name and item.server_name.lower() == key):
                return item
        return None

    def install_catalog_plugin(
        self,
        plugin_id: str,
        *,
        manifest: PluginManifest | None = None,
        scope: Literal["global", "project"] = "global",
        cwd: Path | str | None = None,
        server_name: str | None = None,
        config_values: Mapping[str, str] | None = None,
        marketplace_id: str = "local-operator-curated",
        secrets_writer: Callable[[str, str], None] | None = None,
        auth_type: Literal["apikey"] | None = None,
    ) -> InstalledPlugin:
        """Install a curated or marketplace plugin.

        - Built-in plugins enable their entry in ``plugins.json``.
        - MCP plugins write directly to ``mcp.json`` via
          :func:`~local_operator.mcp.config.add_server` and store ONLY
          provenance (never raw secrets) in ``plugins.json``.
        """
        target = manifest if manifest is not None else get_curated_plugin(plugin_id)
        if target is None:
            raise PluginStoreError(f"unknown plugin {plugin_id!r}", code="not_found")

        if target.kind == "builtin":
            if target.verified != "builtin":
                raise PluginStoreError(
                    f"untrusted manifest {target.id!r} cannot be installed as a built-in plugin",
                    code="invalid_manifest",
                )
            bstate = self._set_builtin_enabled(target.id, True, curated=True)
            return InstalledPlugin(
                id=target.id,
                name=target.name,
                kind="builtin",
                enabled=True,
                scope="builtin",
                marketplace_id=marketplace_id,
                server_name=target.id,
                manifest=target,
                builtin_state=bstate,
            )

        if target.kind != "mcp" or target.mcp is None:
            raise PluginStoreError(
                f"plugin {target.id!r} has kind={target.kind!r}; "
                "use install_local_plugin for bundles",
                code="invalid_config",
            )

        if target.auth_mode == "provider_setup":
            raise PluginStoreError("this connector requires provider setup", code="provider_setup")

        spec = target.mcp
        target_server = (server_name or spec.server_name).strip()
        supplied = {k: str(v).strip() for k, v in (config_values or {}).items() if v is not None}

        resolved_url = spec.url
        resolved_headers = dict(spec.headers)
        resolved_env = dict(spec.env)
        resolved_args = list(spec.args)
        recorded_values: dict[str, str] = {}
        pending_secrets: list[tuple[str, str]] = []

        # Resolve and validate ALL declared config_fields before writing any
        # secret or mutating mcp.json so failed installs leave zero side effects.
        field_values: dict[str, str] = {}
        for field in spec.config_fields:
            raw_val = supplied.get(field.key, "")
            if not raw_val and field.default is not None:
                raw_val = field.default
            if not raw_val:
                if field.required:
                    raise PluginStoreError(
                        f"plugin {target.id!r} requires configuration field {field.key!r}",
                        code="missing_field",
                    )
                continue

            if field.kind == "select" and raw_val not in field.options:
                raise PluginStoreError(
                    f"invalid value {raw_val!r} for {field.key!r}; expected one of {field.options}",
                    code="invalid_config",
                )

            if field.kind == "url":
                _validate_remote_url(raw_val)

            if field.secret:
                if _SECRET_REF_RE.fullmatch(raw_val):
                    ref_token = raw_val
                elif secrets_writer is not None:
                    secret_key = _secret_key_for_field(target_server, field.key)
                    pending_secrets.append((secret_key, raw_val))
                    ref_token = f"${{{secret_key}}}"
                else:
                    raise PluginStoreError(
                        f"secret field {field.key!r} must be passed as a ${{VAR}} reference "
                        "or accompanied by a secrets_writer callback",
                        code="invalid_config",
                    )
                field_values[field.key] = ref_token
                recorded_values[field.key] = ref_token
            else:
                field_values[field.key] = raw_val
                recorded_values[field.key] = raw_val

            if field.target == "header" and field.header_name:
                prefix = field.header_prefix or ""
                val = field_values[field.key]
                resolved_headers[field.header_name] = (
                    val if (prefix and val.startswith(prefix)) else f"{prefix}{val}"
                )
            elif field.target == "env":
                resolved_env[field.key] = field_values[field.key]

        # Substitute ${KEY} placeholders across URL, headers, env, and args.
        def _subst(text: str, *, strip_trailing_slash_before_slash: bool = False) -> str:
            def _repl(match: re.Match[str]) -> str:
                key = match.group(1)
                if key not in field_values:
                    return match.group(0)
                val = field_values[key]
                if (
                    strip_trailing_slash_before_slash
                    and match.end() < len(text)
                    and text[match.end()] == "/"
                ):
                    return val.rstrip("/")
                return val

            return _TEMPLATE_VAR_RE.sub(_repl, text)

        if resolved_url is not None:
            resolved_url = _subst(resolved_url, strip_trailing_slash_before_slash=True)
            leftover = _TEMPLATE_VAR_RE.findall(resolved_url)
            if leftover:
                raise PluginStoreError(
                    f"unresolved template variable(s) in URL for {target.id!r}: {leftover}",
                    code="missing_field",
                )
            _validate_remote_url(resolved_url)

        resolved_headers = {k: _subst(v) for k, v in resolved_headers.items()}
        resolved_env = {k: _subst(v) for k, v in resolved_env.items()}
        resolved_args = [_subst(a) for a in resolved_args]

        prov = McpServerProvenance(
            plugin_id=target.id,
            marketplace_id=marketplace_id,
            scope=scope,
            config_values=recorded_values,
        )
        # Validate and publish references before sealing or recording provenance:
        # a duplicate/scope refusal must never touch another install's state.
        # If the second atomic publish refuses, undo only the MCP file we wrote.
        try:
            with mcp_scope_savepoint(cwd, scope, config_root=self._config_root) as savepoint:
                if spec.transport == "stdio":
                    add_server(
                        target_server,
                        command=spec.command,
                        args=resolved_args or None,
                        env=resolved_env or None,
                        scope=scope,
                        cwd=cwd,
                        config_root=self._config_root,
                        savepoint=savepoint,
                    )
                else:
                    add_server(
                        target_server,
                        url=resolved_url,
                        headers=resolved_headers or None,
                        oauth=spec.oauth,
                        auth_type=auth_type,
                        transport=spec.transport,
                        scope=scope,
                        cwd=cwd,
                        config_root=self._config_root,
                        savepoint=savepoint,
                    )

                if pending_secrets and secrets_writer is not None:
                    # Synchronous local secret-store writes only; nothing may
                    # await or contact a provider while the scope is owned.
                    try:
                        for secret_key, raw_secret in pending_secrets:
                            secrets_writer(secret_key, raw_secret)
                    except Exception as exc:
                        raise PluginStoreError(
                            f"failed to seal secret for {target.id!r} ({type(exc).__name__})",
                            code="write_failed",
                        ) from exc
                self.record_mcp_provenance(target_server, prov)
        except MCPConfigWriteError as exc:
            code = "already_installed" if exc.code == "exists" else exc.code
            raise PluginStoreError(str(exc), code=code) from exc

        return InstalledPlugin(
            id=target.id,
            name=target.name,
            kind="mcp",
            enabled=True,
            scope=scope,
            marketplace_id=marketplace_id,
            server_name=target_server,
            manifest=target,
            provenance=prov,
        )

    def install_local_plugin(
        self,
        plugin_dir: Path | str,
        *,
        scope: Literal["global", "project", "external"] = "external",
        marketplace_id: str | None = None,
        source_url: str | None = None,
    ) -> InstalledPlugin:
        """Validate and register a local or Git-cloned plugin bundle directory."""
        resolved = Path(plugin_dir).expanduser().resolve()
        try:
            manifest = load_plugin_manifest_from_dir(
                resolved,
                release_owned=False,
                untrusted_verification="local" if marketplace_id is None else "community",
            )
        except PluginManifestError as exc:
            raise PluginStoreError(str(exc), code="invalid_manifest") from exc

        bstate = InstalledBundleState(
            plugin_id=manifest.id,
            path=str(resolved),
            scope=scope,
            enabled=True,
            marketplace_id=marketplace_id,
            source_url=source_url,
        )
        with self._edit_state() as state:
            state.bundles[manifest.id] = bstate

        return InstalledPlugin(
            id=manifest.id,
            name=manifest.name,
            kind="bundle",
            enabled=True,
            scope=scope,
            marketplace_id=marketplace_id,
            path=str(resolved),
            manifest=manifest,
            bundle_state=bstate,
        )

    def uninstall_plugin(
        self,
        plugin_id: str,
        *,
        cwd: Path | str | None = None,
        remove_mcp_server: bool = True,
    ) -> bool:
        """Uninstall a builtin, catalog MCP server, or registered bundle.

        Never deletes user-authored directories on disk: for a discovered local
        plugin directory that remains on disk, disables its bundle entry.
        """
        key = plugin_id.strip().lower()
        # Resolve external work first. The final state edit only removes the
        # provenance it actually acted on, not a concurrent install's record.
        matching_servers = {
            srv: prov
            for srv, prov in self.load_state(strict=True).mcp_provenance.items()
            if prov.plugin_id.lower() == key or srv.lower() == key
        }
        if remove_mcp_server:
            for srv, prov in matching_servers.items():
                try:
                    remove_server(
                        srv,
                        scope=prov.scope,
                        cwd=cwd,
                        config_root=self._config_root,
                    )
                except MCPConfigWriteError as exc:
                    if exc.code != "unknown_server":
                        raise PluginStoreError(str(exc), code=exc.code) from exc

        discovered = self.discover_local_bundles(cwd=cwd)
        changed = False
        with self._edit_state() as state:
            if key in state.builtins:
                state.builtins[key].enabled = False
                state.builtins[key].enablement_revision = uuid4().hex
                changed = True
            for srv, prov in matching_servers.items():
                if state.mcp_provenance.get(srv) == prov:
                    del state.mcp_provenance[srv]
                    changed = True
            if key in state.bundles:
                if key in discovered:
                    state.bundles[key].enabled = False
                else:
                    del state.bundles[key]
                changed = True
            elif key in discovered:
                _, resolved_path, disc_scope = discovered[key]
                state.bundles[key] = InstalledBundleState(
                    plugin_id=key, path=str(resolved_path), scope=disc_scope, enabled=False
                )
                changed = True
        return changed

    def enable_builtin_for_setup(
        self, plugin_id: str, *, baseline: BuiltinPluginState | None
    ) -> tuple[bool, bool]:
        """Return (enabled, changed) without overriding a later disable."""
        entry = get_curated_plugin(plugin_id)
        if entry is None or entry.kind != "builtin":
            raise PluginStoreError("Unknown built-in plugin", code="invalid_plugin")
        with self._edit_state() as state:
            current = state.builtins.get(entry.id)
            if current is not None and current.enabled:
                return True, False
            # A safety setting can create a row with (False, None) without
            # making any enablement decision. Only a moved value or revision is
            # a veto here: an explicit Settings disable always stamps a new
            # revision, even if the flag was already false.
            current_marker = (
                (current.enabled, current.enablement_revision) if current else (False, None)
            )
            baseline_marker = (
                (baseline.enabled, baseline.enablement_revision) if baseline else (False, None)
            )
            if current_marker != baseline_marker:
                return False, False
            builtin = current or BuiltinPluginState()
            builtin.enabled = True
            builtin.enablement_revision = uuid4().hex
            state.builtins[entry.id] = builtin
            return True, True

    def _set_builtin_enabled(
        self, key: str, enabled: bool, *, curated: bool
    ) -> BuiltinPluginState | None:
        with self._edit_state() as state:
            bstate = state.builtins.get(key)
            if bstate is None and not curated:
                return None
            bstate = bstate or BuiltinPluginState()
            bstate.enabled = enabled
            bstate.enablement_revision = uuid4().hex
            state.builtins[key] = bstate
            return bstate

    def set_enabled(
        self,
        plugin_id: str,
        enabled: bool,
        *,
        cwd: Path | str | None = None,
    ) -> InstalledPlugin:
        """Enable or disable a builtin, MCP server, or local/Git bundle."""
        key = plugin_id.strip().lower()
        # 1. Built-in plugin
        catalog_entry = get_curated_plugin(key)
        builtin = self._set_builtin_enabled(
            key, enabled, curated=catalog_entry is not None and catalog_entry.kind == "builtin"
        )
        if builtin is not None:
            return InstalledPlugin(
                id=key,
                name=catalog_entry.name if catalog_entry is not None else key,
                kind="builtin",
                enabled=enabled,
                scope="builtin",
                marketplace_id="local-operator-curated",
                server_name=key,
                manifest=catalog_entry,
                builtin_state=builtin,
            )

        # 2. Bundle (registered or discovered on disk)
        discovered = self.discover_local_bundles(cwd=cwd)
        with self._edit_state() as state:
            bstate = state.bundles.get(key)
            if bstate is None and key in discovered:
                _, path, scope = discovered[key]
                bstate = InstalledBundleState(plugin_id=key, path=str(path), scope=scope)
                state.bundles[key] = bstate
            if bstate is not None:
                bstate.enabled = enabled
        if bstate is not None:
            resolved = Path(bstate.path).expanduser().resolve()
            scope = bstate.scope
            manifest: PluginManifest | None = None
            if resolved.is_dir():
                try:
                    manifest = load_plugin_manifest_from_dir(
                        resolved,
                        release_owned=False,
                        untrusted_verification=(
                            "local" if bstate.marketplace_id is None else "community"
                        ),
                    )
                except PluginManifestError:
                    manifest = None
            return InstalledPlugin(
                id=key,
                name=manifest.name if manifest is not None else key,
                kind="bundle",
                enabled=enabled,
                scope=scope,
                marketplace_id=bstate.marketplace_id,
                path=str(resolved),
                manifest=manifest,
                bundle_state=bstate,
            )

        # 3. MCP provenance entry
        for srv, prov in state.mcp_provenance.items():
            if prov.plugin_id.lower() == key or srv.lower() == key:
                try:
                    set_server_enabled(
                        srv,
                        enabled,
                        scope=prov.scope,
                        cwd=cwd,
                        config_root=self._config_root,
                    )
                except MCPConfigWriteError as exc:
                    raise PluginStoreError(str(exc), code=exc.code) from exc
                manifest = get_curated_plugin(prov.plugin_id)
                return InstalledPlugin(
                    id=prov.plugin_id,
                    name=manifest.name if manifest is not None else srv,
                    kind="mcp",
                    enabled=enabled,
                    scope=prov.scope,
                    marketplace_id=prov.marketplace_id,
                    server_name=srv,
                    manifest=manifest,
                    provenance=prov,
                )

        raise PluginStoreError(f"plugin {plugin_id!r} is not installed", code="not_found")

    def update_settings(
        self,
        plugin_id: str,
        *,
        confirm_before_send: bool | None = None,
        allow_unattended_send: bool | None = None,
        oauth_client_override: Any = _UNSET,
        extra: Mapping[str, Any] | None = None,
    ) -> BuiltinPluginState:
        """Atomically update persisted settings for a built-in plugin."""
        key = plugin_id.strip().lower()
        catalog_entry = get_curated_plugin(key)
        with self._edit_state() as state:
            if key not in state.builtins and (
                catalog_entry is None or catalog_entry.kind != "builtin"
            ):
                raise PluginStoreError(
                    f"settings updates apply only to built-in plugins (got {plugin_id!r})",
                    code="not_found",
                )
            bstate = state.builtins.get(key) or BuiltinPluginState()
            if confirm_before_send is not None:
                bstate.confirm_before_send = bool(confirm_before_send)
            if allow_unattended_send is not None:
                bstate.allow_unattended_send = bool(allow_unattended_send)
            if oauth_client_override is not _UNSET:
                if oauth_client_override is not None and not isinstance(
                    oauth_client_override, dict
                ):
                    raise PluginStoreError(
                        "oauth_client_override must be a mapping or None",
                        code="invalid_config",
                    )
                bstate.oauth_client_override = (
                    dict(oauth_client_override) if oauth_client_override is not None else None
                )
            if extra is not None:
                bstate.extra.update(dict(extra))
            state.builtins[key] = bstate
            return bstate

    def enabled_plugin_skill_roots(
        self,
        cwd: Path | str | None = None,
        *,
        boundary: Path | None = None,
    ) -> list[Path]:
        """Return existing, symlink-contained ``skills/`` dirs from enabled bundles."""
        world = Path(boundary).expanduser().resolve() if boundary is not None else None
        roots: list[Path] = []
        seen: set[Path] = set()

        for manifest, plugin_root, _scope, is_enabled, _bstate in self._effective_bundles(
            cwd=cwd,
            boundary=boundary,
        ):
            if not is_enabled:
                continue
            for rel in manifest.skills:
                candidate = plugin_root / rel
                if not _is_within_root(candidate, plugin_root):
                    continue
                try:
                    resolved = candidate.resolve()
                except OSError:
                    continue
                if not resolved.is_dir():
                    continue
                if world is not None and not _is_within_root(resolved, world):
                    continue
                if resolved in seen:
                    continue
                seen.add(resolved)
                roots.append(resolved)
        return roots

    def enabled_plugin_mcp_servers(
        self,
        cwd: Path | str | None = None,
        *,
        boundary: Path | None = None,
    ) -> tuple[dict[str, MCPServerConfig], dict[str, str]]:
        """Collect ``mcpServers`` contributed by enabled local/Git plugin bundles."""
        configs: dict[str, MCPServerConfig] = {}
        sources: dict[str, str] = {}
        for manifest, _plugin_root, _scope, is_enabled, _bstate in self._effective_bundles(
            cwd=cwd,
            boundary=boundary,
        ):
            if not is_enabled:
                continue
            source_tag = f"plugin:{manifest.id}"
            for srv_name, raw_cfg in manifest.mcp_servers.items():
                if not _SAFE_MCP_NAME_RE.fullmatch(srv_name) or srv_name in configs:
                    continue
                cfg = _coerce_server_config(raw_cfg)
                if cfg is None:
                    continue
                configs[srv_name] = cfg
                sources[srv_name] = source_tag
            if manifest.mcp is not None and manifest.mcp.server_name not in configs:
                raw_single: dict[str, Any] = {"type": manifest.mcp.transport}
                if manifest.mcp.transport == "stdio":
                    raw_single["command"] = manifest.mcp.command
                    if manifest.mcp.args:
                        raw_single["args"] = list(manifest.mcp.args)
                    if manifest.mcp.env:
                        raw_single["env"] = dict(manifest.mcp.env)
                else:
                    raw_single["url"] = manifest.mcp.url
                    if manifest.mcp.headers:
                        raw_single["headers"] = dict(manifest.mcp.headers)
                    if manifest.mcp.oauth:
                        raw_single["auth"] = {"type": "oauth"}
                cfg = _coerce_server_config(raw_single)
                if cfg is not None:
                    configs[manifest.mcp.server_name] = cfg
                    sources[manifest.mcp.server_name] = source_tag
        return configs, sources
