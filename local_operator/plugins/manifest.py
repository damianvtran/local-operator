"""Unified plugin manifest schema and multi-format directory loader.

Normalizes all four plugin shapes into one Pydantic v2 :class:`PluginManifest`:

- Built-in native plugins (Google Workspace, Microsoft 365)
- Curated remote MCP connectors from ``catalog_data.json``
- Local/Git bundles using Local Operator's ``plugin.json``
- Ecosystem bundles authored for Claude Code (``.claude-plugin/plugin.json`` +
  sibling ``.mcp.json`` + ``skills/``), Antigravity (``plugin.json`` +
  ``mcp_config.json`` + ``skills/``), or OpenAI Codex
  (``.codex-plugin/plugin.json`` + ``.mcp.json`` + ``skills/``).

Trust boundary (mirrors ``local_operator/mcp/resources.py``):
``routing_hint`` and ``routing_objects`` influence prompt routing, so they are
honored ONLY for release-owned manifests (``release_owned=True`` AND
``verified in {"builtin", "official"}``). Untrusted local, Git, and external
marketplace manifests have those fields stripped and cannot self-attest as
``"builtin"`` or ``"official"``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from local_operator.atomic_files import is_link
from local_operator.plugins.ui_schema import PluginUiViewSpec

PluginCategory = Literal[
    "productivity",
    "communication",
    "developer",
    "cloud_hosting",
    "design_media",
    "crm_commerce",
    "data_analytics",
    "security",
    "research_legal",
    "automation",
]

PLUGIN_CATEGORIES: tuple[PluginCategory, ...] = (
    "productivity",
    "communication",
    "developer",
    "cloud_hosting",
    "design_media",
    "crm_commerce",
    "data_analytics",
    "security",
    "research_legal",
    "automation",
)

PluginAuthMode = Literal[
    "builtin_oauth_multi",
    "mcp_oauth",
    "provider_setup",  # OAuth requires a provider-registered client; no generic install.
    "api_key",
    "keyless",
    "stdio",
]

PluginKind = Literal["builtin", "mcp", "bundle"]
PluginVerification = Literal["builtin", "official", "community", "local"]
PluginSourceFormat = Literal["local-operator", "claude-code", "antigravity", "openai"]

PLUGIN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SAFE_MCP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RELEASE_OWNED_VERIFICATIONS = frozenset({"builtin", "official"})

# Map free-form category strings from third-party ecosystems (Claude Code,
# Antigravity, OpenAI) onto Local Operator's canonical category vocabulary.
_CATEGORY_ALIASES: dict[str, PluginCategory] = {
    "productivity": "productivity",
    "productivity & pm": "productivity",
    "productivity-project-management": "productivity",
    "project management": "productivity",
    "office": "productivity",
    "communication": "communication",
    "messaging": "communication",
    "developer": "developer",
    "developer tools": "developer",
    "developer-tools": "developer",
    "dev tools": "developer",
    "engineering": "developer",
    "cloud": "cloud_hosting",
    "cloud_hosting": "cloud_hosting",
    "cloud & hosting": "cloud_hosting",
    "cloud-hosting-deployment": "cloud_hosting",
    "hosting": "cloud_hosting",
    "design": "design_media",
    "design_media": "design_media",
    "design & media": "design_media",
    "design-creative-media": "design_media",
    "creativity": "design_media",
    "media": "design_media",
    "crm": "crm_commerce",
    "crm_commerce": "crm_commerce",
    "commerce": "crm_commerce",
    "business": "crm_commerce",
    "business & operations": "crm_commerce",
    "finance": "crm_commerce",
    "sales": "crm_commerce",
    "data": "data_analytics",
    "data_analytics": "data_analytics",
    "data & analytics": "data_analytics",
    "analytics": "data_analytics",
    "security": "security",
    "research": "research_legal",
    "research_legal": "research_legal",
    "legal": "research_legal",
    "science": "research_legal",
    "scientific research": "research_legal",
    "education & research": "research_legal",
    "automation": "automation",
    "workflow": "automation",
}


class PluginManifestError(ValueError):
    """Raised when a plugin directory or manifest document cannot be parsed."""


def normalize_plugin_id(raw: str) -> str:
    """Coerce an external display/package name into a canonical slug."""
    slug = re.sub(r"[^a-z0-9._-]+", "-", raw.strip().lower()).strip(".-_")
    if not slug:
        raise PluginManifestError(f"cannot derive plugin id from {raw!r}")
    if len(slug) > 64:
        slug = slug[:64].rstrip(".-_")
    if not PLUGIN_ID_RE.fullmatch(slug):
        raise PluginManifestError(f"invalid plugin id {slug!r}")
    return slug


def normalize_category(raw: Any) -> PluginCategory:
    """Map an external category label onto a canonical :data:`PluginCategory`."""
    if not isinstance(raw, str) or not raw.strip():
        return "productivity"
    key = raw.strip().lower()
    if key in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[key]
    for alias, target in _CATEGORY_ALIASES.items():
        if alias in key:
            return target
    return "productivity"


class PluginConfigField(BaseModel):
    """One user-supplied parameter needed before installing a parameterized MCP."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    key: str
    label: str
    kind: Literal["text", "url", "secret", "select"] = "text"
    required: bool = True
    secret: bool = False
    placeholder: str = ""
    description: str = ""
    default: str | None = None
    options: list[str] = Field(default_factory=list)
    target: Literal["url_template", "header", "env", "arg"] = "url_template"
    header_name: str | None = None
    header_prefix: str | None = None

    @field_validator("key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", cleaned):
            raise ValueError(f"config field key {value!r} must be an env-style identifier")
        return cleaned

    @model_validator(mode="after")
    def _validate_select_and_header(self) -> PluginConfigField:
        if self.kind == "secret":
            self.secret = True
        if self.kind == "select" and not self.options:
            raise ValueError(f"select config field {self.key!r} must declare options")
        if self.target == "header" and not (self.header_name and self.header_name.strip()):
            raise ValueError(f"header config field {self.key!r} must declare header_name")
        return self


class PluginBuiltinSpec(BaseModel):
    """Metadata for a first-party in-process ``VirtualMcpServer`` plugin."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    provider: str
    bundles: list[str] = Field(default_factory=list)

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("builtin provider must be non-empty")
        return cleaned


class PluginMcpSpec(BaseModel):
    """Single-server MCP installation template used by catalog/custom plugins."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    server_name: str
    transport: Literal["http", "sse", "stdio"] = "http"
    url: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)
    oauth: bool = False
    config_fields: list[PluginConfigField] = Field(default_factory=list)

    @field_validator("server_name")
    @classmethod
    def _validate_server_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not _SAFE_MCP_NAME_RE.fullmatch(cleaned):
            raise ValueError(f"invalid MCP server_name {value!r}")
        return cleaned

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> PluginMcpSpec:
        if self.transport == "stdio":
            if not (self.command and self.command.strip()):
                raise ValueError("stdio MCP spec requires 'command'")
            if self.oauth:
                raise ValueError("stdio MCP spec cannot set oauth=True")
        else:
            if not (self.url and self.url.strip()):
                raise ValueError(f"{self.transport} MCP spec requires 'url'")
        return self


class PluginManifest(BaseModel):
    """Unified manifest describing a built-in, curated MCP, or bundle plugin."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    schema_version: int = 1
    id: str
    name: str
    tagline: str = ""
    description: str = ""
    version: str = "1.0.0"
    publisher: str = ""
    homepage: str | None = None
    docs_url: str | None = None
    verified: PluginVerification = "community"
    category: PluginCategory = "productivity"
    featured: bool = False
    tags: list[str] = Field(default_factory=list)
    icon: str = ""
    accent: str = ""
    kind: PluginKind = "mcp"
    auth_mode: PluginAuthMode = "mcp_oauth"
    builtin: PluginBuiltinSpec | None = None
    mcp: PluginMcpSpec | None = None
    mcp_servers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    skills: list[str] = Field(default_factory=list)
    routing_hint: str | None = None
    routing_objects: list[str] = Field(default_factory=list)
    match_hosts: list[str] = Field(default_factory=list)
    match_exact_endpoint: bool = False
    match_packages: list[str] = Field(default_factory=list)
    ui_views: list[PluginUiViewSpec] = Field(default_factory=list)
    source_format: PluginSourceFormat = "local-operator"

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not PLUGIN_ID_RE.fullmatch(cleaned):
            raise ValueError(f"invalid plugin id {value!r}")
        return cleaned

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("plugin name must be non-empty")
        return cleaned

    @model_validator(mode="after")
    def _enforce_kind_and_trust_invariants(self) -> PluginManifest:
        if self.kind == "builtin":
            if self.verified != "builtin":
                raise ValueError("kind='builtin' is restricted to release-owned builtin manifests")
            if self.builtin is None:
                raise ValueError("kind='builtin' requires a 'builtin' spec")
        if self.kind == "mcp" and self.mcp is None:
            raise ValueError("kind='mcp' requires an 'mcp' spec")
        # Trust boundary: non-release-owned verification tiers may never carry
        # prompt routing authority. ``parse_plugin_manifest(..., release_owned=False)``
        # additionally clamps forged ``verified`` values before validation.
        if self.verified not in _RELEASE_OWNED_VERIFICATIONS:
            self.routing_hint = None
            self.routing_objects = []
        return self


def enforce_routing_trust_boundary(
    manifest: PluginManifest,
    *,
    release_owned: bool = False,
    untrusted_verification: PluginVerification = "local",
) -> PluginManifest:
    """Enforce the prompt-routing trust boundary on a parsed manifest.

    Non-release-owned manifests (local folders, Git repos, remote URL
    marketplaces) can never assert ``verified="builtin"`` or
    ``verified="official"``, and never supply ``routing_hint`` or
    ``routing_objects``.
    """
    if release_owned and manifest.verified in _RELEASE_OWNED_VERIFICATIONS:
        return manifest
    updates: dict[str, Any] = {
        "routing_hint": None,
        "routing_objects": [],
    }
    if not release_owned and manifest.verified in _RELEASE_OWNED_VERIFICATIONS:
        updates["verified"] = untrusted_verification
    return manifest.model_copy(update=updates)


def parse_plugin_manifest(
    raw: Mapping[str, Any],
    *,
    release_owned: bool = False,
    untrusted_verification: PluginVerification = "community",
) -> PluginManifest:
    """Validate a raw manifest mapping while enforcing the trust boundary."""
    data = dict(raw)
    if not release_owned:
        # Strip before validation so an untrusted source cannot smuggle
        # routing strings or forge release-owned verification.
        data["routing_hint"] = None
        data["routing_objects"] = []
        if data.get("verified") in _RELEASE_OWNED_VERIFICATIONS:
            data["verified"] = untrusted_verification
    manifest = PluginManifest.model_validate(data)
    return enforce_routing_trust_boundary(
        manifest,
        release_owned=release_owned,
        untrusted_verification=untrusted_verification,
    )


def _is_contained_path(path: Path, root: Path) -> bool:
    """True when ``path`` resolves strictly inside ``root`` (symlink-safe)."""
    try:
        resolved_root = root.expanduser().resolve()
        resolved_path = path.expanduser().resolve()
    except OSError:
        return False
    return resolved_path == resolved_root or resolved_path.is_relative_to(resolved_root)


def _contained_file(path: Path, root: Path) -> bool:
    """True when ``path`` exists as a regular file strictly inside ``root``."""
    if not _is_contained_path(path, root):
        return False
    try:
        return path.resolve().is_file()
    except OSError:
        return False


def _contained_dir(path: Path, root: Path) -> bool:
    """True when ``path`` exists as a directory strictly inside ``root``."""
    if not _is_contained_path(path, root):
        return False
    try:
        return path.resolve().is_dir()
    except OSError:
        return False


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _safe_contained_relative_paths(plugin_dir: Path, raw_paths: Any) -> list[str]:
    """Return normalized relative paths that resolve strictly inside ``plugin_dir``."""
    if isinstance(raw_paths, str):
        items = [raw_paths]
    elif isinstance(raw_paths, list):
        items = [item for item in raw_paths if isinstance(item, str) and item.strip()]
    else:
        return []

    root_resolved = plugin_dir.resolve()
    safe: list[str] = []
    seen: set[str] = set()
    for raw_rel in items:
        rel = raw_rel.strip()
        if not rel or Path(rel).is_absolute():
            continue
        candidate = (plugin_dir / rel).resolve()
        if not (candidate == root_resolved or candidate.is_relative_to(root_resolved)):
            continue
        norm = candidate.relative_to(root_resolved).as_posix()
        if not norm or norm == ".":
            continue
        if norm not in seen:
            seen.add(norm)
            safe.append(norm)
    return safe


def _substitute_plugin_root(value: Any, plugin_root: str) -> Any:
    """Replace ``${CLAUDE_PLUGIN_ROOT}`` / ``${PLUGIN_ROOT}`` in strings/lists/dicts."""
    if isinstance(value, str):
        return value.replace("${CLAUDE_PLUGIN_ROOT}", plugin_root).replace(
            "${PLUGIN_ROOT}", plugin_root
        )
    if isinstance(value, list):
        return [_substitute_plugin_root(item, plugin_root) for item in value]
    if isinstance(value, dict):
        return {k: _substitute_plugin_root(v, plugin_root) for k, v in value.items()}
    return value


def _normalize_mcp_server_entry(
    raw: Mapping[str, Any],
    *,
    plugin_root: str | None = None,
) -> dict[str, Any]:
    """Normalize an ecosystem MCP server entry to Local Operator's mcp.json shape."""
    entry: dict[str, Any] = dict(raw)
    if plugin_root is not None:
        entry = _substitute_plugin_root(entry, plugin_root)

    # Normalize Windsurf / Antigravity / Gemini remote URL aliases.
    if not entry.get("url"):
        if isinstance(entry.get("httpUrl"), str) and entry["httpUrl"].strip():
            entry["url"] = entry.pop("httpUrl").strip()
            entry.setdefault("type", "http")
        elif isinstance(entry.get("serverUrl"), str) and entry["serverUrl"].strip():
            entry["url"] = entry.pop("serverUrl").strip()
            entry.setdefault("type", "http")

    if entry.get("disabled") is True and "enabled" not in entry:
        entry["enabled"] = False
    entry.pop("disabled", None)

    if "type" not in entry:
        if entry.get("command"):
            entry["type"] = "stdio"
        elif entry.get("url"):
            entry["type"] = "http"
    return entry


def _extract_mcp_servers_doc(
    doc: Mapping[str, Any] | None,
    *,
    plugin_root: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract ``{server_name: config_dict}`` from ``.mcp.json`` or ``mcp_config.json``."""
    if not isinstance(doc, Mapping):
        return {}
    servers_obj = doc.get("mcpServers")
    if isinstance(servers_obj, Mapping):
        raw_map = servers_obj
    else:
        # Claude Code ``.mcp.json`` may place server entries directly at top level.
        raw_map = {
            k: v
            for k, v in doc.items()
            if isinstance(k, str)
            and isinstance(v, Mapping)
            and any(field in v for field in ("command", "url", "httpUrl", "serverUrl", "type"))
        }

    result: dict[str, dict[str, Any]] = {}
    for name, raw_cfg in raw_map.items():
        if not isinstance(name, str) or not _SAFE_MCP_NAME_RE.fullmatch(name):
            continue
        if not isinstance(raw_cfg, Mapping):
            continue
        result[name] = _normalize_mcp_server_entry(raw_cfg, plugin_root=plugin_root)
    return result


def _extract_raw_ui_views(doc: Mapping[str, Any]) -> list[Any]:
    """Read optional ``ui_views`` (or camelCase ``uiViews``) from any manifest format."""
    raw = doc.get("ui_views")
    if raw is None:
        raw = doc.get("uiViews")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise PluginManifestError("'ui_views' must be a list of view specifications")
    return list(raw)


def _extract_author(raw_author: Any) -> str:
    if isinstance(raw_author, str):
        return raw_author.strip()
    if isinstance(raw_author, Mapping):
        name = raw_author.get("name")
        if isinstance(name, str):
            return name.strip()
    return ""


def _infer_bundle_auth_mode(mcp_servers: Mapping[str, Mapping[str, Any]]) -> PluginAuthMode:
    if not mcp_servers:
        return "keyless"
    for cfg in mcp_servers.values():
        auth = cfg.get("auth")
        if isinstance(auth, Mapping) and auth.get("type") == "oauth":
            return "mcp_oauth"
        if cfg.get("type") in ("http", "sse") or cfg.get("url"):
            headers = cfg.get("headers")
            if isinstance(headers, Mapping) and headers:
                return "api_key"
            return "mcp_oauth"
    return "stdio"


def load_plugin_manifest_from_dir(
    plugin_dir: Path,
    *,
    release_owned: bool = False,
    untrusted_verification: PluginVerification = "local",
) -> PluginManifest:
    """Load a plugin manifest from a directory on disk.

    Supported directory layouts (checked in priority order):
    1. Local Operator / Antigravity ``plugin.json`` (+ optional sibling
       ``mcp_config.json`` or ``.mcp.json`` and ``skills/``)
    2. Claude Code ``.claude-plugin/plugin.json`` (+ optional sibling
       ``.mcp.json`` and ``skills/``)
    3. OpenAI Codex ``.codex-plugin/plugin.json`` (+ optional sibling
       ``.mcp.json`` and ``skills/``)

    Raises :class:`PluginManifestError` if no valid manifest exists.
    """
    root = Path(plugin_dir).expanduser().resolve()
    if not root.is_dir():
        raise PluginManifestError(f"plugin path is not a directory: {plugin_dir}")

    lo_manifest = root / "plugin.json"
    claude_manifest = root / ".claude-plugin" / "plugin.json"
    codex_manifest = root / ".codex-plugin" / "plugin.json"

    for candidate, loader in (
        (lo_manifest, _load_local_or_antigravity_dir),
        (claude_manifest, _load_claude_plugin_dir),
        (codex_manifest, _load_codex_plugin_dir),
    ):
        if is_link(candidate) and not _is_contained_path(candidate, root):
            raise PluginManifestError(f"plugin manifest escapes plugin root: {candidate}")
        if _contained_file(candidate, root):
            try:
                return loader(
                    root,
                    candidate,
                    release_owned=release_owned,
                    untrusted_verification=untrusted_verification,
                )
            except PluginManifestError:
                raise
            except ValueError as exc:
                raise PluginManifestError(f"invalid manifest in {candidate}: {exc}") from exc

    raise PluginManifestError(
        f"no supported plugin manifest found in {root} "
        "(expected plugin.json, .claude-plugin/plugin.json, or .codex-plugin/plugin.json)"
    )


def _load_local_or_antigravity_dir(
    root: Path,
    manifest_path: Path,
    *,
    release_owned: bool,
    untrusted_verification: PluginVerification,
) -> PluginManifest:
    doc = _read_json_object(manifest_path)
    if doc is None:
        raise PluginManifestError(f"invalid JSON in {manifest_path}")

    mcp_config_path = root / "mcp_config.json"
    dot_mcp_path = root / ".mcp.json"
    has_mcp_config = _contained_file(mcp_config_path, root)
    has_dot_mcp = _contained_file(dot_mcp_path, root)
    is_antigravity = (
        has_mcp_config or "displayName" in doc or "schemaVersion" in doc
    ) and "schema_version" not in doc

    plugin_root = str(root)
    mcp_servers: dict[str, dict[str, Any]] = {}
    if isinstance(doc.get("mcp_servers"), Mapping):
        mcp_servers.update(
            _extract_mcp_servers_doc({"mcpServers": doc["mcp_servers"]}, plugin_root=plugin_root)
        )
    if isinstance(doc.get("mcpServers"), Mapping):
        mcp_servers.update(
            _extract_mcp_servers_doc({"mcpServers": doc["mcpServers"]}, plugin_root=plugin_root)
        )
    if has_mcp_config:
        mcp_servers.update(
            _extract_mcp_servers_doc(_read_json_object(mcp_config_path), plugin_root=plugin_root)
        )
    if has_dot_mcp:
        mcp_servers.update(
            _extract_mcp_servers_doc(_read_json_object(dot_mcp_path), plugin_root=plugin_root)
        )

    skills = _safe_contained_relative_paths(root, doc.get("skills"))
    if doc.get("skills") is None and _contained_dir(root / "skills", root):
        skills = ["skills"]
    raw_ui_views = _extract_raw_ui_views(doc)

    if is_antigravity:
        raw_id = doc.get("id") or doc.get("name") or root.name
        display_name = doc.get("displayName") or doc.get("name") or str(raw_id)
        description = str(doc.get("description") or "").strip()
        raw_tagline = doc.get("tagline") or doc.get("shortDescription") or description[:140]
        tagline = str(raw_tagline).strip()
        raw_tags = doc.get("tags")
        tags = (
            [str(t) for t in raw_tags if isinstance(t, str)] if isinstance(raw_tags, list) else []
        )
        normalized: dict[str, Any] = {
            "schema_version": 1,
            "id": normalize_plugin_id(str(raw_id)),
            "name": str(display_name).strip(),
            "tagline": tagline,
            "description": description,
            "version": str(doc.get("version") or "1.0.0"),
            "publisher": _extract_author(doc.get("author") or doc.get("publisher")),
            "homepage": doc.get("homepage") if isinstance(doc.get("homepage"), str) else None,
            "docs_url": doc.get("docsUrl") if isinstance(doc.get("docsUrl"), str) else None,
            "verified": untrusted_verification,
            "category": normalize_category(doc.get("category")),
            "tags": tags,
            "kind": "bundle",
            "auth_mode": _infer_bundle_auth_mode(mcp_servers),
            "mcp_servers": mcp_servers,
            "skills": skills,
            "ui_views": raw_ui_views,
            "source_format": "antigravity",
        }
        return parse_plugin_manifest(
            normalized,
            release_owned=release_owned,
            untrusted_verification=untrusted_verification,
        )

    # Native Local Operator plugin.json: ALWAYS overwrite ``mcp_servers`` and
    # ``skills`` unconditionally so invalid server names or out-of-bounds
    # traversal entries never leak through from ``doc``.
    normalized = dict(doc)
    normalized.pop("mcpServers", None)
    normalized.pop("uiViews", None)
    normalized["ui_views"] = raw_ui_views
    if "id" not in normalized:
        normalized["id"] = normalize_plugin_id(str(normalized.get("name") or root.name))
    if "name" not in normalized:
        normalized["name"] = str(normalized["id"])
    if "category" in normalized:
        normalized["category"] = normalize_category(normalized["category"])
    normalized["mcp_servers"] = mcp_servers
    normalized["skills"] = skills
    if "kind" not in normalized:
        if normalized.get("builtin"):
            normalized["kind"] = "builtin"
        elif normalized.get("mcp") and not mcp_servers and not skills:
            normalized["kind"] = "mcp"
        else:
            normalized["kind"] = "bundle"
    if "auth_mode" not in normalized:
        if normalized["kind"] == "builtin":
            normalized["auth_mode"] = "builtin_oauth_multi"
        elif normalized.get("mcp") and isinstance(normalized["mcp"], Mapping):
            mcp_raw = normalized["mcp"]
            if mcp_raw.get("transport") == "stdio":
                normalized["auth_mode"] = "stdio"
            elif mcp_raw.get("oauth"):
                normalized["auth_mode"] = "mcp_oauth"
            else:
                normalized["auth_mode"] = "keyless"
        else:
            normalized["auth_mode"] = _infer_bundle_auth_mode(mcp_servers)
    normalized.setdefault("verified", untrusted_verification)
    normalized.setdefault("source_format", "local-operator")
    return parse_plugin_manifest(
        normalized,
        release_owned=release_owned,
        untrusted_verification=untrusted_verification,
    )


def _load_claude_plugin_dir(
    root: Path,
    manifest_path: Path,
    *,
    release_owned: bool,
    untrusted_verification: PluginVerification,
) -> PluginManifest:
    doc = _read_json_object(manifest_path)
    if doc is None:
        raise PluginManifestError(f"invalid JSON in {manifest_path}")

    plugin_root = str(root)
    mcp_servers: dict[str, dict[str, Any]] = {}
    inline_mcp = doc.get("mcpServers")
    if isinstance(inline_mcp, str):
        # Claude Code allows mcpServers to reference a relative file path.
        rel_paths = _safe_contained_relative_paths(root, [inline_mcp])
        for rel in rel_paths:
            rel_target = root / rel
            if _contained_file(rel_target, root):
                mcp_servers.update(
                    _extract_mcp_servers_doc(_read_json_object(rel_target), plugin_root=plugin_root)
                )
    elif isinstance(inline_mcp, Mapping):
        mcp_servers.update(
            _extract_mcp_servers_doc({"mcpServers": inline_mcp}, plugin_root=plugin_root)
        )

    dot_mcp = root / ".mcp.json"
    if _contained_file(dot_mcp, root):
        mcp_servers.update(
            _extract_mcp_servers_doc(_read_json_object(dot_mcp), plugin_root=plugin_root)
        )

    skills = _safe_contained_relative_paths(root, doc.get("skills"))
    if doc.get("skills") is None and _contained_dir(root / "skills", root):
        skills = ["skills"]

    raw_name = str(doc.get("name") or root.name).strip()
    description = str(doc.get("description") or "").strip()
    keywords = doc.get("keywords")
    tags = [str(k) for k in keywords if isinstance(k, str)] if isinstance(keywords, list) else []

    raw_ui_views = _extract_raw_ui_views(doc)

    normalized: dict[str, Any] = {
        "schema_version": 1,
        "id": normalize_plugin_id(raw_name),
        "name": raw_name,
        "tagline": description[:140],
        "description": description,
        "version": str(doc.get("version") or "1.0.0"),
        "publisher": _extract_author(doc.get("author")),
        "homepage": doc.get("homepage") if isinstance(doc.get("homepage"), str) else None,
        "verified": untrusted_verification,
        "category": normalize_category(doc.get("category")),
        "tags": tags,
        "kind": "bundle",
        "auth_mode": _infer_bundle_auth_mode(mcp_servers),
        "mcp_servers": mcp_servers,
        "skills": skills,
        "ui_views": raw_ui_views,
        "source_format": "claude-code",
    }
    return parse_plugin_manifest(
        normalized,
        release_owned=release_owned,
        untrusted_verification=untrusted_verification,
    )


def _load_codex_plugin_dir(
    root: Path,
    manifest_path: Path,
    *,
    release_owned: bool,
    untrusted_verification: PluginVerification,
) -> PluginManifest:
    doc = _read_json_object(manifest_path)
    if doc is None:
        raise PluginManifestError(f"invalid JSON in {manifest_path}")

    plugin_root = str(root)
    mcp_servers: dict[str, dict[str, Any]] = {}
    dot_mcp = root / ".mcp.json"
    if _contained_file(dot_mcp, root):
        mcp_servers.update(
            _extract_mcp_servers_doc(_read_json_object(dot_mcp), plugin_root=plugin_root)
        )

    skills = _safe_contained_relative_paths(root, doc.get("skills"))
    if doc.get("skills") is None and _contained_dir(root / "skills", root):
        skills = ["skills"]

    raw_interface = doc.get("interface")
    interface: Mapping[str, Any] = raw_interface if isinstance(raw_interface, Mapping) else {}
    raw_name = str(doc.get("name") or root.name).strip()
    display_name = str(interface.get("displayName") or raw_name).strip()
    description = str(doc.get("description") or interface.get("longDescription") or "").strip()
    tagline = str(interface.get("shortDescription") or description[:140]).strip()
    keywords = doc.get("keywords")
    tags = [str(k) for k in keywords if isinstance(k, str)] if isinstance(keywords, list) else []
    homepage = doc.get("homepage")
    if not isinstance(homepage, str):
        website = interface.get("websiteURL")
        homepage = website if isinstance(website, str) else None

    raw_ui_views = _extract_raw_ui_views(doc)

    normalized: dict[str, Any] = {
        "schema_version": 1,
        "id": normalize_plugin_id(raw_name),
        "name": display_name,
        "tagline": tagline,
        "description": description,
        "version": str(doc.get("version") or "1.0.0"),
        "publisher": (
            _extract_author(doc.get("author")) or str(interface.get("developerName") or "")
        ),
        "homepage": homepage,
        "verified": untrusted_verification,
        "category": normalize_category(interface.get("category") or doc.get("category")),
        "tags": tags,
        "kind": "bundle",
        "auth_mode": _infer_bundle_auth_mode(mcp_servers),
        "mcp_servers": mcp_servers,
        "skills": skills,
        "ui_views": raw_ui_views,
        "source_format": "openai",
    }
    return parse_plugin_manifest(
        normalized,
        release_owned=release_owned,
        untrusted_verification=untrusted_verification,
    )
