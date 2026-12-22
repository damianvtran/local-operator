"""MCP server configuration discovery and validation.

Ports the canonical MCP client config semantics
onto local-operator paths:

- Project config: ``<cwd>/.local-operator/mcp.json`` and ``<cwd>/.mcp.json``.
- User config: ``~/.local-operator/mcp.json``.
- Best-effort imports of foreign tool configs: ``~/.claude.json``
  (``mcpServers`` key), ``<cwd>/.claude/.mcp.json``, ``~/.cursor/mcp.json``,
  ``<cwd>/.vscode/mcp.json`` (``mcp.servers`` key), ``~/.codex/config.toml``
  (TOML, ``[mcp_servers.<name>]`` tables; issue #367).

Priority: project > user > imports; later sources NEVER override an earlier
one (first-seen wins at the name level). ``disabledServers`` lists collected
from the local-operator files win over ``enabledServers`` lists, which win
over a per-server ``enabled: false``.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import tomllib
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal, ParamSpec, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from local_operator.atomic_files import is_link
from local_operator.config_writer import config_write_lock
from local_operator.paths import config_dir

logger = logging.getLogger(__name__)

# Server names allow letters, digits, underscore, dash, dot, colon; max 100
# chars (config-writer rule; the colon covers namespaced plugin entries).
SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,100}$")


class MCPAuthConfig(BaseModel):
    """Auth block mirroring the canonical MCP auth config.

    ``apikey`` is accepted for shape parity but not implemented — put API keys
    in stdio ``env`` or remote ``headers`` instead, as ``${NAME}`` references:
    a literal secret in those fields is refused by the desktop writer and is
    never resolved into the transport by anyone else either. The reference is
    substituted at connect time from the credential store (see
    :mod:`local_operator.mcp.secret_refs` and ``docs/mcp.md``).
    """

    model_config = ConfigDict(extra="allow")

    type: Literal["oauth", "apikey"] = "oauth"
    credential_id: str | None = None
    token_url: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    resource: str | None = None


class MCPOAuthConfig(BaseModel):
    """OAuth client knobs mirroring the canonical per-server ``oauth`` block."""

    model_config = ConfigDict(extra="allow")

    client_id: str | None = None
    client_secret: str | None = None
    redirect_uri: str | None = None
    callback_port: int | None = None
    callback_path: str | None = None
    prompt: str | None = None


class MCPStdioServerConfig(BaseModel):
    """A stdio MCP server: spawn ``command`` with ``args``."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    type: Literal["stdio"] = "stdio"
    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    enabled: bool | None = None
    enabled_tools: list[str] = Field(
        default_factory=list,
        alias="enabledTools",
        description=(
            "Optional allowlist of MCP tool names (exact or glob patterns); "
            "empty means all tools."
        ),
    )
    disabled_tools: list[str] = Field(
        default_factory=list,
        alias="disabledTools",
        description=("MCP tool names/patterns to deny; wins over enabledTools."),
    )
    #: Put every tool this server exposes into the model's tool list up front
    #: instead of leaving them to be discovered through ``read mcp://``.
    #:
    #: DEFAULT OFF, and that default is the whole safety of the flag. MCP tools
    #: are lazy on purpose (see ``resources.py``): a server's schemas are a
    #: permanent per-request context tax, and most servers are situational. A
    #: caller opts in only when its workflow names the tools it needs, because
    #: a tool the model cannot see is a tool the model does not use — the
    #: problem this exists to solve. Pair it with ``enabled_tools`` when the
    #: server publishes more than the workflow needs; the two compose, and the
    #: allowlist is applied by the manager BEFORE anything is activated, so a
    #: preloaded server can never expose a tool the allowlist excludes.
    preload_tools: bool = Field(
        default=False,
        alias="preloadTools",
        description=(
            "Expose this server's tools in the model's tool list without a discovery read. "
            "Default false (lazy); opt in only when the run's workflow names its tools."
        ),
    )
    #: Reserve this server's tools for the OWNING session's own turn: a
    #: delegated child neither inherits them (``harness.subagent`` refuses to
    #: carry or re-activate them) nor can execute them (the manager refuses a
    #: call whose ``ToolContext`` carries a ``job_id``). The motivating
    #: consumer is an action surface whose effects ARE the measurement -- an
    #: episode a child could otherwise drive or end. Default off: every
    #: existing server keeps today's inheritance.
    own_turn_only: bool = Field(
        default=False,
        alias="ownTurnOnly",
        description=(
            "Reserve this server's tools for the owning session's own turn: delegated "
            "children neither inherit nor can execute them."
        ),
    )
    timeout: float | None = None  # milliseconds; 0 disables client-side timeout
    auth: MCPAuthConfig | None = None
    oauth: MCPOAuthConfig | None = None


class MCPHttpServerConfig(BaseModel):
    """A Streamable HTTP MCP server."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    type: Literal["http"] = "http"
    url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool | None = None
    enabled_tools: list[str] = Field(
        default_factory=list,
        alias="enabledTools",
        description=(
            "Optional allowlist of MCP tool names (exact or glob patterns); "
            "empty means all tools."
        ),
    )
    disabled_tools: list[str] = Field(
        default_factory=list,
        alias="disabledTools",
        description=("MCP tool names/patterns to deny; wins over enabledTools."),
    )
    #: See ``MCPStdioServerConfig.preload_tools``: default off, opt in when the
    #: workflow names its tools, and ``enabled_tools`` still gates what is
    #: exposed.
    preload_tools: bool = Field(default=False, alias="preloadTools")
    #: See ``MCPStdioServerConfig.own_turn_only``: reserve this server's tools
    #: for the owning session's own turn.
    own_turn_only: bool = Field(default=False, alias="ownTurnOnly")
    timeout: float | None = None
    auth: MCPAuthConfig | None = None
    oauth: MCPOAuthConfig | None = None


class MCPSseServerConfig(BaseModel):
    """A legacy dual-endpoint SSE MCP server (deprecated by the spec, kept for
    compatibility)."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    type: Literal["sse"] = "sse"
    url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool | None = None
    enabled_tools: list[str] = Field(
        default_factory=list,
        alias="enabledTools",
        description=(
            "Optional allowlist of MCP tool names (exact or glob patterns); "
            "empty means all tools."
        ),
    )
    disabled_tools: list[str] = Field(
        default_factory=list,
        alias="disabledTools",
        description=("MCP tool names/patterns to deny; wins over enabledTools."),
    )
    #: See ``MCPStdioServerConfig.preload_tools``: default off, opt in when the
    #: workflow names its tools, and ``enabled_tools`` still gates what is
    #: exposed.
    preload_tools: bool = Field(default=False, alias="preloadTools")
    #: See ``MCPStdioServerConfig.own_turn_only``: reserve this server's tools
    #: for the owning session's own turn.
    own_turn_only: bool = Field(default=False, alias="ownTurnOnly")
    timeout: float | None = None
    auth: MCPAuthConfig | None = None
    oauth: MCPOAuthConfig | None = None


MCPServerConfig = MCPStdioServerConfig | MCPHttpServerConfig | MCPSseServerConfig

# Transport type keyword -> model, for parsing raw dicts.
_TYPE_MODELS: dict[str, type[MCPServerConfig]] = {
    "stdio": MCPStdioServerConfig,
    "http": MCPHttpServerConfig,
    "sse": MCPSseServerConfig,
}


def infer_transport(raw: Mapping[str, Any]) -> str:
    """The transport one raw server entry spells: the ONE inference rule.

    Explicit ``type`` wins; otherwise ``command`` implies stdio and ``url``
    implies http; anything else is stdio (the model's own default). Public
    because the mesh's MCP definition sync (``network/mcpdefs.py``) must read
    the same answer this module validates and writes by — a second copy of the
    rule is exactly how two surfaces come to disagree about what a server is.
    """
    declared = raw.get("type")
    if declared in ("stdio", "http", "sse"):
        return str(declared)
    if raw.get("command"):
        return "stdio"
    if raw.get("url"):
        return "http"
    return "stdio"


def _coerce_server_config(raw: JsonValue) -> MCPServerConfig | None:
    """Parse one raw server entry into a typed config.

    Transport inference via :func:`infer_transport` (explicit ``type`` wins;
    otherwise ``command`` implies stdio, ``url`` implies http). Malformed
    entries return ``None`` (validation reports them separately via
    :func:`validate_server_config`).

    A Codex-imported server keeps its configured per-tool-call budget. Codex
    spells it ``tool_timeout_sec`` (SECONDS) where local-operator spells it
    ``timeout`` (MILLISECONDS), so without this translation ``tomllib`` parses
    the value into the model's ``extra`` bucket and it is dropped: a user who set
    ``tool_timeout_sec = 300`` in ``~/.codex/config.toml`` and runs the same
    server here silently got the default instead, which is the same
    silent-drop shape as a server that fails to import at all (issue #367's
    sibling).

    An explicitly-set ``timeout`` always wins: it is this tool's own unit and
    therefore the more specific statement of intent, and the established
    precedence (env > ``config.timeout`` > default) is unchanged. A value that
    is not a usable number is left alone rather than guessed at -- the existing
    default still applies, and a foreign config we do not own must never be able
    to break discovery.

    NON-POSITIVE FOREIGN VALUES ARE REJECTED, and that asymmetry is deliberate.
    A ``timeout`` of ``0`` means "no client-side bound" in this tool's own
    vocabulary, so honouring a foreign ``tool_timeout_sec = 0`` would let
    ``~/.codex/config.toml`` silently remove the bound on a server -- the
    opposite of what a small, sane default is for, and a value we translate
    cannot carry a meaning we never agreed to. Codex's own schemas give a timeout
    no such "off" meaning, so the only readings available for ``0``/negative
    here are "unset" or "someone's arithmetic", and neither should disable a
    guard. Our own ``timeout = 0`` keeps meaning off, unchanged.
    """
    if not isinstance(raw, dict):
        return None
    data = dict(raw)
    if "timeout" not in data and "tool_timeout_sec" in data:
        seconds = data.get("tool_timeout_sec")
        # ``bool`` is rejected explicitly: it is an ``int`` subclass, so ``True``
        # would otherwise become a 1 s budget -- the tightest possible -- on a
        # quiet typo.
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and seconds > 0:
            data["timeout"] = float(seconds) * 1000.0
    transport = infer_transport(data)
    model = _TYPE_MODELS[transport]
    try:
        return model.model_validate(data)
    except Exception:
        # extra="allow" + defaults make this nearly total; guard anyway.
        return None


#: A candidate-file reader: path -> parsed document, or ``None`` when the file
#: is missing or unparsable. Every reader is best-effort by contract, so a
#: foreign config we do not own can never break discovery of the ones we do.
_ConfigReader = Callable[[Path], "dict[str, Any] | None"]


def _read_json(path: Path) -> dict[str, Any] | None:
    """Best-effort JSON read: missing file or bad JSON yields ``None``."""
    try:
        if not path.is_file():
            return None
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _read_toml(path: Path) -> dict[str, Any] | None:
    """Best-effort TOML read: missing file or bad TOML yields ``None``.

    Codex CLI (``~/.codex/config.toml``) is the one import source that is not
    JSON, so it needs its own reader rather than another ``_read_json`` entry
    (issue #367). The contract is deliberately identical to ``_read_json``'s:
    a config we do not own must never be able to break discovery of the ones
    we do, so every failure mode degrades to "this file contributes nothing".

    User scope means literally ``~/.codex/config.toml``. Codex's own
    ``CODEX_HOME`` override is deliberately NOT consulted: no other candidate
    honours a foreign tool's env var either, and doing it here would make this
    the first such precedent. A user who has relocated their Codex home gets
    no import rather than a wrong one.

    This import is READ-ONLY, permanently and by construction: ``tomllib`` is
    stdlib on the 3.12 floor but exposes ``load``/``loads`` only — it cannot
    emit TOML — and ``tomli_w`` is not a dependency. Writing the file back
    would also lose the comments and formatting of a file another tool owns.
    ``/mcp remove`` therefore refuses a Codex-imported server by name instead
    of pretending it can delete it (see ``_mcp_remove_result`` in the TUI).
    """
    try:
        if not path.is_file():
            return None
        with path.open("rb") as handle:  # tomllib requires binary + UTF-8
            loaded = tomllib.load(handle)
        return loaded if isinstance(loaded, dict) else None
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, RecursionError):
        # ``RecursionError`` has no counterpart in ``_read_json``: ``tomllib``
        # is a recursive-descent parser written in Python, so deeply nested
        # inline tables blow the stack (measured: raises at depth 2000, where
        # the C-implemented ``json.loads`` still parses). Catching it is what
        # keeps this reader's "every failure mode contributes nothing" promise
        # literally true rather than true-in-practice.
        return None


def _string_list(value: JsonValue) -> list[str]:
    """Coerce a JSON value to a list of strings, dropping non-strings."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def server_suppressed(name: str, cfg: Any, *, disabled: set[str], enabled: set[str]) -> bool:
    """Does the enable/disable resolution turn this declaration off?

    THE ONE PREDICATE: ``disabledServers`` beats ``enabledServers``, which beats
    the entry's own ``enabled: false``. It is public because the mesh's MCP
    definition sync (``network/mcpdefs.py``) must decide "does the owner run
    this server" by the same rule the connect path uses — a second spelling is
    how the mirror came to install, on every peer, a server its owner had turned
    off.
    """
    return name in disabled or (cfg.enabled is False and name not in enabled)


def suppressed_server_names(doc: Mapping[str, Any] | None) -> set[str]:
    """Every name ONE local-operator document turns off, by :func:`server_suppressed`.

    The names in its ``disabledServers`` list (declared here or not — the list is
    a name-level tombstone) plus each of its own ``mcpServers`` entries the
    predicate suppresses (``enabled: false`` not rescued by ``enabledServers``).
    Scoped to the one document on purpose: the mesh mirror reads an install's
    user-scope ``mcp.json`` for an explicit root and has no project ``cwd``, so
    folding in another file's lists would make the answer depend on where the
    relay happened to start.
    """
    if not isinstance(doc, Mapping):
        return set()
    disabled = set(_string_list(doc.get("disabledServers")))
    enabled = set(_string_list(doc.get("enabledServers")))
    names = set(disabled)
    for name, raw in _local_operator_servers(dict(doc)).items():
        cfg = _coerce_server_config(raw)
        if cfg is not None and server_suppressed(
            str(name), cfg, disabled=disabled, enabled=enabled
        ):
            names.add(str(name))
    return names


def _local_operator_servers(doc: dict[str, Any]) -> dict[str, Any]:
    """Server entries from a local-operator-shaped file (``mcpServers`` key)."""
    servers = doc.get("mcpServers")
    return servers if isinstance(servers, dict) else {}


def _claude_json_servers(doc: dict[str, Any], root: Path) -> dict[str, Any]:
    """Server entries from ``~/.claude.json`` (global + project scope).

    Claude Code keeps global servers under the top-level ``mcpServers`` key
    and project-scoped servers under ``projects.<absolute-path>.mcpServers``;
    project scope wins within the file. Best-effort: anything not shaped like
    that degrades to just the global key (MCP-18).
    """
    servers = _local_operator_servers(doc)
    projects = doc.get("projects")
    if isinstance(projects, dict):
        node = projects.get(str(root))
        if node is None:
            node = projects.get(str(root.resolve()))
        if isinstance(node, dict):
            scoped = node.get("mcpServers")
            if isinstance(scoped, dict):
                servers = {**servers, **scoped}
    return servers


def _imported_servers(doc: dict[str, Any], key_path: tuple[str, ...] | None) -> dict[str, Any]:
    """Server entries from a foreign tool config.

    ``key_path`` walks nested dicts (``("mcp", "servers")`` for VS Code,
    ``("mcp_servers",)`` for Codex's ``[mcp_servers.<name>]`` tables, which
    ``tomllib`` parses into exactly that nested-dict shape); ``None`` means
    the ``mcpServers`` key at the top level.
    """
    if key_path is None:
        return _local_operator_servers(doc)
    node: JsonValue = doc
    for key in key_path:
        if not isinstance(node, dict):
            return {}
        node = node.get(key)
    return node if isinstance(node, dict) else {}


def validate_server_config(name: str, cfg: MCPServerConfig | dict[str, Any] | None) -> list[str]:
    """Validate one server config, returning human-readable error strings.

    An empty list means the config is usable. Shape problems that prevented
    parsing surface as a single "invalid" error when ``cfg`` is not a model
    instance.
    """
    errors: list[str] = []
    if not SERVER_NAME_RE.match(name or ""):
        errors.append(f"invalid server name {name!r}: must match [A-Za-z0-9_.:-]{{1,100}}")
    if not isinstance(cfg, (MCPStdioServerConfig, MCPHttpServerConfig, MCPSseServerConfig)):
        errors.append(f"server {name!r}: invalid config (expected an object)")
        return errors
    if isinstance(cfg, MCPStdioServerConfig):
        if not cfg.command:
            errors.append(f"server {name!r}: stdio config requires 'command'")
    else:
        if not cfg.url:
            errors.append(f"server {name!r}: {cfg.type} config requires 'url'")
        elif not cfg.url.startswith(("http://", "https://")):
            errors.append(f"server {name!r}: url must be http(s), got {cfg.url!r}")
    if cfg.timeout is not None and cfg.timeout < 0:
        errors.append(f"server {name!r}: timeout must be >= 0")
    if cfg.auth is not None and cfg.auth.type not in ("oauth", "apikey"):
        errors.append(f"server {name!r}: auth.type must be 'oauth' or 'apikey'")
    if cfg.oauth is not None and cfg.oauth.callback_port is not None:
        port = cfg.oauth.callback_port
        if not 1 <= port <= 65535:
            errors.append(f"server {name!r}: oauth.callback_port out of range ({port})")
    return errors


def tool_enabled_by_config(cfg: Any, tool_name: str) -> bool:
    """Whether ``cfg``'s allow/deny lists expose ``tool_name``.

    ``disabledTools`` wins; a non-empty ``enabledTools`` is an allowlist; both
    accept exact names or glob patterns. Lives here, beside the config models it
    reads, so the manager (live tools) and the desktop catalog (last-seen counts
    from the tool cache) apply ONE filter: a count that ignored the deny list
    would advertise tools the session can never call.
    """
    if cfg is None:
        return True
    denied = getattr(cfg, "disabled_tools", []) or []
    if any(fnmatchcase(tool_name, pattern) for pattern in denied):
        return False
    allowed = getattr(cfg, "enabled_tools", []) or []
    return not allowed or any(fnmatchcase(tool_name, pattern) for pattern in allowed)


def server_own_turn_only(cfg: Any) -> bool:
    """Whether ``cfg`` reserves its tools for the owning session's own turn.

    ``None``/unreadable answers ``False`` -- the same "no config says nothing"
    posture :func:`tool_enabled_by_config` keeps -- so the wiring's test doubles,
    which carry the lookup surface, work without a config build. The flag's two
    consequences live at its call sites: a delegated child neither inherits nor
    re-activates such a server (``harness.subagent``), and an execution on
    behalf of a background job is refused (``McpManager._execute_tool_call``).
    """

    return bool(getattr(cfg, "own_turn_only", False))


def _effective_config_dir(config_root: Path | None = None) -> Path:
    """Resolve explicit ``config_root`` when provided, else process ``config_dir()``."""
    return config_root.expanduser() if config_root is not None else config_dir()


def _plugin_bundle_servers(
    root: Path,
    *,
    boundary: Path | None,
    config_root: Path | None = None,
) -> list[tuple[str, MCPServerConfig, str]]:
    """Collect enabled local/Git plugin bundle ``mcpServers`` lazily.

    Fast-paths with zero plugin imports when neither ``plugins.json`` nor a
    local ``plugins/`` folder exists, keeping startup and default configs free
    of plugin module overhead.
    """
    user_root = _effective_config_dir(config_root)
    has_state = (user_root / "plugins.json").is_file()
    has_user_dir = (user_root / "plugins").is_dir()
    has_project_dir = (root / ".local-operator" / "plugins").is_dir()
    if not (has_state or has_user_dir or has_project_dir):
        return []
    try:
        from local_operator.plugins.store import PluginStore

        store = PluginStore(config_root=config_root)
        plugin_configs, plugin_sources = store.enabled_plugin_mcp_servers(
            cwd=root,
            boundary=boundary,
        )
    except Exception:  # noqa: BLE001 — plugin discovery must never break MCP config loading
        logger.debug("Failed to load MCP servers from enabled plugin bundles", exc_info=True)
        return []
    return [(name, cfg, plugin_sources[name]) for name, cfg in plugin_configs.items()]


def load_mcp_server_filters(
    cwd: str | os.PathLike[str],
    *,
    boundary: Path | None = None,
    config_root: Path | None = None,
    declared_names: set[str] | None = None,
) -> tuple[set[str], set[str], dict[str, dict[str, Any]]]:
    """Read ``disabledServers``, ``enabledServers``, and ``virtualServers`` overrides.

    Uses the exact same Local Operator config files and ``boundary`` clipping
    semantics as :func:`load_all_mcp_configs`, so virtual servers honor the
    same enable/disable/tool/ownTurnOnly controls as file-backed servers.
    Optionally collect explicit Local Operator server names, including disabled
    or invalid entries: a native plugin cannot take over that name just because
    the declared server is not connected.
    """
    root = Path(cwd).expanduser()
    world: Path | None = None
    if boundary is not None:
        world = Path(boundary).expanduser().resolve()
        cwd_root = Path(cwd).expanduser().resolve()
        if not (cwd_root == world or cwd_root.is_relative_to(world)):
            raise ValueError(
                f"cwd {cwd_root} is not inside the boundary {world}; a world boundary "
                "only clips discovery that starts inside it"
            )

    project_path = root / ".local-operator" / "mcp.json"
    project_dot_path = root / ".mcp.json"
    user_path = _effective_config_dir(config_root) / "mcp.json"
    paths = [project_path, project_dot_path, user_path]

    if world is not None:
        filtered: list[Path] = []
        for path in paths:
            if path == user_path:
                filtered.append(path)
                continue
            try:
                canonical = path.expanduser().resolve()
            except OSError:
                continue
            if canonical == world or canonical.is_relative_to(world):
                filtered.append(path)
        paths = filtered

    disabled: set[str] = set()
    enabled: set[str] = set()
    virtual_overrides: dict[str, dict[str, Any]] = {}
    for path in paths:
        doc = _read_json(path)
        if doc is None:
            continue
        if declared_names is not None:
            declared_names.update(_local_operator_servers(doc))
        disabled.update(_string_list(doc.get("disabledServers")))
        enabled.update(_string_list(doc.get("enabledServers")))
        raw_virtual = doc.get("virtualServers")
        if isinstance(raw_virtual, dict):
            for name, override in raw_virtual.items():
                if isinstance(name, str) and isinstance(override, dict):
                    # First-seen (project before user) wins per server.
                    virtual_overrides.setdefault(name, dict(override))
    return disabled, enabled, virtual_overrides


def load_all_mcp_configs(
    cwd: str | os.PathLike[str],
    *,
    boundary: Path | None = None,
    config_root: Path | None = None,
    declarations: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, MCPServerConfig], dict[str, str]]:
    """Load every MCP server config visible from ``cwd``.

    Returns ``(configs, sources)`` where ``sources`` maps server name to the
    path of the file that contributed it. Priority order (first source to
    define a name wins; later sources never override):

    1. ``<cwd>/.local-operator/mcp.json``
    2. ``<cwd>/.mcp.json``
    3. ``~/.local-operator/mcp.json``
    4. ``~/.claude.json`` (top-level ``mcpServers`` plus project-scoped
       ``projects.<cwd>.mcpServers``, project scope winning within the file)
    5. ``<cwd>/.claude/.mcp.json``
    6. ``~/.cursor/mcp.json``
    7. ``<cwd>/.vscode/mcp.json`` (``mcp.servers`` key)
    8. ``~/.codex/config.toml`` (TOML, ``[mcp_servers.<name>]`` tables;
       user scope only — Codex project-scoped config is not imported)

    Enable/disable resolution uses lists from the local-operator files
    (project first, then user): ``disabledServers`` wins over
    ``enabledServers``, which wins over a config's own ``enabled: false``.
    A suppressed Local Operator-owned declaration keeps ownership of its name:
    it blocks lower-priority declarations, rather than reconnecting an imported
    copy the operator meant to disable. Suppressed foreign imports are skipped
    so they retain their existing fallback behavior. Higher-priority project
    declarations still win before a user-level disabled declaration is reached.

    ``declarations``, when supplied, also collects ``name -> {source: raw}``
    before validation and suppression. A no-overwrite installer must not
    confuse a disabled or malformed definition with an unused name.

    ``boundary`` is the world boundary a bounded caller validated (the
    benchmark's SDK world — see ``SessionSpec.world_root``). When set, EVERY
    candidate but the isolated config dir's own file must RESOLVE inside the
    boundary — not merely spell a path inside it: the HOME-relative sources
    join only when the world genuinely owns them (a world must not silently
    inherit the controller home's or the operator home's server
    declarations), and the cwd-scoped sources are canonicalized too, so a
    ``<world>/.mcp.json`` symlinked out to a file elsewhere cannot enter as
    "world content" (measured: it did, and its servers connected — see
    ``QA round 1``). The one trusted exemption stays: the config dir's own
    ``mcp.json`` is the explicitly scoped controller source the episode's
    action declaration lives in (see ``evaluation.session_arm``). ``None``
    is every ordinary call, unchanged.
    """
    root = Path(cwd).expanduser()
    home = Path.home()
    world: Path | None = None
    if boundary is not None:
        world = Path(boundary).expanduser().resolve()
        cwd_root = Path(cwd).expanduser().resolve()
        if not (cwd_root == world or cwd_root.is_relative_to(world)):
            raise ValueError(
                f"cwd {cwd_root} is not inside the boundary {world}; a world boundary "
                "only clips discovery that starts inside it"
            )

    project_path = root / ".local-operator" / "mcp.json"
    project_dot_path = root / ".mcp.json"
    # Same resolver as the writer, or a sandboxed write is invisible to the
    # read that follows it.
    user_path = _effective_config_dir(config_root) / "mcp.json"

    disabled: set[str] = set()
    enabled: set[str] = set()

    # (path, reader, key_path into doc for the servers dict) in priority
    # order. The reader travels WITH the candidate so a non-JSON source is
    # just another row here: the enable/disable lists, the two-pass
    # suppression resolution and the ``sources`` provenance map below all stay
    # format-agnostic instead of growing a parallel loop per file format.
    candidates: list[tuple[Path, _ConfigReader, tuple[str, ...] | None]] = [
        (project_path, _read_json, None),
        (project_dot_path, _read_json, None),
        (user_path, _read_json, None),
        (home / ".claude.json", _read_json, None),
        (root / ".claude" / ".mcp.json", _read_json, None),
        (home / ".cursor" / "mcp.json", _read_json, None),
        (root / ".vscode" / "mcp.json", _read_json, ("mcp", "servers")),
        # Codex CLI is APPENDED LAST on purpose (issue #367): first-seen-wins
        # makes position observable whenever two tools define the same server
        # name, and last is the only position that guarantees Codex can never
        # override local-operator's own files OR any of the other imports.
        # User scope only; Codex project-scoped config is out of scope here.
        (home / ".codex" / "config.toml", _read_toml, ("mcp_servers",)),
    ]

    if world is not None:
        # ONE canonical-containment pass for every candidate but the isolated
        # config dir's own file. ``resolve`` is the load-bearing call for the
        # cwd-scoped rows: their SPELLING is always inside the world, but a
        # symlinked file resolves outside it, and that was the measured hole
        # — ``<world>/.mcp.json -> <outer>.json`` entered as world content and
        # its servers were connected and catalogued to the model (QA round 1,
        # Q2). A nonexistent candidate resolves to its normalized path and is
        # kept (its read yields ``None``); the home-relative rows keep the
        # pre-existing join-only-if-inside semantics, which this predicate
        # states in canonical form.

        def _in_world(path: Path) -> bool:
            try:
                canonical = path.expanduser().resolve()
            except OSError:
                return False
            return canonical == world or canonical.is_relative_to(world)

        candidates = [row for row in candidates if row[0] == user_path or _in_world(row[0])]

    claude_path = home / ".claude.json"
    # First pass: collect every candidate per name (priority order) and the
    # enable/disable lists. Suppression is evaluated in a SECOND pass over the
    # full candidate lists: collapsing first-seen-wins before suppression
    # (the old shape) let a project entry with ``enabled: false`` claim the
    # name slot, block the user-level entry of the same name, and then get
    # deleted — leaving the server absent instead of falling back.
    per_name: dict[str, list[tuple[MCPServerConfig, str]]] = {}
    plugin_merged = False
    for path, reader, key_path in candidates:
        doc = reader(path)
        if doc is not None:
            # Local-operator files contribute enable/disable lists.
            if key_path is None and (path in (project_path, project_dot_path, user_path)):
                disabled.update(_string_list(doc.get("disabledServers")))
                enabled.update(_string_list(doc.get("enabledServers")))
            if path == claude_path:
                server_entries = _claude_json_servers(doc, root)
            else:
                server_entries = _imported_servers(doc, key_path)
            for name, raw in server_entries.items():
                if declarations is not None:
                    declarations.setdefault(name, {})[str(path)] = raw
                cfg = _coerce_server_config(raw)
                if cfg is None:
                    continue  # unparsable entry; validation flags it if referenced
                per_name.setdefault(name, []).append((cfg, str(path)))
        # Merge enabled local/Git plugin bundle mcpServers immediately after
        # user mcp.json and before foreign read-only configs (Claude, Cursor,
        # VS Code, Codex) so user declarations beat plugins and plugins beat
        # passive foreign imports.
        if path == user_path and not plugin_merged:
            plugin_merged = True
            for pname, pcfg, psource in _plugin_bundle_servers(
                root, boundary=boundary, config_root=config_root
            ):
                per_name.setdefault(pname, []).append((pcfg, psource))

    if not plugin_merged:
        for pname, pcfg, psource in _plugin_bundle_servers(
            root, boundary=boundary, config_root=config_root
        ):
            per_name.setdefault(pname, []).append((pcfg, psource))

    # Resolution: denylist beats allowlist beats ``enabled: false``. An owned
    # disabled entry is a name-level tombstone, not an invitation to reconnect
    # the same name from another tool. Apply it only when reached in priority
    # order: a user tombstone must not veto an earlier project declaration.
    # Foreign imports retain skip-and-fallback semantics for compatibility.
    owned_sources = {str(project_path), str(project_dot_path), str(user_path)}
    configs: dict[str, MCPServerConfig] = {}
    sources: dict[str, str] = {}
    for name, entries in per_name.items():
        for cfg, source in entries:
            if server_suppressed(name, cfg, disabled=disabled, enabled=enabled):
                if source in owned_sources:
                    break
                continue
            configs[name] = cfg
            sources[name] = source
            break

    return configs, sources


# ---------------------------------------------------------------------------
# CLI helpers (`mcp list|add|remove`)
# ---------------------------------------------------------------------------


def _write_json_atomic(path: Path, doc: dict[str, Any]) -> None:
    """Write JSON with a stable two-space indent, atomically (MCP-15).

    Temp file in the target directory + ``os.replace``: readers never see a
    half-written mcp.json (a crash mid-write used to truncate the config).
    """
    _write_bytes_atomic(path, _json_payload(doc))


def _json_payload(doc: dict[str, Any]) -> bytes:
    """The exact bytes :func:`_write_json_atomic` puts on disk for ``doc``."""
    return (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    """Temp file + ``os.replace``, for a payload that is already final bytes.

    Split out of :func:`_write_json_atomic` so a rollback can put a file's
    ORIGINAL bytes back rather than a re-serialisation of them. That makes it
    the ONE destructive call site behind every mcp.json write in this module:
    :func:`_write_json_atomic` (add, OAuth set, remove, and the unbind fallback),
    the ``add_key`` header bind, and the rollback of a refused bind. Every caller
    passes the scope file :func:`_scope_path` resolved, and ``os.replace`` here
    lands on that FILE — the temp is its sibling — so no path through this
    function removes, renames or replaces a session DIRECTORY
    (``tests/unit/session/test_no_session_deletion.py`` carries the allow-list
    row and this reason; a caller with any other path is outside it).
    """
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_name)
        raise


def _local_operator_file_paths(cwd: str | os.PathLike[str]) -> list[Path]:
    """Project then user local-operator mcp.json paths (for list reads)."""
    root = Path(cwd).expanduser()
    return [
        root / ".local-operator" / "mcp.json",
        root / ".mcp.json",
        config_dir() / "mcp.json",
    ]


def read_disabled_servers(cwd: str | os.PathLike[str]) -> list[str]:
    """``disabledServers`` lists from project then user local-operator files."""
    names: list[str] = []
    for path in _local_operator_file_paths(cwd):
        doc = _read_json(path)
        if doc is not None:
            names.extend(_string_list(doc.get("disabledServers")))
    return names


def read_enabled_servers(cwd: str | os.PathLike[str]) -> list[str]:
    """``enabledServers`` lists from project then user local-operator files."""
    names: list[str] = []
    for path in _local_operator_file_paths(cwd):
        doc = _read_json(path)
        if doc is not None:
            names.extend(_string_list(doc.get("enabledServers")))
    return names


def list_effective_servers(cwd: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """Merged, enable/disable-resolved configs as plain dicts (for ``mcp list``)."""
    configs, _sources = load_all_mcp_configs(cwd)
    return {name: cfg.model_dump(exclude_none=True) for name, cfg in configs.items()}


def write_scope_document(
    path: Path, doc: dict[str, Any], *, savepoint: _McpScopeSavepoint | None = None
) -> None:
    """Publish one scope file atomically, at this module's ONE write discipline.

    Public seam for a caller that mutates a scope document as a WHOLE (the
    mesh's sync re-writes the merged servers map in one pass): it must go
    through the same staging discipline every CLI writer uses, and a second
    ``tempfile``+``os.replace`` implementation beside this one would be a
    second write path to keep correct.
    """
    if savepoint is None:
        _write_json_atomic(path, doc)
    else:
        savepoint.publish(path, doc)


def _scope_path(
    cwd: str | os.PathLike[str] | None,
    scope: str,
    *,
    config_root: Path | None = None,
) -> Path:
    """Resolve the mcp.json path a CLI write targets.

    The user scope goes through ``config_dir()``, NOT a bare ``Path.home()``:
    that is the one resolver that honours ``LOCAL_OPERATOR_CONFIG_DIR``, and
    every other writer in the tree (``mcp/auth.py``'s lock files, the wake
    store, the session registry) already reads it. A raw home path here meant
    a test or an agent probe with an isolated config dir still wrote the
    DEVELOPER'S real ``~/.local-operator/mcp.json`` — the same "a sandbox
    reaches the real machine" class as the LaunchAgent write and the desktop
    notifications, and it removed a real server from a real config during
    round 5.
    """
    if scope == "project":
        root = Path(cwd if cwd is not None else ".").expanduser()
        return root / ".local-operator" / "mcp.json"
    return _effective_config_dir(config_root) / "mcp.json"


def project_scope_available(
    cwd: str | os.PathLike[str] | None,
    *,
    config_root: Path | None = None,
) -> bool:
    """Whether ``cwd`` has a project scope DISTINCT from the global one.

    False when ``<cwd>/.local-operator/mcp.json`` is the very file
    ``config_dir()/mcp.json`` names — which is the DEFAULT case, not an exotic
    one: the desktop app's default conversation folder is ``~``, and
    ``~/.local-operator/mcp.json`` is both. Before this existed the settings
    page offered "This project" there, wrote the global file under that
    label, and then listed every global server as a project one.

    Compared on resolved paths for the reasons :func:`owned_scope_for_source`
    gives (symlinked homes, ``/private/var``). An unresolvable path answers
    ``False``: "no separate project scope" is the answer that cannot write a
    file the user did not mean.
    """
    try:
        project = _scope_path(cwd, "project", config_root=config_root).expanduser().resolve()
        return project != _scope_path(cwd, "global", config_root=config_root).expanduser().resolve()
    except OSError:
        return False


class MCPConfigWriteError(Exception):
    """One refused config write, carrying every reason it was refused.

    The writers below have TWO callers with incompatible output channels: the
    CLI prints to stderr and answers in exit codes, while the TUI runs inside a
    Textual screen where any ``print`` lands on the terminal *underneath* the
    frame and corrupts the display. Raising is what lets one implementation
    serve both — each caller phrases the failure in its own vocabulary at its
    own boundary.

    ``errors`` is a LIST because validation reports every problem at once and
    the CLI has always printed one ``error:`` line per problem; collapsing them
    into a single string here would change CLI output that users and scripts
    read. ``str(exc)`` joins them for callers (the TUI) that render one line.
    """

    def __init__(self, errors: list[str], code: str = "write_failed") -> None:
        super().__init__("; ".join(errors))
        self.errors = list(errors)
        #: A bounded refusal category for machine callers (the desktop routes).
        #: The ``errors`` text can quote paths and config values, so a caller
        #: that crosses a process or HTTP boundary sends THIS, never the text.
        #: One of ``write_failed`` | ``exists`` | ``invalid_config`` |
        #: ``unknown_server`` | ``project_scope_unavailable``.
        self.code = code


def owned_scope_for_source(
    source: str | os.PathLike[str] | None,
    cwd: str | os.PathLike[str] | None = None,
) -> str | None:
    """The write scope whose file is ``source``, or ``None`` when unowned.

    ``load_all_mcp_configs`` merges eight sources but :func:`_scope_path` only
    ever writes two of them, so "where did this server come from" and "can we
    edit it here" are different questions. Callers that MUTATE a server (the
    TUI's ``/mcp remove``) must ask this one: removing an entry defined by
    ``~/.claude.json`` or ``<cwd>/.mcp.json`` would either fail or, worse,
    write a local-operator file that silently shadows a foreign config the user
    still maintains elsewhere.

    Comparison is on RESOLVED paths, never on strings: ``sources`` records the
    path as constructed, so a symlinked home, a ``/private/var`` vs ``/var``
    prefix on macOS, or a relative ``cwd`` would each defeat a string compare
    and turn an owned file into a refusal.
    """
    if source is None:
        return None
    try:
        resolved = Path(source).expanduser().resolve()
        # When the two scopes name ONE file (cwd == home, the desktop default),
        # that file is the global one: asking "project" first there reported
        # every global server as a project server and routed a remove through
        # the wrong label. See :func:`project_scope_available`.
        order = ("project", "global") if project_scope_available(cwd) else ("global",)
        for scope in order:
            if _scope_path(cwd, scope).expanduser().resolve() == resolved:
                return scope
    except OSError:
        # An unresolvable path cannot be proven ours, and "not ours" is the
        # safe answer for a question that gates a delete.
        return None
    return None


def _refuse_collapsed_project_scope(
    scope: str,
    cwd: str | os.PathLike[str] | None,
    *,
    config_root: Path | None = None,
) -> None:
    """Refuse a PROJECT write where the project file is the global file.

    Silently writing the global file under a "project" label is how a user
    who chose "only this folder" got a server in every conversation. The
    refusal names the fact; the caller decides whether to offer global.
    """
    if scope == "project" and not project_scope_available(cwd, config_root=config_root):
        raise MCPConfigWriteError(
            [
                f"{cwd} has no separate project scope: its project mcp.json is the "
                "global one; use the global scope"
            ],
            "project_scope_unavailable",
        )


def _drop_from_disabled_servers(doc: dict[str, Any], name: str) -> None:
    """Remove ``name`` from ``disabledServers`` so reinstalls are not shadowed."""
    if "disabledServers" not in doc:
        return
    remaining = [item for item in _string_list(doc.get("disabledServers")) if item != name]
    if remaining:
        doc["disabledServers"] = remaining
    else:
        doc.pop("disabledServers", None)


@contextmanager
def mcp_config_write_transaction(config_root: Path | None = None) -> Iterator[None]:
    """Share a profile's lock across the workspace collision check and MCP writes.

    Lock the profile, not the destination file: a global install checks project
    names too, and a direct CLI add in either scope must not race that check.
    """
    try:
        with config_write_lock(_effective_config_dir(config_root)):
            yield
    except OSError as exc:
        raise MCPConfigWriteError([str(exc)]) from exc


@dataclass
class _McpScopeSavepoint:
    path: Path
    before: bytes | None = None
    published: bytes | None = None

    def publish(self, path: Path, doc: dict[str, Any]) -> None:
        if path != self.path or is_link(path):
            raise MCPConfigWriteError(["refusing a write outside the selected MCP scope"])
        if self.published is None:
            try:
                self.before = path.read_bytes()
            except FileNotFoundError:
                self.before = None
        payload = _json_payload(doc)
        _write_bytes_atomic(path, payload)
        # An atomic publish that refuses has not dirtied the scope. In
        # particular, never restore an old snapshot on a no-write `exists`.
        self.published = payload

    def restore(self) -> None:
        if self.published is None:
            return
        path = self.path
        try:
            # External editors don't take our lock. Don't replace their newer
            # bytes (or remove a new file or link) to compensate our write.
            if is_link(path) or path.read_bytes() != self.published:
                raise OSError("file changed after publication")
            if self.before is None:
                path.unlink()
            else:
                _write_bytes_atomic(path, self.before)
        except OSError as exc:
            raise MCPConfigWriteError(
                [f"MCP config rollback failed for {path}: {exc}"], "rollback_failed"
            ) from exc


@contextmanager
def mcp_scope_savepoint(
    cwd: str | os.PathLike[str] | None, scope: str, *, config_root: Path | None = None
) -> Iterator[_McpScopeSavepoint]:
    """Serialize a scope mutation and restore exact bytes if a later local write refuses.

    Use the ordinary writers with the yielded savepoint; only successful writes
    are undone. The saved state is bounded to the one scope file, not a journal.
    """
    with mcp_config_write_transaction(config_root):
        _refuse_collapsed_project_scope(scope, cwd, config_root=config_root)
        path = _scope_path(cwd, scope, config_root=config_root)
        if is_link(path):
            raise MCPConfigWriteError([f"refusing to replace linked MCP config {path}"])
        savepoint = _McpScopeSavepoint(path)
        try:
            yield savepoint
        except BaseException:
            savepoint.restore()
            raise


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _serialized_mcp_write(function: Callable[_P, _T]) -> Callable[_P, _T]:
    @functools.wraps(function)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        # Every decorated writer that accepts a root declares it keyword-only.
        root = cast(Path | None, kwargs.get("config_root"))
        with mcp_config_write_transaction(root):
            return function(*args, **kwargs)

    return wrapped


@_serialized_mcp_write
def add_server(
    name: str,
    *,
    command: str | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    url: str | None = None,
    headers: dict[str, str] | None = None,
    oauth: bool = False,
    auth_type: Literal["apikey"] | None = None,
    transport: Literal["http", "sse"] | None = None,
    scope: str = "global",
    cwd: str | os.PathLike[str] | None = None,
    config_root: Path | None = None,
    savepoint: _McpScopeSavepoint | None = None,
) -> Path:
    """Add one server to the scoped mcp.json (``mcp add``).

    ``oauth=True`` writes the canonical remote auth block used by the SDK's
    dynamic client-registration flow (supported for both ``http`` and ``sse``
    transports). It is rejected for stdio because that transport owns
    authentication inside its child process. ``auth_type='apikey'`` explicitly
    rules OAuth out; the credential still comes from a header secret reference.

    Returns the path written, so a caller can NAME the file in its receipt —
    scope is otherwise an invisible default and "added" gives the user no way
    to tell which of the two config files just changed. Raises
    :class:`MCPConfigWriteError` on any refusal.
    """
    if command and url:
        raise MCPConfigWriteError(["pass either command (stdio) or url (http), not both"])
    if not command and not url:
        raise MCPConfigWriteError(["a server needs a command (stdio) or a url (http)"])
    if oauth and not url:
        raise MCPConfigWriteError(["OAuth is supported only for remote HTTP/SSE servers"])
    if auth_type is not None and (oauth or not url):
        raise MCPConfigWriteError(["an explicit API key requires a non-OAuth remote server"])
    if transport is not None and command:
        raise MCPConfigWriteError(["transport override is supported only for remote URL servers"])

    raw: dict[str, Any]
    if command:
        raw = {"type": "stdio", "command": command}
        if args:
            raw["args"] = args
        if env:
            raw["env"] = env
    else:
        remote_type = transport or "http"
        raw = {"type": remote_type, "url": url}
        if headers:
            raw["headers"] = headers
        if oauth or auth_type is not None:
            raw["auth"] = {"type": "oauth" if oauth else auth_type}

    cfg = _coerce_server_config(raw)
    errors = validate_server_config(name, cfg)
    if errors:
        raise MCPConfigWriteError(errors, "invalid_config")
    _refuse_collapsed_project_scope(scope, cwd, config_root=config_root)

    path = _scope_path(cwd, scope, config_root=config_root)
    doc = _read_json(path)
    if doc is None:
        if path.exists() or is_link(path):
            raise MCPConfigWriteError([f"{path} is not valid JSON"], "invalid_config")
        doc = {}
    servers = doc.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise MCPConfigWriteError([f"{path} has an invalid mcpServers map"], "invalid_config")
    if name in servers:
        raise MCPConfigWriteError([f"server {name!r} already exists in {path}"], "exists")
    servers[name] = raw
    # Re-adding a server that was previously disabled must come back enabled.
    _drop_from_disabled_servers(doc, name)
    try:
        write_scope_document(path, doc, savepoint=savepoint)
    except OSError as exc:
        raise MCPConfigWriteError([f"could not write {path}: {exc}"]) from exc
    return path


def set_http_oauth_server(
    name: str,
    url: str,
    *,
    scope: str = "global",
    cwd: str | os.PathLike[str] | None = None,
) -> int:
    """Atomically create or replace one scoped OAuth HTTP server.

    Provider setup is intentionally idempotent: a same-name non-OAuth entry
    must be repaired rather than reported as configured or rejected as a
    duplicate. Imported and higher-priority configs remain outside this
    mutation boundary; callers must first ensure this scope is effective.
    """
    import sys

    raw: dict[str, Any] = {
        "type": "http",
        "url": url,
        "auth": {"type": "oauth"},
    }
    errors = validate_server_config(name, _coerce_server_config(raw))
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1

    path = _scope_path(cwd, scope)
    try:
        with mcp_config_write_transaction():
            doc = _read_json(path) or {}
            servers = doc.setdefault("mcpServers", {})
            if not isinstance(servers, dict):
                servers = {}
                doc["mcpServers"] = servers
            servers[name] = raw
            _write_json_atomic(path, doc)
    except MCPConfigWriteError as exc:
        print(f"error: could not write {path}: {exc}", file=sys.stderr)
        return 1
    return 0


#: A header name a key may be bound into: an RFC 9110 token. Bounded so the
#: name cannot smuggle a second header or a value into the config.
HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,128}$")

#: The ``${ID}`` form the resolver publishes (``secret_refs._NAME_RE``). An id
#: outside it would be stored but never published as a reference, leaving the
#: row asking for a key it already holds.
SECRET_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")

#: Headers the transport owns. A key bound here would either be overwritten by
#: the transport or break the protocol, so the write is refused instead.
TRANSPORT_OWNED_HEADERS = frozenset(
    {
        "accept",
        "connection",
        "content-length",
        "content-type",
        "host",
        "mcp-protocol-version",
        "mcp-session-id",
        "transfer-encoding",
    }
)


@dataclass(frozen=True)
class HeaderBinding:
    """What :func:`bind_header_secret` changed, so it can be put back EXACTLY.

    ``before_bytes`` is the file's bytes before the bind and ``after_bytes`` the bytes
    the bind wrote. A rollback that re-serialised the parsed document instead
    left a refused ``add_key`` reindenting a hand-formatted file and adding a
    final newline it never had (QA round 3, Q-2); holding both lets the undo
    restore the original bytes, and only while the file is still what we wrote.

    The edit's IDENTITY travels with it — ``name`` and ``header`` — rather than
    being handed to the undo beside the binding: the pair already is the edit,
    and a caller that paired one binding with another server's name would have
    the fallback branch in :func:`unbind_header_secret` remove a header this bind
    never wrote (review round 4, R4-n1).
    """

    name: str
    header: str
    scope: str
    path: Path
    before_bytes: bytes
    after_bytes: bytes


@_serialized_mcp_write
def bind_header_secret(
    name: str,
    header: str,
    secret_id: str,
    *,
    cwd: str | os.PathLike[str] | None = None,
) -> HeaderBinding:
    """Bind ``headers[header] = "${secret_id}"`` on a remote server we own.

    The config half of the desktop's ``add_key`` action: a remote server that
    answered 401 with no OAuth discovery, and declares no ``${ID}``, has no
    reference for a key to fill, so one is added here and the value goes to the
    encrypted store separately (only a reference ever enters config). Writes
    ONLY the scope file that already defines the effective server, and never
    replaces an existing header: a header the user wrote is theirs, and the way
    to change a referenced value is ``set_key``. Returns the
    :class:`HeaderBinding` a rollback needs. Raises
    :class:`MCPConfigWriteError` (``unknown_server``, ``not_owned``,
    ``invalid_config`` or ``write_failed``).

    Whether the server is one ``add_key`` applies to at all is the CALLER's
    question (``catalog.offers_add_key``): it needs the grant store and the
    challenge ledger, which this config layer does not read.
    """
    root = cwd if cwd is not None else "."
    if not HEADER_NAME_RE.match(header) or header.lower() in TRANSPORT_OWNED_HEADERS:
        raise MCPConfigWriteError([f"header {header!r} cannot carry a key"], "invalid_config")
    if not SECRET_ID_RE.match(secret_id):
        raise MCPConfigWriteError(
            [f"key id {secret_id!r} is not a reference name"], "invalid_config"
        )
    configs, sources = load_all_mcp_configs(root)
    cfg = configs.get(name)
    if cfg is None:
        raise MCPConfigWriteError([f"server {name!r} not found"], "unknown_server")
    if not getattr(cfg, "url", None):
        raise MCPConfigWriteError([f"server {name!r} has no headers"], "invalid_config")
    scope = owned_scope_for_source(sources.get(name), root)
    if scope is None:
        raise MCPConfigWriteError([f"server {name!r} is not ours to edit"], "not_owned")
    path = _scope_path(root, scope)
    # ONE read, as bytes: the same bytes are parsed here and kept for the
    # rollback, so the undo restores exactly what this edit replaced.
    original = b""
    try:
        original = path.read_bytes()
        loaded = json.loads(original.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        # Unreadable or unparseable: every branch below refuses, so the empty
        # placeholder never reaches a binding (it only keeps the name bound for
        # the type checker).
        loaded = None
    doc = loaded if isinstance(loaded, dict) else None
    servers = doc.get("mcpServers") if doc is not None else None
    raw = servers.get(name) if isinstance(servers, dict) else None
    if doc is None or not isinstance(raw, dict):
        raise MCPConfigWriteError([f"server {name!r} not found in {path}"], "unknown_server")
    headers = raw.get("headers")
    if headers is None:
        headers = {}
    if not isinstance(headers, dict) or any(str(key).lower() == header.lower() for key in headers):
        raise MCPConfigWriteError([f"server {name!r} already sets {header!r}"], "invalid_config")
    headers[header] = f"${{{secret_id}}}"
    raw["headers"] = headers
    written = _json_payload(doc)
    try:
        _write_bytes_atomic(path, written)
    except OSError as exc:
        raise MCPConfigWriteError([f"could not write {path}: {exc}"]) from exc
    return HeaderBinding(
        name=name, header=header, scope=scope, path=path, before_bytes=original, after_bytes=written
    )


@_serialized_mcp_write
def unbind_header_secret(binding: HeaderBinding) -> None:
    """Undo :func:`bind_header_secret` when the value could not be stored.

    While the file is still byte-for-byte what the bind wrote, its ORIGINAL
    bytes go back, so a refused ``add_key`` leaves the file identical. If
    anything else edited it in between, only our header is removed, and only
    while it still holds a bare ``${ID}`` reference, so a concurrent hand edit
    is never thrown away.

    The name and header come from ``binding`` and not from the caller: the
    binding is the record of what was written, and the two cannot disagree
    (review round 4, R4-n1).
    """
    name, header = binding.name, binding.header
    path = binding.path
    try:
        current = path.read_bytes()
    except OSError:
        current = None
    if current == binding.after_bytes:
        try:
            _write_bytes_atomic(path, binding.before_bytes)
        except OSError as exc:
            raise MCPConfigWriteError([f"could not write {path}: {exc}"]) from exc
        return
    doc = _read_json(path)
    servers = doc.get("mcpServers") if doc is not None else None
    raw = servers.get(name) if isinstance(servers, dict) else None
    if doc is None or not isinstance(raw, dict):
        return
    headers = raw.get("headers")
    value = headers.get(header) if isinstance(headers, dict) else None
    if not isinstance(headers, dict) or not isinstance(value, str):
        return
    if not re.fullmatch(r"\$\{[^}]+\}", value):
        return
    del headers[header]
    if not headers:
        del raw["headers"]
    try:
        _write_json_atomic(path, doc)
    except OSError as exc:
        raise MCPConfigWriteError([f"could not write {path}: {exc}"]) from exc


@_serialized_mcp_write
def remove_server(
    name: str,
    *,
    scope: str = "global",
    cwd: str | os.PathLike[str] | None = None,
    config_root: Path | None = None,
    savepoint: _McpScopeSavepoint | None = None,
) -> Path:
    """Remove one server from the scoped mcp.json (``mcp remove``).

    Returns the path written, for the same receipt reason as :func:`add_server`
    ("removed from WHICH file" is the fact a user needs when two scopes can
    define the same name). Raises :class:`MCPConfigWriteError` when the name is
    not present in that scope, or when the write fails.
    """
    _refuse_collapsed_project_scope(scope, cwd, config_root=config_root)
    path = _scope_path(cwd, scope, config_root=config_root)
    doc = _read_json(path)
    servers = doc.get("mcpServers") if doc is not None else None
    if doc is None or not isinstance(servers, dict) or name not in servers:
        raise MCPConfigWriteError([f"server {name!r} not found in {path}"], "unknown_server")
    del servers[name]
    _drop_from_disabled_servers(doc, name)
    try:
        write_scope_document(path, doc, savepoint=savepoint)
    except OSError as exc:
        raise MCPConfigWriteError([f"could not write {path}: {exc}"]) from exc
    return path


@_serialized_mcp_write
def set_server_enabled(
    name: str,
    enabled: bool,
    *,
    scope: str = "global",
    cwd: str | os.PathLike[str] | None = None,
    config_root: Path | None = None,
) -> Path:
    """Enable or disable one server in the scoped ``mcp.json`` atomically.

    Updates the server's ``enabled`` flag when present in ``mcpServers``, and
    reconciles ``disabledServers`` so toggling an installed server on/off
    immediately takes effect under :func:`load_all_mcp_configs`. Refuses to
    overwrite an existing corrupt/unparseable JSON file.
    """
    if not SERVER_NAME_RE.fullmatch(name):
        raise MCPConfigWriteError([f"invalid server name {name!r}"], "invalid_config")
    _refuse_collapsed_project_scope(scope, cwd, config_root=config_root)
    path = _scope_path(cwd, scope, config_root=config_root)
    if path.exists():
        loaded = _read_json(path)
        if loaded is None:
            raise MCPConfigWriteError([f"{path} is not valid JSON"], "invalid_config")
        doc = loaded
    else:
        doc = {}
    servers = doc.get("mcpServers")
    if isinstance(servers, dict) and name in servers and isinstance(servers[name], dict):
        if enabled:
            servers[name].pop("enabled", None)
        else:
            servers[name]["enabled"] = False

    disabled = [item for item in _string_list(doc.get("disabledServers")) if item != name]
    if not enabled:
        disabled.append(name)
    if disabled:
        doc["disabledServers"] = disabled
    else:
        doc.pop("disabledServers", None)

    try:
        _write_json_atomic(path, doc)
    except OSError as exc:
        raise MCPConfigWriteError([f"could not write {path}: {exc}"]) from exc
    return path
