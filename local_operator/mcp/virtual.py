"""In-process ``VirtualMcpServer`` seam for first-party built-in plugins.

Built-in native integrations (Google Workspace, Microsoft 365) mount inside
:class:`~local_operator.mcp.manager.McpManager` through this protocol instead
of spawning subprocesses or inventing a parallel tool-discovery URI scheme.

Why this seam exists:
- **Zero core base tool-surface token cost:** tools sit behind the existing
  lazy ``mcp://`` resource resolver and deferred schema activation, never in
  the request's base ``tools`` array unless explicitly activated.
- **Zero startup overhead:** no subprocess spawn, no socket bind, no 250 ms
  startup gate wait, and works even when the optional ``mcp`` SDK extra is
  absent.
- **Native approval fidelity:** virtual tools supply first-class
  :class:`~local_operator.harness.types.AgentTool` metadata directly
  (``approval_tier``, ``call_approval_tier``, ``describe_approval``,
  ``mcp_annotations``, ``interruptible``) instead of being coerced to the
  untrusted-remote ``exec`` default in ``mcp/tool_bridge.py``.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from local_operator.harness.types import AgentTool

logger = logging.getLogger(__name__)

VirtualServerStatus = Literal["connected", "auth-required", "disconnected"]


@dataclass(frozen=True)
class VirtualMcpToolDescriptor:
    """Lightweight descriptor of a tool published by a :class:`VirtualMcpServer`."""

    raw_name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    approval_tier: Literal["read", "write", "exec"] = "read"
    mcp_annotations: dict[str, Any] | None = None


class VirtualMcpServerConfig(BaseModel):
    """Config-compatible policy view for an in-process virtual MCP server.

    Carries the same filter and delegation knobs as file-backed MCP configs
    (``enabled``, ``enabledTools``, ``disabledTools``, ``preloadTools``,
    ``ownTurnOnly``) so ``McpManager``, ``mcp/resources.py``, and
    ``harness/subagent.py`` treat virtual servers uniformly.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    type: Literal["virtual"] = "virtual"
    enabled: bool | None = None
    enabled_tools: list[str] = Field(default_factory=list, alias="enabledTools")
    disabled_tools: list[str] = Field(default_factory=list, alias="disabledTools")
    preload_tools: bool = Field(default=False, alias="preloadTools")
    own_turn_only: bool = Field(default=False, alias="ownTurnOnly")
    timeout: float | None = None
    url: str = ""
    command: str = ""


@runtime_checkable
class VirtualMcpServer(Protocol):
    """Protocol implemented by in-process native plugin servers."""

    name: str

    def status(self) -> VirtualServerStatus:
        """Return synchronous status without blocking on network I/O."""
        ...

    def build_tools(self, include_intent: bool = True) -> list[AgentTool]:
        """Build native ``AgentTool`` objects preserving full approval metadata.

        Each tool's ``name`` may be either its unprefixed raw tool name (e.g.
        ``"gmail_search"``) or already prefixed with ``mcp__<server>_``.
        :class:`~local_operator.mcp.manager.McpManager` normalizes the raw
        origin name and mints collision-free ``mcp__<server>_<tool>`` names
        without altering approval metadata.
        """
        ...

    def tool_descriptors(self) -> Sequence[VirtualMcpToolDescriptor]:
        """Return lightweight tool metadata for inspection without tool instantiation."""
        ...


VirtualServerProvider = Callable[[Path, Path | None], Sequence[VirtualMcpServer]]

_PROVIDERS_LOCK = threading.RLock()
_PROVIDERS: dict[str, VirtualServerProvider] = {}
_DEFAULT_BUILTIN_PROVIDER_ID = "local-operator-builtins"


def _resolve_default_builtin_servers(
    cwd: Path,
    boundary: Path | None,
) -> Sequence[VirtualMcpServer]:
    """Lazily resolve built-in native plugin servers without top-level plugin imports.

    Imported ONLY when :func:`resolve_virtual_servers` actually runs so
    importing ``cli``, ``session_factory``, or ``mcp`` never pulls
    ``local_operator.plugins.*`` onto the startup import graph.
    """
    from local_operator.plugins.builtins import resolve_builtin_virtual_servers

    return resolve_builtin_virtual_servers(cwd, boundary)


def register_virtual_server_provider(provider_id: str, provider: VirtualServerProvider) -> None:
    """Register a provider that resolves enabled :class:`VirtualMcpServer` instances."""
    key = provider_id.strip()
    if not key:
        raise ValueError("provider_id must be non-empty")
    with _PROVIDERS_LOCK:
        _PROVIDERS[key] = provider


def unregister_virtual_server_provider(provider_id: str) -> None:
    """Remove a previously registered virtual server provider (no-op if absent)."""
    with _PROVIDERS_LOCK:
        _PROVIDERS.pop(provider_id.strip(), None)


def list_virtual_server_providers() -> tuple[str, ...]:
    """Return registered virtual server provider IDs in deterministic order."""
    with _PROVIDERS_LOCK:
        return tuple(sorted(_PROVIDERS))


def resolve_virtual_servers(
    cwd: Path | str,
    *,
    boundary: Path | None = None,
    include_default_builtins: bool = True,
) -> list[VirtualMcpServer]:
    """Collect active :class:`VirtualMcpServer` instances from all registered providers.

    Explicitly registered providers run first (so callers and tests can supply
    overrides by server name); built-in native plugins (Google Workspace,
    Microsoft 365) are resolved lazily afterwards only when enabled or connected.
    Provider failures are isolated and logged so one misbehaving provider
    cannot break MCP discovery for the rest of the session.
    """
    cwd_path = Path(cwd).expanduser()
    with _PROVIDERS_LOCK:
        snapshot = sorted(_PROVIDERS.items(), key=lambda item: item[0])

    if include_default_builtins and _DEFAULT_BUILTIN_PROVIDER_ID not in dict(snapshot):
        snapshot.append((_DEFAULT_BUILTIN_PROVIDER_ID, _resolve_default_builtin_servers))

    resolved: list[VirtualMcpServer] = []
    seen_names: set[str] = set()
    for provider_id, provider in snapshot:
        try:
            servers = provider(cwd_path, boundary)
        except Exception:  # noqa: BLE001 — isolate provider errors from MCP discovery
            logger.debug("Virtual MCP server provider %r failed", provider_id, exc_info=True)
            continue
        for server in servers:
            name = getattr(server, "name", "")
            if not isinstance(name, str) or not name or name in seen_names:
                continue
            seen_names.add(name)
            resolved.append(server)
    return resolved


__all__ = [
    "VirtualMcpServer",
    "VirtualMcpServerConfig",
    "VirtualMcpToolDescriptor",
    "VirtualServerProvider",
    "VirtualServerStatus",
    "list_virtual_server_providers",
    "register_virtual_server_provider",
    "resolve_virtual_servers",
    "unregister_virtual_server_provider",
]
