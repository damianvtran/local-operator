"""Deferred model surface for curated plugin discovery and native plugin setup."""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    AgentToolUpdate,
    ToolContext,
    ToolResult,
)
from local_operator.plugins.manifest import PluginCategory, PluginManifest
from local_operator.tools.builtin import _error, _invalid_arguments, _text

logger = logging.getLogger(__name__)
_NAME = "plugins"
_DEFAULT_CATALOG_LIMIT = 20


class PluginsParams(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    op: Literal["list", "catalog", "install", "connect"]
    plugin: Literal["google-workspace", "microsoft-365"] | None = Field(
        default=None, description="Required for install/connect. Omit for list/catalog."
    )
    add_account: bool = Field(
        default=False,
        description="Connect a different account, only if the owner asks for another one.",
    )
    optional_bundles: list[
        Literal[
            "gmail_send",
            "mail_send",
            "calendar_readonly",
            "calendar",
            "drive",
            "onedrive",
            "sharepoint",
        ]
    ] = Field(
        default_factory=list,
        description="Connect only: opt-in bundles from op=list. Omit for default mail access.",
    )
    query: str | None = Field(
        default=None,
        description="Catalog only: search curated plugins by name, id, publisher, or tag.",
    )
    category: PluginCategory | None = Field(
        default=None,
        description="Catalog only: filter curated plugins by category.",
    )
    featured: bool | None = Field(
        default=None,
        description="Catalog only: filter to featured curated plugins.",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Catalog only: maximum entries to return (default 20, max 50).",
    )


def _browser_on_this_host() -> bool:
    # A loopback OAuth listener is not portable across SSH, mobile, or a
    # desktopless Linux runtime. The turn authority separately checks the
    # authenticated input surface, rather than trusting these env hints alone.
    if any(os.environ.get(name) for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")):
        return False
    if sys.platform.startswith("linux"):
        return bool(
            os.environ.get("WAYLAND_DISPLAY")
            or os.environ.get("DISPLAY", "").startswith((":", "unix:"))
        )
    return sys.platform in {"darwin", "win32"}


async def _open_browser(url: str) -> bool:
    from local_operator.mcp.auth import open_browser_quietly

    # The service supplies only its private /launch URL (no OAuth query data).
    return await open_browser_quietly(url, force_quiet=True)


def _approval_tier(args: dict[str, Any]) -> Literal["read", "write"]:
    return "read" if args.get("op") in ("list", "catalog") else "write"


def _describe_approval(args: dict[str, Any], _cwd: str) -> str:
    try:
        p = PluginsParams.model_validate({key: val for key, val in args.items() if key != "i"})
    except ValidationError:
        return "plugins"
    if p.op == "catalog":
        parts = [_NAME, "catalog"]
        if p.query:
            parts.append(p.query)
        elif p.category:
            parts.append(p.category)
        return " ".join(parts)
    options = [*(["add_account"] if p.add_account else []), *p.optional_bundles]
    return " ".join([_NAME, p.op, p.plugin or "", *options]).strip()


def _installed_catalog_ids(root: Path) -> set[str]:
    """Return curated catalog ids currently installed/enabled on this config root."""
    installed: set[str] = set()
    try:
        from local_operator.plugins.store import PluginStore

        store = PluginStore(root)
        for item in store.list_installed():
            if item.enabled:
                installed.add(item.id)
    except Exception:  # noqa: BLE001 — discovery degrades to empty
        pass
    try:
        from local_operator.plugins.catalog import match_server_to_catalog

        mcp_path = root / "mcp.json"
        if mcp_path.is_file():
            raw = json.loads(mcp_path.read_text(encoding="utf-8"))
            servers = raw.get("mcpServers") if isinstance(raw, dict) else None
            if isinstance(servers, dict):
                for name, cfg in servers.items():
                    if not isinstance(name, str) or not isinstance(cfg, dict):
                        continue
                    if cfg.get("disabled") is True:
                        continue
                    matched = match_server_to_catalog(
                        name=name,
                        url=cfg.get("url") if isinstance(cfg.get("url"), str) else None,
                        command=cfg.get("command") if isinstance(cfg.get("command"), str) else None,
                        args=cfg.get("args") if isinstance(cfg.get("args"), list) else None,
                    )
                    if matched is not None:
                        installed.add(matched.id)
    except Exception:  # noqa: BLE001
        pass
    return installed


def _catalog_setup_hint(plugin: PluginManifest) -> str:
    """Concise, surface-aware setup instruction for a curated catalog entry."""
    if plugin.kind == "builtin" and plugin.id in {"google-workspace", "microsoft-365"}:
        return (
            f"Built-in integration: use plugins(op='connect', plugin='{plugin.id}') after "
            "explicit owner confirmation, or open Settings > Integrations in Desktop."
        )
    if plugin.kind == "mcp" and plugin.mcp is not None:
        spec = plugin.mcp
        if spec.transport in {"http", "sse"} and spec.url:
            if plugin.auth_mode == "mcp_oauth" or spec.oauth:
                return (
                    f"Install from Desktop Settings > Integrations, or run: "
                    f"lop mcp add {spec.server_name} --url {spec.url} --oauth && "
                    f"lop mcp login {spec.server_name}"
                )
            return (
                f"Install from Desktop Settings > Integrations, or run: "
                f"lop mcp add {spec.server_name} --url {spec.url}"
            )
        return (
            f"Install from Desktop Settings > Integrations, or configure "
            f"'{spec.server_name}' in mcp.json (see guide://mcp)."
        )
    return "Install from Desktop Settings > Integrations (see guide://plugins)."


def _result(tool_call_id: str, payload: dict[str, Any]) -> ToolResult:
    # Keep a readable outcome above the machine receipt; structured consumers
    # get exactly the same fields in ToolResult.details.
    body = f"{payload['message']}\n\n{json.dumps(payload, ensure_ascii=False)}"
    if payload["state"] in {"listed", "installed", "connected", "needs_oauth", "in_progress"}:
        return _text(tool_call_id, _NAME, body, details=payload)
    return _error(tool_call_id, _NAME, body, details=payload)


async def _execute(
    tool_call_id: str,
    args: dict[str, Any],
    signal: AbortSignal | None = None,
    on_update: Callable[[AgentToolUpdate], None] | None = None,
    context: ToolContext | None = None,
) -> ToolResult:
    # Unlike the generic tool wrapper, this boundary never echoes input fields,
    # exception text or tracebacks into the model's conversation.
    try:
        p = PluginsParams.model_validate({key: val for key, val in args.items() if key != "i"})
    except ValidationError:
        return _invalid_arguments(
            tool_call_id, _NAME, "Expected a supported plugins operation, plugin and bundle names."
        )
    has_catalog_args = (
        p.query is not None
        or p.category is not None
        or p.featured is not None
        or p.limit is not None
    )
    if (
        (p.op in {"list", "catalog"}) != (p.plugin is None)
        or (p.op != "connect" and (p.add_account or p.optional_bundles))
        or (p.op != "catalog" and has_catalog_args)
    ):
        return _invalid_arguments(
            tool_call_id,
            _NAME,
            "Use list alone, catalog with optional search filters, or install/connect with a "
            "built-in plugin id. Only connect takes account and bundle options.",
        )
    if (
        context is None
        or context.plugin_setup_authority is None
        or context.native_plugin_mount is None
        or not context.memory_config_dir
        or context.job_id
        or context.ancestor_session_ids
        or context.confinement_root
        or context.shell_write_root
    ):
        return _result(
            tool_call_id,
            {
                "state": "not_authorized",
                "message": (
                    "This session cannot set up account plugins. Use a local owner "
                    "conversation; see guide://plugins."
                ),
            },
        )

    try:
        from local_operator.plugins.onboarding import (
            LOCAL_BROWSER_REQUIRED,
            list_native_plugins,
            setup_native_plugin,
        )

        root = Path(context.memory_config_dir)
        if p.op == "catalog":
            from local_operator.plugins.catalog import search_curated_catalog

            limit = p.limit if p.limit is not None else _DEFAULT_CATALOG_LIMIT
            matches = search_curated_catalog(
                query=p.query,
                category=p.category,
                featured=p.featured,
            )
            installed_ids = _installed_catalog_ids(root)
            entries = [
                {
                    "id": plugin.id,
                    "name": plugin.name,
                    "kind": plugin.kind,
                    "category": plugin.category,
                    "description": plugin.tagline or plugin.description,
                    "featured": plugin.featured,
                    "installed": plugin.id in installed_ids,
                    "setup_hint": _catalog_setup_hint(plugin),
                }
                for plugin in matches[:limit]
            ]
            return _result(
                tool_call_id,
                {
                    "state": "listed",
                    "message": (
                        f"Showing {len(entries)} of {len(matches)} curated plugins "
                        "(read-only catalog lookup)."
                    ),
                    "total": len(matches),
                    "plugins": entries,
                },
            )
        if p.op == "list":
            return _result(
                tool_call_id,
                {
                    "state": "listed",
                    "message": "Native plugin status for Gmail and Outlook.",
                    "plugins": list_native_plugins(root, context.native_plugin_mount),
                },
            )
        assert p.plugin is not None
        plugin = p.plugin
        prove_authority = context.plugin_setup_authority
        provider = "Gmail" if plugin == "google-workspace" else "Outlook"

        def refusal() -> ToolResult | None:
            authority = prove_authority(plugin, p.op, p.add_account, tuple(p.optional_bundles))
            if authority == "local_browser_required" or not _browser_on_this_host():
                return _result(
                    tool_call_id,
                    {"state": "unavailable_browser", "message": LOCAL_BROWSER_REQUIRED},
                )
            if authority == "allowed":
                return None
            return _result(
                tool_call_id,
                {
                    "state": "not_authorized",
                    "message": (
                        "No plugin settings were changed and no sign-in was started. When ready, "
                        f"type exactly ‘Connect my {provider}’ for mail, or ‘Install {provider}’ "
                        "to enable without sign-in. Name any extra access in that same request."
                    ),
                },
            )

        if denied := refusal():
            return denied
        if context.await_native_plugin_mcp is not None:
            await context.await_native_plugin_mcp(signal)
            # A newer owner input during deferred startup can supersede the
            # authorization we sampled before the wait.
            if denied := refusal():
                return denied

        async def browser_opened() -> None:
            if context.native_plugin_oauth_waiting is not None:
                try:
                    await context.native_plugin_oauth_waiting(plugin, tool_call_id)
                except Exception:  # noqa: BLE001 — drawing status cannot cost a sign-in
                    logger.debug("Could not show native OAuth notice")

        async def confirm_google_disclosure(requested_bundles: Any) -> str | None:
            from local_operator.harness.approval import (
                GOOGLE_WORKSPACE_CONSENT_GATE,
                ApprovalUnavailableError,
                ask_approval,
            )
            from local_operator.harness.bridge_egress import context_is_latched
            from local_operator.plugins.oauth import build_google_consent_disclosure

            gate = getattr(context, "person_approval", None) or getattr(
                context, "request_approval", None
            )
            if gate is None:
                return (
                    "Google Workspace sign-in requires reviewing and approving the data-access "
                    "disclosure interactively, and no interactive approval gate is available. "
                    "No browser was opened."
                )
            disclosure_text = build_google_consent_disclosure(requested_bundles)
            bridge_latched = context_is_latched(context)
            try:
                # GOOGLE_WORKSPACE_CONSENT_GATE is in _PERSON_ONLY_GATES so --yolo /
                # /approvals auto / approve-all never bypass pre-consent disclosure.
                approved = await ask_approval(
                    gate,
                    GOOGLE_WORKSPACE_CONSENT_GATE,
                    disclosure_text,
                    context.job_id,
                    bridge_latched=bridge_latched,
                )
            except ApprovalUnavailableError as exc:
                return (
                    "Google Workspace sign-in requires interactive approval of the data-access "
                    f"disclosure ({exc.reason}). No browser was opened."
                )
            if not approved:
                return (
                    "Google Workspace data-access disclosure was declined. No browser was opened."
                )
            return None

        receipt = await setup_native_plugin(
            plugin,
            operation=p.op,
            config_root=root,
            inspect_mcp=context.native_plugin_mount,
            open_browser=_open_browser,
            add_account=p.add_account,
            optional_bundles=p.optional_bundles,
            signal=signal,
            on_browser_opened=browser_opened,
            validate_current_owner=lambda: (
                prove_authority(plugin, p.op, p.add_account, tuple(p.optional_bundles)) == "allowed"
            ),
            confirm_disclosure=(
                confirm_google_disclosure if plugin == "google-workspace" else None
            ),
        )
        return _result(tool_call_id, receipt)
    except Exception as exc:  # noqa: BLE001 — do not replay OAuth/config errors
        logger.debug("Native plugin tool failed (%s)", type(exc).__name__)
        return _result(
            tool_call_id,
            {
                "state": "failed",
                "message": "Could not check or finish plugin setup. See guide://plugins.",
            },
        )


def build_plugins_tool(context: ToolContext) -> AgentTool | None:
    if context.plugin_setup_authority is None:
        return None
    return AgentTool(
        name=_NAME,
        label="Plugins",
        description=(
            "Discover curated plugins (op='catalog', read-only) and list, enable or connect the "
            "curated Gmail/Google Workspace and Outlook/Microsoft 365 built-ins. Read "
            "guide://plugins first. Install enables without signing in; connect opens the "
            "operator's local browser if an account is needed. Tell the operator to finish "
            "consent in their browser before calling; never ask for URLs, codes or secrets. "
            "Only for the owner's explicit setup request. No third-party install, reset or reauth."
        ),
        parameters=PluginsParams.model_json_schema(),
        execute=_execute,
        approval_tier="write",
        call_approval_tier=_approval_tier,
        describe_approval=_describe_approval,
        interruptible=True,
    )
