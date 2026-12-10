"""Deferred model surface for the two curated native plugin installs."""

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
from local_operator.tools.builtin import _error, _invalid_arguments, _text

logger = logging.getLogger(__name__)
_NAME = "plugins"


class PluginsParams(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    op: Literal["list", "install", "connect"]
    plugin: Literal["google-workspace", "microsoft-365"] | None = Field(
        default=None, description="Required for install/connect. Omit for list."
    )
    add_account: bool = Field(
        default=False,
        description="Connect a different account, only if the owner asks for another one.",
    )
    optional_bundles: list[
        Literal["gmail_send", "mail_send", "calendar", "drive", "onedrive", "sharepoint"]
    ] = Field(
        default_factory=list,
        description="Connect only: opt-in bundles from op=list. Omit for default mail access.",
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
    return "read" if args.get("op") == "list" else "write"


def _describe_approval(args: dict[str, Any], _cwd: str) -> str:
    try:
        p = PluginsParams.model_validate({key: val for key, val in args.items() if key != "i"})
    except ValidationError:
        return "plugins"
    options = [*(["add_account"] if p.add_account else []), *p.optional_bundles]
    return " ".join([_NAME, p.op, p.plugin or "", *options]).strip()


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
    if (p.op == "list") != (p.plugin is None) or (
        p.op != "connect" and (p.add_account or p.optional_bundles)
    ):
        return _invalid_arguments(
            tool_call_id,
            _NAME,
            "Use list alone, or install/connect with a built-in plugin id. "
            "Only connect takes account and bundle options.",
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
            "List, enable or connect the curated Gmail/Google Workspace and Outlook/Microsoft 365 "
            "built-ins. Read guide://plugins first. Install enables without signing in; connect "
            "opens the operator's local browser if an account is needed. Tell the operator to "
            "finish consent in their browser before calling; never ask for URLs, codes or secrets. "
            "Only for the owner's explicit setup request. No third-party install, reset or reauth."
        ),
        parameters=PluginsParams.model_json_schema(),
        execute=_execute,
        approval_tier="write",
        call_approval_tier=_approval_tier,
        describe_approval=_describe_approval,
        interruptible=True,
    )
