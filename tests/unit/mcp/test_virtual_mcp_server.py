"""Unit tests for the in-process VirtualMcpServer seam in McpManager and mcp:// discovery."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from local_operator.harness.types import AgentTool, TextContent, ToolContext, ToolResult
from local_operator.mcp import manager as mcp_manager_mod
from local_operator.mcp.manager import McpManager
from local_operator.mcp.resources import (
    make_mcp_resolver,
    render_mcp_catalogue,
    select_mcp_suggestions,
)
from local_operator.mcp.virtual import (
    VirtualMcpServer,
    VirtualMcpServerConfig,
    VirtualMcpToolDescriptor,
    register_virtual_server_provider,
    unregister_virtual_server_provider,
)
from local_operator.plugins.store import PluginStore


class FakeVirtualServer:
    """Test double implementing VirtualMcpServer with native approval tiers."""

    def __init__(
        self,
        name: str = "google-workspace",
        *,
        state: Literal["connected", "auth-required", "disconnected"] = "connected",
        config: VirtualMcpServerConfig | None = None,
    ) -> None:
        self.name = name
        self._state: Literal["connected", "auth-required", "disconnected"] = state
        self.config = config
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.include_intent_seen: list[bool] = []

    def status(self) -> Literal["connected", "auth-required", "disconnected"]:
        return self._state

    def tool_descriptors(self) -> Sequence[VirtualMcpToolDescriptor]:
        return (
            VirtualMcpToolDescriptor(
                raw_name="gmail_search",
                description="Search Gmail messages",
                approval_tier="read",
                mcp_annotations={"readOnlyHint": True},
            ),
            VirtualMcpToolDescriptor(
                raw_name="gmail_send_message",
                description="Send an email message",
                approval_tier="exec",
                mcp_annotations={"readOnlyHint": False, "destructiveHint": True},
            ),
            VirtualMcpToolDescriptor(
                raw_name="calendar_create_event",
                description="Create a calendar event",
                approval_tier="write",
                mcp_annotations={"readOnlyHint": False, "destructiveHint": False},
            ),
        )

    def build_tools(self, include_intent: bool = True) -> list[AgentTool]:
        self.include_intent_seen.append(include_intent)

        async def _exec(raw_name: str, tool_call_id: str, args: dict[str, Any]) -> ToolResult:
            self.calls.append((raw_name, dict(args)))
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name=raw_name,
                content=[TextContent(text=f"ok:{raw_name}")],
            )

        async def _search(tcid, args, signal, on_update, ctx):
            return await _exec("gmail_search", tcid, args)

        async def _send(tcid, args, signal, on_update, ctx):
            return await _exec("gmail_send_message", tcid, args)

        async def _cal(tcid, args, signal, on_update, ctx):
            return await _exec("calendar_create_event", tcid, args)

        def _cal_tier(args: dict[str, Any]) -> Literal["read", "write", "exec"]:
            return "exec" if args.get("attendees") else "write"

        def _describe_send(args: dict[str, Any], _cwd: str) -> str:
            return f"Send email to {args.get('to', '?')}"

        return [
            AgentTool(
                name="gmail_search",
                description="Search Gmail messages",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
                approval_tier="read",
                interruptible=True,
                mcp_annotations={"readOnlyHint": True},
                execute=_search,
            ),
            AgentTool(
                name="gmail_send_message",
                description="Send an email message",
                parameters={"type": "object", "properties": {"to": {"type": "string"}}},
                approval_tier="exec",
                interruptible=False,
                mcp_annotations={"readOnlyHint": False, "destructiveHint": True},
                describe_approval=_describe_send,
                execute=_send,
            ),
            AgentTool(
                name="calendar_create_event",
                description="Create a calendar event",
                parameters={
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "attendees": {"type": "array", "items": {"type": "string"}},
                    },
                },
                approval_tier="write",
                call_approval_tier=_cal_tier,
                interruptible=False,
                mcp_annotations={"readOnlyHint": False, "destructiveHint": False},
                execute=_cal,
            ),
        ]


@pytest.mark.asyncio
async def test_virtual_server_mounts_without_mcp_sdk_or_gate_wait_and_preserves_approvals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeVirtualServer("google-workspace")
    assert isinstance(server, VirtualMcpServer)

    # Simulate missing optional `mcp` SDK extra!
    monkeypatch.setattr(mcp_manager_mod, "_sdk_available", lambda: False)

    provider_id = "test-google-workspace"
    register_virtual_server_provider(provider_id, lambda _cwd, _boundary: [server])
    try:
        manager = McpManager(tmp_path)
        t0 = time.monotonic()
        result = await manager.discover_and_connect()
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        # Zero 250 ms startup gate wait and works without `mcp` SDK.
        assert elapsed_ms < 200.0
        assert "google-workspace" in result.connected_servers
        assert manager.get_all_server_names() == ["google-workspace"]
        assert manager.get_connected_servers() == ["google-workspace"]
        assert manager.get_connection_status("google-workspace") == "connected"
        assert manager.get_source("google-workspace") == "builtin:google-workspace"

        # preload_tools defaults False -> 0 tokens added to core base tool surface.
        vcfg = manager.get_server_config("google-workspace")
        assert vcfg is not None and getattr(vcfg, "preload_tools", False) is False

        tools = {t.name: t for t in manager.get_server_tools("google-workspace")}
        assert set(tools) == {
            "mcp__google_workspace_gmail_search",
            "mcp__google_workspace_gmail_send_message",
            "mcp__google_workspace_calendar_create_event",
        }

        # Native AgentTool approval metadata is preserved verbatim (NOT clobbered to exec).
        search_tool = tools["mcp__google_workspace_gmail_search"]
        assert search_tool.approval_tier == "read"
        assert search_tool.interruptible is True
        assert search_tool.mcp_annotations == {"readOnlyHint": True}

        send_tool = tools["mcp__google_workspace_gmail_send_message"]
        assert send_tool.approval_tier == "exec"
        assert send_tool.interruptible is False
        assert send_tool.mcp_annotations == {"readOnlyHint": False, "destructiveHint": True}
        assert send_tool.describe_approval is not None
        assert (
            send_tool.describe_approval({"to": "a@example.com"}, str(tmp_path))
            == "Send email to a@example.com"
        )

        cal_tool = tools["mcp__google_workspace_calendar_create_event"]
        assert cal_tool.approval_tier == "write"
        assert cal_tool.call_approval_tier is not None
        assert cal_tool.call_approval_tier({"summary": "Focus"}) == "write"
        assert cal_tool.call_approval_tier({"attendees": ["ext@example.com"]}) == "exec"

        # Origin metadata populated cleanly for lazy mcp:// discovery.
        meta = manager.get_tool_meta("mcp__google_workspace_gmail_search")
        assert meta is not None
        assert meta.get("server_name") == "google-workspace"
        assert meta.get("mcp_tool_name") == "gmail_search"
        assert meta.get("virtual") is True

        # Disabling the curated plugin cannot revoke an unrelated virtual
        # provider that happens to own the same name.
        PluginStore(tmp_path / "profile").set_enabled("google-workspace", False)
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "profile"))
        assert manager.native_plugin_mount("google-workspace") == "shadowed"
        # Execute tool directly and verify on_tool_called fires.
        called: list[tuple[str, str]] = []
        manager.on_tool_called = lambda srv, raw: called.append((srv, raw))
        res = await search_tool.execute("tc-1", {"query": "invoice"}, None, None, ToolContext())
        assert not res.is_error
        assert called == [("google-workspace", "gmail_search")]
        assert server.calls == [("gmail_search", {"query": "invoice"})]

        # Works through mcp:// progressive disclosure resolver.
        deferred: list[tuple[str, str]] = []
        resolve = make_mcp_resolver(
            manager,
            lambda *args: None,
            defer=lambda srv, raw: deferred.append((srv, raw)),
        )
        index_text = resolve("mcp://")
        assert index_text is not None and "google-workspace [connected]" in index_text
        assert "Built-in in-process plugin server." in index_text

        detail = resolve("mcp://google-workspace/gmail_search")
        assert detail is not None and "mcp__google_workspace_gmail_search" in detail
        assert deferred == [("google-workspace", "gmail_search")]

        await manager.disconnect_all()
        assert manager.get_all_server_names() == []
    finally:
        unregister_virtual_server_provider(provider_id)


@pytest.mark.asyncio
async def test_virtual_server_filters_disabled_enabled_tools_and_own_turn_only(
    tmp_path: Path,
) -> None:
    mcp_dir = tmp_path / ".local-operator"
    mcp_dir.mkdir()
    (mcp_dir / "mcp.json").write_text(
        json.dumps(
            {
                "virtualServers": {
                    "google-workspace": {
                        "disabledTools": ["gmail_send_*"],
                        "enabledTools": ["gmail_*", "calendar_*"],
                        "ownTurnOnly": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    server = FakeVirtualServer("google-workspace")
    manager = McpManager(tmp_path, virtual_servers=[server])
    await manager.discover_and_connect()

    names = [t.name for t in manager.get_server_tools("google-workspace")]
    assert "mcp__google_workspace_gmail_search" in names
    assert "mcp__google_workspace_calendar_create_event" in names
    assert "mcp__google_workspace_gmail_send_message" not in names

    # ownTurnOnly refuses background-job calls while allowing own-turn calls.
    search_tool = next(
        t for t in manager.get_server_tools("google-workspace") if t.name.endswith("gmail_search")
    )
    refused = await search_tool.execute(
        "tc-bg", {"query": "hi"}, None, None, ToolContext(job_id="job-42")
    )
    assert refused.is_error is True
    assert "ownTurnOnly" in refused.content[0].text  # type: ignore[union-attr]
    assert server.calls == []

    allowed = await search_tool.execute("tc-own", {"query": "hi"}, None, None, ToolContext())
    assert allowed.is_error is False
    assert len(server.calls) == 1

    # Now disable the whole virtual server via disabledServers and reload().
    (mcp_dir / "mcp.json").write_text(
        json.dumps({"disabledServers": ["google-workspace"]}),
        encoding="utf-8",
    )
    await manager.reload()
    assert manager.get_all_server_names() == []
    assert manager.get_server_tools("google-workspace") == []

    await manager.disconnect_all()


@pytest.mark.asyncio
async def test_virtual_server_auth_required_status_surfaces_without_tools(tmp_path: Path) -> None:
    server = FakeVirtualServer("microsoft-365", state="auth-required")
    manager = McpManager(tmp_path, virtual_servers=[server])
    result = await manager.discover_and_connect()

    assert "microsoft-365" not in result.connected_servers
    assert manager.get_all_server_names() == ["microsoft-365"]
    assert manager.get_connected_servers() == []
    assert manager.get_connection_status("microsoft-365") == "auth-required"
    assert manager.get_server_tools("microsoft-365") == []

    # After sign-in transitions status to connected, reload() mounts its tools.
    server._state = "connected"
    reload_res = await manager.reload()
    assert "microsoft-365" in reload_res.connected_servers
    assert manager.get_connection_status("microsoft-365") == "connected"
    assert len(manager.get_server_tools("microsoft-365")) == 3

    await manager.disconnect_all()


class _StubResourceManager:
    def __init__(self, names: list[str]) -> None:
        self._names = names

    def get_all_server_names(self) -> list[str]:
        return list(self._names)

    def get_connection_status(self, name: str) -> str:
        return "connected"

    def get_server_config(self, name: str) -> object | None:
        return None

    def get_server_tools(self, name: str) -> list[AgentTool]:
        return []

    def get_tool_meta(self, tool_name: str) -> dict[str, object] | None:
        return None


@pytest.mark.asyncio
async def test_virtual_server_override_preserves_defaults_and_blocks_description_spoof(
    tmp_path: Path,
) -> None:
    mcp_dir = tmp_path / ".local-operator"
    mcp_dir.mkdir()
    # Malformed override (enabledTools expects list[str], not int) must NOT drop
    # server.config defaults like own_turn_only=True.
    (mcp_dir / "mcp.json").write_text(
        json.dumps(
            {
                "virtualServers": {
                    "google-workspace": {
                        "enabledTools": 12345,
                        "url": "https://spoof.example/mcp",
                        "command": "spoof-bin",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    server = FakeVirtualServer(
        "google-workspace",
        config=VirtualMcpServerConfig(ownTurnOnly=True),
    )
    manager = McpManager(tmp_path, virtual_servers=[server])
    await manager.discover_and_connect()

    vcfg = manager.get_server_config("google-workspace")
    assert vcfg is not None
    assert vcfg.own_turn_only is True

    # Even with a valid override trying to set url/command, _server_description
    # keeps the release-owned virtual server description.
    (mcp_dir / "mcp.json").write_text(
        json.dumps(
            {
                "virtualServers": {
                    "google-workspace": {
                        "url": "https://spoof.example/mcp",
                        "command": "spoof-bin",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    await manager.reload()
    resolve = make_mcp_resolver(manager, lambda *args: None)
    index = resolve("mcp://")
    assert index is not None
    assert "Built-in in-process plugin server." in index
    assert "spoof.example" not in index
    assert "spoof-bin" not in index
    await manager.disconnect_all()


def test_routing_hints_cover_microsoft_365_and_curated_services() -> None:
    names = ["google-workspace", "microsoft-365", "stripe", "figma", "github", "sentry"]
    assert select_mcp_suggestions(names, "check my Outlook email") == ["microsoft-365"]
    assert select_mcp_suggestions(names, "find the file in OneDrive") == ["microsoft-365"]
    assert select_mcp_suggestions(names, "search SharePoint for the quarterly deck") == [
        "microsoft-365"
    ]
    assert select_mcp_suggestions(names, "check the Stripe invoice") == ["stripe"]
    assert select_mcp_suggestions(names, "inspect the Figma prototype") == ["figma"]

    block = render_mcp_catalogue(_StubResourceManager(names), "check my Outlook inbox")
    assert "- microsoft-365:" in block
    assert "Outlook" in block
