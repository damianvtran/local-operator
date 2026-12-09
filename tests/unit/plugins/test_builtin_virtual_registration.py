"""End-to-end tests for lazy built-in VirtualMcpServer registration inside McpManager."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from local_operator.mcp import manager as mcp_manager_mod
from local_operator.mcp.manager import McpManager
from local_operator.mcp.resources import (
    make_mcp_resolver,
    render_mcp_catalogue,
    select_mcp_suggestions,
)
from local_operator.mcp.virtual import resolve_virtual_servers
from local_operator.plugins.accounts import (
    GOOGLE_WORKSPACE_AUTH_PROVIDER,
    MICROSOFT_365_AUTH_PROVIDER,
    MICROSOFT_PERSONAL_TENANT_ID,
    upsert_plugin_account,
)
from local_operator.plugins.store import PluginStore
from local_operator.providers.auth_store import AuthStore


@pytest.mark.asyncio
async def test_unconfigured_home_mounts_zero_builtins_and_does_not_create_auth_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_root = tmp_path / "cfg"
    cfg_root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_root))

    servers = resolve_virtual_servers(tmp_path)
    assert servers == []
    assert not (cfg_root / "auth.db").exists()


@pytest.mark.asyncio
async def test_enabled_without_accounts_mounts_auth_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_root = tmp_path / "cfg"
    cfg_root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_root))
    monkeypatch.setattr(mcp_manager_mod, "_sdk_available", lambda: False)

    PluginStore(cfg_root).set_enabled("google-workspace", True)

    manager = McpManager(tmp_path)
    result = await manager.discover_and_connect()
    assert manager.get_all_server_names() == ["google-workspace"]
    assert manager.get_connection_status("google-workspace") == "auth-required"
    assert result.connected_servers == []
    assert manager.get_server_tools("google-workspace") == []


@pytest.mark.asyncio
async def test_connected_accounts_mount_into_mcp_manager_with_lazy_discovery_and_approvals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_root = tmp_path / "cfg"
    cfg_root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_root))
    # Proves built-ins work with ZERO mcp SDK extra installed!
    monkeypatch.setattr(mcp_manager_mod, "_sdk_available", lambda: False)

    future = int(time.time() * 1000) + 3_600_000
    store = AuthStore(cfg_root / "auth.db", config_dir=cfg_root)
    try:
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-gw-e2e",
                "email": "damian@gominerva.com",
                "account_type": "workspace",
                "bundles": ["gmail_read_draft", "gmail_send", "calendar", "drive"],
                "scopes": ["openid", "email", "https://www.googleapis.com/auth/gmail.readonly"],
                "access": "tok-gw-e2e",
                "refresh": "rt-gw-e2e",
                "expires": future,
                "client_mode": "broker",
            },
            label="Minerva",
            config_root=cfg_root,
            auth_store=store,
        )
        upsert_plugin_account(
            MICROSOFT_365_AUTH_PROVIDER,
            {
                "account_id": f"{MICROSOFT_PERSONAL_TENANT_ID}:oid-ms-e2e",
                "email": "damian@outlook.com",
                "tenant_id": MICROSOFT_PERSONAL_TENANT_ID,
                "account_type": "personal",
                "bundles": ["mail_read_draft", "calendar", "onedrive"],
                "scopes": ["openid", "offline_access", "Mail.ReadWrite"],
                "access": "tok-ms-e2e",
                "refresh": "rt-ms-e2e",
                "expires": future,
                "client_mode": "public_pkce",
                "client_id": "ms-client-id",
            },
            label="Personal",
            config_root=cfg_root,
            auth_store=store,
        )
    finally:
        store.close()

    manager = McpManager(tmp_path)
    result = await manager.discover_and_connect()
    assert sorted(result.connected_servers) == ["google-workspace", "microsoft-365"]
    assert manager.get_connection_status("google-workspace") == "connected"
    assert manager.get_connection_status("microsoft-365") == "connected"

    # Approval metadata preserved verbatim (NOT flattened to blanket untrusted `exec`)
    gw_tools = {t.name: t for t in manager.get_server_tools("google-workspace")}
    assert "mcp__google_workspace_gmail_search" in gw_tools
    assert "mcp__google_workspace_gmail_send_message" in gw_tools
    assert "mcp__google_workspace_drive_upload_file" in gw_tools
    assert gw_tools["mcp__google_workspace_gmail_search"].approval_tier == "read"
    assert gw_tools["mcp__google_workspace_gmail_search"].interruptible is True
    assert gw_tools["mcp__google_workspace_gmail_create_draft"].approval_tier == "write"
    assert gw_tools["mcp__google_workspace_gmail_send_message"].approval_tier == "exec"
    assert gw_tools["mcp__google_workspace_gmail_send_message"].describe_approval is not None
    assert gw_tools["mcp__google_workspace_calendar_create_event"].call_approval_tier is not None

    ms_tools = {t.name: t for t in manager.get_server_tools("microsoft-365")}
    assert "mcp__microsoft_mail_search" in ms_tools
    assert "mcp__microsoft_onedrive_upload_file" in ms_tools
    assert "mcp__microsoft_sharepoint_list_sites" in ms_tools
    assert ms_tools["mcp__microsoft_mail_search"].approval_tier == "read"
    assert ms_tools["mcp__microsoft_onedrive_upload_file"].approval_tier == "write"
    assert ms_tools["mcp__microsoft_mail_send_message"].approval_tier == "exec"

    # Lazy mcp:// discovery & semantic routing work with 0 core schema bloat
    activated: list[tuple[str, str]] = []
    deferred: list[tuple[str, str]] = []
    resolver = make_mcp_resolver(
        manager,
        activate=lambda srv, tool: activated.append((srv, tool)) or True,
        defer=lambda srv, tool: deferred.append((srv, tool)),
    )
    catalogue = render_mcp_catalogue(manager)
    assert "mcp://" in catalogue
    # Rung 4 zero-bloat invariant: base prompt stays compact; mcp:// reveals both servers
    root_listing = resolver("mcp://")
    assert root_listing is not None
    assert "google-workspace" in root_listing
    assert "microsoft-365" in root_listing
    assert activated == []  # 0 tools activated until explicitly read!
    assert deferred == []

    detail = resolver("mcp://google-workspace/gmail_search")
    assert detail is not None
    assert "gmail_search" in detail
    assert deferred == [("google-workspace", "gmail_search")]
    assert activated == []  # Deferred inline schema adds 0 tools to core array!

    ms_suggestions = select_mcp_suggestions(
        manager.get_all_server_names(), "check my outlook email and onedrive files"
    )
    assert ms_suggestions == ["microsoft-365"]

    # Explicitly disabling google-workspace suppresses mounting even though account exists!
    PluginStore(cfg_root).set_enabled("google-workspace", False)
    manager2 = McpManager(tmp_path)
    result2 = await manager2.discover_and_connect()
    assert result2.connected_servers == ["microsoft-365"]
    assert "google-workspace" not in manager2.get_all_server_names()


@pytest.mark.asyncio
async def test_needs_reauth_account_remains_mounted_as_auth_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An account whose grant died must keep the built-in server visible as auth-required."""
    cfg_root = tmp_path / "cfg"
    cfg_root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_root))
    monkeypatch.setattr(mcp_manager_mod, "_sdk_available", lambda: False)

    store = AuthStore(cfg_root / "auth.db", config_dir=cfg_root)
    try:
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-dead-grant",
                "email": "revoked@acme.com",
                "account_type": "workspace",
                "bundles": ["gmail_read_draft"],
                "scopes": ["openid", "email"],
                "access": "tok-dead",
                "refresh": "rt-dead",
                "expires": int(time.time() * 1000) - 60_000,
                "client_mode": "broker",
            },
            label="Work",
            config_root=cfg_root,
            auth_store=store,
        )
        # Simulate AuthStore tombstoning the grant after an IdP invalid_grant refusal.
        row = store.list_credentials(GOOGLE_WORKSPACE_AUTH_PROVIDER)[0]
        assert (
            store._mark_grant_dead(row.id, rejected_refresh_token="rt-dead", reason="invalid_grant")
            is True
        )
    finally:
        store.close()

    manager = McpManager(tmp_path)
    result = await manager.discover_and_connect()
    assert manager.get_all_server_names() == ["google-workspace"]
    assert manager.get_connection_status("google-workspace") == "auth-required"
    assert result.connected_servers == []
