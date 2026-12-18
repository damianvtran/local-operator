"""Tests for read-only curated plugin catalog discovery in ``plugins`` tool."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import ToolContext
from local_operator.plugins.store import PluginStore
from local_operator.tools import plugins_tool


def _owner_context(config_dir: Path) -> ToolContext:
    return ToolContext(
        memory_config_dir=str(config_dir),
        plugin_setup_authority=lambda _plugin, _op, _add, _bundles: "not_authorized",
        native_plugin_mount=lambda _plugin, _enabled: "not_mounted",
    )


def test_catalog_approval_tier_is_read() -> None:
    assert plugins_tool._approval_tier({"op": "catalog"}) == "read"
    assert plugins_tool._approval_tier({"op": "catalog", "query": "linear"}) == "read"
    assert plugins_tool._approval_tier({"op": "list"}) == "read"
    assert plugins_tool._approval_tier({"op": "install", "plugin": "google-workspace"}) == "write"
    assert plugins_tool._approval_tier({"op": "connect", "plugin": "microsoft-365"}) == "write"


@pytest.mark.asyncio
async def test_catalog_returns_compact_curated_entries_and_installed_status(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    PluginStore(config_dir).enable_builtin_for_setup("google-workspace", baseline=None)
    (config_dir / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "linear": {
                        "transport": "http",
                        "url": "https://mcp.linear.app/mcp",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    ctx = _owner_context(config_dir)

    res = await plugins_tool._execute(
        "call_1",
        {"op": "catalog", "query": "google-workspace", "limit": 5},
        context=ctx,
    )
    assert not res.is_error
    assert res.details is not None
    assert res.details["state"] == "listed"
    entries = res.details["plugins"]
    assert entries
    gw = next(entry for entry in entries if entry["id"] == "google-workspace")
    assert gw["kind"] == "builtin"
    assert gw["installed"] is True
    assert "plugins(op='connect', plugin='google-workspace')" in gw["setup_hint"]

    linear_res = await plugins_tool._execute(
        "call_2",
        {"op": "catalog", "query": "linear", "limit": 5},
        context=ctx,
    )
    assert not linear_res.is_error
    assert linear_res.details is not None
    linear = next(e for e in linear_res.details["plugins"] if e["id"] == "linear")
    assert linear["kind"] == "mcp"
    assert linear["installed"] is True
    assert "Settings > Integrations" in linear["setup_hint"]
    assert "lop mcp add" in linear["setup_hint"]
    assert "--oauth" in linear["setup_hint"]
    assert "lop mcp login" in linear["setup_hint"]


@pytest.mark.asyncio
async def test_catalog_filters_featured_and_category_and_respects_limit(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    ctx = _owner_context(config_dir)

    res = await plugins_tool._execute(
        "call_3",
        {"op": "catalog", "featured": True, "limit": 3},
        context=ctx,
    )
    assert not res.is_error
    assert res.details is not None
    entries = res.details["plugins"]
    assert 1 <= len(entries) <= 3
    assert all(entry["featured"] is True for entry in entries)
    assert res.details["total"] >= len(entries)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_args",
    [
        {"op": "catalog", "plugin": "google-workspace"},
        {"op": "list", "query": "slack"},
        {"op": "list", "limit": 5},
        {"op": "install", "plugin": "google-workspace", "featured": True},
        {"op": "catalog", "add_account": True},
        {"op": "catalog", "limit": 0},
        {"op": "catalog", "limit": 99},
    ],
)
async def test_catalog_rejects_mismatched_arguments(
    tmp_path: Path, bad_args: dict[str, Any]
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    res = await plugins_tool._execute("call_bad", bad_args, context=_owner_context(config_dir))
    assert res.is_error
