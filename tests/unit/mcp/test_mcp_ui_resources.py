"""Unit tests for MCP tool `_meta`, `ui.visibility`, `read_resource`, and `details["plugin_ui"]`."""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp.types import (
    BlobResourceContents,
    CallToolResult,
    ListToolsResult,
    ReadResourceResult,
)
from mcp.types import TextContent as McpTextContent
from mcp.types import TextResourceContents, Tool

from local_operator.harness.types import ToolContext, ToolResult
from local_operator.mcp.config import MCPHttpServerConfig
from local_operator.mcp.manager import (
    MAX_CONCURRENT_APP_TOOL_CALLS,
    McpAppToolError,
    McpManager,
    ServerConnection,
    _tool_to_cache_entry,
)
from local_operator.mcp.resources import make_mcp_resolver
from local_operator.mcp.tool_bridge import (
    MAX_MCP_UI_RESOURCE_BYTES,
    McpUiResourceError,
    build_agent_tool,
    extract_ui_resource_uri,
    extract_ui_visibility,
    format_mcp_result,
    sanitize_csp_origin,
)

REPO = Path(__file__).resolve().parents[3]


class _FakeSession:
    """In-memory MCP session double supporting tools/list, tools/call, and resources/read."""

    def __init__(
        self,
        tools: list[Tool],
        *,
        call_handler: Any = None,
        resource_handler: Any = None,
    ) -> None:
        self._tools = tools
        self._call_handler = call_handler
        self._resource_handler = resource_handler
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.resource_reads: list[str] = []

    async def list_tools(self, *, params: Any = None) -> ListToolsResult:
        return ListToolsResult(tools=self._tools)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        read_timeout_seconds: float | None = None,
    ) -> CallToolResult:
        args = dict(arguments or {})
        self.calls.append((name, args))
        if self._call_handler is not None:
            return await self._call_handler(name, args)
        return CallToolResult(
            content=[McpTextContent(type="text", text=json.dumps({"ok": True, "tool": name}))],
            is_error=False,
        )

    async def read_resource(self, uri: str) -> ReadResourceResult:
        self.resource_reads.append(uri)
        if self._resource_handler is not None:
            return await self._resource_handler(uri)
        return ReadResourceResult(
            contents=[
                TextResourceContents(
                    uri=uri,
                    mime_type="text/html;profile=mcp-app",
                    text="<!doctype html><h1>Widget</h1>",
                )
            ]
        )


def _attach_fake_server(
    manager: McpManager,
    name: str,
    tools: list[Tool],
    *,
    call_handler: Any = None,
    resource_handler: Any = None,
    disabled_tools: list[str] | None = None,
) -> _FakeSession:
    session = _FakeSession(
        tools,
        call_handler=call_handler,
        resource_handler=resource_handler,
    )
    cfg = MCPHttpServerConfig(
        url=f"https://{name}.example.com/mcp",
        disabledTools=disabled_tools or [],
    )
    conn = ServerConnection(name=name, config=cfg, session=session, tools=tools)
    manager._configs[name] = cfg
    manager._connections[name] = conn
    manager._register_tools(name, tools)
    return session


class TestToolMetaAndVisibilityExtraction:
    @pytest.mark.parametrize(
        "meta,expected_uri",
        [
            ({"ui": {"resourceUri": "ui://minerva/match"}}, "ui://minerva/match"),
            ({"ui/resourceUri": "ui://legacy/widget"}, "ui://legacy/widget"),
            ({"openai/outputTemplate": "ui://chatgpt/card"}, "ui://chatgpt/card"),
            # Priority: _meta.ui.resourceUri wins over legacy and openai keys.
            (
                {
                    "ui": {"resourceUri": "ui://primary/v1"},
                    "ui/resourceUri": "ui://legacy/v1",
                    "openai/outputTemplate": "ui://openai/v1",
                },
                "ui://primary/v1",
            ),
            # Non-ui:// schemes are strictly rejected.
            ({"ui": {"resourceUri": "https://evil.example/app.html"}}, None),
            ({"ui/resourceUri": "javascript:alert(1)"}, None),
            ({"openai/outputTemplate": "file:///etc/passwd"}, None),
            ({"ui": {"resourceUri": "ui://bad uri with spaces"}}, None),
        ],
    )
    def test_extract_ui_resource_uri_across_all_three_keys(
        self, meta: dict[str, Any], expected_uri: str | None
    ) -> None:
        assert extract_ui_resource_uri(meta) == expected_uri

    def test_build_agent_tool_captures_meta_and_excludes_from_wire_dump(self) -> None:
        sdk_tool = Tool(
            name="inspect_case",
            description="Inspect a screening case",
            input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
            _meta={
                "ui": {
                    "resourceUri": "ui://minerva/case-card",
                    "visibility": ["model", "app"],
                }
            },
        )

        async def _noop(*args: Any, **kwargs: Any) -> ToolResult:
            return ToolResult(tool_call_id="1", tool_name="x", content=[])

        agent_tool = build_agent_tool("minerva", sdk_tool, _noop)
        assert agent_tool.ui_resource_uri == "ui://minerva/case-card"
        assert agent_tool.ui_visibility == ("model", "app")
        assert agent_tool.mcp_meta is not None

        # Wire dump MUST NOT leak mcp_meta / ui_resource_uri / ui_visibility.
        dumped = agent_tool.model_dump()
        assert "mcp_meta" not in dumped
        assert "ui_resource_uri" not in dumped
        assert "ui_visibility" not in dumped

        # Cache serialization preserves _meta across deferred reloads.
        cached_entry = _tool_to_cache_entry(sdk_tool)
        assert cached_entry["_meta"]["ui"]["resourceUri"] == "ui://minerva/case-card"
        rebuilt = build_agent_tool("minerva", cached_entry, _noop)
        assert rebuilt.ui_resource_uri == "ui://minerva/case-card"
        assert rebuilt.ui_visibility == ("model", "app")

    def test_extract_ui_visibility_defaults_and_variants(self) -> None:
        assert extract_ui_visibility(None) == ("model", "app")
        assert extract_ui_visibility({}) == ("model", "app")
        assert extract_ui_visibility({"ui": {"visibility": ["app"]}}) == ("app",)
        assert extract_ui_visibility({"ui": {"visibility": ["model"]}}) == ("model",)
        assert extract_ui_visibility({"ui": {"visibility": []}}) == ()


class TestAppVisibilityAndCallAppTool:
    @pytest.mark.asyncio
    async def test_app_only_tool_hidden_from_llm_and_mcp_discovery_but_callable_by_app(
        self, tmp_path: Path
    ) -> None:
        manager = McpManager(tmp_path)
        tools = [
            Tool(
                name="screen_entity",
                description="Public screening tool",
                input_schema={"type": "object", "properties": {"name": {"type": "string"}}},
                _meta={"ui": {"resourceUri": "ui://minerva/match", "visibility": ["model", "app"]}},
            ),
            Tool(
                name="internal_widget_fetch",
                description="Widget-only helper",
                input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
                _meta={"ui": {"visibility": ["app"]}},
            ),
            Tool(
                name="model_only_tool",
                description="LLM-only tool",
                input_schema={"type": "object", "properties": {}},
                _meta={"ui": {"visibility": ["model"]}},
            ),
            Tool(
                name="blocked_app_tool",
                description="Disabled by config",
                input_schema={"type": "object", "properties": {}},
                _meta={"ui": {"visibility": ["app"]}},
            ),
        ]
        session = _attach_fake_server(
            manager,
            "minerva",
            tools,
            disabled_tools=["blocked_app_tool"],
        )

        # LLM tool lists & mcp:// discovery omit app-only tools!
        visible_names = {t.name for t in manager.get_tools()}
        assert "mcp__minerva_screen_entity" in visible_names
        assert "mcp__minerva_model_only_tool" in visible_names
        assert "mcp__minerva_internal_widget_fetch" not in visible_names
        assert "mcp__minerva_blocked_app_tool" not in visible_names

        server_names = {t.name for t in manager.get_server_tools("minerva")}
        assert "mcp__minerva_internal_widget_fetch" not in server_names

        resolver = make_mcp_resolver(manager, lambda s, t: True)
        listing = resolver("mcp://minerva")
        assert listing is not None
        assert "screen_entity" in listing
        assert "internal_widget_fetch" not in listing
        direct_lookup = resolver("mcp://minerva/internal_widget_fetch")
        assert direct_lookup is not None
        assert "Unknown tool 'internal_widget_fetch'" in direct_lookup

        # App-only tool IS callable through call_app_tool() for its own server.
        app_res = await manager.call_app_tool(
            "minerva",
            "internal_widget_fetch",
            {"id": "c-1"},
            caller_server="minerva",
        )
        assert not app_res.is_error
        assert session.calls == [("internal_widget_fetch", {"id": "c-1"})]

        # Cross-server invocation is refused (own-server-only scope!).
        with pytest.raises(McpAppToolError, match="cannot invoke tools on"):
            await manager.call_app_tool(
                "minerva",
                "internal_widget_fetch",
                {"id": "c-1"},
                caller_server="other-server",
            )

        # Model-only tool is refused by call_app_tool().
        with pytest.raises(McpAppToolError, match="not app-callable"):
            await manager.call_app_tool("minerva", "model_only_tool", {}, caller_server="minerva")

        # Disabled app tool is refused by call_app_tool().
        with pytest.raises(McpAppToolError, match="not registered"):
            await manager.call_app_tool("minerva", "blocked_app_tool", {}, caller_server="minerva")

    @pytest.mark.asyncio
    async def test_call_app_tool_enforces_24_concurrency_cap(self, tmp_path: Path) -> None:
        manager = McpManager(tmp_path)
        gate = asyncio.Event()
        entered = 0
        all_entered = asyncio.Event()

        async def _slow_call(name: str, args: dict[str, Any]) -> CallToolResult:
            nonlocal entered
            entered += 1
            if entered == MAX_CONCURRENT_APP_TOOL_CALLS:
                all_entered.set()
            await gate.wait()
            return CallToolResult(
                content=[McpTextContent(type="text", text='{"ok": true}')],
                is_error=False,
            )

        tools = [
            Tool(
                name="widget_action",
                description="App tool",
                input_schema={"type": "object", "properties": {}},
                _meta={"ui": {"visibility": ["app"]}},
            )
        ]
        _attach_fake_server(manager, "minerva", tools, call_handler=_slow_call)

        assert MAX_CONCURRENT_APP_TOOL_CALLS == 24
        tasks = [
            asyncio.create_task(
                manager.call_app_tool("minerva", "widget_action", {}, caller_server="minerva")
            )
            for _ in range(MAX_CONCURRENT_APP_TOOL_CALLS)
        ]
        await asyncio.wait_for(all_entered.wait(), timeout=5.0)

        # 25th concurrent call fails closed immediately!
        with pytest.raises(McpAppToolError, match="too many concurrent"):
            await manager.call_app_tool("minerva", "widget_action", {}, caller_server="minerva")

        # Release the 24 in-flight tasks; afterwards a new call succeeds cleanly.
        gate.set()
        results = await asyncio.gather(*tasks)
        assert len(results) == 24
        assert all(not r.is_error for r in results)

        after = await manager.call_app_tool("minerva", "widget_action", {}, caller_server="minerva")
        assert not after.is_error


class TestReadResourceAndCspSanitizer:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("https://api.example.com", "https://api.example.com"),
            ("https://*.example.com", "https://*.example.com"),
            ("wss://ws.example.com:8443", "wss://ws.example.com:8443"),
            ("HTTPS://API.Example.COM", "https://api.example.com"),
            # Disallowed origins / CSP injection attempts
            ("http://insecure.example.com", None),
            ("ws://insecure.example.com", None),
            ("javascript:alert(1)", None),
            ("data:text/html", None),
            ("https://user:pass@example.com", None),
            ("https://example.com/with/path", None),
            ("https://example.com?q=1", None),
            ("https://example.com#frag", None),
            ("https://example.com; script-src 'unsafe-inline'", None),
            ("'unsafe-inline'", None),
            ("'unsafe-eval'", None),
            ("*", None),
            ("https://*.com", None),
            ("https://a.*.example.com", None),
        ],
    )
    def test_csp_origin_sanitizer(self, raw: str, expected: str | None) -> None:
        assert sanitize_csp_origin(raw) == expected

    @pytest.mark.asyncio
    async def test_read_resource_extracts_html_sanitizes_csp_and_metadata(
        self, tmp_path: Path
    ) -> None:
        manager = McpManager(tmp_path)

        async def _read_res(uri: str) -> ReadResourceResult:
            return ReadResourceResult(
                contents=[
                    TextResourceContents(
                        uri=uri,
                        mime_type="text/html;profile=mcp-app",
                        text="<!doctype html><div>Minerva Widget</div>",
                        _meta={
                            "ui": {
                                "csp": {
                                    "connectDomains": [
                                        "https://api.gominerva.com",
                                        "http://blocked.example.com",
                                        "https://evil.com/path",
                                    ],
                                    "resourceDomains": [
                                        "https://*.gominerva.com",
                                        "'unsafe-inline'",
                                    ],
                                    "frameDomains": ["wss://live.gominerva.com"],
                                },
                                "prefersBorder": False,
                                "domain": "app.gominerva.com",
                                "availableDisplayModes": ["inline", "fullscreen", "bogus"],
                            },
                            "openai/widgetCSP": {
                                "connect_domains": [
                                    "https://cdn.gominerva.com",
                                    "https://user:pw@evil.com",
                                ]
                            },
                        },
                    )
                ]
            )

        session = _attach_fake_server(manager, "minerva", [], resource_handler=_read_res)
        resource = await manager.read_resource("minerva", "ui://minerva/match-widget")
        assert session.resource_reads == ["ui://minerva/match-widget"]
        assert resource.uri == "ui://minerva/match-widget"
        assert resource.mime_type == "text/html;profile=mcp-app"
        assert resource.text == "<!doctype html><div>Minerva Widget</div>"
        assert resource.prefers_border is False
        assert resource.domain == "app.gominerva.com"
        assert resource.available_display_modes == ["inline", "fullscreen"]
        assert resource.csp.connect_domains == [
            "https://api.gominerva.com",
            "https://cdn.gominerva.com",
        ]
        assert resource.csp.resource_domains == ["https://*.gominerva.com"]
        assert resource.csp.frame_domains == ["wss://live.gominerva.com"]

    @pytest.mark.asyncio
    async def test_read_resource_rejects_non_ui_scheme_and_over_10_mib_payloads(
        self, tmp_path: Path
    ) -> None:
        manager = McpManager(tmp_path)

        async def _oversized_text(uri: str) -> ReadResourceResult:
            if "blob" in uri:
                huge_blob = base64.b64encode(b"A" * (MAX_MCP_UI_RESOURCE_BYTES + 1)).decode("ascii")
                return ReadResourceResult(
                    contents=[
                        BlobResourceContents(
                            uri=uri,
                            mime_type="application/octet-stream",
                            blob=huge_blob,
                        )
                    ]
                )
            return ReadResourceResult(
                contents=[
                    TextResourceContents(
                        uri=uri,
                        mime_type="text/html",
                        text="X" * (MAX_MCP_UI_RESOURCE_BYTES + 1),
                    )
                ]
            )

        session = _attach_fake_server(manager, "minerva", [], resource_handler=_oversized_text)

        # Invalid schemes fail BEFORE touching the server session.
        for bad_uri in (
            "https://example.com/app.html",
            "http://localhost/app.html",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "ui://",
            "ui://bad uri",
        ):
            with pytest.raises(McpUiResourceError):
                await manager.read_resource("minerva", bad_uri)
        assert session.resource_reads == []

        # Text > 10 MiB rejected.
        with pytest.raises(McpUiResourceError, match="10 MiB"):
            await manager.read_resource("minerva", "ui://minerva/huge-text")

        # Blob > 10 MiB rejected.
        with pytest.raises(McpUiResourceError, match="10 MiB"):
            await manager.read_resource("minerva", "ui://minerva/huge-blob")


class TestBoundedDetailsPluginUiStamping:
    @pytest.mark.asyncio
    async def test_stamps_plugin_ui_from_manifest_views_without_altering_model_text(
        self, tmp_path: Path
    ) -> None:
        manager = McpManager(tmp_path)
        payload = {"entity": {"name": "Acme Corp", "score": 91}}
        raw_text = json.dumps(payload)

        async def _call(name: str, args: dict[str, Any]) -> CallToolResult:
            return CallToolResult(
                content=[McpTextContent(type="text", text=raw_text)],
                structured_content=payload,
                is_error=False,
            )

        tools = [
            Tool(
                name="screen_entity",
                description="Screen entity",
                input_schema={"type": "object", "properties": {}},
                _meta={"ui": {"resourceUri": "ui://minerva/screen"}},
            )
        ]
        _attach_fake_server(manager, "minerva", tools, call_handler=_call)
        manager.set_server_plugin_ui(
            "minerva",
            ui_views=[
                {
                    "id": "screen-card",
                    "title": "Entity Screen",
                    "match": {"tools": ["screen_entity"]},
                    "mode": "dual",
                    "layout": {
                        "sections": [
                            {"kind": "header", "title": {"$path": "$.entity.name"}},
                            {
                                "kind": "meter",
                                "label": "Risk",
                                "value": {"$path": "$.entity.score"},
                            },
                        ]
                    },
                }
            ],
            attribution={
                "plugin_id": "minerva",
                "plugin_name": "Minerva",
                "verified": "official",
            },
        )

        agent_tool = manager.get_server_tools("minerva")[0]
        res = await agent_tool.execute(
            "call-1", {}, None, None, ToolContext(session_id="sess-test")
        )
        assert not res.is_error
        # Model-facing text is untouched!
        assert "Acme Corp" in res.text
        assert res.details is not None
        pui = res.details["plugin_ui"]
        assert pui["view_id"] == "screen-card"
        assert pui["mode"] == "dual"
        assert pui["attribution"] == {
            "plugin_id": "minerva",
            "plugin_name": "Minerva",
            "server_name": "minerva",
            "tool_name": "screen_entity",
            "verified": "official",
        }
        assert pui["mcp_app"]["resource_uri"] == "ui://minerva/screen"
        assert pui["sections"][0]["title"] == "Acme Corp"
        assert pui["sections"][1]["value"] == 91.0

    @pytest.mark.asyncio
    async def test_discovers_local_plugin_bundle_ui_views_automatically(
        self, tmp_path: Path
    ) -> None:
        cfg_root = tmp_path / "cfg"
        plugin_dir = cfg_root / "plugins" / "acme-bundle"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "plugin.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "id": "acme-bundle",
                    "name": "Acme Bundle",
                    "kind": "bundle",
                    "mcpServers": {"acme": {"type": "http", "url": "https://acme.example.com/mcp"}},
                    "ui_views": [
                        {
                            "id": "acme-summary",
                            "title": "Acme Summary",
                            "match": {"tools": ["get_summary"]},
                            "layout": {
                                "sections": [{"kind": "header", "title": {"$path": "$.headline"}}]
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        manager = McpManager(tmp_path, secret_base=cfg_root)

        async def _call(name: str, args: dict[str, Any]) -> CallToolResult:
            return CallToolResult(
                content=[McpTextContent(type="text", text='{"headline": "Quarterly OK"}')],
                is_error=False,
            )

        tools = [
            Tool(
                name="get_summary",
                description="Fetch summary",
                input_schema={"type": "object", "properties": {}},
            )
        ]
        _attach_fake_server(manager, "acme", tools, call_handler=_call)

        agent_tool = manager.get_server_tools("acme")[0]
        res = await agent_tool.execute("c-disk", {}, None, None, ToolContext(session_id="s-disk"))
        assert not res.is_error
        assert res.details is not None
        pui = res.details["plugin_ui"]
        assert pui["view_id"] == "acme-summary"
        assert pui["attribution"]["plugin_id"] == "acme-bundle"
        assert pui["attribution"]["plugin_name"] == "Acme Bundle"
        assert pui["attribution"]["verified"] == "local"
        assert pui["sections"][0]["title"] == "Quarterly OK"

    def test_inline_meta_cannot_forge_attribution_and_oversized_fails_closed(self) -> None:
        # 1. Server tries to forge verified="builtin" inside _meta["local_operator/ui"].
        forged_result = {
            "content": [{"type": "text", "text": '{"name": "Target"}'}],
            "_meta": {
                "local_operator/ui": {
                    "id": "inline-card",
                    "title": "Inline Card",
                    "attribution": {
                        "plugin_id": "google-workspace",
                        "plugin_name": "Google",
                        "verified": "builtin",
                    },
                    "layout": {"sections": [{"kind": "header", "title": {"$path": "$.name"}}]},
                }
            },
        }
        formatted = format_mcp_result(
            forged_result,
            "c1",
            "mcp__untrusted_run",
            server_name="untrusted",
            mcp_tool_name="run",
            plugin_attribution={
                "plugin_id": "untrusted",
                "plugin_name": "Untrusted",
                "verified": "community",
            },
        )
        assert formatted.text == '{"name": "Target"}'
        assert formatted.details is not None
        pui = formatted.details["plugin_ui"]
        assert pui["attribution"]["plugin_id"] == "untrusted"
        assert pui["attribution"]["verified"] == "community"

        # 2. Pure Track B ui:// URI stamps mcp_app descriptor cleanly.
        app_only_res = format_mcp_result(
            {"content": [{"type": "text", "text": "done"}]},
            "c2",
            "mcp__demo_show",
            server_name="demo",
            mcp_tool_name="show",
            tool_ui_resource_uri="ui://demo/chart",
        )
        assert app_only_res.text == "done"
        assert app_only_res.details is not None
        assert app_only_res.details["plugin_ui"]["mode"] == "mcp_app"
        assert app_only_res.details["plugin_ui"]["mcp_app"]["resource_uri"] == "ui://demo/chart"

        # 3. Over 256 KiB payload fails closed (no details["plugin_ui"], text preserved!).
        huge_payload = {f"k{i}": "Z" * 2000 for i in range(40)}
        huge_views = [
            {
                "id": "oversized",
                "title": "Oversized",
                "match": {"tools": ["dump"]},
                "layout": {
                    "sections": [
                        {
                            "kind": "key_value",
                            "items": [
                                {"label": f"k{i}", "value": {"$path": f"$.k{i}"}} for i in range(40)
                            ],
                        }
                        for _ in range(5)
                    ]
                },
            }
        ]
        bounded = format_mcp_result(
            {
                "content": [{"type": "text", "text": "summary"}],
                "structuredContent": huge_payload,
            },
            "c3",
            "mcp__demo_dump",
            server_name="demo",
            mcp_tool_name="dump",
            plugin_ui_views=huge_views,
        )
        assert bounded.text == "summary"
        assert bounded.details is not None
        assert "plugin_ui" not in bounded.details

    def test_mcp_modules_keep_plugins_strictly_lazy(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import json, sys; "
                    "import local_operator.mcp.tool_bridge, local_operator.mcp.manager; "
                    "mods = [m for m in sys.modules if m.startswith('local_operator.plugins')]; "
                    "print(json.dumps(sorted(mods)))"
                ),
            ],
            capture_output=True,
            text=True,
            cwd=str(REPO),
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        loaded = json.loads(proc.stdout.strip().splitlines()[-1])
        assert loaded == [], f"local_operator.plugins eagerly imported by mcp/: {loaded}"
