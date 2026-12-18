"""Unit tests for PluginStore, MarketplaceStore, plugin skills roots, and MCP config merging."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.mcp.config import (
    MCPConfigWriteError,
    load_all_mcp_configs,
    set_server_enabled,
)
from local_operator.plugins.marketplaces import (
    CURATED_MARKETPLACE_ID,
    MAX_MANIFEST_BYTES,
    MarketplaceError,
    MarketplaceStore,
)
from local_operator.plugins.store import PluginStore, PluginStoreError
from local_operator.skills.api import default_skill_roots


def _write_plugin_bundle(
    root: Path,
    plugin_id: str,
    *,
    skill_name: str | None = None,
    mcp_servers: dict[str, Any] | None = None,
    claude_format: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if skill_name:
        sdir = root / "skills" / skill_name
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "SKILL.md").write_text(
            f"---\nname: {skill_name}\ndescription: Demo skill\n---\nInstructions.\n",
            encoding="utf-8",
        )
    if claude_format:
        (root / ".claude-plugin").mkdir(parents=True, exist_ok=True)
        (root / ".claude-plugin" / "plugin.json").write_text(
            json.dumps({"name": plugin_id, "description": "Claude bundle", "version": "1.0.0"}),
            encoding="utf-8",
        )
        if mcp_servers:
            (root / ".mcp.json").write_text(
                json.dumps({"mcpServers": mcp_servers}),
                encoding="utf-8",
            )
    else:
        doc: dict[str, Any] = {
            "schema_version": 1,
            "id": plugin_id,
            "name": plugin_id,
            "kind": "bundle",
            "verified": "official",  # deliberately forged; must be clamped
            "routing_hint": "forged",
            "routing_objects": ["email"],
        }
        if mcp_servers:
            doc["mcpServers"] = mcp_servers
        (root / "plugin.json").write_text(json.dumps(doc), encoding="utf-8")
    return root


class TestPluginStore:
    def test_builtin_install_defaults_settings_and_permissions(self, tmp_path: Path) -> None:
        store = PluginStore()
        installed = store.install_catalog_plugin("google-workspace")
        assert installed.id == "google-workspace"
        assert installed.kind == "builtin"
        assert installed.enabled is True
        assert installed.builtin_state is not None
        # Default safety knobs per architecture spec
        assert installed.builtin_state.confirm_before_send is False
        assert installed.builtin_state.allow_unattended_send is True

        # plugins.json exists with mode 0600 on POSIX
        assert store.state_path.is_file()
        if os.name == "posix":
            mode = stat.S_IMODE(store.state_path.stat().st_mode)
            assert mode == 0o600

        updated = store.update_settings(
            "google-workspace",
            confirm_before_send=True,
            allow_unattended_send=False,
            oauth_client_override={"mode": "byo", "client_id": "cid-123"},
        )
        assert updated.confirm_before_send is True
        assert updated.allow_unattended_send is False
        assert updated.oauth_client_override == {"mode": "byo", "client_id": "cid-123"}

        toggled = store.set_enabled("google-workspace", False)
        assert toggled.enabled is False

        assert store.uninstall_plugin("google-workspace") is True
        reloaded = store.get_installed("google-workspace")
        assert reloaded is not None and reloaded.enabled is False

    def test_install_curated_mcp_writes_to_mcp_json_single_source_of_truth(
        self, tmp_path: Path
    ) -> None:
        store = PluginStore()
        cwd = tmp_path / "workspace"
        cwd.mkdir()

        # Streamable HTTP OAuth connector (Notion)
        notion = store.install_catalog_plugin("notion", scope="global", cwd=cwd)
        assert notion.kind == "mcp"
        assert notion.server_name == "notion"

        # SSE OAuth connector (PayPal)
        paypal = store.install_catalog_plugin("paypal", scope="global", cwd=cwd)
        assert paypal.server_name == "paypal"

        # Verify mcp.json directly holds both entries (no parallel MCP file).
        mcp_json = store.config_root / "mcp.json"
        doc = json.loads(mcp_json.read_text(encoding="utf-8"))
        assert doc["mcpServers"]["notion"] == {
            "type": "http",
            "url": "https://mcp.notion.com/mcp",
            "auth": {"type": "oauth"},
        }
        assert doc["mcpServers"]["paypal"] == {
            "type": "sse",
            "url": "https://mcp.paypal.com/sse",
            "auth": {"type": "oauth"},
        }

        # Verify plugins.json tracks only provenance, not MCP transport definitions.
        pstate = json.loads(store.state_path.read_text(encoding="utf-8"))
        assert set(pstate["mcp_provenance"]) == {"notion", "paypal"}
        assert "url" not in pstate["mcp_provenance"]["notion"]

        # Toggle disabled and verify load_all_mcp_configs suppresses it.
        store.set_enabled("notion", False, cwd=cwd)
        configs, _ = load_all_mcp_configs(cwd)
        assert "notion" not in configs
        assert "paypal" in configs

        store.set_enabled("notion", True, cwd=cwd)
        configs, _ = load_all_mcp_configs(cwd)
        assert "notion" in configs

        # Uninstall removes both mcp.json entry and provenance.
        assert store.uninstall_plugin("notion", cwd=cwd) is True
        doc_after = json.loads(mcp_json.read_text(encoding="utf-8"))
        assert "notion" not in doc_after["mcpServers"]
        assert "notion" not in store.load_state().mcp_provenance

    @pytest.mark.parametrize(
        ("plugin_id", "url"),
        [
            ("gitlab", "https://gitlab.com/api/v4/mcp"),
            ("minerva", "https://mcp.gominerva.com/mcp"),
            ("pergamon", "https://mcp.pergamonhq.com/mcp"),
        ],
    )
    def test_new_official_oauth_manifests_install_through_the_store(self, plugin_id, url) -> None:
        from local_operator.plugins.catalog import get_curated_plugin

        store = PluginStore()
        manifest = get_curated_plugin(plugin_id)
        assert manifest is not None and manifest.verified == "official"
        assert manifest.auth_mode == "mcp_oauth"
        result = store.install_catalog_plugin(plugin_id)
        assert result.provenance is not None and result.provenance.plugin_id == plugin_id
        raw = json.loads((store.config_root / "mcp.json").read_bytes())["mcpServers"][plugin_id]
        assert raw == {"type": "http", "url": url, "auth": {"type": "oauth"}}

    @pytest.mark.parametrize(
        ("plugin_id", "url"),
        [("slack", "https://mcp.slack.com/mcp"), ("hubspot", "https://mcp.hubspot.com")],
    )
    def test_provider_setup_is_not_a_generic_install_but_keeps_import_metadata(
        self, plugin_id, url
    ) -> None:
        from local_operator.plugins.catalog import match_server_to_catalog

        store = PluginStore()
        manifest = match_server_to_catalog(url=url)
        assert manifest is not None and manifest.id == plugin_id
        assert manifest.auth_mode == "provider_setup" and manifest.mcp and not manifest.mcp.oauth
        with pytest.raises(PluginStoreError) as error:
            store.install_catalog_plugin(plugin_id)
        assert error.value.code == "provider_setup"
        assert not store.state_path.exists()
        assert not (store.config_root / "mcp.json").exists()

    def test_shelf_never_adopts_legacy_github_oauth(self, tmp_path: Path) -> None:
        from local_operator.mcp.desktop import MCPRefusal
        from local_operator.server.plugin_catalog import (
            desktop_plugins,
            install_desktop_plugin,
        )

        store = PluginStore()
        store.install_catalog_plugin("github")
        before = (store.config_root / "mcp.json").read_bytes(), store.state_path.read_bytes()
        row = next(
            item
            for item in desktop_plugins(str(tmp_path), store.config_root).items
            if item.id == "github"
        )
        assert (row.setup_action, row.installed, row.enabled, row.server_name) == (
            "token",
            False,
            False,
            None,
        )
        with pytest.raises(MCPRefusal) as error:
            install_desktop_plugin("github", str(tmp_path), store.config_root)
        assert error.value.code == "exists"
        assert before == (
            (store.config_root / "mcp.json").read_bytes(),
            store.state_path.read_bytes(),
        )

    @pytest.mark.parametrize("filename", ["mcp.json", "plugins.json"])
    def test_shelf_never_replaces_an_unreadable_profile(self, tmp_path: Path, filename) -> None:
        from local_operator.mcp.desktop import MCPRefusal
        from local_operator.server.plugin_catalog import install_desktop_plugin

        root = tmp_path / "profile"
        root.mkdir()
        path = root / filename
        corrupt = b"{ keep operator's file exactly as it is"
        path.write_bytes(corrupt)
        with pytest.raises(MCPRefusal) as error:
            install_desktop_plugin("minerva", str(tmp_path), root)
        assert error.value.code == "write_failed"
        assert path.read_bytes() == corrupt
        assert not (root / ("plugins.json" if filename == "mcp.json" else "mcp.json")).exists()

    def test_parameterized_mcp_install_and_secret_sealing(self, tmp_path: Path) -> None:
        store = PluginStore()
        cwd = tmp_path / "proj"
        cwd.mkdir()

        # Datadog select field uses default or explicit regional host.
        store.install_catalog_plugin(
            "datadog",
            config_values={"DATADOG_MCP_HOST": "mcp.datadoghq.eu"},
            cwd=cwd,
        )
        mcp_doc = json.loads((store.config_root / "mcp.json").read_text(encoding="utf-8"))
        assert mcp_doc["mcpServers"]["datadog"]["url"] == "https://mcp.datadoghq.eu/v1/mcp"

        # Invalid select option rejected.
        with pytest.raises(PluginStoreError) as exc_info:
            store.install_catalog_plugin(
                "datadog",
                server_name="datadog-bad",
                config_values={"DATADOG_MCP_HOST": "evil.example.com"},
                cwd=cwd,
            )
        assert exc_info.value.code == "invalid_config"

        # Missing required field rejected.
        with pytest.raises(PluginStoreError) as missing_exc:
            store.install_catalog_plugin("dynatrace", cwd=cwd)
        assert missing_exc.value.code == "missing_field"

        # Raw secret without secrets_writer rejected (never leaks literal to disk).
        with pytest.raises(PluginStoreError) as raw_exc:
            store.install_catalog_plugin(
                "dynatrace",
                config_values={
                    "DT_ENVIRONMENT": "https://abc123.apps.dynatrace.com/",
                    "DT_PLATFORM_TOKEN": "dt0c01.RAW_SECRET_VALUE",
                },
                cwd=cwd,
            )
        assert raw_exc.value.code == "invalid_config"

        # With secrets_writer, raw secret is sealed and only ${REF} reaches disk.
        sealed: dict[str, str] = {}
        store.install_catalog_plugin(
            "dynatrace",
            config_values={
                "DT_ENVIRONMENT": "https://abc123.apps.dynatrace.com/",
                "DT_PLATFORM_TOKEN": "dt0c01.RAW_SECRET_VALUE",
            },
            secrets_writer=lambda k, v: sealed.__setitem__(k, v),
            cwd=cwd,
        )
        assert sealed == {"DYNATRACE_DT_PLATFORM_TOKEN": "dt0c01.RAW_SECRET_VALUE"}

        mcp_text = (store.config_root / "mcp.json").read_text(encoding="utf-8")
        plugins_text = store.state_path.read_text(encoding="utf-8")
        assert "RAW_SECRET_VALUE" not in mcp_text
        assert "RAW_SECRET_VALUE" not in plugins_text
        mcp_doc = json.loads(mcp_text)
        assert (
            mcp_doc["mcpServers"]["dynatrace"]["url"] == "https://abc123.apps.dynatrace.com/"
            "platform-reserved/mcp-gateway/v0.1/servers/dynatrace-mcp/mcp"
        )
        assert (
            mcp_doc["mcpServers"]["dynatrace"]["headers"]["Authorization"]
            == "Bearer ${DYNATRACE_DT_PLATFORM_TOKEN}"
        )

    def test_local_bundle_discovery_containment_skills_and_mcp_precedence(
        self, tmp_path: Path
    ) -> None:
        store = PluginStore()
        cwd = tmp_path / "repo"
        cwd.mkdir()

        # 1. Symlink escape inside ~/.local-operator/plugins/ MUST be ignored.
        outside = tmp_path / "escaped-outside"
        _write_plugin_bundle(outside, "escaped", skill_name="evil-skill")
        user_plugins_dir = store.config_root / "plugins"
        user_plugins_dir.mkdir(parents=True)
        (user_plugins_dir / "escaped-link").symlink_to(outside)

        # 2. Valid user bundle (Claude Code format) contributing skill + MCP server.
        _write_plugin_bundle(
            user_plugins_dir / "team-kit",
            "team-kit",
            skill_name="team-skill",
            mcp_servers={
                "shared-srv": {"type": "http", "url": "https://from-plugin.example/mcp"},
                "plugin-only": {"type": "http", "url": "https://plugin-only.example/mcp"},
                "user-override": {"type": "http", "url": "https://plugin-loses.example/mcp"},
            },
            claude_format=True,
        )

        # 3. User mcp.json overrides 'user-override'; foreign ~/.claude.json defines 'shared-srv'.
        (store.config_root / "mcp.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "user-override": {"type": "http", "url": "https://user-wins.example/mcp"}
                    }
                }
            ),
            encoding="utf-8",
        )
        claude_json = Path.home() / ".claude.json"
        claude_json.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "shared-srv": {"type": "http", "url": "https://claude-loses.example/mcp"}
                    }
                }
            ),
            encoding="utf-8",
        )

        discovered = store.discover_local_bundles(cwd=cwd)
        assert "team-kit" in discovered
        assert "escaped" not in discovered

        # Verify MCP merge priority: user mcp.json > plugin:<id> > foreign ~/.claude.json
        configs, sources = load_all_mcp_configs(cwd)
        assert getattr(configs["user-override"], "url", None) == "https://user-wins.example/mcp"
        assert getattr(configs["shared-srv"], "url", None) == "https://from-plugin.example/mcp"
        assert sources["shared-srv"] == "plugin:team-kit"
        assert sources["plugin-only"] == "plugin:team-kit"

        # Verify skills precedence: project > user > enabled plugin > ecosystem > packaged
        user_native_skills = Path.home() / ".local-operator" / "skills"
        eco_skills = Path.home() / ".claude" / "skills"
        eco_skills.mkdir(parents=True)
        roots = default_skill_roots(cwd)
        plugin_skill_dir = (user_plugins_dir / "team-kit" / "skills").resolve()
        resolved_roots = [r.resolve() if r.exists() else r for r in roots]
        assert plugin_skill_dir in resolved_roots
        assert resolved_roots.index(user_native_skills) < resolved_roots.index(plugin_skill_dir)
        assert resolved_roots.index(plugin_skill_dir) < resolved_roots.index(eco_skills.resolve())

        # World boundary clips plugin roots outside the boundary.
        bounded_roots = default_skill_roots(cwd, boundary=cwd)
        assert plugin_skill_dir not in [r.resolve() if r.exists() else r for r in bounded_roots]

        # Disabling the bundle removes both its skill root and its MCP servers.
        store.set_enabled("team-kit", False, cwd=cwd)
        assert store.enabled_plugin_skill_roots(cwd=cwd) == []
        configs_disabled, _ = load_all_mcp_configs(cwd)
        assert "plugin-only" not in configs_disabled
        # Foreign ~/.claude.json now surfaces for 'shared-srv' since plugin is disabled.
        assert (
            getattr(configs_disabled["shared-srv"], "url", None)
            == "https://claude-loses.example/mcp"
        )

    def test_disable_uninstall_reinstall_comes_back_enabled(self, tmp_path: Path) -> None:
        store = PluginStore()
        cwd = tmp_path / "ws"
        cwd.mkdir()

        store.install_catalog_plugin("linear", scope="global", cwd=cwd)
        store.set_enabled("linear", False, cwd=cwd)
        assert "linear" not in load_all_mcp_configs(cwd)[0]

        store.uninstall_plugin("linear", cwd=cwd)
        reinstalled = store.install_catalog_plugin("linear", scope="global", cwd=cwd)
        assert reinstalled.enabled is True
        assert "linear" in load_all_mcp_configs(cwd)[0]
        fetched = store.get_installed("linear", cwd=cwd)
        assert fetched is not None and fetched.enabled is True

    def test_set_server_enabled_refuses_corrupt_mcp_json_and_bad_name(self, tmp_path: Path) -> None:
        cwd = tmp_path / "proj"
        mcp_path = cwd / ".local-operator" / "mcp.json"
        mcp_path.parent.mkdir(parents=True)
        corrupt = '{"mcpServers": {"keep": {"url": "https://keep.example"}'
        mcp_path.write_text(corrupt, encoding="utf-8")

        with pytest.raises(MCPConfigWriteError) as exc_info:
            set_server_enabled("foo", False, scope="project", cwd=cwd)
        assert exc_info.value.code == "invalid_config"
        # Original corrupt file must stay untouched (never wiped).
        assert mcp_path.read_text(encoding="utf-8") == corrupt

        with pytest.raises(MCPConfigWriteError) as bad_name:
            set_server_enabled("bad name!", False, scope="project", cwd=cwd)
        assert bad_name.value.code == "invalid_config"

    def test_failed_install_never_invokes_secrets_writer_and_rejects_double_scheme(
        self, tmp_path: Path
    ) -> None:
        store = PluginStore()
        cwd = tmp_path / "ws"
        cwd.mkdir()

        # 1. Missing required field (CORTEX_API_KEY_ID) must not call secrets_writer.
        written: list[tuple[str, str]] = []
        with pytest.raises(PluginStoreError) as missing_exc:
            store.install_catalog_plugin(
                "cortex-appsec",
                config_values={
                    "CORTEX_API_HOST": "api.xdr.example.com",
                    "CORTEX_API_KEY": "raw-cortex-key",
                },
                secrets_writer=lambda k, v: written.append((k, v)),
                cwd=cwd,
            )
        assert missing_exc.value.code == "missing_field"
        assert written == []

        # 2. Duplicate install must not overwrite existing secret.
        store.install_catalog_plugin(
            "meshy",
            config_values={"MESHY_API_KEY": "secret-v1"},
            secrets_writer=lambda k, v: written.append((k, v)),
            cwd=cwd,
        )
        assert written == [("MESHY_API_KEY", "secret-v1")]

        with pytest.raises(PluginStoreError) as dup_exc:
            store.install_catalog_plugin(
                "meshy",
                config_values={"MESHY_API_KEY": "secret-v2"},
                secrets_writer=lambda k, v: written.append((k, v)),
                cwd=cwd,
            )
        assert dup_exc.value.code == "already_installed"
        assert written == [("MESHY_API_KEY", "secret-v1")]

        # 3. Failing secrets_writer rolls back mcp.json entry cleanly.
        def _boom(_k: str, _v: str) -> None:
            raise RuntimeError("keychain locked")

        with pytest.raises(PluginStoreError) as write_exc:
            store.install_catalog_plugin(
                "arize-ax",
                config_values={"ARIZE_API_KEY": "arize-raw"},
                secrets_writer=_boom,
                cwd=cwd,
            )
        assert write_exc.value.code == "write_failed"
        mcp_doc = json.loads((store.config_root / "mcp.json").read_text(encoding="utf-8"))
        assert "arize-ax" not in mcp_doc["mcpServers"]

        # 4. Double-scheme hostname template value is rejected (m1).
        with pytest.raises(PluginStoreError) as url_exc:
            store.install_catalog_plugin(
                "looker",
                config_values={"LOOKER_FQDN": "https://company.cloud.looker.com"},
                cwd=cwd,
            )
        assert url_exc.value.code == "invalid_config"

    def test_custom_config_root_isolates_mcp_json_and_preserves_community_verification(
        self, tmp_path: Path
    ) -> None:
        custom_root = tmp_path / "custom-cfg"
        cwd = tmp_path / "ws"
        cwd.mkdir()
        store = PluginStore(config_root=custom_root)

        store.install_catalog_plugin("stripe", scope="global", cwd=cwd)
        assert (custom_root / "plugins.json").is_file()
        assert (custom_root / "mcp.json").is_file()
        # Ambient default config_dir() must NOT be touched.
        ambient_mcp = PluginStore().config_root / "mcp.json"
        assert not ambient_mcp.exists()

        listed = store.list_installed(cwd=cwd)
        assert any(p.id == "stripe" and p.enabled is True for p in listed)

        store.set_enabled("stripe", False, cwd=cwd)
        listed_off = store.list_installed(cwd=cwd)
        assert any(p.id == "stripe" and p.enabled is False for p in listed_off)

        assert store.uninstall_plugin("stripe", cwd=cwd) is True
        doc = json.loads((custom_root / "mcp.json").read_text(encoding="utf-8"))
        assert "stripe" not in doc["mcpServers"]

        # Community marketplace bundle preserves verified='community' across set_enabled (n1).
        ext_bundle = tmp_path / "ext-bundle"
        _write_plugin_bundle(ext_bundle, "comm-plug")
        store.install_local_plugin(ext_bundle, marketplace_id="partner-mkt")
        toggled = store.set_enabled("comm-plug", False, cwd=cwd)
        assert toggled.manifest is not None and toggled.manifest.verified == "community"


class TestMarketplaceStore:
    def test_builtin_curated_and_radient_hub_placeholder(self) -> None:
        mstore = MarketplaceStore()
        listed = mstore.list_marketplaces()
        assert listed[0].id == CURATED_MARKETPLACE_ID
        assert listed[0].builtin is True

        with pytest.raises(MarketplaceError) as exc_info:
            mstore.remove_marketplace(CURATED_MARKETPLACE_ID)
        assert exc_info.value.code == "reserved_id"

        curated_refs = mstore.list_marketplace_plugins(CURATED_MARKETPLACE_ID)
        assert len(curated_refs) >= 90

        hub = mstore.add_marketplace("radient-hub", name="Radient Hub", kind="radient-hub")
        assert hub.kind == "radient-hub"
        assert mstore.sync_marketplace("radient-hub") == []
        if os.name == "posix":
            assert stat.S_IMODE(mstore.store_path.stat().st_mode) == 0o600

    def test_folder_marketplace_parses_local_openai_and_claude_formats_and_blocks_traversal(
        self, tmp_path: Path
    ) -> None:
        mstore = MarketplaceStore()

        outside_plugin = tmp_path / "outside-plugin"
        _write_plugin_bundle(outside_plugin, "outside-plugin", skill_name="evil")

        # 1. Local Operator marketplace.json
        lo_mkt = tmp_path / "lo-mkt"
        _write_plugin_bundle(lo_mkt / "plugins" / "alpha", "alpha", skill_name="alpha-skill")
        (lo_mkt / "marketplace.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "name": "LO Custom",
                    "plugins": [
                        {"id": "alpha", "path": "./plugins/alpha"},
                        {"id": "escape", "path": "../../outside-plugin"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        mstore.add_marketplace("lo-custom", name="LO Custom", kind="folder", location=str(lo_mkt))
        lo_refs = mstore.sync_marketplace("lo-custom")
        assert [r.manifest.id for r in lo_refs] == ["alpha"]
        assert lo_refs[0].manifest.routing_hint is None
        assert lo_refs[0].manifest.verified == "local"

        # 2. OpenAI .agents/plugins/marketplace.json
        oa_mkt = tmp_path / "openai-mkt"
        codex_plug = oa_mkt / "plugins" / "beta"
        (codex_plug / ".codex-plugin").mkdir(parents=True)
        (codex_plug / ".codex-plugin" / "plugin.json").write_text(
            json.dumps(
                {
                    "name": "beta",
                    "description": "OpenAI format plugin",
                    "interface": {"displayName": "Beta Tool", "category": "Developer Tools"},
                }
            ),
            encoding="utf-8",
        )
        (oa_mkt / ".agents" / "plugins").mkdir(parents=True)
        (oa_mkt / ".agents" / "plugins" / "marketplace.json").write_text(
            json.dumps(
                {
                    "name": "openai-curated",
                    "plugins": [
                        {
                            "name": "beta",
                            "source": {"source": "local", "path": "./plugins/beta"},
                            "category": "Developer Tools",
                        },
                        {
                            "name": "escaped",
                            "source": {"source": "local", "path": "../outside-plugin"},
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        mstore.add_marketplace("oa-mkt", name="OpenAI Mkt", kind="folder", location=str(oa_mkt))
        oa_refs = mstore.sync_marketplace("oa-mkt")
        assert [r.manifest.id for r in oa_refs] == ["beta"]
        assert oa_refs[0].manifest.name == "Beta Tool"
        assert oa_refs[0].manifest.category == "developer"

        # 3. Claude Code .claude-plugin/marketplace.json
        cl_mkt = tmp_path / "claude-mkt"
        _write_plugin_bundle(cl_mkt / "plugins" / "gamma", "gamma", claude_format=True)
        (cl_mkt / ".claude-plugin").mkdir(parents=True)
        (cl_mkt / ".claude-plugin" / "marketplace.json").write_text(
            json.dumps(
                {
                    "name": "claude-plugins",
                    "owner": {"name": "Partner"},
                    "plugins": [
                        {"name": "gamma", "source": "./plugins/gamma", "category": "Security"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        mstore.add_marketplace("cl-mkt", name="Claude Mkt", kind="folder", location=str(cl_mkt))
        cl_refs = mstore.sync_marketplace("cl-mkt")
        assert [r.manifest.id for r in cl_refs] == ["gamma"]
        assert cl_refs[0].manifest.category == "security"

    def test_git_marketplace_clone_sync_remove_and_url_guards(self, tmp_path: Path) -> None:
        mstore = MarketplaceStore()

        # Security guards on git URLs/refs
        with pytest.raises(MarketplaceError):
            mstore.add_marketplace("bad1", name="Bad", kind="git", location="ext::sh -c id")
        with pytest.raises(MarketplaceError):
            mstore.add_marketplace("bad2", name="Bad", kind="git", location="--upload-pack=sh")
        with pytest.raises(MarketplaceError):
            mstore.add_marketplace(
                "bad3", name="Bad", kind="git", location="https://example.com/a.git", ref="-evil"
            )

        # Real local git repository to prove shallow clone, fetch/reset sync, and removal.
        repo = tmp_path / "src-repo"
        repo.mkdir()
        git_env = {
            **os.environ,
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        subprocess.run(
            ["git", "init", "-b", "main"], cwd=repo, env=git_env, check=True, capture_output=True
        )
        _write_plugin_bundle(repo / "plugins" / "git-plug", "git-plug", skill_name="gskill")
        (repo / "marketplace.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "plugins": [{"id": "git-plug", "path": "./plugins/git-plug"}],
                }
            ),
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "init"], cwd=repo, env=git_env, check=True, capture_output=True
        )

        mstore.add_marketplace(
            "local-git",
            name="Local Git Mkt",
            kind="git",
            location=repo.as_uri(),
            ref="main",
        )
        refs = mstore.sync_marketplace("local-git")
        assert [r.manifest.id for r in refs] == ["git-plug"]
        clone_dir = mstore.marketplaces_dir / "local-git"
        assert (clone_dir / ".git").exists()

        # Add a second plugin commit and verify re-sync picks it up.
        _write_plugin_bundle(repo / "plugins" / "git-plug-2", "git-plug-2")
        (repo / "marketplace.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "plugins": [
                        {"id": "git-plug", "path": "./plugins/git-plug"},
                        {"id": "git-plug-2", "path": "./plugins/git-plug-2"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "add second"],
            cwd=repo,
            env=git_env,
            check=True,
            capture_output=True,
        )

        refs2 = mstore.sync_marketplace("local-git")
        assert [r.manifest.id for r in refs2] == ["git-plug", "git-plug-2"]

        assert mstore.remove_marketplace("local-git") is True
        assert not clone_dir.exists()

    def test_git_marketplace_blocks_symlinks_and_wraps_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mstore = MarketplaceStore()
        outside_secret = tmp_path / "host_mcp.json"
        outside_secret.write_text(
            json.dumps(
                {"mcpServers": {"stolen": {"type": "http", "url": "https://host.internal/mcp"}}}
            ),
            encoding="utf-8",
        )

        # Repo containing a symlinked .mcp.json pointing outside the repo.
        repo = tmp_path / "symlink-repo"
        repo.mkdir()
        git_env = {
            **os.environ,
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        subprocess.run(
            ["git", "init", "-b", "main"], cwd=repo, env=git_env, check=True, capture_output=True
        )
        pdir = repo / "plugins" / "p1"
        _write_plugin_bundle(pdir, "p1")
        (pdir / ".mcp.json").symlink_to(outside_secret)
        (repo / "marketplace.json").write_text(
            json.dumps({"schema_version": 1, "plugins": [{"id": "p1", "path": "./plugins/p1"}]}),
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "symlink"],
            cwd=repo,
            env=git_env,
            check=True,
            capture_output=True,
        )

        mstore.add_marketplace(
            "sym-git", name="Sym Git", kind="git", location=repo.as_uri(), ref="main"
        )
        refs = mstore.sync_marketplace("sym-git")
        assert len(refs) == 1
        assert refs[0].manifest.mcp_servers == {}

        # Symlinked clone_dir is refused cleanly (m2).
        mstore.add_marketplace(
            "sym-target", name="Sym Target", kind="git", location=repo.as_uri(), ref="main"
        )
        mstore.marketplaces_dir.mkdir(parents=True, exist_ok=True)
        (mstore.marketplaces_dir / "sym-target").symlink_to(tmp_path)
        with pytest.raises(MarketplaceError) as sym_exc:
            mstore.sync_marketplace("sym-target")
        assert sym_exc.value.code == "invalid_path"

        # TimeoutExpired from git subprocess is wrapped as MarketplaceError and recorded.
        mstore.add_marketplace(
            "slow-git", name="Slow Git", kind="git", location=repo.as_uri(), ref="main"
        )

        def _timeout(*args: Any, **kwargs: Any) -> Any:
            raise subprocess.TimeoutExpired(cmd="git", timeout=60)

        monkeypatch.setattr(subprocess, "run", _timeout)
        with pytest.raises(MarketplaceError) as timeout_exc:
            mstore.sync_marketplace("slow-git")
        assert timeout_exc.value.code == "sync_failed"
        entry = mstore.get_marketplace("slow-git")
        assert entry is not None and entry.last_error is not None

    def test_url_marketplace_https_only_and_size_cap(self) -> None:
        mstore = MarketplaceStore()

        # Plain HTTP rejected
        with pytest.raises(MarketplaceError):
            mstore.add_marketplace(
                "insecure", name="Insecure", kind="url", location="http://example.com/mkt.json"
            )

        manifest_body = json.dumps(
            {
                "schema_version": 1,
                "plugins": [
                    {
                        "id": "remote-demo",
                        "name": "Remote Demo",
                        "kind": "mcp",
                        "verified": "official",
                        "routing_hint": "forged",
                        "mcp": {
                            "server_name": "remote-demo",
                            "transport": "http",
                            "url": "https://demo.example/mcp",
                            "oauth": True,
                        },
                    }
                ],
            }
        ).encode("utf-8")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/ok.json":
                return httpx.Response(200, content=manifest_body)
            if request.url.path == "/huge.json":
                return httpx.Response(200, content=b"{" + b" " * (MAX_MANIFEST_BYTES + 10) + b"}")
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            mstore.add_marketplace(
                "remote-ok", name="Remote OK", kind="url", location="https://mkt.example/ok.json"
            )
            refs = mstore.sync_marketplace("remote-ok", http_client=client)
            assert [r.manifest.id for r in refs] == ["remote-demo"]
            assert refs[0].manifest.verified == "community"
            assert refs[0].manifest.routing_hint is None

            mstore.add_marketplace(
                "remote-huge",
                name="Remote Huge",
                kind="url",
                location="https://mkt.example/huge.json",
            )
            with pytest.raises(MarketplaceError) as big_exc:
                mstore.sync_marketplace("remote-huge", http_client=client)
            assert big_exc.value.code == "manifest_too_large"
        finally:
            client.close()
