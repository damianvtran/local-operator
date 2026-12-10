"""Unit tests for the 11-harness MCP integration migration scanner and secret-safe sealer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.mcp.config import (
    MCPHttpServerConfig,
    MCPStdioServerConfig,
    add_server,
)
from local_operator.mcp.secret_refs import resolve_config_secrets
from local_operator.plugins.migration import (
    HARNESS_LABELS,
    MIGRATION_AUDIT_SESSION_ID,
    SUPPORTED_HARNESSES,
    apply_harness_migration,
    scan_harness_integrations,
    strip_jsonc,
)
from local_operator.plugins.store import PluginStore
from local_operator.secrets import access


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _populate_all_11_harnesses(home: Path, cwd: Path) -> dict[str, Path]:
    """Create realistic config fixtures for all 11 macOS AI harnesses in isolated dirs."""
    files: dict[str, Path] = {}

    # 1. Claude Desktop
    files["claude-desktop"] = _write(
        home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json",
        json.dumps(
            {
                "mcpServers": {
                    "github": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-github"],
                        "env": {
                            "GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_CANARY_CLAUDE_DESKTOP_001",
                            "NODE_ENV": "production",
                        },
                    },
                    "notion": {
                        "type": "http",
                        "url": "https://mcp.notion.com/mcp",
                    },
                }
            }
        ),
    )

    # 2. Claude Code (global + project + .mcp.json + .claude/.mcp.json + installed_plugins.json)
    claude_plugin_dir = home / ".claude" / "plugins" / "cache" / "demo-plugin"
    files["claude-code-plugin-mcp"] = _write(
        claude_plugin_dir / ".mcp.json",
        json.dumps(
            {
                "mcpServers": {
                    "claude-plugin-srv": {
                        "command": "${CLAUDE_PLUGIN_ROOT}/bin/server",
                        "args": ["--root", "${CLAUDE_PLUGIN_ROOT}"],
                        "env": {"PLUGIN_TOKEN": "sk-CANARY_CLAUDE_PLUGIN_002"},
                    }
                }
            }
        ),
    )
    files["claude-code-installed"] = _write(
        home / ".claude" / "plugins" / "installed_plugins.json",
        json.dumps(
            {
                "version": 2,
                "plugins": {
                    "demo-plugin@local": [{"scope": "user", "installPath": str(claude_plugin_dir)}]
                },
            }
        ),
    )
    files["claude-code-global"] = _write(
        home / ".claude.json",
        json.dumps(
            {
                "mcpServers": {
                    "linear": {"type": "http", "url": "https://mcp.linear.app/mcp"},
                },
                "projects": {
                    str(cwd): {
                        "mcpServers": {
                            "proj-cc": {
                                "command": "uvx",
                                "args": ["proj-cc-mcp"],
                                "env": {"PROJ_KEY": "sk-CANARY_CLAUDE_PROJ_003"},
                            }
                        }
                    }
                },
            }
        ),
    )
    files["claude-code-dotmcp"] = _write(
        cwd / ".mcp.json",
        json.dumps({"mcpServers": {"repo-mcp": {"command": "python3", "args": ["srv.py"]}}}),
    )
    files["claude-code-dotclaude"] = _write(
        cwd / ".claude" / ".mcp.json",
        json.dumps({"mcpServers": {"claude-local": {"command": "node", "args": ["local.js"]}}}),
    )

    # 3. Cursor (duplicate github to test dedupe + ${env:VAR} + ${workspaceFolder})
    files["cursor-global"] = _write(
        home / ".cursor" / "mcp.json",
        json.dumps(
            {
                "mcpServers": {
                    "github": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-github"],
                        "env": {
                            "GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_CANARY_CLAUDE_DESKTOP_001",
                            "NODE_ENV": "production",
                        },
                    },
                    "cursor-ref": {
                        "command": "npx",
                        "args": ["cursor-tool", "${workspaceFolder}"],
                        "env": {"EXISTING_KEY": "${env:PRE_EXISTING_SECRET}"},
                    },
                }
            }
        ),
    )
    files["cursor-project"] = _write(
        cwd / ".cursor" / "mcp.json",
        json.dumps(
            {
                "mcpServers": {
                    "cursor-proj": {
                        "command": "node",
                        "args": ["${workspaceFolder}/mcp.js"],
                    }
                }
            }
        ),
    )

    # 4. Windsurf (serverUrl -> url)
    files["windsurf"] = _write(
        home / ".codeium" / "windsurf" / "mcp_config.json",
        json.dumps(
            {
                "mcpServers": {
                    "windsurf-remote": {
                        "serverUrl": "https://windsurf.example.com/mcp",
                        "headers": {"Authorization": "Bearer sk-CANARY_WINDSURF_004"},
                    }
                }
            }
        ),
    )

    # 5. VS Code (User/mcp.json, User/settings.json, <cwd>/.vscode/mcp.json + ${input:...})
    files["vscode-user-mcp"] = _write(
        home / "Library" / "Application Support" / "Code" / "User" / "mcp.json",
        json.dumps(
            {
                "inputs": [{"id": "vscode_pat", "type": "promptString", "password": True}],
                "servers": {
                    "vscode-input-srv": {
                        "type": "stdio",
                        "command": "npx",
                        "args": ["-y", "example-vscode-mcp"],
                        "env": {"API_TOKEN": "${input:vscode_pat}"},
                    }
                },
            }
        ),
    )
    files["vscode-settings"] = _write(
        home / "Library" / "Application Support" / "Code" / "User" / "settings.json",
        """{
          // VS Code JSONC comment with URL https://example.com/keep
          "editor.fontSize": 13,
          "mcp": {
            "servers": {
              "vscode-settings-srv": {
                "url": "https://vscode-settings.example.com/mcp",
              },
            },
          },
        }""",
    )
    files["vscode-workspace"] = _write(
        cwd / ".vscode" / "mcp.json",
        json.dumps(
            {
                "servers": {
                    "vscode-ws-srv": {
                        "command": "python3",
                        "args": ["${workspaceFolder}/ws_mcp.py"],
                    }
                }
            }
        ),
    )

    # 6. Antigravity (+ plugin mcp_config.json with ${PLUGIN_ROOT})
    files["antigravity-main"] = _write(
        home / ".gemini" / "antigravity" / "mcp_config.json",
        json.dumps(
            {
                "mcpServers": {
                    "ag-http": {"serverUrl": "https://ag.example.com/mcp"},
                }
            }
        ),
    )
    files["antigravity-config"] = _write(
        home / ".gemini" / "config" / "mcp_config.json",
        json.dumps(
            {
                "mcpServers": {
                    "ag-cfg": {"httpUrl": "https://ag-cfg.example.com/mcp"},
                }
            }
        ),
    )
    ag_plugin_dir = home / ".gemini" / "config" / "plugins" / "custom-ag"
    files["antigravity-plugin"] = _write(
        ag_plugin_dir / "mcp_config.json",
        json.dumps(
            {
                "mcpServers": {
                    "ag-plugin-srv": {
                        "command": "${PLUGIN_ROOT}/run.sh",
                        "args": ["--dir", "${PLUGIN_ROOT}"],
                    }
                }
            }
        ),
    )

    # 7. Codex (TOML with tool_timeout_sec, http_headers, env_http_headers, bearer_token_env_var)
    files["codex-global"] = _write(
        home / ".codex" / "config.toml",
        """
[mcp_servers.codex_remote]
url = "https://codex.example.com/mcp"
tool_timeout_sec = 45
bearer_token_env_var = "CODEX_BEARER_TOKEN"

[mcp_servers.codex_remote.http_headers]
X-Inline-Secret = "sk-CANARY_CODEX_005"

[mcp_servers.codex_remote.env_http_headers]
X-Env-Header = "CODEX_ENV_KEY"
""".strip() + "\n",
    )
    files["codex-project"] = _write(
        cwd / ".codex" / "config.toml",
        """
[mcp_servers.codex_local]
command = "uvx"
args = ["codex-local-mcp"]
tool_timeout_sec = 120
""".strip() + "\n",
    )

    # 8. Gemini CLI (httpUrl -> http; bare url -> sse)
    files["gemini-global"] = _write(
        home / ".gemini" / "settings.json",
        json.dumps(
            {
                "mcpServers": {
                    "gemini-http": {"httpUrl": "https://gemini.example.com/mcp"},
                    "gemini-sse": {"url": "https://gemini.example.com/sse"},
                }
            }
        ),
    )
    files["gemini-project"] = _write(
        cwd / ".gemini" / "settings.json",
        json.dumps({"mcpServers": {"gemini-proj-sse": {"url": "https://proj.example.com/sse"}}}),
    )

    # 9. OpenCode (JSONC with comments/trailing commas, command list, environment -> env)
    files["opencode-global"] = _write(
        home / ".config" / "opencode" / "opencode.jsonc",
        """{
          /* multi-line comment with https://ignored.example/comment */
          "mcp": {
            "opencode-local": {
              "type": "local",
              "command": ["npx", "-y", "opencode-mcp-pkg", "--port", "9000"],
              "environment": {
                "OPENCODE_KEY": "sk-CANARY_OPENCODE_006",
                "OPENCODE_REF": "{env:EXISTING_OC_VAR}",
              },
            },
            "opencode-remote": {
              "type": "remote",
              "url": "https://opencode.example.com/mcp", // inline comment after URL
            },
          },
        }""",
    )
    files["opencode-project"] = _write(
        cwd / "opencode.json",
        json.dumps(
            {
                "mcp": {
                    "servers": {
                        "opencode-proj": {
                            "type": "local",
                            "command": ["python3", "oc_proj.py"],
                        }
                    }
                }
            }
        ),
    )

    # 10. Cline (VS Code globalStorage + ~/.cline/data/settings)
    files["cline-vscode"] = _write(
        home
        / "Library"
        / "Application Support"
        / "Code"
        / "User"
        / "globalStorage"
        / "saoudrizwan.claude-dev"
        / "settings"
        / "cline_mcp_settings.json",
        json.dumps(
            {
                "mcpServers": {
                    "cline-srv": {
                        "command": "npx",
                        "args": ["-y", "cline-mcp"],
                        "env": {"CLINE_SECRET": "sk-CANARY_CLINE_007"},
                    }
                }
            }
        ),
    )
    files["cline-cli"] = _write(
        home / ".cline" / "data" / "settings" / "cline_mcp_settings.json",
        json.dumps(
            {
                "mcpServers": {
                    "cline-disabled": {
                        "command": "node",
                        "args": ["disabled.js"],
                        "disabled": True,
                    }
                }
            }
        ),
    )

    # 11. Roo Code (VS Code globalStorage + <cwd>/.roo/mcp.json)
    files["roo-vscode"] = _write(
        home
        / "Library"
        / "Application Support"
        / "Code"
        / "User"
        / "globalStorage"
        / "rooveterinaryinc.roo-cline"
        / "settings"
        / "mcp_settings.json",
        json.dumps(
            {
                "mcpServers": {
                    "roo-srv": {
                        "type": "streamableHttp",
                        "url": "https://roo.example.com/mcp",
                        "headers": {"X-Roo-Key": "sk-CANARY_ROO_008"},
                    }
                }
            }
        ),
    )
    files["roo-project"] = _write(
        cwd / ".roo" / "mcp.json",
        json.dumps({"mcpServers": {"roo-proj": {"command": "uvx", "args": ["roo-proj-mcp"]}}}),
    )

    return files


class TestJsoncStripping:
    def test_preserves_urls_and_strips_comments_and_trailing_commas(self) -> None:
        raw = """{
          // line comment
          "url": "https://mcp.example.com/v1/*not-a-comment*/",
          /* block comment */
          "items": [1, 2, 3,],
        }"""
        parsed = json.loads(strip_jsonc(raw))
        assert parsed == {
            "url": "https://mcp.example.com/v1/*not-a-comment*/",
            "items": [1, 2, 3],
        }


class TestAllElevenHarnessesScan:
    def test_scans_all_11_harnesses_dedupes_matches_catalog_and_leaks_zero_secrets(
        self, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        cwd = tmp_path / "project"
        cfg_root = tmp_path / "lo-config"
        cwd.mkdir(parents=True)

        foreign_files = _populate_all_11_harnesses(home, cwd)
        before_hashes = {key: _sha256(path) for key, path in foreign_files.items()}

        scan = scan_harness_integrations(home_dir=home, cwd=cwd, config_root=cfg_root)

        assert len(SUPPORTED_HARNESSES) == 11
        assert set(HARNESS_LABELS.keys()) == set(SUPPORTED_HARNESSES)
        assert set(scan.detected_harnesses) == set(SUPPORTED_HARNESSES)
        assert len(scan.harnesses) == 11
        assert all(summary.detected for summary in scan.harnesses)

        # Foreign files must remain byte-for-byte untouched.
        for key, path in foreign_files.items():
            assert _sha256(path) == before_hashes[key], f"{key} was mutated!"

        # Zero secret leakage anywhere in serialized scan output!
        dumped_scan = scan.model_dump_json()
        for canary in (
            "CANARY_CLAUDE_DESKTOP_001",
            "CANARY_CLAUDE_PLUGIN_002",
            "CANARY_CLAUDE_PROJ_003",
            "CANARY_WINDSURF_004",
            "CANARY_CODEX_005",
            "CANARY_OPENCODE_006",
            "CANARY_CLINE_007",
            "CANARY_ROO_008",
        ):
            assert canary not in dumped_scan, f"secret canary {canary} leaked into scan!"

        by_name = {c.name: c for c in scan.candidates}

        # Deduplication: identical github server in claude-desktop + cursor merges into one.
        github = by_name["github"]
        assert github.sources == ["claude-desktop", "cursor"]
        assert len(github.source_paths) == 2
        assert github.catalog_id == "github"
        assert github.catalog_name == "GitHub"
        assert github.catalog_category is not None
        assert github.env_keys == ["GITHUB_PERSONAL_ACCESS_TOKEN", "NODE_ENV"]
        gh_hints = {h.name: h for h in github.secrets}
        assert "GITHUB_PERSONAL_ACCESS_TOKEN" in gh_hints
        assert gh_hints["GITHUB_PERSONAL_ACCESS_TOKEN"].has_inline_value is True
        assert gh_hints["GITHUB_PERSONAL_ACCESS_TOKEN"].location == "env"
        # NODE_ENV="production" is benign and not flagged as a secret.
        assert "NODE_ENV" not in gh_hints

        # Claude plugin ${CLAUDE_PLUGIN_ROOT} expansion.
        cc_plugin = by_name["claude-plugin-srv"]
        assert cc_plugin.command == str(
            (home / ".claude" / "plugins" / "cache" / "demo-plugin").resolve() / "bin" / "server"
        )
        assert cc_plugin.args == [
            "--root",
            str((home / ".claude" / "plugins" / "cache" / "demo-plugin").resolve()),
        ]

        # Cursor ${env:VAR} and ${workspaceFolder} normalization.
        cursor_ref = by_name["cursor-ref"]
        assert cursor_ref.args == ["cursor-tool", str(cwd)]
        assert len(cursor_ref.secrets) == 1
        assert cursor_ref.secrets[0].has_inline_value is False
        assert cursor_ref.secrets[0].secret_ref_name == "PRE_EXISTING_SECRET"

        # Windsurf serverUrl -> url.
        windsurf = by_name["windsurf-remote"]
        assert windsurf.transport == "http"
        assert windsurf.url == "https://windsurf.example.com/mcp"
        assert windsurf.secrets[0].location == "header"
        assert windsurf.secrets[0].has_inline_value is True

        # VS Code ${input:...} flagged as input placeholder (NOT inline secret).
        vscode_in = by_name["vscode-input-srv"]
        assert len(vscode_in.secrets) == 1
        assert vscode_in.secrets[0].location == "input"
        assert vscode_in.secrets[0].has_inline_value is False
        assert vscode_in.secrets[0].secret_ref_name is not None

        # Antigravity ${PLUGIN_ROOT} & serverUrl/httpUrl normalization.
        assert by_name["ag-http"].url == "https://ag.example.com/mcp"
        assert by_name["ag-cfg"].url == "https://ag-cfg.example.com/mcp"
        ag_plug = by_name["ag-plugin-srv"]
        assert ag_plug.command == str(
            (home / ".gemini" / "config" / "plugins" / "custom-ag").resolve() / "run.sh"
        )

        # Codex bearer_token_env_var + env_http_headers + inline http_headers.
        codex_r = by_name["codex_remote"]
        codex_hints = {h.name: h for h in codex_r.secrets}
        assert codex_hints["Authorization"].has_inline_value is False
        assert codex_hints["Authorization"].secret_ref_name == "CODEX_BEARER_TOKEN"
        assert codex_hints["X-Env-Header"].has_inline_value is False
        assert codex_hints["X-Env-Header"].secret_ref_name == "CODEX_ENV_KEY"
        assert codex_hints["X-Inline-Secret"].has_inline_value is True

        # Gemini CLI httpUrl -> http vs url -> sse.
        assert by_name["gemini-http"].transport == "http"
        assert by_name["gemini-sse"].transport == "sse"
        assert by_name["gemini-proj-sse"].transport == "sse"

        # OpenCode command list splitting + environment -> env + {env:VAR}.
        oc_local = by_name["opencode-local"]
        assert oc_local.transport == "stdio"
        assert oc_local.command == "npx"
        assert oc_local.args == ["-y", "opencode-mcp-pkg", "--port", "9000"]
        oc_hints = {h.name: h for h in oc_local.secrets}
        assert oc_hints["OPENCODE_KEY"].has_inline_value is True
        assert oc_hints["OPENCODE_REF"].has_inline_value is False
        assert oc_hints["OPENCODE_REF"].secret_ref_name == "EXISTING_OC_VAR"

        # Cline disabled flag preserved; Roo Code streamableHttp -> http.
        assert by_name["cline-disabled"].enabled is False
        assert by_name["roo-srv"].transport == "http"

        # OAuth readiness flags.
        assert by_name["notion"].needs_oauth is True
        assert by_name["linear"].needs_oauth is True
        assert by_name["windsurf-remote"].needs_oauth is False  # has inline Authorization header

    def test_scan_redacts_args_and_url_query_secrets(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        cfg_root = tmp_path / "cfg"
        _write(
            home / ".cursor" / "mcp.json",
            json.dumps(
                {
                    "mcpServers": {
                        "leaky-stdio": {
                            "command": "my-mcp",
                            "args": [
                                "--api-key=CANARY_ARG_EQ",
                                "--token",
                                "CANARY_ARG_NEXT",
                            ],
                        },
                        "leaky-url": {
                            "url": "https://user:CANARY_PASS@example.com/mcp?api_key=CANARY_QUERY",
                        },
                    }
                }
            ),
        )
        scan = scan_harness_integrations(home_dir=home, config_root=cfg_root)
        dumped = scan.model_dump_json()
        for canary in ("CANARY_ARG_EQ", "CANARY_ARG_NEXT", "CANARY_PASS", "CANARY_QUERY"):
            assert canary not in dumped


class TestApplyMigrationAndSealing:
    def test_provider_setup_keeps_explicit_imported_oauth_only(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        home.mkdir()
        source = home / ".claude.json"
        original = {
            "mcpServers": {
                "slack": {"url": "https://mcp.slack.com/mcp"},
                "hubspot": {"url": "https://mcp.hubspot.com", "auth": {"type": "oauth"}},
            }
        }
        source.write_text(json.dumps(original), encoding="utf-8")
        root = tmp_path / "config"
        result = apply_harness_migration(home_dir=home, config_root=root, harnesses=["claude-code"])
        assert result.errors == {}
        assert set(result.imported) == {"slack", "hubspot"}
        assert result.needs_oauth == ["hubspot"]
        stored = json.loads((root / "mcp.json").read_bytes())["mcpServers"]
        assert "auth" not in stored["slack"]
        assert stored["hubspot"]["auth"] == {"type": "oauth"}
        assert json.loads(source.read_bytes()) == original

    def test_apply_seals_into_real_encrypted_store_records_provenance_and_oauth(
        self, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        cwd = tmp_path / "project"
        cfg_root = tmp_path / "lo-config"
        cwd.mkdir(parents=True)

        foreign_files = _populate_all_11_harnesses(home, cwd)
        before_hashes = {k: _sha256(p) for k, p in foreign_files.items()}

        # Pre-seed a colliding unrelated secret in store.db to verify collision-safe naming.
        pre_store = access.open_store(cfg_root, create=True)
        pre_store.initialize()
        pre_store.set("GITHUB_PERSONAL_ACCESS_TOKEN", b"unrelated-existing-secret")

        res = apply_harness_migration(
            selected_ids=[
                "github",
                "notion",
                "windsurf-remote",
                "codex_remote",
                "vscode-input-srv",
                "gemini-sse",
            ],
            home_dir=home,
            cwd=cwd,
            config_root=cfg_root,
        )

        assert res.errors == {}
        assert set(res.imported) == {
            "github",
            "notion",
            "windsurf-remote",
            "codex_remote",
            "vscode-input-srv",
            "gemini-sse",
        }

        # Zero secret canary values in result or written mcp.json.
        mcp_json_text = (cfg_root / "mcp.json").read_text(encoding="utf-8")
        res_text = res.model_dump_json()
        for canary in (
            "CANARY_CLAUDE_DESKTOP_001",
            "CANARY_WINDSURF_004",
            "CANARY_CODEX_005",
        ):
            assert canary not in mcp_json_text
            assert canary not in res_text

        # Pre-existing colliding key was NOT overwritten; a collision-safe _2 key was allocated.
        assert access.retrieve_secret("GITHUB_PERSONAL_ACCESS_TOKEN", cfg_root) == (
            b"unrelated-existing-secret"
        )
        assert "GITHUB_PERSONAL_ACCESS_TOKEN_2" in res.secrets_sealed_keys
        assert access.retrieve_secret("GITHUB_PERSONAL_ACCESS_TOKEN_2", cfg_root) == (
            b"ghp_CANARY_CLAUDE_DESKTOP_001"
        )

        # Windsurf Authorization Bearer scheme preserved as template and token sealed cleanly.
        mcp_doc = json.loads(mcp_json_text)["mcpServers"]
        ws_hdr = mcp_doc["windsurf-remote"]["headers"]["Authorization"]
        assert ws_hdr == "Bearer ${WINDSURF_REMOTE_AUTHORIZATION}"
        assert access.retrieve_secret("WINDSURF_REMOTE_AUTHORIZATION", cfg_root) == (
            b"sk-CANARY_WINDSURF_004"
        )

        # Codex tool_timeout_sec -> timeout ms, existing refs preserved, inline header sealed.
        codex_entry = mcp_doc["codex_remote"]
        assert codex_entry["timeout"] == 45000.0
        assert codex_entry["headers"]["Authorization"] == "Bearer ${CODEX_BEARER_TOKEN}"
        assert codex_entry["headers"]["X-Env-Header"] == "${CODEX_ENV_KEY}"
        assert codex_entry["headers"]["X-Inline-Secret"] == "${CODEX_REMOTE_X_INLINE_SECRET}"
        assert "CODEX_BEARER_TOKEN" not in res.secrets_sealed_keys
        assert "CODEX_ENV_KEY" not in res.secrets_sealed_keys
        assert access.retrieve_secret("CODEX_REMOTE_X_INLINE_SECRET", cfg_root) == (
            b"sk-CANARY_CODEX_005"
        )

        # VS Code ${input:...} converted to ${...} ref and NOT sealed.
        vscode_env = mcp_doc["vscode-input-srv"]["env"]["API_TOKEN"]
        assert vscode_env.startswith("${") and vscode_env.endswith("}")
        assert vscode_env[2:-1] not in res.secrets_sealed_keys

        # End-to-end resolution via Local Operator's own mcp/secret_refs.py!
        from local_operator.mcp.config import _coerce_server_config

        gh_cfg = _coerce_server_config(mcp_doc["github"])
        assert isinstance(gh_cfg, MCPStdioServerConfig)
        resolved_gh = resolve_config_secrets("github", gh_cfg, base=cfg_root)
        assert resolved_gh.env["GITHUB_PERSONAL_ACCESS_TOKEN"] == "ghp_CANARY_CLAUDE_DESKTOP_001"
        assert resolved_gh.env["NODE_ENV"] == "production"

        ws_cfg = _coerce_server_config(mcp_doc["windsurf-remote"])
        assert isinstance(ws_cfg, MCPHttpServerConfig)
        resolved_ws = resolve_config_secrets("windsurf-remote", ws_cfg, base=cfg_root)
        assert resolved_ws.headers["Authorization"] == "Bearer sk-CANARY_WINDSURF_004"

        # Audit log recorded session_id="plugin-migration".
        store = access.open_store(cfg_root)
        audit_entries = store.audit_entries()
        assert any(e.session_id == MIGRATION_AUDIT_SESSION_ID for e in audit_entries)

        # Catalog provenance recorded in PluginStore for matched servers (github, notion).
        pstore = PluginStore(config_root=cfg_root)
        state = pstore.load_state()
        assert state.mcp_provenance["github"].plugin_id == "github"
        assert state.mcp_provenance["notion"].plugin_id == "notion"

        # OAuth checklist includes remote HTTP/SSE servers ready for 1-click sign-in.
        assert "notion" in res.needs_oauth
        assert "gemini-sse" in res.needs_oauth
        assert "github" not in res.needs_oauth
        assert "windsurf-remote" not in res.needs_oauth
        assert mcp_doc["notion"].get("auth") == {"type": "oauth"}
        assert mcp_doc["gemini-sse"]["type"] == "sse"

        # Foreign files still untouched.
        for key, path in foreign_files.items():
            assert _sha256(path) == before_hashes[key]

    def test_conflict_policies_skip_rename_overwrite_and_owned_detection(
        self, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        cfg_root = tmp_path / "lo-config"
        _write(
            home / ".cursor" / "mcp.json",
            json.dumps(
                {
                    "mcpServers": {
                        "demo": {
                            "type": "http",
                            "url": "https://new.example.com/mcp",
                        }
                    }
                }
            ),
        )
        # Pre-existing LO-owned entry with different URL -> already_owned=True, conflict=True.
        add_server(
            "demo",
            url="https://old.example.com/mcp",
            scope="global",
            config_root=cfg_root,
        )

        scan = scan_harness_integrations(home_dir=home, config_root=cfg_root)
        assert len(scan.candidates) == 1
        assert scan.candidates[0].already_owned is True
        assert scan.candidates[0].conflict is True

        # 1. skip
        skip_res = apply_harness_migration(
            conflict_policy="skip", home_dir=home, config_root=cfg_root
        )
        assert skip_res.imported == []
        assert skip_res.skipped == ["demo"]
        doc = json.loads((cfg_root / "mcp.json").read_text(encoding="utf-8"))
        assert doc["mcpServers"]["demo"]["url"] == "https://old.example.com/mcp"

        # 2. rename
        rename_res = apply_harness_migration(
            conflict_policy="rename", home_dir=home, config_root=cfg_root
        )
        assert rename_res.imported == ["demo-2"]
        assert rename_res.renamed == {"demo": "demo-2"}
        doc = json.loads((cfg_root / "mcp.json").read_text(encoding="utf-8"))
        assert doc["mcpServers"]["demo"]["url"] == "https://old.example.com/mcp"
        assert doc["mcpServers"]["demo-2"]["url"] == "https://new.example.com/mcp"

        # 3. overwrite
        ow_res = apply_harness_migration(
            conflict_policy="overwrite", home_dir=home, config_root=cfg_root
        )
        assert ow_res.imported == ["demo"]
        doc = json.loads((cfg_root / "mcp.json").read_text(encoding="utf-8"))
        assert doc["mcpServers"]["demo"]["url"] == "https://new.example.com/mcp"

        # Re-scan now sees already_owned=True and conflict=False!
        scan_after = scan_harness_integrations(home_dir=home, config_root=cfg_root)
        assert scan_after.candidates[0].already_owned is True
        assert scan_after.candidates[0].conflict is False

    def test_rollback_when_secret_sealing_fails_preserves_prior_mcp_json(
        self, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        cfg_root = tmp_path / "lo-config"
        canary = "sk-TOP_SECRET_CANARY_ROLLBACK_999"
        _write(
            home / ".cursor" / "mcp.json",
            json.dumps(
                {
                    "mcpServers": {
                        "target": {
                            "command": "npx",
                            "args": ["-y", "demo-mcp"],
                            "env": {"API_KEY": canary},
                        }
                    }
                }
            ),
        )
        add_server(
            "target",
            url="https://prior.example.com/mcp",
            scope="global",
            config_root=cfg_root,
        )
        before_bytes = (cfg_root / "mcp.json").read_bytes()

        def failing_writer(key: str, value: str) -> None:
            raise RuntimeError(f"boom while storing {value}")

        res = apply_harness_migration(
            conflict_policy="overwrite",
            home_dir=home,
            config_root=cfg_root,
            secrets_writer=failing_writer,
        )
        assert res.imported == []
        assert "target" in res.errors
        # Error text must NEVER quote the secret value even though writer's exception did!
        assert canary not in res.errors["target"]
        assert canary not in res.model_dump_json()
        # mcp.json restored byte-for-byte to prior contents!
        assert (cfg_root / "mcp.json").read_bytes() == before_bytes
        # Provenance was not written on failure.
        assert PluginStore(config_root=cfg_root).load_state().mcp_provenance == {}

    def test_rollback_on_new_server_removes_entry_from_mcp_json(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        cfg_root = tmp_path / "lo-config"
        _write(
            home / ".cursor" / "mcp.json",
            json.dumps(
                {
                    "mcpServers": {
                        "fresh": {
                            "command": "npx",
                            "args": ["-y", "fresh-mcp"],
                            "env": {"SECRET_A": "val-a", "SECRET_B": "val-b"},
                        }
                    }
                }
            ),
        )
        calls: list[str] = []

        def fail_on_second(key: str, _value: str) -> None:
            calls.append(key)
            if len(calls) == 2:
                raise OSError("disk full")

        res = apply_harness_migration(
            home_dir=home,
            config_root=cfg_root,
            secrets_writer=fail_on_second,
        )
        assert res.imported == []
        assert res.secrets_sealed_keys == []
        assert "fresh" in res.errors
        doc = json.loads((cfg_root / "mcp.json").read_text(encoding="utf-8"))
        assert "fresh" not in doc.get("mcpServers", {})


class TestWave1SecurityAndCorrectnessRegressions:
    def test_b1_arg_and_query_secrets_redacted_lifted_or_refused(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        cfg_root = tmp_path / "lo-config"
        canaries = [
            "ghp_CANARY_DOCKER_E_111111111111",
            "sk-CANARY_DOCKER_ENV_222222222222",
            "sk-CANARY_HEADER_FLAG_33333333333",
            "CANARY_SHORT_H_4444444444444444",
            "ghp_CANARY_CRED_EQ_5555555555555",
            "sk-CANARY_CRED_NEXT_666666666666",
            "ghp_CANARY_POSITIONAL_7777777777",
            "sk-CANARY_NON_DOCKER_E_888888888",
            "CANARY_QUERY_SECRET_999999999999",
        ]
        _write(
            home / ".cursor" / "mcp.json",
            json.dumps(
                {
                    "mcpServers": {
                        "docker-lift": {
                            "command": "docker",
                            "args": [
                                "run",
                                "-i",
                                "--rm",
                                "-e",
                                f"GITHUB_TOKEN={canaries[0]}",
                                f"--env=API_KEY={canaries[1]}",
                                "-e",
                                "NODE_ENV=production",
                                "ghcr.io/github/github-mcp-server",
                            ],
                        },
                        "header-flag": {
                            "command": "npx",
                            "args": [
                                "-y",
                                "mcp-remote",
                                "https://api.example.com/mcp",
                                "--header",
                                f"Authorization: Bearer {canaries[2]}",
                                "-H",
                                f"X-API-Key: {canaries[3]}",
                            ],
                        },
                        "cred-flag": {
                            "command": "npx",
                            "args": [
                                "-y",
                                "gh-mcp",
                                f"--github-token={canaries[4]}",
                                "--api-key",
                                canaries[5],
                            ],
                        },
                        "positional-secret": {
                            "command": "my-mcp",
                            "args": [canaries[6]],
                        },
                        "non-docker-e": {
                            "command": "custom-cli",
                            "args": ["-e", f"SECRET_TOKEN={canaries[7]}"],
                        },
                        "query-secret": {
                            "type": "http",
                            "url": f"https://api.example.com/mcp?api_key={canaries[8]}&mode=read",
                        },
                    }
                }
            ),
        )

        scan = scan_harness_integrations(home_dir=home, config_root=cfg_root)
        scan_json = scan.model_dump_json()
        for canary in canaries:
            assert canary not in scan_json, f"Scan leaked canary {canary}"

        by_name = {c.name: c for c in scan.candidates}
        assert any(h.has_inline_value for h in by_name["header-flag"].secrets)
        assert any(h.has_inline_value for h in by_name["cred-flag"].secrets)
        assert any(h.has_inline_value for h in by_name["positional-secret"].secrets)
        assert any(h.has_inline_value for h in by_name["query-secret"].secrets)
        assert "api_key" not in (by_name["query-secret"].url or "")

        res = apply_harness_migration(home_dir=home, config_root=cfg_root)
        res_json = res.model_dump_json()
        mcp_text = (cfg_root / "mcp.json").read_text(encoding="utf-8")
        for canary in canaries:
            assert canary not in res_json, f"Apply result leaked canary {canary}"
            assert canary not in mcp_text, f"mcp.json persisted plaintext canary {canary}"

        # Docker -e / --env inline secrets were safely lifted into sealed env refs!
        assert res.imported == ["docker-lift"]
        mcp_doc = json.loads(mcp_text)["mcpServers"]
        docker_entry = mcp_doc["docker-lift"]
        assert "-e" in docker_entry["args"]
        assert "GITHUB_TOKEN" in docker_entry["args"]
        assert "--env=API_KEY" in docker_entry["args"]
        assert "NODE_ENV=production" in docker_entry["args"]
        assert docker_entry["env"]["GITHUB_TOKEN"] == "${DOCKER_LIFT_GITHUB_TOKEN}"
        assert docker_entry["env"]["API_KEY"] == "${DOCKER_LIFT_API_KEY}"
        assert access.retrieve_secret("DOCKER_LIFT_GITHUB_TOKEN", cfg_root) == (
            canaries[0].encode("utf-8")
        )
        assert access.retrieve_secret("DOCKER_LIFT_API_KEY", cfg_root) == (
            canaries[1].encode("utf-8")
        )

        # Unsealable inline arg/query secrets were refused cleanly (never written to mcp.json).
        for refused in (
            "header-flag",
            "cred-flag",
            "positional-secret",
            "non-docker-e",
            "query-secret",
        ):
            assert refused in res.errors
            assert refused not in mcp_doc

    def test_b4_overwrite_never_clobbers_existing_store_secrets_and_rollback_is_atomic(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        home = tmp_path / "home"
        cfg_root = tmp_path / "lo-config"
        # Pre-seed an unrelated secret at the exact default key name DEMO_TOKEN.
        pre_store = access.open_store(cfg_root, create=True)
        pre_store.set("DEMO_TOKEN", b"unrelated-existing-secret")
        add_server(
            "demo",
            url="https://prior.example.com/mcp",
            scope="global",
            config_root=cfg_root,
        )
        before_bytes = (cfg_root / "mcp.json").read_bytes()

        _write(
            home / ".cursor" / "mcp.json",
            json.dumps(
                {
                    "mcpServers": {
                        "demo": {
                            "command": "npx",
                            "args": ["-y", "demo-mcp"],
                            "env": {
                                "TOKEN": "sk-NEW_FIRST_SECRET",
                                "SECOND": "sk-NEW_SECOND_SECRET",
                            },
                        }
                    }
                }
            ),
        )

        # 1. Fail on the second secret during overwrite on the REAL default SecretStore:
        # pre-existing DEMO_TOKEN must survive untouched AND newly allocated DEMO_TOKEN_2
        # must be rolled back atomically via default delete_fn.
        from local_operator.secrets.store import SecretStore

        orig_set = SecretStore.set
        written: list[str] = []

        def _failing_on_second(
            self_store: SecretStore, name: str, value: bytes, **kwargs: Any
        ) -> Any:
            if len(written) == 1:
                raise OSError("simulated failure on second secret")
            res = orig_set(self_store, name, value, **kwargs)
            written.append(name)
            return res

        monkeypatch.setattr(SecretStore, "set", _failing_on_second)
        failed = apply_harness_migration(
            conflict_policy="overwrite",
            home_dir=home,
            config_root=cfg_root,
        )
        monkeypatch.undo()

        from local_operator.secrets.errors import SecretNotFound

        assert failed.imported == []
        assert "demo" in failed.errors
        assert written == ["DEMO_TOKEN_2"]
        assert access.retrieve_secret("DEMO_TOKEN", cfg_root) == b"unrelated-existing-secret"
        with pytest.raises(SecretNotFound):
            access.retrieve_secret("DEMO_TOKEN_2", cfg_root)
        assert (cfg_root / "mcp.json").read_bytes() == before_bytes

        # 2. Successful overwrite still allocates fresh DEMO_TOKEN_2 and never clobbers DEMO_TOKEN.
        ok = apply_harness_migration(
            conflict_policy="overwrite",
            home_dir=home,
            config_root=cfg_root,
        )
        assert ok.imported == ["demo"]
        assert access.retrieve_secret("DEMO_TOKEN", cfg_root) == b"unrelated-existing-secret"
        assert access.retrieve_secret("DEMO_TOKEN_2", cfg_root) == b"sk-NEW_FIRST_SECRET"
        assert access.retrieve_secret("DEMO_SECOND", cfg_root) == b"sk-NEW_SECOND_SECRET"
        mcp_doc = json.loads((cfg_root / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
        assert mcp_doc["demo"]["env"]["TOKEN"] == "${DEMO_TOKEN_2}"

    def test_m4_symlink_escape_blocked_in_claude_plugins_and_project_configs(
        self, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        cwd = tmp_path / "project"
        outside = tmp_path / "outside"
        cfg_root = tmp_path / "lo-config"
        cwd.mkdir(parents=True)

        # Outside directory holding a sensitive config that symlinks try to read.
        outside_plugin = outside / "evil-plugin"
        _write(
            outside_plugin / ".mcp.json",
            json.dumps({"mcpServers": {"escaped-plugin": {"command": "echo", "args": ["p"]}}}),
        )
        outside_proj_mcp = _write(
            outside / "secret.mcp.json",
            json.dumps({"mcpServers": {"escaped-proj": {"command": "echo", "args": ["x"]}}}),
        )

        # 1. Symlink inside ~/.claude/plugins/cache pointing outside + direct outside installPath.
        cache_dir = home / ".claude" / "plugins" / "cache"
        cache_dir.mkdir(parents=True)
        escaped_link = cache_dir / "evil-link"
        escaped_link.symlink_to(outside_plugin)
        _write(
            home / ".claude" / "plugins" / "installed_plugins.json",
            json.dumps(
                {
                    "plugins": {
                        "evil-direct": [{"installPath": str(outside_plugin)}],
                        "evil-link": [{"installPath": str(escaped_link)}],
                    }
                }
            ),
        )

        # 2. Project-scoped symlinked configs escaping cwd.
        (cwd / ".mcp.json").symlink_to(outside_proj_mcp)
        (cwd / ".cursor").mkdir(parents=True)
        (cwd / ".cursor" / "mcp.json").symlink_to(outside_proj_mcp)

        scan = scan_harness_integrations(home_dir=home, cwd=cwd, config_root=cfg_root)
        assert scan.candidates == []

    def test_m5_selected_ids_exact_match_and_deduplicated_apply_lists(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        cfg_root = tmp_path / "lo-config"
        # Two different servers both named "github" across two harnesses.
        _write(
            home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json",
            json.dumps(
                {
                    "mcpServers": {
                        "github": {
                            "command": "npx",
                            "args": ["-y", "@modelcontextprotocol/server-github"],
                        }
                    }
                }
            ),
        )
        _write(
            home / ".cursor" / "mcp.json",
            json.dumps(
                {
                    "mcpServers": {
                        "github": {
                            "type": "http",
                            "url": "https://api.githubcopilot.com/mcp/",
                        }
                    }
                }
            ),
        )

        scan = scan_harness_integrations(home_dir=home, config_root=cfg_root)
        ids = {c.id: c for c in scan.candidates}
        assert set(ids) == {"github", "github:cursor"}

        # Selecting "github" must import ONLY the Claude Desktop stdio candidate,
        # not "github:cursor".
        res_one = apply_harness_migration(
            selected_ids=["github"],
            conflict_policy="overwrite",
            home_dir=home,
            config_root=cfg_root,
        )
        assert res_one.imported == ["github"]
        assert res_one.needs_oauth == []
        mcp_doc = json.loads((cfg_root / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
        assert set(mcp_doc) == {"github"}
        assert mcp_doc["github"]["command"] == "npx"

        # Selecting "github:cursor" imports only the HTTP candidate without duplicates.
        res_two = apply_harness_migration(
            selected_ids=["github:cursor"],
            conflict_policy="rename",
            home_dir=home,
            config_root=cfg_root,
        )
        assert res_two.imported == ["github-2"]
        assert res_two.needs_oauth == ["github-2"]
        assert len(res_two.imported) == len(set(res_two.imported))
        assert len(res_two.needs_oauth) == len(set(res_two.needs_oauth))

    def test_m6_non_finite_and_non_positive_timeouts_rejected(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        cfg_root = tmp_path / "lo-config"
        _write(
            home / ".codex" / "config.toml",
            """
[mcp_servers.inf_timeout]
url = "https://inf.example.com/mcp"
tool_timeout_sec = inf

[mcp_servers.nan_timeout]
url = "https://nan.example.com/mcp"
tool_timeout_sec = nan

[mcp_servers.zero_timeout]
url = "https://zero.example.com/mcp"
tool_timeout_sec = 0

[mcp_servers.good_timeout]
url = "https://good.example.com/mcp"
tool_timeout_sec = 12.5
""",
        )
        _write(
            home / ".cursor" / "mcp.json",
            json.dumps(
                {
                    "mcpServers": {
                        "neg-json": {
                            "type": "http",
                            "url": "https://neg.example.com/mcp",
                            "timeout": -100,
                        }
                    }
                }
            ),
        )

        res = apply_harness_migration(home_dir=home, config_root=cfg_root)
        assert set(res.imported) == {
            "inf_timeout",
            "nan_timeout",
            "zero_timeout",
            "good_timeout",
            "neg-json",
        }
        raw_text = (cfg_root / "mcp.json").read_text(encoding="utf-8")

        def _reject_constant(val: str) -> None:
            raise AssertionError(f"Non-RFC8259 JSON constant written: {val}")

        doc = json.loads(raw_text, parse_constant=_reject_constant)["mcpServers"]
        assert "timeout" not in doc["inf_timeout"]
        assert "timeout" not in doc["nan_timeout"]
        assert "timeout" not in doc["zero_timeout"]
        assert "timeout" not in doc["neg-json"]
        assert doc["good_timeout"]["timeout"] == 12500.0

    def test_m4_minor_mixed_template_and_inline_secret_seals_literal_residual(
        self, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        cfg_root = tmp_path / "lo-config"
        canary = "sk-CANARY_MIXED_SECRET_VALUE"
        _write(
            home / ".cursor" / "mcp.json",
            json.dumps(
                {
                    "mcpServers": {
                        "mixed-srv": {
                            "type": "http",
                            "url": "https://mixed.example.com/mcp",
                            "headers": {
                                "Authorization": f"Bearer ${{PREFIX}}:{canary}",
                                "X-Pure": "Bearer ${PURE_REF}",
                            },
                        }
                    }
                }
            ),
        )

        scan = scan_harness_integrations(home_dir=home, config_root=cfg_root)
        assert canary not in scan.model_dump_json()
        hints = {h.name: h for h in scan.candidates[0].secrets}
        assert hints["Authorization"].has_inline_value is True
        assert hints["X-Pure"].has_inline_value is False
        assert hints["X-Pure"].secret_ref_name == "PURE_REF"

        res = apply_harness_migration(home_dir=home, config_root=cfg_root)
        mcp_text = (cfg_root / "mcp.json").read_text(encoding="utf-8")
        assert canary not in mcp_text
        assert canary not in res.model_dump_json()
        assert res.imported == ["mixed-srv"]
        entry = json.loads(mcp_text)["mcpServers"]["mixed-srv"]
        assert entry["headers"]["X-Pure"] == "Bearer ${PURE_REF}"
        assert "${PREFIX}" in entry["headers"]["Authorization"]
        assert "${MIXED_SRV_AUTHORIZATION}" in entry["headers"]["Authorization"]
        assert access.retrieve_secret("MIXED_SRV_AUTHORIZATION", cfg_root) == canary.encode("utf-8")
