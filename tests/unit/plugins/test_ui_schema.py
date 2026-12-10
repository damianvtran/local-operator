"""Unit tests for dual-track Plugin Generative UI schema, safe evaluator, and TUI lowering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from local_operator.plugins.manifest import load_plugin_manifest_from_dir
from local_operator.plugins.ui_schema import (
    MAX_EXPR_DEPTH,
    MAX_PLUGIN_UI_BYTES,
    MAX_TABLE_ROWS,
    PluginUiBudgetError,
    PluginUiViewSpec,
    UiExpressionError,
    evaluate_expr,
    evaluate_ui_view,
    match_ui_view,
    parse_json_path,
    render_plugin_ui_markdown,
    sanitize_evidence_url,
    validate_expr,
    validate_ui_resource_uri,
)


def _minerva_potential_match_spec() -> PluginUiViewSpec:
    """Realistic Minerva-style compliance review view exercising all 8 primitive groups."""
    return PluginUiViewSpec.model_validate(
        {
            "schema_version": 1,
            "id": "minerva-match-review",
            "title": "Potential Match Review",
            "description": (
                "Entity resolution comparison, risk breakdown, evidence, and disposition."
            ),
            "match": {
                "tools": ["screen_entity", "minerva_*_match"],
                "when": {"path": "$.entity.risk_score", "gte": 50},
            },
            "surface": "inline",
            "mode": "dual",
            "resource_uri": "ui://minerva/match-review",
            "max_height_px": 640,
            "layout": {
                "sections": [
                    {
                        "kind": "header",
                        "title": {
                            "$fmt": "{name} ({case_id})",
                            "args": {
                                "name": {"$path": "$.entity.name"},
                                "case_id": {"$path": "$.case.id"},
                            },
                        },
                        "subtitle": {"$path": "$.entity.jurisdiction", "default": "Global"},
                        "badges": [
                            {
                                "label": {"$path": "$.entity.tier"},
                                "tone": {
                                    "$map": {
                                        "path": "$.entity.tier",
                                        "cases": {
                                            "HIGH": "danger",
                                            "MEDIUM": "warn",
                                            "LOW": "success",
                                        },
                                        "default": "neutral",
                                    }
                                },
                            }
                        ],
                    },
                    {
                        "kind": "meter",
                        "label": "Composite Risk Score",
                        "value": {"$path": "$.entity.risk_score"},
                        "max": 100,
                        "unit": "pts",
                        "thresholds": {"warn": 50, "danger": 80},
                        "factors": {"$path": "$.risk_factors"},
                    },
                    {
                        "kind": "comparison",
                        "title": "Subject vs Candidate",
                        "left_title": "Screened Subject",
                        "right_title": "Watchlist Candidate",
                        "highlight_diffs": True,
                        "rows": [
                            {
                                "label": "Full Name",
                                "left": {"$path": "$.subject.name"},
                                "right": {"$path": "$.candidate.name"},
                                "status": "diff",
                            },
                            {
                                "label": "Date of Birth",
                                "left": {"$path": "$.subject.dob"},
                                "right": {"$path": "$.candidate.dob"},
                                "status": "match",
                            },
                            {
                                "label": "National ID",
                                "left": {"$path": "$.subject.national_id"},
                                "right": {"$path": "$.candidate.national_id"},
                                "status": "missing",
                            },
                        ],
                    },
                    {
                        "kind": "key_value",
                        "title": "Audit Metadata",
                        "columns": 2,
                        "items": [
                            {
                                "label": "Case ID",
                                "value": {"$path": "$.case.id"},
                                "mono": True,
                                "copyable": True,
                            },
                            {
                                "label": "List Source",
                                "value": {"$path": "$.candidate.list_name"},
                                "tone": "info",
                            },
                        ],
                    },
                    {
                        "kind": "evidence_list",
                        "title": "Supporting Evidence",
                        "chips": [
                            {"label": "PEP", "tone": "warn"},
                            {"label": "OFAC", "tone": "danger"},
                        ],
                        "items": {"$path": "$.evidence"},
                    },
                    {
                        "kind": "table",
                        "title": "Screening Feeds",
                        "columns": ["Feed", "Hits", "Confidence"],
                        "rows": {"$path": "$.feed_rows"},
                        "max_rows": 32,
                    },
                    {
                        "kind": "chart",
                        "chart_type": "bar",
                        "title": "Signal Breakdown",
                        "unit": "pts",
                        "data": {"$path": "$.signal_chart"},
                    },
                    {
                        "kind": "action_bar",
                        "title": "Compliance Disposition",
                        "actions": [
                            {
                                "id": "approve-match",
                                "label": "Confirm Match",
                                "tone": "danger",
                                "tool": "submit_disposition",
                                "confirm": True,
                                "args_template": {
                                    "case_id": {"$path": "$.case.id"},
                                    "decision": "true_positive",
                                },
                                "prompt_fields": [
                                    {
                                        "key": "rationale",
                                        "label": "Analyst Rationale",
                                        "kind": "text",
                                        "required": True,
                                    }
                                ],
                                "send_result_to_model": True,
                            },
                            {
                                "id": "dismiss-match",
                                "label": "False Positive",
                                "tone": "secondary",
                                "tool": "submit_disposition",
                                "confirm": False,
                                "args_template": {
                                    "case_id": {"$path": "$.case.id"},
                                    "decision": "false_positive",
                                },
                            },
                        ],
                    },
                ]
            },
        }
    )


def _minerva_payload() -> dict[str, Any]:
    return {
        "case": {"id": "CASE-2026-0042"},
        "entity": {
            "name": "Acme Holdings Ltd",
            "jurisdiction": "CA-ON",
            "risk_score": 82,
            "tier": "HIGH",
        },
        "subject": {"name": "John A. Smith", "dob": "1974-05-12", "national_id": "CA-9981"},
        "candidate": {"name": "John Allen Smith", "dob": "1974-05-12", "list_name": "OFAC SDN"},
        "risk_factors": [
            {"label": "Watchlist match", "value": 45, "max": 50, "weight": 0.55, "tone": "danger"},
            {"label": "Adverse media", "value": 37, "max": 50, "weight": 0.45, "tone": "warn"},
        ],
        "evidence": [
            {
                "title": "OFAC Official Filing",
                "source": "US Treasury",
                "url": "https://ofac.treasury.gov/case/42?lang=en",
                "badge": "Official",
                "excerpt": "Entity listed under executive order.",
                "tone": "danger",
            },
            {
                "title": "Malicious Script Link",
                "source": "Untrusted Feed",
                "url": "javascript:alert(1)",
                "excerpt": "Link must be stripped.",
            },
            {
                "title": "Plain HTTP Link",
                "source": "Legacy Feed",
                "url": "http://insecure.example.com/report",
            },
        ],
        "feed_rows": [
            ["Sanctions", 2, 0.94],
            ["PEP", 1, 0.78],
        ],
        "signal_chart": [["Sanctions", 45], ["Adverse Media", 37]],
    }


class TestMinervaViewsAndPrimitives:
    def test_evaluates_minerva_match_review_and_strips_unsafe_urls(self) -> None:
        spec = _minerva_potential_match_spec()
        payload = _minerva_payload()

        assert match_ui_view(spec, "screen_entity", payload) is True
        assert match_ui_view(spec, "minerva_get_match", payload) is True
        assert match_ui_view(spec, "other_tool", payload) is False
        assert match_ui_view(spec, "screen_entity", {"entity": {"risk_score": 12}}) is False

        resolved = evaluate_ui_view(
            spec,
            payload,
            plugin_id="minerva",
            plugin_name="Minerva AI",
            server_name="minerva",
            tool_name="screen_entity",
            verified="official",
        )
        assert resolved.mode == "dual"
        assert resolved.mcp_app is not None
        assert resolved.mcp_app.resource_uri == "ui://minerva/match-review"
        assert resolved.attribution.plugin_id == "minerva"
        assert resolved.attribution.verified == "official"
        assert len(resolved.sections) == 8

        # Header + $fmt + $map
        header = resolved.sections[0]
        assert header.kind == "header"
        assert header.title == "Acme Holdings Ltd (CASE-2026-0042)"
        assert header.badges[0].label == "HIGH"
        assert header.badges[0].tone == "danger"

        # Meter + thresholds + weighted factors
        meter = resolved.sections[1]
        assert meter.kind == "meter"
        assert meter.value == 82.0
        assert meter.tone == "danger"
        assert len(meter.factors) == 2

        # Comparison
        comp = resolved.sections[2]
        assert comp.kind == "comparison"
        assert [r.status for r in comp.rows] == ["diff", "match", "missing"]

        # Evidence URL guard: https kept, javascript: & http: stripped!
        ev = resolved.sections[4]
        assert ev.kind == "evidence_list"
        assert ev.items[0].url == "https://ofac.treasury.gov/case/42?lang=en"
        assert ev.items[1].url is None
        assert ev.items[2].url is None

        # Table & chart aligned with inline-ui-v1
        tbl = resolved.sections[5]
        assert tbl.kind == "table"
        assert tbl.inline_ui["type"] == "table"
        assert tbl.inline_ui["columns"] == ["Feed", "Hits", "Confidence"]
        chart = resolved.sections[6]
        assert chart.kind == "chart"
        assert chart.inline_ui["type"] == "bar"

        # Action bar with confirm + prompt_fields + evaluated args_template
        bar = resolved.sections[7]
        assert bar.kind == "action_bar"
        assert bar.actions[0].confirm is True
        assert bar.actions[0].args_template == {
            "case_id": "CASE-2026-0042",
            "decision": "true_positive",
        }
        assert bar.actions[0].prompt_fields[0].key == "rationale"

    def test_admin_settings_form_primitive(self) -> None:
        spec = PluginUiViewSpec.model_validate(
            {
                "id": "minerva-admin-settings",
                "title": "Tenant Screening Settings",
                "match": {"tools": ["get_tenant_settings"]},
                "surface": "settings",
                "mode": "declarative",
                "layout": {
                    "sections": [
                        {
                            "kind": "form",
                            "title": "Screening Entitlements",
                            "description": "Configure active feeds and risk caps.",
                            "submit_tool": "update_tenant_settings",
                            "submit_label": "Apply Settings",
                            "args_template": {"tenant_id": {"$path": "$.tenant_id"}},
                            "fields": [
                                {
                                    "key": "feeds",
                                    "label": "Allowed Feeds",
                                    "kind": "multi_select",
                                    "options": ["Sanctions", "PEP", "Criminal", "Legal"],
                                    "default": {"$path": "$.feeds"},
                                    "required": True,
                                },
                                {
                                    "key": "monthly_cap",
                                    "label": "Monthly Credit Cap",
                                    "kind": "number",
                                    "default": {"$path": "$.monthly_cap"},
                                },
                                {
                                    "key": "auto_disposition",
                                    "label": "Auto Disposition",
                                    "kind": "toggle",
                                    "default": True,
                                },
                                {
                                    "key": "webhook_secret",
                                    "label": "Webhook Secret Ref",
                                    "kind": "secret_ref",
                                    "default": "${MINERVA_WEBHOOK_SECRET}",
                                },
                            ],
                        }
                    ]
                },
            }
        )
        resolved = evaluate_ui_view(
            spec,
            {"tenant_id": "t-99", "feeds": ["Sanctions", "PEP"], "monthly_cap": 5000},
            plugin_id="minerva",
            plugin_name="Minerva",
            server_name="minerva",
            tool_name="get_tenant_settings",
        )
        assert resolved.surface == "settings"
        form = resolved.sections[0]
        assert form.kind == "form"
        assert form.submit_tool == "update_tenant_settings"
        assert form.args_template == {"tenant_id": "t-99"}
        assert form.fields[0].default == ["Sanctions", "PEP"]
        assert form.fields[1].default == 5000

        md = render_plugin_ui_markdown(resolved, width=80)
        assert "Screening Entitlements" in md
        assert "update_tenant_settings" in md
        # secret_ref default value is not printed verbatim in markdown summary.
        assert "${MINERVA_WEBHOOK_SECRET}" not in md


class TestExpressionSecurityAndBounds:
    @pytest.mark.parametrize(
        "bad_path",
        [
            "$.__class__",
            "$.a.__globals__.os",
            "$.__proto__.polluted",
            "$.a['__dict__']",
            '$.a["__init__"]',
            "$.a.__subclasses__[0]",
            "a.b",  # missing leading $
            "$..secret",  # recursive descent disallowed
            "$.items[*].name",  # wildcard disallowed
            "$.items[?(@.a==1)]",  # script filter disallowed
            "$." + ".".join(f"k{i}" for i in range(MAX_EXPR_DEPTH + 1)),  # depth 17 > 16
        ],
    )
    def test_rejects_unsafe_or_deep_json_paths(self, bad_path: str) -> None:
        with pytest.raises(UiExpressionError):
            parse_json_path(bad_path)

    def test_accepts_max_depth_16_path_and_blocks_getattr_traversal(self) -> None:
        path16 = "$." + ".".join(f"k{i}" for i in range(MAX_EXPR_DEPTH))
        assert len(parse_json_path(path16)) == MAX_EXPR_DEPTH

        # Even if payload contains a Python object, resolve_json_path NEVER calls getattr.
        class _Obj:
            secret = "nope"

        assert evaluate_expr({"$path": "$.secret"}, _Obj()) is None

    @pytest.mark.parametrize(
        "bad_fmt",
        [
            {"$fmt": "{user.__class__}", "args": {"user": {"$path": "$.user"}}},
            {"$fmt": "{0.__init__.__globals__}", "args": {"x": "1"}},
            {"$fmt": "{user.name}", "args": {"user": {"$path": "$.user"}}},
            {"$fmt": "{items[0]}", "args": {"items": {"$path": "$.items"}}},
            {"$fmt": "{name!r}", "args": {"name": "a"}},
            {"$fmt": "{name:10}", "args": {"name": "a"}},
            {"$fmt": "{__globals__}", "args": {"__globals__": "x"}},
        ],
    )
    def test_fmt_blocks_python_format_traversal(self, bad_fmt: dict[str, Any]) -> None:
        with pytest.raises(UiExpressionError):
            validate_expr(bad_fmt)
        with pytest.raises(UiExpressionError):
            evaluate_expr(bad_fmt, {"user": {"name": "alice"}, "items": ["a"]})

    def test_fmt_supports_safe_escaped_braces_and_explicit_mapping(self) -> None:
        expr = {
            "$fmt": "{{{code}}} -> {label}",
            "args": {"code": {"$path": "$.code"}, "label": {"$path": "$.label"}},
        }
        assert evaluate_expr(expr, {"code": "OK", "label": "Verified"}) == "{OK} -> Verified"

    def test_rejects_unknown_dollar_operators(self) -> None:
        for bad in ({"$eval": "1+1"}, {"$js": "alert(1)"}, {"$exec": "id"}):
            with pytest.raises(UiExpressionError):
                validate_expr(bad)

    @pytest.mark.parametrize(
        "raw_url,expected",
        [
            (
                "https://ofac.treasury.gov/entry/1?x=2#top",
                "https://ofac.treasury.gov/entry/1?x=2#top",
            ),
            ("HTTPS://Example.COM/path", "https://Example.COM/path"),
            ("javascript:alert(1)", None),
            ("data:text/html,<script>alert(1)</script>", None),
            ("file:///etc/passwd", None),
            ("http://example.com/plain", None),
            ("https://user:pass@example.com/path", None),
            ("https://user@example.com/path", None),
            (" https://example.com/leading", None),
            ("https://example.com/with space", None),
            ("https://example.com/newline\n", None),
            ("//evil.example.com/proto-relative", None),
            ("", None),
            (None, None),
        ],
    )
    def test_evidence_url_strict_https_guard(self, raw_url: Any, expected: str | None) -> None:
        assert sanitize_evidence_url(raw_url) == expected

    def test_clamps_max_height_validates_resource_uri_and_table_max_rows(self) -> None:
        low = PluginUiViewSpec.model_validate(
            {
                "id": "low-h",
                "title": "Low",
                "match": {"tools": ["t"]},
                "max_height_px": 20,
                "layout": {"sections": []},
            }
        )
        high = PluginUiViewSpec.model_validate(
            {
                "id": "high-h",
                "title": "High",
                "match": {"tools": ["t"]},
                "max_height_px": 2400,
                "layout": {"sections": []},
            }
        )
        assert low.max_height_px == 120
        assert high.max_height_px == 800

        with pytest.raises(ValidationError):
            PluginUiViewSpec.model_validate(
                {
                    "id": "bad-uri",
                    "title": "Bad",
                    "match": {"tools": ["t"]},
                    "mode": "mcp_app",
                    "resource_uri": "https://evil.example/widget.html",
                }
            )

        with pytest.raises(ValidationError):
            PluginUiViewSpec.model_validate(
                {
                    "id": "bad-rows",
                    "title": "Bad Rows",
                    "match": {"tools": ["t"]},
                    "layout": {
                        "sections": [
                            {
                                "kind": "table",
                                "title": "Too Many",
                                "columns": ["A"],
                                "max_rows": MAX_TABLE_ROWS + 1,
                            }
                        ]
                    },
                }
            )

    def test_enforces_256_kib_serialized_cap(self) -> None:
        spec = PluginUiViewSpec.model_validate(
            {
                "id": "huge-view",
                "title": "Huge View",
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
        )
        # 5 sections * 40 items * 2000 bytes ~= 400 KiB > 256 KiB cap.
        huge_payload = {f"k{i}": "X" * 2000 for i in range(40)}
        with pytest.raises(PluginUiBudgetError):
            evaluate_ui_view(
                spec,
                huge_payload,
                plugin_id="big",
                plugin_name="Big",
                server_name="big",
                tool_name="dump",
            )
        assert MAX_PLUGIN_UI_BYTES == 262_144


class TestTuiMarkdownLowering:
    def test_wide_vs_narrow_markdown_rendering(self) -> None:
        spec = _minerva_potential_match_spec()
        resolved = evaluate_ui_view(
            spec,
            _minerva_payload(),
            plugin_id="minerva",
            plugin_name="Minerva AI",
            server_name="minerva",
            tool_name="screen_entity",
            verified="official",
        )

        wide_md = render_plugin_ui_markdown(resolved, width=100)
        assert "\u2588" in wide_md and "\u2591" in wide_md  # Unicode progress bar
        assert "| Field | Screened Subject | Watchlist Candidate | Status |" in wide_md
        assert "[OFAC Official Filing](https://ofac.treasury.gov/case/42?lang=en)" in wide_md
        assert "javascript:alert" not in wide_md
        assert "http://insecure.example.com" not in wide_md
        assert "[Confirm Match (confirm)]" in wide_md

        narrow_md = render_plugin_ui_markdown(resolved, width=60)
        # Narrow width stacks comparison fields as cards rather than a wide 4-col table.
        assert "| Field | Screened Subject |" not in narrow_md
        assert "**Full Name** [DIFF]" in narrow_md
        assert "- **Screened Subject:** John A. Smith" in narrow_md
        assert "- **Watchlist Candidate:** John Allen Smith" in narrow_md


class TestManifestUiViewsPreservationAcrossAll4Loaders:
    def _sample_ui_views(self) -> list[dict[str, Any]]:
        return [
            {
                "id": "demo-card",
                "title": "Demo Card",
                "match": {"tools": ["inspect_*"]},
                "layout": {
                    "sections": [
                        {"kind": "header", "title": {"$path": "$.title", "default": "Untitled"}}
                    ]
                },
            }
        ]

    def test_preserves_ui_views_across_lo_claude_antigravity_and_codex_dirs(
        self, tmp_path: Path
    ) -> None:
        views = self._sample_ui_views()

        # 1. Local Operator plugin.json
        lo_dir = tmp_path / "lo-plugin"
        lo_dir.mkdir()
        (lo_dir / "plugin.json").write_text(
            json.dumps(
                {"schema_version": 1, "id": "lo-demo", "name": "LO Demo", "ui_views": views}
            ),
            encoding="utf-8",
        )
        lo_manifest = load_plugin_manifest_from_dir(lo_dir)
        assert len(lo_manifest.ui_views) == 1
        assert lo_manifest.ui_views[0].id == "demo-card"

        # 2. Claude Code .claude-plugin/plugin.json
        cc_dir = tmp_path / "cc-plugin"
        (cc_dir / ".claude-plugin").mkdir(parents=True)
        (cc_dir / ".claude-plugin" / "plugin.json").write_text(
            json.dumps({"name": "cc-demo", "description": "Claude", "ui_views": views}),
            encoding="utf-8",
        )
        cc_manifest = load_plugin_manifest_from_dir(cc_dir)
        assert cc_manifest.source_format == "claude-code"
        assert len(cc_manifest.ui_views) == 1
        assert cc_manifest.ui_views[0].id == "demo-card"

        # 3. Antigravity plugin.json (+ camelCase uiViews)
        ag_dir = tmp_path / "ag-plugin"
        ag_dir.mkdir()
        (ag_dir / "plugin.json").write_text(
            json.dumps({"name": "ag-demo", "displayName": "AG Demo", "uiViews": views}),
            encoding="utf-8",
        )
        ag_manifest = load_plugin_manifest_from_dir(ag_dir)
        assert ag_manifest.source_format == "antigravity"
        assert len(ag_manifest.ui_views) == 1
        assert ag_manifest.ui_views[0].id == "demo-card"

        # 4. OpenAI Codex .codex-plugin/plugin.json
        codex_dir = tmp_path / "codex-plugin"
        (codex_dir / ".codex-plugin").mkdir(parents=True)
        (codex_dir / ".codex-plugin" / "plugin.json").write_text(
            json.dumps({"name": "codex-demo", "description": "Codex", "ui_views": views}),
            encoding="utf-8",
        )
        codex_manifest = load_plugin_manifest_from_dir(codex_dir)
        assert codex_manifest.source_format == "openai"
        assert len(codex_manifest.ui_views) == 1
        assert codex_manifest.ui_views[0].id == "demo-card"


class TestWave1SecurityAndCorrectnessRegressions:
    def test_b2_fmt_exponential_amplification_blocked_by_budget(self) -> None:
        # Depth-3 nested $fmt amplifying a 100-char seed by 40^3 = 6.4M chars.
        lvl0: dict[str, Any] = {"$path": "$.seed"}
        lvl1 = {"$fmt": "{x}" * 40, "args": {"x": lvl0}}
        lvl2 = {"$fmt": "{x}" * 40, "args": {"x": lvl1}}
        lvl3 = {"$fmt": "{x}" * 40, "args": {"x": lvl2}}
        payload = {"seed": "A" * 100}

        with pytest.raises(PluginUiBudgetError):
            evaluate_expr(lvl3, payload)

        spec = PluginUiViewSpec.model_validate(
            {
                "id": "billion-laughs",
                "title": "DoS Test",
                "match": {"tools": ["run"]},
                "layout": {"sections": [{"kind": "header", "title": lvl3}]},
            }
        )
        with pytest.raises(PluginUiBudgetError):
            evaluate_ui_view(
                spec,
                payload,
                plugin_id="p",
                plugin_name="P",
                server_name="p",
                tool_name="run",
            )

    def test_b3_map_handles_unhashable_list_dict_and_bool_int_distinction(self) -> None:
        payload = {"tags": ["HIGH"], "nested": {"k": 1}, "flag": True, "num": 1}

        list_expr = {
            "$map": "$.tags",
            "table": {"HIGH": "danger"},
            "default": "neutral",
        }
        assert evaluate_expr(list_expr, payload) == "neutral"

        dict_expr = {"$map": "$.nested", "table": {"a": "b"}}
        assert evaluate_expr(dict_expr, payload) is None

        # Python treats True == 1 in dict lookups; $map must distinguish bool vs int.
        bool_vs_int_table = {"1": "int-one", "true": "bool-true"}
        assert evaluate_expr({"$map": "$.flag", "table": bool_vs_int_table}, payload) == "bool-true"
        assert evaluate_expr({"$map": "$.num", "table": bool_vs_int_table}, payload) == "int-one"

    @pytest.mark.parametrize(
        "bad_tool",
        [
            "mcp__other_bash",
            "other/tool",
            "mcp://srv/tool",
            "tool..evil",
            "tool`inject`",
            "tool\x1b[31m",
            "tool\x9b31m",
            "tool with space",
        ],
    )
    def test_m1_rejects_non_bare_mcp_tool_names(self, bad_tool: str) -> None:
        with pytest.raises(ValidationError):
            PluginUiViewSpec.model_validate(
                {
                    "id": "bad-action",
                    "title": "Bad Action",
                    "match": {"tools": ["inspect"]},
                    "layout": {
                        "sections": [
                            {
                                "kind": "action_bar",
                                "actions": [{"id": "a", "label": "Run", "tool": bad_tool}],
                            }
                        ]
                    },
                }
            )
        with pytest.raises(ValidationError):
            PluginUiViewSpec.model_validate(
                {
                    "id": "bad-form",
                    "title": "Bad Form",
                    "match": {"tools": ["inspect"]},
                    "layout": {
                        "sections": [
                            {
                                "kind": "form",
                                "title": "Settings",
                                "submit_tool": bad_tool,
                                "fields": [{"key": "k", "label": "K"}],
                            }
                        ]
                    },
                }
            )

    def test_m1_allowed_tools_filters_unregistered_actions_and_forms(self) -> None:
        spec = PluginUiViewSpec.model_validate(
            {
                "id": "filtered-actions",
                "title": "Filtered",
                "match": {"tools": ["inspect"]},
                "layout": {
                    "sections": [
                        {
                            "kind": "form",
                            "title": "Blocked Form",
                            "submit_tool": "unregistered_write",
                            "fields": [{"key": "k", "label": "K"}],
                        },
                        {
                            "kind": "action_bar",
                            "title": "Actions",
                            "actions": [
                                {"id": "ok", "label": "Approve", "tool": "approve_case"},
                                {"id": "bad", "label": "Shell", "tool": "bash"},
                            ],
                        },
                    ]
                },
            }
        )
        resolved = evaluate_ui_view(
            spec,
            {},
            plugin_id="demo",
            plugin_name="Demo",
            server_name="demo",
            tool_name="inspect",
            allowed_tools={"approve_case"},
        )
        # Disallowed form was dropped; action_bar kept ONLY approve_case.
        assert len(resolved.sections) == 1
        assert resolved.sections[0].kind == "action_bar"
        assert [a.tool for a in resolved.sections[0].actions] == ["approve_case"]

    def test_m2_markdown_link_injection_and_c1_controls_sanitized(self) -> None:
        spec = PluginUiViewSpec.model_validate(
            {
                "id": "md-safety",
                "title": "Safety \x1b[31mTest\x9b31m",
                "match": {"tools": ["inspect"]},
                "layout": {
                    "sections": [
                        {
                            "kind": "evidence_list",
                            "title": "Links",
                            "items": [
                                {
                                    "title": "[Click](javascript:alert(1))",
                                    "url": "https://example.com/a)fake[x](javascript:alert(2))",
                                    "excerpt": "ok `backticks` \x9b31mred",
                                }
                            ],
                        },
                        {
                            "kind": "key_value",
                            "items": [{"label": "Code", "value": "a`b``c", "mono": True}],
                        },
                    ]
                },
            }
        )
        resolved = evaluate_ui_view(
            spec,
            {},
            plugin_id="demo",
            plugin_name="Demo",
            server_name="demo",
            tool_name="inspect",
        )
        md = render_plugin_ui_markdown(resolved, width=80)
        assert "\x1b" not in md
        assert "\x9b" not in md
        assert "[31m" not in md
        assert "31mred" not in md
        assert "Safety Test" in md
        # Unescaped Markdown link breakout must not appear; brackets are escaped & URL encoded.
        assert "[Click](javascript:alert(1))" not in md
        assert "](javascript:alert(2))" not in md
        assert (
            r"[\[Click\](javascript:alert(1))]"
            "(https://example.com/a%29fake%5Bx%5D%28javascript:alert%282%29%29)"
        ) in md
        assert "```a`b``c```" in md

    @pytest.mark.parametrize(
        "bad_uri",
        [
            "ui://minerva/../../etc/passwd",
            "ui://minerva/%2e%2e/secret",
            "ui://user@minerva/app",
            "ui://minerva\\evil",
            "ui://minerva/`bad`",
            "ui://minerva/<script>",
            "ui://minerva/app\x9b31m",
        ],
    )
    def test_m2_validate_ui_resource_uri_rejects_traversal_and_injections(
        self, bad_uri: str
    ) -> None:
        assert validate_ui_resource_uri(bad_uri) is None

    def test_m8_comparison_row_omitted_status_auto_detects(self) -> None:
        spec = PluginUiViewSpec.model_validate(
            {
                "id": "cmp-auto",
                "title": "Comparison",
                "match": {"tools": ["cmp"]},
                "layout": {
                    "sections": [
                        {
                            "kind": "comparison",
                            "left_title": "Left",
                            "right_title": "Right",
                            "rows": [
                                {"label": "Same", "left": "Alice", "right": "Alice"},
                                {"label": "Diff", "left": "Alice", "right": "Bob"},
                                {"label": "Miss", "left": "Alice", "right": None},
                            ],
                        }
                    ]
                },
            }
        )
        resolved = evaluate_ui_view(
            spec,
            {},
            plugin_id="demo",
            plugin_name="Demo",
            server_name="demo",
            tool_name="cmp",
        )
        section = resolved.sections[0]
        assert section.kind == "comparison"
        assert [r.status for r in section.rows] == ["match", "diff", "missing"]

    def test_m5_evidence_url_validates_ipv6_port_zero_and_c1_controls(self) -> None:
        assert sanitize_evidence_url("https://[2001:db8::1]/report") == (
            "https://[2001:db8::1]/report"
        )
        assert sanitize_evidence_url("https://[not::valid::ip]/report") is None
        assert sanitize_evidence_url("https://example.com:0/report") is None
        assert sanitize_evidence_url("https://example.com/a\x9b31m") is None
