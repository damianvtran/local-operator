---
name: plugin-ui
description: Define plugin generative views with ui_views (lo.ui/v1) or ui:// MCP Apps so plugin tool results render as rich attributed views; schema, fields and limits.
---

# Plugin-defined views (`lo.ui/v1`)

Third-party plugins can define rich views for their own tool results. Two tracks exist:

- **Track A — declarative `lo.ui/v1`:** a `ui_views` list in the plugin manifest (camelCase `uiViews` is accepted in other manifest formats), or an inline view returned in `CallToolResult._meta["local_operator/ui"]`. No plugin code runs: the host evaluates a closed, data-only spec.
- **Track B — sandboxed MCP Apps (`ui://`):** a validated `ui://` resource declared through MCP `_meta` or a view spec's `resource_uri`.

The host resolves matching plugin tool results to `details["plugin_ui"]` (a bounded, host-attributed JSON payload) attached to the tool result. `render_plugin_ui_markdown` can lower a resolved view to deterministic Markdown, but is not yet wired into a shipped terminal or mobile viewer; a viewer that consumes `details["plugin_ui"]` can render it with attribution. Resolution is fail-closed: invalid specs, over-budget payloads and bad URIs yield no `plugin_ui` and never disturb the model-facing tool output.

## View spec fields (`PluginUiViewSpec`, `lo.ui/v1`)

| Field | Meaning |
| --- | --- |
| `schema_version` | `1` (Literal; default `1`) |
| `id` | slug matching `^[a-z0-9][a-z0-9._-]{0,63}$` |
| `title` | non-empty display title |
| `description` | optional text (default `""`) |
| `match` | `tools`: 1–64 glob patterns (fnmatch on the full tool name or the bare name after `/`); optional `when`: data-only predicate |
| `surface` | `inline` (default), `canvas`, or `settings` |
| `mode` | `declarative` (default), `mcp_app`, or `dual` |
| `resource_uri` | optional `ui://` URI; required for `mcp_app`, optional for `dual` |
| `max_height_px` | clamped to 120–800 (default 560) |
| `input_schema` | optional JSON-schema dict for the view |
| `layout` | `{sections, density}`; `density` is `compact` or `comfortable`; required for `declarative`, optional for `dual` |

`when` predicates (`UiPredicate`) use `path` (JSONPath subset) with `exists`, `eq`/`neq`, `in`, `gt`/`gte`/`lt`/`lte`, composable with `all`/`any`.

## Sections (`layout.sections`, up to 32)

| `kind` | Fields beyond `kind` |
| --- | --- |
| `header` | `title`; optional `subtitle`, `badges` (`[{label, tone}]`) |
| `meter` | `label`, `value`; optional `max` (default 100), `unit`, `thresholds` (`{warn, danger}`), `factors` (`[{label, value, max, weight, tone}]`) |
| `comparison` | `left_title`, `right_title`, `rows` (`[{label, left, right, status}]`; status `match\|diff\|missing\|info`); optional `title`, `highlight_diffs` |
| `key_value` | `items` (`[{label, value, mono, copyable, tone}]`); optional `title`, `columns` (1 or 2) |
| `evidence_list` | `items` (`[{title, source, url, badge, excerpt, tone}]`); optional `title`, `chips` (`[{label, tone}]`) |
| `table` | `title`, `columns`, `rows`; optional `max_rows` (1–32, default 32) |
| `chart` | `chart_type` (`bar\|line\|pie\|series\|heatmap`), `title`, `data`; optional `unit`, `rightUnit`, `mode` (`grouped\|stacked\|percent\|dual`), `labels`, `columns`, `rowLabels` |
| `form` | `title`, `fields` (`{key, label, kind, required, default, options, help_text}`, 1–32), `submit_tool`; optional `description`, `submit_label`, `args_template`. `kind` is `text\|number\|toggle\|select\|multi_select\|secret_ref`; `select`/`multi_select` require `options` |
| `action_bar` | `actions` (1–12: `{id, label, tool, tone, args_template, confirm, prompt_fields, send_result_to_model}`); optional `title` |

`form.submit_tool` and `action.tool` must be bare MCP tool names. When the caller passes an allowed-tool set, forms/actions targeting other tools are dropped.

## Expressions and limits

Any value in a section may be a literal or an expression object with exactly one operator:

- `$path`: bounded JSONPath subset (mapping/sequence indexing only; max depth 16; forbidden segments like `__proto__`/`constructor` rejected); optional `default`.
- `$fmt`: explicit `{name}` placeholder substitution only (never `str.format` traversal); `args`/`values` map placeholder names to expressions; output capped at 8,192 chars.
- `$map`: `{"$map": {"path": "$.tier", "cases": {...}, "default": ...}}` lookup table with optional default.

Budget: 2,048 evaluated nodes and 65,536 total chars per view. Caps: 32 sections, 32 table/chart rows, 8 columns, 64 list items, 256 KiB serialized output (`MAX_PLUGIN_UI_BYTES`). Evidence links accept only clean `https://` URLs (≤ 2048 chars, no whitespace/controls, no userinfo; other schemes and relative paths are dropped).

Host attribution (`plugin_id`, `plugin_name`, `server_name`, `tool_name`, `verified` in `builtin|official|community|local`) is always stamped by the host; inline `_meta` attribution is stripped, so a manifest or tool output cannot forge it.

## Manifest example (declarative view)

```json
{
  "name": "sales-insights",
  "ui_views": [
    {
      "schema_version": 1,
      "id": "sales-summary",
      "title": "Sales summary",
      "match": {
        "tools": ["sales_*"],
        "when": {"path": "$.revenue", "exists": true}
      },
      "surface": "inline",
      "mode": "declarative",
      "max_height_px": 560,
      "layout": {
        "density": "compact",
        "sections": [
          {"kind": "header", "title": {"$fmt": "Sales for {quarter}", "args": {"quarter": {"$path": "$.quarter"}}}},
          {"kind": "chart", "chart_type": "bar", "title": "Revenue by region", "unit": "USD", "data": {"$path": "$.revenue"}},
          {"kind": "table", "title": "Details", "columns": ["Region", "Revenue"], "rows": {"$path": "$.revenue"}}
        ]
      }
    }
  ]
}
```

An MCP server may instead return one view inline in its tool result: `CallToolResult._meta["local_operator/ui"]` holding the same spec object. `schema_version`, `id`, `title` and `match` are defaulted by the host when omitted (id becomes `inline-<tool-slug>`, title the tool name), and any server-supplied `attribution` is stripped.

## Track B — MCP Apps (`ui://` resources)

Set `mode: "mcp_app"` (or `"dual"` to declare both a layout and a resource) with a valid `resource_uri`, or attach the URI through MCP `_meta` (checked in order: `_meta.ui.resourceUri`, `_meta.ui.resource_uri`, `_meta["ui/resourceUri"]`, `_meta["openai/outputTemplate"]`). A `ui://` URI must start with `ui://` (one `://`), have a host matching `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`, carry no whitespace/controls or `@ \ ' " \` < > ;`, and contain no `..` traversal in host or path. Resource payloads are capped at 10 MiB and rendered sandboxed with sanitized CSP; display modes are `inline`, `fullscreen`, `pip`, `canvas`. In the resolved payload this appears as `mcp_app` (`resource_uri`, `server_name`, `tool_name`, `available_display_modes`).

## Using plugin views

When a plugin tool result already carries `details.plugin_ui`, the view is host-attributed to the plugin: call the plugin tool normally and don't re-type its data as a `lop-ui` table unless a different cut is needed. See `guide://inline-ui` for built-in inline widgets available in the answer itself.
