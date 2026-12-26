---
name: inline-ui
description: Prefer inline charts, scatter plot and tables for comparisons, benchmarks, trends, rankings or data; read for when to use, schemas and highlighting.
---

# Inline UI catalog

Use only when the request advertises inline UI. Discovery is automatic on Anthropic Messages, Gemini, OpenAI/Codex Responses, OpenAI-compatible Chat Completions and Radient; Bedrock Converse uses prose so signed reasoning replays.

## When to choose it

Prefer a compact visual when the answer compares/ranks numbers, models, options, prices or scores, shows a trend, distribution, composition, correlation or 2-D pattern, or lists multi-row exact values. Use `table`/`spreadsheet` instead of a Markdown table, with a chart beside an exact table when comparison is the point. Keep the finding and key numbers in prose so the answer survives without widgets; skip widgets for one value or unrelated numbers. Sort `bar` rankings descending.

Never use a widget to replace `ask` (decisions, approvals). `actions` fits navigation/settings targets, `preferences` preference capture, `computer_setup` enabling Local Operator Computer, `provider-login` connecting a provider; keep suggested actions sparing. Use real data only, retain units, label aggregations; no HTML, executable formulas or separate rendering calls. For ONE standalone hero image, write Markdown `![short caption](/abs/path.png)` with an absolute path (relative paths do not render; `alt` is fallback text shown only if the image fails to load, so write the caption in prose beside it); on desktop it renders inline once the message finishes streaming. For two or more images to compare or scan together (before/after pairs, galleries, multi-step captures), prefer ONE `image_grid` widget with `columns` and a short per-image `label` — far easier to compare than stacking many full-width embeds. Still `read` the image to inspect it and show it in the session's tool trace (on TUI `read` and `image_grid` are the image surfaces).

Place one JSON object in a top-level `lop-ui` fenced block. `type` and a nonempty `title` are required except for titleless `provider-login`. Data components allow ≤32 rows/points and 8 columns; for full datasets or editable spreadsheets ship a CSV/workbook deliverable with a small preview, never silently truncate.

| Choose | Best for | Fields beyond `type`, `title` |
| --- | --- | --- |
| `bar` | Ranking, comparisons | `data`: `[label, value]` pairs; optional `unit`, `highlight` |
| `series` | Multi-series bars/lines | `labels`, `series` (1–4 `{label, values}`), `mode`; optional `unit`; `highlight`, `highlightSeries` |
| `line` | One trend | Same as `bar`; chronological; optional `highlight` |
| `pie` | Parts of a whole | Same as `bar`; positive, exclusive, few categories; optional `highlight` |
| `scatter` | Trade-offs, clusters | `xLabel`, `yLabel`, `data` `[x,y]`; `labels` (point names aligned to `data`); `highlight` (names and/or `[x,y]` pairs) |
| `histogram` | Distribution | Same as `bar`; ordered, nonoverlapping, equal-width bins, nonnegative counts; optional `highlight` |
| `heatmap` | 2-D matrix | `columns`, `rowLabels`, `rows` numeric matrix (`null` missing); optional `unit`, `highlight` (rowLabels), `highlightColumns` |
| `table` | Exact values | `columns` (corner may be blank), `rows` strings/numbers; optional `highlight` (first-column row keys) |
| `spreadsheet` | Grid preview | Like `table` (incl. `highlight`); `null` blanks; formula-like strings are literal |
| `image_grid` | Comparing 2+ local images (before/after, galleries) | `columns` (1–4, default 2); `images` (1–16 `{src, label?}` in row-major order — before/after pairs `[before, after, before, after]`). `src` is an absolute `/...` or `~/...` local raster path (PNG/JPEG/WebP/GIF/BMP/AVIF/HEIC — no URLs or relative paths, ≤1024 chars); `label` (≤128 chars) sits under the tile and is its alt text (defaults to filename). Viewers may narrow columns on small screens; click/tap opens a full-size gallery |
| `actions` | Clickable replies | Optional `description`; `items` (1–8): `{label, description?, target \| prompt}` |
| `preferences` | Preference capture | Optional `description`, `submitLabel`; `fields` (1–6): `{id, label, kind, ...}` |
| `computer_setup` | Enable Computer | Optional `description`, `suggestedShortcut`, `ctaLabel` |
| `provider-login` | Provider login | No `title`; exactly `target: {kind, id}` |

`series` takes `mode`, `labels`, `series` (1–4 `{label, values}` aligned to labels), optional `unit`. Modes: `line` multi-series lines (models/metrics over time); `grouped` side-by-side bars; `stacked` additive totals (signs accumulate separately); `percent` composition (nonnegative, positive total); `dual` two units (`unit` left, `rightUnit` right, each series `axis`, both required).

`actions` items need `label`, optional `description`, and exactly one of `target` (Desktop navigation) or `prompt` (short faithful reply; no hidden instructions). Targets: `agents`, `agent-hub`, `schedules`, `projects`, `browser`, `library`, `notifications`, `team-bridge`, plus settings: `settings:general`, `settings:models`, `settings:integrations`, `settings:imports`, `settings:instructions`, `settings:notifications`, `settings:appearance`, `settings:voice`, `settings:shortcuts`, `settings:account`, `settings:privacy`.

Use one compact card, not a list of questions; don't repeat known info; wait for the composer reply before acting. `preferences` fields: unique `id` (≤64 chars), `label`, `kind`: `single`/`multi` (`options` 2–10, optional matching `default`) or `text` (optional `placeholder`, `default`). Don't guess or preselect; say if answers go to global memory. `computer_setup` never auto-enables; `suggestedShortcut` is an ASCII chord (`alt+space` macOS, `ctrl+space` Windows/Linux; omit for platform default).

`provider-login` connects an MCP plugin or model provider: keys exactly `type` and `target:{kind, id}` (`kind` `mcp_plugin` or `model_provider`, `id` unpadded lowercase `^[a-z0-9][a-z0-9_-]*$`, ≤64 UTF-16 units). No `title`, other fields, URLs, account data, scopes or credentials. Include prose `Open Settings → Integrations to log in.` or `Open Settings → Models to log in.` with no provider ID/name/URL/account. Capable Desktop shows card + prose; others keep prose; rendering never initiates auth.

## Highlight the subject

Highlight (ink emphasis + bold label; other marks stay legible) uses exact labels ≤64 chars (trimmed): `highlight` = data labels for `bar`/`line`/`pie`/`histogram`, category `labels` for `series`, `rowLabels` for `heatmap` (`highlightColumns` for columns), first-column values for `table`/`spreadsheet`; `highlightSeries` names series labels. On `scatter`, pass `labels` (point names, ≤64 chars) and name points in `highlight` (or `[x,y]` pairs); highlighted points get on-plot name labels and named tooltips. Highlight what the question singles out (1–3 items: the asked-about model/option, Pareto-best or outlier points, a peak or dropoff, the subject's `highlightSeries` line); omit when nothing is singled out, and name highlights in prose. Terminal output bolds labels.

## Plugin-defined views

Plugins may declare `ui_views` (`lo.ui/v1`) or MCP App `ui://` views; matching tool results carry a host-attributed `plugin_ui` payload, so call the plugin tool normally.

Examples:

```lop-ui
{"type":"table","title":"Hosting plans","columns":["Plan","$/mo","RAM"],"rows":[["Hobby",0,"4 GB"],["Team",49,"32 GB"]],"highlight":["Team"]}
```

```lop-ui
{"type":"scatter","title":"Cost vs intelligence","xLabel":"$/M tokens","yLabel":"IQ","data":[[5,78],[1.5,44]],"labels":["Opus","K3.2 Flash"],"highlight":["K3.2 Flash"]}
```

Plot numbers must be finite and within ±9,007,199,254,740,991; put larger exact counts or high-precision decimals in a table as quoted values. The schema is strictly closed: no CSS, remote URLs, extra fields or unapproved navigation targets; image `src` references local `/...` or `~/...` file paths only. If no component fits, use prose or a file deliverable.
