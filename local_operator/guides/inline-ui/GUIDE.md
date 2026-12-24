---
name: inline-ui
description: Prefer inline charts, scatter plot and tables for comparisons, benchmarks, options, trends, rankings or data; read for when to use, schemas, JSON shapes and highlighting.
---

# Inline UI catalog

Use only when the request advertises inline UI. Discovery is automatic on Anthropic Messages, Gemini, OpenAI/Codex Responses, OpenAI-compatible Chat Completions gateways (folded into the system message), and Radient. Amazon Bedrock Converse uses prose so signed reasoning can replay.

## When to choose it

Prefer a compact visual when the answer compares/ranks numbers, models, options, prices or scores (including "is X better than Y", benchmarks, before/after), shows a trend, distribution, composition, correlation or 2-D pattern, or lists multi-row exact values. Use `table`/`spreadsheet` instead of a Markdown table; add a chart beside an exact table when comparison is the point. Keep the finding and key numbers in one or two prose sentences so the answer survives without widgets; skip widgets for one value or unrelated numbers. Sort `bar` rankings descending.

Never use a widget to replace `ask`; use `ask` for decisions and approvals. `actions` fits lightweight navigation/settings targets, `preferences` preference capture, `computer_setup` enabling Local Operator Computer, `provider-login` connecting a provider; keep suggested actions sparing. Choose the view that answers the question, use real data only, retain units, use a consistent scale, and label aggregations. No HTML, executable formulas, or separate rendering calls.

Place one JSON object in a top-level `lop-ui` fenced block (closing backticks on their own line). `type` and a nonempty `title` are required except for titleless `provider-login`. Data components allow ≤32 rows/points and 8 columns. Use a CSV/workbook deliverable for full datasets or editable spreadsheets with a small inline preview; do not silently truncate.

| Choose | Best for | Fields beyond `type`, `title` |
| --- | --- | --- |
| `bar` | Rank/compare categories | `data`: `[label, value]` pairs; optional `unit`, `highlight` |
| `series` | Multi-series bars/lines | `labels`, `series` (1–4 `{label, values}`), `mode`; optional `unit`; `highlight` (categories), `highlightSeries` (series) |
| `line` | One series trend | Same as `bar`; chronological; optional `highlight` |
| `pie` | Parts of one whole | Same as `bar`; positive, mutually exclusive; few categories; optional `highlight` |
| `scatter` | Trade-offs, Pareto frontier, clusters | `xLabel`, `yLabel`, `data` `[x,y]`; `labels` (point names aligned to `data`); `highlight` (`labels` names and/or `[x,y]` pairs) |
| `histogram` | Distribution of one numeric variable | Same as `bar`; ordered, nonoverlapping, equal-width bins, nonnegative counts; optional `highlight` |
| `heatmap` | 2-D patterns/matrix | `columns`, `rowLabels`, `rows` numeric matrix (`null` missing); optional `unit`, `highlight` (rowLabels), `highlightColumns` |
| `table` | Exact values/mixed details | `columns` (corner may be blank), `rows` strings/numbers; optional `highlight` (first-column row keys) |
| `spreadsheet` | Read-only grid preview | Like `table` (incl. `highlight`); `null` blanks; formula-like strings are literal |
| `actions` | Navigation or clickable replies | Optional `description`; `items` (1–8): `{label, description?, target \| prompt}` |
| `preferences` | Structured preferences/onboarding | Optional `description`, `submitLabel`; `fields` (1–6): `{id, label, kind, ...}` |
| `computer_setup` | Enable Computer and set hotkey | Optional `description`, `suggestedShortcut`, `ctaLabel` |
| `provider-login` | One-click provider connection | No `title`; exactly `target: {kind, id}` |

`series` takes `mode`, `labels`, and `series` (1–4 `{label, values}` aligned to labels), optional `unit`. Modes: `line` multi-series trend lines on one shared axis (use for several models/metrics over time); `grouped` side-by-side bars; `stacked` additive totals (signs accumulate separately); `percent` changing composition (nonnegative, positive total); `dual` lines on two distinct units (`unit` left, `rightUnit` right, each series `axis` left/right, both axes required).

`actions` items need `label`, optional `description`, and exactly one of `target` (Desktop navigation) or `prompt` (short reply faithful to the label; no hidden instructions). Allowed targets: `agents`, `agent-hub`, `schedules`, `projects`, `browser`, `library`, `notifications`, `team-bridge`, plus settings: `settings:general`, `settings:models`, `settings:integrations`, `settings:imports`, `settings:instructions`, `settings:notifications`, `settings:appearance`, `settings:voice`, `settings:shortcuts`, `settings:account`, `settings:privacy`.

Use one compact card instead of a list of questions; don't repeat questions or known info; wait for the composer reply before acting. `preferences` fields: unique `id` (≤64 chars), `label`, `kind`: `single`/`multi` (`options` 2–10, optional matching `default`) or `text` (short optional detail; optional `placeholder`, `default`). Don't guess facts or preselect; say if answers go to global memory. `computer_setup` never auto-enables; `suggestedShortcut` is an ASCII chord (`alt+space` macOS, `ctrl+space` Windows/Linux; omit for platform default).

`provider-login` connects a known MCP plugin or model provider: keys exactly `type` and `target:{kind, id}` (`kind` `mcp_plugin` or `model_provider`, `id` unpadded lowercase `^[a-z0-9][a-z0-9_-]*$`, ≤64 UTF-16 units). No `title` or other fields, URLs, account data, scopes or credentials. Include prose `Open Settings → Integrations to log in.` or `Open Settings → Models to log in.` without provider ID/name/URL/account in it. Capable Desktop shows card + prose; others keep prose. Rendering never initiates auth.

## Highlight the subject

Highlight (high-contrast ink + bold label; other marks stay legible) uses exact unpadded labels ≤64 chars: `highlight` = data labels for `bar`/`line`/`pie`/`histogram`, category `labels` for `series`, `rowLabels` for `heatmap` (`highlightColumns` for its columns), first-column values for `table`/`spreadsheet`; `highlightSeries` names series labels. On `scatter`, always pass `labels` (point names, ≤64 chars) and name points in `highlight` (or use `[x,y]` pairs); highlighted points get on-plot name labels and tooltips show names. Highlight what the question singles out (1–3 items: the asked-about model/option, Pareto-best or outlier points, a peak/dropoff period, or the subject's `highlightSeries` line); omit when nothing is singled out and name highlights in prose for accessibility. Terminal output bolds labels.

## Plugin-defined views

Plugins may declare views via manifest `ui_views` (`lo.ui/v1`) or sandboxed MCP App `ui://` resources; matching tool results carry a host-attributed `plugin_ui` payload, so call the plugin tool normally instead of re-typing its data.

Examples:

```lop-ui
{"type":"bar","title":"Coding benchmark pass rate","data":[["Kimi K3.2 Flash",82],["Model B",74],["Model C",68]],"unit":"%","highlight":["Kimi K3.2 Flash"]}
```

```lop-ui
{"type":"table","title":"Hosting plans","columns":["Plan","$/mo","RAM"],"rows":[["Hobby",0,"4 GB"],["Team",49,"32 GB"]],"highlight":["Team"]}
```

```lop-ui
{"type":"scatter","title":"Cost vs intelligence","xLabel":"$/M tokens","yLabel":"IQ","data":[[5,78],[1.5,44]],"labels":["Opus","K3.2 Flash"],"highlight":["K3.2 Flash"]}
```

Plot numbers must be finite and within ±9,007,199,254,740,991; put larger exact counts or high-precision decimals in a table as quoted values. The schema is strictly closed: no CSS, arbitrary URLs, extra fields, or unapproved navigation targets. If no component fits, use prose or a file deliverable.
