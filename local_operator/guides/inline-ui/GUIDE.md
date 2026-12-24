---
name: inline-ui
description: Prefer inline charts, scatter plot and tables for comparisons, benchmarks, options, trends, rankings or data; read for when to use, schemas, JSON shapes and highlighting.
---

# Inline UI catalog

Use only when the request advertises inline UI. Discovery is automatic on Anthropic Messages, Gemini, OpenAI/Codex Responses, OpenAI-compatible Chat Completions gateways (folded into the system message), and Radient. Amazon Bedrock Converse uses prose so signed reasoning can replay.

## When to choose it

Prefer a compact visual when the answer compares/ranks numbers, models, options, prices or scores (including "is X better than Y", benchmarks, before/after), shows a trend, distribution, composition, correlation or 2-D pattern, or lists multi-row exact values. Use `table`/`spreadsheet` instead of a Markdown table; add a chart beside an exact table when comparison is the point. Keep the finding and key numbers in one or two prose sentences so the answer survives without widgets; skip widgets for one value or unrelated numbers. Use `bar` for discrete comparisons (sorted descending for rankings), `line`/`series` for ordered trends, `pie` only for a few parts of a whole, `scatter` for relationships, `histogram` for distributions, `heatmap` for matrices.

Never use a widget to replace `ask`; use `ask` for decisions and approvals. `actions` fits lightweight navigation/settings targets, `preferences` preference capture, `computer_setup` enabling Local Operator Computer, `provider-login` connecting a provider; keep suggested actions sparing. Choose the view that answers the question, use real data only, retain units, use a consistent scale, and label aggregations. No HTML, executable formulas, or separate rendering calls.

Place one JSON object in a top-level `lop-ui` fenced block (closing backticks on their own line). `type` and a nonempty `title` are required except for titleless `provider-login`. Data components allow ≤32 rows/points and 8 columns. Use a CSV/workbook deliverable for full datasets or editable spreadsheets with a small inline preview; do not silently truncate.

| Choose | Best for | Fields beyond `type`, `title` |
| --- | --- | --- |
| `bar` | Rank/compare categories | `data`: `[label, value]` pairs; optional `unit`, `highlight` |
| `series` | Series across categories/periods | See modes; optional `highlight`, `highlightSeries` |
| `line` | Ordered evenly spaced trend | Same as `bar`; chronological; optional `highlight` |
| `pie` | Parts of one whole | Same as `bar`; positive, mutually exclusive; few categories; optional `highlight` |
| `scatter` | Relationship/clusters/outliers of 2 numbers | `xLabel`, `yLabel`, `data`: `[x, y]`; optional `highlight` |
| `histogram` | Distribution of one numeric variable | Same as `bar`; ordered, nonoverlapping, equal-width bins, nonnegative counts; optional `highlight` |
| `heatmap` | 2-D patterns/matrix | `columns`, `rowLabels`, `rows` numeric matrix (`null` missing); optional `unit`, `highlight` |
| `table` | Exact values/mixed details | `columns`: labels; `rows`: rectangular strings/numbers |
| `spreadsheet` | Read-only grid preview | Like `table`; `null` blanks; formula-like strings are literal |
| `actions` | Navigation or clickable replies | Optional `description`; `items` (1–8): `{label, description?, target \| prompt}` |
| `preferences` | Structured preferences/onboarding | Optional `description`, `submitLabel`; `fields` (1–6): `{id, label, kind, ...}` |
| `computer_setup` | Enable Computer and set hotkey | Optional `description`, `suggestedShortcut`, `ctaLabel` |
| `provider-login` | One-click provider connection | No `title`; exactly `target: {kind, id}` |

`series` takes `mode`, `labels`, and `series` (1–4 `{label, values}` aligned to labels), optional `unit`. Modes: `grouped` side-by-side; `stacked` totals and contributions (additive, common unit; signs accumulate separately); `percent` changing composition (nonnegative, positive total; normalized per category); `dual` distinct units (`unit` left, `rightUnit` right, each series `axis`: left/right; use both; prefer separate charts if scales could mislead).

`actions` items need `label`, optional `description`, and exactly one of `target` (Desktop navigation) or `prompt` (short reply faithful to the label; no hidden instructions). Allowed targets: `agents`, `agent-hub`, `schedules`, `projects`, `browser`, `library`, `notifications`, `team-bridge`, plus settings: `settings:general`, `settings:models`, `settings:integrations`, `settings:imports`, `settings:instructions`, `settings:notifications`, `settings:appearance`, `settings:voice`, `settings:shortcuts`, `settings:account`, `settings:privacy`.

Use one compact card instead of a list of questions; don't repeat questions or known info; wait for the composer reply before acting. `preferences` fields: unique `id` (≤64 chars), `label`, `kind`: `single`/`multi` (`options` 2–10, optional matching `default`) or `text` (short optional detail; optional `placeholder`, `default`). Don't guess facts or preselect; say if answers go to global memory. `computer_setup` never auto-enables; `suggestedShortcut` is an ASCII chord (`alt+space` macOS, `ctrl+space` Windows/Linux; omit for platform default).

`provider-login` connects a known MCP plugin or model provider: keys exactly `type` and `target:{kind, id}`, `kind` `mcp_plugin` or `model_provider`, `id` unpadded lowercase `^[a-z0-9][a-z0-9_-]*$` (≤64 UTF-16 units). No title, description, icon, URL, account, scope, or credentials. Always include prose action `Open Settings → Integrations to log in.` or `Open Settings → Models to log in.` and never put provider ID/name/URL/account in it. Capable Desktop viewers show the card plus prose; old viewers, mobile and TUI keep prose. Rendering/history/replay/filtering never initiate authentication.

## Highlight the subject

Every chart type accepts optional `highlight` (high-contrast ink emphasis + bold label; others stay legible): `bar`/`line`/`pie`/`histogram` exact data labels (e.g. `"highlight":["Kimi K3.2 Flash"]`); `series` exact `labels` plus optional `highlightSeries` naming series labels; `scatter` `[x,y]` pairs matching `data`; `heatmap` exact `rowLabels`. Highlight only the one to three items asked about; omit when nothing is singled out; name them in prose. Terminal output bolds labels and spells out highlighted points.

## Plugin-defined views

Plugins may declare views via manifest `ui_views` (`lo.ui/v1`) or sandboxed MCP App `ui://` resources; matching tool results carry a host-attributed `plugin_ui` payload, so call the plugin tool normally instead of re-typing its data.

Examples:

```lop-ui
{"type":"bar","title":"Coding benchmark pass rate","data":[["Kimi K3.2 Flash",82],["Model B",74],["Model C",68]],"unit":"%","highlight":["Kimi K3.2 Flash"]}
```

```lop-ui
{"type":"computer_setup","title":"Enable Local Operator Computer","description":"Turn on the shortcut to summon the command bar anywhere.","suggestedShortcut":"alt+space","ctaLabel":"Enable"}
```

Plot numbers must be finite and within ±9,007,199,254,740,991; put larger exact counts or high-precision decimals in a table as quoted values. The schema is strictly closed: no CSS, arbitrary URLs, extra fields, or unapproved navigation targets. If no component fits, use prose or a file deliverable.
