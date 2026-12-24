---
name: inline-ui
description: Prefer inline charts, scatter plot and tables for comparisons, benchmarks, options, trends, rankings or data; read for when to use, schemas, JSON shapes and highlighting.
---

# Inline UI catalog

Use this only when the current request advertises inline UI: inline visuals let a data answer render as a chart, table or card in the viewer. Discovery is automatic for eligible turns in a compatible viewer on Anthropic Messages, Gemini, OpenAI/Codex Responses, OpenAI-compatible Chat Completions gateways (folded into the system message), and Radient. Amazon Bedrock Converse still uses normal prose so signed reasoning can replay against the same conversation.

## When to reach for it

Prefer a compact visual whenever the answer compares or ranks numbers, models, options, prices or scores (including "is X better than Y", benchmarks, before/after), shows a trend, distribution, composition, correlation or 2-D pattern, or presents multi-row exact values. Use `table` or `spreadsheet` instead of a Markdown table whenever inline UI is available; add a chart beside an exact table when the comparison is the point. Put the main finding and key numbers in one or two prose sentences so the answer survives without widgets. Skip widgets for a single value or a couple of unrelated numbers.

Chart choice: `bar` for discrete comparisons (sort descending when ranking), `line` or `series` for trends over ordered categories, `pie` only for a few parts of one whole, `scatter` for relationships, `histogram` for distributions, `heatmap` for matrices.

Never use a widget to replace `ask`: use `ask` for decisions and approvals. `actions` (including `settings:*` targets) fits lightweight navigation or updating settings, `preferences` structured preference capture, `computer_setup` enabling Local Operator Computer, `provider-login` connecting a provider — keep suggested actions sparing.

Choose the view that answers the question, not the most elaborate one. Use real data only; retain units, use a consistent scale, and label any aggregation. Don't use HTML, executable formulas, or a separate rendering call.

Place a single JSON object inside a top-level fenced block tagged `lop-ui`; put the closing backticks on their own line. Use `type` and a nonempty `title` on every component except the closed, titleless `provider-login` schema below. Data components allow at most 32 rows or points and 8 columns; keep labels short. Use a CSV or workbook deliverable for a full dataset or editable spreadsheet, and put a small read-only preview inline. Do not silently truncate data.

| Choose | Best for | Fields beyond `type` and `title` |
| --- | --- | --- |
| `bar` | Rank or compare discrete categories | `data`: `[label, value]` pairs; optional `unit`; optional `highlight` |
| `series` | Compare multiple series across common categories or periods | See modes below; optional `highlight`, `highlightSeries` |
| `line` | Trend over an ordered sequence with evenly spaced observations | Same as `bar`; keep records in chronological order; optional `highlight` |
| `pie` | Parts of one whole; use a bar for precise comparisons | Same as `bar`, with positive, mutually exclusive parts; use few categories; optional `highlight` |
| `scatter` | Relationship, clustering or outliers between two numeric variables | `xLabel`, `yLabel`, `data`: `[x, y]` numeric pairs; optional `highlight` |
| `histogram` | Distribution of one numeric variable | Same as `bar`, but use ordered, nonoverlapping, equal-width bin labels and nonnegative counts; optional `highlight` |
| `heatmap` | Two-dimensional patterns, such as weekday by hour or a correlation matrix | `columns`, `rowLabels`, `rows`: rectangular numeric matrix, `null` if missing; optional `unit`; optional `highlight` |
| `table` | Exact values or mixed details for comparison | `columns`: labels; `rows`: rectangular strings/numbers |
| `spreadsheet` | A read-only grid preview for tabular data | Like `table`, but `null` for blank cells; formula-like strings are literal text |
| `actions` | Direct the user to an app section or offer clickable follow-up replies | Optional `description`; `items` (1–8): `{label, description?, target \| prompt}` |
| `preferences` | Capture structured user preferences or onboarding profile inline | Optional `description`, `submitLabel`; `fields` (1–6): `{id, label, kind, ...}` |
| `computer_setup` | Let the user enable Local Operator Computer and configure its summon hotkey inline | Optional `description`, `suggestedShortcut` (e.g. `"alt+space"` or `"ctrl+space"`), `ctaLabel` |
| `provider-login` | Offer one-click connection for a known provider in a capable Desktop viewer | No `title`; exactly `target: {kind, id}` as specified below |

For `series`, specify `mode`, `labels` (category labels), and `series` (up to four objects, each with a `label` and `values` aligned to `labels`). Add `unit` when applicable. Choose:

- `grouped`: side-by-side comparisons in the same unit.
- `stacked`: show both total and contributions. Negative and positive contributions accumulate separately. Use only additive measures in a common unit.
- `percent`: show changing composition. Use nonnegative values with a positive total in every category; values are normalized within each category.
- `dual`: compare measurements with distinct units (some viewers show an exact, unit-labeled table). Set `unit` for the left axis and `rightUnit` for the right axis; set each series' `axis` to `left` or `right` and use both. Prefer separate charts if relative magnitudes or visual crossings could mislead.

Use one compact card in place of a list of questions. Give context in prose, but don't repeat the questions or ask for information you already have. Let the user answer in the chat composer. A pending choice or draft isn't a reply: wait for the user to send it before acting on it or saving it.

For `actions`, include 1–8 `items`. Every item has a `label`, an optional `description`, and **exactly one** of `target` (Desktop navigation) or `prompt` (a suggested chat reply). Keep `prompt` short and faithful to the visible label, with no hidden instructions or extra commitments. Allowed `target` values are strictly closed:

- Top-level views: `agents`, `agent-hub`, `schedules`, `projects`, `browser`, `library`, `notifications`, `team-bridge`
- Settings sections: `settings:general`, `settings:models`, `settings:integrations`, `settings:imports`, `settings:instructions`, `settings:notifications`, `settings:appearance`, `settings:voice`, `settings:shortcuts`, `settings:account`, `settings:privacy`

For `preferences`, prefer `single` or `multi` with short labels when you can list the options. Don't guess personal facts or preselect preferences. If you'll save answers in global memory for future chats, say so up front. Include 1–6 `fields`, each with a unique `id` (≤64 chars), `label`, and `kind`:
- `single`: pick one (`options`: 2–10 labels, `default?` matching one option).
- `multi`: pick any (`options`: 2–10 labels, `default?` array of matching options).
- `text`: only for a short, optional, open-ended detail (`placeholder?`, `default?`; no `options`).

For `computer_setup`, emit a compact setup card when the user asks how to pop up, enable, or rebind Local Operator Computer so they can turn it on and record a hotkey inline (or dismiss the card) without digging through Settings. All fields beyond `type` and `title` are optional: `description`, `suggestedShortcut` (canonical ASCII chord such as `"alt+space"` on macOS or `"ctrl+space"` on Windows/Linux; omit to default to the host platform's default), and `ctaLabel` (short accent button label, e.g. `"Enable"`). The card never auto-enables on render — the user clicks the button to save.

### Provider login

Use `provider-login` only when the user needs to connect a known MCP plugin or model provider. The payload is closed and has no `title`, description, icon, URL, account, scope, or credential fields:

```lop-ui
{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}
```

Top-level keys are exactly `type` and `target`; target keys are exactly `kind` and `id`. `kind` is `mcp_plugin` or `model_provider`. The ID is an unpadded, nonempty lowercase identifier of at most 64 UTF-16 code units matching `^[a-z0-9][a-z0-9_-]*$`. Arrays, extra keys, unknown kinds, padded IDs, URLs, display names, scopes, account data, and credentials are invalid.

Always include the ordinary-prose takeaway and the action the user can take without a card. Projection inserts deterministic noninteractive guidance for every viewer: `Open Settings → Integrations to log in.` for `mcp_plugin`, or `Open Settings → Models to log in.` for `model_provider`. Do not write the provider ID, name, URL, or account into that fallback prose. Capable Desktop viewers see the same text plus the optional card; old viewers, mobile, and TUI retain actionable prose without an interactive card. Provider placements yield to base prose and sibling widgets when space is limited.

Projection, history, replay, remount, and filtering never initiate authentication. Any browser login and logged-in state are handled separately by the Desktop auth adapter after an explicit click.

## Highlight the subject

Every chart type accepts an optional `highlight` list so the items the question is about stand out (high-contrast ink emphasis and bold label; others de-emphasised):

- `bar`, `line`, `pie`, `histogram`: exact data labels to emphasise (e.g. `"highlight": ["Kimi K3.2 Flash"]`).
- `series`: exact category labels from `labels` in `highlight`; optional `highlightSeries` names series labels.
- `scatter`: `[x, y]` numeric pairs matching points in `data`.
- `heatmap`: exact `rowLabels` to emphasise.

Highlight only the one to three items asked about, omit `highlight` when nothing is singled out, and name them in the prose. Terminal output bolds highlighted labels and spells out highlighted points.

## Plugin-defined views

Plugins may declare their own views: a manifest `ui_views` entry in the `lo.ui/v1` schema, or a sandboxed MCP App `ui://` resource. Their tool results carry a host-attributed `plugin_ui` view, so use the plugin tool normally and don't re-type its data as a `lop-ui` table unless a different cut is needed. Authors read `guide://plugin-ui` for the schema, fields and limits.

Examples:

```lop-ui
{"type":"bar","title":"Coding benchmark pass rate","data":[["Kimi K3.2 Flash",82],["Model B",74],["Model C",68]],"unit":"%","highlight":["Kimi K3.2 Flash"]}
```

```lop-ui
{"type":"series","title":"Monthly latency by region","mode":"grouped","labels":["Jul","Aug","Sep"],"series":[{"label":"US","values":[120,112,101]},{"label":"EU","values":[132,124,118]}],"unit":"ms","highlight":["Sep"],"highlightSeries":["US"]}
```

```lop-ui
{"type":"table","title":"Invoice line items","columns":["Item","Qty","Unit price","Total"],"rows":[["Design retainer",1,"$4,000","$4,000"],["Support hours",12,"$150","$1,800"]]}
```

```lop-ui
{"type":"heatmap","title":"Requests by shift","columns":["Early","Late"],"rowLabels":["Mon","Tue"],"rows":[[18,50],[12,null]],"unit":"requests"}
```

```lop-ui
{"type":"actions","title":"What would you like help with?","items":[{"label":"Help me connect my tools","prompt":"Help me connect my tools"},{"label":"Show me how to build a team","prompt":"Show me how to build a team"}]}
```

```lop-ui
{"type":"preferences","title":"How you work","description":"I'll save the preferences you send in global memory for future chats.","submitLabel":"Reply","fields":[{"id":"tasks","label":"What do you often work on?","kind":"multi","options":["Writing","Research","Code","Planning"]},{"id":"style","label":"How much detail do you prefer?","kind":"single","options":["Just the answer","Key points","Step by step"]}]}
```

```lop-ui
{"type":"computer_setup","title":"Enable Local Operator Computer","description":"Turn on the global shortcut to summon or dismiss the floating command bar from anywhere.","suggestedShortcut":"alt+space","ctaLabel":"Enable"}
```

Plot numbers must be finite and within the safe numeric range (absolute value at most 9,007,199,254,740,991). Put larger exact counts or decimals needing extra precision in a table as quoted values. The schema is strictly closed: no custom CSS, arbitrary URLs, extra fields, or unapproved navigation targets. If no component fits, use prose or a file deliverable instead of inventing a type.
