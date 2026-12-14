---
name: inline-ui
description: Choose an inline chart, graph, pie, scatter plot, histogram, heatmap, table, spreadsheet grid, or interactive action/preference card for an answer. Read for the component catalog and JSON shapes.
---

# Inline UI catalog

Use this only when the current request advertises inline UI. Discovery is automatic for eligible turns in a compatible viewer on Anthropic Messages, Gemini, OpenAI/Codex Responses, and Radient. Other OpenAI-compatible Chat Completions gateways do not advertise widgets because downstream models can require strict chat templates. Amazon Bedrock Converse also uses normal prose so signed reasoning can replay against the same conversation.

Choose the view that answers the question, not the most elaborate one. Keep the main finding in normal prose so it survives in viewers without widgets. Use real data only; retain units, use a consistent scale, and label any aggregation. Don't use HTML, executable formulas, or a separate rendering call.

Place a single JSON object inside a top-level fenced block tagged `lop-ui`; put the closing backticks on their own line. Use `type` and a nonempty `title` on every component. Data components allow at most 32 rows or points and 8 columns; keep labels short. Use a CSV or workbook deliverable for a full dataset or editable spreadsheet, and put a small read-only preview inline. Do not silently truncate data.

| Choose | Best for | Fields beyond `type` and `title` |
| --- | --- | --- |
| `bar` | Rank or compare discrete categories | `data`: `[label, value]` pairs; optional `unit` |
| `series` | Compare multiple series across common categories or periods | See modes below |
| `line` | Trend over an ordered sequence with evenly spaced observations | Same as `bar`; keep records in chronological order |
| `pie` | Parts of one whole; use a bar for precise comparisons | Same as `bar`, with positive, mutually exclusive parts; use few categories |
| `scatter` | Relationship, clustering or outliers between two numeric variables | `xLabel`, `yLabel`, `data`: `[x, y]` numeric pairs |
| `histogram` | Distribution of one numeric variable | Same as `bar`, but use ordered, nonoverlapping, equal-width bin labels and nonnegative counts |
| `heatmap` | Two-dimensional patterns, such as weekday by hour or a correlation matrix | `columns`, `rowLabels`, `rows`: rectangular numeric matrix, `null` if missing; optional `unit` |
| `table` | Exact values or mixed details for comparison | `columns`: labels; `rows`: rectangular strings/numbers |
| `spreadsheet` | A read-only grid preview for tabular data | Like `table`, but `null` for blank cells; formula-like strings are literal text |
| `actions` | Direct the user to an app section or offer clickable follow-up replies | Optional `description`; `items` (1–8): `{label, description?, target \| prompt}` |
| `preferences` | Capture structured user preferences or onboarding profile inline | Optional `description`, `submitLabel`; `fields` (1–6): `{id, label, kind, ...}` |

For `series`, specify `mode`, `labels` (category labels), and `series` (up to four objects, each with a `label` and `values` aligned to `labels`). Add `unit` when applicable. Choose:

- `grouped`: side-by-side comparisons in the same unit.
- `stacked`: show both total and contributions. Negative and positive contributions accumulate separately. Use only additive measures in a common unit.
- `percent`: show changing composition. Use nonnegative values with a positive total in every category; values are normalized within each category.
- `dual`: compare measurements with distinct units (some viewers show an exact, unit-labeled table). Set `unit` for the left axis and `rightUnit` for the right axis; set each series' `axis` to `left` or `right` and use both. Prefer separate charts if relative magnitudes or visual crossings could mislead.

For `actions`, include 1–8 `items`. Every item has a `label`, an optional `description`, and **exactly one** of `target` (to navigate inside the app) or `prompt` (a short suggested reply sent back to chat when clicked). Allowed `target` values are strictly closed:

- Top-level views: `agents`, `agent-hub`, `schedules`, `projects`, `browser`, `library`, `notifications`, `team-bridge`
- Settings sections: `settings:general`, `settings:models`, `settings:integrations`, `settings:imports`, `settings:instructions`, `settings:notifications`, `settings:appearance`, `settings:voice`, `settings:shortcuts`, `settings:account`, `settings:privacy`

For `preferences`, include 1–6 `fields`, each with a unique `id` (≤64 chars), `label`, and `kind`:
- `text`: free-form input (`placeholder?`, `default?`; no `options`).
- `single`: pick one (`options`: 2–10 labels, `default?` matching one option).
- `multi`: pick any (`options`: 2–10 labels, `default?` array of matching options).

Examples:

```lop-ui
{"type":"heatmap","title":"Requests by shift","columns":["Early","Late"],"rowLabels":["Mon","Tue"],"rows":[[18,50],[12,null]],"unit":"requests"}
```

```lop-ui
{"type":"actions","title":"Jump into setup","description":"Open a section directly or pick a quick next step.","items":[{"label":"Connect tools & plugins","description":"Gmail, Slack, Linear, GitHub, Notion","target":"settings:integrations"},{"label":"Import past chats","description":"Bring history from Claude Code, Codex, or ChatGPT","target":"settings:imports"},{"label":"Build my first team","prompt":"Help me set up a team for my main repository"}]}
```

```lop-ui
{"type":"preferences","title":"Tailor Local Operator to you","description":"Share a few details so I can save them to global memory.","submitLabel":"Save preferences","fields":[{"id":"role","label":"What do you mainly work on?","kind":"text","placeholder":"e.g. backend engineer, founder, researcher"},{"id":"focus","label":"What would you like help with first?","kind":"multi","options":["Coding & PR review","Email & calendar","Research & writing","Ops & monitoring"]},{"id":"style","label":"Preferred response style","kind":"single","options":["Concise & direct","Detailed walkthroughs","Balanced"],"default":"Concise & direct"}]}
```

Plot numbers must be finite and within the safe numeric range (absolute value at most 9,007,199,254,740,991). Put larger exact counts or decimals needing extra precision in a table as quoted values. The schema is strictly closed: no custom CSS, arbitrary URLs, extra fields, or unapproved navigation targets. If no component fits, use prose or a file deliverable instead of inventing a type.
