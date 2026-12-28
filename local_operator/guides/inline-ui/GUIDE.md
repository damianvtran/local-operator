---
name: inline-ui
description: Prefer inline charts, timelines, scatter plot and tables for trends, chronology, comparisons or data; read for when to use, schemas and highlighting.
---

# Inline UI catalog

Use only when the request advertises inline UI. Discovery is automatic on Anthropic Messages, Gemini, OpenAI/Codex Responses, OpenAI-compatible Chat Completions and Radient; Bedrock Converse uses prose so signed reasoning replays.

## When to choose it

Prefer a compact visual when the answer compares/ranks numbers, models, options, prices or scores, shows a trend, distribution, composition, correlation or 2-D pattern, or lists multi-row exact values. Use `table`/`spreadsheet` instead of a Markdown table, with a chart beside an exact table when comparison is the point. For history, chronology, milestones, or the evolution of a topic use `timeline` — **never draw a `bar` chart of "years since X" for historical milestones** (era labels like `"c. 1760"` or `"1883–1911"` are not numbers, and ordinal spacing must not masquerade as elapsed time). Keep `line`/`series` for numeric trends over time. Keep the finding and key numbers in prose so the answer survives without widgets; skip widgets for one value or unrelated numbers. Sort `bar` rankings descending.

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
| `image_grid` | Comparing 2+ local images (before/after, galleries) | `columns` int 1–4 (default 2); `images` 1–16 of `{src, label?}` (row-major pairs); local raster `src` `/abs/...` or `~/...`; rules below |
| `timeline` | History, chronology, milestones, evolution of a topic | `events` (1–32 `{date, label, description?}` in chronological order; `date` shown verbatim); optional `highlight` (1–8 exact event `label`s) |
| `actions` | Clickable replies | Optional `description`; `items` (1–8): `{label, description?, target \| prompt}` |
| `preferences` | Preference capture | Optional `description`, `submitLabel`; `fields` (1–6): `{id, label, kind, ...}` |
| `computer_setup` | Enable Computer | Optional `description`, `suggestedShortcut`, `ctaLabel` |
| `provider-login` | Provider login | No `title`; exactly `target: {kind, id}` |

`series` takes `mode`, `labels`, `series` (1–4 `{label, values}` aligned to labels), optional `unit`. Modes: `line` multi-series lines (models/metrics over time); `grouped` side-by-side bars; `stacked` additive totals (signs accumulate separately); `percent` composition (nonnegative, positive total); `dual` two units (`unit` left, `rightUnit` right, each series `axis`, both required).

`actions` items need `label`, optional `description`, and exactly one of `target` (Desktop navigation) or `prompt` (short faithful reply; no hidden instructions). Targets: `agents`, `agent-hub`, `schedules`, `projects`, `browser`, `library`, `notifications`, `team-bridge`, plus settings: `settings:general`, `settings:models`, `settings:integrations`, `settings:imports`, `settings:instructions`, `settings:notifications`, `settings:appearance`, `settings:voice`, `settings:shortcuts`, `settings:account`, `settings:privacy`.

Use one compact card, not a list of questions; don't repeat known info; wait for the composer reply before acting. `preferences` fields: unique `id` (≤64 chars), `label`, `kind`: `single`/`multi` (`options` 2–10, optional matching `default`) or `text` (optional `placeholder`, `default`). Don't guess or preselect; say if answers go to global memory. `computer_setup` never auto-enables; `suggestedShortcut` is an ASCII chord (`alt+space` macOS, `ctrl+space` Windows/Linux; omit for platform default).

`provider-login` connects an MCP plugin or model provider: keys exactly `type` and `target:{kind, id}` (`kind` `mcp_plugin` or `model_provider`, `id` unpadded lowercase `^[a-z0-9][a-z0-9_-]*$`, ≤64 UTF-16 units). No `title`, other fields, URLs, account data, scopes or credentials. Include prose `Open Settings → Integrations to log in.` or `Open Settings → Models to log in.` with no provider ID/name/URL/account. Capable Desktop shows card + prose; others keep prose; rendering never initiates auth.

## `image_grid` rules and limits

- **Top-level fields.** `title` is **required**, non-blank and ≤**256 UTF-16 units**. `columns` is an integer 1–4 (default `2` when omitted; booleans, floats and strings are rejected). `images` is a list of **1–16** items — **split larger sets into multiple `image_grid` blocks of ≤16 images**, never emit 17+ in one fence. Item keys are **closed** to `src` plus optional `label`: `caption`, `alt` or any unknown item key rejects the whole widget (top-level extra keys are stripped).
- **`label`** (optional): ≤**128 UTF-16 units** (`"😀"*64` = 128 units passes; `"😀"*65` = 130 units fails), non-blank after trimming, single-line plain text with no C0/C1 controls and no bidi override/isolate controls (`U+202A–U+202E`, `U+2066–U+2069`). When omitted it defaults to the filename basename. `src` and `label` per item in row-major order: `[before1, after1, before2, after2, before3, after3]` (3 pairs = 6 items, `columns: 2` → one compact grid, never 6 separate full-row embeds).
- **`src`**: stripped string, ≤**1024 UTF-16 units**, local absolute `/abs/...` (**preferred** over `~/...`, never `//`) or `~/...`. Never a URL, `file://`, data URI or relative path; no `..` path segment, no `<`/`>`, no `U+FEFF` BOM anywhere, and no Unicode general category `C` characters (control, format, private-use, surrogate or unassigned). Raster suffix only, case-insensitive: **`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`** — never `.svg`, `.tiff`, `.heic`/`.heif` (Chrome/Android `<img>` cannot decode raw HEIC), `.avif` or `.txt`. Max file size **20 MiB** (`INLINE_IMAGE_MAX_BYTES` = 20,971,520 bytes). The phone `/inline-image` route also confines resolved files to the session `cwd`, home directory, session scratchpad and temp dirs (`/tmp`, `/var/tmp`, `$TMPDIR`) and applies the supplement denylist.
- **Placement, fallback and interleaving.** Capable opted-in viewers render the grid **in place at its span/position between surrounding prose** (`markdown → grid → markdown`); non-capable or non-opted viewers render the `F` Markdown fallback **in place at the same position** (`F` = `**title**` followed by `![alt](dest)` lines, where `dest` is `src` verbatim without angle brackets when free of whitespace/`()<>` and percent-encoded otherwise, so CommonMark and the phone Markdown image regex both parse it). `text` (and `span` = UTF-16 length of `"\n\n" + F + "\n\n"`) is byte-identical across viewer capabilities. If an `image_grid` fence fails validation, viewers do **not** silently erase images: they emit salvaged `F` Markdown from recoverable local `src` items (even odd suffixes) with no grid placements, or keep the literal fenced block when no safe local `src` exists.

## `timeline` rules and limits

- **Closed keys.** Top-level keys are **closed** to `type`, `title`, `events`, optional `highlight` — any extra top-level key rejects the whole widget (unlike data charts, where unknown top-level keys are stripped). Event item keys are also **closed** to `date`, `label`, optional `description`.
- **Limits and normalization.** `title` is required, non-blank after trimming and ≤**256 UTF-16 units**. `events` is a list of **1–32** items. `date` and `label` are strings whose RAW length is ≤**64 UTF-16 units** (`"😀"*32` = 64 units passes; `"😀"*33` = 66 fails) and non-blank after trimming. `description` (optional) is a string ≤**256 UTF-16 units** RAW. Every payload string (`title`, `date`, `label`, non-blank `description`, `highlight` entries) is trim-normalized using ECMAScript `.trim()` whitespace rules identically in Python and TS (so BOM `U+FEFF` trims away while `U+0085`/`U+001C` stay literal), and a blank-after-trim `description` is omitted from the normalized event object entirely. `highlight` (optional) is **1–8** strings, each non-blank after trimming and ≤**64 UTF-16 units trimmed** (`[]` rejects); entries match an event when `entry.trim() == event.label.trim()`, are stored trimmed in original order (not deduplicated), and unmatched names highlight nothing without rejecting the widget. All four validators (core Python, Desktop, phone web, native mobile) share these exact predicates and normalization.
- **`date` is display text, never parsed into numbers or positions.** Author events in **chronological order**: the widget renders them in authored order along a rail, never re-sorts or scales by time. ISO dates (`"1833-08-29"`), bare years (`"1833"`), spans (`"1883–1911"`) and era labels (`"c. 1760"`, `"Late 18th c."`) are all displayed verbatim.
- **Placement, fallback and interleaving.** Needs **no new capability flag** beyond base inline UI (`inline-ui-v1` / `inline_ui: true`). Capable opted-in viewers receive a placement with `span` and replace `text[offset:offset+span]` in place with the timeline widget (horizontal card rail on wide desktop, vertical rail on phone/narrow surfaces) between surrounding prose; non-capable viewers and TUI render `F` in place as a **vertical Markdown list** (`**title**`, blank line, then `- date — label` per event with highlighted labels wrapped in `**...**` and ` — description` appended when present — never a wide table). `F` is padded as `"\n\n" + F + "\n\n"` inside `text`, so `text` (`span` = UTF-16 length of that padded string) is byte-identical across all viewer capabilities. A rejected `timeline` fence drops like other non-grid widgets (no salvage).

Examples (Industrial Revolution → workers' rights):

```lop-ui
{"type":"timeline","title":"From steam power to factory reform","events":[{"date":"c. 1760","label":"Steam power spreads","description":"Newcomen and Watt engines mechanise mills and mines"},{"date":"1802","label":"Health and Morals of Apprentices Act","description":"First factory Act; apprenticed child limits on paper, rarely enforced"},{"date":"1833","label":"Factory Act + inspectors","description":"First effective factory inspectors appointed; child labour hours capped"},{"date":"1847","label":"Ten Hours Act","description":"Ten-hour working day for women and young people in textile mills"},{"date":"1883–1911","label":"State welfare laws","description":"From German social insurance laws to the UK National Insurance Act"}],"highlight":["Factory Act + inspectors","Ten Hours Act"]}
```

```lop-ui
{"type":"timeline","title":"Release milestones","events":[{"date":"2026-03-14","label":"Alpha","description":"Internal dogfood builds"},{"date":"2026-05-02","label":"Beta","description":"External testers invited"},{"date":"2026-06-19","label":"GA","description":"General availability"}],"highlight":["GA"]}
```

## Highlight the subject

Highlight (ink emphasis + bold label; other marks stay legible) uses exact labels ≤64 chars (trimmed): `highlight` = data labels for `bar`/`line`/`pie`/`histogram`, category `labels` for `series`, `rowLabels` for `heatmap` (`highlightColumns` for columns), first-column values for `table`/`spreadsheet`, event `label`s for `timeline`; `highlightSeries` names series labels. On `scatter`, pass `labels` (point names, ≤64 chars) and name points in `highlight` (or `[x,y]` pairs); highlighted points get on-plot name labels and named tooltips. Highlight what the question singles out (1–3 items: the asked-about model/option, Pareto-best or outlier points, a peak or dropoff, the subject's `highlightSeries` line); omit when nothing is singled out, and name highlights in prose. Terminal output bolds labels.

## Plugin-defined views

Plugins may declare `ui_views` (`lo.ui/v1`) or MCP App `ui://` views; matching tool results carry a host-attributed `plugin_ui` payload, so call the plugin tool normally.

Examples:

```lop-ui
{"type":"table","title":"Hosting plans","columns":["Plan","$/mo","RAM"],"rows":[["Hobby",0,"4 GB"],["Team",49,"32 GB"]],"highlight":["Team"]}
```

```lop-ui
{"type":"scatter","title":"Cost vs intelligence","xLabel":"$/M tokens","yLabel":"IQ","data":[[5,78],[1.5,44]],"labels":["Opus","K3.2 Flash"],"highlight":["K3.2 Flash"]}
```

Plot numbers must be finite and within ±9,007,199,254,740,991; put larger exact counts or high-precision decimals in a table as quoted values. The schema is strictly closed: no CSS, remote URLs, extra image item keys or unapproved navigation targets; image `src` references local `/...` or `~/...` file paths only. If no component fits, use prose or a file deliverable.

```lop-ui
{"type":"image_grid","title":"Checkout before and after","columns":2,"images":[{"src":"/tmp/checkout/before-1.png","label":"1. Before"},{"src":"/tmp/checkout/after-1.png","label":"1. After"},{"src":"/tmp/checkout/before-2.png","label":"2. Before"},{"src":"/tmp/checkout/after-2.png","label":"2. After"}]}
```
