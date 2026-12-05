# Honest data, tables, charts, tools, and product copy

Choose the representation that proves the claim with least friction, and write copy like a direct, trusted colleague.

## Choose geometry before components

- One clear conclusion -> concise prose (do not fabricate a chart or KPI card strip).
- Exact lookup or row-by-row comparison -> semantic `<table>`.
- Shape, trend, distribution, or magnitude comparison where visual scanning beats reading numbers -> chart or diagram.
- Testing assumptions on a live model -> interactive calculator or parameter tool.

## Evidence-first tables

- Use semantic HTML (`<table>`, `<caption>`, `<thead>`, `<tbody>`, optional `<tfoot>`, `scope="col"`/`"row"`).
- **Full width by default:** let evidence tables span the available section width with the intro above them. Never strand a 5+ column table in a narrow split rail or clip/shrink headers to preserve an empty neighboring column.
- **Matching alignment:** left-align text columns and their headers; right-align numeric columns and their headers (including totals and placeholders) with `font-variant-numeric: tabular-nums`. Never left-align or center a header over right-aligned numbers.
- **Row and baseline alignment:** bottom-align multi-line column headers only; set body cells to `vertical-align: baseline` so every cell aligns to the row's first text baseline when a sibling cell wraps.
- **Column ergonomics:** give row labels enough width that ordinary short labels stay on one line instead of wrapping beside unused sibling space. Group related rows with semantic row groups (`<tbody>` or subheaders) instead of repeating the same category value in every row (keep the column only if row-level sorting/filtering needs it). Reorder columns around the lookup task before shrinking text.
- **Long audit tables:** default to a neutral, declared decision-relevant subset (for example failures or exceptions), display current and total counts, and provide an explicit control to view all rows.

## Honest charts and diagrams

- **Square data marks:** bars, columns, tracks, stacked segments, and legend swatches have square corners (`border-radius: 0`, no SVG `rx`). Corner radius belongs to controls and surfaces, never to data encodings. (Point marks may be circles.)
- **Honest scales:** use zero baselines for length encodings; for small meaningful deltas, show an explicit delta view rather than cropped bars or indistinguishable full-length bars. When denominators differ across peers, choose count vs rate deliberately and show count + base beside any rate.
- **Shared layout tracks for horizontal bars:** lay out repeated horizontal bar rows in one shared parent grid/subgrid (shared label lane, shared plot lane, shared value/annotation lanes) so label length never shifts plot start/end lines across rows.
- **Direct labels and anchored annotations:** prefer direct labels over legends, reserving clear non-overlapping lanes in both themes. Center value labels and event lines on the bar/bin they describe (never part-way across); draw event/threshold markers as thin 1px dashed lines behind marks. When an arrow joins before -> after values, give the arrow its own centered lane with the first value flush right and second flush left. Provide a caption stating the takeaway plus what the chart does not establish, and a text/table alternative.
- **Diagrams:** align nodes to shared grid lines with equal gaps, route connectors orthogonally without crossing nodes or labels, weight the main path heavier than secondary paths, and use one consistent solid-triangle arrowhead ending cleanly at the line's base.

## Interactive calculators and parameter tools

- Define **one canonical state model**: variables, fixed inputs, formulas, units, full internal precision, ranges, increments, defaults, and display precision.
- **One control per variable;** fixed parameters are displayed as facts, never as disabled or fake controls.
- Pre-render the default result and update dependent outputs atomically from full precision before formatting.
- When the tool is the screen's job, make it dominant in the first viewport without ceremonial static recaps above or below it.
- Preserve invalid user input and the last valid computed output with clear validation feedback rather than silently clamping or resetting values.

## Direct, anti-AI product copy

- **Claim headings:** write sentence-case headings stating the specific claim, state, or user question ("API key expires in 3 days", not "KEY MANAGEMENT" or "01 / OVERVIEW"). Never use all-caps tracked eyebrows, genre labels, or decorative numbers.
- **Clear, consistent mechanics:** active voice, concrete nouns, second person ("you"), numerals for counts (`8 items`), non-breaking space between numbers and units (`10 MB`), comma separators from 4 digits (`12,400`), consistent currency/decimal precision (never mix `$4` and `$4.00` in one list), and one consistent noun per concept across the whole flow.
- **Specific CTAs and punctuation:** label every action `Verb + Noun` ("Save API key", "Delete workspace" — never bare "Submit", "Continue", "OK", or "Confirm"). Use the ellipsis character `…` (not `...`) for actions requiring further input ("Rename…") and in-progress states ("Saving…").
- **Exit-guiding error messages:** name what happened and the concrete action to recover ("API key expired. Generate a new key in Account settings."), never blame the user or dead-end with bare "Something went wrong".
- **Simplify language, never the claim:** write plainly while preserving every unit, time period, population, condition, and material caveat directly beside the claim (never bury decisive caveats in footnotes or turn a bounded test result into an unqualified boast).
- **Hard-reject AI copy tells and leaked jargon:**
  - Em dashes (`—`) where a comma, colon, period, or parentheses belong.
  - Hype adjectives: `seamless`, `effortless`, `powerful`, `robust`, `blazing`, `supercharge`, `unleash`, `revolutionize`, `game-changing`, `cutting-edge`, `next-generation`, `world-class`, `best-in-class`, `elevate`, `unlock`, `empower`, `delve`, `leverage`.
  - Rhetorical questions, exclamation marks in product/evidence UI, reframes (`"It's not X, it's Y"`), rebuttal cadence (`"No X. No Y. Just Z."`), and redundant summary/recap blocks.
  - Authoring/design vocabulary leaking into user copy (`"hierarchy"`, `"composition"`, `"focal relationship"`, or process narration explaining how the screen was laid out).
