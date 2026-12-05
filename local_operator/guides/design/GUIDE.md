---
name: design
description: "UI/UX design and review craft: avoid vibe-coded defaults (card overload, long scrolls, decorative chrome), use progressive disclosure, clear rhythm, and direct copy."
---

# UI/UX design craft

Good interfaces solve one user job with the smallest coherent change, clear visual hierarchy, forgiving interactions, and plain language. Avoid generated-design templates and decorative chrome.

## Which resource to load

| Need | Resource |
|---|---|
| Designing or shaping a new screen, flow, or component | `skill://frontend-design` (plus its `references/` sheets) |
| Measuring contrast, geometry, states, reflow, and copy on a rendered surface | `skill://design-qa` (plus its `references/` sheets) |
| Independent Design + UX review on a user-visible PR/MR | `task(agent="designer")` (consolidated visual craft + live UX flow) |
| Dedicated narrow review (flow-only, terminal-only, copy-only) | `ux-reviewer`, `tui-designer`, or `copy-reviewer` |
| Capturing real rendered browser frames | `guide://browser` (never install a separate browser engine) |

## Start with the job, not pixels

- Name the audience, setting/canvas, the ONE job, primary action, decisive evidence, and material caveat before sketching layout or picking components.
- Choose the smallest coherent intervention: consider better defaults, smarter behavior, or existing patterns before adding UI or new settings.
- Match the canvas (app UI, settings, dashboard, document/report, marketing page, slide deck, fixed graphic, terminal). Never leak one canvas's habits onto another: a settings screen is not a marketing hero, a report is not a campaign, and a slide is not a dense document.
- Support two reading speeds on dense or evidence views: put the decisive answer, primary proof, and primary action in the first viewport; keep exhaustive audit detail below or behind progressive disclosure.
- Before building non-trivial UI, privately name the obvious template layout and reject it unless earned. Compare two structurally distinct topologies (not palette swaps) and pick the one with least mediation.

## Reject vibe-coded reflexes

- **Excessive cards and uniform card grids:** Default to one continuous canvas. Earn a card, fill, or border only for selection, interaction, warning, contrast, or grouping that spacing alone cannot express. Hard-reject nested cards (card-in-card), dark rounded boxes wrapping every chart or tool, repeated KPI boxes when one composed strip or table is clearer, and equal grid cells for materially unequal items.
- **Long scrolls and screen dumping:** Never dump every setting, option, or audit ledger onto one sprawling page. Put sensible defaults and primary actions up front; push advanced/secondary settings, verbose metadata, and rare options behind progressive disclosure (native `<details>`/expanders, tabs, drawers/sheets, sub-views, or a neutral, declared decision-relevant default filter showing current and total counts with an explicit way to view all). Every section must answer a new user question: cut duplicate summaries, repeated CTAs, and repeated identical section silhouettes.
- **Decorative chrome and badge sprawl:** Hard-reject decorative gradients, gradient text, glows, blobs, stripes, textures, grid backgrounds, glassmorphism where solid surfaces work, colored side rails, ornamental shadows, fake depth, stock imagery, fake screenshots, arbitrary icon tiles, all-caps tracked eyebrows/overlines, decorative numbered headings (`01 / 02`), and pills/badges for ordinary metadata or labels.
- **Rewrite, don't shrink; avoid sterile overcorrection:** Never shrink body copy into tiny gray prose to force density; rewrite or progressively disclose instead. Restraint is not a blank black-and-white template: hold one clear focal anchor, crisp alignment, and distinct weights. Verify with the **squint test** and **text-mask test** (when text is blurred, focal weight, grouping, and progression must remain unmistakable).

## Visual rhythm, data, UX, motion, and copy

- **Relational vertical rhythm:** Use one spacing scale (for example 4px base) with 4 to 6 clearly separated levels (~1.5x steps) and **one gap owner** per group (parent gap; reset competing child margins). Keep space above a heading at least 2x space below it; bind captions/helpers/units to their object (space after >= 2x space before); keep container padding >= largest internal gap; align side-by-side column tops and first baselines. Diagnose **quantity** (busy: remove, combine, or progressively disclose) separately from **intensity** (loud: dial back competing color, weight, borders, surfaces, and motion while keeping one focal anchor). Use color for meaning paired with a non-color cue, never green merely because a figure is favorable.
- **Honest tables, charts, and tools:** Pick geometry before components (tables for exact lookup, prose for one conclusion, charts only when visual shape beats numbers). Span tables full available width; align headers to cells (left text, right numbers with `tabular-nums`); baseline-align body cells across wrapped rows; group rows instead of repeating a category column. Keep chart marks square (corner radius belongs to controls/surfaces, never bars or tracks), use zero baselines for lengths, share layout tracks across horizontal bar rows, prefer direct labels to legends, and anchor annotations to their mark. Give calculators/parameter tools one canonical state model, one control per variable, no controls for fixed inputs, and preserve invalid entries beside the last valid result.
- **Forgiving UX and stillness:** Use radio buttons or segmented controls for 2 to 3 static options (keep choices visible); use selects or search for larger sets. Never nest modals. Keep flows keyboard-first with `:focus-visible`, matching visual and hit targets (>= 24px desktop, >= 44px touch) with no label dead zones, real `<a>` links for navigation, URL state for filters/tabs/pagination, and unsaved-changes warnings. Never block paste or typing; never pre-disable submit (surface field-adjacent errors on submit and focus the first error); trim input whitespace; set `min-width: 0` on flex/grid children so wide tables/code scroll inside their container. Default to stillness: animate compositor properties (`transform`, `opacity`) only to clarify cause/effect or confirm action, respect `prefers-reduced-motion`, delay spinners ~150 to 300ms with ~300 to 500ms minimum duration, and reject marquees, fake typing cursors, pulsing decorative dots, scroll-gated reveals, hover-moving imagery, parallax, and `transition: all`.
- **Direct product copy:** Use sentence-case claim headings, active voice, concrete nouns, second person, numerals for counts (`8 items`), non-breaking spaces before units (`10 MB`), consistent precision and terminology, specific `Verb + Noun` CTAs ("Save API key", never bare "Submit", "Continue", "OK", "Confirm"), ellipsis `…` for follow-up input or in-progress states, and exit-guiding errors naming cause plus recovery. Simplify wording without dropping qualifiers or hiding decisive caveats. Strip AI tells (em dashes, hype words, rhetorical questions, exclamation marks in product/evidence UI, reframes, rebuttal cadence, redundant recaps, and leaked authoring/design jargon like "hierarchy" or "composition").

## Observable rules and review proof

- State every design rule and review finding as an observable fact ("Span evidence tables across the full section width"), never vague taste ("make it cleaner").
- Fix repeated mechanical defects at the highest enforceable level: linter, then test, then prose.
- Always inspect real rendered frames (via `guide://browser` or real styled TUI captures) across states and viewports before signing off. See `guide://delivery` for 2-wave review convergence and worktree rules.
