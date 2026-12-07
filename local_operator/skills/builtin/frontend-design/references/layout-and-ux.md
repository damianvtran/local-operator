# Layout rhythm, progressive disclosure, UX, and motion

Structure comes from spatial relationships, disciplined disclosure, forgiving interaction mechanics, and stillness by default.

## Relational vertical rhythm

Distance is the first signal of structure: what belongs together sits closer than what does not.

- **One spacing scale:** pick a single base (for example 4px: 4, 8, 12, 16, 20, 24, 32, 40, 48, 64) and never invent off-scale pixels to force a fit.
- **4–6 distinct levels, ~1.5x apart:** assign one distance per structural relationship (inside a unit, between items in a group, between groups, between sections) and keep levels at least 1.5x apart so adjacent roles never blur together. Same relationship, same distance everywhere.
- **One gap owner per group:** the parent flex/grid/stack owns `gap`; reset competing margins on direct children so margins never stack or fight.
- **Headings belong to what follows:** space above a heading is at least **2x** the space below it. A heading must never sit closer to the previous block than to its own content.
- **Annotations bind to their object:** captions, helpers, units, and legends sit closer to what they qualify than to anything else; space after them is at least **2x** the space before them.
- **Containers hold their content:** inner padding of a bordered or filled container is at least as large as the largest internal gap, and its first and last children add zero outer margin.
- **Aligned columns and clean transitions:** side-by-side blocks align tops and first baselines with unmistakable gutters so wrapped lines never visually bridge columns. Tighten leading as type grows (~1.5 body, 1.2–1.3 headings, 1.0–1.1 display). Judge the whole transition: eliminate accidental empty rectangles from underfilled splits or orphaned final rows.

## Quantity vs intensity

Diagnose crowding and visual noise separately:

- **Busy (too much quantity):** remove, combine, reorder, or progressively disclose content. Changing colors or shrinking fonts will not fix an overloaded screen.
- **Loud (too much intensity):** reduce competing color, scale, weight, borders, surfaces, and motion while preserving **one** deliberate focal anchor.
- **Color for meaning only:** build on a neutral base; spend color on status, selection, primary action, or data distinctions, always paired with a non-color cue (label, icon, pattern). Never color a figure or bar green solely because it is favorable or important.

## Progressive disclosure patterns

Avoid long scrolling dumps and exposed-everything settings screens:

- **Sensible defaults first:** lead with the 20% of controls or facts needed for 80% of tasks. Keep the first viewport focused on the primary job and action.
- **Native disclosures and expanders:** place secondary or advanced settings, diagnostic metadata, and rationale behind `<details>`/disclosure toggles rather than always-open panels.
- **Tabs, sub-views, and detail drawers:** separate distinct jobs (general vs advanced, overview vs audit log) into tabs, routes, or slide-over drawers/sheets instead of stacking every workflow onto one scroll.
- **Neutral default subsets for long ledgers:** default large filterable tables/lists to a declared, neutral decision-relevant view (for example failures, exceptions, or active items), show `showing X of Y`, state the active filter rule, and provide a one-click control to view all.

## Forgiving UX and interaction semantics

- **Right control for option count:** use radio buttons or segmented controls for **2–3 static options** so every choice is visible without an extra click. Use selects or searchable comboboxes for 4+ or dynamic options.
- **Never nest modals:** use inline disclosure, a stepped flow inside one dialog, or a dedicated route instead of stacking dialogs.
- **Keyboard and focus:** every flow keyboard-operable; visible, unobscured `:focus-visible` (and `:focus-within` for grouped controls); sticky headers/overlays never cover focused elements; manage focus traps and return focus on dialog/menu close.
- **Hit targets and dead zones:** match visual and hit targets (>= 24px desktop, >= 44px touch). Labels and checkboxes/radios share one continuous hit target with zero dead zones. Use >= 16px input font size on mobile to prevent iOS Safari auto-zoom, and never disable browser zoom.
- **Navigation and URL state:** use real `<a>`/`<Link>` elements for navigation so Cmd/Ctrl+click, middle-click, and copy-link work. Persist filters, tabs, pagination, and expanded views in the URL so refresh, Back/Forward, and sharing work. Warn before losing unsaved form changes.
- **Forgiving forms:** never block paste or typing (even on numeric fields — accept input and show clear validation feedback rather than silently eating keystrokes). Do not pre-disable submit buttons; allow submission to surface field-adjacent errors and focus the first invalid field. Disable submit while in-flight (keep label + show indicator). Trim leading/trailing whitespace on submit. Support Enter to submit single-field forms and Cmd/Ctrl+Enter in textareas.
- **Resilient layout and scrolling:** set `min-width: 0` on flex/grid children so tables, URLs, and code scroll cleanly inside their own container at narrow widths (390px) without page-level horizontal overflow. Set `overscroll-behavior: contain` on scrollable modals/drawers to prevent background scroll chaining.

## Default to stillness (motion)

- Add motion only when it explains cause and effect, preserves spatial continuity, or confirms an action. Keep the full experience usable without animation.
- Animate compositor-friendly properties (`transform`, `opacity`) via CSS; keep animations interruptible; honor `prefers-reduced-motion`.
- **Never use `transition: all`** (list explicit properties to avoid layout jank).
- **Spinner and skeleton timing:** add a ~150–300ms show delay before displaying spinners/skeletons and hold them for a ~300–500ms minimum visible duration to avoid flicker on fast responses. Mirror final geometry in skeletons to prevent layout shift.
- **Hard-reject decorative motion:** auto-scrolling marquees, simulated typing cursors, decorative pulsing status dots, scroll-gated content reveals, hover-moving imagery, bounce, and parallax.
