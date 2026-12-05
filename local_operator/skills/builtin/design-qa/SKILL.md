---
name: design-qa
description: "Deterministic UI/UX review on web and terminal screens: measure contrast, spacing, overlap, clipping, and copy problems, then judge vibe-coded clutter, progressive disclosure, and flow. Use when reviewing any UI."
---

# Design QA

A quality gate for user-visible interfaces, web or terminal. Two lanes, in order: measure, then judge. Every finding is stated as an observable fact backed by rendered evidence.

## Lane 1: measure

Run the deterministic checks for the surface before forming any opinion, and cite each number's actual source (computed style, bounding box, DOM reading, or captured frame). Never report an eyeballed number; if you cannot measure it, say so.

- Web: `references/checks-web.md`
- Terminal: `references/checks-tui.md`
- Copy: `references/checks-copy.md`

## Lane 2: judge

Stand on Lane 1 numbers and inspect the rendered frames and live interactions for what raw metrics cannot decide:

- **Vibe-coded reflexes:** flag uniform card grids, nested cards, boxes around every chart/tool, decorative gradients/glows/glass/icon tiles, all-caps eyebrows, decorative `01 / 02` headings, pills for ordinary metadata, tiny muted gray prose, and AI copy tells.
- **Long scrolls & progressive disclosure:** flag settings walls, exposed-everything controls, exhaustive inline audit ledgers, and duplicate summary/CTA sections. Primary job, defaults, and primary action belong up front; secondary/advanced options belong behind disclosures, tabs, drawers, or declared neutral default filters with current/total counts.
- **Hierarchy without sterility:** run the **squint test** and **text-mask test** on rendered frames. Focal weight, grouping, and reading path must remain obvious when text is blurred; flat equal-weight blocks need redesign.
- **Quantity vs intensity:** diagnose busy (too much content -> cut, combine, or progressively disclose) separately from loud (competing color, weight, borders, surfaces, motion -> dial back while keeping one focal anchor).
- **End-to-end UX flow:** verify discoverability, timely feedback, recoverable exit-guiding errors, forgiving forms, keyboard/escape paths, and zero dead ends.

## Matrix: states x viewports

Cover every reachable state at narrow, standard, and wide viewports, plus supported themes and personalization axes (dark mode, display sizes):

| | narrow | standard | wide |
|---|---|---|---|
| loading | | | |
| empty | | | |
| error | | | |
| populated | | | |

For terminal UIs, test across the resize matrix (including the smallest promised width, e.g. 60x20, 80x24, 150x40). One happy-path screenshot is never coverage.

## Procedure

1. Capture real rendered surfaces, never source alone. Web: use the harness `browser` tool (background tab, logins intact; never install or script a separate browser engine). Terminal: drive the real styled app and export via its own capture facility.
2. Run Lane 1 deterministic checks and keep each command's actual output.
3. Capture frames per matrix cell and walk the interactive flow live. For anything animated, inspect consecutive frames: first-frame vs settled-frame differences are visible motion.
4. State every finding as an **observable rule and concrete fix** ("Span the 6-column ledger full width instead of clipping headers in a split rail"), never vague taste ("make it cleaner"). Keep D-prefixed IDs stable across rounds and re-verify only changed surfaces on follow-up waves.
5. **Feedback loop:** fix repeated mechanical defects at the highest enforceable level (linter, then test, then prose); reserve prose guidance for product judgment.

## Honest degrade

When a check cannot run (no browser tool, no render path), report: `static-inspected only, unverified: <checks that could not run>`. Never let could-not-check read as a pass.

## Red flags

- Installing or scripting a browser engine instead of using the harness `browser` tool.
- Reporting eyeballed numbers ("about 12px apart") or vague taste ("feels messy").
- Presenting one desktop happy-path frame as full state/viewport coverage.
- Skipping Lane 1 measurements or skipping Lane 2 anti-vibe-coding and flow judgment.
- Accepting card overload, long scrolls, or cramped tiny gray text because contrast passes.
