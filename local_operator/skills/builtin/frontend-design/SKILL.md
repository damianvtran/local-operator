---
name: frontend-design
description: "Deliberate UI/UX design: plan before pixels, avoid generic vibe-coded defaults (card overload, long scrolls), use progressive disclosure, rhythm, and direct copy. Use when designing web UI or landing pages."
---

# Frontend design

Deliberate product and visual craft in four passes: frame the job, choose composition and disclosure, build with discipline, then inspect rendered frames. Generic defaults are a decision too, and usually the wrong one.

## Pass 1: frame the job and canvas

Before layout or components, settle privately:

- **Audience, setting, and canvas:** app UI, settings, dashboard, document/report, marketing page, slide deck, fixed graphic, or terminal. Never leak one canvas's habits onto another (a settings screen is not a marketing hero; a report is not a campaign).
- **The ONE job:** primary action, decisive evidence, material caveat, and real data volumes.
- **Smallest coherent intervention:** consider better defaults, smarter behavior, or reusing an existing pattern before adding new UI or another setting.
- **Dual reading speed:** on dense or evidence views, put the decisive answer, primary proof, and primary action in the first viewport; keep exhaustive audit detail below or behind progressive disclosure.
- **States and scales:** loading, empty, error, and populated states; one type scale (4–6 sizes, 2–3 weights); one spacing scale (4px base, 4–6 levels); neutral base + one meaningful accent paired with non-color cues.

## Pass 2: choose composition and progressive disclosure

- Name the obvious template layout (centered hero, uniform card grid, sprawling settings wall) and reject it unless earned. Compare two structurally distinct topologies (not palette swaps) and pick the one with least mediation.
- Default to **one continuous canvas**. Earn a card, fill, or border only for selection, interaction, warning, contrast, or grouping spacing alone cannot express.
- Use **progressive disclosure** instead of dumping everything on one screen: show sensible defaults and primary actions up front; place secondary/advanced settings, verbose metadata, and rare options behind native `<details>`/expanders, tabs, drawers/sheets, sub-views, or declared neutral default filters showing current/total counts and explicit view-all.
- Make every section answer a new user question; cut duplicate summaries, repeated CTAs, and identical section silhouettes.

## Pass 3: build with craft

Apply the deep references as the surface requires:

- **Anti-patterns & restraint:** `references/anti-patterns.md` (named vibe-coded reflexes to reject, rewrite-don't-shrink, squint/text-mask tests).
- **Layout, rhythm, UX & motion:** `references/layout-and-ux.md` (relational vertical rhythm, one gap owner, quantity vs intensity, progressive disclosure, forgiving forms/controls, default-to-stillness motion).
- **Data, tables, charts & copy:** `references/data-and-copy.md` (full-width aligned tables, square chart marks, shared tracks, canonical-state calculators, direct anti-AI product copy).

## Pass 4: inspect and revise rendered frames

- Render the real build at narrow, standard, and wide viewports across supported themes and states (harness `browser` tool where available; never install a separate browser engine).
- Run the **squint test** and **text-mask test**: blurred text must still reveal focal weight, grouping, and reading progression. If every block carries equal weight, redesign.
- When you catch a generated-design reflex, rewrite the element so it is not needed rather than shrinking or muting it. Fix the highest-impact systemic defect first, recapture, and deliver the work (not a critique diary).

## Anti-vibe-coded quick check

| Reflex to reject | Fix |
|---|---|
| Uniform card grids, nested cards, boxes around every chart | Continuous canvas; spacing, alignment, and type carry hierarchy |
| Long scrolling walls dumping every setting or audit row | Defaults + primary actions up front; progressive disclosure for the rest |
| Decorative gradients, glows, glass, blobs, icon tiles, side rails | Delete non-functional chrome; keep neutral base + meaningful color |
| All-caps eyebrows, `01 / 02` headings, pills for plain metadata | Sentence-case claim headings; plain text labels |
| Tiny muted gray prose crammed to make density fit | Rewrite concisely or progressively disclose; hold body reading size |
| AI copy tells (em dashes, hype words, vague CTAs, leaked jargon) | Active voice, `Verb + Noun` CTAs, exit-guiding errors, preserved caveats |
| Sterile black-and-white anti-design flatness | Hold one clear focal anchor, crisp alignment, and varied visual weight |

## Quality floor (non-negotiable)

- Responsive from the narrowest supported width; `min-width: 0` on flex/grid children so tables/code scroll inside their box without page overflow.
- Keyboard-first with visible `:focus-visible`, matching visual and hit targets (>= 24px desktop, >= 44px touch), no dead zones, and real `<a>` links.
- Contrast >= 4.5:1 normal text, >= 3:1 large text and meaningful UI borders.
- Default to stillness; honor `prefers-reduced-motion`; animate only compositor properties (`transform`, `opacity`).
- Real loading, empty, error, and populated states with no layout jump.
- Direct, truthful user-facing copy with no placeholders or internal jargon. Verify with `skill://design-qa`.

## Red flags

- Designing to one desktop happy-path screenshot while leaving empty, error, and narrow states for later.
- Wrapping unrelated blocks in equal cards or dumping every advanced setting onto the main view.
- Importing decorative trends (gradients, glassmorphism, pulsing dots) with no link to the user's job.
- Polishing visuals while contrast, focus order, or copy clarity is broken.
