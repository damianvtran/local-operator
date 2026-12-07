# Anti-patterns and restraint

Recognize and eliminate vibe-coded / generated-design reflexes before shipping. Restraint means deliberate hierarchy and unmistakable evidence, not sterile emptiness.

## Named reflexes to hard-reject

### Card and container sprawl
- **Uniform card grids:** wrapping every section, metric, setting group, or comparison in identical bordered cards. Default to one continuous canvas; earn a card, fill, or border only for selection, interaction, warning, contrast, or grouping that spacing alone cannot express.
- **Nested cards (card-in-card):** borders inside borders to repair weak spacing or hierarchy. Flatten the containment and fix the spacing relationship.
- **Dark rounded boxes around every chart or calculator:** let evidence and working tools sit directly on the canvas with clean alignment and rules.
- **Repeated KPI boxes:** a row of identical stat tiles when one composed summary strip, comparison sentence, or compact table communicates the relationship faster.
- **Equal cells for unequal content:** forcing a primary finding and three minor footnotes into a symmetric 2x2 or 4-column grid. Vary weight and span to match importance.

### Long scrolls and screen dumping
- **Settings and option walls:** exposing every flag, advanced knob, and rare configuration field on one sprawling page at once. Show sensible defaults and primary tasks up front; progressively disclose the rest.
- **Exhaustive inline ledgers:** placing 50+ audit rows directly in the first-read flow without a neutral decision-relevant default filter or native disclosure.
- **Duplicate summaries and repeated CTAs:** opening with a summary, repeating the same verdict mid-page, and ending with a "Conclusion" box restating it at equal prominence. Keep one evidence home per claim.
- **Identical section silhouettes:** repeating the exact same heading + 3-box row down the page for unrelated user questions. Each section must answer a new question with a topology shaped by its material.

### Decorative AI chrome and badge sprawl
- **Visual noise:** decorative gradients, gradient text, neon glows, background blobs, diagonal stripes, paper/noise textures, decorative grid backgrounds, gratuitous glassmorphism where solid surfaces work, colored left/side accent rails, ornamental shadows, and fake 3D depth. (A gradient is valid only as a labelled continuous data scale.)
- **Stock and invented media:** stock photos, decorative AI illustrations, abstract shapes, fake or invented product screenshots, and arbitrary icon tiles (icons trapped in colored rounded squares). Prefer real product evidence or nothing; prefer text labels unless an established icon speeds recognition.
- **Eyebrow and numbering clutter:** all-caps tracked eyebrows/kickers/overlines above headings and decorative numbered headings (`01 / 02 / 03`) that add no ordering semantics.
- **Pill and badge sprawl:** rounded capsules or badges used for ordinary metadata, categories, chart annotations, or editorial labels. Reserve status indicators for genuine live state, paired with clear text.

### Typography, compression, and copy tells
- **Tiny muted gray copy:** shrinking body prose to 11–12px low-contrast gray to cram more onto the screen. Hold a comfortable reading size and measure (~60–68 characters per line); rewrite or progressively disclose instead.
- **Broken typographic hygiene:** off-scale font sizes, misaligned baselines across side-by-side columns, inconsistent sizing across peer items (shrinking one peer because its label is longer), and stranded single words (widows) in large headings.
- **AI copy and leaked process narration:** hype adjectives, em dashes, rhetorical questions, exclamation marks in product/evidence UI, rebuttal cadences (`"No X. No Y. Just Z."`), and internal design vocabulary (`"hierarchy"`, `"composition"`, `"focal relationship"`, or narrating how the page was organized) leaking into user-facing text.

## Rewrite, don't shrink

When you catch any reflex above, **rewrite the element so it is no longer needed**. Do not merely shrink its font size, mute its color, lower its opacity, or make its border thinner. Removing an unnecessary card, eyebrow, or recap section improves clarity more than restyling it.

## Restraint without sterility (squint and text-mask tests)

Removing generated clichés must not produce a sterile, flat anti-design page made of uniform thin rules and giant blank margins. Verify every non-trivial screen with two visual tests on rendered frames:

1. **Squint test:** blur your eyes (or view the frame at 25–33% scale). You should immediately distinguish one primary focal anchor, clear grouping between related blocks, and a visible reading path from headline/action to supporting evidence.
2. **Text-mask test:** imagine every word replaced by solid gray bars of the same height and weight. If every section reads as identical gray rectangles with equal visual weight, the layout lacks hierarchy; adjust scale, span, density, or progressive disclosure before shipping.
