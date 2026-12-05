# Terminal UI checks

Run against the real terminal app (the build loading the shipped stylesheet), not a bare test host. Record terminal size (`cols x rows`) and exact captured output in every finding.

## Resize and geometry

- Resize through the supported matrix (for example 60x20, 80x24, 150x40, plus narrowest promised width and very short height). Watch for wrapped borders, duplicated headers, content jumping, and lost scrollback.
- Capture before and after frames per size after the redraw settles; compare consecutive frames for flicker or shift.
- Measure widget geometry explicitly: content box vs pinned height, virtual size vs actual size, unexpected scrollbars, and clipped lines.

## Box restraint and progressive disclosure in small viewports

- **Restraint over box borders:** whitespace, alignment, and typographic weight beat nested boxes and card borders in 80x24. Flag nested frames, decorative dividers, or padded boxes that steal scarce columns/rows from real data.
- **Progressive disclosure over scrolling dumps:** verify the primary answer, status, and primary key action fit in the first viewport without forcing long scrolls through every option or log line. Flag exposed-everything settings screens or uncollapsed multi-page dumps that should use expanders, tabs/modes, detail panes, or declared default filters with current/total counts.
- **Relational spacing and quantity vs intensity:** verify consistent blank-line rhythm (headings sit closer to their content than to prior blocks). Diagnose busy (too many rows/fields -> cut or progressively disclose) separately from loud (too many accent colors, bold spans, badges, or rules -> dial back while keeping one focal anchor).

## Width and encoding

- Long lines: verify whether they truncate with a clear affordance, wrap cleanly at word boundaries, or overflow/clip the pane.
- Double-width glyphs (CJK, emoji) at pane edges: check for one-column gaps or misaligned borders.
- Test the narrowest promised column width and one step below it to observe the degradation mode.

## Input, keyboard, and latency

- Every action reachable by keyboard with visible key hints; tab/arrow order matches visual order; escape/cancel routes work everywhere with no trapped modes.
- Measure keypress-to-visible-change latency on the heaviest screen (> 100ms feels laggy; > 200ms is a defect). Verify async work never freezes the input loop.
- Test key repeat, multi-line paste, and terminal resize mid-prompt.

## Colour, themes, and monochrome fallback

- Test every supported theme plus `NO_COLOR` / monochrome / dumb-terminal fallback: text remains legible and layout does not collapse.
- Never rely on color alone: pair every state color with a glyph, label, or ASCII fallback. Flag decorative color noise (for example coloring text green merely because a figure is favorable).

## States and copy

- **Loading:** visible progress indicator, never a blank pane.
- **Empty:** explains the state and names the next action.
- **Error:** visible, exit-guiding (cause + recovery), never swallowed by an alternate screen.
- **Dialogs and destructive prompts:** clear cancel path and explicit `Verb + Noun` confirmation.
- **Copy hygiene:** sentence-case claim headings, concrete nouns, zero decorative chrome, no placeholders or AI copy tells (see `references/checks-copy.md`).

## Evidence format

Per check: terminal size (`cols x rows`), command, actual output or geometry numbers, and exported frame path. Example: `80x24 | settings pane: 3 nested border boxes consume 12 cols, clipping option labels (virtual 86 > actual 74) | frames/settings-80x24.svg`.
