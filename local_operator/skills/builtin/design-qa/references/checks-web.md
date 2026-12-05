# Web checks

Run against the rendered page with the harness `browser` tool. Cite the actual measured value and frame path in every finding.

## 1. Console and network (run first)

- Open, await load, then read console logs: errors and warnings are defects until explained.
- Note failed requests (4xx, 5xx, blocked assets) and what triggered them.

## 2. Contrast and color discipline

- Floors: 4.5:1 for normal text; 3:1 for large text (~24px, or 18.7px bold) and meaningful UI borders/icons.
- Read computed foreground and effective painted background (walk ancestors; account for opacity, overlays, gradients) across hover, focus, disabled, placeholder, and light/dark themes.
- Verify color encodes meaning paired with a non-color cue (label/icon/pattern); flag bars or figures colored green solely because they look favorable.

## 3. Relational spacing, overlap, clipping, and overflow

- Read bounding boxes and computed styles; never eyeball padding or gaps.
- **Relational rhythm:** verify one spacing scale, one gap owner per group (no competing child margins), heading space above >= 2x space below, captions/helpers closer to their object (space after >= 2x space before), container inner padding >= largest internal gap, and aligned column tops/first baselines across side-by-side blocks.
- **Clipping and container scroll:** compare `scrollWidth` vs `clientWidth` and `scrollHeight` vs `clientHeight`. Verify `min-width: 0` on flex/grid children so wide tables/code scroll cleanly inside their own box at 390px without page-level horizontal overflow.
- **Overlap:** verify bounding boxes of bars, toasts, floating controls, sticky headers, and labels never intersect.

## 4. Card restraint, chrome, and progressive disclosure

- Inspect DOM containers for **card overload**: nested cards (card-in-card), uniform card grids wrapping unequal content, dark rounded boxes wrapping every chart/tool, or repeated KPI tiles where one composed strip/table is clearer.
- Inspect viewport height and control density for **long scrolls / settings dumps**: flag exposed-everything settings walls, exhaustive uncollapsed audit ledgers lacking a declared neutral default filter with current/total counts, duplicate summary/CTA sections, and identical section silhouettes repeated down the page.
- Flag decorative gradients, gradient text, glows, blobs, textures, grid backgrounds, gratuitous glassmorphism, colored side rails, ornamental shadows, arbitrary icon tiles, all-caps tracked eyebrows, decorative `01 / 02` headings, and pills/badges used for ordinary metadata.
- Check body font size: flag tiny muted gray prose shrunk to cram density instead of rewritten or progressively disclosed.

## 5. Tables and charts

- **Tables:** verify 5+ column tables span full section width without clipped headers or stranded split rails; verify header alignment matches cell alignment (left text, right numbers + `tabular-nums`), body cells use `vertical-align: baseline`, short row labels stay on one line, and repeated category columns are grouped instead of duplicated.
- **Charts & diagrams:** verify square data marks (`border-radius: 0`, no SVG `rx` on bars/columns/tracks/swatches), zero baselines for length encodings, shared layout tracks across horizontal bar rows (plot start/end x-coordinates equal across rows), direct labels with clear non-overlapping lanes, anchored annotations, and consistent arrowheads.

## 6. Target sizes, focus, keyboard, and forgiving forms

- **Targets & dead zones:** hit boxes >= 24x24px desktop (>= 44x44px touch); check spacing between adjacent targets; verify checkbox/radio labels share one continuous hit target with zero dead zones.
- **Focus & keyboard:** tab through the primary flow; verify visible `:focus-visible` never covered by sticky headers/overlays, logical tab order, focus trap and return on dialog/menu close, and **no nested modals**.
- **Controls & links:** flag `<select>` used for 2–3 static options (prefer radio buttons or segmented controls); verify navigation uses real `<a>`/`<Link>` elements; verify URL state persists filters/tabs/pagination where applicable; check unsaved-changes warning on dirty forms.
- **Forgiving forms:** verify paste and typing are never blocked (including numeric inputs); verify submit is not pre-disabled and surfaces field-adjacent errors focusing the first invalid field on submit; verify mobile `<input>` font size >= 16px and browser zoom is never disabled; verify `overscroll-behavior: contain` on scrollable modals/drawers.

## 7. Responsive, motion, and stillness

- Test narrowest supported width (e.g. 390px), standard desktop, ultra-wide, and 200% zoom without overlap, lost content, or unintended horizontal scroll.
- Verify `prefers-reduced-motion` stops/reduces animation; check CSS for `transition: all` (defect) and non-compositor animations; verify spinner show delay (~150–300ms) and min visible duration (~300–500ms); flag auto-scrolling marquees, fake typing cursors, decorative pulsing status dots, scroll-gated reveals, hover-moving imagery, bounce, or parallax.
- Capture consecutive frames around transitions; judge the settled frame.

## 8. Assets and fonts

- Meaningful images carry alt text; decorative images carry empty `alt=""`; no broken, stretched, or stock-filler imagery.
- Confirm intended web fonts actually loaded (not silent fallback) for headings and body separately.

## Evidence format

Per check: the action, exact measured value, and frame path. Example: `table header align th[3]: left over right-aligned td (tabular-nums missing) | frames/ledger-desktop.png`.
