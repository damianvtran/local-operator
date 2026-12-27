# PR #5995 — Design / UX Wave 1 evidence (round 1)

Reviewed head: `0210572a63db2b7269d8c60e6d55858fd9490f66`
Base: `9a1576e065ecd297ff6d71dcb35117938474e782`
Reviewer: independent `designer` (model `openrouter/moonshotai/kimi-k3.2-flash`). Did not author the diff.

This branch is **evidence-only** (per AGENTS.md §7: PR evidence never committed to product branch; never merge this branch).

## TUI capture method (real `OperatorApp`, real stylesheet)
- Worktree `.venv/bin/python` (`env -u NO_COLOR TERM=xterm-256color`), `scripts.visual_capture.isolate_capture()` before `local_operator` imports, `TMPDIR=/tmp/ux-5995-11032/tmp`.
- `OperatorApp(lambda: _factory(FakeSession()))` via `app.run_test(size=(W, H))`; `UsagePanel` is the app's mounted widget (`local_operator.tcss` active). Populated with `panel.show_reports(reports, now_ms=NOW)` and `panel._now = lambda: NOW` (no network fetch worker), `await pilot.pause(0.2)`.
- Rendered via `scripts.visual_capture.save_capture(app, svg)` and rasterised with `rsvg-convert` (`native 8x17 px cells`, Menlo 13px). Light theme verified with `theme_mod.set_theme("light")` + `app.refresh_css()` (`overlay=#d8d1c0`); monochrome with `NO_COLOR=1` after isolation.
- Base frames (`before`) ran from `git archive 9a1576e local_operator` extracted to `/tmp/ux-5995-11032/base_src` (no worktree edits, no `git stash`, no `git fetch`).
- Non-risk invariance measured in the real app at 60/72/80/100/120x30: `panel.render_lines_for_test()` == base `panel.render_lines_for_test()` (`True` at all five widths) and `panel_region` identical (`[3,2,54,20]` at 60, `[3,5,66,15]` at 72, `[3,5,74,15]` at 80, `[3,5,94,15]` at 100, `[8,5,104,15]` at 120).
- `data/tui_geometry_summary.json`, `data/tui_sweep_after.json`, `data/tui_sweep_before.json`: 74 body widths (`28..101`) x 6 scenarios for both head and base, exact segment cell offsets and overlap counts.

## Coder frame "double text" investigation
- Source frame inspected: coder's `quota_tui_risk_80.png` (44,349 bytes — byte-identical to `rsvg-convert` of its `save_capture` SVG).
- `tui/06_coder_resets_zoom6x.png`: 6x nearest-neighbor crop of `resets in 1h53m` from coder's PNG — crisp single Menlo glyphs.
- `tui/07_coder_svg_chrome_skia_render.png`: same SVG rendered by Chrome Skia via harness `browser` tool — identical non-overlapping positions.
- SVG `<tspan>` `x` attributes are exact multiples of 8px (`328, 336, ..., 440` for `resets in 1h53m`).

## Phone mobile web capture method (real `UsageSheet`, harness `browser` tool)
- Real `local_operator/mobile/web/src/components/usage-sheet.tsx` imported unmodified, bundled with worktree Vite 6.4.3 + `@vitejs/plugin-react` + `@tailwindcss/vite` (no `npm`/`pnpm install`; `cacheDir` and `outDir` in `/tmp`, `configFile: false`, worktree `git status` remained clean).
- Only network functions in `../api` (`getUsage`, `refreshUsage`, `resetUsage`) mocked in-memory; `HttpError`/`isUsageResetInFlight`/`isUsageResetRefusal` re-exported from real `api.ts`. Real `store.ts` `messageRuntime`, real `styles/index.css` + `themes.generated.css` (`data-theme="localOperatorDark"` / `localOperatorLight`).
- Rendered inside `<iframe>` of exact CSS width 360 / 390 / 768 on fixed origin `http://127.0.0.1:4187`, driven by one reused harness `browser` surface (`ui` desktop browser host, DPR=2 -> 2560x1440 screenshots). Crops here are native-DPR 2 crops of the bottom sheet panel (image pixel size = 2x CSS size).
- Non-risk DOM invariance measured on rendered `LimitRow` `outerHTML` (normalized whitespace): `payload=null` vs `payload={surface:false, ...}` produced **identical `outerHTML` on all 4 non-risk rows** at both 360px and 390px, and identical heights (`53.5px` all rows). Non-risk rows inside mixed hint panels also keep `53.5px` row height and `20px` meta-row height.
- Full per-row rects, `clientWidth`/`scrollWidth`, computed colors, contrast ratios and bidi Range measurements are in `data/phone_geometry_summary.json`.

## Reconciled OperatorApp geometry table (D1/D2)
`data/tui_reconciled_after.json` and `data/tui_reconciled_before.json` contain exact `_Columns` widths and per-segment cell intervals (`mark`, `label`, `bar`, `num`, `reset`, `runout`), with every row's `plain` string asserted byte-identical to the real mounted `OperatorApp` `UsagePanel` meter strings rendered into the captured PNGs (`overlaps` checked on non-space cells by `cell_len`).
