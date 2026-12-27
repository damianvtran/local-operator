# PR #5995 — Wave 2 design review evidence (round 2)

Evidence-only branch `evidence/pr-5995-design-r2` — **never merge**. Reviewed head `949c3d63353569fcd49aff18814703b33ef0fcdb` (`Scope: 0210572a63db2b7269d8c60e6d55858fd9490f66..949c3d63353569fcd49aff18814703b33ef0fcdb`). Worktree stayed byte-clean (`git status --short` = 0 lines before and after).

## Methodology

### TUI (real `OperatorApp` + pure geometry reconciled to pre-PR `9a1576e`)
- `local_operator` imported from PR worktree (`local_operator.__file__` verified under worktree), worktree `.venv` Python 3.14, `PYTHONDONTWRITEBYTECODE=1`, isolated `HOME`/`TMPDIR`/`LOCAL_OPERATOR_CONFIG_DIR`.
- Pre-PR baseline `_measure_columns`, `_limit_row`, `build_usage_body` executed from exact git blob `git show 9a1576e065ecd297ff6d71dcb35117938474e782:local_operator/tui/widgets/usage_panel.py` (not retyped approximation).
- Pure sweep: 11 scenarios (`nonrisk`, `quiet_estimates`, `risk_5h_only`, `risk_week_only`, `risk_both_one`, `risk_multi`, `apikey_plus_sub`, `long_labels`, `long_de_labels_multi`, `stress`, `long_amt`) × 88 `bodyW` widths (`24..111`) = 968 panel-width layouts compared cell-by-cell to pre-PR baseline.
- Live `OperatorApp(lambda: _factory(FakeSession()))` under `app.run_test(size=(W, 34))` at widths 60/72/80/100/120 with production CSS, `show_reports` + `set_clock`, screenshots via `app.export_screenshot()` (`save_capture`) rasterized with `rsvg-convert -z 2` (Menlo native metrics), plus live `pilot.resize_terminal` trace `60→72→73→…→81→100→120→80→72→60→50→60→80` and fresh-render non-risk byte comparison at each width.
- All 11 newly shipped Python `relay.usage_runout` catalogues also checked on TUI via `set_active_locale` (geometry invariants `ok=True` on every locale/width; `bar >= 8` whenever `runout > 0`, label/`reset_prefix`/`numbers` identical to base).

### Phone (real unmodified `UsageSheet` + real CSS + real lazy chunks in Chrome Skia, DPR=2)
- Real unmodified `src/components/usage-sheet.tsx`, `usage-sheet.model.ts`, `src/styles/index.css` + `themes.generated.css`, bundled with worktree Vite 6.4.3 + `@tailwindcss/vite` **outside** the worktree (`outDir` and `vite.config.mjs` under `/tmp/w2-des-5995`, `git status --short` verified `0`).
- Only `src/api.ts` (`getUsage`/`refreshUsage` returning in-memory fixture payloads) and `src/store.ts` (`messageRuntime` + `useLocaleSnapshot`) stubbed via Vite `resolveId`. The store stub uses the **real** `createMessageRuntime` (`src/i18n/runtime.ts`), real `BUNDLED_OWNED`, real `BUNDLED_CHUNKS` dynamic `import()`s of all 11 `bundled.<locale>.gen.ts` lazy chunks, and real `messageRuntime.uiLocaleFor` / `directionFor` to select `uiLocale` and `dir`. `Date.now()` pinned to one fixed epoch so `outerHTML` comparisons are byte-exact.
- `Sheet` (`position: fixed`, `inset-x-0 mx-auto w-full max-w-[var(--lo-column-max,28rem)]`) width pinned via `--lo-column-max: 360px` / `390px` and `--lo-vvh` — measured `dialogRect` confirmed `width = 360` / `390` exactly and `dialogScrollWidth <= dialogClientWidth` (zero sheet horizontal overflow). No `sm:` or `vw` breakpoints exist in `UsageSheet` or `Sheet` (verified by grep: 0 occurrences).
- **Why painted ellipsis needed float box widths + pixel verification:** `clientWidth` and `scrollWidth` round to integers (`fr` row 1 `129/129`, `uk` row 1 `140/140` both reported "no overflow" yet Chrome painted ellipses!). Calibrated `predictPainted` uses `toneSpan.getBoundingClientRect().width` (exact float content box, zero padding/border) vs `hint.getBoundingClientRect().width` (inner inline `<span>` has no overflow → exact natural text width) for ellipsis trigger and binary-searches `U+2026` with identical computed font against float width for cut index. Validated **12/12 rows character-for-character** against 4 independent native-DPR=2 Chrome screenshots (`en` `risk_three` 3/3 unellipsized, `fr` `risk_three` `épuisé dans ~1 h 5 m…` exact, `fr` `long_eta` `épuisé dans ~23 h 59 …` ×3 exact, `uk` `risk_three` `вичерпання: ~1 год 5 …` / `2 д 4 год` / `вичерпання: ~12 д 18…` exact).

## Key evidence files

### Phone D4 (open MAJOR — `fr` and `uk` at 360px lose duration units/digits to ellipsis)
- [`phone/fr-uk_360_realistic_pair_D4.png`](phone/fr-uk_360_realistic_pair_D4.png) — side-by-side native DPR=2 crops of 360px `UsageSheet` (`realistic` fixture, all `rem < reset` physically consistent):
  - `fr`: `épuisé dans ~3 h 45…` (reset `réinitialisation dans 4 h 50 min`, `tsW=127.234 px` vs `hintW=139.125 px`) and `épuisé dans ~1 h 5 …` (reset `réinitialisation dans 3 h 53 min`, `tsW=127.469 px` vs `hintW=129.445 px`); `Monthly` `épuisé dans ~12 j 18 h` fits.
  - `uk`: `вичерпання: ~3 год 4…` (`5` of `45 хв` and `хв` hidden; `tsW=137.578 px` vs `hintW=149.813 px`, row 1 of `uk_360_realistic` crop).
- Individual exact-360px dialog crops (`x` = 360 CSS px width at DPR=2):
  - `phone/fr_360_risk_three_dark_D4_truncation.png` (`épuisé dans ~1 h 5 m…`)
  - `phone/fr_360_long_eta_dark_D4_truncation.png` (`épuisé dans ~23 h 59 …` on 3/3 rows)
  - `phone/uk_360_risk_three_dark_D4_truncation.png` (`вичерпання: ~1 год 5 …`, `вичерпання: ~12 д 18…`)
  - `phone/uk_360_realistic_dark_D4_truncation.png`, `phone/fr_360_realistic_dark_D4_truncation.png`
  - Pass references: `phone/en_360_risk_three_dark.png`, `phone/es_360_risk_three_dark.png`, `phone/ar_360_risk_three_dark_rtl.png`, `phone/ur_360_risk_three_dark_rtl.png`
- Data: [`data/phone_painted_audit.json`](data/phone_painted_audit.json) (`realistic` = 12 locales × {360, 390} × 5 physically consistent windows; `standard` = `risk_three` & `long_eta` × 12 locales × {360, 390}), [`data/phone_matrix_compact.json`](data/phone_matrix_compact.json) (all 102 cases' `ariaValuetext`, contrast, row/meta heights, gaps, non-risk identity flags, locale selection).

### D6 bidi and locale selection ([`data/phone_d6_bidi.json`](data/phone_d6_bidi.json))
- `uiLocaleFor("ar")` = `"ar"` with full chunk, `"en"` when `relay.usage_runout` `ar` map is incomplete (`{}`), restored to `"ar"` after chunk reload.
- Range glyph boxes (`[char, left, right, utf16Offset]`): native `ar` and `ur` intact word/digit-unit adjacency (0.0px gaps between digits and their units, `~` adjacent to value), forced English `out in ~` + Arabic `1س 5د` inside `dir="rtl"`: with FSI/PDI digits/units stay adjacent (`1` right == `س` right? no — `1` left `762.7` == `س` right `762.7`, 0.0px); without FSI control splits `1` (`x≈739.43`) from `س` (`x≈683.77–696.7`) by 42.7px with `out in` + `~` painted between them.

### TUI D1/D2
- `tui/risk_multi_80_dark.png` (bars 10 cells flush, `out in ~…` on all 3 risk rows, full labels + `resets in`), `tui/risk_multi_72_dark.png` (hints suppressed, bars 18), `tui/risk_multi_100_dark.png`, `tui/risk_5h_only_60_dark.png`, `tui/long_labels_80_dark.png`, `tui/nonrisk_80_dark.png`, [`data/tui_results.json`](data/tui_results.json).
