# PR #5995 — Wave 2 delta D4-fix verification evidence (0915ceba)

Evidence-only branch `evidence/pr-5995-design-r2-d4fix` — **never merge**. Reviewed head `0915ceba18af33b162d0f6661198bb603d786295`, `Scope: 949c3d63353569fcd49aff18814703b33ef0fcdb..0915ceba18af33b162d0f6661198bb603d786295`. Product branch untouched; worktree read-only (`git status --short` = 0 lines).

## Method
Real unmodified `UsageSheet` (`src/components/usage-sheet.tsx`), real `index.css` / `themes.generated.css`, bundled outside worktree with worktree Vite 6.4.3 + `@tailwindcss/vite`. Only `src/api.ts` (fixture responses) and `src/store.ts` (`createMessageRuntime` from real `src/i18n/runtime.ts` + `BUNDLED_OWNED` + real `BUNDLED_CHUNKS` dynamic imports + real `uiLocaleFor`/`directionFor`) stubbed via Vite `resolveId`. Driven in the **harness `browser` tool** (DPR=2, origin `http://127.0.0.1:4199`). `Date.now` pinned for deterministic comparisons. Ellipsis measured via float box width (`toneSpan.getBoundingClientRect().width` vs natural inner inline span width) + `U+2026` cut binary search (method validated 12/12 rows against native DPR=2 screenshots in round 2) and confirmed visually on harness screenshots below.

## Summary
- **D4 width aspect: FIXED.** `fr` `"dans ~{value}"` and `uk` `"через ~{value}"` have **0 ellipsized rows**, `valueIntact == true`, 100% visible duration digits & units across `risk_three`, `long_eta`, `realistic` (3-row tight) and `realistic5` (5-row physically consistent matrix) at both **360 px and 390 px**.
  - Min `tsW - fullW` (`avail - fullW`) = **0.000 px** everywhere (never negative — `toneSpan` never narrower than its text).
  - Min flex slack above the 12 px `gap-3` minimum (`min(gapPx) - 12`) at **360 px**: **`fr` 28.77 px** (`minGap` 40.77 px), **`uk` 18.06 px** (`minGap` 30.06 px). At **390 px**: `fr` **58.77 px**, `uk` **48.06 px**.
- **Spot-checks (`es`, `ar` RTL, `en`):** 0 ellipses and `valueIntact` true at 360 and 390 across all fixtures.
- **Invariance:** non-risk `outerHTML` (`_r_<n>_` normalized) / `aria-valuetext` / `rowHeight` identical (`nullVsSurfaceFalseIdentical == true` and `crossPanelNonriskIdentical == true` on all 10 `locale@width` pairs). `rowHeight` 53.5 px and `metaRowHeight` 20 px everywhere. FSI/PDI (`1`/`1`) and `~` immediately before FSI (`tildeImmediatelyBeforeFsi == true`) on every hint row; `dir`/`parentDir` null.
- **Open MAJOR (D3 reopened):** new `fr` `"dans ~{value}"` ("in ~…") and `uk` `"через ~{value}"` ("in/through ~…") contain **no verb phrase or noun**, and reuse the exact preposition of `resets in` (`réinitialisation dans` → `dans`; `скидання через` → `через`), violating `context.json` ("Keep the verb phrase parallel to 'resets in' and clearly distinct from 'resets in'; never translate as reset") and D3/D5 touch inline self-explanation (`title` unreachable on touch).

## Fit-proven compact candidates (measured on real `UsageSheet` at 360 px, 11 hint rows across `long_eta` + `realistic5` + `risk_three`)
| Candidate | Ellipsized | max `naturalW` | min gap to `ResetToggle` | min slack above `gap-3` (`12 px`) |
| --- | --- | --- | --- | --- |
| `fr` current `dans ~{value}` | 0/11 | 105.63 px | 40.77 px | 28.77 px |
| `fr` **`épuisé ~{value}`** | **0/11** | 115.64 px | **30.76 px** | **18.76 px** |
| `fr` `fin dans ~{value}` | 0/11 | 123.31 px | 23.08 px | 11.08 px |
| `fr` prior `épuisé dans ~{value}` | 6/11 (fails D4) | 146.29 px | 12.00 px | 0.00 px |
| `uk` current `через ~{value}` | 0/11 | 118.31 px | 30.06 px | 18.06 px |
| `uk` **`до нуля ~{value}`** ("to zero ~") | **0/11** | 128.60 px | **19.77 px** | **7.77 px** |
| `uk` `вичерпання ~{value}` | 6/11 (fails D4) | 153.41 px | 12.00 px | 0.00 px |
| `uk` prior `вичерпання: ~{value}` | 9/11 (fails D4) | 156.98 px | 12.00 px | 0.00 px |

## Frames
- `phone/fr-uk_360_d4fix_pair_D3.png` — side-by-side card crops showing `dans ~3 h 45 min` beside `réinitialisation dans 4 h 50 min` and `через ~3 год 45 хв` beside `скидання через 4 год 50 хв`.
- `phone/fr_360_realistic_d4fix.png`, `phone/uk_360_realistic_d4fix.png` — full 360 px sheet crops (all 3 risk rows with zero truncation + non-risk `Dans la limite` / `У межах ліміту` row intact).
