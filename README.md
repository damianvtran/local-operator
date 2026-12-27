# PR #5995 — Wave 2 designer final delta verification (D3/D4 remediation)

Head under review: `d144135996d3fdb5453a32927b3ae2f02d841bb9` (`Scope: 0915ceba18af33b162d0f6661198bb603d786295..d144135996d3fdb5453a32927b3ae2f02d841bb9`).

Verdict: **APPROVED — TERMINAL** (0 BLOCKER / 0 MAJOR). Full review posted on PR #5995.

## Files
- `phone/fr-uk_360_d4fin_pair.png` — real rendered `UsageSheet` side-by-side at 360px width (`localOperatorDark`, DPR=2 crop of full 360x680 dialog):
  - Left `fr`: `fin dans ~3 h 45 min`, `fin dans ~1 h 5 min`, `fin dans ~12 j 18 h` beside `réinitialisation dans …`; non-risk `Dans la limite` row untouched.
  - Right `uk`: `до нуля ~3 год 45 хв`, `до нуля ~1 год 5 хв`, `до нуля ~12 д 18 год` beside `скидання через …`; non-risk `У межах ліміту` row untouched.
  - Zero ellipses; `min` / `хв` / `год` duration units 100% visible; hint rows 53.5px tall, meta rows 20px tall.
- `phone/fr_360_realistic_d4fin.png` — full `fr` 360px sheet crop.
- `phone/uk_360_realistic_d4fin.png` — full `uk` 360px sheet crop.
- `data/d4fin_audit_summary.json` — machine-readable geometry, FSI/PDI, `title`, contrast, and invariance measurements from the real rendered DOM.

## Measurement methodology
- Harness `browser` (desktop Browser Canvas, DPR=2) rendering the real `UsageSheet` component built with Vite from the worktree at `d1441359` (stubbed `getUsage` network only; real `src/i18n/runtime.ts`, real `bundled.gen.ts` lazy loaders `BUNDLED_CHUNKS`, real `uiLocaleFor` locale resolution, real Tailwind stylesheet).
- Subpixel widths (`getBoundingClientRect` / `Range.getBoundingClientRect` with `font: inherit` full-text probe span offscreen) + painted-ellipsis character check (`painted.endsWith("…")`), not integer `scrollWidth <= clientWidth`.
- Hint span is left-aligned with right-edge ellipsis, so `tsW` equals painted hint width when not squeezed and `gapPx` (`resetSpan.left - toneSpan.right`) equals painted gap above `gap-3` (12px baseline).
