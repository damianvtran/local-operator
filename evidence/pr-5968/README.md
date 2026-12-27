# PR #5968 rendered visual evidence (local-operator)

PR: https://github.com/damianvtran/local-operator/pull/5968
Dedicated testing evidence branch — never merged into the product branch, per AGENTS.md visual validation §7.

## Provenance

- **Before** code: `origin/main` commit `d9ce61e268dfa513e2b4e23d3fda4534b15d6df9` (rendered from a detached throwaway worktree with production `local_operator.tcss`).
- **After** code: PR head `2cc9a09f73179e2fa554956713f6afb5adecae88`.
  - `local_operator/tui/widgets/usage_panel.py` blob `7675192b6558911503c0871eff2909c0e9fac459` (unchanged since `4b902fc8` where independent design review gave `APPROVED — TERMINAL`).
  - `local_operator/mobile/web/src/components/usage-sheet.tsx` blob `ee8a5c2180641d155d4c0165c809ca25bc431ad3` (unchanged since Wave 2 phone D3/D4 approvals).
- Rendered via `scripts/visual_capture.save_capture` (80×30, dark theme) converted to PNG with `rsvg-convert`, with identical fixtures (real `fetch_openrouter`, `fetch_radient_balance`/`fetch_radient_spend` against mocked HTTP transport, `fetch_openai_oauth` with mocked transport). Fresh report objects per shot.

## TUI frames (`local_operator/tui/widgets/usage_panel.py`)

| Frame | File(s) | What it shows |
|---|---|---|
| Before top (`origin/main`) | `tui-before-top.png` | OpenRouter `Key spend` has no run-rate lane; Radient shows two identical org `Credit balance (USD)` blocks with no key spend and no run rate. |
| After top (PR head) | `tui-after-top.png` | OpenRouter `Key spend` followed by attached `Daily run rate 412.18 USD/day · 12365.40 USD/mo`; Radient key `Key spend` with `Daily run rate 44.29 USD/day ...`; Radient account `Your spend` with its run rate. |
| Before / after interior | `tui-before-interior.png`, `tui-after-interior.png` | Interior scroll position on the same 4-report fixture. |
| After cumulative + run-rate group | `tui-after-cumulative-runrate-offset6.png` | One compact contiguous 3-row group: `Key spend` -> `$382.94 today · $1097.60 this week · $2176.01 this month` (explicit cumulative spend so far) -> `Daily run rate 412.18 USD/day · 12365.40 USD/mo`, plus Radient key `$45.60 last 24h · $304.80 last 7d · $1270.80 last 30d` and its run rate. |

Zero-balance OpenAI estimate detail (real `fetch_openai_oauth` with `has_credits=false`, `approx_local_messages=[0,0]`):
- Before: `openai:credits` `detail = 'approx. local messages: 0/0 · approx. cloud messages: 0/0'`
- After: `openai:credits` `detail = ''` (suppressed when not applicable; funded estimates render the formatted range plus the hint tooltip / TUI hint toggle).

## Phone frames (`local_operator/mobile/web/src/components/usage-sheet.tsx`)

Real `UsageSheet` component bundled via esbuild with production CSS, rendered in the harness browser (desktop Browser Canvas) at `390px` width and cropped to the sheet bounds.

- `phone-before-all.png` vs `phone-after-all.png`: top of Usage sheet on the `all` fixture (OpenRouter / Radient sections).
- `phone-after-radient-bottom.png`: bottom of scroll on after — Radient `Key spend` with explicit `$45.60 last 24h · $304.80 last 7d · $1270.80 last 30d` cumulative line above `Daily run rate $44.30/day · $1,328.90/mo`, account `Your spend` row, and clean `As of ...` footer spacing below the last record.
- `phone-openai-before.png` vs `phone-openai-after-hint.png`: OpenAI `Extra credits` on before (`origin/main` `usage-sheet.tsx`: bare `Extra credits` row with no estimate/hint) vs after (`~1,240–3,890 local messages · ~310–970 cloud tasks` plus accessible `ⓘ` hint button and plain-English explanation of what the range means and local vs cloud messages).

## Desktop UI bottom scroll padding (separate repo, already shipped)

The missing bottom padding below the bottom usage record in the desktop UI usage panel shipped separately in `damianvtran/local-operator-ui` PR #2739 (`pb-4` scroll inset, released in desktop `v0.82.7`; desktop is now on `v0.82.8`). That repo is outside this core lop PR.

## Radient Console org run rate (live production evidence)

`console-org-run-rate-live-prod.png`: signed-in screenshot of `https://console.radienthq.com/dashboard/usage` after `user-console` rollout (`cc0f0ab1`, image `709d3d1a`) converged `Synced`/`Healthy` on production, showing `Org spend run rate` (`Daily run rate: $68.36. Monthly run rate: $2,050.73.`). Org run rate lives in Radient Console as requested; lop surfaces show the user's own key/account run rates.
