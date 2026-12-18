# PR #5333 Visual Evidence — Guard Work False-Positive TUI

Testing-only orphan evidence branch per `AGENTS.md` §7 (never merge into product branches).

- **PR:** https://github.com/damianvtran/local-operator/pull/5333
- **Base commit:** `956e5c6a3cb`
- **Product head:** `e942f78ed6646d9309ec67729a3f8286b546bef0` (`local_operator/tui/widgets/guard_view.py` unchanged since `75ab3cfb01`)

## Captured frames

### Before (base `956e5c6a3cb`)
- `capture/before-work-150x40.png` — `Radient Guard · Work sessions` modal before `#5333` (no agent-report controls; one-shot report only).
- `capture/before-private-80x24.png` — 80×24 terminal status before `#5333` (`Private · Never shared`).
- `capture/before-finish-80x24.png` — 80×24 terminal status before `#5333` (`Finished · Not shared (read-only)`).

### After (`75ab3cfb01` / `e942f78ed66`, identical `guard_view.py`)
- `capture/after-changed-cross-80x24.png` — 80×24 `Radient Guard · Work sessions` updated disclosure after cross-org switch (no stale receipt carry-over).
- `capture/after-check-unresolved-80x24.png` — 80×24 pending confirmation (`Agent reports · Waiting for confirmation from Radient. Nothing will be sent until this choice is confirmed.`).
- `capture/after-live-submitted-80x24.png` — 80×24 active state with delivery status & receipt lines (`Agent reports · On for Acme on this computer`, `Receipt choice-A`, `Latest agent report · 2026-12-16 · Submitted`, `Report receipt report-A`, `Turn off agent reports`).
- `capture/after-live-unknown-60x20.png` — 60×20 small terminal active state (`Receipt choice-A`, `Latest agent report · 2026-12-16 · Delivery unknown`, `Turn off agent reports`).

### Rendered Textual text frames (from existing project attachments)
- `capture/after-offer-frames-8locales.txt` — rendered Textual 80×24 and 60×20 frames of the `Let agents report mistaken blocks` offer dialog (`Keep off` / accept controls) across all 8 locales (`en`, `es`, `fr`, `hi`, `ru`, `ur`, `vi`, `zh-CN`); the four rendered English offer keys (`tui.guard.fp_accept, tui.guard.fp_cancel, tui.guard.fp_label, tui.guard.fp_terms`) match `e942f78ed66` byte-for-byte (`sha256:d5f02d763572a58be70ea90688a1ba24a6f2d760815799e63b7265690922baf4`).
- `capture/after-withdrawal-pending-ur-60x20-64x20.txt` — rendered Textual 60×20 and 64×20 Urdu `withdrawal_pending` retry button wrap verification.

## Honest gap disclosure (no duplicate runs under host pressure)
- Round-1 PNGs `withdraw-pending-80x24.png` and `changed-account-80x24.png` were intentionally omitted because round 2 (`75ab3cfb01`) fixed C4 (omitting stale grant receipts during `withdrawal_pending`) and D1 (clearing feedback across account switches).
- Two post-remediation English PNGs (`off/offer` dialog PNG and post-C4 `withdrawal_pending` PNG at 80×24/60×20 on `e942f78ed66`) remain unrendered while shared-host memory/swap pressure precludes running fresh Textual renders; they will be added in an explicit follow-up commit on this testing-only branch once host capacity clears.

## Final-head synthetic frames — `a4f546375160b4f0d44f7a1ddd3bc9cb1364ebb1`

Added after reconciling `#5333` with current main. These are Textual 8.2.8 renders
from the final head at 80x24 and 60x20 using the real `GuardWorkScreen` with a
synthetic `Acme` org and synthetic choice/delivery state (no live service,
credentials, or customer data). They cover:

- `capture/after-off-80x24.png` — `Agent reports · Off on this computer`
- `capture/after-offer-80x24.png` / `after-offer-60x20.png` — offer disclosure with `Turn on agent reports` / `Keep off`
- `capture/after-active-80x24.png` — active choice with receipt line and `Turn off agent reports`
- `capture/after-withdrawal-pending-80x24.png` / `after-withdrawal-pending-60x20.png` — pending withdrawal text and `Retry withdrawal`
- `capture/after-submitted-80x24.png` / `after-submitted-60x20.png` — submitted delivery status and `Report receipt report-A`
- `capture/after-unknown-80x24.png` — `Delivery unknown` with active receipt line
