# Mobile web `computer_setup` card visual evidence (PR #5467)

Rendered from the worktree's `local_operator/mobile/web/src/components/inline-ui.tsx` (`AssistantContent` → `ComputerSetupNotice`) with production `src/styles/index.css` and `src/styles/themes.generated.css` via the Local Operator desktop browser host.

## State matrix (`docs/design/mobile-relay-guidelines.md`)

All 24 cells (3 portrait widths × 2 themes × 2 directions × 2 disclosure states) are covered across four frames:

| Frame | Theme | Portrait widths | Directions | Disclosure state |
| --- | --- | --- | --- | --- |
| `matrix-dark-open.png` | `localOperatorDark` | `320px`, `360px`, `390px` | `LTR` (English) & `RTL` (Urdu) | Open (`aria-expanded="true"`) |
| `matrix-dark-collapsed.png` | `localOperatorDark` | `320px`, `360px`, `390px` | `LTR` (English) & `RTL` (Urdu) | Collapsed (`aria-expanded="false"`) |
| `matrix-light-open.png` | `localOperatorLight` | `320px`, `360px`, `390px` | `LTR` (English) & `RTL` (Urdu) | Open (`aria-expanded="true"`) |
| `matrix-light-collapsed.png` | `localOperatorLight` | `320px`, `360px`, `390px` | `LTR` (English) & `RTL` (Urdu) | Collapsed (`aria-expanded="false"`) |

## Verified interaction & layout checks

- **Disclosure toggle (mouse & keyboard):** Clicking each card's `min-h-11` (`44px`) header button collapses (`aria-expanded="false"`, `▴` → `▾`) and hides description/shortcut/Desktop-only row; pressing `Enter` re-expands (`aria-expanded="true"`) and pressing `Space` re-collapses cleanly.
- **RTL & bidi isolation:** Title and description wrap inside `<bdi>` with right-aligned Urdu text and mirrored disclosure chevron placement; the monospace shortcut chip `<kbd dir="ltr">alt+space</kbd>` stays strictly LTR in RTL mode.
- **Narrow portrait overflow:** At `320px`, `360px`, and `390px`, descriptions wrap cleanly within their `min-w-0` flex column with zero horizontal overflow or clipping.
- **Before state:** Prior to PR #5467, `computer_setup` was not in the closed `lop-ui` schema (`decodePayload` returned `null` and mobile web fell back to legacy prose with no card).
