# Ask sheet queue on the relay page: before / after frames

Evidence branch for the PR that gives the relay page's asks sheet the phone app's queue
(PR 3b of the ask revamp). It lives on this branch, not in the PR's tree (`AGENTS.md` §7).

Every `pair-*.png` is **BEFORE (`origin/main` 94e6427bb9) on the left, AFTER (the PR head) on
the right**: the same scenario driven against two builds of the same page.

## What is real, what is driven

- **READ (real):** both columns are the production bundle (`pnpm build`) of that tree, rendered
  by the desktop `browser` tool in a 390x844 CSS-pixel iframe (shown at 0.8 scale), cropped to
  the phone. The sheet, stepper, list, strip and banner are the page's own components.
- **DRIVEN (synthetic):** a throwaway fake relay (`fake-relay.mjs` + `sc.json`, this folder; not
  product code) serves the bundle and the routes the page reads: the two SSE streams,
  `GET /api/asks`, `POST /api/sessions/<id>/command` (answers, declines and dismissals move the
  fake ask's status) and an empty `/api/notifications`. Ids are invented (`s-71c4` "Release
  notes", `s-52d1` "Invoice export", asks `a-3f07`, `a-9a2c`, ...). No live relay, session or ask
  was touched.
- **Harness shims, in the frame page only:**
  1. the capture tab is backgrounded, so `document.visibilityState` is pinned to `visible`;
  2. a command bar outside the iframe clicks and fills inside it (the tool cannot click inside an
     iframe), so each scenario in `sc.json` is a script of those moves;
  3. AFTER frames 02 / 02b / 03 stretch ONE named page timer (1.2 s Sent hold, 4 s Next line,
     4 s caught-up close) 40x, so a still can be taken of a state the page holds for seconds. The
     page's own timer values are unchanged and are pinned by fake-timer tests.
- **Themes:** light = `ayuLight`; dark = the page's default. 200 % text = iframe root font size.

## Frames

| # | scenario | BEFORE | AFTER |
|---|---|---|---|
| 01 light / dark / 200 % | two asks, sheet opened from the dock | the urgent card, the other ask a one-line row under it | `2 questions waiting`, `‹ 1 of 2 ›`, Step \| List; at 200 % `1/2`, the toggle wraps under the arrows |
| 02 | first ask sent | sheet jumps at once to the other ask, the answered one under Settled | `✓ Sent · 1 of 2 done`, the answered card held as its receipt |
| 02b | ~1.2 s later (AFTER only) | n/a | next waiting ask, `Sent · 1 of 2 done · Next: a-9a2c` |
| 03 | last ask sent | title `Questions`, both under Settled | title `All caught up`, `✓ Sent · 2 of 2 done`, List of settled asks (the sheet closes itself ~4 s later; held open here) |
| 04 | list: 2 waiting, 1 timed out, 1 answered | accordion | one row per ask, waiting in queue order, `Timed out` and `Settled` headings, id last |
| 05 | a question arrives while the sheet is open (same conversation) | nothing (the banner is behind the scrim and times out unseen) | strip `1 new question arrived` + Show, in the footer; the panel keeps its height, so the card does not move (measured, below) |
| 06 | every ask timed out | `Questions`, a card and a row | `All caught up`, List with `Timed out`, no toggle |

## Not verified

A real phone; the swipe by touch (pointer events, unit-tested with synthetic pointers);
VoiceOver / TalkBack; 320 / 360 / 430 widths and landscape; the sheet closing itself (unit-tested
with fake timers, held open here); Show's jump (unit-tested); a real relay and daemon.

## Layout measurement (remediation round 1)

The panel is a fixed share of the column in Step view (0.74), so an arrival strip or the Sent hold takes
scroller room, not panel height. `measure` steps in the frame harness read `getBoundingClientRect()` in
the AFTER page at 390x844, light theme, before a new ask arrives and with its strip drawn (px, relative to
the panel top; panel 624.5 tall in both):

| state | card top | Send top | Send bottom to panel bottom | strip |
|---|---|---|---|---|
| before arrival | 134.0 | 104 above bottom | 60 | none |
| strip drawn | 134.0 | 104 above bottom | 60 | 454.5-508.5, Show 459.5-503.5 |
| after Show | 134.0 | 104 above bottom | 60 | gone |

The strip's bottom is 12 px above Send (strip bottom 508.5, Send top 520.5). During the Sent hold the panel is still 624.5 tall (the card moves down because the Sent line is
drawn above it, inside the scroller).

## Remediation round 2 (panel height at short columns, lone ask, Next line)

The "BEFORE" side of frames 07-09 is the previous head of this PR (`a8cdb8eac4` behaviour: panel
min-height AND max-height both 0.74 of the column, a lone ask also fixed on "Sent"), built from the same
tree with those lines reverted. It is NOT `origin/main`. Heights are `getBoundingClientRect()` in the
frame page (`measure` steps; panel top coordinates are not meaningful in a backgrounded tab, so only
heights and offsets are used).

| frame | what | previous head | this head |
|---|---|---|---|
| 07 | 390x390 (landscape), two asks | panel 288.6 (0.74), Dismiss button bottom 47.6 px below the panel, label clipped | panel 331.5 (the 0.85 cap), Dismiss label fully visible; its 44 px touch box ends 4.7 px past the cap |
| 08 | 390x540 (keyboard up), two asks + arrival strip | panel 399.6, Dismiss bottom 44.6 px below the panel | panel 459 (0.85 cap), everything inside (8 px to spare) |
| 09 | lone ask, answered ("Sent" hold) | panel 480.1 -> 624.5 (+144.4) | panel 480.1 -> 480.1 |

Next line (two asks, send, `Sent` 1.2 s, `Next: a-9a2c`, lapse at 4 s): the card's offset from the panel
top is 179.5 px with the line shown and 179.5 px after it lapses (the slot keeps its room, invisible).
The previous head's 45 px jump was measured in round 1 review, not re-measured here; the unit test
for the slot fails when the slot is removed.
