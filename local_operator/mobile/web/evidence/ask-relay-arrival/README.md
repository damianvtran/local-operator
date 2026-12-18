# Ask arrival layer on the relay page: before / after frames

Evidence branch for the PR that adds the arrival layer to the relay page (PR 3a of the
ask revamp). It lives on this branch, not in the PR's tree (`AGENTS.md` §7).

Every `pair-*.png` is **BEFORE (`origin/main` d056671f4d) on the left, AFTER (the PR
head) on the right**: the same scenario driven against two builds of the same page.

## What is the real page, and what is driven

- **READ (real):** both columns are the production bundle (`vite build`) of that tree,
  rendered by the desktop `browser` tool, inside a 390x844 CSS-pixel iframe (shown at
  0.8 scale so the frame fits the 720 px tab). Nothing is a mock-up: banner, dock,
  bell, sheet, list and conversation are the page's own components.
- **DRIVEN (synthetic):** a throwaway fake relay (`fake-relay.mjs`, this folder; not
  part of the product) serves the bundle and the handful of routes the page reads:
  `/api/sessions/events` and `/api/sessions/<id>/events` (SSE), `/api/asks`, an empty
  `/api/notifications`. Ids are invented (`s-71c4` "Release notes", `s-52d1` "Invoice
  export", asks `a-3f07`, `a-9a2c`). `GET /__ctl/raise|reset|drop` is the harness's
  lever: it adds an ask to the fake relay and pushes the list and conversation frames
  exactly as the daemon would. No live relay, session or ask was touched.
- **Two harness shims, both in the frame page, neither in the product:**
  1. The capture tab is backgrounded, so the browser reports
     `document.visibilityState === "hidden"`. The page correctly shows **no** banner
     while hidden (the shared rule: not in front, no cue; seen directly while setting
     up). The frame page pins `visibilityState` to `visible` on the iframe document.
  2. The "Answer" frame (`after-08-…`) taps the banner through a button outside the
     iframe that calls `.click()` on the banner's own Answer button (the tool cannot
     click inside an iframe).
- **Text size** (frame 04): the iframe root font size is set to 200 % (what the
  browser's text-size setting does to `rem`), not a CSS `zoom`.
- **Dark** (frame 05): `lo-mobile-theme=dracula`. Every other frame is the page's
  default theme, which is also dark.
- **Stale** (frame 06): the harness refuses new streams and destroys the open ones
  (`/__ctl/drop`); the frame is taken ~22 s later. The header's own "Reconnecting"
  line is the page's, not mine.

## Frames

| # | scenario | BEFORE | AFTER |
|---|---|---|---|
| 01 | an ask arrives in the conversation that is open | nothing; dock only | banner "New question" (no name, same conversation), Answer, close |
| 02 | an ask arrives in another conversation | nothing | banner "New question from Release notes" |
| 03 | two asks 0.6 s apart on the list | row chip only | one merged banner "2 new questions from Release notes" |
| 04 | urgent ask at 200 % text | nothing | stacked card as the app's: title and close on one row, accent Urgent tag, two question lines, full-width Answer; the header bell is hidden at large text |
| 05 | dark theme, ask on the list | nothing | banner |
| 06 | stream dropped ~22 s ago (the status line now wraps to two lines beside the bell) | dock hidden behind an **open sheet** (see 07) | dock stays, "1 question may be out of date" |
| 07 | two asks in two conversations, banner long gone | the sheet has **opened by itself** over the conversation | no sheet; dock "1 question"; bell badge 2 |
| 08 | AFTER only: Answer tapped on the list | n/a | the conversation opens with the sheet on that ask |
| 09 | AFTER only: nothing waiting | n/a | no bell in the header (it draws only while something waits) |

Frames 04, 06, 07 were re-captured after review round 1 (head 56d6e08770); 09 is new. The
stale frame's "15 seconds" vs "20 seconds" is the elapsed timer at capture time.

06 and 07 are the defect in Ben's report running in reverse: on `origin/main` the
page opens the sheet on entry; the PR never does.
