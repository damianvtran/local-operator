"""Capture the phone's QUEUED-ASK surfaces out of headless Chrome over CDP.

Run:  .venv/bin/python scripts/mobile_asks_capture.py <port> <outdir> <label> [--empty-port N]

Sibling of ``mobile_overflow_capture.py`` and deliberately a separate script
rather than a new branch inside it: that harness measures REACHABILITY (does a
real gesture reach every region of a card), and the ask surfaces are about
STATE (which of the two R7 states is mounted, what the composer does, what the
count says). Folding the two would put a scroll-honesty assertion in front of
every ask frame. The driver — ``Chrome``/``Page`` and the per-run password
contract — is IMPORTED from that file, so there is one headless-Chrome launch
recipe and one login path, not two.

AGENTS.md §6 applies and is followed by the imported driver: a unique profile
under the scratch root, ``--remote-debugging-port=0`` with the real port read
from ``DevToolsActivePort``, ``--headless=new`` (a headful window steals the
operator's focus), the viewport set by ``Emulation.setDeviceMetricsOverride``,
``start_new_session=True`` so the browser is one process GROUP, and an ``atexit``
sweep that ASSERTS zero leftovers. One browser instance for the whole run, as
the rig-hygiene rule requires: a fresh launch per case is what made the fleet
allocate gigabytes of profile copies.

WHAT EACH FRAME IS FOR (design §5.0/§5.3, R7):

* ``-bar``      — MINIMIZED: the chip above the composer, with the count and the
  head ask. The composer beneath it is an ordinary conversation composer.
* ``-sheet``    — EXPANDED: the asks sheet, every state on one scroll.
* ``-filled``   — the multi-question form with answers chosen, so the send
  control's enabled state is visible rather than asserted.
* ``-answered`` — the SAME frame after the runtime accepted the answer: the card
  is a receipt and the count fell, with no reload — the live-update half.
* ``-refusal``  — the queue's own sentence ("already answered by desktop.") in
  the card, from the single-winner race.
* ``-scoped``   — the sheet opened from a conversation whose aggregate row set
  includes other conversations' asks: only its own row is listed.
* ``-ended``    — an ENDED (stopped) conversation's own screen: the dock, from
  the session's asks in the index, and its sheet showing the timed-out ask as
  lapsed — dismiss, no options. ``-ended-bar`` is the screen before the tap,
  and shows the sheet did not open by itself over a queue of lapsed asks: the
  quiet "1 question timed out" entry, dim rather than accent.
* ``-ended-open`` — the same lapsed card after the user taps its ``Timed out``
  header open (decision D11): the card arrives COLLAPSED behind that badge, and
  the read-only body — the lapsed line, the question, Dismiss — is one explicit
  tap away. ``-ended`` is the collapsed state.
* ``-stale-bar`` / ``-stale`` — a STOPPED conversation whose index row still
  says ``open`` past its deadline: the relay re-derives it to ``timed_out``, so
  the same quiet entry, and a lapsed card WITH Dismiss.
* ``-sheet`` is the MIXED sheet: open asks beside the lapsed ``qa-deadline``,
  with the title counting only the open ones as questions.
* ``-sheet`` also carries the LAPSED card (``qa-deadline``, timed out): the
  question read-only under "Timed out — the agent goes ahead without your answer",
  with dismiss and no options.
* ``-loading``  — the read in flight (the fetch is stalled for the frame, so the
  state is reproducible rather than a timing race).
* ``-empty``    — the aggregate answering empty (second fixture, empty index).
* ``-settled``  — a conversation at ZERO outstanding asks: no bar, while its
  transcript still carries the settling rows.
* ``-card``     — that transcript row expanded: the response card.
* ``-none``     — the negative control: a session that never had asks.

Geometry is recorded beside every frame (dock rect, composer visibility, sheet
extents, card count), because the stills show the symptom and the numbers show
the cause: a bar that is present but not inside the viewport, or a sheet whose
form scrolled past the composer, is invisible in a screenshot and obvious here.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

# THE DOCUMENTED RUN LINE HAS TO WORK (agent review round 1, R2). Without this,
# `.venv/bin/python scripts/mobile_asks_capture.py …` — the line this file's own
# docstring gives — died on `ModuleNotFoundError: No module named 'scripts'`
# before `main()` was reached, so nobody could re-derive the evidence. Same
# two-line bootstrap as `scripts/analytics_collapse_probe.py`; the alternative
# (documenting `PYTHONPATH=.`) would leave the Run line a lie.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.mobile_overflow_capture import Chrome, Page, fixture_password  # noqa: E402

VIEWPORTS = [(390, 844), (360, 780)]

#: The dock and the composer it sits above. `composerVisible` is the R7 claim
#: that matters: with the ask surface MINIMIZED the conversation composer is a
#: live control, and a bar that pushed it off the screen would make the rule
#: vacuous.
BAR_PROBE = """
(() => {
  const dock = document.querySelector('[data-testid="ask-dock"]');
  const card = document.querySelector('[data-testid="pending-card"]');
  const ta = document.querySelector('textarea');
  const rect = (el) => {
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return {top: Math.round(r.top), bottom: Math.round(r.bottom), h: Math.round(r.height)};
  };
  return JSON.stringify({
    viewport: [window.innerWidth, window.innerHeight],
    dock: rect(dock),
    dockText: dock ? dock.textContent.trim().slice(0, 90) : null,
    // A mirrored ask must NOT be drawn as a card beside the queued surface
    // (design §4, client rule N3). The fixture publishes the mirror on purpose.
    mirroredCardDrawn: card ? card.getAttribute('data-testid') : null,
    composer: rect(ta),
    composerVisible: (() => {
      if (!ta) return null;
      const r = ta.getBoundingClientRect();
      return r.bottom <= window.innerHeight + 1 && r.top >= 0;
    })(),
    headerAskEntry: [...document.querySelectorAll('button')]
      .filter((b) => /queued asks in this session/.test(b.getAttribute('aria-label') || ''))
      .length,
  });
})()
"""

SHEET_PROBE = """
(() => {
  const dialog = document.querySelector('[role="dialog"]');
  const cards = [...document.querySelectorAll('[data-testid="ask-card"]')];
  const scroller = dialog ? dialog.querySelector('.lo-scroll') : null;
  return JSON.stringify({
    open: Boolean(dialog),
    loading: dialog ? /reading asks/.test(dialog.textContent) : false,
    empty: dialog ? /nothing waiting/.test(dialog.textContent) : false,
    cards: cards.map((c) => ({
      askId: c.getAttribute('data-ask-id'),
      status: c.getAttribute('data-ask-status'),
      controls: c.querySelectorAll('button').length,
      // The refusal is the QUEUE's sentence (design §2.4), so it is read back
      // verbatim rather than described: the evidence for "refusals keep the
      // queue's own sentences" is the string itself.
      refusal: (() => {
        const line = c.querySelector('p.text-danger');
        return line ? line.textContent.trim() : null;
      })(),
      sendDisabled: (() => {
        const send = [...c.querySelectorAll('button')]
            .find((b) => /send answer/.test(b.textContent));
        return send ? send.disabled : null;
      })(),
    })),
    scroller: scroller
      ? {scrollH: scroller.scrollHeight, clientH: scroller.clientHeight}
      : null,
    // The reading area and the pinned footer, in real pixels (design D1 / QA
    // Q-1): at large text the footer must scroll inside its cap and leave the
    // reading area a floor, never 0-14 px. `readingShare` is the scroller's
    // share of the column (`--lo-vvh`, else the window); the floor is 0.28.
    // Whether a footer is drawn at all, and the scroller's floor (QA Q-4): the
    // empty and loading sheets are one line and must carry neither.
    hasFooter: Boolean(dialog && dialog.querySelector('[data-sheet-footer]')),
    scrollerMinH: scroller ? getComputedStyle(scroller).minHeight : null,
    footer: (() => {
      const f = dialog ? dialog.querySelector('[data-sheet-footer]') : null;
      if (!f || !scroller) return null;
      const column = parseFloat(
        getComputedStyle(dialog.parentElement || document.body)
          .getPropertyValue('--lo-vvh')) || window.innerHeight;
      return {
        footerH: Math.round(f.getBoundingClientRect().height),
        // The bar's own height and the 40% cap: `footerH` must equal the first
        // until the content passes the second (QA Q-3: a shrinkable footer was
        // squeezed to a thin window by the scroller's `flex-1`).
        footerContentH: f.scrollHeight,
        footerCapH: Math.round(column * 0.4),
        footerScrolls: f.scrollHeight > f.clientHeight + 1,
        readingH: Math.round(scroller.getBoundingClientRect().height),
        readingShare: +(scroller.getBoundingClientRect().height / column).toFixed(2),
      };
    })(),
    // The panel's own text, truncated: what the reader sees, as a string, so a
    // frame's claim about a sentence can be checked against the DOM that drew it
    // rather than argued from the component's source. No whitespace collapsing —
    // a regex here would have to escape a backslash inside this Python string,
    // and reading the raw text is closer to the truth anyway.
    text: dialog ? dialog.textContent.trim().slice(0, 2000) : null,
  });
})()
"""

#: What the head ask's own controls say right now, and whether the sheet is
#: mounted — the two facts the collapse/reopen step turns on.
REOPEN_PROBE = """
(() => {
  const dialog = document.querySelector('[role="dialog"]');
  const card = document.querySelector('[data-testid="ask-card"][data-ask-id="qa-head"]');
  if (!card) return JSON.stringify({ dialog: Boolean(dialog), card: false });
  const buttons = [...card.querySelectorAll('button')];
  const send = buttons.find((b) => /send answer/.test(b.textContent));
  return JSON.stringify({
    dialog: Boolean(dialog),
    card: true,
    pressed: buttons
      .filter((b) => !/skip|decline|dismiss|send/.test(b.textContent))
      .map((b) => b.getAttribute('aria-pressed')),
    sendDisabled: send ? send.disabled : null,
  });
})()
"""

#: Fill the HEAD ask's questions (the oldest open one), one option per question,
#: so the multi-question form's completeness rule can be seen switching the send
#: control on. Scoped to the card by its ask id rather than by position.
FILL_HEAD = """
(() => {
  const card = document.querySelector('[data-testid="ask-card"][data-ask-id="qa-head"]');
  if (!card) return "no head card";
  const buttons = [...card.querySelectorAll('button')];
  const pickers = buttons.filter((b) => !/skip|decline|dismiss|send/.test(b.textContent));
  if (pickers.length < 2) return `only ${pickers.length} pickers`;
  // The head ask has two questions, three options each, in DOM order: take the
  // first option of question 1 and the first of question 2, so the form is
  // complete and the send control turns on.
  pickers[0].click();
  pickers[3].click();
  return `picked ${pickers.length} pickers`;
})()
"""

SUBMIT_HEAD = """
(() => {
  const card = document.querySelector('[data-testid="ask-card"][data-ask-id="qa-head"]');
  const send = [...card.querySelectorAll('button')].find((b) => /send answer/.test(b.textContent));
  if (!send) return "no send control";
  if (send.disabled) return "send disabled — the form is incomplete";
  send.click();
  return "sent";
})()
"""

#: The single-winner race, in TWO steps, on ``qa-second`` — an OPEN ask, because
#: the timed-out ``qa-deadline`` is lapsed and offers no picker to race with.
#: They cannot be one ``Runtime.evaluate``:
#: React has not re-rendered after the option click, so the send control is still
#: disabled at that moment and the click lands on nothing — which is what the
#: first version of this step did, and the frame showed an untouched card while
#: the log claimed it had sent.
PICK_RACED = """
(() => {
  const card = document.querySelector('[data-testid="ask-card"][data-ask-id="qa-second"]');
  if (!card) return "no raced card";
  const picker = [...card.querySelectorAll('button')]
    .find((b) => !/skip|decline|dismiss|send/.test(b.textContent));
  if (!picker) return "no picker";
  picker.click();
  return "picked";
})()
"""

SUBMIT_RACED = """
(() => {
  const card = document.querySelector('[data-testid="ask-card"][data-ask-id="qa-second"]');
  const send = [...card.querySelectorAll('button')].find((b) => /send answer/.test(b.textContent));
  if (!send) return "no send control";
  if (send.disabled) return "send disabled — the form is incomplete";
  send.click();
  return "sent";
})()
"""

STALL_AGGREGATE = """
(() => {
  const real = window.fetch;
  window.fetch = (input, init) => {
    const url = typeof input === "string" ? input : (input && input.url) || "";
    if (url.includes("/api/asks")) return new Promise(() => {});
    return real(input, init);
  };
  return "stalled";
})()
"""

#: Tap the first lapsed card's collapsed header open (D11). Returns whether a
#: header was found; ``LAPSED_EXPANDED`` reads the result AFTER React has
#: re-rendered (read in the same tick as the click, it reports the old value).
EXPAND_LAPSED = """
(() => {
    const card = document.querySelector('[data-testid="ask-card"][data-ask-status="timed_out"]');
    const header = card && card.querySelector('button[aria-expanded]');
    if (!header) return false;
    header.click();
    return true;
})()
"""

LAPSED_EXPANDED = """
(() => {
    const card = document.querySelector('[data-testid="ask-card"][data-ask-status="timed_out"]');
    const header = card && card.querySelector('button[aria-expanded]');
    return header ? header.getAttribute('aria-expanded') : null;
})()
"""

TAP_ROW = """
(() => {
  const dock = document.querySelector('[data-testid="ask-dock"]');
  if (dock) { dock.click(); return "dock"; }
  const entry = [...document.querySelectorAll('button')]
    .find((b) => /queued asks in this session/.test(b.getAttribute('aria-label') || ''));
  if (entry) { entry.click(); return "header"; }
  return "no entry";
})()
"""

EXPAND_ROW = """
(() => {
  const row = document.querySelector('[data-testid="ask-row"]');
  if (!row) return "no row";
  const button = row.querySelector('button');
  if (button) button.click();
  return "expanded";
})()
"""

CLOSE_SHEET = """
(() => {
  const close = document.querySelector('[role="dialog"] button[aria-label="close sheet"]');
  if (!close) return "no close";
  close.click();
  return "closed";
})()
"""


def close_auto_opened(page: Page, wait_s: float = 2.5) -> dict[str, Any]:
    """Close the sheet the phone opened BY ITSELF, the way a user does, and say so.

    The phone opens the asks sheet on its own, once, when a conversation with asks waiting
    was opened (``lib/ask-open-policy.ts``, since deleted: the page no longer auto-opens,
    ask revamp PR 3a; frames from before that change are the ones this describes).
    Most frames in this rig are about the surface a
    user reaches by tapping the bar (the bar itself, the busiest stack, the read in flight),
    so each of them has to start from the same place it always did: the sheet closed and the
    bar showing. Without this the ``-bar`` frame photographed the sheet, and the ``-loading``
    frame never showed a read in flight, because the auto-opened sheet had already finished
    its read before the stall was installed. The probe numbers did not move (the bar is still
    in the DOM behind the sheet, only inert), so the frames were wrong while every reading
    said they were right.

    A click on the sheet's own close control, not a reach into page state: that click is what
    the policy records as "the user dismissed it", which is what keeps the sheet from coming
    back under the frame (clause 4) for the rest of the page's life. ``Element.click`` and not
    a touch, because that is how step 2d below has always closed it and the close control's
    release-click guard only concerns a press still held when the sheet mounted.

    Returns what happened, for the report: ``closed`` on a build that opens by default,
    ``none`` on one that does not (the same script runs on both, which is what makes the
    before/after pair comparable).
    """
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if page.js("document.querySelector('[role=\"dialog\"]') !== null"):
            # Let the open transition finish so the click lands on a mounted control.
            time.sleep(0.4)
            result = page.js(CLOSE_SHEET)
            time.sleep(0.8)
            return {"autoOpened": result}
        time.sleep(0.1)
    return {"autoOpened": "none"}


#: Bring one ask card into the sheet's own viewport with a REAL finger drag
#: (never `scrollIntoView`, which can move a region a thumb cannot — the rule the
#: overflow rig documents). The returned geometry says what the drag had to
#: cover, so the frame's caption can state it.
SCROLL_TO_CARD_JS = """
((askId) => {
  const panel = document.querySelector('[role="dialog"] .lo-scroll');
  const card = document.querySelector('[data-testid="ask-card"][data-ask-id="' + askId + '"]');
  if (!panel || !card) return null;
  // THE ROW, not the card: the "this conversation has ended" sentence lives in
  // the row's header, ABOVE the card, so scrolling the card to the top clips the
  // very line a frame of that row exists to show.
  const target = card.parentElement || card;
  const p = panel.getBoundingClientRect();
  const c = target.getBoundingClientRect();
  return JSON.stringify({
    dy: Math.round(c.top - p.top - 8),
    x: Math.round(p.left + p.width / 2),
    y: Math.round(p.top + Math.min(40, p.height / 3)),
    scrollTop: Math.round(panel.scrollTop),
    max: Math.round(panel.scrollHeight - panel.clientHeight),
  });
})
"""


def scroll_to_card(page: Page, ask_id: str) -> dict[str, Any] | None:
    """Drag the sheet until `ask_id`'s card sits near the top of its scroller.

    Returns the geometry it acted on (and what it could not cover), because a
    capture that claims a sentence is visible must be able to prove the card was
    in view when the shutter opened.
    """
    expression = f"({SCROLL_TO_CARD_JS.strip()})({json.dumps(ask_id)})"
    raw = page.js(expression)
    if raw is None:
        return None
    geo = json.loads(raw)
    # Ten steps, not six: a row's HEADER is taller than the 8 px tolerance this
    # aims for (an ended conversation's row carries its sentence), and a swipe
    # moves the panel by a bounded amount — the Q-1 frame this loop exists for
    # came up 159 px short at six.
    for _ in range(10):
        if abs(geo["dy"]) < 12:
            break
        page.swipe(geo["x"], geo["y"], geo["dy"])
        raw = page.js(expression)
        if raw is None:
            return None
        geo = json.loads(raw)
    geo["remaining"] = geo["dy"]
    return geo


def main() -> None:
    port, outdir, label = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    empty_port = 0
    viewports = VIEWPORTS
    if "--empty-port" in sys.argv:
        empty_port = int(sys.argv[sys.argv.index("--empty-port") + 1])
    if "--viewport" in sys.argv:
        # ONE VIEWPORT PER RUN, pointed at a FRESH fixture: the ask flow
        # SETTLES an ask, so a second viewport against the same daemon would
        # photograph a queue the first pass had already answered.
        raw = sys.argv[sys.argv.index("--viewport") + 1]
        width, height = (int(part) for part in raw.split("x"))
        viewports = [(width, height)]
    outdir.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{port}"
    chrome = Chrome()
    report: dict[str, Any] = {}
    try:
        page = Page(chrome.target_ws())
        for width, height in viewports:
            page.metrics(width, height)
            vp = f"{width}x{height}"
            page.goto(f"{base}/login")
            page.js(
                "(() => { const f = document.querySelector('form');"
                f" f.password.value = {fixture_password()!r}; f.submit(); return true; }})()"
            )
            time.sleep(2.0)

            # 1. MINIMIZED (R7): the bar, with the conversation composer live.
            page.goto(f"{base}/#/s/asks")
            time.sleep(1.5)
            report[f"{vp}-bar-settle"] = close_auto_opened(page)
            page.shot(outdir / f"{label}-{vp}-bar.png")
            report[f"{vp}-bar"] = json.loads(page.js(BAR_PROBE))

            # 2. EXPANDED: the sheet, every queued state on one scroll.
            page.js(TAP_ROW)
            time.sleep(1.2)
            page.shot(outdir / f"{label}-{vp}-sheet.png")
            report[f"{vp}-sheet"] = json.loads(page.js(SHEET_PROBE))

            # 2a. The recommendation badge (design round 1, D6): the head ask's
            #     first option carries "· recommended", which no frame showed. The
            #     card is dragged into the panel's own viewport with a real touch
            #     gesture first.
            report[f"{vp}-recommended"] = {"drag": scroll_to_card(page, "qa-head")}
            time.sleep(0.6)
            page.shot(outdir / f"{label}-{vp}-recommended.png")
            report[f"{vp}-recommended"].update(json.loads(page.js(SHEET_PROBE)))

            # 2b. ONE CONVERSATION'S ASKS (Ben's report, 2026-10-15): the sheet opened
            #     from `asks-foreign`, whose aggregate neighbours include every other
            #     fixture session's rows, lists only `fa-mine`. It used to list them all.
            page.goto(f"{base}/#/s/asks-foreign")
            time.sleep(1.5)
            page.js(TAP_ROW)
            time.sleep(1.5)
            page.shot(outdir / f"{label}-{vp}-scoped.png")
            report[f"{vp}-scoped"] = json.loads(page.js(SHEET_PROBE))

            # 2b2. A STOPPED conversation's OWN asks (decision D4): its screen is the
            #      relay's durable projection, which now carries the session's asks
            #      from the index — the dock is there, the sheet opens from it, and the
            #      timed-out ask is lapsed. The bar frame comes first and records
            #      whether the sheet opened by itself (it must not: nothing in a queue
            #      of lapsed asks can be answered).
            page.goto(f"{base}/#/s/asks-ended")
            time.sleep(2.5)
            # Its own key, because the summary prints a dock row OR an autoOpened
            # row per key, and this frame's point is the second one.
            report[f"{vp}-ended-settle"] = {
                "autoOpened": page.js("document.querySelector('[role=\"dialog\"]') !== null")
            }
            report[f"{vp}-ended-bar"] = json.loads(page.js(BAR_PROBE))
            page.shot(outdir / f"{label}-{vp}-ended-bar.png")
            report[f"{vp}-ended"] = {"tap": page.js(TAP_ROW)}
            time.sleep(1.2)
            report[f"{vp}-ended"]["drag"] = scroll_to_card(page, "en-mine")
            time.sleep(0.6)
            page.shot(outdir / f"{label}-{vp}-ended.png")
            report[f"{vp}-ended"].update(json.loads(page.js(SHEET_PROBE)))
            # 2b2'. The collapsed lapsed card OPENED by the user (D11). A tap on the
            #       disclosure header the card carries; a build without the collapse
            #       has no such header and the frame repeats `-ended`, which is what
            #       `expanded` records.
            report[f"{vp}-ended-open"] = {"tapped": page.js(EXPAND_LAPSED)}
            time.sleep(0.6)
            report[f"{vp}-ended-open"]["expanded"] = page.js(LAPSED_EXPANDED)
            page.shot(outdir / f"{label}-{vp}-ended-open.png")

            # 2b3. A STALE `open` past its deadline on a stopped conversation (review
            #      round 1, R1; QA Q1): re-derived on the runtime's host to
            #      `timed_out`, so the card carries Dismiss and nothing calls it waiting.
            page.goto(f"{base}/#/s/asks-stale")
            time.sleep(2.5)
            report[f"{vp}-stale-settle"] = {
                "autoOpened": page.js("document.querySelector('[role=\"dialog\"]') !== null")
            }
            report[f"{vp}-stale-bar"] = json.loads(page.js(BAR_PROBE))
            page.shot(outdir / f"{label}-{vp}-stale-bar.png")
            report[f"{vp}-stale"] = {"tap": page.js(TAP_ROW)}
            time.sleep(1.2)
            report[f"{vp}-stale"]["drag"] = scroll_to_card(page, "sa-open")
            time.sleep(0.6)
            page.shot(outdir / f"{label}-{vp}-stale.png")
            report[f"{vp}-stale"].update(json.loads(page.js(SHEET_PROBE)))

            # 2c. The BUSIEST STACK (design round 1, D6): todos, a running roster,
            #     an approval card AND the ask chip sharing one column.
            page.goto(f"{base}/#/s/asks-stacked")
            time.sleep(1.5)
            report[f"{vp}-stacked-settle"] = close_auto_opened(page)
            page.shot(outdir / f"{label}-{vp}-stacked.png")
            report[f"{vp}-stacked"] = json.loads(page.js(BAR_PROBE))

            # 2d. COLLAPSE AND RETURN (QA round 1, Q-1 = UX round 1, U1): pick the
            #     head ask's options, close the sheet on the scrim, reopen it. The
            #     draft must survive — §5.0-R7 keeps BOTH buffers, and the chat
            #     buffer always did. The probe reads `aria-pressed` back, so the
            #     frame's claim is the DOM's, not the script's.
            page.goto(f"{base}/#/s/asks")
            time.sleep(1.5)
            page.js(TAP_ROW)
            time.sleep(1.2)
            picked = page.js(FILL_HEAD)
            time.sleep(0.4)
            page.js(
                "(() => { const scrim = document.querySelector('[role=\"dialog\"]');"
                " const close = scrim && scrim.querySelector('button[aria-label]');"
                " if (close) { close.click(); return 'closed'; } return 'no close'; })()"
            )
            time.sleep(0.8)
            collapsed = json.loads(page.js(REOPEN_PROBE))
            page.js(TAP_ROW)
            time.sleep(1.2)
            report[f"{vp}-reopened"] = {
                "fill": picked,
                "collapsed": collapsed,
                "reopened": json.loads(page.js(REOPEN_PROBE)),
            }
            page.shot(outdir / f"{label}-{vp}-reopened.png")

            # 3. The multi-question form, still filled after the collapse and
            #    return — the picks made in 2d are the frame's subject, so nothing
            #    is clicked here: re-clicking would TOGGLE them off (which is what
            #    a draft that survived a collapse looks like).
            time.sleep(0.4)
            page.shot(outdir / f"{label}-{vp}-filled.png")
            report[f"{vp}-filled"] = {
                "draft": json.loads(page.js(REOPEN_PROBE)),
                **json.loads(page.js(SHEET_PROBE)),
            }

            # 4. Send it, and watch the card become a receipt with no reload.
            sent = page.js(SUBMIT_HEAD)
            time.sleep(2.5)
            page.shot(outdir / f"{label}-{vp}-answered.png")
            report[f"{vp}-answered"] = {"submit": sent, **json.loads(page.js(SHEET_PROBE))}

            # 5. The single-winner refusal: the queue's own sentence, verbatim.
            page.js(PICK_RACED)
            time.sleep(0.5)
            page.js(SUBMIT_RACED)
            time.sleep(2.5)
            # THE FRAME MUST SHOW THE SENTENCE IT EXISTS FOR (QA round 1, Q-3 =
            # design round 1, D4). The refusal used to render below the fold of the
            # very card that produced it, so the PNG showed a pressed option and no
            # error. The card's own error line now sits with its controls, and this
            # drags the card into the panel's viewport before the shutter.
            report[f"{vp}-refusal"] = {"drag": scroll_to_card(page, "qa-second")}
            time.sleep(0.6)
            page.shot(outdir / f"{label}-{vp}-refusal.png")
            report[f"{vp}-refusal"].update(json.loads(page.js(SHEET_PROBE)))

            # 6. The read in flight, made reproducible by stalling the fetch.
            # A RELOAD, not a `goto`: the sheet's open state and the previous
            # frame's rows live in the session screen, which a hash-only
            # navigation does not remount — the first version of this step
            # therefore photographed the previous step's sheet and called it
            # "loading".
            #
            # THE STALL IS REGISTERED BEFORE THE RELOAD, because the phone now opens this
            # sheet by itself when the page lands on a conversation with asks waiting
            # (``lib/ask-open-policy.ts``, since deleted by ask revamp PR 3a): the
            # first read of ``/api/asks`` happens during
            # the reload, so a stall installed after it photographs a sheet whose read has
            # already finished (a close and a re-open repaint the rows they already hold,
            # which is the sheet's own stale-while-revalidate, not a loading state). With the
            # stall in place first, a build that opens by itself shows the AUTO-OPENED sheet
            # reading, and a build that does not shows nothing until the bar is tapped.
            stall = page.send("Page.addScriptToEvaluateOnNewDocument", source=STALL_AGGREGATE)
            page.js("location.reload()")
            time.sleep(2.5)
            if not page.js("document.querySelector('[role=\"dialog\"]') !== null"):
                page.js(TAP_ROW)
            time.sleep(0.8)
            page.shot(outdir / f"{label}-{vp}-loading.png")
            report[f"{vp}-loading"] = json.loads(page.js(SHEET_PROBE))
            # Removed so the steps below (another origin, the light pass's own reload) read the
            # real aggregate: the stall is for this one frame.
            page.send("Page.removeScriptToEvaluateOnNewDocument", identifier=stall["identifier"])

            # 7. Zero outstanding asks: no bar, but the settling rows remain.
            page.goto(f"{base}/#/s/asks-settled")
            time.sleep(1.5)
            page.shot(outdir / f"{label}-{vp}-settled.png")
            report[f"{vp}-settled"] = json.loads(page.js(BAR_PROBE))
            expanded = page.js(EXPAND_ROW)
            time.sleep(0.4)
            page.shot(outdir / f"{label}-{vp}-card.png")
            report[f"{vp}-card"] = {
                "expand": expanded,
                "rows": page.js(
                    "(() => document.querySelectorAll('[data-testid=\"ask-row\"]').length)()"
                ),
            }

            # 8. Negative control: a conversation that never had an ask.
            page.goto(f"{base}/#/s/roster")
            time.sleep(1.5)
            page.shot(outdir / f"{label}-{vp}-none.png")
            report[f"{vp}-none"] = json.loads(page.js(BAR_PROBE))

            # 9. The aggregate answering empty (the index has no rows at all).
            if empty_port:
                page.goto(f"http://127.0.0.1:{empty_port}/login")
                page.js(
                    "(() => { const f = document.querySelector('form');"
                    f" f.password.value = {fixture_password()!r}; f.submit(); return true; }})()"
                )
                time.sleep(2.0)
                page.goto(f"http://127.0.0.1:{empty_port}/#/s/asks")
                time.sleep(1.5)
                page.js(TAP_ROW)
                time.sleep(1.5)
                page.shot(outdir / f"{label}-{vp}-empty.png")
                report[f"{vp}-empty"] = json.loads(page.js(SHEET_PROBE))

            # 10. THE LIGHT PASS (QA round 1, Q-4 = design round 1, D6). This client
            #     ships 31 themes and the design asks for light where the surface has
            #     both; the shipped set was dark only. The client's own key is the
            #     switch, and the reload is what applies it.
            page.goto(f"{base}/#/s/asks")
            page.js(
                "(() => { localStorage.setItem('lo-mobile-theme', 'localOperatorLight');"
                " location.reload(); return true; })()"
            )
            # The reload keeps the URL, so the screen is already the asks session.
            time.sleep(2.5)
            report[f"{vp}-bar-light-settle"] = close_auto_opened(page)
            page.shot(outdir / f"{label}-{vp}-bar-light.png")
            report[f"{vp}-bar-light"] = json.loads(page.js(BAR_PROBE))
            page.js(TAP_ROW)
            time.sleep(1.5)
            page.shot(outdir / f"{label}-{vp}-sheet-light.png")
            report[f"{vp}-sheet-light"] = json.loads(page.js(SHEET_PROBE))
        page.close()
    finally:
        chrome.close()
    (outdir / f"{label}-asks-geometry.json").write_text(json.dumps(report, indent=2))
    problems = footer_problems(report)
    for problem in problems:
        print(f"FOOTER FAIL {problem}", file=sys.stderr)
    for key, geo in report.items():
        if "cards" in geo:
            print(
                f"{key:<22} open={geo['open']} loading={geo['loading']} empty={geo['empty']} "
                "cards="
                + repr(
                    [
                        (c["askId"], c["status"], c["sendDisabled"], c["refusal"])
                        for c in geo["cards"]
                    ]
                )
            )
        elif "dock" in geo:
            print(
                f"{key:<22} dock={geo['dock'] and geo['dock']['top']} "
                f"composerVisible={geo['composerVisible']} mirroredCard={geo['mirroredCardDrawn']} "
                f"headerEntry={geo['headerAskEntry']}"
            )
        elif "autoOpened" in geo:
            print(f"{key:<22} sheet opened by itself: {geo['autoOpened']}")

    if problems:
        sys.exit(1)


def footer_problems(report: dict[str, Any]) -> list[str]:
    """Where the sheet's pinned footer is clipped although its content fits the cap.

    The footer wrapper is `shrink-0` with a 40% `max-height`: it must show ALL of
    its content (progress line and Dismiss… included) until the content passes
    the cap, and only then scroll inside itself. A footer that shrinks below its
    content while under the cap is the Q-3 regression (a thin window onto the
    bar at DEFAULT text, 390x844 and 320x568). Tolerance is 1 px for rounding.
    The empty and loading states must carry no footer and no reading floor.
    """
    out: list[str] = []
    for key, geo in report.items():
        if isinstance(geo, dict) and key.endswith(("-empty", "-loading")):
            # One-line sheets: a footer or a reading floor here is the Q-4
            # regression (a 112 px sheet became a 304 px blank slab).
            if geo.get("hasFooter"):
                out.append(f"{key}: an empty/loading sheet draws a footer")
            if geo.get("scrollerMinH") not in (None, "0px", "auto", "normal"):
                out.append(f"{key}: empty/loading scroller has a floor ({geo['scrollerMinH']})")
        foot = geo.get("footer") if isinstance(geo, dict) else None
        if not foot:
            continue
        shown, content, cap = foot["footerH"], foot["footerContentH"], foot["footerCapH"]
        if content <= cap + 1 and shown < content - 1:
            out.append(f"{key}: footer shows {shown}px of {content}px (cap {cap}px)")
        if content > cap + 1 and not foot["footerScrolls"]:
            out.append(f"{key}: footer is {content}px over its {cap}px cap but does not scroll")
    return out


if __name__ == "__main__":
    main()
