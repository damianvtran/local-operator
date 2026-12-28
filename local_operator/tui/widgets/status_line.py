"""Status line — the full-width BAND on the kit's ``sunken`` ground (D3/D17).

The character refinement supersedes the thin border-row trick: the status
line is a full-width band at the bottom of the input dock, painted on the
``sunken`` ground with segments separated by ``·``:

    π openrouter/kimi-k2 · high · ~/local-operator
                    2 agents · 49.6%/1M · $0.12 · 41m1s · Parser rewrite

(one row on a wide terminal; wrapped here only to fit this docstring)

Left group: brand glyph · provider/model · effort · working dir (+ the
shimmering working indicator while a turn streams — faithful: the working
text rides the shimmer sweep; when shimmer is off a static dim spinner keeps
it legible, D26). Right group, right-aligned: subagents · context usage ·
cost · active duration · conversation name.

**Nine segments do not fit an 80-column terminal, and the band is exactly one
row at every width.** Both facts are load-bearing, so overflow is not left to
truncation — truncation would clip whichever segment happened to be last and
leave a half-written number on screen. Instead :data:`_DROP_LADDER` names an
explicit reduction order, applied step by step until the row fits. The
ordering protects what the operator steers by (provider/model, working dir,
context usage) and spends the transient counters (background jobs, elapsed
time) first. All widths measured with ``rich.cells.cell_len`` (one width
model).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.widgets import Static

from local_operator.harness.jobs import (
    FALLBACK_MARKER,
    is_model_fallback,
    model_fallback_badge,
)
from local_operator.herdr.reporter import HerdrReporter, state_from_title
from local_operator.i18n.keys import tui_status
from local_operator.i18n.text import register_refresh
from local_operator.model.naming import model_label as model_label_forms
from local_operator.session.frontend_state import (
    format_context_tokens as _format_context_tokens,
)
from local_operator.session.frontend_state import format_window as _format_window
from local_operator.tui import theme as theme_mod
from local_operator.tui.animation import BLURRED_SPINNER_INTERVAL_S, animation_focused
from local_operator.tui.i18n_status import display_tr
from local_operator.tui.terminal_title import SPINNER_FRAMES as _SPINNER_FRAMES
from local_operator.tui.terminal_title import SPINNER_INTERVAL_S as _SPINNER_INTERVAL_S
from local_operator.tui.terminal_title import TerminalTitle, TitleState, cwd_label
from local_operator.tui.widgets.tool_card import format_duration, truncate_cells

# Spinner frames and cadence live in ``terminal_title`` and are imported here
# rather than declared twice. The band's spinner and the terminal title's
# animated separator report the SAME fact, and in a tiled terminal both are on
# screen at once — two braille sequences stepping at two cadences read as two
# things happening. Aliased to the module-private names the band has always
# used so the ladder's arithmetic and the tests keep their vocabulary.

#: Segment icons. Every one is a SINGLE cell in ``rich.cells.cell_len`` — this
#: is a hard requirement, not a preference: the band's whole layout is measured
#: arithmetic, and a glyph that renders two cells wide on one terminal and one
#: on another makes the right group's edge alignment drift. Emoji are excluded
#: for exactly that reason (the omp reference uses them; it can afford to).
#: Geometric and technical symbols only, so no Nerd font is required.
ICON_MODEL = "◆"
#: Reasoning effort. A CATEGORY marker like every other icon here — the value is
#: the word beside it (`▴ high`), and the glyph never varies with the rung. A
#: varying glyph would buy one cell of redundancy and cost a legend nobody is
#: given; the owner's own reference reads its effort glyph as a category mark
#: too.
#:
#: It was `◐`, which is the wrong constant for a category: that glyph belongs to
#: a series (`◐◑◒◓`) that encodes FRACTIONS, so a half-filled circle reads as a
#: gauge — and it showed the identical half-filled mark beside `low` and beside
#: `xhigh`, which is either a stuck meter or a mark contradicting the word next
#: to it. A triangle carries no fill to misread.
#:
#: Triangles are also the one glyph family this band does not otherwise use, so
#: it cannot be confused with the model diamond, the cost diamond, the MCP circle
#: or the agents circle. `●` was rejected for the opposite reason: it already
#: means "the current row" in the model picker and "the rung in force" in
#: `/effort`'s listing, and a glyph with two meanings in one feature is worse
#: than a plain one with none.
ICON_EFFORT = "▴"
#: Fast mode. A CATEGORY marker like every other icon here, and the same
#: single-cell rule applies (checked ``cell_len`` == 1).
#:
#: A lightning bolt, because the one thing this segment reports is SPEED.
#: ``⚡`` is the obvious glyph and is excluded by the width rule above (2
#: cells); ``↯`` is its single-cell arrow-family cousin (checked ``cell_len``
#: == 1). Kept out of the triangle family ``ICON_EFFORT`` owns so a glance
#: cannot confuse the depth dial with the speed dial — they sit next to each
#: other on the band and mean different things — and out of the angle-quote
#: family (``»``, the first choice) because the band's own segment separator
#: is ``›``, and ``high › » fast`` read as two separators in a row (design
#: D1).
ICON_FAST = "↯"
#: A TEMPORARY chat (``session/temporary.py``): an empty outline, the terminal's
#: twin of the desktop's dashed bubble -- a frame with nothing kept in it.
#: ``▯`` U+25AF WHITE VERTICAL RECTANGLE, chosen INSIDE Geometric Shapes because
#: of the tofu rule on ``ICON_JOBS`` below: nothing on this host can check a
#: glyph in a real terminal, so the block is the only guarantee. It is East
#: Asian width N (never two cells in a CJK terminal), has no emoji
#: presentation, measures ``cell_len == 1`` and is used nowhere else in the band,
#: the sidebar or ``tui/glyphs.py``. The word beside it still carries the
#: meaning. REJECTED, each for a recorded reason:
#:
#: * ``⬚`` U+2B1A (the design study's dashed square): outside U+25xx, so it
#:   breaks the ``ICON_JOBS`` block rule. (Host font coverage decided nothing:
#:   ``fc-list`` is empty for ``▯`` U+25AF on this headless host too.)
#: * ``□`` U+25A1: ``tui/glyphs.py``'s ``sessions`` tool icon, and width A;
#: * ``▢`` U+25A2 and ``▭`` U+25AD: ``ICON_LAST_RATE`` and its documented
#:   gauge-like neighbour; ``◌`` U+25CC reads as the in-flight spinner;
#: * ``◻``/``◽`` U+25FB-U+25FE: emoji presentation in some terminals;
#: * ``○``/``◯``: width A, and ``○`` is a sidebar row mark;
#: * ``▱`` U+25B1: a skewed bar that reads as a progress gauge, and ``◦`` a
#:   list bullet too small to be found in the band.
ICON_TEMPORARY = "▯"
#: Saver's compression mark: one cell, distinct from the speed lightning.
#:
#: NOT ``≡`` (design round 2, D3): that is ``PLAIN_TOOL_ICONS["read"]``, the
#: lines-of-text mark on the very same screen, and ``glyphs.py`` states the rule
#: an icon may not break — it must not echo the shape of a different meaning. It
#: also reads as a hamburger menu, which this band has no concept of. ``⊖`` (a
#: minus inside a circle) says the one thing the feature does — FEWER tokens in
#: the request — and collides with no tool icon, no separator and no verdict.
ICON_SAVER = "⊖"
ICON_CWD = "⌂"
#: Active ``/agent`` profile governing THIS session (U2). A CATEGORY marker like
#: every other icon here — the value is the profile name beside it (`◉ auditor`),
#: and the glyph never varies. Kept in **Geometric Shapes (U+25xx)** per the hard
#: constraint above (checked ``cell_len`` == 1). Distinct from ``ICON_AGENTS``
#: (``◍``, the subagent COUNTER in the right group): ``◉`` is a filled fisheye,
#: ``◍`` a lined circle, and the two answer different questions — which persona
#: is replying here versus how many children are running — so a shared glyph
#: would conflate a session setting with a live count. They also live in
#: opposite groups and rarely co-occur (the counter only appears with children
#: running), so the confusion window is narrow even before the glyphs diverge.
ICON_AGENT_PROFILE = "◉"
#: Active ``/team`` roster this session manages (U2). Same category-marker role;
#: ``◫`` (U+25EB, a compartmented square) reads as a roster of slots and stays in
#: U+25xx. Lighter than the filled/hatched ``▦``/``▣`` squares it shares the
#: block with, so it does not read as one of the right group's figure icons.
ICON_TEAM = "◫"
ICON_AGENTS = "◍"
#: Background jobs. Kept inside **Geometric Shapes (U+25xx)** like every other
#: segment icon above, and that block is a hard constraint rather than a
#: stylistic preference. This was `⊞` (U+229E SQUARED PLUS, Mathematical
#: Operators) and it rendered as TOFU — an empty replacement box — in the
#: operator's terminal, while every U+25xx glyph beside it on the same row
#: painted correctly. One band screenshot showed `◆ ◍ ▦ ◈ ◷` all fine and the
#: single U+22xx glyph among them broken, which is what identifies the block
#: rather than the individual codepoint as the problem: terminal fonts that
#: cover Geometric Shapes routinely stop short of Mathematical Operators.
#: `▣` also stays visually distinct from `▦` (U+25A6), which sits directly
#: beside it in the right group — a filled-square icon that reads as a
#: crosshatched one at a glance would make two adjacent readings look alike.
#: **Any new icon here belongs in U+25xx unless it has been checked in a real
#: terminal**, because `cell_len` cannot see this: tofu still measures one cell,
#: so the band's width arithmetic stays correct while the glyph is invisible.
ICON_JOBS = "▣"
ICON_CONTEXT = "▦"
#: Throughput of the LAST COMPLETED call, and the glyph is deliberately
#: content-free: the band's doctrine is that an icon is a CATEGORY mark and the
#: value carries the meaning (``▴ high``, ``◉ auditor``), and every richer candidate
#: collides with a neighbour it would sit beside — ``▤`` is a third content square
#: next to ``▦``, ``◊`` a second diamond next to ``◈``, ``◌`` is what the in-flight
#: spinner already reads as, and the gauge-like ``▬``/``▭`` would claim a scale this
#: reading does not have. ``▢`` is unused, cell-width 1 and inside the tofu-safe
#: U+25xx block. DESIGN ROUND, not decoration: the segment is retrospective and the
#: glyph must not imply a live reading. The ``last`` WORD that used to label the
#: value was dropped at the operator's request (2026-09-27) for compactness — the
#: distinction it drew (this turn's speed vs the last call's) did not stop
#: mattering, but four cells of a fixed one-row band were no longer where to spend
#: it. The reading is unchanged — the last COMPLETED call's — and the glyph stays
#: its retrospective mark.
ICON_LAST_RATE = "▢"

ICON_COST = "◈"
ICON_DURATION = "◷"
#: MCP servers. ``⊙`` (U+2299) is the reference's glyph and measures ONE cell
#: in ``rich.cells.cell_len``, so it satisfies the single-cell rule above; it
#: was checked rather than assumed, because the band's arithmetic is exact and
#: a two-cell glyph would drift the right group's edge by one column.
#:
#: NOTE: this is now the ONLY U+22xx (Mathematical Operators) glyph left in the
#: palette, and so carries the same latent tofu risk that took `ICON_JOBS` above
#: out of that block. It is deliberately left alone: it has not been observed
#: broken, and swapping a working glyph on suspicion would trade a known state
#: for an unknown one. Recorded so that a future report of an empty box next to
#: the MCP count is diagnosed in one step instead of rediscovered.
ICON_MCP = "⊙"
#: Disarmed-gate alarm. Deliberately NOT one of the geometric segment icons
#: above: this one is an ALARM, not a reading, and it reuses the app-wide
#: warning glyph so it reads the same as a warning notice in the transcript.
ICON_APPROVALS = "!"
#: Parked-connector alarm. The same mark as the approvals alarm, for the same
#: reason and by the same rule — it is a warning about the state of this machine,
#: not a reading, and the transcript spends `!` on warnings too. Aliased rather
#: than re-spelled so the two cannot drift apart; the brand glyph, the spinner
#: and this band's segment icons stay the only other marks on the row.
ICON_TUNNEL = ICON_APPROVALS
#: Radient Guard's badge glyph: a shield-adjacent mark already in the terminal
#: safe set (the band's other glyphs are BMP geometric shapes too).
ICON_GUARD = "◈"


#: What the parked-connector rung says.
#:
#: The CONSEQUENCE, not the mechanism, and one word for all three park reasons.
#: This rung exists for exactly the situation the toast cannot cover — the
#: operator is away from the machine, which is the whole point of a tunnel — and
#: they are not reading `lop tunnel status` to find out which of a dead login, a
#: missing prerequisite or a console re-enrolment it was. What they need from the
#: band is "my remote access is off", and the card, the CLI and `--json` carry
#: the reason, which none of them has to fit in a fixed one-row band beside eight
#: other segments.
#:
#: ONE CONDITION, TWO LABELS ON ONE SCREEN, and the pairing is deliberate (review
#: round 2, D13): this rung says the CONSEQUENCE, and the card eight rows below it
#: says the REASON (`! /login radient — Radient sign-in expired` for
#: `login_required` — `app.TUNNEL_CARD_REASONS`). The rung cannot take the card's
#: wording: it has ONE word for all three park causes, because the fact it exists
#: for is the one an operator reads from a machine they are not sitting at, where
#: which of a dead login, a missing prerequisite or a console re-enrolment it was
#: is not what they can act on from there. The card is clamped to the terminal and
#: has the room to name the cause. A reader who meets both without this note sees
#: two names for one fact; with it, one is the lamp and the other the diagnosis.
#: Resolved through the i18n runtime (T2): the en catalogue's tui.status.tunnel.parked
#: is the one source for this word, so a translation wave moves it like every
#: other band string and this constant never drifts from the catalogued copy.
_t = display_tr("tui.status")


TUNNEL_PARKED_TEXT = _t(tui_status.tunnel_parked())


def _reload_copy() -> None:
    """Re-materialise the band's constants after a locale move (slice C).

    Nearly everything the band paints resolves per render — the `_t(...)`
    calls inside the formatting functions read the active locale at each call
    — so this one import-time constant is the whole list that needs an entry
    with :func:`local_operator.i18n.text.register_refresh`. The assignment
    mirrors the definition above; the live-locale slice test pins it against
    the fixture catalogue, so a stale mirror fails loudly.
    """
    global TUNNEL_PARKED_TEXT
    TUNNEL_PARKED_TEXT = _t(tui_status.tunnel_parked())


register_refresh(_reload_copy)

#: Fork tag for the WINDOW/TAB title of a fork that has not named itself yet.
#: The same word, brackets and case the /resume picker's row marker uses
#: (``session_picker.FORK_MARKER``) — one mark for one fact across both
#: surfaces, which is this band's standing rule for a vocabulary shared with
#: another view. Plain ASCII rather than a glyph because a window switcher's
#: font is not this terminal's.
FORK_TITLE_PREFIX = "[fork] "

#: Pending-fork indicator. ``⎇`` (U+2387 ALTERNATIVE KEY SYMBOL) reads as a
#: branch and is ONE cell in ``cell_len``, which the band's arithmetic requires.
#:
#: It sits OUTSIDE the U+25xx geometric block every reading icon above lives in,
#: and that is deliberate rather than an oversight of the rule stated at
#: :data:`ICON_JOBS`: like ``ICON_APPROVALS`` this is a transient STATE, not a
#: figure, so it should not read as another value in the numbers run. Checked in
#: a real terminal for tofu before it was chosen — which that rule asks for,
#: because ``cell_len`` cannot see a missing glyph.
ICON_FORK_PENDING = "⎇"

#: What the pending-fork segment says. Spelled out rather than left as a bare
#: glyph: unlike the one-cell approval alarm this state is temporary and
#: unfamiliar, and a lone unexplained mark appearing mid-turn is a question
#: rather than an answer. "forking" is the same verb the receipt used.
#:
#: The `· esc` suffix is the receipt's affordance made durable (UX round 1,
#: U10): the dim acknowledgement scrolls away behind a long tool run, and
#: after it goes the band was the ONLY thing still saying a fork is armed —
#: naming the state without naming the way out. A user who armed this ten
#: minutes ago should not have to remember a parenthetical that is no longer
#: on screen, or discover Ctrl+C by reflex and abort the turn they still
#: want. Four cells, spent on a rung the ladder sheds late (the segment
#: survives at 60 cols), same vocabulary as the receipt.
FORK_PENDING_TEXT = "forking \u00b7 esc"

#: The name's cell BUDGET: the most the trailing segment may take, and the
#: narrowest it is worth showing at when the row is too tight for all of it.
#: The budget is a CAP, not a reservation: the segment spends only the cells
#: its truncated text actually inks, so the rest of the right group sits flush
#: against the title instead of across a run of reserved blanks.
#:
#: That is a deliberate reversal of this segment's earlier design, and the
#: trade is worth stating plainly because both sides of it are real. The name
#: is model-authored and CHANGES UNDER THE READER: an opener excerpt lands on
#: submit, the generated title replaces it ~1.5 s later, and a re-title can
#: land at any time after that (see ``local_operator.session.naming``). Sizing
#: to the string means each of those arrivals re-flows the right group — the
#: alarm and the figures shift left or right with the title's length, and
#: because the title's ink participates in the fit test, a re-title can also
#: change which segments SURVIVE the ladder band-wide (a one-char title at
#: 100 cells keeps the duration and the full cwd path; a 21-cell title drops
#: the duration and shortens the cwd to its basename). The
#: previous design reserved the full box against exactly that drift, and what
#: it bought column stability with was a HOLE: every title shorter than the
#: box left a run of blanks between the alarm and the `‹` seam (up to 39 cells
#: for a one-word title), which read as a rendering fault on every frame,
#: all session long. A reflow happens twice in a session's first two seconds
#: and then rarely; the hole was permanent. The operator chose the reflow.
#:
#: 40 for the cap: it fits every title the naming caps allow (``MAX_TITLE_CHARS``
#: is 80, but a 3-7 word answer lands well inside 40) and leaves the identity
#: group its ordinary width at 120 cells.
#:
#: 18 for the floor is a MEASURED choice, not a round number: it sets the width
#: below which the name cannot appear at all. Swept on a fully populated band
#: (model, effort, cwd, healthy MCP, context, cost, the alarm) the floor runs
#: 14 → 90 cells, 18 → 94, 22 → 98, 26 → 101. Anything above 22 loses the name
#: on a 100-column terminal, which is the width this feature is mostly read at,
#: and 14 leaves too little of a title to tell two sessions apart. 18 is the
#: widest floor that still survives 100 columns with everything else on screen.
NAME_CELLS = 40
NAME_CELLS_FLOOR = 18
#: The status command's floor once ``shorten-custom`` fires: the narrowest cut
#: that still reads as a value (`acct 5h 42…`) rather than a stub. The full cap
#: is the runner's own (``status_command.MAX_CELLS``), applied before the line
#: reaches the band.
CUSTOM_CELLS_FLOOR = 12

#: Cells the row keeps free between its two groups for the LIVENESS SLOT — the
#: ``connecting…`` caption a saved conversation paints while its owner binds.
#:
#: The most the last-known caption may occupy in the gap between the two groups.
#:
#: The caption rides the gap for one reason: spent anywhere else it competes with
#: the row's own figures, and the two rows then disagree. The first cut appended
#: it to the left group, so the shadow frame was fitted with 13 fewer cells than
#: the bound frame and the two shed DIFFERENT segments — measured at 80 columns on
#: the fixture: `▂ 17.1%/1.0M` 12 cells to the right of where the bound frame puts
#: it, the cost segment absent, the title's cut 16 instead of 28 (design round 1
#: D2). Reserving the width in every frame fixes that and charges every frame for
#: it, which the band's width budget cannot afford (`_walk`'s own note on the
#: name's trade, and the three suites that assert the name and its siblings keep
#: every spare cell). So the fit is computed ONCE, identically for both frames,
#: and the caption is painted only into gap the bound frame was not going to use
#: — `_compose`'s condition, which is arithmetic rather than a column threshold:
#: the caption paints when the gap between the groups exceeds its own width plus
#: two cells of air, and the gap is NOT monotonic in width because the ladder
#: admits and sheds right-group members (measured on the fixture: present at
#: 56-57, 76-78, 103, 137, 151-260 columns with a title). Where it does not fit,
#: the hollow model glyph and the `muted` ink still say "stored, not live".
_LIVENESS_SLOT_CELLS = 13

#: The model glyph while the row is LAST-KNOWN: the hollow twin of
#: :data:`ICON_MODEL`. One cell, so swapping it moves nothing, and it is the
#: marker that says "stored facts, not a live reading" without colour — the bound
#: frame paints several of its own values in the same ink, so ink alone cannot
#: carry that meaning (design round 1, D1).
ICON_MODEL_LAST_KNOWN = "◇"

#: Cap on the displayed active-agent / active-team NAME (U2). A BOUNDED rung,
#: unlike ``cwd``: profile and team names are curated identifiers, not paths, so
#: 20 cells shows every packaged and typical operator name whole
#: (``dashboard-sme`` is 13, ``feature-release`` 15) while capping a pathological
#: one rather than letting it push the model label off the left group. Truncated
#: on a word boundary via ``truncate_cells`` like every other bounded segment.
#: One cap for both because the two segments are siblings and a shorter name
#: simply inks less — the cap bounds, it does not reserve.
AGENT_PROFILE_CELLS = 20

#: Separators point INWARD: the left group's chevrons aim right and the right
#: group's aim left, so both runs converge on the centre gap and frame it. A
#: symmetric separator (the middot this replaced) left the two groups reading as
#: one long run once the gap narrowed.
_SEP_LEFT = "›"
_SEP_RIGHT = "‹"

#: Legacy separator, still used by nothing in the band. Kept only because the
#: intra-group width arithmetic in :data:`_MIN_GROUP_GAP` is stated relative to
#: it in the comments below.
_SEPARATOR = " · "

#: Minimum cells between the left and right groups. Deliberately WIDER than the
#: 3-cell intra-group separator so the seam between the groups always dominates
#: the seams inside them — otherwise the band's identity-left/numbers-right
#: architecture dissolves into one run at ordinary widths.
_MIN_GROUP_GAP = 4

#: Reduction order, cheapest loss first. Each entry is applied in turn until
#: the row fits the available width.
#:
#: The ladder DROPS, SHORTENS, and — for the name only — FLEXES. The name is
#: still on it twice, but the first entry is no longer a step from one fixed
#: width to another: ``flex-name`` is where the segment's cap drops from
#: :data:`NAME_CELLS` to its floor and becomes elastic, taking back whatever
#: the row needs and giving back whatever it does not. What remains below is
#: its DROP — the point where even the floor has stopped fitting.
#:
#: The ordering principle: shed what the user already knows or can re-derive,
#: and protect what predicts their next decision. In order —
#:
#: * ``duration`` is re-derivable from the transcript.
#: * ``subagents`` is a counter, but NOT re-derivable without scrolling, which
#:   is why it outlasts the one above rather than going first.
#: * ``flex-name`` comes next, and it comes AFTER those three drops for the
#:   reason its predecessor did: they cost the user nothing they cannot
#:   re-derive, and narrowing the one field that says which conversation this is
#:   in order to keep a counter would be the wrong way round.
#: * the two SHORTEN steps outrank every remaining drop, because they recover
#:   width while keeping the segment: a basename still answers "where am I" and
#:   a bare model id still answers "who is replying". Together they free ~35
#:   cells on a realistic label, more than cost and context cost combined, so
#:   dropping numbers to preserve a fully-qualified path would be a bad trade.
#: * ``effort`` is a static setting the user chose. It does not change while
#:   they watch, so it goes before either live number — an earlier version had
#:   it OUTLIVING context usage, which meant a band could show `high` but not
#:   `49.6%/1M`: it kept the field nobody re-reads and dropped the one that
#:   says compaction is coming.
#: * ``name`` drops once the floor has stopped fitting, ahead of the numbers: it
#:   is still the widest thing left, and a title predicts no action. The terminal
#:   tab still carries it, which is where it earns its keep anyway. Dropping it
#:   RE-WALKS the ladder from the top — see :meth:`StatusLine._fit`.
#: * ``last-rate``, then ``cost``, then ``cwd``, then ``context``, then ``mcp``:
#:   the two figures that are not live readings of THIS turn come first, and the
#:   rate leads the pair because it is the more re-derivable of them (one scalar
#:   about a call that has ended, also on ``/analytics`` and ``/session``, against
#:   cumulative money that exists only here). Context usage is the
#:   one an operator acts on, and the MCP indicator outlives even that WHEN IT IS
#:   AN ALARM — a healthy count is only a courtesy, so it sheds like one; see
#:   :func:`drop_ladder`.
#: * ``approvals`` is last in every variant: one cell, and an alarm. See the rung.
#:
#: The brand glyph, the streaming spinner and the model label are NEVER dropped,
#: and neither is the park rung WHILE A PARK STANDS: the label takes the rung the
#: alarm vacates, so a standing alarm can never be shed before a non-alarm — the
#: inversion of `◆ model` outliving `! remote access off` that review round 2
#: filed as D10. See :func:`_model_for_park`.
#: When even the
#: irreducible row overflows, ``_render`` emits spinner, glyph and a
#: TRUNCATED label rather than shedding any of them: `deepse…` still answers which
#: model is replying, a band reduced to a bare glyph on an empty tinted strip
#: reads as broken rather than as compressed, and a streaming band that renders
#: identically to an idle one is the one thing the colour budget must never allow.
_DROP_LADDER: tuple[str, ...] = (
    # Re-derivable from the transcript.
    "duration",
    # Counters. Not re-derivable without scrolling, so they outlast the one
    # above; jobs go before agents because a backgrounded shell command is
    # visible in the transcript as a tool card, while a subagent is not.
    "jobs",
    "subagents",
    # The name's cap drops from :data:`NAME_CELLS` to its floor here, and the
    # fitting row hands back whatever it can spare, so the visible width runs
    # continuously from 18 cells to 40 instead of jumping between two values.
    # This rung replaced a `shorten-name` that halved it outright, and the
    # halving is what made the segment idle: across 30-180 columns the name
    # rendered at only 0, 18 or 40 cells, so a 130-column terminal showed an
    # 18-cell stub beside an 18-cell hole with 32 cells available, and the
    # excerpt-to-title moment this feature exists for read as
    # `The /resume picke…` → `Fix unnamed sessi…` at every width under 138.
    #
    # The cap bounds the segment; the segment's painted width is its INK. See
    # :data:`NAME_CELLS` for the trade that decision carries.
    "flex-name",
    # Shorten before dropping: a basename still answers "where am I" and a bare
    # model id still answers "who is replying".
    "shorten-cwd",
    "shorten-model",
    # A static session setting the user chose — it does not change while they
    # watch, so it goes before either live number.
    "effort",
    # Beside `effort` and shed just after it: both are static settings the user
    # chose, so neither should outlive a live number. `fast` goes SECOND of the
    # pair — later here means kept longer — because it is the one segment that
    # is COSTING MONEY while it shows, and it spends 4 cells against effort's
    # whole word. A band tight enough to drop one static dial should keep the
    # expensive one visible.
    "fast",
    # Beside `fast` and shed just AFTER it — later in this tuple means kept
    # longer (design round 1, D2; the rung's direction was written backwards
    # until design round 2's D7 caught it). The old placement put Saver directly
    # under `duration`, so it survived to 96 columns while `fast` survived to 66:
    # at 80 columns the indicator this feature exists to provide was gone and the
    # dial next to it stayed. The old reason ("already visible in /saver status")
    # separated nothing — `/fast status` is equally recoverable — and `fast`'s own
    # stated reason ("the one segment COSTING MONEY while it shows") is equally
    # true of Saver, which bills Radient credits per token removed. Saver now
    # outlives `fast`: it is the CONSENT mark for sending history off the machine,
    # so it is the last of the two a narrow band should drop.
    "saver",
    # The active /team roster and /agent profile (U2). Both are STATIC session
    # settings the user chose — like `effort`, they do not change while the user
    # watches — so they belong in this static-settings band ahead of the live
    # numbers, never spending width a compaction reading or a cost could use.
    #
    # Two rungs, not one, and since issue #2014 their occupants are MUTUALLY
    # EXCLUSIVE: a team owns the agent slot, so a session carries a team (and
    # its manager speaks), or a profile, or neither — never both. Each segment
    # is still empty and drops for free when its setting is unset, and the
    # split still lets a tight band keep the more specific one.
    # They shed AFTER `effort` — later here means kept longer — because both
    # NAME an identity the user just deliberately attached (`◉ auditor`,
    # `◫ lopdev`), which is higher-information than the `high`/`low` level word
    # `effort` carries; when the band is tight enough to drop one static
    # setting, the level is the one to lose first.
    #
    # `team` sheds before `agent`: the roster is the broader coordination
    # context (and re-derivable from the /team attach notice and the transcript)
    # while the agent profile is the direct "which persona is replying here", so
    # the profile is the last static setting to go. Both are BOUNDED rungs
    # (:data:`AGENT_PROFILE_CELLS` caps the displayed name), so neither can
    # become the unbounded tail `cwd` is barred from — see
    # :data:`_UNBOUNDED_RUNGS`. When nothing is attached these rungs are inert
    # and the ladder behaves exactly as it did before U2, which is why an
    # unattached session's fit is unchanged.
    "team",
    "agent",
    # The name's own drop, and the one rung that is not simply a step down. By
    # here the segment has already given back every cell between its cap and its
    # floor, and the three drops above were made to keep that floor on screen; if
    # the floor still does not fit, those concessions bought nothing. So this
    # rung is a RESTART rather than a step: ``_fit`` re-walks the whole ladder
    # with the name off the table, which hands `▴ high`, `◍ 2 agents` and the
    # duration back. Without the restart the walk was monotone and could not roll
    # a concession back, and a named session at 83-94 columns rendered strictly
    # worse than the same session unnamed — no effort segment, no name either,
    # and 9 more cells of hole in exchange.
    #
    # Its place in the order is unchanged: below it are only figures an operator
    # acts on, which is where a title stops competing.
    "name",
    # The second figure that is not a live reading of this turn, and it sheds
    # BEFORE ``cost`` because it is strictly more re-derivable: one scalar about a
    # call that has already ENDED, and the same number is on a screen the operator
    # can open (``/analytics``, ``/session``), where cost is cumulative money that
    # only exists here. It must never cost ``context`` a cell — the rung below is
    # what predicts the operator's next action.
    "last-rate",
    # The one figure that is not a live reading of this turn.
    "cost",
    # The operator's own status command (``display.composer.command``). It
    # outlasts the title, every static setting and the two re-derivable figures
    # above (rate, cost) because the operator configured it ON PURPOSE to keep
    # something in view the harness cannot tell them — a quota, a deploy state —
    # and a band that drops the one reading they asked for to keep a tok/s
    # figure has its priorities backwards (measured: at 80 columns the earlier
    # placement painted `96 tok/s ‹ $3.18` and no command output). It still
    # sheds before ``cwd`` and ``context``: those answer "where am I" and "how
    # close is compaction" for THIS session, and the alarms below it outrank
    # any reading. Inert (no cells, no effect on the walk) when unset, and
    # BOUNDED (``status_command.MAX_CELLS``), so it is a legal neighbour of any
    # rung under :data:`_UNBOUNDED_RUNGS`.
    #
    # SHORTEN BEFORE DROP, like cwd and the model label (design round 1, T-1):
    # all-or-nothing meant a 40-cell reading vanished whole at 80 columns and
    # left a 41-cell hole. ``shorten-custom`` caps the reading at
    # :data:`CUSTOM_CELLS_FLOOR` and the fitting row regrows it into whatever is
    # spare, so it is truncated with an ellipsis to the space left; only below
    # the floor does ``custom`` drop.
    "shorten-custom",
    "custom",
    # The working directory goes before the context number. Its shorten step has
    # already reduced it to a basename by now, so what remains is ~7 cells of
    # "where am I" against ~9 cells of "how close is compaction" — and the second
    # is the one that predicts the operator's next action. An earlier version had
    # these the other way round, which contradicted this very ladder's rationale.
    "cwd",
    # Radient Guard's passive badge (RFC v0.9 slice L2b). Outlasts the working
    # directory because it is the only on-screen sign that the org is waiting
    # for this person's choice (§5.2.3: notice once a day, badge on every
    # attach); measured: placed right after `duration` it was shed at 100 cells
    # beside a worktree path, so the frame showed no badge at all. Not an alarm
    # (a pending choice pauses nothing), so `context` and the alarm group still
    # outrank it. Inert (zero cells) for every account without Guard.
    "guard",
    "context",
    # A PARKED CONNECTOR — remote access is off and only a person can restore it
    # (review round 1, D4). Authored as the FIRST of the alarm group, so it sheds
    # before `fork`, `mcp` and `approvals` and after every reading above them:
    # later here means kept longer, and the three that outlive it are all things
    # the user can still act on from this very screen (`esc` withdraws a fork, a
    # failed-MCP lamp and a disarmed gate are standing session warnings),
    # while — counter-intuitively — the case this rung exists for is the one
    # where the user is NOT here, so it has to be the LAST thing that goes. A
    # toast cannot do that job: it is 10 seconds against a condition that lasts
    # hours (measured: the post-toast frame is byte-identical to one from a
    # machine with no tunnel at all), which is why the MCP alarm is a toast AND
    # a rung and why this one is too. `format_tunnel` decides the word.
    #
    # IT IS NOT THE ONLY THING THAT OUTLIVES IT, and that was the defect. `◆ model`
    # is not in this ladder at all, so a walk that shed everything above still kept
    # the label and lost the alarm — the inversion review round 2 filed as D10
    # (measured: at a 27-cell band the parked row read `◆ model` and said nothing
    # about remote access). The fix is :func:`_model_for_park`: while a park stands
    # THIS rung leaves the ladder entirely — the alarm is then shed at no width —
    # and the model label takes the slot it vacates, so the alarm outranks the
    # identity segment and nothing else in the order changes.
    "tunnel",
    # A PENDING fork, and it outlives every reading above for the reason the
    # approval alarm does: it is a transient STATE the user can still act on
    # (esc withdraws it), not a figure they can re-derive. It exists at all only
    # while a `/fork` is armed — an ordinary band never pays for this rung — and
    # while it exists it is the only thing on screen saying a fork is still
    # coming, since the acknowledgement scrolled away with the tool output. It
    # is BOUNDED (a glyph plus a fixed word), so it is a legal tail neighbour
    # under :data:`_UNBOUNDED_RUNGS`.
    #
    # Authored immediately ahead of `mcp`, so in the ALARM ladder it sheds
    # ahead of both remaining rungs: a failed-MCP lamp and the disarmed-gate `!`
    # are standing warnings about the session's configuration that nothing else
    # in the UI carries, while a pending fork resolves itself within a turn. In
    # the QUIET ladder `mcp` is demoted ahead of `cwd` (see `_mcp_before_cwd`),
    # so a healthy count sheds first and this rung outlives it — which is the
    # right way round for the same reason that demotion exists: a healthy count
    # is a courtesy and an armed fork is a thing the user can still cancel.
    # A TEMPORARY CHAT: kept almost to the end because it is a standing
    # statement that this conversation will be DELETED, which nothing else on
    # screen says once the notice has scrolled away. A STATE like `fork`, not
    # an alarm, so it sheds just ahead of `fork` and leaves the last places to
    # the two alarms (the MCP danger count and `approvals`).
    "temporary",
    "fork",
    # Second-to-last. Its failure branch is an ALARM: the danger-tinted glyph is
    # the only place the band admits the agent is missing tools it was
    # configured to have, and a cramped terminal is exactly where a user would
    # otherwise conclude the tools were never configured. Kept in the ladder
    # rather than omitted from it so the very narrowest widths still get one
    # graceful aligned step before ``_render`` falls back to the truncated tail.
    "mcp",
    # DEAD LAST, in every variant. This rung only EXISTS while the tool-approval
    # gate is disarmed, and it is now a BARE GLYPH — one cell, the narrowest
    # thing in the band by a factor of seven. Last place goes to the narrowest
    # bounded rung and an alarm outranks a reading; `!` is both, so it wins
    # outright and no variant needs a repair to keep it there.
    #
    # It used to be first, which looks like the opposite judgement and was the
    # same one: the segment then spelled out `! auto-approve always` at up to 20
    # cells, making it the WIDEST rung, and this ladder sheds by what a drop
    # buys. Shrinking it to the glyph moved it from one end of that argument to
    # the other, and took its ink with it — one cell of `warning` amber was the
    # same ink as `◈ $73.92` three cells away, so `danger` carries it now (see
    # :data:`ICON_APPROVALS`). What has not changed is the reason it is here at
    # all: nothing else in the UI says the gate is disarmed for longer than a
    # scroll — a saved `tool_approval_mode: auto` is adopted at boot with no
    # notice at all (see ``_adopt_saved_approvals``), so this is the only
    # standing indication that no tool will ask before it runs.
    "approvals",
)


#: Rungs whose painted width is not knowable from the ladder. ``cwd`` is as wide
#: as the user's path — a basename alone runs from 3 cells to 30 — so it can
#: never be relied on as the thing that still fits at the narrowest width. A
#: render walk only ever sheds (``_walk`` cannot add a segment back, and the one
#: restart ``_fit`` makes starts a fresh walk rather than un-shedding one), so a
#: ladder ending on one of these sheds a bounded segment to make room for a path
#: that then does not fit either, and paints neither. No ladder may end on one;
#: ``test_status_line`` holds every variant to it.
_UNBOUNDED_RUNGS = frozenset({"cwd"})


#: Last place is not repaired any more, and that is worth recording because a
#: whole helper used to do it. Promoting a rung out of the tail leaves whatever
#: FOLLOWED it at the end, and while ``approvals`` spelled out
#: `! auto-approve always` it was the widest rung in the band, authored first,
#: so every promotion stranded a 20-cell alarm in the one slot reserved for the
#: narrowest thing that reliably fits. The old fix re-seated it behind ``mcp``
#: whenever ``mcp`` would have landed last — a rule with an exception, a
#: docstring longer than the ladder, and four ladder variants to keep honest.
#:
#: The alarm is one cell now (see the ``approvals`` rung), which makes it the
#: narrowest bounded rung outright as well as an alarm — both halves of the rule
#: last place was always meant to follow. So it is simply authored last, every
#: promotion leaves it there, and the repair has nothing left to repair.


def _mcp_before_cwd(ladder: tuple[str, ...]) -> tuple[str, ...]:
    """``ladder`` with the mcp rung moved to just ahead of ``cwd``.

    A healthy `⊙ 2 MCP` is a nicety, and last place had it outranking both the
    working directory and the full model label. The rung moves rather than the
    render site special-casing the segment.
    """
    rungs = [step for step in ladder if step != "mcp"]
    rungs.insert(rungs.index("cwd"), "mcp")
    return tuple(rungs)


#: The ladder for a band whose MCP segment is NOT an alarm. Precomputed rather
#: than rebuilt per render: ``_render`` walks a ladder on every repaint, and the
#: spinner repaints it eight times a second.
_DROP_LADDER_QUIET: tuple[str, ...] = _mcp_before_cwd(_DROP_LADDER)


def _context_before_cwd(ladder: tuple[str, ...]) -> tuple[str, ...]:
    """``ladder`` with the context rung moved to just ahead of ``cwd``.

    The full order puts cwd first because the context number "predicts the
    operator's next action". That is true of a number the model reported, and
    false of the boot ESTIMATE: before a single turn, nothing has been spent,
    nothing is approaching compaction, and the figure is a static property of a
    session that has not done anything yet. Meanwhile "where am I" is exactly
    as load-bearing as it always was — more so, since a fresh session is when a
    user is most likely to be checking they opened the right directory.

    Shedding the estimate first is therefore the same trade ``_mcp_before_cwd``
    exists to make: rank by what the segment is worth RIGHT NOW, not by what
    its slot is usually worth.
    """
    rungs = [step for step in ladder if step != "context"]
    rungs.insert(rungs.index("cwd"), "context")
    return tuple(rungs)


#: Estimate variants of both ladders, precomputed for the same reason.
_DROP_LADDER_ESTIMATE: tuple[str, ...] = _context_before_cwd(_DROP_LADDER)
_DROP_LADDER_QUIET_ESTIMATE: tuple[str, ...] = _context_before_cwd(_DROP_LADDER_QUIET)


def _model_for_park(ladder: tuple[str, ...]) -> tuple[str, ...]:
    """``ladder`` with the PARK RUNG made irreducible and the model label in its slot.

    THE FIX FOR A STANDING ALARM SHED BEFORE A NON-ALARM (review round 2, D10).
    Two segments on this row are never shed by the walk: the model label, because
    a band reduced to a bare glyph on an empty strip reads as broken, and — this
    one only while the park stands — the park alarm. Left alone, the only order
    those two could resolve in was the wrong one: the label is outside every
    ladder and the alarm is inside one, so the walk always spent the ALARM first
    and kept `◆ model` (measured on the round-2 head: at a 27-cell band the parked
    row rendered `◆ model` and said nothing at all about remote access).

    So while a park stands the alarm leaves the ladder — it is not shed at ANY
    width — and the model label takes the rung it vacated, which is the LAST rung
    before the alarm group. That placement is the whole decision: dropping the
    label ahead of a duration or a cost would trade identity for a figure the
    operator can re-derive, which is the opposite of the trade this ladder exists
    to make; ahead of the alarm group it is the only concession left that is not
    an alarm. At the width where the two cannot both fit — 29 cells for the
    shortest spelling of each — the row becomes `! remote access off` alone,
    which is the sentence the operator needs, and below even that the alarm is
    truncated by the irreducible tail rather than swapped for a label. `/model`
    and the panel still answer which model is replying, which is the half the
    never-dropped rule was protecting.

    Derived rather than written out, so the order of the readings keeps one
    source of truth, and CONDITIONAL rather than folded into the four ladders,
    because a park is a fact about this machine rather than about the band's
    contents (`drop_ladder` passes it in).
    """
    rungs = [step for step in ladder if step not in ("model", "tunnel")]
    rungs.insert(ladder.index("tunnel"), "model")
    return tuple(rungs)


#: The parked variants, derived from the four above so the order has one source
#: of truth. Precomputed for the same reason as the rest: `_render` walks a ladder
#: on every repaint, and the spinner repaints it eight times a second.
_DROP_LADDER_PARKED: tuple[str, ...] = _model_for_park(_DROP_LADDER)
_DROP_LADDER_QUIET_PARKED: tuple[str, ...] = _model_for_park(_DROP_LADDER_QUIET)
_DROP_LADDER_ESTIMATE_PARKED: tuple[str, ...] = _model_for_park(_DROP_LADDER_ESTIMATE)
_DROP_LADDER_QUIET_ESTIMATE_PARKED: tuple[str, ...] = _model_for_park(_DROP_LADDER_QUIET_ESTIMATE)


def drop_ladder(
    status: McpStatus, *, context_estimated: bool = False, parked: bool = False
) -> tuple[str, ...]:
    """Which reduction order this band uses, given its MCP state and its park.

    The mcp rung's place is earned by the ALARM, not by the segment. Unconditional
    last place meant a healthy `⊙ 2 MCP` outranked both the working directory and
    the full model label: at 40 cells the band read `◆ model › ⊙ 2 MCP` where the
    same terminal with no MCP configured showed `◆ test/model › ⌂ local-operator`.
    A healthy count is a nicety and a failed one is the only warning the band
    carries, so the rung moves rather than the segment being special-cased at the
    render site.

    ``context_estimated`` demotes the context rung for the same kind of reason —
    see :func:`_context_before_cwd`.

    ``parked`` swaps in the variant that takes the park rung OUT of the ladder and
    gives the model label the slot it vacated — see :func:`_model_for_park`. It is
    a PARAMETER rather than a fifth set of rungs in every variant because a park
    is a fact about this machine rather than about the band's contents, and
    because the four above stay the order every other caller (and the tests)
    already pins.
    """
    quiet = mcp_semantic(status) != "danger"
    if parked:
        if context_estimated:
            return _DROP_LADDER_QUIET_ESTIMATE_PARKED if quiet else _DROP_LADDER_ESTIMATE_PARKED
        return _DROP_LADDER_QUIET_PARKED if quiet else _DROP_LADDER_PARKED
    if context_estimated:
        return _DROP_LADDER_QUIET_ESTIMATE if quiet else _DROP_LADDER_ESTIMATE
    return _DROP_LADDER_QUIET if quiet else _DROP_LADDER


#: ``display.composer.<name>`` flag -> the drop-ladder id of the segment it
#: hides. The ids are the LADDER's names, not the keys': ``rate`` maps to
#: ``last-rate``, which names the READING (the last completed call's
#: throughput) rather than the label the segment used to carry, and ``model``
#: is the same id the parked ladder uses for the label. Do not "fix" a
#: spelling mismatch here — renaming a rung breaks the ladders built on it.
#:
#: Only the six BAND segments are listed. ``display.composer.band`` and
#: ``.chevron`` hide whole widgets and are applied by the app
#: (``OperatorApp._apply_composer_settings``), not through this set.
_COMPOSER_HIDES: tuple[tuple[str, str], ...] = (
    ("model", "model"),
    ("cwd", "cwd"),
    ("context", "context"),
    ("rate", "last-rate"),
    ("cost", "cost"),
    ("duration", "duration"),
)


def _composer_hidden_segments() -> frozenset[str]:
    """Ladder ids the user's ``display.composer.*`` flags force off this frame.

    One BOOL per segment, default True = the shipped band (the registry rows
    live in ``settings_io``; the prose in ``tui/settings.py``'s
    ``_DEFAULT_NOTES``). ``_render`` reads this ONCE per frame and unions it
    into each walk's starting ``dropped`` set, so a hidden segment paints on no
    rung and spends no width in the fit — absence, not a blank or a dash.

    A missing or unreadable config resolves to the defaults, whose True values
    mean an isolated capture or a bare test host paints the shipped band rather
    than an empty one. Imported function-locally: this module sits on the
    paint path and ``tui.settings`` pulls the config reader.
    """
    from local_operator.tui.settings import settings_get

    return frozenset(
        ladder_id
        for name, ladder_id in _COMPOSER_HIDES
        if not settings_get(f"display.composer.{name}", True)
    )


# Re-exported from `session.frontend_state`, which is import-light: a
# detached runtime renders the same `/context` rows and must not pull Textual
# to format a number (round 4, R2/U13). Kept importable from here because
# every existing caller in this package reads them from this module.
format_context_tokens = _format_context_tokens
format_window = _format_window


def format_context_usage(tokens: int, window: int) -> str:
    """Context usage as ``49.6%/1M``; ``12.4k/—`` when the window is unknown.

    A percentage needs a denominator. When the registry has no window for the
    model, showing a bare percentage would invent one, so the spend is reported
    against an explicit unknown instead.

    The em dash rather than ``?`` because it is already this UI's glyph for an
    absent value — unknown cost renders ``$—`` and a provider with no stored
    credential renders ``—``. Two spellings of "unknown" in one row would read
    as two different states.
    """
    return context_spelling(tokens, window, form="full")


#: Context sizes at which the reading changes colour, largest first. ABSOLUTE
#: token counts, because the cost they warn about is absolute: 300k tokens is
#: slow and expensive to re-send on every request whether the window is 1M or
#: 200k, and a purely proportional ramp would leave a big window looking calm
#: at exactly the size that hurts most. This mirrors the ladder omp shows for
#: the same reading.
#:
#: These are only half the rule — see :data:`CONTEXT_COLOR_WINDOW_BANDS` for
#: the proportional half, which is what makes the ramp reachable at all on the
#: 200k-and-under models that are most of the registry.
#:
#: The hues are the palette's existing semantics rather than new tokens, so
#: both themes get a legible ramp for free: `signal` (blue) is the neutral
#: reading, `label` (purple) marks a context worth noticing, and `danger`
#: (red) marks one at or past the point where compaction is due.
CONTEXT_COLOR_BANDS: tuple[tuple[int, str], ...] = (
    (500_000, "danger"),
    (200_000, "label"),
)

#: Fractions of the context window that warm the reading to the same rungs,
#: applied as a UNION with the absolute bands above (whichever is warmer wins).
#:
#: The absolute bands alone cannot do the segment's job, because 70% of the
#: registry's windowed models are 200k or smaller: on those the reading could
#: never leave the base colour, so it stayed calm blue at 100% full with
#: compaction already overdue (the trigger for a 200k window is 160k). Once
#: colour means "how full am I", a calm blue at 100% is not neutral, it is
#: wrong. The fractions are set just under and at the compaction trigger's own
#: default (``threshold_percent`` 0.80) so the warm rung appears while there is
#: still headroom and the top rung coincides with the pass becoming due.
CONTEXT_COLOR_WINDOW_BANDS: tuple[tuple[float, str], ...] = (
    (0.80, "danger"),
    (0.55, "label"),
)

#: Colour of a context reading below every band in :data:`CONTEXT_COLOR_BANDS`.
CONTEXT_COLOR_BASE = "signal"

#: Rungs warmest-first, so a union of two ladders can be resolved by rank.
_CONTEXT_COLOR_RANK: tuple[str, ...] = ("danger", "label", CONTEXT_COLOR_BASE)


def context_semantic_color(tokens: int, window: int = 0) -> str:
    """Semantic colour name for a context reading of ``tokens``.

    The warmer of two ladders wins: an ABSOLUTE token count
    (:data:`CONTEXT_COLOR_BANDS`) and a FRACTION of ``window``
    (:data:`CONTEXT_COLOR_WINDOW_BANDS`). Each guards a failure the other
    cannot see, which is why this is a union rather than a choice:

    - The absolute ladder is what makes a very large window legible. Re-sending
      300k tokens on every request is slow and expensive whether the window is
      1M or 200k, and a purely proportional ramp would leave a 1M session
      looking calm at exactly the size that costs the most per turn.
    - The proportional ladder is what makes a SMALL window legible, and without
      it the segment was inert on most models: at 200k and below the absolute
      rungs are unreachable, so the reading stayed blue through 100% full while
      compaction was already due.

    ``window <= 0`` (unknown) falls back to the absolute ladder alone, since a
    percentage needs a denominator — the same rule the reading's text follows.

    Strictly greater-than on both ladders, so a value sitting exactly on a
    boundary keeps the calmer colour and a number hovering there does not
    flicker between two hues.
    """
    color = CONTEXT_COLOR_BASE
    for threshold, candidate in CONTEXT_COLOR_BANDS:
        if tokens > threshold:
            color = candidate
            break
    if window > 0:
        for fraction, candidate in CONTEXT_COLOR_WINDOW_BANDS:
            if tokens > window * fraction:
                # Warmest wins: rank is warmest-first, so a lower index is warmer.
                if _CONTEXT_COLOR_RANK.index(candidate) < _CONTEXT_COLOR_RANK.index(color):
                    color = candidate
                break
    return color


#: The forms a context reading may be written in, widest first. Named rather
#: than inlined at each site because the band and the subagent rows show the
#: SAME child's reading four rows apart, and they were spelling it two ways —
#: `▦ 24.1%/200k` above `24%/200k`. Cost never had that problem because both
#: sides go through `format_cost` and differ only by a documented magnitude
#: rule; this gives the context reading the same treatment.
#:
#: * ``full``  — ``24.1%/200k``. What the band always shows.
#: * ``nodec`` — ``24%/200k``. Two cells cheaper, denominator kept, so two
#:   children on different windows stay comparable.
#: * ``short`` — ``24%``. Seven cells cheaper; the denominator is the half a
#:   reader can recover by opening the child's page.
#:
#: Only the rows reduce. The band has one segment and the cells to spell it
#: whole, so a band that shortened would be shortening for no reason.
CONTEXT_FORMS = ("full", "nodec", "short")


def context_spelling(tokens: int, window: int, *, form: str = "full") -> str:
    """One context reading in one of :data:`CONTEXT_FORMS`.

    Empty when there is nothing to report, so every caller's segment
    disappears on the same test. A percentage needs a denominator: with no
    window the spend is reported against an explicit unknown rather than
    against an invented one, and that is true of every form.

    A rounded ``0%`` over a non-zero reading is refused in all of them, for
    the reason a confident ``$0.0000`` over real spend is refused — a child
    holding three thousand tokens is not holding none.
    """
    if tokens <= 0:
        return ""
    if window <= 0:
        return (
            f"{format_context_tokens(tokens)}/—"
            if form != "short"
            else (format_context_tokens(tokens))
        )
    percent = tokens / window * 100
    if form == "short":
        return f"{percent:.0f}%" if percent >= 1 else "<1%"
    denominator = format_window(window)
    if form == "nodec":
        return f"{max(percent, 0.5):.0f}%/{denominator}"
    if percent < 0.05:
        return f"<0.1%/{denominator}"
    return f"{percent:.1f}%/{denominator}"


def format_cost(cost: float) -> str:
    """Compact dollar cost: ``$0.0021`` under a cent, ``$0.12`` above.

    The DIGITS come from :func:`local_operator.tui.costs.format_usd`, which is
    the one ladder every money surface shares; this wrapper only adapts the
    float the band's accounting holds. That indirection is the point: a change
    to the ladder (the ``<$0.0001`` spelling for a nonzero sub-half-micro-cent
    figure) must reach ``/analytics`` and ``/session`` by construction, not by
    three edits that can drift.
    """
    from local_operator.tui.costs import format_usd, micro_from_usd

    micro = micro_from_usd(cost)
    if micro is None:
        # Not a figure the ladder can take (``micro_from_usd``): print what the
        # accounting actually holds instead of raising mid-frame, which is this
        # module's contract and what the pre-ladder spelling did (review R1-7).
        return f"${cost:.2f}"
    return format_usd(micro)


def format_agents(count: int) -> str:
    """``1 agent`` / ``3 agents``; empty at zero (the segment disappears).

    Zero renders as nothing rather than "0 agents": a band that permanently
    reports the absence of background work is nine characters of noise, and
    the segment appearing is itself the signal.
    """
    if count <= 0:
        return ""
    # ICU plural via the catalogue (T2): en renders '1 agent' / '2 agents' byte
    # for byte with the pre-extraction f-string, and a wave changes the plural
    # categories where the language's rules say so rather than in a branch here.
    return _t(tui_status.agents(count=count))


def format_jobs(count: int) -> str:
    """``2 jobs`` — backgrounded shell work, empty at zero.

    Separate from the agent counter because they are different things an
    operator tracks: a subagent is delegated reasoning, a job is a process this
    session started and can outlive the turn. omp shows both, and collapsing
    them into one number would hide which kind is running.
    """
    if count <= 0:
        return ""
    # ICU plural via the catalogue (T2); see format_agents.
    return _t(tui_status.jobs(count=count))


def format_tunnel(parked: bool) -> str:
    """``remote access off`` while this machine's connector is parked, else ``""``.

    A state, not a count, so it has no zero form to render: the rung is inert
    until a park exists and then it is the same words for every reason (see
    :data:`TUNNEL_PARKED_TEXT`). A boolean rather than a reason string because
    the band does not render the reason — and because the one caller already
    knows the park from the state file, so passing a code here would invite a
    second reader of it.
    """
    return TUNNEL_PARKED_TEXT if parked else ""


@dataclass(frozen=True)
class McpStatus:
    """The facts the MCP segment renders from.

    Passed as ONE value rather than four ``update`` keywords: the band's
    update signature is already at ten segments, and the count is meaningless
    without knowing whether anything was configured — splitting them invites a
    caller to set one and leave the others stale.

    ``configured`` is how many servers the config asked for, ``connected`` how
    many are actually up right now, and ``failed`` whether any of them did not
    come up. All three are read LIVE from the manager; ``configured`` alone
    decides whether the segment carries a COUNT, and ``discovery_failed``
    (below) is the one state that renders without one.
    """

    configured: int = 0
    connected: int = 0
    failed: bool = False
    #: Discovery itself failed, so there is no server list to count. Distinct
    #: from ``configured == 0``, which means "this machine does not use MCP":
    #: here the machine HAS a config and it could not be read, and a segment
    #: hidden for the same reason as an unconfigured one would report a broken
    #: setup as an absent feature.
    discovery_failed: bool = False


def format_mcp(status: McpStatus) -> str:
    """``3 MCP`` — connected SERVERS, never pluralised; empty when unconfigured.

    The count is servers rather than tools because a server is the thing that
    can drop: "31 MCP" would tell an operator nothing about the github server
    having died, which is the event this segment exists to show. The tool total
    belongs in the startup toast, where there is room to say both.

    ``MCP`` stays singular the way ``2 jobs`` does not, because it is an
    initialism naming the protocol, not a count of a noun — the reference
    renders it that way and "3 MCPs" reads as three protocols.

    Zero CONFIGURED servers renders nothing: a permanent ``⊙ 0 MCP`` on a
    machine with no ``.mcp.json`` is seven cells asserting the absence of a
    feature the user never asked for. Zero CONNECTED with servers configured
    does render, because that is a real and interesting state.

    A DISCOVERY failure renders the bare initialism with no number. The config
    layer never produced a server list on that path, so every count would be a
    fiction — ``0 MCP`` in particular would claim the machine asked for nothing,
    which is the opposite of what happened. The toast that reports the failure
    dismisses itself after ten seconds; without this the band it leaves behind
    is indistinguishable from a machine with no MCP at all.
    """
    if status.discovery_failed:
        return "MCP"
    if status.configured <= 0:
        return ""
    return f"{status.connected} MCP"


def mcp_semantic(status: McpStatus) -> str:
    """Which semantic tint the ``⊙`` glyph carries.

    An ALARM OR NOTHING. Only the failure branch gets a colour of its own:
    `danger` when a configured server did not come up, and the band's neutral
    ramp otherwise. FAILURE WINS even when other servers connected — a partial
    outcome is the dangerous one, because a `⊙ 2 MCP` that looks fine on a
    machine where a third server died costs the user a turn wondering why the
    agent cannot reach that server's tools.

    The healthy rung used to be `success` #57c785. That is 5.08 dE2000 from the
    accent #38c96a — for scale, this file's own comments reject 3.06 as
    imperceptible, and this glyph is ONE cell. The band's single accent site is
    the running indicator, so a healthy count put a second, indistinguishable
    green ten cells from the spinner and "green means a turn is live" stopped
    being true. The neutral ramp says the same three things without spending the
    accent: `muted` once something is up, `dim` while nothing is (16.66 dE2000
    apart, and both are already band vocabulary).

    Public because the startup toast paints the same lamp: two surfaces deriving
    the same state independently is how they end up disagreeing, and a toast
    saying green while the band says red is worse than either alone.
    """
    if status.failed or status.discovery_failed:
        return "danger"
    if status.connected > 0:
        return "muted"
    return "dim"


def format_cwd(cwd: str, *, short: bool) -> str:
    """The working dir as ``~/rel/path``, or just its basename when ``short``.

    Home-relative beats absolute (the ``/Users/<name>`` prefix is the same on
    every row of every session) and beats the bare basename, which is
    ambiguous the moment two checkouts share a directory name — the basename
    is what the overflow ladder falls back to, not what it starts from.
    """
    if not cwd:
        return ""
    path = Path(cwd)
    if short:
        return path.name or cwd
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        # Outside the home tree (/tmp, /opt, a mounted volume): the absolute
        # path is already the shortest honest rendering.
        return str(path)


def format_model_label(label: str, *, short: bool, name: str = "") -> str:
    """A model's human name, or its selector when no name can be trusted.

    ``label`` is the selector the rest of the app identifies a model by
    (``anthropic/claude-opus-5``); ``name`` is the resolved ``ModelInfo.name``
    when the caller has one, and is what lets an aggregator id no registry row
    covers still read as ``MoonshotAI: Kimi K2``. Callers without it still get
    the curated name, which is every direct provider.

    Both the choice of name and the ``short`` narrowing are
    ``model/naming.py``'s: it refuses a name that two models answer to, so the
    23 cells of ``anthropic/claude-opus-5`` become the 13 of ``Claude Opus 5``
    without the band ever printing a string that fails to say which model is
    replying. Where it refuses, the selector comes back and ``short`` keeps only
    the last path segment — the behaviour this segment has always had, now
    reached only when a name would have been a guess.
    """
    if not label:
        return ""
    provider, _, model_id = label.partition("/")
    forms = model_label_forms(provider, model_id, name)
    return forms.compact if short else forms.full


def truncate_name(name: str, cells: int) -> str:
    """The session name cut to ``cells``, on a word boundary where one is close.

    ``truncate_cells`` alone is width-aware and word-blind, and the string it is
    handed here was cut on a word boundary ON PURPOSE one call earlier:
    ``provisional_title`` stops on a word "so it reads as a quotation rather than
    as a string that ran out of buffer", and re-cutting it mid-word throws that
    away — `The /resume picker shows (unnamed session) for…` came back as `The
    /resume picker shows (unnamed sessi…`.

    A word cut is only taken when it costs less than a third of the box, which is
    the same trade ``resume._condense`` makes for the picker's row labels (there
    stated as a fixed 12 characters against a fixed cap; here proportional,
    because this box is elastic and runs from 18 cells to 40). Past that the
    segment has stopped doing its one job: `Add todo…` in an 18-cell box tells two
    tiled sessions apart less well than `Add todo guardrai…` does, and half a box
    of blank is not a tidier cut, it is a smaller one.

    Trailing punctuation goes with the cut word for the same reason ``_condense``
    strips it: `(unnamed session),…` reads as a rendering fault.
    """
    if cells <= 0 or cell_len(name) <= cells:
        return name[:cells] if cells <= 0 else name
    cut = truncate_cells(name, cells)
    stem = cut[:-1] if cut.endswith("…") else cut
    spaced = stem.rsplit(" ", 1)[0].rstrip(" ,.;:") if " " in stem else ""
    if spaced and cell_len(spaced) * 3 >= cells * 2:
        return spaced + "…"
    return cut


@dataclass(frozen=True)
class SubagentBand:
    """The CHILD's readings, shown in place of the session's own.

    While the full-page subagent view is up, the band four rows under it was
    still describing the PARENT — its model, its context, its spend — over a
    frame whose entire subject is a different session. A child frequently runs
    a different model than its parent (``run_subagent`` takes a ``model_spec``
    override), so that was not merely redundant, it was wrong.

    An OVERLAY rather than a save-and-restore of the band's own fields,
    because the parent does not stop while the page is open: its turn keeps
    ending, and every ``on_turn_ended`` writes a fresh cost and context into
    those fields. Saving them on the way in would hand back a snapshot that
    went stale in the reader's hand. Shadowed, the parent's numbers stay live
    underneath and are revealed intact the moment the overlay is dropped.

    Every field is OMITTABLE and empty means omitted, never zero: a child that
    has reported no usage has no context reading and no spend, and the band's
    own segments already disappear on exactly those emptiness tests. Printing
    the parent's figure in a child's frame is the one thing this class exists
    to prevent, so there is no field here that can fall back to it.
    """

    #: Never empty in practice: a child with no recorded model of its own is
    #: running the parent's, so the caller resolves that before constructing
    #: this. The band keeps the model segment down every rung of the ladder,
    #: and "which model is replying" has an answer here even when nothing else
    #: does — with ONE exception, which is the narrow end of an overlay. Below
    #: the last aligned rung the irreducible row carries `◍ <name>` alone
    #: (:meth:`StatusLine._render`), because a child's model with no owner
    #: beside it reads as the SESSION's model and misattributes the one fact
    #: this class exists to keep straight. The name is the segment that never
    #: drops; the model yields to it, and only there.
    model_label: str = ""
    #: The pin the child's launch resolved, when one did (``""`` = no pin, or a
    #: consumer that predates the field). While it disagrees with
    #: ``model_label`` the model segment renders the pin-integrity badge
    #: (``jobs.model_fallback_badge``) instead of the resolved display name —
    #: the ONE surface change that makes a silent substitution visible when
    #: the operator drills into the child.
    requested_model_label: str = ""
    #: The child's own name, which REPLACES the parent's running-agent counter
    #: while the overlay is up. Without it the band interleaves three owners
    #: with no mark — the model, context, cost and duration are the child's,
    #: the cwd and MCP are shared, and the parent's `◍ 2 agents` sat between
    #: them. Naming the child at the head of the right-hand group makes
    #: everything after it belong to one session, and the count it displaces
    #: is redundant to a reader who is already inside one of those agents and
    #: has the whole list four rows below.
    label: str = ""
    context_tokens: int = 0
    context_window: int = 0
    #: Already formatted, because the vocabulary for "billed but unpriceable"
    #: (``$—``) belongs to the caller that knows the difference between a
    #: child that spent nothing and one nobody can price.
    cost: str = ""
    #: The child's own age. ``None`` leaves the segment off rather than
    #: reporting the parent's cumulative active time under a child's title.
    duration: float | None = None
    #: The child's own effort tier ("lo"/"med"/"hi"), recorded at launch on
    #: ``AsyncJob.effort``. This exists because the child's MODEL is the one
    #: thing the overlay exists to change, and a child launched with a
    #: ``model_spec`` override runs a DIFFERENT model than the parent — for
    #: which the parent's level is not merely stale but may name a rung that
    #: model's ladder does not contain. ``_shown_effort`` used to blank the
    #: segment entirely in that case (nothing beats a wrong number), but we now
    #: KNOW the child's tier, so it can be named honestly beside its own model.
    #: ``""`` = not recorded, and the segment falls back to the parent's level
    #: only when the child inherited the parent's model (see ``_shown_effort``).
    effort: str = ""
    #: Whether the COMPOSER currently addresses this child (docs/SUBAGENT_COMPOSER.md
    #: §4). While it does, the model and effort cells carry the ``⇢`` prefix:
    #: the band sits directly under a composer whose Enter now goes to the
    #: child, so these two cells — the ones ``/model`` and ``/effort`` change —
    #: must never read as the parent's. The other segments (name, context,
    #: spend) are unprefixed: they were already the child's before the composer
    #: could reach it, and the name segment is what tells the reader whose page
    #: this is.
    addressed: bool = False


#: The "addressed" mark on the model/effort cells of a child the composer
#: targets. A rightwards dashed arrow: "a change here goes THERE", and visually
#: distinct from both the fallback badge's solid ``→`` and the chevron spine.
ADDRESSED_MARKER = "⇢"


class StatusLine:
    """Draws status segments into the bottom status band widget.

    Owns no layout row: the band widget (a ``Static`` docked at the bottom of
    the input dock) is repainted through :meth:`refresh`. Call :meth:`update`
    whenever a segment changes; call :meth:`refresh` after resizes so the
    overflow ladder follows the new width (one width model:
    ``rich.cells.cell_len``).

    Every :meth:`update` parameter is optional and ``None`` means "leave this
    segment unchanged" — callers assemble partial updates from whatever the
    event they are handling actually knows.
    """

    #: Whether the approvals alarm paints its mode word (``! auto``) or the bare
    #: glyph. Declared on the class, not only in ``__init__``, because the render
    #: path reads it and some callers build a band without running the
    #: constructor (``StatusLine.__new__`` in the fork-band tests, which render
    #: a band with just the fields they need). A per-instance flip in
    #: ``_render`` shadows this default; it never mutates the class.
    _alarm_with_word: bool = True

    def __init__(self, dock: Static, *, clock: Callable[[], float] = time.monotonic) -> None:
        # A `Static`, not a bare `Widget`: the band is repainted by handing
        # it a rich renderable, which only content widgets accept.
        self._dock = dock
        # Injected so duration is testable without sleeping. Monotonic, not
        # wall clock: a duration that jumps when the system clock is adjusted
        # is worse than no duration.
        self._clock = clock
        self._model_label: str = ""
        # The resolved ``ModelInfo.name`` for the selector above, "" when the
        # host could not supply one. Kept beside the selector rather than
        # replacing it because the selector is still what the segment falls back
        # to, and because a caller that knows neither (the boot frame, before a
        # session exists) must not have to invent one.
        self._model_name: str = ""
        self._effort: str = ""
        #: The fast-mode word (``"fast"``) or "" when the dial is off or the
        #: route sells no fast tier. Same plain-string shape as ``_effort``: the
        #: band never reaches into the session, so the source of truth stays the
        #: session's own spec and the app pushes the reading through ``update``.
        self._fast: str = ""
        #: The temporary-chat word, or "" for an ordinary chat. Pushed by the app.
        self._temporary: str = ""
        #: True only in the last minutes before deletion (see the segment).
        self._temporary_alarm = False
        # The localized word, or "" when this session is not occupying Saver.
        # Off paints NOTHING (design round 1, D1): the reserved-five-cells
        # version this replaced painted a dim glyph with an empty value in every
        # band for every user, so presence stopped carrying information — and
        # the reservation bought one 7-cell shift at a command the user typed, at
        # the cost of a permanent hole. Every other segment in this band is
        # gated on a non-empty reading; this is the one that was not.
        self._saver: str = ""
        # session (U2), "" when unattached — the band's two static-identity
        # segments. Held as plain strings the app pushes through `update`, the
        # same shape as `effort`: the band never reaches into the session, so
        # the source of truth stays `Session.active_agent`/`active_team_name`.
        self._agent_profile: str = ""
        self._team: str = ""
        self._cwd: str = ""
        self._context_tokens: int = 0
        # Provenance of the reading above: True while it is the host's LOCAL
        # estimate of what is already loaded, False once a provider's exact
        # prompt_tokens has replaced it. Lives here rather than on the app
        # because both readers need it — the app for precedence, the band for
        # how hard to fight to keep the segment on screen.
        self._context_is_estimate: bool = False
        self._context_window: int = 0
        self._subagents: int = 0
        self._jobs: int = 0
        self._streaming: bool = False
        #: The completion gate is running its post-answer verification: the
        #: run is still live, but the band says WHAT it is doing ("verifying")
        #: rather than the generic "working". Set by the app when a gate
        #: injection lands (`OperatorApp._note_verification_marker`) and cleared
        #: when a real prompt arrives or the turn retires.
        self._verifying: bool = False
        self._cost: str = ""
        self._last_rate: str = ""
        self._conversation_name: str = ""
        #: The operator's status-command line (``tui/status_command.py``),
        #: already sanitised and capped. Empty means no segment.
        self._custom: str = ""
        #: The reading is the last GOOD line, held through a failing run.
        self._custom_stale: bool = False
        # True while this session is a FORK still wearing the title it inherited
        # from its parent. Only the terminal title reads it, and it is pushed by
        # the app rather than read off the session for the same reason every
        # other segment is: the band never reaches into a session.
        self._forked: bool = False
        # True while a `/fork` is armed and waiting for a turn boundary. The
        # request is acknowledged once and then scrolls away, so without a
        # standing indicator a fork requested during a ten-minute tool run
        # leaves nothing on screen saying it is still coming — and it arrives as
        # a window opening minutes later with no visible cause.
        self._fork_pending: bool = False
        self._mcp: McpStatus = McpStatus()
        #: True while this machine's tunnel connector is parked: remote access is
        #: off and a person is the only thing that can restore it. Pushed by the
        #: app from the same local read the notice uses (`_poll_tunnel_park`), for
        #: the same reason every other segment is pushed rather than read off the
        #: session: the band never reaches into the world.
        self._tunnel_parked: bool = False
        #: Radient Guard's badge text ("" = no segment); the app owns the read
        #: (`OperatorApp._poll_guard`), the band only paints it.
        self._guard_badge: str = ""
        # Which segments the drop ladder shed on the LAST render. Every segment
        # is dropped until something has been rendered, which is the honest
        # starting state: nothing has been shown yet.
        self._dropped: frozenset[str] = frozenset(_DROP_LADDER)
        # True while the tool-approval gate is disarmed — by the prompt's "allow
        # all", by `/approvals auto`, or by a saved default adopted at boot: a
        # session-wide mode with no persistent indicator is how a disarmed gate
        # gets forgotten about.
        self._approvals_auto: bool = False
        # Flipped per render when the wider alarm costs the name its floor (see
        # ``_render``); the class default above covers constructor-less bands.
        self._alarm_with_word = True
        # True while the turn is parked on something the USER owes (currently
        # the tool-approval prompt). Only the terminal title reads it; see
        # :meth:`set_attention` for why it is not inferred from `_streaming`.
        self._attention: bool = False
        #: Whether the last SETTLED turn ended in an error. Turn-scoped: set by
        #: `_finalize_turn` on the error branch and cleared when the next turn
        #: opens, so the title never carries a cross into work that is running.
        self._failed: bool = False
        # And whether that mode is the SAVED default rather than this session's
        # choice. Two different promises — "until I close this window" and
        # "every window from now on" — and the alarm is the only place a user
        # sees either without running a command.
        self._approvals_always: bool = False
        # Cumulative ACTIVE processing time: the sum of turn durations, not
        # wall clock since launch. A session left open over lunch has not
        # been working for two hours, and reporting that it has makes the
        # number useless for judging what a task actually cost.
        self._active_seconds: float = 0.0
        self._turn_started_at: float | None = None
        self._spinner_index: int = 0
        #: True while a runtime is being started for a cold viewer; see
        #: :meth:`set_starting`.
        self._starting: bool = False
        #: True while a sidebar source is RE-dialling an owner it lost, which is
        #: the one state in this family that occupies the connection segment
        #: instead of the segment ladder. Animated for the same reason
        #: ``_starting`` is: see :meth:`set_connecting`.
        self._connecting: bool = False
        #: Whether the connection segment's sentence is an INSTRUCTION rather than
        #: a verdict, and therefore takes `muted` instead of `danger`. The third
        #: register the segment needs: `danger` says "something is wrong with the
        #: connection", and a red sentence telling the operator to answer the
        #: question above the band reads as "something is wrong with this
        #: question" — beside a card whose own highlight is the accent green
        #: (design round 2, D7). Set with the same string it qualifies.
        self._connection_muted: bool = False
        #: The band's segments come from a conversation's STORED state rather
        #: than a bound owner — see :meth:`set_last_known`.
        self._last_known: bool = False
        self._spinner_timer = None
        #: Interval the live timer was created with; a focus change compares
        #: against it to decide whether the timer must be replaced.
        self._spinner_rate: float = _SPINNER_INTERVAL_S
        #: The child's readings, shadowing the session's own while the
        #: full-page subagent view is up. ``None`` is the ordinary band.
        self._subagent: SubagentBand | None = None
        #: The window/tab title, driven from the band rather than from the app
        #: because the band is ALREADY the one object that knows all three
        #: inputs — the conversation name, whether a turn is streaming, and
        #: which spinner frame is current. Wiring the title from the app would
        #: mean a second subscription to the same three facts, and the failure
        #: mode of two subscriptions is the one this feature is about: a title
        #: still spinning after the band has gone idle. ``None`` until the app
        #: attaches one, which keeps the band usable by the lightweight test
        #: hosts that have no terminal to write to.
        self._title: TerminalTitle | None = None
        #: The Herdr Agents-panel reporter, driven from the same place as the
        #: title and for the same reason: the band is the one object that
        #: already coalesces ``streaming`` and ``attention`` into ONE external
        #: run state, and a second derivation is a second thing to disagree.
        #: ``None`` outside Herdr (the common case) and for every test host.
        self._herdr: HerdrReporter | None = None

    def set_herdr_reporter(self, reporter: HerdrReporter | None) -> None:
        """Attach (or detach) the Herdr reporter and report the current state once.

        Mirrors :meth:`set_terminal_title`. The immediate sync is what emits
        the INITIAL report: the reporter itself sends nothing on construction,
        so the first thing Herdr hears is the band's actual state — ``idle``
        at a prompt, but ``working`` if the app attached it mid-turn (a
        ``/resume`` that adopts a session whose turn is already running).

        The state provider handed over with it is the reporter's heartbeat
        source (see ``herdr/reporter.py``, "WHY A HEARTBEAT"): it re-asserts
        the row every 30 s, which is how a row Herdr lost to a server restart
        comes back without waiting for the next transition. It reads the SAME
        derivation the sync below pushes, so the heartbeat is a re-assertion
        and not a second opinion — and it is called off the event loop, which
        two attribute reads are safe for.
        """
        self._herdr = reporter
        if reporter is not None:
            reporter.set_state_provider(lambda: state_from_title(self._title_state()))
        self._sync_terminal_title()

    def set_terminal_title(self, title: TerminalTitle | None) -> None:
        """Attach (or detach) the window-title writer and paint it once.

        Called by the app once the driver exists. The immediate sync matters:
        the band is constructed and updated with the model and cwd BEFORE the
        session is awaited, so without it the title would stay blank for the
        whole of a slow boot — which is exactly when a user is most likely to
        be looking at a sidebar full of starting sessions.
        """
        self._title = title
        self._sync_terminal_title()

    def _title_state(self) -> TitleState:
        """The run state the title should show.

        Only ``working``/``idle`` are derivable here. ``attention`` is the app's
        to declare (it owns the approval prompt) and is applied by
        :meth:`set_attention` rather than inferred, because the band has no way
        to distinguish "streaming, working" from "streaming, parked on a
        question" — the session is streaming in both. ``failed`` is the app's for
        the same reason: only the turn's outcome says so, and the band sees only
        that streaming stopped.

        ORDER IS PRECEDENCE. A live turn outranks a previous failure, so
        ``streaming`` is tested before ``failed``: the mark describes the last
        SETTLED outcome and must not sit on a session that is working again.
        ``attention`` outranks both — a turn parked on the user is the only
        state that asks for something.
        """
        if self._attention:
            return "attention"
        if self._streaming:
            return "working"
        return "failed" if self._failed else "idle"

    def set_starting(self, starting: bool) -> None:
        """Show "starting…" while a runtime is being brought up for this viewer.

        The one visible consequence of the viewer model. The runtime is a
        separate process the TUI engages as soon as it adopts a session (and
        again on the first keystroke if that engage failed), so between boot
        and the runtime being ready there is a real interval — a second or
        two with a full MCP roster — during which the band would otherwise
        show only what a cold viewer can read off disk.

        Deliberately the SAME glyph the working indicator uses
        (:data:`_SPINNER_FRAMES`) rather than a second animation vocabulary:
        both mean "the session is busy with something you are waiting for", and
        the caption is what distinguishes them.
        """
        if self._starting == starting:
            return
        self._starting = starting
        self._sync_spinner_timer()
        self.refresh()

    def set_connecting(self, connecting: bool) -> None:
        """Animate the connection segment while a lost owner is being re-dialled.

        The SAME glyph and cadence as :meth:`set_starting` and the working
        indicator, for the reason that method's docstring already gives: all
        three mean "busy with something you are waiting for", and the caption is
        what distinguishes them. A reconnect in flight is exactly that, and was
        the one member of the family rendering without the glyph.

        WHY IT IS NOT `set_starting(True)`. That flag renders its own
        ``starting…`` rung in the segment ladder, which alongside the connection
        segment's own caption would put two captions on one fact
        (``Saved · Connecting… · ⠙ starting…``). The connection segment carries
        the glyph itself instead, reusing the existing frames and the existing
        timer rather than introducing a second animation vocabulary.

        WHY IT MATTERS HERE AND DID NOT BEFORE. Until the reconnect retry landed,
        ``Saved · Connecting…`` was a sub-frame flicker — measured at 1 sample in
        6 at 20 Hz on a healthy switch. The retry turns it into a ~12.75 s dwell,
        and a design round measured six frames spanning t=0.5 s to t=12.0 s
        hashing to ONE byte-identical file: seven attempts behind a surface that
        acknowledged none of them, which reads as a hang rather than as work.
        """
        if self._connecting == connecting:
            return
        self._connecting = connecting
        self._sync_spinner_timer()
        self.refresh()

    def set_last_known(self, last_known: bool) -> None:
        """Paint the ordinary segment row from STORED facts, marked as last-known.

        WHY (TUI-FINALITY-DESIGN D2). A saved conversation's first frame used to
        replace the whole row with ``Saved excerpt · Connecting…`` and withhold
        model, effort, cwd, context, cost and title until the owner bound —
        then swap the row for the ladder in one step, re-laying out every
        segment and re-truncating the title for data that had not changed.
        Those facts are durable (the journal's frontend checkpoint, or the last
        bound frame) and the app can paint them at first frame; what it cannot
        do is vouch that they are still CURRENT before the bind.

        So while this flag is up the ordinary ladder row is drawn, with every
        value in the band's dim ink (the "last-known" treatment), and the
        connection sentence rides the working-indicator slot after cwd — the
        slot ``starting…`` already occupies — instead of taking the row over.
        The bind clears the flag: only the ink and that one slot change, and a
        value moves only when the live state actually differs (a real update).
        Live authority — streaming, approval, running children — is never
        derived from the stored row (the app passes none in), so nothing here
        can show a stale "working" before the bind.
        """
        if self._last_known == last_known:
            return
        self._last_known = last_known
        self._sync_spinner_timer()
        self.refresh()

    def set_attention(self, attention: bool) -> None:
        """Whether the turn is parked on something the USER owes.

        Currently the tool-approval prompt. Kept separate from ``streaming``
        because it outranks it: a turn waiting on an approval is technically
        streaming, and a session that shows a spinner while it is actually
        blocked on the user is precisely the session the user never comes back
        to. The band itself does not change — the transcript's approval card
        is unmissable once you are looking at it, and the whole point of the
        title is the case where you are not.
        """
        if attention == self._attention:
            return
        self._attention = attention
        self._sync_terminal_title()

    def set_failed(self, failed: bool) -> None:
        """Whether the last settled turn ended in an ERROR.

        Only the title changes, exactly as :meth:`set_attention` only changes
        the title: a user looking AT this session already has the error notice
        in the transcript, and the surface this is for is the one where they are
        looking at five session labels at once and cannot tell which finished
        badly. Cleared by the next turn opening \u2014 see :meth:`_title_state` for
        why a live turn outranks the mark.

        USE ``update(failed=..., streaming=...)`` INSTEAD when the band's run
        state is changing in the same breath. This setter emits its own title
        write, so pairing it with a separate ``update`` leaves a window in which
        the title carries one fact without the other \u2014 a turn that FAILED
        rendering as ``lo \u203a`` (\"finished cleanly\") before ``lo \u2717`` (review
        D6/U8). This method is for the cases where nothing else moves: clearing
        the mark on a new turn, and on a teardown that throws a turn away.
        """
        if failed == self._failed:
            return
        self._failed = failed
        self._sync_terminal_title()

    def _sync_terminal_title(self) -> None:
        """Push the band's current name/state/frame at the title writer.

        Cheap to call from anywhere: every setter on ``TerminalTitle``
        early-returns on an unchanged value, and the writer coalesces on the
        rendered string, so a redundant sync costs three comparisons and
        writes nothing.
        """
        # BEFORE the title's own early-return, deliberately. The title is
        # gated by `LOCAL_OPERATOR_NO_TERMINAL_TITLE` / `display.terminal_title`
        # and is never attached headless; the Herdr row must not go silent
        # because a user turned off a different feature. The state is the
        # title's derivation either way — only the sink differs.
        herdr = self._herdr
        if herdr is not None:
            herdr.report(state_from_title(self._title_state()))
        title = self._title
        if title is None:
            return
        # The SUBAGENT's name wins while its page is up, matching the band
        # beneath it: everything on screen is the child's, and a title naming
        # the parent would be the one contradicting label in the frame.
        label = self._subagent.label if self._subagent is not None else self._conversation_name
        # No name in that slot falls back to the working directory. That used to
        # be every session for its first minute or two, when the only name came
        # from a detached model call made off the first substantive prompt. It
        # no longer is: `OperatorApp._show_provisional_name` paints an excerpt of
        # the opener in the SAME frame as the submit, with no provider call at
        # all. What still reaches the directory is a conversation nobody has
        # prompted yet — boot, `/new`, or a resume, since `ConversationName` is
        # never journalled — and one whose opener had no topic to quote ("hi",
        # "thanks"), which `naming.is_low_signal` refuses to label. A sidebar row
        # reading `lo ›` five times over is the exact failure this feature exists
        # to fix, and the directory is what the user opened the session for.
        resolved = label or cwd_label(self._cwd)
        # A FORK that has not named itself gets the tag in its LEFTMOST cells.
        # Its `conversation_name` is empty by design, so the label resolved
        # above is either an excerpt of the PARENT's opening message (the fork
        # replays the parent's history) or the working directory — which makes
        # the fork's sidebar row read identically to the parent's, on the one
        # surface a user scans to find the window that just opened.
        #
        # The same `[fork]` vocabulary as the /resume picker, deliberately: one
        # mark, two surfaces, per this module's own "the glyph vocabulary is the
        # band's, not a second one" rule. And a PREFIX because of this module's
        # width argument — a cmux sidebar shows ~24 cells, so state that is not
        # in the leftmost cells is the first thing lost. It costs 7 of those 24,
        # which is real and worth it: "which of these two identical rows is the
        # fork" is unanswerable without it, and the truncated title alone
        # answers nothing.
        #
        # Never applied to a SUBAGENT label: that names a child, not this
        # conversation, so tagging it would attribute the fork to the wrong
        # thing.
        if self._forked and self._subagent is None:
            resolved = f"{FORK_TITLE_PREFIX}{resolved}" if resolved else FORK_TITLE_PREFIX.strip()
        title.set_label(resolved)
        title.set_state(self._title_state())
        title.set_frame(self._spinner_index)

    @property
    def context_tokens(self) -> int:
        """Tokens currently attributed to the context segment.

        Read by the boot-time estimator, which must not overwrite a provider's
        exact ``prompt_tokens`` if a turn beat it to the finish.
        """
        return self._context_tokens

    @property
    def context_is_estimate(self) -> bool:
        """Whether :attr:`context_tokens` is a local estimate, not the wire."""
        return self._context_is_estimate

    def set_subagent(self, band: SubagentBand | None) -> None:
        """Describe a CHILD session instead of this one, or stop (``None``).

        Idempotent and cheap enough to call from the 1 Hz refresh that keeps
        the open page live: an unchanged overlay repaints nothing.
        """
        if band == self._subagent:
            return
        self._subagent = band
        self.refresh()

    # -- segment setters ----------------------------------------------------
    def update(
        self,
        *,
        connection: str | None = None,
        connection_muted: bool | None = None,
        model_label: str | None = None,
        model_name: str | None = None,
        effort: str | None = None,
        fast: str | None = None,
        saver: str | None = None,
        temporary: str | None = None,
        temporary_alarm: bool | None = None,
        agent_profile: str | None = None,
        team: str | None = None,
        cwd: str | None = None,
        context_tokens: int | None = None,
        context_is_estimate: bool | None = None,
        context_window: int | None = None,
        subagents: int | None = None,
        jobs: int | None = None,
        streaming: bool | None = None,
        verifying: bool | None = None,
        failed: bool | None = None,
        cost: str | None = None,
        last_rate: str | None = None,
        conversation_name: str | None = None,
        forked: bool | None = None,
        fork_pending: bool | None = None,
        mcp: McpStatus | None = None,
        tunnel_parked: bool | None = None,
        guard_badge: str | None = None,
        approvals_auto: bool | None = None,
        approvals_always: bool | None = None,
        custom: str | None = None,
        custom_stale: bool | None = None,
    ) -> None:
        """Update any subset of segments and repaint the band."""
        # "" is meaningful (clear the segment: the command failed, printed
        # nothing, or was unset), so None stays leave-alone as for every other
        # segment.
        if custom is not None:
            self._custom = custom
        if custom_stale is not None:
            self._custom_stale = custom_stale
        if connection is not None:
            self._connection = connection
        if connection_muted is not None:
            self._connection_muted = connection_muted
        if model_label is not None:
            self._model_label = model_label
        if model_name is not None:
            self._model_name = model_name
        if effort is not None:
            self._effort = effort
        if fast is not None:
            self._fast = fast
        if saver is not None:
            self._saver = saver
        if temporary is not None:
            self._temporary = temporary
        if temporary_alarm is not None:
            self._temporary_alarm = temporary_alarm
        # "" is a MEANINGFUL value here (detach), so these follow the same
        # None-means-leave-alone contract as every other segment: the app passes
        # "" to clear the segment on /agent clear or team detach, and None to
        # leave it untouched on an unrelated update.
        if agent_profile is not None:
            self._agent_profile = agent_profile
        if team is not None:
            self._team = team
        if cwd is not None:
            self._cwd = cwd
        if context_tokens is not None:
            self._context_tokens = context_tokens
        if context_is_estimate is not None:
            self._context_is_estimate = context_is_estimate
        if context_window is not None:
            self._context_window = context_window
        if subagents is not None:
            self._subagents = subagents
        if jobs is not None:
            self._jobs = jobs
        if mcp is not None:
            self._mcp = mcp
        if tunnel_parked is not None:
            self._tunnel_parked = tunnel_parked
        if guard_badge is not None:
            self._guard_badge = guard_badge
        if approvals_auto is not None:
            self._approvals_auto = approvals_auto
        if approvals_always is not None:
            self._approvals_always = approvals_always
        if cost is not None:
            self._cost = cost
        if last_rate is not None:
            # The FORMATTED value (``41 tok/s``), or the empty string for "the last
            # call measured no window". Never ``—``: see the segment's rung.
            self._last_rate = last_rate
        if conversation_name is not None:
            self._conversation_name = conversation_name
        if forked is not None:
            self._forked = forked
        if fork_pending is not None:
            self._fork_pending = fork_pending
        # ASSIGNED BEFORE the streaming flag, and that is what makes the pair
        # ATOMIC rather than merely ordered. Both facts land in the object
        # first, and the single `refresh()` below performs the ONE title write
        # that reads them — so there is no interleaving in which the title can
        # be seen carrying one without the other.
        #
        # This exists because sequencing two SETTER calls was not enough. The
        # turn worker's `finally` writes the band idle directly, a separate and
        # earlier write than `_finalize_turn`'s, so a failed turn emitted
        # `lo › name` ("finished cleanly") and only then `lo ✗ name`. It was
        # won by a race rather than structurally ordered: measured at ~0.5-1ms
        # on an idle app but 43.5ms with 300 queued messages and 781ms at 1500
        # queued blocks — well inside a rendered frame (review D6/U8). Passing
        # both to one `update` is what removes the window instead of narrowing
        # it.
        #
        # `None` means LEAVE ALONE, the same contract every other segment here
        # keeps — which is how a caller that does not KNOW the outcome (a
        # follower's worker, whose `prompt()` returned mid-turn) says so,
        # rather than asserting a clean finish it cannot vouch for.
        if failed is not None:
            self._failed = failed
        if verifying is not None and verifying != self._verifying:
            self._verifying = verifying
        if streaming is not None and streaming != self._streaming:
            self._streaming = streaming
            self._mark_turn_boundary(streaming)
            self._sync_spinner_timer()
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the band content, truncated to the dock's inner width.

        ``layout=False`` because the band's box is fixed by the sheet
        (``#status-band { height: 2 }``) and docked, so its content can never
        move anything: whatever the ladder sheds, the row count is two. The
        default reflows the WHOLE screen, and this runs on the 12.5 Hz spinner
        for the whole of every turn. A/B in one process, 161-block transcript,
        turn running, three-second idle windows: 9.6% of a core with the
        default against 7.2% with this, and 7.4% against 5.2% on a second run
        — about a quarter of the turn's idle burn, to animate one glyph.
        """
        width = max(self._dock.size.width, 10)
        self._dock.update(self._render(width), layout=False)
        # The window title rides the band's repaint rather than having its own
        # hook on each of the seven call sites that change a title input
        # (`update`, `set_subagent`, the spinner tick, …). One hook cannot be
        # forgotten by the eighth, and the two indicators are then updated by
        # construction on the same frame — the band saying "idle" while the tab
        # still spins is the specific incoherence this feature would otherwise
        # introduce. It is free when nothing changed: the writer coalesces on
        # the rendered string, so the 12.5 Hz spinner is the only thing here
        # that reaches the terminal, and only while a turn is live.
        self._sync_terminal_title()

    def is_showing(self, segment: str) -> bool:
        """Whether ``segment`` survived the drop ladder on the last render.

        Exists because "the band said it" is not the same claim as "the band was
        told it": at ordinary widths the ladder sheds segments, and a caller that
        treats the band as its only receipt has to know when the band could not
        deliver one. Reads the last render rather than re-measuring, so the
        answer is about the row the user is looking at.
        """
        return segment not in self._dropped

    def dispose(self) -> None:
        """Stop the spinner timer (idempotent).

        Deliberately does NOT stop the terminal title: the band borrows the
        writer, the app owns it. Restoring the terminal's own title is part of
        handing the terminal back, which is the app's job and has to happen
        exactly once even on the paths that never built a band (a boot that
        failed before ``on_mount`` finished).
        """
        self._stop_spinner()

    # -- duration ------------------------------------------------------------
    def seed_duration(
        self,
        *,
        active_seconds: float,
        activity_started_at: float | None,
        now_epoch: float | None = None,
    ) -> None:
        """Install session-owned active time without restarting it at attach.

        The state contract carries wall-clock epoch for the in-flight edge; this
        widget keeps monotonic time internally, so convert only the elapsed age
        and let subsequent ticks remain immune to system-clock adjustments.
        """
        self._active_seconds = max(0.0, float(active_seconds))
        if activity_started_at is None:
            self._turn_started_at = None
        else:
            age = max(
                0.0,
                float(now_epoch if now_epoch is not None else time.time()) - activity_started_at,
            )
            self._turn_started_at = self._clock() - age
        self.refresh()

    def _mark_turn_boundary(self, streaming: bool) -> None:
        """Start or bank the active-time clock on a streaming transition.

        Only called on an actual change (``update`` guards it), so a
        redundant ``streaming=False`` from the prompt worker's ``finally``
        cannot bank the same interval twice.
        """
        if streaming:
            self._turn_started_at = self._clock()
            # A new turn's first working frame is frame 0, by contract on both
            # the band and the title. Without resetting here the spinner resumed
            # from whichever frame the last turn happened to stop on, and the
            # title tests' "starts from the top" claim was true only for the
            # pure state holder and false for the real wiring through the band.
            self._spinner_index = 0
        elif self._turn_started_at is not None:
            self._active_seconds += self._clock() - self._turn_started_at
            self._turn_started_at = None

    def _elapsed(self) -> float:
        """Banked active time plus the turn in flight, so the segment ticks
        live off the spinner's repaint rather than needing its own timer.

        Under a subagent overlay this is the CHILD's age instead — wall clock
        since it was launched, which is the only duration a child has. The
        parent's banked active time is not a fact about the child and would be
        a bigger number than its whole life on a frame titled with its name.
        """
        if self._subagent is not None:
            return self._subagent.duration or 0.0
        if self._turn_started_at is None:
            return self._active_seconds
        return self._active_seconds + (self._clock() - self._turn_started_at)

    # -- overlay ---------------------------------------------------------------
    # Five segments answer from the overlay when one is set, and the rest are
    # left alone deliberately: cwd, MCP and the approval alarm describe the
    # HOST, which the child shares — it runs in the same directory, on the
    # parent's live MCP surface, under the same approval policy. Re-pointing
    # those would say something changed when nothing did. The counters (agents,
    # jobs) are the parent's ledger, and that ledger is what the page is a
    # window onto.
    #
    # EFFORT used to be in that host list and did not belong there: it is a
    # property of the MODEL, which is the one thing this overlay exists because
    # the child can change. The parent's level beside the child's model name was
    # not merely stale — a child on another family's model can be shown a level
    # that model's ladder does not contain.
    def _shown_effort(self) -> str:
        """The effort level for whichever model the band is describing.

        The overlay now carries the child's OWN tier (``SubagentBand.effort``,
        from ``AsyncJob.effort`` recorded at launch), and it wins whenever it is
        set: the tier is a launch fact true of any model the child runs, so it
        is the honest reading even for a different-model child — which is the
        case that used to show nothing.

        Only when the overlay carries no tier does the old inherit-if-same-model
        rule apply: a child built on the parent's spec IS running the parent's
        level (the spec is copied whole, effort included), so blanking that
        would hide a true reading on the common path; a DIFFERENT model with no
        recorded tier still gets nothing rather than a level its ladder may not
        contain, which is the only honest thing the band can say about a ladder
        it cannot see.
        """
        if self._subagent is not None:
            # The overlay's OWN tier wins when it carries one: it was recorded
            # at the child's launch and is true regardless of which model the
            # child runs, so it is the honest reading even on a different-model
            # child — the case that previously showed nothing at all.
            if self._subagent.effort:
                return self._addressed(self._subagent.effort)
            # No recorded tier: fall back to the parent's level ONLY when the
            # child inherited the parent's model (the spec is copied whole,
            # effort included). A different model with no recorded tier still
            # gets nothing rather than a level its ladder may not contain.
            if self._subagent.model_label == self._model_label:
                return self._addressed(self._effort)
            return ""
        return self._effort

    def _addressed(self, text: str) -> str:
        """Prefix a model/effort cell with the ``⇢`` mark while the composer
        addresses the overlay's child; a no-op on an empty cell or when the
        page is merely being read."""
        if not text or self._subagent is None or not self._subagent.addressed:
            return text
        return f"{ADDRESSED_MARKER} {text}"

    def _shown_model_label(self) -> str:
        if self._subagent is not None:
            return self._subagent.model_label
        return self._model_label

    def _shown_model_display(self, *, short: bool) -> str:
        """The model segment's text: the pin-fallback badge while off the pin.

        The badge short-circuits :func:`format_model_label` for the PAIR — its
        text is two selectors joined by ``→``, which the naming resolver would
        parse as one provider and one runaway model id. The effective half is
        resolved INSIDE ``jobs.model_fallback_badge`` (the vocabulary every
        sibling surface uses) and the requested half stays the pin selector;
        see that function for why each.

        ``short`` is the ``shorten-model`` rung, and for a badge it keeps a
        SHED-SURVIVING marker instead of shrinking the pair: `⚠ <effective>`,
        the effective half's compact form. The 64-cell pair is what made the
        whole ladder unreachable below ~88 columns and evicted cwd and the
        context reading the base row kept (design D1 / UX U2) — the pin is
        recoverable from the notice and the parent, but "which model is
        actually replying" is not, so that is the half the shed keeps.
        """
        model_label = self._shown_model_label()
        if not model_label:
            return ""
        if self._subagent is not None and is_model_fallback(
            self._subagent.requested_model_label, self._subagent.model_label
        ):
            if not short:
                return self._addressed(
                    model_fallback_badge(
                        self._subagent.requested_model_label,
                        self._subagent.model_label,
                        effective_name=self._shown_model_name(),
                    )
                )
            shown = format_model_label(model_label, short=True, name=self._shown_model_name())
            return self._addressed(f"{FALLBACK_MARKER} {shown}")
        return self._addressed(
            format_model_label(model_label, short=short, name=self._shown_model_name())
        )

    def _shown_model_name(self) -> str:
        """The resolved name for whichever model the segment is describing.

        Inherited under an overlay ONLY when the overlay names the same model.
        Returning nothing unconditionally looked like the safe reading of the
        overlay's rule and was not: ``job_stats`` documents an inherited spec as
        the NORMAL path and ``harness/subagent.py`` sets the child's label from a
        child built on the parent's spec, so the common case is a child on the
        parent's own model — and then the same model was spelled two ways seconds
        apart, ``MoonshotAI: Kimi K2`` with the page closed and
        ``openrouter/moonshotai/kimi-k2`` with it open, because the fallback
        lookup only reaches curated rows. A user reads that as a model switch.
        That is D10, the defect this app has already shipped once between its
        splash and its band.

        A DIFFERENT selector still gets nothing, which is the rule that actually
        matters: the parent's name must never be attributed to another model. The
        child then falls back to its curated name, exactly as any caller with no
        resolved metadata does.
        """
        if self._subagent is not None:
            if self._subagent.model_label == self._model_label:
                return self._model_name
            return ""
        return self._model_name

    def command_facts(self) -> dict[str, object]:
        """What the band is showing for THIS session, for the status command.

        The status command's stdin payload is built from these rather than
        from the session, so a script sees the same model, context and cost
        the operator is reading on the row beside its output — never a figure
        the band would spell differently. The main session's figures, not a
        pinned child's: the command describes the conversation, and its
        interval does not track pins.
        """
        return {
            "model_label": self._model_label,
            "model_name": self._model_name,
            "cwd": self._cwd,
            "context_tokens": self._context_tokens,
            "context_window": self._context_window,
            "cost": self._cost,
        }

    def _shown_context(self) -> tuple[int, int]:
        """``(tokens, window)`` for the context segment."""
        if self._subagent is not None:
            return self._subagent.context_tokens, self._subagent.context_window
        return self._context_tokens, self._context_window

    def _shown_cost(self) -> str:
        if self._subagent is not None:
            return self._subagent.cost
        return self._cost

    def _shown_context_is_estimate(self) -> bool:
        """A child's reading is always the provider's own, never an estimate.

        Which matters beyond a tone: the drop ladder fights harder to keep an
        ESTIMATED reading on screen, and inheriting the parent's estimate flag
        would have the band making that trade on behalf of a number that has
        nothing to do with it.
        """
        return self._subagent is None and self._context_is_estimate

    # -- rendering ----------------------------------------------------------
    def _render(self, width: int) -> Text:
        if width <= 0:
            # Nothing to compose into, and ``Text.truncate`` cannot express that:
            # at a non-positive width it does NOT empty the text — ``truncate(0)``
            # keeps the cell count and swaps the tail for an ellipsis, and
            # ``truncate(-n)`` KEEPS ``cell_len - n`` cells (measured on pinned
            # rich 15.0.0: 39 cells in, 38 out at -1 and 34 at -5) — so every row
            # builder below would paint nearly all of itself past a box it was
            # told was empty. Guarded once here rather than at each of the three
            # sites that pass a non-positive cap down to ``truncate`` (the
            # connection row's left group, and the irreducible tail's two),
            # because the bound is a property of the row and not of any one of
            # its segments. Unreachable today: ``refresh`` clamps to
            # ``max(self._dock.size.width, 10)`` and Textual does not paint a
            # zero-width widget. The row should not depend on a caller's
            # arithmetic for its own bound, and that clamp is one line away from
            # moving (review MINOR-1 on #1048).
            return Text()
        dim = Style(color=theme_mod.semantic_color("dim"))
        muted = Style(color=theme_mod.semantic_color("muted"))
        # Separators must sit BELOW the things they separate or they read as
        # content: `faint` is the ramp step under `dim` and exists for
        # exactly this — the dots recede and the segments group themselves.
        seam = Style(color=theme_mod.semantic_color("faint"))
        accent = Style(color=theme_mod.semantic_color("accent"))

        connection = getattr(self, "_connection", "")
        if connection and not getattr(self, "_last_known", False):
            # Connection authority outranks live cost/model details from a saved
            # checkpoint. Reuse the existing row so reconnect never moves the
            # transcript or steals the reader's scroll anchor.
            #
            # IN-PROGRESS AND FAILED MUST NOT LOOK ALIKE. Both states rendered in
            # `muted` until a design round measured it: `Saved · Connecting…` and
            # `Saved · Connection unavailable · …` came out the identical
            # `#b5afa2`, so two messages with opposite instructions ("keep
            # waiting" / "act now") were distinguishable only by reading them —
            # which the retry made a real task rather than a theoretical one, by
            # putting the two seconds apart on one surface. The failed state
            # takes `danger`; the working state keeps `muted` and gains the
            # glyph below, so the eye has a non-textual cue either way and the
            # accent budget is untouched (no green for a session that is not
            # live).
            #
            # A THIRD REGISTER, and the same rule one step over: not every
            # non-working sentence is a FAILURE. `Saved · Answer the question
            # above` instructs, and painting an instruction in the alarm ink
            # under a card whose own highlight is the accent green reads as
            # "something is wrong with this question" (design round 2, D7). The
            # caller names the register with `connection_muted`, and the two
            # verdict sentences keep `danger`.
            connecting = getattr(self, "_connecting", False)
            left = Text()
            if connecting:
                from local_operator.tui.shimmer import shimmer_enabled

                # Same gate the working indicator uses: with animation off the
                # glyph would be a frozen decoration, and the caption is already
                # a complete statement without it.
                if shimmer_enabled():
                    left.append(_SPINNER_FRAMES[self._spinner_index], style=muted)
                    left.append(" ", style=dim)
            left.append(
                connection,
                style=(
                    muted
                    if connecting or self._connection_muted
                    else Style(color=theme_mod.semantic_color("danger"))
                ),
            )
            left.truncate(width, overflow="ellipsis")
            # The gap this row reserves for the name must be the one ``_compose``
            # will actually insert. It pads with ``max(_MIN_GROUP_GAP, …)``, so a
            # literal 3 — the width of the ` · ` separator used INSIDE a group,
            # not the deliberately wider seam BETWEEN the groups — composed the
            # row one cell past its own box. Textual then word-wrapped the
            # name's last word onto a row the 1-row band cannot show, and the
            # name painted short with no ellipsis: at 100x30 with the sidebar
            # docked the failed row asked 63 against a 62-cell box, painted 55,
            # and the name read `Fix` (D1 on #1040, pre-existing there). The
            # bar is unchanged: the name still spends only the cells it inks,
            # so a short title leaves the seam wide instead of a blank run.
            spare = width - left.cell_len - _MIN_GROUP_GAP
            if spare <= 0:
                # No room for even the seam, so the name is not part of this
                # row. The branch is load-bearing rather than defensive: on
                # pinned rich 15.0.0 ``Text.truncate`` at a non-positive width
                # keeps ``cell_len - n`` cells at ``-n`` and the full cell count
                # at 0, so it does not empty the name — it would compose nearly
                # the whole thing past the box's edge. It fires at every width at
                # or below the left group's own ink plus the seam
                # (``left.cell_len + _MIN_GROUP_GAP``): 10..52 for this row's
                # 48-cell `Reconnect failed` text, 10..60 for the longest the app
                # publishes (``Saved excerpt`` + the same tail, 56 cells).
                return self._compose(left, Text(), width, dim)
            # ``truncate_name``, not an ellipsis-truncate of the ``Text``: the
            # latter does not rstrip, so a cut landing after the last space left
            # a DETACHED ellipsis — `Fix sidebar reconnect …` at 80x24 — which
            # reads as a rendering fault rather than as "this was cut". It is
            # also what the ladder's own title cut uses one method below, so the
            # band cuts its conversation name one way and not two.
            right = Text(truncate_name(self._conversation_name, spare), style=dim)
            return self._compose(left, right, width, dim)
        # The frame's ``display.composer.*`` force-drops are read ONCE here and
        # ride both of this render's walks plus the irreducible row below: one
        # frame must not consult two settings snapshots, and a hidden segment
        # must be absent from the last-resort row exactly as it is from every
        # ladder row.
        hidden = _composer_hidden_segments()
        fitted = self._fit(width, dim, muted, seam, accent, hidden=hidden)
        if (
            fitted is not None
            and self._alarm_with_word
            and self._conversation_name
            and "name" in fitted[0]
        ):
            # The wider mark pushed the NAME off the row (measured: 96-100
            # columns with mcp, context, rate and cost all up). Retry with the
            # bare glyph and keep that row if it buys the name back — the name
            # is the segment the band's corner is reserved for, and an alarm
            # that spends it is the inversion the ladder exists to prevent.
            self._alarm_with_word = False
            try:
                narrower = self._fit(width, dim, muted, seam, accent, hidden=hidden)
            finally:
                self._alarm_with_word = True
            if narrower is not None and "name" not in narrower[0]:
                fitted = narrower
        if fitted is None and self._alarm_with_word:
            # THE MODE WORD YIELDS BEFORE THE NAME DOES (PR #4558 D3, round 1).
            # `! auto` is five cells wider than the bare alarm, and the alarm is
            # authored LAST in every ladder — so at the one width where the row
            # is fully subscribed (measured: 100 columns with mcp, context, rate
            # and cost all up) the extra cells pushed the walk past its last
            # rung and the irreducible tail cut the session name to six cells.
            # The band degrades to the bare glyph, which is still clickable and
            # still the alarm, rather than taking the cells from the name: the
            # one thing the band must not do is spend a title to say its mode.
            self._alarm_with_word = False
            try:
                fitted = self._fit(width, dim, muted, seam, accent, hidden=hidden)
            finally:
                self._alarm_with_word = True
        if fitted is not None:
            dropped, left, right = fitted
            # Recorded so a caller can ask whether the band actually SAID
            # what it was asked to show. The effort segment needs it: it is
            # the one segment a keystroke changes, so when the ladder has
            # shed it the app owes the user a receipt somewhere else (see
            # ``OperatorApp.action_cycle_effort``). Set from the row that
            # SHIPPED — the rungs the walk tried on the way are attempts, and
            # so is a whole walk the restart threw away.
            self._dropped = dropped
            return self._compose(left, right, width, dim, slot=self._liveness_slot(muted))

        # Even the irreducible row overflows. Truncate the model label rather
        # than shedding it (D7): `deepse…` still answers which model is
        # replying, whereas the ladder's old final rung dropped the label and
        # left a bare glyph on an empty tinted strip, which reads as broken
        # rather than as compressed.
        #
        # The SPINNER comes first and is never dropped, so "green means a turn is
        # live" holds at every width. Without it this path emitted glyph + label
        # for both states, making the streaming band byte-identical to the idle
        # one — the exact confusion the band's colour budget exists to prevent,
        # reintroduced at the narrow end. One cell of the label is a cheaper loss
        # than the liveness signal.
        #
        # The PARK ALARM is this row's second tenant, and it is here because while
        # a park stands it is not in the ladder at all (review round 2, D10 — see
        # :func:`_model_for_park`): it is the band's one segment that cannot be
        # re-derived from anything else on the screen, so it is shed at no width,
        # and this is where it goes once no ladder row can hold it whole. What the
        # width takes off it, the ellipsis at the end of this method takes off the
        # TAIL of it, the same way the model label is truncated here. It yields
        # only to the spinner, which is one cell of "a turn is live".
        #
        # The tail is a shipped row too, so the frame's forced set is recorded
        # here exactly as the ladder path records it: `_dropped` used to be
        # written only when a ladder row shipped, and this path then answered
        # `is_showing` from the constructor's seed — a hidden ``model`` reported
        # SHOWN off a row that painted the park alarm and nothing else (review
        # round 1, MINOR). The union deliberately leaves this path's own
        # pre-existing staleness alone: a label the tail RE-admits is still
        # reported dropped until the next ladder row ships.
        self._dropped = self._dropped | hidden
        tail = Text()
        if self._streaming:
            from local_operator.tui.shimmer import shimmer_enabled

            # Same gate the wide path uses: with animation off the band states
            # itself in words instead of leaning on a moving glyph.
            if shimmer_enabled():
                tail.append(_SPINNER_FRAMES[self._spinner_index], style=accent)
                tail.append(" ", style=dim)
        if getattr(self, "_tunnel_parked", False):
            # Styled exactly as the wide path's rung is, or the same fact would
            # change colour on its way down the widths: the glyph carries the
            # alarm, the words stay this band's ordinary foreground.
            tail.append(
                f"{ICON_TUNNEL} ",
                style=Style(color=theme_mod.semantic_color("danger"), bold=True),
            )
            tail.append(TUNNEL_PARKED_TEXT, style=Style(color=theme_mod.semantic_color("fg")))
            tail.append(" ", style=dim)
        if self._subagent is not None and self._subagent.label:
            # The name goes on the IRREDUCIBLE row too. Without it this path
            # emitted `⣾ ◆ Gemini 2.5 Pro Preview` while the session's own
            # model was something else entirely — a child's model on screen
            # attributed to nobody, which is worse than dropping the model
            # with it. The docstring on the wide path calls this segment
            # never-dropped; below 48 columns that was a claim and not a fact.
            #
            # A PINNED CHILD OFF ITS MODEL rides this rung as `⚠ <effective>`
            # (design D1): this is the last width at which any model can paint
            # under the child's name, and dropping the badge here is how the
            # fallback state ended up LESS informative than the base row it
            # replaced. The suffix is charged BEFORE the label is truncated —
            # the same reservation the dock's marks use — so no width can eat
            # the marker: the name yields cells first.
            fallback_name = ""
            if is_model_fallback(self._subagent.requested_model_label, self._subagent.model_label):
                fallback_name = format_model_label(
                    self._subagent.model_label, short=True, name=self._shown_model_name()
                )
            suffix = f" {FALLBACK_MARKER} {fallback_name}" if fallback_name else ""
            tail.append(f"{ICON_AGENTS} ", style=dim)
            tail.append(
                truncate_cells(
                    self._subagent.label,
                    max(1, width - cell_len(tail.plain) - cell_len(suffix)),
                ),
                style=Style(color=theme_mod.semantic_color("label")),
            )
            if fallback_name:
                # D3, additive: the glyph carries the app's `warning` semantic
                # while the words stay this band's foreground — exactly the
                # park alarm's two-span treatment, and legible without colour.
                tail.append(" ", style=dim)
                tail.append(FALLBACK_MARKER, style=Style(color=theme_mod.semantic_color("warning")))
                tail.append(f" {fallback_name}", style=Style(color=theme_mod.semantic_color("fg")))
            tail.truncate(width, overflow="ellipsis")
            return tail
        model_label = self._shown_model_label()
        label = self._shown_model_display(short=True) if model_label else ""
        # A hidden ``display.composer.model`` leaves this row too. This path
        # exists for widths no ladder row fits, and it re-admits the label
        # after every ladder row has shed it — a segment the user hid must not
        # reappear here either. What remains is the spinner and (while a park
        # stands) the alarm, which are not composer segments.
        if label and "model" not in hidden:
            # The hollow marker rides this path too: it is the only signal left
            # on a row too narrow for the ladder, so leaving it out made the two
            # frames byte-identical below 21 columns (review R2-4).
            icon = ICON_MODEL_LAST_KNOWN if getattr(self, "_last_known", False) else ICON_MODEL
            tail.append(f"{icon} ", style=dim)
            tail.append(
                truncate_cells(label, max(1, width - cell_len(tail.plain))),
                style=Style(color=theme_mod.semantic_color("fg")),
            )
        tail.truncate(width, overflow="ellipsis")
        return tail

    def _fit(
        self,
        width: int,
        dim: Style,
        muted: Style,
        seam: Style,
        accent: Style,
        *,
        hidden: frozenset[str] = frozenset(),
    ) -> tuple[frozenset[str], Text, Text] | None:
        """The row this width gets: ``(dropped, left, right)``, or ``None``.

        ``None`` means not even the last rung fitted, and :meth:`_render` falls
        back to the irreducible tail.

        ``hidden`` is the frame's ``display.composer.*`` force-dropped set
        (:func:`_composer_hidden_segments`); each walk starts from it, so a
        hidden segment neither paints nor spends a cell in the fit.

        Two walks at most, and the second one is the point of this method. A walk
        is monotone — it sheds down the ladder and can never take a concession
        back — so every rung it spends BEFORE the name's own drop was spent to
        keep the name on screen, and when the name then goes those cells are
        already gone. Measured on a fully populated band at 83-94 columns (all
        four ladder variants; 79-90 with the alarm disarmed): a NAMED session lost
        `▴ high` **and** its name and gained 9 cells of hole, so naming a session
        made its band strictly worse than leaving it unnamed. So dropping the name
        restarts: the same ladder is re-walked with the name off the table
        entirely, and the wider-surviving of the two rows wins.

        The comparison is by segments SURVIVING rather than by cells painted,
        because a wider row is not a more informative one — a row can paint
        more cells and say less. The restart wins nearly always (a walk with
        fewer cells to place fits no later than one with them), and it is
        compared rather than assumed so the rule stays true if a future rung
        changes what a concession costs.
        """
        ladder = drop_ladder(
            self._mcp,
            context_estimated=self._shown_context_is_estimate(),
            # The park is the one fact on this row that no other surface of the
            # app is showing the operator while it stands, so while it does the
            # ladder gives the model label a rung just ahead of the alarm (D10).
            parked=getattr(self, "_tunnel_parked", False),
        )
        # Precompute per-segment cell widths ONCE for both walks so failing
        # ladder rungs test fit with integer arithmetic instead of allocating
        # throwaway Rich `Text`/`Style` objects on every rung.
        widths = self._measure_walk_widths()
        fitted = self._walk(ladder, width, dim, muted, seam, accent, hidden=hidden, widths=widths)
        if fitted is None or "name" not in fitted[0]:
            return fitted
        restart = self._walk(
            tuple(rung for rung in ladder if rung not in ("name", "flex-name")),
            width,
            dim,
            muted,
            seam,
            accent,
            forgo_name=True,
            hidden=hidden,
            widths=widths,
        )
        if restart is None:
            return fitted
        return restart if len(restart[0]) <= len(fitted[0]) else fitted

    def _measure_walk_widths(
        self,
    ) -> tuple[
        list[tuple[str, int, int]],
        int,
        list[tuple[str | None, int, int]],
        int,
        int,
        int,
    ]:
        """Precompute plain cell widths of every active segment for :meth:`_walk`.

        Returns ``(left_items, spinner_len, right_items, name_full_len,
        name_floor_len, custom_full_len)`` where each item is
        ``(key, full_len, short_len)``. ``key is None`` marks an undroppable
        segment (the subagent overlay label). Measuring once per ``_fit`` call
        avoids building ~15–36 throwaway ``rich.text.Text`` / ``Style`` trees
        per render while producing the exact same rung selection as measuring
        ``_left_text`` / ``_right_text`` on every step (separators start and
        end with ASCII space, so segment widths are strictly additive).
        """
        last_known = getattr(self, "_last_known", False)
        left_items: list[tuple[str, int, int]] = []

        model_full = self._shown_model_display(short=False)
        model_short = self._shown_model_display(short=True)
        if model_full or model_short:
            model_icon = ICON_MODEL_LAST_KNOWN if last_known else ICON_MODEL
            left_items.append(
                (
                    "model",
                    cell_len(f"{model_icon} {model_full}") if model_full else 0,
                    cell_len(f"{model_icon} {model_short}") if model_short else 0,
                )
            )
        effort = self._shown_effort()
        if effort:
            w = cell_len(f"{ICON_EFFORT} {effort}")
            left_items.append(("effort", w, w))
        if self._fast and self._subagent is None:
            w = cell_len(f"{ICON_FAST} {self._fast}")
            left_items.append(("fast", w, w))
        if self._saver and self._subagent is None:
            w = cell_len(f"{ICON_SAVER} {self._saver}")
            left_items.append(("saver", w, w))
        if self._temporary:
            w = cell_len(f"{ICON_TEMPORARY} {self._temporary}")
            left_items.append(("temporary", w, w))
        if self._team:
            w = cell_len(f"{ICON_TEAM} {truncate_cells(self._team, AGENT_PROFILE_CELLS)}")
            left_items.append(("team", w, w))
        if self._agent_profile:
            w = cell_len(
                f"{ICON_AGENT_PROFILE} {truncate_cells(self._agent_profile, AGENT_PROFILE_CELLS)}"
            )
            left_items.append(("agent", w, w))
        if self._cwd:
            cwd_full = format_cwd(self._cwd, short=False)
            cwd_short = format_cwd(self._cwd, short=True)
            if cwd_full or cwd_short:
                left_items.append(
                    (
                        "cwd",
                        cell_len(f"{ICON_CWD} {cwd_full}") if cwd_full else 0,
                        cell_len(f"{ICON_CWD} {cwd_short}") if cwd_short else 0,
                    )
                )
        mcp = format_mcp(self._mcp)
        if mcp:
            w = cell_len(f"{ICON_MCP} {mcp}")
            left_items.append(("mcp", w, w))
        parked = format_tunnel(getattr(self, "_tunnel_parked", False))
        if parked:
            w = cell_len(f"{ICON_TUNNEL} {parked}")
            left_items.append(("tunnel", w, w))
        guard_badge = getattr(self, "_guard_badge", "")
        if guard_badge:
            w = cell_len(f"{ICON_GUARD} {guard_badge}")
            left_items.append(("guard", w, w))

        spinner_len = 0
        if not last_known:
            if getattr(self, "_starting", False):
                spinner_len = cell_len(
                    f"{_SPINNER_FRAMES[self._spinner_index]} {_t(tui_status.band_starting())}"
                )
            elif self._streaming:
                from local_operator.tui.shimmer import shimmer_enabled

                spinner = _SPINNER_FRAMES[self._spinner_index]
                if not shimmer_enabled():
                    spinner = f"{spinner} {self._activity_caption()}"
                spinner_len = cell_len(spinner)

        right_items: list[tuple[str | None, int, int]] = []
        if self._subagent is not None and self._subagent.label:
            w = cell_len(f"{ICON_AGENTS} {truncate_cells(self._subagent.label, 24)}")
            right_items.append((None, w, w))
        else:
            agents = format_agents(self._subagents)
            if agents:
                w = cell_len(f"{ICON_AGENTS} {agents}")
                right_items.append(("subagents", w, w))
        jobs = format_jobs(self._jobs)
        if jobs:
            w = cell_len(f"{ICON_JOBS} {jobs}")
            right_items.append(("jobs", w, w))
        custom_full_len = cell_len(self._custom) if self._custom else 0
        if self._custom:
            custom_short_len = cell_len(truncate_cells(self._custom, CUSTOM_CELLS_FLOOR))
            right_items.append(("custom", custom_full_len, custom_short_len))
        tokens, window = self._shown_context()
        usage = format_context_usage(tokens, window)
        if usage:
            w = cell_len(f"{ICON_CONTEXT} {usage}")
            right_items.append(("context", w, w))
        if self._last_rate:
            w = cell_len(f"{ICON_LAST_RATE} {self._last_rate}")
            right_items.append(("last-rate", w, w))
        cost = self._shown_cost()
        if cost:
            w = cell_len(f"{ICON_COST} {cost}")
            right_items.append(("cost", w, w))
        elapsed = self._elapsed()
        if elapsed > 0:
            w = cell_len(f"{ICON_DURATION} {format_duration(elapsed)}")
            right_items.append(("duration", w, w))
        if self._fork_pending:
            w = cell_len(f"{ICON_FORK_PENDING} {FORK_PENDING_TEXT}")
            right_items.append(("fork", w, w))
        if self._approvals_auto:
            alarm_text = f"{ICON_APPROVALS} auto" if self._alarm_with_word else ICON_APPROVALS
            w = cell_len(alarm_text)
            right_items.append(("approvals", w, w))

        name_full_len = 0
        name_floor_len = 0
        if self._conversation_name:
            name_full_len = cell_len(truncate_name(self._conversation_name, NAME_CELLS))
            name_floor_len = cell_len(truncate_name(self._conversation_name, NAME_CELLS_FLOOR))

        return (
            left_items,
            spinner_len,
            right_items,
            name_full_len,
            name_floor_len,
            custom_full_len,
        )

    def _walk(
        self,
        ladder: tuple[str, ...],
        width: int,
        dim: Style,
        muted: Style,
        seam: Style,
        accent: Style,
        *,
        forgo_name: bool = False,
        hidden: frozenset[str] = frozenset(),
        widths: (
            tuple[
                list[tuple[str, int, int]],
                int,
                list[tuple[str | None, int, int]],
                int,
                int,
                int,
            ]
            | None
        ) = None,
    ) -> tuple[frozenset[str], Text, Text] | None:
        """One monotone pass down ``ladder``, stopping at the first row that fits.

        Precomputes plain segment widths once and only builds the styled Rich
        ``Text`` objects on the single rung that fits, cutting ~90% of
        throwaway ``Text``/``Style`` allocations during narrow-terminal renders
        and width sweeps while keeping output byte-identical.

        The name is offered a CAP — the full :data:`NAME_CELLS` until the
        ``flex-name`` rung fires, its floor after — and then the cap is grown
        into whatever the fitting rung left over, bounded by the full cap. The
        row spends only the cells the truncated title actually inks: the fit
        test below measures the built text, so a short title fits rungs a
        reserved box would have failed, and its siblings sit flush against the
        seam instead of across a run of reserved blanks. The trade — a title
        arriving or being rewritten now re-flows the right group — is priced in
        :data:`NAME_CELLS`'s own comment.
        """
        if widths is None:
            widths = self._measure_walk_widths()
        (
            left_items,
            spinner_len,
            right_items,
            name_full_len,
            name_floor_len,
            custom_full_len,
        ) = widths
        sep_left_len = cell_len(f" {_SEP_LEFT} ")
        sep_right_len = cell_len(f" {_SEP_RIGHT} ")

        dropped: set[str] = {"name"} if forgo_name else set()
        # The frame's hidden segments start dropped: the emission gates below
        # then leave them out of every row this walk builds, and the fit test
        # spends none of their cells. They stay in the returned frozenset, so
        # the shipped row's ``_dropped`` (and therefore ``is_showing``) reports
        # them as not shown — which is what they are.
        dropped |= hidden
        short: set[str] = set()
        flexed = False
        for step in (None, *ladder):
            if step == "flex-name":
                flexed = True
            elif step is not None:
                target = step.partition("shorten-")[2]
                (short if target else dropped).add(target or step)
            cap = (
                0
                if "name" in dropped or not self._conversation_name
                else NAME_CELLS_FLOOR if flexed else NAME_CELLS
            )
            custom_cap = CUSTOM_CELLS_FLOOR if "custom" in short else 0

            # Measure fit from precomputed segment cell widths before paying to
            # build styled Rich `Text` objects.
            left_len = 0
            left_count = 0
            for key, full_w, short_w in left_items:
                if key in dropped:
                    continue
                seg_w = short_w if key in short else full_w
                if seg_w:
                    left_len += seg_w
                    left_count += 1
            if left_count > 1:
                left_len += sep_left_len * (left_count - 1)
            if spinner_len:
                if left_count:
                    left_len += sep_left_len
                left_len += spinner_len

            right_len = 0
            right_count = 0
            for key, full_w, short_w in right_items:
                if key is not None and key in dropped:
                    continue
                seg_w = short_w if (key == "custom" and custom_cap) else full_w
                if seg_w:
                    right_len += seg_w
                    right_count += 1
            if cap:
                name_w = name_floor_len if flexed else name_full_len
                if name_w:
                    right_len += name_w
                    right_count += 1
            if right_count > 1:
                right_len += sep_right_len * (right_count - 1)

            # The fit test reserves the group gap rather than asking whether the
            # composed row happens to fit. `_compose` pads with `max(1, …)`, so a
            # row could "fit" with the two groups ONE cell apart — tighter than
            # the 3-cell ` · ` separator used inside each group, which makes the
            # whole left/right architecture read as one undifferentiated run and
            # abuts a filesystem path against a percentage. Reachable by dragging
            # a window one cell at ordinary widths like 98 or 116 (D3).
            #
            # Reserved only when there IS a right group. Charged unconditionally,
            # the gap bought separation from nothing: the two-group layout was
            # abandoned four columns early and the spinner hopped across the model
            # label at a width where the row it reflowed to was no narrower.
            gap = _MIN_GROUP_GAP if right_len else 0
            if width - left_len - right_len - gap < 0:
                continue

            left = self._left_text(dropped, short, dim, muted, seam, accent)
            right = self._right_text(dropped, short, cap, dim, seam, custom_cap=custom_cap)
            gap = _MIN_GROUP_GAP if right.plain else 0
            slack = width - cell_len(left.plain) - cell_len(right.plain) - gap
            if slack < 0:
                continue
            if cap and slack and cap < NAME_CELLS:
                # Regrow the cap into the leftover so the flexed name takes
                # every cell the row can spare, up to the full cap. Grown from
                # the title's measured INK, never from the cap itself: a
                # word-boundary cut can ink well under the cap, and crediting
                # the cap hands those saved cells out twice — measured on an
                # 80-cell row, a 29-cell title inked 14 at an 18-cell cap, and
                # `cap + slack` regrew to the full 29, four cells past the
                # band's edge. From the ink, the rebuilt title adds at most
                # `slack` cells to the measured row, so it fits by
                # construction.
                ink = (
                    name_floor_len
                    if cap == NAME_CELLS_FLOOR
                    else cell_len(truncate_name(self._conversation_name, cap))
                )
                cap = min(NAME_CELLS, ink + slack)
                right = self._right_text(dropped, short, cap, dim, seam, custom_cap=custom_cap)
                slack = width - cell_len(left.plain) - cell_len(right.plain) - gap
            if (
                custom_cap
                and slack > 0
                and "custom" not in dropped
                and custom_cap < custom_full_len
            ):
                # The same regrow for the command's reading, after the name's:
                # from its measured ink, so the rebuilt row adds at most
                # `slack` cells and fits by construction.
                ink = cell_len(truncate_cells(self._custom, custom_cap))
                custom_cap = min(custom_full_len, ink + slack)
                right = self._right_text(dropped, short, cap, dim, seam, custom_cap=custom_cap)
            return frozenset(dropped), left, right
        return None

    def _left_text(
        self,
        dropped: set[str],
        short: set[str],
        dim: Style,
        muted: Style,
        seam: Style,
        accent: Style,
    ) -> Text:
        """model › effort › team › agent › cwd › mcp › tunnel (+ the working indicator).

        Each segment is ``icon value``, the icon a step dimmer than its value so
        it frames the number rather than competing with it. Separators point
        RIGHT here and LEFT in the other group, so the two chevron runs aim at
        the centre gap and frame it — which is what makes a borderless band read
        as two groups instead of one long run.

        The MCP segment is the one exception to the ramp: there the GLYPH carries
        the state colour and the text stays neutral foreground. Tinting `3 MCP`
        danger would read as "the number 3 is wrong"; tinting the glyph reads as
        a status lamp beside a plain count, which is what it is.
        """
        # (icon, value, value style, icon style) — the icon style is None for
        # every segment whose glyph is pure framing, and set only where the
        # glyph itself is the signal.
        parts: list[tuple[str, str | Text, Style, Style | None]] = []
        model_text = self._shown_model_display(short="model" in short)
        if model_text and "model" not in dropped:
            fg_model = Style(color=theme_mod.semantic_color("fg"))
            if FALLBACK_MARKER in model_text:
                # D3: the marker carries the app's `warning` semantic as an
                # ADDITIVE cue — the badge's text cues (`→`, `⚠`, `fallback`)
                # stay exactly as legible without colour, so this is emphasis
                # and never load-bearing, which is the only way a colour cue
                # may ride here. One span cannot carry two inks, so the
                # segment is built as a Text (the one part that needs it).
                segment = Text()
                head, _, rest = model_text.partition(FALLBACK_MARKER)
                segment.append(head, style=fg_model)
                segment.append(
                    FALLBACK_MARKER, style=Style(color=theme_mod.semantic_color("warning"))
                )
                segment.append(rest, style=fg_model)
                parts.append((ICON_MODEL, segment, fg_model, None))
            else:
                parts.append((ICON_MODEL, model_text, fg_model, None))
        effort = self._shown_effort()
        if effort and "effort" not in dropped:
            parts.append(
                (ICON_EFFORT, effort, Style(color=theme_mod.semantic_color("label")), None)
            )
        # Only while an OVERLAY is absent: fast mode is a property of the
        # request the PARENT is making, and a subagent's spec is built for the
        # child. Painting the parent's dial over a child's readings would assert
        # a premium tier on a call that may not be running one — the same error
        # `_shown_effort` records for the level it used to inherit, and worse
        # here because this one is a claim about money.
        if self._fast and self._subagent is None and "fast" not in dropped:
            parts.append(
                # `warning`, not the violet `label` the effort word carries: the
                # segment's whole reason to exist is that a premium rate is
                # being billed right now, and the band's warning ramp is the one
                # colour a user already reads as "this is costing you". It also
                # separates the two adjacent dials at a glance.
                (ICON_FAST, self._fast, Style(color=theme_mod.semantic_color("warning")), None)
            )
        # Value-gated exactly like `/effort` and `/fast` above: absent when off,
        # which is what makes its presence the whole message. A subagent overlay
        # suppresses it for the same reason `/fast` is suppressed — the parent's
        # upload policy is not the child's request.
        if self._saver and self._subagent is None and "saver" not in dropped:
            parts.append(
                (
                    ICON_SAVER,
                    self._saver,
                    Style(color=theme_mod.semantic_color("label")),
                    None,
                )
            )
        # Value-gated like the dials above. NOT suppressed under a subagent
        # overlay: whether the conversation is kept is a fact about the page,
        # not about the request being made.
        #
        # NEUTRAL WHILE LIVE, AMBER ONLY IN THE LAST MINUTES (design D1): a
        # standing warning colour wears the alarm out before it matters, so the
        # word sits in the band's muted role and switches to `warning` -- with
        # the app's own countdown wording as the value -- only while
        # ``_temporary_alarm`` says the chat deletes within five minutes.
        if self._temporary and "temporary" not in dropped:
            role = "warning" if self._temporary_alarm else "muted"
            parts.append(
                (
                    ICON_TEMPORARY,
                    self._temporary,
                    Style(color=theme_mod.semantic_color(role)),
                    None,
                )
            )
        # Active /team roster, then /agent profile (U2). Both are the SESSION's
        # own settings, never a subagent's: the overlay describes a CHILD's
        # readings (model, effort, context) but the roster and profile are the
        # parent's coordination context, which the page is a window onto — so
        # they are read straight off the session fields with no `_shown_*`
        # indirection, unlike effort above. `signal` (cool blue) matches the
        # neighbouring cwd, grouping the static "where/who am I" identity fields
        # apart from the violet `label` effort word; the icon frames it dim.
        if self._team and "team" not in dropped:
            parts.append(
                (
                    ICON_TEAM,
                    truncate_cells(self._team, AGENT_PROFILE_CELLS),
                    Style(color=theme_mod.semantic_color("signal")),
                    None,
                )
            )
        if self._agent_profile and "agent" not in dropped:
            parts.append(
                (
                    ICON_AGENT_PROFILE,
                    truncate_cells(self._agent_profile, AGENT_PROFILE_CELLS),
                    Style(color=theme_mod.semantic_color("signal")),
                    None,
                )
            )
        if self._cwd and "cwd" not in dropped:
            rendered = format_cwd(self._cwd, short="cwd" in short)
            if rendered:
                parts.append(
                    (ICON_CWD, rendered, Style(color=theme_mod.semantic_color("signal")), None)
                )
        if "mcp" not in dropped:
            mcp = format_mcp(self._mcp)
            if mcp:
                semantic = mcp_semantic(self._mcp)
                parts.append(
                    (
                        ICON_MCP,
                        mcp,
                        Style(color=theme_mod.semantic_color("fg")),
                        # BOLD when the lamp is an alarm, so weight tracks
                        # "needs attention" across the whole band rather than
                        # tracking which segment got a carrier first. The
                        # context reading is bold on its warm rungs (a
                        # colour-vision carrier), and without this the
                        # self-correcting red outweighed the one state where
                        # the agent is genuinely missing tools — worst on a
                        # narrow terminal, where the ladder drops the segments
                        # between the two and leaves them adjacent.
                        Style(
                            color=theme_mod.semantic_color(semantic),
                            bold=semantic == "danger",
                        ),
                    )
                )
        if "tunnel" not in dropped:
            # `dropped` never contains `tunnel` while a park stands: the rung leaves
            # the ladder for exactly that case (`_model_for_park`), which is what
            # makes a standing alarm un-sheddable, and is why the only thing that
            # can take this segment off the row is the fit itself.
            #
            # `getattr`, not `self._tunnel_parked`, for the reason the
            # `_starting` read below spells out: `_render` is called UNBOUND
            # against lightweight stub bands in the fork tests, which carry only
            # the fields their case is about, and a renderer has to tolerate the
            # reduced hosts its own suite builds. An unparked band renders the
            # same either way, which is what makes the default the honest one.
            parked = format_tunnel(getattr(self, "_tunnel_parked", False))
            if parked:
                # ALWAYS an alarm, never a reading, and styled by the same rule
                # the failed-MCP lamp is: the GLYPH carries the semantic colour
                # and the BOLD, the words stay `fg` (tinting the words would read
                # as "the words are wrong"). Measured, both spans, so the claim is
                # checkable rather than asserted — at 200 cells with a failed MCP
                # and a park standing: `⊙ ` -> `bold #ef8078` / `1 MCP` ->
                # `#e9e5db`, `! ` -> `bold #ef8078` / `remote access off` ->
                # `#e9e5db`. Review round 2 filed D12 against the round-1
                # sentence's "mirror not a match"; the segments ARE the same
                # treatment (only the glyph differs, and that is the point of
                # having two), so what the finding lands on is the sentence, and
                # it now says which two spans a reader can compare.
                #
                # `danger` rather than `warning`: the user's remote access is off
                # and nothing on this machine will bring it back without them.
                parts.append(
                    (
                        ICON_TUNNEL,
                        parked,
                        Style(color=theme_mod.semantic_color("fg")),
                        Style(color=theme_mod.semantic_color("danger"), bold=True),
                    )
                )

        guard_badge = getattr(self, "_guard_badge", "")
        if guard_badge and "guard" not in dropped:
            # A plain reading: neutral glyph and words, because nothing is wrong
            # (`getattr` for the stub bands, as with `_tunnel_parked` above).
            parts.append(
                (ICON_GUARD, guard_badge, Style(color=theme_mod.semantic_color("fg")), None)
            )

        # LAST-KNOWN INK (TUI-FINALITY-DESIGN D2): every value painted from a
        # stored row takes the band's dim step, so the row reads as "what this
        # conversation last said" rather than as a live reading. Colour only:
        # the text and therefore every segment's width are the ones the bound
        # frame paints for the same data, so the bind changes ink, not layout.
        last_known = getattr(self, "_last_known", False)
        if last_known:
            # LAST-KNOWN INK (design round 1, D1). Every value takes `muted`,
            # 7.93:1 on the dark band ground and 6.58:1 on the light one, both
            # over the 4.5:1 AA floor — `dim` measured 4.18:1 and 3.46:1 and was
            # rejected. Colour only: the text is the bound frame's, so no segment
            # moves. The MARKER is what says "not confirmed", not the ink: the
            # bound frame paints its own `◷ 12h52m` in `dim`, so a reader cannot
            # infer the state from a shade, and the hollow model glyph is a
            # one-cell swap that shifts nothing.
            parts = [
                (
                    ICON_MODEL_LAST_KNOWN if icon == ICON_MODEL else icon,
                    text.plain if isinstance(text, Text) else text,
                    muted,
                    None,
                )
                for icon, text, _style, _icon_style in parts
            ]
        left = Text()
        for index, (icon, text, style, icon_style) in enumerate(parts):
            if index:
                left.append(f" {_SEP_LEFT} ", style=seam)
            left.append(f"{icon} ", style=icon_style or dim)
            if isinstance(text, Text):
                # The model segment while a fallback badge rides it: already
                # composed span by span (the `⚠` takes the warning ink), so it
                # is appended whole rather than flattened to one style.
                left.append_text(text)
            else:
                left.append(text, style=style)
        # `getattr`, not `self._starting`: `_render` is called UNBOUND against
        # lightweight stub bands in the fork tests (`StatusLine._render(band,
        # 120)`), which carry only the fields their case is about. Reading a
        # new attribute directly turned three of those into AttributeErrors —
        # a widget's renderer must tolerate the reduced hosts its own suite
        # builds, the same way the fork/subagent fields here already do.
        # THE LIVE ACTIVITY INDICATORS ARE SUPPRESSED WHILE LAST-KNOWN, and the
        # slot carries the state instead. `streaming`/`starting` are live
        # authority: the app clears them on install, and this makes the renderer
        # agree even if a caller passes them anyway — a saved conversation must
        # never paint a spinner for a turn nothing is running (review round 1, R1).
        if getattr(self, "_last_known", False):
            return left
        if getattr(self, "_starting", False):
            # Before the runtime exists there is nothing to report but the
            # wait itself, and the caption carries the whole meaning — so it is
            # always spelled out, unlike the working indicator whose word is
            # suppressed when the shimmer is already saying it.
            #
            # IT OUTRANKS `working`. A prompt accepted while the viewer is not
            # yet attached marks the band streaming at once, but nothing has
            # reached the owner until the bind lands, and the app keeps this
            # flag up for exactly that wait (`OperatorApp._push_starting_band`).
            # Letting `working` win hid the one not-attached cue the moment the
            # user acted on it (UX round 1, U4). A normal turn never has both:
            # the flag is only ever up while the viewer is cold.
            #
            # `muted`, not `dim`: this caption is the only on-screen statement
            # that the attach is still pending, and `dim` on the band's ground
            # measured 4.18:1, under AA's 4.5:1 (design round 1, D3); `muted`
            # is 7.93:1, the band's own secondary-text step.
            if parts:
                left.append(f" {_SEP_LEFT} ", style=seam)
            left.append(_SPINNER_FRAMES[self._spinner_index], style=accent)
            # Catalogued caption (T2); the leading space is the segment join,
            # composed here so the catalogue value stays the bare word.
            left.append(f" {_t(tui_status.band_starting())}", style=muted)
        elif self._streaming:
            # The aggregate working LINE (WorkingBlock) carries the shimmer; the
            # band keeps a quiet activity glyph so a still frame still reads
            # "live". With shimmer off that line is static too, so the band
            # spells the state out rather than relying on a glyph the eye may
            # read as decoration.
            from local_operator.tui.shimmer import shimmer_enabled

            if parts:
                left.append(f" {_SEP_LEFT} ", style=seam)
            # ACCENT: the band's running indicator, and the accent budget's whole
            # point is that seeing green means a turn is live. The trailing
            # " working" word stays dim so the colour is the signal and the word
            # is only the caption.
            left.append(_SPINNER_FRAMES[self._spinner_index], style=accent)
            if not shimmer_enabled():
                left.append(f" {self._activity_caption()}", style=dim)
        return left

    def _activity_caption(self) -> str:
        """The live-turn caption: "verifying" inside a completion-gate check.

        One helper for the wide and the narrow band so the two spell the same
        state; the verifying word is the gate's own, the fallback the band's
        historical "working".
        """
        if self._verifying:
            return _t(tui_status.band_verifying())
        return _t(tui_status.band_working())

    def _right_text(
        self,
        dropped: set[str],
        short: set[str],
        name_cells: int,
        dim: Style,
        seam: Style,
        *,
        custom_cap: int = 0,
    ) -> Text:
        """agents ‹ jobs ‹ custom ‹ context ‹ rate ‹ cost ‹ duration ‹ [!] ‹ name.

        ``custom_cap`` is the cell cap :meth:`_walk` granted the status
        command's reading once ``shorten-custom`` fired; 0 means uncapped.

        ``name_cells`` is the CAP :meth:`_walk` granted the trailing name —
        zero when the ladder dropped it. The title is emitted unpadded and cut
        to that cap, and the row spends only the cells it inks: no reserve is
        painted, so the seam and every sibling sit flush against the title's
        actual width and the group's last inked cell is the band's right edge.
        The columns to the left therefore move when the title's length
        changes, and the fit itself can shed or restore siblings with it —
        the trade :data:`NAME_CELLS`'s comment prices.

        Colour groups by KIND rather than giving every field its own hue, which
        would be a rainbow: counters share `label`, the two numbers an operator
        acts on take `signal` (context) and `warning` (cost, because spend is a
        caution), and the least volatile fields stay neutral. Green is not used
        at all — it belongs to the running indicator.
        """
        parts: list[tuple[str, str, Style]] = []
        if self._subagent is not None and self._subagent.label:
            # Never dropped: it is what says whose numbers follow it, and a
            # band that sheds the owner while keeping the figures is worse
            # than one that sheds a figure.
            parts.append(
                (
                    ICON_AGENTS,
                    truncate_cells(self._subagent.label, 24),
                    Style(color=theme_mod.semantic_color("label")),
                )
            )
        elif "subagents" not in dropped:
            agents = format_agents(self._subagents)
            if agents:
                parts.append((ICON_AGENTS, agents, Style(color=theme_mod.semantic_color("label"))))
        if "jobs" not in dropped:
            jobs = format_jobs(self._jobs)
            if jobs:
                parts.append((ICON_JOBS, jobs, Style(color=theme_mod.semantic_color("label"))))
        # The `▾ N older` deferred-history segment that painted here was
        # REMOVED by operator decision: the bounded state of a resumed
        # transcript is still signalled by the in-transcript "older messages
        # above" notice on scroll, so the at-rest counter is not needed — do
        # not re-add it to "fix" discoverability.
        if self._custom and "custom" not in dropped:
            # NO icon: the text is the operator's script's own, and scripts that
            # serve other harnesses already carry their own glyph, so a band icon
            # in front of it would double up. Leftmost of the figures, so the
            # session's own readings (context, cost, duration) stay together
            # against the right edge and the command's reading — usually about
            # an account or a project, not this session — sits apart from them.
            #
            # `muted`, not `fg` (design round 1, T-4): with no icon and no
            # leading seam, ink is what separates it from the left group's `fg`
            # model label when only the minimum gap stands between them. A
            # Held data remains actionable, so retain the legible fresh ink:
            # dim fails contrast on the band's actual dark and light surfaces.
            # Italic distinguishes stale without relying on colour or NO_COLOR.
            ink = Style(color=theme_mod.semantic_color("muted"), italic=self._custom_stale)
            text = truncate_cells(self._custom, custom_cap) if custom_cap else self._custom
            parts.append(("", text, ink))
        if "context" not in dropped:
            tokens, window = self._shown_context()
            usage = format_context_usage(tokens, window)
            if usage:
                # The one segment whose colour carries information: it warms
                # from blue through purple to red as the context fills, so a
                # session heading for compaction is visible at a glance
                # instead of having to be read. The window is passed because
                # the ramp is a union of an absolute and a proportional
                # ladder; on a 200k model the absolute rungs are unreachable
                # and the proportional half is the only thing that fires.
                #
                # BOLD on the warm rungs, because hue alone cannot carry this.
                # `signal` and `label` are 35 dE apart in normal vision and
                # 1.7 under deuteranopia (the commonest deficiency, ~6% of
                # men) — indistinguishable, so for those readers the 200k step
                # would simply not exist. Weight is orthogonal to hue, costs no
                # cells, and moves nothing in the drop ladder's arithmetic
                # since the text is unchanged. The base rung stays regular so
                # "warm" remains the marked state rather than the default.
                semantic = context_semantic_color(tokens, window)
                parts.append(
                    (
                        ICON_CONTEXT,
                        usage,
                        Style(
                            color=theme_mod.semantic_color(semantic),
                            bold=semantic != CONTEXT_COLOR_BASE,
                        ),
                    )
                )
        # UNLABELLED since 2026-09-27, at the operator's request. The segment
        # carried ``last`` because an unlabelled rate beside a live context
        # reading can read as this turn's speed, and this one is the last
        # COMPLETED call's — that distinction did not stop mattering, it stopped
        # being worth four cells of a fixed one-row band, so the glyph
        # (:data:`ICON_LAST_RATE`) is the retrospective mark now. The reading is
        # unchanged, and so is the ladder id: ``last-rate`` names the reading,
        # not the label. ABSENT rather than ``—`` when the last call measured no
        # window: ``—`` is a table-column convention and in a numeric slot it
        # reads as a broken reading, while absence is what this band already
        # does for an unpriced ``cost``.
        if self._last_rate and "last-rate" not in dropped:
            parts.append((ICON_LAST_RATE, self._last_rate, dim))
        cost = self._shown_cost()
        if cost and "cost" not in dropped:
            parts.append((ICON_COST, cost, Style(color=theme_mod.semantic_color("warning"))))
        if "duration" not in dropped:
            elapsed = self._elapsed()
            # Zero means "nothing has run yet" — an idle band should not claim a
            # 0s task. Any real turn banks at least a few ms.
            if elapsed > 0:
                parts.append((ICON_DURATION, format_duration(elapsed), dim))
        if self._fork_pending and "fork" not in dropped:
            # `note`-weight ink rather than an alarm's: a pending fork is
            # something the user asked for and is going to get, not something
            # wrong. It takes `label` — the same violet the counters use —
            # because that is what this band's other "a thing is in flight"
            # readings take, and reserving `danger`/`warning` for the two real
            # alarms is what keeps them legible as alarms.
            parts.append(
                (
                    ICON_FORK_PENDING,
                    FORK_PENDING_TEXT,
                    Style(color=theme_mod.semantic_color("label")),
                )
            )
        if self._approvals_auto and "approvals" not in dropped:
            # A BARE GLYPH, and second-to-last rather than last. It used to spell
            # out `! auto-approve always` and own the band's right edge, on the
            # argument that an alarm which slides left as siblings appear is an
            # alarm the eye has to hunt for. That argument was sound and the slot
            # is now spoken for: the session NAME is what an operator reads this
            # corner for, and 20 cells of prose about a mode that has not changed
            # since boot was crowding out the one field that says which
            # conversation this is. The glyph's column now moves with the
            # title's length — the name is inked unpadded rather than boxed
            # (see :data:`NAME_CELLS`) — but a re-title is a twice-a-session
            # event where the old reserved box was a permanent blank run, and
            # one cell of red is findable at the end of the figures run at any
            # column.
            #
            # What survives is the alarm itself, because nothing else in the UI
            # carries it for longer than a scroll: `/approvals` answers on
            # demand, the notice that latched the mode scrolls away (and `/clear`
            # deletes it), and a saved `tool_approval_mode: auto` is adopted at
            # boot with NO notice at all — see ``OperatorApp._adopt_saved_approvals``.
            # So `!` alone stays, bold, and it still means exactly what it has
            # always meant here: no tool will ask before it runs. It no longer
            # distinguishes `auto` from `always`; that was the answer to "until
            # when", which is a question worth a command rather than worth the
            # band's last segment.
            #
            # `danger`, not `warning`, and that is the D4 fix rather than a
            # preference: at one cell the ink is ALL the segment has, and in
            # `warning` it was the identical hue to `◈ $73.92` three cells away
            # (both `#e0b04b`, both 8.64:1 on the band's ground), so the band's
            # only alarm read as another figure. `danger` reads as an alarm and
            # measures 6.62:1 dark / 4.94:1 on the paper ramp, and it is the same
            # ink the `⊙` lamp takes when MCP discovery fails.
            #
            # Red in this band means NEEDS-ATTENTION, and three segments may take
            # it: this one, the `⊙` MCP lamp, and the context reading's top rung.
            # They do not conflict because each is the warmest state of a
            # DIFFERENT segment, read off the glyph that precedes it, and none is
            # a routine value — `!` means no tool will ask before it runs, `⊙`
            # means configured tools are missing, and `▦` in red means the
            # context is at or past its compaction trigger OR past the absolute
            # re-send-cost rung. Those two coincide only where the window is
            # small enough for the proportional ladder to govern. Above ~500k
            # the default absolute trigger (400k) sits BELOW the 500k red rung,
            # so under defaults a pass is due before the rung is reached and a
            # 1M session never shows red from it; only a user who raised
            # `compaction.threshold_tokens` past 500k sees red before a pass is
            # due. It is the weakest of the three
            # either way (compaction resolves it without the user acting), which
            # is why it is the only one gated behind a threshold rather than
            # being a state the segment can simply be in.
            #
            # BOLD on all three, so weight tracks "needs attention" rather than
            # tracking which segment happened to get a carrier first. The
            # context reading is bold on its warm rungs as a colour-vision
            # carrier (see the ramp), and leaving the `⊙` lamp regular made the
            # self-correcting red heavier than the one state where the agent is
            # genuinely missing tools — most visible on a narrow terminal, where
            # the ladder sheds the segments between them.
            #
            # The glyph rides INSIDE the styled text rather than in the icon slot,
            # because the loop below paints icons `dim` — which made the one alarm
            # in the band its quietest mark (4.18:1, against the same `!` at
            # 9.4:1 in the transcript).
            parts.append(
                (
                    # `! auto`, not a bare `!` (design D3): a clickable mark must
                    # say what it is, and the word is the one the banner and
                    # `/approvals` use. IN THE TEXT SLOT, not the icon slot: the
                    # icon is painted `dim` (see the loop below), which rendered
                    # the alarm grey (#979797) instead of danger — the exact
                    # regression D1 is about, reintroduced from the other side.
                    "",
                    f"{ICON_APPROVALS} auto" if self._alarm_with_word else ICON_APPROVALS,
                    # CLICKABLE: the one-click way back to "ask" (operator
                    # request, 2026-11-24 — "the mode should show somewhere
                    # visible with a one-click way back"). The `!` is already
                    # the band's only standing statement that the gate is
                    # disarmed, so the route back lives on the thing that says
                    # so rather than in a second segment the ladder would have
                    # to budget. Tightening needs no authority (it is never
                    # refused), so a stray click can only make the gate SAFER;
                    # the action runs the same `/approvals ask` a typist would.
                    Style(color=theme_mod.semantic_color("danger"), bold=True)
                    + Style.from_meta({"@click": "app.approvals_ask"}),
                )
            )
        if self._conversation_name and name_cells:
            # LAST, so the corner is the name's — the position the approval mode
            # used to hold, and the one the user asked for it in.
            #
            # `muted` and not the accent: the accent budget is spent on "what the
            # turn is on" (``local_operator.tcss`` enumerates every site), and a
            # session's name is metadata, so it takes the same secondary ink as
            # the duration beside it.
            #
            # Truncated, never wrapped: the name is model-generated or an excerpt
            # of the user's opener, so it has no natural bound, and the band is a
            # fixed two-row box.
            #
            # UNPADDED, on purpose. This segment used to reserve its full cap
            # and pay the unused cells out as blanks before its seam, so that a
            # title's length could never move a sibling's column — and every
            # title shorter than the cap bought that stability with a permanent
            # run of up to 39 blank cells between the alarm and the `‹`, which
            # read as a rendering fault (the hole is what the user reported).
            # The title changes twice in a session's first seconds and rarely
            # after; the hole was on every frame. So the segment now inks only
            # what the title measures and the right group re-flows on a
            # re-title — the reversal is priced in :data:`NAME_CELLS`'s
            # comment, and the seam stays tight against the title from both
            # sides by construction.
            parts.append(
                (
                    "",
                    truncate_name(self._conversation_name, name_cells),
                    Style(color=theme_mod.semantic_color("muted")),
                )
            )

        right = Text()
        for index, (icon, text, style) in enumerate(parts):
            if index:
                right.append(f" {_SEP_RIGHT} ", style=seam)
            if icon:
                right.append(f"{icon} ", style=dim)
            # Last-known ink, as `_left_text` explains: colour only, never width.
            right.append(text, style=dim if getattr(self, "_last_known", False) else style)
        return right

    def _liveness_slot(self, muted: Style) -> Text | None:
        """The row's LIVENESS SLOT content, or ``None`` when the slot is idle.

        The slot is reserved in every frame (``_LIVENESS_SLOT_CELLS``); this
        decides what fills it. Today that is only the last-known caption, which
        says the facts beside it are stored ones and that an owner is being
        dialled. It carries the catalogued ``tui.status.model.connecting`` word —
        the one the splash already uses for the same state — so no locale needs
        new copy.

        The caption takes `muted`, the same step as the values it qualifies, so
        it cannot become the row's brightest element (design round 1, D1 measured
        the older cut with the caption at `muted` and every value at `dim`: the
        state word out-shouted the model, context and cost figures it was
        qualifying). The glyph is deliberately absent: this state outlasts a
        healthy switch only until the bind, and a spinner inside a fixed slot
        would have to animate while the row it sits in is static.
        """
        if not getattr(self, "_last_known", False):
            return None
        return Text(
            truncate_cells(_t(tui_status.model_connecting()), _LIVENESS_SLOT_CELLS), style=muted
        )

    def _compose(
        self, left: Text, right: Text, width: int, dim: Style, *, slot: Text | None = None
    ) -> Text:
        """Left group, filler, right group — right-aligned to the band edge.

        With no right group there is nothing to align and nothing to separate, so
        the filler is not emitted at all. Padding unconditionally pushed a row
        that exactly fitted its frame `_MIN_GROUP_GAP` cells past it, on trailing
        blanks that aligned nothing.

        The right group is aligned by its INK: it spends exactly the cells its
        segments paint, the trailing name included, so the group's last inked
        cell is the band's right edge and no blank run ever sits inside it.
        The filler between the two groups absorbs whatever a short title frees
        — which is where spare cells belong, in the one gap that separates the
        groups rather than in a hole between two right-group siblings. The
        cost is that the group's columns move when the title's length changes;
        :data:`NAME_CELLS`'s comment prices that trade.
        """
        if not right.plain:
            # An EMPTY right group still leaves the slot its gap: a stored row
            # with no title, no context reading and no spend has nothing to align
            # against, and returning `left` alone dropped the caption at every
            # width on a visibly half-empty row (review R2-3).
            if (
                slot is not None
                and slot.plain
                and cell_len(left.plain) + 2 + cell_len(slot.plain) <= width
            ):
                row = Text()
                row.append_text(left)
                row.append(" " * 2, style=dim)
                row.append_text(slot)
                return row
            return left
        gap = max(_MIN_GROUP_GAP, width - cell_len(left.plain) - cell_len(right.plain))
        if slot is not None and slot.plain and gap > cell_len(slot.plain) + 2:
            # The liveness slot is painted INTO the reserved gap it already owns,
            # so it cannot move either group: the left group ends where the
            # bound frame ends it and the right group starts where the bound
            # frame starts it. Two cells of air keep it off the left group's last
            # segment, and the rest of the gap stays filler.
            filled = gap - (cell_len(slot.plain) + 2)
            row = Text()
            row.append_text(left)
            row.append(" " * 2, style=dim)
            row.append_text(slot)
            row.append(" " * filled, style=dim)
            row.append_text(right)
            return row
        row = Text()
        row.append_text(left)
        row.append(" " * gap, style=dim)
        row.append_text(right)
        return row

    def render_text(self, width: int) -> Text:
        """Public render entry (tests): segments joined, fitted to width."""
        return self._render(width)

    # -- spinner ------------------------------------------------------------
    def _spinner_interval(self) -> float:
        """Full cadence when the terminal is focused, reduced when it is not."""
        return _SPINNER_INTERVAL_S if animation_focused() else BLURRED_SPINNER_INTERVAL_S

    def _sync_spinner_timer(self) -> None:
        # One timer for every animated state: a runtime starting, a turn
        # streaming and an owner being re-dialled are never usefully
        # distinguished by cadence, and a second timer would be a second thing
        # to leak.
        animating = self._streaming or self._starting or getattr(self, "_connecting", False)
        if animating and self._spinner_timer is None:
            self._spinner_rate = self._spinner_interval()
            self._spinner_timer = self._dock.set_interval(self._spinner_rate, self._advance_spinner)
        elif not animating and self._spinner_timer is not None:
            self._stop_spinner()

    def sync_animation_rate(self) -> None:
        """Re-rate the band's spinner after a focus change.

        The band is not a ``Widget`` — it drives a ``Static`` dock — so it is
        re-rated by the app rather than by a Textual event of its own. Only a
        streaming band has a timer to re-rate; an idle one has already stopped
        and must stay stopped.

        The band re-renders on the way back to the fast rate because it carries
        the session clock and the token counts, not just the glyph: those are
        the numbers a returning user reads first, and they must be current at
        the moment the window is looked at rather than up to a second stale.
        """
        if self._spinner_timer is None:
            return
        wanted = self._spinner_interval()
        if wanted == self._spinner_rate:
            return
        self._stop_spinner()
        self._sync_spinner_timer()
        self.refresh()

    def _advance_spinner(self) -> None:
        self._spinner_index = (self._spinner_index + 1) % len(_SPINNER_FRAMES)
        self.refresh()

    def _stop_spinner(self) -> None:
        if self._spinner_timer is not None:
            self._spinner_timer.stop()
            self._spinner_timer = None
