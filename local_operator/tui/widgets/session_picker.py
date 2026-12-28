"""The ``/resume`` picker: choose a past conversation by NAME, not by hash.

Why a screen rather than a notice. The recovery list used to be printed INTO
the transcript: a block of ``<12-hex id>   3h ago`` rows that pushed the
conversation up, could not be navigated, stayed on screen after it had been
used, and left the user to retype an id they had to read off the scrollback.
Choosing a conversation is a two-way question — the app offers the options,
the user picks one — so it takes a surface that can hold a selection and hand
an answer back. That is exactly a modal screen, and it is what the trajectory
viewer already does for the other "read a list, pick a row" case.

Why names. A column of hex ids is not something anyone recognises their own
work in; the id is what the machine resumes, not what a human picks by. The
name is the session's opening user message (see
:func:`local_operator.resume.session_name`), which is both the only
per-session title on disk and the thing the user actually remembers about the
session.

The list is filterable by typing because the ids are unmemorable and the names
are not: with a hundred sessions, "asteroids" finds the one you mean faster
than paging can. Filtering narrows without reordering FOR A FIXED QUERY; a new
query re-ranks by relevance (best match first) and re-homes the cursor to the
top match, matching this app's command and ask pickers. That preserves the "a
row must not move under the cursor" invariant, because the only event that
reorders — a query change — is the same one that moves the cursor to the new
rank-0 row; a fixed query's order is byte-for-byte stable across repaints.

That statement is about the QUERY TEXT and nothing else, which is stronger than
it sounds and was briefly untrue. Every input to the row list — which tiers run,
what they admit, how the result is ordered — is a function of
``(rows, query, digests)``, so the same visible query renders identically
however the user arrived at it: typed straight through, or typed past and
backspaced back. A rule that read run history instead (which rows the previous
keystroke showed, whether a tier had latched) made the same query answer two
ways, and a user cannot know which route they took, so they could not tell
which answer they were looking at. See ``_soft_tier_wanted`` for what that cost
and why it is paid.

**The filter also searches what was SAID in each conversation**, not only its
name — see ``session/search_index.py``. Matching on the name alone meant a
session could only be found by the words in its title, so a user who could not
recall how a conversation was named could not reach it at all, however
distinctive the work inside it was. The body digest also carries the session's
title and every PAST name it was renamed away from, so a topic-pivot session is
findable by the subject it ended on. **Matching is substring plus bounded soft
matching** (prefix, word-order-independent, small-typo-tolerant), not only
exact substring — see ``search_index.soft_search_digests``. A row matched on
its body, a past name, or a soft match rather than its visible name is marked,
because otherwise it looks like a result the filter had no reason to return.

**The panes measure the terminal.** Every column here is a cell count derived
from the screen, not a constant: the first cut shipped a fixed 78-cell card
that a 70-column terminal simply clipped, which amputated the id column
mid-token and left a truncated hex string that still looked like a valid id —
the one field a user copies into ``/resume <id>``. Below the width the id
needs, the id column is DROPPED rather than cut, and the age after it. The
same applies down: the chrome is reserved first and the list takes what is
left, so a short terminal loses list rows (which scroll) instead of the
filter row (which is the only place the picker says how to get out).

**Three panes, one filter row, and one arithmetic.** The list and the
conversation preview sit side by side at :data:`STACK_BELOW_COLS` columns and
wider, and stack below it; the filter row spans the screen under both. The
geometry is planned once, in :func:`plan_layout`, and every painted column is
MEANT to be a view of that plan — Q1/design D2 is what it cost when the two
were computed separately (the painted name field narrowed where the plan was
monotone). The design is reached by prototype: three structurally different
layouts were built against the real store and judged from rendered frames.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal
from textual.screen import ModalScreen
from textual.widgets import Static

from local_operator.ansi import strip_control_sequences

# i18n: this picker's notices, placeholder and counter copy is user-facing,
# extracted so a locale can carry it; `_t` is bound BELOW the whole import
# block so no later import reads as not-at-top (E402, the earlier slice's
# CI failure). The counter's ` of ` reuses the existing picker separator
# key rather than minting a second spelling of the same bytes.
from local_operator.i18n.keys import tui_session_sidebar as _ss_keys
from local_operator.i18n.keys import tui_small as _x
from local_operator.i18n.text import tr
from local_operator.paths import config_dir

# The row's searchable text (``fork_haystack``) and the search itself both live
# in ``session_search`` now: two spellings of "what text does this row have" is
# how one surface ends up finding a fork the other cannot.
from local_operator.resume import SessionRow, format_age
from local_operator.session.preview import (
    AGENT_OPENED_MARK,
    GAP_TEXT,
    USER_GUTTER_MARK,
    SessionPreviews,
    clip_to_height,
    demark,
    grep_context,
    opener_gutter,
    wrap_turns,
)
from local_operator.session.search_index import SoftSearchIndex, search_digests
from local_operator.tui import theme as theme_mod
from local_operator.tui.terminal_title import SPINNER_FRAMES, SPINNER_INTERVAL_S
from local_operator.tui.widgets.tool_card import truncate_cells

_t = tr("tui.small")
_t_ss = tr("tui.session_sidebar")  # i18n: ignore i18n namespace identifier


def _cloud_locality_label() -> str:
    """Inline cloud locality label (`location_cloud_inline`) for picker rows."""
    return _t_ss(_ss_keys.location_cloud_inline())


logger = logging.getLogger(__name__)

#: The narrowest terminal this picker still draws something usable in. The
#: full-screen redesign has no maximum to pair with it — the panes take the
#: terminal — but the floor survives because the shed ladders are tested
#: against it: it is the width at which the key hints must still state the way
#: out (``test_the_way_out_is_stated_at_every_width_the_picker_supports``).
PICKER_MIN_WIDTH = 30

#: Name column floor. Below this a name is not identifiable, so the id and then
#: the age give up their cells first — they are lookup keys, and the name is
#: the thing being looked up.
NAME_MIN_CELLS = 16

#: What both empty surfaces say when the picker has nothing to offer: the
#: card's own body, and the notice ``/resume`` prints instead of opening it.
#: ONE string because the two are the same statement made in two places, and
#: they contradicted each other the moment either was edited alone.
#:
#: It names WHOSE sessions rather than claiming none exist. Delegated subagent
#: runs share the directory and are deliberately unlisted, so on a machine
#: whose only surviving sessions are children — reachable through retention,
#: which evicts the older parent before its newer children — "no previous
#: sessions" was false and told the user nothing about why.
#:
#: It must also FIT. The picker is full-screen now, so there is no fixed cap to
#: measure against — but the constraint did not go away, it moved: this string
#: is the RESULTS PANE's empty body, and that pane is a fraction of the
#: terminal (``plan_layout``). The first wording ran to 76 cells and hung two
#: past the rule of the 74-cell card this replaced; at 80 columns the pane is
#: narrower still. It wraps rather than truncating (``_wrap_cells``), because
#: the "subagent runs are not listed" clause is the EXPLANATION and not
#: decoration. Anything edited here is measured against the narrow case.
RESUME_EMPTY_NOTICE = "no conversations of yours to resume — subagent runs are not listed"

#: Below this terminal width the two panes STACK vertically.
#:
#: MEASURED BY A SWEEP, NOT DERIVED ON PAPER, and that distinction is the whole
#: reason this constant has a docstring: deriving it is exactly how design
#: round 2 produced the D16 BLOCKER. The value is the smallest width at which
#: the RENDERED side-by-side name field reaches :data:`NAME_MAX` and so stops
#: being narrower than the stacked field at that same width.
#:
#: Not the value the same arithmetic predicts on paper: the rendered pane comes
#: out 2–3 cells narrower than ``split × cols`` because the preview's
#: ``border-left`` and both panes' ``padding: 0 1`` are taken before the text
#: width, and Textual's ``fr`` resolution rounds. Re-run the sweep after
#: touching :data:`LIST_FR`/:data:`PREVIEW_FR` or any fixed column, because all
#: three move this number.
#:
#: 161, raised from 159 when :data:`SOFT_GUTTER_CELLS` became an unconditional
#: reservation. That is this docstring's own instruction being followed rather
#: than a retuning: the gutter is a fixed column, so the sweep was re-run and
#: the width at which side-by-side reaches :data:`NAME_MAX` moved by two. A
#: reviewer found the previous pairing — gutter reserved, constant left at 159
#: — as a 64 -> 63 name shrink at the flip on the query path, which is exactly
#: the D16 BLOCKER reappearing from the constant and the layout disagreeing.
#:
#: 165, re-swept for the picker's own outer inset. The inset takes
#: ``2 * PICKER_INSET_COLS`` cells off both layouts at a given terminal width,
#: so the width at which the side-by-side field reaches the cap moves out by
#: four and the switch has to follow it: left at 161 it re-created the 64 -> 62
#: shrink at the flip on BOTH query paths — the constant and the layout
#: disagreeing again, this time by four columns instead of one. The inset is
#: symmetric between the two layouts, so this is the whole of what it moves
#: here; the SWEEP is what says so rather than the argument (measured: the
#: smallest side-by-side width with ``name_width == NAME_MAX`` is 165, and 166
#: onwards is flat at 64).
STACK_BELOW_COLS = 165

#: Cells the name column is capped at: the longest of the 141 real session
#: names (p95 48, p99 53, max 64), measured in CELLS rather than characters.
#:
#: THIS CAP IS WHAT MAKES THE BREAKPOINT SOUND. It is not cosmetic, and
#: removing it reopens round 2's BLOCKER. Uncapped, the fields are
#: The sentinel the picker dismisses with when its chrome row's `asks: N` is
#: pressed (round 2: U2). Distinct from every session id, which is a directory
#: name — the results this screen can otherwise return.
PICKER_FLEET_ASKS = "\x00fleet-asks"

#: ``stacked = W − chrome`` and ``side-by-side = split×W − chrome``, so stacked
#: gains a full cell per terminal column while side-by-side gains only
#: ``split``: their gap DIVERGES without limit (at split 0.6, −64 cells at
#: W=160 and −128 at W=320), and **no breakpoint value can satisfy** "side-by-
#: side is never narrower than stacked would be at the same width". Raising the
#: breakpoint is unsatisfiable, not merely expensive.
#:
#: A cap makes both layouts SATURATE at the same value, so past the width where
#: side-by-side reaches it the two fields are exactly EQUAL and the invariant
#: holds for every larger width. 64 is chosen because 0 of 141 real names
#: exceed it: at the cap nothing truncates, so equal fields also means equally
#: zero truncation rather than equally bad. Design round 3 measured the result:
#: capacity 53 → 69 → 69 → 69 → 69 across 80 → 180, zero shrink events.
#:
#: THE ONE EXCEPTION TO "NEVER NARROWS", stated here because an invariant with
#: an undocumented exception is an invariant nobody can check: the name DOES
#: give up 14 cells at the width where the id column first fits (72 on this
#: store's measurements). That is a deliberate trade rather than the D16
#: defect — the id is the field a user copies into ``/resume <id>``, so it
#: appears as soon as there is room for it — and it is PINNED by
#: ``test_the_name_field_never_narrows_as_the_terminal_grows`` rather than
#: excused: that test asserts the narrowing happens at exactly one width, that
#: the width is the id flip, and that it is the same width whether or not a
#: query is active. The last clause is the load-bearing one; see
#: :data:`SOFT_GUTTER_CELLS`.
NAME_MAX = 64

#: p75 of the 141 real session names (median 33, p90 43, p95 46). Gates whether
#: the id column is shown: the id is worth its 14 cells only while the name
#: still clears the length three quarters of real names fit inside.
NAME_P75 = 39

#: The side-by-side split, in the LIST's favour (60/40). Round 2 had this
#: backwards at 2fr/3fr — the pane that TRUNCATES got the minority share while
#: the preview showed visible slack (measured at 140: an 83-cell pane drawing a
#: 76-cell rule beside a 56-cell list truncating 33% of its names).
LIST_FR = 3
PREVIEW_FR = 2

#: Stacked-layout row split: a fraction with clamps, not a fixed count. A fixed
#: preview height either starves the list on a 24-row terminal or wastes half
#: of a 50-row one. ``PREVIEW_MIN`` is 3 header lines + 1 rule + body — below
#: it the pane shows metadata and no conversation; fewer than ``LIST_MIN``
#: rows is a menu, not a list.
#:
#: Stacked the PREVIEW takes the majority share (T3): at a third plus a 14-row
#: cap the list hoarded 41 of 55 content rows on a 60-row terminal. The cap
#: went with the third — ``PREVIEW_MAX`` has no reader left once the share is
#: proportional, and an unread cap is an invitation to re-cap, so it is deleted.
PREVIEW_MIN = 8
LIST_MIN = 6
LIST_FR_STACKED = 3
PREVIEW_FR_STACKED = 7

#: How stale a live marker may be while the picker is open. The spinner keeps
#: advancing at ``SPINNER_INTERVAL_S`` (motion), but the DATA behind the markers
#: — `registry.scan()` plus `read_index()` — is re-read at this cadence instead
#: of on every frame.
#:
#: Sized against what the markers can actually say, not against taste: the
#: states they report come from heartbeat recency, whose own resolution is
#: 45 s (``HEARTBEAT_TIMEOUT_S``), so a 1 s refresh is 45× finer than that
#: signal and no transition can be shown late at a scale a reader could
#: notice. It still bounds the cost — 12.5 scans/s became 1 — and it keeps the
#: repaint-on-change guard (`_tick`) working, which is what makes a row that
#: REORDERS (a session parking on a gate, with nothing animating) reach the
#: screen.
LIVE_REFRESH_INTERVAL_S = 1.0

#: The narrowest TEXT width the pane's arithmetic will work in. Below this the
#: measured content width wins instead (see ``_pane_width``): the floor exists so
#: the rule length and the wrap width cannot degenerate, not to claim cells the
#: widget does not have.
PREVIEW_MIN_TEXT = 20

#: The preview header rows that are NEVER shed: the name, the two clocks and
#: the rule. The ``model · cwd`` row on top of these is optional (D7 — it is
#: omitted entirely when the row has no checkpoint), which is what makes it the
#: row the pane sheds when the plan's floor is all it has: reserving it there
#: left the pane painting its whole header and not one line of the conversation
#: (UX round 1, U5's shape, one row further down).
PREVIEW_HEADER_BASE = 3

#: The fewest preview rows that can draw a HEADER AND A LINE OF CONVERSATION.
#: The value is the WORST-CASE header — ``PREVIEW_HEADER_BASE`` plus the
#: optional ``model · cwd`` row — and one body line, so five rows is the floor
#: at which the pane is worth the rows it costs; below it the list takes them
#: (UX round 1, U5). It is deliberately NOT relaxed to ``PREVIEW_HEADER_BASE``
#: now that the pane sheds that row: the floor is the LAYOUT's contract about
#: how many rows the pane may have, and the shed is the PANE's answer for the
#: smallest row it is given, not a licence to give it fewer.
PREVIEW_DRAW_MIN = 5

#: Cells/rows the app-wide ``Screen { padding: 1 }`` takes off every screen's
#: content box, PER SIDE, and the one Python-side statement of it.
#:
#: Stated rather than left as the literals this arithmetic used to carry,
#: because an inset that drifts from the sheet is INVISIBLE: Textual clips
#: silently, so a plan one cell optimistic paints a row the container wraps onto
#: a second line and pushes a row off the bottom, and nothing reads back that it
#: happened. ``test_the_inset_matches_the_painted_frame`` is what reads the sheet
#: back and fails when the two disagree.
SCREEN_INSET = 1

#: The picker's OWN outer inset, per side: the Python side of the stylesheet's
#: ``padding: 1 2`` on ``.session-picker``. ONE ROW, TWO CELLS, and the
#: horizontal figure is the app's existing unit for a floating read surface
#: rather than a new one — ``/copy``'s card carries ``padding: 1 2`` on this same
#: overlay ground, and ``/move``, this picker's declared twin, already does too.
#: Matching them shares the app's 2-CELL PADDING UNIT rather than inventing a
#: fourth inset. Together with ``SCREEN_INSET`` the picker's CONTENT sits 2 rows
#: and 3 cells inside the terminal on every side — content and not ground:
#: the panel's own background still fills the whole box ``Screen`` gives it
#: (unlike the two cards, which are centred and content-sized and so sit further
#: in, at col 10 / row 7 in the 100x30 frame). The sheet's comment carries the
#: measurement and why the reading still reads as breathing room.
#:
#: WHY THE PANEL CARRIES IT RATHER THAN THE PANES: the picker is FULL-SCREEN
#: (``width: 100%; height: 100%``, deliberately no cap of its own), so without
#: this its text, its row bands and its divider rules ran to within one cell of
#: every edge and read as content that had run out of room. The inset is spent
#: out of the panes' budgets in :func:`plan_layout` and never out of the filter
#: row, which is the one row that says how to leave.
#:
#: AND AT THE SHORTEST HEIGHTS THE ROW COMES OUT OF THE PANE ITSELF: the preview
#: is drawn only from ``LIST_MIN + PREVIEW_DRAW_MIN`` content rows, so at 40x15
#: the frame paints 10 list rows and the filter row where it used to paint 6 list
#: rows beside a 6-row preview. Measured, deliberate, and the trade this row was
#: asked for — but it is the first thing a review of a short-terminal frame will
#: see, so it is written down here rather than discovered there.
PICKER_INSET_COLS = 2
PICKER_INSET_ROWS = 1

#: The whole inset per side between the TERMINAL and the box the panes are drawn
#: into. ``plan_layout`` takes a terminal size (``STACK_BELOW_COLS`` is a
#: terminal width, and every caller passes the app's own size), so this is what
#: it subtracts; :meth:`SessionPickerScreen._layout` adds it back when it states
#: a MEASURED content box in the terminal terms this arithmetic is written in.
OUTER_INSET_COLS = SCREEN_INSET + PICKER_INSET_COLS
OUTER_INSET_ROWS = SCREEN_INSET + PICKER_INSET_ROWS

#: The filter row. It spans the container rather than either pane, so it is not
#: part of the panes' column budget and is charged against their row budget here
#: instead of being folded into the inset above.
FILTER_ROWS = 1

#: The most characters one paste contributes to the filter query.
#:
#: A bound on COST, not on display: the row ellipsises past its own width anyway,
#: and a session NAME is capped at :data:`NAME_MAX` characters, so nothing past
#: this could have matched one. What it bounds is the soft tier, whose cost is
#: linear in the query's TOKEN count — measured on a 300-session / 725 KB digest
#: store, 16 tokens cost 26 ms, 1,235 cost 1.98 s and 11,111 cost 17.7 s, against
#: a shipped store of ~640 sessions and ~180k digest tokens. Typing cannot reach
#: those numbers: it pays for the search a character at a time and the user stops
#: long before. A clipboard dump arrives all at once, and the search runs on the
#: UI thread inside the repaint, so an unbounded one freezes a modal whose only
#: exit is a key that frozen loop never reads. 200 characters is ~30 tokens —
#: the same order as ``sanitize_prompt_line``'s 500, and well past any phrase a
#: body search wants.
PASTE_QUERY_MAX_CHARS = 200

#: Bidi formatting controls, removed from a pasted query.
#:
#: ``strip_control_sequences`` deliberately preserves Cf format characters — ZWJ
#: holds an emoji sequence together and a stripped one would break a session name
#: that legitimately contains it. The OVERRIDES are different: U+202E reverses the
#: rendered order of everything after it, so a pasted ``secret\u202egnp.terces``
#: paints as ``secret.png`` in the filter row and in ``no match for "…"``. ``on_key``
#: cannot admit them (``isprintable()`` is False for every one), so paste is the only
#: route in, and this is the same spoof ``sanitize_prompt_line`` escapes by name.
#:
#: DELETED rather than escaped: that function's ``\uXXXX`` escaping is right for a
#: line whose whole job is to be read literally, but this string is a SEARCH NEEDLE —
#: escaping every Cf turns a pasted ZWJ emoji name into a needle that matches the row
#: it was copied from 0 times (measured). ZWJ, ZWNJ and the rest survive.
#:
#: The three bidi MARKS — U+061C (ALM), U+200E (LRM), U+200F (RLM) — are deliberately
#: NOT here, though they carry Unicode's ``Bidi_Control`` property. Their bidi classes
#: are ``AL``/``L``/``R``: they nudge the ordering of neighbouring NEUTRALS and cannot
#: reverse a run, which is the only thing this deletion exists to stop. Measured
#: against two independent bidi engines, the marks' whole reachable effect on a
#: plausible session name is transposing adjacent digits, while U+202E turns
#: ``secret\u202egnp.terces`` into a rendered ``secret.png``. They are also ORDINARY
#: CONTENT in real RTL text: deleting them made a session named
#: ``"report\u200f 2024 launch"`` match its own row 0 times — the same breakage the ZWJ
#: counter-test above exists to prevent, and the reason the criterion here is
#: "reverses rendered order", not "holds the Bidi_Control property".
PASTE_BIDI_CONTROLS = dict.fromkeys(
    [
        0x202A,  # LEFT-TO-RIGHT EMBEDDING
        0x202B,  # RIGHT-TO-LEFT EMBEDDING
        0x202C,  # POP DIRECTIONAL FORMATTING
        0x202D,  # LEFT-TO-RIGHT OVERRIDE
        0x202E,  # RIGHT-TO-LEFT OVERRIDE
        0x2066,  # LEFT-TO-RIGHT ISOLATE
        0x2067,  # RIGHT-TO-LEFT ISOLATE
        0x2068,  # FIRST STRONG ISOLATE
        0x2069,  # POP DIRECTIONAL ISOLATE
    ]
)

#: Horizontal whitespace a paste may carry at its edges and keep as one space.
#:
#: ``str.split()`` folds interior runs AND drops the edges, which silently welds a
#: column-selection copy onto what the user already typed: ``"parser"`` + ``" crash"``
#: became ``"parsercrash"`` and matched nothing. Line breaks are not in here on
#: purpose — a trailing newline is a clipboard artifact, not content, and must not
#: leave a trailing space.
PASTE_EDGE_SPACE = " \t"

#: Rows between the bottom of the panes' text and the box the real-stylesheet
#: height test measures (``.session-picker``'s own ``region``), MEASURED as
#: ``region.height - cols_h``: the filter row plus the PANEL's own two padding
#: rows — ``FILTER_ROWS + 2 * PICKER_INSET_ROWS``.
#:
#: The SCREEN's two inset rows are deliberately NOT in here. ``region`` is a
#: widget's BORDER box, and the screen's padding lies outside it, so those two
#: rows are already absent from both sides of the comparison; counting them would
#: assert a clip that cannot happen — the arithmetic claiming room the paint does
#: not have, one row the other way. Written as the decomposition rather than as
#: the number, because the two agree only while
#: ``SCREEN_INSET == PICKER_INSET_ROWS`` (both 1 today): move either and this
#: sentence has to move with it instead of justifying 3 by luck.
#:
#: It has a reader rather than a legacy: the real-stylesheet height test adds it
#: to the composed line count to check nothing is clipped
#: (``test_the_panes_fit_the_terminal_at_every_height_on_the_real_stylesheet``).
#: Textual clips SILENTLY — rows past the region are simply not drawn and nothing
#: reads back that it happened — so that test is the only thing standing between
#: a layout change and an invisible clip. 3 is the EXACT value rather than a
#: slack term: the panes' rows are capped at ``cols_h`` and the card's region is
#: ``cols_h + FILTER_ROWS + 2 * PICKER_INSET_ROWS``, at every height.
CARD_PADDING_ROWS = 3

#: The cursor glyph, matching the command picker's. A caret plus a row ground
#: rather than a reversed row: the transcript behind this card is dim, and a
#: block of inverted colour reads as a selection the user made rather than as
#: the position they are on.
CURSOR = "❯"
#: Cells the cursor gutter always occupies, so names start at one column.
GUTTER_CELLS = 2

#: Prefix on a row the filter admitted because the query appears in the
#: CONVERSATION rather than in the visible name.
#:
#: Two cells wide (``cell_len`` measured, not assumed), and a plain typographic
#: quote rather than an icon-set glyph, so it costs the same width in every
#: terminal and is present in any font that can already draw the curly quotes
#: this app's own prose uses.
#:
#: A QUOTE mark rather than the `·` first shipped: the footer on this same
#: card uses `·` as its separator forty cells below, and one glyph meaning
#: "and also" in the chrome and "found inside this conversation" in the list
#: is a collision the reader has to resolve every time (D4). A quote reads as
#: "something was said here", which is what the mark actually means.
BODY_MATCH_MARKER = "” "

#: Prefix on a FORK that is still wearing the title it inherited from its
#: parent, drawn in its own reserved column AHEAD of the name.
#:
#: A PREFIX and not a suffix, and that is the whole point of it. The first
#: shipped form spliced ``(fork)`` onto the end of the name, inside the name
#: field — where it is the first thing an ellipsis eats. The name is condensed
#: to ``resume.NAME_MAX_CHARS`` (64) before this module ever sees it and the
#: card's name column measures 48 cells at 100 columns, so any title over ~40
#: characters lost the mark at EVERY terminal width, not just narrow ones. On
#: this machine's real store 17% of titles exceed that, so roughly one fork in
#: six rendered byte-identical to its parent — the exact twin-row confusion the
#: mark exists to resolve, and long descriptive titles are the ones users fork
#: from most. At 70 columns the suffix additionally ran straight into the age
#: column with no separating gap.
#:
#: In the fixed chrome ahead of the name, nothing truncates it: the ellipsis
#: now eats the tail of the title instead of the metadata about the row.
#: Verified at 80 and 70 columns against the real app (docs/evidence/fork-ux).
#:
#: Seven cells (``"[fork] "``), reserved for EVERY row whenever any row in the
#: result set is forked, exactly as the body-match marker reserves its column
#: and for the identical reason — see ``plan_columns``.
FORK_MARKER = "[fork] "

#: A live ``lop exec`` run: a machine-driven session, not a terminal someone is
#: sitting at.
#:
#: These rows are not new — since #804 every ``lop exec`` publishes an ordinary
#: attachable record, and ``decorate_rows(include_live=True)`` has been folding
#: them into this list ever since. What was missing is that they rendered
#: IDENTICALLY to a conversation the user started: same glyph, same "Ready".
#: Two facts make that worth a tag rather than leaving it implicit.
#:
#: * **They are somebody else's work**, in the same sense a subagent directory
#:   is — a supervisor composed the prompt. Resuming one is legitimate (that is
#:   what an attachable record IS) but it is a deliberate reach, not the row a
#:   user means when scanning for the conversation they had this morning.
#: * **They are ephemeral by design.** ``exec_control`` calls its records
#:   "deliberately ephemeral": a fast one-shot can be published and reaped
#:   between the paint and the Enter. A row vanishing under the cursor reads as
#:   a bug unless the row said what it was.
#:
#: Follows :data:`FORK_MARKER`'s form exactly — a bracketed word before the
#: name, reserved as fixed chrome for the whole result set, painted `dim` as
#: metadata about the row rather than part of the title — because it makes the
#: same kind of statement about the same column, and a second visual vocabulary
#: for "this row is qualified" would be the defect that pattern exists to avoid.
#:
#: Deliberately NOT a state glyph: the state column answers "what is it doing",
#: which an exec run answers exactly like any other session (busy, idle, needs
#: you). This answers "what KIND of thing is it", which is orthogonal, and
#: folding it into the glyph would make the two unaskable at once.
EXEC_MARKER = "[exec] "

#: The archived column's mark. Same family and width as the two above, and
#: reserved on the same result-set terms: it is only ever non-empty while the
#: reveal toggle is on, so a user who never archives never pays its cells.
ARCHIVE_MARKER = "[archived] "

#: The record kinds this picker TAGS. ``"tui"`` is the unmarked default — the
#: overwhelming majority, and tagging it would put a badge on every row to say
#: "normal" — and ``"daemon"`` is deliberately absent for now: the phone daemon
#: does not publish per-session records this list reads, so a tag for it would
#: be untested chrome. Adding a kind here is one entry plus its marker.
TAGGED_KINDS = frozenset({"exec"})

#: The needs-you mark: this session has parked a question and is holding a
#: runtime resident until somebody answers it. The one marker here that is
#: about the USER's attention rather than the session's state, which is why it
#: is the only one that also reorders the list.
NEEDS_YOU_MARKER = "!"

#: The high-priority agent notify mark: U+25B4 (BLACK UP-POINTING SMALL
#: TRIANGLE), single-cell (``cell_len == 1``, EAW=Neutral), painted in
#: ``warning`` for unread ``notify(priority="high")`` rows in ``Needs you``.
HIGH_NOTIFY_MARKER = "▴"

#: A session with wakes armed. Dormant wakes (a stopped session) render the
#: same glyph a step quieter rather than a different one: it is the same fact
#: about the session, qualified.
#:
#: ONE CELL, like every other marker here, and that is a constraint rather
#: than a preference: the column reserves ``STATE_COL_CELLS`` for glyph plus
#: separator, so a two-cell glyph consumes the separator and the name starts
#: flush against it. The first spelling was ⏰ (two cells) and rendered
#: ``⏰Morning standup notes`` while every other row had its space — caught
#: in the rendered frame, not by a test.
WAKE_MARKER = "◷"

#: HER mark: the built-in chief of staff, wherever a list names her.
#:
#: ``⇈`` (U+21C8 UPWARDS PAIRED ARROWS) is the closest single-cell glyph to
#: the product mark (two chevrons up, R4): the column already speaks a
#: doubled-arrow language (``›``/``»`` are the one-cell cursor pair and ``⇉``
#: means delegated work), and this is that doubling pointed up — Aida's own
#: direction. ONE CELL for the reason WAKE_MARKER documents at length.
#:
#: WHERE IT PAINTS, and the deviation is deliberate (design round 1, D1): as a
#: prefix on her NAME (the ``[fork]``/``[exec]`` precedent for per-row
#: qualifiers), not a new fixed column. A new column would shift every row's
#: title column; a name prefix shifts only her own row's title, and the mark
#: is permanent for her — it never appears or disappears, so nothing reflows.
AIDA_MARKER = "⇈"


def aida_row_id(config_dir: Path | None = None) -> str | None:
    """Her session id for the LIST surfaces, or ``None`` on a bare install.

    One small-file read per LIST BUILD, never per row — the same rule the
    archive index states for itself. Best-effort by contract: an identity mark
    is decoration, so any failure answers ``None`` and every row renders
    exactly as it did before her.
    """
    try:
        from local_operator.aida import state as aida_state
        from local_operator.paths import config_dir as resolve_config_dir

        root = config_dir if config_dir is not None else resolve_config_dir()
        return aida_state.session_id_of(root)
    except Exception:  # noqa: BLE001 — decoration, never a render dependency
        return None


#: An attached session — another terminal is already watching it. Resuming is
#: still fine (that is what a viewer IS now), but the user should know they
#: will not be alone in there.
ATTACHED_MARKER = "○"

#: A parent whose own turn is NOT running while it still owns work it delegated
#: — ``1 subagent running``, or children parked waiting for a capacity slot.
#:
#: WHY IT NEEDS A GLYPH AT ALL. The state was reachable before this mark existed
#: and rendered as ``●``/"Ready": ``ServingSessionHandle.is_conversationally_active``
#: deliberately excludes subagents from the busy bit (publishing residency there
#: made every live session claim to be working), so a parent that delegated and
#: then stopped talking decorated as idle, and the picker — the one surface where
#: a user can see the whole fleet — said "nothing is happening here" about the
#: sessions with the most work in flight. Ink alone could not have fixed it: this
#: column is read at a glance and ``muted`` against ``dim`` measured 1.90:1
#: (see ``IDLE_MARKER``), so the state needs its own SHAPE.
#:
#: ``⇉`` (U+21C9 RIGHTWARDS PAIR OF ARROWS) — a NEW mark in this column, so
#: the argument for it is its idiom rather than its precedent. The sidebar that
#: draws this column already speaks a doubled-arrow language: the cursor is
#: ``›`` and the row being opened is ``»``, one cell each in the same ink, and
#: ``⇉`` is that same doubling applied to "work moved onward to children". The
#: desktop surface names this idea separately and in its own idiom (``Share2``,
#: the icon on the trace's own "Delegated work" label); the two are deliberately
#: not the same codepoint, because each surface draws with its own font stack.
#:
#: THE SHAPE HAS TO SURVIVE THE COLUMN, which is where the crowding argument
#: comes in: this column already carries ``◷``, ``○``, ``●``, ``!``, ``⊘``,
#: ``≈`` and the completion marks, and the design work that settled ``⊘``/``≈``
#: (see ``COMPLETION_MARKERS``) is the standard to meet — no two shapes in the
#: column may share a stroke direction. ``⇉`` is the only arrow-shaped
#: silhouette here, and it is further separated from the one other mark that
#: means "work is happening now" by being STATIC: ``busy`` owns the spinner and
#: animates, this does not, so the two cannot be read as one state even at the
#: moment a spinner frame happens to look like an arrow. Adding a second
#: ANIMATION was the rejected alternative for exactly that reason — two
#: animations would make two states mean one thing in the column where the
#: motion is the signal.
#:
#: STATIC, in the ``accent`` ink the busy spinner uses — because the two are the
#: same kind of fact (the session has live work) and the difference is WHO is
#: doing it, which is the shape's job. ONE CELL, like every marker here, and a
#: constraint rather than a preference: the column reserves ``STATE_COL_CELLS``
#: for glyph plus separator, so a two-cell glyph eats the separator and the name
#: starts flush against it (the ⏰ spelling of ``WAKE_MARKER`` did exactly that,
#: caught in a rendered frame). Verified one cell with ``rich.cells.cell_len``
#: AND by rendering, not by assuming Menlo covers it — the frame captured for
#: this change is the evidence for both.
DELEGATING_MARKER = "⇉"

#: A runtime that is up and warm with NOBODY watching it. A DIFFERENT glyph
#: from ``ATTACHED_MARKER``, not the same one in a quieter ink: round 1 (D6)
#: measured `muted` against `dim` at **1.90:1**, below any threshold for
#: telling two states apart (WCAG's 3:1 non-text floor is the comparison), and
#: invisible on a mismatched palette or to a reader with reduced colour
#: discrimination. "Someone else is watching" and "nobody is, it is just warm"
#: are two different facts, and DESIGN §10 assigns them different glyphs.
#:
#: Filled against the hollow ``○`` so the pair reads as a presence contrast at
#: a glance rather than as a brightness one. One cell, like every marker here.
IDLE_MARKER = "●"

#: A live pid whose heartbeat went stale. Distinguished from cold because the
#: remedy differs: a wedged session is one to `lop stop`, not to reopen.
#:
#: ``≈`` (U+2248 ALMOST EQUAL TO), NOT ``✗``, because the state is not a
#: failure and the mark must not say it is. ``✗`` was
#: ``COMPLETION_MARKERS["error"]`` — a turn that FAILED — so a wedged row drawn
#: with it was byte-identical, glyph AND ink, to a row whose last turn broke:
#: the operator read a working session as a failed one, which is the report this
#: glyph answers. ``≈`` says what the evidence supports. The owner has not
#: REPORTED: ``registry.classify`` is explicit that a stale beat is not a verdict
#: on the process (measured on the reference host at 105.8 s and 205.8 s gaps
#: with CPU still advancing), and "approximately equal" is the typographic mark
#: for exactly that. The product already reads it that way elsewhere — the cost
#: row prints ``≈ list price × tokens`` — so this reuses a meaning rather than
#: inventing one.
#:
#: ONE CELL, like every marker here, and a shape nothing else in the column
#: shares: the wave is the only horizontal-stroke glyph in the set. That matters
#: more than the ink, because the CVD simulation below collapses ``warning`` and
#: ``danger`` into two near-identical olives — ink is reinforcement, shape is the
#: signal. Rings (``◌``/``◍``) and quadrant circles (``◔``/``◕``) were rejected
#: for crowding ``○``/``●``/``◷``, ``⚠`` because danger ink and the tool cards
#: already own it, ``⋯`` because it means "still going", and ``~`` because the
#: picker's soft-match gutter has it. Verified one cell with
#: ``rich.cells.cell_len`` like every marker above.
WEDGED_MARKER = "≈"

#: An unacknowledged completion, by kind. The sidebar paints these over the
#: live-state glyph for a row whose last turn finished unread; they live here
#: beside the other markers so one module owns the list's whole glyph
#: vocabulary and a future author can see at a glance which cells are taken.
#:
#: ``⊘`` for interrupted is NOT a new invention — it is the glyph this
#: codebase ALREADY uses for that exact state everywhere else it renders an
#: outcome: ``tool_card.ICON_INTERRUPTED``, the subagent panel's
#: ``⊘ cancelled`` and ``session_presentation``'s "shut `interrupted ⊘` row".
#: The sidebar was the lone surface collapsing interrupted into ``✗``, so this
#: removes a second vocabulary rather than adding one. ``tool_card``'s contract
#: — "``✓``/``✗``/``⊘`` separate success, failure and interruption without a
#: single colour" — is the reason the fix is a SHAPE and not a tint: a design
#: round on the neighbouring markers measured `muted` against `dim` at 1.90:1
#: and rejected distinguishing two states by ink alone, and an interruption
#: against a failure is exactly that comparison.
#:
#: WHY SHAPE IS THE SIGNAL AND INK IS ONLY REINFORCEMENT — the measurement,
#: so the next author choosing a marker does not have to re-derive it. A design
#: round simulated colour-vision deficiency over these three inks:
#:
#: ===========  =========  ==============  ============
#: ink          actual     deuteranopia    protanopia
#: ===========  =========  ==============  ============
#: ``warning``  ``#e0b04b``  ``#bfbf47``   ``#b6b64b``
#: ``danger``   ``#ef8078``  ``#aaaa73``   ``#929278``
#: ``success``  ``#57c785``  ``#afaf87``   ``#bebe84``
#: ===========  =========  ==============  ============
#:
#: Three near-identical olives. For a deuteranope these rows are told apart by
#: ``⊘`` against ``✗`` against ``✓`` and by NOTHING ELSE — the hue separation
#: that carries them for trichromatic vision (36.6° dark, 34.1° light) simply
#: is not there. So a tint-only fix for the interrupted-wears-the-error-mark
#: bug would have shipped a change that a colour-blind reader cannot see at
#: all. Any future state added here must earn a distinct GLYPH; recolouring an
#: existing one is not a fix.
#:
#: CONSTRAINT — ``warning`` is a THREE-MEMBER class, not a synonym for
#: "answer this gate". ``NEEDS_YOU_MARKER`` (``!``), ``interrupted`` (``⊘``)
#: and ``WEDGED_MARKER`` (``≈``) resolve to the identical fill and can sit rows
#: apart in the same list. That is intended: all three mean the same thing,
#: *this row is not merely resting — look at it*, instantiated as needs-you
#: (``!``), unfinished work (``⊘``) and not-answering (``≈``).
#:
#: The THIRD member is a DECISION, not a free slot, and this comment is where
#: that decision is recorded. The rule it replaces said a third amber marker
#: "needs a design round" — the concern being that the eye groups several
#: states as one before it resolves any shape. That round was held and its
#: finding is that these three silhouettes are pairwise LARGE: a thin vertical
#: bar with a dot (``!``), a slashed ring (``⊘``), two horizontal waves
#: (``≈``). No two share a stroke direction, and the pair that WOULD have
#: crowded the class — two rings, which is why the ring candidates were
#: rejected for ``≈`` — is not in it. The capacity rule exists to stop the
#: cluster reading as one blob; three shapes this different are not that
#: failure, and the render that settled it is the mixed-state column frame
#: captured for the change that added ``≈`` — re-renderable in one command with
#: the rig named in the PR (``~/workspace/lop-wedged/column_shot.py``), and
#: reproduced independently by three review rounds. It is NOT attached to that
#: PR: GitHub's asset-upload endpoint answers 404 to a token and this harness has
#: no file-picker path, so the frame is named rather than embedded. Review round
#: 1 (F5/D1/U5) caught this comment asserting an attachment that did not exist;
#: the fix is here, in the claim, because the substance was never the problem.
#:
#: ``≈`` is also not new to this UI, which a fourth candidate's author should
#: weigh rather than rediscover: ``session_panel.py`` already renders it twice
#: (``≈ estimated tokens``), where it means "about, not exact". No collision —
#: different surface, and the panel's use is inside a prose qualifier rather
#: than a one-cell state column — but it is the second precedent for the glyph
#: and the reason it reads as a measure rather than an alarm.
#:
#: The fallback, should a later round judge the class too crowded in a rendered
#: frame, is to keep the SHAPE and drop the ink to ``muted`` — that is what
#: shape-as-signal already permits (it is why ``interrupted`` could be re-inked
#: without a new glyph). It is a fallback rather than the recommendation: a
#: muted ``≈`` beside the muted ``○``/``●`` presence pair reads as barely
#: present at all, and the row it marks is the one whose next action can
#: silently fail.
#:
#: One cell each, like every marker above: ``STATE_COL_CELLS`` reserves glyph
#: plus separator, and a two-cell glyph eats the separator (the ⏰ regression
#: ``WAKE_MARKER`` records). Verified with ``rich.cells.cell_len``.
COMPLETION_MARKERS: dict[str, tuple[str, str]] = {
    # `complete` and `error` keep the ink they had. `interrupted` takes
    # `warning` rather than `danger`: an interrupted turn is unfinished work,
    # not a failure, and `danger` is the ramp's "something broke" hue — the
    # exact false alarm the operator reported when seven interrupted sessions
    # read as seven errors. `warning` is also the ink `NEEDS_YOU_MARKER`
    # already carries for "this needs you to do something", which is precisely
    # what an interrupted turn is asking for: somebody to resume it.
    "complete": ("✓", "success"),
    "error": ("✗", "danger"),
    "interrupted": ("⊘", "warning"),
    # The retire-for-build arm (2026-09-29): the warning slash, not ✗ and not
    # ✓ — a turn cut by a routine update is unfinished work like an
    # interruption rather than a failure, and the desktop's own ``status_code``
    # mapping normalizes it the same way. One cell, per the rule above.
    "retired": ("⊘", "warning"),
}

#: Cells reserved for the live-state column when ANY row in the result set
#: carries state. One cell for the state glyph plus its separating space; the
#: spinner frames, the wake glyph and the markers above are all one cell wide.
STATE_COL_CELLS = 2


#: Cells the widest ``format_age`` string occupies (``1000d ago``); ``just now``
#: is 8. Measured with ``cell_len`` over the range the function can produce,
#: because the age column is FIXED and right-aligned (D3: it was rendering at 13
#: distinct start columns across 37 rows) and a guessed width re-rags it.
AGE_CELLS = 9

#: Cells a session id occupies plus its separator. The id is the field a user
#: copies into ``/resume <id>``, which is why it is DROPPED rather than cut.
ID_CELLS = 12

#: Cells reserved for the soft-match ``~`` gutter while a query is active.
#:
#: RESERVED rather than appended, which is the whole point: appending the mark
#: unreserved overflowed the pane (measured: a 59-cell row + 3 in a 59-cell
#: pane) and wrapped it onto its own line, breaking the one-row-per-session
#: arithmetic the cursor depends on.
#:
#: Reserved UNCONDITIONALLY — never "only while a query is active". Making the
#: reservation depend on the query makes the LAYOUT depend on it too: the id
#: column then first fits at a different width in each state (70 unfiltered
#: against 72 querying), and the name field narrows at a width that moves as
#: the user types. That is the conditional-gutter form of D16, and it is what
#: ``test_the_name_field_never_narrows_as_the_terminal_grows`` detects by
#: asserting the flip width is identical on both paths.
SOFT_GUTTER_CELLS = 2

#: Cells of indent the grep-style context line is drawn at, under its row.
CONTEXT_INDENT = 4

#: The mark on a row admitted by a SOFT/fuzzy match, which by definition has no
#: literal substring to build a context line from. Without it most rows under a
#: broad query would be unexplained and the user could not tell "no context"
#: from "not a body match".
SOFT_MATCH_MARKER = "~"

#: Cells of indent the preview's body lines are drawn at, under their role
#: gutter. Subtracted from the wrap budget so a wrapped line plus its indent
#: still fits the pane.
PREVIEW_BODY_INDENT = 2

#: Lines ``ctrl+u``/``ctrl+d`` move the preview. Half a small pane, so the eye
#: keeps its place rather than being handed an entirely new screen.
PREVIEW_SCROLL_LINES = 5


@dataclass(frozen=True)
class PickerLayout:
    """Every geometry quantity the picker draws with, for one ``(width, height)``.

    A frozen dataclass rather than loose returns because these values must be
    mutually consistent: the name width, the breakpoint and the row budget are
    three views of one arithmetic, and computing them at separate call sites is
    what let design round 2 argue D16 on paper while the rendered frames
    disagreed. Tests assert against this rather than re-deriving the
    breakpoint arithmetic they are checking.
    """

    mode: str
    screen_width: int
    list_width: int
    preview_width: int
    list_rows: int
    preview_rows: int
    name_width: int
    show_id: bool
    age_width: int
    context_width: int


def plan_layout(width: int, height: int, *, querying: bool = False) -> PickerLayout:
    """The whole picker geometry as a pure function of the terminal size.

    THE PANE ARITHMETIC IS MEASURED, NOT ASSUMED. Textual resolves ``3fr``/
    ``2fr`` against the container's own content box after both panes' padding
    and the preview's ``border-left`` are taken, and it rounds; a sweep of
    ``results.size.width`` across widths 80–240 under the production
    stylesheet matched the expressions below at every one of the 161 widths,
    and matched ``split × cols`` at none of them. Guessing here wrapped every
    row onto a second line at 80 columns.

    The row budget comes from ``height`` — the app's size — rather than from a
    widget's measured height, because a widget height LAGS the paint: on mount
    it reads one row ahead of the settled layout and after a resize it reads
    the PREVIOUS geometry, which made the footer counter claim ``13 drawn``
    over 12 rendered rows at 80x24.
    """
    width = max(1, width)
    height = max(1, height)
    # The app's own `Screen { padding: 1 }` and the picker's own `padding: 1 2`,
    # which together are everything between the terminal and the box these
    # columns are resolved in (SCREEN_INSET / PICKER_INSET_*, and the sheet).
    inner_w = max(1, width - 2 * OUTER_INSET_COLS)
    # The filter row, plus the inset on both sides.
    cols_h = max(1, height - FILTER_ROWS - 2 * OUTER_INSET_ROWS)
    mode = "side-by-side" if width >= STACK_BELOW_COLS else "stacked"

    if mode == "side-by-side":
        # `fr` resolution rounds DOWN on the first pane; the preview then takes
        # the remainder less its own `border-left`.
        outer_list = inner_w * LIST_FR // (LIST_FR + PREVIEW_FR)
        list_width = outer_list - 2
        preview_width = inner_w - outer_list - 1 - 2
        list_rows = cols_h
        preview_rows = cols_h
    else:
        list_width = inner_w - 2
        preview_width = inner_w - 2
        if cols_h >= LIST_MIN + PREVIEW_MIN:
            preview_rows = cols_h * PREVIEW_FR_STACKED // (LIST_FR_STACKED + PREVIEW_FR_STACKED)
            preview_rows = min(preview_rows, cols_h - LIST_MIN)
            preview_rows = max(preview_rows, PREVIEW_MIN)
        elif cols_h >= LIST_MIN + PREVIEW_DRAW_MIN:
            preview_rows = cols_h - LIST_MIN
        else:
            # NO PREVIEW AT ALL BELOW THE HEIGHT THAT CAN DRAW ONE LINE OF
            # CONVERSATION. The old floor of 4 rows was justified as "rather
            # than the preview collapsing to a header with no conversation
            # under it" and produced exactly that: at 30x12 the pane drew its
            # name, both clocks and the rule, then stopped — four rows spent on
            # a header and zero on the conversation (UX round 1, U5). The rows
            # go to the list, which uses them, and the widget is hidden rather
            # than drawn empty (`SESSION_PICKER` layout, ``_apply_layout``).
            preview_rows = 0
        list_rows = max(1, cols_h - preview_rows)

    # THE FLOOR MUST NOT CLAIM CELLS THE WIDGET DOES NOT HAVE — the same rule
    # ``_pane_width`` states for the preview. 12 is there so the arithmetic
    # cannot degenerate at a tiny pane, and it bound unconditionally: at 14
    # columns the pane's own content box is 4 cells while the plan claimed 12,
    # so every row the pane built was wider than the box it was drawn into,
    # wrapped onto a second painted line, and spent a row the budget never
    # counted. Below the floor the MEASURED box wins, which is what makes
    # ``list_width`` the pane's text width at EVERY width — the equality the
    # row builder's ``_usable`` now reports too.
    list_width = max(1, list_width)
    preview_width = max(1, preview_width)

    # ONE definition of the name width, and nothing else computes it. The
    # prototype's own note says inlining it meant D16 could only be argued on
    # paper — the invariant is a comparison between two layouts at the SAME
    # width, so the compared quantity needs a single source of truth.
    # THE SOFT GUTTER IS RESERVED UNCONDITIONALLY, AND NEVER OUT OF THE NAME.
    # Both halves of that are what keep D16 true on the query path.
    #
    # Charging it only while querying made the reservation a function of the
    # QUERY as well as the width, and the two layouts absorbed it differently:
    # stacked, the raw field is far past NAME_MAX so the cap swallowed the 2
    # cells; side-by-side at the flip the raw field is 65 — close enough to the
    # cap that the same 2 cells came straight out of the name. That is the
    # 64 -> 63 shrink at exactly 158 -> 159 with a query typed: one event, and
    # one a no-query sweep cannot see.
    #
    # Reserving it ALWAYS also stops the name column moving when the user
    # starts typing, which is the same argument `plan_columns` makes for the
    # marker columns: a column that appears and disappears moves every name
    # sideways. `querying` stays in the signature because callers state it and
    # the tests sweep both values, but it no longer changes the arithmetic.
    #
    # Reserving it always moves the breakpoint from 159 to 161, and the
    # CONSTANT FOLLOWS THE MEASUREMENT rather than the other way round — §3.3
    # defines the breakpoint as the width at which side-by-side reaches
    # NAME_MAX, and instructs re-running the sweep after touching any fixed
    # column. This reservation is one. Pinning 159 while the fields say 161
    # would leave the constant and the layout disagreeing, which IS the D16
    # defect rather than a fix for it; the alternative — shedding the id
    # across 159..172 to buy the 2 cells — spends a column the user copies
    # into `/resume <id>` to protect a number.
    del querying
    fixed = GUTTER_CELLS + 2 + AGE_CELLS + SOFT_GUTTER_CELLS
    show_id = (list_width - fixed - 2 - ID_CELLS) >= NAME_P75
    raw_name = list_width - fixed - ((2 + ID_CELLS) if show_id else 0)
    # THE NAME FLOOR IS A PREFERENCE, AND THE BOX IS THE CLAIM.
    #
    # ``NAME_MIN_CELLS`` is the shortest field that still reads as a name, and
    # the plan lifts the name to it whenever the pane can hold it — which is how
    # a 30-column terminal still paints 16-cell names with the age dropped. What
    # it may not do is EXCEED the box: below the width that can hold the floor
    # plus the caret, a name at the floor is a row wider than the pane, and
    # Textual wraps it onto a second painted line that the row budget never
    # counted: the row is built `Text(no_wrap=True, overflow="ellipsis")` and
    # it is the container ``Text()`` the rows are appended into — which wraps by
    # default — that takes the overflow onto a second painted line, or cuts it
    # where it does not (measured on the inset head at 25 columns: an 18-cell row
    # in a 17-cell box, three sessions painted as six lines).
    #
    # ``room_without_age`` is the budget the name may borrow UP TO, and it is the
    # age's cells it borrows: ``plan_columns`` drops the age before it cuts the
    # name, so wherever the age cannot be drawn beside a floor-width name the
    # name takes its cells. That is exactly the band the floor yields in — the
    # two rungs meet, and no width is left claiming a row it cannot paint. The
    # id is NOT borrowable: ``show_id`` means it is drawn.
    room_without_age = (
        list_width - GUTTER_CELLS - SOFT_GUTTER_CELLS - ((2 + ID_CELLS) if show_id else 0)
    )
    name_width = min(NAME_MAX, max(raw_name, min(NAME_MIN_CELLS, room_without_age)))

    return PickerLayout(
        mode=mode,
        # The filter row spans the container and carries the same `padding: 0 1`
        # the panes do, so its text width is the container less those two cells
        # — MEASURED against the real stylesheet at 80/100/120/140/159/160/180,
        # where a `screen_width == inner_w` model was 2 too generous at every
        # one and the row was clipped mid-word by Textual.
        screen_width=max(1, inner_w - 2),
        list_width=list_width,
        preview_width=preview_width,
        list_rows=max(1, list_rows),
        # ZERO IS MEANINGFUL for the preview: it is the plan's way of saying the
        # terminal is too short to draw a header and a line of conversation, and
        # ``_apply_layout`` hides the pane on it (U5). Clamping here would turn
        # "draw no preview" back into "draw a one-row preview".
        preview_rows=max(0, preview_rows),
        name_width=name_width,
        show_id=show_id,
        age_width=AGE_CELLS,
        # The indent off the pane width, floored at one cell rather than at ten:
        # the same rule as the list and the preview above. At 14 columns the box
        # is 4 cells and this answered 10, so the context line — which the row
        # wraps to the next painted line — was three rows wide in a four-cell
        # pane.
        context_width=max(1, list_width - CONTEXT_INDENT),
    )


def fit_rows(costs: Sequence[int], top: int, budget: int) -> int:
    """How many rows from ``top`` fit in a LINE budget of ``budget``.

    Rows are not uniformly one line: a row drawing a grep context line costs
    two, so the window size is a function of WHICH rows are in it.
    """
    used = 0
    count = 0
    for cost in costs[top:]:
        if used + cost > budget:
            break
        used += cost
        count += 1
    return max(1, count)


def scroll_into_window(costs: Sequence[int], top: int, cursor: int, budget: int) -> int:
    """``top`` moved just far enough that ``cursor`` is drawn.

    Scrolls by the minimum, so the list is stable while paging through the
    middle of it — the same rule ``_move_to`` has always applied, restated
    against a LINE budget rather than a row count.
    """
    if cursor < top:
        return cursor
    while cursor >= top + fit_rows(costs, top, budget):
        top += 1
    return top


# ``filter_rows``, ``matched_in_body`` and ``rank_rows`` are RE-EXPORTED from
# ``local_operator.session.session_search`` rather than defined here: the phone
# daemon and the desktop catalogue search the same store, and three copies of
# "what admits a row and what orders it" is how the phone ended up unable to
# find a typo the picker resolves. The definitions and their rationale (the
# tiers, the exact-body-versus-soft split, the recency tie-break) live in that
# one module; this import is what keeps the picker's call sites and its tests
# pointed at exactly one implementation.
from local_operator.remote_compute.cloud_tiers import is_cloud_session_row  # noqa: E402
from local_operator.session.session_search import (  # noqa: E402  (kept beside its callers)
    filter_rows,
    matched_in_body,
    rank_rows,
    soft_tier_wanted,
)


def _pad_cells(text: str, width: int) -> str:
    """Pad ``text`` to exactly ``width`` CELLS (not characters).

    Wide glyphs — CJK, most emoji — occupy two cells each, so the character
    count a name pads to is not the width it renders at. ``str.ljust`` counts
    characters, which let a CJK name satisfy the pad at half its rendered
    width and push the row past the card, where the ellipsis overflow silently
    ate the age and id columns.
    """
    return text + " " * max(0, width - cell_len(text))


def _wrap_cells(text: str, width: int) -> list[str]:
    """Break ``text`` into lines of at most ``width`` CELLS, on word bounds.

    Cells rather than characters for the same reason :func:`_pad_cells`
    measures in them: a wide glyph occupies two, so a character-counted wrap
    overflows the card on exactly the scripts that can least afford it.

    A single word longer than the width is truncated rather than allowed to
    run past the card, which is the only case where losing text beats breaking
    the layout — every other case keeps all of the words and spends rows.
    """
    if width <= 0:
        return [text]
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if cell_len(candidate) <= width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word if cell_len(word) <= width else truncate_cells(word, width)
    if current:
        lines.append(current)
    return lines or [""]


WAITING_MARKER = "◴"


def row_state_mark(row: SessionRow, frame: int) -> tuple[str, str]:
    """``(glyph, ink)`` for one row's live state. Empty glyph when cold.

    The picker is the one place a user can see the whole fleet, so it is where
    "which of these is actually running, and which one wants me" has to be
    answerable at a glance. Precedence is by URGENCY, not by state machine:
    needs-you outranks everything that can still answer (a person is blocked), then
    wedged (not answering; a parked gate it cannot serve is not needs-you), then
    busy, then an ARMED wake, then the runtime's own presence.
    The wedged-above-busy order is a tie-break that can never fire —
    ``live_state`` is ONE token per row — so it is left exactly as it was.

    **An armed wake outranks the IDLE glyph**, which is a change from the
    original ordering and is what the user asked for: "show the wake symbol if
    it's just scheduled wakes, or the circle icon that there's a runtime but no
    activity". ``●`` idle is the least informative thing true of a row — every
    resident session has it — while "this one will act on its own at some
    point" is a fact about the future that nothing else on the row conveys.
    Under the old order the wake glyph was unreachable for any live session,
    because a session with a wake armed is by definition resident and
    ``idle``/``attached`` matched first; it could only ever appear on a COLD
    row, i.e. one whose wake had no runtime to fire in.

    **``attached`` stays ABOVE the wake**, because the "least informative"
    argument does not extend to it (round 1, D2). ``○`` does not mean merely
    "resident"; it means *a terminal is watching this session*, which on a list
    the user is scanning is the one mark that answers "where am I?". A wake is
    worth more than bare residency and less than presence.

    **A DORMANT wake does not**, and stays below presence. ``wakes_dormant``
    means the session was deliberately stopped, so the schedule is not going to
    fire; promoting it would advertise a future that is not coming, over a
    runtime that is genuinely here. On a cold row it still renders (dimmed) as
    the last thing worth saying about the session.

    The spinner reuses ``terminal_title.SPINNER_FRAMES`` rather than a second
    animation vocabulary — the same glyphs the band and the terminal title
    already animate with, so "this is working" looks the same everywhere.

    ``live_state == "busy"`` is now the CONVERSATION's activity rather than the
    runtime's residency (see ``ServingSessionHandle.is_conversationally_active``),
    which is what makes the spinner honest: it had been pinned on by any
    background job or subagent the session had ever launched.
    """
    if row.pending and row.live_state != "wedged":
        # A wedged owner cannot serve a parked gate: ``CatalogEntry.status``
        # suppresses the same phantom gate, and the glyph must agree with it.
        return NEEDS_YOU_MARKER, "warning"
    if row.live_state == "wedged":
        # ``warning``, not ``danger``, and the ink is the point of the change:
        # this state is "the owner has not reported", not "something broke".
        # ``danger`` is the ramp's *a failure happened* hue, so the row was read
        # as a failed turn — which is what the operator reported. ``warning`` is
        # the ink this module already reserves for "read this, nothing has
        # broken", the same reasoning that moved ``interrupted`` off ``danger``
        # when seven interrupted sessions read as seven errors. The LADDER
        # position above is deliberately untouched (see the docstring).
        return WEDGED_MARKER, "warning"
    if row.waiting_on > 0:
        return WAITING_MARKER, "accent"
    if row.live_state == "busy":
        return SPINNER_FRAMES[frame % len(SPINNER_FRAMES)], "accent"
    if row.live_state == "attached":
        return ATTACHED_MARKER, "muted"
    if row.background_work:
        # READS ``background_work``, NOT ``delegating`` (operator report,
        # 2026-11-07): the two differ only on a draining runtime, whose
        # ``delegating`` is suppressed so the desktop's code cannot say
        # "delegating" beside "Leaving…". A drain waits for exactly this work,
        # so the glyph says it is running — the same orthogonal fact the desktop
        # and the relay now file Running by. ``waiting_on`` is part of that fact
        # but is caught by the louder ``⧗`` rung above.
        #
        # BELOW ``attached`` and ABOVE the armed wake, the same rung
        # ``CatalogEntry.status_code``/``status`` place ``delegating`` at. The
        # two can read differently on a drain alone: the tooltip says
        # "Leaving…" while this glyph says the work it waits for is running —
        # both true, so no one is wrong. Above the wake because a wake is a future fact ("this
        # will act at some point") and this is a present one ("work is running
        # now, one layer down") — and above ``idle``/``dormant`` for the same
        # reason ``◷`` is: bare residency is the least informative thing true of
        # a live row. Below ``attached`` because ``○`` answers the one question
        # this mark does not, "where am I?".
        #
        # The COUNT does not appear here: this column is one cell and the ladder
        # is its contract. The number reaches the user through the tooltip, which
        # renders ``CatalogEntry.status`` — the same ``{N} subagent(s) running``
        # sentence the desktop row carries in its ``title``.
        return DELEGATING_MARKER, "accent"
    if row.wakes and not row.wakes_dormant:
        return WAKE_MARKER, "muted"
    if row.live_state == "idle":
        return IDLE_MARKER, "muted"
    if row.wakes:
        return WAKE_MARKER, "dim"
    return "", "dim"


def sort_needs_you_first(rows: Sequence[SessionRow]) -> list[SessionRow]:
    """Rows with a parked question first, everything else in the given order.

    The ONE marker that reorders. A parked gate is a person being waited on
    and a runtime held resident until they answer; burying it under thirty
    recent conversations is how a session stays parked for a day. Stable
    otherwise, so the recency order the caller established is preserved within
    each group.
    """
    waiting = [row for row in rows if row.pending]
    rest = [row for row in rows if not row.pending]
    return waiting + rest


def plan_columns(
    rows: Sequence[SessionRow],
    width: int,
    ages: Sequence[str],
    marked: bool = False,
    forked: bool = False,
    stated: bool = False,
    tagged: bool = False,
    archived: bool = False,
    show_id: bool | None = None,
    age_width: int | None = None,
) -> tuple[int, int, int]:
    """``(name, age, id)`` cell budgets for ``width``, dropping before cutting.

    A column that does not fit is removed, never truncated. The id is dropped
    first: a cut hex id still LOOKS like an id, and it is the one field a user
    copies into ``/resume <id>``. The age goes second — "4h" with the "ago"
    sliced off is noise. The name is last and truncates with an ellipsis,
    because a prefix of a sentence is still recognisable.

    ``marked`` reserves the body-match marker's cells as part of the FIXED
    chrome, for every row in the list rather than only the matched ones. Two
    reasons, and both were found by looking at rendered frames rather than at
    the arithmetic:

    * Subtracting the marker from the name AFTER this function had already
      spent the budget down to :data:`NAME_MIN_CELLS` rendered marked names at
      14 cells — under the floor this module documents as "not identifiable",
      and it let the marker jump a queue in which the id and the age are
      supposed to surrender their cells before the name gives up any.
    * Reserving it only on matched rows started names at a different column
      depending on how each row matched, so a filtered list rendered a ragged
      left edge for the one field the user is reading down.

    ``forked`` reserves :data:`FORK_MARKER`'s cells on exactly the same terms,
    for exactly the same two reasons. It is asked of the RESULT SET rather than
    of the page for the scroll-stability argument recorded below: a column that
    appears as a forked row scrolls into view and disappears as it scrolls out
    makes every name on the list jump sideways on one arrow press.

    ``tagged`` reserves :data:`EXEC_MARKER`'s cells identically. It is a
    SEPARATE budget from ``forked`` rather than one shared "qualifier" column
    because the two facts are independent — a forked session can be running
    under exec — and sharing the cells would make one tag hide the other.

    ``archived`` reserves :data:`ARCHIVE_MARKER`'s cells on the same terms, and
    it is the one that costs nothing by construction: the archived rows only
    reach this ladder through the picker's reveal toggle, so a list nobody has
    asked to reveal carries no archived row and reserves no cells for one. The
    reservation is what keeps the mark from ragging the name column once the
    toggle IS on, which is the same argument the other three make.

    ``show_id=False`` means the caller will not DRAW the id column at all —
    the layout's :data:`NAME_P75` gate dropped it — so the ladder must not
    reserve its cells either. It did, and the cost was the whole 52–71 column
    band: every row booked 12 cells for the id plus its 2-cell separator,
    clamped the name to a budget that included them, and then painted no id,
    leaving **18 cells blank at the right edge** on every row while names
    truncated ~14 cells early. QA measured the painted name field as
    29 (48 cols) → **17** (52) → 36 (71) → 37 (72, the id appears) → 64 (100)
    against a MONOTONE plan of 29 → 33 → … → 52 → 39 → 64, i.e. the painted
    field NARROWED as the terminal grew — the one invariant this module exists
    to hold, broken between the plan and the paint where a plan-level sweep
    cannot see it (Q1 = design D2).

    ``age_width`` is the AGE COLUMN'S WIDTH AS IT WILL BE DRAWN — the screen's
    planned ``AGE_CELLS`` — and it is reserved HERE, before the name is derived,
    rather than stamped over the ladder's answer afterwards. The ladder measures
    the widest age in view when it is not given one, which is what a caller with
    no plan to hand wants (a test, a one-page list); stamping the planned width
    over the measured one afterwards is the D16 defect one column over — at a
    26-28-cell box the ladder measured a 6-cell ``1m ago`` and spent a 16-cell
    name beside it, and the screen then widened that column to 9, composing
    29-cell rows into a 26-cell pane (agent review round 2, MAJOR).

    Reserved as FIXED CHROME rather than subtracted from the name afterwards,
    which is what keeps the drop ladder honest — the id surrenders its cells
    before the age, and the age before the name, and a marker that helped
    itself to the name's budget after the fact would jump that queue and could
    push a name under :data:`NAME_MIN_CELLS`.
    """
    marker_col = cell_len(BODY_MATCH_MARKER) if marked else 0
    marker_col += cell_len(FORK_MARKER) if forked else 0
    marker_col += cell_len(EXEC_MARKER) if tagged else 0
    marker_col += cell_len(ARCHIVE_MARKER) if archived else 0
    # The live-state column follows the same reserve-for-the-RESULT-SET rule as
    # the two above, and for the same reason: a column that appears as a
    # running row scrolls into view makes every name jump sideways on one
    # arrow press.
    marker_col += STATE_COL_CELLS if stated else 0
    # THE AGE COLUMN IS THE WIDTH THAT WILL BE DRAWN, and it is reserved BEFORE
    # the name is derived rather than stamped over the result. ``age_width`` is
    # the screen's planned column (``AGE_CELLS``); without it the widest age in
    # view is used, which is what a caller with no plan to hand (a test, the
    # one-page list) wants.
    #
    # Stamping the planned width over the measured one AFTER this ladder had
    # already spent the budget (``render_rows`` did) is the D16 defect one column
    # over: at a 26-28-cell box the ladder measured a 6-cell `1m ago`, drew the
    # age with a 16-cell name into a 26-cell box, and the screen then widened
    # that age column to 9 — 29 cells in a 26-28-cell pane, so every row wrapped
    # onto a second painted line (agent review round 2, MAJOR). Reserved here,
    # the ladder sees the true cost and drops the age (its documented order)
    # instead of overflowing the pane.
    age_col = (
        age_width if age_width is not None else max((cell_len(age) for age in ages), default=0)
    )
    # Measured rather than assumed at 12: an id written by an older build with
    # a different length must still line up instead of ragging the column.
    id_col = max((cell_len(row.id) for row in rows), default=0)
    # Cloud rows paint a readable locality phrase in `id_col` rather than a blank
    # gap: reserve its width so `on Radient Cloud` never truncates mid-label.
    if id_col and any(is_cloud_session_row(r) for r in rows):
        id_col = max(id_col, cell_len(_cloud_locality_label()))
    # Not drawn, so not reserved — see the ``show_id`` paragraph above.
    if show_id is False:
        id_col = 0
    # The 2-cell separator is charged only when the column it precedes is.
    fixed = GUTTER_CELLS + marker_col + 2 + age_col + (2 + id_col if id_col else 0)
    if id_col and width - fixed >= NAME_MIN_CELLS:
        return width - fixed, age_col, id_col
    fixed = GUTTER_CELLS + marker_col + 2 + age_col
    if width - fixed >= NAME_MIN_CELLS:
        return width - fixed, age_col, 0
    # LAST RUNG: the age and the id are gone, so the name takes everything the
    # caret and the pre-name columns leave — INCLUDING the cells the floor asks
    # for, if they are there, and no more if they are not. Flooring this at
    # ``NAME_MIN_CELLS`` (it did) built rows wider than the pane at every width
    # where `GUTTER + marker + the floor` exceeds the box, which the container
    # ``Text()`` the rows are appended into (the row itself is
    # ``Text(no_wrap=True, overflow="ellipsis")``) then takes onto a second
    # painted line the row budget never counted. The plan's
    # ceiling is the binding value in that band (see ``plan_layout``); this
    # rung states the same room so the two models cannot disagree about it.
    return max(1, width - GUTTER_CELLS - marker_col), 0, 0


def render_rows(
    rows: Sequence[SessionRow],
    selected: int,
    width: int,
    now: float,
    hovered: int | None = None,
    body_matched: AbstractSet[str] = frozenset(),
    forked: bool | None = None,
    frame: int = 0,
    tagged: bool | None = None,
    archived: bool | None = None,
    name_max: int | None = None,
    age_width: int | None = None,
    show_id: bool | None = None,
    soft_gutter: bool = False,
    exact_matched: AbstractSet[str] = frozenset(),
    aida_id: str | None = None,
) -> list[Text]:
    """One line per session: cursor, name, age, id.

    Every style here is at least the ``dim`` step. The first cut put the ids,
    the ages and the whole key footer at ``faint``, which is 1.49:1 against
    this card's raised ground — the ramp is calibrated against the app's own
    background, and an overlay lifts the ground two steps without lifting the
    text with it.
    """
    fg = theme_mod.semantic_color("fg")
    muted = theme_mod.semantic_color("muted")
    dim = theme_mod.semantic_color("dim")

    ages = [format_age(max(0.0, now - row.mtime)) for row in rows]
    # Whether the RESULT SET has any marked row decides the column, not whether
    # this PAGE does. `rows` here is one page of a scrolling list, so asking it
    # made the reservation appear and disappear as the marked row scrolled in
    # and out of view: every name jumped two cells sideways on a single arrow
    # press, and truncation changed for rows that had not changed. A column
    # that depends on scroll position is D2's ragged edge moved onto the time
    # axis, where it is worse — motion draws the eye, a static offset does not.
    marked = bool(body_matched)
    # Whether the RESULT SET carries a fork decides the fork column, on the
    # same page-versus-result-set argument as `marked` above: `rows` here is
    # one page of a scrolling list, so asking it would move every name two
    # columns sideways as a fork scrolled past. The picker therefore passes
    # the result-set fact; the default (None) is only for callers that have
    # no paging — tests, a one-page list — and then the page IS the set.
    any_forked = (
        bool(forked) if forked is not None else any(getattr(row, "forked", False) for row in rows)
    )
    # Same result-set question as `any_forked`, same scroll-stability reason.
    any_stated = any(
        getattr(row, "live_state", "") or getattr(row, "pending", None) or getattr(row, "wakes", 0)
        for row in rows
    )
    # And again for the kind tag. Asked of the result set, not the page, for the
    # third time and the same reason — but it matters MORE here than for a fork:
    # an exec record is ephemeral, so this column would otherwise appear and
    # vanish on its own as a one-shot is reaped, moving every name sideways
    # without the user touching anything.
    #
    # Result-set scoping alone is NOT ENOUGH here, and that is the difference
    # from `forked`. It stabilises the column against SCROLLING, because the
    # result set does not change as the page moves. It cannot stabilise it
    # against REAPING: when the one-shot ends, the result set itself loses the
    # tagged row, `any_tagged` flips to False, and every name shifts 7 cells
    # left with no keystroke (round 1, D1 — measured `(67,6,12) → (76,6,12)`).
    # That fires on the NORMAL END OF EVERY ONE-SHOT, so the first time a user
    # observes the ephemerality this tag exists to explain, the feedback is the
    # whole list lurching — the exact "reads as a bug" reaction `EXEC_MARKER`
    # was added to prevent. So the SCREEN latches the fact for the lifetime of
    # the open picker and passes it here; `None` keeps the derive-from-rows
    # behaviour for callers with no paging and no lifetime to latch against
    # (tests, a one-page list), exactly as `forked` above does.
    any_tagged = (
        bool(tagged)
        if tagged is not None
        else any(getattr(row, "kind", "") in TAGGED_KINDS for row in rows)
    )
    # The archive mark, on the same result-set terms and for the same reason as
    # the three above — and with one difference worth naming: this column is
    # non-empty only when the caller has REVEALED archived rows, so its cost is
    # paid exactly by the user who asked to see them.
    any_archived = (
        bool(archived)
        if archived is not None
        else any(getattr(row, "archived", False) for row in rows)
    )
    name_col, age_col, id_col = plan_columns(
        rows,
        width,
        ages,
        marked,
        any_forked,
        any_stated,
        any_tagged,
        any_archived,
        # ``show_id`` is passed INTO the ladder rather than zeroing its result
        # afterwards: zeroing the column after the name had already been
        # clamped to a budget that included it is exactly how 18 cells per row
        # came to be reserved and never painted (Q1 = design D2).
        show_id=show_id,
        # And ``age_width`` for the same reason, the other way round: the age
        # column the row will DRAW is part of what the name has to fit beside,
        # so it is reserved inside the ladder rather than stamped over the
        # ladder's own answer after the fact (agent review round 2, MAJOR —
        # that stamp is what composed 29-cell rows into 26-28-cell panes at
        # 34-36 columns).
        age_width=age_width,
    )
    # The SCREEN's layout overrides the drop-ladder's own arithmetic when it
    # supplies one, so the two panes agree about where the name ends. The
    # ladder still runs first and still owns the narrow cases — this only caps
    # what it produced (D16's saturation). The age column is NOT overwritten
    # here any more: it went into the ladder above, where the name can be
    # derived against it.
    if name_max is not None:
        name_col = min(name_col, name_max)
    # The soft-match ``~`` gets a RESERVED gutter: appending it unreserved
    # overflowed the pane and wrapped the mark onto its own line, breaking the
    # one-row-per-session arithmetic the cursor depends on.
    soft_col = SOFT_GUTTER_CELLS if soft_gutter else 0
    marker_col = cell_len(BODY_MATCH_MARKER) if marked else 0
    fork_col = cell_len(FORK_MARKER) if any_forked else 0
    state_col = STATE_COL_CELLS if any_stated else 0
    exec_col = cell_len(EXEC_MARKER) if any_tagged else 0
    archive_col = cell_len(ARCHIVE_MARKER) if any_archived else 0

    lines: list[Text] = []
    for index, (row, age) in enumerate(zip(rows, ages)):
        current = index == selected
        # A ground behind the whole row, as the command picker paints: a bare
        # caret gives a mouse user almost nothing, and the ground is the only
        # selection signal an unnamed row would otherwise have.
        if current:
            ground = theme_mod.semantic_color(
                "tint-select-hi" if index == hovered else "tint-select"
            )
        elif index == hovered:
            ground = theme_mod.semantic_color("tint-select")
        else:
            ground = theme_mod.semantic_color("overlay")
        row_bg = Style(bgcolor=ground)

        line = Text(no_wrap=True, overflow="ellipsis")
        # The caret is MUTED, like both sibling pickers — command_picker's D17
        # note gives the reason and ask_picker restates it: the row GROUND says
        # "selected", so the mark only has to point. It was `label`, the ramp's
        # violet meta ink for tips and skill labels, which said "meta" where the
        # frame meant "position", made the one cool mark on a warm card, and on
        # paper measured 4.45:1 on `tint-select` — under AA on the one row being
        # read. `muted` is 7.53:1 dark / 6.37:1 light there (D5).
        line.append(
            _pad_cells(CURSOR if current else "", GUTTER_CELLS),
            style=row_bg + Style(color=muted),
        )
        # An unnamed session is one whose transcript could not be read or that
        # has no user turn yet. Saying so beats an empty cell, which reads as a
        # rendering fault. It takes the SAME selection step as a named row —
        # pinning it to the floor made selecting it darker than every
        # unselected row, so the highlight inverted.
        name = row.name or "(unnamed session)"
        if row.name:
            name_colour = fg if current else muted
        else:
            name_colour = muted if current else dim
        # A row that matched inside the conversation carries a mark, because
        # its NAME does not contain what was typed and an unexplained row makes
        # the whole result set read as broken.
        #
        # The COLUMN is reserved for every row whenever any row is marked (see
        # ``plan_columns``), and unmarked rows pad it with blanks. Painting it
        # only where it applies moved the start of the name between rows, which
        # ragged the left edge of the one field being read down the list.
        #
        # `muted`, not `dim`. The two are interchangeable for the id and the
        # age, which are redundant lookup keys, but this mark is the ONLY thing
        # explaining why a row with no visible match is in the results — and
        # `dim` measures 3.43:1 dark / 2.72:1 light on this card's raised
        # ground, under AA. `muted` is 6.51:1 / 5.18:1, and is already the
        # caret's ink for exactly this argument (D3).
        if marker_col:
            line.append(
                _pad_cells(BODY_MATCH_MARKER if row.id in body_matched else "", marker_col),
                style=row_bg + Style(color=muted),
            )
        # A fork still wearing its parent's title is otherwise a byte-identical
        # row to the parent — same name, same age — separable only by a hex id,
        # and that is precisely the moment a user opens this picker looking for
        # one of the two. The tag clears the instant the fork writes its own
        # name (``forked`` is only set while the title is inherited), so it
        # marks the ambiguous STATE rather than permanently labelling a session
        # by its ancestry.
        #
        # The INHERITED TITLE IS KEPT beside it, rather than the row reading
        # "[fork] untitled": for a fork made seconds ago the borrowed title is
        # the only text on the row that says which conversation this branched
        # from, and it is how the user recognises it. The tag says the title is
        # borrowed; it does not have to replace it.
        #
        # `dim`, NOT the name's own ink. The shipped suffix painted at name
        # weight and read as part of the name — as though the conversation were
        # called "Refactor the YAML loader (fork)". This is metadata about the
        # row, so it takes the ink the age and the id already use, which is the
        # correct signal for a lookup key. Deliberately a step quieter than
        # BODY_MATCH_MARKER's `muted`: that mark is load-bearing (it is the only
        # thing explaining why an unmatched row is in the results), whereas this
        # one qualifies a name the user is already reading.
        if fork_col:
            line.append(
                _pad_cells(FORK_MARKER if getattr(row, "forked", False) else "", fork_col),
                style=row_bg + Style(color=dim),
            )
        # Beside the fork tag and painted the same `dim`, for the reason given
        # there: this is metadata ABOUT the row, and at name weight it would
        # read as part of the conversation's title.
        if exec_col:
            line.append(
                _pad_cells(
                    EXEC_MARKER if getattr(row, "kind", "") in TAGGED_KINDS else "", exec_col
                ),
                style=row_bg + Style(color=dim),
            )
        # The archived mark, painted `muted` — NOT the `dim` the qualifier tags
        # beside it use, and the difference is measured rather than stylistic
        # (design round 1, D3): `dim` is 3.43:1 on the row ground in the dark
        # theme and 2.72:1 in the light one, both under AA, and this file's own
        # body-match note rejects those numbers for a mark that explains a row.
        # That is what this is: in a revealed list it is the only thing saying
        # the row is not offered by default, so it gets the ink that explains
        # (`muted`, 6.51:1 dark / 5.18:1 light) while the age and the id keep
        # `dim` as lookup keys.
        #
        # It sits LAST among the qualifiers, so the marks a user sees on every
        # list (fork, exec, live state) keep their existing distance from the
        # name.
        if archive_col:
            line.append(
                _pad_cells(ARCHIVE_MARKER if getattr(row, "archived", False) else "", archive_col),
                style=row_bg + Style(color=theme_mod.semantic_color("muted")),
            )
        # The live-state mark sits immediately before the name, where the eye
        # scanning the name column passes it anyway. Its ink is the state's own
        # semantic colour rather than a fixed one: `warning` for needs-you and
        # `danger` for wedged are the two the user must not miss, and painting
        # them at `dim` beside the age would file a blocked session as a lookup
        # key.
        if state_col:
            glyph, ink = row_state_mark(row, frame)
            line.append(
                _pad_cells(glyph, state_col),
                style=row_bg + Style(color=theme_mod.semantic_color(ink)),
            )
        if aida_id is not None and row.id == aida_id:
            # Her identity mark rides the NAME, not a column (see
            # `AIDA_MARKER`): prefixed before truncation so a narrow column
            # eats the title, never the mark.
            name = f"{AIDA_MARKER} {name}"
        if is_cloud_session_row(row):
            # Sidebar's cloud mark rides the NAME too: when narrow geometry
            # drops `id_col`, every cloud row STILL carries a visible locality
            # cue, and local rows stay byte-identical.
            from local_operator.remote_compute.cloud_tiers import CLOUD_MARK

            name = f"{CLOUD_MARK} {name}"
        line.append(
            _pad_cells(truncate_cells(name, name_col), name_col),
            style=row_bg + Style(color=name_colour),
        )
        if age_col:
            line.append("  ", style=row_bg)
            line.append(age.rjust(age_col), style=row_bg + Style(color=dim))
        if id_col:
            line.append("  ", style=row_bg)
            if is_cloud_session_row(row):
                # `muted` (6.51:1 dark / 5.18:1 light), never `dim` (3.43:1): this
                # phrase is the row's locality explanation, not a lookup key.
                line.append(
                    _pad_cells(_cloud_locality_label(), id_col),
                    style=row_bg + Style(color=theme_mod.semantic_color("muted")),
                )
            else:
                line.append(row.id, style=row_bg + Style(color=dim))
        if soft_col:
            # A soft/fuzzy hit has no literal substring to locate, so it gets
            # this mark and no context line. Keyed to the row being a body
            # match WITHOUT an exact hit, so a row whose context is merely not
            # drawn (stacked, off the cursor) is not mismarked as fuzzy.
            soft = row.id in body_matched and row.id not in exact_matched
            line.append(
                _pad_cells(f" {SOFT_MATCH_MARKER}" if soft else "", soft_col),
                style=row_bg + Style(color=theme_mod.semantic_color("warning")),
            )
        lines.append(line)
    return lines


def _content_width(widget: object) -> int:
    """Cells available INSIDE ``widget``'s own padding, or 0 when unresolved.

    Tolerant by design: the repaint-signature tests substitute a minimal stub
    for a pane, and an unmounted screen has no resolved geometry at all.
    Neither is an error — both mean "no measurement yet" and the caller falls
    back to the planned size.
    """
    if widget is None or not getattr(widget, "is_mounted", False):
        return 0
    region = getattr(widget, "content_region", None)
    if region is not None and getattr(region, "width", 0):
        return int(region.width)
    return 0


def _content_height(widget: object) -> int:
    """Rows available INSIDE ``widget``'s own border and padding, or 0.

    Tolerant in the same way and for the same reasons as :func:`_content_width`.
    """
    if widget is None or not getattr(widget, "is_mounted", False):
        return 0
    region = getattr(widget, "content_region", None)
    if region is not None and getattr(region, "height", 0):
        return int(region.height)
    return 0


def _widget_size(widget: object, axis: str) -> int:
    """``widget``'s resolved width/height, or 0 when it has none to report.

    Tolerant by design: the repaint-signature tests substitute a minimal stub
    for a pane to read what was painted, and a screen that has not been mounted
    has no resolved geometry at all. Neither is an error — both simply mean
    "no measurement yet", and the caller falls back to the planned size.
    """
    if widget is None or not getattr(widget, "is_mounted", False):
        return 0
    size = getattr(widget, "size", None)
    return int(getattr(size, axis, 0) or 0)


def _highlight(text: str, query: str) -> Text:
    """``text`` with every case-insensitive run of ``query`` lifted to amber-bold.

    THE HIGHLIGHT IS THE ENTIRE MECHANISM of the context line: design round 1
    identified the amber-bold hit as what makes the eye land on the match, and
    round 3 verified 28 of 28 populated context lines carrying it.
    """
    out = Text(text, style=Style(color=theme_mod.semantic_color("dim")))
    needle = query.strip().lower()
    if not needle:
        return out
    haystack = text.lower()
    start = haystack.find(needle)
    while start >= 0:
        out.stylize(
            Style(color=theme_mod.semantic_color("warning"), bold=True),
            start,
            start + len(needle),
        )
        start = haystack.find(needle, start + len(needle))
    return out


def _age_value(age: str) -> str:
    """``1m ago`` → ``1m``: the labels either side already say what it measures.

    ``just now`` and the no-checkpoint ``·`` are values already and come back
    unchanged; only ``format_age``'s own ``" ago"`` suffix is dropped.
    """
    return age[: -len(" ago")] if age.endswith(" ago") else age


def _clocks_row(started: str, worked: str, width: int, *, agent_opened: bool = False) -> str:
    """The ``started … · last worked …`` row, fitted to exactly one row.

    THE UNIT IS THE VALUE, so it is the last thing to lose. ``format_age`` says
    ``1m ago``/``1h ago``/``1d ago``; the two `` ago`` suffixes cost 8 of the 38
    cells the full row wanted, which is why a 34-cell pane cut the second value
    mid-unit (``started 1033d ago · last worked 1…``, design round 6's MINOR —
    1m, 1h and 1d all become unreadable). Dropping them costs no information the
    row does not already carry and fits both values whole at 40 columns.

    Below that, the rungs are ``last worked X`` (the recency is what the picker
    is for; it is the field the list sorts on, and a row with no checkpoint
    reads ``started · · last worked 1m`` — a dot where the other half should be)
    and then the bare value, so a 16-cell pane at a 20-column terminal still
    shows ``1033d`` rather than ``last worked 10…``. The last rung is truncated
    rather than trusted, because the pane width is measured and this function
    must never emit two rows.

    ``agent_opened`` appends `` · agent-opened`` (the desktop's literal, #448)
    for a workstream row, and it outranks ``started``: the row it decorates is
    one the preview would otherwise present as the operator's own, which is the
    2026-09-18 incident (PR #1436 design review round 1, D1). So the ladder
    sheds ``started`` before the mark, and the mark before ``last worked``.
    """
    value = _age_value(worked)
    both = f"started {_age_value(started)} · last worked {value}"
    labelled = f"last worked {value}"
    rungs = [both, labelled]
    if agent_opened:
        suffix = f" · {AGENT_OPENED_MARK}"
        rungs = [both + suffix, labelled + suffix, labelled]
    for rung in rungs:
        if cell_len(rung) <= width:
            return rung
    return truncate_cells(value, width)


def _short_model(checkpoint: dict[str, object]) -> str:
    """``anthropic/claude-opus-5`` → ``claude-opus-5``."""
    effective = checkpoint.get("effective_model")
    model = (effective or {}).get("model_id") if isinstance(effective, dict) else ""
    return str(model).rsplit("/", 1)[-1] if model else "·"


def _short_cwd(checkpoint: dict[str, object]) -> str:
    """``/Users/x/workspace`` → ``~/workspace``."""
    cwd = str(checkpoint.get("cwd") or "")
    if not cwd:
        return "·"
    home = str(Path.home())
    return "~" + cwd[len(home) :] if cwd.startswith(home) else cwd


class SessionPickerScreen(ModalScreen[str | None]):
    """Pick a conversation to resume; dismisses with its id, or ``None``.

    Two-way by construction: the caller pushes the screen and acts on what it
    returns, so the picker owns navigation and the caller owns resuming. Esc
    answers ``None`` and the session on screen is left exactly as it was.
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("enter", "choose", "Resume", show=False),
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        # Ctrl+P/Ctrl+N as well as the arrows: every printable key belongs to
        # the filter, so the readline pair is the only other way to move a
        # hand that is already typing.
        Binding("ctrl+p", "move(-1)", "Up", show=False),
        Binding("ctrl+n", "move(1)", "Down", show=False),
        Binding("pageup", "page(-1)", "Page up", show=False),
        Binding("pagedown", "page(1)", "Page down", show=False),
        Binding("home", "jump(0)", "First", show=False),
        Binding("end", "jump(1)", "Last", show=False),
        Binding("backspace", "backspace", "Edit filter", show=False),
        # EVERY NEW AFFORDANCE IS A CHORD, never a letter: printable keys type
        # into the filter (``on_key``) and that stays true.
        #
        # ``ctrl+e`` is this codebase's established reveal chord —
        # ``ask_picker.py:559`` binds it to ``toggle_reveal`` for exactly this
        # "show me the full text" gesture — so this adds a shortcut rather than
        # a second vocabulary. ``ctrl+u``/``ctrl+d``/``ctrl+g`` are listed in
        # the composer keymap and bound at app level, but a ``ModalScreen`` on
        # top owns its own bindings while it is up and the composer does not
        # have focus behind it; this picker already rebinds ``pageup``/
        # ``pagedown``/``home``/``end`` on the same terms. Verified against the
        # running app in a pty, not against the binding tables: with the picker
        # open all four act on the picker, nothing reaches the composer, and
        # ``ctrl+d`` does not quit.
        Binding("ctrl+e", "toggle_verbose", "Verbose preview", show=False),
        Binding("ctrl+u", "pane_scroll(-1)", "Preview up", show=False),
        Binding("ctrl+d", "pane_scroll(1)", "Preview down", show=False),
        Binding("ctrl+g", "pane_end", "Newest turn", show=False),
        # NAMED FOR THE FEATURE, not for a direction: ``ctrl+a`` reveals the
        # archived rows and the same key hides them again, so a name like
        # "show_archived" would be a lie on half its presses.
        #
        # NOT A PRINTABLE CHARACTER, and that is a recorded rule for this
        # widget rather than a preference: inside a filter every printable
        # character belongs to the query (``on_key`` feeds them to
        # ``set_query``), so a letter binding would make that letter
        # untypable. ``ctrl+a`` is unbound here and in the composer's own
        # keymap, it does not collide with the picker's other ``ctrl`` chords
        # (``e``/``u``/``d``/``g``/``p``/``n``), and it spells the feature.
        Binding("ctrl+a", "toggle_archived", "Archived sessions", show=False),
    ]

    def __init__(
        self,
        rows: Sequence[SessionRow],
        now: float,
        digests: dict[str, str] | None = None,
        refresh_live_state: Callable[[list[SessionRow]], list[SessionRow]] | None = None,
        asks_total: int = 0,
    ) -> None:
        super().__init__()
        self._all = list(rows)
        #: Her id, read ONCE per list build (see `aida_row_id`): the row
        #: builder prefixes her name with `AIDA_MARKER` and every other row is
        #: untouched.
        self._aida_id = aida_row_id()
        self._now = now
        self._query = ""
        self._selected = 0
        self._offset = 0
        self._hovered: int | None = None
        #: Whether the pointer is on the ARCHIVED TOGGLE LINE. Separate from
        #: ``_hovered`` because the toggle is not a row — it sits above the list
        #: and has no index — and it gets its own ground when the pointer is over
        #: it (design round 1, D5): the whole line is the hit box, so the whole
        #: line has to say so before it is clicked, not only after.
        self._toggle_hovered = False
        # ``{session id: conversation digest}``, built by the caller before the
        # screen is pushed (``search_index.build_index``). Optional so a host
        # without an index — tests, embedders — gets the name-and-id filter
        # unchanged instead of an error.
        self._digests = dict(digests or {})
        #: The FLEET ask total (amendment A2/A4): every session's outstanding
        #: asks, added up. Painted on the footer's chrome row only while it is
        #: > 0 — never as a chip of its own, because the fleet total is the
        #: marks' arithmetic and a second affordance beside them is what A2
        #: forbids.
        #:
        #: IT IS ALSO THE PICKER'S FLEET DOOR (round 2: U2). With the sidebar
        #: hidden — the default — this count is the only fleet surface a user
        #: sees, and it used to be a dead end: a number stating that another
        #: conversation is waiting on them, with nothing to press. Pressing it
        #: now opens the ONE list on the fleet scope, the same destination the
        #: sidebar's note has.
        self._asks_total = max(0, int(asks_total or 0))
        #: The note's painted cell span (``start``, ``end``) within the chrome
        #: row, recorded by `_filter_text` from the bytes it appends. `None`
        #: whenever the note is not painted — nothing outstanding, or a width
        #: that shed it — which is exactly when there is no door to press.
        self._asks_span: tuple[int, int] | None = None
        #: Whether the pointer rests on that span (design round 2: D14/U12).
        #: The note is a DOOR, and it used to be painted byte-identically to the
        #: inert legends two cells to its right — no ground, no shape, and the
        #: same `default` pointer — so under the default `sidebar_visible=False`
        #: the only fleet surface a user ever sees read as a statement, not a
        #: control. Same mechanism the Archived toggle and the sidebar's own
        #: note already ship: the hand where the press works, and a shape on the
        #: cells themselves (a style, never new text).
        self._asks_hover = False
        # Soft matching reruns on every keystroke; a per-screen index caches each
        # digest's token set (and a deduplicated vocabulary over them) so the
        # bounded edit-distance search costs ~13 ms per query change at real
        # store scale instead of the ~185 ms a stateless re-tokenise-everything
        # call costs there. Owned by the screen so the cache lives exactly as
        # long as the picker and is discarded with it.
        self._soft_index = SoftSearchIndex()
        # Filtering runs on every keystroke and again on every paint; the
        # result is cached against the query that produced it so a card with
        # several hundred sessions does not re-scan the list per repaint. The
        # body matches are cached on the SAME key, because they are recomputed
        # by the same keystroke and scanning 200 digests per repaint is the
        # cost this cache exists to avoid.
        self._filtered: list[SessionRow] = list(rows)
        # NOT seeded as valid for the empty query, which is what this used to be.
        # The seed was `list(rows)` — every row, in the host's order — and that
        # is only the answer for an empty query when the pool IS every row. With
        # an archive filter in front of it, the seeded value would paint the
        # archived rows on the FIRST frame of every open, before any keystroke or
        # toggle could correct it, while every later frame obeyed the pool. The
        # sentinel is the widget's existing "never a real query" value, so the
        # first paint computes through `_pool()` like every other one.
        self._filtered_for = "\x00 never a real query"
        # ``_body_matches`` is the EXACT-body match set; ``_admitted`` is the
        # union of exact-body and bounded-soft matches that ``filter_rows``
        # admits a row on. Two sets rather than one because they answer
        # different questions: ``_admitted`` decides whether a row is SHOWN,
        # while ``_body_matches`` (exact only) decides its ranking TIER and
        # feeds the body-match marker. Cached on the same key as the filter,
        # because the same keystroke recomputes all three.
        self._body_matches: set[str] = set()
        self._admitted: set[str] = set()
        self._body: Static
        #: The panel itself, kept so ``_layout`` can measure the box the panes
        #: are actually drawn into instead of inferring it from the terminal. It
        #: is the CONTAINER rather than a pane on purpose — see ``_layout``.
        self._panel: Container | None = None
        #: Spinner phase for the running marker, advanced by ``_tick``.
        self._frame = 0
        #: ``time.monotonic()`` of the last liveness refresh, or ``-inf`` so the
        #: first tick always refreshes. The picker's data freshness is a stated
        #: bound (``LIVE_REFRESH_INTERVAL_S``) rather than a side effect of the
        #: frame rate; see ``_tick``.
        self._live_refreshed_at = float("-inf")
        #: Has this picker EVER shown an exec row? Latched, never cleared while
        #: the screen lives — see :meth:`_exec_column_latched` for why the
        #: column may widen but must not narrow.
        self._saw_tagged = False
        #: CONDENSED IS THE DEFAULT. Condensed content alone is median 1,346
        #: chars and p90 6,789 against a 60x40 pane holding ~2,400, so 22 of 60
        #: sessions overflow the pane with tool calls already stripped — a
        #: verbose default is a wall the user escapes from on most rows.
        #: Sticky for the LIFETIME of the open picker rather than per row: a
        #: mode that resets as the cursor moves is one the user re-sets on
        #: every row.
        self._verbose = False
        #: The preview's scroll offset, moved by ``ctrl+u``/``ctrl+d``/``ctrl+g``
        #: and deliberately INDEPENDENT of the list cursor.
        self._pane_top = 0
        #: Bounded, cached preview reads, built lazily and discarded with the
        #: screen. ``None`` until first use so a picker that never paints a
        #: preview — a test host, an embedder — pays nothing.
        self._preview_data: SessionPreviews | None = None
        self._sessions_dir: Path | None = None
        #: The layout last APPLIED to the widget tree, and the stacked preview
        #: height that went with it. Both are part of the restyle guard; see
        #: :meth:`_apply_layout`. ``None`` forces the first application on
        #: mount regardless of which side of the breakpoint we start on.
        self._applied_mode: str | None = None
        self._applied_pane_rows: int | None = None
        #: Re-reads each row's live state, supplied by the host that knows how
        #: (``OperatorApp._overlay_live_state``). Optional: a host that does
        #: not pass one gets the pre-refresh behaviour — markers from open,
        #: and no animation — which is what keeps this widget testable without
        #: a registry and usable by an embedder that has none.
        self._refresh_live_state = refresh_live_state
        #: Whether the REVEALED archived rows are on screen. Off is the whole
        #: contract of an archive: the rows are hidden until the user asks for
        #: them, and asking is a deliberate act (``ctrl+a``, or a click on the
        #: toggle row itself).
        self._show_archived = False
        #: How many of the rows the host handed over are archived. Counted once
        #: at open and re-counted on every live refresh, because it decides BOTH
        #: whether the toggle row is drawn at all and what it says — and a
        #: toggle that is drawn when the store holds nothing to show is worse
        #: than no toggle: it teaches a control that answers with an empty list.
        self._archived_total = sum(1 for row in self._all if row.archived)

    # -- state ---------------------------------------------------------------
    # ``visible_rows``/``filter_query``/``_card_text``, not ``visible``/``query``/
    # ``_render``: all three of the shorter names are already Textual's
    # (``Widget.visible``, the ``DOMNode.query`` selector method, and the
    # internal ``Widget._render``), and shadowing them breaks the framework's
    # own focus, query and paint paths from inside the screen.
    @property
    def visible_rows(self) -> list[SessionRow]:
        """The rows the current filter admits, ranked by relevance to the query.

        Empty query -> recency order, unchanged. A non-empty query re-ranks the
        admitted subset by :func:`rank_rows` (name > id > body > soft, recency
        tie-break) and, in the same step that ``set_query`` re-homes the cursor
        to index 0, so the cursor tracks the best match rather than a row that
        ranking then slides away from. Ordering is a pure function of
        ``(rows, query, digests)`` — no run history, no memory of previous
        keystrokes — so a FIXED query never reorders across repaints or resizes,
        AND two routes to the same query produce the same order. Verified on the
        real store across a 20-word list: 0 route divergences.
        """
        if self._filtered_for != self._query:
            # Exact-body hits and bounded-soft hits are computed separately: the
            # union decides which rows are shown, the exact set decides ranking
            # tier and the body-match marker. Both are recomputed only on a
            # query change, never per repaint — scanning 200 digests per paint
            # is the cost this cache exists to avoid.
            #
            # This call is UNLOCKED and shares ``search_index``'s process-wide
            # memo with the server's locked path (``session_search``). Safe only
            # because the picker is a single thread and no process hosts it
            # beside a shared-path caller — the TUI does not run the server
            # in-process. An embedder that did both would need to take
            # ``session_search._SHARED_LOCK`` around this line, because the memo
            # is one entry that two threads can interleave.
            self._body_matches = search_digests(self._digests, self._query)
            # The soft tier is expensive on its first call for a given store —
            # it tokenises every digest and builds a vocabulary over them — so
            # it is not run on every keystroke. WHEN it runs is decided by
            # ``_soft_tier_wanted`` below, which exists because the obvious
            # answers are all wrong in ways that were measured on this surface.
            admitted = filter_rows(self._pool(), self._query, self._body_matches)
            if self._soft_tier_wanted(self._query):
                soft = self._soft_index.search(self._digests, self._query)
                self._admitted = self._body_matches | soft
                # Recomputed only on the soft branch: on the common path the
                # first pass is already the answer, so the uncapped row list is
                # scanned once per query change rather than twice.
                admitted = filter_rows(self._pool(), self._query, self._admitted)
            else:
                self._admitted = set(self._body_matches)
            self._filtered = rank_rows(admitted, self._query, self._body_matches)
            self._filtered_for = self._query
        return self._filtered

    def _pool(self) -> list[SessionRow]:
        """The rows the list may OFFER: everything, or the un-archived ones.

        ONE predicate, read by the filter, by the ranking gate and by the
        painter, so the rows on screen, the count beside them and the marks on
        them can never describe different populations. The alternative —
        filtering at the paint — leaves the cursor, the tally and the search
        tier answering about rows that are not there.
        """
        if self._show_archived:
            return self._all
        return [row for row in self._all if not row.archived]

    @property
    def _archived_toggle(self) -> bool:
        """Whether the toggle row is drawn at all.

        ONLY WHEN THE STORE HOLDS SOMETHING TO REVEAL. A user who has never
        archived a conversation gets a list identical to the one that shipped
        before this feature — no row, no cells, no key to learn — which is the
        same "a feature nobody uses costs nothing" rule the exec column
        follows.
        """
        return self._archived_total > 0

    def _toggle_row_text(self) -> str:
        """The toggle as one plain line, or ``""`` when it is not drawn."""
        if not self._archived_toggle:
            return ""
        state = "shown" if self._show_archived else "hidden"
        hint = "ctrl+a to hide" if self._show_archived else "ctrl+a to show"
        return f"Archived ({self._archived_total}) {state} — {hint}"

    def action_toggle_archived(self) -> None:
        """Reveal or hide the archived rows.

        The cursor is re-homed to the top of the list rather than left pointing
        at an index that may no longer exist: hiding the archived rows can
        shorten the list under a cursor that was on one of them, and a cursor
        past the end is a picker whose next Enter has nothing to choose.
        ``set_query``\'s own re-home does the same for the same reason — but
        only when the QUERY changed, so it cannot be borrowed for this.
        """
        self._show_archived = not self._show_archived
        # The filter cache is keyed on the query, and the query did not change:
        # without this the revealed rows would not appear until the next
        # keystroke.
        self._filtered_for = "\x00"
        self._move_to(0)

    def _clicked_toggle(self, event) -> bool:  # type: ignore[no-untyped-def]
        """Whether a mouse event landed on the toggle row.

        THE WHOLE LINE IS THE TARGET, not just the words in it. The row exists
        for exactly one purpose and is one row tall, so the reading a user has
        — "that line about archived conversations" — is the one that hits; a
        text-only hit box would answer a click two cells to the left of the
        word as nothing at all. Measured against the results pane's region for
        the reason ``_index_at`` is: the card is one ``Static``, and the
        backdrop covers the whole screen.
        """
        if not self._archived_toggle:
            return False
        results = getattr(self, "_results", None)
        if results is None or not results.is_mounted:
            return False
        region = results.region
        if not region.contains(event.screen_x, event.screen_y):
            return False
        # The toggle is the FIRST line of that pane; the rows start one line
        # below it (``_header_rows``).
        return event.screen_y - region.y == 0

    def set_asks_total(self, total: int) -> None:
        """Restate the fleet total after an OFF-THREAD read (round 2: F5).

        The screen opens on the poll's last answer — reading the whole index on
        the keypress that pushed it put a session-store walk between the user and
        their own screen — and the correction lands a beat later. Repainting the
        chrome row alone, like every other single-line change here.
        """
        total = max(0, int(total or 0))
        if total == self._asks_total:
            return
        self._asks_total = total
        if self.is_mounted:
            self._repaint()

    def _clicked_asks_note(self, event) -> bool:  # type: ignore[no-untyped-def]
        """Whether a mouse event landed on the chrome row's `asks: N` (U2).

        THE NOTE'S OWN CELLS, not the whole line: the archived toggle can claim
        its entire row because the row exists for one purpose, but this one
        carries a counter, legends and the way out, and a click on any of those
        means nothing about asks. The span comes from `_filter_text` — the same
        bytes that are painted — and the column is resolved against the pane's
        CONTENT region, so neither the target nor the leading padding can drift
        from what the user sees.
        """
        span = self._asks_span
        if span is None:
            return False
        # THE FILTER ROW is where this note is painted (`_filter_text`), the
        # bottom line of the picker — not the results pane's first line, which
        # carries the archived toggle. Both are single-line chrome and both
        # resolve their column against their own CONTENT region, so neither the
        # target nor the leading padding can drift from what the user sees.
        filter_row = getattr(self, "_filter", None)
        if filter_row is None or not filter_row.is_mounted:
            return False
        region = filter_row.region
        if not region.contains(event.screen_x, event.screen_y):
            return False
        content = getattr(filter_row, "content_region", None)
        left = int(content.x) if content is not None else int(region.x)
        column = event.screen_x - left
        return span[0] <= column < span[1]

    def _drawable_rows(self) -> int:
        """The list pane's row budget, after the chrome drawn above the rows.

        Every consumer of the row budget reads it from here — the fit, the
        hit-test and the footer's counter — so a toggle row that appears cannot
        leave one of them claiming a row the pane does not have. That is the
        defect this indirection exists to prevent: ``fit_rows`` would draw one
        row past the pane and the counter would agree with it.
        """
        return max(0, self._layout().list_rows - self._header_rows())

    def _soft_tier_wanted(self, query: str) -> bool:
        """Whether to run the bounded soft tier for ``query``.

        Delegates to ``session_search.soft_tier_wanted`` — the gate, the tier
        floor it counts against and the name/id test it mirrors all live there,
        with the measurements behind the floor. This exists as a method only
        because the caching in :attr:`visible_rows` reads better with the store
        it is gating in scope; the picker holds rows the phone and the desktop
        do not, which is why the predicate takes them as an argument.
        """
        return soft_tier_wanted(self._pool(), query)

    @property
    def body_matched_ids(self) -> set[str]:
        """Ids on screen because their CONVERSATION matched, not their name.

        Reads through :attr:`visible_rows` rather than the cached set directly,
        so the two can never answer for different queries.

        Keyed on ``_admitted`` (exact-body OR soft), not the exact-body set: a
        row surfaced only because a PAST name or a typo/prefix matched is just
        as much "found on something other than the visible name" as an exact
        body hit, and the marker means exactly that — otherwise a soft or
        past-name hit reads as the filter returning an arbitrary row.
        """
        rows = self.visible_rows
        return {row.id for row in rows if matched_in_body(row, self._query, self._admitted)}

    @property
    def filter_query(self) -> str:
        return self._query

    @property
    def selected_index(self) -> int:
        return self._selected

    def selected_id(self) -> str | None:
        """The highlighted session's id, or ``None`` when nothing matches."""
        rows = self.visible_rows
        if not rows:
            return None
        return rows[min(self._selected, len(rows) - 1)].id

    # -- actions -------------------------------------------------------------
    def _dismiss_result(self, result: str | None) -> None:
        """Dismiss after releasing a hovered row's pointer shape."""
        # The modal leaves without another mouse move; make the inline rule's
        # observer restore OSC 22 while the screen still owns the pointer.
        self.styles.pointer = "default"
        self.dismiss(result)

    def action_cancel(self) -> None:
        self._dismiss_result(None)

    def action_choose(self) -> None:
        # Enter on an empty result set is not a choice. Dismissing with None
        # here (rather than ignoring the key) means Enter always closes the
        # picker, which is what a user who has typed a bad filter expects.
        self._dismiss_result(self.selected_id())

    def action_move(self, delta: int) -> None:
        self._move_to(self._selected + delta)

    def action_page(self, delta: int) -> None:
        self._move_to(self._selected + delta * self._page_rows())

    def action_jump(self, to_end: int) -> None:
        self._move_to(len(self.visible_rows) - 1 if to_end else 0)

    def action_toggle_verbose(self) -> None:
        """Flip condensed/verbose. Sticky until the picker closes."""
        self._verbose = not self._verbose
        self._pane_top = 0
        self._repaint()

    def action_pane_scroll(self, direction: int) -> None:
        """Scroll the preview WITHOUT moving the list cursor."""
        self._pane_top = max(0, self._pane_top + direction * PREVIEW_SCROLL_LINES)
        self._repaint()

    def action_pane_end(self) -> None:
        """Jump the preview to the newest turn.

        THE CLAMP IS THE PAINT'S OWN BUDGET, not the pane's reserved height:
        reserving a row for the status marker makes the painted window one row
        shorter than `_pane_height`, so clamping against the latter left the
        chord named "newest" one line short of the newest turn — the frame read
        `199–201 of 202` while the line below was reachable (design round 5,
        D9). Both numbers now come from `_pane_body_rows`.
        """
        lines = self._preview_lines()
        self._pane_top = max(0, len(lines) - self._pane_body_rows(len(lines)))
        self._repaint()

    def action_backspace(self) -> None:
        if self._query:
            self.set_query(self._query[:-1])

    def on_key(self, event) -> None:  # type: ignore[no-untyped-def]
        """Printable keys type into the filter.

        Handled here rather than as bindings because the filter accepts every
        character; a binding per key would be a table of ninety-five entries
        that still missed the ninety-sixth.
        """
        char = event.character
        if char is not None and char.isprintable() and len(char) == 1:
            event.stop()
            event.prevent_default()
            self.set_query(self._query + char)

    def on_paste(self, event) -> None:  # type: ignore[no-untyped-def]
        """A bracketed paste into the filter.

        A clipboard drop arrives as ONE ``Paste`` event, never as the keystrokes
        ``on_key`` collects, and nothing on this screen can hold focus — so
        Textual routes the paste to the screen (``App.on_event`` forwards it to
        ``focused or screen``) and, with no handler here, drops it: the filter
        stays empty and the list stays unfiltered, with nothing on screen to say
        why. Pasting a session name or id copied out of another terminal is the
        gesture this filter exists for.

        The payload needs five things a keystroke never does, in THIS order:

        * **Line breaks unwrapped to ``\\n`` first.** ``\\r`` is a C0 control, so
          the strip below DELETES it — before the collapse can treat it as a
          separator. A terminal delivers a pasted line break as CR, so
          ``"parser\\rcrash"`` reached the filter as ``"parsercrash"`` and matched
          0 rows. Three siblings normalise CR the same way
          (``editor.py``, ``key_prompt.py``, ``ask_picker.py``).
        * **Control sequences stripped.** ``on_key`` admits printable characters
          only, so this is the ONE route by which an escape sequence can reach
          ``_query`` — and the filter row paints ``_query`` verbatim into a
          ``Text`` the terminal then interprets (measured: a pasted
          ``\\x1b[31m`` survives into the compositor's strip). ``key_prompt``
          strips for the same reason.
        * **Whitespace collapsed to single spaces, edges KEPT.** The row is
          ``FILTER_ROWS`` tall with ``overflow="ellipsis"``, so a newline would
          paint a second line no layout budgeted for; and an interior newline
          matches nothing, because ``filter_rows`` takes ONE exact substring —
          measured, ``"parser\\ncrash"`` admits 0 rows where ``"parser crash"``
          admits the row it was pasted for. ``str.split()`` also drops the EDGE
          whitespace, which welds a column-selection copy onto the typed prefix
          (``"parser"`` + ``" crash"`` → ``"parsercrash"``), so one edge space is
          put back — see :data:`PASTE_EDGE_SPACE`.
        * **Bidi overrides removed** — see :data:`PASTE_BIDI_CONTROLS`. The strip
          keeps Cf characters on purpose, and U+202E reverses the rendered order
          of the row that echoes the query back.
        * **Length bounded** — see :data:`PASTE_QUERY_MAX_CHARS`. The bound is on
          ONE paste's contribution, not on the resulting query: a user who typed
          150 characters first keeps them.

        Appends, like every typed character does, rather than replacing what the
        user already typed — and lands only if it paints at least one cell, so a
        paste of nothing but zero-width characters is a no-op rather than an
        invisible 200-character query.
        """
        raw = getattr(event, "text", "") or ""
        # Line breaks become spaces BEFORE the strip, which DELETES them: `\r` is
        # in the strip's own C0 class, so a CR-separated paste reached `.split()`
        # already welded into one word. Real terminals deliver a pasted line break
        # as CR, so this was the common case, not the exotic one.
        unwrapped = raw.replace("\r\n", "\n").replace("\r", "\n")
        stripped = strip_control_sequences(unwrapped)
        core = " ".join(stripped.split())
        # `.split()` drops the EDGES too; a column-selection copy routinely carries
        # one, and welding it onto the typed prefix is what stops the match.
        # ONE space at the seam, whoever supplied it. `trail` keeps a paste's own
        # trailing space for the NEXT paste, so a `lead` that fired regardless of
        # what preceded it produced `'parser  crash'` across two appends — and
        # `filter_rows` strips the query's edges but never collapses its interior,
        # so the doubled needle matched 0 rows (measured). Tab counts as an edge
        # space here because `"\t".isprintable()` is False: a query can only end in
        # one by having been pasted, never by being typed.
        seam_is_open = bool(self._query) and self._query[-1:] not in PASTE_EDGE_SPACE
        lead = " " if core and seam_is_open and stripped[:1] in PASTE_EDGE_SPACE else ""
        trail = " " if core and stripped[-1:] in PASTE_EDGE_SPACE else ""
        text = (lead + core + trail).translate(PASTE_BIDI_CONTROLS)[:PASTE_QUERY_MAX_CHARS]
        # Stopped whether or not anything survived the strip: the gesture was
        # addressed to this modal, and a whitespace-only paste bubbling on past
        # it serves nothing.
        event.stop()
        event.prevent_default()
        # `cell_len`, not truthiness: a paste of 300 zero-width characters is a
        # true string that paints NOTHING, leaving a 200-char query behind an
        # empty-looking row that only 200 backspaces clear.
        if cell_len(text.strip()):
            self.set_query(self._query + text)

    # -- mouse ---------------------------------------------------------------
    # The wheel moves the cursor a row at a time, which scrolls the window with
    # it (``_move_to`` keeps the selection on screen). Clamped, like every
    # other movement here: a scroll gesture that wrapped to the other end of
    # the list would read as the picker resetting itself. Every handler stops
    # the event so one gesture does not also scroll the transcript behind.
    #
    # THE WHEEL OVER THE PREVIEW MOVES THE PREVIEW. It used to move the LIST
    # cursor: at 120x36 one notch over the pane took the selection 1 → 2, and at
    # 200x50 5 → 6 while also resetting the pane's offset 50 → 0, so the gesture
    # a mouse user reaches for on the new pane CHANGED WHICH CONVERSATION WAS
    # BEING PREVIEWED (UX round 1, U3). The pane is a scrollable document, so
    # the wheel over it scrolls it by the same step the ``ctrl+u``/``ctrl+d``
    # chords use — one gesture, one meaning, whichever input device it came
    # from.
    def _over_preview(self, event) -> bool:  # type: ignore[no-untyped-def]
        """Is the pointer over the preview pane?

        Tested against the pane's own ``region`` in SCREEN coordinates — the
        same measurement ``_index_at`` makes for the list — rather than by
        resolving a row, because the preview is not a list and has no rows.
        """
        preview = getattr(self, "_preview", None)
        if preview is None or not preview.is_mounted:
            return False
        return bool(preview.region.contains(event.screen_x, event.screen_y))

    def on_mouse_scroll_down(self, event) -> None:  # type: ignore[no-untyped-def]
        event.stop()
        if self._over_preview(event):
            self.action_pane_scroll(1)
            return
        self.action_move(1)

    def on_mouse_scroll_up(self, event) -> None:  # type: ignore[no-untyped-def]
        event.stop()
        if self._over_preview(event):
            self.action_pane_scroll(-1)
            return
        self.action_move(-1)

    def on_click(self, event) -> None:  # type: ignore[no-untyped-def]
        """Primary-button click on a row resumes it; a click on the preview does nothing.

        The picker is a full screen the mouse can already SCROLL — the wheel
        moves the list under the cursor, or the preview under the pointer — and
        a list you can scroll with the mouse and cannot click with it is a
        half-built affordance.

        Button 1 only. The action behind this disposes the live session and
        reboots, which is not something a right-click asking for a context
        menu, or a stray middle-click paste, should be able to trigger.

        **A CLICK IN THE PREVIEW IS DELIBERATELY INERT, and the event is still
        stopped.** Choosing a conversation is the list's job, the pane has no
        row under a pointer to choose, and the alternative reading — "click the
        preview to resume what it shows" — would put a session-disposing action
        on the one surface that also has to accept a click to move focus.
        Before this, such a click resolved to no row (``_index_at`` measures the
        RESULTS pane) and fell through to the transcript behind the modal, which
        is the ambiguity UX round 1, U3 recorded as "a click there does nothing"
        — nothing on the picker, something underneath it.
        """
        if getattr(event, "button", 1) != 1:
            return
        if self._over_preview(event):
            event.stop()
            return
        if self._clicked_asks_note(event):
            # Stopped like every other hit this handler resolves: one gesture
            # owns the viewport. Dismissing with the sentinel is how this screen
            # returns anything other than a session — the app opens the fleet
            # list on it.
            event.stop()
            self._dismiss_result(PICKER_FLEET_ASKS)
            return
        if self._clicked_toggle(event):
            # Stopped like every other hit this handler resolves: one gesture
            # owns the viewport, and a click that both toggled the row and fell
            # through to the transcript behind the modal is two actions.
            event.stop()
            self.action_toggle_archived()
            return
        index = self._index_at(event)
        if index is None:
            return
        event.stop()
        rows = self.visible_rows
        if 0 <= index < len(rows):
            self._selected = index
            self._dismiss_result(rows[index].id)

    def on_mouse_move(self, event) -> None:  # type: ignore[no-untyped-def]
        index = self._index_at(event)
        # One hit-test for two effects: the pointer shape AND the toggle's own
        # hover ground (design round 1, D5) — the toggle is a control, and until
        # now only the hand said so, so the mouse path was invisible until it was
        # used. Computed once because `_clicked_toggle` measures a region.
        on_toggle = index is None and self._clicked_toggle(event)
        # The ask note is a control too (design round 2: U12), and this is the
        # one hit test that decides both of its effects: the hand, and the
        # underline `_filter_text` paints on exactly these cells. Measured
        # against the SAME span the click reads, so the shape and the press
        # target cannot disagree.
        on_asks = index is None and self._clicked_asks_note(event)
        if index != self._hovered:
            self._hovered = index
            self._repaint()
        if on_toggle != self._toggle_hovered:
            self._toggle_hovered = on_toggle
            self._repaint()
        if on_asks != self._asks_hover:
            self._asks_hover = on_asks
            self._repaint()
        # Hand pointer over a row only (a click resumes it); the card's
        # padding and headers keep the default shape — EXCEPT the Archived
        # toggle, which is a control: it takes the hand too, because it is the
        # only thing in this pane a click does something other than resume.
        # The inline-rule assignment drives `Screen.update_pointer_shape()`
        # through the property's own observer and no-ops when the shape did not
        # change.
        self.styles.pointer = "pointer" if index is not None or on_toggle or on_asks else "default"

    def on_leave(self, event) -> None:  # type: ignore[no-untyped-def]
        if self._hovered is not None or self._toggle_hovered or self._asks_hover:
            self._hovered = None
            self._toggle_hovered = False
            self._asks_hover = False
            self._repaint()
        self.styles.pointer = "default"

    def _index_at(self, event) -> int | None:  # type: ignore[no-untyped-def]
        """List index under a mouse event, or ``None`` anywhere else.

        Measured against the BODY's region rather than the event's own widget:
        the card is one ``Static``, so a click anywhere in it reports a y
        relative to the whole block — header and rule included.

        Three guards, all load-bearing, because this feeds ``on_click`` and a
        false positive there DISPOSES THE LIVE SESSION and reboots onto another
        one. The first cut had none of them: a click on the footer resolved to
        session #12, the blank spacer to #10, and the dimmed backdrop beside
        the card to row 0.

        - the point must be inside the body's region (the modal's backdrop
          covers the whole screen and bubbles clicks from well outside the card,
          including columns to its left where ``y`` alone still looks valid);
        - the row must be inside the DRAWN page, not merely inside the list —
          the footer and the spacer sit below the last row and their offsets
          resolved to real sessions further down the list;
        - and the resulting index must still be a row that exists.
        """
        results = getattr(self, "_results", None)
        if results is None or not results.is_mounted:
            return None
        region = results.region
        if not region.contains(event.screen_x, event.screen_y):
            return None
        line = event.screen_y - region.y - self._header_rows()
        rows = self.visible_rows
        costs = self._row_costs()
        drawn = fit_rows(costs, self._offset, self._drawable_rows())
        if line < 0:
            return None
        # A ROW THAT DRAWS A CONTEXT LINE OCCUPIES TWO LINES, so the click's
        # line offset is walked against the real per-row costs rather than used
        # as an index. Treating it as an index resolved every click below the
        # first context line to the wrong session — and a false positive here
        # DISPOSES THE LIVE SESSION and reboots onto another one.
        used = 0
        for step in range(drawn):
            index = self._offset + step
            if index >= len(rows):
                return None
            cost = costs[index]
            if used <= line < used + cost:
                return index
            used += cost
        return None

    # -- geometry ------------------------------------------------------------
    def _layout(self) -> PickerLayout:
        """The geometry for the box the panes are actually drawn into.

        The plan's INPUT is a TERMINAL size, because that is what its arithmetic
        and ``STACK_BELOW_COLS`` are written in and what every caller passes.
        What it must not do is claim cells the paint does not have, and since the
        panel is no longer the whole terminal (``PICKER_INSET_*`` in the sheet)
        the terminal alone no longer answers that: the box the panes are drawn
        into is the panel's CONTENT region, inset by the sheet's padding as well.

        So a resolved measurement WINS: the panel's content box, stated back as
        the terminal size one full inset wider. The round trip is exact by
        construction, and a sheet whose padding disagrees with
        ``SCREEN_INSET + PICKER_INSET_*`` is precisely what
        ``test_the_inset_matches_the_painted_frame`` reads back and fails on.

        THE FALLBACK IS THE FIRST PAINT: before the panel is mounted there is no
        resolved geometry to read, so the terminal minus the inset — which is
        what ``plan_layout`` applies — is the only available answer, and it is
        the same answer.

        The measured box is the CONTAINER's, never a pane's. A pane's height LAGS
        the paint — on mount a widget height reads one row ahead of the settled
        layout and after a resize it reads the PREVIOUS geometry, which made the
        footer counter claim ``13 drawn`` over 12 rendered rows at 80x24. A
        container carrying ``width: 100%; height: 100%`` has no such lag: its box
        is a function of the screen's, resolved in the same layout pass, which
        the live-resize test pins by resizing the app under a settled picker.

        AND IT IS CLAMPED TO THE TERMINAL, because the measurement can only ever
        make the plan SMALLER, never larger. The conversion above assumes the
        sheet's ``padding`` resolved; a host with no stylesheet at all — the
        lightweight ``_PickerHost`` in the tests, which declares no ``CSS_PATH``
        — has a panel as wide as its screen, so ``measured + inset`` overshoots
        the terminal by exactly the inset and the plan would claim cells the
        paint does not have in the one direction that clips silently. Taking the
        smaller of the two is right in every case: with the sheet applied they
        are equal, and with the padding absent or smaller than the constants the
        terminal is the honest bound. Drift the other way (a sheet padding LARGER
        than the constants) is caught by
        ``test_the_inset_matches_the_painted_frame``.
        """
        measured = self._panel_box()
        try:
            size = self.app.size
            terminal = (max(1, size.width), max(8, size.height))
        except Exception:  # pragma: no cover - only before the app has a screen
            terminal = (80, 24)
        if measured is None:
            width, height = terminal
        else:
            width = min(measured[0], terminal[0])
            height = min(measured[1], terminal[1])
        return plan_layout(width, height, querying=bool(self._query.strip()))

    def _panel_box(self) -> tuple[int, int] | None:
        """The panel's resolved content box as a TERMINAL size, or ``None``.

        ``None`` means "no resolved geometry yet", which is the first paint and
        nothing else. The conversion to terminal terms is the inverse of what
        ``plan_layout`` subtracts, so the two agree exactly whenever the sheet's
        ``padding`` and this module's inset constants agree.
        """
        panel = getattr(self, "_panel", None)
        measured_w = _content_width(panel)
        measured_h = _content_height(panel)
        if not measured_w or not measured_h:
            return None
        return (
            measured_w + 2 * OUTER_INSET_COLS,
            measured_h + 2 * OUTER_INSET_ROWS,
        )

    def _usable(self) -> int:
        """The results pane's REAL text width — the ONE definition.

        Measured off the RESOLVED widget rather than off a fraction of the
        app: ``3fr`` of the split is what the row actually gets, and guessing
        it wrapped every row onto a second line at 80 columns. The fallback
        matters on the first paint, before layout resolves.

        IT IS THE CONTENT BOX, WITH NOTHING TAKEN OFF IT. An earlier version
        subtracted two cells on the belief that "the widget's own padding is
        inside its reported width"; it is not — Textual's ``region`` is the
        border box and ``size`` is the box INSIDE the padding, so the pane's
        text width is exactly ``size.width``. That belief left this number two
        cells below ``plan_layout.list_width`` (the same box) and truncated every
        grep context line two cells early, which is the "two arithmetics for one
        quantity" this file keeps having to close.

        THE FLOOR MUST NOT CLAIM CELLS THE WIDGET DOES NOT HAVE, which is the
        same rule ``_pane_width`` states for the preview: a ``12`` applied
        unconditionally answered 12 in a 4-cell pane and put the ROW WIDER THAN
        THE PANE, wrapping a row the budget counted once onto two painted lines.
        """
        measured = _widget_size(getattr(self, "_results", None), "width")
        if measured:
            return max(1, measured)
        return max(1, self._layout().list_width)

    def _context_width(self) -> int:
        """Cells the grep context line gets: the indent off the pane width.

        Floored at one cell rather than at ten, for the reason ``_usable`` gives:
        a floor above the box wraps the context line onto painted lines the row
        budget never counted. At 24 columns and above this changes nothing — the
        measured box is the larger value there, which is where every frame the
        design round looked at lives.
        """
        return max(1, self._usable() - CONTEXT_INDENT)

    def _pane_width(self) -> int:
        """The preview's REAL text width, measured off the resolved widget.

        ``measured`` is the pane's CONTENT width, so the two cells taken off it
        are the body's own indent (``wrap_turns`` is handed this and the body
        line is then indented by ``PREVIEW_BODY_INDENT``).

        THE FLOOR MUST NOT CLAIM CELLS THE WIDGET DOES NOT HAVE. It is there so
        the arithmetic cannot degenerate at a tiny pane, but it used to be
        applied unconditionally — and on a 20-column terminal the pane's content
        is 16 cells while it answered 20, so EVERY line the pane built (body
        wraps, the rule, both truncations) was four cells too wide, wrapped onto
        a second row, and took a row the budget never counted. That is the same
        defect as the stacked `-1` and the reserved status row, one width model
        over: the arithmetic claiming room the paint does not have. Below the
        floor the MEASURED width wins, and nothing changes at 24 columns or
        above, where the measurement has always been the larger of the two.
        """
        measured = _widget_size(getattr(self, "_preview", None), "width")
        if measured:
            return min(measured, max(PREVIEW_MIN_TEXT, measured - 2))
        # The plan's own preview width, NOT floored at PREVIEW_MIN_TEXT: the
        # floor belongs over a MEASUREMENT (it exists so a wrap width cannot
        # degenerate), and applying it to the plan's number instead claimed 20
        # cells for a pane the plan had just been told is 8 — the same over-claim
        # as the header's, one paint earlier.
        return max(1, self._layout().preview_width)

    def _content_rows(self) -> int:
        """Rows INSIDE the pane's own border and padding: its text budget.

        ``content_region.height`` ALREADY EXCLUDES THE BORDER, which its own
        docstring says ("inside ``widget``'s own border and padding") and a
        frame measures: at 100x30 the pane's region is 9 rows while its content
        region and its ``size`` are both 8, and the ninth is the stylesheet's
        ``border-top``. Subtracting that border a SECOND time cost the pane a
        line of conversation at EVERY stacked size — measured against the
        finished frame, 100x20 painted 7 of its 8 rows with a blank tail,
        100x30 8 of 9, 100x16 5 of 7 — and at 100x16 it is what tipped the pane
        into the state where its status row could not fit at all, so the
        affordance D1/U2 added was the line that vanished (agent review round
        4, both findings).
        """
        measured = _content_height(getattr(self, "_preview", None))
        if measured:
            return measured
        # Nothing mounted to measure yet (the screen is not in the tree), so
        # fall back to the plan — which measures the pane's REGION and so does
        # count the stacked border row that ``content_region`` does not.
        plan = self._layout()
        return max(0, plan.preview_rows - (1 if plan.mode == "stacked" else 0))

    def _pane_height(self, total: int | None = None) -> int:
        """Body lines the preview can show: its content rows less its header.

        The header is the name, the two clocks, an optional ``model · cwd``
        line and the rule, so the reservation is asked of the header the pane
        will actually draw rather than assumed at a constant — and the optional
        row is itself asked of the READ (``total``), because the rows it competes
        with are claimed in a fixed order (see ``_meta_row``). ``total`` is
        ``None`` from callers that only want the budget to state, which reads as
        "the whole read does not fit" — the conservative answer, and the one the
        pane's own smallest sizes get anyway.

        NO FLOOR. The old ``max(1, ...)`` turned "this pane cannot fit a line of
        conversation" into "emit one anyway" while the caller had already
        reserved the status row, and Textual resolved the contradiction by
        clipping the LAST line — the status row — silently. Zero is a real
        answer: the plan keeps such a pane from being drawn at all
        (``PREVIEW_DRAW_MIN``), and the header sheds its optional row before it
        gets here, so zero is reachable only if the stylesheet gives the pane
        less room than the plan promised.
        """
        return max(0, self._content_rows() - self._preview_header_rows(total))

    def _pane_body_rows(self, total: int) -> int:
        """Rows the pane's BODY paints for a ``total``-line conversation.

        ONE definition of the status row's reservation, shared by the paint
        (``_preview_text``) and by the scroll that has to land inside it
        (``action_pane_end``). ``ctrl+g`` used to clamp against the RESERVED
        height while the paint used the reduced budget, so the chord named
        "newest" stopped one line short of the newest turn — the row it
        reported and the rows it painted disagreed (design round 5, D9).

        THE ROW IS RESERVED ONLY WHEN THERE IS ONE TO SPARE. Reserving it
        unconditionally meant ``max(1, height - 1)`` emitted a body line AND a
        status line into a one-row budget; the status row lost, so the pane
        either painted chrome and an inverted ``1–0 of N`` with no conversation
        at all, or painted the conversation and silently dropped the affordance
        this row exists to provide (agent review round 4, MAJOR; UX round 2,
        U5). At one row the CONVERSATION wins: it is what the pane is for, and
        the status row says nothing worth having about a window nobody can read.
        """
        height = self._pane_height(total)
        if height >= 2 and total > height:
            return height - 1
        return height

    def _page_rows(self) -> int:
        """Session rows the list can actually DRAW right now.

        No ``PAGE_ROWS_MAX``: the row count is bounded only by the terminal.
        That 10-row ceiling drew 10 rows out of 140 at every terminal height —
        7% — while a 60-row terminal has room for 41.
        """
        costs = self._row_costs()
        return fit_rows(costs, self._offset, self._drawable_rows())

    def _header_rows(self) -> int:
        """Rows above the first session row.

        ONE when the Archived toggle is drawn — it sits at the top of this pane,
        inside the same text block, so the mouse hit-test has to subtract it or
        every row below it resolves one session too early. Zero otherwise: the
        title, the tally and the keys live in the filter row, and the preview is
        a separate widget — which is precisely why the mouse hit-test can
        measure against this pane's own region.

        It is added to the ROW BUDGET's account too (``_drawable_rows``), because
        a line that takes a line has to come out of the budget the rows are
        fitted into, not out of the pane.
        """
        return 1 if self._archived_toggle else 0

    def _exec_column_latched(self, rows: Sequence[SessionRow]) -> bool:
        """Should the exec column be reserved? Once yes, yes until the picker closes.

        The column may WIDEN during a picker's life and must never NARROW, and
        the asymmetry is the whole point. Widening is caused by the user's own
        act — typing a filter that admits an exec row — so the movement has an
        author and reads as a response. Narrowing is caused by a one-shot
        ENDING, which nobody in front of the terminal did, and which happens on
        the normal completion of every ``lop exec`` run rather than in some edge
        case. Round 1 (D1) measured the result: `any_tagged` flips false,
        `exec_col` goes 7 → 0, `plan_columns` `(67,6,12) → (76,6,12)`, and every
        name on screen jumps 7 cells left with no keystroke — under the cursor,
        on a timer. A list that lurches when a row quietly stops being special
        reads as a glitch, which is precisely the reaction `EXEC_MARKER` exists
        to prevent ("a row vanishing under the cursor reads as a bug unless the
        row said what it was"). The reaped row still loses its own 7 characters
        of tag, so the change that actually happened is still visible; what it
        no longer does is move everything else.

        Latched on the SCREEN, not on the row set, because "the result set for
        one open picker" is the span the fixed-chrome rule is really about, and
        a closed-and-reopened picker legitimately starts over from what is live
        then. The cost is one reserved column of 7 cells persisting after the
        last exec row is gone, which is the same tax the column charged a moment
        earlier and which the drop ladder already knows how to shed at narrow
        widths (round 1, D4 — accepted deliberately).
        """
        if any(getattr(row, "kind", "") in TAGGED_KINDS for row in rows):
            self._saw_tagged = True
        return self._saw_tagged

    # -- internals -----------------------------------------------------------
    def set_query(self, query: str) -> None:
        """Apply a filter and put the cursor on the FIRST match.

        Not the nearest surviving row: clamping the old index meant narrowing
        a list usually landed the cursor on the LAST match, so the row Enter
        would take was the least related one still standing. Every finder the
        user has met — fzf, a command palette, this app's own command picker —
        answers a narrowing query with its best match at the top.
        """
        if query == self._query:
            return
        self._query = query
        self._selected = 0
        self._offset = 0
        self._repaint()

    def _move_to(self, index: int) -> None:
        rows = self.visible_rows
        if not rows:
            self._selected = 0
            self._offset = 0
            self._repaint()
            return
        # Clamped, never wrapping: a Down at the bottom that silently returned
        # to the top reads as the list having reset itself.
        self._selected = max(0, min(len(rows) - 1, index))
        # Scroll only far enough to keep the cursor on screen, so the list is
        # stable while paging through the middle of it.
        page = self._page_rows()
        if self._selected < self._offset:
            self._offset = self._selected
        elif self._selected >= self._offset + page:
            self._offset = self._selected - page + 1
        self._offset = max(0, min(self._offset, max(0, len(rows) - page)))
        self._repaint()

    # -- preview -------------------------------------------------------------
    def _previews(self) -> SessionPreviews:
        """The per-picker preview cache, built lazily and discarded with the screen."""
        if self._preview_data is None:
            self._preview_data = SessionPreviews(self._sessions_dir or config_dir() / "sessions")
        return self._preview_data

    def use_previews_for_test(self, sessions_dir: Path) -> None:
        """Point the preview layer at a fixture store. Tests only."""
        self._sessions_dir = Path(sessions_dir)
        self._preview_data = None
        self._repaint()

    def _meta_row(self, total: int | None = None) -> int:
        """Rows the optional ``model · cwd`` line gets: 1, or 0 when it is shed.

        THE PANE'S ROWS ARE SPENT IN A FIXED ORDER, and this is the last claim in
        it: **conversation rows, then the counter row, then the optional
        ``model · cwd`` row.** Each step is only asked about once the ones before
        it have been paid for, which is why the answer needs the READ (``total``)
        as well as the room.

        1. The name, the two clocks and the rule are never shed.
        2. One line of conversation is never the row that goes (UX round 2, U5:
           the smallest drawn pane painted its whole header and not one word of
           the session). The optional row therefore asks for a row only when
           ``base + this + 1`` fits at all.
        3. The counter row is claimed next, and it can only be claimed while
           there is a conversation row UNDER it to state a position about — so
           the row this one costs is the difference between a STATED clip and a
           SILENT one. That is what the previous rule missed: it required room
           for the conversation line but knew nothing about the counter, so at
           five content rows with a checkpoint the optional row was kept and the
           counter dropped (agent review round 5, NOTE), and at 40x15 with a
           checkpoint the frame showed `model · cwd` where it could have shown
           `1–1 of N`.
        4. Only what is left over goes to this row.

        ONE predicate, so the reservation and the paint cannot disagree about
        whether the line is drawn — the row count and ``_preview_text`` both
        ask this.
        """
        if not self._selected_checkpoint():
            return 0
        # 1 + 2, at this row's own expense: the header is one row longer while
        # it is drawn, so the question is asked of `base + this + 1`.
        kept = self._content_rows() - PREVIEW_HEADER_BASE - 1
        if kept < 1:
            return 0
        # 3: the counter row is claimed only when the read does not fit the body
        # it would leave — and it needs a row under it to be claimed at all.
        if total is not None and total <= kept:
            return 1
        return 1 if kept >= 2 else 0

    def _preview_header_rows(self, total: int | None = None) -> int:
        """Rows the preview header occupies: name, clocks, optional meta, rule.

        Asked of the header that will actually be drawn, because the
        ``model · cwd`` line is omitted ENTIRELY when there is no checkpoint
        (D7) — reserving a row for it would leave the blank the placeholder was
        removed to avoid — and shed when the pane cannot spare it (``_meta_row``,
        which owns the precedence between it and the counter row).
        """
        return PREVIEW_HEADER_BASE + self._meta_row(total)

    def _selected_row(self) -> SessionRow | None:
        rows = self.visible_rows
        if not rows:
            return None
        return rows[min(self._selected, len(rows) - 1)]

    def _selected_checkpoint(self) -> dict[str, object]:
        row = self._selected_row()
        if row is None or is_cloud_session_row(row):
            return {}
        try:
            return self._previews().checkpoint(row.id)
        except Exception:  # pragma: no cover - a broken store must not stop the paint
            return {}

    def _preview_lines(self) -> list[tuple[str, str]]:
        """``(kind, line)`` for the selected row's conversation."""
        row = self._selected_row()
        if row is None or is_cloud_session_row(row):
            return []
        try:
            previews = self._previews()
            turns = previews.verbose(row.id) if self._verbose else previews.condensed(row.id)
            # The body's own two-space indent is subtracted from the wrap
            # budget, not added on afterwards: a line wrapped to the full pane
            # width becomes indent + width once drawn, which is one cell past
            # the pane. Textual then wraps it onto a second row, pushing the
            # real last line out and leaving the role header above it orphaned
            # — the D30 shape, reintroduced from the other end. Measured in a
            # rendered 100x30 frame, where a 94-cell line drew at 96 in a
            # 96-cell pane.
            # ``height`` is DECORATIVE at this call site — ``wrap_turns`` clips
            # nothing (its own note says so) and the pane's window is cut later,
            # once the body budget is known. That budget is resolved in
            # ``_preview_text`` AFTER this read is in hand, because the optional
            # ``model · cwd`` header row is claimed last and its answer depends on
            # the READ (see ``_meta_row``): asking here would ask with the wrong
            # number. `_pane_height()` with no read is the conservative answer and
            # changes nothing about the lines this returns.
            return wrap_turns(
                turns,
                self._pane_width() - PREVIEW_BODY_INDENT,
                self._pane_height(),
                first_user_gutter=opener_gutter(row.opened_by),
            )
        except Exception:  # pragma: no cover - a broken transcript must not stop the paint
            return []

    def _raw_context(self, row: SessionRow) -> str | None:
        if is_cloud_session_row(row):
            return None
        """The grep context for ``row``, or ``None`` when it would add nothing.

        D17 — requested at the width it will actually be DRAWN at. Asking for a
        wide window and truncating it into a narrow pane cuts the match off the
        right end: measured, 0 of 9 context lines contained the query.

        NO CONTEXT LINE WHEN THE NAME ALREADY SHOWS THE MATCH. A row's name IS
        its opening user message, so a query that appears in the name appears in
        the body digest too, and the pane drew the name twice: once as the row,
        once as a quote under it — with no ``”`` marker and no legend, because
        ``matched_in_body`` correctly reports that this row did not match
        *inside* the conversation (design round 5, D7). The quote cost a list
        line and taught the reader nothing they were not already looking at.
        """
        query = self._query.strip()
        if not query or row.id not in self._body_matches:
            return None
        if query.lower() in (row.name or "").lower():
            return None
        return grep_context(self._digests.get(row.id, ""), query, self._context_width())

    def _context_for(self, row: SessionRow) -> str | None:
        """The context line to DRAW for ``row``, or ``None`` when it draws none.

        Stacked, only the CURSOR row draws one: cells are scarce at 12 list
        rows, a line on each would halve the list, and the preview directly
        beneath already shows that row's content.
        """
        if self._layout().mode == "stacked":
            selected = self._selected_row()
            if selected is None or selected.id != row.id:
                return None
        return self._raw_context(row)

    def _row_costs(self) -> list[int]:
        """Lines each visible row occupies: 2 when it draws a context line."""
        return [2 if self._context_for(row) else 1 for row in self.visible_rows]

    # -- rendering -----------------------------------------------------------
    def compose(self) -> ComposeResult:
        # Two panes side by side with the filter row beneath, following
        # ``settings_view.py:894`` (``self._columns = Horizontal(...)``) — the
        # repo's existing two-pane precedent, rather than a new idiom beside it.
        #
        # The container is held rather than used inline because ``_layout``
        # measures its resolved content box: the picker's outer inset lives in
        # the sheet (``padding: 1 2`` on ``.session-picker``) and only the
        # widget knows what the sheet's padding actually resolved to.
        # Constructed into a local and then held: the attribute is typed
        # Optional for the pre-compose state, and `with` on an Optional is a
        # pyright error rather than a runtime one.
        panel = Container(classes="session-picker")
        self._panel = panel
        with panel:
            self._results = Static(id="session-picker-results")
            self._preview = Static(id="session-picker-preview")
            # So arrows never silently move focus off the list.
            self._preview.can_focus = False
            self._filter = Static(id="session-picker-filter")
            with Horizontal(id="session-picker-cols"):
                yield self._results
                yield self._preview
            yield self._filter

    def _apply_layout(self) -> str:
        """Restyle ``#session-picker-cols`` in place. Returns the mode.

        NEVER REBUILDS THE WIDGET TREE: remounting the panes loses the
        preview's scroll offset, which the live-resize test pins.

        Guarded on the mode AND the stacked preview height. Mode alone is not
        enough — the preview height is a function of terminal HEIGHT, which
        changes without crossing the width breakpoint, and a mode-only guard
        left a stale 13-row preview after 160x45 → 80x24, starving the list to
        7 rows where 12 is required. Neither value moves on a cursor keypress,
        so this still restyles only on a real geometry change.
        """
        plan = self._layout()
        stacked = plan.mode == "stacked"
        pane_rows = plan.preview_rows if stacked else None
        # A plan that gave the preview no rows means the terminal is too short
        # to draw a header and a line of conversation; the pane is HIDDEN rather
        # than drawn as a bare header, and the list takes the height (U5).
        show_preview = not stacked or bool(plan.preview_rows)
        results = getattr(self, "_results", None)
        if results is None or not results.is_mounted or not self.is_mounted:
            # Nothing to restyle yet; the mode is still the honest answer.
            return plan.mode
        if plan.mode == self._applied_mode and pane_rows == self._applied_pane_rows:
            return plan.mode
        self._applied_mode = plan.mode
        self._applied_pane_rows = pane_rows
        preview = getattr(self, "_preview", None)
        if preview is not None:
            preview.display = show_preview

        cols = self.query_one("#session-picker-cols")
        # Clearing a border takes the ``("none", colour)`` TUPLE. Assigning
        # ``None`` drops only the inline rule and lets ``DEFAULT_CSS`` back in,
        # and the literal string ``"none"`` reads the existing rule and raises
        # on an edge that never had one. Measured, not style.
        edge = theme_mod.semantic_color("edge")
        if stacked:
            cols.styles.layout = "vertical"
            self._results.styles.width = "100%"
            self._preview.styles.width = "100%"
            self._results.styles.height = "1fr"
            # A hidden pane keeps no height: `1fr` on a hidden widget still
            # reserves nothing, but `pane_rows` would, and the list is the thing
            # that has to grow into the freed rows.
            self._preview.styles.height = pane_rows if show_preview else 0
            self._preview.styles.border_left = ("none", edge)
            self._preview.styles.border_top = ("solid", edge)
        else:
            cols.styles.layout = "horizontal"
            self._results.styles.width = f"{LIST_FR}fr"
            self._preview.styles.width = f"{PREVIEW_FR}fr"
            self._results.styles.height = "1fr"
            self._preview.styles.height = "1fr"
            self._preview.styles.border_top = ("none", edge)
            self._preview.styles.border_left = ("solid", edge)
        return plan.mode

    def on_mount(self) -> None:
        self._repaint()
        # D1+D3, fixed together on purpose. The running marker borrowed the
        # band's spinner GLYPH but nothing advanced it, so it sat on frame 0 —
        # and a frozen braille dot does not read as "busy", it reads as a
        # static bullet, which is the marker for a DIFFERENT state. That
        # collapsed the one distinction the picker exists to make under this
        # release: which of these is actually working right now.
        #
        # The liveness data is refreshed on the SAME tick rather than only the
        # frame index, because animating a snapshot taken at open would be
        # worse than the freeze: motion is a stronger claim of liveness than a
        # still, so a convincing spinner over minutes-old state actively
        # misleads. If we cannot re-read the state we stop animating too (see
        # ``_tick``) — the two must never come apart.
        self._timer = self.set_interval(SPINNER_INTERVAL_S, self._tick)

    def _tick(self) -> None:
        """Advance the spinner, and re-read what the live markers claim.

        TWO RATES, deliberately, because they answer different questions.

        The FRAME advances at ``SPINNER_INTERVAL_S`` (12.5 Hz) while a row is
        busy: that is motion, and motion is what makes the running marker read
        as running rather than as a static bullet.

        The DATA is re-read at ``LIVE_REFRESH_INTERVAL_S`` — the refresh is
        `registry.scan()` (a glob, a JSON parse per record, a `ps` per
        quiet-heartbeat record) plus `read_index()`, and `_tick` used to run it
        unconditionally on every frame, so an idle picker re-scanned the whole
        store 12.5 times a second. That is not a per-open cost and the previous
        docstring's claim that it was "skipped entirely when no row is
        animating" described a guard that did not exist.

        The refresh is NOT skipped outright, because two things it feeds are
        real while nothing spins: the repaint-on-visible-change guard below and
        the rows themselves, which REORDER when a session parks on a
        gate — this release's headline event, and one that arrives with no row
        animating. So it is BOUNDED rather than dropped, and the bound is what
        keeps a frozen marker from claiming to be live: the picker's own
        freshness is now a stated number instead of an accident of the frame
        rate, and at 1 s it is 45× finer than the 45 s heartbeat the live
        states are derived from, which is the resolution they actually change
        at.
        """
        before = self._marker_signature()
        refresh = self._refresh_live_state
        now = time.monotonic()
        if refresh is not None and now - self._live_refreshed_at >= LIVE_REFRESH_INTERVAL_S:
            self._live_refreshed_at = now
            try:
                self._all = list(refresh(self._all))
                # The Archived toggle is a FUNCTION of these rows, so it moves
                # with them: a refresh that brings in an archived conversation
                # (another frontend archived one a moment ago) has to add the
                # toggle, and one that takes the last archived row away has to
                # remove it. Recounted here rather than read off the pool, which
                # is the filtered view and would answer 0 as soon as the toggle
                # was off — the count that decides whether the toggle EXISTS
                # cannot come from the population the toggle controls.
                self._archived_total = sum(1 for row in self._all if row.archived)
                # The filter cache is keyed on the query, which has not
                # changed — invalidate it explicitly or the refreshed rows are
                # computed and then thrown away.
                self._filtered_for = "\x00 never a real query"
            except Exception:  # noqa: BLE001 — a stale marker is not worth the picker
                logger.debug("picker could not refresh live state", exc_info=True)
        # REPAINT ON ANY VISIBLE CHANGE, not only while something spins.
        #
        # The refresh REORDERS (`_overlay_live_state` sorts needs-you first)
        # and `_selected` is an index into that order, so skipping the repaint
        # left the screen painted in the old order while Enter resolved
        # against the new one — the cursor sat on `alpha` and Enter resumed
        # `beta` (round 3, D10). That fires on this release's headline event:
        # a detached session parking on a gate sorts itself to the top, and
        # nothing is spinning while it happens. The same early return also
        # froze every non-busy marker transition (idle→wedged, idle→attached,
        # record gone, wake armed).
        #
        # The frame counter still advances only while something is busy, which
        # keeps the property the previous comment wanted: a session that starts
        # working later picks the animation up from a clean phase.
        after = self._marker_signature()
        is_busy = any(getattr(row, "live_state", "") == "busy" for row in self._all)
        if is_busy:
            self._frame += 1
        elif before == after:
            return
        self._repaint()

    #: The `SessionRow` fields a repaint can actually show differently.
    #:
    #: DERIVED FROM THE ROW'S OWN FIELD NAMES, and asserted against them at
    #: import (below), because the round-3 version of this signature read
    #: ``session_id`` — a field `SessionRow` does not have. `getattr` with a
    #: default made that silent: identity was the empty string on EVERY row,
    #: so a pure reorder compared equal, `_tick` returned early, and the
    #: picker went on painting one session while Enter resumed another. That
    #: is D10, unfixed by its own fix, through 83 green picker tests
    #: (round 4, D10).
    #:
    _SIGNATURE_FIELDS = (
        "id",
        "name",
        "forked",
        "live_state",
        "pending",
        # The drain. In the signature because it ARRIVES WHILE THE LIST IS OPEN —
        # a SIGTERM to a runtime the operator is looking at is exactly the event
        # a picker has to repaint for — and because it now changes what the row
        # SAYS (``CatalogEntry.status`` names it ahead of "Working"), so two rows
        # differing only here are not the same row on screen (UX round 2, U8).
        "leaving",
        "wakes",
        "wakes_dormant",
        # The monitors pair rides the wakes argument (design §12): a watch can
        # be armed or cancelled while the list is open — the session rewrites
        # the index and the catalogue re-reads it — so the row this screen
        # holds changes under it. The BANDING the rank value adds lands on the
        # SIDEBAR; this picker orders by recency, so no position here moves
        # (design review round 1, D3 corrected the first wording of this note,
        # which claimed an order change this screen does not make).
        "monitors",
        "monitors_dormant",
        "kind",
        # The two subagent counts. In the signature because they ARRIVE WHILE THE
        # LIST IS OPEN — a child starting or a parked child picking up a slot is
        # exactly the event this state exists to show, and it is sub-second
        # while the list's own refresh is on a 30 s poll — and because they
        # change what the row SAYS and DRAWS: the mark becomes `⇉` and the
        # tooltip's sentence gains the count (``CatalogEntry.status``). Two rows
        # differing only here are therefore not the same row on screen, which is
        # the whole test for membership in this tuple.
        # Wait/job transitions change the marker and tooltip under an open picker.
        "waiting_on",
        "jobs_running",
        "subagents_running",
        "subagents_queued",
        # In the signature because it MOVES A ROW IN OR OUT OF THE LIST UNDER THE
        # OPEN PICKER: another frontend (the desktop app, a peer terminal)
        # archiving a conversation is exactly the event the reveal toggle's
        # contents have to be rebuilt for, and a row surfaced through that
        # toggle carries the archived mark, so two rows differing only here are
        # not the same row on screen.
        "archived",
        # WHERE THE SESSION LIVES, and it is compared because a link CAN flap while
        # a list is open: a peer's relay going down or answering again is an event
        # this machine observes without the user doing anything, and it changes
        # what the row says — the sidebar's locality mark and its tooltip's clause are
        # read off these fields. The NETWORK name rides with them because a
        # membership can be renamed on this device while the list is open, and a
        # tooltip still naming the old network would be one surface disagreeing
        # with `/network` about the same record. Two rows differing only here are
        # therefore not the same row on screen. Eight fields' worth of repaint is
        # one tuple compare over ~200 rows, and the only thing that changes them
        # is a device's state or a rename rather than a clock.
        "locality",
        "owner_device",
        "owner_device_name",
        "owner_network_name",
        "reachable",
        "unreachable_reason",
        "placement_stale",
    )

    #: Fields deliberately OUTSIDE the signature, each with the reason it is
    #: safe to omit. Stated as data rather than as prose because the assertion
    #: below consumes it — an exclusion nobody can name is not an exclusion.
    #:
    #: * `mtime` changes constantly and renders as a coarse "when", so
    #:   including it would repaint ten times a second for nothing.
    #: * `created_at` is immutable for the life of a session (#800 makes it the
    #:   ordering key precisely because it never moves), so it cannot differ
    #:   between two ticks of one open picker.
    #: * `heartbeat_age_s` is a LIVE fact this widget never paints, and it is the
    #:   one signal here that is guaranteed to CHANGE every second while the
    #:   state it qualifies holds. It renders in the sidebar's hover tooltip
    #:   (`session.catalog.CatalogEntry.status`), which reads the row on each
    #:   repaint it already does; putting it in the signature would repaint the
    #:   whole list once a second for the length of an owner's silence, which is
    #:   the cost this whole mechanism exists to avoid. The ROW STATE that
    #:   matters — `live_state` — IS compared, so entering and leaving the
    #:   condition still repaints on the frame it happens.
    #: * `degraded` is the one excluded field that CAN change under an open list
    #:   (a decoration read starts failing on some later poll), and it is still
    #:   excluded because nothing on THIS screen paints it: the field reports
    #:   that a live-state read could not be taken, and the picker shows the rows
    #:   it has either way. Comparing it would repaint the list on a change no
    #:   pixel reflects. THE DAY A TUI SURFACE RENDERS IT — a caption saying
    #:   "live status unavailable", say — it moves into `_SIGNATURE_FIELDS`,
    #:   because then two rows differing only here are not the same row on
    #:   screen. Its desktop consumer is a separate renderer with its own
    #:   refresh, not this signature.
    #: * `last_user_at` is the sidebar's RUNNING-order clock — the desktop list
    #:   orders running rows by it, falling back to `created_at`. It CAN change
    #:   under an open list (a send moves it; a poll can bring a peer's new
    #:   claim) and it is still excluded here because nothing on THIS screen
    #:   paints or orders by it: the results list reads `mtime`. Comparing it
    #:   would repaint the resume list on a change no pixel reflects. THE DAY A
    #:   TUI SURFACE RENDERS IT, it moves into `_SIGNATURE_FIELDS` — the rule
    #:   `degraded`'s entry above states.
    #: * `opened_by` is the one excluded field that is IMMUTABLE BY CONSTRUCTION:
    #:   it is read from the session's `origin.json`, which is written once when
    #:   the directory is created (`agent_shell.stamp_agent_shell_session`) and
    #:   never rewritten — the same "written once, at directory creation"
    #:   property the origin-verdict cache rests on. Two ticks of one open
    #:   picker therefore cannot see it differ, so no repaint can be missed by
    #:   omitting it. The PREVIEW pane does paint it (the first user turn's
    #:   gutter and the `· agent-opened` meta suffix, design round 1 D1), and
    #:   that changes nothing here: this signature decides whether the RESULTS
    #:   list repaints, and the pane is repainted from the selected row on
    #:   every cursor move regardless.
    #: * `team` / `agent` carry a REMOTE row's binding as its owner reported
    #:   it, for the desktop sidebar's team badge (local rows leave them empty;
    #:   their binding is read at projection time). Nothing on THIS screen
    #:   paints them, so comparing them would repaint on a change no pixel
    #:   reflects. THE DAY A TUI SURFACE RENDERS THEM, they move into
    #:   `_SIGNATURE_FIELDS` — the rule `degraded`'s entry above states.
    #: * `remote_attention` / `remote_notices` / `remote_attention_unknown` are
    #:   the origin-only completion and notify facts an owner stamps on a
    #:   REMOTE row for the inbox forwarder
    #:   (`notifications/remote_attention`). No picker pixel paints them; the
    #:   same move-when-rendered rule applies.
    #: * `remote_reply` is the Desktop sidebar's retained human reply claim;
    #:   this picker neither paints nor orders by reply attention.
    #: * `pending_queued` / `remote_asks_unknown` qualify a remote row's
    #:   `pending` and its forwarded asks for the park detector and the ask
    #:   settle (PR #3934); `pending` itself is the painted fact.
    #: * `remote_started_by_agent_on` labels a forwarded ask's inbox body;
    #:   `remote_team_restore` is an inbox-only claim. Neither changes the
    #:   rendered picker row.
    #: * `team_attached` qualifies a remote row's `team` (excluded above for the
    #:   same reason): the desktop's `binding` and the `sessions` tool read it;
    #:   no picker pixel paints it yet.
    #: * `temporary` is the scan's temporary-chat verdict. The resume picker
    #:   never asks for temporary rows (``include_temporary`` defaults off), so
    #:   every row it holds carries ``False`` and the field cannot differ
    #:   between two ticks of this screen.
    _SIGNATURE_EXCLUDED = (
        "mtime",
        "created_at",
        "heartbeat_age_s",
        "degraded",
        "last_user_at",
        "opened_by",
        "team",
        "agent",
        "remote_attention",
        "remote_notices",
        "remote_attention_unknown",
        "remote_reply",
        "temporary",
        "pending_queued",
        "remote_asks_unknown",
        "remote_started_by_agent_on",
        "remote_team_restore",
        "team_attached",
    )

    # BIDIRECTIONAL, and that is the whole point of it. The previous form
    # checked only that every signature NAME is a real field, which catches a
    # rename but is blind to the opposite and more common error: a field ADDED
    # to `SessionRow`, rendered by this widget, and never added here. `kind`
    # shipped exactly that way (round 1, MAJOR-1/Q1) — the row painted `[exec]`,
    # `_tick` compared two kinds equal, and the frame stayed stale. Both earlier
    # D10 escapes are the same defect in the other direction, so the guard now
    # answers both questions at once: every name must be a field, AND every
    # field must be classified as either signature or documented exclusion.
    # A new `SessionRow` field therefore fails HERE, at the moment it is added,
    # rather than in a frame someone has to notice is stale.
    #
    # THIS ASSERTION AND THE PINNED TESTS ARE BOTH LOAD-BEARING; neither
    # subsumes the other, so do not simplify one away as redundant. This one
    # catches an UNCLASSIFIED field — the omission — at import. It cannot catch
    # a MISCLASSIFIED one: moving `kind` into `_SIGNATURE_EXCLUDED` keeps the
    # union equal and passes here, and only `tests/unit/tui/test_session_picker.py`
    # (which asserts `kind` drives a repaint, and that the exclusions are the
    # fields whose exclusion is argued above) fails. Verified by making
    # exactly that mutation: import succeeds, two tests go red.
    assert set(_SIGNATURE_FIELDS) | set(_SIGNATURE_EXCLUDED) == set(SessionRow._fields), (
        "picker signature is out of step with SessionRow — "
        f"unknown names: {sorted(set(_SIGNATURE_FIELDS) - set(SessionRow._fields))}; "
        "unclassified fields (add to _SIGNATURE_FIELDS, or to _SIGNATURE_EXCLUDED "
        "with the reason it cannot change under an open picker): "
        f"{sorted(set(SessionRow._fields) - set(_SIGNATURE_FIELDS) - set(_SIGNATURE_EXCLUDED))}"
    )

    def _marker_signature(self) -> tuple[tuple[object, ...], ...]:
        """Everything about the rows a repaint would show differently.

        Identity AND order: a reorder with no content change still has to
        repaint, because the cursor is an index into the order (D10). Kept to
        the fields the renderer reads so an unrelated churn (a heartbeat
        timestamp) does not force a repaint ten times a second.
        """
        return tuple(
            tuple(getattr(row, field, None) for field in self._SIGNATURE_FIELDS)
            for row in self._all
        )

    def on_resize(self, event) -> None:  # type: ignore[no-untyped-def]
        """Re-measure: every column, both pane budgets and the split.

        ``_move_to`` repaints, and ``_repaint`` re-applies the layout — which
        is what flips the split across the breakpoint without rebuilding the
        widget tree and losing the preview's scroll offset.
        """
        self._move_to(self._selected)

    def _repaint(self) -> None:
        results = getattr(self, "_results", None)
        if results is None or not results.is_mounted:
            return
        # The layout may have just flipped, and every measurement below — pane
        # widths, the row budget, the preview's height — depends on which side
        # of the breakpoint we are on.
        self._apply_layout()
        # TWO-PASS FIT. The window size depends on the rows in it (a context
        # line costs a second line) and the cursor clamp depends on the window,
        # so one pass can leave the cursor on an undrawn row — the exact defect
        # ``_page_rows`` exists to prevent. Fit → clamp → fit again.
        budget = self._drawable_rows()
        costs = self._row_costs()
        self._offset = scroll_into_window(costs, self._offset, self._selected, budget)
        self._offset = max(0, min(self._offset, max(0, len(costs) - 1)))
        results.update(self._results_text())
        # Each pane is guarded on its own rather than on `results` alone: the
        # repaint-signature tests stub a single pane to read what was painted,
        # and a partially-composed screen must still paint the panes it has.
        preview = getattr(self, "_preview", None)
        if preview is not None and preview.is_mounted:
            preview.update(self._preview_text())
        filter_row = getattr(self, "_filter", None)
        if filter_row is not None and filter_row.is_mounted:
            filter_row.update(self._filter_text())

    # -- test accessors ------------------------------------------------------
    # Three panes are no longer one list of lines, so the accessors name WHICH
    # pane they answer about. Every row-level assertion in the suite is really
    # about the results pane; the chrome assertions are really about the filter
    # row; and tests must not re-derive the breakpoint arithmetic they check.
    def render_lines_for_test(self) -> list[str]:
        """The RESULTS pane as plain strings: rows and their context lines.

        THE WIDGET'S OWN TEXT, NOT THE COMPOSITOR. This is the string the widget
        hands to be painted; Textual may then wrap, clip or drop it, and a test
        that reads only this plane cannot see any of those. Where the claim under
        test is about what is ON SCREEN, read the compositor
        (``painted_rows`` in ``tests/unit/tui/conftest.py``) as well — a round-3
        guard was believed to be a frame assertion and was this method (agent
        review round 4, MINOR).
        """
        return [line.plain for line in self._results_text().split("\n")]

    def render_preview_for_test(self) -> list[str]:
        """The PREVIEW pane as plain strings.

        THE WIDGET'S OWN TEXT, NOT THE COMPOSITOR — see
        :meth:`render_lines_for_test`.
        """
        return [line.plain for line in self._preview_text().split("\n")]

    def render_footer_for_test(self) -> str:
        """The filter row as one plain string."""
        return self._filter_text().plain

    def layout_mode_for_test(self) -> str:
        """``"stacked"`` or ``"side-by-side"``."""
        return self._layout().mode

    def preview_mode_for_test(self) -> str:
        """``"condensed"`` (the default) or ``"verbose"``."""
        return "verbose" if self._verbose else "condensed"

    def preview_offset_for_test(self) -> int:
        """The preview's scroll offset, which must survive a resize round trip."""
        return self._pane_top

    # -- the three panes -----------------------------------------------------
    def _toggle_line_text(self) -> Text:
        """The Archived toggle as a styled line, or an empty ``Text`` when absent.

        ``muted`` rather than the ``dim`` the hints use: while it is OFF this
        line is the ONLY thing on screen saying conversations exist that the
        list is not offering, and a hidden population with no signpost reads as
        deleted work. The state word carries the difference between the two
        states rather than a colour change, so the line does not move or
        re-weight under the cursor when it is toggled.

        Truncated to the pane for the reason every other chrome row is: a
        narrow terminal must lose the hint, never wrap a row the budget has
        already counted.
        """
        text = self._toggle_row_text()
        if not text:
            return Text()
        style = Style(color=theme_mod.semantic_color("muted"))
        if self._toggle_hovered:
            # The same ground a hovered ROW gets, and padded to the pane for the
            # same reason the rows are: a ground that stops at the last word
            # reads as a highlight on the text, not as "this whole line is the
            # target" — which is what the hit box already is.
            style += Style(bgcolor=theme_mod.semantic_color("tint-select"))
            return Text(
                _pad_cells(truncate_cells(text, self._usable()), self._usable()), style=style
            )
        return Text(
            truncate_cells(text, self._usable()),
            style=style,
        )

    def _results_text(self) -> Text:
        """The list pane: the Archived toggle, then one line per session."""
        dim = Style(color=theme_mod.semantic_color("dim"))
        rows = self.visible_rows
        width = self._usable()
        toggle = self._toggle_line_text()
        toggle_drawn = bool(toggle.plain)

        if not rows and not self._query:
            if not toggle_drawn:
                # The shared empty-store notice, whose "subagent runs are not
                # listed" clause is the EXPLANATION and not decoration — it must
                # survive the narrow case, so it wraps rather than truncating.
                out = Text()
                for index, line in enumerate(_wrap_cells(RESUME_EMPTY_NOTICE, width)):
                    if index:
                        out.append("\n")
                    out.append(line, style=dim)
                return out
            # The store is NOT empty — every conversation the host handed over
            # is archived, and the toggle is the only thing offering them. The
            # empty-store notice would be a false statement about the user's
            # work here, so this path says what is actually true instead.
            out = Text()
            out.append_text(toggle)
            out.append("\n")
            out.append(
                _t(_x.session_picker_all_archived(total=str(self._archived_total))),
                style=dim,
            )
            return out
        if not rows:
            # The filter row already echoes the query; repeating it here said
            # it twice in two grammars. The toggle stays: with archived rows
            # hidden, "no session matches" is only half the answer.
            out = Text()
            if toggle_drawn:
                out.append_text(toggle)
                out.append("\n")
            out.append(_t(_x.session_picker_no_match_filter()), style=dim)
            return out

        budget = self._drawable_rows()
        costs = self._row_costs()
        drawn = fit_rows(costs, self._offset, budget)
        window = rows[self._offset : self._offset + drawn]
        query = self._query.strip()

        out = Text()
        if toggle_drawn:
            out.append_text(toggle)
            out.append("\n")
        for index, line in enumerate(
            render_rows(
                window,
                self._selected - self._offset,
                width,
                self._now,
                None if self._hovered is None else self._hovered - self._offset,
                self.body_matched_ids,
                # The RESULT SET, not this page — a column that appears as a
                # fork scrolls into view and vanishes as it scrolls out makes
                # every name jump sideways on one arrow press.
                any(getattr(row, "forked", False) for row in rows),
                self._frame,
                # The LATCHED exec fact: the column may widen, never narrow.
                self._exec_column_latched(rows),
                # The archived column, on the same result-set terms and with the
                # same reason: it is non-empty only while the reveal toggle is
                # on, and then it must hold its cells for every row.
                any(getattr(row, "archived", False) for row in rows),
                name_max=self._layout().name_width,
                age_width=self._layout().age_width,
                show_id=self._layout().show_id,
                soft_gutter=bool(query),
                exact_matched=self._body_matches,
                aida_id=self._aida_id,
            )
        ):
            if index:
                out.append("\n")
            out.append_text(line)
            row = window[index]
            if query:
                context = self._context_for(row)
                if context:
                    out.append("\n")
                    out.append(" " * CONTEXT_INDENT)
                    # ``demark`` BEFORE highlighting (D19), so literal ``**``
                    # and backticks do not ride into the list pane and so the
                    # match offsets stay honest.
                    out.append_text(
                        _highlight(
                            truncate_cells(demark(context), self._context_width()),
                            query,
                        )
                    )
        return out

    def _preview_pane_status(self, width: int, top: int, drawn: int, total: int) -> Text:
        """The pane's last row when the body is CLIPPED: where you are, and the keys.

        THE PANE OVERFLOWS SILENTLY WITHOUT THIS. ``clip_to_height`` is a plain
        slice, the pane sets no scrollbar, and the chords that scroll it are
        bound ``show=False`` — so a 202-line conversation through an 8-line
        window read exactly like a conversation that ends there, and the three
        keys that move it appeared in **0 of 36** rendered footers (design round
        5, D1 = UX round 1, U2). The marker costs one body row and is reserved
        whenever the content is longer than the pane, which is a property of the
        SESSION rather than of the scroll offset — so it cannot appear and
        disappear as the user scrolls, and the body height does not reflow
        mid-read.

        The ladder sheds the chords before the position: the position is the
        fact no other row carries, while ``ctrl+u``/``ctrl+d`` are also what the
        pane's own scrolling is for. One bare ``⋮`` survives at the narrowest,
        which still says "there is more below this".
        """
        # NEVER AN INVERTED RANGE. A window of zero drawn lines used to print
        # `1–0 of 299`, an end before its own start, on the frame the pane had
        # no conversation line to show on (agent review round 4, MAJOR). The
        # panes now guarantee a drawn line, and this holds the arithmetic to the
        # same rule rather than relying on that guarantee holding forever.
        last = max(top + 1, min(total, top + drawn))
        position = f"{top + 1}–{last} of {total}"
        for candidate in (
            f"{position} · ctrl+u/ctrl+d scroll · ctrl+g newest",
            f"{position} · ctrl+u/d scroll",
            position,
            "⋮",
        ):
            if cell_len(candidate) <= width:
                return Text(candidate, style=Style(color=theme_mod.semantic_color("dim")))
        return Text("⋮", style=Style(color=theme_mod.semantic_color("dim")))

    def _cloud_preview_text(self, row: SessionRow) -> Text:
        """Metadata-only preview for cloud rows (never touches local SessionPreviews store)."""
        from local_operator.remote_compute.cloud_tiers import (
            cloud_picker_preview_strings,
        )

        info = cloud_picker_preview_strings(row)
        width = max(1, self._pane_width())
        fg_colour = theme_mod.semantic_color("fg")
        muted = Style(color=theme_mod.semantic_color("muted"))
        out = Text()
        title_line = truncate_cells(str(info["title"]), width)
        out.append(title_line, style=Style(color=fg_colour, bold=True))
        out.append("\n")
        lines = list(info["lines"])
        budget = max(1, self._content_rows() - 1)
        for idx, txt in enumerate(lines):
            if idx >= budget:
                break
            styled = truncate_cells(str(txt), width)
            # Helper/action lines are instructional body copy: `muted` measures
            # 6.51:1 on card ground (`dim` was 3.43:1, below AA 4.5:1).
            out.append(styled, style=muted)
            if idx < budget - 1:
                out.append("\n")
        return out

    def _preview_text(self) -> Text:
        """The conversation preview for the row under the cursor."""
        muted = Style(color=theme_mod.semantic_color("muted"))
        dim = Style(color=theme_mod.semantic_color("dim"))
        faint = Style(color=theme_mod.semantic_color("faint"))
        fg_colour = theme_mod.semantic_color("fg")

        row = self._selected_row()
        if row is not None and is_cloud_session_row(row):
            return self._cloud_preview_text(row)
        if row is None:
            # NAMES THE FILTER rather than the store. `no session` is the
            # ``row is None`` fallback and reads as "there are no sessions" —
            # exactly the misreading ``RESUME_EMPTY_NOTICE`` was rewritten to
            # avoid, in the one state that ever shows it (design round 5, D4).
            query = self._query.strip()
            if not query:
                return Text(_t(_x.session_picker_no_session()), style=dim)
            return Text(truncate_cells(f"no match for “{query}”", self._pane_width()), style=dim)

        # THE READ IS RESOLVED FIRST: the header's size is a function of it. The
        # optional ``model · cwd`` row is claimed LAST of the pane's rows, after
        # the conversation line and the counter row, and whether the counter row
        # is needed is a question about the READ (does it fit the body?), so the
        # header cannot be built before the read is known. `_preview_lines` does
        # not depend on the header — ``wrap_turns`` ignores the height it is
        # handed (see its own note) — so this order costs nothing.
        lines = self._preview_lines()
        total = len(lines)
        height = self._pane_height(total)
        # ONE ROW GOES TO THE STATUS MARKER whenever there is more body than the
        # pane can show, and the reservation is a property of the SESSION (does
        # it fit?) rather than of the offset — a marker that appears as you
        # scroll to a position is a reflow the design rounds treat as a defect.
        # It is spent only when the pane has a row to spare (``_pane_body_rows``).
        body = self._pane_body_rows(total)

        out = Text()
        # ONE ROW PER HEADER LINE, AT EVERY WIDTH. The name and the clock row are
        # not width-bounded, so on a narrow pane word wrap painted them over two
        # rows each — rows the header's own reservation does not count, and
        # Textual paid for the second with the LAST line of the pane, which is the
        # status row the pane reserves for itself: measured at 40x15 and 40x16
        # (pane text width 34, clock row 39 cells) and at 30x30, the frame
        # painted name + clock row over two rows + rule + body and NO `N–M of
        # total` at all, which is the silent clip D1/U2 exist to prevent.
        # Truncating keeps the reservation true; teaching it to predict
        # ``Text.wrap`` would be a second width model beside this one.
        #
        # AND THE WIDTH IS THE PANE'S OWN, with no floor on top of it. This read
        # ``max(10, self._pane_width())``, which re-floored an already-honest
        # measurement: below a 10-cell pane the name and the clock row were
        # built wider than the pane, wrapped onto a second line, and — because
        # the header's reservation counts ONE row per header line — spent the
        # pane's last row, which is the status row this comment exists to
        # protect. Measured at 16x30: the title painted over two rows with the
        # pane 8 cells wide.
        width = self._pane_width()
        out.append(
            f"{truncate_cells(row.name or row.id, width)}\n",
            style=Style(color=fg_colour, bold=True),
        )
        created = 0.0
        try:
            created = self._previews().created_at(row.id) or row.created_at
        except Exception:  # pragma: no cover - a broken store must not stop the paint
            created = row.created_at
        started = format_age(max(0.0, self._now - created)) if created else "·"
        worked = format_age(max(0.0, self._now - row.mtime))
        out.append(
            _clocks_row(started, worked, width, agent_opened=row.opened_by is not None) + "\n",
            style=muted,
        )
        # Omitted ENTIRELY when there is no checkpoint (D7), rather than drawn
        # as a bare `· · ·` that reads as a load that never resolved. Measured:
        # on all 113 rows that have one, both model and cwd are present, so the
        # line is fully populated or fully absent.
        checkpoint = self._selected_checkpoint() if self._meta_row(total) else None
        if checkpoint:
            out.append(
                truncate_cells(f"{_short_model(checkpoint)} · {_short_cwd(checkpoint)}", width)
                + "\n",
                style=dim,
            )
        # Spans the REAL preview width, or it runs off the edge when stacked.
        out.append("─" * width + "\n", style=faint)
        # Clamped on every paint: the row budget changes with the terminal, and
        # an offset from a taller geometry would leave the pane blank. The clamp
        # is the SAME budget the window is cut from, or `ctrl+g` lands one line
        # short of the line it names (D9).
        self._pane_top = max(0, min(self._pane_top, max(0, total - body)))
        if not lines:
            # AN UNREADABLE FILE IS NOT AN EMPTY ONE. `(no prose in this
            # transcript)` asserted a fact about a transcript nobody had
            # managed to open — a chmod-000 row, or one deleted under the
            # cursor, was reported as a conversation with nothing in it (design
            # round 5, D6 = UX round 1, U6).
            try:
                unreadable = self._previews().unreadable(row.id)
            except Exception:  # pragma: no cover - a broken store must not stop the paint
                unreadable = False
            if unreadable:
                out.append(truncate_cells("transcript could not be read", width), style=dim)
            else:
                out.append(truncate_cells("(no prose in this transcript)", width), style=dim)
            return out

        # U12: the statement that the middle was not read is painted at the JOIN,
        # which on an over-window file is thousands of wrapped lines down (704
        # `ctrl+u` presses from `ctrl+g`, counted by driving the keys), so a
        # reader at the very top of the pane has no hint that the transcript as
        # drawn is a bounded read at all.
        #
        # THE STATEMENT'S ROW IS RESERVED BEFORE THE WINDOW IS CUT, and the
        # window is then clipped to what is LEFT. Trimming the window to `body - 1`
        # after the fact — which is what this did — could leave the window ending
        # on a role label whose body fell past the trim: at a two-row body budget
        # the pane painted the statement, a BARE `▸ you` and the counter, with not
        # one word of the session under the label, which is the shape this code
        # elsewhere calls a defect (UX round 3, U5). Cutting the window first and
        # prepending the statement second keeps D30 true for whatever the body can
        # hold, at EVERY budget (1..N), because `clip_to_height` never returns a
        # window that ends on an orphan label and never returns an empty one while
        # there is content at the offset.
        statement = body >= 2 and self._pane_top == 0 and any(kind == "marker" for kind, _ in lines)
        window = clip_to_height(lines, self._pane_top, body - 1 if statement else body)
        if statement:
            window = [("marker", GAP_TEXT), *window]
        for kind, text in window:
            if kind == "gutter":
                # By the USER GLYPH, not the word ``you``: an agent-opened
                # session's first user turn is gutted ``▸ coder`` (D1), and it is
                # still a user-role turn — keyed on the word it took lop's ink
                # and read as the assistant speaking.
                ink = "accent" if text.startswith(USER_GUTTER_MARK) else "success"
                out.append(
                    f"{text}\n",
                    style=Style(color=theme_mod.semantic_color(ink), bold=True),
                )
            elif kind == "marker":
                # The gap between the two windows this read could reach: stated,
                # not silently absent, and in no role's ink so it cannot read as
                # someone speaking. TRUNCATED TO ONE ROW for the same reason the
                # header lines are: the statement is 34 cells against a 32-cell
                # body budget at 40 columns, so it wrapped onto a second row and
                # took the counter row with it — measured at 40x16, where the
                # frame painted `… turns in the middle were not / read` and NO
                # `N–M of total` at all (agent review round 5's MINOR, one row
                # out: the row it reports and the rows it painted disagreed
                # because a synthetic row had silently eaten another).
                out.append(
                    f"  {truncate_cells(text, width - PREVIEW_BODY_INDENT)}\n",
                    style=Style(color=theme_mod.semantic_color("dim"), bold=True),
                )
            elif kind == "blank":
                out.append("\n")
            else:
                # A uniform two-space indent; the wrap already rstripped each
                # line so a continuation cannot turn it into three (D11).
                out.append(f"  {text}\n", style=Style(color=fg_colour))
        if body < height:
            # The status row is appended LAST, and the reservation is what makes
            # it fit: the ladder above returns at most `⋮`. `body < height` is
            # the same predicate `_pane_body_rows` reserved on, not a second
            # guess at it.
            #
            # THE RANGE COUNTS CONVERSATION ROWS ONLY. The statement is a note
            # ABOUT the read, not a line of it — counting it in `len(window)`
            # made the range over-report by one exactly while it paints, so at
            # the top of a gapped read the pane said `1–4 of 5379` over three
            # lines of transcript and the reader could not reach the fourth
            # (agent review round 5, MINOR = QA round 3, MINOR). `N == offset + 1`
            # and `M - N + 1 == conversation rows painted` are the invariant, so
            # the count is taken from the window's own kinds rather than from
            # its length, and the marker is the one kind that is not a line of
            # anyone's transcript.
            drawn = sum(1 for kind, _ in window if kind != "marker")
            out.append_text(self._preview_pane_status(width, self._pane_top, drawn, total))
            out.append("\n")
        return out

    def _filter_text(self) -> Text:
        """One row: the query, the counters, the legends and the key hints.

        This row carries what the card's last three lines used to: the position
        is stated, the keys are stated, and they do not collide. The query is
        the user's only receipt that typing reached this modal, so narrow
        terminals shed the tally and then the hints before they shed the query.
        """
        dim = Style(color=theme_mod.semantic_color("dim"))
        # The door's own ink, one step above the inert legends it sits beside
        # (design round 2: D14). `dim` on this row's ground is 3.43:1 dark and
        # **2.72:1 light** — under AA, and byte-identical to the `N sessions`
        # legend's paint, so the control could not be told from the statement.
        # `muted` clears both grounds (6.51 dark / 5.18 light) and is still the
        # quiet register: the row keeps its hierarchy with the DOOR on top.
        door = Style(color=theme_mod.semantic_color("muted"))
        faint = Style(color=theme_mod.semantic_color("faint"))
        label = Style(color=theme_mod.semantic_color("label"))
        accent = Style(color=theme_mod.semantic_color("accent"))

        rows = self.visible_rows
        # Measured off the resolved widget when there is one. The accessors are
        # deliberately usable on an UNMOUNTED screen — a large part of the suite
        # asserts rendered text without a pilot — so this falls back to the
        # planned width rather than requiring `compose` to have run.
        # Measured off the widget's CONTENT region — the cells left inside its
        # own padding — rather than off `size` less a guessed inset. The guess
        # was one cell out at 140 columns and the row was clipped mid-word by
        # Textual, which is the silent-clip failure this file keeps warning
        # about: nothing reads back that it happened.
        measured = _content_width(getattr(self, "_filter", None))
        # The row spans the SCREEN, not the list pane, so the fallback is the
        # full planned width rather than `list_width` — which would shed the
        # tally and the keys on an unmounted screen, where much of the suite
        # reads this row. One source, so a stubbed layout and the real one
        # cannot disagree about how much room this row has.
        width = max(1, measured or self._layout().screen_width)
        costs = self._row_costs()
        drawn = fit_rows(costs, self._offset, self._drawable_rows()) if rows else 0

        out = Text(no_wrap=True, overflow="ellipsis")
        out.append("/ ", style=accent)
        if self._query:
            out.append(self._query, style=label)
        else:
            out.append(_t(_x.session_picker_type_to_filter()), style=dim)

        counter: tuple[int, int, int] | None = None
        if rows and len(rows) > drawn:
            counter = (self._offset + 1, self._offset + drawn, len(rows))

        # The tally, then the legends, then the keys — statements ABOUT the
        # list before the keys that OPERATE it, which is the card's own
        # grammar moved into one row.
        #
        # EVERY WORD ON THIS ROW IS AT LEAST `dim`. The labels (`showing`, `of`,
        # `move`, `to filter`, `resume`, `cancel`, `condensed`, the legend
        # glosses) were painted `faint` — `theme.py:35` calls that step "meta
        # separators, inert hints" — and on this row's raised ground `#302a20`
        # it measures **1.49:1**, the exact ratio `render_rows`' docstring
        # already cites as why the ids, the ages and the keys were moved off it.
        # The keys moved; the words explaining them did not, so the row carried
        # the ink it rejects on every frame at every size (design round 5, D5).
        # Only the SEPARATORS (" · ", the three-cell lead) stay `faint`: those
        # are the "meta separators" the step is named for.
        tail = Text(no_wrap=True, overflow="ellipsis")
        # Cleared before the tail is composed: a paint that sheds the note must
        # not leave the PREVIOUS paint's press target behind (U2).
        self._asks_span = None
        # THE FLEET ASK TOTAL (amendment A2/A4), stated on this screen's own
        # chrome row while it is > 0 and NOT as a chip of its own: the fleet
        # total is the marks' arithmetic, and a second affordance beside them
        # is what A2 forbids. It is prepended so the counter and the legends
        # keep their established order behind it.
        if self._asks_total > 0:
            note = f"asks: {self._asks_total}"
            tail.append("   ", style=door)
            tail.append(
                note,
                style=Style(underline=True) + door if self._asks_hover else door,
            )
        if counter is not None:
            first, last, total = counter
            tail.append(_t(_x.session_picker_showing_prefix()), style=dim)
            tail.append(f"{first:,}–{last:,}", style=dim)
            tail.append(_t(_x.picker_of_separator()), style=dim)
            tail.append(f"{total:,}", style=dim)
        else:
            # THE FILTERED COUNT WHENEVER A FILTER IS ACTIVE, even though the
            # list fits one page and there is no scroll position to report.
            # A design round caught this reporting the whole store's size over
            # eleven visible rows (8 of 8 such frames): the counter branch is
            # skipped when everything fits, and the branch it falls through to
            # was answering a different question — "how many sessions are
            # there" rather than "how many matched". The unfiltered case still
            # states the store total, which is what it means there.
            # THE UNFILTERED COUNT IS THE POOL'S, not the host's. ``_all`` is
            # every row the picker was handed, and with the archive filter that
            # is one row more than the list is OFFERING: the frame read
            # "3 sessions" over two rows and a toggle saying "Archived (1)
            # hidden", which is a tally contradicting the line above it. The
            # filtered branch below is ``rows`` for the same reason — a number
            # about what is on offer, never about what the store holds.
            count = len(rows) if self._query else len(self._pool())
            # MATCHES, not sessions, while a filter is active. The row already
            # says `0 sessions` / `1 session` on the unfiltered store, and over
            # a filtered list that reads as a statement about the STORE — the
            # zero-match frame said `0 sessions` beside `no session matches that
            # filter` and a preview reading `no session`, three vocabularies for
            # one fact (design round 5, D4). The count is the same number either
            # way; only the noun was answering the wrong question.
            word = (
                ("match" if count == 1 else "matches")
                if self._query
                else ("session" if count == 1 else "sessions")
            )
            tail.append(f"   {count:,} {word}", style=dim)

        # LEGENDS TRAVEL WITH THE COUNTER, not with the keys, and that
        # placement is design round 2's D2 rather than a tidier arrangement.
        # A legend states what a mark in the list MEANS — a statement ABOUT the
        # list, which is what this half of the row already carries — while the
        # keys say how the picker is driven. Ranking the legend against the
        # hints is what made it paint only on a list short enough not to
        # scroll, i.e. never on a real store at any terminal width.
        for glyph, meaning in _meta_legends(
            width,
            has_marked=bool(self.body_matched_ids),
            has_exec=self._exec_column_latched(rows),
            # A row is marked soft when it is a body match WITHOUT an exact hit
            # — the same predicate `render_rows` paints the ``~`` from, so the
            # legend cannot appear without the glyph or vice versa.
            has_soft=bool(self.body_matched_ids - self._body_matches),
            counter_cells=_counter_cells(counter),
        ):
            tail.append(" · ", style=faint)
            tail.append(glyph, style=dim)
            tail.append(f" {meaning}", style=dim)

        # Asked for the room the KEYS actually have — the row already spent
        # cells on the query and the tally — so `_footer_hints`' own shed
        # ladder runs against the real budget instead of against the whole
        # row. Handing it the full width let it return 91 cells for an 80-cell
        # row, and the whole block was then dropped as one.
        # The preview-mode hint is built FIRST and MEASURED, not estimated: it
        # is the one hint that is also a status, so its width changes with the
        # mode. A constant estimate here over-fed `_footer_hints` by three
        # cells, which spent the tail's room on a hint and dropped the counter
        # and the legend from a row that had space for both.
        mode_hint = Text(no_wrap=True, overflow="ellipsis")
        mode_hint.append(" · ", style=faint)
        mode_hint.append(_t(_x.session_picker_preview_mode_key()), style=dim)
        mode_hint.append(f" {self.preview_mode_for_test()}", style=dim)

        def key_row(room: int, *, budget: int | None = None) -> Text:
            """The key hints that fit ``room``, plus the mode hint if it also fits.

            ``room`` is the space for the HINTS; ``budget`` is the space for
            this whole row including the mode hint, and defaults to
            ``room`` + the hint's own width — i.e. the caller already reserved
            it. Passing them separately is what stops the reservation being
            counted twice, which dropped the hint at widths with room to spare.

            THE LEAD CELLS COME OUT OF ``room``. The row prefixes its first hint
            with the same three cells it joins them with, and `_footer_hints`
            measures only the hints — so a block that exactly filled `room` was
            really `room + 3` wide, and the mode hint's fit test (below) then
            compared a 55-cell block against 54 cells and dropped it with
            eighteen cells still idle on the row (design round 5, D3: measured
            at 100x30 with one match, `ctrl+e` vanished in 4 of 36 states).
            """
            out_keys = Text(no_wrap=True, overflow="ellipsis")
            for index, (key, what) in enumerate(
                _footer_hints(
                    max(0, room - KEY_ROW_LEAD_CELLS),
                    scrolls=counter is not None,
                    empty=not rows and bool(self._query),
                )
            ):
                out_keys.append(" · " if index else "   ", style=faint)
                out_keys.append(key, style=dim)
                if what:
                    out_keys.append(f" {what}", style=dim)
            # The mode hint is a STATUS, not a way out, so it is the first
            # thing in this row to go when the keys themselves are under
            # pressure. Keeping it ahead of `esc` is what let a 24-column row
            # read `esc · ctrl+e con…` — the exit truncated mid-word to make
            # room for a label saying which preview mode is on.
            room_total = budget if budget is not None else max(0, room) + cell_len(mode_hint.plain)
            if cell_len(out_keys.plain) + cell_len(mode_hint.plain) <= room_total:
                out_keys.append_text(mode_hint)
            return out_keys

        keys = key_row(
            width - cell_len(out.plain) - cell_len(tail.plain) - cell_len(mode_hint.plain)
        )

        # SHED IN ORDER OF NEED, and the query is never dropped: it is the
        # user's only receipt that typing reached the modal. The keys go next
        # to last because they are the only statement of how to leave, and the
        # tally — a nicety — goes first. Each candidate is appended only if the
        # WHOLE row still fits, so the row can never overflow the terminal.
        # THE KEYS ARE NEVER SHED. `_footer_hints` has already reduced itself
        # to `enter`/`esc` at its narrowest, and between them they are how the
        # picker is used and how it is left — the one row that cannot afford to
        # overflow is also the one that cannot afford to go silent. So only the
        # TAIL is optional here: the counter and the legends are a nicety, the
        # way out is not.
        room = width - cell_len(out.plain) - cell_len(keys.plain)
        if cell_len(tail.plain) > room:
            # The keys are already at their narrowest that still fits, so the
            # only cells left to find are in their LABELS. Shedding those before
            # the tail is design round 2's D2 ordering: the counter and the
            # legend explain what is on screen and have no other home, while a
            # bare `enter · esc` still states the way out. `_footer_hints` does
            # exactly this reduction itself when asked for less room.
            keys = key_row(0, budget=max(0, width - cell_len(out.plain)))
            room = width - cell_len(out.plain) - cell_len(keys.plain)
        if cell_len(tail.plain) <= room:
            # THE NOTE'S HIT BOX IS RECORDED FROM THE BYTES IT PAINTS (U2).
            # Re-deriving it in the click handler would drift the first time the
            # tail's own lead changed; this cannot. A width that sheds the tail
            # leaves `None` — no note on screen, no door to press.
            tail_start = cell_len(out.plain)
            out.append_text(tail)
            if self._asks_total > 0:
                note = f"asks: {self._asks_total}"
                start = tail_start + len("   ")
                self._asks_span = (start, start + len(note))

        # THE WAY OUT IS SHED LAST, AND THE QUERY YIELDS TO IT. Everything
        # above trims the row from the right, but the ECHO on the left grows
        # with what the user types, so at the floor the two meet and a blind
        # truncation takes `esc` off the end — a modal with no stated exit,
        # which is the one state this row exists to prevent (see this module's
        # header). Below the width where both fit, the echo is truncated to
        # whatever is left after the keys are reserved: a shortened query is
        # still a receipt that typing landed, while a missing `esc` is a dead
        # end. Measured at 24 and 30 columns, where the full row is 33 cells.
        keys_cells = cell_len(keys.plain)
        if cell_len(out.plain) + keys_cells > width:
            room_for_echo = max(0, width - keys_cells)
            out = Text(truncate_cells(out.plain, room_for_echo), style=out.style)
            # The row was cut from the RIGHT, so the note survives only if its
            # span still fits inside what is left. A stale span would leave a
            # press target over cells the user cannot see.
            span = self._asks_span
            if span is not None and span[1] > cell_len(out.plain):
                self._asks_span = None
        out.append_text(keys)
        # The row is `no_wrap` with ellipsis overflow, but Textual only applies
        # that against the widget's REAL width — and this text is also read
        # back by the accessors on an unmounted screen. Truncating here keeps
        # the two answers identical and makes the "never wider than the
        # terminal" invariant a property of the text, not of the paint.
        #
        # Truncating from the LEFT end of the row would take the keys with it,
        # so anything still over budget here means even the bare keys do not
        # fit; the assertion in `test_the_way_out_is_stated_at_every_width_the
        # _picker_supports` pins the floor at which that would start to happen.
        if cell_len(out.plain) > width:
            return Text(truncate_cells(out.plain, width), style=out.style)
        return out


#: Cells the key row spends before its first hint — ``"   "``, the same three
#: cells :data:`_FOOTER_HINTS`' joins use. Named because the fit test and the
#: painter must agree about it: when they did not, the mode status was dropped
#: by exactly one cell on a row with room to spare (design round 5, D3).
KEY_ROW_LEAD_CELLS = 3

#: Footer hints, MOST disposable first. ``enter``/``esc`` are never dropped:
#: between them they are how the card is used and how it is left.
_FOOTER_HINTS: tuple[tuple[str, str], ...] = (
    ("↑↓", "move"),
    ("pgup/pgdn", "page"),
    ("type", "to filter"),
    ("enter", "resume"),
    ("esc", "cancel"),
)
_FOOTER_DROP_ORDER = ("pgup/pgdn", "type", "↑↓")

#: Drop order for a plain (unmarked) list that SCROLLS. ``pgup/pgdn`` is the
#: first thing shed by the order above, which is right for a list that fits on
#: one page and wrong for one that does not: the picker advertised paging where
#: paging is a no-op and withdrew it where it is the fastest way through the
#: list. Uncapping the store made the bare scrolling picker the DEFAULT state
#: rather than an edge case, so this is the common path, not a rare one.
#: ``type`` sheds first instead — a user who is already filtering knows they can
#: type, and the filter they typed is echoed in the header regardless.
_FOOTER_DROP_ORDER_SCROLLING = ("type", "pgup/pgdn", "↑↓")

#: The ``"`` body-match marker is load-bearing but unlabelled in the list: a
#: first-time reader sees a lone right-quote at the start of some rows and can
#: read it as a rendering artifact rather than "this row matched inside the
#: conversation" (design round 1, D2). So when any visible row carries the
#: marker, the footer states what it means — keyed on the marker GLYPH itself
#: so the legend and the mark are unmistakably the same thing.
_MARKER_LEGEND: tuple[str, str] = (BODY_MATCH_MARKER.strip(), "matched inside")

#: Where the legends do NOT live: the key row below. The full key-hint row is 69
#: cells, and the card this replaced was capped at 74, so a 24-cell legend
#: could only appear there by evicting a key — and the keys must win,
#: because they OPERATE the card while a legend teaches. Design round 1 resolved
#: that by ranking the legend above the two disposable hints, which made it
#: paint on a list that FITS one page and never on one that scrolls; against
#: real stores in the hundreds that is the ordinary case, at any terminal width
#: (design round 2, D2) — and it was worse still under the old 10-row page cap
#: this redesign removed. The legends
#: therefore share the position counter's row and shed against their own budget
#: — see :func:`_meta_legends`.

#: And for the soft-match ``~`` (``SOFT_MATCH_MARKER``), which shipped with no
#: legend at all: on a fuzzy query both matched rows ended in a tilde while the
#: footer glossed only ``” matched inside``, so the one mark that says "this row
#: has no literal substring to show you" was the one mark nothing explained
#: (UX round 1, U4). Ranked ABOVE ``[exec]``'s gloss in the shed order, on the
#: same argument that ranks the body mark there: it is a bare glyph, and a bare
#: glyph with no gloss reads as a rendering artifact.
_SOFT_LEGEND: tuple[str, str] = (SOFT_MATCH_MARKER, "fuzzy match")

#: The same treatment for :data:`EXEC_MARKER`, and for a sharper reason than the
#: body-match mark needed. `[exec]` is legible as a WORD — nobody mistakes it for
#: a rendering artifact the way a lone `”` is mistaken — but legibility is not
#: the problem it has. Its grammar is byte-identical to `[fork]`'s, deliberately,
#: and `[fork]` states a permanent fact about ancestry: a row that will still be
#: there tomorrow. An identical treatment therefore files the two under one
#: class, and the user learns "this row came from somewhere else" — true, and the
#: LESS important of the two things the tag means. What it does not tell them is
#: that the row may be gone by the time they press Enter (design round 1, D2).
#:
#: The words that do carry lifetime already exist and are well judged
#: (`CatalogEntry.status`'s "Running headless (exec)"), but they render only in
#: the sidebar's hover tooltip — a surface the picker never shows, and they
#: appeared in zero of nine captured picker frames. So the ephemerality is said
#: HERE, in the one place the picker already reserves for explaining a mark.
#:
#: "one-shot" rather than "headless": both are established (`cli.py` calls exec a
#: "one-shot headless task"), but headless describes HOW it runs and one-shot
#: describes how long it lasts, which is the fact the legend exists to add
#: (design round 1, D5). No new visual grammar, no third ink — an amber `[exec]`
#: was the other candidate and is rejected on the record: `warning` is a
#: THREE-member class (`!`, `⊘`, `≈`) whose capacity the comments above argue
#: from a rendered frame, and a FOURTH amber mark would be exactly the
#: grouping failure that argument exists to prevent.
_EXEC_LEGEND: tuple[str, str] = (EXEC_MARKER.strip(), "one-shot, may end")


def _footer_drop_order(*, scrolls: bool) -> tuple[str, ...]:
    """The shed order for the key hints, which is the only thing this row holds.

    DERIVED rather than enumerated so the two documented constants above cannot
    drift from the rule they state; the assertion below proves this function
    still reproduces them byte for byte.

    The rule, stated once:

    * the genuinely disposable hints shed first (``pgup/pgdn`` and ``type``,
      conveniences a user discovers anyway), EXCEPT that a scrolling list drops
      ``type`` first instead — paging is the fastest way through a list that has
      more than one page, so it must not be the first thing sacrificed;
    * ``↑↓`` last of all the droppable hints;
    * ``enter``/``esc`` never appear here — they are how the card is used and
      how it is left.

    Legends are NOT shed here any more. They live on the counter's row and shed
    against their own budget in :func:`_meta_legends`, which is what made them
    reachable at all — see that function and the call site.
    """
    return ("type", "pgup/pgdn", "↑↓") if scrolls else ("pgup/pgdn", "type", "↑↓")


# The derivation must reproduce the documented constants exactly, or the
# comments above them are describing a policy the code no longer follows.
assert _footer_drop_order(scrolls=False) == _FOOTER_DROP_ORDER
assert _footer_drop_order(scrolls=True) == _FOOTER_DROP_ORDER_SCROLLING


#: The footer for a filter that matched nothing. Movement, paging and `enter
#: resume` all describe a list that is not there, so the only honest thing the
#: row can say is how to get back to one. `backspace` is the key that widens
#: the query, and it is the key a user in this state is already reaching for.
#: Stated as a hint pair like every other so it sheds and renders identically.
_EMPTY_HINT: tuple[str, str] = ("backspace", "to widen")

#: ``enter`` on a zero-match filter CLOSES the picker (see ``action_choose``:
#: Enter always closes, which is what a user who typed a bad filter expects).
#: That behaviour is deliberate and stayed; what was wrong is that the one row
#: which exists to state the exit did not state this one, so pressing Enter to
#: "accept" a filter looked like a silent crash (UX round 1, U8). Advertised
#: beside ``backspace``, which is the other thing a user reaches for here.
_EMPTY_ENTER_HINT: tuple[str, str] = ("enter", "close")


def _counter_cells(counter: tuple[int, int, int] | None) -> int:
    """Cells the position counter will occupy, or 0 when it is not drawn.

    Measured from the FORMATTED string rather than estimated, because the
    numerals are thousands-grouped and the width therefore depends on the store
    size: "showing 1–10 of 40" is 18 cells and "of 24,310" is 22. The legends
    share this row, so an estimate here is a legend that overflows the card on
    exactly the large stores that made the picker scroll in the first place.
    """
    if counter is None:
        return 0
    first, last, total = counter
    return cell_len(f"showing {first:,}–{last:,} of {total:,}")


def _meta_legends(
    width: int,
    *,
    has_marked: bool,
    has_exec: bool,
    has_soft: bool = False,
    counter_cells: int = 0,
) -> list[tuple[str, str]]:
    """The mark legends that fit beside the counter, dropping the least needed.

    Legends explain what a mark in the LIST means, which is a statement about
    the list — the same kind of statement the position counter makes — so they
    share its row. They used to lead the key row below and were unreachable
    there: see the call site, where the 69-vs-74 cell arithmetic is set out.

    Order and shed are unchanged from that row and keep their round-1 reasoning.
    DISPLAYED, the body mark leads because that is the order the marks appear in
    a row (body column, then the kind column to its right); the ``~`` follows it
    because it is the other bare glyph. SHED, ``[exec]`` goes first and the
    ``~`` next: ``[exec]`` is a readable word that still means something without
    its gloss, while a lone glyph with nothing explaining it is exactly the
    rendering artifact :data:`_MARKER_LEGEND` exists to prevent.

    A legend never survives as a bare glyph. Dropping the gloss would leave the
    unexplained mark the legend was added for, so the whole pair goes.
    """
    legends = [
        legend
        for legend, present in (
            (_MARKER_LEGEND, has_marked),
            (_SOFT_LEGEND, has_soft),
            (_EXEC_LEGEND, has_exec),
        )
        if present
    ]
    # The counter's own cells plus the separator that would join it to the
    # first legend: the budget is what is LEFT of the row, not the row.
    room = width - counter_cells - (3 if counter_cells else 0)
    while legends and _row_cells(legends) > room:
        # Shed the readable word first — reverse of display order, per above.
        legends.pop()
    return legends


def _row_cells(pairs: Sequence[tuple[str, str]]) -> int:
    """Cells ``pairs`` occupy when joined by the card's ``" · "`` separator.

    One definition for both meta rows, so a legend and a key hint can never
    disagree about what a row costs.
    """
    return sum(cell_len(f"{key} {what}".strip()) for key, what in pairs) + 3 * max(
        0, len(pairs) - 1
    )


def _footer_hints(
    width: int,
    *,
    scrolls: bool = False,
    empty: bool = False,
) -> list[tuple[str, str]]:
    """The key hints that fit in ``width`` cells, dropping the least needed.

    Three stages, because the footer is the one row that must not overflow the
    card: shed whole hints in order of need; then, if even ``enter``/``esc``
    with their labels will not fit (a card under about 26 cells), drop the
    LABELS and keep the keys. Two bare keys still say which keys exist, which
    is more than a clipped row says.

    KEYS ONLY. The mark legends moved to the counter's row in design round 2 —
    see :func:`_meta_legends` — because the full key row is 69 cells and the
    card this replaced was capped at 74, so a legend could only appear here by
    evicting a key. This function no longer has to choose between teaching a
    mark and stating how to leave the picker.

    ``scrolls`` says the list is longer than one page, which REORDERS the shed:
    ``pgup/pgdn`` sheds first on a list that fits one page (paging there is a
    no-op) and ``type`` sheds first on one that does not, because paging is then
    the fastest way through the list (round 1, D3).
    """
    if empty:
        # Nothing to move through, page, or resume: offering those keys for an
        # empty list advertises actions that do nothing. `esc` stays because
        # leaving is still available and is the other thing a user wants here.
        return _shed_to_width(
            [_EMPTY_HINT, _EMPTY_ENTER_HINT, ("esc", "cancel")], (_EMPTY_HINT[0],), width
        )

    # PAGING IS NOT OFFERED AT ALL WHEN THERE IS NOTHING TO PAGE. The shed
    # order used to be the only defence, and it only fires under pressure: at
    # 120 columns a one-row store rendered `↑↓ move · pgup/pgdn page · …` over
    # a list with no second page (UX round 1, U10a), advertising two keys that
    # cannot do anything. The order still decides what goes first when a
    # scrolling list runs out of room.
    hints = [hint for hint in _FOOTER_HINTS if scrolls or hint[0] != "pgup/pgdn"]
    return _shed_to_width(hints, _footer_drop_order(scrolls=scrolls), width)


def _shed_to_width(
    hints: list[tuple[str, str]], drop_order: Sequence[str], width: int
) -> list[tuple[str, str]]:
    """``hints`` reduced to fit ``width`` cells, dropping in ``drop_order``.

    The last resort drops the LABELS and keeps the keys: two bare keys still say
    which keys exist, which is more than a clipped row says. Shared by every
    footer variant so a new one cannot quietly grow a second shed policy.
    """

    def cells(pairs: list[tuple[str, str]]) -> int:
        return sum(cell_len(f"{key} {what}".strip()) for key, what in pairs) + 3 * max(
            0, len(pairs) - 1
        )

    for droppable in drop_order:
        if cells(hints) <= width:
            return hints
        hints = [pair for pair in hints if pair[0] != droppable]
    if cells(hints) <= width:
        return hints
    return [(key, "") for key, _ in hints]
