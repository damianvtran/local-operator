"""Tool execution card — ONE LINE PER ACTION, rendered as a FILLED card.

The character refinement (docs/REWRITE.md §D): tool calls are subtle
background-filled cards — one elevation step brighter than the ground
(kit ``surface`` on ``bg``), full-width single rows with 1-cell inner
padding, NO border. Elevation is a background step, never a shadow or line.

Row anatomy — one COLUMN per field, so a ledger is scanned down, not read
across::

     bash     pytest -q                                     ✓  0.4s
     edit     tui/theme.py                           +12 -3 ✓  0.1s
     bash     false                          exit status 1 ✗  0.2s
     grep     needle                           interrupted ⊘  5.0s

- a per-TOOL icon (``local_operator.tui.glyphs``) leads the row: shape
  before name, so the one ``edit`` in a run of ``read``s is found without
  parsing ten words. It doubles as the QUIET STATIC running marker (D25 —
  the shimmer rides the aggregate working line, not individual rows),
  painted in the accent while running so a still frame reads "live" (D26
  fallback). Exactly one cell wide, enforced in ``glyphs`` against the same
  ``cell_len`` this row's arithmetic uses.
- tool NAME ljust'd into an 8-cell column spine (D7). The column paid for
  the icon: the glyph now carries identity at a glance, so the name needs
  less room than it did when it was the only thing telling one row from the
  next. The name and the summary each carry a two-step tint ramp: while the
  tool is LIVE the name is the string green and the summary is ``muted``;
  once it settles both drop one step (``muted``/``dim``) so the running row
  is always the brightest thing in the transcript.
- command/summary ellipsized to the remaining budget, with absolute paths
  compacted against the cwd/home so a deep path does not eat the row
- diff counters for file-mutating tools: ``+N`` in the success tint and
  ``-N`` in the danger tint, rendered ONLY when the tool result actually
  reported them (an unknown count renders nothing — never ``+0 -0``)
- status right-aligned (D6): EMPTY while running — no trailing glyph, the
  column stays clear until the duration lands (D28); the glyph carries the
  outcome ink and the duration rides beside it as a second run — ``✓``
  colored ``success`` with a dim duration (narrowing D12: see the rationale
  at ``_outcome_runs`` and
  ``bindings.BY_ELEMENT["tool.status.success_glyph"].note``); ``✗ error``
  danger with the duration dim as a second run (D13); ``⊘ interrupted`` dim
  when the turn ended before completion (TUI-019). The duration is right-justified
  into a fixed :data:`DURATION_COL` so the outcome glyph sits in a STABLE
  column — otherwise ``✓ 0.4s`` and ``✓ 12.3s`` put the glyph one cell
  apart, and the pass/fail scan that right-alignment exists to serve has to
  hunt for the answer.
- the reason in front of the glyph shortens differently per state. An error
  message is CONTENT and truncates — ``internal error: worker di…`` still
  names the failure. ``interrupted`` is a constant restating ``⊘``, so it is
  all-or-nothing: truncated to ``inte…`` it was byte-identical to a real
  failure truncated to ``inte…``, in the leftmost and longest column, which
  is the one the eye reaches first. Below the width that holds it whole the
  word goes and the glyph carries the state alone.
- the outcome glyph is what a still, COLOURLESS frame reads: ``✓``/``✗``/
  ``⊘`` separate success, failure and interruption without a single colour,
  and their absence is what says "still running". Tint is a second channel
  on top of the glyph, never the only one.
- an ``⟨expand⟩`` hint trailing the summary — the whole ROW is the click
  target AND a focus stop, and activating it (mouse click, or Enter/Space
  with the row focused) reveals the tool's full output indented beneath the
  summary; activating again collapses back to exactly one row. The hint
  appears while the pointer is on the row or the row holds focus, and flips
  to ``⟨collapse⟩`` when open, so a settled transcript reads as content
  rather than as a wall of controls.
- a row with NOTHING to reveal answers anyway: activating it flashes
  :data:`NO_OUTPUT_NOTICE` (or :data:`RUNNING_NOTICE`) in the same slot for
  :data:`NOTICE_SECONDS`. Silence was read in the field as the app being
  broken — "when I click to expand these lines, nothing happens" — and an
  affordance that sometimes does nothing has to say which time this is.
- the two share a slot but NOT a priority. The hint is an offer: chrome,
  dropped at the D8 summary floor. The notice is the answer to a keystroke
  the user just pressed, so it outranks the summary and shortens along
  :data:`NOTICE_LADDER` — phrase, then ``⟨∅⟩``/``⟨⋯⟩`` — rather than
  vanishing. Shedding them together is how the reported bug came back at 46
  columns, where activating an inert row repainted identical bytes.

State also reaches the ground: the card's background is ``raised`` while
running, ``surface`` once it settles, and the warm ``tint-danger`` ground
when it failed. Outcome is legible from the row's fill alone, at a glance,
without reading a single glyph.

Widths measured through ``rich.cells.cell_len`` only (one width model).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import textwrap
import time
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from rich.cells import cell_len
from rich.style import Style
from rich.text import Span, Text
from textual.content import Content
from textual.message import Message
from textual.strip import Strip
from textual.timer import Timer
from textual.visual import Visual

from local_operator.ansi import strip_control_sequences
from local_operator.harness.peer_cycles import current_peer_communication_succeeded
from local_operator.harness.types import INTERRUPTED_FAULTS

# i18n: this card's search/fetch row copy is user-facing, extracted so a
# locale can carry it; `_t` is bound BELOW the whole import block so no
# later import reads as not-at-top (E402, the earlier slice's CI failure).
from local_operator.i18n.keys import tui_profile_actions as _pa
from local_operator.i18n.keys import tui_small as _x
from local_operator.i18n.keys import tui_tool_card as _tc
from local_operator.i18n.keys import tui_tool_card_extra as _tx
from local_operator.i18n.keys import tui_tool_card_status as _ts
from local_operator.i18n.text import active_locale, tr, tr_record
from local_operator.tools import diff_archive
from local_operator.tools.diff_archive import DIFF_FULL_KEY
from local_operator.tui import bindings
from local_operator.tui import imagegen as imagegen_mod
from local_operator.tui.glyphs import display_name, tool_icon
from local_operator.tui.i18n_status import (
    display_tr,
    localized_display,
    message_display,
    strip_display_controls,
)
from local_operator.tui.widgets.transcript import (
    TOOL_NAME_COL,
    TOOL_NAME_COL_MAX,
    ExpandableActionBlock,
    TranscriptView,
    wrap_cells,
)

# The blocked-refusal sentence and the attempt summary live in the web_fetch
# package and are imported rather than re-typed. That is a deliberate exception
# to this widget's "no service-package import" habit (see ``_humanize_bytes``):
# a FORMAT has one obvious right answer and can be duplicated safely, while this
# sentence is a BEHAVIOUR — it names a vendor we detected and must stay
# silent-or-explicit about bot protection — and the review that prompted this
# round found the two hand-rolled copies had already drifted apart. ``failure``
# is a pure module (no I/O, no settings, no client); ``httpx``, its only
# third-party import, is already a hard dependency of this app.
from local_operator.web_fetch.failure import (
    RETRY_AFTER_NOTE_LEAD,
    attempt_profile_labels,
    block_lead,
)

_t = tr("tui.small")
# The card's own chrome (affordances, live-block states, elision markers, the
# `Fetched:` row) lives in its OWN namespace rather than in `tui.small`: adding
# keys to `tui.small` would stale every locale's carried audit of it, whereas a
# new namespace falls back to English until its own translation/audit wave
# lands. Every lookup resolves at RENDER time, so a live language change
# repaints the next frame without a refresher.
_t_tc = tr("tui.tool_card")
_t_tc_record = tr_record("tui.tool_card")


def _more_marker(msg) -> str:
    """An elision marker: the `… ` lead glyph stays code, the words are keyed."""
    return f"… {_t_tc(msg)}"


# The status words (status column, reason slot, send/switch outcome words) live
# in a CHILD namespace, `tui.tool_card.status`, rather than as more keys in
# `tui.tool_card`: that namespace's bytes are already audited, and adding keys
# to it would stale every locale's ledger row for it (the precedent is
# `wire.tool_rows.bridge.skipped` in `harness/bridge_copy.py`). Resolved at
# RENDER time like the chrome above. The STATE TOKENS the card stores and
# compares (`self._state == "running"`, `"interrupted"`, …) are not copy and
# stay English; only the word painted for them is keyed.
#
# `display_tr`, not bare `tr`: it is the render adapter every other painted TUI
# namespace goes through, and for Urdu it wraps the resolved word in ONE
# balanced RLI…PDI isolate so the LTR technical text around it on the row
# (targets, pids, durations) keeps its own direction (review round 1, R2). Every
# other language gets the plain word back. Each status word is projected here
# and nowhere else, so no composed string carries a second projection; a cut
# through an isolate is closed again by :func:`truncate_cells`.
_t_st = display_tr("tui.tool_card.status")

# The card's remaining words (send mode markers, the model-switch marker, the
# compose record, the web_fetch/web_search row fragments, the failed-send
# reason pattern) live in a SECOND child namespace, `tui.tool_card.extra`, for
# the reason `tui.tool_card.status` exists: both parents are audited, and adding
# keys to either would stale every locale's ledger row for it. Same render
# adapter as the status words, resolved at paint time. The technical params
# (sizes, provider tokens, the backend's English failure cause, identity names)
# become LTR islands for Urdu; `facts`/`word` are NOT listed because they carry
# already-projected localized text, which an LTR island would mis-order.
# `profiles` and `auth_mode` are NOT bare param islands: every locale wraps
# them in parentheses, and an island must start after whitespace
# (display.isolated_status_text), so the bare values raised "must include its
# whole prefix" and crashed the Urdu fetch and search cards. The parenthesised
# group is one island instead, and `{provider} ({auth_mode})` is ONE island
# (two neighbouring LTR islands swap order in RTL, the reason `/login
# {provider}` is whole). Templates whose params a message lacks are skipped and
# the longest match wins, so the bare `{provider}` row still gets its island.
# `cause` is not an island either: it is free English prose, measured EMPTY by
# `_cap_failed_reason` and cut with a non-ASCII `…`, both of which the strict
# token validator refuses -- in Urdu that was a crash on the failed-send row.
_t_x = display_tr(
    "tui.tool_card.extra",
    technical_params=("size",),
    technical_commands=("({profiles})", "{provider} ({auth_mode})", "{provider}"),
)


class _HeaderRow(NamedTuple):
    """A structured search/fetch row and what KIND of row it is.

    The body painters used to pick each row's ink by matching its English lead
    (``Provider:``, ``Fetched:``, ``Rendered:``); once those leads are keyed a
    translated row matched nothing and lost its dim/link treatment. The builder
    knows what each row is, so it says so here, and the painter styles by this
    record — never by the localized text.

    ``signal`` is the sub-run of ``text`` painted in the signal ink (the attempt
    count on a ``rendered`` row), located by value because THIS module composed
    it into the row in the same call. For fetched rows, ``url_spans`` records
    character offsets from interpolation, since copy can touch either URL
    without whitespace and metadata may contain URL-like text of its own.
    """

    kind: str
    text: str
    signal: str = ""
    url_spans: tuple[tuple[int, int], ...] = ()


def _send_mode_word(args: Mapping[str, object]) -> str:
    """The localized delivery-mode marker a send row leads with.

    The TOKEN comes from the tool's own ``peer_send_mode_label`` so the card and
    the approval prompt can never disagree about which mode a call names; only
    the word painted for it is keyed. The token stays English everywhere it is
    model-facing. An unknown future token paints as itself rather than vanishing.
    """
    from local_operator.tools.builtin import peer_send_mode_label

    token = peer_send_mode_label(dict(args))
    words = {
        "now": _tx.send_mode_now,
        "quiet": _tx.send_mode_quiet,
        "wake": _tx.send_mode_wake,
    }
    message = words.get(token)
    return _t_x(message()) if message else _scalar_text(token)


def _model_marker() -> str:
    """The marker a model-switch send row leads with until it settles."""
    return _t_x(_tx.send_model())


def _compose_record(compose_bytes: int) -> str:
    """``<size> composed`` (or ``nothing composed``) for a never-sent row."""
    if compose_bytes:
        return _t_x(_tx.compose_composed(size=_format_bytes(compose_bytes)))
    return _t_x(_tx.compose_nothing_composed())


def _never_sent_text(compose_bytes: int, facts: str) -> str:
    """``never sent · <facts>``, nesting an already-PAINTED record.

    ``facts`` comes out of :func:`_compose_record` already projected: in Urdu it
    is wrapped in isolates, and the outer paint refuses control characters, so
    nesting it raw crashed every Urdu never-sent row. Its isolates are stripped
    for the nest and the size is re-declared as the outer message's island.
    """
    size = _format_bytes(compose_bytes) if compose_bytes else ""
    return message_display(
        _tx.compose_never_sent(facts=strip_display_controls(facts)),
        technical_literals=(size,) if size else (),
    ).plain


_profile_copy = tr_record("tui.profile_actions")

#: Control-sequence stripping lives in `local_operator.ansi` because the
#: headless renderer needs the identical behaviour and must not import a
#: Textual widget module to get it. Aliased here so the call sites read local.
_strip_control_sequences = strip_control_sequences


#: Outcome glyphs. Plain unicode, NOT Nerd Font: these three are the only
#: thing distinguishing success from failure from interruption in a still,
#: colourless frame, so they may not depend on the user having a patched
#: font. The per-tool ICON at the head of the row may (see `tui.glyphs`) —
#: a wrench where a magnifier belongs loses a scanning aid; a missing ✗
#: loses the answer.
ICON_SUCCESS = "✓"
ICON_ERROR = "✗"
ICON_INTERRUPTED = "⊘"
#: ATTENTION, NOT FAILURE — and not completion either. Its own glyph outside the
#: ✓/✗/⊘/◐ set because it answers a different question: those three say how the
#: call ENDED, this one says the call ended without settling the state it was
#: asked about. The stop tool's accepted-but-unconfirmed stop is the case (a
#: `✓` there claimed a completed stop nobody had confirmed, UX round 2 U6), and
#: `!` is the card's already-shipped vocabulary for that distinction — the live
#: memory advisory's glyph, which exists for the same shape of statement. Plain
#: unicode for the family's reason: it has to survive a colourless frame.
ICON_ATTENTION = "!"
#: A result a stop made PARTIAL: the tool answered, but not about the whole tree
#: it was asked about. Its OWN glyph in the same family, for the reason the
#: family exists — ✓/✗/⊘/◐ separate by SHAPE alone in a colourless frame — and
#: because a partial answer that paints like a complete one is exactly the
#: failure this state is here to end (design review D1).
ICON_PARTIAL = "◐"
#: The leads a partial result is composed with by ``tools/builtin.py``
#: (``execute_grep`` / ``execute_glob``). The card promotes line 0 into the
#: collapsed row, and wraps it in the body, only when the line LEADS with one of
#: these — the same reachability test :meth:`_failure_reason` makes for an
#: error's own text, and the reason a flag alone is not enough: the flag says the
#: RESULT is partial, the prefix says THIS LINE is the disclosure. A card rebuilt
#: from a payload whose text predates the prefixes, or a partial result that
#: leads with something else, therefore keeps the ordinary crop instead of
#: promoting a line that is not the claim.
_PARTIAL_LEADS = ("Partial results:", "Partial search:")


#: The word the collapsed row falls back to when the payload says the result is
#: partial but its text carries no disclosure to promote. It is the word both
#: shipped leads open with, so the row reads the same either way, and it exists
#: because a bare `◐` and nothing else is a state mark the operator cannot
#: interpret: a foreign or older payload still has to say WHICH state it is in
#: (design review round 2, D2-3).
def _partial_label() -> str:
    return _t_st(_ts.partial())


#: The lead the reset notice is composed with by ``tools/eval.py``
#: (``_build_render_result``). A flag alone is not enough, for the same reason
#: :data:`_PARTIAL_LEADS` exists: ``details["kernel_reset"]`` says the CALL ran
#: on a fresh kernel, the prefix says THIS LINE is the notice — a card rebuilt
#: from a payload whose text predates the wording, or a result that leads with
#: anything else, keeps the ordinary crop instead of promoting a line that is
#: not the claim (design review round 1, D1).
_RESET_LEADS = ("Session state was reset",)


#: The word the collapsed row falls back to when ``kernel_reset`` is set but
#: the result text carries no notice to promote — the reset twin of
#: :func:`_partial_label`, and it exists for the same reason: the flag says the
#: session was reset, so the row must state that even where there is no notice
#: sentence to promote (design review round 1, D2).
def _reset_label() -> str:
    return _t_st(_ts.session_reset())


#: The word a stopped row states when the owner ACCEPTED the stop but had not
#: exited when the tool stopped waiting — the collapsed row's whole signal that
#: this is not a completed stop (UX round 2, U6: it painted the same `✓` as one).
#: It names WHAT is unconfirmed for the reason ``DELIVERY_OUTCOME_WORDS`` does:
#: a bare "unconfirmed" beside a row that already says ``sessions stop`` is the
#: same word for a wake, a delivery and a stop, and the reader has to guess which
#: fact it belongs to. The receipt in the expansion carries the rest — the wait,
#: the no-signal statement and the next step — and is promoted below so it wraps
#: whole instead of being cropped to one line.
def _stop_pending_label() -> str:
    return _t_tc(_tc.status_stop_unconfirmed())


#: Expansion affordance trailing the summary. Both spellings are the same
#: click target; only the label flips so the row always says what a click does.
_LOG = logging.getLogger(__name__)


#:
#: Functions, not constants, so the words follow a live language change; the
#: ⟨ ⟩ brackets are the affordance idiom and stay code. The old constant names
#: still resolve (English or not) through the module `__getattr__` at the end
#: of this file, for importers that read them at call time.
def expand_hint() -> str:
    return f"⟨{_t_tc(_tc.hint_expand())}⟩"


def collapse_hint() -> str:
    return f"⟨{_t_tc(_tc.hint_collapse())}⟩"


#: The cancel affordance for a LIVE image-generation row, painted in the
#: trailing slot for as long as the call can still be stopped (queued or
#: running). Ctrl+C is the app's ONE interrupt — there is deliberately no
#: tool-scoped cancel in v1 — so the card's whole job here is to SAY so: a
#: user watching an image render for a minute should not have to guess which
#: key stops it. Shed whole at the widths that cannot hold it, like every
#: other occupant of the slot. Always spelled out, never shortened to a bare
#: ``ctrl+c``: copy-mode owns that chord too often for the short form to read
#: as "interrupt" rather than "copy".
#: The chord is a literal key name, passed in so it never translates.
def image_interrupt_hint() -> str:
    return f"⟨{_t_tc(_tc.hint_interrupt(chord='ctrl+c'))}⟩"  # i18n: ignore key chord


#: Answers given in the hint slot when the affordance has nothing to open.
#: An expander that silently ignores half its activations is indistinguishable
#: from a frozen app, which is precisely how it was reported.
#:
#: Bracketed in the SAME idiom as the expand affordance they stand in for.
#: Bare, they read as summary text — `todo     a no output` is one space and
#: one colour step from the argument beside it, and with no colour at all it
#: is just `a no output`. This slot is the direct remedy for "nothing
#: happens when I click", so it has to be the least ambiguous thing on the
#: row, and the app already owns a bracket for "this is chrome, not content".
NO_OUTPUT_NOTICE = "⟨no output⟩"
RUNNING_NOTICE = "⟨still running⟩"
#: The third answer: the call has been announced, the model has finished
#: writing it, and it has not started executing. ``RUNNING_NOTICE`` would be a
#: lie about a call nothing has run, and the point of the slot is to say which
#: of the two waits the user is in.
#:
#: NOT the state's own word, which is where this rung started: the status column
#: one cell away already says ``queued``, and two identically-worded runs two
#: cells apart read as a repaint fault rather than as an answer — the same class
#: the working line's docstring cites for ``· compacting context…`` sitting
#: above ``· compacting context``. The slot answers a CLICK ("why did nothing
#: expand?"), so it names the wait in the family's own vocabulary:
#: ``still running`` → ``waiting``.
QUEUED_NOTICE = "⟨waiting⟩"

#: The same two answers at three cells, for a row too narrow to spell them.
#: The feedback has to survive FURTHER DOWN the width ladder than the expand
#: affordance does, and the reason is the whole point of the slot: the offer
#: is decoration a tight row can drop, but an activation that leaves a
#: byte-identical frame IS the reported bug ("when I click to expand these
#: lines, nothing happens") reappearing at 46 columns. So the phrase shortens
#: to its glyph rather than vanishing: ∅ for "there is nothing here", ⋯ for
#: "not yet". Brackets are kept at every rung so the slot never reads as
#: content, and both inner glyphs are measured single-width below.
TERSE_NO_OUTPUT_NOTICE = "⟨∅⟩"
TERSE_RUNNING_NOTICE = "⟨⋯⟩"
TERSE_QUEUED_NOTICE = "⟨⋯⟩"
#: The two live rungs are the SAME three cells on purpose. At that width the
#: slot has room for one answer — "not yet" — and which of the two waits the
#: user is in is already on the row, one column to the right, as the status
#: word (``running`` / ``queued``). A distinct glyph would exist to re-encode a
#: distinction the row makes by itself, in the one place with no room to spell
#: it out; the full rungs stay distinct above because there the slot has to
#: answer in words.
#:
#: Full phrase -> glyph -> nothing, per notice. The row walks this in order
#: and takes the first rung that fits.
NOTICE_LADDER: dict[str, tuple[str, ...]] = {
    NO_OUTPUT_NOTICE: (NO_OUTPUT_NOTICE, TERSE_NO_OUTPUT_NOTICE),
    RUNNING_NOTICE: (RUNNING_NOTICE, TERSE_RUNNING_NOTICE),
    QUEUED_NOTICE: (QUEUED_NOTICE, TERSE_QUEUED_NOTICE),
}
#: How long that answer stays on the row. Long enough to read at a glance,
#: short enough that it is gone before the eye returns — it is feedback for
#: a keystroke, not a state the row is in.
NOTICE_SECONDS = 2.0

#: Tool-name column FLOOR (D7: a spine for the eye to scan names). Eight, not
#: ten: the icon column now carries identity, and the two cells it costs come
#: out of the name rather than out of the summary. The transcript owns the
#: shared value and may widen it — see :attr:`TranscriptView.tool_name_col`.
#: Tool -> ledger category, mirroring `glyphs.PLAIN_TOOL_ICONS`' own
#: shell/read/mutate/search/meta grouping rather than inventing a second
#: taxonomy. The axis is what the call DID to the machine, which is the
#: question a ledger is scanned for: reading is safe, mutating is not, and
#: executing is the one you re-read before trusting.
#:
#: Anything absent — an `mcp__*` call, a new builtin — falls through to
#: `tool.row.name_settled`, the neutral this column has always used. An
#: unclassified tool is quiet, never mis-filed.
_TOOL_CATEGORY: dict[str, str] = {
    "read": "tool.row.name_read",
    "glob": "tool.row.name_read",
    "grep": "tool.row.name_read",
    "web_fetch": "tool.row.name_read",
    "web_search": "tool.row.name_read",
    "browser": "tool.row.name_read",
    "list_variables": "tool.row.name_read",
    "read_variable": "tool.row.name_read",
    "write": "tool.row.name_mutate",
    "edit": "tool.row.name_mutate",
    "bash": "tool.row.name_exec",
    "eval": "tool.row.name_exec",
    "task": "tool.row.name_meta",
    "agent": "tool.row.name_meta",
    "hub": "tool.row.name_meta",
    "todo": "tool.row.name_meta",
    "project": "tool.row.name_meta",
    "project_delete": "tool.row.name_meta",
    "send": "tool.row.name_meta",
    "sessions": "tool.row.name_meta",
    # Team Bridge traffic is coordination with other agents and people, the
    # same axis as `send`/`sessions`: it changes nothing on this machine.
    "bridge": "tool.row.name_meta",
    "wake": "tool.row.name_meta",
    "ask": "tool.row.name_meta",
}


def _category_element(tool_name: str) -> str:
    """The binding id for ``tool_name``'s settled name span.

    Case-insensitive because ``tool_name`` is MODEL-controlled — a provider
    that echoes ``Bash`` back must land in the same category as ``bash``,
    exactly as :func:`glyphs.tool_icon` already reasons about its own lookup.

    The map stores WHOLE element ids rather than a category name spliced into
    an f-string. The f-string version left `tool.row.name_` as the only
    literal in the source, so the binding-table coverage gate — which reads
    this module's AST to prove every element it paints is declared — saw a
    prefix that matches no binding and could no longer verify the five that
    are. A gate that cannot see the call sites is not a gate.
    """
    return _TOOL_CATEGORY.get(tool_name.strip().lower(), "tool.row.name_settled")


#: Cells of LEFT inset on an action row's summary, so the icon does not sit
#: flush against the left wall of the card's own fill.
#:
#: The row already reserves two cells for breathing room (`_build_row`:
#: `width - 2`, the kit's one-cell-each-side rule), but it wrote the summary
#: starting at column 0 — so both cells were spent on the right and the status
#: column was inset while the icon and name were not. On a background-filled
#: card that asymmetry is what a reader sees as "the text is touching the
#: edge"; every other block in the transcript renders on the transcript's own
#: ground, where there is no wall to touch.
#:
#: Drawn here rather than as `padding-left` in the stylesheet for two reasons.
#: The sheet cannot branch on width, and this cell has to be GIVEN UP when the
#: ledger is narrow (see :data:`ROW_INDENT_MIN_WIDTH`). And a `padding` on a
#: `ToolCard` selector would have to be restated by every `.comfortable-rows`
#: rule — Textual resolves `padding` as one declaration per rule — which is
#: three more places for the value to drift.
ROW_INDENT = 1

#: Below this content width the indent is dropped. Breathing room is the first
#: thing a narrow ledger should spend: at 30 columns the builder is already
#: shedding the tool name a character at a time, and taking one more cell
#: pushes it past the rung where the `⟨∅⟩` answer slot survives — the one
#: thing `test_activating_an_inert_row_changes_the_painted_frame` protects,
#: because it is what answers a click on a row with nothing to show.
ROW_INDENT_MIN_WIDTH = 30


def row_indent(width: int, depth: int = 0) -> int:
    """Cells of left inset a ledger row draws at ``width`` — the ONE derivation.

    Called by every ledger row builder (`ToolCard`, and the wake and peer rows
    in `transcript.py`) and by every one of their `copy_gutter`s. That
    single-sourcing is the point, and it is load-bearing rather than tidy: a
    gutter is subtracted from the row on copy by
    `get_selection`/`row[max(start, copy_gutter(i)):]`, so a builder and a
    gutter that derive the inset separately can drift, and the direction that
    fails silently is an OVER-count, which eats the first character of the
    row's name. One function cannot disagree with itself.

    The inset is the SHARED ledger spine, not decoration: a wake receipt and an
    inbound peer receipt sit between tool rows and must start their icon, name
    column and summary on the same cells those rows do, or the column stops
    reading as a column. It is given up below :data:`ROW_INDENT_MIN_WIDTH` for
    the same reason :data:`ROW_INDENT` exists at all — breathing room is the
    first thing a narrow ledger should spend, and at that width the row is
    already shedding its name a character at a time.

    Note WHICH width: the builders pass the width they are about to build at,
    the gutters pass the width the row was last built at (`_built_width`).
    Those are the same number on every applied row — `_refresh_row` sets
    `_built_width` from the width it hands `_build_row` — and the only detached
    path returns before either.

    ``depth`` is the tool fold's DISPLAY level, owned by
    :class:`~local_operator.tui.tool_fold.ToolFoldLayer` and set on the row
    before it is rebuilt: ``0`` is the plain ledger spine (a row no fold
    covers, or a receipt row — unchanged from before the fold existed), ``1``
    is a fold bar or a tool row inside a turn the fold condenses (two cells
    deeper than prose, Ben's "tool rows one indent deeper"), and ``2`` is a row
    revealed UNDER an open bar or pinned below a collapsed one (the design's
    failed-call column, two cells deeper again). ""Deeper" here is measured from
    the transcript's prose column, which draws at its padding with no inset of
    its own; one cell of that is the ledger spine every row has always spent,
    which is why the first fold step adds one more rather than two.

    The GUTTER must receive the same depth as the builder, or the two derive
    the inset separately and a covered row copies with a character of its tool
    name eaten — the failure this docstring's first paragraph is about, now
    reachable on the fold path too. The layer therefore sets depth on the
    widget, never at a call site.
    """
    if width < ROW_INDENT_MIN_WIDTH:
        return 0
    if depth <= 0:
        return ROW_INDENT
    return ROW_INDENT + 2 * depth - 1


def row_body_width(width: int, depth: int = 0) -> int:
    """Cells a ledger row's CONTENT is built in, given the width it is given.

    The card's own 1-cell inner padding each side and the ledger inset come off
    the budget before anything is measured, which is why this is a named
    derivation rather than a subtraction repeated in a builder and again in the
    question "would a rebuild change this row's name column?". Those two must
    answer with the SAME number: the name column is gated on width
    (``NAME_GROWTH_MIN_ROW``), and the gate is applied to the width the row
    builds at — the reduced one — while the row's own width is what a resize
    reports. Recording the column of the outer width and then asking the
    question of the outer width measures a row that does not exist: at a 72-cell
    row the outer width clears the gate (14) while the painted content is built
    in 69 cells and floors at 8, so the record and the paint disagree and the
    guard cannot see it.

    ``max(..., 10)`` is the builder's own floor, kept here so the two callers
    cannot drift apart on the degenerate widths either.
    """
    return max(width - 2 - row_indent(width, depth), 10)


NAME_COL = TOOL_NAME_COL
#: The ceiling that widening respects. Past roughly this width the eye stops
#: scanning a column of names and starts reading a list of them.
NAME_COL_MAX = TOOL_NAME_COL_MAX
#: Below this ROW width the column never grows: at 60 columns the summary needs
#: those cells more than the name does. Measured against the card's own inner
#: width — the value `_build_row` works in, already reduced by the transcript's
#: padding — not the terminal's, so the growth engages at a frame around six
#: cells wider. Named for what it is compared against, because a threshold that
#: does not mean what it says is what makes the next measurement disagree.
NAME_GROWTH_MIN_ROW = 70
#: Right-justification width for the duration, so the outcome glyph in front
#: of it lands in the same column whether the tool took 0.4s or 12.3s. Five
#: cells covers every duration the format produces up to ``9999s``.
DURATION_COL = 5
#: Cells the settled spine occupies (`<glyph> ` + :data:`DURATION_COL`), the
#: width the live status word is padded to; see :func:`running_label`.
_RUNNING_SPINE = cell_len(f"{ICON_SUCCESS} ") + DURATION_COL


#: What a live row with no clock puts in the status column (see
#: ``_status_runs``). Its LENGTH is load-bearing, not just its wording: it is
#: sized to the settled spine — ``<glyph> `` plus :data:`DURATION_COL` — so the
#: status column reserves the same cells before and after the tool returns and
#: the summary beside it is budgeted identically at both ends. A label of any
#: other width makes the row reflow on settling at narrow widths. Any
#: replacement must keep that equality; assert it rather than eyeballing it.
#:
#: Translated, the equality can only be kept from one side: a SHORTER word is
#: padded to the spine by :func:`running_label`, a longer one is a translator
#: constraint (`maxCells` in the context sidecar), and the cap check measures
#: terminal CELLS, not code points, so a CJK word is shed when it does not fit.
def running_label() -> str:
    word = _t_st(_ts.running())
    return " " * max(0, _RUNNING_SPINE - cell_len(word)) + word


#: What a call that has been announced but NOT started puts in the status
#: column (see ``_status_runs``). A state word rather than a clock, because
#: there is no execution to time and the dictation clock it replaces has ended.
#:
#: One cell NARROWER than the settled spine the label above matches, and that
#: is safe for a reason specific to this state: both of its transitions REPLACE
#: the summary instead of re-budgeting one string. Entering it rebuilds the
#: summary from the dictation facts (``mark_queued``), and leaving it — the
#: call finally starting — rebuilds it from the call's arguments
#: (``begin_running``). The equality the label above protects binds only where
#: the summary is the same text on both sides of the width change, which is why
#: a shadow of it here would buy nothing and cost a trailing cell that would
#: push the whole status run one cell off the right edge.
def queued_label() -> str:
    return _t_st(_ts.queued())


def _interrupt_word(token: str) -> str:
    """The interrupted row's word for its stored token (`cut_off` / `interrupted`)."""
    return _t_st(_ts.cut_off() if token == "cut_off" else _ts.interrupted())


#: Minimum summary budget before we drop the expand hint (D8 floor).
_SUMMARY_FLOOR = 16
#: Indent of the expanded output block, aligned under the tool name column at
#: the plain ledger spine. The fold's steps add to it — see
#: :func:`detail_indent`.
OUTPUT_INDENT = 2


def detail_indent(width: int, depth: int = 0) -> int:
    """Cells of left inset a card's DETAIL rows draw at ``width``.

    The drop from the summary row stays one cell at every fold level: the
    details take :data:`OUTPUT_INDENT` at the plain spine and then follow
    :func:`row_indent`'s own steps, so an expanded call's ``action:`` /
    ``target:`` / error rows sit under the row they belong to wherever the
    fold has put it. Leaving them on the fixed ``OUTPUT_INDENT`` painted a
    revealed row at col 6 over its own details at col 4 — the row walking
    right while its content stayed behind, which reads as a different row's.

    Depth 0 is :data:`OUTPUT_INDENT` at EVERY width, including below
    :data:`ROW_INDENT_MIN_WIDTH` where the spine is given up entirely: that
    keeps every plain card's expansion byte-identical to before the fold.
    """
    return OUTPUT_INDENT + (row_indent(width, depth) - row_indent(width, 0))


#: Expanded output is capped: a 20k-line bash dump would otherwise turn the
#: transcript into a scroll trap. The head is kept (it carries the command's
#: framing) and the remainder is announced on a dim marker row.
EXPAND_MAX_LINES = 40
#: The failure REASON's paint budget: sentence CELLS, and the block's ROWS.
#:
#: The per-line crop above is load-bearing for CAPTURED output — a tool's own
#: bytes are unbounded by design (a whole file, a minified payload, a 40 MB
#: stdout) and the expansion is a receipt rather than a log viewer. The reason is
#: bounded differently: the collapsed row DOES carry it, but its status cap
#: (``max(8, width // 3)``) is a fraction of a row the status SHARES with the
#: glyph and the clock, so the sentence is unreachable there at every width and
#: the expansion is its only home.
#:
#: Two bounds, because one cannot do both jobs:
#:
#: - :data:`REASON_MAX_CELLS` (432) is a CONTENT bound, and it is the one that
#:   binds on a normal frame. 432 cells is six rows at the canonical 80-column
#:   measure (72) — over twice the longest failure sentence this codebase builds
#:   (the 201-cell web-search refusal, 3 rows there) — and it does not grow with
#:   the frame, so a pathological single-line payload (an HTTP body echoed back,
#:   a model-authored error) paints the same amount at 200 columns as at 80.
#: - :data:`REASON_MAX_ROWS` (8) is a SHAPE bound on the painted block, and it
#:   is the one that binds on a narrow frame: a cell budget alone would let a
#:   16-column terminal (an 8-cell measure) turn those 432 cells into 54 rows.
#:   Eight is the smallest backstop that still carries the shipped 201-cell
#:   sentence whole down to 40 columns (8 rows at the 32-cell measure); below
#:   the width where the two cross (~62 columns) the tail is announced instead
#:   of painted. Both bounds are on the SENTENCE's rows and cells; a dropped tail
#:   costs one additional dim marker row (~15 cells), so the painted block is at
#:   most one row more than this bound and the marker is never inside the cell
#:   budget it is reporting on.
REASON_MAX_CELLS = 432
REASON_MAX_ROWS = 8
#: The leads of a result line the HARNESS wrote, not the command: the
#: ``[scratch]`` advisories the shell/eval pad audits append to a tool result.
#:
#: They are our prose on a card whose other captured rows are the program's own
#: bytes, which is what earns them the carve-out in :meth:`_append_captured_rows`
#: — wrap instead of per-line crop, warning ink instead of the stdout ``dim``.
#: Both halves are that binding's own argument, measured on the card (design
#: review round 1, D1/D3): the crop left the advisory's remedy past cell 140 at
#: every standard width (only the prologue, or on the refused-name arm only the
#: pad path, was visible), and `dim` is exactly how the command's OWN stdout is
#: painted — ``tool.live.advisory``'s note already records that reading ("never
#: `dim`: on the same card `dim` is how the command's OWN stdout is painted").
#:
#: The leads are the SHIPPED sentences' own openings, not the bare ``[scratch] ``
#: tag: a program's stdout line that merely begins with the tag was claiming
#: wrap and amber it has no provenance for — measured, 60 program lines of
#: ``[scratch] step NN `` + 200 cells made 160 card rows at 80 columns against
#: 43 for the same count of plain 200-cell lines (review round 2, R2-2 /
#: design round 2, D2-r2). Each lead below is a shipped builder's opening —
#: ``builtin._pad_budget_line``'s two arms and
#: ``scratchpad.check_scratchpad_write``'s soft crossing (all ``The pad …``),
#: ``scratchpad.scratchpad_refusal``'s two quoted-name arms, and
#: ``builtin._temp_scratch_line``'s nudge, the one sentence every channel's
#: version of it shares — so a rewrite that moves an opening fails the suite's
#: wrap tests until this list moves with it. A program line that collides with
#: a FULL shipped opening still gets the treatment: a captured row carries no
#: per-line provenance, so this narrowing is the discriminator that can be kept
#: honest (design round 2, D2-r2 records the residual edge).
_HARNESS_ADVISORY_LEADS = (
    "[scratch] The pad ",
    "[scratch] '",
    "[scratch] Your own scratch belongs in ",
    # ``builtin.SELECTION_NOTE_LEAD``: a task/resume receipt's held-back
    # tier/effort reason, whose remedy sat past the crop as the tail of the
    # ``[selection: …]`` line (design review D1, measured at 100/150 columns).
    "  selection not applied: ",
    "  skipped role suggestion ",
)
#: Per-ARGUMENT cap in the expansion. Much tighter than the output cap because
#: a payload argument is unbounded by design — `write` carries a whole file in
#: `content` — and the block exists to answer "what was this call", which a
#: dozen rows settles. A truncated command is the one thing it must never be,
#: and no realistic command reaches this.
INPUT_MAX_LINES = 12
#: Rows the LIVE view spends on a still-running tool's output. Tighter than
#: :data:`EXPAND_MAX_LINES` on purpose: this block is on screen while the
#: transcript underneath it is being scrolled and re-laid-out, so its height
#: is a reflow budget rather than a reading budget, and twenty rows is already
#: a quarter of a standard frame.
#:
#: The TAIL is kept, where the settled block keeps the head — the two answer
#: different questions. A receipt is read from the top ("what did this do");
#: a live view is watched at the bottom ("what is it doing NOW"), and a
#: `seq 10000` whose live view froze on lines 1-40 would be indistinguishable
#: from a hung command, which is the exact anxiety this feature exists to
#: relieve.
LIVE_MAX_LINES = 20
#: Characters of a partial payload the card will look at, counted from the
#: END. bash re-sends its whole accumulated output every 500 ms (a SNAPSHOT,
#: not a delta — see `execute_bash._emit_update`), so a command that has
#: printed 40 MB delivers 40 MB per update and a naive `splitlines()` of it is
#: O(total output) twice a second, forever. Only the tail can survive the line
#: cap anyway, so everything before it is dropped without being parsed and
#: per-update work becomes a constant. Sized well above ``LIVE_MAX_LINES`` ×
#: a wide terminal so the cap is reached by the line count, not by the slice.
LIVE_INGEST_CHARS = 64 * 1024


#: The live block's heading, stating the one thing a half-drawn card must not
#: leave ambiguous. An expanded running card that showed a command and an
#: empty output area is byte-identical to a FINISHED call that printed
#: nothing, and those two frames mean opposite things.
def live_header_running() -> str:
    return f"⋯ {_t_tc(_tc.live_running())}"


#: Appended when nothing has STREAMED to this card yet. "no output" alone is
#: the SETTLED card's answer and means "never will"; this one means "not yet",
#: and the difference is whether the user should keep waiting.
#:
#: It is a statement about the CARD's buffer, not about the tool, and against
#: the real producer that is a narrow window: bash's first 500 ms update is
#: `--- stdout ---\n(empty)\n--- stderr ---\n(empty)`, four non-blank lines,
#: which fills the buffer and lifts this caveat on a command that has printed
#: nothing. Deliberately not special-cased — the card would have to parse one
#: tool's private banner format to tell an empty payload from a full one, and
#: it refuses that everywhere else (see :meth:`set_partial_detail`). The
#: banners are themselves legible as "nothing yet", so the frame stays honest;
#: it is this clause that stops being load-bearing, not the card.
def live_header_pending() -> str:
    return _t_tc(_tc.live_no_output_yet())


#: The one-cell lead on the live memory advisory (see
#: :meth:`ToolCard.set_live_advisory`). Named for its live role, the same glyph
#: :data:`ICON_ATTENTION` puts on a settled row: a glyph rather than colour
#: alone, for the reason the live header carries one — the distinction has to
#: survive a monochrome capture or a colour-blind reader.
LIVE_ADVISORY_GLYPH = ICON_ATTENTION
#: How often a live card repaints, in seconds. ONE timer drives both the
#: duration on the collapsed row and the streaming body, for the reason the
#: subagent panel gives for its own single tick: a repaint scheduled per
#: arriving event turns a chatty producer into a repaint storm, and a card
#: that is dirty is repainted whole on the next tick instead. 1 Hz is the
#: app's existing cadence for "this is still going" (the composing clock ran
#: at exactly this rate before it was folded into this one) and it is a
#: CEILING: bash's own 500 ms emit floor cannot push the card past it.
CLOCK_INTERVAL_S = 1.0
#: The imagegen band's repaint cadence, in milliseconds — the app's animated
#: rate (the working line's own `_FRAME_MS`). A SECOND, scoped timer beside
#: `CLOCK_INTERVAL_S` on purpose: the clock is the 1 Hz "not hung" repaint
#: every live row pays, while this one exists only to move a shimmer band on a
#: live imagegen card that is EXPANDED — the graphic is in the body, so a
#: collapsed row must not pay 30 frames a second to repaint a row with no
#: animation in it (the idle-output cost `animation.py` exists to avoid).
_IMAGE_FRAME_MS = 33
#: Search details are persisted separately from the token-bounded model text.
#: The expansion gets enough of each provider snippet to identify the page,
#: while the source URL remains the path to the complete document.
SEARCH_EXPANDED_SNIPPET_CHARS = 360
#: Last-resort width for a card built before it has been laid out. Content
#: rendered at this width is corrected by the first resize.
FALLBACK_WIDTH = 80

#: Argument names that identify WHAT a tool is acting on, as opposed to the
#: payload it is acting WITH. A summary built from these stays about the
#: subject; one built from ``content`` or ``new_text`` is a preview of a
#: file body squeezed into forty cells, which tells the reader nothing.
IDENTITY_ARGS = frozenset(
    {
        "command",
        "path",
        "file_path",
        "url",
        "pattern",
        "query",
        "name",
        "target",
        "message",
    }
)


def _format_bytes(count: int) -> str:
    """A byte count at a glance: `812 B`, `12.4 KB`, `1.2 MB`.

    One decimal above a kilobyte, because the point of the number is that it
    MOVES — a counter that ticks tells the user the model is still dictating,
    which is the whole reason the composing row exists.
    """
    if count < 1024:
        return f"{count} B"
    if count < 1024 * 1024:
        return f"{count / 1024:.1f} KB"
    return f"{count / (1024 * 1024):.1f} MB"


def parse_duration(value: Any) -> float | None:
    """A trustworthy elapsed time, or ``None`` for malformed producer data.

    Lives beside :func:`format_duration` because every duration that reaches a
    ToolCard from OUTSIDE this process — a persisted ``provider_payload``, a
    child agent's trajectory event — has to pass through here first. Both the
    parent transcript replay and :mod:`subagent_view` call it, so there is one
    definition of what counts as a usable interval rather than a second,
    divergent parser next to the first.

    JSON accepts numbers that Python also treats as booleans, while in-memory
    trajectories can carry NaN or infinities that JSON would reject. None of
    those values, nor a negative interval, describes elapsed wall time; letting
    one reach ToolCard can print nonsense or fail while formatting a replay.
    ``None`` is the degraded answer, and it paints the same blank column a row
    written before durations were persisted paints.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    duration = float(value)
    return duration if math.isfinite(duration) and duration >= 0 else None


def format_duration(seconds: float) -> str:
    """Active processing time: ``9s``, ``41m1s``, ``1h2m``, ``4d5h``.

    Units are dropped once they stop carrying information: past an hour the
    seconds are noise, and a whole minute renders as ``5m`` rather than
    ``5m0s``. Sub-second work renders as ``0s`` rather than vanishing, so a
    finished turn always leaves a mark.

    BOUNDED AT SIX CELLS over the whole domain, which callers rely on. The
    widest strings are ``59m59s``, ``23h59m`` and ``99d23h``; from 100 days it
    is ``100d+``. It used to end at ``{h}h{m}m`` with an unbounded hours field,
    so ``100h30m`` was 7 cells and ``1000h30m`` was 8 — and
    :data:`WorkingBlock._CLOCK_COL` RESERVES cells for this rather than
    measuring them, so a wider string pushed its row over the terminal (review
    round 15).

    The days branch is also the more readable answer at that magnitude, which
    is the reason it is a branch and not a clamp: clipping the number to fit
    would render ``100h40m`` as ``100h4…``, and ``100h4m``, ``100h40m`` and
    ``100h45m`` all collapse to that same string. Prose survives truncation
    because the reader reconstructs it; a duration does not — and this number
    is load-bearing exactly when it is largest, since a phase that has been
    running for days is the "is this stuck" question the clock exists to
    answer (design round 14).
    """
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m{secs}s" if secs else f"{minutes}m"
    if total < 86_400:
        hours, remainder = divmod(total, 3600)
        minutes = remainder // 60
        return f"{hours}h{minutes}m" if minutes else f"{hours}h"
    days, remainder = divmod(total, 86_400)
    if days > 99:
        # The cap, so the width is bounded by CONSTRUCTION and not by how large
        # anyone expected the input to get.
        #
        # It says `100d+` and not `99d+` because the threshold IS 100 days, and
        # a cap has to name the bound it actually fired at. `99d+` was the first
        # spelling and design round 15 caught it: the row shows `99d23h`, then a
        # minute later shows `99d+`, which reads as the duration having got
        # SMALLER. That is the same "the number is now lying to you" failure as
        # the clipped `100h4…` this branch exists to avoid, arriving at exactly
        # the magnitude the clock matters most.
        return "100d+"
    hours = remainder // 3600
    return f"{days}d{hours}h" if hours else f"{days}d"


def format_clock(seconds: float) -> str:
    """A tool call's elapsed time in the LEDGER's grammar: ``<0.1s``, ``4.2s``, ``13s``.

    Sub-second precision where it distinguishes tools, whole seconds once the
    number is big enough to be a wait rather than a measurement, and
    :func:`format_duration`'s own grammar past a minute — a composing row says
    ``1m57s``, and ``117s`` two seconds later on the same row is the app
    disagreeing with itself about how it writes a duration.

    THE ONE SPELLING OF A ROW-SIZED DURATION. A tool row's status column, a
    fold bar's right-aligned clock and the By-response foot's ``· {time}`` all
    end up in the same visual column, so a bar budgeted with
    ``format_duration``'s floored whole seconds read ``0s`` beside its own
    member rows' ``0.1s``, and a 12.95 s turn foot read ``12s`` where its bar
    said ``13s``. Callers that align the value (``DURATION_COL``) round with
    this, never with a second grammar beside it.
    """
    if seconds < 0.05:
        # `<0.1s`, never `0.0s`. Rounding a genuinely fast tool to `0.0s`
        # reprints the exact string the fabricated-duration bug produced, which
        # is why the missing-duration report came back against a tool that had
        # simply returned at once — the reader cannot tell a real sub-50 ms call
        # from a row whose duration was lost. Reads as "too fast to measure",
        # and is exactly DURATION_COL wide so the column still holds.
        return "<0.1s"
    # ROUND BEFORE CHOOSING THE BRANCH. The old order let 9.96 print `10.0s`
    # (one cell wider than `10s`, beside rows that said `10s`) and 59.6 print
    # `60s` where `format_duration(60)` is `1m` — the app disagreeing with
    # itself at each boundary it just crossed.
    tenths = round(seconds, 1)
    if tenths < 10:
        return f"{tenths:.1f}s"
    whole = round(seconds)
    if whole < 60:
        return f"{whole}s"
    return format_duration(whole)


def monotonic_from_epoch(epoch: float, *, clock: Callable[[], float] = time.monotonic) -> float:
    """A monotonic instant whose age is ``now - epoch``, for a threaded clock.

    The one conversion from the wall-clock stamps that travel on events
    (``ToolExecutionStartEvent.started_at_epoch``, the session's folded
    ``activity_phase_started_at``) into the clocks the widgets tick on. It is
    one function because both widgets that seed a counter from a producer's
    instant — ``ToolCard`` and ``WorkingBlock`` — must divide, negate and clamp
    it identically; the status band's ``seed_duration`` applies the same rule
    to the turn's own start instant, and keeps its own spelling because it
    takes an injectable ``now_epoch`` this helper has no use for.

    Conversion is AGE-ONLY and happens ONCE. Everything that ticks afterwards
    counts on ``clock()``, so a system-clock adjustment, a DST jump or a
    laptop resuming from sleep after the seed cannot move a counter that is
    already running: only the interval that had already elapsed is taken from
    wall time. The clamp matters for the same reason — an epoch in the future
    (a peer's clock ahead of ours, a stamp written by a machine whose clock
    was later corrected) means "age unknown, treat as new" rather than a
    negative elapsed time that would render as a nonsense duration.

    THE PHONE HAS A SECOND COPY OF THIS RULE, deliberately:
    ``mobile/projection.py``'s own ``monotonic_from_epoch``, because that module
    is imported by the phone daemon and by an owned session's runtime, and this
    one lives in a Textual widget module they must not pull in to divide one
    number. Anything changed here has to change there — and
    ``tests/unit/mobile/test_projection.py``
    (``test_the_phone_epoch_conversion_matches_the_tui_widgets``) pins the two
    equal across a frozen table, including the future-epoch clamp, so a
    divergence fails rather than shipping.
    """
    return clock() - max(0.0, time.time() - epoch)


def truncate_cells(text: str, width: int, ellipsis: str = "…") -> str:
    """Truncate ``text`` to at most ``width`` cells (one width model).

    Measurement and slicing both go through ``rich.cells.cell_len``; mixing
    ``len()`` with cell width is a crash class the history documents.
    """
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    if width <= cell_len(ellipsis):
        return ellipsis[:width]
    out: list[str] = []
    used = 0
    target = width - cell_len(ellipsis)
    for char in text:
        w = cell_len(char)
        if used + w > target:
            break
        out.append(char)
        used += w
    # `rstrip()` so the cut never lands as "word …". Without it the same message
    # truncates in two different typographic styles depending on the terminal
    # width — tight at one width, with a stray space at the next — which is most
    # visible on the error row, whose whole job is to read cleanly beside the
    # outcome glyph. Every caller benefits (band model label, picker
    # descriptions, tool arguments), and the result is never WIDER than before.
    # Close any bidi isolate the cut left open (an Urdu status word projected by
    # `_t_st`) BEFORE the ellipsis, so the rest of the row is not laid out
    # inside it. Text without isolates is untouched.
    head = "".join(out).rstrip()
    depth = sum(head.count(c) for c in "\u2066\u2067\u2068") - head.count("\u2069")
    return head + "\u2069" * max(0, depth) + ellipsis


def compact_path(text: str) -> str:
    """Shrink an absolute path against the cwd, then the home directory.

    Only whole-token absolute paths are rewritten: a sentence that merely
    mentions a slash keeps its exact wording. Deep absolute paths otherwise
    consume the entire summary budget and the informative tail — the file
    actually being touched — is the part that gets ellipsized away.
    """
    if not text.startswith("/") or " " in text:
        return text
    try:
        cwd = os.getcwd()
    except OSError:  # cwd deleted underneath us: fall back to the raw path
        cwd = ""
    if cwd and cwd != "/" and text.startswith(cwd + "/"):
        return text[len(cwd) + 1 :]
    home = os.path.expanduser("~")
    if home and home != "/" and text.startswith(home + "/"):
        return "~/" + text[len(home) + 1 :]
    return text


def _scalar_text(value: object) -> str:
    """One argument value flattened to a single compact line ("" if unusable)."""
    if isinstance(value, str):
        return compact_path(value.strip()).replace("\n", " ").strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def _send_summary(args: dict[str, object]) -> str:
    """The send row: HOW it lands, WHO gets it, then a preview of the body.

    The delivery-mode marker LEADS, and that ordering is the whole point. The
    row builder truncates the composed summary from the right as one string, so
    whatever sits rightmost dies first — with the marker after the target, three
    cards with the same peer and three different delivery promises painted
    byte-identical rows at ordinary widths (measured: a 37-cell conversation
    name collides at 62 columns, a 26-cell ULID session id at 52). One of those
    rows woke a peer and one did not, and the reader could not tell.

    This is the same fix ``_describe_wake_approval`` already landed for the same
    class of defect ("the BOUND leads the interval… a wake firing eight times
    and one that never stops painted the same text at three widths"): put the
    DISCRIMINATOR ahead of the free-text identity, so the field that separates
    two rows is the one that survives.

    The message preview carries no cap of its own. The row's own
    ``truncate_cells`` already sheds it to the available budget; an extra
    40-cell bound only left a third of the line empty at 100+ columns while
    protecting nothing — the marker survives either way because it now leads.
    """
    # Both labels come from the tool's own helpers so the card and the approval
    # prompt can never disagree about WHICH peer or WHICH delivery mode a call
    # names — two copies of that precedence would drift the first time a mode is
    # added. Imported in-function: this widget module must not pull the tool
    # module in at import time.
    from local_operator.tools.builtin import peer_send_target_label

    # `who` may be a raw conversation substring, i.e. model-controlled text; it
    # goes through the same scalar flattening every other summary field does.
    who = _scalar_text(peer_send_target_label(args)) or "?"
    model = _scalar_text(args.get("model"))
    if model:
        # A model switch carries no delivery mode — `wake` would claim a turn
        # was started — so the leading marker names the act instead. Once the
        # call settles the marker becomes the OUTCOME (`_switch_outcome_summary`).
        return " · ".join((_model_marker(), who, f"→ {model}"))
    mode = _send_mode_word(args)
    message = _scalar_text(args.get("message"))
    parts = [part for part in (mode, who, message) if part]
    return " · ".join(parts)


#: The collapsed-row word for each settled model-switch outcome (design round 1,
#: D6). Without it `switched`, `already on` and an `accepted` switch that can
#: still fail all painted the same `✓` row, and only the expansion told them
#: apart. Keyed by the tool result's ``details["outcome"]``.
#: A function rather than the old constant dict so the words follow a live
#: language change; the dict KEYS are ``details["outcome"]`` tokens, not copy.
def switch_outcome_words() -> dict[str, str]:
    return {
        "switched": _t_st(_ts.switch_switched()),
        "unchanged": _t_st(_ts.switch_unchanged()),
        "pending": _t_st(_ts.switch_pending()),
        "partial": _t_st(_ts.switch_partial()),
    }


#: The collapsed-row word for a settled send whose delivery is honest but not
#: whole (design note A.4's ``details.delivery.state``).
#:
#: ``delivered`` and ``failed`` are deliberately absent. A delivered send keeps
#: the mode marker that says HOW it was asked for (``wake`` vs ``quiet``) --
#: replacing it with ``delivered`` would trade the sender's own instruction for a
#: word the row already implies -- and ``failed`` rides the existing error arm,
#: whose reason line is the failure itself.
#:
#: Both words LEAD, replacing the mode marker, for the reason ``_send_summary``
#: documents at length: the row builder truncates from the right, so the
#: discriminator has to be the first thing painted or a 37-cell conversation name
#: buries it. ``wake unconfirmed`` rather than a bare ``unconfirmed`` on the
#: mailbox arm because that is the fact that failed: the message is in the
#: mailbox and the WAKE is what did not answer.
#:
#: Keyed for the same live-language reason as :func:`switch_outcome_words`. The
#: desktop row ships the same two words as ``ui.chat.trace.send.delivery.
#: {mailbox,unconfirmed}.word`` (local-operator-ui); the context sidecar points
#: translators at them so one state reads the same on both surfaces. The
#: model-facing copies in ``tools/builtin.py`` stay English by design.
def delivery_outcome_words() -> dict[str, str]:
    return {
        "mailbox": _t_st(_ts.send_wake_unconfirmed()),
        # ``delivery unconfirmed``, not a bare ``unconfirmed`` (design round 1,
        # D2 = UX round 1, U3): the residual sits beside the mailbox row and
        # differs from it by one glyph and one dropped word, so the word has to
        # say WHAT is unconfirmed -- the delivery, not the wake. It is also the
        # word the desktop row and the model-facing copy already use.
        "unconfirmed": _t_st(_ts.send_delivery_unconfirmed()),
    }


#: The constant word a FAILED send's status cap leads with (design round 1, D3).
#: ``failed`` is deliberately NOT in the table above: there the word REPLACES the
#: mode marker, which would put the state in the summary slot while the cap went
#: on restating the target. On a failed row the cap is where the outcome belongs
#: (the ``interrupted`` precedent), and this word is the same one the desktop row
#: paints, so one state reads the same on both surfaces.
#: Desktop twin: ``ui.chat.trace.send.delivery.failed.word``.
def send_not_delivered_word() -> str:
    return _t_st(_ts.send_not_delivered())


#: The prefix a SEND's result line opens with, which is what makes it eligible to
#: be the expanded body's claimed lead (UX round 1, U1). A flag alone is not
#: enough here either: ``details.delivery.state`` says the RESULT is not whole,
#: while this says THIS LINE is the receipt.
_SEND_RECEIPT_LEAD = "→ "


def _delivery_outcome_summary(summary: str, args: dict[str, object], details: object) -> str:
    """Replace the send row's mode marker with its delivery word, when it has one.

    Read from ``details.delivery.state``, never sniffed from the result text: the
    renderers' one rule is that state comes from structured details, and the
    prose is model-facing copy the card must not parse. An absent or unknown
    state keeps the argument summary unchanged, which is what a card rebuilt from
    an older payload gets.
    """
    if not isinstance(details, Mapping):
        return summary
    if details.get("duplicate_suppressed") is True:
        # Requested mode is not current execution: reuse performed no new act.
        # Put the discriminator first so right-truncation cannot hide it.
        # The marker is the LOCALIZED word `_send_summary` built the prefix
        # with, in this same call and language, so the strip below is exact.
        marker = _send_mode_word(args)
        prefix = f"{marker} · "
        rest = summary[len(prefix) :] if summary.startswith(prefix) else summary
        reused, no_wake = _t_st(_ts.send_receipt_reused()), _t_st(_ts.send_no_new_wake())
        return f"{reused} · {no_wake} · {rest}"
    delivery = details.get("delivery")
    state = delivery.get("state") if isinstance(delivery, Mapping) else None
    word = delivery_outcome_words().get(state) if isinstance(state, str) else None
    if not word:
        return summary
    #: The legacy top-level flag, which is the REQUEST (see the nested payload's
    #: own ``wake`` key for the status): it is what tells a quiet send from a
    #: wake send, and it is the only place that fact lives on this result.
    wake_requested = bool(details.get("wake"))
    marker = _send_mode_word(args)
    prefix = f"{marker} · "
    if not marker or not summary.startswith(prefix):
        return summary
    rest = summary[len(prefix) :]
    # A QUIET send keeps its mode marker (design round 1, N2). ``wake
    # unconfirmed`` carries the mode inside the word -- the wake is the thing that
    # did not answer -- but the residual's word says only that the DELIVERY is
    # unproven, and for a send that asked for no turn at all that is the fact the
    # operator has to see before deciding whether to wake it: the message may sit
    # in a mailbox nobody will read. Painting ``quiet`` first and then the state
    # costs one short word in front of the discriminator the truncation rule
    # protects, and only on this arm.
    if state == "unconfirmed" and not wake_requested:
        return f"{marker} · {word} · {rest}"
    return f"{word} · {rest}"


def _failed_reason_text(word: str, cause: str) -> str:
    """``<word>: <cause>`` through the keyed pattern, so a locale owns its joiner.

    zh-CN, for one, writes a full-width colon (``：``) with no space; a
    hard-coded ``": "`` could not carry that. ``word`` arrives painted (Urdu
    isolates included), so its controls are stripped before it nests; the
    outer paint re-wraps the whole line.
    """
    return _t_x(_tx.send_failed_reason(word=strip_display_controls(word), cause=cause))


def _cap_failed_reason(word: str, cause: str, room: int) -> str:
    """``<word>: <cause>`` inside ``room`` cells, the word never cut mid-string.

    Composed from its PARTS rather than split back out of the painted string:
    the joiner is localized (``tui.tool_card.extra.send.failed_reason``), so
    partitioning on an English ``": "`` found no separator in a locale that
    writes ``：`` and truncated the word itself. The room is spent on the word
    first; the pattern's own overhead is measured with an empty cause, so it
    holds whatever joiner the locale chose. Too narrow even for the word means
    the ordinary truncation (a cap of 8 cells cannot hold a 13-cell constant),
    which is the only case where the discriminator still loses.
    """
    full = _failed_reason_text(word, cause)
    if cell_len(full) <= room:
        return full
    if cell_len(word) >= room:
        return truncate_cells(word, room)
    budget = room - cell_len(_failed_reason_text(word, ""))
    if budget < 2:
        return word
    return _failed_reason_text(word, truncate_cells(cause, budget))


def _failed_delivery_reason(details: object) -> str:
    """The cause clause a FAILED send's row prints, or ``""``.

    Read from ``details.delivery`` rather than sniffed out of the result text --
    the same rule the summary word follows -- and only for the ``failed`` state:
    an amber row's cause is already in the receipt line the expansion promotes.
    """
    if not isinstance(details, Mapping):
        return ""
    delivery = details.get("delivery")
    if not isinstance(delivery, Mapping) or delivery.get("state") != "failed":
        return ""
    reason = delivery.get("reason")
    return reason if isinstance(reason, str) else ""


def _send_outcome_codes(summary: str, args: dict[str, object], details: object) -> tuple[str, str]:
    """The STABLE tokens of the outcome word a send row's summary leads with.

    ``(delivery_state, switch_outcome)`` -- ``details`` tokens such as
    ``"mailbox"`` or ``"partial"``, or ``""`` when that arm put no word on the
    row. The paint-time readers (the no-double-word guard and the amber word run)
    classify the row by THESE, never by matching the summary against the active
    language's words: the summary may have been composed in another language, and
    a localized word is copy, not a value to parse (review round 1, R1).

    "Put a word on the row" is decided by running the very composers that build
    the summary and seeing whether they changed it, so the eligibility rules
    (the ``model · `` marker, the mode-marker prefix, duplicate suppression) live
    in one place and cannot drift from this classifier. Both sides of each
    comparison are built in the same call, in the same language.
    """
    if not isinstance(details, Mapping):
        return "", ""
    switched = _switch_outcome_summary(summary, details)
    outcome = details.get("outcome")
    switch_code = outcome if switched != summary and isinstance(outcome, str) else ""
    if details.get("duplicate_suppressed") is True:
        return "", switch_code
    delivery = details.get("delivery")
    state = delivery.get("state") if isinstance(delivery, Mapping) else None
    applied = _delivery_outcome_summary(switched, args, details) != switched
    return (state if applied and isinstance(state, str) else ""), switch_code


def _delivery_word_run(summary: str, *, word: str, marker: str) -> tuple[str, str, str]:
    """Split a settled send summary into its delivery word and the rest.

    The word is the state's carrier on the collapsed row, and it was painted in
    the summary's own ``dim`` token -- measured 4.18:1 on the dark card and
    3.46:1 on the light theme's surface, both under the 4.5:1 text floor, while
    the failed row's word gets its own role ink (design round 1, D4). Returning
    the word as its own run is what lets the caller paint it in the partial pair
    the amber glyph already uses (8.64:1 / 6.06:1) instead of minting a colour of
    its own. An empty first element means "paint the whole summary as one run",
    which is every other tool and every send whose state carries no word.
    """
    # ``word`` is THIS row's word, chosen by the caller from the row's stored
    # delivery-state token (``""`` = not a partial send, one run), in the same
    # language the summary was composed in -- so locating it is splitting text
    # this module built, never guessing which language's word it is (R1).
    if not word:
        return "", "", summary
    prefix = f"{word} · "
    if summary.startswith(prefix):
        return "", prefix, summary[len(prefix) :]
    # The PREFIXED form: the mode marker leads and the state word follows it
    # (design round 1, N2), so the word is the middle run. The marker is THIS
    # row's, asked of the same function that built the summary -- the first
    # version enumerated ``quiet`` and therefore missed the ``now`` marker a
    # steer with ``wake=false`` carries, which painted the word in the summary's
    # ink AND the ``Partial`` fallback beside it (agent review round 2, MINOR-1).
    marker_prefix = f"{marker} · {prefix}" if marker else ""
    if marker_prefix and summary.startswith(marker_prefix):
        return f"{marker} · ", prefix, summary[len(marker_prefix) :]
    return "", "", summary


def _switch_outcome_summary(summary: str, details: object) -> str:
    """The settled switch row: the outcome word replaces the ``model`` marker.

    Same position, same reason the marker leads: the row sheds from the right,
    so the discriminator must be the first thing painted. An unknown or absent
    outcome keeps the argument summary unchanged.
    """
    outcome = details.get("outcome") if isinstance(details, Mapping) else None
    word = switch_outcome_words().get(outcome) if isinstance(outcome, str) else None
    # The marker is the localized word `_send_summary` led with, built in the
    # same call and language as ``summary`` -- splitting text this module made.
    marker = f"{_model_marker()} · "
    if not word or not summary.startswith(marker):
        return summary
    return f"{word} · {summary[len(marker) :]}"


def _summary_from_args(tool_name: str, args: dict[str, object]) -> str:
    """One-line summary of WHAT the tool is acting on.

    Identity arguments win over payload arguments. A ``write`` call carries
    both ``path`` and ``content``; joining the first two scalars in argument
    order buries the filename under the first sixty characters of the file
    being written, which is the one thing the row is for. When no argument
    is recognisably an identity — an unknown or MCP-provided tool — the
    generic first-two-scalars scan still applies, in argument order.
    """
    if tool_name == "send":
        # A dedicated branch rather than the identity scan: the generic path
        # would join target + message and lose the delivery-mode marker, the
        # one word that says whether the peer was woken, steered, or quietly
        # mailboxed.
        return _send_summary(args) or tool_name
    if tool_name == "sessions":
        # A dedicated branch for the same class as ``send``: the generic scan
        # keeps only the first two identity scalars, which for these calls is
        # the target — so a `stop` and a `peek` on one session painted
        # byte-identical rows and the OP, the discriminator, was never drawn
        # at all. The words live in `harness/rows.py` because the phone draws
        # the same decision for the same call (`mobile/projection.py` calls
        # the same function), and one implementation cannot drift; imported
        # at the call like this package's other `harness/rows.py` helpers.
        from local_operator.harness.rows import sessions_row_summary

        return sessions_row_summary(args) or tool_name
    if tool_name == "bridge":
        # The generic scan painted ``bcv_b0044d… 3`` — an opaque conversation id
        # and a stray ``limit`` — for every Team Bridge call. The tokens come
        # from `harness/rows.py::bridge_row` and the words from
        # `harness/bridge_copy.py`, the same pair the phone projection calls,
        # so the two surfaces cannot drift. At call start there are no
        # details: the running verb ("Posting in"), re-derived from the
        # details in `_absorb_result` once the call settles.
        return _bridge_summary(args, None) or tool_name
    parts = [
        text
        for key, value in args.items()
        if key in IDENTITY_ARGS and (text := _scalar_text(value))
    ]
    if not parts:
        parts = [text for value in args.values() if (text := _scalar_text(value))]
    return " ".join(parts[:2]) or tool_name


def _bridge_summary(
    args: Mapping[str, object], details: Mapping[str, Any] | None, *, failed: bool = False
) -> str:
    """The bridge row's summary: ``<verb> <target> · <preview>``.

    The VERB rides the summary rather than the name column: the column is a
    fixed 8-cell ledger spine that says ``bridge`` like every other tool, and
    the verb is what separates a post from a read from a refusal. The outcome
    word is not here — it belongs to the status cap (``_bridge_outcome``).
    """
    from local_operator.harness.bridge_copy import render_bridge_row
    from local_operator.harness.rows import bridge_row

    row = bridge_row(args, details)
    in_thread = bool(_scalar_text(args.get("thread_root_id")))
    verb, summary, _word = render_bridge_row(
        row, running=details is None, in_thread=in_thread, failed=failed
    )
    return f"{verb} {summary}".strip() if summary else verb


def _argument_text(value: object) -> str:
    """One argument value as the expansion should print it.

    Unlike :func:`_scalar_text` this keeps NEWLINES — a heredoc or a multi-line
    patch is the shape of the thing being reported, and flattening it to one
    line is what made the collapsed row unable to carry it in the first place.
    Structured values are JSON so they are at least readable and unambiguous;
    ``default=str`` because an argument dict reaching here has already been
    through the provider and may hold anything.
    """
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)


def clean_intent(intent: str | None) -> str | None:
    """A model-supplied intent, safe to paint, or ``None``.

    The harness sanitises and bounds this before it reaches the event, so this
    is a boundary re-check rather than the primary defence: the TUI also runs
    against embedders and replayed transcripts that construct cards directly,
    and an escape sequence in a string painted on every frame clears the
    terminal (the same hazard ``tool_name`` is guarded against below).

    An empty or whitespace-only intent collapses to ``None`` so callers can
    write ``intent or <fallback>`` and get the fallback rather than a blank row.

    CASE and a trailing period are normalised because this string shares a row
    with app-authored labels. The prompt asks the model for sentence case, and
    every other micro-label in this app is lowercase (`interrupted`,
    `context compacted`, `never sent`, `thinking`), so an unnormalised intent
    made the one row that alternates between the two look like two different
    components from one frame to the next. Only an ordinary capitalised word is
    lowered — `MCP`, `SQL` and `README.md` keep their shape.
    """
    if not intent:
        return None
    cleaned = _strip_control_sequences(" ".join(intent.split())).rstrip(".")
    head, _, rest = cleaned.partition(" ")
    if head[:1].isupper() and head[1:].islower():
        cleaned = head.lower() + (" " + rest if rest else "")
    return cleaned or None


def _diff_counts(details: dict[str, Any] | None) -> tuple[int, int]:
    """``(added, removed)`` line counts from a tool result's ``details``.

    Unknown, malformed, or negative counts collapse to zero so the renderer
    can stay honest: a card only ever shows a counter it was actually told.
    ``bool`` is excluded explicitly — it is an ``int`` subclass in Python and
    ``details={"added": True}`` must not print ``+1``.
    """
    if not isinstance(details, Mapping):
        return (0, 0)

    def _count(value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            return 0
        return value if value > 0 else 0

    return (_count(details.get("added")), _count(details.get("removed")))


def _search_result_output(details: dict[str, Any] | None) -> list[str]:
    """Structured web-search rows: provider, page name, URL, and short snippet."""
    return [row.text for row in _search_result_rows(details)]


def _search_result_rows(details: dict[str, Any] | None) -> list[_HeaderRow]:
    """:func:`_search_result_output`'s rows, each tagged with its kind.

    ``provider``/``sources`` are the two metadata rows the body painter dims;
    every other row is ``""`` and keeps the painter's value-shaped rules (a URL,
    a numbered title, a snippet), none of which read localized words.
    """
    if not isinstance(details, Mapping):
        return []
    sources = details.get("sources")
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)) or not sources:
        return []

    provider = _strip_control_sequences(str(details.get("provider") or "search"))
    auth_mode = _strip_control_sequences(str(details.get("auth_mode") or ""))
    provider_row = _t_x(
        _tx.search_provider_auth(provider=provider, auth_mode=auth_mode)
        if auth_mode
        else _tx.search_provider(provider=provider)
    )
    rows = [
        _HeaderRow("provider", provider_row),
        _HeaderRow("sources", _t_x(_tx.search_sources())),
    ]
    lines: list[str] = []
    for index, source in enumerate(sources, start=1):
        if not isinstance(source, Mapping):
            continue
        title = _strip_control_sequences(
            " ".join(str(source.get("title") or _t_x(_tx.search_untitled())).split())
        )
        url = _strip_control_sequences(" ".join(str(source.get("url") or "").split()))
        snippet = _strip_control_sequences(" ".join(str(source.get("snippet") or "").split()))
        lines.append(f"{index}. {title}")
        if url:
            lines.append(f"   {url}")
        if snippet:
            if len(snippet) > SEARCH_EXPANDED_SNIPPET_CHARS:
                snippet = snippet[: SEARCH_EXPANDED_SNIPPET_CHARS - 1].rstrip() + "…"
            lines.append(f"   {snippet}")
    lines.append(_t(_x.tool_card_search_fetch_hint()))
    return rows + [_HeaderRow("", line) for line in lines]


def _is_fetch_details(tool_name: str, details: dict[str, Any] | None) -> bool:
    """Whether this result is a web fetch (the tool, or a ``read <url>`` sugar).

    ``read`` serves both files and URLs, so the tool name alone cannot tell them
    apart. A fetch's details carry ``render_method`` and ``final_url`` (a file
    read carries neither), so the presence of those keys is what selects the
    fetch card without a fragile name check on every ``read``.

    A TERMINAL fetch failure carries neither of those keys — no response ever
    arrived, so there is no final URL and nothing was rendered — and it used to
    fall through to the generic output body. That made one tool's two failure
    shapes read as two different tools, the stall one indistinguishable from a
    bash error (design review round 1, D5). ``failure_kind`` is the key BOTH
    shapes carry, so it keys the fetch treatment as well. A file read never has
    it: nothing in the read path classifies a failure.
    """
    if tool_name == "web_fetch":
        return True
    if tool_name != "read" or not isinstance(details, Mapping):
        return False
    if "render_method" in details and "final_url" in details:
        return True
    return isinstance(details.get("failure_kind"), str)


def _fetch_result_output(details: dict[str, Any] | None) -> list[str]:
    """The fetch card's header rows as text; see :func:`_fetch_result_rows`."""
    return [row.text for row in _fetch_result_rows(details)]


def _fetch_result_rows(details: dict[str, Any] | None) -> list[_HeaderRow]:
    """Structured web-fetch rows: the request/final URL, status, and render meta.

    Rendered from ``details`` (which never reaches the provider) rather than the
    model-facing preview, so the card can always show the final URL, status,
    content-type, render method, byte/line counts, cache state, and — when the
    render looked sparse — a one-line nudge toward ``browser``. The preview body
    itself is appended by the body painter from the result text; this helper owns
    only the header rows, mirroring ``_search_result_output``'s split of duties.

    Two round-1 refinements live here. The attempt count rides the ``Rendered:``
    row (D1): §3.6 promises the reader can see that a fetch took more than one
    try, and the header meta line that carries it model-side is stripped from the
    card, so without this the successful-on-escalation fetch was
    character-for-character a one-attempt success. And the byte count is dropped
    for the ``blocked`` class (DN2): the number describes the discarded challenge
    page, which the card deliberately never shows, while the line count beside it
    describes the statement that replaced it — two subjects on one row, with the
    subject the reader cannot check winning.
    """
    if not isinstance(details, Mapping):
        return []
    url = _strip_control_sequences(str(details.get("url") or ""))
    final = _strip_control_sequences(str(details.get("final_url") or url))
    if not url and not final:
        return []
    status = details.get("status")
    ctype = _strip_control_sequences(str(details.get("content_type") or ""))
    method = _strip_control_sequences(str(details.get("render_method") or ""))
    cache = _strip_control_sequences(str(details.get("cache") or "miss"))
    lines_n = details.get("lines")
    byte_n = details.get("bytes")

    meta = " · ".join(
        part
        for part in (
            f"{status}" if status is not None else "",
            ctype,
            _t_tc(_tc.fetch_cache(state=cache)),
        )
        if part
    )
    records = [_t_tc_record(_tc.fetch_fetched(url=url))]
    if final and final != url:
        records.append(_t_tc_record(_tc.fetch_final(url=final)))
    fetched = "  ".join(record.text for record in records)
    url_spans: list[tuple[int, int]] = []
    offset = 0
    for record in records:
        start = offset
        for part, owner in record.parts:
            end = start + len(part)
            if owner == "url" and part.startswith(("http://", "https://")):
                url_spans.append((start, end))
            start = end
        # Advance by rendered text even for a fallback with no parts.
        offset += len(record.text) + 2
    if meta:
        fetched += f"  ·  {meta}"
    rows: list[_HeaderRow] = []
    # F1: a non-2xx leads with a prominent error row (painted in the danger
    # treatment by the body painter) so a block/error page is visually distinct
    # from successful content — the card equivalent of the tool result's
    # is_error flag. The ``http_error`` boolean is authoritative; fall back to
    # the status int for older cached shapes without the flag.
    http_error = details.get("http_error")
    if http_error is None and isinstance(status, int):
        http_error = not (200 <= status < 300)
    if http_error and isinstance(status, int):
        reason = _HTTP_REASONS.get(status, "Error")
        # A CONFIRMED bot-block carries the classified sentence — the same one
        # the model-facing lead uses — so the card does not print two wordings of
        # one fact with the vendor-less one winning on the surface the user reads
        # (design review round 1, D2). An UNSIGNED refusal keeps the generic copy,
        # which is right as it stands: it claims nothing we did not detect.
        vendor = details.get("block_vendor")
        if details.get("failure_kind") == "blocked" and vendor:
            clause = block_lead(str(vendor))
            rows.append(
                _HeaderRow(
                    "",
                    _t(_x.tool_card_http_blocked(status=str(status), reason=reason, clause=clause)),
                )
            )
        else:
            rows.append(
                _HeaderRow("", _t(_x.tool_card_http_error_page(status=str(status), reason=reason)))
            )
    rows.append(_HeaderRow("fetched", fetched, url_spans=tuple(url_spans)))

    # D1/D7: ``Rendered: markdownify · 2 attempts (default, browser-profile) ·
    # 800 lines · 51.8 KB``. The escalation that WON is the case a reader most
    # needs to see — it is the reason a slow fetch succeeded — and it was exactly
    # the case that looked character-for-character like an ordinary one, because
    # the meta line carrying the count model-side is stripped from the card. It
    # rides this row rather than a new one: §5.4's "no new card row" decision
    # stands, and this row has the room that ``Fetched:`` does not.
    #
    # It is placed directly after the method, BEFORE the line/byte counts. D7
    # caught the original order appending it last, which made the fact §3.6
    # promises visible the FIRST thing clipped at the standard 80 columns:
    # ``… · 800 lines · 51.8 KB · 2 attempts (default, brow…``. Leading with the
    # identity means only a byte count can ever be dropped, and the escalation
    # survives every width the card is read at.
    #
    # D12 (round 3): the summary is EVIDENCE ABOUT A RENDER, so it may only ride a
    # row that has a render field of its own — the method, the line count, the
    # byte count. A terminal no-response card (the silent-block stall this PR
    # exists for) has none of them: nothing was rendered and no response ever
    # arrived, so the summary alone was painting ``Rendered: 2 attempts (default,
    # browser-profile)`` — a false claim, in the card's own words for what was
    # produced, duplicating the ``(N attempts: …)`` clause one row up in the ⚠
    # lead, and landing wholly in ``dim`` because a clause at the start of a row
    # is not what :func:`_split_attempt_clause` matches. Gating the summary on the
    # row's own fields drops that row and leaves D7's ordering untouched: on a
    # response-bearing card the escalation still leads the row it rides, so it is
    # still the last thing clipped.
    #
    # Bound to locals so the narrowing holds for the type checker, the row's own
    # fields read as one decision, and ``summary`` can be gated on them.
    attempts_n = details.get("attempts")
    profiles_n = details.get("profiles")
    summary = _attempt_count_text(
        attempts_n if isinstance(attempts_n, int) else 1,
        profiles_n if isinstance(profiles_n, list) else (),
    )
    own_bits = (
        method,
        (
            _t_x(_tx.fetch_lines(count=lines_n, shown=str(lines_n)))
            if isinstance(lines_n, int)
            else ""
        ),
        # D2: humanise (KB/MB) so the structured row agrees with the binary
        # notice body two lines below, which already prints e.g. "2.4 MB".
        # Suppressed for a replaced body: see the docstring (DN2).
        (
            _humanize_bytes(byte_n)
            if isinstance(byte_n, int) and details.get("failure_kind") != "blocked"
            else ""
        ),
    )
    render_bits = " · ".join(
        part
        for part in (
            own_bits[0],
            summary if any(own_bits) else "",
            own_bits[1],
            own_bits[2],
        )
        if part
    )
    if render_bits:
        # The attempt count rides along as the row's signal run: the painter
        # inks it by this value instead of re-finding an English ``N attempts``.
        rendered = _t(_x.tool_card_rendered_row(bits=render_bits))
        signal = summary if summary and any(own_bits) else ""
        rows.append(_HeaderRow("rendered", rendered, signal))
    if details.get("low_quality"):
        rows.append(_HeaderRow("", _t(_x.tool_card_low_quality_hint())))
    return rows


def _attempt_count_text(attempts: int, profiles: Sequence[str]) -> str:
    """The card's localized twin of :func:`~local_operator.web_fetch.failure.attempt_summary`.

    Same rules -- nothing for a single attempt, the identity sequence only when
    it changed (``attempt_profile_labels`` owns that collapse) -- but the count
    is an ICU plural in the active language. The English sentence stays the
    model-facing copy in ``failure.py``; this is only what the card paints.
    """
    if attempts <= 1:
        return ""
    labels = attempt_profile_labels(profiles)
    if labels:
        return _t_x(
            _tx.fetch_attempts_profiles(
                count=attempts, shown=str(attempts), profiles=", ".join(labels)
            )
        )
    return _t_x(_tx.fetch_attempts(count=attempts, shown=str(attempts)))


#: Short reason phrases for the statuses a fetch card most often shows, kept in
#: sync with ``web_fetch/tool.py::_STATUS_REASONS`` so the card's error row reads
#: the same as the model-facing lead. A code not listed falls back to "Error".
_HTTP_REASONS: dict[int, str] = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    408: "Request Timeout",
    410: "Gone",
    429: "Too Many Requests",
    451: "Unavailable For Legal Reasons",
    500: "Internal Server Error",
    502: "Bad Gateway",
    503: "Service Unavailable",
    504: "Gateway Timeout",
}

#: Matches the model-facing preview header's lead line for BOTH the 2xx compact
#: form (``[200] https://…``) and the non-2xx warning form
#: (``⚠ HTTP 403 Forbidden — … https://…``), built by
#: ``web_fetch/tool.py::_header_line``. Used to strip that block from the CARD
#: body since the structured rows carry it (D1).
_FETCH_HEADER_LEAD_RE = re.compile(r"^(?:\[(?:HTTP )?\d{3}\] \S|⚠ HTTP \d{3}\b)")
#: The header's metadata line: ``method · ctype · cache …`` (a ``·``-joined meta
#: line). Recognised structurally so a change to the field set does not silently
#: reintroduce the duplication.
_FETCH_HEADER_META_RE = re.compile(r"^\S.* · .*cache ")
#: The non-2xx header's third line — the parenthetical that labels the body as
#: the error response. Stripped from the card body alongside the lead/meta lines
#: (the structured error row already carries the "not page content" message).
_FETCH_HEADER_NOTE_RE = re.compile(r"^\(The body below is the error response")


def _split_attempt_clause(line: str, clause: str) -> tuple[str, str, str]:
    """Split a ``rendered`` row into ``(before, clause, after)`` around its
    attempt count, so the painter can lift it to ``signal`` (D9).

    ``clause`` is the count :func:`_fetch_result_rows` composed into this very
    row (``_HeaderRow.signal``), so it is found by the value this module wrote,
    in whatever language it was written -- the old English ``N attempts`` regex
    matched nothing once the count was localized. Its leading `` · ``
    joins the run, as the pattern's did, so English paints byte-identically.
    Empty for a card that made one attempt, which is the common case.
    """
    if not clause:
        return line, "", ""
    head, found, tail = line.partition(clause)
    if not found:
        return line, "", ""
    if head.endswith(" · "):
        head, found = head[: -len(" · ")], f" · {found}"
    return head, found, tail


def _humanize_bytes(count: int) -> str:
    """``2517000`` → ``2.4 MB``. Matches ``web_fetch/render.py::_human_bytes`` so
    the structured card row and the binary-notice body agree (D2). Kept local
    rather than imported to avoid a UI→service-package dependency for one format.
    """
    if count < 0:
        return f"{count} B"
    value = float(count)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{count} B"


def _strip_fetch_header(lines: list[str]) -> list[str]:
    """Drop the model-facing header block from a fetch card body (D1).

    The preview text the model sees leads with ``[status] url`` (or, for a
    non-2xx, ``⚠ HTTP … — … url``) then a ``method · ctype · cache`` line, and —
    for a non-2xx — a third ``(The body below is the error response…)`` note (see
    ``web_fetch/tool.py::_header_line``). The card's structured
    ``Fetched:/Rendered:`` rows and its own error row already carry those fields,
    so painting the preview verbatim doubled them. This removes that leading
    block — and only that block — leaving the real content. Defensive: if the body
    does not start with the recognised header (a future shape change, a binary
    notice), nothing is stripped and the body is returned unchanged.
    """
    if not lines or not _FETCH_HEADER_LEAD_RE.match(lines[0]):
        return lines
    start = 1
    # The meta line immediately follows the lead line; strip it only when present.
    if start < len(lines) and _FETCH_HEADER_META_RE.match(lines[start]):
        start += 1
    # The non-2xx header carries a third note line; strip it too when present.
    if start < len(lines) and _FETCH_HEADER_NOTE_RE.match(lines[start]):
        start += 1
    # Collapse a single blank separator the header left behind so the body does
    # not open with an empty row under the structured rows.
    while start < len(lines) and not lines[start].strip():
        start += 1
    return lines[start:]


def _clamp_runs(runs: list[tuple[str, Style]], limit: int) -> list[tuple[str, Style]]:
    """Trim styled runs from the tail so their total is at most ``limit``.

    The last line of defence for the ONE-LINE guarantee: whatever a status
    segment wants to say, the row it lives on is finite.
    """
    if limit <= 0:
        return []
    out: list[tuple[str, Style]] = []
    used = 0
    for text, style in runs:
        room = limit - used
        if room <= 0:
            break
        if cell_len(text) > room:
            text = truncate_cells(text, room, ellipsis="")
            if not text:
                break
        out.append((text, style))
        used += cell_len(text)
    return out


def _row_text() -> Text:
    """A ``Text`` carrying wrap-suppression flags for the Rich-only paths.

    IMPORTANT, because the previous docstring claimed a guarantee this does
    not provide: Textual's ``Content.from_rich_text`` DISCARDS ``no_wrap`` and
    ``overflow`` when a Rich ``Text`` crosses into a widget, so these flags do
    nothing for the composed card. They are kept because they DO apply when
    the same row is measured or exported through Rich directly (tests, SVG
    export), and dropping them would change those paths.

    What actually holds the one-row rule, in order:

    1. ``ToolCard { height: 1 }`` in the stylesheet — the real enforcement. A
       collapsed card is one cell tall, so wrapped content is clipped, never
       reflowed. ``ToolCard.tool-expanded`` relaxes it to ``height: auto``
       precisely because expansion is the one case that may be taller.
    2. The status segment is hard-trimmed to ``width - 3`` in ``_build_row``,
       so no state's label can outgrow its column.
    3. Diff counters are dropped first when the cap bites, so the outcome
       glyph and duration always survive.

    Every segment is measured with ``rich.cells.cell_len``, never ``len``, so
    CJK, emoji and ZWJ sequences account correctly.
    """
    return Text(no_wrap=True, overflow="ellipsis")


class _UnknownStart:
    """Sentinel type for :data:`START_UNKNOWN`; never instantiated twice."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - a debugging aid only
        return "START_UNKNOWN"


#: Passed as :class:`ToolCard`'s ``started_at`` when the card is being mounted
#: for a call that is ALREADY in flight and no epoch for it exists anywhere —
#: a legacy producer re-delivered to a rebuilt transcript, or a facade whose
#: fold carries nothing for the call. It exists because ``None`` already means
#: something else on that parameter ("this call begins now", true for a card
#: built by the event that starts it), and the two must not be conflated: the
#: first mounts CLOCKLESS, the second legitimately takes the mount instant as
#: zero. Any other consumer that can only say "unknown" must use this rather
#: than ``clock()``, which would print the viewer's arrival as the call's age.
START_UNKNOWN = _UnknownStart()


class _LazyRows:
    """A card's content split into rows, each rendered only when asked for.

    Textual's ``Static`` renders its WHOLE visual on every repaint, so a card
    showing an 8 000-row diff re-rendered all of it whenever its header hint
    changed -- 0.35-0.75 s of a frozen terminal per hover (QA round 1, Q1).
    Here a row is cut out of the ``Text`` and rendered on demand: the
    compositor asks only for the rows on screen. Spans are bucketed per row
    once, so cutting a row costs its own spans, not the whole card's.
    """

    __slots__ = ("_text", "_lines", "_starts", "_spans", "_strips", "_key", "_content")

    def __init__(self, text: Text) -> None:
        self._text = text
        self._lines = text.plain.split("\n")
        starts: list[int] = []
        at = 0
        for line in self._lines:
            starts.append(at)
            at += len(line) + 1
        self._starts = starts
        buckets: list[list[Span]] = [[] for _ in self._lines]
        for span in text.spans:
            if span.end <= span.start:
                continue
            first = bisect_right(starts, span.start) - 1
            last = bisect_right(starts, span.end - 1) - 1
            for index in range(max(0, first), last + 1):
                begin = starts[index]
                lo = max(span.start, begin) - begin
                hi = min(span.end, begin + len(self._lines[index])) - begin
                if hi > lo:
                    buckets[index].append(Span(lo, hi, span.style))
        self._spans = buckets
        self._strips: dict[int, Strip] = {}
        self._key: tuple[Any, ...] | None = None
        self._content: Content | None = None

    def __len__(self) -> int:
        return len(self._lines)

    def forget(self) -> None:
        """Drop the rendered rows (a repaint was asked for); the cut rows stay."""
        self._strips.clear()

    def content(self) -> Content:
        """The whole card as one visual, converted once, for whole-card readers."""
        if self._content is None:
            self._content = Content.from_rich_text(self._text)
        return self._content

    def strip(self, widget: Any, y: int, width: int, style: Any) -> Strip:
        key = (width, style)
        if key != self._key:
            self._key = key
            self._strips.clear()
        cached = self._strips.get(y)
        if cached is not None:
            return cached
        if not 0 <= y < len(self._lines):
            painted = Strip.blank(width, style.rich_style)
        else:
            text = self._text
            line = Text(
                self._lines[y],
                style=text.style,
                justify=text.justify,
                overflow=text.overflow,
                no_wrap=text.no_wrap,
                end="",
                spans=self._spans[y],
            )
            strips = Visual.to_strips(widget, Content.from_rich_text(line), width, 1, style)
            painted = strips[0] if strips else Strip.blank(width, style.rich_style)
        self._strips[y] = painted
        return painted


class ToolCard(ExpandableActionBlock):
    """A tool execution: ONE row, on a state-tinted elevation step.

    Lifecycle: construct with ``tool_call_id``/``tool_name`` (running),
    :meth:`mark_done` on success, :meth:`mark_failed` on error,
    :meth:`mark_interrupted` when the turn ends first. Both terminal calls
    accept the tool's result text and ``details`` payload; that is what
    powers the diff counters and the click-to-expand output. Passing them is
    optional so a host that has not wired the result through still gets a
    correct — merely quieter — card.

    The card is a FOCUS STOP. Expansion used to be mouse-only, which made it
    invisible to anyone driving the app from the keyboard and unreachable in
    a terminal without mouse reporting; ``can_focus`` puts every row in the
    screen's tab order, so Shift+Tab out of the composer lands on the last
    action and Up/Down walk the ledger from there.
    """

    class ProfileActionCheck(Message):
        def __init__(self, card):
            self.card = card
            super().__init__()

    class ProfileRevertRequested(Message):
        def __init__(self, card):
            self.card = card
            self.action = card._profile_action
            super().__init__()

    def set_profile_action_state(self, state: str) -> None:
        if state not in {"available", "pending", "succeeded", "stale", "failed", "unavailable"}:
            state = "unavailable"
        if state == "available" and self._profile_activation_inflight:
            state = "pending"
        self._profile_action_state = state
        self._profile_action_checked = True
        self._refresh_row()

    def _request_profile_revert(self) -> None:
        if self._profile_action is None:
            return
        if self._profile_action_state == "pending":
            if self._profile_activation_inflight:
                return
            self.post_message(self.ProfileActionCheck(self))
        elif self._profile_action_state == "available":
            # Latch BEFORE posting: two presses in the same input batch cannot
            # dispatch two requests. Transport loss stays pending until a live
            # status read reconciles it; it is never a failure/automatic retry.
            self._profile_activation_inflight = True
            self.set_profile_action_state("pending")
            self.post_message(self.ProfileRevertRequested(self))

    def on_click(self, event) -> None:
        if (
            self._profile_action is not None
            and event.button == 1
            and event.style.meta.get("profile_revert")
        ):
            event.stop()
            event.prevent_default()
            self._request_profile_revert()
            return
        # Textual dispatches the inherited handler itself for non-control hits.
        # Calling super here would toggle the same row a second time.

    def on_key(self, event) -> None:
        if self._profile_action is not None and self.has_focus and event.key.lower() == "r":
            event.stop()
            event.prevent_default()
            self._request_profile_revert()
            return
        # THE FAILED-CALL CURSOR. `f`/`F` land the keyboard on the call; the
        # next press arrives HERE, and the reader rightly expects the ladder to
        # continue. The card claims the two keys only while the layer's cursor
        # stands on it (``jump_from_card`` answers False otherwise), so typing
        # a sentence that starts with f on any other card still reaches the
        # composer through the base class's printable passthrough.
        if event.is_printable and event.key in ("f", "F"):
            layer = getattr(self, "fold_owner", None)
            if layer is not None and layer.jump_from_card(self, 1 if event.key == "f" else -1):
                event.stop()
                event.prevent_default()
                return
        super().on_key(event)

    #: Shared by every expandable action row; naming it here lets the base
    #: toggle expansion without knowing this subclass's CSS selector.
    EXPANDED_CLASS = "tool-expanded"

    def retained_payloads(self) -> tuple[Any, ...]:
        return self._args, self._output, self._live, self._diff

    def __init__(
        self,
        tool_call_id: str,
        tool_name: str,
        args: dict[str, object] | None = None,
        intent: str | None = None,
        user_run: bool = False,
        clock: Callable[[], float] = time.monotonic,
        started_at: float | None | _UnknownStart = None,
    ) -> None:
        super().__init__()
        #: The tool fold's DISPLAY level (see `row_indent`): 0 while no fold
        #: covers this row, 1 inside a condensed turn, 2 revealed under an open
        #: bar or pinned below a collapsed one. The collect layer sets it; the
        #: builder and the copy gutter both read it, which is what keeps a
        #: copied row from losing a character of its tool name.
        self.fold_depth = 0
        #: Injected so elapsed time is testable without sleeping, exactly as
        #: ``StatusLine`` takes one. Monotonic, not wall clock: a duration that
        #: jumps when the system clock is adjusted is worse than no duration,
        #: which is why the epochs that arrive from outside this widget are
        #: converted to an AGE once (:func:`monotonic_from_epoch`) and every
        #: tick after that is taken from here.
        self._clock = clock
        self._profile_action = None
        self._profile_action_state = "unavailable"
        self._profile_action_checked = False
        self._profile_activation_inflight = False
        self._profile_action_source = None
        self._profile_action_live = None
        self.tool_call_id = tool_call_id
        self.internal_work_job_id: str | None = None
        self.internal_work_job_ids: tuple[str, ...] = ()
        self.navigation_anchor_id = f"tool:{tool_call_id}"
        # tool_name is MODEL-CONTROLLED: the loop takes it from the tool call
        # itself, so a hallucinated or injected name reaches the frame. It was
        # the one raw-text entry point the sanitisation pass missed, and it is
        # the worst one to miss — the name is rendered on every row, so an
        # erase-display in it clears the terminal without the tool even running.
        self.tool_name = _strip_control_sequences(tool_name)
        self.add_class("tool-card", "tool-running")
        # The row's IDENTITY: what the call was made against. Sanitised at the
        # boundary because argument values are model-controlled too (a bash
        # command can carry a colour code).
        #
        # Deliberately NOT the ``intent``, which is available here and used by
        # the working line instead. The two say different kinds of thing: an
        # intent is the model's CLAIM about what it is doing, the arguments are
        # what it actually ran. A user scrolls the ledger back precisely when
        # those two might disagree, and a card captioned with the claim would
        # hide the disagreement — so the receipt keeps the fact and the
        # transient working line carries the claim. (Reported from the field as
        # bash rows that could not say which command they had run.)
        self._summary = _strip_control_sequences(_summary_from_args(tool_name, args or {}))
        #: The call's arguments, kept WHOLE for the expansion. The collapsed
        #: row can only ever show a truncated identity, so without this there
        #: was no state of the card — collapsed or expanded — from which a user
        #: could learn what actually ran: the expansion showed exit code, stdout
        #: and stderr and never the command. A receipt that cannot name what it
        #: is a receipt for is not auditable.
        self._args: dict[str, object] = dict(args or {})
        # Body-free CURRENT-result provenance, not another output cache. A
        # manually restored/painted success is UNKNOWN; only a typed end can
        # certify communication. Reset before any reused state is published.
        self._peer_cycle_communication_succeeded: bool | None = None
        #: The tail of the tool's output SO FAR, one entry per line, shown in
        #: the EXPANSION of a running card and dropped when the real result
        #: lands. It used to be a single collapsed-to-one-line string painted
        #: over the summary, and nothing restored the summary afterwards: a
        #: bash row whose last fragment was `--- stderr --- (empty)` carried
        #: that as its settled receipt forever, so four finished rows read the
        #: same and none could say which command it had run.
        #:
        #: Moving it into the expansion settles that class of defect rather
        #: than patching it. The collapsed row is the IDENTITY and now never
        #: yields it to progress; progress is what the user opens the card for
        #: ("if we wish to"), so it costs no rows until then.
        self._live: list[str] = []
        #: The soft memory advisory as a PERSISTENT state line, or None. Set from
        #: the update's structured field (see :meth:`set_live_advisory`) and
        #: painted under the live header until the card settles. Distinct from
        #: ``_live`` on purpose: the advisory is the HARNESS speaking, not the
        #: command's output, and keeping it out of the output tail is what stops
        #: it scrolling off a chatty command (design review D1).
        self._live_advisory: str | None = None
        #: Lines the bound has discarded off the FRONT of ``_live``, announced
        #: on a marker row so a truncated live view never reads as complete.
        self._live_dropped = 0
        #: True when the payload itself was sliced before parsing, so the drop
        #: count above is a floor rather than a total (see
        #: :meth:`set_partial_detail`) and the marker must not quote a number.
        self._live_elided = False
        #: Set by an arriving update, consumed by the clock tick. The
        #: coalescing itself comes from `set_partial_detail` never repainting
        #: and the tick repainting on its own schedule; what this bit adds is
        #: the answer to "can the card have changed HEIGHT" — only a tick that
        #: took new output may have, and only that tick needs the container's
        #: gap and scroll work (see :meth:`_tick_clock`).
        self._live_dirty = False
        #: The model's stated reason for this call, sanitised, or None. Carried
        #: on the card but never RENDERED by it (see ``_summary`` above): the
        #: working line reads it from here so that "which calls are live and
        #: what did the model say it was doing" stays one dictionary rather than
        #: two that can disagree.
        self.intent = clean_intent(intent)
        self._state: str = "running"
        # Live-row bookkeeping: bytes dictated so far, when dictation started,
        # and the ONE clock that keeps a live row visibly moving — through a
        # provider's silence while composing, and through a slow command's
        # while running. Both states need exactly the same 1 Hz repaint, and
        # two timers for it would be two things to leak.
        self._compose_bytes: int = 0
        self._compose_facts: str = ""
        # A planning fault may paint as error, but never certifies execution.
        # Keep the producer verdict typed for presentation ownership adapters.
        self.never_sent: bool = False
        self._compose_started: float | None = None
        self._clock_timer: Timer | None = None
        #: The imagegen variant's structured live fields (last snapshot), or
        #: ``None``. Written only by :meth:`set_live_details`, read only by the
        #: variant's body — the one adapter mapping lives in
        #: ``local_operator.tui.imagegen`` and this is its single hold on a card.
        self._imagegen_live: imagegen_mod.ImagegenLive | None = None
        #: The `cancelling` interim, latched the moment a live update maps to
        #: it and held until the settle clears the live view (design round 1,
        #: D1): a later terminal-stage update (`cancelled` — the window
        #: between the cancel acknowledgement and the result) must not un-say
        #: the word, re-arm the interrupt hint, or un-fill the graphic. See
        #: :meth:`set_live_details`.
        self._imagegen_cancel_hold: imagegen_mod.ImagegenLive | None = None
        #: The provider's error text, retained PAST the settle that clears
        #: `_imagegen_live`: a failure either arrives in the live updates or in
        #: the result details, and the failure body must find it whichever way
        #: it came (see `_settle_live` / `_absorb_result`). The TYPE rides
        #: beside it for the same reason: it is what tells the already-finished
        #: cancel conflict apart from a real failure, in one reader
        #: (`imagegen.provider_error_note`).
        self._imagegen_error: str | None = None
        self._imagegen_error_type: str | None = None
        #: The shimmer phase and its scoped timer (see `_IMAGE_FRAME_MS` and
        #: `_sync_frame_timer`). The phase is NOT reset when the timer stops
        #: and restarts — a collapsed-then-expanded card resumes the band where
        #: it was rather than jumping it, the same rule `WorkingBlock._sync_rate`
        #: documents for a refocused terminal.
        self._frame_ms: float = 0.0
        self._frame_timer: Timer | None = None
        self._frame_timer_ms: float = 0.0
        self._duration: float | None = None
        self._error: str = ""
        #: Which keyed word stands in for an EMPTY error text (`error` for a
        #: failed call, `not_run` for one that never started). A token, not the
        #: word, so the fallback follows a live language change; read through
        #: :meth:`_error_text`, never ``self._error`` directly.
        self._error_fallback: str = "error"
        #: The word this card's ``interrupted`` state prints. Set by
        #: :meth:`mark_interrupted` from the turn's verdict — an involuntary
        #: cut-off earns ``cut off``, because ``interrupted`` is now reserved for
        #: a positively recorded stop and a stranded ``interrupted`` row beside a
        #: ``turn cut off`` notice re-states the exact ambiguity the taxonomy
        #: removed (design review round 1, D2). Defaulted to the historical word
        #: because every other route into this state (a replayed row with no
        #: result, a viewer teardown that knows no verdict) still means it.
        #: Stored as a STATE TOKEN (`interrupted` / `cut_off`), resolved to the
        #: keyed word only at paint time (:func:`_interrupt_word`), so a live
        #: language change repaints a settled row too.
        self._interrupt_label: str = "interrupted"
        #: When THIS card's execution began, or ``None`` when the card cannot
        #: know. ``None`` is the replay case and it is not a missing value to
        #: be defaulted: a card rebuilt by a surface that is re-painting a
        #: recorded trajectory (`subagent_view.entry_block`) was constructed
        #: when the page painted, not when the tool started, so a duration
        #: measured from here would be how long ago the panel drew the row.
        #: The settled states already refuse to invent that number — see
        #: :meth:`restore` — and the running state has to refuse it too.
        #:
        #: A card constructed for a call that is LIVE right now takes ``clock()``
        #: here, and that is correct for the call this row was mounted for: the
        #: row appears with the event that started it, so the two instants
        #: coincide. The case it is NOT correct for is a start event whose call
        #: began EARLIER than this card — a re-delivered seed on a view that has
        #: no row for the call, which is the same switch a restored row takes.
        #: ``started_at`` is then passed and the row wears the call's real age
        #: instead of the handler's arrival. It is the same conversion the two
        #: adopt paths use (:meth:`restore`, :meth:`begin_running`), and it is
        #: deliberately one rule in three places rather than a constructor that
        #: quietly disagreed with them about what "running" means.
        #:
        #: That leaves the case where the call began earlier AND no epoch
        #: exists, which neither ``None`` ("begins now") nor a float can
        #: express — hence :data:`START_UNKNOWN` and the withheld clock above.
        if isinstance(started_at, _UnknownStart):
            # The third answer, and the one the two-valued signature could not
            # say: this row is mounted for a call ALREADY in flight and nobody
            # recorded when it began. `None` here would mean "the call begins
            # now", which is a lie for this row — the age it would print is the
            # viewer's arrival wearing the call's name — and a real epoch is
            # simply absent. So the row mounts CLOCKLESS, the same withheld
            # reading `restore` and `begin_running` take for a missing epoch.
            self._started = None
        elif started_at is not None:
            self._started = monotonic_from_epoch(started_at, clock=self._clock)
        else:
            self._started = self._clock()
        self._expanded = False
        #: A host that knows the user ran this call TO SEE its output (the
        #: composer's bang-mode) asks the card to open the moment it settles,
        #: because a collapsed receipt hides exactly the bytes the command was
        #: run for behind a click nobody asked for. Consumed once, at settle.
        self._open_on_settle = False
        #: The call was typed by the USER (bang-mode), not issued by the model.
        #: Without a visible say-so the receipt is byte-identical to an
        #: agent-run bash row, so a reader scrolling back cannot tell their
        #: own commands from the agent's, and the model reading the context
        #: cannot tell a command it ran from one that "just appeared". The
        #: row answers with a `you:` chip ahead of the summary; the system
        #: prompt answers for the model. A user-run command is also one the
        #: user ran to SEE, so the flag implies open-on-settle.
        self.user_run = user_run
        if user_run:
            self._open_on_settle = True
        self._hovered = False
        #: True while the row holds keyboard focus. Tracked separately from
        #: hover: both light the hint, but a pointer leaving the row must not
        #: put out a hint the keyboard is still standing on.
        self._focused = False
        #: One-shot answer occupying the hint slot ("" = nothing to say).
        self._notice = ""
        self._notice_timer: Any = None
        self._added = 0
        self._removed = 0
        #: Cleaned result lines, populated once the tool finishes.
        self._output: list[str] = []
        #: The ``(result_text, details)`` a structured (search/fetch) output was
        #: composed from, kept so a live language switch can recompose it;
        #: ``None`` for plain output. See :meth:`_compose_output`.
        self._localized_output_inputs: tuple[str, dict[str, Any] | None] | None = None
        #: The locale ``_output`` was composed under.
        self._output_locale = ""
        #: Structured search/fetch rows by their composed text -> what kind of
        #: row each is (see :class:`_HeaderRow`); empty for plain output.
        self._header_marks: dict[str, _HeaderRow] = {}
        #: The write/edit tool's rendered unified diff (``details["diff"]``),
        #: colourised at render time. ``None`` (not []) when the tool reported
        #: no diff — a read or bash card expands to its raw output instead.
        self._diff: list[str] | None = None
        #: The SECOND expand level of a write/edit card: the whole diff instead of
        #: the :data:`EXPAND_MAX_LINES` preview. Reported from a subagent page,
        #: where a reviewer could not see the change it was approving: the
        #: preview painted 40 rows and the inline record only ever holds 200, so
        #: everything past it lived solely in the redacted archive
        #: (``tools/diff_archive``) that no terminal reader opened.
        #: ``_diff_omitted`` is the inline record's own ``diff_truncated_rows``;
        #: ``_diff_full`` its content-free archive descriptor; ``_full_diff_rows``
        #: the archive's rows once read (``None`` until then, or when the read
        #: refused -- the level then shows the whole inline record instead).
        self._diff_omitted = 0
        self._diff_full: Mapping[str, Any] | None = None
        self._full_diff_rows: list[str] | None = None
        self._full_diff_shown = False
        self._full_diff_loading = False
        #: Whether the in-flight read should open the whole diff when it lands:
        #: a collapse during the read cancels the intent (review round 1).
        self._full_diff_wanted = False
        #: The preview's ``… N more diff lines`` row, as a line index of the
        #: card's content (``None`` when the body painted none). The preview ->
        #: whole transition holds the reader's eye on it (UX round 1, U1).
        self._diff_marker_row: int | None = None
        #: The diff body as last built, reused while its inputs are unchanged:
        #: a header refresh (hover, focus, hint) re-assembles the card, and
        #: rebuilding thousands of rows for a one-row change was the bulk of
        #: the whole-diff level's per-refresh cost (QA round 1, Q1).
        self._diff_body_cache: tuple[tuple[Any, ...], Sequence[str], Text, int | None] | None = None
        #: Line-at-a-time painter for a card showing its whole diff (Q1): only
        #: the rows on screen are rendered, never the thousands above/below.
        self._lazy_rows: _LazyRows | None = None
        #: The id the archive is proved against. The parent's cards carry their
        #: ``tool_call_id``; a subagent page builds its cards with an empty id
        #: (its rows are keyed by the fold) and binds the child's call id here.
        self.diff_call_id = tool_call_id
        #: True when this card holds a web_fetch (or a ``read <url>`` sugar)
        #: result, so the body painter and the rest-visibility rule can select
        #: the fetch presentation. Set in :meth:`_absorb_result`.
        self._is_fetch_card = False
        #: True when the card's BODY is our own prose rather than page content
        #: (a replaced challenge body, or a terminal failure whose whole text is
        #: the diagnosis). Only then may the painter re-wrap it: re-flowing an
        #: origin's own bytes — a code sample, a log excerpt — would change what
        #: the card claims the origin said.
        self._fetch_statement = False
        #: True when the fetch reported a parsed ``Retry-After`` interval, i.e.
        #: when ``tool.py::_header_line`` emitted §3.4's interval sentence into
        #: the body. That sentence is OUR prose but sits beside the origin's own
        #: bytes, so it needs its own reflow permission (design review round 3,
        #: D13); requiring the key makes that permission structural rather than a
        #: bare prefix match, since no card that reported no interval can carry
        #: the sentence at all. Set in :meth:`_absorb_result`.
        self._fetch_reported_retry_after = False
        #: True when the result was cut short by a search budget
        #: (``details["partial_result"]``, set by the search tools). The COLLAPSED row
        #: reads this: that row takes its structure from ``details`` and never
        #: from the result text, so a disclosure the text leads with is still
        #: unreachable from the state an operator scans unless the flag rides here
        #: too (design review D1). Set in :meth:`_absorb_result`.
        self._partial = False
        #: Whether this card is a SEND. Read by two presentations that must agree
        #: on it: the amber state word's own ink run (D4) and the receipt line the
        #: expansion claims (U1). Bound once here rather than re-derived per
        #: paint, and reset with the rest of the per-result state in
        #: :meth:`_absorb_result`.
        self._is_send = False
        #: The mode marker this row's summary leads with (``now`` / ``quiet`` /
        #: ``wake``), bound per result for the readers of the prefixed form.
        self._send_mode_marker = ""
        #: The cause clause of a FAILED send's delivery (``details.delivery
        #: ["reason"]``), and empty for every other row. The collapsed row's cap
        #: leads with :data:`SEND_NOT_DELIVERED_WORD` and then this (D3); reading
        #: it from the structured payload is what keeps the card from parsing the
        #: result prose.
        self._delivery_failed_reason = ""
        #: The stable outcome tokens the send row's summary leads with (see
        #: :func:`_send_outcome_codes`): ``details.delivery.state`` and
        #: ``details.outcome``, ``""`` when that arm put no word on the row.
        self._send_delivery_code = ""
        self._send_switch_code = ""
        #: What the settled send summary was composed FROM, the summary it
        #: produced and the language it was produced in. The summary carries
        #: keyed words, so a language change recomposes it from these inputs
        #: (:meth:`_refresh_localized_summary`) -- the summary twin of
        #: :meth:`_refresh_localized_output` (review round 1, R1).
        self._send_summary_details: object = None
        self._send_summary_built = ""
        self._send_summary_locale = ""
        #: The never-sent record's summary and language, the same pair for the
        #: same reason (:meth:`_compose_never_sent_summary`).
        self._never_sent_built = ""
        self._never_sent_locale = ""
        #: True when the result came back from a call that ran on a FRESH kernel
        #: after a reset (``details["kernel_reset"]``, set by ``tools/eval.py``
        #: only for a call that really ran). Read by the COLLAPSED row the way
        #: ``_partial`` is — the row takes its structure from ``details`` and
        #: never from the result text, so without the flag a rebuilt or freshly
        #: settled card shows `✓ 0.4s` and nothing about the session (design
        #: review round 1, D2). Set in :meth:`_absorb_result`.
        self._kernel_reset = False
        #: The settled Team Bridge outcome word (``not posted to a conversation``,
        #: ``refused · code``, ``delivery unconfirmed``…) and its tier
        #: (``warn``/``error``), both "" for every other tool and for a plain
        #: bridge success. Set in :meth:`_absorb_result` from ``details``.
        self._bridge_word = ""
        self._bridge_tier = ""
        #: The narrow-row form of ``_bridge_word`` (``not posted``, ``awaiting``,
        #: ``unconfirmed``), or the full word when it has no short form. Chosen
        #: in :meth:`_bridge_reason` whenever the full word would not fit the
        #: status cap.
        self._bridge_word_short = ""
        #: The bridge card's expanded parts (headline, body, outcome sentence,
        #: internals), or None for every other tool. See :meth:`_append_bridge_body`.
        self._bridge_view: dict[str, Any] | None = None
        #: True when the stop tool's result says the owner ACCEPTED the stop but
        #: had not exited when the tool gave up waiting (``details["op"] ==
        #: "stop"`` and ``details["method"] == "pending"``, both published by
        #: ``tools/builtin._sessions_stop``). The COLLAPSED row reads this: the
        #: call SUCCEEDED, so without the flag it paints the same `✓` a completed
        #: stop earns — the one thing this state must not claim (UX round 2, U6).
        #: Set in :meth:`_absorb_result` from the machine tokens, never from the
        #: translated receipt.
        self._stop_pending = False
        #: Rows the card currently occupies (1 collapsed, N expanded).
        self._row_count = 1
        #: ``_row_count`` as of the last content APPLIED to the widget, or -1
        #: when nothing has been applied yet. ``_refresh_row`` compares the two
        #: to decide whether the update needs a layout pass; the sentinel makes
        #: the first application always lay out.
        self._applied_rows = -1
        #: The width the applied content was folded to, or -1 when nothing has
        #: been applied. ``on_resize`` compares against it so a height-only
        #: resize does not rebuild a row that would come out identical.
        self._built_width = -1
        self._refresh_row()

    # -- lifecycle ----------------------------------------------------------
    @property
    def peer_cycle_communication_succeeded(self) -> bool | None:
        return self._peer_cycle_communication_succeeded

    def _set_peer_cycle_communication(self, value: bool | None) -> None:
        previous = self._peer_cycle_communication_succeeded
        self._peer_cycle_communication_succeeded = value
        if previous is not value:
            # Same existing in-place restatement as receipt corrections. A
            # duplicate/redelivered end can change provenance while the visible
            # word stays 'success'; relying on a repaint would leave stale proof.
            parent = self.parent
            if isinstance(parent, TranscriptView):
                parent.restate_quiet_member(self)

    def mark_done(
        self,
        result_text: str = "",
        details: dict[str, Any] | None = None,
        *,
        measured_s: float | None = None,
        result: Any = None,
    ) -> None:
        """Record success with elapsed duration; the row goes quiet.

        ``measured_s`` is the executor's own interval, carried by
        ``ToolExecutionEndEvent.duration_s``. It is a FALLBACK, not an
        override: a card that timed its own execution keeps its own reading, so
        the ordinary live row is unchanged. It exists for the row that CANNOT
        time itself — one this viewer adopted mid-execution, whose ``_started``
        is deliberately unset because the page painted it after the tool began
        (see :meth:`restore`). Without it that row settled to a blank column
        while a replay of the very same call read ``✓ 4.2s`` off the persisted
        payload: the same call, two different receipts, decided by whether the
        viewer happened to be watching.
        """
        self._settle_live()
        self._duration = self._elapsed()
        if self._duration is None:
            # Through the same validator every externally-produced interval
            # passes: the value crossed a socket, so a NaN or a negative must
            # degrade to the blank column rather than print nonsense.
            self._duration = parse_duration(measured_s)
        self._set_peer_cycle_communication(
            current_peer_communication_succeeded(result, self.tool_call_id)
        )
        self._state = "success"
        self._absorb_result(result_text, details)
        self.remove_class("tool-running")
        self.add_class("tool-success")
        self._refresh_row()
        self._apply_open_on_settle()
        self.finalize()

    def mark_failed(
        self,
        error: str,
        result_text: str = "",
        details: dict[str, Any] | None = None,
        *,
        measured_s: float | None = None,
    ) -> None:
        """Record failure with a ONE-line error message.

        ``result_text`` defaults to the error itself: a failed tool's full
        message is frequently a stack trace or a multi-line diagnostic, and
        that is exactly what the expansion exists to show.

        ``measured_s`` is the same fallback :meth:`mark_done` documents, and is
        accepted here for the same reason: a failing tool that this viewer
        adopted mid-execution is as entitled to its measured interval as a
        succeeding one, and the two settle paths must not disagree about which
        rows can show a duration.
        """
        # `_settle_live`, not just a duration: `mark_failed` was the ONE settle
        # path that never stopped the clock. Harmless while only a composing
        # row had one — a failed call has almost always started running — but
        # the clock now runs for the whole of `running` too, so every failing
        # tool would have left a 1 Hz timer repainting a finalized card.
        self._settle_live()
        self._duration = self._elapsed()
        if self._duration is None:
            self._duration = parse_duration(measured_s)
        self._set_peer_cycle_communication(None)
        self._state = "error"
        self._error = _strip_control_sequences(" ".join(error.split()))
        self._error_fallback = "error"
        self._absorb_result(result_text or error, details)
        self.remove_class("tool-running")
        self.add_class("tool-error")
        self._refresh_row()
        self._apply_open_on_settle()
        self.finalize()

    def mark_queued(self) -> None:
        """The model stopped writing this call, and it has not started yet.

        The state between ``composing`` and ``running``, and the ledger needed
        it: a composing row is a PREDICTION that a call exists, and the
        producer's terminal dictation frame says the prediction is final — the
        call will execute, but not necessarily now. A batch whose second call is
        ``exclusive`` behind a long ``shared`` sibling (a
        ``wait(wait_ms=1800000)``) leaves it waiting for the sibling's whole
        duration, and until this state existed the row went on saying
        ``composing…`` — with a ticking clock — for the whole half-hour. That is
        how it was reported.

        Stays in ``_composing_cards``, which is the announcement registry: the
        row is still waiting for its call to start (``on_tool_started`` adopts
        it through ``_adopt_composing_card``), and a turn that dies before it
        does must settle it as ``never sent · N composed`` rather than as an
        interruption (``_retire_live_tool_cards``). A third registry would put
        it outside both.

        The clock STOPS here, and that is not cosmetic: nothing changes while
        the call waits, so a ticking row would claim work is happening, and the
        number it would report is a dictation duration that ended the moment
        the model stopped writing — the operator's row read 1m58s of ``compose``
        beside a sibling's 9m25s of real execution.
        """
        if self._state not in ("composing", "running"):
            return
        self._settle_live()
        self._set_peer_cycle_communication(None)
        self._state = "queued"
        # The dictation facts stay; the ``composing…`` boilerplate and its clock
        # go, because the STATUS column now names the state and the clock it
        # held has ended. ``_compose_facts`` is kept exactly equal to what the
        # summary is built from — the invariant ``_build_row``'s shed ladder
        # reads (see ``begin_running``): it sheds the label to keep the moving
        # numbers, so a card whose summary no longer contains them must not
        # carry them here.
        self._compose_facts = _format_bytes(self._compose_bytes) if self._compose_bytes else ""
        self._summary = self._compose_facts
        self._refresh_row()

    def mark_not_run(
        self, reason: str, argument_bytes: int | None = None, kind: str | None = None
    ) -> None:
        """The call will NEVER run: settle the row under the harness's reason.

        A call parked at planning (an unknown tool, invalid arguments, a
        duplicate id whose twin won the slot) or skipped by steering gets no
        start and — deliberately — no end event either, because the API server
        pairs tool records by id. Until the producer grew a terminal compose
        frame, the row announcing such a call therefore sat ``composing…`` until
        the TURN died and was then labelled ``interrupted``, which describes a
        call that was not interrupted. This settles it when the verdict exists,
        in the harness's own words (``Tool not found: wake``).

        ``kind`` is the verdict's FAULT_* class, and it decides WHICH ending
        this is (``INTERRUPTED_FAULTS``): ``{skipped, aborted}`` means the
        operator redirected or stopped the turn, so the row settles as the dim
        ⊘ interruption the retirement pass already painted — never as a red
        failure, which is what the operator reported seeing on a steering skip.
        Every other class (and ``None``, the legacy/older-producer reading)
        keeps the error settle, which is the shape a genuine planning fault
        deserves.

        The summary keeps the ``never sent · N composed`` record the retirement
        path already used for a composing row: the call was never sent to a
        tool, and the size is how far the model got before it was told nothing
        would receive the call.

        On the interrupted arm the reason does NOT ride the status cell — that
        slot shows the constant word ``interrupted``, for the discrimination
        reason :meth:`_outcome_runs` documents (a variable reason there is
        dropped at narrow widths, so two different interruptions would paint
        identically) — it is STORED to the expansion instead, so the harness's
        sentence stays one gesture away. The error arm keeps today's shape: the
        reason on the collapsed row.

        No ``measured_s``: nothing executed, so there is no interval — and the
        outcome column's blank is the honest reading rather than a lost number
        (same asymmetry ``mark_interrupted`` documents).

        ``argument_bytes`` is the terminal compose frame's own final count, and
        the row takes it when it carries one. It has to be HANDED OVER rather
        than inherited from the frames before it, because the terminal frame is
        often the ONLY frame a surface sees: the live relay keeps one compose
        frame per call, in place, and the reconnect seed keeps exactly one entry
        per call id — so a row born from the seed has never been through
        :meth:`set_composing` at all, and would print ``nothing composed`` over
        a frame that carried the true size. (``set_composing`` cannot be the
        fix there: it early-returns for a row already in a latched state.)
        """
        self._settle_live()
        if argument_bytes:
            # A zero is left alone: an earlier frame that measured nothing and a
            # frame that carries nothing agree, and a terminal frame for a call
            # with an empty payload must not erase a size a live frame already
            # measured.
            self._compose_bytes = int(argument_bytes)
        self._set_peer_cycle_communication(None)
        self.never_sent = True
        self._compose_never_sent_summary()
        self._duration = None
        if kind in INTERRUPTED_FAULTS:
            self._interrupt_label = "interrupted"
            # Absorbed BEFORE the settle completes so `can_expand` is honest on
            # the first frame: the reason is the row's whole content on this
            # arm, and a row that dropped it would leave the operator with a ⊘
            # and no sentence.
            self._error = ""
            self._absorb_result(reason, None)
            self._state = "interrupted"
            self.remove_class("tool-running", "tool-error")
            self.add_class("tool-interrupted")
        else:
            self._error = _strip_control_sequences(" ".join((reason or "").split()))
            self._error_fallback = "not_run"
            self._state = "error"
            self.remove_class("tool-running")
            self.add_class("tool-error")
        self._refresh_row()
        self._apply_open_on_settle()
        self.finalize()

    def mark_waiting(self) -> None:
        """Project a canonical pending gate without inventing execution events."""
        self._settle_live()
        self._set_peer_cycle_communication(None)
        self._state = "waiting"
        self._duration = None
        self._error = ""
        self.remove_class("tool-running", "tool-interrupted", "tool-error")
        self._refresh_row()
        self.finalize()

    def mark_interrupted(
        self,
        *,
        cut_off: bool = False,
        reason: str = "",
        measured_s: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Turn ended before this tool completed: dim state, and WHY it ended.

        ``cut_off`` selects the word from the TURN's verdict, which is knowledge
        only the caller has: a turn cut off by anything but a deliberate stop
        prints ``cut off`` here, so the stranded row agrees with the ``✗ turn cut
        off`` notice under it instead of calling the same death ``interrupted``
        (design review round 1, D2). The glyph and the dim tier do not move — the
        word was the ambiguity.

        ``measured_s`` is accepted for the END-EVENT settle and is a fallback
        exactly as in :meth:`mark_done`/:meth:`mark_failed`: an end event
        carries the executor's own interval, and a row this viewer adopted
        mid-execution — whose ``_started`` is deliberately unset — would
        otherwise settle to a blank column while a replay of the very same call
        read the number off the persisted payload (the two-receipts asymmetry
        #858). The retirement path passes nothing and keeps its documented
        blank: ``_retire_live_tool_cards`` reaches exactly the cards still in
        the live registry, and ``on_tool_ended`` removes a card from that
        registry the instant its result lands — so a card arriving there has by
        construction never been told how long its call ran. A row that watched
        its own start still prints its own elapsed below, which is the one clock
        here that is true.

        ``details`` is the result payload the END EVENT carried, read through
        the imagegen adapter exactly as :meth:`mark_done` and
        :meth:`mark_failed` read it: the finished conflict is settle-class
        agnostic, and a payload that only ever arrived with the result must
        reach the expansion on THIS arm too (reviewer F1 / QA Q1).

        ``reason`` is the harness's own sentence for why the call was cut short
        (an abort receipt, a skip verdict). It is stored to the EXPANSION rather
        than to the status cell for the reason :meth:`_outcome_runs` documents:
        the cell keeps the constant word ``interrupted``/``cut off``, so two
        different interruptions stay distinguishable at narrow widths, and the
        variable text stays one gesture away instead of being dropped at the
        width where a row most needs to say what happened.
        """
        was_composing = self._state in ("composing", "queued")
        self.never_sent = self.never_sent or was_composing
        self._settle_live()
        # The result's payload, on the arm the END EVENT drove — read exactly
        # as done and failed read it, because a payload that arrived only with
        # the result must reach the expansion here too (the finished conflict
        # is not error-only; reviewer F1 / QA Q1). Retirement passes nothing.
        self._absorb_imagegen_payload(details)
        if was_composing:
            # The call was never sent, so the row must stop saying it is being
            # written. It keeps the size as a record of how far the model got.
            # (`queued` is the same record one state later: the dictation is
            # over, the call still never started, and the turn died first.)
            # Facts first, and `_compose_facts` set so the label-shed ladder can
            # reach this row too: gated on the composing STATE, the ladder built
            # for the live row could not touch the record it turns into, and
            # three materially different interrupted rows painted identically
            # from 40 columns down.
            self._compose_never_sent_summary()
            # The outcome column stays BLANK for this row. ``_elapsed`` here
            # measures from the moment the ROW was built — `ToolCard.__init__`
            # takes its own zero — so on this branch it is the dictation plus
            # whatever queue the call waited in, i.e. an execution interval is
            # the one thing it is not; at the half-hour queue the operator
            # reported, this column printed the wait beside a row that says
            # `never sent`. `mark_not_run` blanks the same number for the same
            # reason, and the two endings of one fact must agree. Blank rather
            # than lost: nothing on this surface ever knew this call's zero.
            self._duration = None
        else:
            # A row that watched its own START has a true interval, and prints
            # it; one adopted mid-execution falls back to the executor's own
            # measured interval, exactly as the other two settle paths do.
            self._duration = self._elapsed()
            if self._duration is None:
                self._duration = parse_duration(measured_s)
        if reason:
            self._absorb_result(reason, None)
        self._set_peer_cycle_communication(None)
        self._state = "interrupted"
        self._interrupt_label = "cut_off" if cut_off else "interrupted"
        self.remove_class("tool-running")
        self.add_class("tool-interrupted")
        self._refresh_row()
        self._apply_open_on_settle()
        self.finalize()

    def open_on_settle(self) -> None:
        """Ask the card to open the moment it settles, once.

        Bang-mode's contract: the user typed the command to read its output,
        so the settled card starts expanded instead of collapsing the result
        behind `⟨expand⟩`. A settle with nothing to reveal (empty output) is
        a no-op — :meth:`can_expand` decides — and a user collapse after the
        open is final, because the flag is consumed at the first settle.
        """
        self._open_on_settle = True

    def _apply_open_on_settle(self) -> None:
        """Honour :meth:`open_on_settle` now that a result is absorbed.

        Runs between the settle's own `_refresh_row` and `finalize` so the
        block is measured at its expanded height from its first frame. The
        gap refresh is `refresh_gap_around` — the same call the live-growth
        tick makes — because the height changes the spacing above as well as
        below; the transcript's sticky-bottom anchor follows the growth on
        its own.
        """
        if not self._open_on_settle:
            return
        self._open_on_settle = False
        if self._expanded or not self.can_expand():
            return
        self._expanded = True
        self.set_class(True, self.EXPANDED_CLASS)
        self._refresh_row()
        parent = self.parent if isinstance(self.parent, TranscriptView) else None
        if parent is not None:
            parent.refresh_gap_around(self)

    def _elapsed(self) -> float | None:
        """Seconds this call has been running, or ``None`` when unknowable.

        ``None`` propagates rather than collapsing to ``0.0``: a card that
        never learned when its call started must paint a blank column, not a
        number that says the tool returned instantly.
        """
        return None if self._started is None else self._clock() - self._started

    @property
    def started_at(self) -> float | None:
        """When this call began on the monotonic clock, or ``None`` if unknown.

        ``None`` for a row this viewer ADOPTED mid-execution: the page painted
        it after the tool started, so it has no zero and deliberately blanks its
        own duration (see :meth:`restore`).

        Exposed as the INSTANT rather than as a "does it date itself" boolean
        because the band above the transcript needs both halves of the answer.
        It withholds its clock when any card cannot date itself (design round 2,
        D6) — that is the boolean — but when every card can, it must also count
        from the oldest of these starts rather than from the moment the phase
        changed, or a shrinking batch leaves the band naming one tool and
        reporting an age belonging to another (design round 3, D9).
        """
        return self._started

    @property
    def state(self) -> str:
        """Which state this row is in: ``running``/``composing``/``queued``/…

        Exposed because a LIVE row is no longer necessarily an EXECUTING one:
        ``queued`` is announced-and-not-started, and the app has to be able to
        ask which of the two a card in its registry is — the working line
        labels the turn from these cards, and the compose-adoption path must
        not colour a row whose call has already started.

        Read-only on purpose. Every transition belongs to one of the ``mark_*``
        / ``restore`` methods, which also stop the clock, restyle the row and
        re-derive the columns behind it; a writable state would let a caller
        change the word without any of that and leave a card claiming one thing
        while rendering another.
        """
        return self._state

    @property
    def duration_s(self) -> float | None:
        """The interval this call reports, or ``None`` when none is known.

        A settled row reports the executor's MEASURED interval (``_duration``:
        set by ``mark_done``/``mark_failed`` live, or restored from the
        persisted result on replay). A row still running has no interval yet,
        so it reports its elapsed age — the number a running fold bar shows in
        place of a total. ``None`` stays ``None``: a card that cannot date
        itself (restored ``running`` without a start epoch, a legacy row with
        no persisted duration) must not have a number invented for it.
        """
        return self._duration if self._duration is not None else self._elapsed()

    @property
    def is_failed(self) -> bool:
        """A call that FAILED. ``interrupted`` is a stop, not a failure."""
        return self._state == "error"

    @property
    def summary(self) -> str:
        """The row's own summary text, as composed for this call.

        Public for the same reason :attr:`duration_s` is: the tool fold's live bar
        names the call it is reporting (``◐ <tool> <summary> <elapsed>``) and the
        ONE text that belongs there is the card's own — a second derivation from
        the arguments would disagree with the row it stands beside, and the
        localized variants (a composing row, a send row's outcome) are already
        decided here. Read-only: every writer is a lifecycle method on this card.
        """
        return self._summary

    def restore(
        self,
        *,
        state: str,
        result_text: str = "",
        details: dict[str, Any] | None = None,
        error: str = "",
        duration_s: float | None = None,
        started_at: float | None = None,
        result: Any = None,
    ) -> None:
        """Adopt a card for a call from a PREVIOUS session, or another agent's.

        Separate from :meth:`mark_done` / :meth:`mark_failed` for one reason:
        those three compute ``_duration`` from ``self._started``, which for a
        row mounted during replay is the moment the row was mounted. That is
        not how long the tool took, it is how long ago the app painted the row,
        and it renders as ``0.0s`` on every card in a resumed conversation.

        ``duration_s`` is the executor's MEASURED interval, which the harness
        persists under the tool result's ``provider_payload`` and replay reads
        back, so a resumed row shows the same receipt the live row showed.
        Callers must pass it through :func:`parse_duration`; the column paints
        blank only where there is genuinely no number to show — a legacy row
        written before durations were persisted, a malformed value, or a call
        whose result never reached the transcript.

        ``state`` is ``"success"``, ``"error"``, ``"interrupted"`` — the third
        for a call that did not complete under its own power: a row with no
        result in the transcript, which is what a session killed mid-turn
        leaves behind, or a MARKED abort whose receipt the caller passes back
        in ``result_text``/``error`` — or ``"running"``, or ``"queued"`` for a
        call that was announced, dictated to completion and never started (a
        batch queued behind a long sibling, or a turn that died before its
        group ran). On that third arm the receipt is stored to the EXPANSION:
        the status cell keeps the constant word, and ``result_text``/``error``
        would otherwise be dropped on the floor, so a resumed aborted row said
        `⊘` and nothing else while the live row had shown the receipt.

        ``"running"`` exists for the same reason the other three do, one step
        further on. `subagent_view.entry_block` rebuilds a child's whole
        trajectory as blocks, and an entry with no outcome yet is a call that
        is STILL GOING: the card has to stay live. It just must not time
        itself, because its ``_started`` was when the page painted the row —
        so ``_started`` is cleared here and the running row blanks its duration
        exactly as its settled siblings blank theirs. Without this the replayed
        live row counted up from zero (and reset to zero every time an earlier
        entry changed and the page rebuilt it), inventing precisely the number
        this method exists to refuse.

        ``started_at`` is what makes the running arm able to KNOW its zero, and
        it is passed only when that is true: the session's folded
        ``ToolExecutionStartEvent.started_at_epoch`` for this call — the
        producer's own stamp of when the tool began, which a viewer that
        attaches mid-turn otherwise has no way to recover. Given one, the row
        resumes the call's TRUE age instead of counting from the switch (the
        reported frame: a `bash` row reading `27s` that restarted at the
        moment the reader returned to the conversation). Given ``None`` — a
        legacy producer, a `subagent_view` child row, any facade with no fold —
        the arm keeps its old clockless behaviour, because stamping the fold or
        arrival instant in its place is the one thing this path must never do:
        for an attached viewer that number is invented, not measured.

        The conversion is AGE-ONLY and happens once, here
        (:func:`monotonic_from_epoch`); every tick afterwards is taken from
        ``self._clock()``, so a wall-clock adjustment after the seed cannot
        move a counter that is already running. Settled states ignore
        ``started_at`` entirely — they are rendered from ``_duration``.
        """
        self._settle_live()
        self._set_peer_cycle_communication(
            current_peer_communication_succeeded(result, self.tool_call_id)
            if state == "success"
            else None
        )
        self._state = state
        self._started = None
        # Replay stays blank for legacy rows, while newly persisted executions
        # show the exact same receipt as the live card did.
        self._duration = max(0.0, duration_s) if duration_s is not None else None
        if state == "running":
            # Back to LIVE from wherever the card was, and asserted rather than
            # assumed. This arm used to say "it keeps `tool-running`", which was
            # true only of `subagent_view`'s caller — it restores a card it has
            # just built. `OperatorApp._mark_pending_tool_rows` restores a
            # REPLAYED row that `replay_tool_call` already put through
            # `restore(state="interrupted")`, so "keeps" left the one row on
            # screen actually executing wearing `tool-interrupted` and NOT
            # `tool-running`: the only live row with no raised background, and
            # the stale class then survived into the settled row, because
            # `mark_done` removes `tool-running` and nothing else.
            self.remove_class("tool-interrupted", "tool-error", "tool-success")
            self.add_class("tool-running")
            # Un-finalized for the same reason: a replayed row arrives frozen
            # under the FINALIZED-BLOCK protocol, and a card claiming to execute
            # must not also answer `settled_rows() == 1` — the transcript's
            # spacing and scroll accounting read that number. `_refresh_row`
            # bypassing finalization for its own repaint hid the disagreement
            # rather than resolving it. Every settle path finalizes again, so
            # the freeze comes back with the outcome.
            self._finalized = False
            # Only the clock stays withheld; the expansion still offers the
            # command. Seeded first, in that order, so a row whose start IS
            # known arms from the call's true age and its tick timer starts
            # with it; a row whose start is not known reaches `_refresh_row`
            # with `_started` still None and blanks the column.
            if started_at is not None:
                self._started = monotonic_from_epoch(started_at, clock=self._clock)
                self._start_clock()
            self._refresh_row()
            return
        if state == "queued":
            # A call the durable tail cannot pair with a result AND whose start
            # was never announced: the model finished dictating it and it is
            # waiting its turn to execute (see ``mark_queued``). It is LIVE — the
            # work may still come — so it wears the live tier and must not answer
            # ``settled_rows()``, exactly as the arm above, and for the same
            # reasons; only the clock differs, and it differs by having nothing
            # to show. There is no ``started_at`` to seed from and no
            # ``duration_s``: the dictation clock this state replaced on the live
            # path belonged to the MODEL writing the call, and a replayed row
            # never had one.
            self.remove_class("tool-interrupted", "tool-error", "tool-success")
            self.add_class("tool-running")
            self._finalized = False
            self._refresh_row()
            return
        self.remove_class("tool-running")
        if state == "error":
            self._error = _strip_control_sequences(" ".join(error.split()))
            self._error_fallback = "error"
            self._absorb_result(result_text or error, details)
            self.add_class("tool-error")
        elif state == "interrupted":
            # The reason the call ended, when the caller has one — a marked
            # abort receipt read back from the transcript. To the EXPANSION,
            # not the status cell: the cell keeps the constant word (see
            # `mark_interrupted`), and before this the arm stored NOTHING, so a
            # resumed aborted row said `⊘` and nothing else while the live row
            # had shown the receipt.
            #
            # EXCEPT for a user-run row (bang-mode `!`), which must stay exactly
            # as shut as the live one: `_abort_shell_command` marks its card
            # interrupted, and the shell's own result handler deliberately never
            # hands it the receipt afterwards (its `not signal.aborted` guard) —
            # so the live row never grows an expansion. Storing the text here
            # would grow one the operator never saw, and `user_run` cards arm
            # open-on-settle, so the resumed row would even OPEN itself — the
            # opposite of design round 1, D1's "stays shut".
            if (result_text or error) and not self.user_run:
                self._absorb_result(result_text or error, details)
            self.add_class("tool-interrupted")
        else:
            self._absorb_result(result_text, details)
            self.add_class("tool-success")
        self._refresh_row()
        self._apply_open_on_settle()
        self.finalize()

    def set_composing(self, argument_bytes: int, tool_name: str = "") -> None:
        """Show that the model is still WRITING this call's arguments.

        A separate state from `running`, because nothing has run: the row must
        not claim a tool is executing while the request is still being dictated.

        It shows BOTH what has arrived and how long it has been going, and the
        second half is not decoration. Providers pause mid-call — measured on a
        real Anthropic stream, a `write` block opened and then sent nothing for
        eighty seconds before delivering fourteen kilobytes in under a second.
        A byte count alone is static text through the whole of that pause, which
        is precisely the frame a user reads as a hung agent. A clock that ticks
        says "still going" during exactly the silence that needs it said.
        """
        if self._state not in ("composing", "running"):
            return
        entering = self._state != "composing"
        self._set_peer_cycle_communication(None)
        self._state = "composing"
        # The name can arrive in FRAGMENTS: the first announcement fires on the
        # first piece so the row appears at once, so a provider that splits
        # `write` sends `wr` and then `write`. Following it keeps the visible row
        # and its icon honest for the whole dictation, not just once the call
        # starts running.
        renamed = bool(tool_name and tool_name != self.tool_name)
        if renamed:
            self.tool_name = _strip_control_sequences(tool_name)
        # Two reasons the shared column may have moved: this row's NAME changed,
        # or the row just stopped contributing a name at all by entering
        # `composing`. The second matters because the card is mounted as
        # `running` and flipped here — with the same name it was constructed
        # with, so a rename-only check never fired and a dictated name kept the
        # column it had already widened.
        if renamed or entering:
            parent = self.parent
            if isinstance(parent, TranscriptView):
                parent.invalidate_name_col()
        self._compose_bytes = argument_bytes
        if self._compose_started is None:
            self._compose_started = self._clock()
        self._start_clock()
        self._render_composing()

    def _render_composing(self) -> None:
        started = self._compose_started or self._clock()
        elapsed = max(0, int(self._clock() - started))
        clock = format_duration(elapsed)
        # The FACTS lead and the label sheds whole, the same shape this file
        # already uses for a tool summary. Boilerplate-first, `composing…` was
        # protected by the truncation while the two things that move were cut:
        # below 39 columns the row stopped changing at all, and two calls
        # dictating 12.4 KB and 61 B painted identically.
        #
        # The size joins only once there IS one. Providers commonly open the
        # call and deliver its arguments in one late burst, so a leading `0 B`
        # sat on screen for two minutes on a measured run — a number that never
        # moves reads as a stuck counter, which is what this row exists to fix.
        #
        # `composing`, not `writing`: `write` is a TOOL in this app, so
        # `write  writing the call…` read as a stutter and `read  writing the
        # call…` read as wrong.
        facts = f"{_format_bytes(self._compose_bytes)} · {clock}" if self._compose_bytes else clock
        self._compose_facts = facts
        self._summary = _t_x(_tx.compose_composing(facts=facts))
        self._refresh_row()

    def set_navigation_visible(self, visible: bool) -> None:
        super().set_navigation_visible(visible)
        if not visible:
            if self._clock_timer is not None:
                self._clock_timer.pause()
            # The band is a repaint of a body nobody can see while the row is
            # off the navigation lane; `_tick_clock` below re-syncs it on the
            # way back in.
            self._stop_frame_timer()
        elif self._state in ("running", "composing"):
            self._start_clock()
            if self._clock_timer is not None:
                self._clock_timer.resume()
            self._tick_clock()

    def _start_clock(self) -> None:
        """Run the 1 Hz repaint for as long as this row is live (idempotent).

        Guarded on the message pump, the way :meth:`_flash_notice` is: a card
        built but not yet mounted — which every unit test holding one directly
        is — has no loop to schedule against, and ``set_interval`` would raise
        out of a lifecycle method and leave an unawaited coroutine behind. With
        no clock the row simply stops animating between events, which is the
        right degradation for a timer whose entire job is cosmetic.

        A live card with NO start time to count from gets none — a replayed
        row with no epoch, a mount for a call already in flight whose start
        nobody stamped — because every tick would repaint a duration the row
        cannot know. A ``restore(state="running")`` that IS given the call's
        epoch does arm the timer: the guard is ``_started``, not the path that
        set it. See :attr:`_started`.
        """
        if self._started is None or not self._navigation_visible:
            return
        if self._clock_timer is None and self.is_running:
            self._clock_timer = self.set_interval(CLOCK_INTERVAL_S, self._tick_clock)

    def _tick_clock(self) -> None:
        """The card's ONE repaint point while it is live.

        Three things ride this tick, and none of them may schedule a repaint of
        its own: the composing row's byte clock, the running row's duration,
        and the coalesced live-output buffer. The last is why the bit exists —
        bash re-sends its whole accumulated output every 500 ms and a `yes`
        loop would otherwise repaint a growing widget twice a second forever.
        """
        if self._state == "composing":
            self._render_composing()
            return
        if self._state != "running":
            # Belt for a clock that outlived its row: every settle path calls
            # `_settle_live`, so this should be unreachable.
            self._stop_clock()
            return
        # The imagegen band's rate follows focus and the expansion state, both
        # of which can move without an event this card receives — this tick is
        # the cheapest place to notice (within the second) without wiring every
        # card into the app's focus fan-out. Idempotent and cheap when the
        # answer has not changed (see `_sync_frame_timer`).
        self._sync_frame_timer()
        # The duration is on the row whether or not output moved, so the tick
        # always REPAINTS a running card — the clock IS the "not hung" signal
        # and skipping the paint would freeze it.
        grew = self._live_dirty
        self._live_dirty = False
        # …but only a tick that took new output can have changed the card's
        # HEIGHT, and only a height change concerns the container. Collapsed,
        # the card is one row and cannot reflow anything at all; expanded with
        # nothing new, the gap work below would run once a second per open card
        # — a linear `_blocks.index` scan — to re-settle a layout that did not
        # move.
        if not self._expanded or not grew:
            self._refresh_row()
            return
        parent = self.parent if isinstance(self.parent, TranscriptView) else None
        self._refresh_row()
        if parent is None:
            return
        # A card that changed height changes the gap its neighbours need, above
        # as well as below (see `refresh_gap_around`).
        #
        # It does NOT scroll. Keeping the tail in view as a live card grew was
        # sampled and re-pinned here, which made this a third private copy of
        # the sticky-bottom rule. `TranscriptView` now follows its own extent
        # (`_size_updated`), so a growing card is anchored by the same state
        # machine as a streaming message — and, unlike the copy, honours the
        # release when the reader has scrolled up to read.
        parent.refresh_gap_around(self)

    def on_mount(self) -> None:
        """Start the clock for a card that was mounted already RUNNING.

        The common path — a call the model dictated — starts it in
        :meth:`begin_running`, but a card built straight from
        ``tool_execution_start`` (a provider that never streams a compose
        event, or a replayed batch) is constructed running and mounted after,
        and ``__init__`` has no message pump to schedule against.
        """
        if self._profile_action is not None:
            self.post_message(self.ProfileActionCheck(self))
        if self._state in ("running", "composing"):
            self._start_clock()

    def _stop_clock(self) -> None:
        """Retire the clock; the row is about to become something else."""
        if self._clock_timer is not None:
            self._clock_timer.stop()
            self._clock_timer = None

    def _settle_live(self) -> None:
        """Stop the clock and drop the streamed tail: the real result is here.

        The live buffer is a stand-in for a result that had not arrived. Once
        it has, keeping the tail would leave the card holding two accounts of
        the same output — and the streamed one is the truncated, out-of-date
        one.

        The imagegen error text is the ONE thing that survives the clear: a
        provider that reported a failure on its last streaming update (and
        then said nothing else) must still have its words on the failure body,
        and the update that carried them is gone by now. The view itself goes —
        its numbers describe an execution that has ended.
        """
        self._stop_clock()
        self._stop_frame_timer()
        if self._imagegen_live is not None:
            # Retained semi-independently: the type can arrive WITHOUT a
            # sentence (the already-finished conflict is the reason the frozen
            # contract allows it), and losing it here would drop the note the
            # failure body owes.
            if self._imagegen_live.error:
                self._imagegen_error = self._imagegen_live.error
            if self._imagegen_live.error_type:
                self._imagegen_error_type = self._imagegen_live.error_type
        self._imagegen_live = None
        # The latched cancel interim describes an execution that has ended:
        # the settle's own account is the word now (design round 1, D1).
        self._imagegen_cancel_hold = None
        self._live = []
        self._live_advisory = None
        self._live_dropped = 0
        self._live_elided = False
        self._live_dirty = False

    # -- the imagegen variant's timers and fields ---------------------------

    def _absorb_imagegen_payload(self, details: dict[str, Any] | None) -> None:
        """Retain the imagegen payload a settle's own ``details`` carry.

        Called from EVERY settle class that can carry one — done, failed and
        interrupted — because the finished conflict (``media_already_completed``)
        is not an error-class fact: the wire freeze may settle it as done,
        interrupted or error, and the note must survive whichever arm lands
        (reviewer F1 / QA Q1). ``_settle_live`` already retained anything the
        live updates carried; this read runs after it, so a details-carried
        payload wins as the fresher account — the precedence
        :meth:`_absorb_result` documents. Retirement
        (``_retire_live_tool_cards``) has no result to read and therefore
        passes nothing; whatever the live updates retained is all there is.
        """
        if not self._is_imagegen():
            return
        settled = imagegen_mod.live_from_details(details)
        if settled.error:
            self._imagegen_error = settled.error
        if settled.error_type:
            self._imagegen_error_type = settled.error_type

    def _is_imagegen(self) -> bool:
        """Whether this card wears the image-generation live variant.

        Keyed off the CURRENT name, re-read on every call: :meth:`begin_running`
        can replace a dictation fragment with the real call, and the variant
        must follow the name it ends up with. One predicate and one detection
        set (`imagegen.IMAGE_GEN_TOOLS`) — a rename or a second call shape is a
        one-line edit there and every renderer follows.
        """
        return imagegen_mod.is_image_gen_tool(self.tool_name)

    def set_live_details(self, details: object) -> None:
        """Adopt the structured live fields of a streaming update (imagegen).

        The snapshot REPLACES the last one, matching ``set_partial_detail``'s
        documented contract: a producer re-sends current state per update and
        stops sending a field when it stops applying (a queue position stops
        appearing once the request is running). Absence is thus an answer, not
        a gap to backfill — and the card renders the reduced state rather than
        a stale field.

        Non-imagegen cards return before parsing: the adapter is this surface's
        one reader for these keys, and no other tool's updates should cost a
        dict walk for a variant they do not have.

        Marking only; no repaint. The card's own timers own the cadence — the
        1 Hz clock for the row and the elapsed reading, the frame timer for the
        band — exactly as `set_live_advisory` documents for its line.
        """
        if not self._is_imagegen():
            return
        previous = self._imagegen_live
        view = None if details is None else imagegen_mod.live_from_details(details)
        if view is not None and view.state == imagegen_mod.STATE_CANCELLING:
            # First sight of the interim (and every refresh while the producer
            # still says it): latch it. From here a later update must not
            # un-say the acknowledged stop — the cancel flow's terminal-stage
            # emit (`cancelled`) arrives one turn before the result and
            # previously reverted the word, re-armed the hint and un-filled
            # the bar (design round 1, D1).
            self._imagegen_cancel_hold = view
        elif view is not None and self._imagegen_cancel_hold is not None:
            # Latched: the held word and the graphic state it carried are
            # pinned over this update's, which still contributes every other
            # field — new facts are spoken, the interim is not unspoken. The
            # pin ends where the live view itself does, at the settle
            # (`_settle_live`), which repaints from the result alone.
            view = replace(
                view,
                state=self._imagegen_cancel_hold.state,
                fraction=self._imagegen_cancel_hold.fraction,
            )
        self._imagegen_live = view
        # An error carried by one update is retained past that update: the
        # failure body reads it after `_settle_live` clears the view, and a
        # producer that reported the fault on a single frame then went quiet
        # must not lose it. Absent fields keep the retained pair — the LIVE
        # display reads the snapshot (so a withdrawn error leaves the live
        # line), while retention only ever feeds the settle.
        if view is not None:
            if view.error:
                self._imagegen_error = view.error
            if view.error_type:
                self._imagegen_error_type = view.error_type
        if view != previous:
            self._live_dirty = True

    def _imagegen_motion_wanted(self) -> bool:
        """Whether the graphic should be animating right now.

        Four conditions, and each one is a saving: the variant exists only on
        an imagegen card, the graphic only in the EXPANDED body (a collapsed
        row shows no canvas — it pays the interrupt hint, not 30 fps), the row
        must be on screen at all (`_navigation_visible`), and motion is the
        app-wide gate (`animation.motion_enabled`: the shimmer setting / env
        kill switch AND terminal focus — `animation.py`'s one answer to
        "should this surface be animating"). Anything else keeps the still
        canvas, which is the honest read.
        """
        from local_operator.tui.animation import motion_enabled

        return (
            self._is_imagegen()
            and self._state == "running"
            and self._expanded
            and self._navigation_visible
            and motion_enabled()
        )

    def _sync_frame_timer(self) -> None:
        """Arm / disarm the frame timer for the CURRENT state (idempotent).

        Textual timers cannot be re-rated in place, so a change replaces one —
        the same shape ``WorkingBlock._sync_rate`` uses, including NOT resetting
        the phase (`_frame_ms`): a collapsed-then-expanded card resumes the
        band where it was rather than jumping it. Cheap when the answer has not
        changed, which is what lets the 1 Hz clock call it on every tick.
        """
        if not self._imagegen_motion_wanted():
            self._stop_frame_timer()
            return
        if self._frame_timer is not None and self._frame_timer_ms == _IMAGE_FRAME_MS:
            return
        self._stop_frame_timer()
        if self.is_running:
            self._frame_timer_ms = _IMAGE_FRAME_MS
            self._frame_timer = self.set_interval(_IMAGE_FRAME_MS / 1000.0, self._tick_frame)

    def _stop_frame_timer(self) -> None:
        """Retire the band's timer; the phase survives for a later start."""
        if self._frame_timer is not None:
            self._frame_timer.stop()
            self._frame_timer = None
        self._frame_timer_ms = 0.0

    def _tick_frame(self) -> None:
        """Advance the band and repaint: the imagegen card's own 30 fps path."""
        self._frame_ms += _IMAGE_FRAME_MS
        self._refresh_row()

    def begin_running(
        self,
        tool_name: str,
        args: dict[str, object] | None,
        intent: str | None,
        started_at: float | None = None,
    ) -> None:
        """Adopt a composing row as the real execution of the call it announced.

        The same widget rather than a fresh one: the composing row already sits
        in the transcript in the right place, and replacing it would make the
        ledger flicker a row out and an identical row back in at the moment the
        call finally starts.

        ``started_at`` is the session's folded epoch for this call — the
        producer's own stamp of when the tool began — and it is what lets a
        re-delivered ``ToolStarted`` give the row back its TRUE age. Without it
        the re-entry had only two options, both wrong: restart the clock from
        the re-entry instant (`0s` on arrival, ticking from the switch), or keep
        the clock withheld because no surface ever learned when the call began.
        A live row and the switched-to row for the same call now share one
        anchor rather than differing by event→handler latency.
        """
        self._stop_clock()
        # A card restored onto the screen mid-execution (`restore(state="running")`)
        # holds ``_started=None`` DELIBERATELY whenever NOBODY learned when the
        # call began, so it refuses to invent an elapsed time. A re-delivered
        # ``ToolStarted`` reaches exactly that card — `/resume` onto the running
        # turn, or a switch away and back replaying the owner's live seed — and
        # restarting the clock here would fabricate `0s` at arrival, tick from
        # the RESUME instant, and settle the receipt to "time since the
        # command" instead of the call's life.
        #
        # So the withheld clock survives re-entry, and it is *filled in* when
        # the call's start is knowable after all (a `started_at` epoch): the
        # row's own zero is then the call's, not the viewer's. The two are the
        # same rule, not two arms — a card with no zero and no epoch stays
        # clockless, which is the honest rendering for a legacy producer.
        clockless = self._state == "running" and self._started is None and started_at is None
        # Whether this call PROMOTES the row: the two things that decide whether
        # the spine may move because of it (see the invalidation at the end).
        # ``queued`` counts, and it is the state that needs it most: a call that
        # waited behind a long sibling spent that whole wait NOT contributing a
        # name to the shared column (``contributes_name``), so the moment it
        # starts is the moment a long MCP name has to widen that column.
        was_composing = self._state in ("composing", "queued")
        # The name comes from the EXECUTION, not from the announcement. The first
        # compose event fires on the first name fragment — deliberately, so the
        # row appears immediately — and a provider that splits `write` into `wr`
        # and `ite` would otherwise leave `wr` on the settled row forever, in the
        # ledger, on the icon, and in the summary built from it.
        renamed = tool_name != self.tool_name
        self.never_sent = False
        self.tool_name = _strip_control_sequences(tool_name)
        # The duration clock RESTARTS here. `_started` was set when the row was
        # mounted, which for an adopted row is when the model began dictating —
        # so a `write` that executed in 0.1s settled as `✓ 2.4s`, and on the
        # reported 1m41s case would have read `✓ 101s`. Two receipts on one
        # ledger would then be measuring different things with no way to tell
        # which from the row. Unless the clock was withheld (above): a clockless
        # card has no zero to restart from.
        #
        # The restart is also the reason the epoch has to be threaded THIS far
        # rather than only into `restore`: a switch back re-delivers the seed's
        # start event through the event controller, which reaches this method on
        # the very card `restore` just restored. Seeding only one of the two
        # left the other resetting the row to zero — the reported frame.
        if started_at is not None:
            self._started = monotonic_from_epoch(started_at, clock=self._clock)
        else:
            self._started = None if clockless else self._clock()
        self._set_peer_cycle_communication(None)
        self._state = "running"
        # A row this method adopts may have been SETTLED before its call
        # started. Two routes reach here that way: a replayed row the reveal
        # path ``restore``d from the transcript, and — since the producer grew
        # terminal compose frames — a row a never-run verdict settled on one of
        # two calls sharing an id, whose twin then executed. The live classes
        # are ASSERTED rather than assumed for the reason the
        # ``restore(state="running")`` arm documents: ``mark_done`` removes
        # ``tool-running`` and nothing else, so a card that arrived wearing
        # ``tool-error`` or ``tool-interrupted`` would keep that tint on the row
        # the user is watching execute.
        self.remove_class("tool-interrupted", "tool-error", "tool-success")
        self.add_class("tool-running")
        # The failure TEXT goes with the failure TINT. A row revived by this
        # method may have been settled as an error first (a never-run verdict on
        # one of two calls sharing an id, whose twin then executed) — leaving
        # `_error` set would keep the danger line from the verdict inside the
        # expansion, over a call that is running fine, and keep `hasDetails`
        # true because of it. Not visible on the summary today, which is why it
        # is cleared here rather than left as a trap.
        self._error = ""
        # Un-finalized for the same reason as the restore arm: a settled card
        # answers ``settled_rows()``, and the transcript's spacing and scroll
        # accounting read that number. Only the row's own repaint is at stake
        # here, and every settle path finalizes again.
        self._finalized = False
        # The same construction the constructor uses, so an adopted row is
        # byte-identical to one that had never been a composing row — including
        # taking the ARGUMENTS rather than the intent (see the constructor for
        # why the receipt keeps the fact).
        self._summary = _strip_control_sequences(_summary_from_args(self.tool_name, args or {}))
        self._args = dict(args or {})
        self._live = []
        self._live_dropped = 0
        self._live_elided = False
        self._live_dirty = False
        # THE INVARIANT: `_compose_facts` is non-empty exactly while `_summary`
        # is the one built FROM it. `_build_row` reads it as "this row's summary
        # is boilerplate plus two moving numbers, so shed the boilerplate before
        # you truncate the numbers" — a ladder that is right for a composing row
        # and catastrophic for any other, because on any other row it sheds the
        # SUMMARY and keeps the numbers.
        #
        # Nothing cleared it here, so it stayed set for the whole life of the
        # card, and the ladder fires whenever `width < _label_min_width()` — a
        # threshold computed FROM the summary's own length. Measured at 80
        # columns: a 75-character command needs 97, so every bash row in the
        # ledger, running AND settled, painted `199 B · 1s` where its command
        # belonged. `read` and `grep` escaped only because a path summary is
        # short enough to clear the threshold; the defect was never about bash,
        # it was about any summary longer than the frame.
        #
        # The `· 1s` was the same bug's other half: the frozen compose clock,
        # last ticked before dictation ended, sitting beside the real duration
        # in the status column and disagreeing with it. One row, two clocks,
        # neither labelled — and the one the eye reached first was the wrong one.
        self._compose_facts = ""
        # The EXECUTION's intent supersedes whatever the announcement carried,
        # for the same reason the name does: a partial intent scraped from a
        # still-streaming call is a draft, and this event carries the finished
        # one. Kept when the execution reports none, so a compose-time intent is
        # not thrown away by a provider that omits it on start.
        self.intent = clean_intent(intent) or self.intent
        # The same 1 Hz clock the composing row used, now counting EXECUTION.
        # Without it the duration on a running row is painted once, at zero,
        # and then holds still for the whole call — which is the frame this
        # change exists to stop producing, since a timer that never moves is
        # indistinguishable from a hung command. A clockless card starts no
        # timer at all: its tick cannot paint a duration (see `_elapsed`) and
        # would only burn a repaint per second.
        if not clockless:
            self._start_clock()
        # A promotion can move the ledger's shared name column, and nothing else
        # here will say so. `contributes_name` is False while the row is
        # dictating and True once the call it names has started, so THIS is the
        # moment a long MCP name starts counting towards the spine — the exact
        # inverse of the transition `set_composing` already answers, and for the
        # same reason: without it the row keeps the column it did NOT earn (the
        # card is mounted and dictated at the floor) and paints its own name
        # truncated (`list_va…`) for the rest of the session. A hover cannot
        # repair it either — `_refresh_row` re-fits the row at the stale
        # column — so the only cure would be an unrelated later resync.
        #
        # After every field above, so the derivation sees the RUNNING row and
        # the broadcast repaints it from its final state: this runs inside the
        # one event that promotes the card, so no frame is composited between
        # the column moving and the rows being told.
        if was_composing or renamed:
            parent = self.parent
            if isinstance(parent, TranscriptView):
                parent.invalidate_name_col()
        self._refresh_row()
        # A row that was QUEUED and expanded before it started is already
        # showing a body, so the band's timer is due the moment the call runs;
        # the check is idempotent for every other transition.
        self._sync_frame_timer()

    def set_live_advisory(self, advisory: str | None) -> None:
        """Paint (or clear) the live memory advisory as a persistent state line.

        A SEPARATE channel from :meth:`set_partial_detail` on purpose: the
        advisory is the harness talking, not the command's output, so it must not
        share the output buffer's tail cap or its drop marker (design review D1).
        Setting it does not by itself repaint — the card's own 1 Hz tick does,
        like every other live change — but it marks the card dirty so a tick that
        takes new output also re-lays the height the extra row needs.

        ``None`` clears it. The producer calls this with the latch's line on
        every update while the condition holds and stops sending it once cleared.
        """
        if advisory == self._live_advisory:
            return
        self._live_advisory = advisory
        self._live_dirty = True

    def set_partial_detail(self, detail: str) -> None:
        """Take the tool's output SO FAR into the card's live view.

        The payload is a SNAPSHOT, not a delta: bash — the only producer of
        ``on_update`` in the codebase — re-sends its whole accumulated stdout
        and stderr every 500 ms, so each call REPLACES the buffer. Appending
        would duplicate the entire output on every update.

        Two bounds, both load-bearing under a chatty command:

        * only the last :data:`LIVE_INGEST_CHARS` of the payload are parsed, so
          the per-update cost stops growing with the total output. Without it a
          command that has printed 40 MB is 40 MB of ``splitlines()`` twice a
          second, and only the tail could ever have been displayed anyway.
        * only the last :data:`LIVE_MAX_LINES` lines are kept, so the widget's
          height is bounded no matter what the command does.

        The card does NOT re-parse bash's ``--- stdout ---`` / ``--- stderr ---``
        banners into separate streams. They already distinguish the two, the
        settled expansion shows the identical framing so the card does not
        change vocabulary when the call ends, and a card that understood one
        tool's private format would silently mangle the next producer's.

        Nothing is repainted here. The tick owns the repaint (see
        :meth:`_tick_clock`); this only marks the buffer dirty.
        """
        if self._state != "running":
            return
        # An exact drop count is only knowable when the WHOLE payload was
        # parsed. Past the slice the card has not seen the earlier output and
        # must not put a number on it: unfixed, a `seq 100000` snapshot showed
        # `… 10903 earlier lines` — the lines dropped from the 64 KB tail, not
        # the 99981 actually missing. A marker that quantifies what it cannot
        # count is worse than one that admits the gap, because it reads as a
        # measurement.
        elided = len(detail) > LIVE_INGEST_CHARS
        if elided:
            detail = detail[-LIVE_INGEST_CHARS:]
        lines = [
            _strip_control_sequences(line.rstrip()) for line in detail.expandtabs(4).splitlines()
        ]
        while lines and not lines[-1]:
            lines.pop()
        if not lines:
            return
        # Counted from the SNAPSHOT's own line count, not accumulated across
        # updates: each payload is the whole output, so the number of lines
        # scrolled off is a property of this payload alone. Accumulating would
        # multiply the count by the number of updates.
        self._live_elided = elided
        self._live_dropped = max(0, len(lines) - LIVE_MAX_LINES)
        self._live = lines[-LIVE_MAX_LINES:]
        self._live_dirty = True

    def _absorb_result(self, result_text: str, details: dict[str, Any] | None) -> None:
        """Capture the expansion payload and diff counters.

        Web search is rendered from structured details, not the model-facing
        text: the latter is deliberately token-capped, while the expansion
        must reliably retain every candidate's page name, URL, and snippet.
        Write/edit tools prefer their rendered diff; all other tools expand to
        cleaned result text.
        """
        # The imagegen variant's SETTLED read of the adapter happens through
        # the shared helper, which every settle class calls — see its
        # docstring for the precedence and why the finished conflict cannot
        # be an error-arm-only concern.
        self._absorb_imagegen_payload(details)
        # Launch producers stamp the job ID themselves. A wait/hub reporting
        # the same ID is not a new launch in the current user scope; no code,
        # command output or nested eval body is inspected to invent one.
        job_id = details.get("job_id") if isinstance(details, dict) else None
        if self.tool_name in ("task", "bash", "eval"):
            self.internal_work_job_id = (
                job_id if isinstance(job_id, str) and job_id.strip() else None
            )
            jobs = details.get("jobs", ()) if isinstance(details, dict) else ()
            self.internal_work_job_ids = (
                tuple(
                    job["job_id"]
                    for job in jobs
                    if isinstance(job, dict)
                    and isinstance(job.get("job_id"), str)
                    and job["job_id"].strip()
                )
                if isinstance(jobs, (list, tuple))
                else ()
            )
        self._added, self._removed = _diff_counts(details)
        # Reset per result, like the flags below and for the same reason: a card
        # written once is still rebuilt from a payload, and neither of these may
        # be inherited from a previous body.
        self._is_send = self.tool_name.lower() == "send"
        self._delivery_failed_reason = _failed_delivery_reason(details) if self._is_send else ""
        # THE MODE MARKER this row's summary was built with, read from the same
        # function that built it: the two readers of the ``<marker> · <word> · ``
        # form (the double-word guard and the amber ink run) must ask about the
        # marker this row actually has, not about a list of the ones we thought
        # of (agent review round 2, MINOR-1).
        self._send_mode_marker = ""
        if self._is_send:
            # Re-read (in the same language) whenever the summary is recomposed
            # -- see `_compose_send_summary` -- so a live language switch never
            # pairs a translated summary with an old-language marker.
            self._send_mode_marker = _send_mode_word(self._args)
        if self._is_send:
            # Re-derived from the arguments every time, so a card that settles
            # twice (a replay over a live row) never stacks outcome words. The
            # delivery word wins over the model-switch one: one result cannot be
            # both, and reading the nested delivery state first is what keeps a
            # future switch arm from claiming a send row.
            self._send_summary_details = details
            self._compose_send_summary()
        # Reset per result, with the fetch flags below and for the same reason: a
        # card is written once, but a rebuilt card must never inherit the previous
        # body's partial state.
        # A key named for the payload, never a bare ``partial``: the mobile
        # projection writes a STRING under that name (``mobile/projection.py``),
        # and a truthy string here would paint the partial marker on an unrelated
        # tool the day some path forwards those details into a card (review round
        # 2, R2-5).
        self._partial = (
            bool(details.get("partial_result")) if isinstance(details, Mapping) else False
        )
        # The reset twin of the flag above, read the same defensive way and
        # reset per result for the same reason: a rebuilt card must never
        # inherit it from a previous body, and the key is written only by
        # ``tools/eval.py``.
        self._kernel_reset = (
            bool(details.get("kernel_reset")) if isinstance(details, Mapping) else False
        )
        # A STOP THE OWNER ACCEPTED WITHOUT CONFIRMING ITS EXIT (UX round 2, U6).
        # The result is a success — nothing failed and nothing was refused — but
        # the stop had not happened when the tool gave up waiting, so the row may
        # not paint the completed-stop `✓`. Both halves are read from the tokens
        # the sessions tool already publishes on its details
        # (``tools/builtin._sessions_stop``): ``op`` names the tool's own op and
        # ``method`` is the ladder's machine category, so no other tool's payload
        # can set this and no prose is parsed. A rebuilt card reads it from the
        # same payload, exactly like the two flags above.
        self._stop_pending = (
            isinstance(details, Mapping)
            and details.get("op") == "stop"
            and details.get("method") == "pending"
        )
        self._absorb_bridge(details)
        self._compose_output(result_text, details)
        from local_operator.profile_actions import ProfileAction

        raw = details.get("profile_action") if isinstance(details, Mapping) else None
        try:
            action = ProfileAction.model_validate(dict(raw)) if isinstance(raw, Mapping) else None
        except ValueError:
            action = None
        self.set_class(action is not None, "profile-action-card")
        if action != self._profile_action:
            self._profile_action = action
            self._profile_action_state = "unavailable"
            self._profile_action_checked = False
            self._profile_action_source = None
            self._profile_action_live = None
        # Persisted descriptors/verified flags are display data, not live proof.
        if action is not None and self.is_mounted:
            self.post_message(self.ProfileActionCheck(self))

        diff = details.get("diff") if isinstance(details, Mapping) else None
        # Canonical follower details are immutable sequences, not concrete
        # lists. They still carry the same unified diff as the live executor.
        if isinstance(diff, Sequence) and not isinstance(diff, (str, bytes)) and diff:
            self._diff = [str(line) for line in diff]
        else:
            self._diff = None
        omitted = details.get("diff_truncated_rows") if isinstance(details, Mapping) else None
        self._diff_omitted = omitted if isinstance(omitted, int) and omitted > 0 else 0
        full = details.get(DIFF_FULL_KEY) if isinstance(details, Mapping) else None
        self._diff_full = full if isinstance(full, Mapping) else None
        self._full_diff_rows = None
        self._full_diff_shown = False

    def _compose_output(self, result_text: str, details: dict[str, Any] | None) -> None:
        """Compose ``self._output`` from a result, in the ACTIVE language.

        Split out of :meth:`_absorb_result` so a live language switch can run it
        again: the web_search and web_fetch rows (``Fetched:``/``Rendered:``,
        the search hint) are catalogue text composed into plain strings, so a
        card settled before ``/language`` would otherwise keep the old language
        under a header that already repainted (PR #4360 round 1, R1/Q1/D1).
        The inputs and the locale they were composed under are remembered, and
        :meth:`_refresh_localized_output` recomposes at paint time when the
        locale moved. Everything here must stay a pure function of
        ``(result_text, details, args)`` for that to be safe — side effects that
        must happen once per result belong in :meth:`_absorb_result`.
        """
        name = self.tool_name.lower()
        search_rows = _search_result_rows(details) if name == "web_search" else []
        search_output = [row.text for row in search_rows]
        fetch_rows: list[_HeaderRow] = []
        # A web_fetch (and a `read <url>`, which records tool_name "read" but
        # carries a fetch's details shape) leads with structured header rows and
        # then the rendered preview body, so the card shows what was fetched and
        # a slice of the content, with the spill footer already inside the text.
        fetch_output: list[str] = []
        # Reset per result: a card is written once, but a rebuilt card must never
        # inherit the previous body's reflow permission.
        self._fetch_statement = False
        self._fetch_reported_retry_after = False
        if not search_output and _is_fetch_details(name, details):
            # Bound once: everything below reads the same mapping, and the
            # narrowing has to survive the type checker to keep the guards
            # readable (one alias instead of an isinstance per key).
            fetch_details = details if isinstance(details, Mapping) else {}
            fetch_rows = _fetch_result_rows(details)
            fetch_header = [row.text for row in fetch_rows]
            if fetch_header:
                # D1: the structured rows above OWN the metadata (status, final
                # URL, method, ctype, cache), so strip the model-facing preview's
                # own leading header block before showing the body — otherwise the
                # card prints the same four fields twice. The model-facing text
                # keeps its header (the model benefits from the status line); this
                # is purely the CARD's presentation, mirroring how web_search lets
                # its structured rows replace, not duplicate, the model text.
                body = _strip_fetch_header(self._clean_output(result_text))
                # D5: a TERMINAL failure has no HTTP status to lead with, and its
                # body IS the tool's diagnosis — the same sentence the settled row
                # already shows. Promoting it to the card's danger row is the same
                # move `_strip_fetch_header` makes for the response family (the
                # lead becomes a structured row, the body keeps the rest), and it
                # adds no wording: the sentence is the tool's own.
                terminal = isinstance(fetch_details.get("failure_kind"), str)
                # A failure with NO response — a stall or a transport throw —
                # carries neither ``render_method`` nor ``final_url``, so this is
                # the exact test for "the body below is OUR diagnosis, not the
                # origin's bytes" (``service.py`` only builds an explanation when
                # no response arrived). It is deliberately NOT ``terminal``
                # alone: that is true for every classified non-2xx too, and a
                # 404/500/429's body is the ORIGIN's own response, kept verbatim
                # on purpose — re-flowing it would change what the card claims
                # the origin sent (design review round 2, D6, which caught this
                # flag re-wrapping a 404/500 body round 1 had proved
                # byte-identical).
                terminal_no_response = terminal and "render_method" not in fetch_details
                if terminal_no_response and body:
                    if not fetch_header[0].startswith("⚠ "):
                        fetch_header = [f"⚠ {body[0]}"] + fetch_header
                        body = body[1:]
                    while body and not body[0].strip():
                        body.pop(0)
                # D3: only a body that is OUR prose may be re-wrapped at paint
                # time — the replaced challenge statement, or a no-response
                # failure's diagnosis. Origin content is painted as it arrived.
                self._fetch_statement = (
                    fetch_details.get("failure_kind") == "blocked" or terminal_no_response
                )
                # D13: ``_header_line`` emits the §3.4 interval sentence ONLY for a
                # failure whose ``retry_after_s`` it parsed, so this key is the
                # exact precondition for the body painter's per-line carve-out —
                # no card that reported no interval can reflow a body line.
                self._fetch_reported_retry_after = bool(fetch_details.get("retry_after_s"))
                fetch_output = fetch_header + [""] + body
        # Localized `places` summary: status sentences, place rows, consent
        # prompt/progress hints all resolve from `places.*` in the active locale
        # (never model-facing `details.message` prose). Wrapped to the detail
        # column's narrowest budget so `_append_output_body` never crops them.
        places_output: list[str] = []
        if name == "places":
            from local_operator.tui.places_presentation import (
                is_places_details,
                places_card_rows,
            )

            if isinstance(details, Mapping) and is_places_details(details, name):
                max_cells = max(24, min(72, (self.size.width or 80) - 10))
                for _kind, line in places_card_rows(details):
                    places_output.extend(wrap_cells(line, max_cells))
        # Remembered so the body painter and the rest-visibility rule can select
        # the fetch presentation without re-inspecting details every repaint.
        self._is_fetch_card = bool(fetch_output)
        self._output = (
            search_output or fetch_output or places_output or self._clean_output(result_text)
        )
        # What each structured row IS, keyed by the exact text composed for it
        # just above (in this call, in this language). The body painters style
        # by this, never by matching a row's localized lead.
        marked = search_rows if search_output else fetch_rows if fetch_output else []
        self._header_marks = {row.text: row for row in marked if row.kind}
        # Only cards whose rows carry catalogue text need recomposing; a plain
        # output is the tool's own bytes and is never re-derived.
        self._localized_output_inputs = (
            (result_text, details) if (search_output or fetch_output or places_output) else None
        )
        self._output_locale = active_locale()

    def _compose_send_summary(self) -> None:
        """Build the settled send row's summary, in the active language."""
        details = self._send_summary_details
        base = _strip_control_sequences(_summary_from_args("send", self._args))
        self._summary = _delivery_outcome_summary(
            _switch_outcome_summary(base, details), self._args, details
        )
        self._send_delivery_code, self._send_switch_code = _send_outcome_codes(
            base, self._args, details
        )
        self._send_summary_built = self._summary
        self._send_summary_locale = active_locale()
        self._send_mode_marker = _send_mode_word(self._args)

    def _compose_never_sent_summary(self) -> None:
        """``never sent · <size> composed``, in the active language.

        One composer for both endings that settle a never-sent row (retirement
        and the terminal-frame path), recording what it built so
        :meth:`_refresh_localized_summary` can repaint the record after a live
        language change -- the row is terminal, so nothing else ever rewrites it.
        ``_compose_facts`` keeps feeding the label-shed ladder.
        """
        self._compose_facts = _compose_record(self._compose_bytes)
        self._summary = _never_sent_text(self._compose_bytes, self._compose_facts)
        self._never_sent_built = self._summary
        self._never_sent_locale = active_locale()

    def _refresh_localized_summary(self) -> None:
        """Recompose a settled send summary when the language changed since.

        Only the summary THIS card composed: a later writer (a bridge or
        compose path rewriting ``_summary``) owns its own text and is left as is.
        """
        if (
            self._is_send
            and self._send_summary_built
            and self._summary == self._send_summary_built
            and self._send_summary_locale != active_locale()
        ):
            self._compose_send_summary()
        elif (
            self._never_sent_built
            and self._summary == self._never_sent_built
            and self._never_sent_locale != active_locale()
        ):
            self._compose_never_sent_summary()

    def _refresh_localized_output(self) -> None:
        """Recompose structured result rows when the language changed since."""
        inputs = self._localized_output_inputs
        if inputs is not None and self._output_locale != active_locale():
            self._compose_output(*inputs)

    def _clean_output(self, result_text: str) -> list[str]:
        """Normalise the result into displayable rows (empty = nothing to show).

        A single-line result that merely repeats the summary carries no new
        information, so the card stays inert rather than advertising an
        expansion that reveals what is already on screen.
        """
        if not result_text:
            return []
        lines = [
            _strip_control_sequences(line.rstrip())
            for line in result_text.expandtabs(4).splitlines()
        ]
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        if not lines:
            return []
        if len(lines) == 1 and lines[0].strip() == self._summary.strip():
            return []
        return lines

    # -- expansion ----------------------------------------------------------
    def can_expand(self) -> bool:
        """True when the card holds more than the one-line summary can show.

        Three sources: the plain result output, a write/edit diff (which can be
        present on its own — a new-file write's summary line is one sentence
        while its diff is the whole file), and a call that is STILL RUNNING.

        The third is what makes "show me what it is doing" reachable. A live
        card has neither output nor diff yet, so it used to answer an
        activation with ``⟨still running⟩`` and stay shut — which told the user
        the call was alive and then refused to say anything more about it,
        during precisely the stretch they wanted to look. It opens on its
        arguments (the command) plus whatever has streamed so far, and both are
        strictly more than the row can hold.

        Still deliberately NOT "or it has arguments" in the SETTLED states:
        that would make every row expandable and retire the inert-row answer
        (``⟨no output⟩``), which is a separate affordance decision. A finished
        call that printed nothing still cannot be opened to see what it ran;
        that gap is known.

        The imagegen variant's QUEUED state is the one live exception that is
        not ``running``: its body (the call's arguments, and whatever facts
        the producer sent) is strictly more than the row can hold, and it is
        exactly the stretch a user watching a slow batch wants to open onto
        (the state word itself is NOT repeated — the status cell says it; see
        the live body). Gated on the detection set, so every other tool's
        queued row keeps the inert-row answer (``⟨waiting…⟩``) unchanged.
        """
        return (
            bool(self._output)
            or bool(self._diff)
            or self._state == "running"
            or (self._state == "queued" and self._is_imagegen())
        )

    def _full_diff_offered(self) -> bool:
        """Whether the open card is a diff PREVIEW with rows still behind it.

        True on a settled write/edit card expanded at its first level whose
        preview hides rows -- past :data:`EXPAND_MAX_LINES`, or past the inline
        record's cap (``diff_truncated_rows``). The next activation then opens
        the whole diff instead of collapsing, so the reader reaches it with the
        gesture they already used (Enter/Space/click), not a new binding.
        """
        if (
            not self._expanded
            or self._full_diff_shown
            or self._full_diff_loading
            or self._state != "success"
        ):
            # While the read is in flight the next press collapses (below), so
            # the hint says so: nothing deeper is on offer until rows land.
            return False
        diff = self._diff or []
        if not diff:
            return False
        headers = (
            2 if len(diff) >= 2 and diff[0].rstrip() == "---" and diff[1].rstrip() == "+++" else 0
        )
        return len(diff) - headers > EXPAND_MAX_LINES or self._diff_omitted > 0

    def toggle_expanded(self) -> bool:
        """collapsed -> preview -> whole diff -> collapsed, for a long write/edit.

        Every other card keeps the base's two-state toggle unchanged.
        """
        if self._full_diff_offered():
            self._open_full_diff()
            return self._expanded
        if self._expanded:
            # Collapsing returns the card to its first level; the rows already
            # read stay cached, so reopening the whole diff costs no second read.
            # A press while the read is in flight collapses too (it used to be
            # swallowed, so the card looked dead): the read finishes into the
            # cache and opens nothing the reader has since closed.
            self._full_diff_shown = False
            self._full_diff_wanted = False
        return super().toggle_expanded()

    def _archived(self) -> bool:
        full = self._diff_full
        return bool(
            self._diff_omitted
            and full is not None
            and full.get("state") == "archived"
            and self.diff_call_id
        )

    def _open_full_diff(self) -> None:
        """Show every row: the archive's when it holds more than the inline record."""
        if self._full_diff_rows is None and self._archived():
            directory = self._diff_archive_directory()
            if directory is not None:
                self._full_diff_loading = True
                self._full_diff_wanted = True
                # The header hint turns to the collapse the next press now does.
                self._refresh_row()
                # `exit_on_error=False`: a fault after the read (the paint
                # below) must cost this card, never the whole TUI (review R).
                self.run_worker(
                    self._load_full_diff(directory),
                    group="tool-card-full-diff",
                    exclusive=True,
                    exit_on_error=False,
                )
                return
        self._show_full_diff()

    async def _load_full_diff(self, directory: Path) -> None:
        """Read the archive off the event loop (up to 4 MiB of rows), then paint.

        ``load_all_rows`` is the desktop routes' own membership proof: the call
        must be a persisted write/edit row of THIS session's transcript and the
        artifact must name this session and call. The session id is the
        directory's own name, the binding the child route uses. A refusal of
        any kind answers ``None`` and the level paints the inline record with
        its honest "N more" count -- never anything this card was not given.
        """
        try:
            rows = await asyncio.to_thread(
                diff_archive.load_all_rows, directory, directory.name, self.diff_call_id
            )
        except Exception:  # noqa: BLE001 - a broken read must not take the page down
            rows = None
        finally:
            self._full_diff_loading = False
        self._full_diff_rows = rows
        wanted, self._full_diff_wanted = self._full_diff_wanted, False
        try:
            if self._expanded and wanted:
                self._show_full_diff()
            elif self._expanded:
                self._refresh_row()  # the hint offers the next level again
        except Exception:  # noqa: BLE001 - a paint fault must not close the TUI
            _LOG.exception("tool card: painting the whole diff failed")

    def _show_full_diff(self) -> None:
        """Paint the whole diff, holding the preview's marker row in place.

        The first newly shown row lands on the screen row the ``… N more``
        marker occupied, so the reader sees the new rows appear exactly where
        they asked for them (UX round 1, U1). The card's top used to be
        revealed instead, which at the end of a preview is always above the
        viewport: the press scrolled the reader back to rows already read. A
        marker that is not on screen keeps the old reveal.
        """
        parent = self.parent
        held: int | None = None
        marker = self._diff_marker_row
        if isinstance(parent, TranscriptView) and marker is not None:
            held = parent.block_row_on_screen(self, marker)
        self._full_diff_shown = True
        self._refresh_row()
        if isinstance(parent, TranscriptView):
            parent.refresh_gap_after(self)
            if held is not None and marker is not None:
                parent.hold_block_row(self, marker, held)
            else:
                parent.call_after_refresh(lambda: parent.reveal_block(self))

    def _diff_archive_directory(self) -> Path | None:
        """The session directory whose transcript this card's row lives in.

        Asked of the nearest host that knows it -- a subagent page answers with
        the CHILD's directory, the app with the parent conversation's -- so a
        card never names a session itself. A card under neither answers ``None``.
        """
        for node in self.ancestors:
            resolve = getattr(node, "diff_archive_directory", None)
            if callable(resolve):
                found = resolve()
                return Path(found) if isinstance(found, (str, Path)) and found else None
        return None

    def _after_toggle(self) -> None:
        """An expand/collapse supersedes any earlier inert-row answer."""
        self._clear_notice(repaint=False)
        # The imagegen graphic exists only in the EXPANDED body, so this
        # transition is exactly when the band's timer earns its keep (and when
        # collapsing must stop paying for it) — see `_sync_frame_timer`.
        self._sync_frame_timer()

    def _on_inert_activation(self) -> None:
        self._flash_notice()

    def _has_activation_feedback(self) -> bool:
        return bool(self._notice)

    def _clear_activation_feedback(self) -> None:
        # A notice answers an activation on THIS row. Carrying it past blur
        # would leave "no output" looking like a permanent state.
        self._clear_notice(repaint=False)

    def _flash_notice(self) -> None:
        """Put the inert-row answer in the hint slot for a couple of seconds.

        A call still being DICTATED has no output yet but will; a call QUEUED
        behind a sibling has none yet either, for a different reason; a settled
        one never will. Saying which is the difference between "wait" and "there
        is nothing here", and the row is the only place the user is looking.

        ``composing`` and ``queued`` are the only live states that reach here. A
        running card expands — onto its command and its streamed output — so
        ``activate`` toggles it rather than falling through to this, and the
        ``⟨still running⟩`` answer belongs to the row that genuinely has nothing
        behind the affordance yet.
        """
        if self._state == "composing":
            self._notice = RUNNING_NOTICE
        elif self._state == "queued":
            self._notice = QUEUED_NOTICE
        else:
            self._notice = NO_OUTPUT_NOTICE
        self._refresh_row()
        if self._notice_timer is not None:
            self._notice_timer.stop()
            self._notice_timer = None
        if self.is_running:
            self._notice_timer = self.set_timer(NOTICE_SECONDS, self._clear_notice)
        # A card with no running message pump (built but not yet mounted, or a
        # unit test holding one directly) has no clock to schedule against, and
        # `set_timer` would leave an unawaited coroutine behind. The notice then
        # simply persists until the next repaint — the right degradation for a
        # purely cosmetic timer, and never a crash.

    def _clear_notice(self, repaint: bool = True) -> None:
        """Retire the one-shot answer (no-op when there is none)."""
        if self._notice_timer is not None:
            self._notice_timer.stop()
            self._notice_timer = None
        if not self._notice:
            return
        self._notice = ""
        if repaint:
            self._refresh_row()

    # -- resize (TUI-017: rebuild the row when the width changes) -----------
    def on_resize(self, event) -> None:  # type: ignore[no-untyped-def]
        """Re-fit the row at the new width — or at a new shared column.

        Guarded on the WIDTH, because the card's content is a pure function of
        its state and the width it is folded to — a resize that only changed
        the HEIGHT reproduces the rows byte for byte. That is not a rare case:
        an expanded card's own content sets its height, so every expansion
        raises a Resize that landed straight back here. Measured on a session
        replay, this handler was a third of the ``_refresh_row`` calls: 645
        builds for 215 cards, ~366 ms.

        The other term is the ledger's shared name column, which the same claim
        needs and which the width cannot stand in for: a card authored before it
        was appended builds parentless, so it bakes the floor, and a fold hint
        promising the width it will be given made the width term report
        "unchanged" when it landed. See
        :meth:`ExpandableActionBlock._layout_moved`.
        """
        size = getattr(event, "size", None)
        if size is not None and not self._layout_moved(size.width):
            return
        self._refresh_row()

    # -- text selection (TUI-021) -------------------------------------------
    #: The icon field on the summary row: the per-tool glyph and its separator,
    #: which every rung of :meth:`_build_row` writes as ``icon + " "`` and every
    #: width budget in this file counts as ``+ 2``.
    ICON_COLS = 2

    def copy_gutter(self, index: int) -> int:
        """The icon field on the summary row; the expansion's indent below it.

        Both are gutter for the same reason, and the summary row's case is the
        one worth arguing. ``tool_icon`` returns a NERD FONT private-use
        codepoint (``\\uf120`` for bash), which is the strongest possible form
        of the failure a copy gutter exists to prevent: pasted into a bug report
        or an issue it is a replacement box, and it carries nothing the row does
        not immediately restate — the tool NAME is the next field along, in
        text. It is a fixed leading field on a single row, which is a gutter by
        the same test that makes ``NoticeBlock``'s kind glyph one, and treating
        the two differently would have been the inconsistency.

        The rest of the row stays: name column, what ran, outcome glyph and
        duration are the receipt, and a user who selects a settled row wants it.

        Below the summary, every row is written by
        ``_append_input_body``/``_append_output_body``/``_append_search_body``/
        ``_append_diff_body``/``_append_live_body``, each of which opens with
        ``"\\n" + " " * detail_indent(...)`` — :data:`OUTPUT_INDENT` at the plain
        spine, plus the fold step the row itself took. That indent is the card's
        own layout, and it is the thing standing between a copied stderr and a
        paste that goes straight into a bug report — or, for a diff, between
        ``+ added`` and something ``git apply`` will not read.

        The summary row's field also carries :data:`ROW_INDENT`, the cell that
        keeps the icon off the left wall of the card's own fill. It is layout
        for exactly the same reason the icon is — drawn by this widget, meaning
        nothing outside it — so it leaves with the icon rather than turning up
        as a leading space in a pasted receipt. It is read back off the built
        row rather than assumed, because the indent is given up on a narrow
        ledger (:data:`ROW_INDENT_MIN_WIDTH`) and a gutter that over-counts
        would eat the first character of the tool's name.
        """
        if index != 0:
            return detail_indent(self._built_width, self.fold_depth)
        return self._row_indent() + self.ICON_COLS

    def _row_indent(self) -> int:
        """Cells of left inset on the summary row AS BUILT.

        The width, not a state flag: the row is built at whatever width the
        pane gives it, so the gutter has to ask the same question of the same
        number the builder did. Delegates to the ledger's one derivation
        (:func:`row_indent`), which is what makes "a gutter can never disagree
        with the row it is measured against" true rather than aspirational — an
        over-count eats the first character of the tool's name, an under-count
        pastes a leading space into a bug report.
        """
        return row_indent(self._built_width, self.fold_depth)

    # -- rendering ----------------------------------------------------------
    def refresh_row(self, width: int | None = None) -> None:
        """Repaint at the current width — the ledger's shared column moved.

        Public because the transcript owns the name column and has to be able to
        say "re-render, the spine changed"; everything else about the row is the
        card's own business. ``width`` is the LANE the transcript published when
        its own width changed (:meth:`TranscriptView._refit_ledger_lane`) — the
        container's number, which outranks re-deriving one here because this
        row's own `Resize` is the notification that cannot be relied on.
        """
        self._refresh_row(width)

    def set_content(self, renderable: Any, *, layout: bool = True) -> None:
        """Apply the card; a whole-diff card is painted row by row (Q1).

        Only the level that can hold thousands of rows takes the lazy path,
        so every other card keeps the base's exact rendering.
        """
        if self._finalized:
            return
        if isinstance(renderable, Text) and self._expanded and self._full_diff_shown:
            self._content = renderable
            self.invalidate_row_measurements()
            self._lazy_rows = _LazyRows(renderable)
            self.refresh(layout=layout)
            return
        self._lazy_rows = None
        super().set_content(renderable, layout=layout)

    def render(self) -> Any:
        lazy = self._lazy_rows
        if lazy is not None:
            return lazy.content()
        return super().render()

    def render_line(self, y: int) -> Strip:
        """One row of the card; a whole-diff card renders only that row.

        A text selection paints through the base (its offsets span the whole
        visual); everything else asks :class:`_LazyRows` for the one row.
        """
        lazy = self._lazy_rows
        if lazy is None or self.text_selection is not None:
            return super().render_line(y)
        if self._dirty_regions:
            # The base would re-render every row here; the rows are rebuilt
            # lazily instead, and only the ones the compositor asks for.
            self._dirty_regions.clear()
            lazy.forget()
        return lazy.strip(self, y, self.size.width, self.visual_style)

    def _refresh_row(self, width: int | None = None) -> None:
        """Rebuild the card at its OWN width (D3).

        Width resolution walks from the most authoritative source down: a lane
        published by the container, the widget's laid-out size, its container,
        the app console, and only then :data:`FALLBACK_WIDTH`. Reaching the
        last step means there is no app to paint into yet, so the content is
        measured but not applied: ``_row_count`` — which the spacing and scroll
        accounting both read — stays truthful, and ``on_resize`` paints the real
        thing the moment there is a real width.

        A published lane that the row is ALREADY built at is a no-op: the
        container broadcasts to every mounted row on a lane change, and the
        rows that re-fitted themselves off their own `Resize` in the same pass
        have nothing left to redo.

        Finalization is bypassed deliberately: a resize or an expand must be
        able to re-fit a settled card, and the content it produces is a pure
        function of the card's state, never new history.

        The LAYOUT pass is asked for only when the row count moved. Textual's
        ``Static.update`` reflows by default and a reflow re-arranges the whole
        transcript — 7.8 ms across 173 widgets on a 161-block screen — but a
        card's footprint is its row count and nothing else: collapsed, the
        sheet pins it to ``height: 1`` and the row cannot reflow anything at
        all. Without this guard the 1 Hz clock on every running card, and every
        pointer crossing a card's edge, each reflowed the entire screen to
        repaint one row.
        """
        if width is not None and width > 0 and width == self._built_width:
            return
        # `fold_width(0)` walks size → container → the parent transcript's
        # scrollable content region, and returns 0 only when none of the three
        # can answer. That third rung is new and is what stops a card built
        # before its first layout pass from fitting itself to the whole
        # terminal (the console rung below) or to 80 columns: both are the
        # wrong column for a block inside the transcript, and the row visibly
        # re-fitted a frame later. The console rung is kept as the last resort
        # BEFORE the fallback because reaching it is also how this method
        # detects that there is no app to paint into at all.
        width = self.fit_width(width)
        detached = False
        if width <= 0:
            try:
                width = self.app.console.width
            except Exception:
                width = FALLBACK_WIDTH
                detached = True
        content = self._build_content(width)
        if self._profile_action is not None:
            state = self._profile_action_state
            message = {
                "available": _pa.available(shortcut="R"),
                "unavailable": _pa.unavailable(),
                "stale": _pa.stale(),
                "failed": _pa.failed(),
                "succeeded": _pa.reverted(),
            }.get(state, _pa.unavailable())
            if not self._profile_action_checked:
                message = _pa.checking()
            elif state == "pending":
                message = (
                    _pa.reverting()
                    if self._profile_activation_inflight
                    else _pa.check_status(shortcut="R")
                )
            record = _profile_copy(message)
            label = localized_display(
                record.text, source_locale=record.source_locale, technical_literals=("R",)
            ).plain
            content.append("\n    ")
            content.append(
                label,
                Style(
                    meta={"profile_revert": self._profile_action.action_id},
                    bold=state == "available",
                    underline=state == "available",
                ),
            )
        if self._profile_action is not None:
            reason = {
                "unavailable": _pa.unavailable_reason(),
                "stale": _pa.stale_reason(),
                "failed": _pa.failed_reason(),
            }.get(self._profile_action_state)
            if reason and self._profile_action_checked:
                # Fit raw text first; isolate each painted Urdu line afterward
                # so wrapping never strands an unmatched bidi control.
                record = _profile_copy(reason)
                for line in wrap_cells(record.text, max(1, width - 4)):
                    content.append("\n    ")
                    content.append(
                        localized_display(line, source_locale=record.source_locale).plain,
                        style=bindings.style("tool.row.chip_settled"),
                    )
        self._row_count = max(1, len(content.plain.splitlines()))
        if detached:
            return
        self._built_width = width
        # The shared column is the OTHER input this content was built from, and
        # the one a parentless build cannot read, so it bakes the floor. Recorded
        # beside the width because `ExpandableActionBlock._layout_moved` reads the
        # pair to decide whether this row still fits the ledger it landed in.
        self._built_name_col = self._name_col(row_body_width(width, self.fold_depth))
        moved = self._row_count != self._applied_rows
        self._applied_rows = self._row_count
        was_finalized = self._finalized
        self._finalized = False
        try:
            self.set_content(content, layout=moved)
        finally:
            self._finalized = was_finalized

    def _build_content(self, width: int) -> Text:
        """The card: the one-row summary, plus the CALL and its result expanded.

        The call comes FIRST, before the output, because it is the question a
        reader opens the card to answer. Reported from the field on an expanded
        bash card that listed exit code, stdout and stderr and never the
        command — leaving no state of the card, collapsed or expanded, from
        which a user could learn what had run.
        """
        # Before ANY read of ``_output`` this frame: a language switch since the
        # result settled must not leave its structured rows in the old language.
        self._refresh_localized_output()
        row = self._build_row(width)
        if not self._expanded:
            return row
        # A RUNNING card has no result to show and must not look like one that
        # came back empty. Its own block states the state and carries whatever
        # has streamed, and it takes precedence over the settled blocks, which
        # are empty at this point anyway.
        if self._state == "running" and self._is_imagegen():
            self._append_input_body(row, width)
            self._append_imagegen_live_body(row, width)
        elif self._state == "running":
            self._append_input_body(row, width)
            self._append_live_body(row, width)
        elif self._state == "queued" and self._is_imagegen():
            # The vocabulary's first state on the variant's own terms: the
            # call is announced and waiting for a slot, so there is a state
            # line (and nothing else — the blank body IS the wait).
            self._append_input_body(row, width)
            self._append_imagegen_live_body(row, width)
        elif self._state == "success" and self._diff:
            # A settled write/edit expands to its DIFF ALONE. The arguments are
            # the same change stated twice — `old_text`/`new_text` (or the
            # whole `content`) escaped into flat `\n`-ridden lines above a
            # unified diff that already shows every one of those bytes with
            # markers and colour — and the path is on the summary row. Painting
            # both buried the readable form under the unreadable one; the diff
            # is the record, so it is the whole expansion. A FAILED edit takes
            # the plain-output branch below (no diff was produced) and keeps
            # its argument block: there the args are the only account of what
            # was attempted, and the error only makes sense next to them.
            if self.tool_name.lower() in {"agent", "team"}:
                # Profile receipts are not file edits: their status, per-field
                # summary and exact revert call are part of the result, not
                # duplicate input. Keep them visible above the diff, wrapping
                # each authored line so the backup id cannot be clipped away.
                line_width, indent = self._detail_layout(width)
                receipt_style = bindings.style("tool.row.chip_settled")
                for source in self._output:
                    for line in wrap_cells(source, line_width):
                        row.append("\n" + indent + line, style=receipt_style)
            self._append_diff_body(row, width)
        elif self._bridge_view is not None and self._state in ("success", "error"):
            self._append_bridge_body(row, width)
        elif self.tool_name.lower() == "web_search" and self._output:
            self._append_input_body(row, width)
            self._append_search_body(row, width)
        elif self._is_fetch_card and self._output:
            self._append_input_body(row, width)
            self._append_fetch_body(row, width)
        elif (
            self._state in ("error", "interrupted")
            and self._is_imagegen()
            and imagegen_mod.provider_error_note(
                self._imagegen_error, self._imagegen_error_type, "\n".join(self._output)
            )
        ):
            # The imagegen failure WITH a provider payload the generic body
            # cannot already carry (see the helper). Same block order as the
            # generic failure body, one insertion.
            self._append_input_body(row, width)
            self._append_imagegen_failure_body(row, width)
        elif self._output:
            self._append_input_body(row, width)
            self._append_output_body(row, width)
        else:
            self._append_input_body(row, width)
        # The imagegen payload note rides EVERY settle class (reviewer F1 /
        # QA Q1): the finished conflict may arrive as done, interrupted or
        # error — the wire freeze decides — and the note must paint on any of
        # the three. The error/interrupted arm paints it inside its dedicated
        # body above; success owns no other imagegen body, so its note lands
        # here, last, after the standard receipt block.
        if self._state == "success" and self._is_imagegen():
            note = imagegen_mod.provider_error_note(
                self._imagegen_error, self._imagegen_error_type, "\n".join(self._output)
            )
            if note:
                self._append_imagegen_note(row, width, note[0])
        return row

    def _append_bridge_body(self, row: Text, width: int) -> None:
        """A settled Team Bridge card: target, body, outcome, then the internals.

        The generic expansion led with ``channel_id: bcv_…`` argument rows and
        the receipt's raw ``content``, so the one question a reader opens the
        card for — what was said, where, and was it seen — sat under the ids.
        This order answers it top-down; the ids remain, LAST, under a dim
        ``details`` label (the card's own expansion is the toggle: the TUI has
        no nested disclosure). The body is model/member-written markdown and is
        rendered through the transcript's own ``flatten`` so it reads like the
        prose it is.
        """
        view = self._bridge_view or {}
        dim = bindings.style("tool.args.dim")
        label_ink = bindings.style("tool.args.label")
        value_ink = bindings.style("tool.args.value")
        secondary = bindings.style("tool.bridge.detail_value")
        line_width, indent = self._detail_layout(width)
        headline = _strip_control_sequences(str(view.get("headline") or ""))
        for line in wrap_cells(headline, line_width) if headline else []:
            row.append("\n" + indent, style=dim)
            row.append(line, style=value_ink)
        body = str(view.get("body") or "")
        if body.strip():
            for line in self._bridge_markdown_rows(_strip_control_sequences(body), line_width):
                row.append("\n" + indent, style=dim)
                row.append_text(line)
        sentence = _strip_control_sequences(str(view.get("outcome") or ""))
        if sentence:
            ink = (
                bindings.style("tool.output.error")
                if self._bridge_tier == "error"
                else (
                    bindings.style("tool.status.partial_glyph")
                    if self._bridge_tier == "warn"
                    else value_ink
                )
            )
            for line in wrap_cells(sentence, line_width):
                row.append("\n" + indent, style=dim)
                row.append(line, style=ink)
        internals = view.get("internals") or []
        if internals:
            from local_operator.harness.bridge_copy import details_label

            # A section HEADING, not a body line (design round 1, D6): a blank
            # row above it and bold primary ink. The card's own expansion is the
            # disclosure — the TUI has no nested toggle — so the heading is
            # what separates the readable account from the internals.
            row.append("\n", style=dim)
            row.append("\n" + indent, style=dim)
            row.append(
                truncate_cells(details_label(), line_width), style=value_ink + Style(bold=True)
            )
            for field, value in internals:
                text = _strip_control_sequences(" ".join(str(value).split()))
                head = f"{field}: "
                # ONE line each, elided with `…` (design round 1, D4): a read's
                # `content` is minified untrusted JSON, and wrapping it across
                # the card is the raw-dump texture this card replaced. The ids
                # above it fit; the full payload is what the model saw, not what
                # the operator reads here.
                line = truncate_cells(f"{head}{text}", line_width)
                row.append("\n" + indent, style=dim)
                if line.startswith(head):
                    row.append(head, style=label_ink)
                    row.append(line[len(head) :], style=secondary)
                else:
                    row.append(line, style=secondary)

    def _bridge_markdown_rows(self, text: str, width: int) -> list[Text]:
        """``text`` as markdown rows at ``width``, via the transcript's ``flatten``.

        Imported at the call: ``assistant`` imports the transcript module this
        widget is imported beside, and the bridge body is the only card body
        that needs it. Bounded to the argument block's row cap, so a long post
        cannot turn the card into a page.
        """
        from rich.markdown import Markdown

        from local_operator.tui.session_ink import style_session_mentions
        from local_operator.tui.widgets.assistant import flatten

        try:
            console = self.app.console
        except Exception:
            console = None
        rendered = flatten(Markdown(text), width, console)
        # External Team Bridge bodies are untrusted: strip raw session:// links
        # without promoting them into interactive session mentions.
        style_session_mentions(rendered, highlight=False)
        lines = rendered.split("\n")
        while lines and not lines[-1].plain.strip():
            lines.pop()
        shown = lines[:INPUT_MAX_LINES]
        if len(lines) > len(shown):
            hidden = len(lines) - len(shown)
            marker = _more_marker(_tc.more_lines(count=hidden, shown=str(hidden)))
            shown.append(Text(truncate_cells(marker, width), style=bindings.style("tool.args.dim")))
        return shown

    def _append_live_body(self, row: Text, width: int) -> None:
        """The in-progress block: what state this call is in, then its output.

        The HEADER is not decoration. Expanded, a running call and a finished
        call that printed nothing produce the same frame — a command and then
        nothing — and they mean opposite things ("wait" against "that is all
        there is"). The header is the only thing on the card that separates
        them, so it is stated in words rather than left to the absence of a
        ✓, and it carries the elapsed time for the same reason the row does.

        The TAIL is shown, oldest-dropped, with the drop announced. See
        :data:`LIVE_MAX_LINES` for why this block keeps the end where the
        settled block keeps the beginning.
        """
        dim = bindings.style("tool.live.dim")
        accent = bindings.style("tool.live.header")
        advisory_style = bindings.style("tool.live.advisory")
        line_width, indent = self._detail_layout(width)
        # State, then time, then the caveat — read left to right that is "it is
        # running / for this long / and has printed nothing", which is the
        # order the questions are asked in. The caveat last also means it
        # simply disappears when the first line arrives, instead of the row
        # rewriting itself around a moving middle.
        #
        # Both trailing clauses are dropped for a REPLAYED live card, which
        # knows neither. Its start time is absent unless the session supplied
        # the call's own epoch (see :attr:`_started`), and nothing streams into
        # it — the surface rebuilding it never calls `set_partial_detail` — so
        # `no output yet` there is not a caveat that will lift, it is a
        # permanent claim about a child's tool that this card has no way to
        # make. `⋯ running` alone is the whole of what it honestly knows.
        #
        # The two clauses are dropped together even though the start can now be
        # known: `no output yet` is what genuinely cannot be claimed here, and
        # the elapsed half is painted by the status column instead, next to the
        # outcome glyph it will settle into.
        header = live_header_running()
        elapsed = self._elapsed()
        if elapsed is not None:
            header = f"{header} · {format_duration(max(0, int(elapsed)))}"
            if not self._live:
                header = f"{header} · {live_header_pending()}"
        row.append("\n" + indent, style=dim)
        # See `bindings.BY_ELEMENT["tool.live.header"].note` for why this rides
        # `accent`.
        row.append(truncate_cells(header, line_width), style=accent)
        # The soft memory advisory is a PERSISTENT STATE line, immediately under
        # the header — NOT text prepended to the output tail.
        #
        # Design review D1: prepending it to the summary put it at the HEAD of a
        # block that keeps the TAIL (`LIVE_MAX_LINES`), so on a chatty command —
        # exactly the memory-pressure case it exists for — it scrolled off, and
        # the one-shot latch meant the next snapshot overwrote it anyway. Painted
        # here it never competes with output and never scrolls: it stays on the
        # card for as long as `_live_advisory` is set (cleared at settle, and by
        # `set_live_advisory(None)` if the condition ever clears).
        #
        # D2: it rides `tool.live.advisory` (the theme's amber), so it reads as
        # the harness talking rather than as a line the command printed — `dim`
        # here is the command's OWN stdout ink. The leading `!` glyph states it
        # in the card's one-cell state vocabulary for a monochrome capture.
        if self._live_advisory:
            row.append("\n" + indent, style=dim)
            row.append(
                truncate_cells(f"{LIVE_ADVISORY_GLYPH} {self._live_advisory}", line_width),
                style=advisory_style,
            )
        if self._live_elided or self._live_dropped > 0:
            dropped = self._live_dropped
            marker = _more_marker(
                _tc.live_earlier_output_hidden()
                if self._live_elided
                else _tc.live_earlier_lines(count=dropped, shown=str(dropped))
            )
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(marker, line_width), style=dim)
        for line in self._live:
            if self.tool_name.lower() == "places":
                from local_operator.tui.places_presentation import (
                    localize_places_progress_line,
                )

                line = localize_places_progress_line(line)
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(line, line_width), style=dim)

    def _append_imagegen_live_body(self, row: Text, width: int) -> None:
        """The imagegen live block: state, progress graphic, queue, log tail.

        Replaces the generic live body for the detection set, rendering only
        what the producer actually sent: the state line carries the frozen
        vocabulary's word (with the card's own elapsed reading where the card
        has one) — except where it would only repeat the row's status cell,
        which the queued card already states (design round 1, D4); the graphic
        is determinate when the adapter has a fraction and the shimmering
        canvas otherwise, and the queue depth, provider error and log tail
        appear only when a producer carried them. Absence renders the reduced
        state — no fraction means no bar, never a filled-in guess.

        The log tail is ONE source: the adapter's structured rows when the
        producer sent them, else the streamed text the generic body reads.
        Painting both would double-print the same lines the day both carriers
        are live, which is the defect class this repo keeps re-finding.
        """
        dim = bindings.style("tool.live.dim")
        accent = bindings.style("tool.live.header")
        advisory_style = bindings.style("tool.live.advisory")
        danger = bindings.style("tool.output.error")
        line_width, indent = self._detail_layout(width)
        view = self._imagegen_live or imagegen_mod.ImagegenLive()
        word = imagegen_mod.imagegen_state_word(self._state, view.state)
        # The queued row already says `queued` in its status cell (`queued_label`),
        # and repainting it here is the double-print class this repo polices
        # (design round 1, D4). The line is skipped exactly when it would only
        # repeat that cell — a provider interim, a running elapsed or the
        # cancelling word all add something and keep it.
        # Both spellings: the cell's word is keyed, while `imagegen`'s own state
        # word is a separate (still English) slice, so equality with the cell
        # alone would stop matching the moment a language is chosen.
        repeats_status = self._state == "queued" and word in (
            imagegen_mod.STATE_QUEUED,
            queued_label(),
        )
        if word is not None and not repeats_status:
            header = f"⋯ {word}"
            # Elapsed only for a RUNNING card: a queued call has not started,
            # and a duration counted from the announcement would date a wait
            # the row was never asked to report — the same rule the status
            # column's `queued` word follows.
            elapsed = self._elapsed() if self._state == "running" else None
            if elapsed is not None:
                header = f"{header} · {format_duration(max(0, int(elapsed)))}"
            row.append("\n" + indent, style=dim)
            # `accent` for `tool.live.header`'s own reason: this line is the
            # card's answer to "is it alive" and must survive a still frame.
            row.append(truncate_cells(header, line_width), style=accent)
        if self._state == "running":
            # The graphic: frozen and precise once a fraction exists, moving
            # (the band crossing the empty canvas) while the work is
            # indeterminate. The phase is the card's own; a card whose band
            # timer is not running renders the phase still, which is the
            # honest reduced frame (`progress_graphic`).
            row.append("\n" + indent, style=dim)
            row.append_text(imagegen_mod.progress_graphic(view.fraction, self._frame_ms))
        if view.queue_position is not None:
            # The field counts requests AHEAD of ours (FAL's own semantics,
            # see the adapter), so "queue position 3" read off by one — the
            # copy states what the number counts (design round 1, D3).
            requests = view.queue_position
            ahead = _t_tc(_tc.imagegen_requests_ahead(count=requests, shown=str(requests)))
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(ahead, line_width), style=dim)
        if view.error or view.error_type:
            # The provider's note for this snapshot: the platform sentence
            # verbatim, or the already-finished cancel conflict's own words —
            # and its KIND decides the ink, so the conflict can never wear the
            # error's glyph or colour (`provider_error_note`). The first line
            # only: the live block is one row per line by contract; the FULL
            # text is kept for the failure body (`_imagegen_error`), which is
            # where "verbatim" is owed.
            note = imagegen_mod.provider_error_note(view.error, view.error_type)
            if note:
                text, kind = note
                first = text.splitlines()[0] if text.splitlines() else text
                row.append("\n" + indent, style=dim)
                if kind == imagegen_mod.ERROR_KIND_FINISHED:
                    row.append(truncate_cells(first, line_width), style=dim)
                else:
                    row.append(truncate_cells(f"{ICON_ERROR} {first}", line_width), style=danger)
        if self._live_advisory:
            row.append("\n" + indent, style=dim)
            row.append(
                truncate_cells(f"{LIVE_ADVISORY_GLYPH} {self._live_advisory}", line_width),
                style=advisory_style,
            )
        logs = view.log_lines if view.log_lines else tuple(self._live)
        dropped = view.log_dropped if view.log_lines else self._live_dropped
        elided = False if view.log_lines else self._live_elided
        if elided or dropped > 0:
            marker = _more_marker(
                _tc.live_earlier_output_hidden()
                if elided
                else _tc.live_earlier_lines(count=dropped, shown=str(dropped))
            )
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(marker, line_width), style=dim)
        for line in logs:
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(line, line_width), style=dim)

    def _append_imagegen_failure_body(self, row: Text, width: int) -> None:
        """The imagegen failure expansion: reason, provider payload, output.

        The same block order as the generic failure body with ONE insertion:
        the provider's own error text between the promoted reason and the
        captured output. That position is the point of the block — the result
        text may carry only a paraphrase (``image generation failed``), and the
        provider's sentence is what the operator acts on. Entered only when
        the generic body could not already carry the payload
        (`imagegen.provider_error_note`, re-derived here rather than threaded so
        the deciding predicate and the painted text cannot disagree).

        The FINISHED conflict takes the other shape: no promoted-reason lead
        and no error furniture at all, whatever arm settled it (reviewer F1:
        an error receipt must not frame this type as an error). The note is the
        account; the result's head line is already the row's status text, and
        any remaining result lines stay available as captured rows.
        """
        dim = bindings.style("tool.output.dim")
        # State-derived, the same rule the plain-result body uses: captured
        # rows wear the failure ink only on the ERROR arm. The interrupted arm
        # keeps its dim tier (the \u2298 receipt), so a carried sentence there
        # reads as the record it is, not as a fresh failure.
        ink = bindings.style("tool.output.error") if self._state == "error" else dim
        line_width, indent = self._detail_layout(width)
        note = imagegen_mod.provider_error_note(
            self._imagegen_error, self._imagegen_error_type, "\n".join(self._output)
        )
        if note and note[1] == imagegen_mod.ERROR_KIND_FINISHED:
            self._append_imagegen_note(row, width, note[0])
            self._append_captured_rows(row, line_width, indent, dim, ink)
            return
        glyph, lead_ink = self._promoted_paint(ink)
        self._append_reason_body(row, line_width, indent, dim, lead_ink, glyph=glyph)
        if note:
            self._append_wrapped_rows(row, note[0], line_width, indent, dim, ink, glyph=ICON_ERROR)
        self._append_captured_rows(row, line_width, indent, dim, ink)

    def _append_imagegen_note(self, row: Text, width: int, text: str) -> None:
        """One neutral note line under a settled imagegen body.

        The payload note (``already finished``, or a carried sentence on a
        non-error arm) makes NO outcome claim — the settle's own receipt does
        that — so it never wears a glyph or the danger ink, and it is one
        unwrapped line because both callers carry a status token, not prose.
        (A DANGER-kind sentence on the error arm keeps its wrapped ``\u2717``
        block instead — see :meth:`_append_imagegen_failure_body` — where the
        card is claiming failure anyway.)
        """
        dim = bindings.style("tool.output.dim")
        line_width, indent = self._detail_layout(width)
        row.append("\n" + indent, style=dim)
        row.append(truncate_cells(text, line_width), style=dim)

    def _append_input_body(self, row: Text, width: int) -> None:
        """The arguments the call was made with, one labelled block per key.

        WRAPPED, not truncated: the collapsed row is where a command is cut to
        fit, and the expansion exists precisely to show what the cut hid. Long
        payloads are still bounded per key — a ``write`` carries the whole file
        in ``content``, and a card that painted it would be a file viewer with
        a tool row on top — so each value keeps its head and reports the rest as
        a count, which is the same bargain the output block strikes.
        """
        if not self._args:
            return
        dim = bindings.style("tool.args.dim")
        label = bindings.style("tool.args.label")
        body = bindings.style("tool.args.value")
        line_width, indent = self._detail_layout(width)
        for key, value in self._args.items():
            text = _strip_control_sequences(_argument_text(value))
            if not text:
                continue
            # The KEY is model-controlled too — an MCP server or a hallucinated
            # call names it — so it gets the same stripping the value and
            # `tool_name` get, and a bound: an unbounded key drove the value's
            # width budget to a single cell while wrapping over several rows.
            key_text = truncate_cells(_strip_control_sequences(str(key)), TOOL_NAME_COL_MAX)
            head = f"{key_text}: "
            # The label is wrapped WITH the value rather than printed and then
            # the value clipped to fit beside it. Clipping silently deleted the
            # middle of the first row — a 100-column `pytest … -k expansion
            # --maxfail=1` rendered as `-k expa… --maxfail=1`, which is not a
            # shortened command but a different one, and this block exists
            # precisely so that a command the collapsed row had to cut can be
            # read whole.
            rows: list[str] = []
            for index, source in enumerate(text.splitlines() or [""]):
                rows.extend(wrap_cells(f"{head}{source}" if not index else source, line_width))
            shown = rows[:INPUT_MAX_LINES]
            for index, line in enumerate(shown):
                row.append("\n" + indent, style=dim)
                if index == 0 and line.startswith(head):
                    row.append(head, style=label)
                    row.append(line[len(head) :], style=body)
                else:
                    row.append(line, style=body)
            hidden = len(rows) - len(shown)
            if hidden > 0:
                row.append("\n" + indent, style=dim)
                marker = _more_marker(_tc.more_lines(count=hidden, shown=str(hidden)))
                row.append(truncate_cells(marker, line_width), style=dim)

    def _failure_reason(self) -> str:
        """The body's LEADING line, when the collapsed row's status leads with it too.

        That is the whole invariant, and it is about REACHABILITY rather than
        authorship. The row's status cap is a fraction of the row the status
        SHARES with the glyph and the clock (``_outcome_runs``), so on the
        canonical 80-column frame a failure whose remedy fits can still lose its
        cause entirely, and the expansion is the only state that can carry the
        line whole. On the bash surfaces (``app.py``'s ``mark_failed(_first_line(
        result.text), result.text, …)``) that line is the TOOL's own first output
        line rather than a sentence this card wrote — which is why the guard is a
        text comparison and why the wrap it licenses is bounded by
        :data:`REASON_MAX_CELLS`/:data:`REASON_MAX_ROWS` instead of by who
        composed the text.

        Only the head line qualifies, because the expansion is documented as the
        tool's full OUTPUT (module docstring): when ``mark_failed`` is given a
        ``result_text`` whose first line is not the start of the error, that line
        is captured output and keeps the crop — the expansion must not grow a
        synthetic row restating what the collapsed row already carries. Empty
        for every state but ``error``, and for the fetch card, whose diagnosis
        is PROMOTED into its own header row by ``_absorb_result`` (D5) and
        already reflows there (D8).

        The comparison is made like-for-like, which is subtler than it looks:
        ``mark_failed``/``restore`` store the error WHITESPACE-COLLAPSED
        (``" ".join(error.split())``) while ``_output`` keeps the caller's
        spacing (``_clean_output`` only expands tabs and rstrips), so testing the
        raw line against ``_error`` refused every reason whose head line carried
        a run of whitespace or a tab, and the wrap silently no-opped for that
        whole input class.

        A MULTI-LINE ``str(error)`` is claimed too, deliberately. The collapsed
        sentence is then the head line plus everything after it, so equality can
        never match — but the head line still LEADS it (``reason.startswith(
        head + " ")``) and it is still the line the status cap truncates. Only
        the head line is returned: the rest of the error stays where it belongs,
        in ``_captured_output``, cropped like every other captured line, so the
        sentence is never painted twice.
        """
        if self._state != "error" or self._is_fetch_card or not self._output:
            return ""
        head = self._output[0]
        collapsed = " ".join(head.split())
        reason = self._error_text().strip()
        if not collapsed or not reason:
            return ""
        if collapsed != reason and not reason.startswith(f"{collapsed} "):
            return ""
        return head

    def _switch_row_names_its_outcome(self) -> bool:
        """Whether this is a settled send row whose summary leads with its own
        outcome word -- a model switch (``_switch_outcome_summary``) or a send
        whose delivery is amber (``_delivery_outcome_summary``).

        The no-double-word rule: the partial arm would otherwise append
        ``Partial``/the promoted disclosure under a row that already states the
        outcome, painting the same fact twice (design note D).
        """
        if self.tool_name.lower() != "send":
            return False
        # Classified by the stored tokens, not by matching the summary against
        # the active language's words (review round 1, R1).
        if self._is_send and self._send_summary_built and self._summary == self._send_summary_built:
            return bool(self._send_delivery_code or self._send_switch_code)
        delivery_words = delivery_outcome_words().values()
        words = (*switch_outcome_words().values(), *delivery_words)
        prefixes = [f"{word} · " for word in words]
        # A send that asked for no turn carries its mode marker IN FRONT of the
        # word (``_delivery_outcome_summary``, design round 1 N2), and that form
        # must still count as naming the outcome: the partial arm would otherwise
        # append ``Partial`` under a row that already states the state -- the
        # double word this guard exists to prevent, reintroduced by the marker.
        # The marker is THIS row's, not a hard-coded ``quiet``: a steer with
        # ``wake=false`` reads ``now · delivery unconfirmed · …`` (agent review
        # round 2, MINOR-1).
        if self._send_mode_marker:
            prefixes += [f"{self._send_mode_marker} · {word} · " for word in delivery_words]
        return self._summary.startswith(tuple(prefixes))

    def _error_text(self) -> str:
        """The error reason the row paints: the call's own text, else the keyed fallback word."""
        if self._error:
            return self._error
        return _t_st(_ts.not_run() if self._error_fallback == "not_run" else _ts.error())

    def _stop_pending_reason(self) -> str:
        """The stop receipt's own line when the stop was not confirmed.

        The third twin of :meth:`_partial_reason`, and the one that needs no
        lead-prefix test: the stop tool's result ALWAYS leads with its receipt
        (``tools/builtin._sessions_stop`` composes it that way, so the collapsed
        row's headline is the outcome and not the waiting step), and the flag is
        set from machine tokens rather than by reading the sentence. That is also
        what makes it locale-safe — the receipt is translated copy, so a prefix
        test against English would silently stop promoting it in every other
        language.

        Why it is promoted at all: the receipt's second half ("No signal was
        sent — read the session list before retrying") is the sentence that stops
        the operator retrying blind, and a captured output line is CROPPED, so
        without this it is the first thing lost at narrow widths. Only a claimed
        lead wraps whole.
        """
        if not self._stop_pending or not self._output:
            return ""
        return self._output[0].strip()

    def _partial_reason(self) -> str:
        """The body's LEADING line when the collapsed row must carry it too.

        The partial twin of :meth:`_failure_reason`, with the same shape and the
        same reason: the expansion is documented as the tool's output, so the
        card must not grow a synthetic row restating what the collapsed row
        already carries, and only the head line qualifies.

        What differs is the EVIDENCE. An error compares its head line against
        the message the card was handed; a partial result is a SUCCESS, so there
        is no error message to compare against — the flag in ``details`` says the
        RESULT is partial and :data:`_PARTIAL_LEADS` says whether THIS LINE is the
        disclosure. Both halves are required, which is what stops a card rebuilt
        from an older payload, or a partial result that leads with something
        else, from promoting a line that is not the claim.
        """
        if not self._partial or not self._output:
            return ""
        head = self._output[0].strip()
        return head if head.startswith(_PARTIAL_LEADS) else ""

    def _send_receipt_reason(self) -> str:
        """A SEND's receipt line, claimed for the EXPANSION only.

        Deliberately NOT part of :meth:`_partial_reason`, which feeds the
        COLLAPSED row's status cap as well: the cap's cells are already spent on
        the delivery word and the message (that is where this round's whole
        distinction lives), and painting a truncated ``→ target (pid …`` there as
        well would restate the target beside a summary that names it. The
        expansion is the surface the finding is about — the sentence carrying
        "do not send it again" / "check before resending" is unreadable there
        because a captured output line is cropped, and only a claimed lead wraps
        (UX round 1, U1).
        """
        if not self._partial or not self._output or not self._is_send:
            return ""
        head = self._output[0].strip()
        return head if head.startswith(_SEND_RECEIPT_LEAD) else ""

    def _reset_reason(self) -> str:
        """The body's LEADING line when the call ran on a reset kernel.

        The reset twin of :meth:`_partial_reason`, with the same shape and the
        same reason: only the head line qualifies, so the card does not grow a
        synthetic row restating what the collapsed row already carries, and it
        promotes a line only when BOTH halves agree — ``details["kernel_reset"]``
        says the CALL ran on a fresh kernel, :data:`_RESET_LEADS` says THIS LINE
        is the notice (design review round 1, D1/D2).
        """
        if not self._kernel_reset or not self._output:
            return ""
        head = self._output[0].strip()
        return head if head.startswith(_RESET_LEADS) else ""

    def _send_failed_reason(self) -> str:
        """The status cap's text for a FAILED SEND: the state word, then the cause.

        The cap used to carry the result sentence, which opens ``could not deliver
        to {target}:`` -- so the whole cell budget went on restating the target the
        summary already names, and the cause, which is the part an operator acts
        on, sat beyond the crop at every width (design round 1, D3). The word
        leads and the cause follows, the shape the ``interrupted`` slot already
        uses. Unlike that slot this TRUNCATES rather than dropping whole: a dropped
        reason leaves a bare ``✗`` at 60 columns, where the word still fits.

        Empty for every other row, which keeps the ordinary error path (and its
        tests) byte-identical.
        """
        if not self._delivery_failed_reason:
            return ""
        return _failed_reason_text(send_not_delivered_word(), self._delivery_failed_reason)

    def _promoted_lead(self) -> str:
        """The lead line the collapsed row claims, whichever state owns it."""
        return (
            self._failure_reason()
            or self._stop_pending_reason()
            or self._partial_reason()
            or self._reset_reason()
            or self._send_receipt_reason()
        )

    def _promoted_paint(self, fallback: Style) -> tuple[str, Style]:
        """``(glyph, ink)`` for the promoted lead line, in the state's own pair.

        The disclosure is the line an operator must be able to read WHOLE, and a
        partial one was painted in ``dim``: measured byte-identical to the
        ordinary result line beneath it, so the frame carried no signal that this
        was the state rather than more output (design review D9). It takes the
        same `warning` ink the collapsed row's partial marker does, which is also
        what puts the state on the pixel plane at all (D1). A reset notice rides
        that ink too, with the success `✓` its call earned: the state is loud
        without painting the call as a failure (round 1, D1/D2).
        """
        if self._failure_reason():
            # The error's own pair wins: an error card paints `✗` in `danger` in
            # the collapsed row, and a body lead in the partial pair would
            # disagree with it (review round 2, R2-6). Ordered the same way
            # `_promoted_lead` is, so the two cannot diverge.
            return ICON_ERROR, fallback
        if self._stop_pending_reason():
            # The same `!` and the same amber the collapsed row's status carries
            # for this state, so the lead line and the row cannot disagree about
            # what the stop's outcome was.
            return ICON_ATTENTION, bindings.style("tool.status.partial_glyph")
        if self._partial_reason() or self._send_receipt_reason():
            return ICON_PARTIAL, bindings.style("tool.status.partial_glyph")
        if self._reset_reason():
            return ICON_SUCCESS, bindings.style("tool.status.partial_glyph")
        return ICON_ERROR, fallback

    def _captured_output(self) -> list[str]:
        """``_output`` minus the leading line :meth:`_promoted_lead` just claimed.

        ``mark_failed`` defaults ``result_text`` to the error itself, so the
        common failure arrives as one line that is BOTH the claimed line and the
        first output row; painting it in both places would print the sentence
        twice. A MULTI-line error claims only its head line, so the rest of it
        stays here and is cropped like every other captured line. A partial
        result's disclosure is claimed the same way and for the same reason: it is
        a sentence ABOUT the answer, while the body's captured rows are the answer.
        """
        return self._output[1:] if self._promoted_lead() else self._output

    def _append_reason_body(
        self,
        row: Text,
        line_width: int,
        indent: str,
        dim: Style,
        ink: Style,
        *,
        glyph: str = ICON_ERROR,
    ) -> None:
        """Paint a claimed lead line WRAPPED, every continuation keeping the indent.

        Wrapped rather than cropped because the collapsed row's status cap cannot
        carry the line in ANY state, and the leading line here is the one that cap
        truncates (:meth:`_promoted_lead`). Captured output keeps the
        one-line-per-row crop: wrapping it would let a single 397-cell stdout line
        spend six rows at the 80-column frame's 72-cell measure, so a 40-line
        expansion would reflow the transcript from 40 rows to 240 — +200 rows on
        one tool call.

        The INDENT on every row is load-bearing, not cosmetic: a continuation
        landing at column 0 reads as a new transcript block rather than the rest
        of this sentence — the defect ``session_panel._Body.note`` was fixed for.
        ``wrap_cells`` (the cell-aware house wrapper, the same one the argument
        block uses) rather than ``textwrap`` so a CJK reason wraps by the width
        it is actually drawn at.

        After the indent every row of the block carries a two-cell LEAD — the
        caller's ``glyph`` on the first, two blanks on the continuations. (The
        glyph needs no state lookup: :meth:`_promoted_lead` answers "" for every
        state but ``error``, for every card whose result is not partial, and for
        every card without a reset notice, so a card cannot reach this painter
        without owning a glyph for it.) The lead
        is the cue that tells these rows from the tool's captured bytes on the
        same card (design round 1, D1: same fill, same ``OUTPUT_INDENT``, nothing
        separating one paragraph of prose from a log dump), and it is a GLYPH
        because a glyph is this card's monochrome-safe state vocabulary — see
        :data:`ICON_ERROR`'s own note. An ink step cannot do the job here: the
        plain body paints its reason in ``tool.output.error``, which IS the
        captured rows' ink on an error card (both resolve to ``tint-danger``),
        and an ink step would carry nothing on a colourless terminal anyway. The
        glyph echoes the collapsed row's own, and the fetch card already opens
        its own prose the same way (the promoted ``⚠ `` lead,
        ``_append_fetch_body``). Drawn AFTER the indent, so the row still opens
        with ``OUTPUT_INDENT``; the measured text budget is unchanged
        (``line_width``), so the block grows two cells further right rather than
        re-wrapping — a full-measure block row is exactly the card's width.

        The block is bounded by both :data:`REASON_MAX_CELLS` (sentence content)
        and :data:`REASON_MAX_ROWS` (the sentence's rows), and a tail that does
        not fit is announced on one ADDITIONAL dim ``… N more lines`` marker row —
        the same vocabulary the captured crop and the live body use, so a reader
        knows what was dropped instead of reading the head of a sentence as the
        whole of it (design round 1, D2; QA round 1, Q1). The marker sits outside
        both budgets: it is the report ON the cut, not sentence content.
        """
        reason = self._promoted_lead()
        if not reason:
            return
        self._append_wrapped_rows(row, reason, line_width, indent, dim, ink, glyph=glyph)

    def _append_wrapped_rows(
        self,
        row: Text,
        text: str,
        line_width: int,
        indent: str,
        dim: Style,
        ink: Style,
        *,
        glyph: str = ICON_ERROR,
    ) -> None:
        """The bounded, lead-marked wrapped block: the reason rules, extracted.

        Split out of :meth:`_append_reason_body` so the imagegen failure
        body's provider-error rows paint with the SAME rules — one wrap, one
        lead idiom, one pair of budgets — rather than a second painter beside
        the first. The WHY of every choice below is written out in
        :meth:`_append_reason_body`'s docstring (the crop exemption, the
        indent, the glyph lead, the two budgets); this method is that
        description made mechanical, callable with any text.
        """
        lead = glyph + " "
        blanks = " " * cell_len(lead)
        # The lead's ink follows its glyph, so the state's mark and its colour
        # cannot disagree: `danger` for an error, and `warning` for a partial
        # result and for a reset notice — the notice's glyph is the success `✓`
        # because the call ran, but the sentence it opens is a session-state
        # warning (design review round 1, D1/D2).
        #
        # ``ICON_ATTENTION`` BELONGS IN THIS TUPLE FOR THE SAME REASON (UX round
        # 3 U12 / design round 3 D6): the pending-stop card paints its `!` amber
        # in the collapsed row, so a lead that fell through to `danger` put a red
        # `!` at the head of the very sentence the amber header promises, inside
        # ONE card — the state disagreeing with itself, which is exactly what
        # this rule exists to prevent. The tuple is the whole fix: the glyph is
        # already passed in by `_promoted_paint`, and its ink was the only thing
        # out of step.
        lead_ink = bindings.style(
            "tool.status.partial_glyph"
            if glyph in (ICON_PARTIAL, ICON_SUCCESS, ICON_ATTENTION)
            else "tool.status.error_glyph"
        )
        wrapped = wrap_cells(text, line_width)
        # Greedy fit inside both budgets: the cell budget bounds the CONTENT at
        # every width and the row budget bounds the SHAPE on narrow frames, where
        # a cell budget alone would turn 432 cells into 54 rows at 16 columns.
        # The first row is exempt from the cell budget — at least one row is
        # always painted, because a reason the reader cannot see at all is the
        # bug this exists to fix.
        shown: list[str] = []
        spent = 0
        for line in wrapped:
            cells = cell_len(line)
            if len(shown) >= REASON_MAX_ROWS or (shown and spent + cells > REASON_MAX_CELLS):
                break
            shown.append(line)
            spent += cells
        for index, line in enumerate(shown):
            row.append("\n" + indent, style=dim)
            row.append(lead if index == 0 else blanks, style=lead_ink if index == 0 else dim)
            row.append(line, style=ink)
        hidden = len(wrapped) - len(shown)
        if hidden > 0:
            marker = _more_marker(_tc.more_lines(count=hidden, shown=str(hidden)))
            row.append("\n" + indent, style=dim)
            row.append(blanks, style=dim)
            row.append(truncate_cells(marker, line_width), style=dim)

    def _append_output_body(self, row: Text, width: int) -> None:
        """The plain-result expansion (bash/read/etc.): one line per row.

        The output block reuses the card's own inner padding budget and
        truncates per line: one output line is one row, so the expanded
        height is exactly what the marker promises — the crop is what keeps a
        40-line dump inside 40 rows. One family does reflow: the
        ``[scratch]``-led advisories :meth:`_append_captured_rows` carves out
        (wrap, bounded by the reason block's own pair), the exception this
        block no longer pretends away.

        The one line exempted from that crop is the leading line the collapsed
        row also carries, which wraps (:meth:`_append_reason_body`): the status
        cap provably truncates it at every width, and on this surface that line
        is frequently the tool's OWN first output line rather than a sentence the
        card wrote (``app.py`` settles a failed call with
        ``mark_failed(_first_line(result.text), result.text, …)``). What scopes
        the exemption is the guard, not the provenance: the line is claimed only
        when the collapsed status leads with it, and the wrap it licenses is
        bounded by :data:`REASON_MAX_CELLS`/:data:`REASON_MAX_ROWS`. A PARTIAL
        result's disclosure is claimed and wrapped the same way — a stop clause
        the crop would otherwise cut in half, which is where the design round
        found it (design review D2) — and it paints in the state's own ink rather
        than the captured rows' ``dim`` (D9). A reset notice is the third
        claimant (round 1, D1): its consequence and remedy half fell past the
        crop exactly as the partial disclosure did, and it paints in the warning
        pair with the call's own `✓`.
        """
        dim = bindings.style("tool.output.dim")
        ink = bindings.style("tool.output.error") if self._state == "error" else dim
        line_width, indent = self._detail_layout(width)
        glyph, lead_ink = self._promoted_paint(ink)
        self._append_reason_body(row, line_width, indent, dim, lead_ink, glyph=glyph)
        self._append_captured_rows(row, line_width, indent, dim, ink)

    def _append_captured_rows(
        self, row: Text, line_width: int, indent: str, dim: Style, ink: Style
    ) -> None:
        """The captured output crop: one row per line, capped, with the marker.

        Shared by the plain-result body and the imagegen failure body so the
        crop — lines, its cap, and the hidden-count marker that promises the
        expanded height — has one implementation and cannot drift between the
        two painters.

        ONE carve-out: a line led by one of :data:`_HARNESS_ADVISORY_LEADS` —
        the harness's own advisory sentences, recognised by their shipped
        openings rather than by the bare ``[scratch] `` tag a program's output
        could wear (review round 2, R2-2) — takes the treatment the card
        already gives OUR prose: wrap instead of the per-line crop
        (:meth:`_append_wrapped_advisory`), in the warning ink the sibling
        advisory rides. Measured (design review round 1, D1/D3): the crop kept
        only the prologue at 80/100/150 columns and the refused-name arm lost
        the diagnosis entirely, and ``dim`` is how the command's OWN stdout is
        painted, so the advisory read as output the program printed.
        """
        captured = self._captured_output()
        shown = captured[:EXPAND_MAX_LINES]
        for line in shown:
            if line.startswith(_HARNESS_ADVISORY_LEADS):
                self._append_wrapped_advisory(row, line, line_width, indent, dim)
                continue
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(line, line_width), style=ink)
        hidden = len(captured) - len(shown)
        if hidden > 0:
            marker = _more_marker(_tc.more_lines(count=hidden, shown=str(hidden)))
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(marker, line_width), style=dim)

    def _append_wrapped_advisory(
        self, row: Text, text: str, line_width: int, indent: str, dim: Style
    ) -> None:
        """One harness advisory, wrapped and inked for reading.

        The reason block's frame with none of its glyph machinery: every row
        re-enters at ``OUTPUT_INDENT``, the text wraps at the measure instead of
        being cropped (the remedy past the crop is exactly what the advisory
        exists to deliver), and the budget is the reason block's pair — bounded
        by :data:`REASON_MAX_CELLS` and :data:`REASON_MAX_ROWS`, first row
        exempt — so a pathological width spends the same bounded rows on an
        advisory as on a reason. The ink is ``tool.live.advisory``'s warning,
        not the captured rows' ``dim``: an advisory is the harness speaking,
        and on this card ``dim`` is the command's own stdout.
        """
        advisory_ink = bindings.style("tool.live.advisory")
        wrapped = wrap_cells(text, line_width)
        shown: list[str] = []
        spent = 0
        for wrapped_line in wrapped:
            cells = cell_len(wrapped_line)
            if len(shown) >= REASON_MAX_ROWS or (shown and spent + cells > REASON_MAX_CELLS):
                break
            shown.append(wrapped_line)
            spent += cells
        for wrapped_line in shown:
            row.append("\n" + indent, style=dim)
            row.append(wrapped_line, style=advisory_ink)
        hidden = len(wrapped) - len(shown)
        if hidden > 0:
            marker = _more_marker(_tc.more_lines(count=hidden, shown=str(hidden)))
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(marker, line_width), style=dim)

    def _append_search_body(self, row: Text, width: int) -> None:
        """Search expansion hierarchy: titles lead, URLs signal, snippets recede.

        A FAILED search (no sources, so ``_absorb_result`` falls back to the
        model-facing text) arrives on its leading line when that line is also
        what the collapsed row's status leads with, and wraps ahead of the result
        rows exactly as the plain body does — the snippet ink it already fell to
        is kept, so this changes the wrap and not the treatment.
        """
        fg = bindings.style("tool.search.title")
        signal = bindings.style("tool.search.url")
        muted = bindings.style("tool.search.snippet")
        dim = bindings.style("tool.search.dim")
        line_width, indent = self._detail_layout(width)
        glyph, lead_ink = self._promoted_paint(muted)
        self._append_reason_body(row, line_width, indent, dim, lead_ink, glyph=glyph)
        captured = self._captured_output()
        shown = captured[:EXPAND_MAX_LINES]
        for line in shown:
            stripped = line.strip()
            if stripped.startswith(("http://", "https://")):
                ink = signal
            elif stripped[:1].isdigit() and ". " in stripped:
                ink = fg
            elif (mark := self._header_marks.get(line)) is not None and mark.kind in (
                "provider",
                "sources",
            ):
                ink = dim
            else:
                # See `bindings.BY_ELEMENT["tool.search.snippet"].note`.
                ink = muted
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(line, line_width), style=ink)
        hidden = len(captured) - len(shown)
        if hidden > 0:
            marker = _more_marker(_tc.more_search_lines(count=hidden, shown=str(hidden)))
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(marker, line_width), style=dim)

    def _append_fetch_body(self, row: Text, width: int) -> None:
        """Fetch expansion: the header rows read as metadata, the body as content.

        The header rows (Fetched:/Rendered:/the low-quality nudge) recede to dim
        so the rendered preview beneath them \u2014 the actual page content \u2014 reads at
        normal contrast, the same hierarchy the search card uses to keep its
        structural rows from competing with the result.

        Three things this painter now owes the design review round 1:

        - **A statement body is fitted to the card's own width** (D3). It used to
          arrive pre-wrapped to 76 cells, which is simultaneously too wide for an
          80-column card (clipped mid-word) and far too narrow for a 150-column
          one (the block stopped half-way across). A constant cannot be right at
          both ends; ``line_width`` is.
        - **The statement's two roles are separated** (D4). ``Next step:`` is the
          one actionable sentence and rides ``signal``; the opaque
          ``Origin reference:`` is quotable metadata and recedes to ``dim``. The
          body itself stays ``snippet`` — ``dim`` measures 3.32:1 on the light
          tinted panel, below the floor for prose.
        - **The danger row is recognised structurally in the header region**, so a
          failure with no HTTP status (a stall, a transport error) can lead with
          its own classified sentence without a page line further down that
          happens to open with ⚠ being promoted to danger ink. A header ⚠ row
          that is a SENTENCE — the classified ``⚠ HTTP …`` one and the promoted
          lead — reflows to the measure rather than clipping mid-sentence (D8):
          a headline is not a fixed-width ledger cell.
        - **The attempt summary is ``signal``, not the row's ``dim``** (D9). It
          is the actionable escalation, not metadata about the page, so it obeys
          the same one rule D4 set for ``Next step:``.
        """
        signal = bindings.style("tool.fetch.signal")
        muted = bindings.style("tool.fetch.snippet")
        dim = bindings.style("tool.fetch.dim")
        danger = bindings.style("tool.fetch.error")
        line_width, indent = self._detail_layout(width)
        shown = self._output[:EXPAND_MAX_LINES]
        # ``_absorb_result`` joins the structured rows to the body with one blank
        # separator, so everything before it is header and everything after is
        # content. That is a property of how the card BUILDS its rows, not of
        # what they happen to say.
        header_end = next(
            (index for index, line in enumerate(shown) if not line.strip()), len(shown)
        )
        for index, line in enumerate(shown):
            stripped = line.strip()
            is_header = index < header_end
            # Wrapping is allowed for OUR prose only: the statement body, and the
            # promoted terminal-failure lead. Other structured rows clip like
            # every other fixed-width row; the promoted lead is a sentence that
            # carries the attempt count, and clipping it would hide the count the
            # body no longer repeats (D5).
            wrap = not is_header
            # D13: set by the §3.4 interval-note branch below. A DEFAULT of False
            # keeps every origin byte on the clip rule unless a branch here has
            # positively identified the line as ours.
            our_note = False
            # The structured row's recorded kind (header region only: a body
            # line that happens to equal a header's text is origin content).
            mark = self._header_marks.get(line) if is_header else None
            if stripped.startswith("⚠ HTTP"):
                # See `bindings.BY_ELEMENT["tool.fetch.error"].note` (F1). D8: this
                # classified row IS the card's headline now, so it reflows like the
                # promoted lead below rather than clipping mid-sentence. The
                # 58-cell generic row it replaced fitted whole at 70 columns; the
                # 74-cell classified one does not. ``wrap = wrap or is_header``
                # keeps the old clip for an origin body line that merely opens with
                # ``⚠ HTTP`` (a body is never reflowed — ``_fetch_statement``
                # already gates that) while letting the header row wrap.
                ink = danger
                wrap = wrap or is_header
            elif is_header and stripped.startswith("⚠ "):
                ink = danger
                wrap = True
            elif mark is not None and mark.kind == "fetched":
                # See `bindings.BY_ELEMENT["tool.fetch.signal"].note` (D3).
                # Recognised by the row's recorded kind, not its `Fetched:` lead,
                # so a translated row keeps the treatment.
                self._append_fetched_row(row, mark, line_width, indent, dim, signal)
                continue
            elif mark is not None and mark.kind == "rendered":
                self._append_rendered_row(row, line, line_width, indent, dim, signal, mark.signal)
                continue
            elif stripped.startswith("Next step:"):
                ink = signal
            elif stripped.startswith("Origin reference:"):
                ink = dim
            elif stripped.startswith("sparse/JS-gated"):
                # See `bindings.BY_ELEMENT["tool.fetch.signal"].note`.
                ink = signal
            elif self._fetch_reported_retry_after and stripped.startswith(RETRY_AFTER_NOTE_LEAD):
                # D13: §3.4's interval sentence is OUR prose, but on a
                # response-bearing failure (a 503 or 429 carrying the header) it
                # rides the BODY beside the origin's own bytes, where
                # ``_fetch_statement`` is deliberately false (D6). Painted with
                # the body's clip rule it lost exactly the clause it exists for
                # at 80 columns — ``…the wait was not spen…`` — even though the
                # header it reports on had already been read. It keeps the body's
                # ink on purpose: the terminal shape of the same sentence (a 429
                # with no response at all) rides the statement path, which paints
                # ``muted``, so the two shapes of one sentence must not disagree
                # about ink. Only the wrap permission is granted, and only when the
                # result itself reported a parsed interval AND the line matches the
                # lead ``failure.py`` exports — recognised BY VALUE, so no origin
                # byte is reflowed by a blanket "this body is ours" flag.
                our_note = True
                ink = muted
            else:
                ink = muted
            for segment in self._fetch_segments(
                line, line_width, wrap=wrap, prose=self._fetch_statement or our_note
            ):
                row.append("\n" + indent, style=dim)
                row.append(truncate_cells(segment, line_width), style=ink)
        hidden = len(self._output) - len(shown)
        if hidden > 0:
            marker = _more_marker(_tc.more_lines(count=hidden, shown=str(hidden)))
            row.append("\n" + indent, style=dim)
            row.append(truncate_cells(marker, line_width), style=dim)

    def _fetch_segments(self, line: str, line_width: int, *, wrap: bool, prose: bool) -> list[str]:
        """The painted row(s) for one body line: the line itself, or its reflow.

        Two facts have to hold, and the caller ANDs them: ``wrap`` (the line is in
        the body, not a fixed-width structured row) and ``prose`` (the text is
        OURS). Wrapping is a claim about the text, so a code sample, a log excerpt
        or a table silently re-flowed would change what the card says the origin
        sent — that is why ``prose`` is false for every origin byte. It is
        ``_fetch_statement`` for the statement body, with one carve-out: the §3.4
        interval sentence, recognised by its own lead and only on a result that
        reported a parsed interval (D13), which is ours but rides the body of a
        response-bearing failure where ``_fetch_statement`` is deliberately false.
        Long tokens are never broken — a URL stays one token
        and is clipped by ``truncate_cells`` exactly as it was before — and an
        empty line stays an empty line rather than becoming no row at all.
        """
        if not wrap or not prose or not line.strip():
            return [line]
        wrapped = textwrap.wrap(
            line,
            width=line_width,
            break_long_words=False,
            break_on_hyphens=False,
            drop_whitespace=True,
        )
        return wrapped or [line]

    def _append_fetched_row(
        self,
        row: Text,
        mark: _HeaderRow,
        line_width: int,
        indent: str,
        dim: Style,
        signal: Style,
    ) -> None:
        """Paint the two URL fields in signal ink and leave the rest dim (D3)."""
        row.append("\n" + indent, style=dim)
        remaining = line_width
        offset = 0
        # Keep the existing width/ellipsis rules, including when punctuation
        # touches the URL. Whitespace bounds clipping, not which ink is used.
        for token in re.split(r"(\s+)", mark.text):
            if remaining <= 0 or not token:
                break
            painted = truncate_cells(token, remaining)
            cursor = 0
            for url_start, url_end in mark.url_spans:
                start = max(0, url_start - offset)
                end = min(len(painted), url_end - offset)
                if start < end:
                    row.append(painted[cursor:start], style=dim)
                    row.append(painted[start:end], style=signal)
                    cursor = end
            row.append(painted[cursor:], style=dim)
            remaining -= cell_len(painted)
            offset += len(token)

    def _append_rendered_row(
        self,
        row: Text,
        line: str,
        line_width: int,
        indent: str,
        dim: Style,
        signal: Style,
        clause: str = "",
    ) -> None:
        """Paint the ``Rendered:`` row with its attempt summary in ``signal`` (D9).

        The row's method/line/byte fields are metadata about the page and stay
        ``dim``. The attempt summary is not that: it is the actionable escalation
        — "we changed identity and that is why this succeeded" — and D1 exists to
        make that findable, so it wears ``signal`` (4.32:1 light / 6.52:1 dark)
        rather than the row's pre-existing ``dim`` (3.32:1 light, below the body
        floor). One rule with D4: the sentence a reader may act on is ``signal``,
        the metadata recedes. Match is by the value the row builder recorded
        (``_split_attempt_clause``), so the clause is found wherever D7 places it
        in the row, in any language.
        """
        row.append("\n" + indent, style=dim)
        head, clause, tail = _split_attempt_clause(line, clause)
        remaining = line_width
        for chunk, ink in ((head, dim), (clause, signal), (tail, dim)):
            if not chunk or remaining <= 0:
                continue
            painted = truncate_cells(chunk, remaining)
            if not painted:
                continue
            row.append(painted, style=ink)
            remaining -= cell_len(painted)

    def _append_diff_body(self, row: Text, width: int) -> None:
        """The write/edit expansion: the unified diff, coloured by hunk line.

        ``+`` added in the success green, ``-`` removed in danger, ``@@``
        hunk markers muted, context lines dim — the same ink law as the
        counters in the summary row, so the pill on the one-line summary and
        the expanded body tell the same story. Only the leading marker
        character is coloured here; the text rides the card's default so a
        coloured line never reads as a wall of tint. The nameless ``---/+++``
        file headers are filtered out below rather than tinted.
        """
        success = bindings.style("tool.diff.added")
        danger = bindings.style("tool.diff.removed")
        muted = bindings.style("tool.diff.hunk")
        dim = bindings.style("tool.diff.context")
        line_width, indent = self._detail_layout(width)
        # The `---`/`+++` file headers are dropped: the tool diffs one file's
        # before/after in memory, so difflib emits them NAMELESS (`--- ` /
        # `+++ `) and the path already heads the summary row. Two blank-label
        # rows above every diff were pure chrome. Stripped POSITIONALLY — the
        # first two lines, and only when they are exactly the nameless header
        # pair — never by pattern over the body: a removed content line that
        # itself begins `--` (a SQL/Lua comment, say) renders as `--- …` inside
        # the body, and a pattern filter would silently delete the very record
        # this expansion now solely carries (review round 1, F1/D1).
        # The second level paints EVERY row: the archive's when it was read,
        # else the whole inline record. The rows are the producer's redacted
        # ones either way; nothing here re-derives or unmasks a line.
        source = self._diff or []
        if self._full_diff_shown and self._full_diff_rows is not None:
            source = self._full_diff_rows
        offered = self._full_diff_offered()
        offer_ink = bindings.style("tool.row.slot_offer")
        key = (
            width,
            len(source),
            self._full_diff_shown,
            self._full_diff_rows is not None,
            self._diff_omitted,
            offered,
            success,
            danger,
            muted,
            dim,
            offer_ink,
        )
        cached = self._diff_body_cache
        if cached is not None and cached[0] == key and cached[1] is source:
            body, marker_at = cached[2], cached[3]
        else:
            body, marker_at = self._diff_body(
                source, line_width, indent, offered, (success, danger, muted, dim, offer_ink)
            )
            self._diff_body_cache = (key, source, body, marker_at)
        before = row.plain.count("\n")
        self._diff_marker_row = None if marker_at is None else before + marker_at
        row.append_text(body)

    def _diff_body(
        self,
        source: Sequence[str],
        line_width: int,
        indent: str,
        offered: bool,
        inks: tuple[Style, Style, Style, Style, Style],
    ) -> tuple[Text, int | None]:
        """The diff rows as one ``Text``, and the marker's line within it (1-based)."""
        success, danger, muted, dim, offer_ink = inks
        body = Text()
        diff = list(source)
        if len(diff) >= 2 and diff[0].rstrip() == "---" and diff[1].rstrip() == "+++":
            diff = diff[2:]
        shown = diff if self._full_diff_shown else diff[:EXPAND_MAX_LINES]
        for raw in shown:
            line = raw.rstrip()
            prefix = line[:1] if line else ""
            if prefix == "@":
                ink = muted
            elif prefix == "+":
                ink = success
            elif prefix == "-":
                ink = danger
            else:
                ink = dim
            body.append("\n" + indent, style=dim)
            body.append(truncate_cells(line, line_width), style=ink)
        # The inline record's own omissions count too: the marker used to say
        # "158 more" over a 500-row change because it counted only the 200
        # rows it held. Zero once the archive's complete rows are painted.
        hidden = len(diff) - len(shown)
        if self._full_diff_rows is None or not self._full_diff_shown:
            hidden += self._diff_omitted
        if hidden <= 0:
            return body, None
        marker = _more_marker(_tc.more_diff_lines(count=hidden, shown=str(hidden)))
        body.append("\n" + indent, style=dim)
        painted = truncate_cells(marker, line_width)
        body.append(painted, style=dim)
        # The action at the point of need (UX round 1, U2): the header's own
        # hint, repeated on the marker while a deeper level exists. Dropped
        # rather than clipped when the row cannot hold it whole.
        if offered and cell_len(painted) + 1 + cell_len(hint := expand_hint()) <= line_width:
            body.append(" ")
            body.append(hint, style=offer_ink)
        return body, len(shown) + 1

    def _name_col(self, width: int) -> int:
        """The ledger's shared name column, in cells.

        Read from the transcript rather than fixed here, because the column is a
        SPINE: every card has to agree on it or the ledger stops being a column.
        The transcript widens it to fit the longest name on screen when the frame
        can afford it, so two MCP tools sharing a seven-character prefix stay
        distinguishable at the widths where there is obviously room.
        """
        parent = self.parent
        if isinstance(parent, TranscriptView) and width >= NAME_GROWTH_MIN_ROW:
            return parent.tool_name_col
        return NAME_COL

    def _absorb_bridge(self, details: dict[str, Any] | None) -> None:
        """Re-derive a bridge row's summary, outcome and expansion from ``details``.

        Reset per result like the flags around it: a card rebuilt from a payload
        must never inherit a previous body's outcome. A result with no details
        (an error raised before the tool returned its dict) keeps the call-start
        summary with the failed verb's ink, never a guessed outcome.
        """
        self._bridge_word = ""
        self._bridge_word_short = ""
        self._bridge_tier = ""
        self._bridge_view = None
        if self.tool_name.lower() != "bridge":
            return
        from local_operator.harness.bridge_copy import bridge_expanded, outcome_word
        from local_operator.harness.rows import bridge_row

        payload = details if isinstance(details, Mapping) else {}
        row = bridge_row(self._args, payload)
        self._summary = _strip_control_sequences(
            _bridge_summary(self._args, payload, failed=self._state == "error")
        )
        word = outcome_word(row)
        if word:
            self._bridge_word = _strip_control_sequences(word)
            # refused/failed have no short word, so a narrow cap used to cut
            # the machine code mid-token ("refused · not_p…", design round-2
            # D9): a half code is unsearchable and reads as garbage. Their
            # narrow form is the bare word; the code stays in the expanded card.
            short_row = (
                {**row, "code": None} if row.get("outcome") in ("refused", "failed") else row
            )
            self._bridge_word_short = _strip_control_sequences(
                outcome_word(short_row, short=True) or word
            )
            # inbox_only / awaiting_acceptance / unconfirmed are not failures —
            # something was (or may have been) accepted — so they wear the amber
            # partial ink: beside a success mark for the first two, beside the
            # error mark for `unconfirmed`, whose call settled as an error but
            # must not read as "failed" (QA round 1, Q-2). refused/failed are
            # errors in danger ink.
            self._bridge_tier = "error" if row.get("outcome") in ("refused", "failed") else "warn"
        self._bridge_view = bridge_expanded(row, self._args, payload, failed=self._state == "error")

    def _bridge_reason(self, cap: int, duration: str) -> str:
        """The Team Bridge outcome word that fits ``cap``: full, else the short form.

        Uncapped (the widest-status measurement) the full word. Capped, the full
        word when it fits in front of the glyph and duration, otherwise the
        short word (``not posted`` for ``not posted to a conversation``), which
        then truncates like any reason if even it does not fit. The full
        sentence always leads the expanded card.
        """
        if not cap:
            return self._bridge_word
        room = cap - cell_len(f"{ICON_SUCCESS}  ") - cell_len(duration)
        if cell_len(self._bridge_word) <= room:
            return self._bridge_word
        return self._bridge_word_short or self._bridge_word

    def _build_row(self, width: int) -> Text:
        """The single summary row — the ONE-LINE guarantee lives here."""
        # Before any read of `_summary` this frame: a settled send row composed
        # in another language repaints in the active one (review round 1, R1).
        self._refresh_localized_summary()
        dim = bindings.style("tool.row.dim")
        # See `bindings.BY_ELEMENT["tool.row.name_running"].note` for the
        # two-step fade this implements. `queued` is live but not executing, and
        # it keeps the live fade deliberately: its row is still waiting for the
        # work the call names, and dropping the green the moment dictation ended
        # would read as the row having stopped — which is the impression the
        # whole stuck-compose report is about.
        running = self._state in ("running", "composing", "queued")
        # Liveness outranks identity: a live row keeps the fade's green, and
        # the category hue applies only once the row has settled. Two signals
        # on one span would mean the ledger said "what kind" and "is it live"
        # in the same place, which is how the outcome column lost its own
        # meaning before D12 was narrowed.
        name_style = (
            bindings.style("tool.row.name_running")
            if running
            else bindings.style(_category_element(self.tool_name))
        )
        summary_element = "tool.row.summary_running" if running else "tool.row.summary_settled"
        summary_style = bindings.style(summary_element)
        # The LEFT inset is taken off the budget before anything is measured,
        # so every rung below — the name column, the D8 status cap, the narrow
        # degradation ladder — sizes itself against the column it will really
        # be drawn in. Taking it later would let a rung fit itself to a width
        # the row no longer has and clip on the right.
        # Same threshold and same derivation the copy gutter reads
        # (`_row_indent`), against the width being BUILT rather than the last
        # one built, because this runs before `_built_width` is updated.
        indent = row_indent(width, self.fold_depth)
        # The content box the NAME COLUMN is gated on — the SAME derivation
        # `_refresh_row` records the name column against, so the guard's question
        # and the builder's answer cannot be asked of two different widths (R2).
        name_width = row_body_width(width, self.fold_depth)
        # D12: the LEDGER's right edge, not this row's own. A fold row draws from
        # `indent` and measures its content box off the depth-0 body width, so
        # every row's right edge — and the status column right-aligned at it —
        # lands on the same cell at every depth. Measuring the box against the
        # row's own depth-reduced width walked a revealed row's clock two cells
        # left per level, so one column of durations painted as three.
        width = row_body_width(width, 0)
        # The row is painted FROM `indent` (the fold step) and its right edge is
        # the ledger's column, so the indent is not free space: every segment that
        # budgets the summary has to take it off first. It used to be taken off
        # only after the fact, and a row whose summary hit its cap ended one
        # cell right of a short row at the same level and two cells right at the
        # next — the status column walked in steps inside one open fold.
        avail = max(1, width - indent)

        # Status segment (right-aligned), capped at width // 3 (D8) and then
        # hard-clamped so no state can ever push the row past its card.
        # A Team Bridge outcome word never widens it: the row's summary (what was
        # said, and where) keeps priority, and below the width where the full
        # word fits this third the SHORT word carries the distinction instead
        # (`_bridge_reason`; design round 1, UI D1 applied to the TUI).
        status_cap = max(8, width // 3)
        status_runs = _clamp_runs(self._status_runs(status_cap), max(0, width - 3))
        status_cells = sum(cell_len(text) for text, _style in status_runs)

        # Prefix: icon + space + name column + space. The status segment and
        # both separator cells are part of the summary budget (TUI-018). The
        # name column is cell-width bound and ADAPTIVE: below the full column
        # width the name shrinks (truncated by CELL width — len() on a wide
        # CJK/emoji name would break the spine) before the row overflows its
        # card and clips the status off-screen.
        icon = tool_icon(self.tool_name)
        label = display_name(self.tool_name)
        name_budget = avail - (2 + status_cells + 2)
        if name_budget < 2 and (
            self._state in ("error", "interrupted")
            or self._partial
            or self._kernel_reset
            or self._bridge_tier
        ):
            # The status is the only segment carrying free text, so it is the
            # one that gives way first. A failing row used to be the ONLY row
            # in a narrow ledger to lose its name — its neighbours kept three
            # cells of identity while it rendered `<icon>  … ✗ 0.0s`, spending
            # a cell on an ellipsis to say nothing and dropping the one fact
            # that makes the row worth reading: WHICH tool failed.
            status_runs = _clamp_runs(self._status_runs(status_cap, terse=True), max(0, width - 3))
            status_cells = sum(cell_len(text) for text, _style in status_runs)
            name_budget = avail - (2 + status_cells + 2)
        if name_budget < 2:
            # Too narrow for even a shrunken name: degrade to icon + status
            # so the outcome column survives. This is the last rung.
            row = _row_text()
            if indent:
                row.append(" " * indent, style=dim)
            row.append(icon + " ", style=dim)
            if status_runs:
                used = cell_len(row.plain)
                pad = max(1, width - used - status_cells)
                row.append(" " * pad, style=dim)
                for text, style in status_runs:
                    row.append(text, style=style)
            return row

        name_col = min(self._name_col(name_width), name_budget)
        name = truncate_cells(label, name_col)
        name = name + " " * max(0, name_col - cell_len(name))
        prefix_cells = 2 + name_col + 1

        # The trailing slot holds ONE of two things, never both: the expand
        # affordance when there is output to reveal, or the one-shot answer
        # when the user activated a row that has none. They are mutually
        # exclusive by construction — a notice is only ever set on a row that
        # cannot expand — so they share a budget and a column.
        #
        # They do NOT share a priority. The affordance is an OFFER: chrome,
        # and the D8 floor drops it before it may eat into the summary. The
        # notice is an ANSWER to a keystroke the user just pressed, and it
        # outranks the summary — which on a no-output row is the least
        # interesting thing present, has not changed, and is still readable
        # underneath. Treating the two the same is how the ORIGINAL bug came
        # back: at 46 columns the floor dropped the notice too, so activating
        # an inert row left a byte-identical frame.
        slot = ""
        slot_element = "tool.row.slot_offer"
        remaining = max(0, avail - prefix_cells - status_cells - 2)
        # The imagegen variant's cancel affordance (see `IMAGE_INTERRUPT_HINT`).
        # It takes the slot ahead of the expand offer while the call can still
        # be stopped — "how do I stop this" is the load-bearing question on a
        # live row, and the row still expands on click; only its LABEL yields.
        # A call already saying `cancelling` has BEEN stopped: the hint would
        # promise a stop already in flight, and the key's next activation is
        # not "stop the call" (a double-press quits; a later press re-requests
        # — design round 1, D2). The gate reads the PAINTED word through the
        # same function the state line paints with, so the two cannot drift.
        # NOT for the video tool (surfaces programme, ruling R4): ctrl+c
        # interrupts the TURN, and a video job is registered detached and
        # cancelled post-turn through the job rail (`jobs op='cancel'`) — the
        # hint would promise a stop this key does not perform (contract §4.2).
        # The exclusion lives HERE, not in `_is_imagegen()`: the live body,
        # settle absorption and failure arms must still apply to video.
        # When the hint cannot fit, the generic arms below run unchanged, so a
        # narrow row keeps whatever affordance it already had.
        interrupt_hint = ""
        live_word = imagegen_mod.imagegen_state_word(
            self._state, self._imagegen_live.state if self._imagegen_live else None
        )
        if (
            self._state in ("queued", "running")
            and self._is_imagegen()
            and live_word != imagegen_mod.STATE_CANCELLING
            and not imagegen_mod.is_video_gen_tool(self.tool_name)
        ):
            interrupt = image_interrupt_hint()
            if remaining - (cell_len(interrupt) + 1) >= _SUMMARY_FLOOR:
                interrupt_hint = interrupt
        if interrupt_hint:
            slot = interrupt_hint
        elif self.can_expand():
            # See `bindings.BY_ELEMENT["tool.row.slot_offer"].note`.
            if (
                self.tool_name.lower() == "web_search"
                or self._is_fetch_card
                or self._hovered
                or self._focused
            ):
                # An open preview with rows still behind it offers the next
                # level rather than the collapse the next press will not do.
                offer = (
                    collapse_hint()
                    if self._expanded and not self._full_diff_offered()
                    else expand_hint()
                )
                if remaining - (cell_len(offer) + 1) >= _SUMMARY_FLOOR:
                    slot = offer
        elif self._notice:
            # See `bindings.BY_ELEMENT["tool.row.slot_notice"].note`.
            slot_element = "tool.row.slot_notice"
            for rung in NOTICE_LADDER.get(self._notice, (self._notice,)):
                if cell_len(rung) + 1 <= remaining:
                    slot = rung
                    break
        slot_cells = cell_len(slot) + 1 if slot else 0
        budget = max(0, remaining - slot_cells)
        # The ladder below belongs to the compose-shaped summary ALONE, and the
        # state test is what says so. `_compose_facts` was the only gate, and it
        # outlived the state that set it: every row that had ever composed took
        # this branch for the rest of its life, where "shed the label, keep the
        # facts" means "shed the COMMAND, keep a byte count from a minute ago".
        # `begin_running` now clears the field, and this makes the invariant
        # checkable from the render side too, so the next way to leave it set
        # cannot reopen the same hole.
        # A user-run receipt leads with a five-cell attribution chip. It sits
        # INSIDE the summary budget so the truncation ladder keeps it ahead of
        # the command — scrolling back to find your own `! git status` works
        # exactly when the row is narrow enough to hide everything else.
        if self.user_run:
            chip = _t_tc(_tc.chip_you()) + " "
            chip_cells = cell_len(chip)
            if chip_cells < budget:
                row_chip = chip
                budget -= chip_cells
            else:
                row_chip = ""
        else:
            row_chip = ""
        composed = self._compose_facts and self._state in (
            "composing",
            "queued",
            "interrupted",
            "error",
        )
        if composed:
            # The label is shed WHOLE before the facts are touched, the same
            # ladder this file uses for the key hints and the approval clause.
            # Truncating instead protected `composing…` — seventeen cells that
            # say nothing new next to a row that is already visibly live — while
            # cutting the byte count and the clock, which are the only two
            # things on the row that move.
            #
            # The trigger is the CARD's width, not the residual budget, because
            # the budget is not monotone in the width: the status segment's cap
            # (`max(8, width // 3)`) crosses the reason's length on the way down
            # and hands cells BACK, so a budget test shed the label at 66,
            # restored it at 62 and shed it again at 54. A width the full form
            # needs is a constant, so comparing against it can only flip once —
            # the same argument `_verbose_min_width` makes for the approval row.
            summary = self._summary
            if width < self._label_min_width() or cell_len(summary) > budget:
                summary = truncate_cells(self._compose_facts, budget)
        else:
            # The IDENTITY, in every other state, truncated by the one rule the
            # settled row uses — which is the whole of the owner's ask: "the
            # command abbreviated within the available horizontal line space for
            # all bash/command line calls". One rule, so a call cannot read as
            # one thing running and another thing done.
            #
            # Streaming output no longer displaces it. It used to, and there was
            # no state of the card from which the command could then be read;
            # the stream now goes to the EXPANSION, where the user asks for it.
            summary = truncate_cells(self._summary, budget)

        row = _row_text()
        if indent:
            row.append(" " * indent, style=dim)
        # See `bindings.BY_ELEMENT["tool.row.icon_running"].note`.
        #
        # A SETTLED icon takes the name's own category ink rather than one
        # flat grey. The name is already category-coded
        # (`tool.row.name_read`/`_mutate`/`_exec`/`_meta`), but the glyph
        # beside it was `dim` for every tool — so the one mark that carries
        # identity by SHAPE was also the one mark with no colour, and a
        # settled ledger read as a wall of grey. Reusing `name_style` keeps
        # icon and name in one ink per category and mints no new token.
        # A running or failed row is unaffected: those branches own the icon.
        icon_style = bindings.style("tool.row.icon_running") if running else name_style
        row.append(icon + " ", style=icon_style)
        row.append(name, style=name_style)
        row.append(" ", style=dim)
        if row_chip:
            # See `bindings.BY_ELEMENT["tool.row.chip_running"].note`.
            chip_element = "tool.row.chip_settled" if not running else "tool.row.chip_running"
            row.append(row_chip, style=bindings.style(chip_element))
        # The state word leads the summary and takes the amber ink on its own run
        # (design round 1, D4); every other summary is one run.
        state_word = (
            delivery_outcome_words().get(self._send_delivery_code, "")
            if self._partial and self._is_send and self._send_delivery_code
            else ""
        )
        before, word_run, rest = _delivery_word_run(
            summary, word=state_word, marker=self._send_mode_marker
        )
        if word_run:
            if before:
                row.append(before, style=summary_style)
            row.append(word_run, style=bindings.style("tool.status.partial_glyph"))
            row.append(rest, style=summary_style)
        else:
            row.append(summary, style=summary_style)

        # ONE right-aligned tail: the slot and the status share a single pad,
        # so the slot is a COLUMN instead of trailing the summary wherever
        # that happens to end. Appended after the summary it landed at a
        # different cell on every row and slid as the summary truncated —
        # jogging left and right under the eye while the outcome beside it
        # was pinned precisely so that would not happen (D27).
        tail_cells = slot_cells + status_cells
        if tail_cells:
            used = cell_len(row.plain)
            row.append(" " * max(1, width - used - tail_cells), style=dim)
            if slot:
                row.append(slot, style=bindings.style(slot_element))
                row.append(" ", style=dim)
            for text, style in status_runs:
                row.append(text, style=style)
        return row

    @property
    def contributes_name(self) -> bool:
        """Whether this row's name may widen the ledger's shared column.

        A call still being DICTATED must not: the name is model-controlled and
        arrives in fragments, so one announced 200-character name took the column
        to its cap, shifted every settled receipt beside it, and kept the width
        after the row settled as `never sent`. ``queued`` inherits that refusal
        for the same reason it inherits the state: the call it names has not
        started, so the name has not been earned yet — and the transition that
        does earn it (`begin_running`) already invalidates the column for a row
        arriving from either state. The same argument the column already makes
        for a pending approval.
        """
        return self._state not in ("composing", "queued") and self._summary[:10] != "never sent"

    def _ledger_name_col(self) -> int:
        """The shared column's current width, or the fixed floor off-ledger."""
        parent = self.parent
        return parent.tool_name_col if isinstance(parent, TranscriptView) else NAME_COL

    def _label_min_width(self) -> int:
        """Card width at or above which the summary keeps its whole label.

        Counted, not discovered by comparing against a live budget: the budget
        moves non-monotonically as the frame narrows, because the status segment's
        cap sheds its reason on the way down and returns those cells to the
        summary. A width the full row needs is a constant, so the label can only
        flip once — shed as the terminal narrows, never restored.

        Everything the row spends before the summary at its WIDEST: the inner
        padding, icon, name column and their separators, the widest status the
        card can show, and the label itself.
        """
        widest_status = sum(cell_len(text) for text, _style in self._status_runs())
        return (
            2  # inner padding, one cell each side (kit rule)
            + 2  # icon and its separator
            # The WIDEST column the ledger can hand this row: the threshold has
            # to be a constant, so it cannot depend on the frame that is being
            # tested against it.
            + max(NAME_COL, self._ledger_name_col())
            + 1  # separator after the name column
            + cell_len(self._summary)
            + (widest_status + 2 if widest_status else 0)
        )

    def _status_runs(self, cap: int = 0, *, terse: bool = False) -> list[tuple[str, Style]]:
        """The right-aligned status as (text, style) runs (D12/D13/D28).

        Diff counters ride in FRONT of the outcome glyph and are the first
        thing dropped when the cap bites: how a write went is core, how much
        it wrote is meta. ``terse`` goes one step further and drops the
        failure reason too; see :meth:`_outcome_runs`.
        """
        if self._state == "waiting":
            # A pending approval is not an interruption or an execution clock.
            # At very narrow widths omit the label, never replace it with an
            # outcome glyph that falsely says the tool completed.
            # Measured in terminal CELLS: a translated word may be wide (CJK),
            # and `len` would let it overrun the cap it was checked against.
            word = _t_st(_ts.waiting())
            text = word if not cap or cap >= cell_len(word) else ""
            return [(text, bindings.style("tool.status.running_duration"))]
        if self._state == "queued":
            # Announced, dictated, not started. The state word is the whole
            # content: there is no duration to show (nothing ran) and no clock
            # to keep (the dictation ended). It sits in the status column rather
            # than the summary because the column is where the ledger says what
            # a row is DOING, which is exactly the question this row could not
            # answer before (see `mark_queued`). Shed whole below its width,
            # never truncated into a meaningless fragment — and never replaced
            # by an outcome glyph, which would claim the call completed.
            word = queued_label()
            text = word if not cap or cap >= cell_len(word) else ""
            return [(text, bindings.style("tool.status.running_duration"))]
        if self._state == "composing":
            # Nothing has RUN, so there is no execution time to report. The
            # dictation clock rides in the summary instead (`_render_composing`)
            # where it is next to the byte count it belongs with.
            return []
        if self._state == "running":
            # D28 said "no trailing glyph until the duration lands", and the
            # glyph still waits — an outcome column may only ever show an
            # outcome. But the DURATION lands immediately, and withholding it
            # left the one row on screen that is actually consuming time as the
            # only row with no time on it. Reported against a call at 34s whose
            # card said nothing while the working line said 34s: the card was
            # not stuck, it was silent, and a silent row and a stuck row are the
            # same frame.
            #
            # Two blanks stand in for `<glyph> `, so the number lands in exactly
            # the column the ✓ beside it will use when it settles. The spine
            # holds and the row does not jump on settling.
            #
            dim = bindings.style("tool.status.running_duration")
            # A REPLAYED live row has a clock only when its call's start is
            # KNOWN. `subagent_view` rebuilds a child's trajectory into cards
            # and leaves the outcome-less ones running, and
            # `_mark_pending_tool_rows` repaints a row the owner is still
            # executing; in both, the start is knowable only if somebody
            # supplied it — the session's folded epoch for a call a live
            # producer stamped (see `restore`), nothing at all for a child row
            # or a legacy producer. Where nothing was supplied, `_started` would
            # be when the PAGE painted the row, so a clock here counted up from
            # zero and reset to zero every time an earlier entry changed. A
            # clock started from the wrong zero is worse than no clock.
            #
            # "No clock" is NOT "no state", though, and returning `[]` made this
            # the only row in the ladder with an empty status column — silent in
            # the exact cell a reader checks to answer "is this thing alive?",
            # which is the frame the paragraph above exists to prevent (a silent
            # row and a stuck row are the same frame). It is sharpest here: a
            # 30-minute `wait` is reached by a deliberate sidebar switch made to
            # ask that very question. So say the state in words, the way
            # `waiting` does one arm up — the honest, number-free statement the
            # expansion already shows as `⋯ running`.
            #
            # Sized to the settled spine deliberately: "running" is exactly
            # `<glyph> ` + DURATION_COL cells, so the row occupies the same
            # cells before and after settling and the summary is budgeted
            # identically at every width. A shorter label would let the summary
            # grow while running and then LOSE characters at the instant the
            # tool returned — the row rewriting itself under the reader's eye at
            # narrow widths. Shed whole below the width that holds it, never
            # truncated: a clipped `runn…` is noise, and an outcome glyph here
            # would falsely claim the tool completed.
            elapsed = self._elapsed()
            if elapsed is None:
                word = running_label()
                text = word if not cap or cap >= cell_len(word) else ""
                return [(text, dim)]
            text = format_clock(elapsed)
            return [("  ", dim), (text.rjust(DURATION_COL), dim)]
        core = self._outcome_runs(cap, terse=terse)
        diff = self._diff_runs()
        if not diff:
            return core
        core_cells = sum(cell_len(text) for text, _style in core)
        diff_cells = sum(cell_len(text) for text, _style in diff)
        if cap and core_cells + diff_cells > cap:
            return core
        return diff + core

    def _diff_runs(self) -> list[tuple[str, Style]]:
        """``+N`` / ``-N`` counters, tinted success/danger. Empty when unknown."""
        runs: list[tuple[str, Style]] = []
        if self._added > 0:
            runs.append((f"+{self._added} ", bindings.style("tool.status.diff_added")))
        if self._removed > 0:
            runs.append((f"-{self._removed} ", bindings.style("tool.status.diff_removed")))
        return runs

    def _outcome_runs(self, cap: int = 0, *, terse: bool = False) -> list[tuple[str, Style]]:
        """The settled outcome as runs: ``[reason] <glyph> <duration>``.

        ONE shape for all three settled states, which is what makes the
        column a column. The duration is right-justified into
        :data:`DURATION_COL` and the glyph sits immediately in front of it,
        so ``✓``, ``✗`` and ``⊘`` land on the same cell whatever preceded
        them and whether the tool took 0.4s or 12.3s. A column of pass/fail
        marks that wobbles by a cell per row is a column the eye has to read
        instead of scan — which defeats the reason the status segment is
        right-aligned in the first place.

        Interrupted used to be the exception: it returned ``⊘ interrupted``
        with no duration at all and sat six cells left of its neighbours.
        That is the worst row to leave out of the column, because one Esc
        marks EVERY tool still in flight, so the hole opened across a whole
        run of rows exactly where an operator scans to find where work
        stopped.

        ``terse`` drops the reason text. The caller reaches for it when the
        row is too narrow to keep both a tool NAME and a message: identity
        outranks explanation, because a row that cannot say which tool failed
        has stopped being a ledger entry.
        """
        dim = bindings.style("tool.status.duration")
        if self._duration is None:
            # No interval to show: a legacy row written before the harness
            # persisted `duration_s`, a value that failed `parse_duration`, or
            # a call whose result never reached the transcript. `self._duration
            # or 0.0` rendered those as `0.0s`, which is not a missing number,
            # it is a wrong one — it says the tool returned instantly. Blank
            # keeps the column aligned and says nothing, which is the truth.
            duration = " " * DURATION_COL
        else:
            # The row's own clock is the ledger's one duration grammar — see
            # :func:`format_clock`, which the fold bar and the By-response foot
            # also draw, so the three cannot disagree in the same column.
            duration = format_clock(self._duration).rjust(DURATION_COL)
        if (
            self._state == "success"
            and not self._partial
            and not self._kernel_reset
            and self._bridge_tier != "warn"
            and not self._stop_pending
        ):
            # See `bindings.BY_ELEMENT["tool.status.success_glyph"].note`.
            success_ink = bindings.style("tool.status.success_glyph")
            return [(f"{ICON_SUCCESS} ", success_ink), (duration, dim)]

        # The GLYPH sits in the status column with the duration, not at the head
        # of the reason (D20). The right edge is where an operator scans a run
        # of tool rows for pass/fail, and putting `✗` before a right-aligned
        # message moved the failed row's glyph ~25 cells left of the `✓` on every
        # neighbouring row — so the scan found a hole exactly where the answer
        # should be. The reason keeps the space to the glyph's left.
        #
        # `abbreviates` is what separates the two failing states. An error
        # message is CONTENT: `internal error: worker di…` still carries the
        # failure even cut short, so it truncates. "interrupted" is not — it
        # is a constant restating what ⊘ already means, so truncating it buys
        # nothing and costs discrimination: at 46 columns a real failure and
        # a user stop both painted `inte…`, identical in the leftmost and
        # longest column, which is the one the eye lands on first. Below the
        # width that holds the word whole it is dropped, and the glyph column
        # carries the state alone — which it can, being distinguishable from
        # ✓ and ✗ with no colour at all.
        #
        # `word_tint` is None for every arm except `interrupted`, whose word
        # splits from the glyph's ink (see that arm): the reason run falls back
        # to `tint` and the arms that never set it are untouched.
        word_tint: Style | None = None
        if self._state == "success" and self._bridge_tier == "warn":
            # A Team Bridge call that RAN but whose result is not what a plain
            # ✓ promises: accepted only into a peer's private inbox, posted to an
            # agent not yet accepted, or not confirmed. The success glyph stays
            # (nothing failed) in the amber partial pair the kernel-reset arm
            # spends, and the word names which — so "sent" can never pass for
            # "seen in a conversation" (the incident this row exists for).
            glyph = ICON_SUCCESS
            reason = self._bridge_reason(cap, duration)
            tint = bindings.style("tool.status.partial_glyph")
            abbreviates = True
        elif self._state == "success":
            if self._stop_pending:
                # ACCEPTED, NOT CONFIRMED — so it cannot paint the completed
                # stop's `✓`. The outcome is not an error either (nothing was
                # refused and nothing failed), which is exactly the pair `!` in
                # the amber the card already spends on "attention, not failure"
                # states. The word names the ONE fact the row must not lose,
                # because the receipt that says it lives a click away.
                glyph = ICON_ATTENTION
                reason = _stop_pending_label()
                tint = bindings.style("tool.status.partial_glyph")
                abbreviates = True
            elif self._partial:
                # PARTIAL: the tool answered, but not about the whole tree it was
                # asked about. It gets its own glyph and the state's own ink —
                # `warning`, the amber this card already spends on a harness state
                # line (`tool.live.advisory`) — because the collapsed row is where
                # an operator decides whether an answer is WHOLE, and design review
                # D1 measured the alternative: nine cards in one frame, six of them
                # truncated searches, every one painting `✓ 0.4s` beside its
                # arguments. A bound nobody can see does not fix the reported
                # problem. The disclosure itself is promoted exactly as an error's
                # cause is, so the row that cannot show the note still says it.
                glyph = ICON_PARTIAL
                # The lead when the text carries one, and a fixed label when it
                # does not: the flag is what says the RESULT is partial, so the row
                # must be able to state that even where there is no disclosure
                # sentence to promote (design review round 2, D2-3).
                reason = self._partial_reason() or _partial_label()
                if self._switch_row_names_its_outcome():
                    # A model switch that took but raised afterwards: the row
                    # already leads with `switched (error)`, and "Partial" would
                    # misname it — the switch is whole, the error came after
                    # (design round 2, D9). The glyph and tint carry the warning.
                    reason = ""
                tint = bindings.style("tool.status.partial_glyph")
                abbreviates = True
            else:
                # KERNEL RESET (design review round 1, D2): the call RAN, so the
                # outcome glyph and the settled ground stay a success — but the
                # session fact must be visible WITHOUT expanding. The notice's own
                # head (or, when the text carries none, its short label) rides the
                # reason slot in the amber warning pair the partial marker spends,
                # promoted exactly as a partial disclosure is, so a row that
                # cannot show the note still names the state. Nothing here claims
                # the call failed: it is a fact about the session it ran on.
                glyph = ICON_SUCCESS
                reason = self._reset_reason() or _reset_label()
                tint = bindings.style("tool.status.partial_glyph")
                abbreviates = True
        elif self._state == "interrupted":
            # `bindings.BY_ELEMENT["tool.status.interrupted"]` deliberately
            # keeps `dim`, not a hue: see its note. The WORD splits from the
            # glyph's ink (review round 1, D1): `dim` measured 4.18:1 on
            # `surface` — under the 4.5:1 text floor — and the word is the
            # state's carrier, so it takes `muted` (7.93:1) while the ⊘ keeps
            # `dim` (the 3:1 icon floor).
            glyph, reason = ICON_INTERRUPTED, _interrupt_word(self._interrupt_label)
            tint = bindings.style("tool.status.interrupted")
            word_tint = bindings.style("tool.status.interrupted_word")
            abbreviates = False
        else:
            danger = bindings.style("tool.status.error_glyph")
            reason = self._send_failed_reason() or self._error_text()
            glyph, tint = ICON_ERROR, danger
            if self._bridge_word:
                # `refused · not_permitted` beats the tool's own sentence in a
                # cap a third of the row wide: the code is what an operator
                # searches for, and the sentence leads the expansion anyway.
                reason = self._bridge_reason(cap, duration)
            if self._bridge_tier == "warn":
                # `delivery unconfirmed`: the hub may have taken the post, so
                # the ✗ stays (the call did not confirm) but in the amber pair —
                # danger ink would invite the duplicate re-post the word exists
                # to prevent (QA round 1, Q-2).
                tint = bindings.style("tool.status.partial_glyph")
            abbreviates = True

        runs: list[tuple[str, Style]] = []
        word_ink = word_tint or tint
        if not terse and reason:
            if cap:
                # Uncapped, the caller clamps downstream and the reason rides
                # whole; capped, it has to fit in front of the glyph.
                room = max(0, cap - cell_len(f"{glyph}  ") - cell_len(duration))
                if self._delivery_failed_reason:
                    # THE WORD SURVIVES; THE CAUSE GIVES WAY (design round 1,
                    # D3). Truncating the composed string cut the discriminator
                    # itself at 60 columns (``not delive…``), which is the very
                    # cell the finding is about: the 13-cell constant is what the
                    # cap exists to carry, and it fits at every width the row is
                    # drawn at, so the cause is what stops short.
                    reason = _cap_failed_reason(
                        send_not_delivered_word(), self._delivery_failed_reason, room
                    )
                elif abbreviates:
                    reason = truncate_cells(reason, room)
                elif cell_len(reason) > room:
                    reason = ""
            # A reason cut down to a bare ellipsis is a cell spent saying
            # "there were words here". Drop it and give the cell back to the
            # columns that still mean something.
            if reason and reason != "…":
                runs.append((f"{reason} ", word_ink))
        runs.append((f"{glyph} ", tint))
        runs.append((duration, dim))
        return runs

    # -- FINALIZED-BLOCK protocol -------------------------------------------
    def settled_rows(self) -> int:
        """Rows settled now: one collapsed, the whole card when expanded."""
        return self._row_count if self._finalized else 0

    def spans_multiple_rows(self) -> bool:
        """Exact: the card already tracks its own height, collapsed or not."""
        return self._row_count > 1


#: The pre-i18n constant names, kept for the importers outside this module
#: (``transcript.py``'s expanders import ``EXPAND_HINT``/``COLLAPSE_HINT``
#: inside their render methods; tests read the others). PEP 562: a name that is
#: not a module global is resolved HERE on each access, so a call-time
#: ``from tool_card import EXPAND_HINT`` gets the active language rather than
#: the English captured at import. A module-level import still freezes the value
#: of the moment it ran — prefer the functions in new code.
_LEGACY_COPY: dict[str, Callable[[], str | dict[str, str]]] = {
    "EXPAND_HINT": expand_hint,
    "COLLAPSE_HINT": collapse_hint,
    "IMAGE_INTERRUPT_HINT": image_interrupt_hint,
    "LIVE_HEADER_RUNNING": live_header_running,
    "LIVE_HEADER_PENDING": live_header_pending,
    # `tui.tool_card.status` (status words). `DELIVERY_OUTCOME_WORDS` is read
    # by the mobile parity test; the rest by tests only.
    "RUNNING_LABEL": running_label,
    "QUEUED_LABEL": queued_label,
    "_PARTIAL_LABEL": _partial_label,
    "_RESET_LABEL": _reset_label,
    "SEND_NOT_DELIVERED_WORD": send_not_delivered_word,
    "DELIVERY_OUTCOME_WORDS": delivery_outcome_words,
    "SWITCH_OUTCOME_WORDS": switch_outcome_words,
}


# Type checkers resolve a module's missing attribute through `__getattr__`'s
# return type, so a single union (str for the labels, dict for the two outcome
# maps) would make every `EXPAND_HINT` read `str | dict` and break callers that
# measure it with `cell_len`. Declaring each legacy name with its exact type
# here gives importers the precise type; the bare annotations bind nothing at
# runtime (and sit under TYPE_CHECKING besides), so PEP 562 still resolves the
# live, active-language value on every access. Keep this list in step with
# `_LEGACY_COPY`.
if TYPE_CHECKING:
    EXPAND_HINT: str
    COLLAPSE_HINT: str
    IMAGE_INTERRUPT_HINT: str
    LIVE_HEADER_RUNNING: str
    LIVE_HEADER_PENDING: str
    RUNNING_LABEL: str
    QUEUED_LABEL: str
    _PARTIAL_LABEL: str
    _RESET_LABEL: str
    SEND_NOT_DELIVERED_WORD: str
    DELIVERY_OUTCOME_WORDS: dict[str, str]
    SWITCH_OUTCOME_WORDS: dict[str, str]


def __getattr__(name: str) -> str | dict[str, str]:
    try:
        return _LEGACY_COPY[name]()
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
