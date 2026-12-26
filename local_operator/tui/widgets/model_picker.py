"""Model picker — the scrollable, filterable list behind ``/model``.

Why a second picker instead of reusing :class:`CommandPicker`: the two answer
different questions. The command picker offers a fixed registry of fifteen names
where the interesting information is the description; this one offers a live
catalogue of *hundreds* of models across a dozen providers where the interesting
information is a comparison — how big is its context, what does it cost, am I
even logged in to the provider that serves it. That means columns, a separator
between what you can use and what you would have to log in for, and a window that
scrolls rather than an "N more" stub.

It shares the command picker's INTERACTION model deliberately, because a user
should not have to learn two: the editor keeps focus and routes Up/Down/PgUp/
PgDn/Enter/Esc in, the query is just the text after ``/model``, and the row is
chosen by a callback rather than by the widget touching the buffer.

The list is never truncated to hide models. A catalogue is only useful if the
model you are hunting for is reachable, so overflow scrolls and filtering is
fuzzy over the string the user can actually see (``provider/id``) — type
``opus``, ``anthropic/``, or ``anthopus`` and all three converge.

The ROW and its RANKING now live in ``local_operator/model/ranking.py`` and are
re-exported below. They left because the phone's model sheet needs the same
order and cannot afford to import textual to get it; what stayed here is the
presentation (``format_window``, ``format_price_pair``), which is written in
``rich.Text`` and has no meaning off a terminal.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Callable

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.app import NoScreen
from textual.widgets import Static

from local_operator.i18n.keys import tui_model_persistence as _model_persistence_keys
from local_operator.i18n.keys import tui_small as copy
from local_operator.i18n.text import active_locale, tr
from local_operator.model.ranking import (
    _MINOR_VERSION_PATTERN,
    _VERSION_PATTERN,
    ModelRow,
    _score,
    _version_key,
    rank_rows,
)
from local_operator.model.tariff import scale_at, window_label
from local_operator.tui import theme as theme_mod
from local_operator.tui.widgets.tool_card import truncate_cells

#: The slice's catalogued copy, resolved per frame. This module holds no copy
#: CONSTANT, so it registers no locale refresher (text.py: only constants
#: re-materialise when the active locale moves).
_t = tr("tui.small")

#: Re-exported so every importer of this module keeps working after the ranking
#: moved to ``model/ranking.py``: ``tui/app.py``, ``settings_view``, ``editor``
#: and three test modules all name these here, and the move was made to let the
#: MOBILE daemon rank without importing textual — not to churn the TUI's own
#: call sites. The private names are listed too because the tests that pin the
#: measured regressions (kimi-k2, first-number-not-largest) reach for them.
__all__ = [
    "MAX_VISIBLE_ROWS",
    "PERSIST_CLAUSE_MARKER",
    "PERSIST_HINT_PREFIX",
    "ModelPicker",
    "ModelRow",
    "_MINOR_VERSION_PATTERN",
    "_VERSION_PATTERN",
    "_score",
    "_version_key",
    "format_price_pair",
    "format_window",
    "rank_rows",
]

#: Cursor glyph and its gutter. Identical to the command picker's and the
#: session picker's, because all three lists appear in the same place and a
#: different caret would read as a different kind of control. This said
#: "identical" while shipping ``›`` against the others' ``❯`` — three pickers,
#: two glyphs — until the round that put four cards on one ramp made them a
#: family and the divergence had to be settled.
_CURSOR = "❯"
_GUTTER_CELLS = 2

#: One cell of breathing room at the right edge, matching the transcript's.
_EDGE_MARGIN = 1

#: Minimum gap between the id column and the numbers. Wider than the single
#: space inside a column so the two read as separate groups rather than one run
#: — the same rule the status band's group seam follows.
_COLUMN_GAP = 2

#: Hard ceiling on visible rows, and the fraction of the screen the list may
#: take. A picker that eats the transcript is worse than one that scrolls: the
#: user is choosing a model to use ON the conversation they can no longer see.
#: The lead of ``app.PERSIST_HINT``, used to RECOGNISE that clause inside the
#: `` · ``-joined status string so the footer can give it its own protected row
#: (it is the one clause that must survive verbatim at narrow widths). Matched
#: by PREFIX because the app composes it with other clauses; kept as a constant
#: here rather than imported from ``app`` because ``app`` imports this module.
#: ``test_persist_hint_prefix_matches_app`` asserts the two never drift.
PERSIST_HINT_PREFIX = "/model default"

#: Stable, locale-independent MARKER the app writes into the picker's `` · ``-joined
#: status where the persistence clause belongs.
#:
#: The clause is COPY — it has an audited key in every shipped locale
#: (``tui.model_persistence.persist``) — and the app no longer puts the English
#: sentence into the footer. It could not stay there: the status string is
#: composed by the APP at populate time while the footer is painted by the
#: WIDGET on repaints the app never sees (a resize, a scroll, a key, a locale
#: move), so a status carrying English prose kept painting English after the
#: user switched language — the one remaining authored-English surface.
#:
#: The marker DEFERS the resolution to `_footer_rows`, the single place that knows
#: a footer row is being painted. What the app hands over is therefore the same
#: token in every locale, and what the widget paints is whatever the active
#: locale resolves the key to.
#:
#: THE NUL LEAD MAKES COLLISION IMPOSSIBLE: no catalogue string, translation,
#: model id or status clause can equal it, and recognition below compares by
#: EQUALITY. It must never be PREFIX-matched: ``PERSIST_HINT_PREFIX`` names the
#: legacy ENGLISH clause that CLI/help/receipt consumers still print, and that
#: parser is never handed this marker nor any translated bytes (the marker is
#: matched first, before the prefix test, and the resolution happens after the
#: split).
PERSIST_CLAUSE_MARKER = "\x00tui.model_persistence.persist"


def _persist_clause() -> str:
    """The persistence clause in the ACTIVE locale, resolved once per paint.

    Resolved here rather than in the app because the footer is painted text: a
    repaint that the app did not initiate (resize, scroll, hover, locale move)
    has to render the CURRENT locale, and the status string the clause arrived in
    must stay locale-free so it can be re-resolved without re-composing it.

    A read of the already-loaded in-memory catalogue and nothing else — no
    credential read, no catalogue repopulation, no provider request — so a
    repaint costs exactly what it did before this clause was localized.
    """
    return _model_persistence_keys.persist().envelope(locale=active_locale())["text"]


def _split_persistence(status: str) -> tuple[list[str], str]:
    """Split ``status`` into its ordinary clauses and the protected clause.

    Returns ``(ordinary, persistent)``; ``persistent`` is ``""`` when the status
    carries no persistence clause. Both footer surfaces (the painted rows and the
    row budget) go through this one function so "the footer offers it" and "the
    footer reserves a row for it" cannot disagree.

    THE MARKER WINS AND IS MATCHED BY EQUALITY. It is the only spelling that asks
    for a resolution, and it must never reach ``PERSIST_HINT_PREFIX``: that parser
    recognises a legacy ENGLISH lead so the footer can protect a clause the app no
    longer composes, and a translated clause must never be fed into it (a French
    clause starting with the same command would otherwise be mistaken for the
    legacy one and lose its own translation).

    The legacy branch is unchanged behaviour for any caller that still composes
    the English footer: the clause is returned BYTE-FOR-BYTE, exactly as before
    this marker existed.
    """
    parts = [part for part in status.split(_SEAM) if part]
    if PERSIST_CLAUSE_MARKER in parts:
        return [part for part in parts if part != PERSIST_CLAUSE_MARKER], _persist_clause()
    legacy = next((part for part in parts if part.startswith(PERSIST_HINT_PREFIX)), None)
    if legacy is None:
        return parts, ""
    return [part for part in parts if part != legacy], legacy


#: The argument words ``/model`` consumes as COMMANDS rather than as selectors
#: to rank rows against. Typing one filters the catalogue to nothing by
#: construction — no row is named `default`, and no model id starts with
#: `--all` — so the empty-state row says what the word does instead of
#: reporting a failed search (UX review round 3, U3).
#: Kept beside ``PERSIST_HINT_PREFIX`` because both exist for the same reason:
#: this widget has to recognise the app's `/model` vocabulary without importing
#: ``app``, which imports this module. ``test_persist_keywords_match_app``
#: asserts they stay in step with the handler's own dispatch.
_PERSIST_KEYWORDS = frozenset({"default", "saved", "--all"})


def _keyword_row(keyword: str) -> str:
    """The empty-state row for a `/model` argument that is a COMMAND word.

    Held to the same budget ``PERSIST_HINT`` is (design review round 1, D2).
    The footer's body is ``width - _GUTTER_CELLS - _EDGE_MARGIN``, so 47 cells
    at the 50-column floor; the first version of this row read `default is a
    command, not a model — enter runs it` at 49 cells and truncated there to
    `…not a model — enter…`, cutting the actionable half and leaving only the
    negative clause at exactly the width where the user has least room to work
    out what to do instead. The shorter carrier keeps BOTH halves — what the
    word is, and what Enter will do with it — at every width the picker
    renders at. `test_the_keyword_row_fits_the_narrow_footer` pins the ceiling.
    """
    return f"{keyword} is a command — enter runs it"


def _partial_keyword_row(keyword: str) -> str:
    """The same row while the command word is still being TYPED.

    A sibling of :func:`_keyword_row` rather than an inline f-string (code
    review round 2, R17): D2's budget applies to whichever of the two rows the
    user is looking at, and only the one that had a helper had a ceiling test.
    Built here so `test_the_keyword_row_fits_the_narrow_footer` measures both.

    Same subject and same shape as the settled row, differing only in the half
    that says what to do — so the row does not change out from under the reader
    on the keystroke that completes the word. `enter runs it` is deliberately
    NOT promised while the word is partial: Enter there is an ordinary failed
    search, and the promise would be false.
    """
    return f"{keyword} is a command — keep typing"


MAX_VISIBLE_ROWS = 14
_SCREEN_HEIGHT_FRACTION = 3

#: The seam the app joins footer clauses with (``_status_line``) and the one the
#: footer puts between its own count and the status, so the whole line reads as
#: one run of clauses rather than two kinds of separator.
_SEAM = " · "

#: Where a footer clause's first value ends — see `_fit_clauses`.
_FIRST_VALUE_END = re.compile(r", | — ")

#: Below this width the numbers are dropped and the row is just the selector.
#: Two columns of metadata in 40 cells leaves nothing for the id, which is the
#: part being chosen.
_NUMBERS_MIN_WIDTH = 56

#: Below this PICKER width the full window word is paid for out of the model id:
#: measured at 56-65 cells (design round 1, D4), where ``off-peak``'s 8 cells turned
#: ``deepseek-v4-flash-vision-exp`` into ``…-flash-vis…`` on a row that fitted in
#: full before. The id is what the user is choosing and is recoverable from
#: nothing else on the row; the word is recoverable from the number beside it, so
#: the schedule's SHORT form is painted in that band instead. Above it there is
#: room for the whole word, and the whole word is the honest one.
_SHORT_WINDOW_MIN_WIDTH = 66

#: Marker on the row that is the session's current model.
_CURRENT_MARK = "●"


def format_window(tokens: int) -> str:
    """``400k`` / ``1.0m`` / ``""`` when unknown.

    Empty rather than a placeholder for unknown: the column is right-aligned, so
    a blank simply leaves the cell empty while a ``—`` would draw the eye to the
    one row that has nothing to say.
    """
    if tokens <= 0:
        return ""
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}m".replace(".0m", "m")
    if tokens >= 1_000:
        return f"{tokens // 1_000}k"
    return str(tokens)


#: What a meta-route's price column reads. Lower-case to match ``free``, the
#: only other word this column prints; hyphenated so it reads as one token
#: beside the window it sits next to.
#:
#: Measured against the layout before it was chosen, because it is materially
#: longer than ``free`` and this column is width-constrained. What the extra
#: seven cells actually cost, swept across 120->56 columns for both router ids:
#:
#: * NOT id truncation. No router id truncates under ANY label length (0, 5, 6
#:   or 11 cells) at any width in that range — the ids are short enough that
#:   the budget never binds. An earlier version of this comment claimed a long
#:   id truncated ~7 characters earlier; that was wrong, and it mattered
#:   because this is where a future maintainer looks to judge whether a longer
#:   label is affordable.
#: * The DISPLAY-NAME PARENTHETICAL drops earlier, and that is the whole cost.
#:   ``openrouter/openrouter/auto  (Auto Router)`` keeps its name down to 61
#:   columns with ``usage-based`` against a 56-column floor with a 4-6 cell
#:   label — a five-column band, inside which the row loses a secondary aid
#:   and keeps everything it is chosen by.
#:
#: Below ``_NUMBERS_MIN_WIDTH`` (56) the whole numbers run is dropped anyway,
#: so nothing here is reachable further down. The trade is deliberate: the
#: spellings that fit in 4-6 cells (``usage``, ``routed``, ``varies``) all
#: answer a different question than the one a user reading a price column is
#: asking, and a shorter word that has to be decoded is not cheaper than a
#: longer one that does not.
ROUTED_PRICE_LABEL = "usage-based"


def format_price_pair(
    input_price: float,
    output_price: float,
    *,
    routed: bool = False,
    tariff: str | None = None,
    moment: datetime | None = None,
    window: bool = True,
    short_window: bool = False,
) -> str:
    """``$3/15`` per million, ``free``, ``usage-based`` for a router, else ``""``.

    FOUR states, and the split matters. A provider that quotes no pricing is NOT
    free — treating a missing price as zero would advertise a paid model as
    free, which is the one error in this column a user would act on. So an
    absent price is blank, only a genuine pair of zeroes says ``free``, and a
    router says :data:`ROUTED_PRICE_LABEL`.

    This function takes no "is it free" flag ON PURPOSE, even though that fact
    now travels as one (:attr:`DiscoveredModel.free`). ``0.0`` reaching here
    ALREADY means "stated free, or a keyless provider whose zero is real":
    ``providers.controller._price`` is the single place that decides, and it
    maps everything else to ``-1.0``. Re-deciding here would be a second, easily
    divergent statement of the same rule — and the reason the ``free`` label was
    dead in the first place was that the two layers disagreed, not that this one
    was wrong.

    ``routed`` IS a flag for the opposite reason, not in spite of it. The float
    vocabulary is full: a router has no price, so it can only reach here as
    ``-1.0``, which already means "nobody quoted this" — a different answer that
    must keep rendering blank. There is no value the caller could pass that
    would let this function work the state out, so the alternative to a flag is
    not "derive it here", it is "invent a fifth sentinel and teach every reader
    of these floats about it". The flag is decided once, by the parser that read
    the wire (:attr:`DiscoveredModel.routed`), and travels; this layer only
    prints it. It is checked FIRST because it is a statement about the endpoint
    rather than about a number, so it cannot be outvoted by a zero a stale
    listing happens to quote.

    ``tariff`` names the time-of-use schedule the two prices are quoted at
    (:func:`local_operator.model.tariff.window_label`), and it changes WHAT the
    two numbers mean: the stored prices are the schedule's PEAK rates, so the
    numbers rendered are the rates IN FORCE at ``moment`` — a DeepSeek row read
    during an off-peak hour shows the half it actually costs, where printing the
    stored peak figure would overstate it by 2x for ~79% of the week. The
    window's name travels with them because a price that halves every few hours
    without saying why is worse than no label at all.

    The name goes BEFORE the price, not after it (design round 1, D1). The run is
    right-aligned as one unit, so a trailing word — not the price — becomes what
    sits on the column's right edge, and the price's own right edge goes ragged:
    measured, tariffed rows ended 7-9 cells left of untariffed ones, and the same
    row shifted 2 cells when the window flipped. Leading, the tag hangs left of
    the column exactly as the ``1m``/``64k`` window column already does, and every
    price keeps ending on the cell it always did.

    ``short_window`` selects the schedule's abbreviated form for a caller that has
    MEASURED its own width budget (``_SHORT_WINDOW_MIN_WIDTH``), and ``window=False``
    drops the word entirely for a caller that has measured that even the short one
    will not fit — the price is STILL scaled either way, because a row that cannot
    afford the word must not silently go back to advertising the stored peak rate.
    Both decisions belong to the caller because only it knows how many cells it
    has.

    The tag is part of the NUMBERS RUN, which the row drops as one unit when the
    width cannot hold it (``_NUMBERS_MIN_WIDTH``) — so a narrow frame loses the
    numbers and their label together rather than the label being silently
    stripped from a number the user would then misread as the current rate.

    The scaling is applied to the NUMBERS, never to the formatted string. A
    stated zero (``free``) and an unknown price (the ``-1.0`` sentinel) are both
    returned BEFORE any of this and stay unscaled and untagged: `0.5 × unknown`
    is not a price, and a row whose prices nobody quoted must not carry a tag
    implying we priced something. So does a name this build does not ship — an
    unknown schedule scales by 1.0 and prints no label, per the tariff module's
    "never invent a discount" rule.
    """
    if routed:
        return ROUTED_PRICE_LABEL
    if input_price < 0 or output_price < 0:
        return ""
    if input_price == 0 and output_price == 0:
        return "free"
    label = window_label(tariff, moment, short=short_window)
    # The scale is applied whether or not the word is painted: the window decides
    # WHAT the number is, the word only says so. A caller that dropped the word
    # and kept the peak figure would be showing the listing rather than the rate.
    scale = scale_at(tariff, moment)
    if scale != 1.0:
        input_price *= scale
        output_price *= scale
    pair = f"${_trim_price(input_price)}/{_trim_price(output_price)}"
    return f"{label} {pair}" if window and label is not None else pair


def _is_parenthesised_tail(name: str) -> bool:
    """Whether ``name`` already ENDS in a parenthetical, so wrapping it doubles up.

    True for ``GLM-5.2 (Token Plan)`` and ``Claude Opus 4.5 (2025-11-01)``; false
    for a plain ``GPT-4.1 mini`` and for anything whose brackets are unbalanced,
    which is where a naive "ends with `)`" test would strip a bracket the name
    needs. The scan is balanced rather than a regex so a nested pair inside the
    qualifier cannot fool it.
    """
    if not name.endswith(")"):
        return False
    depth = 0
    for index, char in enumerate(name):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
            # The outermost group closed before the end: the name continues
            # past its own parenthetical (``(preview) thing``), so it is not a
            # trailing qualifier and must keep the wrapper.
            if depth == 0 and index != len(name) - 1:
                return False
    # A group must actually have opened somewhere after the first character;
    # a name that IS one bracketed span (``(Token Plan)``) is already annotated.
    return depth == 0 and "(" in name


def _trim_price(value: float) -> str:
    """Prices without trailing noise: ``3``, ``0.6``, ``15``, ``18.8``, ``0.075``.

    Rounding is not free here: `$18.75` became `$19`, which reads as a real
    quoted price that the provider does not charge. A column is allowed to be
    terse; it is not allowed to be wrong. That argument does not stop at one
    cent, which is where a flat two decimals broke it — `0.075` printed `$0.07`,
    a 6.7% under-quote on exactly the cheap models a user picks BECAUSE of the
    price, and in one list `gpt-5.2:batch` (0.875) rounded up to `$0.88` while
    `gpt-5.1:batch` (0.625) rounded down to `$0.62`, two adjacent rows resolving
    the same half-cent in opposite directions.

    So: one decimal above ten, and THREE SIGNIFICANT FIGURES below it, which is
    a relative bound rather than an absolute one and therefore says the same
    thing about a $5 model and a $0.05 one. Measured over every price in the
    real models.dev and OpenRouter catalogues (244 distinct values), it drops
    the worst error from 20% to 0.44% and costs the widest pair three cells —
    `$0.0481/0.193` at 13, still inside a column that carries `$1.25/10` beside
    it and clears the 60-column layout, where the id truncates before the
    numbers are touched (``_NUMBERS_MIN_WIDTH``).

    ``%g`` would also switch to exponent form, which is unreadable in a price
    column; it cannot trigger here (it needs a value below 1e-4 or above 1e5,
    and the catalogue's range is 0.017 to 600) but the format is pinned to ``f``
    after the rounding so a future outlier degrades to a long number rather than
    to ``1e-05``.
    """
    if value == int(value):
        return f"{int(value)}"
    if value >= 10:
        return f"{value:.1f}"
    # Round to 3 s.f., then render as a plain decimal and strip the padding.
    # ``math.floor(log10)`` gives the exponent; ``2 - exponent`` is the decimal
    # count that leaves three figures (0.075 -> exp -2 -> 4dp -> "0.0750").
    exponent = math.floor(math.log10(abs(value)))
    decimals = max(0, 2 - exponent)
    return f"{round(value, decimals):.{decimals}f}".rstrip("0").rstrip(".")


class ModelPicker(Static):
    """The model list shown while the editor holds ``/model <query>``.

    Driven from outside for the keyboard, from its own handlers for the mouse —
    the same split the command picker uses, for the same reason: the caret must
    never leave the text the user is typing.
    """

    def __init__(self, on_choose: Callable[[ModelRow], None]) -> None:
        super().__init__()
        self._on_choose = on_choose
        self._rows: list[ModelRow] = []
        self._matches: list[ModelRow] = []
        self._current: str | None = None
        self._selected = 0
        self._window_start = 0
        self._hovered: int | None = None
        self._query = ""
        self._open = False
        self._status = ""
        # Whether this open has painted a status row (anything but the protected
        # persistent hint). Once it has, the row is kept — blank — until close:
        # the app paints `checking providers…` on the keystroke and clears it
        # when the live list lands, and letting the row collapse shrank the card
        # by one line and dropped everything above it while the user was
        # reading. A blank dim row is less motion than a reflow. Set on paint by
        # `_footer_rows`, which `render_text` reaches as well as `_repaint` —
        # so a bare `render_text` call (the unit tests do this) holds the row
        # too; only `close()` releases it.
        self._status_row_held = False
        #: The width the last ``_repaint`` rendered at. Read only by
        #: :meth:`on_resize`, which is the correction for a paint that landed
        #: while the widget had no laid-out width — see that method.
        self._painted_width = 0
        # The query Esc dismissed, or ``None``. The counterpart of
        # ``CommandPicker._dismissed_query``, and it exists for the same reason:
        # the editor re-derives every list from the buffer on EVERY key, before
        # routing, so a bare ``close()`` was undone by the next keystroke's
        # pre-sync — ``open()`` ran on the unchanged `/model ` buffer, posted
        # ``ModelQueryOpened``, and the key's own edit closed the list again in
        # the same tick. Nothing showed, but the app answered the message: the
        # rows were refilled and the persist-hint notice printed once per
        # Esc-then-edit cycle (UX review round 2, U8). The latch makes
        # ``open()`` on the dismissed query a no-op, so a dismissal holds until
        # the query TEXT changes — the same expiry the command picker uses, so
        # a user who pressed Esc still gets the list back by typing.
        self._dismissed_query: str | None = None
        # A closed picker takes no layout space at all; `visible: hidden` would
        # reserve the rows and leave a hole above the input.
        self.display = False

    # -- public API ---------------------------------------------------------
    def set_rows(
        self, rows: list[ModelRow], *, current: str | None = None, status: str = ""
    ) -> None:
        """Replace the offered catalogue.

        Callable while the picker is OPEN, because discovery is asynchronous: the
        list paints from whatever is already known and repaints when a provider's
        live fetch lands. The selection is preserved by SELECTOR rather than by
        index so a row arriving above the highlight does not move it under the
        user's fingers mid-keystroke.
        """
        held = self.highlighted_selector()
        self._rows = list(rows)
        self._current = current
        self._status = status
        self._refilter(keep=held)

    def query_text(self) -> str:
        """The filter text currently narrowing the list ("" when unfiltered).

        No printable key is an action in this picker, so nothing routes on this
        any more — it survives as the state a test asserts to prove that (a `d`
        typed here filters rather than saving a boot default; see
        `test_d_in_the_model_picker_filters_and_never_acts`).
        """
        return self._query

    def is_open(self) -> bool:
        """True when the list is showing."""
        return self._open

    def rows(self) -> list[ModelRow]:
        """Every offered row, unfiltered."""
        return list(self._rows)

    def suggestions(self) -> list[ModelRow]:
        """Current matches, best first (not just the visible window)."""
        return list(self._matches)

    def highlighted(self) -> ModelRow | None:
        """The highlighted row, or None when closed or empty."""
        if not self._open or not self._matches:
            return None
        return self._matches[self._selected]

    def highlighted_selector(self) -> str | None:
        """``provider/id`` of the highlighted row, or None."""
        row = self.highlighted()
        return None if row is None else row.selector

    @property
    def selected_index(self) -> int:
        """Index of the highlight within :meth:`suggestions`."""
        return self._selected

    @property
    def hovered_index(self) -> int | None:
        """Index under the mouse, or None."""
        return self._hovered

    def visible_window(self) -> tuple[int, int, int]:
        """``(start, end, total)`` — which matches the rows are showing."""
        total = len(self._matches)
        end = min(total, self._window_start + self._row_budget())
        return self._window_start, end, total

    def open(self, query: str = "") -> bool:
        """Show the list, filtered by ``query``; ``True`` when it actually opened.

        On an EMPTY query the highlight lands on the session's current model. That
        makes the first frame answer "what am I on" as well as "what could I be on",
        and it makes the first Enter a no-op instead of an unrequested switch to
        whatever happened to sort first. A non-empty query is the user having
        already narrowed, so the best match wins as usual.

        Declines — returning ``False`` and staying closed — while ``query`` is
        the one :meth:`dismiss` recorded. The editor treats a closed→open call
        as the transition that posts ``ModelQueryOpened``, so this answer is
        what keeps an Esc from being re-announced by the next keystroke's
        resync (see ``_dismissed_query``).
        """
        if query == self._dismissed_query:
            return False
        self._dismissed_query = None
        self._open = True
        self._query = query
        self._refilter(keep=self._current if not query.strip() else None)
        return True

    def set_query(self, query: str) -> None:
        """Re-filter to ``query`` without changing open/closed state."""
        if query == self._query:
            return
        self._query = query
        # The highlight is NOT preserved across a query change: the candidate set
        # is different, so the row under the cursor means a different model. The
        # command picker makes the same choice for the same reason.
        self._refilter()

    def forget_dismissal(self) -> None:
        """Expire an Esc: the buffer has left `/model …`, so the next entry is
        a fresh opening. Called by the editor's resync on the leave edge, the
        way ``CommandPicker.sync`` forgets its own dismissal when the caret
        leaves slash context — the two lists expire an Esc on the same rule."""
        self._dismissed_query = None

    def is_dismissed(self) -> bool:
        """Whether an Esc is currently latched for the query in the buffer.

        The state that is invisible on screen and still load-bearing: the list
        is hidden, the text is unchanged, and the next key must not be routed
        as though no list had ever been asked for. The editor uses it to hold
        completion keys (UX review round 3, U13) — Tab with a latched Esc had
        no rows to complete from, so it fell through to ``TextArea`` and
        inserted a literal tab into the query.
        """
        return self._dismissed_query is not None

    def dismiss(self) -> None:
        """Hide the list for the CURRENT query without touching the text.

        Esc's meaning, as distinct from :meth:`close` (a choice, a completion,
        or the buffer leaving `/model …`): the query survives in the buffer, so
        the list must remember not to come back for it until it changes.
        """
        self._dismissed_query = self._query
        self.close()

    def close(self) -> None:
        """Hide the list and release a row's pointer shape.

        Does NOT touch ``_dismissed_query``. The latch expires in exactly two
        places — a changed query in :meth:`open`, or the editor's leave-edge
        :meth:`forget_dismissal` — and neither is this one: a plain close is
        also what the pre-routing resync calls in the same tick it reopened a
        dismissed list, so clearing here would let that resync forget the Esc.
        """
        self._open = False
        self._matches = []
        self._selected = 0
        self._window_start = 0
        self._status_row_held = False
        self._hovered = None
        # A stationary pointer gets no mouse-move after this surface leaves;
        # the style observer updates OSC 22 before `display` hides the node.
        self.styles.pointer = "default"
        self.display = False

    def move(self, delta: int) -> None:
        """Move the highlight by ``delta`` rows, wrapping at both ends."""
        if not self._matches:
            return
        self._selected = (self._selected + delta) % len(self._matches)
        self._scroll_to_selection()
        self._repaint()

    def page(self, delta: int) -> None:
        """Move by a windowful, CLAMPED rather than wrapping.

        Paging wraps nowhere in any list users already know, and a PgDn that
        silently returns to the top of a 300-model catalogue looks like the list
        reset itself.
        """
        if not self._matches:
            return
        step = max(1, self._row_budget()) * (1 if delta > 0 else -1)
        self._selected = max(0, min(len(self._matches) - 1, self._selected + step))
        self._scroll_to_selection()
        self._repaint()

    def jump(self, *, to_end: bool) -> None:
        """Home/End, clamped."""
        if not self._matches:
            return
        self._selected = len(self._matches) - 1 if to_end else 0
        self._scroll_to_selection()
        self._repaint()

    def scroll_rows(self, delta: int) -> None:
        """Move the highlight by ``delta`` rows for a WHEEL notch, clamped.

        Deliberately not :meth:`move`: that wraps, which is right for an arrow
        key (a deliberate, discrete press) and wrong for a wheel. A scroll
        gesture that silently teleports from the bottom of a 300-model list
        back to the top reads as the list having reset itself — the same
        reason :meth:`page` clamps.
        """
        if not self._matches:
            return
        self._selected = max(0, min(len(self._matches) - 1, self._selected + delta))
        self._scroll_to_selection()
        self._repaint()

    def choose(self, index: int) -> None:
        """Highlight ``index`` and hand its row to the editor."""
        if not 0 <= index < len(self._matches):
            return
        self._selected = index
        self._on_choose(self._matches[index])

    # -- rendering ----------------------------------------------------------
    def render_rows(self, width: int) -> list[Text]:
        """The visible window as rendered rows."""
        start, end, _ = self.visible_window()
        return [self._row(index, width) for index in range(start, end)]

    def render_text(self, width: int) -> Text:
        """The full renderable: a header, the visible rows, and a footer."""
        out = Text()
        for index, row in enumerate(self._chrome_rows(width)):
            if index:
                out.append("\n")
            out.append_text(row)
        return out

    def _native_detail_slots(self) -> int:
        # Hold the same footprint while navigating a catalogue containing Muse;
        # loading/selection must not move the list when optional facts arrive.
        return 3 if any(row.provider == "meta-muse" for row in self._matches) else 0

    def _native_detail_rows(self, width: int) -> list[Text]:
        slots = self._native_detail_slots()
        if not slots:
            return []
        row = self.highlighted()
        clauses: list[list[str]] = [[], [], []]
        if row is not None and row.provider == "meta-muse":
            clauses[0] = [
                (
                    f"output {row.max_output_tokens:,}"
                    if row.max_output_tokens > 0
                    else "output unknown"
                )
            ]
            for label, value in (
                ("tools", row.supports_tools),
                ("images", row.supports_images),
                ("reasoning", row.reasoning),
            ):
                if value is not None:
                    clauses[0].append(f"{label} {'yes' if value else 'no'}")
            if row.reasoning_efforts is not None:
                clauses[1].append(
                    _t(
                        copy.model_picker_effort(
                            value="/".join(row.reasoning_efforts)
                            or _t(copy.model_picker_none_word())
                        )
                    )
                )
            if row.reasoning_default_effort:
                clauses[1].append(_t(copy.model_picker_default(value=row.reasoning_default_effort)))
            if row.modalities:
                # ``in``/``out``, not ``input``/``output``: the canonical
                # six-rung Muse line measured 74 cells, and the picker's content
                # width is 73 at 100 columns (76 at 80) — the full words clipped
                # mid-value (``… · output te…``) on the widest supported screen
                # while fitting the narrow one, which reads as accidental
                # (design round 1, D1). Six cells saved put the whole line
                # inside the cap; a genuinely longer ladder still takes the
                # designed ellipsis.
                for direction, word in (("input", "in"), ("output", "out")):
                    values = row.modalities.get(direction)
                    if values:
                        clauses[1].append(word + " " + "/".join(values))
            if row.family:
                clauses[2].append(row.family)
            if row.release_date:
                clauses[2].append(_t(copy.model_picker_released(value=row.release_date)))
        # Rich Text escapes provider-controlled labels; cell clipping keeps
        # native detail optionality from widening the picker at narrow sizes.
        rendered = []
        for parts in clauses:
            text = Text(" " + _SEAM.join(parts), style="dim")
            text.truncate(max(0, width), overflow="ellipsis")
            rendered.append(text)
        return rendered

    def _chrome_rows(self, width: int) -> list[Text]:
        return [
            *self.render_rows(width),
            *self._native_detail_rows(width),
            *self._footer_rows(width),
        ]

    def _repaint(self) -> None:
        if not self._open or not self.is_mounted:
            return
        width = max(self.size.width, 20)
        self._painted_width = width
        rows = self._chrome_rows(width)
        # Pin the height for the same reason ToolCard does: `auto` measures the
        # content against a guessed width before layout and settles one row too
        # tall, which here would push the transcript up by a row per keystroke.
        self.styles.height = max(1, len(rows))
        self.display = True
        self.update(self.render_text(width))

    def _row(self, index: int, width: int) -> Text:
        row = self._matches[index]
        selected = index == self._selected
        hovered = index == self._hovered

        # Hover is additive and selection dominates — the ordering the command
        # picker settled on, where writing it the other way round erased the
        # highlight under the pointer.
        ground = theme_mod.semantic_color("surface")
        if hovered:
            ground = theme_mod.semantic_color("overlay")
        if selected:
            ground = theme_mod.semantic_color("tint-select-hi" if hovered else "tint-select")
        bg = Style(bgcolor=ground)

        # ONE green, and it is the highlight — the same budget line the rest of
        # the app holds. An unconnected row never takes it even when selected:
        # its accent would promise a model that cannot run yet.
        if selected and row.connected:
            id_style = bg + Style(color=theme_mod.semantic_color("accent"))
        elif row.connected:
            id_style = bg + Style(color=theme_mod.semantic_color("fg"))
        else:
            id_style = bg + Style(color=theme_mod.semantic_color("dim"))
        provider_style = bg + Style(color=theme_mod.semantic_color("dim"))
        number_style = bg + Style(color=theme_mod.semantic_color("dim"))
        cursor_style = bg + Style(color=theme_mod.semantic_color("muted"))
        mark_style = bg + Style(color=theme_mod.semantic_color("success"))

        line = Text()
        line.append(f"{_CURSOR} " if selected else " " * _GUTTER_CELLS, style=cursor_style)

        numbers = (
            self._numbers(row, width=width)
            if width >= _NUMBERS_MIN_WIDTH
            else self._window(row, compact=True)
        )
        mark = f" {_CURRENT_MARK}" if row.selector == self._current else ""
        reserved = _GUTTER_CELLS + _EDGE_MARGIN + cell_len(numbers) + cell_len(mark)
        budget = max(4, width - reserved - (_COLUMN_GAP if numbers else 0))

        prefix = f"{row.provider}/"
        if cell_len(prefix) + 4 <= budget:
            line.append(prefix, style=provider_style)
            line.append(truncate_cells(row.model_id, budget - cell_len(prefix)), style=id_style)
        else:
            # No room for both: the model id is the part being chosen, so the
            # provider prefix is what goes. The selector is still unambiguous in
            # practice because the list is scoped by whatever the user typed.
            line.append(truncate_cells(row.model_id, budget), style=id_style)
        # The DISPLAY NAME, second and parenthesised. The status band shows this
        # string and nothing else once a model is running, so a picker that
        # offered only the selector gave the user two names for one model with no
        # way to connect them. Second rather than first because the selector is
        # what `/model` takes and what the ranking matches, so it stays the row's
        # identity; this only has to be recognisable next to it.
        #
        # Bracketed rather than set off by whitespace because it can NEVER be a
        # column: names start at whatever column each selector ends at (27, 38
        # and 33 on one measured 120-cell frame), and sizing a real column over
        # the visible rows would make it jump on every keystroke — the same
        # failure `_numbers` documents and refuses. A parenthetical reads as
        # deliberate at a ragged origin where a bare second field reads as two
        # columns that failed to line up.
        #
        # Suppressed when it carries nothing the selector already said, which is
        # every model whose name resolution declined to shorten it — those rows
        # would otherwise print their own id twice.
        #
        # Compared case-INSENSITIVELY, which is what the rule above always
        # meant. ChatGPT's Codex catalogue titles its display names off the slug
        # (``gpt-5.6-luna`` -> ``GPT-5.6-Luna``), so an exact comparison let
        # every row in that family print `openai/gpt-5.6-luna  (GPT-5.6-Luna)`
        # and spend ~16 cells restating its own id. Names that genuinely differ
        # keep their parenthetical: `Claude Opus 5` and `GPT-4.1 mini` still
        # differ from their selectors once folded.
        name = row.label.strip()
        if name and name.casefold() not in (row.model_id.casefold(), row.selector.casefold()):
            # Measured against a layout that ALWAYS reserves the numbers run,
            # even at the widths where it is not painted. Sized against the
            # painted layout instead, the annotation GREW as the window shrank:
            # crossing below `_NUMBERS_MIN_WIDTH` freed ~13 cells and handed all
            # of them here, so at 56 columns the row read `Cla…` and at 55 it read
            # `Claude Opus 4.5…`. Content appearing as space disappears is the
            # kind of thing a reader stops trusting a layout over.
            always = self._numbers(row)
            room = (
                width
                - _EDGE_MARGIN
                - cell_len(always)
                - (_COLUMN_GAP if always else 0)
                - cell_len(mark)
                - cell_len(line.plain)
                - _COLUMN_GAP
            )
            # WHOLE OR NOTHING. Truncation keeps the head, and the head of a model
            # name is the vendor word every sibling row already shares: at 60
            # columns two anthropic rows both read `Claude…` while the part that
            # tells them apart — `4.5 (2025-11-01)` — is exactly what was cut. A
            # secondary aid that cannot be read should not spend cells.
            if room >= cell_len(name) + 2:
                line.append(" " * _COLUMN_GAP, style=bg)
                # A name that is ITSELF one parenthetical does not get a second
                # pair: `GLM-5.2 (Token Plan)` read `(GLM-5.2 (Token Plan))`,
                # and the stray `))` looks like a rendering fault rather than a
                # qualifier. Only a name whose trailing `)` closes a group that
                # opens mid-name is unwrapped — `Claude Opus 4.5 (2025-11-01)`
                # qualifies, a hypothetical `(preview) thing` does not, so the
                # brackets can never be dropped from a name that needs them to
                # read as an annotation at all.
                wrapped = name if _is_parenthesised_tail(name) else f"({name})"
                line.append(wrapped, style=provider_style)
        if mark:
            line.append(mark, style=mark_style)
        if numbers:
            gap = max(_COLUMN_GAP, width - _EDGE_MARGIN - cell_len(line.plain) - cell_len(numbers))
            line.append(" " * gap, style=bg)
            line.append(numbers, style=number_style)
        return _pad_to(line, width, bg)

    def _numbers(self, row: ModelRow, *, width: int | None = None) -> str:
        """The right-hand metadata run: context window, then price.

        Assembled as one string rather than as padded columns because the window
        is filtered: per-window column alignment would make the numbers jump
        every time the user typed a character, and a stable right EDGE reads
        better than columns that only line up sometimes.

        ``width`` is the picker width the run is painted at, and it is what
        chooses the schedule's LONG or SHORT word (``_SHORT_WINDOW_MIN_WIDTH``).
        Omitted — as the annotation-room reservation below does — the run is sized
        for the LONG form, so the reservation stays the widest the run can ever
        be and a shrinking window never hands the annotation the cells it freed.
        """
        if not row.connected:
            # The `login required` tag rides THIS run, so it is dropped with the
            # whole numbers column below ``_NUMBERS_MIN_WIDTH`` (56; 58/59-column
            # terminals) — below the picker's supported 60x20 floor. Recorded,
            # not fixed (design review round 1, D4): a monochrome client below
            # the floor reads the dim row without the tag, and trimming the cell
            # further to save the tag would cost either the count or the id.
            return "login required"
        short_window = width is not None and width < _SHORT_WINDOW_MIN_WIDTH
        parts = [
            part
            for part in (self._window(row), self._price(row, short_window=short_window))
            if part
        ]
        return "  ".join(parts)

    def _window(self, row: ModelRow, *, compact: bool = False) -> str:
        if not row.connected:
            return ""
        if (
            row.max_context_window
            and row.default_context_window
            and row.max_context_window != row.default_context_window
        ):
            maximum = f"{format_window(row.max_context_window)} max"
            default = f"provider default {format_window(row.default_context_window)}"
            if row.context_window == row.default_context_window:
                return (
                    f"{format_window(row.context_window)} active"
                    if compact
                    else f"{default} active · {maximum}"
                )
            if compact:
                return maximum
            return f"{maximum} · {default}"
        # Preserve the existing narrow-row layout for models without two limits.
        return "" if compact else format_window(row.context_window)

    def _price(self, row: ModelRow, *, short_window: bool = False) -> str:
        # ``tariff=row.time_of_use`` is what makes the column show the rate in
        # FORCE; ``moment`` is left to the schedule's own clock (the frame is
        # painted at open, so "now" is the honest instant — the picker does not
        # repaint on a timer, which is fine for a row a user reads for seconds).
        return format_price_pair(
            row.input_price,
            row.output_price,
            routed=row.routed,
            tariff=row.time_of_use,
            short_window=short_window,
        )

    def _footer_rows(self, width: int) -> list[Text]:
        """Count/status rows with the persistent-default instruction protected.

        Status is assembled upstream from independent `` · `` segments. The
        approved default-model instruction is the only one that must survive
        verbatim at narrow widths, so it gets its own row rather than losing
        ``default`` behind a longer hidden/login clause.

        The clause arrives as `PERSIST_CLAUSE_MARKER` (or, from a legacy caller,
        as the English hint) and is resolved HERE — at paint time, in the active
        locale — so a repaint after a locale move renders the new language
        without the app re-composing the status. See `_split_persistence` for the
        parser boundary this preserves.
        """
        total = len(self._matches)
        start, end, _ = self.visible_window()
        status, persistent = _split_persistence(self._status)

        bits: list[str] = []
        if total == 0:
            query = self._query.strip()
            # A KEYWORD IS NOT A FAILED SEARCH (UX review round 3, U3). The
            # footer one row below advertises `/model default`, and typing it
            # narrowed the catalogue to `no matching models` — the list calling
            # the instruction it is itself printing a dead end, which is the
            # most confusing shape a hint can take. `default` and `saved` are
            # COMMAND WORDS consumed by `_cmd_model`, not selectors that could
            # ever match a row, so the empty list is the correct and expected
            # state for them rather than a report about the catalogue. The row
            # says what pressing Enter will do instead. Compared against the
            # same lowered spelling `_cmd_model` dispatches on.
            #
            # PREFIX-AWARE, not exact-match only (UX review round 1, U1). An
            # exact test fixed the settled state and left the contradiction
            # reachable on the way there: typing `/model default` one character
            # at a time printed `no matching models` directly above a footer
            # advertising that exact phrase for FOUR consecutive keystrokes
            # (`def`, `defa`, `defau`, `defaul`), resolving only on the final
            # `t`. That is precisely the pairing U3 was filed against, so the
            # suppression has to cover every prefix a user passes through
            # rather than only the word they arrive at. A prefix is not yet a
            # runnable command, so it gets the neutral half of the sentence
            # without the `enter runs it` promise, which would be false there.
            #
            # Still only for a BARE word: `/model default anthropic/claude-opus-5`
            # is a selector being typed and genuinely has no matches until it
            # resolves, so it keeps the ordinary message.
            lowered = query.lower()
            partial = next(
                (k for k in sorted(_PERSIST_KEYWORDS) if lowered and k.startswith(lowered)),
                "",
            )
            if lowered in _PERSIST_KEYWORDS:
                bits.append(_keyword_row(lowered))
            elif partial:
                # The two keywords share no common prefix, so a prefix names
                # exactly one of them.
                bits.append(_partial_keyword_row(partial))
            else:
                bits.append(
                    _t(
                        copy.model_picker_no_matching_models()
                        if query
                        else copy.model_picker_no_models_available()
                    )
                )
        elif total > end - start:
            # The bare digits the pre-extraction f-string printed: `shown` and
            # `total` are typed str, NOT {x, number}/`#`, because grouping them
            # ('1,200 of 3,000') would be a visible change this extraction must
            # not smuggle in — the same raw-count rule
            # ``tui.analytics.totals.calls_meta`` follows.
            bits.append(
                _t(copy.model_picker_window_position(shown=str(end - start), total=str(total)))
            )
        bits.extend(status)
        ordinary = list(bits)
        if status:
            self._status_row_held = True
        if persistent:
            bits.append(persistent)
        if not bits and not self._status_row_held:
            return []

        dim = Style(
            color=theme_mod.semantic_color("dim"),
            bgcolor=theme_mod.semantic_color("surface"),
        )
        available = max(1, width - _GUTTER_CELLS - _EDGE_MARGIN)
        rows: list[Text] = []
        # The held row renders as an empty string, which `_pad_to` fills, so the
        # card keeps its height when a status clause comes and goes.
        for text in [
            *([_fit_clauses(ordinary, available)] if ordinary or self._status_row_held else []),
            *([truncate_cells(persistent, available)] if persistent else []),
        ]:
            row = Text(" " * _GUTTER_CELLS, style=dim)
            row.append(text, style=dim)
            rows.append(_pad_to(row, width, dim))
        return rows

    # -- window -------------------------------------------------------------
    def _row_budget(self) -> int:
        try:
            screen_height = self.screen.size.height
        except NoScreen:
            screen_height = 0
        if screen_height <= 0:
            return MAX_VISIBLE_ROWS
        # Catalogue status occupies footer chrome. The persistent-default
        # instruction gets a dedicated second row so wider catalogues cannot
        # crowd it out non-monotonically. Recognised through the same split the
        # painted rows use, so the reserved row and the painted row can never
        # disagree about whether the clause is present.
        _ordinary, persistent = _split_persistence(self._status)
        status_rows = 2 if persistent else (1 if self._status or self._status_row_held else 0)
        return max(
            1,
            min(MAX_VISIBLE_ROWS, screen_height // _SCREEN_HEIGHT_FRACTION)
            - status_rows
            - self._native_detail_slots(),
        )

    def _scroll_to_selection(self) -> None:
        budget = self._row_budget()
        if self._selected < self._window_start:
            self._window_start = self._selected
        elif self._selected >= self._window_start + budget:
            self._window_start = self._selected - budget + 1
        self._window_start = max(0, min(self._window_start, max(0, len(self._matches) - budget)))

    def _refilter(self, *, keep: str | None = None) -> None:
        self._matches = rank_rows(self._rows, self._query)
        # The unfiltered first frame answers "what am I on?" and keeps that
        # provider's alternatives beside it. Merely scrolling the highlight to
        # a current model buried at row 300 showed none of its family.
        if not self._query.strip() and self._current:
            current_provider = self._current.partition("/")[0]
            ranked = {row.selector: index for index, row in enumerate(self._matches)}
            self._matches.sort(
                key=lambda row: (
                    (
                        0
                        if row.selector == self._current
                        else (1 if row.provider == current_provider else 2)
                    ),
                    ranked[row.selector],
                )
            )
        self._selected = 0
        if keep is not None:
            for index, row in enumerate(self._matches):
                if row.selector == keep:
                    self._selected = index
                    break
        self._window_start = 0
        self._hovered = None
        self._scroll_to_selection()
        if self._open:
            self._repaint()

    def refresh_locale(self) -> None:
        """Re-render the painted rows for a live locale move.

        The footer's persistence clause is resolved at paint time (see
        `PERSIST_CLAUSE_MARKER`), which makes this widget the owner of following
        the locale — but a paint only happens on an event, so an open list would
        otherwise keep the previous language until the user happened to scroll or
        resize. The app's ``_apply_language`` calls this on that move.

        Deliberately NOT ``set_rows``: re-handing rows would be a catalogue read
        and the app's populate path also dispatches the live-refresh worker. A
        locale move re-renders what is already held — same rows, same status,
        same widget state — and nothing else.
        """
        if self._open:
            self._repaint()

    # -- mouse --------------------------------------------------------------
    def on_resize(self, event) -> None:  # noqa: ANN001 - Textual event type
        """Re-render when the WIDTH moved — the one input a paint can be missing.

        ``_repaint`` falls back to ``max(self.size.width, 20)`` while the
        widget has no laid-out width, and a paint can land in exactly that
        window: ``/model --all`` (or a dispatched bare ``/model``) clears the
        buffer, closes the list and reopens it inside one keypress, so both the
        populate and the live refresh rendered at the 20-cell fallback and the
        settled frame kept rows truncated to ``openrouter/deeps…`` while
        ``picker.size`` read 73 — caught by the rendered frames, not by any
        assertion, because every test calls ``render_text`` with the width it
        wants. Nothing else repaints on a width change, so the row truncation
        and the footer's clause fitting have to be redone here.

        Guarded on the WIDTH, the ``tool_card`` rule: ``_repaint`` sets the
        widget's own height, so every repaint can raise a Resize that lands
        straight back here, and a height-only resize reproduces the rows byte
        for byte.
        """
        size = getattr(event, "size", None)
        if size is not None and size.width == self._painted_width:
            return
        if self._open:
            self._repaint()

    def on_mouse_move(self, event) -> None:  # noqa: ANN001 - Textual event type
        index = self._index_at(event.y)
        if index != self._hovered:
            self._hovered = index
            self._repaint()
        # Hand pointer over a row only (a click chooses it); the widget's
        # non-row rows keep the default shape. The inline-rule assignment
        # drives `Screen.update_pointer_shape()` through the property's own
        # observer and no-ops when the shape did not change.
        self.styles.pointer = "pointer" if index is not None else "default"

    def on_leave(self) -> None:
        if self._hovered is not None:
            self._hovered = None
            self._repaint()
        self.styles.pointer = "default"

    def on_click(self, event) -> None:  # noqa: ANN001 - Textual event type
        index = self._index_at(event.y)
        if index is not None:
            self.choose(index)

    # The wheel is stopped here rather than left to bubble: this card floats
    # over the transcript, and without `stop()` a scroll aimed at the list
    # also scrolls the conversation behind it, which moves two surfaces for
    # one gesture.
    def on_mouse_scroll_down(self, event) -> None:  # noqa: ANN001 - Textual event type
        event.stop()
        self.scroll_rows(1)

    def on_mouse_scroll_up(self, event) -> None:  # noqa: ANN001 - Textual event type
        event.stop()
        self.scroll_rows(-1)

    def _index_at(self, y: int) -> int | None:
        """Match index under a widget-relative row, or None for the footer."""
        start, end, _ = self.visible_window()
        index = start + y
        return index if start <= index < end else None


_CONCRETE_LOGIN_RE = re.compile(r"/login ([A-Za-z0-9._-]+)")


def _concrete_login_cmd(clause: str) -> str | None:
    """Return the trailing runnable ``/login <id>`` in ``clause``, ignoring ``<provider>``."""
    matches = list(_CONCRETE_LOGIN_RE.finditer(clause))
    if not matches:
        return None
    return matches[-1].group(0)


def _shorten_reauth_clause(clause: str, budget: int, cmd: str) -> str | None:
    """Shorten a reauth clause to fit ``budget`` cells while keeping ``cmd`` intact."""
    if cell_len(clause) <= budget:
        return clause
    if " — " in clause:
        label, _, tail = clause.rpartition(" — ")
        if cmd in tail:
            cmd_suffix = f" — {cmd}"
            label_budget = budget - cell_len(cmd_suffix)
            if label_budget >= 8:
                return f"{truncate_cells(label, label_budget)}{cmd_suffix}"
    if cell_len(cmd) <= budget:
        return cmd
    return None


def _isolate_footer_line(line: str, *, cmd: str | None = None) -> str:
    """Apply post-fit RTL bidi isolation to a footer row containing RTL prose."""
    from local_operator.i18n.resolve import RTL_LOCALES

    source_locale = active_locale()
    if not line or source_locale not in RTL_LOCALES:
        return line
    if not any("\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f" for ch in line):
        return line
    from local_operator.i18n.display import isolated_status_text
    from local_operator.i18n.messages import RenderedMessage
    from local_operator.tui.i18n_status import strip_display_controls
    from local_operator.tui.provider_state import trailing_command_spans

    clean = strip_display_controls(line)
    spans = trailing_command_spans(clean, cmd) if cmd else ()
    record = RenderedMessage(text=clean, source_locale=source_locale)
    try:
        return isolated_status_text(record, spans)
    except ValueError:
        return f"\u2067{clean}\u2069"


def _fit_clauses(clauses: list[str], width: int) -> str:
    """Join footer clauses into ``width`` cells, cutting at a seam before a label.

    Plain ``truncate_cells`` on the joined line is right when the cut lands
    inside a list of values — ``stale list: anthropic…`` still says which list
    is stale and names one provider. It is wrong when the cut lands between a
    label and its first value: the three-clause composite (access note, stale,
    empty) at 100 columns rendered ``… · no live list:…``, a label with no
    payload and a dangling colon that reads as a rendering glitch. A trailing
    clause that cannot keep its label and first value whole is dropped, and
    so is everything after it; the seam is the cut, not the colon. Whatever
    survives then takes the plain cell cut, so every line that fitted before
    this rule renders exactly as it did. The leading clause is never dropped
    — a footer has to say something.

    Concrete dead-grant reauth clauses (carrying a runnable ``/login <id>``
    command, NOT the generic ``/login <provider>`` access note) are NEVER
    silently dropped behind a leading scroll-window count (``10 of 20``) and
    never have ``/login <id>`` clipped mid-command: their label shortens first,
    then falls back to the bare command, and RTL bidi isolation is applied
    AFTER fitting so slicing never leaves an unmatched isolate delimiter.
    """
    from local_operator.i18n.resolve import RTL_LOCALES
    from local_operator.tui.i18n_status import strip_display_controls

    had_isolates = any(
        "\u2066" in clause or "\u2067" in clause or "\u2069" in clause for clause in clauses
    )
    raw = [strip_display_controls(clause) for clause in clauses]
    reauth_indices = [i for i, clause in enumerate(raw) if _concrete_login_cmd(clause) is not None]

    kept = list(raw)
    while len(kept) > 1 and cell_len(_SEAM.join(kept)) > width:
        last_idx = len(kept) - 1
        last_cmd = _concrete_login_cmd(kept[last_idx])
        if last_cmd is not None:
            # Never silently pop a concrete reauth `/login <id>` clause behind
            # a scroll count (`10 of 20`): shorten its label side while keeping
            # the runnable command whole, or drop the prefix if needed.
            prefix = _SEAM.join(kept[:-1])
            seam_prefix = f"{prefix}{_SEAM}" if prefix else ""
            rem = width - cell_len(seam_prefix)
            shortened = _shorten_reauth_clause(kept[last_idx], rem, last_cmd)
            if shortened is not None:
                kept[last_idx] = shortened
                break
            # Even bare `/login <id>` could not fit beside the prefix: drop the
            # leading window-position clause rather than losing the action.
            kept = kept[last_idx:]
            break
        head = _FIRST_VALUE_END.split(kept[-1], maxsplit=1)[0]
        # A head shorter than its clause is followed by the ellipsis, which
        # `truncate_cells` charges to the same budget.
        tail = 0 if head == kept[-1] else cell_len("…")
        if cell_len(_SEAM.join([*kept[:-1], head])) + tail <= width:
            break
        kept.pop()

    if len(kept) == 1:
        only_cmd = _concrete_login_cmd(kept[0])
        if only_cmd is not None and cell_len(kept[0]) > width:
            shortened = _shorten_reauth_clause(kept[0], width, only_cmd)
            if shortened is not None:
                kept[0] = shortened

    joined = _SEAM.join(kept)
    fitted = joined if cell_len(joined) <= width else truncate_cells(joined, width)
    final_cmd = _concrete_login_cmd(fitted)
    if had_isolates or (reauth_indices and active_locale() in RTL_LOCALES):
        return _isolate_footer_line(fitted, cmd=final_cmd)
    return fitted


def _pad_to(row: Text, width: int, style: Style) -> Text:
    """Pad ``row`` to exactly ``width`` cells so its tint spans the full row."""
    missing = width - cell_len(row.plain)
    if missing > 0:
        row.append(" " * missing, style=style)
    return row
