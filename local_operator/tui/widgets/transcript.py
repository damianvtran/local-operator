"""Transcript container and the FINALIZED-BLOCK protocol.

The finalization protocol: blocks appended to the transcript
declare when they are done mutating. A block exposing ``is_finalized()`` is
treated as immutable by the container — its content is never updated again —
and ``settled_rows()`` reports how many of its rows are provably stable now
(used later for scroll accounting).

Spacing rhythm (the brand): blocks own NO uniform outer margin — the
container decides every gap. Separation is ADAPTIVE and opt-in: a block
takes a single blank row above it when the block before it was a different
KIND of thing, when that block rendered taller than one row, or when the
block itself is AIRY (:attr:`TranscriptBlock.SPACING_AIRY`). Tool rows are
airy: each one is a separate action, and stacked flush a run of them reads
as one wrapped block rather than as a ledger — reported from the field as
"there should be one line spacing between each". A list of one-line
notices still stacks tight, because that IS one thing said in parts. The
gap rides one CSS class (:data:`GAP_CLASS`); the base block selectors stay
margin-free so no "filler row everywhere" regression can slip back in, and
so the class can never be doubled by a margin underneath it.

Layout rhythm (D20): a user prompt carries a full-height ``▌`` rule in the
gutter column beside every one of its rows, and its prose sits two cells in,
exactly where the old ``❯ `` prefix put it. The gutter is shared, not owned —
a tool row leads at column 0 too, with its identity glyph — so the turn spine
reads from the SHAPE of each mark, a spanning bar against a single glyph.
"""

from __future__ import annotations

import os
import re
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Iterable,
    Iterator,
    Literal,
    Mapping,
    NamedTuple,
    Protocol,
    Sequence,
    cast,
)

from rich.cells import cell_len
from rich.console import Console, RenderableType
from rich.style import Style
from rich.text import Text
from textual import events
from textual._arrange import DockArrangeResult
from textual.binding import Binding
from textual.containers import ScrollableContainer
from textual.content import Content
from textual.events import Key
from textual.geometry import Size
from textual.reactive import Reactive
from textual.scrollbar import ScrollBar, ScrollDown, ScrollTo, ScrollUp
from textual.selection import Selection
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Static

from local_operator.ansi import strip_control_sequences
from local_operator.harness.intent import ACTIVITY_THINKING
from local_operator.harness.peer_cycles import PeerCycleCertificate
from local_operator.i18n.format import format_number
from local_operator.i18n.keys import (
    relay_fork_point,
    tui_bridge_card,
    tui_subagent_composer,
    tui_transcript,
    tui_transcript_fold,
)
from local_operator.i18n.text import active_locale, register_refresh, tr, tr_record
from local_operator.mobile.peer_model import TERMINAL_SENDER
from local_operator.tui import theme as theme_mod
from local_operator.tui.composer_focus import (
    composer_may_take_focus,
    focus_is_claimed,
    return_focus_to_composer,
)
from local_operator.tui.i18n_status import (
    balance_display_line,
    display_tr,
    localized_display,
    strip_display_controls,
)
from local_operator.tui.internal_work_membership import (
    WorkGroupIdentity,
    WorkGroupSnapshot,
    WorkMembership,
    WorkProjector,
    WorkRecord,
    capture_work_groups,
    retained_work_group,
)
from local_operator.tui.quiet_groups import (
    QuietGroup,
    QuietGroupRecord,
    QuietGroupSender,
    group_splitter_of,
    quiet_family_of,
    quiet_group_of_segment,
    quiet_group_stretches,
    quiet_sender_label,
)
from local_operator.tui.tool_outline import (
    Clause,
    OutlineRow,
    RowKind,
    ToolFacts,
    ToolState,
    clauses_cells,
    summary_clauses,
)

if TYPE_CHECKING:
    # The fold layer reads this module's block classes, so it imports them at
    # module scope while this module takes it lazily (see
    # ``TranscriptView.__init__``). This guarded import is only for the type
    # checker; nothing at runtime resolves it.
    from local_operator.tui.checklist import ChecklistSession
    from local_operator.tui.tool_fold import ToolFoldLayer
    from local_operator.tui.widgets.tool_card import ToolCard

#: The turn spine (D20): user prompts sit at the gutter; everything else
#: indents two cells so the gutter column reads at a glance.
SPINE_INDENT = 2

#: Rows of slack that still count as "at the bottom". A last line half off the
#: viewport is the bottom to a human, and the offsets involved are FLOATS — a
#: fractional resting position (wheel deceleration, a scrollbar drag) makes
#: `offset == max_scroll_y` false at a place the reader cannot tell apart from
#: the end. Two rows is the smallest tolerance that survives both.
TAIL_TOLERANCE_ROWS = 2


#: The signature ``set_on_user_scroll`` installs. A Protocol rather than
#: ``Callable[..., None]`` so the ``continuous`` keyword is CHECKED: the
#: ellipsis form erased the parameter contract entirely, which is how a
#: docstring came to name a parameter that did not exist (review round 2, N2).
class UserScrollHook(Protocol):
    def __call__(self, *_args: Any, continuous: bool = False) -> None: ...


class TailAnchor:
    """The three-state sticky-bottom rule, shared by every streaming surface.

    * **Following** — the viewport is at the end, and every growth keeps it
      there.
    * **Released** — the reader scrolled up; nothing may move the viewport,
      however fast the deltas arrive.
    * **Re-acquired** — the reader came back to the end; following resumes.

    The transition INTO released is the whole difficulty, and it is why this is
    a state machine rather than a predicate. Following itself moves the scroll
    offset, so "the offset changed since last frame" cannot mean "the user
    scrolled" — that test releases the anchor the instant it engages. The
    machine is therefore driven by INTENT: :meth:`note_user_scroll` is called
    from input handlers and from nowhere else, and the offset is consulted only
    afterwards, to decide where the reader came to rest.

    Kept as its own object rather than as three attributes on ``TranscriptView``
    because the rule is not the transcript's: the nested transcript inside the
    subagent page streams a child's output under the same requirement, and the
    aside card scrolls its own exchange in units of turns rather than rows.
    Three hand-rolled copies of a sticky-bottom rule would diverge on the first
    bug fixed in one of them.
    """

    def __init__(self) -> None:
        self._following = True
        self._release_revision = 0
        #: Depth, not a bool: a follow-scroll can settle a layout that scrolls
        #: again, and the inner exit must not re-arm the outer guard.
        self._depth = 0

    @property
    def following(self) -> bool:
        """Whether growth should currently carry the viewport with it."""
        return self._following

    @property
    def programmatic(self) -> bool:
        """Whether a scroll happening right now is this widget's own."""
        return self._depth > 0

    @property
    def release_revision(self) -> int:
        """Identify explicit releases so deferred follows cannot undo newer intent."""
        return self._release_revision

    def note_user_scroll(self) -> None:
        """A human moved the viewport. Release NOW, ask where they landed later.

        Releasing immediately rather than waiting for the resync is what makes
        the release survive a burst: between the wheel event and the frame that
        settles it, a delta can arrive, and a still-armed anchor would scroll
        the reader back to the end before anyone measured where they went.

        Ignored while a programmatic scroll is in flight — that is this widget
        moving itself, not a person moving it.
        """
        if self._depth:
            return
        self._release_revision += 1
        self._following = False

    def resync(self, *, at_end: bool) -> None:
        """Settle the state from where the viewport actually came to rest."""
        self._following = at_end

    def acquire(self) -> None:
        """Re-acquire deliberately: the caller is asking to sit at the end."""
        self._following = True

    def release(self) -> None:
        """Stop following: the caller has chosen an offset that is not the tail.

        Distinct from :meth:`note_user_scroll`, which is a person moving the
        viewport. A landing snap that pulled back from a wrap fragment is
        this widget choosing a row head, and the next extent change must
        not `_scroll_to_tail` onto the fragment it just left.
        """
        self._release_revision += 1
        self._following = False

    @contextmanager
    def programmatic_scroll(self) -> Iterator[None]:
        """Mark the scroll performed inside as this widget's own, not a user's."""
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1


def wrap_cells(text: str, width: int) -> list[str]:
    """Word-wrap ``text`` into rows of at most ``width`` CELLS.

    The wrapping sibling of :func:`truncate_cells`, and for the same reason:
    every measurement in this app goes through ``rich.cells.cell_len``, so a
    caller that needs rows instead of one clipped row must not fall back to
    ``textwrap`` (which counts codepoints and mis-wraps CJK by a factor of two).

    A word longer than the row — a URL, a resolved path, a session id — is broken
    rather than allowed to overhang, because the caller's whole reason for
    wrapping is that the overhang lands in another widget's column.

    That break is the expensive half on a pasted blob, so it is :func:`_break_word`,
    which answers "does the remainder still not fit?" by arithmetic instead of
    re-measuring a shrinking suffix. Each word is measured at most twice here, and
    once for the overwhelming majority: the fit test below IS the word's own
    measurement whenever the row so far is empty.
    """
    if width <= 0:
        return [text]
    rows: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        remaining = cell_len(candidate)
        if remaining <= width:
            current = candidate
            continue
        if current:
            rows.append(current)
            current = ""
            # `remaining` measured `candidate`, which carries the row so far and
            # the space that joins it to this word; the break loop needs the WORD's
            # own count. This is the one measurement the old loop also made here,
            # on its first pass over a word it had not measured yet.
            remaining = cell_len(word)
        current = _break_word(word, width, rows, remaining)
    if current or not rows:
        rows.append(current)
    return rows


def _wrap_notice_atoms(text: str, width: int, atoms: tuple[str, ...]) -> list[str]:
    """Wrap explicit literals without interpreting translated prose or opaque IDs.

    Literal boundaries permit a fold without adding a space (notably beside
    CJK prose). Longest-first matching protects a model ID containing command
    syntax before its substrings become separate commands. Ordinary notices
    retain the legacy wrapper; this metadata never changes copy/history text.
    """
    if not atoms or width <= 0:
        return wrap_cells(text, width)
    literals = sorted({atom for atom in atoms if atom}, key=len, reverse=True)
    tokens: list[tuple[str, str]] = []
    word = ""
    separator = ""
    offset = 0
    while offset < len(text):
        atom = next((a for a in literals if text.startswith(a, offset)), None)
        if atom is not None:
            if word:
                tokens.append((word, separator))
                separator = ""
                word = ""
            tokens.append((atom, separator))
            separator = ""
            offset += len(atom)
        elif text[offset] == " ":
            tokens.append((word, separator))
            word = ""
            separator = " "
            offset += 1
        else:
            word += text[offset]
            offset += 1
    if word or separator:
        tokens.append((word, separator))
    rows: list[str] = []
    current = ""
    for word, separator in tokens:
        candidate = current + separator + word if current else word
        if cell_len(candidate) <= width:
            current = candidate
            continue
        if current:
            rows.append(current)
        # A literal wider than the entire row must still use bounded-cell
        # fallback, including its width-one wide-character progress guarantee.
        current = _break_word(word, width, rows, cell_len(word))
    if current or not rows:
        rows.append(current)
    return rows


def _break_word(word: str, width: int, rows: list[str], remaining: int) -> str:
    """Break a word that does not fit into rows of at most ``width`` cells.

    ``remaining`` is ``cell_len(word)``, measured by the caller — which has usually
    measured it already, deciding that the word does not fit. Appends every full row
    to ``rows`` and returns the tail that was left over (the caller's new
    ``current``).

    **Why the loop does not re-measure the suffix.** ``while cell_len(word) > width``
    re-scans the whole SHRINKING remainder on every pass while each pass removes only
    ``width`` cells, so the work is quadratic in the word's length: a 40,000-character
    token (a base64 blob, a minified line, a resolved path) cost 41,419 ``cell_len``
    calls measuring 10.1 M characters — 253x its own length — and 80,000 characters
    cost ~195 ms **on the TUI main thread**, i.e. a stalled frame per oversized token.
    The loop needs one bit from that scan: does the remainder still exceed ``width``?
    For a word whose cell widths are ADDITIVE it can have that bit for free, because
    the next pass's remainder is this pass's remainder minus the cells this pass
    removed (``remaining -= consumed``), and the whole word is measured once.

    Additivity is what the ``\u200d``/``\ufe0f`` test buys, and it is not an
    assumption about rich: with neither codepoint present, ``cell_len`` is its own
    documented per-character sum (``_cell_len``'s "simplest case", and the
    single-cell fast path agrees with it), for the word and so for every suffix of
    it. A word carrying either codepoint takes the ORIGINAL measured path instead,
    unchanged: there a cluster can measure WIDER than its characters (``1️⃣`` is 2,
    its characters sum to 1) or a joiner can swallow the next character, and one cell
    is the difference between a row that fits and one that overhangs its frame. The
    choice is per WORD, so an ordinary huge token never pays for the rare cluster
    case, and the measured path is the loop this replaces, byte for byte.
    """
    additive = "\u200d" not in word and "\ufe0f" not in word
    while remaining > width:
        head = ""
        consumed = 0
        for char in word:
            size = cell_len(char)
            if consumed + size > width:
                break
            head += char
            consumed += size
        if not additive:
            # Per-character sizes do not add up for a grapheme CLUSTER, so a row
            # built from the running sum can overhang its frame by a cell. Measure
            # the finished head ONCE — one call over at most `width` characters, so
            # linear in the word, not the quadratic re-measure of a growing string
            # this loop used to avoid — and shed trailing characters until it fits.
            consumed = cell_len(head)
            while head and consumed > width:
                head = head[:-1]
                consumed = cell_len(head) if head else 0
        if not head:
            # A single character WIDER than the row (any CJK ideograph or emoji at
            # width 1). Taking nothing appended "" forever and grew the row list
            # without bound — a hung UI thread instead of a mis-wrap, on exactly the
            # inputs this function exists to handle. One overhanging cell is the
            # honest outcome: the caller's width cannot hold this character at all.
            head = word[0]
            consumed = cell_len(head)
        rows.append(head)
        word = word[len(head) :]
        if additive:
            remaining -= consumed
        else:
            # Re-measured rather than subtracted: the boundary between two chunks
            # can sit inside a cluster, so `cell_len(head) + cell_len(tail)` is not
            # `cell_len(word)` here, and the ±1 is exactly what a mis-wrap is made
            # of. This is the old loop's own re-measure, kept for these words.
            remaining = cell_len(word)
    return word


#: Tool-ledger name column: the floor every card agrees on, and the ceiling it
#: may grow to when the frame has room. Defined here rather than in the card
#: because the transcript owns the shared value (`tool_card` imports from this
#: module, so the constant cannot live there without a cycle).
TOOL_NAME_COL = 8
TOOL_NAME_COL_MAX = 24

#: CSS class opening exactly one blank row above a block. Applied by the
#: container, never by a block itself: only the container knows what came
#: before, and "what came before" is the entire spacing rule.
GAP_CLASS = "gap-above"

#: Class the app puts on a transcript block that joins the centred boot
#: composition (a system notice under the splash). The app writes the card's
#: width AND its offset onto the block (``OperatorApp._sync_boot_column_width``),
#: which is the whole of the centring: the block is moved onto the card's column,
#: while its TEXT keeps the same left edge it has on the spine. The class itself
#: carries NO rule and no behaviour — it is the app's reconciliation marker for
#: which blocks it has already moved. The re-wrap at the card's width comes from
#: the block's ``on_resize``, which is how the assigned width arrives; see the
#: tombstone on :class:`NoticeBlock` for why no ``set_class`` override does it.
#: Defined here, beside the block the app marks, because app.py already imports
#: this module and the reverse would be a cycle.
BOOT_COLUMN_CLASS = "boot-column"


def conversation_started(blocks: Iterable[TranscriptBlock]) -> bool:
    """Does ``blocks`` contain anything that ENDS the transcript's empty state?

    THE authority for "has this conversation started", shared by every caller
    that has to decide whether the splash belongs on screen. It is a free
    function over an iterable rather than a method, because the two shapes a
    transcript takes here are a mounted ``TranscriptView`` and the plain
    ``list`` a ``PreparedReplay`` builds off screen, and one predicate over both
    is the point: a second copy would eventually disagree with the first, and
    the way that failure looks is a splash centred over a populated transcript.

    The distinction is the one ``OperatorApp._append_block`` already makes and
    ``_system_notice`` already relies on: "the CONVERSATION has started" is not
    "something got drawn". A notice about infrastructure the user did not ask
    about \u2014 an MCP server that failed to connect, a build-skew warning \u2014 is
    appended with ``ends_empty_state=False`` so it lands UNDER the splash. So
    ``bool(view.blocks())`` is the WRONG test: it counts those, and the sidebar's
    commit path used it, which is why returning to an untouched ``/new``
    conversation showed no empty state at all whenever any such notice was
    present \u2014 i.e. always on a skewed build or with one broken MCP server.
    """
    return any(block.ends_empty_state for block in blocks)


class TranscriptBlock(Static):
    """Base class for one transcript entry (assistant, tool, user, notice).

    Content is applied through :meth:`set_content`; once :meth:`finalize` is
    called the block is immutable — further :meth:`set_content` calls are
    ignored, which is the container's guarantee that committed rows never
    change under scroll.

    Row accounting (TUI-011): ``settled_rows`` is LAZY. ``set_content`` does
    not measure the renderable; the count is estimated from the renderable
    only when :meth:`settled_rows` is actually read (and memoized). The hot
    streaming path never pays for measurement.
    """

    # Local source/proof metadata, not message text or a model-facing envelope.
    internal_work_source: WorkRecord | None = None
    internal_work_membership: WorkMembership | None = None
    internal_work_payload: dict[str, Any] | None = None
    owned_delivery_only: bool = False
    work_dormant: bool = False
    work_foreign: bool = False
    work_view_identity: tuple[str | None, int] | None = None
    #: Names of the folds currently hiding this row. A SET, never a boolean:
    #: two folds can cover one row at once (a tool row inside an open receipt
    #: bar inside a closed run), and each has to be able to take its own veto
    #: back without revealing a row the other still hides. Every writer goes
    #: through :meth:`sync_display`; a direct ``display =`` write decides by
    #: whichever fold wrote last, which reads as a row appearing under a bar
    #: that still counts it.
    fold_vetoes: set[str]
    # Reconciliation alone attaches these local facts. Annotation-only keeps
    # an unmarked block's attribute ABSENT (including hasattr/vars semantics),
    # rather than making a new default value look like ownership evidence.
    peer_cycle_certificate: PeerCycleCertificate | None
    peer_cycle_closed: PeerCycleCertificate | None
    peer_display_carrier_owner: tuple[str | None, int] | None

    DEFAULT_CSS = ""  # all styling lives in local_operator.tcss

    #: Tab on ANY focusable row is "put me back in the composer", overriding
    #: the screen's ``tab -> app.focus_next``.
    #:
    #: Declared HERE rather than on :class:`ExpandableActionBlock`, and that
    #: placement is load-bearing: the focusable rows are not all action rows.
    #: ``HistoryPageNotice``, ``OlderHistoryNotice`` and ``DraftRecoveryNotice``
    #: descend from ``NoticeBlock`` -> this class, so binding one level down
    #: would leave three notice kinds still trapping Tab.
    #:
    #: What it replaces: ``focus_next`` walked the ledger row by row, so the
    #: presses needed to get back to the input SCALED WITH THE CONVERSATION.
    #: Measured with three cards, Tab from the first went card -> card ->
    #: Editor — three presses to escape a transcript that in a real session is
    #: hundreds of rows long. Up/Down remain the scoped ledger walk
    #: (:meth:`TranscriptView.focus_neighbour`); Tab was the badly scoped
    #: duplicate of them.
    BINDINGS = [Binding("tab", "focus_composer", "Back to the composer", show=False)]

    #: Grouping key for adaptive spacing. Blocks that share a kind stack
    #: tight while each stays one row; a change of kind always opens a gap.
    SPACING_KIND: ClassVar[str] = "block"
    # Scroll identity is separate from completion receipts: every message may
    # anchor a viewport, but only a rendered terminal completion may be read.
    navigation_anchor_id: str = ""
    navigation_anchor_part: int = 0
    _navigation_visible: bool = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Constructed rather than defaulted at class level: a shared mutable
        # default would make one row's veto hide every row of its kind.
        self.fold_vetoes = set()

    def sync_display(self) -> None:
        """One owner for whether this row paints: dormancy, plus fold vetoes.

        A fold writes its own veto into :attr:`fold_vetoes` and calls this,
        instead of assigning ``display`` directly. That is what lets the
        receipt bar and the tool-fold layer negotiate a row they both cover:
        each removes only its own name, and the row stays hidden while any
        other veto remains.
        """
        self.display = not (self.work_dormant or self.fold_vetoes)

    def set_navigation_visible(self, visible: bool) -> None:
        self._navigation_visible = visible

    completion_anchor_id: str = ""
    #: True for a block that always opens a gap above itself regardless of
    #: what preceded it — the turn boundary, not a content difference.
    SPACING_LEAD: ClassVar[bool] = False
    #: True for blocks that appear and vanish within a turn. They neither
    #: take a gap nor anchor one, so nothing flickers when they are lifted.
    SPACING_TRANSIENT: ClassVar[bool] = False
    #: True for a block that is a ROW OF THE TOOL LEDGER — one settled or running
    #: tool call, drawn in the shared name column. Only these size that column:
    #: an approval prompt also carries a ``tool_name``, and letting it count made
    #: a pending question widen every settled row beneath it for a call that had
    #: not run and might yet be refused.
    LEDGER_ROW: ClassVar[bool] = False
    #: True for a block that takes a blank row above itself even after its
    #: OWN kind. Tool rows are the case: a run of them is a list of separate
    #: actions, not a paragraph of one, and stacked flush they read as a
    #: single wrapped block — the user reported exactly that ("there should
    #: be one line spacing between each"). Distinct from ``SPACING_LEAD``,
    #: which also fires against the empty transcript's top edge because it
    #: marks a turn boundary; this one only separates neighbours.
    SPACING_AIRY: ClassVar[bool] = False

    #: Did this block's arrival START THE CONVERSATION? Recorded per block by
    #: the appenders (``OperatorApp._append_block`` and
    #: ``PreparedReplay._append_block``, the two implementations of the
    #: ``ReplayTarget`` protocol) from their ``ends_empty_state`` argument, so
    #: that a reader asking "is this transcript still empty?" gets the same
    #: answer the appender already acted on rather than a second rule beside it
    #: — see :func:`conversation_started`.
    #:
    #: Deliberately an INSTANCE fact, not a class one: the same ``NoticeBlock``
    #: type is conversation content as a ``/clear`` receipt and infrastructure
    #: chatter as an MCP-connection warning. It defaults to True so a block
    #: appended by any path that predates this attribute still counts, which is
    #: the conservative direction: the failure it protects against is a splash
    #: left standing over a populated transcript.
    ends_empty_state: bool = True

    #: Set False once the block will never mutate again.
    _finalized: bool = False
    #: Last applied content, kept for lazy settled_rows measurement.
    _content: RenderableType | None = None
    #: Memoized settled row count (None = not measured yet).
    _settled_rows_cache: int | None = None
    #: Memoized "taller than one row?" answer for the spacing decision.
    _multirow_cache: bool | None = None
    #: Width to fold at while this block has no width of its own and no parent
    #: to borrow one from — set by a builder that KNOWS where the block is
    #: about to be mounted. Zero means "not supplied", which is the state of
    #: every block the app builds through the ordinary mount-then-fill path.
    #: See :meth:`fold_width` for why the ladder cannot answer this case itself.
    _fold_hint: int = 0

    def set_content(self, renderable: RenderableType, *, layout: bool = True) -> None:
        """Apply ``renderable`` as the block content (no-op once finalized).

        A ``Text`` is promoted to a ``Content`` HERE rather than left to
        Textual, and that is not a micro-optimisation. ``visualize``
        (``textual/visual.py``) promotes one by calling
        ``Content.from_rich_text(obj, console=widget.app.console)``, and
        ``Widget.app`` RAISES for a widget that is neither mounted nor inside a
        running app. The product takes exactly that path — ``app.py`` builds a
        block, gives it its text, and appends it afterwards (session replay and
        the direct-answer path) — so every ``Text``-authoring block was one
        unmounted construction away from a crash, and the assistant block became
        the first to author a ``Text`` and prove it.

        Dropping the console is EXACT, not a fallback: it is consulted only to
        resolve span styles given as NAMES (``content.py``:
        ``get_style(style) if isinstance(style, str)``), and every block here
        applies resolved ``rich.style.Style`` objects. The ANSI theme is read
        from the active app independently, guarded the same way, either way.

        ``_content`` keeps the ``Text``: it is what ``_count_rows`` measures
        cheaply, and what the :attr:`renderable` property promises. A ``str``
        still goes through Textual, whose ``Content.from_markup`` reading of it
        is the behaviour the callers that pass one already rely on.

        ``layout=False`` says the block's HEIGHT did not move, so the update is
        a repaint and not a reflow. `Static.update` defaults to laying out
        because a Static is content-sized and new content usually is a new
        height; the blocks here pin their own height in ``styles.height``, so a
        subclass that has just re-pinned to the same number knows better.
        Measured on a 161-block transcript, the default cost a full compositor
        reflow — 173 widgets re-arranged, 7.8 ms — on every streaming delta and
        every clock tick. Default TRUE: only a caller that has checked the pin
        may claim otherwise.
        """
        if self._finalized:
            return
        self._content = renderable
        self.invalidate_row_measurements()
        self.update(
            Content.from_rich_text(renderable) if isinstance(renderable, Text) else renderable,
            layout=layout,
        )

    def set_fold_hint(self, width: int) -> None:
        """Tell a not-yet-parented block the width it is being built for.

        The escape hatch for the one case :meth:`fold_width`'s ladder cannot
        serve: a block CONSTRUCTED detached and given its content before it is
        appended anywhere. The ladder walks the block, its container and its
        parent, and such a block has none of the three — so it folds at the
        caller's fallback and re-folds a frame later, which is the width flash
        this whole mechanism exists to remove.

        Only a caller that can prove the destination may use it, and it is a
        HINT rather than an override: everything above it in the ladder wins,
        so a stale hint cannot outlive the block's first real layout.
        """
        self._fold_hint = max(0, width)

    def fold_width(self, fallback: int) -> int:
        """The width this block should fold its rows at, right now.

        Every block here bakes its width into the rows it authors, so the one
        that matters is the width it will END UP at — not the one Textual has
        got round to assigning. A block is routinely given its content while
        it is still unmounted or mounted-but-not-yet-laid-out (the app builds
        a block, fills it, and appends it; the subagent page reconciles into a
        body that lays out one frame later), and in that window ``self.size``
        is 0. Falling straight to a hardcoded 80 there is what made a message
        fold narrow, pin that fold as its height, and then re-fold a frame
        later when the resize landed — a visible width flash on every mount
        into a terminal that is not 80 columns wide.

        The ladder walks from the most authoritative source down:

        1. the block's own laid-out width, once it has one;
        2. its container's, which Textual assigns before the child;
        3. the PARENT's scrollable content region, which is the width this
           block is about to be given — the transcript is a vertical container
           of ``width: 1fr`` blocks, so its scrollable content width (its own
           content box less any scrollbar gutter) is exactly the child's
           eventual width. Measured on the subagent page at 140x34: 134, which
           is the settled ``_built_width`` to the cell, at 100x30: 94, and at
           60x24 with a scrollbar up: 54;
        4. a :meth:`set_fold_hint` supplied by a builder that knows where this
           block is going, for a block built entirely detached — it has no
           parent to ask, so nothing above this rung can answer;
        5. ``fallback`` — reached only when nothing knows anything, i.e. a
           detached block in a unit test.

        It deliberately does NOT consult ``app.console.width``: that is the
        whole TERMINAL (175 in the harness above), never this block's column,
        so a block that trusted it would fold far too wide and clip.

        ``fallback`` is passed rather than read from a module constant because
        the three callers own different ones; they agree on 80 today, and this
        method is about ordering the sources, not about unifying the last step.
        """
        width = self.size.width
        if width:
            return width
        container = getattr(self, "container_size", None)
        width = container.width if container is not None else 0
        if width:
            return width
        parent = self.parent
        if isinstance(parent, Widget):
            # `scrollable_content_region` is the content box minus the gutter
            # a shown scrollbar occupies, which is the difference between a
            # fold that is right and one that is two cells too wide on a
            # scrolled page.
            region = parent.scrollable_content_region
            if region.width:
                return region.width
        return self._fold_hint or fallback

    def fit_width(self, width: int | None) -> int:
        """The width to build at: a container's published lane, else the ladder.

        The container knows the lane the moment its own layout is reconciled
        (:meth:`TranscriptView._refit_ledger_lane`), and when it says so that
        number is the authority. Re-deriving one here instead asks a SECOND
        question — the ladder again — and the two only agree by accident, not by
        construction: the ladder's map-derived rungs (``region``/``size``) are
        answered by the compositor the frame is painted from, so in the window
        this funnel exists for they already name the NEW lane while the row's
        *held* content is the old one (measured on the base tree at 130x36, the
        torn frame: ``built=79, region.width=126, size.width=126,
        outer_size.width=126`` for every row — nothing lags but the authored
        width, which is why re-deriving is not the fix; the NOTIFICATION is, and
        the funnel is it). Threading the container's number through is therefore
        a guarantee rather than a correction: a rebuild always lands on the lane
        the container published it for, whatever any second derivation would
        have said in that frame.

        ``None`` or ``0`` falls through to :meth:`fold_width` unchanged, so a
        caller with no lane to publish (a hover, an expand, the name-column
        resync) keeps the existing ladder exactly.
        """
        if width is not None and width > 0:
            return width
        return self.fold_width(0)

    def authored_width(self, lane: int) -> int:
        """The width to re-author this block at, given the container's lane.

        The container publishes ONE lane per lane change — the transcript's own
        reconciled ``scrollable_content_region`` — and for a block whose box IS
        the row it fills, that lane is its box, so the base answers the lane
        unchanged. Publishing the container's number rather than letting every
        block re-derive one is what makes the walk a guarantee instead of a
        second opinion — :meth:`fit_width` is the ledger rows' half of the same
        question ("the width to build at, given the lane the container
        published"), and this is the authored blocks' half.

        The exception is deliberately one case wide, and it is a block that
        PINS ITS OWN BOX: its box is not the lane and the lane cannot name it,
        so the lane is the wrong rebuild width for it. Publishing the lane to
        such a block authors its rows wider than the box they are painted in,
        which is a wrap — and, for a notice, the loss of the single text column
        ``NoticeBlock._build`` maintains — rather than the harmless no-op the
        lane is for a block that fills its row. Such a block overrides this and
        answers with the width it is pinned to; nothing else changes, because
        ``refit_width`` keeps the one guard and the one rebuild, and the same
        number then arrives from the block's own ``on_resize`` too.
        """
        return lane

    def refit_width(self, width: int) -> None:
        """Re-author this block's rows if the LANE it was built at has moved.

        The counterpart of :meth:`fit_width` for a block that AUTHORS its rows —
        it wraps or truncates text itself, so a stale width is baked into its
        content rather than re-folded at paint time. Called by
        :meth:`TranscriptView._refit_authored_blocks` with the width that block
        answers for the lane the container just reconciled
        (:meth:`authored_width` — the lane itself, unless the block pins its own
        box), and by the block's own ``on_resize`` with the width its layout
        pass reports, so the two triggers share one guard and one rebuild and
        cannot disagree about what "stale" means.

        It has to exist because the notification such a block would rely on —
        ``Resize`` — is not delivered in one specific frame; :meth:`
        TranscriptView._refit_ledger_lane` documents the mechanics. Measured on
        the base tree at 130x36, in the lane-change frame itself: a long
        ``UserBlock`` stayed wrapped for the 79-cell sidebar lane inside a
        126-cell box — four prose rows stopping ~50 cells short of the tool rows
        directly above them — and it did not heal on hover, unlike a ledger row.
        Pre-existing on main rather than introduced by the lane funnel (the base
        tree repairs neither), but it is the same defect on the same screen, so
        it is closed here rather than left as a second tear to rediscover.

        The default is a NO-OP: most blocks hand a renderable to Rich and fold it
        at PAINT time, so they have no width baked in and nothing to re-fit. The
        rule for the overriders is "a block that wraps or truncates its own text
        rather than handing Rich a renderable" — today ``UserBlock``,
        ``NoticeBlock``, ``WorkingBlock``, ``AssistantBlock``, ``ImageBlock``,
        ``ApprovalBlock`` and ``KeyPromptBlock``, with ``InstructionBlock``
        inheriting ``UserBlock``'s (R2, review round 2: this sentence named
        three of the seven, which is the map a maintainer reads to decide
        whether a new block needs an override). Ledger rows
        are deliberately not part of this walk — they thread the lane into their
        rebuild through :meth:`_repaint_ledger_rows`, which has to know which row
        type it is holding.
        """
        return

    def invalidate_row_measurements(self) -> None:
        """Drop the memoized row counts (content or WIDTH changed).

        Width matters as much as content: the same renderable is one row at 90
        columns and three at 40, and the spacing rule asks this question of a
        block whose width may have been unknown when it first answered.

        This does NOT settle the block's layout height. Textual keeps its own
        copy of that in ``Widget._content_height_cache``, keyed on the WIDTH
        ALONE, and clearing it here was tried and is not enough — a block that
        re-wraps itself has to PIN its height instead (see
        :meth:`UserBlock._build`).
        """
        self._settled_rows_cache = None
        self._multirow_cache = None

    @property
    def renderable(self) -> RenderableType | None:
        """The current content renderable (rich) — inspection/test hook.

        Textual 8's ``Static`` no longer exposes a public ``renderable``;
        blocks keep their own reference so tests and exporters can read the
        exact rich object last applied via :meth:`set_content`.
        """
        return self._content

    def update_node_styles(self, animate: bool = True) -> None:
        """Restyle only a block that is in the DOM; a detached one waits for mount.

        Textual answers every class change (``add_class``/``set_class``) with
        ``App.update_styles`` -> ``stylesheet.update_nodes`` over the node, and
        it does so whether or not the node has a parent yet. A resumed
        conversation builds every block DETACHED — constructed, classed
        (``tool-card``, ``tool-success``, the adaptive ``gap-above``), filled
        and only then mounted in one batch — so each of those class writes paid
        a full selector match for a widget that was about to be matched again:
        ``App._register`` runs ``stylesheet.apply`` on every widget it mounts,
        from the classes it holds AT that moment. Measured on the real
        ``OperatorApp`` opening a 285-row session: 235 ``update_nodes`` calls,
        0.30-0.47 s of a 0.45-1.26 s open, all of them for nodes with no parent.

        Skipping them is exact rather than approximate, because the mount-time
        apply is the one that decides what the block is painted with and it
        reads the final class set; nothing can paint a node that is not in the
        tree. ``is_attached`` is the walk to the DOM root, so a block inside a
        mounted-but-hidden (parked) transcript is attached and keeps restyling
        exactly as before — only the genuinely orphaned case is skipped.
        """
        if not self.is_attached:
            return
        super().update_node_styles(animate=animate)

    def finalize(self) -> None:
        """Freeze the block; the container never re-renders it afterwards."""
        self._finalized = True
        # The tool fold's facts are read off block STATE, so a block that
        # settles outside the append stream (a ToolCard's ``mark_done``, an
        # assistant row's ``finalize_text``) still moves the bar above it: its
        # tally, its summed clock and whether a call is still running. Only a
        # MOUNTED block has a container to tell — everything else is picked up
        # by the append that mounts it.
        parent = self.parent
        if isinstance(parent, TranscriptView):
            parent.note_fold_change(self)

    def retheme(self) -> None:
        """Rebuild this block's content in the CURRENT theme's ink.

        Blocks resolve ``semantic_color`` when content is built, so a theme
        switch leaves every settled block wearing the old ramp until it is
        rebuilt. Each subclass whose content is a pure function of its state
        overrides this with its own existing rebuild seam (the same one its
        ``on_resize`` uses); the base is a no-op because the base class cannot
        know how to rebuild content it was handed pre-rendered
        (:class:`RichBlock`), and repainting nothing is the honest fallback —
        such blocks keep their ink as history.

        This deliberately does NOT bypass finalization by itself: overriders
        use the same finalized-guard dance their resize handlers do, so the
        FINALIZED-BLOCK protocol keeps exactly two sanctioned re-entry points
        (width changed, theme changed), both producing the same rows for the
        same state.
        """

    def is_finalized(self) -> bool:
        """True when the block is immutable (FINALIZED-BLOCK protocol)."""
        return self._finalized

    def settled_rows(self) -> int:
        """Leading rows provably byte-stable now (all rows once finalized).

        Lazy: measured on first read after the last content change, at the
        block's OWN width when mounted (D3: no hardcoded reference width).
        """
        if not self._finalized:
            return 0
        if self._settled_rows_cache is None:
            self._settled_rows_cache = _count_rows(self._content, self.size.width or 80)
        return self._settled_rows_cache

    def _set_authored_height(self, rows: int) -> None:
        """Pin the block's height to ``rows`` of CONTENT plus its own padding.

        A block that authors its own rows KNOWS its height, so it writes it
        rather than being measured. The subtlety is that Textual's ``height``
        is the widget's OUTER height — padding included — while ``rows`` is
        the text the block just laid out. Writing the bare count under
        ``display.comfortable_rows`` reserved a padding row without growing
        the block, so the last row of prose was pushed into the dock's seam
        and the "exactly one ground row above the composer" guarantee broke
        (``test_composer_seam``).

        Reading the padding back off ``styles`` rather than knowing the
        setting keeps the arithmetic honest for free: the stylesheet stays
        the single place the cell count is declared, and a rule that changes
        it needs no edit here.
        """
        padding = self.styles.padding
        self.styles.height = rows + padding.top + padding.bottom

    def spans_multiple_rows(self) -> bool:
        """True when the block currently renders taller than a single row.

        The ONE question adaptive spacing asks — deliberately a predicate
        rather than a row count, so a block that can answer it from its own
        state (a tool card knows; a streaming message knows from its source
        text) never pays for a full render just to be spaced correctly.
        The default measures whatever renderable is applied, memoized per
        content revision. The width comes from the fold LADDER like every other
        authoring site: a block a builder has already told where it is going
        (`set_fold_hint`, e.g. a page settled before its mount) must not be
        judged at the 80-column fallback, or `_settle_gaps` decides spacing for
        a fold the block is never painted at.
        """
        if self._multirow_cache is None:
            self._multirow_cache = _count_rows(self._content, self.fold_width(80)) > 1
        return self._multirow_cache

    # -- text selection (TUI-021) -------------------------------------------
    def retained_payloads(self) -> tuple[Any, ...] | None:
        """Data a hidden view retains; unknown block kinds are not cacheable."""
        text = getattr(self, "text", None)
        return (text(),) if callable(text) else None

    def copy_gutter(self, index: int) -> int:
        """Leading CHARACTERS of rendered row ``index`` that are the block's
        own gutter — structure the block paints, never text the model or the
        user wrote.

        The clipboard rule this serves, stated once for every block:

        **A copy yields the glyphs the selection highlighted, minus each row's
        gutter and its trailing pad.** Not the source markup: the reader
        selected a rendered frame, and a paste that re-introduced ``**`` around
        a word they saw in bold would be a different document from the one they
        pointed at. This is also the only rule under which the highlight and
        the clipboard cannot disagree — both are computed from the same rows by
        the same :meth:`Selection.get_span`.

        What that leaves out is exactly the chrome. ``UserBlock`` paints ``▌``
        in a column its own docstring places OUTSIDE the text field;
        ``NoticeBlock`` paints a kind glyph into a fixed four-cell field no
        continuation row writes into; ``ToolCard``'s expansion indents two
        cells. None of those are content, and every one of them is the kind of
        thing that silently arrives in a paste — a pasted ``▌ def f(x):`` is
        not runnable and a pasted ``  · `` is not a sentence.

        A count rather than a prefix string because the reader may start the
        drag INSIDE the gutter: the span start is clamped up to this column, so
        a selection that begins on the rule still copies from the first cell of
        prose.
        """
        return 0

    def copy_row_is_chrome(self, index: int) -> bool:
        """Is rendered row ``index`` entirely the block's own furniture?

        The row sibling of :meth:`copy_gutter`, and it exists for the same
        reason: what the block PAINTS is not what the user or the model wrote,
        so it must not arrive on the clipboard. Columns were the only case
        until a block grew a whole row of its own — see
        :meth:`UserBlock._rows`' attachment receipt.
        """
        return False

    # -- links -------------------------------------------------------------
    def link_at(self, x: int, y: int) -> str | None:
        """The URL painted at widget-relative cell ``(x, y)``, or ``None``.

        Resolution goes through Textual's own ``get_style_at``, which reads the
        style of the cell as it was COMPOSED onto the screen. That is the
        reason this is three lines rather than a fold-aware walk over the
        block's text: scrolling, the block's offset on the spine, a wrapped
        URL's second row, a double-width glyph earlier on the line and the
        widget stack above the pointer are all already accounted for by the
        compositor. Deriving an offset from ``x`` by hand would re-implement
        every one of them, and would have to be kept in step with the gutter
        arithmetic :meth:`copy_gutter` exists to describe.

        Textual carries rich's ``link`` through its own ``Style`` (verified:
        ``Style(foreground=..., underline=True, link='https://…')``), so the
        markdown renderer's link is readable here without the block recording
        anything about where it painted URLs.

        ``None`` for a cell with no link, which is most of them, and also for a
        cell owned by a different widget — ``get_style_at`` returns a blank
        style when the pointer is over something else, which is what keeps a
        click on an overlapping row from opening this block's link.
        """
        try:
            style = self.get_style_at(x, y)
        except Exception:
            # Style resolution reaches the screen and the compositor; a block
            # that is unmounted, detached in a harness, or mid-teardown has no
            # screen to ask. A click that cannot be resolved is not an error,
            # it is a click on nothing.
            return None
        url = getattr(style, "link", None)
        return url or None

    def on_click(self, event) -> None:  # type: ignore[no-untyped-def]
        """A click on a painted URL opens it; anything else is left alone.

        WHY THE APP ANSWERS THIS AT ALL. The transcript paints OSC-8
        hyperlinks and Ghostty honours them, but the terminal never sees the
        click: Textual's driver claims the mouse at startup
        (``\\x1b[?1000h`` SET_VT200_MOUSE, ``\\x1b[?1003h``
        SET_ANY_EVENT_MOUSE in ``textual/drivers/linux_driver.py``), and a
        terminal reporting mouse events to an application does not run its own
        click-to-open gesture. Holding shift to bypass that is the terminal's
        gesture and Ghostty documents it as undetectable by the program
        (``xtshiftescape``), so it cannot be the answer either. Textual's own
        dispatch does not close the gap: it routes ``@click`` action meta, and
        a rich ``link=`` style carries none, so nothing in the stack turns a
        click on a URL into an open. This handler is that step.

        ``event.stop()`` is called ONLY when a link was actually hit. The
        rule :meth:`TranscriptView.on_click` documents runs in the other
        direction here: a click this block does not claim must keep bubbling,
        or the container's focus rescue — and
        :meth:`ExpandableActionBlock.on_click`'s activation on the rows that
        override this — would stop working for every click that merely landed
        on a row with a link somewhere else on it.

        The open itself is delegated to the app, which owns the scheme guard
        and the browser boundary; the block's whole job is to say which URL
        the pointer was over.

        SUBCLASSES MUST NOT CALL ``super().on_click``. Textual already runs
        EVERY ``on_click`` defined along the MRO, most-derived first
        (``MessagePump._get_dispatch_methods``), and only
        ``event.prevent_default()`` ends that walk — ``event.stop()`` ends the
        bubble to the parent, not the walk. An explicit ``super()`` call
        therefore runs the inherited handler a second time per level: the
        bridge card's console link opened three tabs per click and its header
        toggled twice (a visible no-op) before this was written down. A
        subclass that claims a click calls ``prevent_default()`` so the
        handlers below it never see it; one that does not claim it simply
        returns and lets the walk reach them.
        """
        url = self.link_at(event.x, event.y)
        # Textual dispatches inherited handlers on the SAME widget even after
        # a subclass stops bubbling. File callouts have their own affordance
        # boundary; forwarding them again here invents an HTTP-only warning
        # after an otherwise successful viewer/Finder action.
        if url is None or url.casefold().startswith("file:"):
            return
        opener = getattr(self.app, "open_transcript_link", None)
        if opener is None:
            return
        opener(url)
        event.stop()

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """The selected text, gutter-stripped and right-trimmed, or ``None``.

        Overrides Textual's default (``Widget.get_selection``, which extracts
        ``str(self._render())`` wholesale) for two reasons:

        1. It walks rows through ``Selection.get_span`` — the SAME call
           ``Content._wrap_and_format`` uses to decide which cells to paint the
           selection style onto — so the clipboard is the highlight by
           construction rather than by a second implementation of the same
           arithmetic.
        2. It applies :meth:`copy_gutter` and drops trailing pad. Rich pads
           every rendered row out to the full width, so without the trim a
           three-word paste arrives with 60 spaces after it.

        Returns ``None`` when the block's visual is not a ``Content`` — a Rich
        renderable reaches the screen through ``RichVisual``, which never
        applies ``options.selection``, so nothing was highlighted and there is
        nothing to hand back.
        """
        visual = self._render()
        if not isinstance(visual, Content):
            return None
        copied: list[str] = []
        for index, row in enumerate(visual.plain.split("\n")):
            # Isolates are paint metadata, never clipboard content. Strip before
            # applying cell-based selection offsets as well as before returning.
            row = strip_display_controls(row)
            span = selection.get_span(index)
            if span is None or self.copy_row_is_chrome(index):
                continue
            start, end = span
            copied.append(row[max(start, self.copy_gutter(index)) : None if end == -1 else end])
        if not copied:
            return None
        return "\n".join(row.rstrip() for row in copied), "\n"

    # -- focus -------------------------------------------------------------
    def action_focus_composer(self) -> None:
        """Hand the keyboard back to the composer (the ``tab`` binding).

        Focus and NOTHING ELSE: no text inserted, no caret moved. Tab here
        means "I am done reading, put me back in the input", and a row has no
        document position to map a caret onto.

        Guarded through ``composer_focus.return_focus_to_composer`` because
        ``can_focus`` alone was not enough. A read-only composer is a real
        state (the subagent page and the login prompt make it refuse every key
        via ``_set_composer_read_only``) and focusing it there would hand the
        keyboard to a field that answers nothing — but ``can_focus`` is TRUE
        while an approval or an ask picker owns the keyboard, and this binding
        is inherited by every row.

        ``ApprovalBlock`` and ``KeyPromptBlock`` both descend from this class,
        so before the shared guard a prompt row had a one-press ``tab`` exit
        that handed the keyboard away from the question it was asking.
        Measured with a live ``multi=True`` picker and a focused ToolCard: Tab
        left ``editor.has_focus`` True, so the picker's Space/Enter answers
        were unreachable.

        Either way Tab correctly does nothing and focus stays on the row.
        """
        composer = self._composer()
        if composer is None:
            return
        return_focus_to_composer(self.app, composer)

    def _composer(self):  # type: ignore[no-untyped-def]
        """The app's one text input, or None when there is not one.

        Imported lazily and queried defensively: the row is mounted in
        harnesses that host a transcript and nothing else, and a missing
        composer there must degrade to "the key does nothing" rather than
        raise out of a key handler.
        """
        from local_operator.tui.widgets.editor import Editor

        try:
            return self.app.query_one(Editor)
        except Exception:
            return None


class ExpandableActionBlock(TranscriptBlock):
    """Shared interaction contract for expandable transcript action rows.

    Tool calls and wake deliveries have different payloads and row builders,
    but the user reaches both the same way: hover/focus reveals an action,
    click or Enter/Space toggles it, arrows walk the ledger, and ordinary
    typing returns to the composer. Keeping that behavior here prevents a wake
    from merely *looking* like a tool trace while its keyboard or pointer UX
    quietly drifts later.

    Subclasses initialize ``_expanded``, ``_hovered`` and ``_focused``, provide
    :meth:`can_expand` and ``_refresh_row``, and name their expanded CSS class.
    The feedback hooks preserve ToolCard's useful ``no output`` response for
    inert rows without burdening WakeBlock, whose message always expands.
    """

    SPACING_KIND = "tool"
    LEDGER_ROW = True
    SPACING_AIRY = True
    EXPANDED_CLASS: ClassVar[str]

    #: The tool fold's DISPLAY level for this row's left inset; see
    #: :meth:`set_fold_depth`. Class default 0 = the ledger spine every row drew
    #: before the fold existed.
    fold_depth: int = 0

    BINDINGS = [
        Binding("enter", "activate", "Expand/collapse", show=False),
        Binding("space", "activate", "Expand/collapse", show=False),
        Binding("up", "focus_previous_action", "Previous action", show=False),
        Binding("down", "focus_next_action", "Next action", show=False),
    ]
    can_focus = True

    #: The width the summary row was last BUILT at, written by each subclass's
    #: ``_refresh_row``. Declared on the base because the base now owns a reader
    #: of it (:meth:`_row_indent`): the copy gutter asks the inset question of
    #: the width the row was PAINTED at, not of the current pane width, and the
    #: two agree only because ``_refresh_row`` writes this from the width it
    #: hands ``_build_row``. ``-1`` is "never built"; ``row_indent(-1)`` is 0,
    #: which is the honest answer for a row that has not been drawn yet.
    _built_width: int = -1

    #: The shared name column the APPLIED content was built with, written beside
    #: :attr:`_built_width` and for the same reason — it is the second input to
    #: the geometry that was painted, and the only one a width guard cannot stand
    #: in for.
    #:
    #: The two are written together because they are read together by
    #: :meth:`_layout_moved`; ``None`` is "nothing applied yet", and it never
    #: equals a real column, so a row that has never painted always re-fits on its
    #: first layout pass. That is the ground this attribute exists to restore: a
    #: row authored while it was parentless cannot read the shared column at all
    #: (there is no ledger to ask), so it bakes the floor and records the width it
    #: authored at — and when a fold hint has promised exactly that width, the
    #: width term alone reported "unchanged" and the row kept the floor for good.
    _built_name_col: int | None = None

    @classmethod
    def _bound_keys(cls) -> frozenset[str]:
        """Every key this row class answers itself, MERGED across the hierarchy.

        Read by :meth:`on_key` to exclude the row's own keys from the printable
        passthrough. Computed at read time from ``_merged_bindings`` rather than
        in the class body, and both halves of that are deliberate:

        * A class-body comprehension over ``BINDINGS`` sees only the list
          literal of the class it is written in, so a key inherited from a base
          (``tab``, on :class:`TranscriptBlock`) never appeared in it.
        * Reading ``cls._merged_bindings`` in the body does not fix that
          either: ``DOMNode.__init_subclass__`` assigns that map AFTER the body
          finishes, so a body-time read silently gets the PARENT's map —
          verified, a subclass saw ``['tab']`` where its own answer was
          ``['enter', 'tab']``.

        Tab is not printable, so :meth:`on_key` returns early on it today and
        the stale list could not yet be observed. It is fixed anyway: the set
        states an invariant — "the keys this row handles" — that was already
        false, and the next printable key bound on a base class would have been
        typed into the composer instead of running its action, which is exactly
        the Space defect :meth:`on_key` documents.

        The ``None`` arm is Textual's own contract, not defensiveness for its
        own sake: ``DOMNode`` declares ``_merged_bindings`` as
        ``ClassVar[BindingsMap | None]`` and guards it the same way, because it
        is unset until ``__init_subclass__`` runs. Degrading to "this row binds
        nothing" is the safe direction — the passthrough forwards a key rather
        than swallowing it.
        """
        merged = cls._merged_bindings
        return frozenset() if merged is None else frozenset(merged.key_to_bindings)

    def can_expand(self) -> bool:
        """Whether opening the row reveals more than its one-line summary."""
        raise NotImplementedError

    def _refresh_row(self, width: int | None = None) -> None:
        """Rebuild and apply this subclass's current summary/expansion.

        ``width`` is the LANE a container published for the rebuild
        (:meth:`TranscriptView._refit_ledger_lane`) or ``None`` when the caller
        has none and the row derives its own; every implementation must accept
        both, which is what lets the ledger's one repaint funnel carry a lane
        without knowing which row type it is holding.
        """
        raise NotImplementedError

    def _name_col(self, width: int) -> int:
        """The ledger's shared name column, in cells, as THIS row reads it.

        Declared on the base because :meth:`_layout_moved` asks the question of
        every ledger row, and each row type already answers it: the column is the
        transcript's shared value above the width gate and the floor below it, or
        the floor for a row with no ledger to ask. Implementing the ladder once
        here instead would give the base an import of `tool_card` at class-body
        time (the modules import each other) and, worse, a second copy of the
        gate — which is the kind of duplicate that drifts and tears the column.
        """
        raise NotImplementedError

    def _layout_moved(self, width: int) -> bool:
        """Whether the APPLIED content is stale for a row laid out at ``width``.

        Every ledger row's ``on_resize`` used to guard on the width alone, and the
        width is only ONE of the two inputs its geometry is built from. The other
        is the shared name column, which a row cannot read until it is mounted.

        That is not a rare window. The replay and paging paths author a row before
        they append it — deliberately, so the row folds once at its destination
        width instead of flashing at the terminal's — and they say where it is
        going through :meth:`set_fold_hint`. So the row builds parentless, bakes
        the floor (`NAME_COL`, because there is no ledger to ask), records the
        hinted width, and is then laid out at EXACTLY that width. The width term
        says "unchanged", the rebuild is skipped, and the row keeps the floor
        while its mounted neighbours paint the shared column: two `bash` rows on
        one screen at different summary offsets, which is the tear the operator
        reported. A pointer crossing such a row re-fitted THAT row and no other,
        which is why it read as tearing under a moving cursor and why it healed
        one row at a time.

        Asked of the subclass's own :meth:`_name_col`, so the builder's ladder and
        this question cannot disagree, and against :attr:`_built_name_col` — the
        column the applied content was really built with — never against the
        current column alone, which would rebuild every row on every resize that
        happened to leave the width alone.
        """
        from local_operator.tui.widgets.tool_card import row_body_width

        if width != self._built_width:
            return True
        if self._built_name_col is None:
            # Nothing is applied to be stale: `_built_name_col` is written only
            # where content is really applied, so `None` covers both a row that
            # has never built (the `-1` placeholder) and one whose content was
            # measured but could not be applied — the detached rung. Reading that
            # as "the column moved" would rebuild rows no reader can see, on
            # every height-only resize.
            return False
        return self._name_col(row_body_width(width, self.fold_depth)) != self._built_name_col

    def _row_indent(self) -> int:
        """Cells of left inset on this row's summary line AS BUILT.

        Declared here rather than per subclass because BOTH ledger rows this
        base carries (the wake receipt and the inbound peer receipt) draw the
        same summary row, and the inset is one property of one ledger: a wake
        or a peer row sitting between tool rows has to start its icon, name
        column and summary on the same cells they do, or the column stops
        reading as a column.

        Delegates to the ledger's single derivation
        (:func:`~local_operator.tui.widgets.tool_card.row_indent`, imported
        locally because `tool_card` imports this module). That is what makes
        the copy gutter and the painted row agree by construction — the two
        callers read the same function of the same number, so a later change to
        the rule cannot reach one and miss the other. The number is this row's
        last built width, which is the width `_build_row` was given.
        """
        from local_operator.tui.widgets.tool_card import row_indent

        return row_indent(self._built_width, self.fold_depth)

    def set_fold_owner(self, owner: object) -> None:
        """Remember the fold layer that owns this row's depth and gestures.

        A ToolCard needs it for one thing: the ``f``/``F`` ladder hands the
        keyboard to the CALL, and the next press arrives from the card. The card
        accepts those keys only while the layer's cursor stands on it; otherwise
        it forwards the character to the composer exactly as every other
        printable does (see ``ToolCard.action_fold_jump_next``).
        """
        self.fold_owner = owner

    def set_fold_depth(self, depth: int) -> None:
        """Take the tool fold's display level, rebuilding only when it moved.

        Owned by :class:`~local_operator.tui.tool_fold.ToolFoldLayer` and set
        on the WIDGET rather than passed down the build call, because two
        readers need it — the row builder and the copy gutter — and a value
        threaded through one of them is a gutter that can disagree with the
        row it measures. See :func:`~local_operator.tui.widgets.tool_card.
        row_indent` for what the levels mean.
        """
        if depth == self.fold_depth:
            return
        self.fold_depth = depth
        self._refresh_row()

    def _detail_inset(self, width: int) -> tuple[int, str]:
        """The expanded body's indent in cells and as a lead, at ``width``.

        :data:`~local_operator.tui.widgets.tool_card.OUTPUT_INDENT` at the plain
        spine, plus the fold step THIS ROW took — one derivation for every
        ledger row's body (a card's ``action:``/``target:``/output rows, a wake's
        delivered prompt, a peer's identity and message). A body on the fixed
        spine under a row that has stepped in reads as the next row's content,
        which is the defect the fold's first frames showed.
        """
        from local_operator.tui.widgets.tool_card import detail_indent

        inset = detail_indent(width, self.fold_depth)
        return inset, " " * inset

    def _detail_layout(self, width: int) -> tuple[int, str]:
        """The expanded body's text measure and lead, at ``width``."""
        inset, lead = self._detail_inset(width)
        return max(1, width - 2 - inset), lead

    @property
    def expanded(self) -> bool:
        return self._expanded

    def toggle_expanded(self) -> bool:
        """Flip expansion when possible and refresh the adjacent block gap.

        Expanding a row reveals the body the collapsed line only summarised,
        so when the row sits ABOVE the viewport the view is brought back to
        its top: the tail anchor otherwise holds the bottom steady while the
        extent grows above it, and the reader lands mid-body with the heading
        and the first fields scrolled off and no key that reaches them (design
        round 1, D3). A row already in view is left exactly where it was.

        The reveal is asked for twice on purpose. The immediate call covers a
        row the reader had already scrolled past. It does NOT cover the live
        case: a card that has just settled at the tail is still in view at this
        instant (its top is at 0 while the viewport is at 0), and only the
        refresh that follows the toggle moves the extent — the tail anchor then
        holds the BOTTOM, so a card taller than the viewport ends up with its
        top above the fold and the reader lands mid-diagnosis (design round 2,
        D3, measured at 5 of 26 rows off-screen). The deferred call re-asks the
        same question once the layout has settled, when the answer is truthful.
        """
        if not self._expanded and not self.can_expand():
            return self._expanded
        self._expanded = not self._expanded
        self.set_class(self._expanded, self.EXPANDED_CLASS)
        self._after_toggle()
        self._refresh_row()
        parent = self.parent
        if isinstance(parent, TranscriptView):
            parent.refresh_gap_after(self)
            if self._expanded:
                parent.reveal_block(self)
                # Same decision, after the growth and the anchor's re-anchor
                # have been laid out. `reveal_block` is a no-op unless the top
                # really did end up above the viewport, so a card that still
                # fits leaves the tail exactly where it was.
                parent.call_after_refresh(lambda: parent.reveal_block(self))
        return self._expanded

    def activate(self) -> bool:
        """Run the row's one action; True means it expanded or collapsed."""
        if not self.can_expand():
            self._on_inert_activation()
            return False
        self.toggle_expanded()
        return True

    def _after_toggle(self) -> None:
        """Subclass hook for state retired by a successful toggle."""

    def _on_inert_activation(self) -> None:
        """Subclass hook for visible feedback when nothing can expand."""

    def retheme(self) -> None:
        """Re-fit the row: ``_build_content`` resolves every ink at build time.

        One of the two sanctioned re-entry points for a finalized block (the
        other being resize): a theme switch must repaint settled ledger rows
        in the new ink, so every expandable row shares the hook.
        """
        self._refresh_row()

    def _has_activation_feedback(self) -> bool:
        return False

    def _clear_activation_feedback(self) -> None:
        """Subclass hook for transient activation feedback on blur."""

    def action_activate(self) -> None:
        self.activate()

    def action_focus_next_action(self) -> None:
        self._move_focus(1)

    def action_focus_previous_action(self) -> None:
        self._move_focus(-1)

    def _move_focus(self, delta: int) -> None:
        """Hand focus to a neighbouring action, else the screen tab order."""
        parent = self.parent
        if isinstance(parent, TranscriptView) and parent.focus_neighbour(self, delta):
            return
        if delta > 0:
            self.screen.focus_next()
        else:
            self.screen.focus_previous()

    def on_click(self, event) -> None:  # type: ignore[no-untyped-def]
        """A URL under the pointer wins over the row's expand/collapse.

        These rows carry prose that can hold a link (a peer message, a wake's
        note), and the two gestures land on the same widget. The link is
        checked FIRST and the ordering is deliberate: activation is available
        on the whole row — every cell that is not a URL, plus the keyboard,
        which is how the row is reached without a mouse at all — whereas the
        URL is reachable only on the handful of cells it was painted on. The
        specific target beats the general one, and neither becomes
        unreachable.

        On a link this only RETURNS: Textual's MRO walk delivers the same
        click to :meth:`TranscriptBlock.on_click` next, which opens it. A
        ``super()`` call here opened the URL twice (see that method).
        """
        if self.link_at(event.x, event.y) is not None:
            return
        if self.activate():
            event.stop()

    def on_key(self, event) -> None:  # type: ignore[no-untyped-def]
        """Typing on a focused row goes to the COMPOSER, not into the void.

        The row is a focus stop so the keyboard can reach the expander — but
        it is not somewhere to type, and a transcript that silently swallows
        a sentence is a worse trap than one that could never be focused. The
        app has exactly one text input, so any printable key is unambiguous:
        hand it the focus and re-post the keystroke there, and the user never
        has to discover that a row had focus at all.

        This runs BEFORE :attr:`BINDINGS` — Textual dispatches the focused
        widget's message handlers first and only then resolves its bindings —
        so the row's own keys are excluded by hand. That is not a formality:
        Space is a printable character, and without the exclusion it typed a
        space into the composer instead of expanding the row the user was
        standing on.

        A FRESH ``Key`` is posted rather than the original: the event that
        reached this handler is already part-way through Textual's dispatch
        (bubbling, default-handling flags) and re-delivering it would be
        re-entering a lifecycle it has half finished.
        """
        if event.key in self._bound_keys() or not event.is_printable:
            return
        composer = self._composer()
        if composer is None:
            return
        composer.focus()
        composer.post_message(Key(event.key, event.character))
        event.stop()
        event.prevent_default()

    def on_enter(self, event) -> None:  # type: ignore[no-untyped-def]
        self._set_hovered(True)

    def on_leave(self, event) -> None:  # type: ignore[no-untyped-def]
        self._set_hovered(False)

    def on_focus(self, event) -> None:  # type: ignore[no-untyped-def]
        self._set_focused(True)

    def on_blur(self, event) -> None:  # type: ignore[no-untyped-def]
        self._set_focused(False)

    def _set_hovered(self, hovered: bool) -> None:
        """Repaint only when pointer state changes visible affordance text."""
        if hovered == self._hovered or not self.can_expand():
            self._hovered = hovered
            return
        self._hovered = hovered
        if not self._focused:
            self._refresh_row()

    def _set_focused(self, focused: bool) -> None:
        if focused == self._focused:
            return
        had_feedback = self._has_activation_feedback()
        self._focused = focused
        if not focused:
            self._clear_activation_feedback()
        if self.can_expand() or had_feedback:
            self._refresh_row()


#: The receipt a prompt carries while its message is QUEUED FOR A RUNTIME THAT
#: DOES NOT EXIST YET: the draining runtime spooled it rather than running it
#: (``serving.ServingSessionHandle.prompt``), and the successor runs it when it
#: boots — which may be minutes or hours later.
#:
#: ON THE ROW, NOT IN A NOTICE, and that is the deliberation rather than a
#: preference: the queued state is a property of THIS MESSAGE, it has to END
#: when the message runs, and a transcript-level row cannot do either (design
#: round 1, D2/D3 — the receipt row can be taken down with its own message;
#: a notice below it can only accumulate, one identical line per send, which is
#: D4 and U3 measured). It wears the receipt ink the image receipt beside it
#: already wears, because the app is talking here too.
#:
#: THE ESC CLAUSE IS AN OFFER THE RECALL CAN REFUSE, and the refusal has its own
#: honest sentence (``RECALL_MISSED_NOTICE``): once the successor has drained
#: the spool the message is out of reach, and the row saying otherwise for that
#: brief window is why the press has to answer with the truth rather than
#: silence.
#: Resolved through the i18n runtime (T3, RFC §3.1): the marker strings are the
#: en catalogue's ``tui.transcript.queued.*`` values — the leading middle dot and
#: every word — so a wave moves them like every other extracted area.
_raw_t = tr("tui.transcript")
_record_t = tr_record("tui.transcript")
#: The tool fold's own copy (bar names, the tally, the sub-group count). Its OWN
#: namespace, so a slice that adds a bar word cannot move ``tui.transcript``'s
#: audited English hash and put seven locales' ledger rows out of date.
_fold_t = tr("tui.transcript_fold")
_fork_t = display_tr("relay.fork_point")
_t = display_tr("tui.transcript", technical_params=("pid",), technical_literals=("esc",))
#: The inbound Team Bridge card's body copy (``tui.bridge_card``). ``m`` is the
#: literal show-more key, kept an LTR island in every locale.
# ``name`` (a transfer notice's ``inbox.<hex>`` handle) is a technical token:
# an LTR island in RTL locales, never translated.
_bt = display_tr("tui.bridge_card", technical_params=("name", "account"), technical_literals=("m",))
#: The same copy UNPROJECTED, with its source locale, for sentences that are
#: wrapped before their bidi isolates are added (``wrapped_display_rows``): a
#: wrap over projected text can cut an island in two.
_bt_record = tr_record("tui.bridge_card")

# Raw constants are layout inputs. Projection happens after each marker line is
# wrapped, so a narrow frame can never cut through an isolate.
QUEUED_ROW_TEXT = _raw_t(tui_transcript.queued_newest())
#: The same state WITHOUT the offer, for every queued message but the newest.
#: Only the newest is recallable (``app._withdraw_queued_prompt`` lifts one at a
#: time, the sibling steer channel's rule), so a second marked row advertising
#: the same key promises a recall that press will decline — measured: two rows
#: offering, one honouring (UX round 2, U4).
QUEUED_ROW_TEXT_OLDER = _raw_t(tui_transcript.queued_older())
#: Where QUEUED_ROW_TEXT actually came from. An English fallback under an Urdu
#: preference must stay byte-identical — its leading `·` belongs at the LEFT
#: edge, while an RTL paragraph resolves it to the right (M-2).
_QUEUED_SOURCE: str = _record_t(tui_transcript.queued_newest()).source_locale or "en"


def _reload_copy() -> None:
    """Remove old-locale isolates from import-time rows on every live switch."""
    global QUEUED_ROW_TEXT, QUEUED_ROW_TEXT_OLDER, _QUEUED_SOURCE
    QUEUED_ROW_TEXT = _raw_t(tui_transcript.queued_newest())
    QUEUED_ROW_TEXT_OLDER = _raw_t(tui_transcript.queued_older())
    _QUEUED_SOURCE = _record_t(tui_transcript.queued_newest()).source_locale or "en"


register_refresh(_reload_copy)


class UserBlock(TranscriptBlock):
    """One user prompt behind a full-height rule in the gutter column.

    Reported from the field: "have user messages have a more obvious
    delineation […] consider that they will often be multi-line with
    paragraphs". The old treatment was a ``❯`` on the FIRST row only, so a
    three-paragraph prompt read as three assistant paragraphs the moment it
    wrapped — measured at 60 columns, even the opening paragraph lost its
    marker on its second row.

    The four decisions this block turns on, and why:

    **The rule runs down EVERY row**, wrapped continuations and the blank rows
    between paragraphs included. A marker that appears once marks a LINE; a
    marker on every row marks a BLOCK, and the block is what the reader is
    trying to find when scrolling back. The blank paragraph rows are the case
    that decides it: skip them and the rule breaks into segments, which is the
    same "three separate things" failure in a new costume.

    The strongest case for this is not prose but a PASTED SNIPPET, which is why
    the indentation is kept verbatim (see :meth:`_rows`). The rule sits OUTSIDE
    the text field — column 0-1, in a different ink — so the field has exactly
    one origin, at column 2, and every indent level measures from it. Without
    the bar, ``def f():`` two cells right of the assistant's column 0 is
    ambiguous: the reader cannot tell the app's indent from the paste's. With
    it, the bar says where the content field starts and the ladder inside is
    unmistakably the author's. A rule at column 2 with prose at 4, or prose left
    at 0, would have made the two systems share an origin and collide.

    **The prompt carries NO background.** Elevation-as-a-background-step is
    already spent, in full, on the tool ledger — every tool row is a filled
    slab, and that fill CARRIES the outcome. A second slab kind on the same
    surface makes the transcript a stack of cards and demotes the one element
    whose fill means something.

    A ``tint-user`` ground shipped briefly against that argument, on the
    grounds that a solved CHROMA cast is not an elevation step and so does not
    add a second slab KIND. The measurement held up — the cast moved mean
    ΔL* 0.39 where the ledger's fill moves 3.52 — and the frame still lost:
    a tinted band behind every prompt read as a slab regardless of the axis it
    was built on, and competed with the ledger for the same glance. Removed on
    review. The gutter bar already marks a prompt on every wrapped row and the
    adaptive ``.gap-above`` rule already brackets it; the ground was a third
    cue for something two were carrying.

    **The rule is ``dim``, not the accent**, and it does not need a hue to
    carry. What makes it read is EXTENT: it is the only CONTINUOUS multi-row
    column in the transcript. The gutter is not exclusive — ``ToolCard`` leads
    at column 0 too, and rightly, because that cell is the per-tool identity
    glyph and the ledger's leftmost scanning aid (measured at 80 columns: tool
    row lead 0, prompt lead 0, notice and working line lead
    :data:`SPINE_INDENT`). But a bar spanning every row of a block and a single
    glyph marking a single row are not confusable marks; they differ in shape,
    in ink, and in the whole structure of the row. Exclusivity was never what
    the design rested on.

    The accent is ruled out on its own budget: it is spent on exactly five
    sites (enumerated in ``local_operator.tcss``) and means "a turn is live", so
    a green column beside every prompt would be the largest accent surface in
    the app and would mean nothing. That argument stands and is why the rule is
    not the accent — but it was over-applied to mean the rule could carry no
    hue at all, and ``dim`` is the sheet's own SEPARATOR ink: the same grey as
    a list bullet and a settled tool row's command. The one element a reader
    scrolls back to find was drawn in the ink used for everything incidental.

    The rule is ``signal`` — the REFERENCE hue, "links, file paths", the things
    you go back and look at. A prompt is the reference case. It is spent on the
    RULE alone, which is the only CONTINUOUS multi-row column in the transcript
    and therefore the cheapest place a hue can go: one half-cell per row, no
    area, nothing tinted. ``▌`` (LEFT HALF BLOCK) buys the weight back through
    the GLYPH — half a cell of solid ink, where ``│`` would draw the left edge
    of a box the minimalism contract forbids. Held to the 3:1 floor a graphical
    object answers to, ``signal`` clears it in all 54 themes (worst 4.27:1,
    ``everforest-light``); ``dim``'s own 4.55:1 dark / 3.77:1 paper is what it
    replaces.

    **Spacing is unchanged.** :attr:`SPACING_LEAD` already opens a row above
    every prompt and the block below is always a different
    :attr:`SPACING_KIND`, so the existing adaptive rule brackets the rule with
    one row of GROUND on each side — which is precisely what keeps it reading
    as a sidebar rather than as a card with padding.
    """

    #: A prompt starts a turn — always give it air, whatever came before.
    SPACING_KIND = "user"
    SPACING_LEAD = True

    #: The gutter glyph and the cells it claims. The width is exactly
    #: :data:`SPINE_INDENT` so the prose lands in the same text column the old
    #: ``❯ `` prefix put it in and no other block moves.
    RULE = "▌"
    RULE_COLS = SPINE_INDENT
    #: Semantic ink for the rule and for the prose beside it. Named rather than
    #: inlined so the two candidate weights could be rendered and COMPARED at
    #: 120 and 60 columns instead of argued about; see the class docstring for
    #: why the answer is not the accent.
    #:
    #: The rule is ``signal``, not ``dim``. A prompt had no colour of its own
    #: anywhere: the bar was the transcript's separator ink, the same grey as
    #: a list bullet and a settled tool row's command, so the one element a
    #: reader scrolls back to FIND was drawn in the ink used for everything
    #: incidental. ``signal`` is the ramp's REFERENCE hue — "links, file
    #: paths", the things you go back and look at — and a prompt is the
    #: reference case: what you asked, which is what a scroll-back is for.
    #:
    #: On the RULE, not on the prose or a ground. The bar is the only
    #: CONTINUOUS multi-row column in the transcript, so it is the cheapest
    #: place to spend a hue — one half-cell per row, no area. ``TEXT_TOKEN``
    #: stays ``fg`` because a prompt is body text and must not be tinted, and
    #: a background was tried and removed (see the class docstring): a fill
    #: behind every prompt competed with the ledger, which is the one surface
    #: whose fill carries meaning.
    #:
    #: Measured as a graphical object (the 3:1 non-text floor, which is what
    #: a solid block glyph is held to): ``signal`` clears it in all 54 themes,
    #: worst case 4.27:1 on ``everforest-light``.
    RULE_TOKEN = "signal"
    TEXT_TOKEN = "fg"

    #: Narrowest body the text is wrapped into. Below ``RULE_COLS + MIN_BODY``
    #: — a 10-column terminal — rows are built wider than the frame and Rich
    #: CLIPS them with an ellipsis (``overflow="ellipsis"`` in :meth:`_build`).
    #: That is the deliberate trade: wrapping into the two or three cells left
    #: over turns a sentence into a column of single characters, and dropping
    #: the rule to buy them back loses the delineation exactly where the frame
    #: is most crowded and the reader needs it most.
    MIN_BODY = 8

    def __init__(
        self,
        text: str,
        attachments: int = 0,
        *,
        fold_width: int = 0,
        queued: bool = False,
        queued_offer: bool = True,
    ) -> None:
        """``fold_width`` is the width this prompt is about to be given.

        This block wraps in ``__init__``, so unlike a streaming row there is no
        later authoring pass a caller could hint after: either the width is
        known HERE or the rows are authored at the 80-column fallback and pin
        that fold as their height until the first layout's resize lands — the
        narrow-then-wide flash on a page mounted above the viewport, which is
        the one place the reader is looking when a page arrives. Supplied by a
        builder that knows the destination (`session_presentation`'s replay
        fold, `entry_block` on the subagent page); zero keeps the fallback.
        """
        super().__init__()
        self.add_class("user-block")
        self._text = text
        self._fork_point = False
        #: How many images went WITH this prompt. Counted, not held: the block
        #: renders a receipt, and keeping the base64 alive per row would hold
        #: the whole conversation's screenshots in the widget tree.
        self._attachments = attachments
        #: Whether this prompt's message is on a draining runtime's spool — the
        #: state that starts it is the spool receipt at submit, and the state
        #: that ends it is the message's own announcement from the successor
        #: (:meth:`set_queued`, and ``app.on_user_message_start``).
        self._queued = queued
        #: Whether that marker carries the recall offer (`esc takes it back`).
        #: Only the NEWEST queued message does; see `QUEUED_ROW_TEXT_OLDER`.
        self._queued_offer = queued_offer
        #: Rendered index of the receipt row, or None when there is none. Set
        #: by `_build` at the width it actually wrapped at, so `copy_row_is_chrome`
        #: never has to re-derive it and cannot disagree with the frame.
        self._receipt_rows: set[int] = set()
        #: The width `_build` last authored the rows at; `on_resize` compares
        #: against it so a height-only resize does not re-wrap a prompt.
        self._built_width: int = -1
        # BEFORE `_build`: a hint supplied after the rows exist is a width
        # nothing will read (the ladder is only consulted while authoring).
        self.set_fold_hint(fold_width)
        self.set_content(self._build())
        self.finalize()

    def copy_gutter(self, index: int) -> int:
        """The rule's columns, on EVERY row — that is what makes it a rule.

        :meth:`_build` prefixes ``RULE_COLS`` cells of gutter to every row it
        authors, blank paragraph rows included, so the count is uniform and
        needs no row bookkeeping. Without this a copied prompt pastes as
        ``▌ summarise the ingest path``, and a copied pasted-in snippet — the
        case the whole treatment was designed for — pastes with a ``▌`` welded
        to the front of every line.
        """
        return self.RULE_COLS

    def copy_row_is_chrome(self, index: int) -> bool:
        """The attachment receipt is the app talking, not the user.

        It is the last row when present, and it says something the user did not
        write, so a drag over the prompt must not paste ``↑ 1 image attached``
        into whatever they were quoting it into (design round 16, D3). The
        prompt's own text, ``[Image #N]`` markers included, copies as typed.

        Read from the index ``_build`` recorded rather than recomputed here: it
        is the same wrap at the same width by construction, where a second
        computation could disagree with the frame after a resize.
        """
        # The divider belongs to this prompt for paging, but never to a
        # selection. Receipt indices count only the rows authored by _rows.
        if self._fork_point:
            if index == 0:
                return True
            index -= 1
        return index in self._receipt_rows

    def text(self) -> str:
        """The prompt as submitted, newlines and indentation intact."""
        return self._text

    def on_resize(self, event: object) -> None:
        """Re-wrap at the new width, then re-ask the spacing question.

        Same discipline as :class:`NoticeBlock`: this block wraps ITSELF (Rich's
        own fold would return the continuation rows to column 0 and eat the
        rule), so a width change is a content change. It is also a HEIGHT
        change, and adaptive spacing gaps a multi-row block where it packs
        single-row ones — one prompt is one row at 120 columns and four at 60.

        The height change feeds back: rebuilding at a new width changes the row
        count, which is itself a resize, so one drag step costs TWO builds
        (measured: a 400-word prompt dragged 120→60 rebuilds at 56 cells twice,
        then settles — the second pass produces the same rows, so it converges
        rather than oscillating). A HEIGHT-only terminal resize costs none: the
        block's width is unchanged, so it is never sent a resize at all.

        Guarded on the WIDTH, the same short-circuit `AssistantBlock.on_resize`
        and `ToolCard.on_resize` document at length, and this block needs it for
        one more case than they do: a page mounted above the viewport is
        authored at its destination width (see `UserBlock.__init__`), so the
        mount's own 0→W resize — which every pinned height raises — now
        reproduces rows it has already been given. Measured for one page:
        `UserBlock` authored 18 times before the ladder fix, 12 after it, and 6
        with this guard, i.e. the guard removes the last build per block per
        mount. Safe because the rows are a pure function of the text, the
        attachment count and the width, all three fixed at construction — a
        prompt whose body changed is a new block — and `retheme` rebuilds
        directly without consulting this. The gap re-ask stays OUTSIDE the
        guard (it answers a spacing question the width did not settle), which is
        why this delegates to :meth:`refit_width` rather than inlining: the
        container's lane walk has to reach the SAME rebuild and the SAME
        unconditional re-ask, or a prompt re-wrapped by one trigger and not the
        other lands a row off its neighbours.
        """
        self.refit_width(self.fold_width(80))

    def refit_width(self, width: int) -> None:
        """Re-wrap the prompt if ``width`` is not the width it holds.

        ``width`` is either the lane the container published
        (:meth:`TranscriptView._refit_authored_blocks`) or the width this
        block's own layout pass reported. It is used as the REBUILD width, not
        merely as the trigger, so a rebuild cannot land on a third number: the
        rows are a pure function of the prompt, the attachment count and this
        width, which is what makes the guard sound ("the same rows" is exactly
        what a matching width means) and what keeps a prompt re-fitted by the
        lane walk identical to one re-fitted by its own ``Resize``.
        """
        lane = width if width > 0 else self.fold_width(80)
        was_finalized = self._finalized
        self._finalized = False
        try:
            if lane != self._built_width:
                self.set_content(self._build(lane))
        finally:
            self._finalized = was_finalized
        parent = self.parent
        if isinstance(parent, TranscriptView):
            parent.refresh_gap_around(self)

    def _rows(self, body: int) -> list[str]:
        """The prompt's text rows at ``body`` cells, gutter not yet applied.

        Paragraphs are preserved as authored: the text is split on newlines
        first and each paragraph wrapped independently, so a blank line in the
        prompt stays a blank row here — which is what keeps the rule continuous
        across a paragraph break instead of segmenting it.

        Blank rows are trimmed at the ENDS, though, because a blank row is only
        meaningful BETWEEN paragraphs: at the edge it separates content from
        nothing, and paints a stub of rule beside no text. Every caller in
        ``app.py`` strips its text today, so this is not reachable from the
        product — it is here because the block owns its own rendering and a
        future caller should not be able to produce a dangling bar. At least one
        row always survives, so an empty prompt is still a block with a height.
        """
        rows: list[str] = []
        # Rebuilt with the rows: the index set is a function of THIS wrap, and a
        # stale one would mute the wrong row after a resize.
        self._receipt_rows = set()
        for paragraph in self._text.split("\n"):
            # Leading spaces are lifted out before wrapping and put back on
            # every row. `wrap_cells` splits on " " and rebuilds with a single
            # separator, which preserves an INTERIOR run of spaces (the empty
            # words re-add their separator once `current` is truthy) and drops a
            # LEADING one (`current` is still "" and falsy through every empty
            # word). Rich preserved it before this block started wrapping
            # itself, so a pasted code snippet used to keep its shape and then
            # came out flush left, one line at a time — the exact multi-line
            # case the delineation exists for. Fixed here, not in `wrap_cells`:
            # that helper also lays out notices and tool rows, which have no
            # authored indentation to keep.
            stripped = paragraph.lstrip(" ")
            indent = " " * min(len(paragraph) - len(stripped), max(body - 1, 0))
            room = max(body - len(indent), 1)
            rows.extend(indent + row if row else "" for row in wrap_cells(stripped, room))
        while len(rows) > 1 and not rows[0]:
            rows.pop(0)
        while len(rows) > 1 and not rows[-1]:
            rows.pop()
        if self._attachments:
            # A RECEIPT, not a repeat of the marker. `[Image #1, 1568x200]` is
            # already in the text above — the user pasted it — but that is just
            # characters they could equally have typed. This row is the app
            # saying the bytes were actually attached and sent, which is the one
            # thing the marker cannot tell them and the whole reason a paste
            # that silently attached nothing went unnoticed for so long.
            # ICU plural from the catalogue (T3): en renders '1 image' /
            # '3 images' byte for byte; a wave changes the categories, not
            # this call site.
            rows.append(_t(tui_transcript.attach_receipt(count=self._attachments)))
            self._receipt_rows.add(len(rows) - 1)
        if self._queued:
            # MARKED, and not only stated below it: measured, this row was
            # painted identically to a delivered one — same spine, same body ink
            # — so the only thing separating "queued" from "sent" was prose two
            # rows away and scrolling out of reach (design round 1, D3).
            #
            # WRAPPED LIKE THE PROSE, not appended raw. The image receipt above
            # is short enough for the narrowest body this block supports; this
            # sentence is not (49 cells against a 31-cell body at 40 columns),
            # and appending it raw clipped it mid-clause with no ellipsis — the
            # clause lost first being the affordance itself ("esc takes it
            # back"), which is the one part of the row that is not decoration
            # (design round 2, D6). `wrap_cells` is what the notice tier and the
            # prompt prose already use.
            marker = QUEUED_ROW_TEXT if self._queued_offer else QUEUED_ROW_TEXT_OLDER
            # The leading `·` is app chrome, not translated prose. Prefixing it
            # to the projected run put it INSIDE the RLI, where an RTL paragraph
            # resolves a left-edge marker to the right edge — the fallback
            # contract this row already honours when there is no translation.
            dot = "· " if marker.startswith("· ") else ""
            text = marker[len(dot) :] if dot else marker
            mark = wrap_cells(text, max(body - len(dot), 1))
            if len(mark) > 1:
                # Only the FIRST line pays for the dot; the tail keeps the row.
                mark = [mark[0], *wrap_cells(" ".join(mark[1:]), max(body, 1))]
            start = len(rows)
            for index, line in enumerate(mark):
                painted = localized_display(
                    line, source_locale=_QUEUED_SOURCE, technical_literals=("esc",)
                ).plain
                rows.append(f"{dot}{painted}" if index == 0 and dot else painted)
            # EVERY row the marker wrapped onto is receipt ink, not just its
            # last: the receipt token means "the app is talking here", and a
            # control row painted half in the prompt's own colour reads as
            # something the user wrote.
            self._receipt_rows.update(range(start, len(rows)))
        return rows

    def set_queued(self, queued: bool, *, offer: bool = True) -> None:
        """Mark or unmark this prompt as queued for the next runtime.

        The END of the state is the whole reason the marker lives on the row:
        the successor announces the message under the id this surface sent — or,
        on the handover's normal arm, the durable transcript shows it — and that
        is what takes the marker down, so the row stops asserting a state the
        message is no longer in (design round 1, D2; UX round 2, U2).

        ``offer`` decides whether the marker carries the recall key. The app
        re-badges the older rows when one is queued or recalled, so exactly one
        row advertises a press that lifts one message (UX round 2, U4).

        A no-op when both flags are already what was asked, so the settlement
        paths can call it unconditionally.
        """
        if queued == self._queued and offer == self._queued_offer:
            return
        self._queued = queued
        self._queued_offer = offer
        self._refresh_chrome()

    def mark_fork_point(self) -> None:
        """The journal can confirm a live send after its optimistic paint."""
        if not self._fork_point:
            self._fork_point = True
            self._refresh_chrome()

    def _refresh_chrome(self) -> None:
        was_finalized = self._finalized
        self._finalized = False
        try:
            self.set_content(self._build(self._built_width if self._built_width > 0 else None))
        finally:
            self._finalized = was_finalized
        parent = self.parent
        if isinstance(parent, TranscriptView):
            parent.refresh_gap_around(self)

    def retheme(self) -> None:
        """Re-ink rule, prose and receipt from the current ramp."""
        was_finalized = self._finalized
        self._finalized = False
        try:
            self.set_content(self._build(), layout=False)
        finally:
            self._finalized = was_finalized

    def _build(self, width: int | None = None) -> RenderableType:
        """The prompt, every row prefixed by the gutter rule.

        The height is PINNED to the row count rather than left to ``auto``, the
        same trade ``ToolCard`` and the command picker already make and for a
        sharper version of the same reason. Under ``auto`` the layout engine
        MEASURES this widget, and its measurement is cached on
        ``Widget._content_height_cache`` keyed on the WIDTH ALONE, which
        ``Static.update`` never clears. The block is built before it is laid
        out, so the first measurement is taken of the 80-column fallback build
        folded to fit the real width — inflated — and the correct rebuild that
        arrives with the resize then paints fewer rows into the reserved space.
        Reported from the subagent page: a three-paragraph prompt reserved 10
        rows and painted 8, leaving a two-row hole mid-transcript, and it
        survived clearing the cache because nothing re-ran layout afterwards.
        A block that authors its own rows KNOWS its height; measuring it is the
        bug. Writing the style is itself a layout refresh, so the correction
        lands on the next pass.

        ``width`` is the lane a caller has already published
        (:meth:`refit_width`), and it is used verbatim when it is a real width —
        the same precedence :meth:`fit_width` gives a container's number, kept
        here as well so the rows a rebuild authors and the ``_built_width`` its
        guard records can never be two different measurements. ``None`` keeps
        the ladder, which is what construction and :meth:`retheme` want.
        """
        rule_style = Style(color=theme_mod.semantic_color(self.RULE_TOKEN))
        text_style = Style(color=theme_mod.semantic_color(self.TEXT_TOKEN))
        # The LADDER, not `size.width or 80`: before this block has a size the
        # ladder can still answer with the width it is about to be given (its
        # parent's content region, or the hint a builder supplied). Reading the
        # size alone is what made a detached prompt unable to receive one.
        lane = width if width is not None and width > 0 else self.fold_width(80)
        body = max(lane - self.RULE_COLS, self.MIN_BODY)
        self._built_width = lane
        gutter = self.RULE + " " * (self.RULE_COLS - cell_len(self.RULE))
        rows = self._rows(body)
        self._set_authored_height(len(rows) + int(self._fork_point))
        # The receipt is the app talking, so it wears the app's receipt ink -
        # the same `muted` the notice tier uses - not the prose ink of the
        # prompt it sits inside. In the user's own colour it read as a second
        # sentence they had written, which made its exclusion from a copy look
        # like a bug rather than a rule: the drag lit three rows and the toast
        # said two (design round 17, D5).
        receipt_style = Style(color=theme_mod.semantic_color("muted"))
        line = Text(no_wrap=True, overflow="ellipsis")
        if self._fork_point:
            label = Text(_fork_t(relay_fork_point.label()), style=receipt_style)
            label.truncate(lane, overflow="ellipsis")
            balance_display_line(label)
            if label.cell_len + 2 <= lane:
                label.pad(1)
            room = lane - label.cell_len
            rule = Style(color=theme_mod.semantic_color("dim"))
            line.append("─" * (room // 2), style=rule)
            line.append(label)
            line.append("─" * (room - room // 2), style=rule)
            line.append("\n")
        for index, row in enumerate(rows):
            if index:
                line.append("\n")
            line.append(gutter, style=rule_style)
            if row:
                line.append(row, style=receipt_style if index in self._receipt_rows else text_style)
        return line


#: The notice kinds, by ROLE rather than by volume. A typed alias, not a bare
#: ``str``, because the old signature let a wrong kind through silently: the app
#: passed ``"success"`` after a login and ``_KIND_TOKENS.get(kind, "dim")``
#: rendered it byte-identically to a nonsense kind, while the theme carried an
#: unused `success` green. A `Literal` makes that a type error at the call site.
NoticeKind = Literal["info", "note", "success", "warning", "error"]

#: Notice kind glyphs (D14): structure from symbols, not prefixes.
NOTICE_GLYPHS: dict[str, str] = {
    "info": "·",
    # Same glyph as `info` on purpose: `note` is the same KIND of statement (a
    # receipt), one weight up. A second symbol would claim a distinction of
    # meaning where the only difference is how much it wants reading.
    "note": "·",
    "success": "✓",
    "warning": "!",
    "error": "✗",
}


class NoticeBlock(TranscriptBlock):
    """One notice line: glyph + text, tinted by kind (D14), on the spine."""

    SPACING_KIND = "notice"

    #: Set by the app on an MCP failure notice: ``(server name, failure text,
    #: column)``. The text is FITTED to a column when it is composed, so the
    #: signpost ladder has to be re-run if the terminal later gives the block a
    #: different one (``OperatorApp._refit_mcp_failure_notices``).
    #:
    #: It lives ON the block rather than in a side table keyed by the widget,
    #: because a table loses rows: the app's boot sync runs BETWEEN two notices
    #: being appended, and at that moment the first is created but not yet
    #: MOUNTED, so an ``is_mounted`` sweep of that table pruned a live row and the
    #: notice silently stopped tracking its column (measured at boot with two
    #: failures; design round 2, D2-1). Every other notice leaves it ``None``.
    mcp_failure_fit: tuple[str, str, int] | None = None

    #: True while this row states a fact about the PREVIOUS runtime rather than
    #: the live one: a failure projected out of the session's durable checkpoint
    #: on a cold open, or out of an owner's last round on a viewer.
    #:
    #: It exists because the row outlives the moment it describes. The same
    #: server can recover before the reader's next breath, and a present-tense
    #: "MCP <x> failed" that nothing retracts is a standing contradiction of the
    #: healthy toast beside it (QA round 1, Q2, measured on the real fixture: a
    #: green "MCP ready: 12 servers" above nine red "failed" rows). Labelling it
    #: as history makes it a true statement that no later state can contradict,
    #: and it is what tells ``_report_mcp_startup`` to RESTATE this row in place
    #: (never append beside it) once a live outcome confirms the same failure.
    mcp_failure_history: bool = False

    #: The busy-send delivery mode this row was appended for (``steer``,
    #: ``queue`` or ``both``), or ``None`` for every other notice.
    #:
    #: It lives ON the block for the reason ``mcp_failure_fit`` does: the row
    #: outlives the event that created it and is restated later from a
    #: different code path (``_refresh_busy_receipts``), so the mode has to
    #: travel with the widget — through the presentation swap included — rather
    #: than sit in a side table an unmounted-but-live row would be pruned from.
    #: A steer waiting beside a queue/both row is what makes that row restate
    #: to the joined wording, and the mode is how the refresh tells them apart.
    busy_mode: str | None = None

    #: Five tiers. ``info`` is `dim` — the quietest ink in the app, a step below a
    #: settled tool summary — which is right for a receipt nobody needs to read
    #: and wrong for one that answers a question the user is actively asking
    #: ("did my text just get thrown away?"). ``note`` is that middle weight:
    #: readable at a glance, not an alarm. Reaching for `warning` instead is what
    #: inverted the frame's colour budget, putting routine receipts in the
    #: loudest ink in the palette.
    #:
    #: Choose by ROLE, which is what makes the choice repeatable: ``info`` for a
    #: receipt nobody has to read, ``note`` for the answer to something the user
    #: just did, ``success`` for a completed action worth confirming, ``warning``
    #: for a state they must act on or know about, ``error`` for a failure.
    _KIND_TOKENS: ClassVar[dict[NoticeKind, str]] = {
        "info": "dim",
        "note": "muted",
        # NOT the theme's green. `success` #57c785 is already spent two rows up
        # on a diff's added lines, and the composer's caret carries the accent
        # #38c96a five cells below that — three greens on one surface, two of
        # them 5 dE2000 apart, none of them meaning what the others mean. The
        # completed action is carried by the ✓ GLYPH and the brightest plain ink,
        # which is the same trade the band already made when it moved its healthy
        # rung off this colour.
        "success": "fg",
        "warning": "warning",
        "error": "danger",
    }

    def __init__(
        self,
        text: str,
        kind: NoticeKind = "info",
        *,
        fold_width: int = 0,
        accent: str = "",
        wrap_atoms: tuple[str, ...] = (),
        display_rows: Callable[[str, int], list[str] | None] | None = None,
    ) -> None:
        """``fold_width``: the width this notice is about to be given.

        ``accent``: one literal token (a slash command) drawn in the inline-code
        ink (`signal`, `markdown.code`'s token) so the ONE actionable word in a
        muted sentence is findable (#3945 design round 1, D6). Only whole
        occurrences inside a row are accented; a token the fold splits across
        two rows stays plain rather than half-coloured.

        Same reason ``UserBlock.__init__`` documents at length — a notice wraps
        itself in ``_build``, so the hint has to be set before the rows exist or
        the wrap is authored at the fallback and the height pin measures it.
        The boot-column notice is the one place a wrong fold is not merely a
        flash: the app hands it the card's width, and a build folded for the
        terminal wraps again inside it.
        """
        super().__init__()
        self.add_class("notice-block")
        self._text = text
        self._accent = accent
        # Layout only: raw text remains the copy/dedup authority, not metadata.
        self._wrap_atoms = wrap_atoms
        self._display_rows = display_rows
        self.notice_kind = kind
        self._token = self._KIND_TOKENS.get(kind, "dim")
        self._glyph = NOTICE_GLYPHS.get(kind, "·")
        #: The width `_build` last authored the rows at; `on_resize` compares
        #: against it so a height-only resize does not re-wrap the notice.
        self._built_width: int = -1
        self.set_fold_hint(fold_width)
        self.set_content(self._build())
        self.finalize()

    def text(self) -> str:
        """The notice as printed, for callers that must recognise their own
        row (the Esc-recall retires its decline row by content). The parallel
        of :meth:`UserBlock.text`: cross-module readers compare against this,
        not against ``_text``."""
        return self._text

    def restate(self, text: str, kind: NoticeKind, *, accent: str | None = None) -> None:
        """Replace what this notice SAYS, after it was already finalized.

        The one notice that outlives its own truth is a PENDING one. A waiting
        receipt is a promise about the future, and when the future arrives the
        row goes on promising it: a user who queued a
        message during a turn was left reading `queued` for the rest of the
        session, with the agent's eventual reply as the only evidence it had
        ever been delivered. Reported from the field as exactly that.

        A second notice underneath was the alternative and is worse: it spends a
        row to correct a row, and the stale claim stays on screen above its own
        retraction. Updating in place means the transcript holds one statement
        that became true, which is what actually happened.

        Deliberately narrow. Blocks here are immutable once finalized — the
        container's whole scroll and spacing accounting assumes it — so this
        does NOT unfreeze the block for general editing: it re-runs the same
        build with new text, re-measures, and re-freezes, the same three steps
        :meth:`on_resize` already takes for a re-wrap. Callers must hold their
        own reference to the block they are settling; nothing here looks one up.
        """
        self._text = text
        if accent is not None:
            self._accent = accent
        self.notice_kind = kind
        self._token = self._KIND_TOKENS.get(kind, "dim")
        self._glyph = NOTICE_GLYPHS.get(kind, "·")
        was_finalized = self._finalized
        self._finalized = False
        try:
            self.set_content(self._build())
        finally:
            self._finalized = was_finalized
        # The row count can change with the words (one line at 90 columns, two
        # at 40), and the container spaces blocks by height — so the gap around
        # this one is re-asked rather than left describing the old text.
        parent = self.parent
        if isinstance(parent, TranscriptView):
            parent.refresh_gap_around(self)

    # NO ``set_class`` override here, deliberately — see below before adding one.
    #
    # There used to be one: it detected a ``boot-column`` flip and re-ran
    # ``_build``, on the rationale that the class carries the card's WIDTH, so a
    # flip changes the column the text folds at. That rationale died when
    # ``_build`` stopped reading the class (the block is now offset onto the
    # card as a whole, and every row keeps ONE left edge), and the mechanism was
    # measurably doing nothing: ``_build`` reads ``self.size.width`` and nothing
    # else, and the app sets the class one line BEFORE it assigns
    # ``styles.width`` (``OperatorApp._sync_boot_column_width``), so the flip
    # rebuild only ever saw the STALE pre-resize width. Instrumented across
    # 100→80→100→160→86→120 with a wrapping notice: on a down-cross it rebuilt
    # at 75 (the old card width) and Textual's own ``on_resize`` then rebuilt at
    # 96 and 76; on an up-cross it rebuilt at 76 (stale) and ``on_resize`` at
    # 75. ``on_resize`` is what actually re-wraps, in both directions and across
    # the card threshold, because the width lands as a resize.
    #
    # So the flip rebuild was a redundant build at a width nothing draws at,
    # explained by a mechanism that does not happen. It is removed rather than
    # re-documented: a rebuild kept "just in case" is one no test can lose, and
    # the resize path it duplicated is the one with the guards on it
    # (``test_boot_layout.py``'s parametrized column tests).

    #: The kind field: the spine indent plus the glyph and its space. Every row
    #: reserves exactly this — :meth:`_build` writes ``indent + glyph + " "`` on
    #: the first and ``hanging`` (the same width, blank) on the rest, which is
    #: what makes a long notice read as one statement. So the copy gutter is
    #: uniform, and a copied notice is the sentence rather than ``  · `` and it.
    GLYPH_COLS = SPINE_INDENT + 2

    @classmethod
    def body_budget(cls, width: int) -> int:
        """The text-column width a notice wraps at when painted ``width``
        cells wide: the block's own fold (``_build``) minus the hanging
        glyph field. Callers sizing a multi-line notice's content (the
        ``/stop all`` arm listing truncates to this) MUST read the budget
        from here rather than re-deriving it from a parent's size — the
        transcript's one-cell left padding and the fold's own clamp live
        here, and a caller-side approximation misses by exactly that much
        (seen live: the listing's instruction row wrapped and then clipped
        off the block at 80 columns)."""
        # ``_build`` folds at ``max(width - 2, 12)``; the hanging glyph
        # field takes GLYPH_COLS of that, floored at the build's own 8-cell
        # minimum.
        return max(max(width - 2, 12) - cls.GLYPH_COLS, 8)

    def copy_gutter(self, index: int) -> int:
        return self.GLYPH_COLS

    def on_resize(self, event: object) -> None:
        """Re-wrap at the new width (the same discipline as the tool row).

        A re-wrap is a HEIGHT change, so the spacing rule has to be asked again:
        the same notice is one row at 90 columns and three at 40, and adaptive
        spacing gaps a multi-row block where it packs single-row ones.

        Guarded on the WIDTH like ``UserBlock.on_resize``: a notice built at
        the width it is about to be given is re-authored identically by the
        mount's own 0→W resize, and a notice whose text is replaced goes
        through :meth:`restate`, which rebuilds directly. The gap re-ask stays
        outside the guard, for the reason recorded there — which is why this
        delegates to :meth:`refit_width`, the same rebuild the container's lane
        walk reaches, so a notice re-wrapped by one trigger and not the other
        cannot land off its neighbours.
        """
        self.refit_width(self.fold_width(80))

    def authored_width(self, lane: int) -> int:
        """The width this notice authors at, given the lane the container publishes.

        Most notices fill their row, so the lane IS their box and the inherited
        answer is right. A BOOT-COLUMN notice does not: while the boot card is
        up, ``OperatorApp._sync_boot_column_width`` pins its width to the card
        and centres it on the card's column, so its box is the card — 75 cells
        at 100 columns — while the transcript's lane is 96. Handed that lane,
        the walk re-authored the notice 21 cells wider than the box it is
        painted in (measured on the pre-fix head at 100x30: ``built=96
        outer=75``), which is a wrap of content the block thought it had
        already folded: the block's own ``Resize`` then handed it 75, so one
        lane change rebuilt it TWICE and the width finally held was decided by
        whichever trigger landed last (R1, review round 2 / Q-R2-1, QA round
        2 — the row that left the single text column ``_build`` maintains,
        painting at the box's left edge instead of the hanging column).

        The width is read back from the style the app pinned it to rather than
        from a reconciled ``size``/``outer_size``, because the pin is what the
        box is arranged FROM: it is written in the same statement that sets the
        class, so it is already the card the row will be given, where a
        reconciled size can still hold the previous card in the frame the walk
        runs in (measured at 190x36: the walk's frame had ``size=98`` with the
        pin already re-resolved to 100). This is the same read the app itself
        makes of a resolved layout input when it debits the sidebar
        (``_sync_boot_column_width``).

        Answers the lane when the block is not pinned — as a ``1fr`` notice is
        not — so the ordinary notice keeps the container's number verbatim.
        """
        if self.has_class(BOOT_COLUMN_CLASS):
            pinned = self.styles.width
            if pinned is not None and not pinned.is_fraction:
                width = int(pinned.value or 0)
                if width > 0:
                    return width
        return lane

    def refit_width(self, width: int) -> None:
        """Re-wrap the notice if ``width`` is not the width it holds.

        ``width`` is either the width the container published for this block
        (:meth:`TranscriptView._refit_authored_blocks`, through
        :meth:`authored_width`, so a pinned notice is handed its own box rather
        than the lane) or the width this block's own layout pass reported, and
        it is used as the REBUILD width rather than only as the trigger — the
        rows are a pure function of the text and this width, so a rebuild has to
        author at exactly the width the guard compared against. Most notices are
        single-row and unaffected by a lane change; the ones that wrap are the
        ``/stop all`` listings and refusals, and those were reaching
        :meth:`on_resize` — the notification this funnel exists because the
        compositor can drop.
        """
        lane = width if width > 0 else self.fold_width(80)
        was_finalized = self._finalized
        self._finalized = False
        try:
            if lane != self._built_width:
                self.set_content(self._build(lane))
        finally:
            self._finalized = was_finalized
        parent = self.parent
        if isinstance(parent, TranscriptView):
            parent.refresh_gap_around(self)

    def retheme(self) -> None:
        """Re-ink glyph and text: the notice's whole render is `_token`'s hue."""
        was_finalized = self._finalized
        self._finalized = False
        try:
            self.set_content(self._build(), layout=False)
        finally:
            self._finalized = was_finalized

    def _rows(self, body: int) -> list[str]:
        """The notice's text rows at ``body`` cells, glyph field not yet applied.

        Authored newlines are rows, not characters. Handing the whole string to
        ``wrap_cells`` — which splits on ``" "`` only — made every ``\\n`` an
        ordinary character INSIDE a word, so it was measured into that word's
        width and then printed literally mid-row. ``/update``'s
        :func:`~local_operator.update.unknown_refusal` is six authored lines and
        came out as ``s.prefix:``, ``orted upgrades:``, ``px upgrade``,
        ``thon -m pip`` — issue #397. Three to four characters off the front of
        every line the author had indented, because the same helper rebuilds
        rows with a single separator and a LEADING run of spaces is dropped
        (the empty words never re-add their separator while ``current`` is
        still falsy). So the indent is lifted out before wrapping and put back
        on every row the line produces, which is what keeps ``  uv tool upgrade
        local-operator`` reading as one of three offered commands rather than as
        prose.

        This is :meth:`UserBlock._rows`'s discipline, arriving here for the
        reason that comment did not foresee: it fixed the split in the caller on
        the premise that notices "have no authored indentation to keep", and
        ``unknown_refusal`` authors both newlines and indentation. ``wrap_cells``
        itself still must not change — it also lays out tool rows, whose single
        space-joined strings would gain a newline-splitting branch none of them
        can reach.

        An authored break lands on the HANGING indent, exactly like a wrapped
        one. The glyph field is a gutter of fixed width, not a first-row prefix:
        :meth:`copy_gutter` returns :attr:`GLYPH_COLS` for every index, so a row
        that started at column 0 would have four cells of its own text stripped
        off a copy. Returning the author's line to the spine would also put it
        under the glyph rather than under the sentence, which reads as a second
        notice — the same "several statements instead of one" the hanging indent
        exists to prevent. The author's own indent then sits ON TOP of that
        gutter, so relative shape survives while the block stays one column.

        Blank rows are trimmed at the ENDS for the reason the split creates
        them: before this, a leading ``\\n`` was just a character, and now it is
        a row — one that would carry the kind glyph beside no text at all, with
        the sentence it marks on the row below. A trailing one is pinned height
        spent on nothing. Interior blanks stay: there a blank row is the
        paragraph break the author typed. At least one row always survives, so
        an empty notice is still a block with a height.
        """
        # Opt-in paint needs the final body budget on every refit: wrapping
        # pre-isolated text here could leave a directional isolate open on a row.
        if self._display_rows is not None:
            painted = self._display_rows(self._text, body)
            if painted is not None:
                return painted
        rows: list[str] = []
        for line in self._text.split("\n"):
            stripped = line.lstrip(" ")
            indent = " " * min(len(line) - len(stripped), max(body - 1, 0))
            room = max(body - len(indent), 1)
            wrapped = (
                _wrap_notice_atoms(stripped, room, self._wrap_atoms)
                if self._wrap_atoms
                else wrap_cells(stripped, room)
            )
            rows.extend(indent + row if row else "" for row in wrapped)
        while len(rows) > 1 and not rows[0]:
            rows.pop(0)
        while len(rows) > 1 and not rows[-1]:
            rows.pop()
        return rows

    def _build(self, width: int | None = None) -> RenderableType:
        """Glyph + text on the spine, WRAPPED with a hanging indent.

        A notice is the one block whose text can exceed its row and whose author
        cannot know that in advance ("ctrl+c again to exit - resume with: …" grows
        with the session id). Left to Rich's own fold it wrapped to column ZERO —
        the gutter the composer's own ``❯`` lives in — so the app's two loudest
        rows (one keystroke from exit, and a disarmed approval gate) were also the
        two that broke the spine. Wrapping here keeps every continuation row under
        the first character of the text, which is what makes a long notice read as
        one statement instead of as several.

        A ``boot-column`` notice (one under the boot splash, an MCP server that
        failed to connect) wraps exactly the same way. It joins the centred boot
        composition as a BLOCK — the app gives it the card's width and offsets it
        onto the card's column (``OperatorApp._sync_boot_column_width``) — but its
        text keeps this one left edge, so the sentence starts on the composer's
        text column directly below it.

        It used to centre each row on its own width, and that is the one thing
        this method must not do again. The left edge of the ink then became a
        function of the sentence's LENGTH: a stack of three notices at 100 columns
        drew four different left edges (``[16, 17, 24, 31]``), a visible zigzag,
        and a wrapped continuation at 160 columns floated 34 cells right of its
        own first row as a centred orphan. ``welcome.py::_center_blocks`` rejected
        precisely this for the splash above it — "centring each line on its own
        width produced a diamond of four ragged edges" — and block-centres on ONE
        shared left edge instead. A notice is prose, not a centred mass like the
        wordmark or the card's caret, so it gets the same treatment: one column,
        found by the block's offset rather than by each row's own width.

        ``width`` is the lane a caller has already published
        (:meth:`refit_width`) and is used verbatim, so the rows and the
        ``_built_width`` its guard records always describe the same build;
        ``None`` keeps the ladder for construction and :meth:`retheme`.
        """
        style = Style(color=theme_mod.semantic_color(self._token))
        indent = " " * SPINE_INDENT
        hanging = " " * (SPINE_INDENT + 2)
        # The ladder, for the reason `UserBlock._build` records: a detached
        # notice must be able to fold for the destination its builder named.
        # A lane a caller published (`refit_width`) is used verbatim instead, so
        # the rows and the `_built_width` the guard compares cannot be two
        # different measurements.
        lane = width if width is not None and width > 0 else self.fold_width(80)
        body = self.body_budget(lane)
        self._built_width = lane
        rows = self._rows(body)
        # PINNED to the authored row count, for the reason ``UserBlock._build``
        # gives: under ``auto`` the engine measures this block, and the first
        # measurement is taken of the 80-column fallback build folded into the
        # real width — a three-row notice built at 74 cells measures FIVE at
        # the 75-cell boot column, because each authored row is one or two
        # cells too long and folds again. The rebuild that lands with the
        # resize authors three rows, but its refresh does not bump the box
        # model's cache key when the block's layout flag was already raised
        # (a block appended from inside a message handler, where the layout
        # pass runs before the block's own idle check clears the flag), so the
        # stale five-row box is reused: two blank rows under the text, and at
        # 80-100 columns a transcript scrollbar over a two-block ledger. Seen
        # the moment the bare-`/model` notice moved onto ``ModelQueryOpened``.
        # Writing the height is itself a style-key change the cache honours.
        # The same defect reached the startup-cleanup notice by the recheck
        # timer: region 8 rows for 5 of content, and at 80x24 the dead rows
        # scrolled the wordmark off the top (PR #645, design round 3 D11) —
        # ``test_a_timer_delivered_notice_keeps_the_wordmark_in_frame`` pins
        # the timer path so a future un-pin is caught there too.
        self._set_authored_height(len(rows))
        line = Text(no_wrap=True, overflow="ellipsis")
        for index, row in enumerate(rows):
            # First row reserves the glyph column; continuations the hanging one,
            # which is the same width blank — that is what puts every row of one
            # notice on a single text column.
            if index:
                line.append("\n")
                line.append(hanging, style=style)
            else:
                line.append(indent, style=style)
                line.append(f"{self._glyph} ", style=style)
            accent = getattr(self, "_accent", "")
            if accent and accent in row:
                code = Style(color=theme_mod.semantic_color("signal"))
                pieces = row.split(accent)
                for at, piece in enumerate(pieces):
                    if at:
                        line.append(accent, style=code)
                    line.append(piece, style=style)
            else:
                line.append(row, style=style)
        return line


class WakeBlock(ExpandableActionBlock):
    """A scheduled-wake delivery receipt, drawn as a tool-ledger card.

    A wake fires with no user keystroke, so before this block the transcript
    showed the agent simply starting to work — the cause (which wake, saying
    what) existed only in the model's context. The receipt that closes that
    gap has to be findable the same way a tool row is: a filled one-line
    card, a blank row of air above and below, and an expand affordance that
    lights on hover/focus rather than a dim trailing word that reads as
    caption. The collapsed line names the schedule; the expansion is the
    delivered prompt (Enter / click / Space), the same contract the tool
    ledger uses.

    It is a ledger row on purpose. Sharing :attr:`SPACING_KIND` with
    :class:`~local_operator.tui.widgets.tool_card.ToolCard` plus
    :attr:`SPACING_AIRY` is what puts a blank row above and below it even
    when it sits between notices — the previous notice-kind line stacked
    flush with the quota warnings around it and disappeared into them.
    ``LEDGER_ROW`` keeps the name column aligned with neighbouring tool
    cards so a wake in a run of actions is still a column, not a second
    layout.
    """

    EXPANDED_CLASS = "wake-expanded"

    #: The name column always says ``wake``: the icon already marks a clock,
    #: and a second label ("catch-up") would be a second spine for one kind
    #: of row. Catch-up vs live is the SUMMARY, not the name.
    tool_name = "wake"

    def __init__(self, text: str, *, catchup: bool = False, fold_width: int = 0) -> None:
        super().__init__()
        self._text = text
        self._catchup = catchup
        self._expanded = False
        self._hovered = False
        self._focused = False
        #: Set by :meth:`_build_row` so the expansion and the summary cannot
        #: disagree about which prompt this delivery carried.
        self._message = ""
        self._row_count = 1
        self._applied_rows = -1
        self._built_width = -1
        # Before the first row build: a hint set afterwards is never read
        # (see `UserBlock.__init__`).
        self.set_fold_hint(fold_width)
        self._refresh_row()
        self.finalize()

    def can_expand(self) -> bool:
        """Always: the collapsed line is a summary of a prompt behind it."""
        return True

    def on_resize(self, event) -> None:  # type: ignore[no-untyped-def]
        """Re-fit the row at the new width — or at a new shared column.

        Same guard as the tool card, and the same two terms: the width this row is
        laid out at and the ledger's shared column. A resize that moved neither
        reproduces the row byte for byte; see
        :meth:`ExpandableActionBlock._layout_moved` for why the column has to be
        one of them.
        """
        size = getattr(event, "size", None)
        if size is not None and not self._layout_moved(size.width):
            return
        self._refresh_row()

    def copy_gutter(self, index: int) -> int:
        """The icon field on the summary row; the expansion's indent below it.

        The summary row's field is the ledger's shared left inset
        (:func:`row_indent`) plus the icon, exactly as :class:`ToolCard` counts
        it — a wake row sits between tool rows, so a gutter measured against a
        different spine would eat the first character of the wake's name when
        copied. Read back off the row as built rather than assumed, because
        the inset is given up on a narrow ledger.
        """
        from local_operator.tui.widgets.tool_card import ToolCard

        if index != 0:
            return self._detail_inset(self._built_width)[0]
        return self._row_indent() + ToolCard.ICON_COLS

    def refresh_row(self, width: int | None = None) -> None:
        """Repaint at the current width — the ledger's shared column moved.

        ``width`` is the lane the container published when it changed
        (:meth:`TranscriptView._refit_ledger_lane`); ``None`` means the caller
        has none and the row derives its own, which is what a hover, an expand
        or a name-column resync does.
        """
        self._refresh_row(width)

    def _refresh_row(self, width: int | None = None) -> None:
        """Rebuild the card at its OWN width (D3), matching :class:`ToolCard`.

        Finalization is bypassed deliberately: a resize, a hover, or an expand
        must be able to re-fit a settled card, and the content it produces is
        a pure function of the card's state, never new history.
        """
        from local_operator.tui.widgets.tool_card import FALLBACK_WIDTH, row_body_width

        # A published lane IS the answer, and a row already built at it has
        # nothing to redo: the container broadcasts to every mounted ledger row
        # on a lane change, and most of them re-fitted themselves off their own
        # `Resize` in the same pass. Without this guard that broadcast is O(rows)
        # rebuilds on a sidebar toggle or a terminal resize.
        if width is not None and width > 0 and width == self._built_width:
            return
        # Same ladder as `ToolCard._refresh_row`, for the same reason: a row
        # built before its first layout pass must fold at the width it is
        # about to be given, not at the terminal's or at 80. A lane published
        # by the container outranks that ladder -- see :meth:`fit_width`.
        width = self.fit_width(width)
        detached = False
        if width <= 0:
            try:
                width = self.app.console.width
            except Exception:
                width = FALLBACK_WIDTH
                detached = True
        content = self._build_content(width)
        self._row_count = max(1, len(content.plain.splitlines()))
        if detached:
            return
        self._built_width = width
        # The shared column is the OTHER input this content was built from — and
        # the one a parentless build cannot read, so it bakes the floor. Recorded
        # beside the width because :meth:`_layout_moved` reads the pair to decide
        # whether this row still fits the ledger it just landed in.
        self._built_name_col = self._name_col(row_body_width(width, self.fold_depth))
        moved = self._row_count != self._applied_rows
        self._applied_rows = self._row_count
        was_finalized = self._finalized
        self._finalized = False
        try:
            self.set_content(content, layout=moved)
        finally:
            self._finalized = was_finalized

    def _name_col(self, width: int) -> int:
        """The ledger's shared name column, in cells.

        Read from the transcript rather than fixed here, because the column is
        a spine: a wake sitting between tool rows has to agree with them or
        the ledger stops being a column.
        """
        from local_operator.tui.widgets.tool_card import NAME_COL, NAME_GROWTH_MIN_ROW

        parent = self.parent
        if isinstance(parent, TranscriptView) and width >= NAME_GROWTH_MIN_ROW:
            return parent.tool_name_col
        return NAME_COL

    def _build_row(self, width: int) -> Text:
        """The single summary row — the ONE-LINE guarantee lives here."""
        from local_operator.tui.glyphs import display_name, tool_icon
        from local_operator.tui.widgets.tool_card import (
            COLLAPSE_HINT,
            EXPAND_HINT,
            row_body_width,
            row_indent,
            truncate_cells,
        )

        dim = Style(color=theme_mod.semantic_color("dim"))
        muted = Style(color=theme_mod.semantic_color("muted"))
        # The LEFT inset is the ledger's SHARED spine (see `_row_indent`): it is
        # taken off the budget BEFORE anything is measured, so the name column
        # and every rung below size themselves against the width the row will
        # really be drawn in. Read off the width being BUILT rather than
        # `_built_width`, which this runs before updating, and through the
        # ledger's one derivation so the copy gutter reads the same rule.
        indent = row_indent(width, self.fold_depth)
        # The content box this row is built in — the SAME derivation
        # `_refresh_row` records the name column against, so the guard's question
        # and the builder's answer cannot be asked of two different widths (R2).
        width = row_body_width(width, self.fold_depth)

        icon = tool_icon(self.tool_name)
        label = display_name(self.tool_name)
        name_budget = width - 4  # icon, its space, name's trailing space, 1 cell of summary
        identity, message = self._summary()
        self._message = message
        if name_budget < 2:
            row = Text(no_wrap=True, overflow="ellipsis")
            if indent:
                row.append(" " * indent, style=dim)
            row.append(icon + " ", style=dim)
            return row

        name_col = min(self._name_col(width), name_budget)
        name = truncate_cells(label, name_col)
        name = name + " " * max(0, name_col - cell_len(name))
        prefix_cells = 2 + name_col + 1

        # THE FIT IS TAKEN FROM THE UNHOVERED BUDGET (design round 1, D-1). The
        # hover affordance used to be subtracted BEFORE the fit, so pointing at a
        # receipt re-cut its name: the `⟨expand⟩` hint costs nine cells, and a
        # name that had been trimmed to the full line was trimmed to a different
        # line the moment the pointer arrived. The summary is now fitted to the
        # whole remaining width, and the hint rides in the PADDING that fit left
        # over — so hover and focus change only the hint, never the words.
        remaining = max(0, width - prefix_cells)
        # `_summary` is raw source plus provenance. Fit first, then project the
        # final line so truncation cannot orphan a bidi delimiter. No provenance
        # (`None`) means this identity is not catalogue copy: external tool and
        # model prose passes through untouched even under an Urdu preference.
        summary = self._fit_summary(identity, remaining)
        if self._summary_source_locale is not None:
            summary = localized_display(summary, source_locale=self._summary_source_locale).plain
        slot = ""
        if self._hovered or self._focused:
            offer = COLLAPSE_HINT if self._expanded else EXPAND_HINT
            # The hint needs its own cell and one cell of gap before it, and it
            # may only take cells the summary did not use — never the
            # `_SUMMARY_FLOOR` the row reserves for the words themselves.
            if remaining - cell_len(summary) >= cell_len(offer) + 1 + 1:
                slot = offer

        summary_style = Style(color=theme_mod.semantic_color(self._summary_ink()))
        row = Text(no_wrap=True, overflow="ellipsis")
        if indent:
            row.append(" " * indent, style=dim)
        # The icon takes the summary's ink too when it is not the default, so a
        # warning-tier row is one signal rather than a coloured sentence beside
        # a neutral glyph.
        row.append(icon + " ", style=summary_style if self._summary_ink() != "dim" else dim)
        row.append(name + " ", style=muted)
        self._append_summary(row, summary, summary_style)
        if slot:
            used = cell_len(row.plain)
            pad = max(1, width - used - cell_len(slot))
            row.append(" " * pad, style=dim)
            row.append(slot, style=dim)
        return row

    def _fit_summary(self, identity: str, budget: int) -> str:
        """The summary as it fits ``budget`` cells — the row's LAST cut.

        A row whose summary is ONE sentence fits by losing its end, which is
        what this does. A row whose summary is COMPOSED — an ask receipt is an
        id, a name and a state — overrides this instead, so the part that can
        give way shrinks and the part that carries the fact does not.
        """
        from local_operator.tui.widgets.tool_card import truncate_cells

        return truncate_cells(identity, budget)

    def _append_summary(self, row: Text, summary: str, style: Style) -> None:
        """Append the fitted summary to ``row`` in ``style``.

        The emission seam for a row whose summary is not one ink: an ask receipt
        paints its ID in ``muted`` (design round 1, D-3) while the state phrase
        keeps the severity ink. Everything else paints the whole string.
        """
        row.append(summary, style=style)

    def _build_content(self, width: int) -> Text:
        """The card: the one-row summary, plus the delivered prompt expanded."""
        from local_operator.tui.widgets.tool_card import truncate_cells

        row = self._build_row(width)
        if not self._expanded:
            return row
        dim = Style(color=theme_mod.semantic_color("dim"))
        # The expansion is the MESSAGE, not the verbatim text re-dumped: the
        # headline row already carries the envelope, so repeating it (cancel
        # how-to included) reads as a second, louder wake. Just the delivered
        # prompt, indented under the headline. Wrapped, not truncated-per-line:
        # a wake's body is a paragraph the user wrote, not a command's stdout.
        inset, indent = self._detail_inset(width)
        line_width = max(1, width - 2 - inset)
        message = getattr(self, "_message", "") or self._summary()[1]
        # Split on the author's line breaks FIRST: a catch-up is several
        # "- id (due …): …" lines, and wrapping the whole blob as one
        # paragraph glued the ids together. wrap_cells then folds each
        # line; truncate_cells is a guard against a future wrap that
        # overshoots, not the everyday path.
        for paragraph in message.splitlines() or [""]:
            if paragraph.startswith("- "):
                # A catch-up bullet's wrapped continuation hangs two cells
                # deeper than its "- " marker: at narrow widths a wrap that
                # restarted at the marker column was only distinguishable
                # from the NEXT schedule line by the missing dash (design
                # review round 1, D3).
                bullet_width = max(1, line_width - 2)
                first = True
                for wrapped in wrap_cells(paragraph[2:], bullet_width) or [""]:
                    row.append("\n" + indent + ("- " if first else "  "), style=dim)
                    row.append(truncate_cells(wrapped, bullet_width), style=dim)
                    first = False
            else:
                for wrapped in wrap_cells(paragraph, line_width) or [""]:
                    row.append("\n" + indent, style=dim)
                    row.append(truncate_cells(wrapped, line_width), style=dim)
        return row

    #: Provenance of the raw `_summary` currently being fitted; non-catalogue
    #: wake prose stays unprojected even while Urdu is the active preference.
    _summary_source_locale: str | None = None

    def _summary_ink(self) -> str:
        """The theme ink a receipt's summary line is painted in.

        ``dim`` for the band's own rows and for a delta; a lifecycle notice
        overrides it (see :class:`MonitorDeltaBlock`), because a notice and a
        delta are different events and the frame drew them identically
        (design review round 1, D4).
        """
        return "dim"

    def _summary(self) -> tuple[str, str]:
        """(identity, message body) for the card.

        The delivered text is ``<envelope>\\n\\n<message>``. The identity is
        the envelope with the noisy cancel-instruction and the ``(alarm)``
        prefix stripped — the card's fill and the wake icon already say this
        is a delivery, so repeating the model's envelope on the summary is
        the dim single-line the user could not find. The body is the
        verbatim prompt, shown only once the row is opened.
        """
        from local_operator.harness.rows import wake_display_name, wake_receipt_headline

        _, _, message = self._text.partition("\n\n")
        if self._catchup:
            # The catch-up's first line is itself a model-facing preamble
            # ("(alarm) The session resumed after being closed; the following
            # scheduled wake(s) came due…"), not a wake's envelope — folding it
            # into the headline leaks envelope noise. Name the folded wakes
            # from the per-schedule lines instead (review round 3, m3).
            # The folded lines look like "- w1 (due …): …" / "- w2 (every …):
            # …", so the id is the token after the "- " marker.
            ids = []
            for line in message.splitlines():
                stripped = line.lstrip()
                if stripped.startswith("- "):
                    ids.append(stripped[2:].split(" ", 1)[0].split("(", 1)[0].strip())
            count = len(ids)
            # Nest RAW localized prose: painting the inner label first would
            # inject controls into the outer message and double-isolate it.
            label = _raw_t(tui_transcript.catchup_missed(count=count))
            record = _record_t(tui_transcript.catchup_headline(label=label))
            self._summary_source_locale = record.source_locale
            headline = record.text
            if ids:
                # The same label treatment the single-delivery fold applies
                # (UX review round 2, U5 / QA Q3): this branch composes its
                # own headline, and a fresh install's FIRST receipt read
                # ``catch-up — 1 missed wake (aida-greeting)`` while the live
                # seat beside it already said ``Aida's introduction``. One
                # shared lookup, so the two shapes cannot drift.
                headline += f" ({', '.join(wake_display_name(i) for i in ids)})"
            return headline, message
        self._summary_source_locale = None
        # The envelope strip is shared with the phone fold
        # (``harness.rows.wake_receipt_headline``): while it lived only here,
        # the phone rendered the raw model-facing envelope verbatim.
        return wake_receipt_headline(self._text), message

    def settled_rows(self) -> int:
        """Rows settled now: one collapsed, the whole card when expanded."""
        return self._row_count if self._finalized else 0

    def spans_multiple_rows(self) -> bool:
        """Exact: the card already tracks its own height, collapsed or not."""
        return self._row_count > 1


class MonitorDeltaBlock(WakeBlock):
    """A monitor-delta delivery receipt, drawn as a tool-ledger card.

    The ``WakeBlock``'s twin (design §12): a monitor delivers with no user
    keystroke exactly like a wake — the delta appears because a watched call
    changed — so the same one-line card names which monitor fired and how much
    moved, and the expansion shows the model-facing envelope plus the bounded
    delta. It subclasses ``WakeBlock`` because the layout contract is
    identical (the ledger's shared spine, the hover/focus expand affordance,
    the paragraph wrapping in the expansion); only the name column, the glyph
    and the summary are the monitor's own.
    """

    EXPANDED_CLASS = "monitor-expanded"

    #: The name column says ``monitor``, the way the wake row's says ``wake``.
    tool_name = "monitor"

    #: The notice kinds painted on the warning tier. ``restored`` is good news
    #: and keeps the neutral ink; a stalled or disabled watch is the state the
    #: operator has to act on, and the band already paints both in amber.
    #: ``failing`` joins them: the watch is armed and reporting NOTHING, which is
    #: the state the incident's 90 minutes of silence was (the call could not
    #: run at all). ``empty`` stays neutral — a call that answers with nothing is
    #: a fact to read, not a fault to fix.
    WARNING_NOTICE_KINDS = ("disabled", "stalled", "failing")

    def _notice_kind(self) -> str:
        from local_operator.harness.rows import monitor_notice_kind

        return monitor_notice_kind(self._text) or ""

    def _summary_ink(self) -> str:
        return "warning" if self._notice_kind() in self.WARNING_NOTICE_KINDS else "dim"

    def _summary(self) -> tuple[str, str]:
        """(identity, message body) — the monitor twin of ``WakeBlock._summary``.

        Both halves are polished: the collapsed line strips the model-facing
        ``(monitor)`` prefix (see ``harness.rows.monitor_receipt_headline``)
        and the expanded BODY strips the same prefix from its first line
        (design review round 1, D2 — the expansion kept what the collapse
        removed). The expansion is otherwise the FULL delivered text —
        envelope, description, cancel hint and the bounded delta — because
        that is what the model was handed: a monitor has no user-authored
        prompt behind it to show instead, which is why the split differs from
        ``WakeBlock``'s.
        """
        from local_operator.harness.rows import (
            monitor_receipt_body,
            monitor_receipt_headline,
        )

        return monitor_receipt_headline(self._text), monitor_receipt_body(self._text)


#: Cell cap on one advisory sender field. The header is an identity label, and
#: no honest conversation name, model label or directory basename approaches
#: this — but the field crosses the wire, so its length is the peer's choice
#: rather than ours. Uncapped, a 50,000-character name wrapped to a block 865
#: rows tall that pushed the entire conversation off screen. Generous enough
#: that a real name is never clipped, small enough that a hostile one cannot
#: own the viewport.
_SENDER_FIELD_MAX_CHARS = 120

#: How much of a peer's message body is fed to the collapsed row's preview.
#:
#: NOT a display cap — the row truncates itself to the width it is given, and a
#: second truncation rule beside that one would be a defect. This bounds the
#: WORK: both the sanitize and `truncate_cells` walk the string handed to them,
#: and a peer body is capped on the wire at `PEER_MESSAGE_MAX_BYTES` (256 KiB),
#: which is four orders of magnitude more text than a single row can show.
#: Chosen far above any reachable row (the widest terminal times the widest
#: name column is still a few hundred cells) so it can never be the thing that
#: decides what a reader sees, while keeping the per-repaint cost flat.
_SNIPPET_SOURCE_MAX_CHARS = 4096


def _sanitize_sender_field(value: object) -> str:
    """One line of bounded, plain text from an advisory sender field.

    The sender identity crosses the wire from another process, so these strings
    are the least trusted data this widget renders: a conversation name is
    free text the peer chose. Three separate hazards, all of which have to be
    closed here because this is the only place the value is touched before it
    is painted:

    - **Shape.** A newline split the header into rows the block never counted
      (its height is PINNED to the row count it computed, so the extra row
      painted outside the reserved space and lapped the block below).
    - **Rendering.** An escape sequence would re-ink the transcript from inside
      a label, and a format character (Unicode ``Cf`` — RTL override, ZWSP,
      BOM) reorders the glyphs AROUND it: an unterminated ``U+202E`` visibly
      scrambled the pid, which is the one field a reader uses to address the
      peer back. A label that misreports the address is worse than no label.
    - **Size.** Length is bounded so the block cannot own the viewport.

    Offending characters are dropped rather than escaped because the header is
    an identity label, not a place to display what an odd name contained.
    """
    # Whitespace runs (newlines and tabs included) collapse to single spaces so
    # the header stays exactly one paragraph. AFTER the strip, because
    # stripping can expose a newline that sat inside a sequence's payload.
    return " ".join(_sanitize_line(value).split())[:_SENDER_FIELD_MAX_CHARS]


def _sanitize_line(value: object) -> str:
    """Drop control sequences and Cf from ``value``; keep every printable char.

    The shared half of the two sanitizers on this spine, so the sender fields
    and the message snippet cannot drift apart in what they consider unsafe —
    which is how the block ended up stripping a hostile conversation name and
    painting a hostile message body on the same row.

    Control-sequence removal is :func:`local_operator.ansi.
    strip_control_sequences`, the helper the tool ledger already uses
    (``tool_card.py`` aliases the same function). It removes the WHOLE
    sequence rather than only its ``ESC``, so an injected ``\\x1b[31m`` leaves
    nothing rather than a literal ``[31m`` for the reader to puzzle over.

    Cf is dropped on top of that, because a format character is not a control
    sequence and survives the strip: ``U+202E`` and friends reorder the glyphs
    AROUND them, which is how a bidi override visibly scrambled a pid — the
    one field a reader uses to address the peer back.
    ``unicodedata.category`` is what makes the class exhaustive; an explicit
    codepoint list would miss the next bidi control someone finds.

    Newlines and tabs deliberately SURVIVE here (``strip_control_sequences``
    keeps them for multi-line tool output) — this function is not what makes a
    string single-line. Every caller on this spine renders ONE row and collapses
    whitespace itself immediately after, so no newline reaches a row; a future
    caller that skips the collapse would need its own.
    """
    return "".join(
        char
        for char in strip_control_sequences(str(value or ""))
        if unicodedata.category(char) != "Cf"
    )


class PeerMessageBlock(ExpandableActionBlock):
    """An inbound message from ANOTHER local lop session (`lop send`), as a card.

    This is deliberately NOT a :class:`UserBlock`: it must read as *inbound
    cross-session* — a note the user did not type and the schedule did not
    fire, but that another running session handed over. It IS drawn as a
    ledger card, the same shape :class:`WakeBlock` uses, and that is the fix
    this class exists in its present form for.

    **Why the card replaced the rule-and-header block.** The receipt used to
    paint a full-height ``↔`` gutter rule, a wrapped sender header, and then
    the WHOLE body at body weight. That is right for one message and wrong for
    the traffic this harness actually carries: a single release-window
    announcement from a peer measured **15 rows at 100 columns**, and two of
    them pushed the conversation the user was reading off the top of the
    screen. An inbound note is a RECEIPT — something arrived, from whom, about
    what — and a receipt earns one line until the reader asks for more. So the
    collapsed row names the sender and previews the message, and Enter / click
    / Space reveals the full sender identity and the whole body, exactly the
    contract every other action row in the ledger offers.

    It is a ledger row on purpose, for the reasons :class:`WakeBlock`'s
    docstring gives: sharing :attr:`SPACING_KIND` with the tool card plus
    :attr:`SPACING_AIRY` is what puts a blank row above and below it, and
    ``LEDGER_ROW`` keeps its name column aligned with the tool rows a peer
    message habitually lands between. A receipt sitting in a run of actions
    with its own private layout is a second spine.

    **The name leads the snippet.** ``_send_summary`` in ``tool_card.py``
    learned this the expensive way: the row builder truncates the composed
    summary from the right as ONE string, so whatever sits rightmost dies
    first. WHO reached in is what the reader acts on — it is the address they
    would answer at — and free text is the thing that can be shed without the
    row becoming unidentifiable, so the sender leads and the snippet trails.

    The summary row is app chrome (the app naming the sender), so it is
    excluded from a copy the same way :class:`UserBlock`'s attachment receipt
    is; :meth:`text` and the expanded body stay the peer's verbatim message.
    """

    EXPANDED_CLASS = "peer-expanded"

    #: The name column says ``peer``. Not "receive" (which implies the agent
    #: acted) and not "inbox" (a place, not an event): the row reports that a
    #: peer session reached in. The icon carries the direction.
    tool_name = "peer"

    #: Provenance of the identity this row's raw `_summary` fitted; ``None``
    #: for a sender NAME (user data), which is never catalogue prose.
    _summary_source_locale: str | None = None
    #: Technical tokens inside that raw identity (the pid), isolated as LTR
    #: islands exactly as `display_tr(technical_params=("pid",))` did before
    #: the row fitted RAW.
    _summary_literals: tuple[str, ...] = ()

    #: Floor for the width the expansion reasons about, in cells. Two uses,
    #: which must agree or the card contradicts itself: :meth:`_header`'s
    #: model-fit test (does the model label still leave the identity on one
    #: row?) and :meth:`_build_content`'s wrap width. Without the second, a
    #: pane a few cells wide wrapped a short body to 40 rows while the
    #: collapsed row stayed correctly clamped at 1 — a floor on the fit test
    #: alone is a floor on half the arithmetic.
    MIN_BODY = 8

    def __init__(
        self, body: str, sender: dict[str, object] | None = None, *, fold_width: int = 0
    ) -> None:
        super().__init__()
        self.add_class("peer-message-block")
        self._text = body
        self._sender = sender or {}
        # Before the first row build (see `UserBlock.__init__`).
        self.set_fold_hint(fold_width)
        self._expanded = False
        self._hovered = False
        self._focused = False
        #: How many rendered rows are the card's OWN furniture — the summary
        #: plus, when open, the sender identity and the rule beneath it. Set by
        #: the build at the width it actually wrapped at, so
        #: :meth:`copy_row_is_chrome` never re-derives it and cannot disagree
        #: with the frame (the discipline the old header row count followed,
        #: and ``UserBlock._receipt_row`` before it).
        self._chrome_rows: int = 1
        #: The collapsed row's preview of the body, sanitized and flattened
        #: ONCE here rather than on every repaint.
        #:
        #: `_refresh_row` runs on hover, focus, expand/collapse, `retheme`,
        #: `on_resize` AND the name-column resync — and that last one repaints
        #: every ledger block when the shared name column moves, so one peer
        #: card's cost is paid by the whole ledger. The strip is a regex plus a
        #: per-character `unicodedata.category` scan, and it runs over the
        #: WHOLE body while all but one row of the result is discarded. The
        #: body is not small by contract: `PEER_MESSAGE_MAX_BYTES` is 256 KiB,
        #: which measured 23.9 ms of loop-thread CPU per repaint — real CPU on
        #: the event loop, not scheduling noise (`time.thread_time`, the
        #: measure AGENTS.md's timing section calls the honest one here).
        #:
        #: This mirrors `ToolCard`, which strips once at construction rather
        #: than per paint — the precedent the snippet strip was modelled on,
        #: and the half of it this class had not copied. Safe to cache because
        #: `_text` is assigned once and never mutated; a block whose body
        #: changed would need a new block, as every other transcript receipt
        #: does.
        #:
        #: Order matters: strip FIRST, then collapse whitespace. Stripping can
        #: expose a newline that was inside an escape's payload, and collapsing
        #: first would leave it to be measured into a word's width and printed
        #: literally mid-row.
        #:
        #: Sliced before sanitizing, and the slice is deliberately far larger
        #: than any row: `truncate_cells` walks the string it is given, so a
        #: 256 KiB snippet cost 0.89 ms per repaint even once the strip was
        #: cached. `_SNIPPET_SOURCE_MAX_CHARS` cells cannot be reached by a row
        #: (`TOOL_NAME_COL_MAX` plus a terminal's width is orders of magnitude
        #: below it), so this bounds the work without being a second truncation
        #: rule that could disagree with the row's own. Only the PREVIEW is
        #: bounded \u2014 `text()` and the expansion read `_text` directly, so
        #: `/copy` and the opened card stay byte-verbatim.
        self._snippet = " ".join(_sanitize_line(body[:_SNIPPET_SOURCE_MAX_CHARS]).split())
        self._row_count = 1
        self._applied_rows = -1
        self._built_width = -1
        self._refresh_row()
        self.finalize()

    def text(self) -> str:
        """The peer message body as delivered, for callers that recognise
        their own row (parallel to :meth:`UserBlock.text`)."""
        return self._text

    def can_expand(self) -> bool:
        """Always: the collapsed line is a preview of a message behind it.

        Unconditional even for a one-word note, because the expansion also
        carries the sender's pid and model — the fields a reader needs in
        order to address the peer back, which no snippet can hold.
        """
        return True

    def _sender_name(self) -> tuple[str, bool]:
        """``(name, quoted)`` for the sending session, or ``("", False)``.

        The ladder — conversation name, then cwd basename, then a short session
        id — is why a peer receipt never degrades to a bare pid: a row naming
        `pid 1` names nothing a reader can act on, and the whole point of the
        indicator is to say WHICH session reached in.

        ``quoted`` is False for the two fallbacks. A name the peer CHOSE is
        quoted; a directory basename and an id prefix are the app guessing, and
        rendering them identically told the reader nothing about which they
        were looking at — two sessions in sibling checkouts would both read as
        "user-dashboard".

        A ``lop model`` run from a plain terminal is labelled ``terminal`` by the
        app, not named by a peer, so it takes the unquoted form too (design
        round 3, D12): quoted, it read exactly like a session a user had named
        "terminal", and without a cwd tail in the body nothing told them apart.
        """
        name = _sanitize_sender_field(self._sender.get("conversation_name"))
        if name:
            return name, self._sender.get("via") != TERMINAL_SENDER
        cwd = _sanitize_sender_field(self._sender.get("cwd")).rstrip("/")
        if cwd:
            return os.path.basename(cwd) + "/", False  # trailing slash: a directory
        session_id = _sanitize_sender_field(self._sender.get("session_id"))
        if session_id:
            # A short prefix: a full ULID is 26 cells of entropy that pushes the
            # message preview off the row without helping the eye.
            return session_id[:8], False
        return "", False

    def _sender_pid(self) -> str:
        """The sending session's pid as bounded, single-line text, or ``""``.

        ``pid`` reads like the one field that could not be hostile — it is a
        number — but nothing on the wire ever makes it one. It arrives as
        ``dict[str, Any]`` (``harness/types.py``), the inbox validates the
        sender's dict SHAPE and not its values
        (``session/runtime/inbox.py``), and ``resolve_sender_identity``
        returns early on a non-int pid rather than repairing it, so a peer's
        ``{"pid": "42\\nROW-A\\nROW-B"}`` reaches this widget verbatim.

        That made it the only advisory field skipping
        :func:`_sanitize_sender_field`, on BOTH render paths — and it is the
        field the pre-existing hostile-input test happened to pass a clean
        value for, which is exactly why it survived. Newlines in it produced
        a card whose ``_row_count``/:meth:`settled_rows` reported 3 against a
        CSS-pinned 1-row widget, and pushed two rows of the app's own label
        past :meth:`copy_row_is_chrome` into the clipboard.

        Sanitized like every sibling rather than coerced to ``int``: a
        rejected pid would silently erase an address the reader could
        otherwise still act on, and this widget's job is to render what
        arrived, safely. Falsy result means "no usable pid", which is why the
        callers test truthiness rather than ``is not None`` — an empty string
        is what a pid of pure control characters sanitizes down to.
        """
        pid = self._sender.get("pid")
        return "" if pid is None else _sanitize_sender_field(pid)

    def _header(self, width: int | None = None) -> str:
        """The expansion's identity line: '"<name>" · pid N · <model>'.

        This is the information the collapsed row cannot hold and the operator
        asked to see on expand. Every field is advisory (a leaner sender omits
        some), so the label is assembled from whatever is present and never
        assumes a key exists.

        **No ``peer message from`` prose.** The line used to open with it, and
        at the seam that made three consecutive lines all restate the same
        thing — the summary row says the name, the identity line repeated the
        name inside a sentence, and the body below repeated the summary's
        opening words. What the expansion actually ADDS is the pid and the
        model, and those were the two facts buried mid-sentence. The icon, the
        ``peer`` name column and the card the reader just opened all already
        say this is an inbound peer message; spending the line's first 18
        cells saying it a fourth time pushed the new information right.

        The separator is `·`, the same structural glyph the summary row and
        the neighbouring ``send`` row use, so one card does not carry two
        punctuation vocabularies.

        ``width`` is the body width the caller will wrap this at; it defaults
        to the block's own, which is what the degradation tests pass.
        """
        name, quoted = self._sender_name()
        pid = self._sender_pid()
        model = _sanitize_sender_field(self._sender.get("model_label"))
        bits: list[str] = []
        if pid:
            bits.append(_t(tui_transcript.sender_pid(pid=pid)))

        def _compose(parts: list[str]) -> str:
            if name:
                label = f'"{name}"' if quoted else name
                return " · ".join([label, *parts])
            if parts:
                return " · ".join(parts)
            # Nothing identifying at all. The one case that still needs prose,
            # because a bare `·`-joined empty list says nothing — and it
            # resolves the SAME catalogue key `_summary` falls back to (and
            # `harness/comms.py`'s vocabulary before it), so the three do not
            # drift: review round 1 (R1) found this sibling still a raw
            # literal, invisible to a sink-only ratchet.
            return _t(tui_transcript.sender_unknown())

        header = _compose(bits)
        if not model:
            return header

        # The model is context, not an address: it is the least useful field for
        # "which session reached in, so I can go and talk to it", so it is the
        # first thing to give way (the information order name -> pid -> model is
        # also the shed order). It is attached only when the result still fits
        # on ONE row, measured against the width it will be wrapped at.
        # Testing the terminal width instead made the behaviour non-monotonic:
        # a wider pane could re-attach a label that cost more than the extra
        # columns and push the identity line onto a second row.
        body = width if width is not None else (self.size.width or 80)
        body = max(body, self.MIN_BODY)
        with_model = _compose(bits + [model])
        return with_model if cell_len(with_model) <= body else header

    def _summary(self) -> tuple[str, str]:
        """``(identity, snippet)`` for the collapsed row — identity FIRST.

        The identity is the sender's name alone, not the whole
        ``peer message from …`` sentence: the ``peer`` name column and the
        inbound icon already say what kind of row this is, and repeating it in
        the summary is the caption-not-card problem :class:`WakeBlock` names
        one column along. When even the fallback ladder finds nothing, the pid
        is the last thing that identifies the sender at all, and it is better
        on the row than an anonymous line.

        The snippet carries NO cap of its own. The row's ``truncate_cells``
        already sheds it to the available budget, and a second arbitrary bound
        only left the line empty at wide widths while protecting nothing — the
        identity survives either way because it leads.
        """
        name, quoted = self._sender_name()
        self._summary_literals = ()
        if name:
            identity = f'"{name}"' if quoted else name
            self._summary_source_locale = None
        else:
            pid = self._sender_pid()
            # "another session" is the same fallback vocabulary
            # `harness/comms.py` uses when it cannot name a peer either; keep
            # the two spellings identical so a reader meeting one in a
            # transcript and one in a tool result does not think they are
            # different states.
            record = _record_t(
                tui_transcript.sender_pid(pid=pid) if pid else tui_transcript.sender_unknown()
            )
            identity = record.text
            self._summary_source_locale = record.source_locale
            self._summary_literals = (str(pid),) if pid else ()
        # The SNIPPET is stripped of control sequences and Cf; the body is not.
        #
        # `text()` and the expansion must stay byte-verbatim or `/copy` stops
        # returning what the peer actually wrote, which is the whole point of
        # the block. But the snippet is a summary the app composes onto a
        # `height: 1` pinned row on the shared ledger spine, and that is a
        # different contract: `ESC[2K` + `ESC[1A` (erase-line, cursor-up) is
        # how a row escapes its pinned box and repaints the receipts above it
        # — `ansi.py` names that pair the highest-value forgery target the app
        # has. Rich also mis-measures an escape (`cell_len` reported 16 for a
        # 17-character string), so the arithmetic the one-row guarantee rests
        # on is computed against a wrong count.
        #
        # `ToolCard` already strips exactly this on exactly this row, for the
        # reason its own comment gives: a name rendered on every row can clear
        # the terminal without the tool having run. Two summaries on one spine
        # treating one trust boundary two opposite ways is the drift; this is
        # the shared helper, not a second implementation.
        #
        # Computed ONCE in `__init__` (see :attr:`_snippet`), not here: this
        # method runs on every repaint, and the strip is ~20x the cost of the
        # whitespace collapse it replaced.
        return identity, self._snippet

    def on_resize(self, event) -> None:  # type: ignore[no-untyped-def]
        """Re-fit the card at the new width — or at a new shared column.

        Same guard as the tool card, and the same two terms: the width this row is
        laid out at and the ledger's shared column. Every ledger row class shares
        it, which is the whole point of the guard living on the base — a peer row
        sits between tool rows, so a peer left on the width-only form keeps the
        floor column until a pointer crosses it (review round 1, R1).
        """
        size = getattr(event, "size", None)
        if size is not None and not self._layout_moved(size.width):
            return
        self._refresh_row()

    def copy_gutter(self, index: int) -> int:
        """The icon field on the summary row; the expansion's indent below it.

        The summary row's field is the ledger's shared left inset
        (:func:`row_indent`) plus the icon, exactly as :class:`ToolCard` counts
        it — a peer receipt sits between tool rows, so a gutter measured
        against a different spine would eat the first character of the peer
        row's name when copied. Read back off the row as built rather than
        assumed, because the inset is given up on a narrow ledger.
        """
        from local_operator.tui.widgets.tool_card import ToolCard

        if index != 0:
            return self._detail_inset(self._built_width)[0]
        return self._row_indent() + ToolCard.ICON_COLS

    def copy_row_is_chrome(self, index: int) -> bool:
        """The summary and the sender identity are the app talking.

        Not the message: the peer's body copies verbatim, which is what makes a
        drag over an expanded receipt paste the note rather than the app's own
        label above it. The count comes from the same build that produced the
        frame, so a resize cannot make the two disagree.
        """
        return index < self._chrome_rows

    def refresh_row(self, width: int | None = None) -> None:
        """Repaint at the current width — the ledger's shared column moved.

        ``width`` is the lane the container published when it changed; ``None``
        means the caller has none and the row derives its own.
        """
        self._refresh_row(width)

    def _refresh_row(self, width: int | None = None) -> None:
        """Rebuild the card at its OWN width, matching :class:`WakeBlock`.

        Finalization is bypassed deliberately: a resize, a hover, or an expand
        must be able to re-fit a settled card, and the content it produces is a
        pure function of the card's state, never new history.
        """
        from local_operator.tui.widgets.tool_card import FALLBACK_WIDTH, row_body_width

        # Same as `WakeBlock._refresh_row`: a published lane is the answer, a
        # row already at it has nothing to redo, and `None` falls to the same
        # ladder it always did.
        if width is not None and width > 0 and width == self._built_width:
            return
        # Same ladder as `WakeBlock._refresh_row`, for the same reason: a row
        # built before its first layout pass must fold at the width it is about
        # to be given, not at the terminal's or at 80.
        width = self.fit_width(width)
        detached = False
        if width <= 0:
            try:
                width = self.app.console.width
            except Exception:
                width = FALLBACK_WIDTH
                detached = True
        content = self._build_content(width)
        self._row_count = max(1, len(content.plain.splitlines()))
        if detached:
            return
        self._built_width = width
        # The shared column is the OTHER input this content was built from — and
        # the one a parentless build cannot read, so it bakes the floor. Recorded
        # beside the width because :meth:`_layout_moved` reads the pair to decide
        # whether this row still fits the ledger it just landed in.
        self._built_name_col = self._name_col(row_body_width(width, self.fold_depth))
        moved = self._row_count != self._applied_rows
        self._applied_rows = self._row_count
        was_finalized = self._finalized
        self._finalized = False
        try:
            self.set_content(content, layout=moved)
        finally:
            self._finalized = was_finalized

    def _name_col(self, width: int) -> int:
        """The ledger's shared name column, in cells.

        Read from the transcript rather than fixed here, because the column is
        a spine: a peer receipt sitting between tool rows has to agree with
        them or the ledger stops being a column.
        """
        from local_operator.tui.widgets.tool_card import NAME_COL, NAME_GROWTH_MIN_ROW

        parent = self.parent
        if isinstance(parent, TranscriptView) and width >= NAME_GROWTH_MIN_ROW:
            return parent.tool_name_col
        return NAME_COL

    def _build_row(self, width: int) -> Text:
        """The single summary row — the ONE-ROW guarantee lives here."""
        from local_operator.tui.glyphs import display_name, tool_icon
        from local_operator.tui.widgets.tool_card import (
            _SUMMARY_FLOOR,
            COLLAPSE_HINT,
            EXPAND_HINT,
            row_body_width,
            row_indent,
            truncate_cells,
        )

        dim = Style(color=theme_mod.semantic_color("dim"))
        muted = Style(color=theme_mod.semantic_color("muted"))
        # The LEFT inset is the ledger's SHARED spine (see `_row_indent`): it is
        # taken off the budget BEFORE anything is measured, so the name column
        # and every rung below size themselves against the width the row will
        # really be drawn in. Read off the width being BUILT rather than
        # `_built_width`, which this runs before updating, and through the
        # ledger's one derivation so the copy gutter reads the same rule.
        indent = row_indent(width, self.fold_depth)
        # The content box this row is built in — the SAME derivation
        # `_refresh_row` records the name column against, so the guard's question
        # and the builder's answer cannot be asked of two different widths (R2).
        width = row_body_width(width, self.fold_depth)

        icon = tool_icon(self.tool_name)
        label = display_name(self.tool_name)
        name_budget = width - 4  # icon, its space, name's trailing space, 1 cell of summary
        identity, snippet = self._summary()
        if name_budget < 2:
            # UNREACHABLE as the arithmetic stands, and kept deliberately.
            # `width` is clamped to >= 10 two lines above, so `name_budget` is
            # floored at 6 and this branch cannot be entered from any pane
            # size — verified by sweeping `_build_row` from 1 to 8 cells, every
            # one of which renders the normal degraded row (`<icon> peer …`)
            # rather than this one.
            #
            # It is a structural guard on the arithmetic BELOW it, not a width
            # case: `truncate_cells(label, name_col)` and the `prefix_cells`
            # sum assume a name column of at least a cell or two, and a future
            # change to the clamp or to the padding rule would reach them with
            # a negative budget. `WakeBlock` carries the identical guard for
            # the identical reason; removing it here alone would make the two
            # rows disagree about their own floor.
            row = Text(no_wrap=True, overflow="ellipsis")
            if indent:
                row.append(" " * indent, style=dim)
            row.append(icon + " ", style=dim)
            return row

        name_col = min(self._name_col(width), name_budget)
        name = truncate_cells(label, name_col)
        name = name + " " * max(0, name_col - cell_len(name))
        prefix_cells = 2 + name_col + 1

        slot = ""
        remaining = max(0, width - prefix_cells)
        if self._hovered or self._focused:
            offer = COLLAPSE_HINT if self._expanded else EXPAND_HINT
            if remaining - (cell_len(offer) + 1) >= _SUMMARY_FLOOR:
                slot = offer
        slot_cells = cell_len(slot) + 1 if slot else 0
        budget = max(0, remaining - slot_cells)
        # Identity first, snippet after the seam — one string, truncated from
        # the right, so the free text is what sheds. See the class docstring.
        #
        # The seam is `·`, NOT an em-dash, and that is about the content this
        # row actually carries. Agent-to-agent prose in this project is full
        # of em-dashes (every peer broadcast in the capture frames contains
        # one), so an em-dash seam put the same glyph in a structural role and
        # a prose role on one line with nothing to tell the eye which was
        # which: `"lo-usage-panel" — my PR #744 merged — Release: patch`.
        # `·` is the separator the neighbouring `send` row already reserves
        # for structure (`_send_summary`'s `" · ".join`), and prose does not
        # contain it — measured at 1921 em-dashes against 89 interpuncts
        # (21.6:1) across this tree's markdown — so the two halves of one
        # cross-session conversation gain a shared punctuation vocabulary to go
        # with their mirrored icons, and the seam survives its own content.
        #
        # Two known residual collisions, both looked at in a rendered frame and
        # both judged safe, recorded so the next reader does not re-derive them:
        #
        # - A peer QUOTING a ledger row relays `·`-joined text, so a structural
        #   and a quoted separator can share a line. This is the em-dash problem
        #   at 21.6x lower frequency, and the quoted name still delimits the
        #   seam; it is not worth a third glyph.
        # - `·` is also `NOTICE_GLYPHS["info"]`, and `_SPINNER`'s docstring in
        #   this file records a real defect from that collision — a `"· "` head
        #   painted in the same dim ink at the same column as an info notice.
        #   This use does not repeat it: the notice's glyph LEADS its row in the
        #   icon column, while this one sits mid-row inside a card band the
        #   notice does not have, so the two never align.
        composed = f"{identity} · {snippet}" if snippet else identity
        summary = truncate_cells(composed, budget)
        # Fit RAW, then project the final line: truncating projected text can
        # place the cut inside an island and leave unmatched delimiters on a
        # pinned one-row receipt (M-1, the WakeBlock rule). The pid survives as
        # an LTR island exactly as it did through the namespace resolver.
        if self._summary_source_locale is not None:
            summary = localized_display(
                summary,
                source_locale=self._summary_source_locale,
                technical_literals=self._summary_literals,
            ).plain

        row = Text(no_wrap=True, overflow="ellipsis")
        if indent:
            row.append(" " * indent, style=dim)
        row.append(icon + " ", style=dim)
        row.append(name + " ", style=muted)
        # The identity/attention/preview run takes the META ink (`muted`), not
        # the separator `dim`: measured on the card's own grounds, `dim` sits
        # at 4.18:1 collapsed / 3.97:1 expanded — under the normal-text floor
        # for the 13px preview — while `muted` clears it (7.53:1 expanded) and
        # is the ramp step the receipt header already speaks (design D2, round
        # 1: use the existing metadata role, no palette change).
        row.append(summary, style=muted)
        if slot:
            used = cell_len(row.plain)
            pad = max(1, width - used - cell_len(slot))
            row.append(" " * pad, style=dim)
            row.append(slot, style=dim)
        balance_display_line(row)
        return row

    def _body_rows(self, body: int) -> list[str]:
        """The message body wrapped to ``body`` cells, paragraphs preserved.

        Same wrapping rule as :meth:`UserBlock._rows` (split on newlines first,
        wrap each paragraph, keep authored indentation) so a pasted snippet in
        a peer message keeps its shape."""
        rows: list[str] = []
        for paragraph in self._text.split("\n"):
            stripped = paragraph.lstrip(" ")
            indent = " " * min(len(paragraph) - len(stripped), max(body - 1, 0))
            room = max(body - len(indent), 1)
            rows.extend(indent + row if row else "" for row in wrap_cells(stripped, room))
        while len(rows) > 1 and not rows[0]:
            rows.pop(0)
        while len(rows) > 1 and not rows[-1]:
            rows.pop()
        return rows

    def _build_content(self, width: int) -> Text:
        """The card: one summary row, plus sender identity and body when open.

        The expansion answers the two questions the collapsed row cannot: WHO
        exactly (name, pid, model — the fields the old always-on header
        carried) and WHAT they said in full. The identity leads the body
        because it is the shorter, fixed-shape fact; a blank row separates
        them so a long message does not read as a continuation of the label.
        """
        from local_operator.tui.widgets.tool_card import truncate_cells

        row = self._build_row(width)
        if not self._expanded:
            self._chrome_rows = 1
            return row

        dim = Style(color=theme_mod.semantic_color("dim"))
        # The identity line is a HEADER, so it takes the middle step of the
        # ramp: summary `dim` -> identity `muted` -> body `fg`. Rendered at
        # `dim` it was the same ink as the summary row above it, so it read as
        # a dimmer continuation of the headline rather than as the header of
        # the block below, leaving the blank row to do all the structural work
        # on its own.
        header_style = Style(color=theme_mod.semantic_color("muted"))
        text_style = Style(color=theme_mod.semantic_color("fg"))
        # Floored at MIN_BODY so the wrap width and `_header`'s fit test
        # reason about the same minimum: unfloored this reached 1 cell and
        # turned a two-line note into 40 rows of one-character columns.
        inset, indent = self._detail_inset(width)
        line_width = max(width - 2 - inset, self.MIN_BODY)

        # Wrapped, not truncated: the identity is one paragraph, and at narrow
        # widths a truncated pid is worse than a second row — it is the field a
        # reader uses to address the peer back.
        chrome = 1
        for wrapped in wrap_cells(self._header(line_width), line_width) or [""]:
            row.append("\n" + indent, style=header_style)
            row.append(truncate_cells(wrapped, line_width), style=header_style)
            chrome += 1

        # A peer that sent nothing (or only whitespace) has no body worth
        # painting: `_body_rows` always returns at least one entry, so an empty
        # message rendered as a blank indented line under the blank separator —
        # an expand affordance that promised detail and delivered two rows of
        # whitespace. The identity line still justifies the expansion, since
        # the pid and model are exactly what the collapsed row cannot carry.
        #
        # Only TRAILING blanks are dropped, never interior ones: a blank row
        # between two paragraphs is the break the peer typed, and filtering
        # every empty row would silently reflow their message into one block.
        body_rows = self._body_rows(line_width)
        while body_rows and not body_rows[-1].strip():
            body_rows.pop()

        # The separator is appended ONLY once a body is known to follow, and
        # that ordering is the whole finding. Appending it first left an empty
        # card ending on a dangling "\n": Rich paints a row for it and
        # `str.splitlines()` does not count one, so the card painted 3 rows
        # while `_row_count`/`settled_rows()` reported 2 and `_chrome_rows`
        # (3) exceeded the row count it is supposed to index into. That is the
        # same self-contradiction about its own height that this class's
        # hostile-pid fix closed one commit earlier — a separator with nothing
        # under it is furniture for a body that does not exist.
        if body_rows:
            row.append("\n", style=dim)
            chrome += 1
        #: Everything above the body is the app's own furniture; the body is
        #: the peer's words. `copy_row_is_chrome` reads this, so a drag over an
        #: open receipt pastes the message and nothing else.
        self._chrome_rows = chrome

        for wrapped in body_rows:
            row.append("\n" + indent, style=text_style)
            row.append(truncate_cells(wrapped, line_width), style=text_style)
        return row

    def settled_rows(self) -> int:
        """Rows settled now: one collapsed, the whole card when expanded.

        The ``_finalized`` gate is defensive and cannot be observed False:
        ``__init__`` calls :meth:`finalize` unconditionally, so the block is
        finalized before any caller can hold a reference to it. Mutating the
        gate away therefore leaves the suite green — that is an EQUIVALENT
        mutant rather than a missing guard, so do not go hunting for a test to
        write for it. The gate stays because it is :class:`WakeBlock`'s
        contract for this method and the two ledger cards are read side by
        side; the count itself IS guarded, and a constant return goes red.
        """
        return self._row_count if self._finalized else 0

    def spans_multiple_rows(self) -> bool:
        """Exact: the card already tracks its own height, collapsed or not."""
        return self._row_count > 1


def _count_label(count: int) -> str:
    """A plain count in the active locale's digits (English stays raw)."""
    locale = active_locale()
    return str(count) if locale == "en" else format_number(count, locale)


def _markdown_rows(body: str, width: int) -> list[Text]:
    """Render UNTRUSTED markdown into styled rows ``width`` cells wide.

    Each source line is sanitized first (control sequences and Cf removed, the
    same rule as every other row on this spine) so a body cannot drive the
    terminal; Rich then lays out the markdown. Hyperlinks are OFF: a link in a
    third party's text is shown as its text and URL, never made a clickable
    OSC-8 target the reader did not choose. Any renderer failure degrades to
    the sanitized plain text, wrapped — the words are never lost.
    """
    from rich.markdown import Markdown

    clean = "\n".join(_sanitize_line(line) for line in body.split("\n"))
    # Chat bodies mean their single newlines (every chat surface keeps them),
    # where plain markdown would join them into one paragraph. A trailing
    # two-space hard break on each prose line keeps the author's lines; fenced
    # code is left byte-exact.
    fenced = False
    kept: list[str] = []
    for line in clean.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            kept.append(line)
        elif fenced or not line.strip():
            kept.append(line)
        else:
            kept.append(line.rstrip() + "  ")
    clean = "\n".join(kept)
    room = max(width, 1)
    try:
        from local_operator.tui.bindings import markdown_theme

        console = Console(
            width=room,
            color_system="truecolor",
            force_terminal=True,
            legacy_windows=False,
            no_color=False,
        )
        # The brand markdown ramp (inline code in ``signal``, purple bullets),
        # the same theme the app console pushes for the agent's own markdown
        # (design round 1 D6). Built per call from the CURRENT theme's tokens,
        # so a theme switch repaints bodies in the new ramp instead of Rich's
        # defaults (bold dim on an ANSI-black slab, 3.77:1 in light).
        console.push_theme(markdown_theme())
        lines = console.render_lines(
            Markdown(clean, hyperlinks=False, code_theme="ansi_dark"),
            console.options.update(width=room),
            pad=False,
        )
        rows: list[Text] = []
        for line in lines:
            text = Text()
            for segment in line:
                if segment.control:
                    continue
                text.append(segment.text, style=segment.style)
            text.rstrip()
            rows.append(text)
    except Exception:  # noqa: BLE001 — never lose the words to a layout bug
        rows = [Text(row) for row in wrap_cells(clean, room)]
    while rows and not rows[-1].plain.strip():
        rows.pop()
    while rows and not rows[0].plain.strip():
        rows.pop(0)
    return rows or [Text("")]


def _local_time_label(value: object) -> str:
    """``HH:MM`` local for today, else ``YYYY-MM-DD HH:MM``; "" if unparseable.

    ``value`` is the resolver's ISO-8601 UTC ``card.received_at``.
    """
    from datetime import datetime

    if not isinstance(value, str) or not value:
        return ""
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if moment.tzinfo is None:
        return ""
    local = moment.astimezone()
    same_day = local.date() == datetime.now().astimezone().date()
    return local.strftime("%H:%M" if same_day else "%Y-%m-%d %H:%M")


class TeamBridgeBlock(PeerMessageBlock):
    """A screened TEAM BRIDGE wake from a Radient org member, as its own card.

    Contract §13.4: a bridge wake is a NEW provenance kind and "must not
    overload the wake/peer types". It therefore REUSES the peer card's receipt
    mechanics wholesale — fold width, sender sanitizing, body preview, the
    expanded family — and differs only in what a reader (and any stylesheet or
    front-end matcher) keys on: its own classes and its own name column
    (``org`` instead of ``peer``). Structurally correct and deliberately not
    gold-plated: a designer round follows at review time for the visual pass.

    The transport guarantees the provenance: the custom type rides the peer
    delivery frame, is validated against the client-local allowlist at every
    hop, and reaches this branch only as ``TEAM_BRIDGE_MESSAGE_TYPE`` — an
    unknown kind is refused before a row exists, so this class never has to
    guess between "bridge" and "peer".
    """

    EXPANDED_CLASS = "bridge-expanded"
    tool_name = "org"

    #: A long admitted body is clamped to this many rendered rows when the card
    #: opens, with a "show more" row beneath (bridge-body design §7 PR 2). A
    #: receipt that opens onto a screenful of someone else's text pushes the
    #: conversation the reader was following off the top — the same reason the
    #: collapsed card is one row.
    BODY_CLAMP_ROWS = 12

    def __init__(
        self,
        body: str,
        sender: dict[str, object] | None = None,
        *,
        fold_width: int = 0,
        body_loader: Any = None,
        conversation: dict[str, Any] | None = None,
        vault_items: Sequence[Any] = (),
    ) -> None:
        # Set BEFORE the base constructor: it builds the first frame, and that
        # build reads these.
        #: Vault item pills the host-authored card names
        #: (``bridge_card_body.card_vault_items``): ids only, painted as one
        #: compact line each in the open card. Never a value or a grant.
        self._vault_items = tuple(vault_items)
        #: Zero-arg coroutine factory answering the resolver's ``{v, items,
        #: more}`` (``tui.bridge_card_body``). ``None`` = no local journal to
        #: key on, so the card keeps today's copy exactly.
        self._body_loader = body_loader
        self._card_body: dict[str, Any] | None = None
        self._body_loading = False
        # Each disclosure owns its resolver work. Cancellation alone is not an
        # authority boundary: a loader may finish after swallowing cancellation.
        self._body_generation = 0
        self._body_worker: Any = None
        self._body_show_all = False
        #: Row index (within the built content) of the show-more toggle, or -1.
        self._show_more_row = -1
        #: Whether ``_card_body`` came from the FULL resolver (hub consulted)
        #: rather than the local-only mount pass. The first open always runs
        #: the full pass once, so a hub-side delete or a hub-only body is seen.
        self._body_verified = False
        #: Source-line count of the admitted bodies (the show-more label, D4).
        self._source_lines = 0
        #: The pending re-read of a non-final answer while the card is open,
        #: and how many have run since the last final answer / open. Policy
        #: and its measured rationale: ``tui.bridge_card_body`` (re-read).
        self._reread_timer: Any = None
        self._reread_attempt = 0
        #: Where the message was sent (``bridge_card_body.card_conversation``),
        #: and the row facts the resolver answer carries (``card``: time and
        #: thread-reply), kept once any answer carried them. Never body text.
        self._conversation = conversation if isinstance(conversation, dict) else {}
        self._card_facts: dict[str, Any] = {}
        super().__init__(body, sender, fold_width=fold_width)
        # The peer class is the base's, not ours: a matcher keying on
        # ``peer-message-block`` must not paint an org card, and vice versa.
        self.remove_class("peer-message-block")
        self.add_class("team-bridge-block")

    # -- admitted body (bridge-body design §7 PR 2) ---------------------------

    def on_mount(self) -> None:
        """Resolve the body from LOCAL files as the card appears (design D1).

        WHY ON MOUNT. The operator's complaint was the collapsed card itself:
        every card read ``(no preview available)`` until opened one by one. The
        mount pass is ``local_only`` (the display store, holds and pending
        reservations; no network), so a transcript of hundreds of cards costs
        local reads only. A message nothing local knows reads "Open to load
        message" and is fetched from the hub when the card is opened — so a
        card from before this feature shows its body after one open.
        """
        if self._body_loader is not None and self._card_body is None:
            self._start_load(local_only=True)

    def _after_toggle(self) -> None:
        super()._after_toggle()
        if self._card_body is not None:
            # The header's state line depends on whether the card is open (the
            # offline retry advice, D8 / #4277 Q1), and ``_snippet`` is only
            # rebuilt when an answer lands, so a toggle re-derives it. The base
            # repaints right after this hook.
            header = self._header_text(self._card_body)
            if header:
                self._snippet = header
        if self._expanded:
            # A previous disclosure's admission is not current standing. Keep
            # its collapsed preview, but hide its body until this open resolves.
            self._body_verified = False
            if self._body_loader is not None and any(
                item.get("state") == "admitted"
                for item in (self._card_body or {}).get("items", [])
                if isinstance(item, dict)
            ):
                self._snippet = _bt(tui_bridge_card.body_loading())
            self._maybe_load_body()
        else:
            self._invalidate_body_load()
            self._cancel_reread()
            self._reread_attempt = 0

    def on_unmount(self) -> None:
        # The timer belongs to this widget; a removed card must not keep a
        # callback (or the resolver) alive. An in-flight worker is cancelled
        # by Textual with the widget.
        self._invalidate_body_load()
        self._cancel_reread()

    def _invalidate_body_load(self) -> None:
        self._body_generation += 1
        worker, self._body_worker = self._body_worker, None
        self._body_loading = False
        self._body_verified = False
        if worker is not None:
            worker.cancel()

    def _cancel_reread(self) -> None:
        timer, self._reread_timer = self._reread_timer, None
        if timer is not None:
            timer.stop()

    def _schedule_reread(self) -> None:
        """Ask again later while open and not final (``bridge_card_body``)."""

        from local_operator.tui.bridge_card_body import reread_delay

        self._cancel_reread()
        if not self.is_mounted:
            # Built for a test or a replay pass with no app: nothing to poll,
            # and a timer here would never run.
            return
        delay = reread_delay(self._reread_attempt)
        self._reread_attempt += 1
        try:
            self._reread_timer = self.set_timer(delay, self._reread)
        except Exception:  # noqa: BLE001 — unmounted (tests, replay build): nothing to poll
            self._reread_timer = None

    def _reread(self) -> None:
        self._reread_timer = None
        if not self._expanded or self._body_loader is None or self._body_loading:
            return
        # The last answer stays on screen while this runs: ``_card_body`` is
        # only replaced when the new answer lands, so nothing flashes back to
        # "Loading message…".
        self._start_load(local_only=False)

    def _needs_body(self) -> bool:
        """Fetch full standing for every disclosure, then poll nonfinal answers.

        Final answers stop polling only within the current open generation;
        collapse invalidates verification even for admitted or refused bodies.
        """
        if self._body_loader is None or self._body_loading:
            return False
        if not self._body_verified:
            return True
        items = (self._card_body or {}).get("items")
        if not isinstance(items, list) or not items:
            return self._card_body is None
        return any(item.get("state") not in ("admitted", "refused") for item in items)

    def _maybe_load_body(self) -> None:
        if self._needs_body():
            self._start_load(local_only=False)

    def _start_load(self, *, local_only: bool) -> None:
        self._body_loading = True
        generation = self._body_generation
        load = self._load_body(local_only=local_only, generation=generation)
        try:
            self._body_worker = self.run_worker(
                load,
                exclusive=True,
                group="bridge-card-body",
            )
        except Exception:  # noqa: BLE001 — unmounted (tests, replay build): no fetch
            load.close()
            self._body_loading = False

    async def _load_body(self, *, local_only: bool = False, generation: int | None = None) -> None:
        loader = self._body_loader
        result: dict[str, Any] | None
        try:
            result = await loader(local_only=local_only) if loader is not None else None
        except Exception:  # noqa: BLE001 — an unknown row/route is today's copy
            result = None
        # A retired worker must neither publish old standing nor clear a newer
        # disclosure's loading latch, even if the loader ignored cancellation.
        if generation is not None and generation != self._body_generation:
            return
        self._body_worker = None
        self.apply_card_body(result, verified=not local_only)

    def apply_card_body(self, result: dict[str, Any] | None, *, verified: bool = True) -> None:
        """Adopt one resolver answer and repaint (also the test seam).

        ``verified`` is False for the local-only mount pass, which keeps the
        first open's full resolve due.
        """
        from local_operator.tui.bridge_card_body import answer_is_final

        self._body_loading = False
        valid_answer = (
            isinstance(result, dict)
            and isinstance(result.get("items"), list)
            and all(isinstance(item, dict) for item in result["items"])
        )
        if not valid_answer and verified and not self._body_verified:
            # A failed fresh standing check cannot authorize a previous open's
            # body or header excerpt. Finish this attempt with existing unavailable
            # copy, not a recursive full read; the original failure below still
            # schedules the bounded backoff. Same-open poll failures retain their
            # own verified answer instead, without a loading flash.
            self._card_body = {
                "v": 1,
                "items": [{"state": "unavailable", "reason": "hub_unsupported"}],
                "more": 0,
            }
            self._snippet = self._header_text(self._card_body)
        if valid_answer and isinstance(result, dict) and isinstance(result.get("card"), dict):
            self._card_facts = result["card"]
        if valid_answer and isinstance(result, dict):
            self._card_body = result
            self._body_verified = self._body_verified or verified
            header = self._header_text(result)
            if header:
                self._snippet = header
        else:
            # Local-only failures and same-open poll failures keep their last
            # answer. Fresh full failures already discarded older standing above.
            self._card_body = self._card_body or {"v": 1, "items": [], "more": 0}
            self._body_verified = self._body_verified or verified
        self._refresh_row()
        if self._expanded and not self._body_verified:
            # Opened while the local-only mount pass was in flight: that open
            # hit the ``_body_loading`` latch in ``_needs_body`` and started
            # nothing, and no later event would — the card sat on "Loading
            # message…" until it was closed and reopened (#4238 review m1).
            # Only an OPEN card goes on to the hub; a closed one keeps the
            # mount pass local-only (D1).
            self._maybe_load_body()
        elif self._expanded and verified:
            # A full answer for an open card: keep asking until it is final.
            # A failed read (``result`` None) is not final either — the last
            # good answer stays painted and the next re-read tries again.
            if answer_is_final(result if valid_answer else None):
                self._cancel_reread()
                self._reread_attempt = 0
            else:
                self._schedule_reread()

    def _header_text(self, result: dict[str, Any]) -> str:
        """The collapsed header's text for a resolver answer, or "" to keep it.

        Built from whatever the resolver knows, so it never says "no preview"
        (D1): the first admitted body as an excerpt, else the first item's state
        in its HEADER form. In the no-name branch the receipt's subject leads,
        ``an organization member — <excerpt>`` (D2), so untrusted text never sits
        where the eye looks for the sender.
        """
        items = [item for item in result.get("items", []) if isinstance(item, dict)]
        if not items:
            return ""
        first = next(
            (
                item.get("body")
                for item in items
                if item.get("state") == "admitted" and isinstance(item.get("body"), str)
            ),
            None,
        )
        if first:
            # The excerpt is the body as RENDERED (markdown marks resolved,
            # then sanitized and flattened like the base preview), so it never
            # reads "**bold**" literally.
            rendered = _markdown_rows(first[:_SNIPPET_SOURCE_MAX_CHARS], 400)
            text = " ".join(" ".join(row.plain for row in rendered).split())
        else:
            text = self._state_line(items[0], header=True)
        if not text:
            return ""
        name, _quoted = self._sender_name()
        if name:
            return text
        from local_operator.team_bridge.card import GENERIC_CARD_SUBJECT

        return f"{GENERIC_CARD_SUBJECT} — {text}"

    # Textual dispatches ``on_focus``/``on_blur`` to EVERY class in the MRO
    # that defines one, so the base's handlers still run; calling them here
    # would run them twice. The repaint is DEFERRED: this subclass handler runs
    # before ``Widget._on_focus`` flips ``has_focus``, so an immediate rebuild
    # read the old value and the focused card never showed its hint (measured
    # in the round-2 frames).
    def on_focus(self, event) -> None:  # type: ignore[no-untyped-def]
        # The `` · m`` hint names a key that only works while THIS card has
        # focus (D4), so the label is repainted as focus arrives and leaves.
        if self._show_more_row >= 0:
            self.call_after_refresh(self._refresh_row)

    def on_blur(self, event) -> None:  # type: ignore[no-untyped-def]
        if self._show_more_row >= 0:
            self.call_after_refresh(self._refresh_row)

    def toggle_show_more(self) -> bool:
        """Flip the long-body clamp; False when there is nothing clamped."""
        if not self._expanded or self._show_more_row < 0:
            return False
        self._body_show_all = not self._body_show_all
        self._refresh_row()
        return True

    def on_key(self, event) -> None:  # type: ignore[no-untyped-def]
        # ``m`` is claimed ONLY while a clamp toggle is on screen; everywhere
        # else it still types into the composer like any printable key.
        if event.key == "m" and self.toggle_show_more():
            event.stop()
            event.prevent_default()
            return
        super().on_key(event)

    def on_click(self, event) -> None:  # type: ignore[no-untyped-def]
        """The show-more row toggles the clamp; every other click falls through.

        A claimed click calls ``prevent_default()`` as well as ``stop()``:
        Textual walks the MRO after this returns, and without it
        :meth:`ExpandableActionBlock.on_click` activated the same click and
        collapsed the card the user had just asked to see more of. Anything
        else returns without ``super()`` — the walk itself delivers it to the
        row's expand/collapse and the link opener exactly once each (see
        :meth:`TranscriptBlock.on_click`).
        """
        if (
            self._show_more_row >= 0
            and self._expanded
            and event.y == self._show_more_row
            and self.link_at(event.x, event.y) is None
        ):
            self.toggle_show_more()
            event.stop()
            event.prevent_default()
            return

    def _state_line(self, item: dict[str, Any], *, header: bool = False) -> str:
        """One item's state sentence; ``header`` picks the collapsed-row form."""
        state = item.get("state")
        if state == "pending":
            return _bt(tui_bridge_card.body_pending())
        if state == "held":
            hold = item.get("hold")
            if isinstance(hold, dict) and hold.get("class") == "transient":
                # A DELAY, not a decision (D3 / R4): screening has not run or
                # delivery has not finished, and nobody is deciding anything,
                # so "moderation" would be false (tool.py: DELAY IS NOT A HOLD).
                return _bt(
                    tui_bridge_card.header_held_transient()
                    if header
                    else tui_bridge_card.body_held_transient()
                )
            return _bt(tui_bridge_card.body_held())
        if state == "refused":
            return _bt(tui_bridge_card.body_refused())
        if state == "not_admitted":
            return _bt(tui_bridge_card.body_not_admitted())
        reason = item.get("reason")
        if reason == "signed_out":
            return _bt(tui_bridge_card.body_signed_out())
        if reason == "other_account":
            return _bt(tui_bridge_card.body_other_account())
        if reason == "not_member":
            return _bt(tui_bridge_card.body_not_member())
        if reason == "offline":
            # The body line's retry is "close and reopen"; on the collapsed
            # header the card is already closed, so it says "open" (D8). An
            # OPEN card's header sits right above that body line, so it keeps
            # the body's wording rather than contradicting it (#4277 Q1).
            return _bt(
                tui_bridge_card.header_offline()
                if header and not self._expanded
                else tui_bridge_card.body_offline()
            )
        if reason == "deleted":
            return _bt(tui_bridge_card.body_deleted())
        if reason == "not_loaded":
            # Only the local-only mount pass answers this; opening the card is
            # exactly the action that loads it, so an open card says it is
            # loading while that full pass runs.
            return _bt(
                tui_bridge_card.header_open_to_load() if header else tui_bridge_card.body_loading()
            )
        return _bt(tui_bridge_card.body_unavailable())

    def _resolved_rows(self, width: int) -> list[Text] | None:
        """The body region from the resolver answer, or None for today's copy.

        Also sets ``_source_lines``: the SOURCE line count of the admitted
        bodies, which the show-more label reports so its number is the same at
        any width (D4) — wrapped rows made one message read "12 of 30" at 110
        columns and "12 of 51" at 60.
        """
        dim = Style(color=theme_mod.semantic_color("dim"))
        # State lines ARE the answer the operator opened the card for, so they
        # take the header ink (``muted``, 6.58:1 light / 7.93:1 dark), not the
        # faintest token (D5). ``dim`` stays for the transient "Loading…".
        state_ink = Style(color=theme_mod.semantic_color("muted"))
        self._source_lines = 0
        if self._body_loader is None:
            return None
        if self._card_body is None or (self._expanded and not self._body_verified):
            return [Text(_bt(tui_bridge_card.body_loading()), style=dim)]
        items = [item for item in self._card_body.get("items", []) if isinstance(item, dict)]
        if not items:
            return None
        rows: list[Text] = []
        for index, item in enumerate(items):
            if index:
                rows.append(Text(""))
            body = item.get("body")
            if item.get("state") == "admitted" and isinstance(body, str):
                rows.extend(_markdown_rows(body, width))
                self._source_lines += len(body.rstrip("\n").split("\n"))
            else:
                rows.append(Text(self._state_line(item), style=state_ink))
        more = self._card_body.get("more")
        if isinstance(more, int) and more > 0:
            rows.append(Text(_bt(tui_bridge_card.body_more_messages(count=more)), style=state_ink))
        return rows

    def _build_content(self, width: int) -> Text:
        """The base card, with the resolved body in place of the receipt line.

        Identity header and copy semantics are the base's; only the BODY region
        changes, and only when a loader exists (otherwise byte-identical to the
        card this class always painted).
        """
        self._show_more_row = -1
        inset, _ = self._detail_inset(width)
        line_width = max(width - 2 - inset, self.MIN_BODY)
        resolved = self._resolved_rows(line_width) if self._expanded else None
        if resolved is None:
            row = super()._build_content(width)
            if self._expanded and self._vault_items:
                # No resolver (no local journal): the pills still belong on the
                # open card, after the receipt line; nothing changes without them.
                indent = self._detail_inset(width)[1]
                for pill in self._vault_items:
                    for line in self._vault_pill_lines(pill, line_width):
                        row.append("\n" + indent)
                        row.append_text(line)
            return row
        original = self._text
        # Build the base card with NO body so its identity header and chrome
        # accounting stay exactly the base's, then append our region.
        self._text = ""
        try:
            row = super()._build_content(width)
        finally:
            self._text = original
        dim = Style(color=theme_mod.semantic_color("dim"))
        warn = Style(color=theme_mod.semantic_color("warning"))
        indent = self._detail_inset(width)[1]
        row.append("\n", style=dim)
        row.append("\n" + indent, style=warn)
        row.append(_bt(tui_bridge_card.frame_untrusted()), style=warn)
        self._chrome_rows += 2
        context = self._context_line()
        if context:
            # Where and when, right under the caution and above the words: the
            # identity header names WHO, this names the conversation (and a
            # thread reply) and the time, so an open card reads as a complete
            # received message without leaving the transcript.
            row.append("\n" + indent, style=dim)
            row.append(context, style=Style(color=theme_mod.semantic_color("muted")))
            self._chrome_rows += 1
        for pill in self._vault_items:
            for line in self._vault_pill_lines(pill, line_width):
                row.append("\n" + indent, style=dim)
                row.append_text(line)
                self._chrome_rows += 1
        shown = resolved
        total = len(resolved)
        clamped = total > self.BODY_CLAMP_ROWS
        if clamped and not self._body_show_all:
            shown = resolved[: self.BODY_CLAMP_ROWS]
            # The last visible row says text continues below it (D4): at narrow
            # widths the clamp cut mid-sentence with no sign anything was hidden.
            last = shown[-1].copy()
            last.rstrip()
            if last.cell_len >= line_width:
                last.truncate(max(line_width - 1, 0))
            last.append("…", style=dim)
            shown = [*shown[:-1], last]
        for line in shown:
            row.append("\n" + indent)
            row.append_text(line)
        if clamped:
            label = (
                _bt(tui_bridge_card.body_show_less())
                if self._body_show_all
                else _bt(tui_bridge_card.body_show_more(total=self._source_lines or total))
            )
            if self.has_focus:
                # ``m`` is claimed only by the FOCUSED card (``on_key``); with
                # the composer focused it types an "m", so the hint would lie
                # (D4). A key glyph, not copy: nothing here to translate.
                label += " · m"
            row.append("\n" + indent, style=dim)
            row.append(label, style=Style(color=theme_mod.semantic_color("accent")))
            self._show_more_row = len(row.plain.splitlines()) - 1
        return row

    @staticmethod
    def _vault_pill_lines(pill: Any, width: int) -> list[Text]:
        """``Vault item · vit_…`` and a console link that is ALWAYS offered.

        The link is the human click target (the console shows metadata first and
        the value only on a separate deliberate click). The wire carries no item
        name, so a short item id is the identity. Design round 1 (D2): the bare
        ~110-cell URL used to be the only link, so below ~118 columns there was
        none at all, and it was plain text. Now, widest first:

        - ``label · <url>`` when the whole URL fits beside the label;
        - else ``label · Open in Radient console``, the label and the link text
          on two lines when even that does not fit, plus the full URL on its
          own line when it fits whole (to copy; a cut-off URL would not open).

        Every link segment carries ``link=url`` (OSC 8, and the transcript's
        own click-to-open, :meth:`TranscriptBlock.on_click`) in
        :func:`_card_link_style`. The label is ``muted`` metadata. Each line is
        fitted RAW-then-balanced so an Urdu island is never left open.
        """
        from local_operator.tui.widgets.tool_card import truncate_cells

        muted = Style(color=theme_mod.semantic_color("muted"))
        dim = Style(color=theme_mod.semantic_color("dim"))
        url = pill.console_url()
        link = _card_link_style(url)
        short = pill.item_id[:12]
        # D7: mark the cut only when there is one (ids are fixed-width today).
        shown = short + "…" if short != pill.item_id else short
        label = f"{_bt(tui_bridge_card.vault_item())} · {shown}"
        open_text = _bt(tui_bridge_card.vault_open_console())

        def fit(text: str, style: Style) -> Text:
            line = Text(truncate_cells(text, width), style=style)
            balance_display_line(line)
            return line

        for target in (url, open_text):
            if cell_len(f"{label} · {target}") <= width:
                line = Text(label, style=muted)
                line.append(" · ", style=dim)
                line.append(target, style=link)
                rows = [line]
                break
        else:
            rows = [fit(label, muted), fit(open_text, link)]
        if rows[0].plain.endswith(url):
            return rows
        return [*rows, *([Text(url, style=link)] if cell_len(url) <= width else [])]

    def _summary(self) -> tuple[str, str]:
        """The base row, with a ``Vault item`` cue LEADING the snippet (design D4).

        The pill and its console link exist only in the open card, so a
        collapsed card gave no sign there was anything to open. The cue leads
        the snippet because the row sheds from the right. Only on a NAMED
        sender's row: an unnamed one is projected as one catalogue run, and
        this already-projected cue inside it would double-isolate.
        """
        identity, snippet = super()._summary()
        if self._vault_items and self._summary_source_locale is None:
            cue = _bt(tui_bridge_card.vault_item())
            snippet = f"{cue} · {snippet}" if snippet else cue
        return identity, snippet

    def _context_line(self) -> str:
        """``<conversation>[ · thread reply][ · time]`` for an open card, or "".

        The conversation comes from the row's validated display receipt; the
        thread marker and time from the resolver answer's ``card`` object
        (``received_at`` ISO-8601 UTC). A channel reads ``#name`` like the
        receipt line elsewhere; the time is local clock time, with the ISO date
        in front when the message is not from today. Numerals and ISO dates are
        not copy, so only the words are catalogue keys.
        """
        parts: list[str] = []
        kind = self._conversation.get("kind")
        label = _sanitize_sender_field(self._conversation.get("label"))
        if kind == "channel" and label:
            parts.append(label if label.startswith("#") else f"#{label}")
        elif label:
            parts.append(label)
        elif kind == "dm":
            parts.append(_bt(tui_bridge_card.context_dm()))
        elif kind == "channel":
            parts.append(_bt(tui_bridge_card.context_channel()))
        elif kind == "group":
            parts.append(_bt(tui_bridge_card.context_group()))
        if self._card_facts.get("thread_reply") is True:
            parts.append(_bt(tui_bridge_card.context_thread_reply()))
        stamp = _local_time_label(self._card_facts.get("received_at"))
        if stamp:
            parts.append(stamp)
        return " · ".join(parts)

    def _sender_name(self) -> tuple[str, bool]:
        """The MEMBER the receiver validated, then their organization (§2).

        WHY THIS OVERRIDE EXISTS. ``team_bridge/card.bridge_card_sender``
        enriches the wake's sender dict from the provenance the RECEIVER holds
        (the member's display name and organization), but the inherited ladder
        reads only ``conversation_name`` / ``cwd`` / ``session_id`` — and a
        bridge wake carries none of them: the connector stamps the LOCAL owner's
        account id, which names the receiving side, never the human asking. So
        every org card fell through to the ``sender_unknown`` fallback and the
        row read "another session" — on the one card whose entire subject is
        that a HUMAN at another organization is asking, the identity column
        named no human at all (design round 1, D1: the identity-column half of
        that fix, landed as the enrichment without this reader).

        The organization rides the same slot as the name, in the form the design
        round asked for: §2 makes the human-organization distinction
        first-class, and a display name alone cannot say whose human this is.
        ``quoted`` is False here even though a member's name is not the app's
        guess — the flag marks a name a peer AUTHORED (see :meth:`_header`), and
        half of this string is the receiver's own validated provenance, so
        quoting it would read as one name a member had chosen.

        A sender dict with no display name keeps the inherited ladder exactly as
        it was, which is the carriage whose meta lacked the member fields.
        """
        name = _sanitize_sender_field(self._sender.get("name"))
        if not name:
            return super()._sender_name()
        organization = _sanitize_sender_field(self._sender.get("organization"))
        return (f"{name} ({organization})" if organization else name), False


def _card_link_style(url: str) -> Style:
    """The link ink on a card's ``$lo-surface``: underlined, OSC 8, AA-checked.

    ``signal`` is the transcript's link token (``SupplementBlock._link_style``),
    and ``accent`` is reserved for the live indicator and focus (design round
    1, D3: the vault pill painted ``accent``, 4.43:1 on the light card). Cards
    paint on ``surface``, not ``bg``, and the light ramp's ``signal`` measures
    4.49:1 there, just under the 4.5:1 AA floor for normal text. So the ink is
    MEASURED against the active theme: ``signal`` where it clears 4.5:1 on
    ``surface`` (dark 6.81:1), else ``fg`` (13.86:1 light) — the underline
    and the click target say "link" either way.
    """
    signal = theme_mod.semantic_color("signal")
    surface = theme_mod.semantic_color("surface")
    ink = signal if theme_mod.contrast(signal, surface) >= 4.5 else theme_mod.semantic_color("fg")
    return Style(color=ink, underline=True, link=url)


class TransferNoticeBlock(PeerMessageBlock):
    """The host's "credential received" notice, as one compact receipt row.

    Collapsed: ``Credential received · <sender> · saved as inbox.<hex8>…`` — what
    arrived, from whom, and the handle the agent uses, never a value. Open: a
    HUMAN view (design round 1, D1), not the agent's instructions: the sender
    and their account, that it was verified and saved as ``inbox.<hex8>…``
    with nobody reading the value, and that their agent has what it needs and
    nothing is asked of them. The agent's full notice (use and confirm steps)
    stays in :meth:`text`, byte-identical to what the model read.
    Every fact comes from the row's VALIDATED field set
    (``team_bridge.transfer_notice.validated_notice``), the same set the session
    re-rendered the model text from; an invalid set shows the stored body only.
    """

    # EXPANDED_CLASS stays the base's ``peer-expanded``: the stylesheet's
    # ``PeerMessageBlock.peer-expanded`` rule is what makes an open card
    # content-sized (a new class name pinned the open card at one row).
    tool_name = "vault"

    def __init__(self, details: Any, *, fold_width: int = 0) -> None:
        from local_operator.team_bridge import transfer_notice

        details = details if isinstance(details, dict) else {}
        self._notice = transfer_notice.validated_notice(details.get("transfer_notice"))
        body = (
            transfer_notice.notice_text(self._notice)
            if self._notice is not None
            else str(details.get("body") or "")
        )
        super().__init__(body, {}, fold_width=fold_width)
        self.remove_class("peer-message-block")
        self.add_class("transfer-notice-block")

    def _summary(self) -> tuple[str, str]:
        from local_operator.team_bridge import transfer_notice

        self._summary_literals = ()
        self._summary_source_locale = None
        identity = _bt(tui_bridge_card.transfer_received())
        if self._notice is None:
            return identity, self._snippet
        sender = _sanitize_sender_field(transfer_notice.sender_display(self._notice))
        full_name = self._notice["saved_name"]
        short_name = transfer_notice.short_saved_name(full_name)
        # `name` is a technical param: `_bt` makes it an LTR island in Urdu, and
        # the island validator admits printable ASCII only, so the value must be
        # the bare ASCII prefix (a trailing `…` raised and the row never painted).
        # The cut is marked AFTER projection, directly behind the value: inside
        # the island it trails the hex; outside it, the RTL run would paint it on
        # the island's left, where it reads as a cut at the head of the handle.
        # Every other locale gets the same bytes it had: `inbox.<hex8>…`.
        saved = _bt(tui_bridge_card.transfer_saved_as(name=short_name))
        if short_name != full_name:
            saved = saved.replace(short_name, short_name + "…", 1)
        return identity, " · ".join(part for part in (sender, saved) if part)

    def _sender_name(self) -> tuple[str, bool]:
        from local_operator.team_bridge import transfer_notice

        if self._notice is None:
            return "", False
        return _sanitize_sender_field(transfer_notice.sender_display(self._notice)), False

    def _identity_rows(self, width: int) -> list[str]:
        """``<name> · account <id>`` on one line when it fits, else two.

        Split at the separator rather than word-wrapped: the account phrase is
        projected copy (an Urdu island around the id), and a wrap inside it
        would cut the island.
        """
        assert self._notice is not None
        name = _sanitize_sender_field(self._notice["sender_label"])
        account = _bt(tui_bridge_card.transfer_account(account=self._notice["sender_account_id"]))
        joined = f"{name} · {account}" if name else account
        if cell_len(joined) <= width or not name:
            return [joined]
        return [name, account]

    def _human_rows(self, width: int) -> list[str]:
        """The open card's body: what happened, and that nothing is asked of them.

        Wrapped RAW, then projected per row (``wrapped_display_rows``), so the
        ``inbox.<hex8>`` island survives an Urdu wrap whole. The cut mark joins
        the handle after projection, inside its island, as in :meth:`_summary`,
        and one cell is held back for it so the row never overflows.
        """
        from local_operator.i18n.resolve import RTL_LOCALES
        from local_operator.team_bridge import transfer_notice
        from local_operator.tui.i18n_status import (
            technical_parameter_spans,
            wrapped_display_rows,
        )

        assert self._notice is not None
        full_name = self._notice["saved_name"]
        short_name = transfer_notice.short_saved_name(full_name)
        cut = short_name != full_name

        def rows_of(message: Any, cells: int, technical: tuple[str, ...]) -> list[str]:
            record = _bt_record(message)
            if record.source_locale not in RTL_LOCALES:
                return wrap_cells(record.text, cells)
            spans = technical_parameter_spans(record, message.params, technical)
            return wrapped_display_rows(record, cells, spans)

        saved = rows_of(
            tui_bridge_card.transfer_detail_saved(name=short_name),
            max(width - 1, 1) if cut else width,
            ("name",),
        )
        if cut:
            saved = [row.replace(short_name, short_name + "…", 1) for row in saved]
        return [*saved, *rows_of(tui_bridge_card.transfer_detail_agent(), width, ())]

    def _build_content(self, width: int) -> Text:
        """Collapsed: the base row. Open: identity, a blank row, the human body.

        Same ink ramp and chrome accounting as :meth:`PeerMessageBlock._build_content`
        (summary, ``muted`` identity, blank separator, ``fg`` body), so a drag
        over the open card copies the body sentences and not the app's labels.
        """
        if self._notice is None or not self._expanded:
            return super()._build_content(width)
        from local_operator.tui.widgets.tool_card import truncate_cells

        row = self._build_row(width)
        dim = Style(color=theme_mod.semantic_color("dim"))
        header_style = Style(color=theme_mod.semantic_color("muted"))
        text_style = Style(color=theme_mod.semantic_color("fg"))
        inset, indent = self._detail_inset(width)
        line_width = max(width - 2 - inset, self.MIN_BODY)

        def fitted(text: str, style: Style) -> Text:
            line = Text(truncate_cells(text, line_width), style=style)
            balance_display_line(line)
            return line

        chrome = 1
        for text in self._identity_rows(line_width):
            row.append("\n" + indent, style=header_style)
            row.append_text(fitted(text, header_style))
            chrome += 1
        row.append("\n", style=dim)
        self._chrome_rows = chrome + 1
        for text in self._human_rows(line_width):
            row.append("\n" + indent, style=text_style)
            row.append_text(fitted(text, text_style))
        return row


class HubMessageBlock(PeerMessageBlock):
    """An incoming parent/child message using the existing receipt ledger seat.

    Keeping a distinct subtype preserves source/direction and historical reply
    intent without pretending that a parent is a peer or an operator question.
    The inherited copy/render infrastructure keeps the complete body selectable.
    """

    tool_name = "hub"

    def __init__(self, body: str, details: dict[str, object], *, fold_width: int = 0) -> None:
        self.hub_details = details
        sender = details.get("sender")
        super().__init__(body, sender if isinstance(sender, dict) else {}, fold_width=fold_width)

    def restate_receipt(self, body: str, details: dict[str, object]) -> bool:
        """Adopt richer replay facts without replacing the reader's open row.

        The entry ID owns the receipt; body/sender/reply corrections are not a
        second delivery. Rebuild the inherited cached preview only when facts
        change, retaining expansion and source-anchor identity in place.
        """
        if self._text == body and self.hub_details == details:
            return False
        self._text = body
        self.hub_details = details
        sender = details.get("sender")
        self._sender = sender if isinstance(sender, dict) else {}
        self._snippet = " ".join(_sanitize_line(body[:_SNIPPET_SOURCE_MAX_CHARS]).split())
        self._refresh_row()
        return True

    def _sender_name(self) -> tuple[str, bool]:
        if self.hub_details.get("actor") == "operator":
            # The OPERATOR's own words to a child (docs/SUBAGENT_COMPOSER.md
            # §3.2). The row's `label`/`job_id` name the CHILD it was sent to,
            # which is the wrong answer to "who said this"; a bare label here
            # would read as the child's or the parent's words, since the
            # child's launch prompt is itself a user-role row.
            return str(tr("tui.subagent_composer")(tui_subagent_composer.actor_you())), False
        label = _sanitize_sender_field(self.hub_details.get("label"))
        job = _sanitize_sender_field(self.hub_details.get("job_id"))
        if label or job:
            return label or job, False
        name, quoted = super()._sender_name()
        if name:
            return name, quoted
        direction = self.hub_details.get("direction")
        return (
            "Parent"
            if direction == "to_child"
            else "Subagent" if direction == "to_parent" else "Hub"
        ), False

    def _intent(self, *, raw: bool = False) -> str:
        resolve = _raw_t if raw else _t
        return " · ".join(
            word
            for flag, word in (
                (
                    self.hub_details.get("expects_reply") is True,
                    resolve(tui_transcript.hub_reply_requested()),
                ),
                (self.hub_details.get("steer") is True, resolve(tui_transcript.hub_steered())),
            )
            if flag
        )

    def _summary(self) -> tuple[str, str]:
        identity, snippet = super()._summary()
        intent = self._intent(raw=True)
        record = _record_t(tui_transcript.hub_from(identity=identity))
        self._summary_source_locale = record.source_locale or "en"
        return (
            " · ".join(part for part in (record.text, intent) if part),
            snippet,
        )

    def _header(self, width: int | None = None) -> str:
        # Direction and job are advisory display facts, never chronology or a
        # fabricated parent ID. Reply-requested cannot assert a pending reply.
        parts = [super()._header(width), self._intent()]
        for key in ("direction", "job_id"):
            value = _sanitize_sender_field(self.hub_details.get(key))
            if value:
                parts.append(value)
        return " · ".join(part for part in parts if part)


class _SingleRowBarBlock(ExpandableActionBlock):
    """The plumbing every ONE-ROW bar in this ledger shares.

    Two bars stand over rows they hide: the receipt fold (:class:`QuietGroupBlock`)
    and the tool fold's turn/run/sub bars (:class:`FoldBarBlock`). Their rows say
    different things — a receipt family word and a count, versus a call tally and
    a right-aligned clock — but the MECHANICS are one contract, and a second copy
    of them is how the two bars come to disagree about the name column or the
    copy gutter once one of them is fixed:

    * the bar is always exactly one row (:meth:`spans_multiple_rows`), built by
      :meth:`_build_content` at the width the container published;
    * it paints its own width every time content is applied (:meth:`_refresh_row`),
      the ``WakeBlock`` ladder, so a detached build records the width it authored
      and a mounted row never flashes at the fallback;
    * the name column is the TRANSCRIPT's shared one (:meth:`_name_col`), which is
      what keeps a bar's name on the same cells as the tool rows beside it;
    * the copy gutter is the same field its row builder reserved (:meth:
      `copy_gutter`) — an over-count there eats the first character of the name;
    * every row is app chrome (:meth:`copy_row_is_chrome`), so a drag over a bar
      hands back nothing and the members' own rows carry their own copy.

    Subclasses set ``EXPANDED_CLASS``, build their one row in ``_build_content``,
    and populate ``_row_count``/``_applied_rows`` through the inherited
    :meth:`_refresh_row`. ``can_expand`` is theirs: a bar whose members cannot be
    revealed is not a bar.
    """

    _row_count = 1
    _applied_rows = -1
    _built_width = -1

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._row_count = 1
        self._applied_rows = -1
        self._built_width = -1

    def _build_content(self, width: int) -> Text:
        """The bar's one row at ``width``. Each bar owns its own grammar."""
        raise NotImplementedError

    def on_resize(self, event) -> None:  # type: ignore[no-untyped-def]
        """Re-fit the row at the new width — or at a new shared column.

        Same guard as the tool card and the sibling receipts: the width this
        row is laid out at and the ledger's shared column (see
        :meth:`ExpandableActionBlock._layout_moved`).
        """
        size = getattr(event, "size", None)
        if size is not None and not self._layout_moved(size.width):
            return
        self._refresh_row()

    def copy_gutter(self, index: int) -> int:
        """The icon field on the summary row, as built.

        The same count the sibling receipts use — a bar sits between tool
        rows, so a gutter measured against a different spine would eat the
        first character of its name when copied.
        """
        from local_operator.tui.widgets.tool_card import ToolCard

        if index != 0:
            return self._detail_inset(self._built_width)[0]
        return self._row_indent() + ToolCard.ICON_COLS

    def copy_row_is_chrome(self, index: int) -> bool:
        """Every row of a bar is the app's own furniture.

        A bar states counts and outcomes the app derived; the content it stands
        for lives on the members' own rows, which carry their own copy
        behaviour when open.
        """
        return True

    def refresh_row(self, width: int | None = None) -> None:
        """Repaint at the current width — the ledger's shared column moved."""
        self._refresh_row(width)

    def _refresh_row(self, width: int | None = None) -> None:
        """Rebuild the bar at its own width (the `WakeBlock` ladder)."""
        from local_operator.tui.widgets.tool_card import FALLBACK_WIDTH, row_body_width

        if width is not None and width > 0 and width == self._built_width:
            return
        width = self.fit_width(width)
        detached = False
        if width <= 0:
            try:
                width = self.app.console.width
            except Exception:
                width = FALLBACK_WIDTH
                detached = True
        content = self._build_content(width)
        self._row_count = max(1, len(content.plain.splitlines()))
        if detached:
            return
        self._built_width = width
        self._built_name_col = self._name_col(row_body_width(width, self.fold_depth))
        moved = self._row_count != self._applied_rows
        self._applied_rows = self._row_count
        was_finalized = self._finalized
        self._finalized = False
        try:
            self.set_content(content, layout=moved)
        finally:
            self._finalized = was_finalized

    def _name_col(self, width: int) -> int:
        """The ledger's shared name column, in cells (read from the view)."""
        from local_operator.tui.widgets.tool_card import NAME_COL, NAME_GROWTH_MIN_ROW

        parent = self.parent
        if isinstance(parent, TranscriptView) and width >= NAME_GROWTH_MIN_ROW:
            return parent.tool_name_col
        return NAME_COL

    @staticmethod
    def _count_label(count: int) -> str:
        # Existing EN frames used raw decimal counts and must stay byte-stable.
        # Other locales follow the shared formatter, not that compatibility pin.
        locale = active_locale()
        return str(count) if locale == "en" else format_number(count, locale)

    def settled_rows(self) -> int:
        """Rows settled now: always one — the bar does not grow."""
        return self._row_count if self._finalized else 0

    def spans_multiple_rows(self) -> bool:
        """Never: the bar's own rendered height is pinned at one row."""
        return False


class QuietGroupBlock(_SingleRowBarBlock):
    """One bar over a run of consecutive delivery receipts (design
    ``docs/design/quiet-turns.md`` §5, slice S5).

    WHERE IT SITS. The transcript draws one card per receipt; a run of >= 2
    receipts with nothing visible between them (tool rows may sit inside) is
    folded under this bar instead, and the member rows are hidden while it is
    collapsed — the shape the relay web's disclosure landed with (S4), so a
    dozen peer messages stop being a dozen cards. Opening it reveals the
    members IN PLACE, exactly as they paint at top level; the members are
    ordinary sibling blocks in this container, not children of this widget,
    and "folding" is their ``display`` being switched off (see
    :meth:`adopt_members`). That is also why the bar's own expansion authors
    no extra rows: its content is the same one line either way, and the
    geometry change a reader sees comes from the members appearing below it.

    THE FACTS. ``group`` is the client-derived :class:`QuietGroup` (family,
    count, senders, actions, failed — see ``tui/quiet_groups.py``, where the
    definition and its cross-client parity fixture live). The bar states the
    family word and the count, design §5's copy; ``partial`` is the head-cut
    verdict — the span's first loaded row is its own top edge and older rows
    may belong to it — stated as the trailing ``+`` the whole fleet uses
    ("at least N"; the count is a minimum). This surface states no span
    clause: no per-entry time reaches its rows (see the quiet_groups module
    doc), so the clause is absent rather than fabricated.

    THE LATCH. A closed group's facts freeze because later appends land
    outside its boundary; an OPEN tail group grows through
    :meth:`restate_group` while its one line, and the reader's expansion
    state, are untouched (the jitter rule the ``qg:`` key documents).

    The collapsed bar is app chrome from end to end — it carries no message
    text of its own — so every row of it is :meth:`copy_row_is_chrome`; a
    drag over the bar hands back nothing, and the members' own rows carry
    their own copy behaviour when open.
    """

    EXPANDED_CLASS = "quiet-group-expanded"
    #: The veto this bar holds over its members while collapsed. One row
    #: belongs to at most one bar at a time (adoption replaces the member list
    #: and every removal hands its rows back first), so one shared name cannot
    #: mistake another bar's veto for its own; the tool-fold layer uses its
    #: own.
    FOLD_VETO = "quiet-group"

    def __init__(self, group: QuietGroup, *, partial: bool = False, fold_width: int = 0) -> None:
        super().__init__()
        #: The derived facts. Replaced wholesale by :meth:`restate_group` as
        #: the open tail grows; a closed group's is never touched again.
        self.group = group
        #: Whether the count is a minimum (see the class docstring). Carried
        #: BESIDE the group because the verdict is the caller's, not something
        #: the facts can re-derive — this surface's times are always unknown,
        #: so ``first_ts is None`` cannot tell head-cut from no-times.
        self.partial = partial
        #: The run's member blocks, in order (adopted at formation; grown by
        #: :meth:`admit_member`). See the class docstring for why they stay
        #: siblings.
        self._members: list[TranscriptBlock] = []
        self._work_identity: WorkGroupIdentity | None = None
        self._expanded = False
        self._hovered = False
        self._focused = False
        #: The name column's word for this bar. An INSTANCE attribute (the
        #: family is per-group), which is why it is set here rather than as a
        #: class constant like the single-kind receipts'.
        self.tool_name = group.family
        # Before the first row build (see `UserBlock.__init__`).
        self.set_fold_hint(fold_width)
        self._refresh_row()
        self.finalize()

    # -- the fold's own lifecycle ---------------------------------------------

    def members(self) -> tuple[TranscriptBlock, ...]:
        """The blocks this bar stands for, in reading order (read-only)."""
        return tuple(self._members)

    def restate_group(self, group: QuietGroup) -> None:
        """Re-state the facts after the open tail grew.

        The count is the only thing that moves on the bar; the family can only
        widen (to ``mixed``), and the reader's expansion state is not touched —
        the append must not re-collapse a group the reader opened (design §5:
        "single-line bar, no geometry change").
        """
        self.group = group
        self._refresh_work_identity()
        self._refresh_row()

    def admit_member(self, block: TranscriptBlock) -> None:
        """Fold one more row into the group (an open tail's append)."""
        self._members.append(block)
        if not self._expanded:
            self._fold_member(block, folded=True)

    def adopt_members(
        self, members: Sequence[TranscriptBlock], *, expanded: bool | None = None
    ) -> None:
        """Take the run's member blocks and fold them away.

        Called once at formation (by the tracker or the replay fold); the bar
        starts collapsed, so every member is hidden here. ``display`` rather
        than ``remove``: a member stays mounted and retained — the fold is a
        visibility switch, so expanding is exact and cheap, and the
        transcript's own bookkeeping (`_blocks`, the shared name column, the
        copy machinery) keeps holding the rows it always did.
        """
        self._members = list(members)
        if expanded is not None:
            self._expanded = expanded
            self.set_class(expanded, self.EXPANDED_CLASS)
        self._refresh_work_identity()
        self._sync_member_visibility()
        if any(
            getattr(getattr(member, "internal_work_membership", None), "owner_evidence", None)
            == "loaded-user-tool-interval"
            for member in members
        ):
            # Formation and adoption complete before paint; a contextual tool-only
            # group must never paint the legacy receipt-count placeholder.
            self._refresh_row()

    def _refresh_work_identity(self) -> None:
        self._work_identity = identity_of_work_group(
            self.group, self._members, expanded=self._expanded
        )
        # "mixed" is the shipped receipt-family label. A tool-only owned
        # stretch must not claim to be messages; use neutral local chrome.
        self.tool_name = (
            "work"
            if self._work_identity is not None and self._work_identity.user_id is not None
            else self.group.family
        )

    def _sync_member_visibility(self) -> None:
        """Members follow the bar's expansion state, in both directions."""
        for member in self._members:
            self._fold_member(member, folded=not self._expanded)

    def _fold_member(self, member: TranscriptBlock, *, folded: bool) -> None:
        """Hold or drop THIS bar's veto on one member, then repaint it."""
        if folded:
            member.fold_vetoes.add(self.FOLD_VETO)
        else:
            member.fold_vetoes.discard(self.FOLD_VETO)
        member.sync_display()

    def release_members(self, members: Sequence[TranscriptBlock]) -> None:
        """Hand rows back to the transcript, keeping any other fold's veto."""
        for member in members:
            self._fold_member(member, folded=False)

    def _after_toggle(self) -> None:
        """The base's toggle seam: the members ARE this row's expansion."""
        self._sync_member_visibility()

    # -- builders (the ledger contract, shared with the other receipt rows) --

    def can_expand(self) -> bool:
        """Always: the collapsed line stands for the receipts behind it."""
        return True

    def _summary_ink(self) -> str:
        """A receipt's band: the same dim the wake and monitor rows use."""
        return "dim"

    def _summary_text(self) -> str:
        """The bar's one sentence: ``messages · 12`` (``12+`` when cut).

        The design's copy table leads with the family word (``Peer messages``)
        and the name column already states it — ``peer`` reads straight into
        ``messages · 12`` — so the phrase is not repeated on the row. The
        count carries the shared minimum marker when the head is cut.
        """
        from local_operator.tui.internal_work_membership import owned_work_clauses

        records = [work_record_of_block(block) for block in self._members]
        memberships = {
            record.source_id: block.internal_work_membership
            for record, block in zip(records, self._members, strict=True)
            if block.internal_work_membership is not None
        }
        self._summary_source_locale = None
        clauses = owned_work_clauses(records, memberships, partial=self.partial)
        if clauses is not None:
            return " · ".join(clauses)
        count = self._count_label(self.group.count) + ("+" if self.partial else "")
        message = _record_t(tui_transcript.group_messages(count=count))
        self._summary_source_locale = message.source_locale or "en"
        parts = [message.text]
        # ICU selects the locale's noun form with the number, but the count label
        # stays the existing raw decimal text; formatting that selector would add
        # thousands separators and change already-reviewed English frame bytes.
        # State the work whenever the group HAS work, not only when the
        # derivation's `mixed_actions` threshold fires. The design's fact shape
        # (docs/design/quiet-turns.md §5) defines `actions` as "n non-quiet tool
        # rows" with no gate, and the acceptance asks the summary to carry the
        # KINDS the fold hides: `mixed_actions` (>=3 real tools) left a 1-2 tool
        # run reading `messages · 2` while expanding to five rows including an
        # outbound `send wake` — a reader who counts got 5 != 2 (design round 1,
        # D-1). Gated on a NONZERO count so a group with no work never states
        # `0 actions`; the one-row guarantee is in `_build_row`'s truncation.
        if self.group.actions:
            parts.append(
                _raw_t(
                    tui_transcript.group_actions(
                        count=self.group.actions, label=self._count_label(self.group.actions)
                    )
                )
            )
        if self.group.reply_requested:
            parts.append(
                _raw_t(
                    tui_transcript.group_reply_requested(
                        count=self.group.reply_requested,
                        label=self._count_label(self.group.reply_requested),
                    )
                )
            )
        if self.group.steered:
            parts.append(
                _raw_t(
                    tui_transcript.group_steered(
                        count=self.group.steered, label=self._count_label(self.group.steered)
                    )
                )
            )
        return " · ".join(parts)

    def _build_row(self, width: int) -> Text:
        """The single summary row — the one-row guarantee lives here."""
        from local_operator.tui.glyphs import display_name, tool_icon
        from local_operator.tui.widgets.tool_card import (
            _SUMMARY_FLOOR,
            COLLAPSE_HINT,
            EXPAND_HINT,
            row_body_width,
            row_indent,
            truncate_cells,
        )

        dim = Style(color=theme_mod.semantic_color("dim"))
        muted = Style(color=theme_mod.semantic_color("muted"))
        indent = row_indent(width, self.fold_depth)
        width = row_body_width(width, self.fold_depth)

        icon = tool_icon(self.tool_name)
        label = display_name(self.tool_name)
        name_budget = width - 4  # icon, its space, name's trailing space, 1 cell of summary
        summary = self._summary_text()
        if name_budget < 2:
            row = Text(no_wrap=True, overflow="ellipsis")
            if indent:
                row.append(" " * indent, style=dim)
            row.append(icon + " ", style=dim)
            return row

        name_col = min(self._name_col(width), name_budget)
        name = truncate_cells(label, name_col)
        name = name + " " * max(0, name_col - cell_len(name))
        prefix_cells = 2 + name_col + 1

        slot = ""
        remaining = max(0, width - prefix_cells)
        if self._hovered or self._focused:
            offer = COLLAPSE_HINT if self._expanded else EXPAND_HINT
            if remaining - (cell_len(offer) + 1) >= _SUMMARY_FLOOR:
                slot = offer
        slot_cells = cell_len(slot) + 1 if slot else 0
        budget = max(0, remaining - slot_cells)
        summary = truncate_cells(summary, budget)
        if self._summary_source_locale is not None:
            summary = localized_display(summary, source_locale=self._summary_source_locale).plain

        row = Text(no_wrap=True, overflow="ellipsis")
        if indent:
            row.append(" " * indent, style=dim)
        row.append(icon + " ", style=dim)
        row.append(name + " ", style=muted)
        # The summary clause states what the fold HIDES, so it is the one span
        # on this row a reader must be able to read: `dim` on the bar band
        # measured 4.18:1 and failed AA, while `muted` on the same band is
        # 7.93:1 (design round 1, D-3). The icon and hint keep `dim` — a
        # separator/tint role, not content — so sibling ink is unchanged.
        row.append(summary, style=muted)
        if slot:
            used = cell_len(row.plain)
            pad = max(1, width - used - cell_len(slot))
            row.append(" " * pad, style=dim)
            row.append(slot, style=dim)
        balance_display_line(row)
        return row

    def _build_content(self, width: int) -> Text:
        """The bar itself: the same one row, expanded or not (see the
        class docstring — the expansion is the members' reveal)."""
        return self._build_row(width)


#: Repaint cadence for a live fold bar's elapsed reading: the same 1 Hz the tool
#: row's own clock runs at, so the bar and the card under it never disagree by a
#: visible second.
LIVE_CLOCK_S = 1.0


class FoldBarBlock(_SingleRowBarBlock):
    """One bar over a fold: a turn's before-answer span, a run, a sub-group.

    THE LAYER OWNS THE FACTS. This widget paints one row and answers three
    gestures; :class:`~local_operator.tui.tool_fold.ToolFoldLayer` derives what
    it says and decides what it hides. The split is what keeps the live path and
    replay identical: both derive the outline from the blocks on hand, so the
    bar's count, kinds, failures and clock never depend on which event stream
    happened to build it.

    WHAT THE ROW SAYS, left to right: the disclosure mark in the ledger's ICON
    column (the same cell a tool row spends on its identity glyph, so a bar reads
    as part of the column), the name column the tool rows share, the summary
    clause, an optional ``expand``/``collapse`` offer while hovered or focused,
    and a right-aligned clock in the Duration column. A live run replaces the
    clock with ``◐ <tool> <summary> <elapsed>`` — the one thing on this row that
    moves, and the reason it owns a 1 Hz timer.

    THE SUMMARY IS THE DESIGN'S GRAMMAR, not a second copy of it: ``N actions ·
    kind, kind +M · ✗ K failed`` comes from ``tool_outline.summary_clauses``,
    which drops kinds before the failure count and never touches the time (the
    time is not in that text — it is the right-aligned cell this row reserves
    first). A same-tool sub-group says ``×N`` where the count would be, because
    its name column already states WHICH tool.

    ONE ROW EITHER WAY. Opening a bar is the members' reveal, never this row's
    growth: the bar authors one line in both states (see the class docstring of
    the receipt bar beside it, which is the same shape), so toggling cannot move
    the viewport by a wrapped line.

    KEYS. ``enter``/``space`` toggle (inherited), ``up``/``down`` walk the
    visible ledger (inherited, and the view asks this layer for the order),
    ``left`` closes or steps OUT to the parent bar, ``right`` opens or steps INTO
    the first child, ``f``/``F`` jump to the next/previous failed call (opening
    every bar over it and focusing the call), and ``+``/``-`` open every level
    of the focused turn or put it back to its defaults.

    THE PRINTABLE KEYS ARE CLAIMED HERE AND NOWHERE ELSE. A printable binding on
    a focused row is excluded from the composer passthrough
    (:meth:`ExpandableActionBlock.on_key`), so while a FOLD BAR holds focus the
    characters ``f``, ``F``, ``+`` and ``-`` run these actions instead of typing.
    That is the design's deliberate exception — a reader standing on a bar is
    navigating the ledger, not writing — and it is scoped to this class: a
    ToolCard binds none of them, so typing a sentence that starts with ``f`` or
    ``+`` on a focused TOOL row still lands in the composer. A future printable
    binding anywhere in this hierarchy must make the same choice consciously.
    Escape never closes a fold (there is no binding for it): it still stops the
    agent or leaves a mode, which is the one meaning it has everywhere else.
    """

    EXPANDED_CLASS = "fold-bar-expanded"

    BINDINGS = [
        Binding("left", "fold_out", "Close, or out to the parent", show=False),
        Binding("right", "fold_in", "Open, or into the first child", show=False),
        Binding("f", "jump_failed", "Next failed call", show=False),
        Binding("F", "jump_failed_previous", "Previous failed call", show=False),
        Binding("plus", "expand_turn", "Open this turn", show=False),
        Binding("minus", "collapse_turn", "Back to defaults", show=False),
    ]

    def __init__(self, key: str, layer: "ToolFoldLayer", *, fold_width: int = 0) -> None:
        super().__init__()
        self.key = key
        #: The layer's nesting depth for this bar's ROW inset. Slice 5 threads
        #: it through ``row_indent``; today it only orders sibling bars mounted
        #: at one anchor (a turn bar before the run bar inside it).
        self.depth = 0
        #: Every fold bar draws at the fold's one bar column: two cells deeper
        #: than prose, the same inset a plain tool row takes. A bar inside an
        #: open bar does NOT nest further — the design's grid has two columns
        #: (bars and steps; rows revealed under a bar), not a ruler, and a run
        #: bar stepping in beside its turn bar read as a second kind of row.
        self.fold_depth = 1
        self._layer = layer
        #: ``turn`` | ``run`` | ``sub`` — the only thing that changes the row's
        #: grammar. The name is resolved per BUILD from this token, so a live
        #: language switch repaints the word with no restate.
        self._kind = "run"
        self._tool_name = ""
        #: The name column's text, decided by the layer (the run bar's word is
        #: mode-dependent: By turn names it, By response's layout B does not).
        self._label = ""
        self._facts: ToolFacts | None = None
        #: Whether the turn this bar lives in produced NO answer: the only
        #: state where the failure clause earns danger ink (a failure on an
        #: answered turn is history, not alarm).
        self._noanswer = False
        #: The running call whose progress this bar reports, if one is under
        #: it. Held as the CARD so the clock is its own reading: the bar and the
        #: row then cannot disagree about how long the call has been going, and
        #: a card that cannot date itself shows no number rather than a zero.
        self._live_card: ToolCard | None = None
        self._live_summary = ""
        #: The completion-gate segment a ``verify`` bar stands for, else None.
        #: When it is set the row's name column is the segment's own state word
        #: (``verify…`` / ``verified`` / ``stopped``) and the summary gains the
        #: edits clause it carries.
        self._verification: object | None = None
        #: Whether opening this bar reveals anything: a verify bar whose segment
        #: has no row yet is a progress row, not a fold.
        self._expandable = True
        self._clock: Timer | None = None
        self._expanded = False
        self._hovered = False
        self._focused = False
        self.set_fold_hint(fold_width)
        self._refresh_row()
        self.finalize()

    # -- the layer's vocabulary ------------------------------------------------

    @property
    def kind(self) -> str:
        """``turn`` | ``run`` | ``sub``: which grammar this bar's row speaks."""
        return self._kind

    def restate(
        self,
        *,
        kind: str,
        depth: int,
        tool_name: str,
        label: str,
        facts: ToolFacts,
        noanswer: bool,
        live: ToolCard | None,
        live_summary: str,
        verification: object | None = None,
    ) -> None:
        """Take the layer's latest derivation. Rebuilds only what moved."""
        fold_depth = 2 if kind == "sub" else 1
        changed = (
            kind != self._kind
            or depth != self.depth
            or fold_depth != self.fold_depth
            or tool_name != self._tool_name
            or label != self._label
            or facts != self._facts
            or noanswer != self._noanswer
            or verification != self._verification
        )
        self._kind = kind
        self.depth = depth
        self.fold_depth = fold_depth
        self._tool_name = tool_name
        self._label = label
        self._facts = facts
        self._noanswer = noanswer
        self._verification = verification
        self._expandable = verification is None or bool(getattr(verification, "coverable", ()))
        live_changed = live is not self._live_card or live_summary != self._live_summary
        self._live_card = live
        self._live_summary = live_summary
        if live_changed:
            self._sync_clock()
        if changed or live_changed:
            self._refresh_row()

    def set_open(self, open: bool) -> None:  # noqa: A002 - the reader's state, not a builtin use
        """Paint the reader's open/closed state (the layer applies its veto)."""
        if open == self._expanded:
            return
        self._expanded = open
        self.set_class(open, self.EXPANDED_CLASS)
        self._refresh_row()

    def retire(self) -> None:
        """Stop the clock before the layer unmounts this bar."""
        self._stop_clock()

    # -- ExpandableActionBlock's contract --------------------------------------

    def can_expand(self) -> bool:
        """Always: the layer only creates a bar that hides rows.

        Except a verify bar whose segment has produced nothing yet: it is a
        progress row (``verify… ◐ 4s``), so there is nothing to open.
        """
        return self._expandable

    def _after_toggle(self) -> None:
        """The reader's choice outranks every default from here on."""
        self._layer.note_bar_toggled(self)

    def action_fold_out(self) -> None:
        """Left: close this bar, or — already closed — go out to its parent."""
        if self._expanded:
            self.activate()
            return
        parent = self._layer.parent_bar(self.key)
        if parent is not None:
            parent.focus()

    def action_fold_in(self) -> None:
        """Right: open this bar, or — already open — step into its first child."""
        if not self._expanded:
            self.activate()
            return
        child = self._layer.first_child(self.key)
        if child is not None:
            child.focus()

    def action_jump_failed(self) -> None:
        """``f``: the next failed call after this bar, opening the levels over it."""
        self._layer.jump_failed(1)

    def action_jump_failed_previous(self) -> None:
        """``F``: the previous failed call, opening the levels over it."""
        self._layer.jump_failed(-1)

    def action_expand_turn(self) -> None:
        """``+``: open every bar of the turn this bar belongs to."""
        self._layer.set_turn_open(self, True)

    def action_collapse_turn(self) -> None:
        """``-``: drop this turn's explicit choices — its defaults come back."""
        self._layer.set_turn_open(self, False)

    def on_mount(self) -> None:
        """Start the clock for a bar mounted already reporting a live call.

        The common path is a bar the layer created during a live turn: it is
        restated and THEN mounted, so `restate`'s sync found `is_mounted` False
        and started nothing — and Textual marks a widget mounted only after the
        Mount event has been dispatched, so this callback runs with
        `is_mounted` still False. Syncing here therefore ALSO starts nothing.
        One deferred refresh is what actually arms the 1 Hz repaint; without it
        a live bar's elapsed reading froze at the value it mounted with while
        the call's own row under it advanced (R2-4).
        """
        self.call_after_refresh(self._sync_clock)

    def on_unmount(self) -> None:
        self._stop_clock()

    # -- the row --------------------------------------------------------------

    def _row_name(self) -> str:
        """The name column's text, resolved by the layer and painted as given."""
        if self._kind == "verify":
            return self._verify_word()
        return self._label

    def _verify_word(self) -> str:
        """The verify bar's name column: the segment's state, as keyed copy.

        Resolved per BUILD like the turn bar's word, so a live language switch
        repaints it with no restate. ``verified`` is the settled-and-closed
        case; ``stopped`` is a settled segment with no closing summary.
        """
        state = getattr(self._verification, "state", "verified")
        if state == "live":
            return _fold_t(tui_transcript_fold.verify_live())
        if state == "stopped":
            return _fold_t(tui_transcript_fold.verify_stopped())
        return _fold_t(tui_transcript_fold.verify_done())

    def _clauses(self, budget: int) -> tuple[Clause, ...]:
        """The summary grammar for this bar's kind, fitted to ``budget`` cells.

        The budget is decided by :meth:`_build_row`, because only it knows the
        width the row really has after the name column, the offer and the
        right-aligned clock have taken their cells.

        A same-tool sub-group does NOT use the turn/run grammar: its name column
        already says WHICH tool, so the count clause is ``×N`` and the tally
        follows. Every other bar delegates to ``tool_outline.summary_clauses``,
        which is the ONE implementation of "drop kinds before the tally, then
        shed the tally's word, never the tally".
        """
        facts = self._facts
        if facts is None:
            return ()
        if self._kind == "sub":
            for compact in (False, True):
                clauses = [
                    Clause(
                        _fold_t(tui_transcript_fold.times(label=self._count_label(facts.count))),
                        "muted",
                    )
                ]
                if facts.failed:
                    tally = (
                        self._failed_text_compact(facts.failed)
                        if compact
                        else self._failed_text(facts.failed)
                    )
                    clauses.append(Clause(" · ", "dim"))
                    clauses.append(Clause(tally, "danger" if self._noanswer else "failed_muted"))
                if clauses_cells(clauses) <= budget:
                    return tuple(clauses)
            return self._floor_clauses()

        def plural(count: int) -> str:
            return _raw_t(tui_transcript.group_actions(count=count, label=self._count_label(count)))

        if self._kind == "verify":
            return self._verify_clauses(budget, plural)

        return summary_clauses(
            facts,
            budget,
            self._noanswer,
            plural=plural,
            failed=self._failed_text,
            failed_compact=self._failed_text_compact,
            kind_word=self._kind_word,
        )

    def _verify_clauses(self, budget: int, plural: Callable[[int], str]) -> tuple[Clause, ...]:
        """The verify bar's summary: closure first, then the shared grammar.

        A stopped segment closed by the operator says so before it counts
        anything (``by you · 2 actions · shell``); a verified one states no such
        word. The count/kinds/edits/tally ladder is
        :func:`summary_clauses` — the same one every other bar uses — so a
        narrow verify row sheds its kinds exactly like a turn row. A gate that
        ran no tool states nothing: ``▸ verified  4s`` is the whole row.
        """
        facts = self._facts
        if facts is None:
            return ()
        clauses: list[Clause] = []
        if getattr(self._verification, "state", "") == "stopped" and getattr(
            self._verification, "by_user", False
        ):
            clauses.append(Clause(_fold_t(tui_transcript_fold.verify_by_you()), "muted"))
        if not facts.count:
            return tuple(clauses)
        lead = clauses_cells(clauses)
        summary = summary_clauses(
            facts,
            max(0, budget - lead - (3 if clauses else 0)),
            self._noanswer,
            plural=plural,
            failed=self._failed_text,
            failed_compact=self._failed_text_compact,
            kind_word=self._kind_word,
            edits=int(getattr(self._verification, "edits", 0) or 0),
            edits_label=self._edits_text,
        )
        if clauses and summary:
            clauses.append(Clause(" · ", "dim"))
        return tuple(clauses) + tuple(summary)

    def _edits_text(self, edits: int) -> str:
        return _fold_t(tui_transcript_fold.verify_edits(count=edits))

    def _floor_clauses(self) -> tuple[Clause, ...]:
        """The least a bar's summary may say: its count and a COMPACT tally.

        Read by ``_build_row`` to decide how much the name column may claim
        before it starts costing the failure count (U10's ladder: the name goes,
        then the kinds, then the tally's word). It is NOT
        ``summary_clauses(facts, 0)``: that answers "what fits in nothing", which
        is the tally alone, and a floor of two cells would let the name column
        claim cells the action count needs.
        """
        facts = self._facts
        if facts is None:
            return ()
        role = "danger" if self._noanswer else "failed_muted"
        if self._kind == "verify" and not facts.count:
            # A gate that ran no tool has no count to protect: the floor is the
            # closure word only (or nothing), never "0 actions".
            return ()
        if self._kind == "sub":
            lead = _fold_t(tui_transcript_fold.times(label=self._count_label(facts.count)))
        else:
            lead = _raw_t(
                tui_transcript.group_actions(
                    count=facts.count, label=self._count_label(facts.count)
                )
            )
        clauses = [Clause(lead, "muted")]
        if facts.failed:
            clauses.append(Clause(" · ", "dim"))
            clauses.append(Clause(self._failed_text_compact(facts.failed), role))
        return tuple(clauses)

    def _kind_word(self, tool_name: str) -> str:
        """A tool's short noun on the summary: localized, never a raw MCP name.

        The builtin nouns say what the tool DOES (``bash`` is a shell), and they
        are catalogue copy so the seven shipped locales read them too. An MCP
        tool has no catalogue noun, and its minted name (``mcp__linear_create…``)
        is a wire identifier; it folds through the same display-name path the
        tool row's own name column uses.
        """
        from local_operator.tui.glyphs import display_name

        short = {
            "bash": tui_transcript_fold.kind_shell(),
            "task": tui_transcript_fold.kind_subagents(),
            "hub": tui_transcript_fold.kind_messages(),
            "send": tui_transcript_fold.kind_messages(),
        }.get(tool_name)
        return _fold_t(short) if short is not None else display_name(tool_name)

    def _failed_text(self, failed: int) -> str:
        return _fold_t(tui_transcript_fold.failed(label=self._count_label(failed)))

    def _failed_text_compact(self, failed: int) -> str:
        """The tally with its noun shed: ``✗3``.

        The last rung before the count goes (U10). No catalogue entry: the glyph
        and the number are the whole clause, and a translated noun is exactly
        what this form exists to spend on the count instead. The glyph comes
        from :data:`ToolCard.ICON_ERROR`, the one mark the ledger already uses
        for a failure.
        """
        from local_operator.tui.widgets.tool_card import ICON_ERROR

        return f"{ICON_ERROR}{self._count_label(failed)}"

    def _append_clauses(self, row: Text, budget: int, clauses: tuple[Clause, ...]) -> None:
        """Append ``clauses`` cut to ``budget`` cells, keeping each role's ink.

        The clauses come from two keyed namespaces and a tool's own name, so the
        bar carries no single source locale; the active locale is the source
        ``localized_display`` projects against, which is the same treatment the
        settings registry gives copy with no per-value provenance.
        """
        from local_operator.tui import bindings
        from local_operator.tui.widgets.tool_card import truncate_cells

        # Clause role -> colour-table element. The tally has its own element in
        # each of its two states; everything else maps by the ink it asks for.
        elements = {
            "muted": "fold.bar.summary",
            "failed_muted": "fold.bar.failed_answered",
            "dim": "fold.bar.time",
            "danger": "fold.bar.failed_dead",
        }
        remaining = budget
        for clause in clauses:
            if remaining <= 0:
                return
            style = bindings.style(elements[clause.role])
            text = clause.text
            if cell_len(text) <= remaining:
                row.append(localized_display(text).plain, style=style)
                remaining -= cell_len(text)
                continue
            # The ONE ellipsis the head-preserving fit uses; the row is one line
            # and a cut clause must say it was cut (design D8's floor).
            row.append(localized_display(truncate_cells(text, remaining)).plain, style=style)
            return

    def _right_segment(self, width: int, max_cells: int) -> tuple[str, Style]:
        """The right-aligned cell: the live reading, else the summed clock.

        ``max_cells`` is what the row has left once the count and the tally are
        paid for, and the live reading is CLAMPED to it rather than carrying a
        fixed cap: at 40 columns `◐ bash <summary> <clock>` was wider than the
        whole row and pushed both the count and the tally over the edge, where
        the card wrapped to two rows (U10's secondary arm). The reading gives up
        its parts in order — the summary, then the tool's name — and if even the
        bare clock will not fit the cells go to the tally.
        """
        from local_operator.tui import bindings
        from local_operator.tui.glyphs import display_name
        from local_operator.tui.widgets.tool_card import (
            DURATION_COL,
            ICON_PARTIAL,
            format_clock,
            truncate_cells,
        )

        dim = bindings.style("fold.bar.time")
        facts = self._facts
        if self._kind == "verify":
            # THE GATE'S CLOCK IS THE SPAN, not the calls it made: the injected
            # prompt's own row stamp to the closing summary's. Summed call
            # durations froze while the model thought, which is most of a check
            # like this one, and a gate that made no call at all had no clock.
            # Live the span has no end yet, so it reads "now" off the start
            # stamp and ticks (1 Hz, the same timer the run bars use); settled
            # it is the persisted end, so a replay shows the number the live
            # view froze on. Live wears the accent and the partial glyph;
            # settled is the dim column every bar's clock takes.
            verification = self._verification
            live = getattr(verification, "state", "") == "live"
            started = getattr(verification, "started_at", None)
            ended = getattr(verification, "ended_at", None)
            elapsed: float | None = None
            if started is not None:
                if live:
                    elapsed = max(0.0, time.time() - started)
                elif ended is not None:
                    elapsed = max(0.0, ended - started)
            if elapsed is None:
                # No row stamp to read (a host with no transcript to ask): the
                # summed call time it always showed — truthful, just shorter.
                elapsed = facts.duration_s if facts is not None else None
                if self._live_card is not None and self._live_card.duration_s is not None:
                    elapsed = (elapsed or 0.0) + self._live_card.duration_s
            clock = format_clock(elapsed) if elapsed is not None else ""
            if not clock:
                return "", dim
            if live:
                live_style = bindings.style("fold.bar.live")
                for reading in (f"{ICON_PARTIAL} {clock}", clock):
                    if cell_len(reading) <= max_cells:
                        return reading, live_style
                return "", dim
            padded = clock.rjust(DURATION_COL)
            return (padded if cell_len(padded) <= max_cells else clock), dim
        if self._live_card is not None:
            elapsed = self._live_card.duration_s
            clock = format_clock(elapsed) if elapsed is not None else ""
            tool = display_name(self._live_card.tool_name)
            label = " ".join(part for part in (tool, self._live_summary) if part)
            if width >= 70:
                # A wide frame has room for the summary; the clamp below is what
                # decides, this only keeps a long one from claiming the row.
                label = truncate_cells(label, 30)
            live_style = bindings.style("fold.bar.live")
            for live in (
                f"{ICON_PARTIAL} {label} {clock}".strip(),
                f"{ICON_PARTIAL} {tool} {clock}".strip(),
                f"{ICON_PARTIAL} {clock}".strip(),
                clock,
            ):
                if live and cell_len(live) <= max_cells:
                    return live, live_style
            return "", dim
        facts = self._facts
        if facts is not None and facts.duration_s is not None:
            return format_clock(facts.duration_s).rjust(DURATION_COL), dim
        return "", dim

    def _build_row(self, width: int) -> Text:
        """The single summary row — the one-row guarantee lives here.

        ONE LEDGER, TWO COLUMNS. The left columns (indent, glyph, name) are read
        at this bar's own fold level; the right-aligned clock sits on the
        ledger's one duration column, the same cell every row right-aligns at
        whatever depth the fold has put it (D12). Padding is computed against
        that edge, never against the leftover, so focusing a bar (which paints
        the expand offer) cannot shift the clock a cell sideways.

        THE NARROW LADDER (U10/D9), in the order things are given up: the bar's
        NAME, then the kinds clause, then the tally's word (`✗ 3 failed` ->
        `✗3`). The failure count is never dropped and the row never wraps: the
        live reading is clamped to what is left (see `_right_segment`) rather
        than spending cells the count needs.
        """
        from local_operator.tui import bindings
        from local_operator.tui.glyphs import FOLD_CLOSED_GLYPH, FOLD_OPEN_GLYPH
        from local_operator.tui.widgets.tool_card import (
            _SUMMARY_FLOOR,
            COLLAPSE_HINT,
            EXPAND_HINT,
            row_body_width,
            row_indent,
            truncate_cells,
        )

        dim = bindings.style("fold.bar.glyph")
        muted = bindings.style("fold.bar.name")

        indent = row_indent(width, self.fold_depth)
        # The clock's column: the LEDGER's right edge (D12). It is not the rows'
        # own body width: a bar covering rows one level deeper used to aim at
        # THEIR edge and a sub bar at a third, so one column of clocks painted
        # three cells apart.
        edge = row_body_width(width, 0)
        avail = max(0, edge - indent)
        glyph = FOLD_OPEN_GLYPH if self._expanded else FOLD_CLOSED_GLYPH
        label = self._row_name()
        # The summary's floor — the count and a COMPACT tally — is what the name
        # may never squeeze out, so it is priced before either is placed.
        floor = clauses_cells(self._floor_clauses())
        # The live reading is clamped against the name being DROPPED: that is the
        # worst case it may not push the count past.
        right_text, right_style = self._right_segment(width, max(0, avail - 3 - floor - 1))
        right_cells = cell_len(right_text) + 1 if right_text else 0

        # THE NAME GOES FIRST (U10). It is the only column here that names
        # nothing a reader cannot get from the row's own position — the ledger
        # already says which turn this is — so a name column that would leave
        # the count and the tally unfunded is dropped rather than truncated into
        # a syllable that reads as a different word (`wo…` for `work`).
        name_budget = avail - 2 - 1 - right_cells - 1 - floor
        if label and name_budget < cell_len(label):
            # A SUB bar's name is the only statement of WHICH tool its calls ran,
            # so there it keeps the old truncation instead of going whole.
            name_budget = max(0, name_budget) if self._kind == "sub" else 0
        name_col = min(self._name_col(width), max(0, name_budget)) if label else 0
        if name_col < 2:
            # Too narrow even for the mark: the count and the tally are all this
            # row can honestly carry, and they are what it must carry.
            name_col = 0
        name = truncate_cells(label, name_col) if name_col else ""
        if name_col:
            name = name + " " * max(0, name_col - cell_len(name))
        prefix_cells = 2 + name_col + (1 if name_col else 0)

        remaining = max(0, avail - prefix_cells)
        slot = ""
        if self._hovered or self._focused:
            offer = COLLAPSE_HINT if self._expanded else EXPAND_HINT
            if remaining - (cell_len(offer) + 1) - right_cells >= max(_SUMMARY_FLOOR, floor):
                slot = offer
        slot_cells = cell_len(slot) + 1 if slot else 0
        # One pad cell is spent out of the budget, so a fitted summary can
        # never push the right-aligned cells past the edge.
        budget = max(0, remaining - slot_cells - right_cells - 1)

        row = Text(no_wrap=True, overflow="ellipsis")
        if indent:
            row.append(" " * indent, style=dim)
        row.append(glyph + " ", style=dim)
        if name_col:
            row.append(name + " ", style=muted)
        self._append_clauses(row, budget, self._clauses(budget))
        if slot:
            used = cell_len(row.plain)
            pad = max(0, edge - used - slot_cells - right_cells)
            row.append(" " * pad, style=dim)
            row.append(slot, style=dim)
        if right_text:
            used = cell_len(row.plain)
            pad = max(0, edge - used - right_cells)
            row.append(" " * pad + " ", style=dim)
            row.append(right_text, style=right_style)
        balance_display_line(row)
        return row

    def _build_content(self, width: int) -> Text:
        """The bar itself: one row in both states (see the class docstring)."""
        return self._build_row(width)

    # -- the live clock -------------------------------------------------------

    def _sync_clock(self) -> None:
        """Run the 1 Hz repaint for as long as this bar reads something live.

        Two readings move on their own: a running call's clock (the run/sub
        bars' ``◐ tool 12s``) and a live verify bar's span, which counts from
        its injected prompt's stamp to NOW. The second needs no running call —
        a gate between calls is still being worked on.
        """
        ticking = (
            self._live_card is not None and self._live_card.duration_s is not None
        ) or self._verify_ticks()
        if not ticking:
            self._stop_clock()
            return
        if self._clock is None and self.is_running and self.is_mounted:
            self._clock = self.set_interval(LIVE_CLOCK_S, self._tick_clock)

    def _verify_ticks(self) -> bool:
        """Whether this is a live verify bar with a start stamp to count from."""
        return (
            self._kind == "verify"
            and getattr(self._verification, "state", "") == "live"
            and getattr(self._verification, "started_at", None) is not None
        )

    def _tick_clock(self) -> None:
        """Repaint the ONE moving cell. No layout: the row is always one line."""
        if self._live_card is None and not self._verify_ticks():
            self._stop_clock()
            return
        self._refresh_row()

    def _stop_clock(self) -> None:
        if self._clock is not None:
            self._clock.stop()
            self._clock = None


#: The notice head a failure reason arrives behind (``Incident.render``) and the
#: trailer addressed to the MODEL, not the reader. The foot line strips both in
#: its own rendering; the stored notice row keeps them verbatim (it is also the
#: row the model is shown, and rewriting history for a layout is not a layout's
#: job).
_TURN_FAILURE_HEAD = re.compile(r"\[session incident[^\]]*\]\s*")
_TURN_FAILURE_TRAILERS = (
    "This is why the previous turn ended.",
    "Take it into account before repeating",
    # The incident record's advice line, addressed to the model like the trailer
    # above. The harness's own error row states the provider's sentence with no
    # such line, so a replayed reason and a live one disagreed about what the
    # failure said (Q14).
    "suggested action:",
)


def clean_turn_failure(text: str) -> str:
    """The reason a dead turn gives, as the By-response foot shows it.

    One line, no incident head, no model-facing trailer. The notice is a
    multi-line block written for a reader who has room for it; the foot is one
    step's closing row, so it states WHY in the shortest honest form and lets
    the wrap do the rest. Returns ``""`` when the notice carried nothing beyond
    its own head — the foot then says just ``turn failed`` rather than a
    dangling separator.
    """
    flat = " ".join(line.strip() for line in text.splitlines() if line.strip())
    flat = _TURN_FAILURE_HEAD.sub("", flat)
    for marker in _TURN_FAILURE_TRAILERS:
        # Case-insensitive: the stored spellings are the incident renderer's, but
        # this also runs over the harness's own error rows, whose capitalisation
        # the layout does not control.
        index = flat.lower().find(marker.lower())
        if index >= 0:
            flat = flat[:index]
    lowered = flat.lower()
    if lowered.startswith("turn failed"):
        flat = flat[len("turn failed") :].lstrip(" \u00b7:-\u2014")
    return flat.strip()


class TurnFootBlock(TranscriptBlock):
    """The By-response foot line: what one settled turn's work amounted to.

    BY RESPONSE ONLY, and that is a layout fact rather than a setting of its
    own: in By turn the turn bar already closes the turn with its count and
    clock, and a second summary under the answer would say the same thing in a
    second place. The layer mounts this block only for ``by-response`` turns
    that had actions and have SETTLED — a live turn's foot would report a
    number still moving under a reader who is watching it grow.

    TWO STATES, one grammar: ``✓ <N actions> · <clock>`` in the success ink,
    or ``✗ turn failed · <reason>`` in danger. The failure form WRAPS (a
    provider error is a sentence, not a label) with a four-cell hanging indent;
    it never truncates, because the reason is the whole value of the row. The
    reason is cleaned for display only (see :func:`clean_turn_failure`): the
    stored notice keeps its incident head and its model-facing trailer.

    CHROME, like a bar: a drag over it copies nothing, and it is not focusable —
    there is nothing to act on. Its facts are the WHOLE turn's
    (:attr:`tool_outline.Turn.facts`), so it agrees with the turn bar's tally in
    By turn rather than recounting only what the fold happened to cover.
    """

    SPACING_KIND = "foot"

    #: Cells a wrapped failure's continuation rows hang in by, matching the
    #: prototype's ``wrap(txt, W - 4)`` + four-space continuation indent.
    WRAP_INDENT = 4

    def __init__(self, key: str) -> None:
        super().__init__()
        self.foot_key = key
        self._facts: ToolFacts | None = None
        self._died = False
        self._reason = ""
        self._row_count = 1
        self._applied_rows = -1
        self._built_width = -1

    # -- the layer's vocabulary ------------------------------------------------

    def restate(self, *, facts: ToolFacts, died: bool, reason: str) -> None:
        """Take the layer's latest derivation; rebuild only what moved."""
        if self._facts == facts and self._died == died and self._reason == reason:
            return
        self._facts = facts
        self._died = died
        self._reason = reason
        self._refresh_row()

    def on_resize(self, event: object) -> None:
        """Re-fit at the new width — the wrap baked the old one in."""
        self._refresh_row()

    def retheme(self) -> None:
        """Repaint in the new ramp: the ink is resolved at build time."""
        self._refresh_row()

    def _refresh_row(self, width: int | None = None) -> None:
        """Rebuild and apply the foot at its own width (the bar's ladder)."""
        from local_operator.tui.widgets.tool_card import FALLBACK_WIDTH

        if width is not None and width > 0 and width == self._built_width:
            return
        width = self.fit_width(width)
        detached = False
        if width <= 0:
            try:
                width = self.app.console.width
            except Exception:
                width = FALLBACK_WIDTH
                detached = True
        content = self._build_content(width)
        self._row_count = max(1, len(content.plain.splitlines()))
        if detached:
            return
        self._built_width = width
        moved = self._row_count != self._applied_rows
        self._applied_rows = self._row_count
        was_finalized = self._finalized
        self._finalized = False
        try:
            self.set_content(content, layout=moved)
            # Pinned, for the reason `AssistantBlock._apply_rows` records: a
            # block that authors its own rows must not be MEASURED, because the
            # measurement is cached on width alone and the first one is taken of
            # the fallback build.
            self.styles.height = self._row_count
        finally:
            self._finalized = was_finalized

    def _build_content(self, width: int) -> Text:
        """The foot: one success row, or the wrapped failure sentence."""
        from local_operator.tui import bindings
        from local_operator.tui.widgets.tool_card import (
            ICON_ERROR,
            ICON_SUCCESS,
            format_clock,
            truncate_cells,
        )

        facts = self._facts
        if facts is None:
            return Text("")

        if self._died:
            reason = clean_turn_failure(self._reason)
            if reason:
                line = _fold_t(tui_transcript_fold.foot_failed(reason=reason))
            else:
                line = _fold_t(tui_transcript_fold.foot_failed_no_reason())
            # The glyph is glued to the first row only; the wrap measures the
            # sentence without it, then the hanging indent carries every
            # continuation. The CONTINUATION rows are wrapped at the width that
            # is left after the indent: wrapping the whole sentence at the full
            # width and then prepending four cells made every continuation
            # `width + 4`, which the renderer re-wrapped and the pinned height
            # clipped (the tail of a provider error was simply gone).
            body = f"{ICON_ERROR} {line}"
            indent = min(self.WRAP_INDENT, max(0, width - 1))
            cont_width = max(1, width - indent)
            wrapped = wrap_cells(body, max(1, width))
            if len(wrapped) > 1:
                rest = " ".join(wrapped[1:])
                rows = [wrapped[0], *wrap_cells(rest, cont_width)]
            else:
                rows = wrapped
            out = Text(no_wrap=True, overflow="ellipsis")
            for index, row_text in enumerate(rows):
                if index:
                    out.append("\n")
                    out.append(" " * indent, style=bindings.style("fold.foot.failure"))
                    row_text = row_text.lstrip()
                out.append(row_text, style=bindings.style("fold.foot.failure"))
            return out

        label = format_number(facts.count, active_locale())
        if facts.duration_s is not None:
            text = _fold_t(
                tui_transcript_fold.foot_actions(
                    count=facts.count, label=label, time=format_clock(facts.duration_s)
                )
            )
        else:
            text = _fold_t(tui_transcript_fold.foot_actions_no_time(count=facts.count, label=label))
        row = Text(no_wrap=True, overflow="ellipsis")
        row.append(ICON_SUCCESS + " ", style=bindings.style("fold.foot.success_glyph"))
        row.append(truncate_cells(text, max(1, width - 2)), style=bindings.style("fold.foot.text"))
        return row

    # -- block contract -------------------------------------------------------

    def copy_row_is_chrome(self, index: int) -> bool:
        """The foot is app furniture; the rows it counts carry their own copy."""
        return True

    def copy_gutter(self, index: int) -> int:
        """Nothing to strip: a chrome row is never copied."""
        return 0

    def spans_multiple_rows(self) -> bool:
        """True only for a wrapped failure, which the gap rule must treat as tall."""
        return self._row_count > 1


#: The predecessor families an owned auxiliary chain may pass through: the
#: tool/hub rows a picture is the output of, plus the chain's own interior
#: rows. A human (``other``) or assistant predecessor ends the chain however
#: its coordinates line up (review round 8, R8-1/Q-R9-A1).
_IMAGE_INTERIOR_FAMILIES = frozenset({"tool", "hub", "inside"})


def _source_owner_of(block: TranscriptBlock) -> tuple[str, int] | None:
    """The source coordinate a row's OWN provenance names, or ``None``.

    Read from the projection anchor every projected row carries
    (``navigation_anchor_id`` plus the part the source itself assigned), so
    "the same owner" is a fact about the SOURCE — never a guess from a row's
    text, its type, or its neighbours' types (review round 7, R6-1/Q-R8-1).
    A row with no anchor returns ``None``, which breaks any ownership chain:
    live rows the projection has not stamped cannot claim a neighbour's owner.
    """
    anchor = str(getattr(block, "navigation_anchor_id", "") or "")
    if not anchor:
        return None
    part = getattr(block, "navigation_anchor_part", None)
    if not isinstance(part, int):
        return None
    return (anchor, part)


def _base_quiet_group_record_of(
    block: TranscriptBlock,
    *,
    prev_kind: str | None = None,
    prev_owner: tuple[str, int] | None = None,
) -> QuietGroupRecord:
    """Map ONE mounted block onto the group derivation's record vocabulary.

    The TUI half of the mapping ``tui/quiet_groups.py`` documents; the
    derivation itself never sees a widget. Two parameters describe the row
    BEFORE this one in source order, and only one rule reads them:

    - an :class:`ImageBlock` is ``inside`` on either of two POSITIVE facts:
      the row before it is a tool or hub row — it is that call's or that
      receipt's output, so it folds WITH it — or its own source coordinate
      continues the SAME owner's part chain (``prev_owner`` is the anchor id
      plus the previous part: body 0, then the pictures at 1, 2, 3 ...).
      Without the owner arm a receipt carrying several pictures kept only the
      first one: the first picture read as interior and the second, whose
      predecessor was now interior, read as a splitter — splitting the very
      run it belonged to (review round 7, R6-1/Q-R8-1). Everything else keeps
      the conservative reading: a picture a reader must be able to see stays
      visible, a different owner's picture is never absorbed into an earlier
      run, and a row that breaks the chain (a human or final boundary, a row
      with no coordinate) ends it.

    Everything else classifies by type; the id rides ``navigation_anchor_id``
    (set for every projected row) with an object-identity fallback for live
    rows, and nothing renders it — it exists so the derivation's ``key`` and
    ``row_ids`` are as stable as the contract asks.
    """
    from local_operator.tui.widgets.assistant import AssistantBlock
    from local_operator.tui.widgets.image_block import ImageBlock
    from local_operator.tui.widgets.image_grid_block import ImageGridBlock
    from local_operator.tui.widgets.tool_card import ToolCard

    anchor = getattr(block, "navigation_anchor_id", "") or ""
    part = getattr(block, "navigation_anchor_part", 0)
    record_id = f"{anchor}:{part}" if anchor else f"b{id(block):x}"
    if isinstance(block, TeamBridgeBlock):
        # D2 (§13.4): a bridge receipt keeps its OWN kind. The derivation
        # treats every kind outside its trigger/member list as a SPLITTER, so
        # two bridge receipts are never folded under the peer family's word
        # ("peer messages · 2" for org mail) — the card stays individually
        # visible beside any fold. No new copy anywhere.
        return QuietGroupRecord(kind="bridge", id=record_id)
    if isinstance(block, HubMessageBlock):
        label, _ = block._sender_name()
        reply = block.hub_details.get("expects_reply")
        steer = block.hub_details.get("steer")
        return QuietGroupRecord(
            kind="hub",
            id=record_id,
            sender={"conversation_name": label},
            expects_reply=reply if isinstance(reply, bool) else None,
            steer=steer if isinstance(steer, bool) else None,
        )
    if isinstance(block, PeerMessageBlock):
        return QuietGroupRecord(kind="peer", id=record_id, sender=block._sender)
    if isinstance(block, MonitorDeltaBlock):
        return QuietGroupRecord(kind="monitor", id=record_id)
    if isinstance(block, AskResponseBlock):
        # An ask receipt is a QUESTION to the reader — the row they come back
        # to answer ("what did I tell it, and when?") — so it is a boundary,
        # never a group member a collapse could hide. It sits HERE, before the
        # ``WakeBlock`` check, because it is a ``WakeBlock`` by inheritance
        # (the shared ledger contract) and not by meaning; the relay port's
        # splitter switch names ``ask_response``/``ask_timeout`` the same way.
        return QuietGroupRecord(kind="ask", id=record_id)
    if isinstance(block, WakeBlock):
        return QuietGroupRecord(kind="wake", id=record_id)
    if isinstance(block, ToolCard):
        state = block.state
        tool_state = "failed" if state == "error" else state
        return QuietGroupRecord(
            kind="tool", id=record_id, tool_name=block.tool_name, tool_state=tool_state
        )
    if isinstance(block, AssistantBlock):
        text = block.text()
        if not text.strip():
            # BELT (S5 remediation): an assistant row whose visible text has
            # not landed is a BOUNDARY, never a foldable interior row — the
            # live path may still deliver prose into it, and a group may never
            # hide a row that can become an answer. The derivation tolerates
            # an empty ``assistant`` row as interior because such a row paints
            # nothing a reader would miss; that reading is only safe once the
            # row has settled, which a mounted block cannot promise, so this
            # surface classifies the unresolved row as unknown instead — the
            # derivation's default makes that a splitter. Visible prose keeps
            # its own kind and splits by the definition's own text rule.
            return QuietGroupRecord(kind="other", id=record_id)
        return QuietGroupRecord(kind="assistant", id=record_id, text=text)
    if isinstance(block, (ImageBlock, ImageGridBlock)):
        # THE DECISION TABLE for a picture's fold role (review round 8,
        # R8-1/Q-R9-A1). Written out as cases instead of an OR chain: an OR
        # let the legacy adjacency arm answer questions that known source
        # facts had already settled, so a picture behind a hub row read as
        # interior even when its owner differed or its part skipped one, and
        # a human's or an answer's OWN photo could seed an interior chain.
        #
        #   1. BOTH coordinates known: the source decides. Interior only
        #      behind an allowed predecessor family (tool / hub / inside) with
        #      the SAME owner and the NEXT part. A known contradiction — a
        #      different owner, or a gap in the chain — splits even behind a
        #      tool or hub row.
        #   2. Otherwise (one or both coordinates unknown): the legacy
        #      adjacency contract, conservatively - a picture behind a tool
        #      or hub row is that row's output. This can never override case
        #      1, because case 1 is exactly the both-known shape.
        # Human (``other``) and assistant predecessors end the chain in both
        # cases: their own pictures stay visible, and an answer never carries
        # an aux chain. Nothing here reads text, ids or bodies — only the
        # two coordinates the projection stamped.
        owner = _source_owner_of(block)
        if owner is not None and prev_owner is not None:
            same_owner = owner[0] == prev_owner[0]
            next_part = owner[1] == prev_owner[1] + 1
            interior = prev_kind in _IMAGE_INTERIOR_FAMILIES and same_owner and next_part
        else:
            interior = prev_kind in ("tool", "hub")
        kind = "inside" if interior else "image"
        return QuietGroupRecord(kind=kind, id=record_id)
    return QuietGroupRecord(kind="other", id=record_id)


def identity_of_work_group(
    group: QuietGroup, members: Sequence[TranscriptBlock], *, expanded: bool = False
) -> WorkGroupIdentity | None:
    if not members:
        return None
    stamps = {member.work_view_identity for member in members}
    stamp = next(iter(stamps)) if len(stamps) == 1 else None
    facts = [member.internal_work_membership for member in members]
    users = {fact.scope_id for fact in facts if fact is not None and fact.scope_id is not None}
    owned = facts[0] if facts else None
    authorised = (
        owned is not None
        and owned.scope_id is not None
        and owned.stretch_id is not None
        and all(
            fact is not None
            and fact.role != "boundary"
            and fact.scope_id == owned.scope_id
            and fact.stretch_id == owned.stretch_id
            for fact in facts
        )
    )
    anchor = group.key[3:]
    certificate = getattr(members[0], "peer_cycle_certificate", None)
    if certificate is not None:
        from local_operator.tui.closed_peer_cycles import (
            PeerCycleCertificate,
            closed_peer_cycle_candidate,
        )

        if (
            isinstance(certificate, PeerCycleCertificate)
            and closed_peer_cycle_candidate(peer_cycle_rows_of_blocks(members), certificate)
            is not None
        ):
            return WorkGroupIdentity(
                group.key,
                group.row_ids,
                anchor,
                certificate.session_id,
                certificate.view_epoch,
                None,
                certificate.first_peer_source_id,
                expanded,
                None,
                False,
                "peer_cycle",
                certificate.quiet_call_id,
            )
    return WorkGroupIdentity(
        group.key,
        group.row_ids,
        anchor,
        stamp[0] if stamp is not None else None,
        stamp[1] if stamp is not None else 0,
        owned.scope_id if authorised and owned is not None else None,
        (
            owned.stretch_id
            if authorised and owned is not None and owned.stretch_id is not None
            else anchor
        ),
        expanded,
        next(iter(users)) if len(users) == 1 else None,
        len(stamps) > 1 or len(users) > 1,
    )


def work_record_of_block(block: TranscriptBlock) -> WorkRecord:
    """Read typed source classes and retained producer facts, never headline prose."""
    from local_operator.tui.widgets.assistant import AssistantBlock
    from local_operator.tui.widgets.image_block import ImageBlock
    from local_operator.tui.widgets.image_grid_block import ImageGridBlock
    from local_operator.tui.widgets.tool_card import ToolCard

    anchor = getattr(block, "navigation_anchor_id", "") or ""
    part = getattr(block, "navigation_anchor_part", 0)
    source_id = f"{anchor}:{part}" if anchor else f"b{id(block):x}"
    if isinstance(block, TeamBridgeBlock):
        # The bridge deliberately reuses the peer card's presentation, not its
        # ownership: contextual work must retain upstream's human/org boundary.
        return WorkRecord(source_id, "notice")
    source = getattr(block, "internal_work_source", None)
    if isinstance(source, WorkRecord):
        if getattr(block, "notice_kind", None) in ("warning", "error"):
            from dataclasses import replace

            return replace(source, level=str(getattr(block, "notice_kind")))
        return source
    if isinstance(block, UserBlock):
        # A pending echo without its durable user identity cannot certify a
        # scope. Its actual source stamp will be re-read before the next append.
        return WorkRecord(anchor or source_id, "user", provisional=not bool(anchor))
    if isinstance(block, ToolCard):
        return WorkRecord(
            source_id,
            "tool",
            tool_name=block.tool_name,
            is_error=block.state == "error",
            stopped=block.state == "interrupted",
            not_run=block.state == "waiting",
            never_sent=block.never_sent,
            real_tool=block.state not in ("composing", "queued", "waiting"),
            material=block.tool_name == "generate_image",
            launched_job_id=getattr(block, "internal_work_job_id", None),
            launched_job_ids=getattr(block, "internal_work_job_ids", ()),
        )
    if isinstance(block, AssistantBlock):
        return WorkRecord(
            source_id,
            "assistant",
            streaming=not block._settled,
            final=block._settled and not block._narration,
        )
    if isinstance(block, HubMessageBlock):
        facts = block.hub_details
        reply, steer, job_id = facts.get("expects_reply"), facts.get("steer"), facts.get("job_id")
        return WorkRecord(
            source_id,
            "custom",
            custom_type="hub_message",
            direction=str(facts.get("direction", "")),
            expects_reply=reply if isinstance(reply, bool) else None,
            steer=steer if isinstance(steer, bool) else None,
            job_id=job_id if isinstance(job_id, str) else None,
        )
    if isinstance(block, PeerMessageBlock):
        return WorkRecord(source_id, "peer")
    if isinstance(block, AskResponseBlock):
        return WorkRecord(source_id, "ask")
    if isinstance(block, MonitorDeltaBlock):
        return WorkRecord(source_id, "custom", custom_type="monitor_prompt")
    if isinstance(block, WakeBlock):
        return WorkRecord(source_id, "wake")
    if getattr(block, "INTERNAL_WORK_COMPACTION", False) is True:
        severity = getattr(block, "notice_kind", None)
        if severity in ("warning", "error"):
            return WorkRecord(source_id, "notice", level=severity)
        return WorkRecord(source_id, "compaction")
    if isinstance(block, (ImageBlock, ImageGridBlock)):
        return WorkRecord(source_id, "material", material=True)
    return WorkRecord(source_id, "notice")


#: Notice heads that name a turn which stopped WITHOUT failing: the harness's
#: cut-off spelling (`format_cut_off_notice`), the interruption arm, and a
#: budget-exhausted turn. The outline reads the head because these arrive in
#: error ink too; treating every error notice as a failed turn painted danger
#: over a turn the user simply stopped.
_TURN_NEUTRAL_HEADS: tuple[str, ...] = (
    "turn cut off",
    "interrupted",
    "no answer: the model spent",
)


def _outline_row_id(block: TranscriptBlock) -> str:
    """A row's stable id for the tool outline — the quiet records' own scheme.

    ``navigation_anchor_id`` plus the part the source assigned, so a replayed row
    and a live one of the same message agree; ``b<id>`` only for a block that has
    never been told its anchor (a synthetic row built by a test or a preview),
    where identity is all that can be stable. Keys are never re-derived from
    POSITION: appends are the only structural change, so an id that is not
    positional is what keeps a bar's key still while the run under it grows.
    """
    anchor = str(getattr(block, "navigation_anchor_id", "") or "")
    part = getattr(block, "navigation_anchor_part", 0)
    return f"{anchor}:{part}" if anchor else f"b{id(block):x}"


def outline_row_of(block: TranscriptBlock) -> OutlineRow | None:
    """One mounted block as the tool outline's row vocabulary, or ``None`` to skip.

    The adapter half of the fold: ``tool_outline`` is pure and knows only row
    KINDS, so exactly one place decides which block is which. Kept here rather
    than in ``tool_fold`` because these are this module's block classes — and
    the same vocabulary ``work_record_of_block`` reads a few lines up, whose
    split (streaming vs settled vs narration) the assistant arm repeats rather
    than inventing a second rule.

    A block that is NOT one of the rows a reader reads (this layer's own bars, a
    transient working line — the caller filters those) comes back as
    ``other_visible``: an honest visible row that splits a run, which is the safe
    direction for anything this adapter does not positively recognise.
    """
    from local_operator.tui.widgets.assistant import AssistantBlock
    from local_operator.tui.widgets.image_block import ImageBlock
    from local_operator.tui.widgets.image_grid_block import ImageGridBlock
    from local_operator.tui.widgets.tool_card import ToolCard

    row_id = _outline_row_id(block)
    if isinstance(block, ToolCard):
        return OutlineRow(
            row_id,
            "tool",
            tool_name=block.tool_name,
            state=cast(ToolState, block.state),
            duration_s=block.duration_s,
            summary=block.summary,
        )
    if isinstance(block, UserBlock):
        return OutlineRow(row_id, "user")
    if isinstance(block, AssistantBlock):
        if block.is_narration():
            kind: RowKind = "prose_narration"
        elif block._settled:
            # The ONE final answer of a turn is the settled, non-narration row;
            # ``tool_outline`` picks the last of these, so a streaming block is
            # deliberately NOT one (a turn whose tail is still arriving has no
            # answer to condense to yet).
            kind = "prose_final"
        else:
            kind = "other_visible"
        return OutlineRow(row_id, kind)
    if isinstance(block, NoticeBlock):
        text = block.text().strip()
        head = text[:40].lower()
        if block.notice_kind == "error" and not head.startswith(_TURN_NEUTRAL_HEADS):
            # Any error notice is a failure SIGNAL; whether it ended the turn is
            # the outline's question (``_ended_in_failure``), not this adapter's.
            return OutlineRow(row_id, "notice_failed", notice_head=head)
        return OutlineRow(row_id, "other_visible", notice_head=head)
    if isinstance(block, QuietGroupBlock):
        # A receipt bar stands for its own members and is one visible row to
        # this fold; the tools it hides are skipped by the layer (they belong
        # to the receipt, not to a run).
        return OutlineRow(row_id, "other_visible")
    if isinstance(block, (ImageBlock, ImageGridBlock)):
        return OutlineRow(row_id, "other_visible")
    return OutlineRow(row_id, "other_visible")


def outline_row_is_exempt(block: TranscriptBlock) -> bool:
    """Whether a fold may NEVER hide this row.

    The design's three: an ``ask`` (a question the reader must answer), a
    generated image (the answer itself) and a call awaiting approval
    (``waiting`` — the one row that is a decision, not a receipt). Each also
    SPLITS a run in ``tool_outline``, so a run never contains one; this predicate
    is what keeps a TURN bar from hiding them, which is the direction the
    prototype's pre-answer span would otherwise take.

    ...plus every ``interactive-notice`` row: "older messages", "history page",
    a draft recovered, a send that failed. Those rows exist to be ACTED on, and
    a resumed window opens with one as its very first row — folding it under the
    seam turn's bar hid the only control that pages further back (caught by
    ``test_rendered_history_paging``, whose notice measured a zero region). The
    test is the CSS class every one of them carries, not a list of types, so a
    new interactive notice inherits the rule.
    """
    from local_operator.tui.widgets.image_block import ImageBlock
    from local_operator.tui.widgets.image_grid_block import ImageGridBlock
    from local_operator.tui.widgets.tool_card import ToolCard

    if isinstance(block, (AskResponseBlock, ImageBlock, ImageGridBlock)):
        return True
    if block.has_class("interactive-notice"):
        return True
    return isinstance(block, ToolCard) and block.state == "waiting"


def project_work_blocks(
    blocks: Sequence[TranscriptBlock], identity: tuple[str | None, int] | None = None
) -> WorkProjector:
    """Replay/page/source-change entrypoint; one ordered pass, bars excluded.

    Live appends use WorkProjector.step instead. Existing per-span scanners only
    read these source stamps; starting a fresh projector inside a clipped stretch
    would lose the loaded USER which authorised it.
    """
    projector = WorkProjector()
    stamps = {block.work_view_identity for block in blocks if block.work_view_identity is not None}
    mixed_views = identity is None and len(stamps) > 1
    if identity is None and len(stamps) == 1:
        identity = next(iter(stamps))
    for block in blocks:
        if isinstance(block, QuietGroupBlock) or getattr(block, "SPACING_TRANSIENT", False):
            continue
        foreign = mixed_views or (
            identity is not None
            and identity[0] is not None
            and block.work_view_identity != identity
        )
        block.work_foreign = foreign
        record = work_record_of_block(block)
        member = projector.step(WorkRecord(record.source_id, "foreign") if foreign else record)
        block.internal_work_membership = member
        sync_work_dormancy(block, member)
    return projector


def sync_work_dormancy(block: TranscriptBlock, member: WorkMembership) -> None:
    if not block.owned_delivery_only:
        return
    dormant = member.role == "boundary" and member.attention == "none"
    block.work_dormant = dormant
    block.ends_empty_state = not dormant
    # Through the owner: dormancy is only this verdict's half, and a fold's
    # veto still has to win while it covers the row.
    block.sync_display()


def quiet_group_record_of(
    block: TranscriptBlock,
    *,
    prev_kind: str | None = None,
    prev_owner: tuple[str, int] | None = None,
) -> QuietGroupRecord:
    from dataclasses import replace

    raw = _base_quiet_group_record_of(block, prev_kind=prev_kind, prev_owner=prev_owner)
    if block.work_foreign or getattr(block, "peer_cycle_closed", None) is not None:
        # Contextual closure is a permanent latch; absent metadata leaves the
        # default standalone scanner byte-for-byte in its existing vocabulary.
        return replace(raw, kind="other", work=None)
    if block.work_dormant:
        return replace(raw, kind="inside", work=None)
    member = getattr(block, "internal_work_membership", None)
    contextual = (
        member is not None
        and member.scope_id is not None
        and (member.owner_evidence == "loaded-user-tool-interval" or member.attention != "none")
    )
    return replace(raw, work=member) if contextual else raw


def _records_of_blocks(blocks: Sequence[TranscriptBlock]) -> list[QuietGroupRecord]:
    """Derive the fold records from the blocks ON HAND, in order.

    The tracker reads a record once per append and freezes it
    (``note_append``); this re-derives a span whose rows may have changed
    since — a live assistant row whose text landed after its mount, a tool
    row that has since settled or failed — so a formation or a restate reads
    the CURRENT truth instead of the append-time snapshot.

    Two things chain from the span's first block: the previous row's KIND and
    its source-owner coordinate. The kind is faithful because a span never
    begins with the one context-sensitive row: an image classified ``inside``
    implies the tool row it belongs to is in the span too (a tool row never
    splits), so the chain cannot disagree with the stream's own reading of
    the first block. The owner coordinate is what lets a CONTIGUOUS chain of
    one owner's parts (body 0, pictures 1, 2, 3 ...) stay interior throughout
    — the same walk the live tracker, the offscreen replay and the ordered
    reconciliation all perform, so all three agree by construction.
    """
    records: list[QuietGroupRecord] = []
    prev_kind: str | None = None
    prev_owner: tuple[str, int] | None = None
    for block in blocks:
        record = quiet_group_record_of(block, prev_kind=prev_kind, prev_owner=prev_owner)
        prev_kind = record.kind
        prev_owner = _source_owner_of(block)
        records.append(record)
    return records


def _last_splitter_index(records: Sequence[QuietGroupRecord]) -> int:
    """The last index whose record is a splitter, or -1 when there is none."""
    last = -1
    for index, record in enumerate(records):
        if group_splitter_of(record):
            last = index
    return last


class PlannedQuietGroup(NamedTuple):
    """One planned fold: the record span, its derived facts, and whether the
    span's head is cut (the caller's verdict, stated as the ``+``)."""

    span: tuple[int, int]
    group: QuietGroup
    span_head_loaded: bool


def _quiet_fold_boundary(
    block: TranscriptBlock,
    *,
    prev_kind: str | None = None,
    prev_owner: tuple[str, int] | None = None,
) -> bool:
    """Whether ``block`` is a boundary a span may fold against.

    A splitter is; another group's BAR is not: the bar stands for rows that are
    still on screen (its hidden members), so a span touching it is the
    continuation of a folded group — folding it would put two bars over one
    logical run (the drain seam the round-1 review named). The module's
    whole-span refusal, applied across a seam. ``prev_kind`` is the fold's
    context for a context-dependent row only (an image beside the run).
    """
    if isinstance(block, QuietGroupBlock):
        return False
    return group_splitter_of(
        quiet_group_record_of(block, prev_kind=prev_kind, prev_owner=prev_owner)
    )


def peer_cycle_rows_of_blocks(blocks: Sequence[TranscriptBlock]):
    """Read current canonical rows, not rendered visibility or result wording."""
    from local_operator.harness.peer_cycles import is_peer_communication_call
    from local_operator.tui.closed_peer_cycles import PeerCycleRow
    from local_operator.tui.widgets.tool_card import ToolCard

    rows = []
    for block in blocks:
        identity = block.work_view_identity or (None, 0)
        source_id = work_record_of_block(block).source_id
        if isinstance(block, PeerMessageBlock) and not isinstance(block, TeamBridgeBlock):
            rows.append(PeerCycleRow(source_id, "peer", *identity, sender=block._sender))
        elif (
            isinstance(block, ToolCard)
            and getattr(block, "peer_display_carrier_owner", None) == identity
        ):
            rows.append(
                PeerCycleRow(
                    source_id,
                    "carrier",
                    *identity,
                    successful=block.state == "success" and not block._partial,
                    never_sent=block.never_sent,
                )
            )
        elif isinstance(block, ToolCard) and is_peer_communication_call(
            block.tool_name, block._args
        ):
            rows.append(
                PeerCycleRow(
                    source_id,
                    "send",
                    *identity,
                    successful=(
                        block.state == "success"
                        and not block._partial
                        and block.peer_cycle_communication_succeeded is True
                    ),
                    never_sent=block.never_sent,
                )
            )
        else:
            rows.append(PeerCycleRow(source_id, "boundary", *identity))
    return rows


def quiet_group_plan(
    blocks: Sequence[TranscriptBlock],
    *,
    prev_block: TranscriptBlock | None = None,
    next_block: TranscriptBlock | None = None,
    head_cut: bool = False,
    prev_kind: str | None = None,
    prev_owner: tuple[str, int] | None = None,
) -> list[PlannedQuietGroup]:
    """The quiet groups a run of blocks contains, as plans to fold.

    ``prev_block``/``next_block`` are the run's neighbours in the transcript
    (None at the view's edge), and they decide the edge spans:

    - a span that starts at the run's top is bounded when ``prev_block`` is a
      splitter; when there is no block above AND the caller reports
      ``head_cut`` (older rows exist beyond the loaded window), the span is
      folded WITH the minimum marker — "at least N" — which is the head-cut
      rule; a head notice above (``QUIET_GROUP_HEAD_CUT``) states the same
      minimum; and when a non-splitter sits above, the span is a fragment of
      a run that continues outside this one and is refused (rows keep their
      cards).
    - a span that ends at the run's bottom is OPEN (the tail, may grow) when
      nothing follows; it is closed when ``next_block`` is a splitter, and
      refused when a non-splitter follows (a fragment again).

    Interior spans are bounded by construction (``quiet_group_stretches``
    splits on splitters). Transient rows (the working line, reasoning) are
    skipped entirely — they are invisible to spacing and take no part in
    boundaries, the same exemption ``_anchor_before`` makes — and the spans
    this returns are indices into the ORIGINAL ``blocks`` list (transients
    included), so a caller slicing members by a span gets the members.

    Both edge checks feed the boundary predicate the SAME ownership context
    the record walk uses (review round 8, R8-2/Q-R9-A2; round 9,
    Q-R10-1). The bottom edge derives it on the spot: the last KEPT row's
    kind and source owner. The top edge needs both fields from its caller —
    ``prev_kind`` is the FAMILY of the kept row ABOVE ``prev_block`` (the row
    whose chain decides whether ``prev_block`` itself is interior) and
    ``prev_owner`` that row's source owner; the page fold derives the pair
    from the loaded prefix (:meth:`TranscriptView._quiet_edge_context`).
    Owner-only context is not enough: the decision table gates the interior
    reading on the predecessor family, so a pair missing the family would
    read every owned picture edge as a splitter and freeze a fragment.
    """
    origin: list[int] = []
    kept: list[TranscriptBlock] = []
    for index, block in enumerate(blocks):
        if getattr(block, "SPACING_TRANSIENT", False):
            continue
        origin.append(index)
        kept.append(block)
    # Replay/pages classify the complete source slice once, before any members
    # are hidden; per-stretch scanners reuse that evidence rather than guessing
    # a new user scope from their clipped input.
    project_work_blocks(kept)
    records = _records_of_blocks(kept)
    plan: list[PlannedQuietGroup] = []
    # Contextual closure owns only a complete, already certified finite source
    # interval. Mask it from the DEFAULT scanner, so it cannot absorb a future
    # cycle or overlap a second bar. No certificate means unchanged S5 behavior.
    from local_operator.tui.closed_peer_cycles import (
        PeerCycleCertificate,
        closed_peer_cycle_candidate,
    )

    positions = {work_record_of_block(block).source_id: index for index, block in enumerate(kept)}
    occupied: set[int] = set()
    for index, block in enumerate(kept):
        certificate = getattr(block, "peer_cycle_certificate", None)
        if not isinstance(certificate, PeerCycleCertificate) or len(positions) != len(kept):
            continue  # A duplicate source ID cannot certify one owner interval.
        if not certificate.member_ids or any(
            source_id not in positions for source_id in certificate.member_ids
        ):
            continue
        indices = [positions[source_id] for source_id in certificate.member_ids]
        start, end = indices[0], indices[-1]
        if (
            start != index
            or indices != list(range(start, end + 1))
            or any(position in occupied for position in indices)
        ):
            continue
        members = kept[start : end + 1]
        group = closed_peer_cycle_candidate(peer_cycle_rows_of_blocks(members), certificate)
        if group is None:
            continue
        plan.append(PlannedQuietGroup((origin[start], origin[end]), group, True))
        for position in indices:
            occupied.add(position)
            records[position] = QuietGroupRecord(kind="other", id=records[position].id)
    for span_from, span_to in quiet_group_stretches(records):
        span_head_loaded = True
        if span_from == 0:
            if prev_block is not None:
                if not _quiet_fold_boundary(prev_block, prev_kind=prev_kind, prev_owner=prev_owner):
                    continue  # fragment: the span continues into rows on hand
                if getattr(prev_block, "QUIET_GROUP_HEAD_CUT", False):
                    span_head_loaded = False  # the same "at least N" marker
            elif head_cut:
                span_head_loaded = False  # the "at least N" marker
        open_below = True
        if span_to == len(records) - 1:
            if next_block is not None:
                if not _quiet_fold_boundary(
                    next_block,
                    prev_kind=records[-1].kind,
                    prev_owner=_source_owner_of(kept[-1]) if kept else None,
                ):
                    continue  # fragment: the span continues into rows below
                open_below = False
        else:
            open_below = False
        group = quiet_group_of_segment(
            records,
            (span_from, span_to),
            span_head_loaded=span_head_loaded,
            open=open_below,
        )
        if group is not None:
            plan.append(
                PlannedQuietGroup((origin[span_from], origin[span_to]), group, span_head_loaded)
            )
    return sorted(plan, key=lambda entry: entry.span[0])


def fold_quiet_group_list(
    blocks: Sequence[TranscriptBlock],
    *,
    prev_block: TranscriptBlock | None = None,
    next_block: TranscriptBlock | None = None,
    head_cut: bool = False,
    fold_width: int = 0,
    prev_kind: str | None = None,
    prev_owner: tuple[str, int] | None = None,
) -> list[TranscriptBlock]:
    """Fold a run of NOT-YET-MOUNTED blocks: the list form of the fold.

    Used where the run is built off-screen and mounted later (a backward
    history page is collected, then inserted above the viewport): each
    planned group's bar is spliced in before its members and the members'
    ``display`` is switched off up front, so the mount paints the folded
    state directly. Mounted appends take no list form at all — they stream
    through :class:`QuietGroupTracker`, which sees each row at the moment it
    lands; both readers call the one ``quiet_group_plan``, so the definition
    is not restated per seam.
    """
    run = list(blocks)
    plan = quiet_group_plan(
        run,
        prev_block=prev_block,
        next_block=next_block,
        head_cut=head_cut,
        prev_kind=prev_kind,
        prev_owner=prev_owner,
    )
    for planned in reversed(plan):
        members = run[planned.span[0] : planned.span[1] + 1]
        certificate = getattr(members[0], "peer_cycle_certificate", None)
        if certificate is not None and tuple(planned.group.row_ids) == certificate.member_ids:
            members = [
                member for member in members if not getattr(member, "SPACING_TRANSIENT", False)
            ]
        bar = QuietGroupBlock(
            planned.group, partial=not planned.span_head_loaded, fold_width=fold_width
        )
        run.insert(planned.span[0], bar)
        bar.adopt_members(members)
        certificate = getattr(members[0], "peer_cycle_certificate", None)
        if certificate is not None and tuple(planned.group.row_ids) == certificate.member_ids:
            for member in members:
                member.peer_cycle_closed = certificate
    return run


@dataclass
class _QuietTrailingSpan:
    """The trailing stretch of the transcript since the last splitter: the
    rows a future receipt would join (a group in the making).

    Only the BLOCKS are held. The records a formation or a restate judges by
    are re-derived from them (:func:`_records_of_blocks`) — the append-time
    snapshot goes stale the moment a member row changes (S5 remediation), so
    keeping a second copy would invite reading the wrong one.
    """

    blocks: list[TranscriptBlock]


class QuietGroupTracker:
    """The incremental quiet-group fold over a live transcript (design §5, S5).

    One of these lives on each :class:`TranscriptView` and is fed every
    mounted append (``note_append``); it watches the render stream, so it can
    act at the exact moment a run becomes a group — the second receipt —
    instead of re-deriving per render the way a pure client does.

    The state is exactly two things: the OPEN group (a bar whose facts still
    grow as receipts arrive) and the trailing stretch since the last
    splitter (a group in the making, whose rows are still ordinary cards).
    A splitter clears both — that is the latch: a closed group's facts can
    never move again because no later append reaches its records. Receipts
    and tool rows extend the open group or the trailing stretch; anything
    else (a user row, a notice, visible prose) clears them, which is the
    boundary vocabulary ``tui/quiet_groups.py`` owns.

    THE LIVE RE-READ (S5 remediation): facts are derived from the blocks ON
    HAND at formation and at every restate, never from the append-time
    records — the stream snapshots once per append, and a row can change
    after its mount (an assistant row whose text lands, a tool row that
    settles or fails). A member that re-reads as a splitter would mean the
    bar hides a row the reader must see; the restate then DISSOLVES the bar
    (unfolds its members, removes it) rather than keep hiding — the safe
    direction every refusal in this module takes. A member that only settles
    or fails AFTER the bar closed does not move its facts; the latch holds.

    A resync exists for the join between the incremental stream and a
    clear: ``reset`` calls it, re-deriving the state from the transcript's
    own tail. Replay and page appends need no call — replay streams through
    ``note_append`` like any other append, and a collected page is folded in
    one plan BEFORE it mounts, so no seam re-derives after the fact. The
    resync reads the trailing stretch back
    — a bar means the open group is the one on screen, a lone trigger means
    the stretch is a candidate — and never creates a bar itself: an unbarred
    stretch with two or more triggers is left alone (it is either already
    folded or was refused as a fragment, and folding it here would state a
    count over rows whose boundary the tracker cannot vouch for).
    """

    def __init__(self, view: TranscriptView) -> None:
        self._view = view
        self._open: QuietGroupBlock | None = None
        self._trailing: _QuietTrailingSpan | None = None
        self._last_record: QuietGroupRecord | None = None
        self._work_projector = WorkProjector()
        self._last_work_block: TranscriptBlock | None = None
        self._pending_owned_page: tuple[tuple[str | None, int], bool] | None = None
        # Bounded, body-free quiet START ownership. Result callbacks cannot
        # close whatever happens to be at the tail after navigation or a peer.
        self._peer_cycle_pending: dict[str, tuple[Any, object]] = {}
        self._peer_cycle_certificates: dict[str, Any] = {}
        #: The source-owner coordinate of the last source row this fold saw,
        #: carried beside the record so the ownership arm of
        #: ``quiet_group_record_of`` keeps working across separate appends
        #: (a receipt, then its pictures one row at a time). Cleared wherever
        #: ``_last_record`` is re-derived from the actual tail.
        self._last_owner: tuple[str, int] | None = None
        #: The transcript's head-cut verdict (the caller's; see `resync`).
        self._head_cut = False

    # -- feeding -------------------------------------------------------------

    def _peer_cycle_tail(self) -> list[TranscriptBlock]:
        from local_operator.tui.closed_peer_cycles import MAX_PEER_CYCLE_ROWS

        members: list[TranscriptBlock] = []
        for block in reversed(self._view._blocks):
            if getattr(block, "SPACING_TRANSIENT", False) or isinstance(block, QuietGroupBlock):
                continue
            if getattr(block, "peer_cycle_closed", None) is not None:
                break  # Completed cycles cannot lend a send to the next one.
            if peer_cycle_rows_of_blocks([block])[0].kind == "boundary":
                break
            members.append(block)
            if len(members) > MAX_PEER_CYCLE_ROWS:
                return []  # Refuse overflow; never certify a truncated suffix.
        return list(reversed(members))

    def start_peer_cycle(self, call_id: str, origin: object = None) -> None:
        from local_operator.tui.closed_peer_cycles import (
            MAX_PENDING_PEER_CYCLES,
            begin_peer_cycle,
        )

        if call_id in self._peer_cycle_pending:
            return  # A duplicated start cannot move the finite captured end.
        start = begin_peer_cycle(
            peer_cycle_rows_of_blocks(self._peer_cycle_tail()), self._view.work_identity, call_id
        )
        if start is not None:
            if len(self._peer_cycle_pending) >= MAX_PENDING_PEER_CYCLES:
                self._peer_cycle_pending.pop(next(iter(self._peer_cycle_pending)))
            self._peer_cycle_pending[call_id] = (start, origin)

    def finish_peer_cycle(
        self,
        call_id: str,
        tool_name: str,
        result: Any,
        origin: object = None,
        *,
        event_failed: bool = False,
    ) -> bool:
        from local_operator.tui.closed_peer_cycles import close_peer_cycle

        pending = self._peer_cycle_pending.pop(call_id, None)
        if event_failed or pending is None or pending[1] is not origin:
            return False
        members = self._peer_cycle_tail()
        records = peer_cycle_rows_of_blocks(members)
        certificate = close_peer_cycle(
            pending[0], records, self._view.work_identity, call_id, tool_name, result
        )
        return self._apply_peer_cycle(certificate, members)

    def consume_replayed_peer_cycle(self, certificate: Any, result: Any = None) -> bool:
        """A raw quiet pair already certified this finite, not necessarily tail interval."""
        from local_operator.tui.closed_peer_cycles import (
            MAX_PEER_CYCLE_ROWS,
            PeerCycleCertificate,
            close_peer_cycle,
        )

        if (
            not isinstance(certificate, PeerCycleCertificate)
            or (certificate.session_id, certificate.view_epoch) != self._view.work_identity
        ):
            return False
        source = [
            block
            for block in self._view._blocks[-(MAX_PEER_CYCLE_ROWS * 2 + 16) :]
            if not isinstance(block, QuietGroupBlock)
            and not getattr(block, "SPACING_TRANSIENT", False)
        ]
        ids = [work_record_of_block(block).source_id for block in source]
        if len(set(ids)) != len(ids):
            return False
        positions = {source_id: index for index, source_id in enumerate(ids)}
        if not certificate.member_ids or any(
            source_id not in positions for source_id in certificate.member_ids
        ):
            return False
        indices = [positions[source_id] for source_id in certificate.member_ids]
        if indices != list(range(indices[0], indices[-1] + 1)):
            return False
        members = source[indices[0] : indices[-1] + 1]
        # An offscreen replay carries the local immutable certificate AFTER
        # its raw-pair prepass, not a fake result or copied message body. A raw
        # mounted result is checked again when that ordered seat is available.
        verified = (
            certificate
            if result is None
            else close_peer_cycle(
                certificate,
                peer_cycle_rows_of_blocks(members),
                self._view.work_identity,
                certificate.quiet_call_id,
                getattr(result, "tool_name", ""),
                result,
            )
        )
        return self._apply_peer_cycle(verified, members)

    def apply_display_record(self, record: Any) -> bool:
        """Adopt trusted producer metadata only against complete current seats.

        No raw message.details stamp enters this seam. Ordered exact membership
        refuses missing, foreign, duplicate, unfinished and attention rows; a
        later real final is outside the bounded proof, not a closure trigger.
        """
        from local_operator.harness.peer_cycle_display import MAX_SOURCE_IDS
        from local_operator.tui.closed_peer_cycles import PeerCycleCertificate
        from local_operator.tui.widgets.tool_card import ToolCard

        identity = self._view.work_identity
        if (
            not isinstance(record, dict)
            or type(record.get("version")) is not int
            or record.get("version") != 1
            or not isinstance(record.get("quiet_call_id"), str)
            or not record["quiet_call_id"]
            or record.get("session_id") != identity[0]
        ):
            return False
        ids = record.get("member_ids")
        roles = record.get("members")
        if (
            not isinstance(ids, list)
            or not 2 <= len(ids) <= MAX_SOURCE_IDS
            or any(not isinstance(key, str) or not key for key in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(roles, list)
            or any(not isinstance(role, dict) for role in roles)
            or [role.get("source_id") for role in roles] != ids
        ):
            return False
        source = [
            block
            for block in self._view._blocks[-(MAX_SOURCE_IDS * 2 + 16) :]
            if not isinstance(block, QuietGroupBlock)
            and not getattr(block, "SPACING_TRANSIENT", False)
        ]
        positions = [
            i for i, block in enumerate(source) if work_record_of_block(block).source_id in ids
        ]
        if len(positions) != len(ids) or positions != list(range(positions[0], positions[-1] + 1)):
            return False
        members = source[positions[0] : positions[-1] + 1]
        if [work_record_of_block(block).source_id for block in members] != ids:
            return False
        for block, role in zip(members, roles, strict=True):
            if block.work_view_identity != identity:
                return False
            if role["role"] == "peer":
                if not isinstance(block, PeerMessageBlock) or isinstance(block, TeamBridgeBlock):
                    return False
            elif role["role"] in {"send", "carrier"}:
                if (
                    not isinstance(block, ToolCard)
                    or block.state != "success"
                    or block._partial
                    or block.never_sent
                ):
                    return False
                if role["role"] == "carrier" and block.tool_name != "eval":
                    return False
                if role["role"] == "send" and block.peer_cycle_communication_succeeded is not True:
                    return False
            else:
                return False
        session_id, view_epoch = identity
        if not session_id:
            return False
        certificate = PeerCycleCertificate(
            session_id,
            view_epoch,
            record["quiet_call_id"],
            tuple(ids),
            owner_kind="peer_cycle_display",
        )
        carriers = [
            block for block, role in zip(members, roles, strict=True) if role["role"] == "carrier"
        ]
        for block in carriers:
            block.peer_display_carrier_owner = identity
        if self._apply_peer_cycle(certificate, members):
            return True
        for block in carriers:
            block.peer_display_carrier_owner = None
        return False

    def _apply_peer_cycle(self, certificate: Any, members: list[TranscriptBlock]) -> bool:
        from local_operator.tui.closed_peer_cycles import closed_peer_cycle_candidate

        group = closed_peer_cycle_candidate(peer_cycle_rows_of_blocks(members), certificate)
        if group is None:
            return False
        # Exact inventory (not any overlap) permits in-place closure of an
        # existing default bar. Its actual reader-open bit is never OR-merged.
        from local_operator.tui.closed_peer_cycles import MAX_PEER_CYCLE_ROWS

        window = self._view._blocks[-(MAX_PEER_CYCLE_ROWS * 2 + 16) :]
        source_ids = [
            work_record_of_block(block).source_id
            for block in window
            if not isinstance(block, QuietGroupBlock)
            and not getattr(block, "SPACING_TRANSIENT", False)
        ]
        if len(set(source_ids)) != len(source_ids):
            return False
        old = [
            block
            for block in window
            if isinstance(block, QuietGroupBlock)
            and any(member in block._members for member in members)
        ]
        if len(old) > 1 or (
            old
            and tuple(work_record_of_block(member).source_id for member in old[0]._members)
            != certificate.member_ids
        ):
            return False
        members[0].peer_cycle_certificate = certificate
        if old:
            bar = old[0]
            # This certificate describes exactly these expanded members, not a
            # guessed whole turn beyond an unloaded head.
            bar.partial = False
            bar.restate_group(group)
        else:
            focused = self._view.app.focused
            self._form(
                members,
                group,
                False,
                reader_open=(
                    any(member is focused or member in focused.ancestors for member in members)
                    if focused is not None
                    else False
                ),
            )
            bar = self._open
        if bar is None:
            return False
        bar.peer_cycle_certificate = certificate
        for member in members:
            member.peer_cycle_closed = certificate
        self._open = None
        self._trailing = None
        self._last_record = None
        self._last_owner = None
        return True

    def note_append(self, block: TranscriptBlock) -> None:
        """One mounted append, in order."""
        if getattr(block, "SPACING_TRANSIENT", False):
            return
        if isinstance(block, QuietGroupBlock):
            # Bars are inserted by this fold, never appended through the mount
            # seam; reaching here means a caller mounted one by hand and the
            # safe reading is to leave it alone.
            return
        if self._last_work_block is not None:
            # A streaming assistant may have become a final since its mount.
            # Re-read the adjacent source, not its rendered text or all history.
            self._work_projector.step(work_record_of_block(self._last_work_block))
        block.work_view_identity = self._view.work_identity
        block.work_foreign = False
        block.internal_work_membership = self._work_projector.step(work_record_of_block(block))
        self._last_work_block = block
        sync_work_dormancy(block, block.internal_work_membership)
        prev_kind = self._last_record.kind if self._last_record is not None else None
        record = quiet_group_record_of(block, prev_kind=prev_kind, prev_owner=self._last_owner)
        self._last_record = record
        self._last_owner = _source_owner_of(block)
        if quiet_family_of(record) is not None:
            self._receipt(block)
        elif not group_splitter_of(record):
            self._inside(block)
        else:
            self._close()
        from local_operator.harness.peer_cycles import remember_peer_cycle_certificate
        from local_operator.tui.closed_peer_cycles import PeerCycleCertificate

        certificate = getattr(block, "peer_cycle_certificate", None)
        if (
            isinstance(certificate, PeerCycleCertificate)
            and (certificate.session_id, certificate.view_epoch) == self._view.work_identity
        ):
            remember_peer_cycle_certificate(self._peer_cycle_certificates, certificate)
        source_id = work_record_of_block(block).source_id
        for certificate in tuple(self._peer_cycle_certificates.values()):
            if certificate.last_member_source_id == source_id:
                self.consume_replayed_peer_cycle(certificate)

    def _receipt(self, block: TranscriptBlock) -> None:
        bar = self._live_bar()
        if bar is not None:
            bar.admit_member(block)
            self._restate(bar)
            return
        trailing = self._live_trailing()
        if trailing is not None:
            index = self._view_index(trailing.blocks[0])
            if index is None:
                self._trailing = None
                return
            if not self._span_head_bounded(index):
                # The span's top edge is not a boundary: rows above are ON
                # HAND and in-span, so a bar would state a count over a
                # fragment of something larger. The module refuses the same
                # sub-span; here the rows degrade to their ordinary cards,
                # which is the safe direction. Keep accumulating so a later
                # attempt is judged on the same span.
                trailing.blocks.append(block)
                return
            partial = self._span_head_partial(index)
            blocks = [*trailing.blocks, block]
            # LIVE RE-READ (S5 remediation): judge the span by the blocks on
            # hand, not the append-time records — a row that changed after
            # its mount (a writer that settled, an assistant row whose text
            # landed) must count as it is now.
            records = _records_of_blocks(blocks)
            last_splitter = _last_splitter_index(records)
            if last_splitter >= 0:
                # A member re-read as a splitter: the span is not a run a bar
                # can state (belt breach — the mount order and the empty-
                # assistant boundary are supposed to make this unreachable).
                # Keep accumulating from the stretch after the splitter;
                # never fold across a row the reader must see.
                self._reseed_trailing(blocks, last_splitter)
                return
            group = quiet_group_of_segment(
                records, (0, len(records) - 1), span_head_loaded=not partial, open=True
            )
            if group is not None:
                self._form(blocks, group, partial)
                return
            # Fewer than two triggers so far: this is not a group yet — keep
            # the span growing (the second receipt is what makes it one).
            trailing.blocks.append(block)
            return
        self._trailing = _QuietTrailingSpan(blocks=[block])

    def _inside(self, block: TranscriptBlock) -> None:
        bar = self._live_bar()
        if bar is not None:
            bar.admit_member(block)
            self._restate(bar)
            return
        # Score every internal append through the SAME scanner. A third actual
        # tool can complete a mixed span after its sole receipt arrived; waiting
        # for another receipt would leave that span permanently fragmented.
        # The planner still refuses tool-only spans, so this adds no unrelated
        # tool-only condensation and keeps the quiet >=2-receipt contract.
        self._receipt(block)

    def restate_member(self, block: TranscriptBlock) -> None:
        """A richer same-ID receipt corrects existing facts, not the span's order.

        The existing scanner re-reads the bar, retaining its disclosure and its
        original open/closed boundary. No replay append or second tracker is
        allowed to masquerade as a new delivery.
        """
        for candidate in self._view.blocks():
            if isinstance(candidate, QuietGroupBlock) and block in candidate._members:
                self._restate(candidate, open=candidate.group.open)
                return

    def reconcile_source_change(self, changed: TranscriptBlock) -> None:
        """An ORDERED source change (a replaced row) re-plans its stretch.

        ``TranscriptView.replace_block`` swaps a row at its own index: the new
        row is the same source position with new provenance, not a tail
        append. Feeding it through ``note_append`` advanced the fold as if it
        arrived last, so a boundary the OLD row caused (a human splitter that
        split a run) could never be undone; and ``reset``/``resync`` -- which
        re-derive the trailing state but deliberately never form a missing
        bar -- cannot form the run either. This entry point is the missing
        third operation, built from the SAME parts the incremental fold uses:
        from the rows actually on hand it resolves the affected maximal
        source stretch with the existing boundary vocabulary, re-plans it
        with ``quiet_group_of_segment``, forms through the same ``_form``
        seam, restores reader-open intent by overlapping source-member
        identities, and resyncs the tracker to the ACTUAL tail so the next
        real append joins the right state. Only bars whose members intersect
        the changed stretch move; untouched bars and their frozen arithmetic
        are left alone, and descriptive correction stays ``restate_member``'s
        job (review round 4, R4-1/Q-R5-2).
        """
        # THE ORDERED SOURCE WALK. Bars are view objects, not source records:
        # their members stay mounted as siblings (the fold is a visibility
        # switch), so the view's own order IS source order once bars are
        # skipped. Expanding members AND then meeting the same physical rows
        # again listed every member twice and left a synthetic bar standing as
        # the "row above" the span, which refused the affected stretch and let
        # the old bars survive the repair (review round 5, R1). Each source row
        # is taken ONCE, by identity, with the bar that owns it recorded for the
        # touched-bar reconciliation.
        owner_of: dict[TranscriptBlock, QuietGroupBlock] = {}
        for bar in self._view.blocks():
            if isinstance(bar, QuietGroupBlock):
                for member in bar._members:
                    owner_of[member] = bar
        source: list[TranscriptBlock] = []
        owners: list[QuietGroupBlock | None] = []
        for block in self._view.blocks():
            if getattr(block, "SPACING_TRANSIENT", False):
                continue
            if isinstance(block, QuietGroupBlock):
                continue
            source.append(block)
            owners.append(owner_of.get(block))
        try:
            position = source.index(changed)
        except ValueError:
            # The row is not on hand (already removed): nothing to re-plan.
            self._reconnect_tail()
            return
        previous_identity = self._view.capture_work_identity()
        self._work_projector = project_work_blocks(source, self._view.work_identity)
        self._last_work_block = source[-1] if source else None
        records = _records_of_blocks(source)
        # The affected maximal stretch: the segment between the nearest real
        # splitters around the changed row, by the one boundary vocabulary
        # the incremental fold already speaks.
        start = 0
        for index in range(position - 1, -1, -1):
            if group_splitter_of(records[index]):
                start = index + 1
                break
        end = len(source)
        for index in range(position + 1, len(source)):
            if group_splitter_of(records[index]):
                end = index
                break
        span = source[start:end]
        span_records = records[start:end]
        if _last_splitter_index(span_records) >= 0:
            # Typed attention can legitimately change a member into a splitter.
            # The row that became a boundary must not stay hidden — but the
            # rows already condensed must not be handed back either: restoring
            # every member and removing the bar is the unfold/refold pair that
            # reads to the operator as the traces flickering between the full
            # detail and the condensed form (see `_dissolve`). Release only the
            # splitter and the rows behind it from its owner, and leave a bar
            # whose own members hold no splitter alone — it still describes
            # exactly the rows it hides. Either way this replan refuses to
            # borrow the old owner's OPEN bit for a new half.
            prior_bar = owner_of.get(changed)
            if prior_bar is not None:
                # Which member, if any, is the row that became a boundary — read
                # off the stamped membership, never a context-less record walk
                # (see `_boundary_member_index`). No such member means the bar
                # still describes exactly the rows it hides, so it is left
                # standing.
                own = self._boundary_member_index(list(prior_bar._members))
                if own >= 0:
                    self._release_splitter(prior_bar, own)
            self._reconnect_tail()
            return  # Bounds are decided in SOURCE space, with the SAME vocabulary the walk
        # used: the row above the span is a real source row (or the window
        # edge), never a synthetic bar. The physical helper reads the bar
        # whenever the span sits under an old one, which is precisely the
        # refusal that let the stale bars stand (review round 5, R1).
        if start == 0:
            partial = self._head_cut
        else:
            previous = source[start - 1]
            if not group_splitter_of(records[start - 1]) and not getattr(
                previous, "QUIET_GROUP_HEAD_CUT", False
            ):
                # On-hand source rows above the span that the boundary
                # vocabulary does not call a boundary: a fragment, refused as
                # the incremental fold refuses it.
                self._reconnect_tail()
                return
            partial = bool(getattr(previous, "QUIET_GROUP_HEAD_CUT", False))
        touched: list[QuietGroupBlock] = []
        for owner in owners[start:end]:
            if owner is not None and owner not in touched:
                touched.append(owner)
        # The reader's open intent travels on overlapping STABLE identities:
        # the member block objects persist across the re-plan (visibility is
        # the fold's switch, never a remount), and the bar's own flag is
        # carried forward below.
        group = quiet_group_of_segment(
            span_records,
            (0, len(span_records) - 1),
            span_head_loaded=not partial,
            open=end >= len(source),
        )
        candidate = identity_of_work_group(group, span) if group is not None else None
        contextual = (
            candidate is not None
            and candidate.user_id is not None
            or any(
                bar._work_identity is not None and bar._work_identity.user_id is not None
                for bar in touched
            )
        )
        if contextual and candidate is not None:
            outside = [quiet_group_record_of(block).id for block in source[:start] + source[end:]]
            owner = retained_work_group(
                previous_identity, candidate, outside, current_ids_unique=True
            )
            reader_open = owner is not None and previous_identity.groups[owner].expanded
        elif contextual:
            reader_open = False
        else:
            reader_open = any(bar._expanded for bar in touched)  # unchanged standalone qg policy
        focused = self._view.app.focused if self._view.is_mounted else None
        focused_ancestors = set(focused.ancestors_with_self) if focused is not None else set()
        focus_refusal = (
            contextual and not reader_open and any(member in focused_ancestors for member in span)
        )
        replacing = group is not None and not focus_refusal
        for bar in touched:
            if replacing:
                # A replacement fold is about to be formed over this span, so
                # this bar must go or the two would stand together — the
                # duplicate-bar reading the operator also reported.
                bar.release_members(bar._members)
                self._view.remove_block(bar)
                continue
            # NOTHING is replacing this fold (the span no longer qualifies, or
            # the reader's focus refuses it), so handing every member back is
            # pure loss: the rows come back on screen now and are taken away
            # again by the next append. That unfold/refold pair IS the reported
            # flicker. Keep the fold and release only the members that actually
            # became boundary rows (a failure, an interruption, a `never sent`,
            # an ask), which is the fact this reconciliation exists to carry.
            own = self._boundary_member_index(list(bar._members))
            if own >= 0:
                self._release_splitter(bar, own)
        if group is not None and not focus_refusal:
            # Written as the explicit pair rather than as `replacing`: a boolean
            # variable does not narrow `group` for the type checker, and the
            # whole-tree pyright gate is fail-closed on exactly that error.
            self._form(span, group, partial, reader_open=reader_open)
        # Reconnect to the ACTUAL tail, formed or refused, touched or not:
        # `_last_record` becomes the true last source row and an untouched live
        # TAIL bar stays the open group, so a later append extends it instead of
        # dying at a synthetic boundary (review round 5, R1: clearing the global
        # open state left the untouched tail frozen at action0 while the control
        # grew to action1).
        self._reconnect_tail()

    def _reconnect_tail(self) -> None:
        """Re-attach the tracker to the ACTUAL view tail after a replan.

        `resync` is the wrong tool for this job: it reads a tail BAR as a
        record of its own — so every later real append then reads as a fresh
        splitter — and it starts from a cleared state that drops the live tail
        registration outright. This only READS the tail back: the stretch after
        the last real splitter, the open bar when the stretch is one that is
        still growing, and `_last_record` from the last actual source row.
        Nothing is formed here (missing historical bars are the planner's job
        in `reconcile_source_change`), and closed historical bars stay latched.
        """
        self._open = None
        self._trailing = None
        self._last_record = None
        blocks = [
            block for block in self._view.blocks() if not getattr(block, "SPACING_TRANSIENT", False)
        ]
        bars = [block for block in blocks if isinstance(block, QuietGroupBlock)]
        source = [block for block in blocks if not isinstance(block, QuietGroupBlock)]
        records = _records_of_blocks(source)
        if records:
            self._last_record = records[-1]
        self._last_owner = _source_owner_of(source[-1]) if source else None
        last_splitter = _last_splitter_index(records)
        stretch = source[last_splitter + 1 :]
        stretch_records = records[last_splitter + 1 :]
        if not stretch:
            return
        bar = next((candidate for candidate in bars if stretch[0] in candidate._members), None)
        if bar is not None and bar.group.open:
            # The tail IS this bar and it is still growing.
            self._open = bar
            return
        triggers = [record for record in stretch_records if quiet_family_of(record) is not None]
        if len(triggers) == 1 or any(record.work is not None for record in stretch_records):
            self._trailing = _QuietTrailingSpan(blocks=stretch)

    def _close(self) -> None:
        """A splitter landed: the latch. Facts from here on are frozen.

        The open bar is restated CLOSED first — it was formed with
        ``open=True`` and would otherwise keep claiming the tail after the run
        ended — and the state is cleared AFTER that restate: the closing
        splitter is the newest row, so nothing may join a stretch from before
        it, and a dissolve's re-seated trailing span goes with the clear. A
        member that only settles or fails from here on does not move the
        bar's facts — no append reaches a closed group again.
        """
        bar = self._live_bar()
        if bar is not None:
            self._restate(bar, open=False)
        self._open = None
        self._trailing = None

    # -- formation -----------------------------------------------------------

    def _form(
        self,
        blocks: list[TranscriptBlock],
        group: QuietGroup,
        partial: bool,
        *,
        reader_open: bool = False,
    ) -> None:
        index = self._view_index(blocks[0])
        if index is None:
            # Cannot happen for a block the tracker just watched append; if
            # it ever could, no bar is better than one that cannot be placed.
            self._trailing = None
            return
        bar = QuietGroupBlock(
            group,
            partial=partial,
            fold_width=self._view.scrollable_content_region.width,
        )
        self._view.insert_blocks(index, [bar])
        bar.adopt_members(blocks, expanded=reader_open)
        self._open = bar
        self._trailing = None

    def _restate(self, bar: QuietGroupBlock, *, open: bool = True) -> None:
        """Re-state a bar's facts from its live member blocks.

        LIVE RE-READ (S5 remediation): the records are re-derived from the
        blocks on hand rather than read back from the append-time snapshots,
        so a member whose row changed after its mount — a tool row that has
        since settled or failed, an assistant row whose text landed — states
        what is true NOW. Only the open span restates during its life; the
        close restate (``open=False``) is the final one before the latch
        freezes the facts.
        """
        records = _records_of_blocks(list(bar._members))
        last_splitter = _last_splitter_index(records)
        if last_splitter >= 0:
            # A member re-reads as a splitter: the bar would hide a row a
            # reader must see. Release THAT row (and the rows behind it) and
            # keep the fold over what is left — see :meth:`_dissolve`.
            self._dissolve(bar, last_splitter)
            return
        group = quiet_group_of_segment(
            records, (0, len(records) - 1), span_head_loaded=not bar.partial, open=open
        )
        if group is not None:
            bar.restate_group(group)

    @staticmethod
    def _boundary_member_index(members: Sequence[TranscriptBlock]) -> int:
        """The first member whose OWN row became attention-bearing, or ``-1``.

        Read off the membership the projection stamped on the row
        (``internal_work_membership.attention``) rather than from a fresh
        record walk over the bar's members. A walk started at the bar's first
        member has no row ABOVE the bar to give that member its family and
        coordinate, so it reports index 0 as a boundary for every bar — and a
        release driven by that index has an empty prefix, unfolds the whole
        fold, and reproduces the very flicker this change removes. The stamped
        membership is also the better fact: it is what the fold admitted the
        row on, so a row that has since become a failure, an interruption, a
        ``never sent`` or an ``ask`` is exactly the row a reader must see.
        """
        for index, member in enumerate(members):
            membership = getattr(member, "internal_work_membership", None)
            if membership is not None and membership.attention != "none":
                return index
        return -1

    def _release_splitter(self, bar: QuietGroupBlock, last_splitter: int) -> int:
        """Release the row that became a boundary; keep the fold standing.

        This is the reported flicker's one cause, and both live teardown sites
        route through here. A member re-reads as a splitter whenever its OWN row
        comes to state something a reader must see — most often a tool that
        FAILED, but equally an interrupted or never-sent one, whose projection
        becomes attention-bearing (``internal_work_membership``: attention is
        set and the role stays ``boundary``). The old reading of that fact
        restored EVERY member and removed the bar, so a fold that had just
        swallowed a batch handed all of its rows back a frame later; the next
        append folded them again. That unfold/refold pair is what reads as the
        traces flickering between the full detail and the condensed form.

        So the fold gives way only where it must: the splitter and the rows
        after it leave the fold and paint in place, while the rows already
        condensed stay condensed. The bar is LATCHED, matching the rule the
        other clients already hold (``docs/design/quiet-turns.md`` §5: the
        native client's "once condensed stays condensed"), which is why the
        surviving prefix keeps its bar even when what remains no longer clears
        the formation floor that admitted it — those rows have already been
        taken off the reader's screen once, and giving them back and taking
        them again is the defect, not the floor.

        A prefix with nothing left in it has no fold to keep, so that case
        still unfolds and removes the bar. Returns the index the release was
        decided on, which is what the caller re-seats the trailing span at.
        """
        members = list(bar._members)
        splitter = self._boundary_member_index(members)
        if splitter < 0:
            # No member's own row carries attention, so fall back to the index
            # the caller derived. That index comes from a record walk over the
            # bar's OWN members, which is trustworthy only INSIDE the bar: with
            # no row above it the walk cannot give the first member a family and
            # coordinate, so a split it reports at index 0 is the bar's own head
            # rather than a row inside it. An interior index is accepted; the
            # head case falls through to the unfold below, which is what a
            # first-member boundary means.
            splitter = last_splitter if last_splitter > 0 else 0
        kept = members[:splitter]
        released = members[splitter:]
        if not kept:
            bar.release_members(members)
            self._view.remove_block(bar)
            self._open = None
            return splitter
        # Adopt the prefix: `adopt_members` re-states the bar's identity from
        # the members it now holds and hides them again (visibility is the
        # fold's switch, so the release below is the only row set that shows).
        bar.adopt_members(kept, expanded=bar._expanded)
        self._open = bar
        records = _records_of_blocks(list(kept))
        group = quiet_group_of_segment(
            records,
            (0, len(records) - 1),
            span_head_loaded=not bar.partial,
            open=False,
        )
        if group is None:
            # The prefix no longer clears the formation floor that admitted it
            # (the released row was part of its count). The fold is LATCHED —
            # handing these rows back is the flicker this change removes — so
            # the bar keeps standing, restated over the rows it still holds
            # rather than over the ones it let go: a bar that went on counting
            # a released row would claim work it no longer hides.
            group = self._latched_group(bar, records)
        bar.restate_group(group)
        bar.release_members(released)
        return splitter

    @staticmethod
    def _latched_group(bar: QuietGroupBlock, records: Sequence[QuietGroupRecord]) -> QuietGroup:
        """The facts of a latched bar, re-derived from the rows it still holds.

        A latched bar stands over a prefix too small to have formed a group on
        its own, so the shared derivation refuses it and the facts have to be
        recomputed here instead of re-used. Everything a reader can see is
        rebuilt from the kept rows: the family narrows to the receipt kinds
        still inside (``mixed`` when more than one survives) and falls back to
        the bar's own word when none does — the fold's family can only narrow as
        rows leave it, which is the direction the definition already permits.
        The count, the work rows and the failures are counted over the kept rows
        only, so the one line never claims a row the fold has released.
        """
        from dataclasses import replace

        from local_operator.harness.rows import is_quiet_turn_name

        triggers = [record for record in records if quiet_family_of(record) is not None]
        families = {quiet_family_of(record) for record in triggers}
        family = bar.group.family if not families else next(iter(families))
        if len(families) > 1:
            family = "mixed"
        sender_counts: dict[str, int] = {}
        for record in triggers:
            if record.sender:
                label = quiet_sender_label(record.sender)
                sender_counts[label] = sender_counts.get(label, 0) + 1
        return replace(
            bar.group,
            family=family,
            count=len(triggers),
            actions=sum(
                1
                for record in records
                if record.kind == "tool" and not is_quiet_turn_name(record.tool_name)
            ),
            failed=sum(
                1 for record in records if record.kind == "tool" and record.tool_state == "failed"
            ),
            senders=(
                tuple(
                    QuietGroupSender(label=label, count=count)
                    for label, count in sender_counts.items()
                )
                if family in ("peer", "mixed")
                else ()
            ),
            row_ids=tuple(record.id for record in records),
            # These two are painted as chips on the bar's line, so they are
            # re-derived from the kept triggers exactly as `count` is: a chip
            # announcing a reply request or a steer for a row the fold has let
            # go would be the same lie as a stale count.
            reply_requested=sum(1 for record in triggers if record.expects_reply is True),
            steered=sum(1 for record in triggers if record.steer is True),
            open=False,
        )

    def _dissolve(self, bar: QuietGroupBlock, last_splitter: int) -> None:
        """Release the boundary row, then keep the live tail coherent.

        The tracker's own seam over :meth:`_release_splitter`. Read the release
        rule there; what this adds is the tracker's state: the suffix that left
        the fold must re-seat the trailing span (:meth:`_reseed_trailing`) or
        the rows after the splitter are never judged again.
        """
        members = list(bar._members)
        splitter = self._release_splitter(bar, last_splitter)
        self._reseed_trailing(members, splitter)

    def _reseed_trailing(self, blocks: list[TranscriptBlock], last_splitter: int) -> None:
        """Re-seat the trailing span at the stretch after the last splitter.

        The "keep accumulating so a later attempt is judged on the same span"
        rule the fragment refusal uses, applied when a re-read finds a
        splitter inside a span: the rows before it can never fold with the
        rows after, so the suffix becomes the span a future receipt joins.
        """
        suffix = blocks[last_splitter + 1 :]
        self._trailing = _QuietTrailingSpan(blocks=suffix) if suffix else None

    # -- liveness ------------------------------------------------------------

    def _live_bar(self) -> QuietGroupBlock | None:
        bar = self._open
        if bar is None:
            return None
        if bar not in self._view.blocks():
            self._open = None  # the view was cleared or rebuilt under us
            return None
        return bar

    def _live_trailing(self) -> _QuietTrailingSpan | None:
        trailing = self._trailing
        if trailing is None:
            return None
        if trailing.blocks[0] not in self._view.blocks():
            self._trailing = None
            return None
        return trailing

    def _span_head_partial(self, first_index: int) -> bool:
        """Whether a span whose first row sits at ``first_index`` must state a
        MINIMUM (its top edge is a window edge, not a boundary)."""
        if first_index == 0:
            return self._head_cut
        previous = self._view._quiet_neighbour(first_index - 1, -1)
        return previous is not None and bool(getattr(previous, "QUIET_GROUP_HEAD_CUT", False))

    def _span_head_bounded(self, first_index: int) -> bool:
        """Whether the row above a span is a real boundary (or a window edge
        the minimum marker can carry), as opposed to an on-hand in-span row
        that makes the span a fragment. False ⇒ refuse to fold.

        The same pair rule as the shared planner's top edge (review round 9,
        Q-R10-1): the boundary predicate reads the row above with its FAMILY
        and its coordinate, derived from the source walk — a call that hands
        it neither is owner-blind here too.
        """
        if first_index == 0:
            return True  # the window edge; partial-ness is `_span_head_partial`
        previous_index = self._view._quiet_neighbour_index(first_index - 1, -1)
        if previous_index is None:
            return True  # the window edge by exhaustion
        previous = self._view._blocks[previous_index]
        if getattr(previous, "QUIET_GROUP_HEAD_CUT", False):
            return True
        above = self._view._quiet_neighbour_index(previous_index - 1, -1)
        prev_kind, prev_owner = self._view._quiet_edge_context(above)
        return _quiet_fold_boundary(previous, prev_kind=prev_kind, prev_owner=prev_owner)

    def _view_index(self, block: TranscriptBlock) -> int | None:
        for index, candidate in enumerate(self._view._blocks):
            if candidate is block:
                return index
        return None

    def adopt_reconciled_page(self) -> None:
        """Reattach a replaced tail only from the actual mounted source ledger.

        A page's synthetic bar is not a source boundary. Replaying a list that
        includes it would lose the loaded USER authority, while retaining the
        retired pointer creates a second group on the next append. Exact ordered
        member inventory plus the current session/epoch/USER/stretch certificate
        permits adoption; ambiguous or stale transactions never guess a bar or
        combine expansion preferences. Legacy/default page folding is untouched.
        """
        pending, self._pending_owned_page = self._pending_owned_page, None
        if pending is None or pending[0] != self._view.work_identity:
            return
        self._head_cut = pending[1]
        mounted = [b for b in self._view.blocks() if not getattr(b, "SPACING_TRANSIENT", False)]
        source = [b for b in mounted if not isinstance(b, QuietGroupBlock)]
        # Match the ownership snapshot's existing bound; an unbounded or
        # duplicate-ID ledger cannot certify a new automatic tail owner.
        source_ids = [quiet_group_record_of(b).id for b in source]
        if len(source_ids) > 4096 or len(set(source_ids)) != len(source_ids):
            self._open = None
            self._trailing = None
            return
        self._work_projector = project_work_blocks(source, self._view.work_identity)
        self._last_work_block = source[-1] if source else None
        records = _records_of_blocks(source)
        self._last_record = records[-1] if records else None
        self._last_owner = _source_owner_of(source[-1]) if source else None
        self._open = None
        self._trailing = None
        start = _last_splitter_index(records) + 1
        span = source[start:]
        if not span:
            return
        group = quiet_group_of_segment(
            records,
            (start, len(records) - 1),
            span_head_loaded=start > 0 or not self._head_cut,
            open=True,
        )
        span_objects = {id(member) for member in span}
        owners = [
            bar
            for bar in mounted
            if isinstance(bar, QuietGroupBlock)
            and any(id(member) in span_objects for member in bar._members)
        ]
        if group is None:
            if not owners:
                self._trailing = _QuietTrailingSpan(blocks=span)
            return
        from dataclasses import replace

        if len(owners) != 1 or list(owners[0]._members) != span:
            return  # a split/merge/collision is not an ownership certificate
        bar = owners[0]
        identity = identity_of_work_group(group, span, expanded=bar.expanded)
        if (
            identity is not None
            and identity.session_id
            and identity.session_id.strip()
            and identity.user_id is not None
            and not identity.mixed_owners
            and (identity.session_id, identity.view_generation) == self._view.work_identity
            and bar._work_identity is not None
            and identity == replace(bar._work_identity, expanded=bar.expanded)
        ):
            self._open = bar

    # -- resync --------------------------------------------------------------

    def resync(self, *, head_cut: bool) -> None:
        """Re-derive the tracker state from the transcript's own tail.

        Called on a clear (there is nothing on hand); a rebuilt view with a
        windowed head passes the caller's ``head_cut`` verdict.
        """
        self._open = None
        self._trailing = None
        self._last_record = None
        self._head_cut = bool(head_cut)
        blocks = [
            block for block in self._view.blocks() if not getattr(block, "SPACING_TRANSIENT", False)
        ]
        self._work_projector = project_work_blocks(blocks, self._view.work_identity)
        self._last_work_block = next(
            (block for block in reversed(blocks) if not isinstance(block, QuietGroupBlock)), None
        )
        records = _records_of_blocks(blocks)
        # The trailing stretch: everything after the last splitter.
        last_splitter = _last_splitter_index(records)
        stretch = blocks[last_splitter + 1 :]
        stretch_records = records[last_splitter + 1 :]
        if stretch_records:
            self._last_record = stretch_records[-1]
        self._last_owner = _source_owner_of(stretch[-1]) if stretch else None
        if stretch and isinstance(stretch[0], QuietGroupBlock):
            # The tail already carries a bar: adopt it as the open group, its
            # facts as they stand (the bar authored them; growth re-states).
            self._open = stretch[0]
            return
        triggers = [record for record in stretch_records if quiet_family_of(record) is not None]
        if len(triggers) == 1 or any(record.work is not None for record in stretch_records):
            self._trailing = _QuietTrailingSpan(blocks=stretch)

    def reset(self) -> None:
        """After a clear: nothing on hand, nothing to fold."""
        self._peer_cycle_pending.clear()
        self._peer_cycle_certificates.clear()
        self.resync(head_cut=False)

    def set_head_cut(self, cut: bool) -> None:
        """The window's head verdict (see ``TranscriptView.set_quiet_head_cut``).

        Consumed only where a span's top edge sits at index zero; anywhere
        else the on-hand neighbour above the span decides (
        ``_span_head_bounded``)."""
        self._head_cut = bool(cut)


class AskResponseBlock(WakeBlock):
    """The receipt for a queued ask settling — a tool-ledger card, expandable.

    Design §5.1: the ``ask_response``/``ask_timeout`` rows render in the
    tool-card visual family, collapsed to one line and expandable to the
    questions and the answers that were given.

    WHY IT IS A ``WakeBlock`` SUBCLASS rather than a fresh
    ``ExpandableActionBlock``. The two rows are the same SHAPE — an agent-side
    event with no user keystroke behind it, delivered into the transcript and
    opened by Enter/click/Space — and inheriting buys the whole ledger
    contract: the shared name column, the blank row of air above and below
    (``SPACING_KIND``/``SPACING_AIRY``), hover/focus affordances, the width
    guard, and the copy gutter. A parallel implementation is how one of those
    silently drifts (the failure mode the base class's own docstring names).

    What it OVERRIDES is the expansion and the name. The wake's expansion
    re-dumps the delivered prompt; an ask's must show the Q&A the prompt was
    answered with, because that is the fact the user came back to check — "what
    did I tell it, and when?".

    THE COLLAPSED LINE IS THE SHARED COPY, from ``harness/rows``: the same
    string the phone's fold paints, for the reason that module exists (one row
    decision, two surfaces). It is truncated to the row's budget by
    :meth:`_build_row`; the expansion below carries the detail, so nothing the
    one-liner drops is unreachable.

    SECRET ANSWERS SHOW KEYS ONLY, and that is enforced upstream rather than
    here: the wire's ``answers`` for a secret cell carry the credential's NAME
    (``[<key>]``), never its value (design §4). This widget therefore has no
    branch for the case and must never grow one — a surface that resolved a
    secret to render it would be the leak the contract exists to prevent.
    """

    #: The INHERITED class, deliberately, and this is the one place the
    #: ledger's naming convention is not followed: ``test_minimalism`` pins the
    #: exact selector text that opts an expanding row out of the height-1 pin
    #: (``ToolCard.tool-expanded, WakeBlock.wake-expanded, …``), so a row that
    #: named its own class would have to edit that pinned list to stay off
    #: ``auto`` — and editing a guard to admit new code is how a guard stops
    #: being one. The type selector matches this subclass, so the pin and the
    #: opt-out both reach it with the sheet untouched.
    EXPANDED_CLASS = WakeBlock.EXPANDED_CLASS

    #: The ledger's name column and icon: the ``ask`` tool's, so the receipt
    #: lines up in a column with the ``ask`` call it answers (the tool card
    #: registers the same name; see ``tool_card``'s ``row.name_meta``).
    tool_name = "ask"

    def __init__(
        self,
        details: Mapping[str, Any] | None,
        *,
        kind: str,
        fold_width: int = 0,
    ) -> None:
        #: ``"response"``, ``"timeout"`` or ``"withdrawn"``. A string rather
        #: than a bool because all three branches read it: an answer and a late
        #: answer are responses, a deadline is its own receipt, and an ask the
        #: AGENT took back is a third fact (nobody answered and nothing is owed).
        self._kind = kind
        self._details: dict[str, Any] = dict(details or {})
        super().__init__(str(self._details.get("text") or ""), fold_width=fold_width)

    def _notice_fn(self) -> Callable[[Mapping[str, Any] | None], Any]:
        """The shared ``(text, ink)`` author for this row's KIND.

        One lookup rather than a ternary per caller: the summary, the fit and
        the ink all resolve the same receipt, and three copies of the kind->
        function mapping is how one of them ends up on the wrong words.
        """
        from local_operator.harness.rows import (
            ask_response_notice,
            ask_timeout_notice,
            ask_withdrawn_notice,
        )

        return {
            "timeout": ask_timeout_notice,
            "withdrawn": ask_withdrawn_notice,
        }.get(self._kind, ask_response_notice)

    def _parts_fn(self) -> Callable[[Mapping[str, Any] | None], Any]:
        """The shared ``(ask_id, name, state, ink)`` author for this KIND.

        The parts form is what lets :meth:`_fit_summary` shrink the NAME and keep
        the state whole; it is resolved beside :meth:`_notice_fn` so the two can
        never name different receipts for one row.
        """
        from local_operator.harness.rows import (
            ask_response_parts,
            ask_timeout_parts,
            ask_withdrawn_parts,
        )

        return {
            "timeout": ask_timeout_parts,
            "withdrawn": ask_withdrawn_parts,
        }.get(self._kind, ask_response_parts)

    def _summary(self) -> tuple[str, str]:  # type: ignore[override]
        """``(identity, body)`` — the shared one-liner, and the envelope.

        The body is the delivered text (``details['text']``), kept as the
        fallback for an expansion this row cannot build from structured data:
        a timeout carries no answers, and an older runtime's row may carry no
        ``questions`` at all, so the card would otherwise expand to nothing.
        """
        identity, _ = self._notice_fn()(self._details)
        return identity, str(self._details.get("text") or "")

    def _fit_summary(self, identity: str, budget: int) -> str:
        """Fit the receipt by shrinking the NAME; the STATE is not cut for it.

        The whole-sentence fit (``WakeBlock._fit_summary``) trims the tail, and
        on this row the tail IS the state — so at 80 columns a reader saw
        ``Answered, d…`` and a timeout lost "the agent goes ahead without your
        answer" entirely (review round 1, M1). The state is the audit content of
        the row; the name is a handle that the id beside it already disambiguates.

        So the parts are composed here instead: id, then the name fitted to the
        room left at the END of the row, then the state whole. When the room is
        too small for the name to be words at all (:data:`ASK_NAME_MIN_CELLS`),
        the name is dropped rather than stubbed — that fallback is ``id —
        state``, and at a budget too small even for that the tail IS cut, by
        ``truncate_cells`` at the row's own width. That is the row running out
        of cells, not the fit preferring the name over the state: no width that
        can carry ``id — state`` loses any of it. ``identity`` is not read — the
        parts carry the same words, and reading them is what lets the shrinking
        land on one field.
        """
        from local_operator.harness.rows import ASK_NAME_MIN_CELLS, fit_name_cells
        from local_operator.tui.widgets.tool_card import truncate_cells

        ask_id, name, state, _ = self._parts_fn()(self._details)
        id_only = f"{ask_id} — {state}"
        if not name:
            return truncate_cells(id_only, budget)
        lead = f'{ask_id} · "'
        tail = f'" — {state}'
        room = budget - cell_len(lead) - cell_len(tail)
        if room < ASK_NAME_MIN_CELLS:
            return truncate_cells(id_only, budget)
        return f"{lead}{fit_name_cells(name, room)}{tail}"

    def _summary_ink(self) -> str:
        """The receipt's ink is the SEVERITY the shared row computed, not the kind.

        ``ask_response_notice`` / ``ask_timeout_notice`` already decide the ink —
        ``harness/rows`` states the rule the two surfaces fold: an answer is a
        receipt, a LATE answer is a receipt the user should notice, and a
        decline is a plain state. This widget is the terminal half of that one
        decision, so it reads the verdict off the notice rather than off
        ``kind``. Branching on the kind alone is what painted a late answer in
        ``dim`` beside the amber timeout row that reports the SAME missed
        deadline (audit C: ``late`` is a ``response``, and a ``response`` was
        dim by definition).

        Only the warning tier is mapped here: ``info`` is this band's own ink
        (``super()``), and a future ``error`` severity would have to be given
        one here rather than passed through, because ``_build_row`` hands this
        name to ``theme_mod.semantic_color``, which raises on a non-token.
        """
        _, severity = self._notice_fn()(self._details)
        return "warning" if severity == "warning" else super()._summary_ink()

    def _append_summary(self, row: Text, summary: str, style: Style) -> None:
        """The ID leads the body and it is painted `muted` (design round 1, D-3).

        The receipt painted its whole line in the row's SEVERITY ink, which for
        an info receipt is `dim` — 4.18:1 dark and 3.46:1 light. That is honest
        for the state phrase (it is the same sentence as the ledger it reports),
        but the id is a HANDLE: a reader who wants to match it against an agent's
        prose or paste it into a report has to read it off this line, and `muted`
        measures 7.93:1 dark / 6.58:1 light. One field, one ink — the state keeps
        the ink its severity chose.

        ``find`` rather than ``startswith``: on the RTL ramps `localized_display`
        may prefix the line with an isolate, and the id still has to be found
        behind it. A summary that does not carry the id at all (an older row
        with no parts) paints whole, in the row's ink — the pre-fix behaviour.
        """
        ask_id, _name, _state, _ink = self._parts_fn()(self._details)
        at = summary.find(ask_id) if ask_id else -1
        if at < 0:
            row.append(summary, style=style)
            return
        muted = Style(color=theme_mod.semantic_color("muted"))
        if at:
            row.append(summary[:at], style=style)
        row.append(ask_id, style=muted)
        row.append(summary[at + len(ask_id) :], style=style)

    def _build_content(self, width: int) -> Text:  # type: ignore[override]
        """The summary row, plus the Q&A when the row is opened."""
        from local_operator.tui.widgets.tool_card import truncate_cells

        row = self._build_row(width)
        if not self._expanded:
            return row
        dim = Style(color=theme_mod.semantic_color("dim"))
        line_width, indent = self._detail_layout(width)
        for prefix, text, style in self._expansion_lines():
            room = max(1, line_width - len(prefix))
            for index, wrapped in enumerate(wrap_cells(text, room) or [""]):
                row.append("\n" + indent + (prefix if index == 0 else " " * len(prefix)), style=dim)
                row.append(truncate_cells(wrapped, room), style=style)
        return row

    def _expansion_lines(self) -> list[tuple[str, str, Style]]:
        """The Q&A the user opened the row to read, or the envelope if there is none.

        One ``(prefix, text, style)`` per line so the wrap above can hang a
        continuation under its own prefix rather than under the row's indent —
        the same continuation rule the wake's bullets follow.
        """
        questions = self._details.get("questions") or []
        answers = self._details.get("answers") or {}
        fg = Style(color=theme_mod.semantic_color("fg"))
        dim = Style(color=theme_mod.semantic_color("dim"))
        lines: list[tuple[str, str, Style]] = []
        for question in questions:
            if not isinstance(question, Mapping):
                continue
            prompt = str(question.get("question") or "").strip()
            if not prompt:
                continue
            lines.append(("Q: ", prompt, fg))
            cell = answers.get(str(question.get("id") or ""))
            chosen = [str(item) for item in (cell or ())]
            if question.get("secret"):
                # The KEY only. See the class docstring: the value is not here
                # to render, and a fallback that printed the cell whole would be
                # the leak the wire already refuses to make possible.
                #
                # The suffix is design round 1's D11: `[DEPLOY_KEY]` alone can be
                # read as the value it is standing in for, and the picker that
                # collected it labelled the same thing "key name". One word
                # removes the ambiguity without putting the value anywhere near
                # the frame.
                keys = ", ".join(chosen) if chosen else ""
                shown = (
                    _t(tui_transcript.ask_key_name(keys=keys))
                    if keys
                    else _t(tui_transcript.ask_not_provided())
                )
            else:
                shown = ", ".join(chosen) if chosen else _t(tui_transcript.ask_not_answered())
            lines.append(("A: ", shown, fg))
        if not lines:
            # No structured Q&A (a timeout, or a row from a runtime that sent
            # none): the delivered envelope is the honest expansion, and it
            # names the questions itself for a timeout.
            envelope = str(self._details.get("text") or "")
            if envelope:
                lines.append(("", envelope, dim))
        return lines


class RichBlock(TranscriptBlock):
    """A finalized block wrapping one pre-built rich renderable.

    Used where the app needs multi-style content (``/help`` columns,
    structured listings) that the single-tint NoticeBlock cannot express.
    Content rides the spine indent (D20).
    """

    SPACING_KIND = "rich"

    def __init__(self, renderable: RenderableType) -> None:
        super().__init__()
        self.add_class("rich-block")
        from rich.padding import Padding

        self.set_content(Padding(renderable, (0, 0, 0, SPINE_INDENT)))
        self.finalize()


#: What the working line says before any event has named something narrower.
#: A turn always opens with a model call in flight, so this is a statement of
#: fact and not a placeholder. No trailing ellipsis: the clock that follows
#: every label already says the thing is ongoing, and says it with a number.
DEFAULT_ACTIVITY = ACTIVITY_THINKING


class WorkingBlock(TranscriptBlock):
    """The ONE aggregate working line (D25): what the turn is doing, right now.

    A single working message, never per-row animation. Shimmer sweeps it at
    30 fps; when shimmer is disabled (settings/env), the line falls back to a
    static dim marker so the running state stays legible in a still frame (D26).

    It carries an ACTIVITY and a clock, not the word "working". The gaps this
    line exists to cover are the ones with no ledger row at all — the wait for
    the first token, and the model call between one tool batch and the next —
    and through those a constant "working…" said nothing the animation had not
    already said. Every label it shows is derived from an event the app actually
    received (``OperatorApp._current_activity``); the line never invents one.

    What it deliberately does NOT do is restate the row above it. Pinned to the
    foot of the transcript it sits directly under the live tool card, and a
    label built from the same arguments painted that call's description twice in
    consecutive rows, which read as a rendering fault. It names the KIND of work
    and how many of them, and leaves the detail to the ledger; the clock and the
    count are then the two things on this row that appear nowhere else.

    It also has to STAY at the foot of the conversation, which is
    :meth:`TranscriptView.pin_tail`'s job, not this widget's — mounted once at
    turn start and left where it landed, it was stranded under the prompt that
    opened the turn while the ledger grew past it off the bottom of the screen.
    """

    #: Lifted at turn end. It takes a blank row above it like any other change
    #: of kind: the suppression this used to carry was justified by the line
    #: sitting MID-transcript, where the gap would appear and vanish under the
    #: settled rows — the tail pin made it permanently last, so the gap is
    #: constant for the life of the turn and goes when the turn does. Flush, it
    #: inherited the exact failure the airy rule exists to prevent and read as a
    #: caption on the card above it. It still never ANCHORS a gap (nothing is
    #: ever below it), which is what ``previous.SPACING_TRANSIENT`` covers.
    SPACING_TRANSIENT = True

    #: Repaint cadence — repaints animated loader text at 30 fps.
    _FRAME_MS = 33

    #: Repaint cadence with shimmer OFF. The band is still, but the clock is
    #: not: an elapsed reading frozen at the second the activity began asserts
    #: a stale age for a gap that is still growing, which is the one number
    #: this line exists to report. One repaint a second is what the clock's own
    #: resolution needs and no more.
    #:
    #: It is also, and not by accident, exactly
    #: :data:`~local_operator.tui.animation.BLURRED_SPINNER_INTERVAL_S` — the
    #: rate the band, the sidebar and both subagent surfaces turn their heads
    #: at on a blurred terminal. This row reaches the same cadence from the
    #: clock's side, so one timer serves both and a blurred row advances its
    #: glyph in step with every other spinner on screen. Asserted in
    #: ``test_render_throttling`` rather than left as a coincidence for
    #: someone to "tidy" apart.
    _STATIC_FRAME_MS = 1000

    #: The head glyph, cycled off the same timer as the shimmer. The braille
    #: spinner is already this app's word for "running" (the status band and the
    #: subagent panel both use this exact tuple), it is plain Unicode so it
    #: survives a terminal with no patched font, and it spends no accent —
    #: motion, not colour, says alive.
    #:
    #: It replaced a "· ", which was not the differentiator its comment claimed:
    #: `·` is NOTICE_GLYPHS["info"], painted in the same dim ink at the same
    #: column, so the working line was shaped byte-identically to an inert
    #: receipt — and on the compaction path the notice `· compacting context…`
    #: sat directly above the line `· compacting context`, a word-for-word
    #: double print.
    _SPINNER = ("⣾", "⣽", "⣻", "⢿", "⡿", "⣟", "⣯", "⣷")
    #: Glyph advance, independent of the repaint rate: 30 fps is the shimmer's
    #: cadence and would spin this into a blur.
    _SPIN_MS = 80

    #: Cells reserved for the clock, CONSTANT so the label's clip point does not
    #: move as the number grows: an unreserved clock re-clipped the label at 10s,
    #: at 1m40s and at the hour, creeping the text leftward under the eye. Two
    #: spaces of gutter plus six for the number — six because
    #: :func:`~local_operator.tui.widgets.tool_card.format_duration` is bounded
    #: at six cells over its whole domain, by construction rather than by the
    #: values anyone listed. ``_paint`` also clips, but that is an unreachable
    #: guard against a future unit in the formatter, NOT what makes the
    #: reservation hold; see the note at the append.
    #:
    #: It read 7, which was two plus ``tool_card.DURATION_COL``, and that is NOT
    #: the relationship — stated because the resemblance invites re-deriving it.
    #: ``DURATION_COL`` is 5 and stays 5: the ledger row MEASURES its rendered
    #: status runs, so a six-cell duration simply pads the column and every
    #: downstream budget follows it. This row reserves instead, and only a
    #: reserving caller can be wrong about the width. Widening ``DURATION_COL``
    #: to "resync" the two was tried in review round 14 and reverted: it cost a
    #: cell at 24 and 30 columns, where it dropped the no-output notice and left
    #: a summary truncated to a bare ellipsis. Two columns, two decisions.
    #:
    #: Pinned by ``test_the_line_holds_one_row_whatever_the_clock_says``.
    _CLOCK_COL = 8

    def __init__(
        self,
        activity: str = DEFAULT_ACTIVITY,
        phase: str = DEFAULT_ACTIVITY,
        *,
        clock: bool = True,
        clock_from: float | None = None,
        clock_from_epoch: float | None = None,
        fold_width: int = 0,
    ) -> None:
        super().__init__()
        self.add_class("working-block")
        self._frame_ms: float = 0.0
        self._tick_ms: float = self._FRAME_MS
        self._animated = True
        # The head's position on the STILL path, advanced once per tick while
        # the terminal is blurred. Separate from ``_frame_ms`` (the shimmer's
        # phase) because the two run at different rates, and pinned at 0 while
        # the shimmer kill switch is on so a silenced frame stays byte-identical
        # and reproducible for the snapshot harness. See :meth:`_tick`.
        self._still_head = 0
        self._timer = None
        self._activity = activity or DEFAULT_ACTIVITY
        self._phase = phase
        # Whether this phase's zero is the WORK's zero. See :meth:`set_activity`.
        self._clock_known = clock
        # The clock times the CURRENT PHASE, not the turn and not the label: how
        # long the agent has been busy altogether is the status band's
        # `duration` segment, and the question this line answers is the other
        # one — how long the thing on screen has been the thing on screen.
        self._phase_started = time.monotonic()
        # A zero supplied by the CALLER, overriding the phase's own. See
        # :meth:`set_activity`; ``None`` means the phase's zero is correct.
        self._clock_from = clock_from
        # The same override expressed as the WALL-CLOCK instant the session
        # recorded for this phase, for the phases whose zero lives outside this
        # widget (a viewer that attached mid-turn). Kept beside the monotonic
        # value rather than replacing it because only the epoch can be compared
        # for "has the phase's own zero changed" — the monotonic conversion
        # moves on every call — and because it is what a later re-seed has to
        # match against. Converted ONCE, on a phase change; see
        # :meth:`set_activity`.
        self._clock_from_epoch = clock_from_epoch
        self._seed_clock_from_epoch()
        self._clock = ""
        #: The width the row was last authored at; `on_resize` compares against
        #: it so a height-only resize does not re-truncate a one-row line.
        self._built_width: int = -1
        # Before the first `_paint`: the row's truncation point is a function of
        # the width, so a hint supplied after construction is never read.
        self.set_fold_hint(fold_width)
        self._paint()

    @property
    def activity(self) -> str:
        """The label currently on the line (what the turn is doing)."""
        return self._activity

    def set_activity(
        self,
        activity: str,
        phase: str | None = None,
        *,
        clock: bool = True,
        clock_from: float | None = None,
        clock_from_epoch: float | None = None,
    ) -> None:
        """Name what the turn is doing now.

        ``clock_from`` overrides the phase's zero with one the caller measured,
        for the case where the phase outlives the work it names. A running batch
        keeps the phase at ``running`` as it sheds calls, so a batch that
        narrowed to its youngest call went on counting from the batch's start
        while naming only the survivor — a ``read`` printing ``0s`` on its own
        receipt one line above a band reading ``running read  14s`` (design
        round 3, D9). The caller passes the oldest start among the cards the
        label covers, so the number describes the work named rather than the
        phase containing it. ``None`` keeps the phase's own zero, which is right
        for every state whose label and phase begin together.

        ``clock_from_epoch`` is the same override for the phases whose zero the
        WIDGET cannot have observed — ``thinking``, ``responding`` and
        ``composing`` — where the session folded the instant the phase began
        from the producer's own events. It is what makes a viewer that attaches
        mid-turn resume the true age: this row is constructed at the switch, so
        its phase zero is the switch, and without the seed the operator's own
        report applies — the thinking indicator counting from the moment they
        came back rather than from when the model call started.

        It is converted to a monotonic instant ONCE, here, on the phase change
        (:func:`tool_card.monotonic_from_epoch`), and every tick afterwards
        counts on ``time.monotonic``: an elapsed-time reading must not move
        because something adjusted the system clock, and a DST jump on a
        seeded row would be a number nobody could explain. ``clock_from_epoch``
        wins over ``clock_from`` when both arrive; the two describe different
        phases and the caller only ever passes the one that matches.

        ``clock=False`` says the caller knows the LABEL but not when the work it
        names began, and the number is then withheld rather than counted from
        this moment. The case that forced it: a sidebar switch adopts a tool the
        owner has been executing for half an hour, so the phase becomes
        ``running <tool>`` here — at the instant of the switch. The clock is
        phase-keyed, so it restarted, and the band read ``running await_job 2s``
        beside a card that had deliberately blanked its own duration for exactly
        this reason (design review round 2, D6). Naming the tool is what makes
        the adjacent number read as a claim ABOUT that tool, so the label is
        kept and the clock is dropped: this row's whole contract is that every
        number on it was derived from an event the app received, and a clock
        started from the wrong zero is worse than no clock.

        Withholding is still the answer whenever the true age is genuinely
        unavailable, and that is a real population rather than a hypothetical:
        a call whose producer sent no ``started_at_epoch`` (an older runtime),
        and every child row inside ``subagent_view``. For those the timestamp
        does not exist on this surface at any price, so the number is withheld
        rather than invented — ``clock=False``, which paints NO clock glyph at
        all (``_clock_text`` still computes a nominal ``0s``; what drops it is
        :meth:`_paint`'s ``if self._clock`` gate) while the glyph's cells stay
        reserved, so the label beside it clips at the same column it would
        otherwise. No glyph and a number counting up from zero are different
        pictures, and which one a phase gets is a decision the next paragraph
        makes separately rather than a side effect of it.

        A fold that does not match the phase the app derived withholds the
        SEED, not the number, and the row counts from its own phase zero
        instead. A facade with no fold and a legacy owner land there; so do
        the compaction and retry fallbacks, and for those that zero is the
        honest reading rather than a substitute for one. The seed exists to
        repair a zero this widget cannot have observed
        (:meth:`_seed_clock_from_epoch`), so its absence says nothing about
        the phase's own zero — the instant this row entered its phase, true
        for every state whose label and phase begin together and never another
        phase's age — and the fallbacks are exactly such a state.
        ``OperatorApp._current_activity`` returns the label AS the phase for
        ``compacting context`` and ``retrying (attempt n)`` precisely because
        the fold models no compaction or retry edge, so the phase starts when
        the app derived it from the event that began the pass, and the ``0s``
        growing under that label IS the age of the pass the label names.
        Withholding answers the other case — the label arriving at an instant
        that is not the work's start, as the adopted tool above does — so a
        mismatch is never a reason to blank a row that is telling the truth;
        the matching rules live in ``OperatorApp._current_activity``.

        The clock restarts only when the PHASE changes, not whenever the label
        does. Keying it to the rendered string made the row refute itself: one
        call of a three-call batch settling showed ``✓ 4.0s`` on its receipt
        while the line two rows below reset to ``running 2 tools  0s``, and a
        batch that shed a call every twenty seconds could never show a clock
        past twenty — which is exactly the "has this been stuck" question the
        clock exists to answer. A count changing, a tool name arriving in
        fragments and an intent being revised are all the same phase.
        """
        activity = activity or DEFAULT_ACTIVITY
        phase = phase or activity
        if phase != self._phase:
            self._phase = phase
            self._phase_started = time.monotonic()
        elif (
            activity == self._activity
            and clock == self._clock_known
            and clock_from_epoch == self._clock_from_epoch
            # WHICH value is the anchor decides which one has to be compared,
            # and getting that wrong is silent in both directions. With an
            # epoch the epoch IS the anchor and the monotonic instant is only
            # its image, so equality of the epoch is the whole test — comparing
            # the image instead can never match the `None` this arm passes as
            # `clock_from` for a non-epoch phase, and re-deriving the image on
            # every repaint would put the counter back on the WALL clock (a
            # system-clock adjustment or a DST change after the seed would move
            # a reading that is supposed to be immune to both). With no epoch
            # the monotonic value is the anchor and must itself be compared, or
            # a running batch that sheds its oldest call keeps the stale zero
            # and the band reports the shed sibling's age (D9).
            and (clock_from_epoch is not None or clock_from == self._clock_from)
        ):
            return
        self._activity = activity
        self._clock_known = clock
        self._clock_from_epoch = clock_from_epoch
        self._clock_from = clock_from
        self._seed_clock_from_epoch()
        self._paint()

    def _seed_clock_from_epoch(self) -> None:
        """Convert a session-supplied epoch into this widget's monotonic zero.

        Called wherever ``_clock_from_epoch`` is set — the constructor and
        :meth:`set_activity` — so the conversion exists once. Kept OFF the paint
        path deliberately: the epoch is converted when the phase's anchor
        CHANGES, not on every repaint, because recomputing ``clock() - (now -
        epoch)`` per frame would make the counter follow the wall clock again
        and undoing that is the entire point of seeding a monotonic instant.

        Lazy import for the same reason the sibling duration formatter is
        imported this way: ``tool_card`` imports this module, so a module-level
        import of the converter here would be a cycle.
        """
        if self._clock_from_epoch is None:
            return
        from local_operator.tui.widgets.tool_card import monotonic_from_epoch

        self._clock_from = monotonic_from_epoch(self._clock_from_epoch)

    def on_mount(self) -> None:
        self._sync_rate()

    def _sync_rate(self) -> None:
        """(Re)arm the repaint timer at the cadence the current state wants.

        Two things decide it, and they are deliberately the SAME two the rest
        of the app's animation asks about (`animation.motion_enabled`): the
        shimmer kill switch, and whether the terminal has focus. A blurred
        terminal falls to the existing static cadence rather than to a new one
        — the still path already exists for shimmer-off, is already correct
        (frozen glyph, clock repainted only when the SECOND changes), and
        reusing it means a blurred window and a shimmer-off window are the same
        tested state instead of two.

        Measured: the animated path costs 6.8% of a core and ~30 paints/s; the
        static path costs 3.5% and 0.8 paints/s. On a machine holding eighteen
        sessions, that difference paid on every window nobody is looking at is
        the largest single saving in this change.

        Textual timers cannot be re-rated in place, so a change replaces the
        timer. `_frame_ms` is NOT reset: it is the shimmer's phase, and
        restarting it would jump the band back to the start of its sweep in the
        instant the user looked at the window.
        """
        from local_operator.tui.animation import motion_enabled

        animated = motion_enabled()
        tick_ms = self._FRAME_MS if animated else self._STATIC_FRAME_MS
        if self._timer is not None and tick_ms == self._tick_ms:
            return
        self._animated = animated
        self._tick_ms = tick_ms
        if self._timer is not None:
            self._timer.stop()
        self._timer = self.set_interval(self._tick_ms / 1000, self._tick)

    def set_navigation_visible(self, visible: bool) -> None:
        super().set_navigation_visible(visible)
        if self._timer is not None:
            if visible:
                self._sync_rate()
                if self._timer is not None:
                    self._timer.resume()
                self._paint()
            else:
                self._timer.pause()

    def sync_animation_rate(self) -> None:
        """Re-rate after a focus change, and repaint so nothing reads stale.

        The clock on this row is the one number it exists to report, and the
        throttled cadence lets it fall up to a second behind. Repainting here
        rather than waiting for the next tick is what makes the refocused frame
        current — the reduced rate may cost frames, never accuracy. A block
        whose timer is already stopped (`stop()`, at turn end) is left alone:
        it has settled on its final frame deliberately.
        """
        if self._timer is None:
            return
        self._sync_rate()
        self._paint()

    def on_resize(self, event: object) -> None:
        """Re-truncate at the new width (the label is clipped, never wrapped).

        Guarded on the WIDTH like ``UserBlock.on_resize``: the row is the
        label's truncation point, one spinner cell and a clock the cadence
        repaints anyway, so a resize that did not move the width reproduces the
        row already held. Nothing else reaches this row without a paint either
        (`set_activity`, `sync_animation_rate` and `_tick` all call
        :meth:`_paint` directly), so the guard can only ever remove a duplicate.
        Delegated to :meth:`refit_width` so the container's lane walk reaches
        the same paint with the same guard.
        """
        self.refit_width(self.fold_width(80))

    def refit_width(self, width: int) -> None:
        """Re-truncate the row if ``width`` is not the width it was built at.

        ``width`` is the lane the container published
        (:meth:`TranscriptView._refit_authored_blocks`) or the width this row's
        own layout pass reported. :meth:`_paint` reads the width off the ladder
        (the lane's own number, measured equal to it in the frame under test),
        so this is a repaint trigger and not a second width to thread — the row
        is already repainted on its own cadence, and the guard is what keeps a
        lane change from costing a second paint of an identical line.
        """
        if width > 0 and width != self._built_width:
            self._paint()

    def _tick(self) -> None:
        from local_operator.tui.shimmer import shimmer_enabled

        self._frame_ms += self._tick_ms
        if self._animated:
            self._paint()
            return
        # BLURRED, NOT SILENCED. Reaching here with the shimmer still enabled
        # means the only gate that fired was focus — and focus is allowed to
        # drop the RATE of animation, never its content (`animation.py`'s stated
        # invariant). So the head advances one glyph per tick, which is already
        # the app's blurred cadence (see `_STATIC_FRAME_MS`), exactly as the
        # status band and both subagent surfaces do.
        #
        # Without this the row froze completely whenever it had no clock to
        # draw: D26 pins the glyph on the still path, so the clock was the last
        # moving thing on the row, and a phase that cannot date itself has none
        # — measured at ZERO repaints over 4s, a static `running await_job` with
        # a dead head (design round 3, D8). A stopped spinner and a finished job
        # look identical, and this app uses motion as its word for alive; that a
        # tool this viewer adopted is the one case where the row can say nothing
        # else makes it the worst row to freeze, not an acceptable one.
        if shimmer_enabled():
            self._still_head = (self._still_head + 1) % len(self._SPINNER)
            self._paint()
            return
        # Shimmer OFF is a deliberate still frame (D26), so the clock is the
        # only thing that can change and a repaint landing on the same second is
        # one nobody can see. A phase with no clock repaints never — correct
        # here, because nothing on the row is meant to be moving.
        if self._clock_known and self._clock_text() != self._clock:
            self._paint()

    def _clock_text(self) -> str:
        """How long the work on the line has run, in the ledger's own grammar.

        The phase's own zero unless the caller supplied a truer one — see
        ``clock_from`` in :meth:`set_activity`.
        """
        from local_operator.tui.widgets.tool_card import format_duration

        zero = self._phase_started if self._clock_from is None else self._clock_from
        return format_duration(time.monotonic() - zero)

    def _paint(self) -> None:
        from local_operator.tui.animation import motion_enabled
        from local_operator.tui.shimmer import shimmer_text
        from local_operator.tui.widgets.tool_card import truncate_cells

        dim = Style(color=theme_mod.semantic_color("dim"))
        # The same gate the timer rate uses, so the frame a blurred terminal
        # holds IS the shimmer-off still frame (frozen head glyph, flat dim
        # label) rather than a sweep sampled once a second, which would read as
        # the band stuttering. Focused, `motion_enabled()` is exactly
        # `shimmer_enabled()`, so nothing about the looked-at frame changes.
        animated = motion_enabled()
        # Shown from the first frame WHENEVER the phase's zero is the work's
        # zero. It is the one fact this row has that nothing else on screen does
        # — a running tool's own card carries no duration until it settles, and
        # the band's clock is the session's cumulative active time, not this
        # phase's age. Withheld only where the caller says the zero is unknown
        # (`set_activity(clock=False)`), because the alternative is a number
        # counted from the wrong instant beside the name of the work it appears
        # to describe.
        self._clock = self._clock_text() if self._clock_known else ""
        # A frozen frame rather than no glyph when shimmer is off: the braille
        # head is unique to this row either way, which is what a still terminal
        # needs to tell it from an info notice.
        #
        # Two clocks drive it, because the still path is not always still. The
        # shimmer's own phase (`_frame_ms`) at full rate; `_still_head` when the
        # terminal is merely blurred, where `_tick` turns it once a second. With
        # the shimmer kill switch on, `_tick` never advances `_still_head`, so
        # this stays pinned at frame 0 and a silenced frame is reproducible.
        if animated:
            head = self._SPINNER[int(self._frame_ms // self._SPIN_MS) % len(self._SPINNER)]
        else:
            head = self._SPINNER[self._still_head]
        head = f"{head} "
        # ONE row, always. The block is SPACING_TRANSIENT, so nothing below it
        # re-measures against its height; a label that wrapped would take rows
        # it had told the transcript it would not, and the intents it shows are
        # model-supplied and of no bounded length. The clock's cells are
        # reserved rather than measured, so the clip point holds still.
        width = max(
            self.fold_width(80) - SPINE_INDENT - cell_len(head) - self._CLOCK_COL,
            8,
        )
        label = truncate_cells(self._activity, width)
        self._built_width = self.fold_width(80)
        line = Text(" " * SPINE_INDENT)
        line.append(head, style=dim)
        if animated:
            line.append_text(shimmer_text(label, self._frame_ms))
        else:
            line.append(label, style=dim)
        # The clamp is a GUARD and is expected never to fire: `format_duration`
        # is bounded at six cells by construction, which is what `_CLOCK_COL`
        # reserves. It is here because this row RESERVES rather than measures,
        # so the day the formatter grows a unit, the failure lands as a row
        # painting outside a box it has already told the transcript is one row
        # tall — silent, and nowhere near the edit that caused it.
        #
        # Clipping is the right shape for a guard and would be the WRONG shape
        # for the everyday path: `100h40m` cut to `100h4…` is indistinguishable
        # from `100h4m` and `100h45m`, and this number matters most exactly when
        # it is largest. That is why the fix for the overflow review round 15
        # found is a days branch in the formatter, not a clip here.
        # The clock's cells stay RESERVED above even when the number is
        # withheld, so a phase that cannot date itself clips its label at the
        # same column as one that can — dropping the number must not reflow the
        # text beside it.
        if self._clock:
            line.append(f"  {truncate_cells(self._clock, self._CLOCK_COL - 2)}", style=dim)
        # `layout=False`: this row is ONE row by construction (see above — the
        # label is clipped, never wrapped), so its footprint cannot move and the
        # update is a repaint. The default laid the whole screen out again on
        # every shimmer frame: 25 full compositor reflows a second, each
        # re-arranging every widget in the transcript, to animate a line that
        # was never going to change height. Measured on a 161-block transcript,
        # an idle app with a turn running burned 18.7% of a core; this one
        # keyword takes it to 8.9%.
        self.set_content(line, layout=False)

    def stop(self) -> None:
        """Stop the repaint timer and settle on the static frame."""
        if self._timer is not None:
            self._timer.stop()
            self._timer = None


def _is_step_row(block: "TranscriptBlock") -> bool:
    """Is this row part of a By-response STEP — folded work, or the remark that led to it?

    The step is the unit the layout draws flush: a remark, the bars over the
    calls it announced, the rows revealed under them, and the foot line that
    closes the turn. Every member is flush to the one above it — the blank rows
    live BETWEEN steps, after the prompt and before the answer. A row is a
    member by what it IS, not by where it sits:

    * a fold bar (:class:`FoldBarBlock`) or the foot (:class:`TurnFootBlock`);
    * any ledger row the fold indented (``fold_depth > 0``) — a covered tool
      row, or one revealed under an open bar;
    * mid-turn narration, read through the block's own classification
      (``is_narration``) so the answer five lines down can never be caught by
      position. ``AssistantBlock`` is imported lazily in this module (it is a
      cycle), so the question is duck-typed rather than an isinstance.
    """
    if isinstance(block, (FoldBarBlock, TurnFootBlock)):
        return True
    if getattr(block, "fold_depth", 0) > 0:
        return True
    narration = getattr(block, "is_narration", None)
    return bool(narration()) if callable(narration) else False


def _is_final_answer(block: "TranscriptBlock") -> bool:
    """The settled non-narration assistant row: the turn's one answer."""
    return (
        block.SPACING_KIND == "assistant"
        and bool(getattr(block, "_settled", False))
        and not bool(getattr(block, "is_narration", lambda: False)())
    )


def needs_gap_above(
    previous: "TranscriptBlock | None",
    block: "TranscriptBlock",
    *,
    splash_above: bool = False,
    by_response: bool = False,
) -> bool:
    """Whether ``block`` opens with one blank row given what preceded it.

    The whole adaptive-spacing rule, in one pure function so it can be
    reasoned about (and tested) without a running app:

    - nothing above → no gap; the transcript meets the top edge
    - nothing above but the VISIBLE empty state → a gap; the splash is a block
      too, and a receipt flush against its last hint row reads as a line that
      fell out of the lockup rather than as the answer to what the user just did
    - the block BELOW is transient (nothing is; the working line is pinned
      last) → no gap; a blank row that appeared and then vanished under the
      settled rows is the flicker this rule was written to avoid
    - the block ITSELF is transient (the working line) → a gap; it is pinned to
      the foot for the whole turn, so the row is constant rather than a
      flicker, and flush it read as a caption on the card above it — the exact
      "flush rows read as one wrapped block" failure the airy rule exists for
    - a turn-leading block (a user prompt) → always a gap
    - a different KIND of block → a gap; the change of subject is the cue
    - an AIRY block (a tool row) → a gap even after its own kind; each row
      is a separate action and flush rows read as one wrapped block
    - same kind, previous was ONE row → no gap; a list of one-line notices
      is a list, not a stack of paragraphs
    - same kind, previous was taller → a gap; multi-row output needs air or
      the next block reads as its continuation

    ``by_response`` switches the By-response grammar ON, and it runs FIRST
    because it inverts the default rather than refining it: the layout is
    STEPS, and every step is flush inside itself (see :func:`_is_step_row`).
    Two gaps survive, and only two: one blank row after the prompt that opens
    a turn, and one before the answer that closes it. That is Ben's "no blank
    rows between steps" — the adaptive air between two tool rows is exactly
    the space the compact layout exists to reclaim.
    """
    if previous is None:
        return splash_above
    if by_response:
        if block.SPACING_LEAD:
            return True  # the prompt brackets its turn on both sides
        if _is_final_answer(block):
            return True  # the answer is the outcome, not another step
        if previous.SPACING_KIND == "user":
            return True  # one blank row after the prompt
        if _is_step_row(block) or _is_step_row(previous):
            return False
    if previous.SPACING_TRANSIENT:
        return False
    if block.SPACING_TRANSIENT:
        return True
    if block.SPACING_LEAD:
        return True
    # A BAR HUGS WHAT IT REVEALS. Opening a fold puts the bar immediately above
    # its first row, and that row is the bar's own body rather than a new
    # action: the airy rule's "each row is a separate action" does not apply
    # across the bar/row seam, and a blank row there would make every opened
    # fold start with a gap the closed state never showed. The rows BELOW it
    # keep their own pitch — the seam the spacing test pins.
    if isinstance(previous, (FoldBarBlock, TurnFootBlock)):
        return False
    if previous.SPACING_KIND != block.SPACING_KIND:
        return True
    if block.SPACING_AIRY:
        return True
    # Either side being tall opens the gap. Asking only about the block ABOVE
    # separated tall→short correctly and left short→tall packed flush, which is
    # the same wall the rule exists to prevent — just built in the other order.
    return previous.spans_multiple_rows() or block.spans_multiple_rows()


#: The arrow that leads every jump-chip label. Deliberately OUTSIDE the
#: catalogue strings: a neutral leading glyph in an RTL paragraph resolves to
#: the right edge, and the chip is a left-to-right affordance anchored to a
#: fixed corner (docs/I18N.md, "A status glyph is prefixed OUTSIDE the
#: projection"). The words around it are the translated part.
JUMP_CHIP_GLYPH = "↓"

#: Horizontal plate padding either side of the label (`padding: 0 1` in the
#: sheet) — one cell so the label never abuts the text the plate covers. The
#: offset arithmetic and the label rungs BOTH derive from this number, so the
#: painted plate and the maths the view uses cannot drift.
JUMP_CHIP_PAD_CELLS = 1

#: Cells kept clear on the right, inside the content region, so the plate
#: never touches the permanently reserved scrollbar column (D21).
JUMP_CHIP_RIGHT_MARGIN = 1


class JumpToLatestChip(Static):
    """``↓ Jump to latest`` — the affordance for output that arrived unseen.

    Mounted as a CHILD of the transcript, not of the screen, so it can dock to
    the bottom of the conversation's own content region and disappear with the
    view. A layer plus `dock: bottom` keeps it out of the scroll extent (the
    probe behind this feature measured `max_scroll_y` and `virtual_size`
    identical with the chip shown and hidden), and `width: auto` keeps it from
    stealing clicks on the last row of content.

    Its visibility is owned by ``TranscriptView._sync_jump_chip``: the chip
    never decides on its own that there is unseen output, because only the
    view knows whether the reader left the tail before the extent grew.

    The click is the same request as ``ctrl+end``: take the tail and re-arm
    following. `MouseDown` is stopped too, so the container's focus/selection
    walk never starts on a chip press.
    """

    can_focus = False

    def __init__(self) -> None:
        super().__init__("", markup=False)
        # Hidden from construction, and never re-hidden on mount: the view owns
        # this bit (`_sync_jump_chip`) and mounts the chip on the first growth
        # that has something to offer. An `on_mount` hide here ran AFTER the
        # view's mount and erased the display it had just set (measured: the
        # chip mounted, then read back False).
        self.display = False
        self._label = ""

    def label_for_width(self, width: int) -> str:
        """The widest label whose PLATE fits ``width`` cells, glyph included.

        The rungs are derived from the labels' own cell widths, not from fixed
        content-width constants: the full label is 16 cells in `en` but 22 in
        `es`/`fr`, and the old 24/12 constants showed the full label only from
        24 cells even where it fitted at 17 (design round 1, D4). ``width`` is
        the transcript's content region; the plate spends two padding cells
        and the right margin on top of the label.
        """
        available = width - (2 * JUMP_CHIP_PAD_CELLS) - JUMP_CHIP_RIGHT_MARGIN
        full = f"{JUMP_CHIP_GLYPH} {_t(tui_transcript.jump_to_latest())}"
        if cell_len(full) <= available:
            return full
        short = f"{JUMP_CHIP_GLYPH} {_t(tui_transcript.jump_to_latest_short())}"
        if cell_len(short) <= available:
            return short
        return JUMP_CHIP_GLYPH

    def apply_label(self, width: int) -> str:
        """Set the fitting label and return it (the width the view offsets by).

        Update only on change: this runs from every extent update while the
        chip is up, and repainting an identical one-cell row every frame is
        the kind of noise that turns a quiet affordance into a flicker.
        """
        label = self.label_for_width(width)
        if label != self._label:
            self._label = label
            self.update(label)
        # The accessible name, and the only words left when the label has
        # shed to the glyph: a keyboard reader never sees a hover, but a
        # pointer reader on a narrow frame gets the sentence here.
        full = f"{JUMP_CHIP_GLYPH} {_t(tui_transcript.jump_to_latest())}"
        if self.tooltip != full:
            self.tooltip = full
        return label

    def on_click(self, event: events.Click) -> None:
        event.stop()
        event.prevent_default()
        parent = self.parent
        if isinstance(parent, TranscriptView):
            parent.action_scroll_end()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        # A chip press is a scroll request, never a place-caret gesture: stop
        # the event before the container's own click-to-focus handling sees
        # it. The separate `Click` message still arrives, which is what fires
        # the scroll; this only keeps the press from starting a selection.
        event.stop()
        event.prevent_default()


class TranscriptView(ScrollableContainer):
    """The scrolling column every block appends into.

    Separation is ADAPTIVE, decided by :func:`needs_gap_above` at the moment
    a block is appended (and re-decided for the one block below a block that
    changes height after the fact). Tool rows each take a blank row; a run of
    one-line notices stays flush. Nothing else pads: the base block selectors
    in the tcss declare no margin at all, so the gap can only ever come from
    the deliberate class.

    The viewport STICKS TO THE BOTTOM while the reader is at the bottom — see
    :class:`TailAnchor` for the three states and :meth:`_size_updated` for
    where growth is noticed. Anchoring lives here, on the container, rather
    than at the append sites: a streaming message appends ONCE and then grows
    in place, so an append-time pin follows nothing (see the commit that added
    this — the offset stayed at 0 while the message ran 58 rows past the
    bottom of an 80x24 screen).

    The container also owns KEYBOARD movement between focusable blocks
    (:meth:`focus_neighbour`): only it knows the append order, and a card
    asked to hand focus on has no other way to find its neighbour.

    ``clear_blocks`` notifies an optional ``on_clear`` hook (TUI-009) so the
    app can reset its streaming/tool-card bookkeeping.
    """

    DEFAULT_CSS = ""

    #: Whether this view owns the jump-to-latest chip. The main conversation
    #: does; the subagent page's body sets it False because that page already
    #: carries its own `end` key and scroll hints, and its body is a second
    #: live transcript whose growth is not "the conversation moved on".
    SHOWS_JUMP_CHIP = True

    #: FOCUSABLE, AND THAT IS LOAD-BEARING — do not "clean this up".
    #:
    #: It looks like dead weight. This container is not a text input, and being
    #: focusable is what let it SWALLOW KEYSTROKES: focus it, type ``hello``,
    #: and the buffer stayed empty with focus still here. :meth:`on_key` below
    #: is the fix for that; removing the focus stop is NOT, and the difference
    #: was measured the expensive way.
    #:
    #: ``can_focus = False`` here broke THIRTEEN tests across six suites
    #: (``test_resume_render``, ``test_stream_anchor``, ``test_subagent_view``,
    #: ``test_sidebar_switch_smoothness``, ``test_rendered_history_paging``,
    #: and this widget's own) against a clean base that passed all 243.
    #: ``Widget.focusable`` gates ``allow_vertical_scroll`` and Textual's
    #: anchor-release paths, so clearing it silently disables transcript
    #: scrolling behaviour those suites assert on.
    #:
    #: It is also the one focus target GUARANTEED to be inside the viewport,
    #: which two paths depend on: ``OlderHistoryNotice.set_interactive``'s blur
    #: (see its ORDER-IS-LOAD-BEARING note — the alternative landed ~770 rows
    #: off screen) and the subagent view's Escape restore.
    #:
    #: Why this is easy to get wrong: ``ctrl+home``/``ctrl+end`` and the mouse
    #: wheel all keep working without focus (verified — the wheel scrolled
    #: 48 -> 42 with it cleared), so a targeted run looks green and only the
    #: full suite finds it.
    can_focus = True

    def focus_on_click(self) -> bool:
        """Refuse the MouseDown focus-steal while a surface has a real claim.

        THE DEFECT THIS EXISTS TO PREVENT. Textual's own click-to-focus is not
        this widget's :meth:`on_click` — it runs a step earlier, INSIDE
        ``Screen._forward_event`` on ``MouseDown``: ``get_focusable_widget_at``
        walks up from whatever is under the pointer, and because most rows
        have no document position of their own (``UserBlock``,
        ``AssistantBlock``, a settled ``ToolCard`` with nothing to expand),
        that walk lands HERE, on the container, and Textual calls
        ``self.app.set_focus(self)`` before ``on_click`` ever runs — before
        this widget or the app has any say. A click on ordinary conversation
        text was silently taking the keyboard away from a live tool approval,
        an unsettled ``ask`` picker, or the ``/btw`` aside: none of those
        surfaces stop the click (they have no reason to — a click did not use
        to reach past them), and by the time :meth:`on_click` runs and
        consults :func:`composer_focus.focus_is_claimed`, the damage is done —
        focus is already here, not on the surface the user was trying to
        answer.

        Measured on a real approval: click a plain ``UserBlock`` while
        ``rm -rf /tmp/x`` is unanswered, and ``app.focused`` became
        ``TranscriptView`` with the prompt still up and unanswered underneath
        it. The same click while the ``/btw`` aside is open leaves the
        composer un-focusable for the rest of the gesture — see
        :meth:`on_key`'s guard, which refuses to rescue a keystroke for
        exactly this reason, and which this method is the other half of. One
        predicate, two doors: :meth:`on_key` guards what happens to a
        keystroke arriving AFTER focus lands here; this guards whether focus
        is allowed to land here AT ALL.

        Read-only where it can be. ``focus_is_claimed`` is the exact question
        Textual is here answering "yes, focus me" to on its own — the widget
        is not stealing the claim's OWN say, only declining Textual's default
        one when nothing else has agreed to give the keyboard up. When
        nothing claims it (the ordinary case, no approval/ask/aside/etc. up),
        this returns True and the container still becomes the fallback focus
        target exactly as before — :meth:`on_click` then redirects it to the
        composer.
        """
        return not focus_is_claimed(self.app)

    def on_key(self, event) -> None:  # type: ignore[no-untyped-def]
        """Typing at the transcript goes to the COMPOSER, not into the void.

        The container has to stay focusable (see ``can_focus``), so it must not
        be somewhere keystrokes die. Measured before this existed: focus the
        transcript, type ``hello``, and ``editor.text`` was still ``''`` with
        focus still here — every character gone, with nothing on the frame to
        say so. ``todo_panel``'s scroll region names the identical defect in
        its own comment ("the app looked focused while every keystroke vanished
        into a widget that does nothing with them").

        Deliberately the same shape as :meth:`ExpandableActionBlock.on_key`,
        one level up: the app has exactly one text input, so a printable key
        here is unambiguous — hand it the focus and re-post the keystroke, and
        the user never learns the transcript had focus at all. A FRESH ``Key``
        is posted rather than the original for the reason recorded there: the
        event is already part-way through Textual's dispatch.
        """
        if not self.has_focus:
            # A focused CHILD bubbled this up, and it is not ours to take.
            #
            # Without this guard the container re-created the exact Space
            # defect `ExpandableActionBlock.on_key` documents, one level
            # higher: `space` on a focused ToolCard is that row's toggle AND a
            # printable character, the row left it to its own bindings, and
            # this handler caught it on the way past and typed a space into the
            # composer instead of expanding the row the user was standing on.
            # Measured: `space` gave `editor.text == ' '` with the row still
            # collapsed.
            return
        if event.key in self._bound_keys() or not event.is_printable:
            return
        from local_operator.tui.widgets.editor import Editor

        try:
            editor = self.app.query_one(Editor)
        except Exception:
            return  # a harness that hosts a transcript and no composer
        # Refuse rather than steal, on BOTH counts: inert while the composer is
        # read-only (subagent page, login prompt — it answers no key), and
        # claimed while a live approval or ask picker owns the keyboard.
        #
        # The claimed half is what makes a key already in flight safe. A click
        # and a keypress can land in the same drain, and forwarding the key
        # after moving focus is exactly how a keystroke ends up somewhere the
        # user was not looking. Measured with the draft `draft` and a focused
        # ToolCard: `space` was typed into the composer, leaving `' draft'`
        # AND losing the row's own expand gesture.
        #
        # Returning WITHOUT stopping the event is deliberate: the key was not
        # ours to take, so it must stay available to whatever does own it.
        if not composer_may_take_focus(self.app, editor):
            return
        editor.focus()
        editor.post_message(Key(event.key, event.character))
        event.stop()
        event.prevent_default()

    @classmethod
    def _bound_keys(cls) -> frozenset[str]:
        """The scroll keys this container answers itself, merged across bases.

        Read at call time from ``_merged_bindings`` rather than derived in the
        class body, for the reason :meth:`ExpandableActionBlock._bound_keys`
        records: ``DOMNode.__init_subclass__`` assigns that map AFTER the body
        runs, so a body-time read sees the PARENT's map.
        """
        merged = cls._merged_bindings
        return frozenset() if merged is None else frozenset(merged.key_to_bindings)

    def __init__(
        self, *, id: str | None = None, classes: str | None = None  # noqa: A002 (Textual's name)
    ) -> None:
        # Keyword-only and optional so the app can tell its two transcripts
        # apart. There are two once the full-page subagent view is open (the
        # main conversation, hidden, and the child's), and `query_one` on the
        # TYPE would then be ambiguous — which is exactly the failure mode a
        # docked, always-present transcript must not have. The child's is
        # identified by CLASS instead: it is created and removed as the mode
        # opens and closes, and `remove()` only posts a prune, so a reopen
        # inside that window would collide on a unique id.
        super().__init__(id=id, classes=classes)
        self._blocks: list[TranscriptBlock] = []
        self.work_session_id: str | None = None
        self.checklists: ChecklistSession | None = None
        self.work_view_generation = 0
        self._on_clear: Callable[[], None] | None = None
        #: Fired from :meth:`note_user_scroll` after the tail-anchor release.
        #: A bounded resume pages older rows when the reader reaches the top,
        #: and Home at offset 0 does not change ``scroll_y`` — so a reactive
        #: watch on the offset would miss the one gesture that most clearly
        #: means "show me the start". The hook is the same shape as
        #: ``on_clear``: optional, app-owned, never required for the widget.
        #: It receives ``continuous`` — True for a free-running gesture
        #: (wheel, scrollbar drag), False for a discrete act (keystroke,
        #: affordance click, explicit caller) — because the page-back latch
        #: re-arms on a deliberate act at the top but not on a wheel notch
        #: clamped against it.
        self._on_user_scroll: UserScrollHook | None = None
        self._on_tail_requested: Callable[[], None] | None = None
        #: Fired from :meth:`_size_updated` whenever the scrollable EXTENT or
        #: the viewport changes. Same shape as ``on_clear``: optional,
        #: app-owned, never required for the widget.
        #:
        #: It exists because a copy that describes GEOMETRY goes stale for
        #: reasons that are not events anyone thought to instrument. The
        #: resume head notice is decided from two terms — is more history
        #: held, and can this frame reach it — and the second one moves when
        #: the terminal is resized or a live turn lengthens the content,
        #: neither of which passes through a fill exit or a page mount. So the
        #: app was told about the mounts it caused and never about the
        #: geometry it did not, and the row went on telling a reader to scroll
        #: up in a frame with no scrollbar (design review round 2, D1).
        #:
        #: Keyed on the extent for exactly the reason :meth:`_size_updated`
        #: gives for the tail anchor: a rule keyed on the measurement rather
        #: than on a particular event holds for growth nobody enumerated.
        self._on_extent_changed: Callable[[], None] | None = None
        # The ledger's shared name column, recomputed lazily. Cached because it
        # is read once per card per repaint and only changes when the set of tool
        # names on screen does.
        self._name_col_cache: int | None = None
        #: A floor on the derived column for rows about to mount (see
        #: :meth:`reserve_name_col`); 0 means none.
        self._name_col_reserve = 0
        # The width the ledger's ROWS were last published with — what their
        # summaries were actually laid out against. Deliberately separate from
        # the cache: a path that invalidates the column drops the cache, so the
        # cache cannot answer "did this actually change", and a resync comparing
        # against it would read `None` as "nothing to do" while rows sat at the
        # old offset. `None` here means no row has been painted under a published
        # column yet, so there is nobody to be stale.
        #
        # PRECISELY what this is, because it is compared as an EQUALITY and an
        # over-stated invariant here would be a tear later: it is the shared
        # column's value in force, NOT the cell count every row literally painted
        # with. A row fits itself inside it — `ToolCard._name_col` answers the
        # floor below `NAME_GROWTH_MIN_ROW`, and `name_budget` shrinks it further
        # on a narrow frame — and those clamps are functions of the ROW's own
        # width, so every row at one frame width agrees on them without the
        # column moving. That is why the comparison stays sound: a row can hold
        # less than this number, but no row holds a DIFFERENT one because of a
        # missed repaint, which is the only thing this field exists to detect.
        self._name_col_applied: int | None = None
        #: The LANE WIDTH (cells a block is given) the mounted ledger rows were
        #: last fitted at — :attr:`_name_col_applied`'s counterpart for the
        #: other axis. Published by :meth:`_refit_ledger_lane` from the
        #: container's own reconciled geometry, and compared as an equality for
        #: the same reason the column is: it is the value in force, not a claim
        #: about any one row's line. `None` means no lane has been published
        #: yet, so there is nobody to be stale — a fresh ledger's rows fit
        #: themselves on their own first layout and its first derivation has
        #: nobody to repaint.
        self._row_width_applied: int | None = None
        #: The block held at the BOTTOM as later blocks arrive (the working
        #: line). Pinned rather than re-appended so it is never unmounted and
        #: remounted mid-turn, which would restart its timer and its clock.
        self._tail: TranscriptBlock | None = None
        #: The completion-gate injections this view saw, in arrival order, as
        #: ``(marker row id, the block the injected prompt followed)``. The
        #: injected prompt is never painted as a block — that is the whole
        #: point of an injected row — so the marker lives HERE and the fold
        #: layer anchors the segment on the block it came after. Recorded by the
        #: live event path and by the replay projection alike, which is what
        #: makes the two derive the same segment.
        self._verification_marks: list[tuple[str, TranscriptBlock | None, float | None]] = []
        #: Persisted epoch seconds for the rows in play, keyed by MESSAGE id
        #: (what a transcript row is named). The verify clock is the span these
        #: stamps give — the injected prompt's own row time to the closing
        #: summary's — so a replay and the live view agree on it. Filled by the
        #: resume/replay projection from the transcript, and by the live event
        #: path with the wall-clock moment each row settled.
        self._verification_times: dict[str, float] = {}
        #: The sticky-bottom state. A fresh transcript is at its own end.
        #: Named for the TAIL to keep it clear of ``_anchor_before``, which is
        #: about spacing neighbours and has nothing to do with scrolling.
        self._tail_anchor = TailAnchor()
        #: The empty-state view drawn above the blocks (the splash), resolved
        #: lazily, plus the number of non-block children the resolution was
        #: taken against. `_apply_gap` asks whether it is showing once per
        #: spacing decision — 912 times across one 396-message replay — and the
        #: question used to be answered by scanning every child in the
        #: container, which is O(blocks) for a fact about one widget.
        self._empty_state: Widget | None = None
        self._empty_state_extras = -1
        #: Blocks appended inside a `batch_append` block, waiting to be mounted
        #: in one call. `None` outside one, which is how `append_block` tells
        #: the two modes apart.
        self._pending_mounts: list[TranscriptBlock] | None = None
        #: The reader's position through an in-flight top insert, as
        #: ``(anchor_block, gap)`` where ``gap`` is the distance from the
        #: anchor's top to the viewport's top. Held for the whole settle, not
        #: just its last frame, and honoured by :meth:`_size_updated` — see
        #: :meth:`insert_blocks` for why a single late restore is not enough.
        #: ``None`` when no insert is settling.
        self._insert_anchor: tuple[TranscriptBlock, float] | None = None
        #: ``(anchor_id, part, offset)`` for a saved position whose block has no
        #: geometry yet — see :meth:`arm_navigation_anchor`. Applied by
        #: :meth:`arrange`, i.e. before the compositor places the rows.
        self._pending_anchor: tuple[str, int, int] | None = None
        #: Set by :meth:`hold_tail_through_layout` while a caller is landing a
        #: follower on the tail across several layout passes.
        self._hold_tail_placement = False
        #: The incremental quiet-group fold over this transcript's appended
        #: blocks (design docs/design/quiet-turns.md §5, slice S5). Per VIEW
        #: because a conversation's own rows are the state the fold reads — a
        #: parked view keeps its own tail, and :meth:`clear_blocks` resets it.
        self._quiet_groups = QuietGroupTracker(self)
        #: The multi-level fold over tool calls (turn > run > same-tool
        #: sub-group). Owns the bars, the reader's open state and every row's
        #: visibility under them. Imported HERE rather than at module scope
        #: because `tool_fold` reads this module's block classes at ITS module
        #: scope; the cycle is broken at construction time, which is the first
        #: moment either side is complete.
        from local_operator.tui.tool_fold import ToolFoldLayer

        self._tool_fold = ToolFoldLayer(self)
        #: The "new output arrived below" affordance, or None on a view that
        #: does not own one. Mounted in :meth:`on_mount`; its visibility is
        #: derived from `_unseen_below` and the tail state, never set directly
        #: by events.
        self._jump_chip = JumpToLatestChip() if self.SHOWS_JUMP_CHIP else None
        #: True once the reader has left the tail and the extent has GROWN
        #: underneath them since. Cleared by every route back to the tail;
        #: the chip's visibility is exactly `this and not following`.
        self._unseen_below = False
        #: Last horizontal offset written to the chip, so a resize that does
        #: not move it does not rewrite styles every frame (-1 = never).
        self._jump_chip_offset = -1

    def on_mount(self) -> None:
        """Give the system vertical scrollbar an open-hand hover cursor.

        This is Layer B of the scrollbar affordance (Bug 2): the pointer shape a
        Kitty-pointer-shape (OSC 22) terminal shows while hovering the bar, so
        the 1-cell target reads as grabbable before the grab. Textual already
        flips it to ``grabbing`` on capture and back on release
        (``scrollbar.py`` ``_on_mouse_capture`` / ``_on_mouse_release``); this
        only supplies the resting hover shape.

        Set as an INLINE style rather than in ``local_operator.tcss`` on purpose:
        a `TranscriptView > ScrollBar { pointer: grab; }` rule matches the
        selector but is never delivered to the widget at runtime — system
        scrollbars take Textual's shared style-cache branch
        (``Stylesheet.update_nodes``), and the computed ``pointer`` stays
        ``default`` through compose/scroll/resize (verified in review round 1,
        M1). The inline style bypasses that cache and sticks across every natural
        state. It reaches ONLY terminals that speak the pointer-shape protocol;
        elsewhere it is a silent no-op, which is why the drawn colour ramp
        (``scrollbar-color-*`` in the tcss) is the real, everywhere-visible
        affordance and this is a progressive-enhancement bonus.
        """
        self.vertical_scrollbar.styles.pointer = "grab"

    def on_click(self, event) -> None:  # type: ignore[no-untyped-def]
        """A click that lands on THIS container, and not on a descendant,
        returns focus to the composer.

        Measured: with a card holding focus, clicking the empty column beside
        it left the card focused and the composer dark. The gesture said "I am
        done with that row" and the frame did not answer.

        The container taking focus itself would NOT be the fix — it is a
        scrolling surface, not an input, and focus resting there is the state
        :meth:`on_key` exists to rescue. Sending it to the composer is.

        ``self.has_focus``, not ``isinstance(event.widget, TranscriptBlock)``.
        The isinstance test was trying to ask "did a row's own handler already
        deal with this?", but Textual answers that question directly:
        ``Click`` bubbles from the widget under the pointer, a row that
        legitimately takes the click stops it (:meth:`ExpandableActionBlock.
        on_click` on activation), and a stopped event never reaches here at
        all. So the only clicks this method ever SEES are ones nothing
        claimed — except that MouseDown's own focus walk runs before any of
        that: Textual focuses the nearest FOCUSABLE ancestor under the
        pointer, and a row with no document position of its own
        (``UserBlock``, ``AssistantBlock``, a settled ``ToolCard`` with
        nothing to expand) has none, so the walk lands on this container.
        ``event.widget`` is that row — a ``TranscriptBlock`` — and the old
        guard bailed out on exactly that widget, leaving focus stranded here
        with no rescue. Measured: click a plain conversation row (no aside, no
        approval, nothing else open) and ``app.focused`` stays
        ``TranscriptView`` — the same class of defect
        :meth:`OperatorApp._focus_is_claimed` exists to prevent on the Esc
        path, reopened here on the click path for every row that cannot take
        focus itself.

        ``self.has_focus`` reads the ANSWER to "did something else end up
        holding it", which is true regardless of whether that something was a
        row, blank padding, or nothing at all: a row that DID take focus
        (``ToolCard.can_focus`` is True even when :meth:`ToolCard.can_expand`
        is False) leaves ``self.has_focus`` False, and this correctly leaves
        it alone. A row that could not take focus leaves the container
        holding it by default, and this correctly redirects.

        ``event.stop()`` is deliberately NOT called: ``Click`` bubbles up from
        children, and stopping it at the container would swallow an event a
        descendant already owned. The rule is "focus the composer if nothing
        claimed the click", not "claim the click".
        """
        if not self.has_focus:
            return
        from local_operator.tui.widgets.editor import Editor

        try:
            editor = self.app.query_one(Editor)
        except Exception:
            return  # a harness that hosts a transcript and no composer
        # Refuse rather than steal, on BOTH counts: inert while the composer is
        # read-only (subagent page, login prompt — focusing it would hand the
        # keyboard to a field that swallows every keystroke), and claimed while
        # a surface that took focus ON PURPOSE still needs it.
        #
        # The claimed half matters here even though the transcript is nowhere
        # near the prompt: a live question parks in the dock while the user
        # scrolls the transcript back to find what they need to answer it, so
        # "click the conversation to re-read it" is the ordinary gesture in the
        # middle of answering. Measured with a live `multi=True` picker: a
        # click on blank transcript left `editor.has_focus` True and the
        # question unanswerable.
        return_focus_to_composer(self.app, editor)

    @property
    def work_identity(self) -> tuple[str | None, int]:
        return self.work_session_id, self.work_view_generation

    def bind_work_source(self, session_id: str | None) -> None:
        """Bind the app's ACTUAL session, not a sender or invented widget ID.

        This is a local view generation, NOT a wire epoch. Only an actual
        clear/session change advances it; append, paging and clocks do not.
        """
        session_id = session_id if isinstance(session_id, str) and session_id else None
        if session_id == self.work_session_id:
            return
        self.work_session_id = session_id
        self.checklists = None
        self.work_view_generation += 1
        tracker = self._quiet_groups
        tracker._work_projector = WorkProjector()
        tracker._pending_owned_page = None
        tracker._peer_cycle_pending.clear()
        tracker._peer_cycle_certificates.clear()
        tracker._last_work_block = None
        tracker._open = None
        tracker._trailing = None
        tracker._last_record = None
        tracker._last_owner = None

    # -- the transcript layout mode (`display.transcript_display`) --------------

    #: The layout a settled turn draws in: ``by-turn`` condenses each turn to its
    #: answer, ``by-response`` keeps every settled response on screen. A class
    #: default rather than an ``__init__`` line because it is one immutable
    #: token: a view that is never handed a mode reads this, and the first
    #: :meth:`set_display_mode` shadows it per instance. The shipped value's
    #: authority is ``tui.settings.DEFAULT_TRANSCRIPT_DISPLAY``;
    #: ``tests/unit/tui/test_transcript_display_mode.py`` pins the two together
    #: so this copy cannot drift into a second truth.
    _display_mode: str = "by-turn"

    def set_display_mode(self, mode: str) -> None:
        """Switch the layout mode the transcript draws a settled turn in.

        Slice 1 stores the mode and hands it out; the re-derivation that makes a
        switch visible belongs to the fold layer (slice 4), which diffs its bars
        by key on this change so only bars mount and no ToolCard is remounted.
        The widget does not read the setting itself: the app owns the config
        read (``OperatorApp._apply_transcript_display``), which keeps this
        widget pure for the mounted-frame tests.
        """
        if mode == self._display_mode:
            return
        self._display_mode = mode
        # One re-derivation, coalesced with any dirty appends: the layer diffs
        # its bars by key, so only bars mount or unmount — no ToolCard is
        # remounted — and the reader's open/closed choices survive because they
        # are keyed by row id, not by the mode that drew them.
        self._tool_fold.note_mode_change()

    @property
    def display_mode(self) -> str:
        """The layout mode in force: ``by-turn`` (default) or ``by-response``."""
        return self._display_mode

    def notice(self, text: str, kind: str = "info") -> None:
        """One notice row, via the app's one notice mechanism.

        Reserved for sentences that BELONG in the ledger. A navigation key's
        miss (``No failed calls in this turn``) is :meth:`transient_notice`: a
        row appended per retry grew the conversation with the reader's own
        keystrokes.
        """
        show = getattr(self.app, "_notice", None)
        if callable(show):
            show(text, kind)

    def transient_notice(self, text: str) -> None:
        """A sentence about the READER'S OWN gesture, not conversation history.

        A toast: it must not append a transcript row (pressing ``f`` five times
        on a clean turn appended five notices — and each one reshaped the runs
        around it as an ``other_visible`` splitter), and it must stay out of the
        rows the fold derives over.

        THE APP'S OWN SLOT, not Textual's notification rack. `App.notify` writes
        to a SECOND toast system beside this app's: an unstyled rack whose
        wrapping, width and dismissal the sheet does not place, and which every
        test harness runs with the rack OFF (`run_test(notifications=...)`
        defaults to False) — so the sentence was unseeable by the whole suite
        and by any headless frame. The app paints its own `Toast` at
        `#toast-host`, and every other gesture receipt in `app.py` goes through
        `query_one(Toast).show`. A miss must land where the rest of the app's
        one-off sentences appear, and where a test can see it (Q12).

        A courtesy card: the reader did the thing, so `yield_to_actionable`
        stands it down while an unread failure holds the slot. A detached view —
        or a harness with no toast — does nothing, the same honest answer as
        :meth:`notice`.
        """
        from local_operator.tui.widgets.toast import TOAST_RECEIPT_MS, Toast

        try:
            toast = self.app.query_one(Toast)
        except Exception:  # noqa: BLE001 — no app, or a harness with no toast slot
            return
        try:
            toast.show(text, duration_ms=TOAST_RECEIPT_MS, yield_to_actionable=True)
        except Exception:  # noqa: BLE001 — a toast must never break the keypress
            pass

    def invalidate_tool_fold(self) -> None:
        """Re-derive the tool fold after a fact it READS moved.

        The layer derives from the rows on hand plus one live fact: which call,
        if any, is parked on an approval gate. The gate opens and closes
        outside any transcript append, so the app calls this at both edges;
        otherwise a collapse could hide the very row the prompt is naming.
        """
        self._tool_fold.invalidate()

    def prepare_owned_head_page(
        self, blocks: list[TranscriptBlock], index: int, *, head_cut: bool
    ) -> list[TranscriptBlock]:
        """Reclassify ONLY newly authorised stretches before the page mounts.

        Old bodies stay siblings; only synthetic bars are replaced. The complete
        old-owner/pinned snapshot is captured BEFORE adding the older page. This
        lets a real loaded opener certify dormant reports without inventing a
        sender, showing a closed destination first, or OR-ing neighbors' opens.
        """
        previous = self.capture_work_identity()
        old_bars = [block for block in self._blocks if isinstance(block, QuietGroupBlock)]
        old_source = [
            block
            for block in self._blocks
            if not isinstance(block, QuietGroupBlock)
            and not getattr(block, "SPACING_TRANSIENT", False)
        ]
        authorised_before = {
            quiet_group_record_of(block).id
            for block in old_source
            if block.internal_work_membership is not None
            and block.internal_work_membership.owner_evidence == "loaded-user-tool-interval"
        }
        source_at = sum(
            not isinstance(block, QuietGroupBlock)
            and not getattr(block, "SPACING_TRANSIENT", False)
            for block in self._blocks[:index]
        )
        new_source = [
            block
            for block in blocks
            if not isinstance(block, QuietGroupBlock)
            and not getattr(block, "SPACING_TRANSIENT", False)
        ]
        combined = [*old_source[:source_at], *new_source, *old_source[source_at:]]
        project_work_blocks(combined, self.work_identity)
        newly_owned = {
            quiet_group_record_of(block).id
            for block in old_source
            if block.internal_work_membership is not None
            and block.internal_work_membership.owner_evidence == "loaded-user-tool-interval"
        } - authorised_before
        from local_operator.tui.closed_peer_cycles import PeerCycleCertificate

        old_ids = {work_record_of_block(block).source_id for block in old_source}
        new_ids = {work_record_of_block(block).source_id for block in new_source}
        cycle_anchors = {
            certificate.first_peer_source_id
            for block in combined
            if isinstance(
                (certificate := getattr(block, "peer_cycle_certificate", None)),
                PeerCycleCertificate,
            )
            and old_ids.intersection(certificate.member_ids)
            and new_ids.intersection(certificate.member_ids)
        }
        if not newly_owned and not cycle_anchors:
            return self.fold_quiet_group_page(blocks, index, head_cut=head_cut)
        self._quiet_groups._pending_owned_page = (self.work_identity, head_cut)
        # Existing page folding still owns wholly new bounded groups. A group
        # continuing into the old tail is refused there and handled once below.
        result = self.fold_quiet_group_page(blocks, index, head_cut=head_cut)
        project_work_blocks(combined, self.work_identity)
        plans = quiet_group_plan(combined, head_cut=head_cut)
        focused = self.app.focused if self.is_mounted else None
        focused_ancestors = set(focused.ancestors_with_self) if focused is not None else set()
        used_owners: set[int] = set()
        for (start, end), group, loaded in plans:
            span = combined[start : end + 1]
            ids = tuple(quiet_group_record_of(block).id for block in span)
            candidate = identity_of_work_group(group, span)
            peer_cycle = (
                candidate is not None
                and candidate.owner_kind == "peer_cycle"
                and candidate.anchor_id in cycle_anchors
            )
            if not newly_owned.intersection(ids) and not peer_cycle:
                continue
            if candidate is None or (candidate.user_id is None and not peer_cycle):
                continue
            outside = [
                quiet_group_record_of(block).id for block in combined[:start] + combined[end + 1 :]
            ]
            retained = retained_work_group(previous, candidate, outside, current_ids_unique=True)
            if retained in used_owners:
                retained = None
            reader_open = retained is not None and previous.groups[retained].expanded
            if retained is not None:
                used_owners.add(retained)
            touched = [bar for bar in old_bars if any(member in span for member in bar._members)]
            for bar in touched:
                bar.release_members(bar._members)
                self.remove_block(bar)
            focused_member = any(member in focused_ancestors for member in span)
            if peer_cycle and not touched and focused_member:
                # No old bar/explicit-close intent exists to migrate: opening a
                # newly certified finite presentation retains the same focused
                # source widget before paint. Never borrow another owner's bit.
                reader_open = True
            if not reader_open and focused_member:
                continue  # refused proof never hides the reader's focused child
            bar = QuietGroupBlock(
                group, partial=not loaded, fold_width=self.scrollable_content_region.width
            )
            bar.adopt_members(span, expanded=reader_open)
            if peer_cycle:
                certificate = span[0].peer_cycle_certificate
                bar.peer_cycle_certificate = certificate
                for member in span:
                    member.peer_cycle_closed = certificate
            # At a head prepend the affected span starts inside the new page or
            # at the old tail. No general insertion/remount identity layer needed.
            first_new = next((member for member in span if member in result), None)
            position = result.index(first_new) if first_new is not None else len(result)
            result.insert(position, bar)
        self._quiet_groups._work_projector = project_work_blocks(combined, self.work_identity)
        return result

    def capture_work_identity(self) -> WorkGroupSnapshot:
        from dataclasses import replace

        groups = [
            replace(block._work_identity, expanded=block.expanded)
            for block in self._blocks
            if isinstance(block, QuietGroupBlock) and block._work_identity is not None
        ]
        source_ids = [
            quiet_group_record_of(block).id
            for block in self._blocks
            if not isinstance(block, QuietGroupBlock)
            and not getattr(block, "SPACING_TRANSIENT", False)
        ]
        return capture_work_groups(groups, source_ids)

    def set_on_clear(self, hook: Callable[[], None] | None) -> None:
        """Install the hook fired after every :meth:`clear_blocks`."""
        self._on_clear = hook

    def set_on_user_scroll(self, hook: UserScrollHook | None) -> None:
        """Install the hook fired from every user-initiated scroll.

        Distinct from watching ``scroll_y``: a Home press while already at the
        top does not change the offset, so a reactive watch never fires, and
        that is exactly the gesture that should load the next older page of a
        bounded resume. The hook runs after the tail-anchor release so a page
        mount cannot re-acquire following for a reader who just left the tail.
        """
        self._on_user_scroll = hook

    def on_show(self) -> None:
        """Announce a SHOW to the same listener that hears about extents.

        Showing a view changes what the app can measure about it, and Textual
        owes no extent change when the new extent happens to match the last
        laid-out one — so a listener keyed only on extents can miss the state
        change itself. The deferred resume fill re-arms from this hook, and
        standing that fill down while hidden is only safe if showing the view
        resumes it (review round 1, M1).
        """
        if self._on_extent_changed is not None:
            self._on_extent_changed()

    def set_on_extent_changed(self, hook: Callable[[], None] | None) -> None:
        """Install the hook fired whenever the scrollable extent changes.

        Installed and cleared alongside the other transcript hooks, so a
        cached view that has been swapped out of the layout stops reporting
        geometry the app is no longer showing.
        """
        self._on_extent_changed = hook

    def set_on_tail_requested(self, callback: Callable[[], None] | None) -> None:
        """Let a bounded history window materialize its latest rows on End."""
        self._on_tail_requested = callback

    def pin_tail(self, block: TranscriptBlock) -> None:
        """Append ``block`` and hold it last as the transcript grows.

        The working line has to travel with the conversation: appended once at
        turn start it stayed under the prompt that opened the turn, and by the
        time the turn had run three tools the only live thing on screen sat
        somewhere in the scrollback. A pin costs one branch in
        :meth:`append_block` and keeps the widget itself untouched, which is
        what a re-append could not do — remounting resets the repaint timer and
        the elapsed clock the line is reporting.

        Only one block is ever pinned; a second pin replaces the first rather
        than stacking, because "the bottom" admits one occupant.
        """
        self._tail = None
        self.append_block(block)
        self._tail = block

    @contextmanager
    def batch_append(self) -> Iterator[None]:
        """Mount everything appended inside this block in ONE call.

        For the one caller that knows, up front, that it is about to append a
        whole conversation: replaying a resumed session's history. Appending is
        otherwise a per-event thing and mounting one widget at a time is the
        honest shape for it, but 297 separate ``mount`` calls make Textual walk
        its stylesheet, invalidate the container's layout and schedule a settle
        callback 297 times over for a result that is only ever looked at once.

        The per-block deferred work collapses with the mount: the gap settle
        becomes one pass over the batch, and the empty state is re-measured
        once at the end rather than once per block.

        A pinned tail suspends the batching: mounting above the working line is
        a POSITIONAL mount, and the widget it has to go before may still be
        waiting in this batch with no place in the container yet. That case
        flushes what is pending and carries on one at a time — correctness
        first, and the replay never has a tail to begin with.
        """
        if self._pending_mounts is not None:  # already batching; one owner
            yield
            return
        self._pending_mounts = []
        try:
            yield
        finally:
            pending, self._pending_mounts = self._pending_mounts or [], None
            self._mount_batch(pending)

    def _mount_batch(self, blocks: list[TranscriptBlock]) -> None:
        """Mount a held batch, with ONE settle pass and ONE empty-state remeasure."""
        if not blocks:
            return
        # Decided BEFORE the mount, not after. The question "was the reader at
        # the end" has to be asked while the answer still means something: a
        # batch that grows the extent leaves the viewport measurably far from
        # the new end, so asking afterwards reports "scrolled up" for a reader
        # who never moved.
        # A QUEUED POSITION IS NOT A FOLLOWER. `is_near_bottom()` is true of an
        # unmeasured parked view (0 >= 0), so a saved-position reveal was carried
        # to the tail by this landing and then walked back to the anchor — the
        # tail frame QA round 2 measured at 146 ms (Q8). The reader asked for
        # their saved position, not for the end of the conversation.
        was_at_tail = self._tail_anchor.following or (
            self._pending_anchor is None and self.is_near_bottom()
        )
        release_revision = self._tail_anchor.release_revision
        self.mount_all(blocks)
        # The rows a held batch was carrying are MOUNTED now, which is what the
        # tool fold's bars need before they can sit before them: a derive that
        # ran while the batch was still held skipped its bars (their anchors had
        # no seat yet), and this is what re-derives them in the same landing.
        self._tool_fold.invalidate()
        # A batch arrives as ONE ledger change, so it gets one resync rather than
        # the per-append fast path's reading of it: the newcomers were held out
        # of the container while they were appended, and the column their names
        # imply has to be published to the rows already on screen in the same
        # breath.
        self._resync_name_col()
        self.call_after_refresh(self._settle_gaps, blocks)
        self._remeasure_empty_state()
        # Then land on the tail, AFTER the settle pass above.
        #
        # `_size_updated` is the anchor for growth that happens while the view
        # is following, but a replay is not that case: the batch mounts, and
        # only then does each block author its own height from the rows it
        # laid out (`_set_authored_height`). Those writes land after the
        # extent this mount computed, so the viewport is left wherever the
        # pre-settlement extent put it — which was the tail only because,
        # before blocks carried padding, the two numbers happened to agree.
        # Under `display.comfortable_rows` every block is a row taller and a
        # resumed session opened 30 rows short of its own end.
        #
        # Deferred rather than immediate for the reason `_scroll_to_tail`
        # states in reverse: it scrolls to the extent as measured RIGHT NOW,
        # so it has to run after the authored heights, not with them.
        self.call_after_refresh(self._land_on_tail, was_at_tail, release_revision)

    def _land_on_tail(self, was_at_tail: bool, release_revision: int) -> None:
        """Re-follow the tail once a batch's blocks have authored their heights.

        ``was_at_tail`` is sampled by the caller before the mount, because by
        the time this runs the extent has already moved out from under the
        viewport. A reader who deliberately scrolled up before the batch
        arrived is not overruled; one who never moved is carried to the end.

        Re-ARMS the anchor rather than only scrolling once. A block authors
        its height from the rows it laid out (``_set_authored_height``), and
        those writes land across several layout passes — so a single scroll
        here targets whatever the extent happens to be at this instant and is
        left behind by the growth that follows. Re-arming hands the job to
        ``_size_updated``, which is the one place that already follows every
        extent change and is documented as THE anchor point; the scroll below
        just lands the current frame so the viewport is never visibly short
        while the remaining passes settle.
        """
        # A batch can finish after the subagent page has snapped to a row
        # head, or after a reader has scrolled away. Its pre-mount observation
        # cannot override that newer choice. Compare explicit releases, not
        # just `following`: layout-driven offset resync may legitimately
        # disarm following while the authored heights are still settling.
        if not was_at_tail or release_revision != self._tail_anchor.release_revision:
            return
        self._tail_anchor.resync(at_end=True)
        self._scroll_to_tail()

    def prepend_blocks(
        self, blocks: Sequence[TranscriptBlock], *, anchor_offset: float | None = None
    ) -> None:
        """Mount older blocks above the viewport without moving its content."""
        self.insert_blocks(0, blocks, anchor_offset=anchor_offset)

    def insert_blocks(
        self,
        index: int,
        blocks: Sequence[TranscriptBlock],
        *,
        anchor_offset: float | None = None,
        on_settled: Callable[[], None] | None = None,
    ) -> None:
        """Insert history above visible content while preserving its anchor.

        Ordinary history inserts at zero. A subagent with a synthetic delegation
        keeps that fixed prefix and inserts at one. The anchor is the retained
        block containing the viewport top plus its intra-block offset, never a
        virtual-height proxy: adaptive gap settlement can legitimately change
        heights above it on a later layout pass.

        ``on_settled`` runs after the insert is fully answered — gaps settled
        AND the anchor restore's own non-animated scroll has landed — which is
        the earliest moment a caller that gates work on "the reader is back
        where they were" can safely re-open that gate. Running it from the
        anchor restore rather than the settle itself is load-bearing: the
        restore is the last thing that touches the offset. It runs INSIDE the
        restore's programmatic-scroll guard so the gate never opens on a frame
        where this widget's own scroll could still be reported as a reader's
        (see ``restore_anchor``).

        THE INVARIANT, and why the restore alone did not deliver it: mounting
        rows ABOVE the viewport moves the reader's content down the virtual
        canvas by the inserted extent, so the offset must move by exactly the
        same amount for the content under the reader's eyes to stay still.
        Those two happen at different times. The extent grows as each mounted
        block authors its height (``_set_authored_height``), over SEVERAL
        layout passes; a restore scheduled for the end of that sequence leaves
        every intermediate frame painted at the old offset against a taller
        canvas — the reader watches the transcript lurch down and snap back.
        Measured on a 401-message resume before this change: the anchor gap
        (anchor top minus ``scroll_y``, invariant under a correct insert)
        excursed to **120 rows on a 31-row viewport** — nearly four screens —
        across three painted frames before the restore returned it to 0.

        So the anchor is held for the WHOLE settle in ``_insert_anchor`` and
        re-applied by :meth:`_size_updated` on every extent change, which is
        the same frame the growth lands in. The deferred restore is kept as
        the final correction (and as the ``on_settled`` seam), but by the time
        it runs the offset is already right and it is a no-op. This is the
        same class of bug ``_land_on_tail`` documents for the tail direction:
        one late correction against an extent that is still moving.
        """
        additions = list(blocks)
        if not additions:
            if on_settled is not None:
                on_settled()
            return
        # A pending batch holds blocks with no place in the container yet, and
        # a positional mount needs its `before` widget already mounted, so the
        # batch flushes first — the same rule `append_block` applies for the
        # pinned tail, for the same reason. Reached mid-replay when the
        # quiet-group fold inserts a bar over a run the batch is still
        # holding (design §5, S5); a no-op for every ordinary page insert.
        if self._pending_mounts is not None:
            pending, self._pending_mounts = self._pending_mounts, []
            self._mount_batch(pending)
        index = max(0, min(index, len(self._blocks)))
        old_scroll = self.scroll_y if anchor_offset is None else anchor_offset
        # A fixed prefix (the older-history notice or delegation header) does
        # not move when rows are inserted below it. Anchoring that prefix at
        # y=0 therefore replaced the reader's content with the incoming page.
        # Hold retained CONTENT at/after the insertion seam, including its gap
        # below the viewport top when the prefix was visible.
        candidates = self._blocks[index:]
        anchor_block = next(
            (block for block in candidates if block.virtual_region.bottom > old_scroll),
            candidates[-1] if candidates else None,
        )
        anchor_gap = anchor_block.virtual_region.y - old_scroll if anchor_block is not None else 0.0
        # A reader who is FOLLOWING THE TAIL is not holding a position for this
        # insert to preserve — they are holding the END, and `_size_updated`'s
        # first branch already carries them there on every extent change. Two
        # rules for one offset is one too many, and this is the direction that
        # loses: the held anchor targets `max(0, anchor_y - gap)`, so an insert
        # that lands while the frame is not yet scrollable (`scroll_y` and
        # `max_scroll_y` both 0, which is exactly the initial resume fill) pins
        # the reader to row 0 and keeps re-pinning them there as the extent
        # grows beneath them. Measured before this guard: a resumed 401-message
        # conversation at 120x200 settled at `scroll_y=0` against
        # `max_scroll_y=210` — the reader opened ~120 messages BEHIND the
        # newest, on a session they opened to see the latest state.
        #
        # Anchoring only when NOT following keeps the jitter fix exactly where
        # it was written for (a reader who scrolled up to read history) and
        # hands the tail case back to the one rule that owns it.
        following_tail = self._tail_anchor.following
        # Armed BEFORE the mount so the very first extent change this insert
        # causes is already corrected; `_size_updated` fires during mount.
        if anchor_block is not None and not following_tail:
            self._insert_anchor = (anchor_block, anchor_gap)
        # Spacing is decided BEFORE the mount, not after a painted refresh.
        # `_settle_gaps` alone runs one refresh late, so a reader whose
        # uninterrupted upward scroll reached the newcomers saw them paint
        # flush and then spread apart under a finger moving the other way
        # (UX round 1, U1: rows 0727..0731 at y=0,1,2,3,4 becoming 0,2,4,6,8
        # between two consecutive compositor frames, MouseScrollUp only).
        #
        # The width these blocks will be given is known here — they are
        # about to become children of this container — so the hint lets
        # `spans_multiple_rows` fold at the real width instead of the 80-column
        # fallback an unparented block measures against. Without it a wrapping
        # block answers for the wrong terminal and the pre-decided gap is the
        # wrong one, which would trade a late gap for a wrong gap.
        fold = self.scrollable_content_region.width
        for block in additions:
            if fold:
                block.set_fold_hint(fold)
            block.invalidate_row_measurements()
        previous = self._anchor_before(index)
        for block in additions:
            self._apply_gap(previous, block)
            if not block.SPACING_TRANSIENT:
                previous = block
        # The block that FOLLOWED the seam now has a different neighbour above
        # it, and it is on screen — so its gap is settled in the same pass
        # rather than one refresh later.
        if index < len(self._blocks):
            self._apply_gap(previous, self._blocks[index])
        before = self._blocks[index] if index < len(self._blocks) else None
        if before is None:
            self.mount(*additions)
        else:
            self.mount(*additions, before=before)
        self._blocks[index:index] = additions
        # Only a pending owned page requests adoption; ordinary inserts keep
        # their existing incremental tracker and default quiet-fold semantics.
        self._quiet_groups.adopt_reconciled_page()
        # The page's rows are source rows at a positional seam: every span the
        # tool fold derived may now cover different rows. Deferred to the frame,
        # where the newcomers are mounted and carry their anchors.
        self._tool_fold.invalidate()
        # Revealed rows are part of the ledger now, and a page can carry tool
        # names longer than anything already on screen. Re-derive and repaint in
        # the same pass as the mount: dropping the cache alone left the rows
        # already painted at the old offset while the first newcomer to paint
        # derived the wider column, which is the tear a reader saw on scroll-up.
        self._resync_name_col()
        # The mount itself may not have triggered a resize yet; correct now so
        # no frame can be painted at the displaced offset even once.
        self._reanchor_insert()
        if following_tail:
            # Same reasoning in the tail direction, and for the same frame: the
            # extent grew above the reader, so the end moved, and a follower is
            # entitled to it on THIS frame rather than one refresh later.
            self._scroll_to_tail()

        def settle_then_restore() -> None:
            # The pre-mount pass above already gave every newcomer its gap, so
            # this is a CONFIRMATION against real laid-out widths rather than
            # the first decision: `spans_multiple_rows` is re-answered now that
            # each block has its own size, and `_settle_gaps` is idempotent
            # (it re-applies the same class and nothing repaints) whenever the
            # hinted width and the assigned width agree, which is the common
            # case. Keeping it is what makes an unhinted or re-wrapped block
            # converge instead of keeping a guess.
            self._settle_gaps(additions)
            self._remeasure_empty_state()

            def restore_anchor() -> None:
                # Read the CURRENT transaction: input during layout may have
                # changed its gap. A closed-over pre-insert gap would undo the
                # reader's newer movement in this last callback.
                held, self._insert_anchor = self._insert_anchor, None
                # An EXPLICIT `anchor_offset` outranks the tail state. The
                # caller measured the offset it wants held before requesting
                # the page, and its scroll may not have landed yet when the
                # rows arrive — a subagent Home whose page returns before the
                # jump applies is still following the tail at arming time, so
                # no anchor is armed and the tail branch below would strand
                # the reader on the newest row instead of the page they asked
                # for. Falling back to the anchor computed above restores the
                # pre-change behaviour for exactly that race.
                if held is None and anchor_offset is not None and anchor_block is not None:
                    held = (anchor_block, anchor_gap)
                if held is None and self._tail_anchor.following:
                    self._scroll_to_tail()
                elif held is not None:
                    block, gap = held
                    if block.parent is self:
                        target = max(0.0, block.virtual_region.y - gap)
                        if abs(self.scroll_y - target) >= 0.5:
                            with self._tail_anchor.programmatic_scroll():
                                self.scroll_to(y=target, animate=False, immediate=True)
                # Do not stop a newer animation merely to restore an offset
                # arrange() already held exactly on every painted frame.
                with self._tail_anchor.programmatic_scroll():
                    if on_settled is not None:
                        on_settled()

            if not self.call_after_refresh(restore_anchor):
                # The pump closed between the settle and the restore. Same
                # contract as below: `on_settled` is owed unconditionally, and
                # the offset correction it would have followed is moot on a
                # view that will never paint again.
                if on_settled is not None:
                    on_settled()

        if not self.call_after_refresh(settle_then_restore):
            # `call_after_refresh` POSTS A MESSAGE, and `post_message` returns
            # False for a pump that is closing or closed — it does not raise
            # and it does not queue. Ignoring that return made `on_settled` a
            # promise this method could silently fail to keep, and its one
            # production caller (`_mount_older_resume_page`) hands it the
            # release of a single-flight paging lease that has ALREADY been
            # flagged mounted. A dropped settle therefore stranded that lease
            # in `_paging_leases` forever: `_resume_paging` stayed True for
            # the source token (which outlives this view), every later scroll
            # and click stood down against it, and
            # `_break_abandoned_paging_lease` refuses a mounted lease by
            # design — a permanently dead "older messages above" control.
            #
            # Reached without any fault of the caller's: `_release_sidebar_
            # preparation` awaits `view.remove()` on a presentation the
            # navigation did not keep, which closes the pump under an
            # in-flight page.
            #
            # Called INLINE rather than dropped, because the callback's own
            # purpose — gaps settled, anchor restored — is unreachable on a
            # dead pump, while the caller's gate still has to open. The blocks
            # are already mounted and `_reanchor_insert` above has already
            # taken the offset correction that matters for a frame anyone can
            # still see.
            #
            # INLINE MAKES THE RESUME FILL CHAIN SYNCHRONOUS, and what keeps
            # that safe is `RESUME_FILL_MAX_PAGES`. `release_gate` → the
            # fill's `on_settled` → the next `_mount_older_resume_page` then
            # runs in one stack instead of one page per refresh (measured with
            # every settle refused: 16 mounts, max depth 154, no
            # `RecursionError`). That is the unbounded mid-interaction render
            # cost the one-page-per-gesture bound exists to prevent — but it
            # is only reachable once the pump is dead, i.e. when no frame will
            # be painted and nobody is waiting on one, and the page cap bounds
            # it regardless (review round 1, MINOR-3). Anyone raising that cap
            # should re-measure this path.
            if on_settled is not None:
                on_settled()

    def append_block(self, block: TranscriptBlock) -> None:
        """Mount ``block`` at the bottom.

        "The bottom" means above the PINNED tail when there is one — the
        transcript grows underneath the working line, not past it.

        Nothing here scrolls. Mounting a block grows the container's virtual
        size, and :meth:`_size_updated` is where that is noticed — for THIS
        mount and equally for a block that grows in place afterwards, which an
        append-time pin could never see.
        """
        tail = self._tail if self._tail is not block else None
        index = self._blocks.index(tail) if tail in self._blocks else len(self._blocks)
        self._apply_gap(self._anchor_before(index), block)
        self._blocks.insert(index, block)
        if hasattr(block, "tool_name"):
            self._widen_name_col(block)
        if self._pending_mounts is not None:
            if tail is None:
                # Held for the bulk mount at the end of the batch. The gap
                # settle and the empty-state re-measure go with it.
                self._pending_mounts.append(block)
                self.note_quiet_append(block)
                return
            # This one has to go BEFORE a specific widget, which may itself
            # still be held. Flush, then mount positionally as usual.
            pending, self._pending_mounts = self._pending_mounts, []
            self._mount_batch(pending)
        # `before=None` is Textual's own "append" — one mount call either way.
        self.mount(block, before=tail if tail in self._blocks else None)
        # The gap above was decided while the block was still UNMOUNTED, where
        # `spans_multiple_rows()` has no width to measure against and falls back
        # to 80 columns. That answer is right for most blocks and wrong for every
        # wrapping one in a narrow terminal, so the decision is retaken once the
        # block has a real width. Idempotent: the common case re-applies the same
        # class and nothing repaints.
        self.call_after_refresh(self._settle_gap, block)
        self._remeasure_empty_state()
        # The quiet-group fold watches this stream (design §5, S5): every
        # mounted append is offered to it, so a run of receipts is folded at
        # the moment it becomes one (see `note_quiet_append`).
        self.note_quiet_append(block)

    def _widen_name_col(self, block: TranscriptBlock) -> None:
        """Admit ONE new row to the shared name column.

        An append can only ever make the column WIDER, and whether it does is a
        question about the block being added. The general invalidation
        re-derives the width from every row on screen, which turned a replay
        into quadratic work: a 396-message conversation ran it 215 times over a
        ledger growing to 215 rows, 24k ``display_name`` calls to answer a
        question whose answer moved a handful of times (measured: 36 ms of a
        815 ms switch at 891 rows, ~2 ms at 297 — the term is quadratic, so it
        is the ledger's size that decides whether it matters). The two ways the
        column can SHRINK keep the full re-derivation, because only a re-scan
        can say how far: a rename, through :meth:`invalidate_name_col`, and a
        removal, which goes through :meth:`_resync_name_col`.

        Whether it widened is asked of :attr:`_name_col_applied` — the width the
        rows HOLD — not of the cache. This runs while the cache may be unset, and
        the early return that read `None` as "nothing to do" is exactly the
        defect: rows already painted kept the narrow offset while whichever row
        painted next derived the wider one.
        """
        # The same two exclusions `tool_name_col` applies, and for the reasons
        # argued there: a pending approval and a call the model is still
        # dictating are not rows the spine is measured against.
        if not getattr(block, "LEDGER_ROW", False):
            return
        if getattr(block, "contributes_name", True) is False:
            return
        name = getattr(block, "tool_name", "")
        if not isinstance(name, str) or not name:
            return
        from local_operator.tui.glyphs import display_name

        width = max(TOOL_NAME_COL, min(cell_len(display_name(name)), TOOL_NAME_COL_MAX))
        # `None` published means no row is holding a column yet, so the floor is
        # the widest any of them can be showing.
        applied = self._name_col_applied
        if width <= (TOOL_NAME_COL if applied is None else applied):
            return
        self._name_col_cache = width
        self._name_col_applied = width
        self._repaint_ledger_rows()

    def _resync_name_col(self) -> None:
        """Re-derive the shared name column and repaint the ledger if it moved.

        The one funnel for every path that can move the column EXCEPT an
        append's growth: pagination, a rename, a composing row's promotion to
        running, a removal, a clear, and a batch mount. Growth keeps
        :meth:`_widen_name_col`, which is a deliberate second path because an
        append can only ever widen and can answer that in O(1) (see its
        docstring); everything else goes through here, because only a re-scan
        can say which way the width moved.

        Each of those paths used to carry its own idea of what to do — most
        dropped the derived width and repainted nobody, and the append's growth
        path returned early whenever the width was unset, which is exactly the
        state those drops leave — so rows kept the old offset until a pointer
        happened to hover them. That is the tear a reader saw moving the cursor
        down the ledger, and again on revealing an older page.

        The comparison is against the width the rows were actually published
        with, :attr:`_name_col_applied` — never against the cache, which the
        caller has just dropped and which would therefore read as "unchanged".
        """
        previous = self._name_col_applied
        self._name_col_cache = None
        width = self.tool_name_col
        if previous == width:
            return
        self._name_col_applied = width
        self._repaint_ledger_rows()

    def _repaint_ledger_rows(self, width: int | None = None) -> None:
        """Re-render every ledger row against the current column.

        Every ``LEDGER_ROW``, not only the ones on screen: a row is rebuilt from
        the data it holds rather than from the frame it is on, so one scrolled
        out of view is already correct when the reader reveals it. Repainting
        just what is visible would move the same tear one page further out.

        ``width`` is the LANE the container published for the rows it is
        rebuilding (:meth:`_refit_ledger_lane`). ``None`` means the caller only
        moved the shared column, and the row is asked for an ordinary repaint —
        the same call shape this made before the lane funnel existed, so a
        caller (or a test) that stands in for ``refresh_row`` needs no argument
        it has never had.
        """
        for block in self._blocks:
            if not getattr(block, "LEDGER_ROW", False):
                continue
            if block.parent is not self:
                # A row that has not been mounted has not been painted, so it
                # holds no stale offset — and rebuilding it here, with no parent
                # to ask for the shared column, would fit it to the console rung
                # and paint one frame at the old width before its own layout
                # pass corrected it. It derives the column on that pass, like
                # any other newcomer — which is a promise `_layout_moved` is
                # what keeps: a row authored parentless bakes the floor, and
                # without that second term in the resize guard the layout pass
                # could see a width it had already built at and skip the rebuild
                # that re-reads the column. Then this skip would be a tear, not
                # a saving.
                continue
            repaint = getattr(block, "refresh_row", None)
            if not callable(repaint):
                continue
            if width is None:
                repaint()
            else:
                repaint(width)

    def _refit_ledger_lane(self) -> None:
        """Re-fit every ledger row when the LANE's width moved.

        The lane is the width a block is given, and a block bakes that width
        into the rows it authors — so a row that keeps an older one is a full-
        width widget whose content stops short of its own right edge, with the
        status tail stranded mid-row. That is the tear this exists to prevent,
        and it is reachable because the notification a row would rely on,
        ``Resize``, is not delivered in one specific frame:

        * A widget's layout request reaches the Screen ASYNCHRONOUSLY
          (``Widget._check_refresh`` posts ``messages.Layout``; ``Screen._on_layout``
          is what fills ``_layout_widgets``). In the window before that message
          is processed, ``Screen._refresh_layout(scroll=True)`` — the pass a
          pending wheel scroll triggers — takes ``Compositor.reflow_visible``,
          the visible-only arrangement. A sidebar toggle (or any lane change)
          that lands in that window is therefore serviced by the VISIBLE-ONLY
          branch: only the widgets newly EXPOSED by it get ``_size_updated`` and
          a ``Resize``, so every already-visible row keeps the width it was
          authored at while the compositor paints it at the new one.
        * ``reflow_visible`` leaves ``_full_map_invalidated`` set, and the lazy
          ``full_map`` read that follows (any ``Widget.size``/``region`` lookup
          on a widget the visible map does not hold, plus the app's own
          measuring) re-arranges at the NEW size and stores that as
          ``_full_map``. The corrective full reflow then compares against it,
          finds nothing changed, and sends ``Resize`` to NOBODY — the map's
          membership decides what is resized (``shown | resized``,
          ``screen.py:1365-1377``), not ``_size_updated``'s return value, so not
          even a widget whose size hook just answered "changed" is told. The
          narrow content is then permanent until something else happens to call
          ``refresh_row`` (a hover, which is exactly the operator's one-row-at-
          a-time cure).

        Being keyed on this container's OWN reconciled geometry is what makes
        the rule hold for lane changes nobody enumerated: a docked sidebar, its
        overlay threshold, a settings position change, a boot-column sync, a
        terminal resize. The container is told about its own size in
        :meth:`_size_updated` even when the rows are not, and ``changed`` there
        is exactly "my geometry moved". Two limits of that gate are recorded
        here rather than papered over:

        * A SCROLLBAR-GUTTER-ONLY move can change ``scrollable_content_region``
          (the lane) without this container's own ``_size`` moving, and so does
          not reach here (R3, review round 1). It does not need to: a thumb
          appearing is a reflow of its own, the rows are re-fitted through their
          ordinary ``Resize`` on it, and review could not produce a tear from
          one — the content growing enough to raise a thumb moves
          ``virtual_size``/``container_size`` with it, which is a geometry
          change like any other. Widening the gate to cover it would mean
          reading ``scrollable_content_region`` on every ``_size_updated``,
          including the passes that moved nothing.
        * The correction lands in the pass AFTER the lane change (D2, design
          round 1): a frame captured in the same tick as
          ``action_toggle_sidebar`` still shows the old width, and one
          event-loop turn later it does not. That is inherent rather than a
          defect — the container has to be RECONCILED at the new lane before it
          can publish it, and the pass that moved the lane may be one this
          container is not in (the visible-only pass visits the widgets it
          exposed, not the ones already on screen). The gap is therefore bounded
          by one message-loop turn, and this code cannot close it: ``Screen``'s
          update timer is a callback timer (``Timer._tick`` awaits
          ``_on_timer_update`` directly, not through the queue), so a live
          terminal is not *provably* unable to paint inside that window. What it
          cannot do is keep the tear, which is what was actually reported: a
          stale row that survived settles and needed a hover to heal. Round 2
          measured it directly with a display probe (every ``App._display`` of
          the sequence): the clean toggle path paints ZERO torn frames where
          the previous head painted one (D1's prose tear), and the raced path —
          a manual ``_refresh_layout(scroll=True)`` in the toggle's own tick —
          hands the display exactly ONE, self-correcting on the next pass
          (D2, design round 2, rated MINOR for being measured rather than
          assumed). Deliberately NOT suppressed by
          ``_suppress_intermediate_paint``: that idiom stands in for
          ``_compositor_refresh`` around an app-initiated, synchronous
          ``_refresh_layout()`` (the ``/resume`` switch), and this frame comes
          out of Textual's OWN scroll-triggered timer pass, which no call site
          here owns — using it here would mean suppressing paints for an
          unbounded window until an event this code cannot see, which is a
          worse failure than one intermediate frame. Recorded as a bounded
          residual on the thread rather than fixed.

        The ``scrollable_content_region`` read below is a compositor-map lookup,
        and with ``_full_map_invalidated`` still set in this frame it re-arranges
        the whole tree from inside ``Screen._refresh_layout``'s iteration over
        its captured layer list (R2, review round 1). Deliberate and bounded:
        one arrangement per LANE change, attributed by review as
        ``full:inside_refit_lane: 1``, and arrangement counts are at parity with
        the base tree (51 vs 50 across an 8-step resize drag) because this
        replaces the per-row ``Resize`` the base tree spent on the same pass. The
        screen iterates the list it captured, and the map the lane is then taken
        from is the new geometry — which is what makes the lane authoritative
        here rather than a second opinion.

        Cost is one O(rows) walk per LANE change (a toggle or a resize, not a
        frame): each row compares the published lane against ``_built_width``
        and returns untouched when it already matches, so a lane change only
        rebuilds the rows that the missing ``Resize`` left behind.

        Coverage is not ledger-only: the same missing notification strands a
        block that authors its rows at a width — a wrapping ``UserBlock`` prompt
        stays wrapped for the old lane inside the new box, which is the same
        two-right-edges frame one block type over — so
        :meth:`_refit_authored_blocks` is walked here too.
        """
        try:
            lane = self.scrollable_content_region.width
        except Exception:  # pragma: no cover - detached mid-pass
            return
        if lane <= 0:
            return
        if self._row_width_applied is None:
            # Deriving IS publishing, and the first derivation has nobody to
            # repaint: those rows fit themselves on their own first layout, off
            # this same number, which is the behaviour that already works.
            self._row_width_applied = lane
            return
        if lane == self._row_width_applied:
            return
        self._row_width_applied = lane
        self._repaint_ledger_rows(width=lane)
        self._refit_authored_blocks(lane)

    def _refit_authored_blocks(self, width: int) -> None:
        """Re-fit the non-ledger blocks that author their rows at a width.

        The companion of :meth:`_repaint_ledger_rows`: that walk carries the
        lane into a ledger row's rebuild, and this one reaches the blocks that
        are not ledger rows but are built the same way — a block that wraps or
        truncates its own text bakes the lane into its content, so a lane change
        it is not told about leaves it authoring for a width it no longer has.
        Measured on the base tree in this exact frame, with a wrapping prompt at
        the bottom of a 40-row ledger: the ledger rows were left narrow and so
        was the prompt, and on the head before this walk existed the rows were
        repaired while the prompt stayed wrapped for the 79-cell lane inside a
        126-cell box — prose stopping ~50 cells short of the tool rows directly
        above it, in one viewport, which is the operator's "some lines will be
        full width and some won't" one block type over. ``NoticeBlock`` and the
        working line share the shape (both re-author through ``on_resize``, the
        notification this window drops); ``RichBlock`` does not, and most blocks
        never will — the base :meth:`TranscriptBlock.refit_width` is a no-op, so
        a block with nothing to re-fit costs one attribute lookup.

        Skipped when unmounted, for the reason the ledger walk records: a block
        that is not a child of this container is not on screen to be torn and
        derives on its own first layout, and one being re-parented mid-pass must
        not be re-authored from a stale position.

        Each block is asked for the width it should be fitted to
        (:meth:`TranscriptBlock.authored_width`) rather than handed the lane
        directly, because the lane is only the box of a block that fills its
        row. A block that pins its own box answers with that box: publishing
        the lane to a boot-column notice authored it wider than the box it is
        painted in, and made the walk and the block's own ``Resize`` name two
        different widths for one lane change (R1, review round 2 / Q-R2-1, QA
        round 2). The base answers the lane unchanged, so every other block
        still receives the container's number verbatim.

        Two limits are recorded rather than papered over. The walk is cheap by
        INHERITANCE, not by construction (R3, review round 2): ``ImageBlock``,
        ``ApprovalBlock`` and ``KeyPromptBlock`` re-author on every lane change
        whether or not their own width moved, each for a reason its own
        docstring gives (no cheaper staleness test for a grid or a receipt row),
        so a lane change costs those two builds of one-row blocks and the cost
        is linear in lane changes rather than multiplicative. And the walk sees
        ``self._blocks`` only, so a width-authoring child mounted around
        ``append_block`` — the boot ``welcome`` splash
        (``app.py`` mounts it ``before=0``) — is outside it by construction (R4,
        review round 2, recorded and not measured: the splash re-fits in its own
        ``on_resize``); a second walk over ``children`` would have to answer for
        every non-block widget the container ever holds.
        """
        for block in self._blocks:
            if getattr(block, "LEDGER_ROW", False):
                # Already re-fitted by `_repaint_ledger_rows(width=lane)`, which
                # threads the lane into the row's own rebuild.
                continue
            if block.parent is not self:
                continue
            block.refit_width(block.authored_width(width))

    def _settle_gaps(self, blocks: list[TranscriptBlock]) -> None:
        """Re-decide the gaps a batch changed, touching each boundary once.

        :meth:`_settle_gap` per block cannot do that: it has to assume its
        neighbours are settled already, so it re-applies the gap above AND
        below every block and every boundary in the run is decided twice. A
        batch knows the whole run moved, so one ordered walk from the first new
        block to the end of the ledger reaches the same set of boundaries —
        including the one under the batch — with half the class writes.
        """
        live = [block for block in blocks if block.parent is self]
        if not live:
            return
        for block in live:
            block.invalidate_row_measurements()
        try:
            start = self._blocks.index(live[0])
        except ValueError:
            return
        previous = self._anchor_before(start)
        for offset in range(start, len(self._blocks)):
            block = self._blocks[offset]
            self._apply_gap(previous, block)
            if not block.SPACING_TRANSIENT:
                previous = block

    def _remeasure_empty_state(self) -> None:
        """Re-measure the empty state after the block count in this region changed.

        The empty state budgets its height against the rows its siblings take
        (WelcomeView.get_content_height), and it reads those from their PLACED
        sizes — which the block mounted a line above this does not have yet. So
        the measurement is asked for again once the mount has been laid out;
        without it the splash keeps the height it was measured at when it was
        alone in the region, and overdraws it by the new block's rows.
        """
        view = self._resolve_empty_state()
        if view is not None and view.display:
            # `layout=True`: a measured height is cached per container size, so
            # a plain repaint would redraw the new block into the old count.
            self.call_after_refresh(view.refresh, layout=True)

    def _settle_gap(self, block: TranscriptBlock) -> None:
        """Re-decide ``block``'s gap now that it has been laid out."""
        if block.parent is not self:
            return
        block.invalidate_row_measurements()
        self.refresh_gap_around(block)

    def refresh_gap_around(self, block: TranscriptBlock) -> None:
        """Re-decide the gaps ABOVE and BELOW ``block`` after it changed height.

        ``refresh_gap_after`` alone stopped being enough once notices began
        wrapping: the spacing rule reads the multi-row state of BOTH neighbours,
        so a block that grows from one row to three changes the answer for its
        own gap as well as for its follower's. Looking only downward left a
        wrapped notice flush against whatever it followed.
        """
        try:
            index = self._blocks.index(block)
        except ValueError:
            return
        self._apply_gap(self._anchor_before(index), block)
        self.refresh_gap_after(block)

    @property
    def tool_name_col(self) -> int:
        """Cells the tool ledger gives its name column, shared by every card.

        Grown to the longest name currently on screen, floored at ``NAME_COL`` and
        capped so the column stays a spine. Recomputed on demand and cached until
        the ledger changes, because it is read once per card per repaint.
        """
        if self._name_col_cache is None:
            from local_operator.tui.glyphs import display_name

            longest = 0
            for block in self._blocks:
                # `LEDGER_ROW`, not "has a tool_name": the approval prompt has one
                # too, and a PENDING question was widening the column for every
                # settled row beneath it — for a tool that had not run and might
                # be refused, and the widening survived the refusal.
                if not getattr(block, "LEDGER_ROW", False):
                    continue
                # A call the model is still DICTATING is the same case one state
                # over, and it arrived with the rename fix: the name is
                # model-controlled and arrives in fragments, so a single announced
                # 200-character name took the column to its cap and shifted every
                # settled receipt sixteen cells right — and, exactly as with the
                # refusal, the widening outlived the row when it settled as
                # `never sent`. A row contributes its name once the call it names
                # has actually started.
                if getattr(block, "contributes_name", True) is False:
                    continue
                name = getattr(block, "tool_name", "")
                if isinstance(name, str) and name:
                    longest = max(longest, cell_len(display_name(name)))
            self._name_col_cache = max(
                TOOL_NAME_COL, min(longest, TOOL_NAME_COL_MAX), self._name_col_reserve
            )
            # Deriving IS publishing: this is the width every row paints with
            # from here on, so it is also what a later resync has to compare
            # against. Recorded at the derivation rather than only at a repaint
            # broadcast so a resync can skip the repaint when the column did not
            # move — a fresh ledger's first derivation has nobody to repaint, and
            # a reveal that changes nothing must not walk every row.
            self._name_col_applied = self._name_col_cache
        return self._name_col_cache

    def hold_tail_through_layout(self, hold: bool) -> None:
        """Land a following reader on the tail BEFORE placement, while ``hold``.

        For a resume render, which holds this across the whole render
        (``OperatorApp._hold_tail_through_resume_render``): every layout pass
        keeps a follower on the newest row in the same frame the extent moves, so
        neither the first paint nor the mounts the fill adds afterwards paint a
        frame off the tail. See :meth:`arrange`.
        """
        self._hold_tail_placement = hold

    def reserve_name_col(self, names: Iterable[str]) -> None:
        """Hold the name column at least as wide as ``names`` need, before they mount.

        KEPT although no caller does this today: its one user was the
        viewport-first resume, removed in favour of projecting the whole window at
        once, and this is the widget-level half of any future split (the field
        sits at 0 and costs nothing until someone arms it — F5, review round 1).
        The column is derived from the rows ON SCREEN, so without this a longer
        tool name in a later page widens it after the first paint and every
        ledger row in the viewport shifts sideways: a reflow the reader sees as
        motion, on a frame that was otherwise final.

        The same clamp as the derivation, and a FLOOR rather than an override,
        so rows that genuinely need more still widen it.
        :meth:`release_name_col_reserve` drops it once the rows it stood in for
        are mounted, when the derivation reaches the same number on its own.
        """
        from local_operator.tui.glyphs import display_name

        longest = max(
            (cell_len(display_name(name)) for name in names if isinstance(name, str) and name),
            default=0,
        )
        self._name_col_reserve = max(TOOL_NAME_COL, min(longest, TOOL_NAME_COL_MAX))
        self._resync_name_col()

    def release_name_col_reserve(self) -> None:
        """Drop :meth:`reserve_name_col`'s floor; the rows now speak for themselves."""
        if self._name_col_reserve:
            self._name_col_reserve = 0
            self._resync_name_col()

    def invalidate_name_col(self) -> None:
        """Public entry point: a card's NAME changed, so the column may have.

        A composing row follows the tool name as its fragments arrive, and the
        column is derived from those names — without this the first fragment's
        width outlived it for the rest of the session.
        """
        self._resync_name_col()

    def reveal_block(self, block: TranscriptBlock) -> bool:
        """Scroll ``block``'s top back into view after it grew in place.

        Only the above-the-viewport case is corrected. A row already on screen
        is left alone, and a row BELOW the viewport is the tail anchor's
        business — the reader asked to follow the bottom, and yanking them
        forward would fight that. Returns whether it moved the view.

        The block's TOP does not move when it expands (the height grows
        downward), so the virtual region read here is the same before and
        after the growth that prompted the call.
        """
        if block.parent is not self:
            return False
        top = block.virtual_region.y
        if top >= self.scroll_y - 0.5:
            return False
        # A reader-initiated reveal, not the transcript's own correction: it
        # stops the tail following, exactly as a page-back anchor jump does.
        self._tail_anchor.release()
        with self._tail_anchor.programmatic_scroll():
            self.scroll_to(y=max(0.0, top), animate=False, immediate=True)
        return True

    def show_block(self, block: TranscriptBlock) -> bool:
        """Bring ``block`` into the viewport after a KEYBOARD jump.

        Different contract from :meth:`reveal_block`: that one corrects only the
        row a growth pushed ABOVE the viewport and deliberately leaves a row
        below it to the tail anchor. A navigation gesture is the opposite — the
        reader asked to be taken somewhere, and a target that is not on screen
        is a keystroke with no visible effect. So: already visible, no move; off
        screen either way, scroll its top there and release the tail.
        """
        if block.parent is not self:
            return False
        if self.block_row_on_screen(block, 0) is not None:
            return False
        self._tail_anchor.release()
        with self._tail_anchor.programmatic_scroll():
            self.scroll_to(y=max(0.0, block.virtual_region.y), animate=False, immediate=True)
        return True

    def block_row_on_screen(self, block: TranscriptBlock, row: int) -> int | None:
        """The viewport row ``block``'s content line ``row`` is painted on, or ``None``.

        ``None`` when the block is not a child of this view or that line is
        scrolled out of the viewport -- there is no on-screen position to hold.
        """
        if block.parent is not self:
            return None
        at = block.virtual_region.y + block.styles.gutter.top + row - round(self.scroll_y)
        if 0 <= at < self.scrollable_content_region.height:
            return at
        return None

    def hold_block_row(self, block: TranscriptBlock, row: int, screen_row: int) -> None:
        """Keep ``block``'s line ``row`` on viewport row ``screen_row`` as it grows.

        For a block that grows DOWNWARD from a line the reader is looking at
        (a diff preview's ``… N more`` marker becoming the first new row): the
        rows above it keep their screen rows and the new ones appear exactly
        where the reader asked for them. Like :meth:`reveal_block` it is a
        reader-initiated move, so the tail stops following -- otherwise the
        anchor would hold the BOTTOM and slide the new rows away under them.
        Applied now and again after the growth is laid out.
        """
        if block.parent is not self:
            return
        self._tail_anchor.release()

        def settle() -> None:
            if block.parent is not self:
                return
            top = block.virtual_region.y + block.styles.gutter.top
            with self._tail_anchor.programmatic_scroll():
                self.scroll_to(y=max(0, top + row - screen_row), animate=False, immediate=True)

        settle()
        self.call_after_refresh(settle)

    def refresh_gap_after(self, block: TranscriptBlock) -> None:
        """Re-decide the gap for the first real block below ``block``.

        Called when a block changes height after the fact — a tool card
        expanding from one row to many. Only the immediate neighbour can
        change, so this stays O(1) rather than restyling the transcript.
        """
        try:
            index = self._blocks.index(block)
        except ValueError:
            return
        for following in self._blocks[index + 1 :]:
            if following.SPACING_TRANSIENT:
                continue
            self._apply_gap(block, following)
            return

    def focus_neighbour(self, block: TranscriptBlock, delta: int) -> bool:
        """Focus the nearest focusable block ``delta`` steps from ``block``.

        The keyboard half of the expand affordance. Returns False when there
        is nothing in that direction, which is the caller's cue to fall
        through to the screen's ordinary tab order — walking off the bottom
        of the ledger lands in the composer, which is where a user who just
        finished reading wants to be, and walking off the top lands on the
        transcript itself so the scroll keys take over.

        Skips blocks that cannot take focus (prose, notices) rather than
        stopping at them: what the arrow keys traverse is the list of
        ACTIONABLE rows, and a stop on an inert paragraph would read as the
        key having failed.

        THE ORDER IS THE FOLD LAYER'S when it has one. A fold bar is not a
        source block (it stands over rows rather than being one), so it is not
        in ``self._blocks``; and a row a closed bar hides must never be a stop.
        The layer already derives exactly those two sets — visible rows plus the
        bars over them, in reading order — so it answers first and the ledger
        walk below stays the fallback for every view that has no fold (and for a
        row the layer does not know, e.g. one inside an open receipt bar).
        """
        if self._tool_fold.focus_neighbour(block, delta):
            return True
        try:
            index = self._blocks.index(block)
        except ValueError:
            return False
        step = 1 if delta > 0 else -1
        cursor = index + step
        while 0 <= cursor < len(self._blocks):
            candidate = self._blocks[cursor]
            if candidate.focusable:
                candidate.focus()
                return True
            cursor += step
        return False

    def _anchor_before(self, index: int) -> TranscriptBlock | None:
        """The last block before ``index`` that counts as "what came before".

        Transient blocks are invisible to spacing: the working line sits
        between a tool row and the next one for a second and must not change
        how they relate.

        Indexed backwards rather than over ``reversed(self._blocks[:index])``:
        the slice copies every block before ``index``, and this is called once
        per append, so replaying a long conversation spent its time building
        and throwing away 297 progressively longer lists to look at one element.
        """
        for offset in range(index - 1, -1, -1):
            candidate = self._blocks[offset]
            if not candidate.SPACING_TRANSIENT:
                return candidate
        return None

    def _apply_gap(self, previous: TranscriptBlock | None, block: TranscriptBlock) -> None:
        block.set_class(
            needs_gap_above(
                previous,
                block,
                splash_above=self._empty_state_visible(),
                by_response=self._display_mode == "by-response",
            ),
            GAP_CLASS,
        )

    def reapply_gaps(self) -> None:
        """Re-decide every visible block's gap, in the order the reader sees.

        The append-time rule decides a block against the block above it when it
        arrives, which is right while the order (and the mode) never changes.
        Two changes move that ground under mounted rows: a LAYOUT SWITCH turns
        the By-response step grammar on or off for a whole transcript, and a
        fold BAR mounts (or unmounts) a row the ledger's ``_blocks`` never held.
        Both make a one-shot decision stale for rows nobody re-appended, so both
        call here once instead of trying to reach the affected rows one at a
        time — the walk is O(children) on an operation the reader triggered, not
        a per-frame cost.

        The order is the CHILD order, bars included, because that is what the
        compositor paints: asking ``_blocks`` (which holds source rows only)
        would apply the gap for a bar's neighbour to the row the bar stands
        OVER, and the reader would see a blank line under a bar that the
        transcript believes it did not draw.
        """
        previous: TranscriptBlock | None = None
        for child in self.children:
            if not isinstance(child, TranscriptBlock):
                continue
            if not child.display:
                continue
            self._apply_gap(previous, child)
            previous = child

    def _resolve_empty_state(self) -> Widget | None:
        """The empty-state view above the blocks, or None. Cached.

        Identified by what it is NOT — every other child of this container is a
        transcript block — rather than by importing the view, which imports this
        module for its notice glyphs. It is also the more honest predicate: what
        spacing needs to know is whether something is drawn above the first block,
        not which widget that something happens to be.

        The scan is O(children) and its callers are not: `_apply_gap` asks 912
        times across one 396-message replay, which was a quarter of a million
        `isinstance` checks to re-find one widget that never moves. So the
        answer is kept, and re-taken only when the number of NON-block children
        changes — which is the only event that can invalidate it, and is O(1) to
        notice. A block removed but not yet pruned makes that count read high
        for a frame and costs one redundant scan, never a wrong answer.
        """
        extras = len(self.children) - len(self._blocks)
        if extras != self._empty_state_extras:
            self._empty_state_extras = extras
            self._empty_state = next(
                (
                    child
                    for child in self.children
                    if not isinstance(child, TranscriptBlock)
                    # The jump chip is chrome, not the splash. Without this it
                    # becomes the "empty state" the moment the welcome view is
                    # gone, and the adaptive gap starts reserving a splash row
                    # above the first block of a cleared conversation.
                    and not isinstance(child, JumpToLatestChip)
                ),
                None,
            )
        return self._empty_state

    def _empty_state_visible(self) -> bool:
        """True when the empty-state view is showing above the blocks."""
        view = self._resolve_empty_state()
        return view is not None and view.display

    def remove_block(self, block: TranscriptBlock) -> None:
        """Remove one block (used to lift the boot hint, D9)."""
        if block not in self._blocks:
            return
        index = self._blocks.index(block)
        self._blocks.remove(block)
        # A pin naming a block that is gone would send every later append to a
        # widget the container no longer holds.
        if self._tail is block:
            self._tail = None
        block.remove()
        # The name column is derived FROM the blocks, so removing one can only
        # make it too wide — but it is the rows LEFT BEHIND that have to hear
        # about it. Dropping the cache alone let them keep the wide offset until
        # something else repainted them.
        if getattr(block, "LEDGER_ROW", False):
            self._resync_name_col()
        # Whatever fell into the removed block's place now has a different
        # neighbour above it — most visibly the very first block, which must
        # never carry a gap once the boot hint is lifted off the top.
        for offset in range(index, len(self._blocks)):
            following = self._blocks[offset]
            if following.SPACING_TRANSIENT:
                continue
            self._apply_gap(self._anchor_before(offset), following)
            break
        # A removed row is a changed source: the fold drops any bar that stood
        # over it and re-derives the turns around the hole.
        self._tool_fold.invalidate()

    def replace_block(self, old: TranscriptBlock, new: TranscriptBlock) -> bool:
        """Swap one mounted block for its successor AT THE SAME POSITION.

        The provenance-upgrade seam (review round 3, R3-2): a row a later,
        richer replay teaches the page was a hub delivery is the SAME delivery,
        not a second one, so the receipt takes the old row's seat instead of
        mounting beside it. Position IS source order here — the new block
        returns to ``old``'s index — and the quiet-group fold is offered the
        newcomer exactly as an append would offer it, so a receipt landing
        between receipts can still join the run.

        Returns whether the swap happened; ``False`` means ``old`` was not
        mounted, and the caller decides what to do about that.
        """
        if old not in self._blocks:
            return False
        index = self._blocks.index(old)
        self.remove_block(old)
        next_block = self._blocks[index] if index < len(self._blocks) else None
        self._apply_gap(self._anchor_before(index), new)
        self._blocks.insert(index, new)
        if hasattr(new, "tool_name"):
            self._widen_name_col(new)
        # A held batch mounts in append order; this block belongs BEFORE some
        # of the held rows in general (the seat may sit mid-transcript), and
        # the mount seam has no positional-hold arm — so flush and mount it
        # against its real neighbour, the same shape `append_block` uses for a
        # block that has to go before a specific widget.
        if self._pending_mounts is not None:
            pending, self._pending_mounts = self._pending_mounts, []
            self._mount_batch(pending)
        self.mount(new, before=next_block if next_block in self._blocks else None)
        self.call_after_refresh(self._settle_gap, new)
        self._remeasure_empty_state()
        # An ordered source change, not an append (review round 4, R4-1):
        # the fold re-plans the affected stretch instead of being offered the
        # newcomer as a tail row, which could never undo a boundary the old
        # row caused.
        self._quiet_groups.reconcile_source_change(new)
        self._tool_fold.invalidate()
        return True

    def blocks(self) -> list[TranscriptBlock]:
        """Blocks in append order (live and finalized)."""
        return list(self._blocks)

    def note_verification_marker(self, key: str, *, started_at: float | None = None) -> None:
        """Record a completion-gate injection that just landed in this view.

        ``key`` is the injected row's own id (the segment's stable name).
        ``started_at`` is the epoch second that row was written — its persisted
        transcript time on a replay, the moment it was announced live — and is
        what the verify clock counts from. The marker anchors on the block the
        prompt followed — the answer — because the injected row itself is never
        painted. The careful walk skips the pinned working line (it sits at the
        bottom, not where the prompt arrived) and the spacing transients, so the
        anchor is the last row a reader actually saw.

        Idempotent per ``key``: a reconnect that replays the same injection must
        not stack two segments into one turn.
        """
        if any(existing == key for existing, _, _ in self._verification_marks):
            return
        after: TranscriptBlock | None = None
        for block in reversed(self._blocks):
            if block is self._tail or getattr(block, "SPACING_TRANSIENT", False):
                continue
            after = block
            break
        self._verification_marks.append((key, after, started_at))
        # The outline (and every bar cut from it) is derived, so a new marker
        # is a source change like any other.
        self._tool_fold.invalidate()

    def verification_marks(self) -> tuple[tuple[str, TranscriptBlock | None, float | None], ...]:
        """The completion-gate markers in arrival order (see above)."""
        return tuple(self._verification_marks)

    def note_verification_times(self, times: Mapping[str, float]) -> None:
        """Record persisted row stamps (message id -> epoch second) the clock reads.

        Merged rather than replaced: a live turn stamps each row as it settles,
        a replay hands over the transcript's own join for the whole window.
        """
        if not times:
            return
        changed = False
        for key, value in times.items():
            if not key or not isinstance(value, (int, float)):
                continue
            if self._verification_times.get(key) == float(value):
                continue
            self._verification_times[key] = float(value)
            changed = True
        if changed:
            self._tool_fold.invalidate()

    def verification_times(self) -> dict[str, float]:
        """The persisted row stamps this view holds (see above)."""
        return dict(self._verification_times)

    def conversation_started(self) -> bool:
        """Has this transcript any content that ENDS the empty state?

        The question ``bool(view.blocks())`` looks like it answers and does not:
        a transcript can hold blocks and still be an unstarted conversation,
        because an infrastructure notice is appended with ``ends_empty_state``
        False precisely so it lands UNDER the splash. See
        :func:`conversation_started` for why the two are different questions.
        """
        return conversation_started(self._blocks)

    def pinned_tail(self) -> TranscriptBlock | None:
        """The block held last by :meth:`pin_tail`, if a turn is in flight.

        Exposed because "the last block" and "the last block a caller appended"
        are different questions while a working line is pinned: every mid-turn
        append is inserted BEFORE the pin, so a caller inspecting the ledger's
        tail has to know which occupant to skip. Reading ``blocks()[-1]``
        without it silently answers about the working line instead (see
        ``on_model_query_opened``'s dedupe guard).
        """
        return self._tail

    # -- the quiet-group fold (design §5, slice S5) --------------------------

    def note_fold_change(self, block: TranscriptBlock) -> None:
        """Tell the tool fold that a mounted row's FACTS moved.

        Called from :meth:`TranscriptBlock.finalize`, i.e. wherever a row
        becomes durable — the one funnel every settle path already runs through.
        Not called per repaint: a card's 1 Hz clock repaints its own row, and the
        fold's live bar rides its own clock for the same second, so a per-tick
        re-derive would be the same number paid twice.
        """
        self._tool_fold.invalidate()

    def note_quiet_append(self, block: TranscriptBlock) -> None:
        """Feed one mounted append to the quiet-group fold.

        Called from :meth:`append_block` for every block this view mounts, so
        every path that grows a transcript is folded — live events, replay
        passes, forwarded pages — except the collected-page seam, which folds
        its own off-screen run (see :meth:`fold_quiet_group_page`). Transient
        rows (the working line, the reasoning tail) are skipped by the tracker
        itself: they appear and vanish within a turn and must neither split a
        group nor anchor one.
        """
        self._quiet_groups.note_append(block)
        self._tool_fold.invalidate()

    def restate_quiet_member(self, block: TranscriptBlock) -> None:
        """Refresh corrected receipt facts without appending a second member."""
        self._quiet_groups.restate_member(block)
        # A member's facts moved (a corrected receipt, a settled call): the bar
        # above it may be counting them.
        self._tool_fold.invalidate()

    def note_quiet_source_part(self, block: TranscriptBlock) -> None:
        """Tell the fold about a source row INSERTED at its original seat.

        Seating a row mid-transcript (`_insert_after`) is an ORDERED SOURCE
        change, not a tail append: `insert_blocks` alone leaves the row out of
        its owner bar's membership, so a collapsed bar hides the receipt while
        its picture stays on screen (review round 6, R6-1 / QA Q-R7-1). The row
        is re-planned through the same reconciliation the replacement path
        uses, which keeps the seat, the open/latch state and the original owner.
        """
        self._quiet_groups.reconcile_source_change(block)
        # An ordered source change: the row's seat moved, so every derived span
        # that touches it may have changed shape.
        self._tool_fold.invalidate()

    def set_quiet_head_cut(self, cut: bool) -> None:
        """State whether this view's head may continue beyond its first row.

        The caller's verdict for a windowed view (a resume whose older rows
        are deferred): a span beginning at index zero then states a MINIMUM
        ("at least N") instead of an exact count. The app sets it once per
        projection pass — already to the pass's own post-pass verdict (see
        ``OperatorApp._quiet_head_cut_for``) — and ``reset`` clears it with
        the view.
        """
        self._quiet_groups.set_head_cut(cut)

    def fold_quiet_group_page(
        self,
        blocks: Sequence[TranscriptBlock],
        at_index: int,
        *,
        head_cut: bool = False,
    ) -> list[TranscriptBlock]:
        """Fold a not-yet-mounted page about to be inserted at ``at_index``.

        A backward page is built off-screen (the ``_block_sink`` seam) and
        inserted positionally, so its fold has to happen BEFORE the mount:
        this returns the page's list with each whole group's bar spliced in
        front of its members, and hands the members to the bar (their
        ``display`` is switched off there, which the mount then honours). The
        returned list is what the caller mounts — nothing else is touched.
        """
        prev_index = self._quiet_neighbour_index(at_index - 1, -1)
        prev_block = self._blocks[prev_index] if prev_index is not None else None
        above = self._quiet_neighbour_index(prev_index - 1, -1) if prev_index is not None else None
        # The complete pair for the kept row ABOVE the page's top edge: its
        # family decides whether the edge row itself continues a run, and the
        # decision table needs the family AND the coordinate (Q-R10-1).
        prev_kind, prev_owner = self._quiet_edge_context(above)
        # The page is a source change at ``at_index``: the tool fold cannot see
        # these rows until they mount, and the derive it schedules runs after
        # that mount (see `ToolFoldLayer.invalidate`).
        self._tool_fold.invalidate()
        return fold_quiet_group_list(
            blocks,
            prev_block=prev_block,
            prev_kind=prev_kind,
            prev_owner=prev_owner,
            next_block=self._quiet_neighbour(at_index, +1),
            head_cut=head_cut,
            fold_width=self.scrollable_content_region.width,
        )

    def _quiet_edge_context(self, index: int | None) -> tuple[str | None, tuple[str, int] | None]:
        """The (family, owner) a boundary predicate needs for the row at
        ``index`` — derived in SOURCE context, through the one record walk.

        Callers hand the pair to :func:`_quiet_fold_boundary` for the row
        BELOW ``index``: with both coordinates known the predicate gates the
        interior reading on the predecessor FAMILY as well as its owner, and
        a picture predecessor is interior only if the chain behind it says so
        (review round 9, Q-R10-1). ``inside`` is never guessed from matching
        ownership alone: the walk back over pictures — the only
        context-sensitive kind — stops at the nearest non-transient row whose
        own kind is context-free and derives the slice from there, so the
        slice's first record is faithful and the chain flows forward
        unchanged. Unknown edges (the window top, nothing but pictures above,
        a view-owned bar) return unknowns and leave the predicate's
        conservative reading in charge.
        """
        from local_operator.tui.widgets.image_block import ImageBlock
        from local_operator.tui.widgets.image_grid_block import ImageGridBlock

        if index is None:
            return None, None
        start = index
        while start >= 0:
            block = self._blocks[start]
            if getattr(block, "SPACING_TRANSIENT", False) or isinstance(
                block, (ImageBlock, ImageGridBlock)
            ):
                start -= 1
                continue
            break
        if start < 0 or isinstance(self._blocks[start], QuietGroupBlock):
            return None, None
        slice_blocks = [
            block
            for block in self._blocks[start : index + 1]
            if not getattr(block, "SPACING_TRANSIENT", False)
        ]
        records = _records_of_blocks(slice_blocks)
        if not records:
            return None, None
        return records[-1].kind, _source_owner_of(slice_blocks[-1])

    def _quiet_neighbour_index(self, index: int, step: int) -> int | None:
        """The index of the nearest non-transient block at or after ``index``,
        walking in ``step``'s direction, or ``None`` past the end.

        Split out from :meth:`_quiet_neighbour` because a boundary check has
        to look at TWO neighbours at once — the edge row and the row above it,
        whose source owner is the chain context that decides whether the edge
        row continues a run (review round 8, R8-2).
        """
        candidate = index
        while 0 <= candidate < len(self._blocks):
            if not self._blocks[candidate].SPACING_TRANSIENT:
                return candidate
            candidate += step
        return None

    def _quiet_neighbour(self, index: int, step: int) -> TranscriptBlock | None:
        """The nearest non-transient block at or after ``index``, walking in
        ``step``'s direction — the boundary a fold reads across a run's edge.
        Transients are invisible to spacing (:meth:`_anchor_before`), so they
        are invisible to a span's boundary too.
        """
        found = self._quiet_neighbour_index(index, step)
        return self._blocks[found] if found is not None else None

    def clear_blocks(self) -> None:
        """Remove every block (the ``/clear`` command)."""
        self.work_view_generation += 1
        for block in self._blocks:
            block.remove()
        self._blocks.clear()
        self._name_col_reserve = 0
        self._hold_tail_placement = False
        # Every derived measurement goes with them. The name column is computed
        # FROM the blocks, so a stale one made the next ledger inherit the width
        # of a transcript the user just cleared — re-deriving here publishes the
        # floor of the empty ledger instead of leaving the answer to whichever
        # row paints next. The pin goes too — the block it named was just
        # removed, and the hook below is where a live turn's working line is
        # mounted again.
        self._resync_name_col()
        self._tail = None
        # The quiet-group fold's tail state is derived from the blocks, so it
        # goes with them: a bar (or a trailing receipt) the tracker still
        # remembered would fold the next append onto widgets that no longer
        # exist.
        self._quiet_groups.reset()
        # The fold's bars stand over these rows and its open state is keyed by
        # their ids; a cleared transcript resets both (a resumed session starts
        # folded the way a fresh one does).
        self._tool_fold.reset()
        # The markers name blocks that were just removed: they go with them,
        # and so do the row stamps they were timed against.
        self._verification_marks.clear()
        self._verification_times.clear()
        # An insert settling into the transcript that just went away has no
        # reader to hold. `_reanchor_insert` would notice the anchor is
        # unparented and drop it anyway, but clearing at the source keeps the
        # invariant local to the thing that broke it.
        self._insert_anchor = None
        # A cleared transcript IS at its own end, so the anchor re-arms: the
        # next turn streams into a reader who is, by construction, at the
        # bottom of an empty column. Nothing is below an empty column, so the
        # jump chip retires with the rows it was offering.
        self._tail_anchor.acquire()
        self._unseen_below = False
        self._sync_jump_chip()
        # IMMEDIATE and inside the programmatic guard. A bare
        # `scroll_home(animate=False)` is DEFERRED to after the next refresh, so
        # it lands outside any guard, and `watch_scroll_y` read it as the READER
        # leaving the bottom — releasing the anchor this method just acquired.
        # On an in-app `/resume` that is the frame the incoming conversation's
        # first rows arrive in: two frames painted at scroll 0 with the head
        # notice on screen, a whole screenful off the tail, until the backfill's
        # anchored insert re-acquired it (design round 1, D1: 22 ms on this
        # branch, the same class main paints for 26 ms).
        with self._tail_anchor.programmatic_scroll():
            self.scroll_to(y=0, animate=False, immediate=True, force=True)
        if self._on_clear is not None:
            self._on_clear()

    def is_near_bottom(self) -> bool:
        """True when the viewport sits within :data:`TAIL_TOLERANCE_ROWS` of the end.

        Measured against ``max_scroll_y``, which is Textual's own answer for
        "the furthest this can scroll" and already nets off the horizontal
        scrollbar and the container's padding. Deriving it here from
        ``virtual_size - size`` instead — which is what this did — ignored both,
        and the transcript now carries a bottom padding row, so a
        locally-computed extent reads as one row short of an end the reader is
        sitting exactly on.
        """
        cap = self.max_scroll_y
        if cap <= 0:
            return True
        return self.scroll_offset.y >= cap - TAIL_TOLERANCE_ROWS

    @property
    def is_following_tail(self) -> bool:
        """Whether growth currently carries the viewport with it."""
        return self._tail_anchor.following

    def set_navigation_visible(self, visible: bool) -> None:
        for block in self._blocks:
            block.set_navigation_visible(visible)

    def arm_navigation_anchor(self, anchor_id: str, part: int, offset: int) -> None:
        """Queue a saved position to be taken in the pass that gives it geometry.

        WHY THIS IS NOT :meth:`restore_navigation_anchor`. That call places the
        viewport with arithmetic over ``block.region``, and a block that has
        never been laid out has a ZERO region — the arithmetic degenerates to a
        clamp at scroll 0, the top of the conversation, which is both the wrong
        end and a frame the reader sees (QA round 2, Q8). Nor is
        ``_size_updated`` the place for it: that runs after the reflow has
        already placed the rows, so the offset it corrects has been painted.

        ``arrange`` is the seam instead — the same one the insertion anchor uses
        — because the compositor reads ``scroll_offset`` immediately after it
        returns. A caller that knows it is revealing rows with no geometry yet (a
        ``display_only`` source, whose prepare skips the layout wait) arms the
        position here, and the reveal's first frame is already at it.

        The tail anchor is released here as well as parked: a queued position and
        a follower are two answers to the same question, and a pending anchor
        that left ``following`` armed would be dragged back to the tail by the
        next extent change (measured before this released it: the reveal landed
        at the saved position and then walked to the end).
        """
        self._pending_anchor = (anchor_id, part, offset)
        self._hold_tail_placement = False
        self._tail_anchor.release()

    def _place_pending_anchor(self, result: DockArrangeResult) -> None:
        """Take the queued position, or keep it for the next pass.

        Bounded by the FRESH content extent (``result.total_region``), exactly as
        the insertion anchor below is: ``max_scroll_y`` is stale until
        ``_size_updated`` runs, so clamping to it would refuse a destination the
        reader is entitled to.
        """
        pending = self._pending_anchor
        if pending is None:
            return
        anchor_id, part, offset = pending
        block = next(
            (
                candidate
                for candidate in self._blocks
                if candidate.navigation_anchor_id == anchor_id
                and candidate.navigation_anchor_part == part
            ),
            None,
        )
        if block is None:
            block = next(
                (
                    candidate
                    for candidate in self._blocks
                    if candidate.navigation_anchor_id == anchor_id
                ),
                None,
            )
        if block is None:
            self._pending_anchor = None
            return
        placement = next((entry for entry in result.placements if entry.widget is block), None)
        height = placement.region.height if placement is not None else block.region.height
        if height <= 0:
            # Not this pass: the block is in the container but has not been given
            # rows yet. Keeping it is not a wait for a frame — `arrange` runs
            # before placement, so the next pass carries it — and a queued
            # position must survive a pass that cannot honour it rather than
            # being silently dropped.
            return
        self._pending_anchor = None
        y = (placement.region.y if placement is not None else block.region.y) + min(
            offset, max(0, height - 1)
        )
        target = min(max(0.0, float(y)), max(0, result.total_region.bottom - self.size.height))
        if abs(target - self.scroll_y) >= 0.5:
            self.set_reactive(Widget.scroll_y, target)
            self.set_reactive(cast(Reactive[float], Widget.scroll_target_y), target)
            self.vertical_scrollbar.set_reactive(ScrollBar.position, target)

    def restore_navigation_anchor(
        self, anchor_id: str, part: int, offset: int, *, only_when_measured: bool = False
    ) -> bool:
        """Restore the same message, not a stale screen-row offset after resize.

        ``only_when_measured`` makes the call REFUSE rather than guess, and the
        commit is the caller that needs it. An unmeasured block's region is a
        zero ``Region``, so the arithmetic below degenerates to
        ``scroll_y - content_region.y``: a clamp to the TOP of the conversation.
        For a view being revealed that is a frame at the wrong end — the reader
        of a mid-conversation source sees the first message, and
        ``restore_revealed_anchor`` then walks the viewport forward onto the
        anchor, which is two painted states with the wrong one first. The caller
        that knows its geometry is not final yet (``display_only`` first visits
        skip the prepare-time layout) asks for the refusal and leaves the
        placement to the net.
        """
        anchor = next(
            (
                block
                for block in self._blocks
                if block.navigation_anchor_id == anchor_id and block.navigation_anchor_part == part
            ),
            None,
        )
        if anchor is None:
            anchor = next(
                (block for block in self._blocks if block.navigation_anchor_id == anchor_id), None
            )
        if anchor is None:
            return False
        if only_when_measured and anchor.region.height <= 0:
            return False
        self._tail_anchor.release()
        y = (
            self.scroll_y
            + anchor.region.y
            - self.content_region.y
            + min(offset, max(0, anchor.region.height - 1))
        )
        with self._tail_anchor.programmatic_scroll():
            # Disabled means no user input, not no restoration: staged views
            # are non-interactive while their canonical anchor is laid out.
            self.scroll_to(y=max(0, y), animate=False, immediate=True, force=True)
        # Placed on measured geometry means the queued position has been
        # superseded by the same position: leaving it armed would place it again
        # on the next arrange — harmless while the two agree, wrong the moment
        # the reader moves on.
        self._pending_anchor = None
        return True

    def follow_tail(self) -> None:
        """Go to the end and stay there — the caller is asking for the tail.

        The deliberate re-acquire, for the places that mean "land the reader on
        the newest thing": a replayed session opening on its latest turn, the
        aside closing and handing the conversation back. They used to post a
        one-shot ``call_after_refresh(scroll_end)``, which pinned the frame it
        ran in and then drifted off the end of everything that arrived after.

        Re-acquiring also retires the jump chip: the reader is being taken to
        the newest row, so nothing below them can be "unseen".
        """
        self._unseen_below = False
        self._sync_jump_chip()
        self._tail_anchor.acquire()
        # The deferred scroll carries the release revision it was asked under,
        # like ``_land_on_tail``: a reader who scrolls away between this call
        # and the refresh has made a newer choice, and landing the tail then
        # would also hand the anchor back (the deferred resync reads "near the
        # bottom" and re-acquires it), undoing their release for good.
        self.call_after_refresh(
            self._scroll_to_tail_unless_released, self._tail_anchor.release_revision
        )

    def _scroll_to_tail_unless_released(self, release_revision: int) -> None:
        if release_revision != self._tail_anchor.release_revision:
            return
        self._scroll_to_tail()

    def scroll_rows(self, delta: int) -> None:
        """Move the viewport ``delta`` rows as an explicit READER gesture.

        One upward step from the very end must MOVE. ``TAIL_TOLERANCE_ROWS``
        exists so a reader who stops a row or two short of the end still counts
        as at the bottom (no chip, growth still follows), which means a 2-row
        step up from the tail lands inside the tolerance, the deferred resync
        re-acquires the anchor, and the next layout pass pulls the frame home —
        measured: the offset never left ``max_scroll_y``. So an upward gesture
        that would land within the tolerance is carried one row clear of it,
        the smallest landing that keeps the press visibly a scroll. Anywhere
        farther up the target is used unchanged.
        """
        self.note_user_scroll(upward=delta < 0)
        target = int(self.scroll_y) + delta
        if delta < 0 and self.scroll_y > self.max_scroll_y - TAIL_TOLERANCE_ROWS:
            target = min(target, max(0, self.max_scroll_y - TAIL_TOLERANCE_ROWS - 1))
        self.scroll_to(y=max(0, min(target, self.max_scroll_y)), animate=False)

    def _mount_jump_chip(self) -> None:
        """Mount the chip on first use, already wearing the state it must show.

        NOT at transcript mount: a child mounted from `on_mount` re-runs this
        container's layout on the frame the sidebar switch gate captures its
        evidence map from, and the gate then refuses that stale map until its
        15 s timer (measured on #4440 — an inert hidden `Static` in this hook
        reproduces it, and the same chip with no child at all does not). The
        chip exists to answer output the reader has not seen; until there is
        such output there is nothing to mount.

        `mount` lands the child a pump turn later, so `is_mounted` is still
        False when it returns and `_sync_jump_chip` would defer again. The
        visibility and placement are therefore written here, before the tree
        grows the child.
        """
        chip = self._jump_chip
        if chip is None or chip.is_mounted or not self.is_mounted:
            return
        chip.display = bool(self._unseen_below and not self._tail_anchor.following)
        self._jump_chip_offset = -1
        if chip.display:
            self._jump_chip_layout(chip)
        self.mount(chip)

    def _sync_jump_chip(self) -> None:
        """Bring the chip's visibility, label and offset in line with the state.

        THE one writer. `follow_tail`, `watch_scroll_y`'s re-decide, `clear_blocks`
        and the extent watch all call it, so the three facts — whether it shows,
        which label fits, and where it docks — cannot be updated by one route
        and missed by another.

        The offset is arithmetic on the label we just painted (`cell_len`)
        rather than the chip's laid-out width: this runs inside `_size_updated`,
        and reading a child's geometry there would answer about the PREVIOUS
        frame — the class of stale measurement this transcript's own comments
        warn about. `width: auto` on a borderless one-row Static is exactly its
        label plus the declared padding, so the arithmetic is the same answer.
        """
        chip = self._jump_chip
        if chip is None:
            return
        visible = self._unseen_below and not self._tail_anchor.following
        if not chip.is_mounted:
            # Mounted on FIRST USE, never at transcript mount — see
            # `_mount_jump_chip` for the measured gate failure that motivated it.
            if visible:
                self.call_after_refresh(self._mount_jump_chip)
            return
        if chip.display != visible:
            chip.display = visible
        if not visible:
            return
        self._jump_chip_layout(chip)

    def _jump_chip_layout(self, chip: JumpToLatestChip) -> None:
        """Apply the fitting label and right margin; the one placement write."""
        width = self.scrollable_content_region.width
        label = chip.apply_label(width)
        plate = cell_len(label) + 2 * JUMP_CHIP_PAD_CELLS
        offset = max(0, width - plate - JUMP_CHIP_RIGHT_MARGIN)
        if offset != self._jump_chip_offset:
            self._jump_chip_offset = offset
            chip.styles.offset = (offset, 0)

    def note_user_scroll(self, *, continuous: bool = False, upward: bool = True) -> None:
        """A person moved the viewport: release, then re-decide where they land.

        Public because a scroll gesture does not always arrive as an event on
        this widget — the subagent page's ↑↓ hint buttons page the body from
        outside it, and a click on an affordance is as much a user scroll as
        the wheel is.

        ``continuous`` retains the free-running/discrete distinction for
        consumers such as the subagent view. ``upward`` supplies actual input
        direction: even a notch clamped at zero can request older history,
        whereas a downward notch and a passive layout correction cannot.
        """
        self._tail_anchor.note_user_scroll()
        # After the refresh, not now: the scroll this call is reporting has not
        # been applied yet, so "where did they land" has no answer until the
        # frame settles. This pass exists for the gesture that moves NOTHING —
        # a wheel notch DOWN while already at the tail, which must hand the
        # anchor straight back rather than leaving it released forever.
        self.call_after_refresh(self._resync_tail_anchor)
        self._report_scroll_input(upward, continuous=continuous)

    def _report_scroll_input(self, upward: bool | None, *, continuous: bool = False) -> None:
        """Tell the app which DIRECTION a person just asked for.

        Split out of :meth:`note_user_scroll` because the two halves of that
        method answer different questions, and one gesture needs only this one.
        `note_user_scroll` says "a person moved the viewport: release the tail
        anchor and re-decide where they landed". ``end`` is not that gesture —
        it is an explicit REQUEST for the tail, which :meth:`follow_tail`
        acquires outright — yet it is still the most explicit downward input
        there is and must retire any older upward demand.

        Routing ``end`` through the full `note_user_scroll` is what regressed
        tail-following (UX round 2, U2): the deferred `_resync_tail_anchor` ran
        BETWEEN `follow_tail`'s acquire and its deferred `_scroll_to_tail`,
        measured `is_near_bottom()` at an offset the reader had not been moved
        to yet, and un-acquired the anchor the same keypress had just taken —
        so the next reply landed off screen and was never seen.
        """
        if self._on_user_scroll is not None:
            # Positional provenance preserves the hook's existing variadic
            # contract for other transcript consumers. True/False is actual
            # directional input; None is only an offset observation.
            self._on_user_scroll(upward, continuous=continuous)

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Re-decide following from every offset the viewport actually rests at.

        The companion to :meth:`note_user_scroll`, and the half that copes with
        MOTION: key scrolling animates, so the frame after the keypress still
        shows the reader at the bottom and a single deferred check re-acquires
        an anchor they had just released. Watching the offset settles that —
        every intermediate frame is asked the same question, so the answer is
        the one from where they stopped.

        Reading the offset here is not "inferring the user scrolled from the
        offset changing", which is the trap this design avoids: a follow-scroll
        runs inside the programmatic guard and is skipped outright.
        """
        super().watch_scroll_y(old_value, new_value)
        if not self._tail_anchor.programmatic:
            if self._insert_anchor is not None:
                block, gap = self._insert_anchor
                # New user travel changes the transaction's reading position.
                # Internal compensation uses set_reactive/programmatic_scroll
                # and never comes through this observation path.
                self._insert_anchor = (block, gap - (new_value - old_value))
            self._tail_anchor.resync(at_end=self.is_near_bottom())
            # Coming to rest at the end — by wheel, key, scrollbar drag or a
            # caller's explicit follow — retires the chip, whatever brought
            # them there. When the reader stops short, the chip stays up for
            # output they have still not seen.
            if self._tail_anchor.following:
                self._unseen_below = False
            self._sync_jump_chip()
            # The page-back trigger rides the same watch, scheduled for after
            # the refresh rather than answered here. `note_user_scroll` fires
            # at gesture START, before an animated scroll has moved anything,
            # so a check scheduled only from there can never see the landing;
            # the watch supplies it. This fires once per animation frame, and
            # that is fine BY DESIGN: the deferred check reads the viewport
            # only when it is at rest (animation finished, no pending target,
            # gate open — see `OperatorApp._check_resume_page`), so the many
            # firings of one animated gesture collapse into ONE page (M1/U1).
            if self._on_user_scroll is not None:
                # Observation can complete motion already requested by input,
                # but must never arm demand by itself (including layout clamps).
                self._on_user_scroll(None, continuous=True)

    def _resync_tail_anchor(self) -> None:
        # Not while the viewport is still travelling: an animated page-up is
        # measured mid-flight, still within the tolerance of the bottom it just
        # left. `watch_scroll_y` is watching that journey and will answer from
        # where it ends.
        if self.app.animator.is_being_animated(self, "scroll_y"):
            return
        self._tail_anchor.resync(at_end=self.is_near_bottom())

    def _scroll_to_tail(self) -> None:
        """Put the viewport on the end of the CONTENT, as measured right now.

        ``immediate=True`` because every caller has already waited for the
        extent to be recomputed; ``scroll_end``'s own deferral would re-measure
        a frame later and, under a burst of deltas, land permanently one flush
        short of the tail.
        """
        if self.max_scroll_y <= 0:
            # NO MEASURED EXTENT, NO TAIL. `scroll_to(y=0)` here is the TOP of the
            # conversation, and a queued call arrives before a batch has authored
            # any heights — which is how a reveal painted the top of the
            # transcript for a frame (QA round 2, Q8, state-104ms). There is
            # nothing to land on yet; an armed follower is landed by
            # `_size_updated`, the one place the extent is documented as fresh.
            return
        with self._tail_anchor.programmatic_scroll():
            self.scroll_to(y=self.max_scroll_y, animate=False, immediate=True, force=True)

    def arrange(self, size: Size, optimal: bool = False) -> DockArrangeResult:
        """Apply the insertion anchor before the compositor places child rows.

        `_size_updated` runs AFTER reflow calculated screen coordinates. An
        immediate scroll there still paints one displaced frame, then corrects
        it on the next reflow. Fresh placements here already include authored
        heights/gaps, and the compositor reads scroll_offset immediately after
        arrange returns. This is the same pre-placement seam Textual uses for
        its own anchored container; no second layout or historical-height
        estimate is needed.
        """
        result = super().arrange(size, optimal)
        if self._pending_anchor is not None:
            # FIRST, and before the follower's own branch below: a queued saved
            # position is a destination the reader chose, while both other
            # branches here move the viewport to the END of the content.
            self._place_pending_anchor(result)
        if (
            self._hold_tail_placement
            and self._tail_anchor.following
            and not self.app.animator.is_being_animated(self, "scroll_y")
        ):
            # THE FOLLOWER'S HALF of the same pre-placement, while a caller has
            # asked for it (:meth:`hold_tail_through_layout`). `_size_updated`'s
            # tail scroll runs after this reflow has placed the rows, so an
            # extent change under a follower paints ONE frame at the old offset
            # first: a resume's first paint showed the TOP of the frame it had
            # just mounted (scroll 0 against a 149-row extent) before jumping to
            # the tail, and the backfill page inserted above the viewport slid
            # the content for a frame before snapping back. Landing the tail
            # HERE is the destination `_size_updated` reaches, one frame earlier.
            #
            # Opt-in rather than for every follower: a sidebar switch restores a
            # saved anchor while `following` is still armed, and a rule that
            # re-landed the tail on every arrange undid that restore
            # (`test_sidebar_anchor_reassert`).
            #
            # Same bound as the anchored branch below: the fresh content extent,
            # because `max_scroll_y` is stale until `_size_updated`.
            target = max(0, result.total_region.bottom - size.height)
            if abs(target - self.scroll_y) >= 0.5:
                self.set_reactive(Widget.scroll_y, target)
                self.set_reactive(cast(Reactive[float], Widget.scroll_target_y), target)
                self.vertical_scrollbar.set_reactive(ScrollBar.position, target)
            return result
        held = self._insert_anchor
        if held is not None and not self._tail_anchor.following:
            block, gap = held
            for placement in result.placements:
                if placement.widget is block:
                    target = max(0.0, placement.region.y - gap)
                    # The previous max_scroll_y is stale until _size_updated.
                    # Bypass that old clamp exactly as Textual's native anchor
                    # does; the fresh content extent bounds the destination.
                    target = min(target, max(0, result.total_region.bottom - size.height))
                    if abs(target - self.scroll_y) >= 0.5 and self.app.animator.is_being_animated(
                        self, "scroll_y"
                    ):
                        # A newer key gesture can start during insertion. Its
                        # animation holds old absolute endpoints; finish its
                        # remaining requested travel in the new coordinates
                        # instead of letting the next tick undo compensation.
                        remaining = self.scroll_target_y - self.scroll_y
                        target = min(
                            max(0.0, target + remaining),
                            max(0, result.total_region.bottom - size.height),
                        )
                        self._insert_anchor = (block, placement.region.y - target)
                        self.app.animator.force_stop_animation(self, "scroll_y")
                    elif self.app.animator.is_being_animated(self, "scroll_y"):
                        # No geometry compensation is needed on this frame.
                        # Do not overwrite a newer animation's destination with
                        # its intermediate offset: it would finish at y=0 with
                        # target_y still midway, keeping page demand unsettled
                        # forever despite the animation having completed.
                        break
                    self.set_reactive(Widget.scroll_y, target)
                    self.set_reactive(cast(Reactive[float], Widget.scroll_target_y), target)
                    self.vertical_scrollbar.set_reactive(ScrollBar.position, target)
                    break
        return result

    def _size_updated(
        self, size: Size, virtual_size: Size, container_size: Size, layout: bool = True
    ) -> bool:
        """Follow the tail whenever the scrollable extent moves under us.

        THE anchor point, and the reason there is only one. Textual calls this
        after it has recomputed the container's virtual size, so ``max_scroll_y``
        is fresh here and nowhere earlier — a scroll issued from the delta
        handler targets the previous frame's extent and lands short (measured:
        eight rows short, every burst, forever).

        Being keyed on the EXTENT rather than on any particular event is also
        what makes the rule hold for growth nobody thought to instrument: a
        streaming message re-rendering in place, a tool card unfolding its
        output, the aside reserving rows at the bottom, the composer taking a
        line as the user types, the terminal being resized.
        """
        # Read BEFORE super: Widget._size_updated assigns the new extent in the
        # call, so this is the previous frame's height by the time the anchor
        # work below runs.
        previous_extent = self.virtual_size.height
        changed = super()._size_updated(size, virtual_size, container_size, layout)
        if changed:
            # Before the anchor work below: a row re-fitted for a lane change can
            # change this container's extent, and the anchor has to be computed
            # against the frame the reader will actually see.
            self._refit_ledger_lane()
        if changed and self._on_extent_changed is not None:
            # Announced BEFORE the anchor work below, and unconditionally on
            # every extent change: a listener describing the geometry has to
            # hear about the frame it is describing whether or not the reader
            # is following the tail.
            self._on_extent_changed()
        if changed and self._tail_anchor.following:
            self._scroll_to_tail()
        elif changed:
            # A top insert is settling: the extent just grew under the reader,
            # so move the offset by the same amount IN THIS FRAME. Only when
            # not following — a reader at the tail wants the tail, and the
            # branch above already gave it to them.
            self._reanchor_insert()
        if changed:
            self._note_extent_growth(previous_extent)
        return changed

    def _note_extent_growth(self, previous_extent: int) -> None:
        """Flag output that arrived below a reader who is not at the tail.

        THE chip's trigger. Growth of the scroll EXTENT while the tail anchor
        is released covers every way new rows appear — an appended message, a
        streaming message re-rendering in place, a tool card unfolding — without
        listening to each one. `_insert_anchor` excludes the one growth that is
        NOT new output below: a page of older history being mounted ABOVE the
        reader.

        A resize that reflows content taller while the reader is scrolled up
        also lands here. That is accepted: the reader is not at the end and
        there is content below, so the chip is still a truthful offer — and it
        never moves them.
        """
        if self._jump_chip is None:
            return
        if (
            self._insert_anchor is None
            and not self._tail_anchor.following
            and self.virtual_size.height > previous_extent
        ):
            self._unseen_below = True
        self._sync_jump_chip()

    def _reanchor_insert(self) -> None:
        """Re-pin the reader to the block they were on, if an insert is settling.

        The one line that holds :meth:`insert_blocks`'s invariant: rows mounted
        above the viewport change the scroll EXTENT and the reader's absolute
        offset by the same amount, so the content under their eyes does not
        move. Called from the mount and from every extent change until the
        settle's restore disarms it, so there is no painted frame in between
        where only the extent has moved.

        Silent no-op when no insert is in flight, which is the common case —
        this must not touch the offset for ordinary appends.
        """
        held = self._insert_anchor
        if held is None:
            return
        anchor_block, anchor_gap = held
        if anchor_block.parent is not self:
            # The anchor was removed mid-settle (a clear, a mode switch).
            # Nothing to hold the reader to; drop it rather than guess.
            self._insert_anchor = None
            return
        target = max(0.0, anchor_block.virtual_region.y - anchor_gap)
        if abs(self.scroll_y - target) < 0.5:
            return
        # Programmatic: this is the widget's own correction, not a reader's
        # scroll, so it must neither release the tail anchor nor be reported
        # to the resume page-back hook as an arrival at the top.
        #
        # `immediate=True` is the whole point and not a micro-optimisation.
        # Textual's `scroll_to` defaults to `immediate=False`, which defers the
        # offset change with `call_after_refresh` — i.e. until AFTER the next
        # compositor refresh. That refresh is a real paint, and it would be
        # painted with the extent already grown and the offset not yet moved:
        # exactly the displaced frame this method exists to remove. Measured
        # against the deferred form on a 401-message resume, the deferred
        # correction still left 3 painted frames at a 60-row excursion.
        with self._tail_anchor.programmatic_scroll():
            self.scroll_to(y=target, animate=False, immediate=True)

    # -- user scroll gestures ------------------------------------------------
    # Enumerated rather than funnelled through `scroll_to`, because the funnel
    # cannot tell the two apart: follow-scrolling goes through it too. These are
    # the widget's INPUT surfaces — wheel, key bindings, and the scrollbar's own
    # messages — and a scroll arriving through one of them came from a person.

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        # We invoke the native handler explicitly. Prevent Textual's MRO
        # dispatch from invoking it a second time, and own a vertical notch
        # even when clamped: bubbling it back through the screen can redispatch
        # the same physical input after a page has already consumed its demand.
        event.prevent_default()
        if not (event.ctrl or event.shift):
            self.note_user_scroll(continuous=True, upward=False)
            event.stop()
        super()._on_mouse_scroll_down(event)

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        # We invoke the native handler explicitly. Prevent Textual's MRO
        # dispatch from invoking it a second time, and own a vertical notch
        # even when clamped: bubbling it back through the screen can redispatch
        # the same physical input after a page has already consumed its demand.
        event.prevent_default()
        if not (event.ctrl or event.shift):
            self.note_user_scroll(continuous=True, upward=True)
            event.stop()
        super()._on_mouse_scroll_up(event)

    def _on_scroll_to(self, message: ScrollTo) -> None:
        message.prevent_default()
        self.note_user_scroll(
            continuous=True, upward=message.y is not None and message.y < self.scroll_y
        )
        super()._on_scroll_to(message)

    def _on_scroll_up(self, event: ScrollUp) -> None:
        event.prevent_default()
        self.note_user_scroll(continuous=True)
        super()._on_scroll_up(event)

    def _on_scroll_down(self, event: ScrollDown) -> None:
        event.prevent_default()
        self.note_user_scroll(continuous=True, upward=False)
        super()._on_scroll_down(event)

    def action_scroll_up(self) -> None:
        self.note_user_scroll()
        super().action_scroll_up()

    def action_scroll_down(self) -> None:
        self.note_user_scroll(upward=False)
        super().action_scroll_down()

    def action_page_up(self) -> None:
        self.note_user_scroll()
        super().action_page_up()

    def action_page_down(self) -> None:
        self.note_user_scroll(upward=False)
        super().action_page_down()

    def action_scroll_home(self) -> None:
        self.note_user_scroll()
        super().action_scroll_home()

    def action_scroll_end(self) -> None:
        """``end`` is a request for the TAIL, not for a particular row.

        So it goes through the anchor rather than through Textual's animated
        ``scroll_end``. That animation targets the extent measured when the key
        was pressed, and a stream that grows during the glide lands the reader
        short of the new end — where ``watch_scroll_y`` correctly concludes they
        are not at the bottom and releases the anchor they had just asked for.

        Announced as DOWNWARD input, through the same provenance every other
        key uses. `end` is the most explicit downward gesture there is, and a
        tail request that stayed silent left a delayed anchor restore free to
        pull the reader back off the end they had just asked for. Reporting it
        as `upward=False` also retires any older upward demand, exactly as a
        `pagedown` does: the reader travelling to the newest content is not
        asking for older history.

        Provenance ONLY, deliberately — not the whole of `note_user_scroll`.
        This gesture's anchor handling belongs to `follow_tail` below, which
        acquires the tail outright; adding the release-and-re-decide pass on
        top of it un-acquires that anchor a frame later (U2). See
        :meth:`_report_scroll_input`.
        """
        self._report_scroll_input(False)
        if self._on_tail_requested is not None:
            self._on_tail_requested()
        self.follow_tail()


def _count_rows(renderable: RenderableType | None, width: int = 80) -> int:
    """Row count a renderable occupies at ``width``, measured through rich.

    WRAPPING COUNTS. Counting source newlines only reported 1 for a 400-char
    single-line notice that actually paints nine rows, which fed
    ``spans_multiple_rows`` and silently disabled the adaptive gap below tall
    blocks — the exact "decays back into uniform filler" failure the spacing
    rule is defended against, one layer lower.

    Only called lazily from ``settled_rows``/``spans_multiple_rows`` — never on
    the streaming path.
    """
    if renderable is None:
        return 0
    inner = max(width, 10)
    if isinstance(renderable, str):
        renderable = Text(renderable)
    if isinstance(renderable, Text):
        # cell-aware, so CJK and emoji account correctly; ceil-divide each
        # logical line by the available width.
        rows = 0
        for line in renderable.plain.splitlines() or [""]:
            cells = cell_len(line)
            rows += max(1, -(-cells // inner))  # ceil without float error
        return max(1, rows)
    console = Console(width=inner)
    try:
        segments = console.render(renderable, console.options)  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001 — measurement must never break a render
        return 1
    rows = 1
    for segment in segments:
        rows += segment.text.count("\n")
    return rows
