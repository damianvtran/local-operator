"""The TUI's multi-level tool-call outline: turn -> run -> same-tool sub-group.

WHAT THIS IS. The transcript's tools can be read at four depths (design note
``docs/design/tui-tool-fold.md``; prototype ``tui-tool-collapse-prototype.html``,
functions ``buildTurn``/``subGroups``/``barSummaryST``): a turn bar over
everything before its answer, a run bar over 3+ back-to-back calls, a same-tool
sub-group inside a run, and the call card itself. This module derives the
SHAPE and the SUMMARY FACTS of that tree from an ordered list of rows; the
widgets paint it and own every decision about open state, focus and layout.

WHY IT IS ITS OWN MODULE, and why it imports nothing from Textual: the tree has
to be identical for the live path and for replay, for By turn and By response,
and it is what the open-state keys are derived from. A second copy of the
thresholds or the key scheme is how a resumed session comes to disagree with
the one that produced it about which calls folded together. Pure functions here
mean the shape can be tested without mounting a TUI.

THE ROW VOCABULARY IS THE ADAPTER'S CONTRACT. A row is one visible thing in one
transcript, in reading order. ``kind`` is already classified by the caller
(``prose_narration`` vs ``prose_final`` follows ``narration.py``'s
``is_intermediate_narration``; ``notice_failed`` is the turn-failed notice).
Rows that must never be hidden -- an ask, an image, an approval prompt's own
rows -- arrive as ``other_visible`` and split runs. A tool row's ``state`` is
``ToolCard``'s own settled/live vocabulary (``success``/``error``/
``interrupted``/``waiting``/``queued``/``composing``/``running``); this module
does not re-derive it.

WHAT FOLDS. A run is a maximal span of ``MIN_RUN_CALLS`` or more tool rows with
no splitter between them. A splitter is every row the reader must be able to
see: any prose, a notice, an ask or image (``other_visible``), the next user
row, and a call AWAITING APPROVAL (``waiting``) -- approval-pending work is
never hidden behind a fold. One or two back-to-back calls stay loose rows. A
failed call stays inside its run: it is counted on the bar, not released
(``error`` only -- a call the user stopped is ``interrupted``, which is not a
failure, the same distinction ``quiet_groups.is_failed_call`` makes). Inside a
run, ``MIN_SUB_CALLS`` or more consecutive calls of one tool become a
sub-group, because 16 browser rows say less than ``browser x16``.

KEYS ARE STABLE UNDER APPENDS. Rows only append at the tail, so a key derived
from the FIRST row of what it names never moves while that thing grows:
``tf:turn:<user row id>``, ``tf:run:<first tool row id>``,
``tf:sub:<first tool row id>``. A closed turn is therefore prefix-stable: a
later append cannot change it, which is what lets the view memoise closed turns
and keep a reader's open state on a key across appends and mode switches.

LIVE. ``live_from`` is the id of the first row of the transcript's live tail
(``TranscriptView.pinned_tail()``); the turn CONTAINING that row, and anything
after it, is live. A live turn draws no turn bar and is never ``died``: the
answer simply has not arrived yet.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

from rich.cells import cell_len

#: One row's visible role in a transcript. ``other_visible`` is the catch-all
#: for a row a reader must see that the outline has no rule about (an ask, a
#: generated image, an approval prompt): it splits a run exactly like prose.
RowKind = Literal[
    "user",
    "tool",
    "prose_narration",
    "prose_final",
    "notice_failed",
    "other_visible",
]

#: ``ToolCard``'s own state vocabulary (``tool_card.py``). ``error`` is the
#: failure; ``interrupted`` is the user stopping a call, not a failure.
ToolState = Literal[
    "success",
    "error",
    "interrupted",
    "running",
    "waiting",
    "queued",
    "composing",
]

#: Desktop's ``FOLD_MIN_ACTIONS``: three back-to-back actions are worth a bar.
MIN_RUN_CALLS = 3

#: Consecutive calls of ONE tool inside a run before they get their own level
#: (``browser x16``). Three of a tool reads as three rows; four is a rhythm.
MIN_SUB_CALLS = 4

#: Kinds named on a bar before the rest collapse into ``+N``.
MAX_SUMMARY_KINDS = 3

#: The reader-facing noun for a tool whose own name says less than its effect.
#: ``hub`` and ``send`` share one word so a turn that did both names it once.
KIND_WORDS: dict[str, str] = {
    "bash": "shell",
    "task": "subagents",
    "hub": "messages",
    "send": "messages",
}

#: The ink a summary clause asks for. ``danger`` marks a failure count only on
#: a turn that died; on a turn that answered, failures are history, not alarm —
#: ``failed_muted`` is that quieter role, kept distinct from ``muted`` so the
#: colour table can name the tally's own element (and a theme can ink it
#: differently from the kinds it sits beside).
SegmentRole = Literal["muted", "failed_muted", "dim", "danger"]


class Clause(NamedTuple):
    """One summary segment: the text and the role the bar styles it with."""

    text: str
    role: SegmentRole


@dataclass(frozen=True)
class OutlineRow:
    """One visible row, as the adapter saw it. Fields not meaningful for a
    ``kind`` stay at their defaults."""

    id: str
    kind: RowKind
    tool_name: str = ""
    #: Only a tool row carries a state. The default keeps non-tool rows
    #: harmless; a tool row must pass the card's real state, because ``error``
    #: is the only thing that counts a failure.
    state: ToolState = "success"
    #: The call's measured interval when one is known (replay restores it from
    #: the persisted ``provider_payload``); ``None`` for a legacy row, a call
    #: still running, or a row whose result never reached the transcript.
    duration_s: float | None = None
    summary: str = ""
    #: The visible head of a notice's text, lower-cased, for the ONE question
    #: the shape cannot answer: whether the notice says the turn FAILED or was
    #: merely interrupted/cut off. An error notice is a failure signal; a
    #: `turn cut off` row arrives in error ink too but is the user stopping or
    #: the provider truncating, and the design keeps those neutral.
    notice_head: str = ""


@dataclass(frozen=True)
class ToolFacts:
    """What a bar says about the calls under it. Nothing here is ever sent."""

    count: int
    #: ``(tool name, count)`` in first-appearance order -- the bar's kind list
    #: is ordered by what the reader met first, not alphabetically.
    kinds: tuple[tuple[str, int], ...]
    #: ``state == "error"`` calls only: an interruption is not a failure.
    failed: int
    #: The sum of the calls' KNOWN durations, or None when no call knows one.
    #: A running call contributes nothing: its true interval is not over, and
    #: the bar shows its live elapsed instead of a total.
    duration_s: float | None
    #: The call still running, if the span holds one.
    running_id: str | None


@dataclass(frozen=True)
class SubGroup:
    """``MIN_SUB_CALLS``+ consecutive calls of one tool inside a run."""

    key: str
    tool_name: str
    tool_ids: tuple[str, ...]
    facts: ToolFacts


@dataclass(frozen=True)
class LooseRow:
    """A row the reader sees on its own: a 1-2 call step, a narration line, a
    notice, an ask or image. It is in the outline to keep the reading ORDER of
    a turn's nodes, not to be folded."""

    id: str
    kind: RowKind


@dataclass(frozen=True)
class Run:
    """A maximal span of 3+ calls with nothing visible between them."""

    key: str
    #: Display order: a call row id, or a sub-group standing in for its calls.
    children: tuple[str | SubGroup, ...]
    facts: ToolFacts

    @property
    def tool_ids(self) -> tuple[str, ...]:
        """Every call in the run, flat, in reading order."""
        ids: list[str] = []
        for child in self.children:
            if isinstance(child, SubGroup):
                ids.extend(child.tool_ids)
            else:
                ids.append(child)
        return tuple(ids)

    @property
    def subgroups(self) -> tuple[SubGroup, ...]:
        """The sub-groups this run exposes, in reading order."""
        return tuple(child for child in self.children if isinstance(child, SubGroup))


@dataclass(frozen=True)
class VerificationMark:
    """Where a completion-gate injection landed, as the view knows it.

    ``after`` is the row id of the last visible row before the injected prompt
    (the answer the gate followed); ``key`` is the injected row's own id, which
    names the segment in bar keys. The injected prompt itself is never a row —
    no surface paints it — so the segment is anchored on the row it followed.

    ``started_at`` is the epoch second the injected row was written, when the
    surface knows it: the persisted transcript row's own ``ts`` on a replay, the
    moment the row was announced live. ``None`` when neither exists (a reduced
    host with no transcript to ask), which reads as "unstated" — never as zero.
    """

    key: str
    after: str
    started_at: float | None = None


#: What the verify bar may hide: the gate's calls and EVERY prose row it
#: produced, the closing summary included. Scoped to the segment: a turn's own
#: answer stays `prose_final` and is never covered by anything but the answer
#: rule, and no other turn's rows can match (``Verification.rows``).
VERIFY_COVERABLE_KINDS = frozenset({"tool", "prose_narration", "prose_final"})

#: Successful calls of these tools are the verify bar's ``N edits`` clause: the
#: file-mutating category of ``tui.widgets.tool_card._TOOL_CATEGORY`` (the map
#: stays there — this module is pure and imports no widget). ``bash`` is NOT
#: here: a shell command is not claimed as an edit.
MUTATING_TOOLS = frozenset({"write", "edit"})

#: ``live`` (the turn is still running), ``verified`` (the gate closed with a
#: summary) or ``stopped`` (the turn settled without one).
VerifyState = Literal["live", "verified", "stopped"]


@dataclass(frozen=True)
class Verification:
    """The completion gate's post-answer work inside one turn.

    Everything the host's pre-finish check did after the answer: its tool
    calls, its narration and the closing summary. The answer is the last
    ``prose_final`` BEFORE this segment; these rows are provenance, not the
    operator's conversation (they fold under one verify bar and paint muted).

    Derived here from the row order plus the view's marker (never from block
    flags), so the live path and a replay derive the identical segment.
    """

    #: Marker row id — the segment's stable key (``tf:verify:<key>``).
    key: str
    #: The row the segment follows (the answer it answers).
    after: str
    #: Every visible row of the segment, in reading order.
    rows: tuple[OutlineRow, ...]
    #: Tally of the segment's own calls.
    facts: ToolFacts
    #: Successful ``write``/``edit`` calls in the segment.
    edits: int
    state: VerifyState
    #: Stopped by the operator: their own message follows the segment.
    by_user: bool
    #: Epoch second the injected prompt was written (see :class:`VerificationMark`).
    started_at: float | None = None
    #: Epoch second the segment's last row (the closing summary, when the gate
    #: wrote one) was written. ``None`` while the turn is live, so the clock
    #: reads "now" and ticks; fixed once the segment settles.
    ended_at: float | None = None

    @property
    def coverable(self) -> tuple[str, ...]:
        """The segment row ids a bar may hide (tool calls and all its prose)."""
        return tuple(row.id for row in self.rows if row.kind in VERIFY_COVERABLE_KINDS)


@dataclass(frozen=True)
class Turn:
    """One user prompt and everything that answered it."""

    key: str
    #: The user row that opened the turn, or None for a page seam whose user
    #: row is above the loaded window (a resumed transcript can start mid-turn).
    user_id: str | None
    #: The assistant row that was the turn's answer, if one arrived.
    final_id: str | None
    #: The turn ended with no answer, or with a turn-failed notice. A live turn
    #: has not ended, so it never reads as dead.
    died: bool
    live: bool
    #: Facts over EVERY call in the turn, which is what the turn bar and the
    #: By-response foot line summarise -- runs alone would miss loose calls.
    facts: ToolFacts
    nodes: tuple[Run | LooseRow, ...]
    #: The completion gate's post-answer work, when the host ran one in this
    #: turn (see :class:`Verification`). Never part of ``nodes``/``facts``.
    verification: "Verification | None" = None

    @property
    def has_turn_bar(self) -> bool:
        """Whether a turn bar may exist at all: an answered, settled turn.

        Necessary, not sufficient -- the view still draws no bar for a turn
        that would hide too few rows for the bar to pay for its own row.
        """
        return self.final_id is not None and not self.live

    @property
    def flat(self) -> bool:
        """The turn holds exactly ONE run, so its bar's children are that run's
        children: opening it steps straight to the calls instead of stacking a
        second bar that says the same thing.

        Loose rows that a turn bar cannot cover (an error notice, a receipt)
        do not earn the run a second bar of its own: the reader would see the
        turn bar and, one row under it, a run bar with the identical tally.
        """
        return sum(isinstance(node, Run) for node in self.nodes) == 1


@dataclass(frozen=True)
class Outline:
    """One transcript's turns, in order."""

    turns: tuple[Turn, ...]


def tool_facts(rows: Sequence[OutlineRow]) -> ToolFacts:
    """Tally a span of tool rows. Total over the span: a row with no duration
    simply does not contribute, and a span of none contributes None."""
    counts: dict[str, int] = {}
    failed = 0
    running: str | None = None
    known: list[float] = []
    for row in rows:
        counts[row.tool_name] = counts.get(row.tool_name, 0) + 1
        if row.state == "error":
            failed += 1
        if row.state == "running":
            # The last one wins: a settled run holds at most one call still
            # going, and that is always the tail.
            running = row.id
            continue
        if row.duration_s is not None:
            known.append(row.duration_s)
    return ToolFacts(
        count=len(rows),
        kinds=tuple(counts.items()),
        failed=failed,
        duration_s=sum(known) if known else None,
        running_id=running,
    )


def outline_of(
    records: Sequence[OutlineRow],
    live_from: str | None = None,
    *,
    marks: Sequence[VerificationMark] = (),
    row_times: Mapping[str, float] | None = None,
) -> Outline:
    """Derive the outline. Pure: the same rows always give the same outline.

    ``live_from`` names the first row of the live tail (see the module doc); an
    id that is no longer among ``records`` means nothing is live, which is the
    safe reading for a view whose live turn has just been replaced.

    ``marks`` are the completion-gate injections the view saw, each anchored on
    the row it followed (the injected prompt is never a row). A mark whose
    anchor is not among ``records`` — a page seam above the loaded window — is
    skipped: the segment is then simply unknown and the turn renders the way it
    always did.

    ``row_times`` is ``{row id: epoch second}`` for whichever rows the surface
    can stamp with the PERSISTED transcript time (the transcript's own record of
    when each row was written). The verify clock is the span those stamps give —
    injected prompt to closing summary — so a replay and the live view that
    watched the same turn agree on it, and a gate that made no call at all still
    has a clock. A row absent from the map is unstated: the segment then has no
    span (never a fabricated one).
    """
    rows = tuple(records)
    live_index = next((i for i, row in enumerate(rows) if row.id == live_from), None)
    times = row_times or {}
    return Outline(
        turns=tuple(
            _turn_of(rows, start, end, live_index, marks, times) for start, end in _turn_spans(rows)
        )
    )


def summary_clauses(
    facts: ToolFacts,
    budget_cells: int,
    noanswer: bool,
    *,
    plural: Callable[[int], str] | None = None,
    failed: Callable[[int], str] | None = None,
    failed_compact: Callable[[int], str] | None = None,
    kind_word: Callable[[str], str] | None = None,
    edits: int = 0,
    edits_label: Callable[[int], str] | None = None,
) -> tuple[Clause, ...]:
    """The bar's left-hand summary, per the prototype's ``barSummaryST``.

    ``N actions`` first, then the kinds it covered (``read, grep, glob +1``),
    then the failure count. Kinds shorten to ``KIND_WORDS`` and repeat once:
    a turn that sent two messages names ``messages`` once.

    ``budget_cells`` is the width left for this text after the row's own
    columns -- indent, glyph, the name column, and the RIGHT-ALIGNED time (or
    the live ``running`` label), which the bar draws itself. That is why
    shrinking drops kinds and never the time: the time is not in this text at
    all, and it has already been taken out of the budget.

    THE LADDER, in the order a narrow bar gives things up: the kinds go whole
    (``shown`` counts down), then the tally sheds its WORD (``✗ K failed`` ->
    ``✗K``), and only a bar too narrow for the count keeps the tally alone. The
    failure count is never dropped and never handed to the row's ellipsis: a row
    cut at ``19 actions · …`` states an action count and hides the failures it
    covered, which is the one thing this clause exists to prevent (U10/D9).

    ``plural`` renders the count clause so the caller can plug the catalogue's
    ICU plural (``tui.transcript.group.actions``); without it the English
    singular/plural pair is used. ``failed`` renders the tally the same way
    (``✗ K failed``) and defaults to the English literal, so this module stays
    runnable without a catalogue while the widget paints keyed copy.
    ``failed_compact`` is that tally with the noun shed -- the last rung before
    the count goes, since the glyph and the number are what the reader needs.
    ``kind_word`` localizes a tool's short noun (``bash`` -> ``shell``) and
    folds an MCP name through the same display-name path a tool row uses;
    without it this module keeps its English fallback.
    ``noanswer`` marks a turn that died, which
    is the only state where the failure count earns danger ink.

    ``edits`` is the verify bar's ``M edits`` clause (successful file-mutating
    calls, see :data:`MUTATING_TOOLS`): it sits between the kinds and the
    failure tally, gives itself up only after the kinds are gone and before the
    tally loses its word, and is never emitted for ``0`` — a clean check states
    no edits.
    """
    count_clause = (plural or _english_actions)(facts.count)
    names: list[str] = []
    for name, _count in facts.kinds:
        # The caller owns localization (``kind_word`` maps a tool onto the
        # catalogue's short noun); without it this module keeps its English
        # fallback so it stays runnable with no catalogue, like ``plural``.
        word = kind_word(name) if kind_word is not None else KIND_WORDS.get(name, name)
        if word not in names:
            names.append(word)

    def tally(compact: bool) -> str:
        if not compact:
            return failed(facts.failed) if failed is not None else f"✗ {facts.failed} failed"
        if failed_compact is not None:
            return failed_compact(facts.failed)
        return f"✗{facts.failed}"

    edits_clause = ""
    if edits > 0:
        edits_clause = edits_label(edits) if edits_label is not None else _english_edits(edits)

    def build(shown: int, *, compact: bool = False, with_edits: bool = True) -> list[Clause]:
        clauses = [Clause(count_clause, "muted")]
        if shown > 0:
            more = len(names) - shown
            kinds = ", ".join(names[:shown]) + (f" +{more}" if more > 0 else "")
            clauses.append(Clause(" · ", "dim"))
            clauses.append(Clause(kinds, "muted"))
        if edits_clause and with_edits:
            clauses.append(Clause(" · ", "dim"))
            clauses.append(Clause(edits_clause, "muted"))
        if facts.failed:
            clauses.append(Clause(" · ", "dim"))
            clauses.append(Clause(tally(compact), "danger" if noanswer else "failed_muted"))
        return clauses

    kinds_shown = min(MAX_SUMMARY_KINDS, len(names))
    # The edits clause is shed only after every kind is gone, so the loop that
    # drops it is the outer one.
    for with_edits in ((True, False) if edits_clause else (True,)):
        for compact in (False, True):
            for shown in range(kinds_shown, -1, -1):
                clauses = build(shown, compact=compact, with_edits=with_edits)
                if clauses_cells(clauses) <= budget_cells:
                    return tuple(clauses)
    if facts.failed:
        # No room for the count beside the tally: the tally is the clause that
        # stays, and the reader can count calls off the bar's own body. This is
        # the last rung — nothing below it may take the tally's cells.
        return (Clause(tally(True), "danger" if noanswer else "failed_muted"),)
    return tuple(build(0, with_edits=False))


def clauses_cells(clauses: Sequence[Clause]) -> int:
    """The clauses' painted width, in TERMINAL CELLS.

    ``cell_len``, never ``len``: a clause can be a translated count ("十六项
    操作" is 10 cells in 5 characters) or a tool's own name, so counting code
    points under-reports the row's length. The under-count is not cosmetic — it
    lets :func:`summary_clauses` believe a set of kinds fits when it does not,
    and the row then reaches the bar's ellipsis cut with kinds still in front of
    the failure tally, which is the one clause the design never drops.

    Shared with the widgets so the bar's own FLOOR (the count and a compact
    tally, the part a name column may never squeeze out) is measured by the same
    rule as the summary it makes room for (U10).
    """
    return sum(cell_len(clause.text) for clause in clauses)


def _english_actions(count: int) -> str:
    return f"{count} action" if count == 1 else f"{count} actions"


def _english_edits(count: int) -> str:
    return f"{count} edit" if count == 1 else f"{count} edits"


def _turn_spans(rows: Sequence[OutlineRow]) -> list[tuple[int, int]]:
    """Half-open ``(start, end)`` index ranges, one per turn.

    A turn starts at its user row; anything before the first user row is a page
    seam's own turn (a resumed window can open mid-turn).
    """
    if not rows:
        return []
    starts = [0]
    starts.extend(i for i, row in enumerate(rows) if row.kind == "user" and i > 0)
    return [
        (start, starts[i + 1] if i + 1 < len(starts) else len(rows))
        for i, start in enumerate(starts)
    ]


def _verification_of(
    rows: Sequence[OutlineRow],
    start: int,
    end: int,
    body_start: int,
    live: bool,
    marks: Sequence[VerificationMark],
    row_times: Mapping[str, float],
) -> tuple[Verification | None, int | None]:
    """The turn's verification segment and where it starts in ``body``.

    ``marks`` are absolute row indexes resolved by the caller; this reads the
    segment off the row order: from the first mark's anchor to the END OF THE
    TURN. The turn span already stops at the next operator row (a steer opens
    the next turn), so the boundary rule needs no second walk, and a second gate
    injection inside the same turn lands inside the one segment.

    State, from the rows only (so live and replay agree):

    * ``live`` — the turn has not settled (the host's check is still running,
      whichever step it is on);
    * ``verified`` — settled, and the segment's last prose row is the closing
      summary (a ``prose_final``: settled, no tool calls);
    * ``stopped`` — settled with no closing prose (steer, stop, abort, crash).
    """
    positions = {row.id: index for index, row in enumerate(rows)}
    mark: VerificationMark | None = None
    anchor_index = None
    for candidate in marks:
        index = positions.get(candidate.after)
        if index is not None and start <= index < end:
            mark, anchor_index = candidate, index
            break
    if mark is None or anchor_index is None:
        return None, None
    segment_start = anchor_index + 1
    segment = tuple(rows[segment_start:end])
    prose = [row for row in segment if row.kind in ("prose_narration", "prose_final")]
    if live:
        state: VerifyState = "live"
    elif prose and prose[-1].kind == "prose_final":
        state = "verified"
    else:
        state = "stopped"
    by_user = state == "stopped" and end < len(rows) and rows[end].kind == "user"
    facts = tool_facts([row for row in segment if row.kind == "tool"])
    edits = sum(
        1
        for row in segment
        if row.kind == "tool" and row.state == "success" and row.tool_name in MUTATING_TOOLS
    )
    # THE CLOCK IS THE SPAN THE TRANSCRIPT RECORDED. `started_at` is the injected
    # row's own stamp; the end is the closing summary's (or, for a segment the
    # operator cut short, the last row it got out). Live the end is not written
    # yet, so it stays `None` and the bar reads "now" — ticking off the same start.
    started_at = mark.started_at
    ended_at: float | None = None
    if state != "live":
        closing = prose[-1] if state == "verified" else (segment[-1] if segment else None)
        if closing is not None:
            ended_at = row_times.get(closing.id)
    return (
        Verification(
            key=mark.key,
            after=mark.after,
            rows=segment,
            facts=facts,
            edits=edits,
            state=state,
            by_user=by_user,
            started_at=started_at,
            ended_at=ended_at,
        ),
        segment_start - body_start,
    )


def _turn_of(
    rows: Sequence[OutlineRow],
    start: int,
    end: int,
    live_index: int | None,
    marks: Sequence[VerificationMark] = (),
    row_times: Mapping[str, float] | None = None,
) -> Turn:
    span = rows[start:end]
    anchor = span[0] if span[0].kind == "user" else None
    body = span[1:] if anchor is not None else span
    body_start = start + (1 if anchor is not None else 0)
    live = live_index is not None and start <= live_index < end
    verification, segment_at = _verification_of(
        rows, start, end, body_start, live, marks, row_times or {}
    )
    # The answer is the LAST final-prose row BEFORE a verification segment: an
    # earlier one is prose the turn went on after, so it is a node (and a run
    # splitter) like any other -- and once the host ran a gate, the gate's own
    # closing paragraph is post-answer provenance, never the answer.
    answer_upto = segment_at if segment_at is not None else len(body)
    final_index = next(
        (i for i in range(answer_upto - 1, -1, -1) if body[i].kind == "prose_final"),
        None,
    )
    # THE TURN BAR ENDS AT THE ANSWER. A row after it is not work the answer
    # condenses: a slash receipt, a system notice, a peer message or a wake
    # that arrives while the agent is idle must stay visible, and opening the
    # bar must not reveal a second bar over the same calls (the flat rule).
    # With no answer before the gate, the pre-answer body still stops at the
    # segment: the gate's rows belong to the verify bar, never to this one.
    cover_end = (
        final_index
        if final_index is not None
        else (segment_at if segment_at is not None else len(body))
    )
    pre_answer = body[:cover_end]

    nodes: list[Run | LooseRow] = []
    buffered: list[OutlineRow] = []

    def flush() -> None:
        if not buffered:
            return
        if len(buffered) >= MIN_RUN_CALLS:
            nodes.append(_run_of(buffered))
        else:
            nodes.extend(LooseRow(row.id, row.kind) for row in buffered)
        buffered.clear()

    for row in pre_answer:
        # A waiting call is approval-pending: it splits the run and stays a
        # readable row, because a fold must never hide a decision from the user.
        if row.kind == "tool" and row.state != "waiting":
            buffered.append(row)
            continue
        flush()
        nodes.append(LooseRow(row.id, row.kind))
    flush()

    return Turn(
        key=f"tf:turn:{anchor.id if anchor is not None else span[0].id}",
        user_id=anchor.id if anchor is not None else None,
        final_id=body[final_index].id if final_index is not None else None,
        died=not live and _ended_in_failure(span),
        live=live,
        facts=tool_facts([row for row in pre_answer if row.kind == "tool"]),
        nodes=tuple(nodes),
        verification=verification,
    )


#: Notice heads that name a turn the harness ENDED in failure (the harness's
#: error arm, in both its live and replay spellings).
_FAILED_NOTICE_HEADS = ("turn failed", "stopped with an error")

#: Heads a replayed window's stored failure rows carry: the stop notice and the
#: raw incident record (see ``Incident.render``). Either restates the failure a
#: By-response foot is about to state once, so both are withheld behind it.
_INCIDENT_NOTICE_HEADS = ("turn failed", "[session incident")

#: Heads that name a turn which stopped WITHOUT failing: the user interrupted
#: it, the provider cut it off, or it spent its output budget. The design keeps
#: these neutral — a danger tally and a "turn failed" foot would state an
#: outcome nobody diagnosed.
_NEUTRAL_NOTICE_HEADS = (
    "turn cut off",
    "interrupted",
    "no answer: the model spent",
)

#: The row kinds that are a turn's WORK: the calls it made and the prose it said
#: (a remark, or the answer). Everything after the last of these is the turn's
#: TAIL — notices and receipts that land once the work is over. An
#: `other_visible` row is deliberately NOT work: a peer message arriving while
#: the agent is idle does not restart the turn.
_WORK_KINDS = frozenset({"tool", "prose_narration", "prose_final"})


def rows_after_last_work(span: Sequence[OutlineRow]) -> tuple[OutlineRow, ...]:
    """The rows after the turn's LAST work row — its closing notices.

    WHY A TAIL AND NOT "the last row". A transcript keeps appending to a settled
    turn: a slash command's receipt, a system notice, a peer message that
    arrived while the agent was idle. Reading the last row alone meant a turn
    whose harness failure was followed by `/transcript` stopped reading as dead
    — its By-response foot withdrew and the raw failure row the foot had
    withheld repainted (Q13). The harness says a turn failed at its CLOSE; a
    receipt appended afterwards cannot unsay it.

    Nor may a failure the turn RECOVERED from count: a provider hiccup the turn
    worked past has work after it, so it is not in the tail.
    """
    last = -1
    for index, row in enumerate(span):
        if row.kind in _WORK_KINDS:
            last = index
    return tuple(span[last + 1 :])


def failure_restatements(span: Sequence[OutlineRow]) -> tuple[OutlineRow, ...]:
    """The notices that state this turn's failure, in reading order.

    What a dead turn's By-response foot must REPLACE, so the reason is painted
    once and not twice: every stored row that restates the failure (the
    `turn failed` stop notice and the raw `[session incident …]` record, in
    either order — the incident replays in WARNING ink, so a kind test would
    miss it) plus the non-neutral error notice that closed the turn, whatever
    spelling that arm used. The live arm writes the provider's own sentence with
    no head at all, so it can only be recognised by where it sits — in the tail.
    """
    tail = rows_after_last_work(span)
    restating = tuple(row for row in span if row.notice_head.startswith(_INCIDENT_NOTICE_HEADS))
    return restating + tuple(
        row
        for row in tail
        if row.kind == "notice_failed"
        and row not in restating
        and not row.notice_head.startswith(_NEUTRAL_NOTICE_HEADS)
    )


def _ended_in_failure(span: Sequence[OutlineRow]) -> bool:
    """Whether a settled turn's rows end in a FAILURE notice.

    "No answer" alone is not a failure: a steer, a stop and a cut-off all leave
    a turn without an answer, and only the harness's own failed notice says the
    turn died. A failed CALL is not enough either — the run folds and counts it.

    Two arms, and the ANSWERED one is ordered on purpose. A turn that produced
    prose answered; a failure notice before that prose is history the turn went
    on from, and it cannot make the turn read as dead. For a turn with no answer
    the failure may be spelled with no head at all (the live arm writes the
    provider's own sentence), so what decides it is WHERE the notice sits:
    anywhere in the tail, after the turn's last work row, however many receipts
    and system notices land below it afterwards. The head arm then catches the
    replay spelling, which can sit before the closing incident row (a provider
    failure replays as the raw `[session incident …]` record first and the stop
    notice last).
    """
    if not span:
        return False
    if any(
        row.kind == "notice_failed" and not row.notice_head.startswith(_NEUTRAL_NOTICE_HEADS)
        for row in rows_after_last_work(span)
    ):
        # The turn ENDED on an error: `turn failed`, `Stopped with an error`, or
        # a provider error that produced nothing. Cut-off/interrupted are
        # excluded by their neutral heads above.
        return True
    if any(row.kind == "prose_final" for row in span):
        return False
    return any(
        row.kind == "notice_failed" and row.notice_head.startswith(_FAILED_NOTICE_HEADS)
        for row in span
    )


def _run_of(rows: Sequence[OutlineRow]) -> Run:
    children: list[str | SubGroup] = []
    index = 0
    while index < len(rows):
        end = index
        while end < len(rows) and rows[end].tool_name == rows[index].tool_name:
            end += 1
        same_tool = rows[index:end]
        if len(same_tool) >= MIN_SUB_CALLS:
            children.append(
                SubGroup(
                    key=f"tf:sub:{same_tool[0].id}",
                    tool_name=same_tool[0].tool_name,
                    tool_ids=tuple(row.id for row in same_tool),
                    facts=tool_facts(same_tool),
                )
            )
        else:
            children.extend(row.id for row in same_tool)
        index = end
    return Run(key=f"tf:run:{rows[0].id}", children=tuple(children), facts=tool_facts(rows))
