"""Transient overlay notice — the app's one toast slot.

A toast reports something that happened without the user asking (MCP servers
came up, one of them did not) and then gets out of the way. Two properties are
load-bearing:

**SINGLE SLOT.** There is exactly one toast, and showing a new one replaces
the current one and cancels its timer. Stacking is the failure mode this
avoids: three servers failing must produce one summary line, not a column of
three cards marching down over the transcript. The reference does the same —
its ``currentToast`` is a single nullable value, not a queue.

**BORDERLESS FILLED CARD.** Per the minimalism mandate, elevation is a
background step, never a border or a shadow. The toast takes the ramp's top
step (``$lo-overlay``) because it floats above everything, which is exactly
the treatment ``ToolCard`` already uses for a filled card one step above its
ground.

Placement is top-right, following the reference. Bottom-right — Textual's own
default for notifications — is unavailable here: the input dock and the status
band are docked to the bottom, so a bottom-right toast would land on top of
the editor the user is typing into.

Timers: the auto-dismiss is a real ``set_timer``, and it is stopped on
dismissal AND on unmount. A Textual timer that outlives its widget is both a
shutdown warning and a test flake, and this suite has already been debugged
for exactly that once.
"""

from __future__ import annotations

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.message import Message
from textual.screen import Screen
from textual.widgets import Static

from local_operator.session.mcp_status import McpStartupOutcome
from local_operator.tui import theme as theme_mod
from local_operator.tui.widgets.status_line import ICON_MCP, McpStatus, mcp_semantic
from local_operator.tui.widgets.tool_card import truncate_cells

#: How long a toast stays up. Both values come from the reference's observed
#: variants (3 s warnings / 5 s errors / 10 s update-failed); the split here is
#: by ACTIONABILITY rather than by severity name. A success summary is a
#: courtesy the user can ignore, so it takes the 5 s default. A failure names a
#: server and an error the user has to read, probably re-read, and then act on,
#: so it holds for 10 s — the longest variant the reference uses.
TOAST_DEFAULT_MS = 5000
TOAST_FAILURE_MS = 10000

#: A queued-ask RECEIPT is neither: it is the only trace of an irreversible act
#: (a dismissal leaves no row behind — the projection drops it, and there is no
#: undo), so it holds longer than a courtesy card while staying short of a
#: failure's 10 s (UX round 2, U7). Moving the card next to the list would be the
#: better answer, but the slot is one overlay positioned by the app's own layer,
#: not per-notice; the duration is the cheap half and is what this change takes.
TOAST_RECEIPT_MS = 8000

#: Width cap, from the reference's ``maxWidth = min(60, width - 6)``. 60 cells
#: is a comfortable measure for two lines of prose; the reserve keeps the card
#: from growing to the full terminal on a wide screen, where a 200-cell toast
#: would read as a banner rather than as a note. The floor exists so a 24-cell
#: terminal still gets a card instead of a negative clamp.
TOAST_MAX_WIDTH = 60
TOAST_WIDTH_RESERVE = 6
TOAST_MIN_WIDTH = 20

#: Narrowest the card is ever DRAWN, so consecutive receipts share one left
#: edge (#170). The card is right-anchored and fits itself to its text, so
#: without a floor a digit crossing 9→10 moved the border a cell between two
#: cards seconds apart: ``copied 8 characters`` is 21 cells and ``copied 60
#: characters`` is 22, and the user saw the card twitch rather than the number
#: change.
#:
#: 24 is measured from the receipt family rather than chosen for roundness. The
#: widest routine receipt is ``copied 6000 characters``: 22 cells of text, which
#: needs a 24-cell CARD once ``TOAST_PADDING_CELLS`` is added. So the floor and
#: the widest member coincide exactly rather than the floor clearing it with room
#: to spare — every other receipt (character counts of one to four digits, and
#: every ``copied N lines``) is narrower and is held to the same edge. Five
#: digits would twitch again; a copy that large is not a gesture anyone repeats
#: back to back, which is the case a shared edge is worth paying padding for.
#:
#: SUBORDINATE TO THE BOX, always. It is applied inside the
#: :func:`toast_max_width` clamp, never beside it: a floor that beat the screen
#: is the exact bug ``test_the_card_stays_inside_a_terminal_narrower_than_the
#: _floor`` pins, where a 20-cell floor painted two cells past an 18-cell box
#: and the compositor clipped the ellipsis off the truncated text. On any
#: terminal below 26 cells this floor simply does not apply.
TOAST_MIN_CARD_WIDTH = 24

#: The card's own left+right padding (see the tcss rule), subtracted to get the
#: cells actually available to text.
TOAST_PADDING_CELLS = 2

#: The screen's own edge padding (one cell each side, see the `Screen` rule), so
#: the card's outer width can be clamped to the box it is actually painted in.
TOAST_SCREEN_PADDING_CELLS = 2


def toast_max_width(terminal_width: int) -> int:
    """The card's outer width for a terminal of ``terminal_width`` cells.

    The FLOOR is clamped by the box, not just by the reserve. A bare
    ``max(MIN, …)`` made the card 20 cells wide on a 16-cell terminal, and a
    card wider than the screen is hard-clipped by the compositor — which eats
    the ellipsis ``truncate_cells`` put there, so the one cue that text was cut
    is the first thing lost. Nothing may paint outside the screen's own edge
    padding, so that is the last word on width.
    """
    return max(
        1,
        min(
            TOAST_MAX_WIDTH,
            max(TOAST_MIN_WIDTH, terminal_width - TOAST_WIDTH_RESERVE),
            terminal_width - TOAST_SCREEN_PADDING_CELLS,
        ),
    )


#: The separator between a failure line's COMMAND and the reason that trails
#: it. ``McpManager._auth_required_text`` is the one composer that builds this
#: shape (``/mcp reauth notion — refresh unconfirmed``): the command first, so a
#: clamp can only ever eat the tail (design review D1/D4/D9), then `` — `` and
#: the reason.
_FAILURE_REASON_SEP = " — "

#: The lead of the transport family's copy (``manager.NETWORK_FAILURE_MARKER``).
#: Mirrored rather than imported: this widget renders an outcome and must not
#: reach into the SDK-backed MCP manager module for a string. Two facts make it
#: a reliable signal rather than a guess — the manager only ever composes it
#: WITH a host (its hostless stdio copy is asserted never to contain it), and
#: it is the same spelling the durable notice and the ``/mcp`` row print, which
#: is what makes one marker legible across all three surfaces (design reviews
#: D1-6).
#: The lead-ins a transport phrase puts before the host it names, in the order the
#: manager's own phrase table composes them (``_TRANSPORT_DETAIL_TEXT``: the
#: tokens are unreachable, timeout, dns, tls, closed). The order itself carries
#: no meaning — no lead is a prefix of another, so the first match is the only
#: match — but keeping it aligned makes the mirror reviewable side by side with
#: the table, and ``test_the_transport_phrases_and_the_host_mirror_agree`` pins
#: that every phrase in that table resolves its host through this tuple rather
#: than trusting either side to remember (review round 5, R5-1/R5-2).
#: WHY they are listed rather than searching the whole phrase for the server's
#: name: a short name (``net``, ``reach``, ``or``) occurs in the layer wording
#: itself, so a substring test drops the head for a server the phrase never names
#: — the D2-3 harm one step over (review round 4, R4-4).
_HOST_LEADS = (
    "cannot reach ",
    "no response from ",
    "cannot resolve ",
    "TLS handshake with ",
    "the connection to ",
)


def _phrase_host(text: str) -> str | None:
    """The host a transport phrase names, or ``None`` when it names none.

    ``None`` is also the answer for a phrase this table does not know, and the
    caller keeps the head there: naming the server twice is a smaller sin than
    naming it not at all.
    """
    for lead in _HOST_LEADS:
        _, marker, tail = text.partition(lead)
        if marker:
            # The host is the first token after the lead. What follows it is the
            # phrase's own tail (``(timed out)``, ``failed``, ``closed``).
            return tail.split(" ", 1)[0].strip() or None
    return None


_NETWORK_MARKER = "network: "

#: The failure glyph, mirrored from the notice spine (``NoticeBlock``'s ``error``
#: arm) rather than imported: this widget composes from an OUTCOME and does not
#: reach into the transcript widget, and the mirror is pinned by test. It marks
#: every row of the failure card, which is what stops a row of it being read as
#: the continuation of the transcript row it floats over (design round 2, D2-2).
_TOAST_FAILURE_GLYPH = "✗"

#: What a failure line must LEAD with for its tail to be a droppable REASON.
#: Deliberately the command prefix rather than "the text contains a dash": the
#: no-OAuth-endpoint challenge line (``notion rejected our credentials (401) —
#: set its API key or headers``) is a diagnostic whose second clause is half of
#: the statement, and it is explicitly out of this change's scope (design review
#: D10), so it must keep rendering exactly as it does today.
_COMMAND_LEAD = "/mcp "


def _network_group_line(names: list[str], max_cells: int) -> str:
    """``network: a, b`` — the shared-cause footer — or a COUNT when names do not fit.

    The marker, not ``failed (network): ``: the durable notice and the ``/mcp``
    row both print ``network: …``, so a reader who learns the marker from either
    one met a differently-shaped label here (design review D1-6). One spelling,
    and the head line above already states the failure (``MCP: 0 of 3 servers
    up``), so dropping the word costs nothing.

    The COUNT is the narrow-width fallback, and it is deliberate: the marker
    takes cells the names used to have, so the old clamp truncated the payload
    to nothing (measured at 28 columns, ``failed (network): l…`` where the base
    fitted ``failed: linear, not…``). The marker is the signal this change
    exists to add and the part that must survive; the names are still carried
    whole by the durable notice and by ``/mcp``, so a group that does not fit is
    reported as its count rather than as a one-letter ghost of a list (design
    review D1-3).
    """
    labelled = _NETWORK_MARKER + ", ".join(names)
    if cell_len(labelled) <= max_cells:
        return labelled
    counted = f"{_NETWORK_MARKER}{len(names)} {_plural(len(names), 'server')}"
    if cell_len(counted) <= max_cells:
        return counted
    # Not even the count fits: keep the marker and clamp the count, so the
    # shared cause still reads as the shared cause.
    return truncate_cells(counted, max(1, max_cells))


def _borrowed_signin_parts(text: str, name: str) -> tuple[str, str] | None:
    """``(owner, verb)`` from a BORROWED-SIGN-IN line, or ``None`` for any other text.

    The shape is ``"<owner>: /mcp login <name>"`` — a device name, a colon, then a
    command that is only valid ON that device
    (``network.credentials.messages.render_borrowed_signin``). Returned as the owner
    and the VERB rather than as one string, because the rungs below the whole-pair fit
    keep the owner and the verb while shedding the server name the command repeats
    from the row's own label.

    WHY A SHAPE TEST AND NOT A FLAG (review round 2, M1): the composer is called with
    ``(name, text, budget)`` and nothing else, and the family is the only text that
    puts a command after a colon-prefixed head. The recognition is deliberately TIGHT
    (exactly one space-free token, ``": "``, then the command lead) so no existing row
    can be re-shaped by accident: every other family either starts with the command
    (rungs 2/3 own those), starts with the ``network: `` marker, or carries no
    ``/mcp `` at all — and a text that merely MENTIONS a command later is left to the
    backstop, which is what it had before this rung existed.

    THE DESIGN ROUND TIGHTENED IT ONCE MORE, and the rewrite is why. The rungs below
    REWORD this tail rather than only choosing how much of it to show, so a text that
    merely LOOKED like the family — ``note: /mcp login other`` — would have had its
    words reshuffled by a rung written for a different failure. The command must
    therefore be exactly this row's own ``/mcp login <name>``: the composer is handed
    the failure dict's key and ``_auth_failure_text`` composes the text with that same
    name, so the rewrite is reachable only for the family's real spelling. Comparing
    the WHOLE command (rather than taking its last token as the argument) keeps that
    exact for a name that itself contains a space, where a token split would read the
    name's last word as the argument and the rank above it as the verb.
    """
    head, sep, command = text.partition(": ")
    if not sep or not head or " " in head:
        return None
    verb = f"{_COMMAND_LEAD}login"
    if command != f"{verb} {name}":
        return None
    return head, verb


def _fit_failure_line(name: str, text: str, max_cells: int) -> str:
    """``failed: <name> — <text>``, composed against the card's real budget.

    WHY a composer rather than the bare clamp that used to sit here: this row is
    ``failed: `` + name + `` — `` + the failure text, and the auth text names the
    server a SECOND time inside its command. The unconfirmed form is therefore
    ``45 + 2n`` cells for an ``n``-cell name against the card's 58 content cells
    (``60 - TOAST_PADDING_CELLS``, at any terminal 66 cells or wider), so it fits
    while ``n <= 6`` and the clamp then eats whatever sits at the END of the line
    — which for ``minerva-qa`` (10 cells) was 7 cells of the REASON at 100
    columns, and for ``launchdarkly`` (12) the command's own name argument at 44
    (design review round 3, D11: measured rows ``failed: minerva-qa — /mcp reauth
    minerva-qa — refresh unc…`` and ``failed: launchdarkly — /mcp reauth…``, the
    latter a command that errors if the user follows it).

    So the budget decides what gets SHED, not merely where the string is cut:

    * **Transport lines drop the head** — a ``network:`` line already names its
      server BY HOST, so ``failed: linear — network: cannot reach
      linear.example.com`` stacked two colons and said ``linear`` twice inside
      57 cells. The host is the identity the user acts on, so the head goes and
      the phrase keeps both the layer and the server (design review D1-2) — but
      only while the host really does carry the name: ``jira`` at
      ``https://mcp.acme.com/mcp`` names no part of itself in the phrase, so the
      head is kept there and the row reads ``failed: jira — network: cannot reach
      mcp.acme.com``, which is a pairing rather than the doubling D1-2 objected
      to (design review D2-3) — decided on the HOST the phrase names, not on the
      raw phrase: the gate asks :func:`_phrase_host` for the token after the
      layer's lead-in, so a short name that happens to appear in the wording
      itself (``net``, ``reach``, ``or``) is not mistaken for a name the host
      carries (review round 4, R4-4). The hostless stdio copy has no host and
      therefore keeps the head, which is why the marker (only ever composed WITH
      a host) is what selects this rung.
    * **Rung 1** — the whole row, whenever it fits. Two cells narrower than the
      corpus design review D9 verified: the detail row now opens on its own glyph
      (D2-2), and that glyph comes out of the same budget, so at the default
      58-cell card the 57-cell D9 row no longer fits rung 1. Measured, the copy
      that goes is the two cells of ``— `` (the row is 55 cells where it was 57,
      while the budget is 56 — the *shortfall* is one cell) and the ellipsis moves
      into their place, ``…(401) —…`` → ``…(401)…``. The pinned rows are
      re-measured at the painted width rather than left describing the pre-glyph
      one (review round 4, R4-3; round 5, R5-3).
    * **Rung 2** — the command, marked as having shed the reason. The reason is
      the right part to lose: it is the only piece that is not a command the
      user has to be able to type, and ``/mcp`` plus the durable transcript
      notice both carry it whole. The ``…`` is the same cue the 44-column card
      has always shown (D9 accepted it as marking the shed reason);
    * **Rung 3** — the command alone, for the widths where even the mark does
      not fit (a 51-cell terminal has a 43-cell card, exactly the width of
      ``failed: minerva-qa — /mcp reauth minerva-qa``). Without this rung the
      clamp cut the name's last character — the same D11 defect, one cell over.
    * **The borrowed-sign-in ladder** — the one family whose command does NOT lead
      its text: ``"<owner>: /mcp login <name>"`` (``render_borrowed_signin``, review
      round 2 M1). Its tail cannot be shrunk the way rung 2's can, because both halves
      are facts a borrower needs: the owner is WHERE the sign-in is, and a command
      with no owner is the local instruction this family exists to replace (a local
      grant silently wins over the borrow), while the server name the command ends on
      is already printed by the row's own label. So below the whole-pair fit the row
      keeps the owner and the command's head and drops that repeat
      (``failed: launchdarkly — damians-MacBook-Pro: /mcp login …``, design round 1,
      D1), and only when not even THAT fits does the command outrank the owner
      (``failed: linear — /mcp login linea…``, design round 1, D2 — the row base
      printed, and the reason both findings are one fix).
    * **Backstop** — the clamp, for a text that is not a command-with-reason
      (every plain diagnostic, the D10 challenge line, a 200-cell error) and for
      a name so long that not even the command fits on the row. Never worse than
      the behaviour it replaces.

    The D11 fall-through is 2 cells WIDER than it was, for the same reason, and
    that is a recorded COST rather than a claim of parity: at a 44-cell card the
    detail budget is 42 cells, so the row now reads
    ``failed: minerva-qa — /mcp reauth minerva-…`` — the command's own name
    argument truncated, a command that errors if followed — where before the
    glyph it showed ``failed: minerva-qa — /mcp reauth minerva-qa…`` whole. The
    rungs above are unchanged and the boundary simply moved (46/45 where it was
    44/43); what is NOT true any more is that the fall-through keeps the base's
    pixels at 8+ cell names on that card. A future maintainer weighing a glyph
    on this row should read this paragraph as priced: 2 cells is exactly one
    character of the name argument at the tight end.
    """
    if text.startswith(_NETWORK_MARKER) and name.lower() in (_phrase_host(text) or "").lower():
        # Case-insensitive on purpose: the host is lower-cased by the SDK/HTTP
        # layer while a configured name need not be, and a name that differs only
        # in case is still the name the user reads twice.
        return truncate_cells(text, max(1, max_cells))
    label = f"failed: {name} — "
    full = label + text
    if cell_len(full) <= max_cells:
        return full
    if text.startswith(_COMMAND_LEAD) and _FAILURE_REASON_SEP in text:
        command = text.split(_FAILURE_REASON_SEP, 1)[0]
        for shed in (f"{label}{command}…", f"{label}{command}"):
            if cell_len(shed) <= max_cells:
                return shed
    borrowed = _borrowed_signin_parts(text, name)
    if borrowed is not None:
        # THE BORROWED-SIGN-IN LADDER. What may NOT go first is the OWNER: it is
        # WHERE the sign-in lives, so a row that sheds it prints ``/mcp login
        # launchdarkly`` — the local instruction this family exists to replace, and
        # indistinguishable at a glance from a device whose own credential is dead
        # (design round 1, D1). What may go is the server name the command repeats
        # from the row's own label, and the ``…`` is not decoration: without it the
        # row would show ``/mcp login`` as though it were the whole command, which
        # answers ``usage: /mcp login <name>``. The mark is truthful here (the
        # argument really was elided) where trailing a COMPLETE command it read as a
        # broken one (D3). Measured against the widest card's 56-cell detail budget:
        # ``failed: launchdarkly — damians-MacBook-Pro: /mcp login …`` is 56 cells and
        # names both halves, while shedding the owner instead would have shed it for
        # every server name longer than 6 cells.
        owner, verb = borrowed
        with_owner = f"{label}{owner}: {verb} …"
        if cell_len(with_owner) <= max_cells:
            return with_owner
        # Below the owner rung the COMMAND outranks the owner, which is the repair
        # D2 asks for: this ladder used to end on ``full``, whose head is the owner,
        # so from 43 columns down the card read ``failed: linear — damians-MacBook…``
        # — a truncated machine name and no command at all, where base kept
        # ``/mcp login linea…``. The whole command is returned UNMARKED when it fits,
        # because a complete command with rung 2's ``…`` is the other half of D3.
        command_row = f"{label}{verb} {name}"
        if cell_len(command_row) <= max_cells:
            return command_row
        return truncate_cells(command_row, max_cells)
    return truncate_cells(full, max_cells)


def format_mcp_startup(
    outcome: McpStartupOutcome,
    max_cells: int = TOAST_MAX_WIDTH - TOAST_PADDING_CELLS,
) -> tuple[Text, int] | None:
    """The startup summary as ``(text, duration_ms)``, or ``None`` to stay quiet.

    ONE coalesced message, never one per server: the toast is an overlay over
    the user's work, so it says how much came up and how many tools that bought
    on the first line, and names what failed on the second. At most two lines.

    Multiple failures are NAMED but not explained here — the full error text per
    server would run to a paragraph, and it is already in the transcript notice
    and in ``/mcp``, both of which survive the dismissal. A single failure does
    carry its error, because that is the common case and the one where the fix
    is usually visible in the message ("command not found: gh").

    Returns ``None`` when there is nothing worth interrupting for; see
    :attr:`McpStartupOutcome.reportable`.
    """
    if not outcome.reportable:
        return None

    connected = len(outcome.connected)
    total = len(outcome.configured)
    tools = outcome.tool_count

    text = Text()
    text.append(f"{ICON_MCP} ", style=Style(color=theme_mod.semantic_color(_semantic(outcome))))
    if not total:
        # Discovery itself failed, so there is no server tally to report — the
        # config layer never produced one. "0 of 0 servers up" would be both
        # meaningless and quietly wrong about what broke.
        head = "MCP discovery failed"
    elif outcome.failed:
        head = f"MCP: {connected} of {total} {_plural(total, 'server')} up"
    else:
        head = f"MCP ready: {connected} {_plural(connected, 'server')}"
    if tools:
        head += f", {tools} {_plural(tools, 'tool')}"
    # ``- 2`` for the glyph and its trailing space, which the head shares a row
    # with: budgeting the full width here would let the first line wrap and turn
    # a two-line note into three.
    text.append(
        truncate_cells(head, max(1, max_cells - 2)),
        style=Style(color=theme_mod.semantic_color("fg")),
    )

    if outcome.failures:
        names = sorted(outcome.failures)
        # The detail row carries its own glyph too (see where it is appended), so it
        # is composed against the same 2 cells the head already pays — otherwise a
        # row sized to the full budget would wrap and take the card to three rows.
        detail_budget = max(1, max_cells - 2)
        if len(names) == 1:
            # Says FAILED, like the multi-server variant: `gh — command not
            # found: gh` never named the state, so the reader had to infer which
            # server the head line meant and read the name twice to do it. The
            # transport single-failure line is the one exception and it is
            # deliberate: its text opens on the marker (``network: …``) and
            # already names its server by host, which is why
            # :func:`_fit_failure_line` drops the head for that family (design
            # review D1-2). Every other family still opens on ``failed: ``.
            detail = _fit_failure_line(names[0], outcome.failures[names[0]], detail_budget)
        else:
            # Multiple failures are a LIST, and when they share one cause the
            # list is the wrong shape: naming nine servers that all say the same
            # thing buries the one fact the user can act on, which is that the
            # machine's connection is what is broken. So a group that is ENTIRELY
            # connectivity is labelled once instead — ``network: a, b`` keeps the
            # names (the user may care which servers are dark) while stating the
            # shared cause up front, in the SAME spelling the durable notice and
            # ``/mcp`` print. The marker is longer than ``failed: ``, so it spends
            # the same fixed budget: the clamp still truncates, and when even the
            # names cannot survive the clamp the line falls back to the count
            # (``network: 3 servers``) rather than to a one-letter ghost of a
            # name. The single-failure path above deliberately does NOT take this
            # branch — its text is the full ``network: …`` line, which already
            # names the network.
            if outcome.all_failures_are_network:
                detail = _network_group_line(names, detail_budget)
            else:
                detail = truncate_cells("failed: " + ", ".join(names), detail_budget)
        text.append("\n")
        # Every row of the card carries its own glyph, head and detail alike.
        # WHY the detail row needs one: the card FLOATS over the transcript, so a
        # row of it lands on a transcript row — measured at stand-down, the
        # notice's first row (``…linear.example.com — /mcp``) kept its dash under
        # the card's fill and the row read as ONE sentence:
        # ``…linear.example.com — network: linear, notion, slack`` (design round 2,
        # D2-2). A glyph at the card's left edge is the boundary that cannot be
        # read as a continuation of whatever it abuts, whatever width the row
        # under it happens to be; the alternative fixes (moving the card into the
        # screen's inset, or reserving rows for it) either clip the card or are
        # the layout reflow the toast LAYER exists to avoid.
        text.append(
            f"{_TOAST_FAILURE_GLYPH} ",
            style=Style(color=theme_mod.semantic_color("danger")),
        )
        text.append(
            detail,
            style=Style(color=theme_mod.semantic_color("danger")),
        )

    return text, TOAST_FAILURE_MS if outcome.failed else TOAST_DEFAULT_MS


def _semantic(outcome: McpStartupOutcome) -> str:
    """The toast's lamp colour, derived through the band's own rule so the two
    surfaces can never disagree about what state they are reporting."""
    return mcp_semantic(
        McpStatus(
            configured=len(outcome.configured),
            connected=len(outcome.connected),
            failed=outcome.failed,
            # No configured servers but a recorded failure IS the discovery
            # failure: the config layer never produced a list. Passing it keeps
            # the derivation total — the band reaches this state through the same
            # flag, so neither surface can tint it differently.
            discovery_failed=not outcome.configured and outcome.failed,
        )
    )


def _plural(count: int, noun: str) -> str:
    """``1 server`` / ``2 servers``. Only for real nouns — the band's ``MCP`` is
    an initialism and stays singular there."""
    return noun if count == 1 else f"{noun}s"


class Toast(Static):
    """The single toast slot: a filled card that hides itself on a timer.

    Mounted once and kept for the app's lifetime rather than mounted per
    message, so showing a toast never has to await a mount and there is no
    window in which two cards exist at once.
    """

    class Evicted(Message):
        """An owned card was REPLACED while it was still showing.

        The distinction this carries is "thrown away" versus "retired": a card
        that ran its timer out, or that the user clicked away, was delivered —
        they had their chance to read it. A card overwritten mid-display was
        not, and a caller that announces something ONCE needs to know the
        difference, because its record of "already told them" is otherwise
        spent on a card nobody saw.

        Concretely, the single slot is shared and ``yield_to_actionable`` only
        protects an incumbent that is :data:`TOAST_FAILURE_MS`-long. The MCP
        startup announce is a 5 s courtesy card, so a routine copy receipt
        evicts it (UX round 1, U2) — this is how its owner learns to announce
        again rather than treating the news as delivered.

        Carries the card's GENERATION as well as its owner, and the text for
        the reader's convenience only. The generation is the identity: an owner
        that raises a second card legitimately evicts its own first one, and
        matching on TEXT cannot tell "my stale card was dropped" from "my
        current card is the one that dropped it" whenever the same words recur.
        That is not hypothetical — a server that breaks, recovers and breaks
        again inside one card's 5 s produces A→B→A, so the queued
        ``Evicted(text=A)`` matches a record that has since come back to A and
        releases an announce the user is reading right now (review round 2,
        R2-3). :attr:`Toast.generation` exists for exactly this and says so:
        "two notices can word themselves identically".
        """

        def __init__(self, owner: object, text: str, generation: int) -> None:
            super().__init__()
            self.owner = owner
            self.text = text
            self.generation = generation

    def __init__(self) -> None:
        super().__init__("")
        # Hidden means ``display: none`` — zero rows, so an empty slot cannot
        # reserve a row of the transcript it overlays.
        self.display = False
        self._timer = None
        #: Whether what is showing is a notice the user must ACT on, as opposed
        #: to a receipt for something they just did. Guards the slot; see
        #: :meth:`show`.
        self._actionable = False
        #: A courtesy notice that arrived while an actionable one held the slot,
        #: as ``(text, duration_ms, owner)``. Shown when the slot frees; see
        #: :meth:`show` and :meth:`dismiss_toast`. The owner is an opaque tag
        #: supplied by the caller so a withdrawal can name its OWN held card
        #: (:meth:`withdraw`) — one slot serves every caller, and evidence
        #: about one gesture must not discard another's notice.
        self._deferred: tuple[str | Text, int, object | None] | None = None
        #: Who raised the card currently showing (see :meth:`show`), or None.
        self._owner: object | None = None
        #: Bumped by every :meth:`show`. Lets a caller name the card IT raised
        #: and act on it only while that card is still the one on screen — a
        #: message string cannot do this, because two notices can word
        #: themselves identically. See :attr:`generation`.
        self._generation = 0
        # The plain text currently showing. Kept alongside the renderable
        # because Textual's content accessor is a version-specific internal, and
        # "what is this toast saying" is a question both the tests and a future
        # caller are entitled to ask without reaching into the framework.
        self._message: str = ""

    def on_mount(self) -> None:
        self._refit()

    def on_resize(self, event) -> None:  # type: ignore[no-untyped-def]
        """Re-clamp after a terminal resize, so the cap tracks the width."""
        self._refit()

    @property
    def message(self) -> str:
        """What the card is saying right now; empty once dismissed."""
        return self._message

    @property
    def generation(self) -> int:
        """Which card is showing, as a value a caller can hold on to.

        A caller that raises a notice and may later want to withdraw it keeps
        this and compares before dismissing, so it can only ever retire its own
        card: any intervening ``show`` moves the counter. The alternative —
        matching on the message text — cannot tell two identically worded
        notices apart, which is how a composer edit came to dismiss the
        transcript's copy receipt (review round 2, F5).

        ``0`` while nothing has ever been shown, and unchanged by a ``show``
        that declined the slot.
        """
        return self._generation

    @property
    def content_cells(self) -> int:
        """Cells available to TEXT inside the card at the current width."""
        return max(1, toast_max_width(self.app.size.width) - TOAST_PADDING_CELLS)

    def show(
        self,
        text: str | Text,
        *,
        duration_ms: int = TOAST_DEFAULT_MS,
        yield_to_actionable: bool = False,
        owner: object | None = None,
    ) -> None:
        """Replace whatever is showing, and re-arm the dismissal timer.

        Replacement is the point: the previous timer is stopped before the new
        one is set, so a second toast can never dismiss the first one's
        successor early.

        ``yield_to_actionable`` marks a caller as a COURTESY receipt — news the
        user already knows, because they are the one who just did the thing.
        Such a card stands down while an actionable notice is up rather than
        taking the slot. The single slot was sized for startup-scale events;
        once a routine gesture can write it (the copy receipt), an MCP failure
        naming a server and an error the user has not read yet could be evicted
        by a drag in the composer — and startup is exactly when someone is
        typing their first prompt (design round 1, D2). The gesture's own
        feedback is the highlight and the clipboard; the failure has no second
        chance to be seen.
        """
        if yield_to_actionable and self._actionable:
            # Held, not dropped. A deferred receipt is still an acknowledgement
            # the user is owed: the copy really happened, and without this the
            # gesture goes entirely unacknowledged — the failure is dismissed
            # and nothing ever says the text was taken (design round 2, D9).
            # Only the LATEST is kept: an older receipt is superseded news, and
            # a queue of them would march the card down the screen, which is
            # the stacking this widget exists to avoid.
            self._deferred = (text, duration_ms, owner)
            return
        # A SHOWING card is being thrown away rather than retired, so its owner
        # is owed the news that the interruption it asked for never landed. See
        # :class:`Evicted`. Only OWNED cards are reported: an unowned card has
        # nobody to tell, and posting for one is traffic with no reader.
        #
        # Captured BEFORE the state below is overwritten, but posted AFTER every
        # guard that can still decline the slot, so the notice is true by
        # construction rather than by the current guard ordering: any early
        # return added between here and the replacement would otherwise announce
        # an eviction that never happened (review round 2, R2-4).
        evicted = (
            self.Evicted(self._owner, self._message, self._generation)
            if self.display and self._owner is not None
            else None
        )
        self._deferred = None
        self._stop_timer()
        self._generation += 1
        #: Who raised the card now showing, for the same reason the deferred
        #: tuple carries one: a caller may only withdraw its own.
        self._owner = owner
        #: Only an actionable notice claims the slot against a courtesy one.
        #: Set from the DURATION rather than a severity name, for the same
        #: reason the durations are: `TOAST_FAILURE_MS` is the app's one marker
        #: for "the user has to act on this".
        self._actionable = duration_ms >= TOAST_FAILURE_MS
        self._message = text.plain if isinstance(text, Text) else text
        self.update(text)
        # `dismiss_toast` resets the inline pointer before hiding; a reused
        # toast has to re-arm the whole-card click affordance with its timer.
        self.styles.pointer = "pointer"
        self.display = True
        self._refit()
        self._timer = self.set_timer(duration_ms / 1000, self.dismiss_toast)
        if evicted is not None:
            self.post_message(evicted)

    def withdraw(self, owner: object) -> None:
        """Retire ``owner``'s card, whether it is SHOWING or still held.

        One entry point for both, because a caller withdrawing a claim should
        not have to know which state its card reached — and getting that wrong
        is a real bug rather than an inelegance: a receipt that was deferred
        and then promoted when the slot freed became unretirable, so an edit
        could no longer falsify it (review round 4).

        Ownership is the whole check. The slot is shared, so an unqualified
        withdrawal lets evidence about one gesture discard another's notice
        (review round 4, F14). ``None`` is not an owner: it is the tag every
        card that named no owner carries, so accepting it here would retire an
        unread MCP failure on a one-word mistake that typechecks and passes the
        suite — D2 restored for the third time (review round 5, F17).

        **The hold is dropped FIRST.** ``dismiss_toast`` promotes whatever is
        held, so dismissing first would raise the very card being withdrawn and
        then find the hold already consumed.

        This bites only when ONE owner has a card showing and another of its
        own held, which today cannot happen: holding requires the showing card
        to be actionable, and the only owned card the app raises is a copy
        receipt at ``TOAST_DEFAULT_MS``. So the order is defensive, not a live
        fix — it is the right order the moment any owner raises an actionable
        card, and the test that pins it constructs that state directly rather
        than waiting for a caller to make it reachable (review round 5, F15;
        corrected in round 6, F19 — the earlier note claimed the shipped
        failure-plus-copy state, where the owners differ and the swap is in
        fact harmless).
        """
        if owner is None:
            raise ValueError("withdraw() needs an owner; None is every unowned card")
        self.drop_deferred(owner)
        if self.display and self._owner is owner:
            self.dismiss_toast()

    def drop_deferred(self, owner: object) -> None:
        """Forget a held card of ``owner``'s that stopped being worth showing.

        The counterpart to the hold in :meth:`show`: a deferred notice is news
        waiting for a slot, and news can go stale before it gets one. The copy
        receipt does exactly that \u2014 the text it describes can be typed over
        while an MCP failure is still holding the slot \u2014 and a card that is
        already false when it is painted is worse than one that never appears.

        Withdraws only what ``owner`` put there. The slot is shared, so an
        unqualified drop let evidence about ONE gesture discard another's held
        card: a composer edit threw away a transcript copy's receipt, which was
        still perfectly true (review round 4, F14). Same rule, and the same
        failure, as the showing card's generation check.

        Idempotent, and silent when nothing of theirs is held: a caller
        withdrawing a claim should not have to know whether it was ever queued.

        ``None`` is refused for the same reason :meth:`withdraw` refuses it.
        """
        if owner is None:
            raise ValueError("drop_deferred() needs an owner; None is every unowned card")
        if self._deferred is not None and self._deferred[2] is owner:
            self._deferred = None

    def dismiss_toast(self) -> None:
        """Hide the card and drop its timer (idempotent).

        Named ``dismiss_toast`` rather than ``dismiss`` because ``Widget`` and
        ``Screen`` already use ``dismiss`` for modal results, and shadowing it
        on a plain widget is how a future modal refactor breaks quietly.
        """
        self._stop_timer()
        # The CSS makes the whole visible card a hand-pointer target. Reset
        # it inline before hiding: a timer/click dismissal under a stationary
        # pointer otherwise leaves the terminal's OSC 22 shape latched until
        # the next physical mouse move.
        self.styles.pointer = "default"
        self.display = False
        self._message = ""
        self._actionable = False
        # Hygiene, not logic: the only reader of `_owner` is gated on
        # `display`, which is now False, and a promotion overwrites it a moment
        # later anyway. Cleared so a hidden card does not sit there claiming an
        # owner — no test can distinguish it, and it should stay.
        self._owner = None
        self.update("")
        # The slot is free, so a receipt that deferred to this card gets its
        # turn — the acknowledgement is late rather than lost. Read and cleared
        # before the call because `show` writes the field itself, and the
        # actionable hold is already released above, so this one cannot defer
        # again and recurse.
        deferred, self._deferred = self._deferred, None
        if deferred is not None:
            text, duration_ms, owner = deferred
            self.show(text, duration_ms=duration_ms, owner=owner)

    def on_unmount(self) -> None:
        """Teardown must not leave a live timer behind (see the module note)."""
        self._stop_timer()

    def on_click(self, event) -> None:  # type: ignore[no-untyped-def]
        """A click dismisses the card early.

        The timer is a floor on how long the notice is READABLE, not a sentence
        the user has to serve: the failure variant holds ten seconds over the
        transcript, and a reader who is done with it should get their screen
        back. The mouse rather than a key: ``CommandPicker.on_click`` already
        establishes click-to-act as this app's affordance, and Esc is already
        spoken for as the picker's "not now".

        ``event.stop()`` because the toast floats on its own layer over the
        transcript — letting the click through would scroll or focus whatever
        happens to sit beneath it, which is not what the user aimed at.
        """
        event.stop()
        self.dismiss_toast()

    def refit(self) -> None:
        """Re-anchor an unchanged card when the containing viewport resizes."""
        self._refit()

    def _card_width(self) -> int:
        """The card's outer width for the message it is currently showing.

        Measured from the TEXT rather than read back from ``outer_size``: the
        offset below is applied in the same pass that shows the card, and at
        that point the layout has not run, so ``outer_size`` still describes the
        previous message. The card is ``width: auto``, so this is the same
        arithmetic Textual will do — longest line plus the padding, capped.
        """
        cap = toast_max_width(self.app.size.width)
        if not self._message:
            return cap
        longest = max(cell_len(line) for line in self._message.split("\n"))
        # The floor is raised INSIDE the cap, so the screen box still has the
        # last word on width (#170, and see ``TOAST_MIN_CARD_WIDTH``): a card
        # wider than the terminal is hard-clipped by the compositor, which eats
        # the ellipsis that says the text was cut.
        return max(1, min(cap, max(TOAST_MIN_CARD_WIDTH, longest + TOAST_PADDING_CELLS)))

    def _refit(self) -> None:
        """Clamp the card, then pull its HOST over to hug it.

        The host used to be ``width: 1fr``. A widget owns its whole region, so a
        full-width host on the toast layer blanked every column of every row it
        covered — the card painted 35 cells of notice and the host erased the
        other 59 cells of transcript with it. Sizing the host to the card and
        offsetting it to the right edge is what confines the damage to the cells
        the notice actually occupies.
        """
        width = self._card_width()
        cap = toast_max_width(self.app.size.width)
        self.styles.max_width = cap
        # Where the floor's slack goes (design round 1, D3). The floor buys a
        # stable left edge and pays for it in padding, and left-aligned that
        # padding is ALL trailing: `copied 2 lines` came out 1 left / 9 right and
        # read as text that failed to fill its box rather than as a sized card.
        # Centring splits it (5/5) and costs nothing on a message that already
        # fills the card, where there is no slack to divide.
        #
        # ONE-ROW messages only, which is the whole reason this is computed here
        # rather than declared as `text-align: center` in the tcss. A card that
        # paints more than one row is read as a block down a shared left edge —
        # the MCP startup summary is a head plus a `failed: …` detail line — and
        # centring each row against its own length staggers them, which is worse
        # than the trailing slack this fixes.
        #
        # A message reaches two rows two ways, and the test is on the ROWS rather
        # than on either cause. An explicit newline is the obvious one. WRAPPING
        # is the one that bit: `\n not in message` let any message past the text
        # budget take the centred branch and stagger, and it is reachable from a
        # real caller — the MCP auth notice (`OperatorApp.on_auth_required`) is
        # built untruncated from a server name, so `⊙ MCP <name> needs
        # authorization — run /mcp auth to reconnect it` crosses 58 cells even
        # for a two-letter name (measured `leads=[1, 29]`, and `[2, 17]` for
        # `github-enterprise-server`). That is the failure variant, held for
        # `TOAST_FAILURE_MS` precisely because the user has to read a command out
        # of it (review round 2, F4).
        #
        # The budget is the card's own text box, so this asks the same question
        # the wrap will: does the longest line fit on one row of THIS card?
        text_cells = max(
            (cell_len(line) for line in self._message.split("\n")),
            default=0,
        )
        one_row = "\n" not in self._message and text_cells <= cap - TOAST_PADDING_CELLS
        self.styles.text_align = "center" if one_row else "left"
        # The floor is written onto the WIDGET as well, and it has to be: the
        # card is `width: auto`, so Textual sizes it to its text and `_card_width`
        # alone would only move the offset — widening the gap on the left while
        # the right edge crept in, which is the same twitch mirrored (#170).
        # `min_width` makes the card itself hold the floor, and the offset above
        # is then computed from the same number, so the two cannot disagree.
        #
        # Clamped by `cap` rather than set raw, so the floor can never ASK for
        # more than the screen box allows. This is deliberately belt-and-braces:
        # measured on the pinned Textual (8.2.8), `max_width` already wins over
        # `min_width` — `min_width=24, max_width=18` renders 18 — so the raw
        # constant would in fact be clipped correctly today, and the load-bearing
        # clamp is the `min(cap, ...)` inside `_card_width`, which decides the
        # offset. The clamp stays because that precedence is an undocumented
        # implementation detail of the layout engine rather than a promise: if it
        # ever inverts, an unclamped floor paints past the screen's edge padding
        # on a terminal narrower than 26 cells, which is exactly the failure
        # `test_the_card_stays_inside_a_terminal_narrower_than_the_floor` pins.
        # `test_the_floor_never_asks_for_more_than_the_box` asserts this
        # resolved value directly, because a rendered-region assertion cannot
        # see the difference while the engine is masking it.
        self.styles.min_width = min(TOAST_MIN_CARD_WIDTH, cap)
        parent = self.parent
        # The HOST is offset, never the screen: a Toast mounted straight onto the
        # screen would otherwise shift the whole app sideways, which is a far
        # louder bug than a left-aligned toast.
        if parent is not None and not isinstance(parent, Screen):
            # Right-aligned by offset rather than by `align-horizontal`, which
            # cannot right-align a host that is only as wide as its child.
            # ``- TOAST_SCREEN_PADDING_CELLS`` lands the card's right edge on the
            # screen's own inset instead of on the terminal's last column.
            parent.styles.offset = (
                max(0, self.app.size.width - TOAST_SCREEN_PADDING_CELLS - width),
                0,
            )

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
