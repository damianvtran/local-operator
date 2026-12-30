"""Input editor — TextArea inverted to chat semantics.

Textual's TextArea defaults to newline-on-Enter; this product wants
submit-on-Enter. The subclass inverts that and takes the terminal key idioms:

- ``Enter`` submits (posts :class:`EditorSubmitted`); with the command picker
  open it first completes the highlighted command, THEN submits
- ``Shift+Enter`` inserts a newline
- ``Ctrl+C`` copies a live range (posts :class:`EditorCopied`); with no range
  it posts :class:`InterruptRequested` (abort the turn) — never exits
- ``Ctrl+D`` or ``Cmd+D`` on an EMPTY buffer quits; on a non-empty
  buffer either chord deletes forward
- ``Up``/``Down`` move the picker's highlight while it is open; otherwise they
  cycle prompt history when the caret sits at the top/bottom edge of the
  buffer, and inside the text they keep their cursor-move meaning
- ``Tab`` completes the highlighted command WITHOUT submitting
- ``Esc`` dismisses the picker, leaving the typed text alone
- ``Option+←``/``Option+→`` (``Ctrl+←``/``Ctrl+→`` off macOS) move the caret by
  WORD, and the ``Shift`` variants select by word. Every encoding a terminal
  can emit for that chord works, including the ``Esc``-prefixed one that used
  to abort the turn; see :meth:`_on_key`'s escape-coalescing block
- ``!`` on an EMPTY composer enters shell mode (the bang is consumed, not
  typed). Enter then runs the buffer as a local shell command instead of
  sending a prompt; Esc or backspace on an empty shell-mode buffer leaves
  the mode. omp and opencode both ship this gesture; the dedicated-mode
  half is opencode's (caret-at-start ``!`` flips a mode, Esc/backspace
  empty leaves it) and the submit-of-a-leading-bang half is omp's, so a
  history recall of ``! ls`` still runs as a command.

Key interception happens in :meth:`_on_key`, which runs BEFORE TextArea's
document-insert path, so a handled key never reaches the buffer. Unhandled
keys fall through to the stock editor behavior.

A drag over the composer SELECTS and does not copy. The transcript copies on
release because a highlight there is read-only text being taken; in the
composer a highlight is usually the first half of a retype or delete, so
copying on release clobbered the clipboard with text the user was discarding.
The copy gesture is explicit: highlight, then Ctrl+C — :meth:`_on_key` routes
the press to :meth:`action_copy` while a real range is live. See
:meth:`Editor._copy_drag` for why no other key can carry it.

Every way of MAKING that highlight has to produce a document selection, since
that is the only state :meth:`action_copy` can read. Three do: a drag, the
shift+arrow/shift+end family ``TextArea`` already binds, and — since
:meth:`_on_click` — double-click for the word and triple-click for the line.
The click chain was the gap the field report found: Textual answers it with a
SCREEN selection, which a ``TextArea`` can neither paint nor copy, so the
gesture users reach for first in an input box highlighted nothing and the
Ctrl+C that followed cleared the draft instead of copying.

``cmd+C`` reaches this widget on SOME terminals, and whether it does is a
property of the terminal rather than of this code. An earlier revision of this
docstring asserted it "cannot be made to" work; that was measured only against
Terminal.app and is FALSE for the terminal the defect was reported from.

The mechanism is the kitty keyboard protocol, which encodes every key as
``CSI <codepoint> ; <modifiers> u`` with modifiers ``1 + bitmask`` and
**Super=8** — so Cmd+c arrives as ``ESC[99;9u`` and Cmd+v as ``ESC[118;9u``.
Textual's ``linux_driver`` already pushes the flags that ask for this
(``ESC[>25u``), so the keys arrive with no driver change here. **Ghostty and
Terminal.app are the two this project measured**, one on each side of the
line; the rest are reported by their own projects and are orientation, not
tested coverage. Reported to implement it: kitty, Ghostty 1.0+, WezTerm
(opt-in), foot, Alacritty 0.13+, contour, xterm.js (opt-in), and more recently
iTerm2 and Windows Terminal. Reported NOT to: **Terminal.app**, xterm, urxvt,
st, PuTTY, Konsole, VTE/GNOME Terminal.

In Terminal.app the two chords deliver ZERO bytes and are unreachable by any
application, so ``Ctrl+C``/``Ctrl+V`` remain the portable baseline and the only
keys this widget can promise everywhere. Both chords are therefore bound: the
Ctrl pair works on every terminal, and the Cmd pair is bound IN ADDITION where
the terminal forwards it. Neither replaces the other. See
``docs/evidence/cmd-chords/MEASURED.md`` for the byte captures behind each
claim.

Because the Terminal.app failure is SILENT — the terminal eats the key, so a
Mac user reaching for cmd+C there sees no toast, no flicker, nothing — the
portable key is advertised where a user will actually meet it: one entry in
``TIPS`` (``widgets/welcome.py``), the splash's rotating hint row. This
paragraph is documentation for us and reaches no user; the tip is the surface
(design round 1, D4, and agent review round 1, R1-6, which caught the docstring
being described as though it were discoverability).

The caret is SOLID and never blinks, and on an EMPTY composer it gets a cell of
its own to the left of the placeholder rather than inverting the placeholder's
first letter; see ``cursor_blink`` in :meth:`__init__` and :meth:`render_line`.

The editor OWNS its :class:`CommandPicker` (built in ``__init__``, mounted by
the app as a sibling below the input row, since the picker must draw outside
the chevron+editor row). One picker always exists, so every completion path —
Tab, Enter, mouse click — runs through the same code with no "no picker
attached" variant to keep in step.

The picker under the field serves two lists. While the command WORD is open it
offers commands; once the word is terminated by a space, ``/model`` hands the
model picker its query and every command the registry marks as taking a value
(``SlashCommand.arguments``) puts the SAME command picker into argument mode
over that command's values — providers for ``/login``, modes for
``/approvals``, this model's rungs for ``/effort``. Which one is live is
decided by parsing the buffer (``slash_context`` versus ``slash_argument``), so
two lists can never be open at once.

Nothing here filters what may be SUBMITTED. The list ranks what is typed and
offers a completion; a user who knows the value types it and presses Enter, and
never sees the difference.
"""

from __future__ import annotations

import asyncio
import base64
import os
import re
import secrets
import shlex
import time
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from stat import S_ISREG
from typing import Callable

from rich.cells import cell_len
from rich.segment import Segment
from rich.style import Style as RichStyle
from textual import events
from textual.actions import SkipAction
from textual.binding import Binding
from textual.content import Content
from textual.expand_tabs import expand_tabs_inline
from textual.geometry import Offset
from textual.message import Message
from textual.strip import Strip
from textual.style import Style as ContentStyle
from textual.widgets import TextArea
from textual.widgets.text_area import Edit, EditResult, Selection

from local_operator.clipboard import (
    MAX_CLIPBOARD_READ_BYTES,
    SCRATCH_NO_SPACE,
    read_clipboard,
)
from local_operator.harness.types import ImageContent
from local_operator.i18n.keys import tui_composer as _composer_keys
from local_operator.i18n.text import register_refresh, tr
from local_operator.imaging import bound_image_for_model
from local_operator.media import ImageInfo, sniff_image, sniff_image_file
from local_operator.sigils import at_token_spans, skill_mentions, split_token
from local_operator.tui.autocomplete import ArgumentMode, SlashCommand
from local_operator.tui.autocomplete import file_completion_token as at_token
from local_operator.tui.widgets.command_picker import (
    CommandPicker,
    CompletionMode,
    PickerMode,
    completion_for,
    ghost_for,
    skill_scan_region,
    skill_token,
    skill_token_spans,
    slash_argument,
    slash_argument_context,
    slash_context,
    slash_token_span,
    slash_word,
)
from local_operator.tui.widgets.model_picker import ModelPicker, ModelRow

#: Refused above this, as a plain text paste. Providers cap an image at 5 MB of
#: base64, which is 3.75 MB of bytes; 4 MB of source is comfortably inside that
#: after the 4/3 inflation and still holds any screenshot. The point is that
#: the refusal happens HERE, where it is one visible path in the composer the
#: user can act on, rather than as a provider 400 mid-turn.
MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024

#: How long a clipboard read may run before the composer says it is working.
#:
#: Under this, the pause is short enough to read as key latency and a card
#: would flicker through the shared notice slot on every paste. Over it, the
#: composer is visibly unresponsive and owes the user an explanation: measured
#: reads on a loaded machine are 1.3-2.0 s for an ordinary screenshot, against
#: a 2.0 s hard ceiling (ux round 1, U3).
#:
#: 350 ms is above the ~100 ms threshold at which an interface stops feeling
#: instant and below the fastest real read observed, so a healthy idle-machine
#: paste (0.26 s) still says nothing at all.
PASTE_READING_NOTICE_DELAY_S = 0.35

#: How long the in-flight card stays up once raised, however fast the read then
#: finishes.
#:
#: Without it a read landing just past the delay above shows the card for the
#: few milliseconds between the timer firing and the read returning \u2014 measured
#: at ~42 ms for reads near 400 ms (design round 2, D10). A card that appears
#: and vanishes inside one frame reads as a glitch rather than as an
#: explanation, which is worse than never showing it: the user cannot read it,
#: but they do see something flicker.
#:
#: 400 ms is long enough for the card to be legible at a glance and short
#: enough that it is gone before a user who pasted successfully looks away from
#: their own text. It only ever DELAYS the retirement, never the paste itself:
#: the marker or text lands the instant the read returns, and only the card
#: lingers.
#:
#: The floor binds on the attach / retire-in-finally routes. Failure
#: notices that ``Toast.show`` a replacement card early are not held to
#: it — the slot stays occupied, so there is no flash to prevent. "The
#: floor guarantees 400 ms" is therefore a statement about the progress
#: card's own lifetime, not about every notice that can occupy the slot
#: (issue #422).
PASTE_READING_NOTICE_MIN_S = 0.4

#: How a clipboard read that never HAPPENED is named on
#: :class:`EditorPasteEmpty`, keyed by the reason
#: :mod:`local_operator.clipboard` records.
#:
#: A mapping rather than a branch per reason because the two ends are named for
#: different things on purpose: the module names the CAUSE (``"no-space"``),
#: which is what a log reader needs, and the message names the READ
#: (``"read-no-space"``), which is what a user needs — one of them is about a
#: filesystem and the other is about a paste. The default covers every other
#: reason, including the ones this module cannot classify, so a new reason
#: added to the clipboard lands on the honest generic notice rather than
#: falling through to "the clipboard was empty".
_CLIPBOARD_READ_FAILURE_REASONS = {SCRATCH_NO_SPACE: "read-no-space"}
DEFAULT_CLIPBOARD_READ_FAILURE_REASON = "read-failed"

#: A paste is treated as paths only if EVERY segment looks like one. Requiring
#: a separator is what keeps prose out: "see screenshot.png" splits into two
#: segments, one of which has no `/`, so the whole paste stays text.
_PATH_SEGMENT = re.compile(r"^(?:~|\.{0,2}/|/)")


#: The composer's row budget - `Editor { max-height: 8 }`
#: (local_operator.tcss:441-444), which is the ONLY height constraint on the
#: field. Read from the tcss rather than invented, so a layout change that
#: reserves a row moves the threshold with it instead of leaving a magic number
#: silently out of agreement with the stylesheet.
COMPOSER_ROWS = 8

#: Collapse only when a paste overruns the field by enough that scrolling back
#: is the only way to see the draft. At 1x, a 9-line snippet pasted to be
#: EDITED would collapse, and the expand action would become routine - which is
#: the signal that the default is wrong. 2.5x leaves short snippets alone and
#: still catches the logs and diffs this exists for.
COLLAPSE_ROWS = COMPOSER_ROWS * 5 // 2

#: How many rows the PASTE ITSELF must occupy before it is eligible at all.
#:
#: The prospective total is the right question ("does the draft still fit?") but
#: it is not sufficient, because it says nothing about WHICH text overflowed.
#: Once a draft is already past the budget every subsequent paste overruns it,
#: so a two-character paste into a 20-row draft was chipped: the composer GREW
#: by seventeen characters and hid two characters of visible text behind a
#: marker naming them. It reproduced one keystroke after the escape hatch, too -
#: expand a 300-line paste, paste one word, and that word collapsed (review
#: round 1, MAJOR 1).
#:
#: Half the field is the floor because that is the smallest paste that can
#: plausibly be what pushed the draft out of view. Below it the draft was
#: already too tall on its own, and chipping the newcomer hides the wrong text
#: while making the buffer longer than leaving it alone would have.
MIN_PASTE_ROWS = COMPOSER_ROWS // 2


#: One attachment marker, of EITHER payload shape. The number is the key into
#: ``Editor._attachments``; the tail (``, 1568x200``, ``, 240 lines``) is a
#: label for the user and is matched loosely so changing it later cannot orphan
#: every marker already in a draft.
#:
#: Also the ATOMIC unit for editing: backspace and delete take the whole marker
#: rather than a bracket, because a half-eaten ``[Image #2, 1568x20`` is neither
#: text the user meant nor a reference anything can resolve.
#:
#: The tail excludes ``[`` as well as ``]``: the app only ever writes ``WxH`` or
#: a paste size there, so a bracket inside one can only mean the tail ran past
#: its own marker into the next. Without that, deleting the closing bracket of a
#: stale marker sitting in front of a live one merged the pair into a single
#: match whose start is not where the live marker begins - the chip vanished for
#: ten keystrokes of an ordinary cleanup while the image stayed attached and
#: sent, and the live marker dropped out of the atomic set (design round 20,
#: D12). It holds across the MIXED pair too - ``[Image #1, 10x20][Paste #2, 12
#: lines]`` is two matches, never one - which is the same property re-armed by a
#: second payload type. It also states the assumption `cite`'s ``str.find``
#: already relies on: a marker cannot contain another marker.
#:
#: NAMED groups, not positional. ``match.group(1)`` meant "the number" at every
#: site in this file and one in ``app.py``, and adding the ``Image|Paste``
#: alternation would have silently made it mean "the kind" at all of them - a
#: rewrite with no type error and no failing test until an index came back as
#: ``'Image'``. Naming the groups makes the conversion mechanical instead.
#: ``Credential`` joins the alternation rather than getting a grammar of its
#: own: the number space is SHARED (see :func:`_marker_indices`), so a parser
#: that could not see ``[Credential #1, 64 chars]`` would hand out ``#1`` again
#: to the next image and bind two payloads to one citation. Everything that
#: keys on the NUMBER — the chip, the atomic-token gate, the release rule — is
#: payload-agnostic and therefore correct for a credential for free; the places
#: that must differ discriminate on the PAYLOAD TYPE
#: (:class:`PastedCredential`), never on this ``kind`` group.
ATTACHMENT_MARKER = re.compile(
    r"\[(?P<kind>Image|Paste|Credential) #(?P<index>[1-9]\d*)(?:,[^\]\n\[]*)?\]"
)


#: The IMAGE half of the grammar, for the one consumer that must keep counting
#: images ONLY: ``_append_image_blocks`` labels transcript image blocks from the
#: prompt's citations (app.py:12391-12393), and a ``[Paste #2]`` between two
#: image markers would shift every label one to the right - the positional bug
#: review round 2 (F9) already fixed once. Everything else in this file uses
#: :data:`ATTACHMENT_MARKER`, because everything else keys on the NUMBER and the
#: number space is shared.
IMAGE_MARKER = re.compile(r"\[Image #(?P<index>[1-9]\d*)(?:,[^\]\n\[]*)?\]")


#: Appended to a marker whose image was downscaled on the way in. One glyph,
#: two cells, and it buys back most of what the honest label costs: every 16:9
#: screenshot now bounds to the same 1024x576, so three different captures
#: pasted together would otherwise read as three identical markers where the
#: source dimensions had told them apart (design round 1, D1). It also answers
#: the question the number itself provokes — "why is this not the size I
#: pasted?" — which no bare figure can.
#:
#: Chosen over spending width on both sizes: the marker sits inline in the
#: user's prompt text and is an atomic editing unit, so it has to stay short.
#: ``ATTACHMENT_MARKER`` already matches it, since the tail is matched loosely for
#: exactly this kind of later change.
RESIZED_MARK = " ↓"


#: How long a BARREN multi-click keeps the next Ctrl+C off the interrupt rung.
#:
#: The claim has to outlive the gesture by long enough for a hand to move from
#: mouse to keyboard and no longer. Measured against the app's own reflex
#: budget: `CLICK_CHAIN_TIME_THRESHOLD` is 0.9 s for a pair of CLICKS, and this
#: is the same order of reaction for the press that follows them.
#:
#: The bound is the whole safety property. A permanent flag would be D17 again —
#: the composer holding a stale claim, the interrupt silently diverted, and the
#: exit ladder unreachable for a user who has forgotten they ever clicked. When
#: it expires, Ctrl+C means exactly what it means on an untouched composer.
BARREN_CLICK_WINDOW_S = 1.5


#: How far a second click may drift and still read as ONE gesture.
#:
#: Textual's chain needs an EXACT cell match, so a fast pair one column apart is
#: two singles (design round 2, D2-1). Two cells is the jitter of a hand on a
#: trackpad, not a deliberate move to another word: at three or more the user is
#: plausibly placing a second caret somewhere else, and this must not swallow
#: that. It only suppresses one interrupt press; it never makes a selection.
#:
#: A RADIUS, applied as `max(abs(dx), abs(dy))`. Read against `Offset.clamped`
#: it was one-sided on both axes — negatives became zero, so any leftward or
#: upward drift measured as no drift at all and armed the claim from arbitrarily
#: far away (agent review round 3, R3-2).
_NEAR_MISS_CELLS = 2


#: How long after a first click a second may land and still read as ONE gesture.
#:
#: Deliberately WIDER than `CLICK_CHAIN_TIME_THRESHOLD` (0.9 s), which is the
#: window Textual's own chain uses. This branch is gated on its own constant
#: because it measures elapsed time from a LATER instant than the chain does:
#: `_on_click` runs after mouse-up and dispatch, a consistent +25 to +28 ms
#: later. Sharing the chain's number therefore closed the protective window ~26
#: ms BEFORE the window it protects, leaving a ~20 ms band where a pair got
#: neither a selection nor protection (design review round 3, D3-1).
#:
#: The margin makes protection OUTLIVE selection by design rather than racing
#: it. It costs nothing when the pair did chain — a chained click never reaches
#: this branch — so the only presses it can absorb are ones that already
#: produced no range.
_NEAR_MISS_WINDOW_S = 1.0


def _was_downscaled(bounded: ImageInfo, source: ImageInfo) -> bool:
    """Did the bound make the image SMALLER, as opposed to merely different?

    Compares pixel counts rather than the ``WxH`` strings. A portrait phone
    photo inside the bounds is EXIF-rotated on the way in, so its dimensions
    change (3024x4032 from 4032x3024) while not one pixel is lost — and a naive
    string comparison marked it ``↓``, asserting a shrink that never happened
    (review round 2, F8). The mark is a claim about fidelity, so it has to be
    tested as one.
    """
    if not source.width or not source.height or not bounded.width or not bounded.height:
        return False
    return bounded.width * bounded.height < source.width * source.height


def _bounded_dimensions(payload: bytes, info: ImageInfo) -> str:
    """The marker's label: ``WxH`` of the bytes actually attached.

    Read back from the BOUNDED payload rather than carried over from ``info``,
    which describes the file on disk. Once the paste path started resizing,
    reusing the source dimensions would print a marker claiming 2560x1440 next
    to a 1024x576 attachment — a receipt for something that was never sent.

    Carries :data:`RESIZED_MARK` when the two differ, so the label still
    distinguishes one paste from another and says why the number moved.

    A header sniff and not a decode: :func:`sniff_image` reads a fixed prefix,
    so this costs microseconds and cannot be made expensive by the payload. It
    is also applied to bytes this process just produced, so failure is not
    expected — but it stays best-effort anyway, degrading to the source label
    and then to no label at all, because a marker is a convenience and must
    never be the reason an attachment is lost.
    """
    bounded = sniff_image(payload)
    if bounded is None or not bounded.dimensions:
        return info.dimensions
    if _was_downscaled(bounded, info):
        return f"{bounded.dimensions}{RESIZED_MARK}"
    return bounded.dimensions


#: How many lines of a paste are SAMPLED to decide whether it is a file drag.
#:
#: A pure COST bound, and nothing else. It caps the shlex parse on the keystroke
#: that pasted, the same job the 4096-character bound does in
#: :func:`_pasted_paths`, without which a 20,000-line paste would be tokenised
#: inside the key handler.
#:
#: It must never decide the VERDICT. An earlier revision returned "not a drag"
#: past this length, which flipped the guard from protective to permissive at
#: exactly the wrong boundary: 256 files stayed readable and 257 collapsed, so
#: one `Cmd+A` in a folder of 300 refused files hid the very paths the user
#: needed in order to see which one was rejected - verbatim the D5 failure this
#: guard exists to prevent (review round 2, MAJOR). A cost bound that changes
#: the answer is not a cost bound.
#:
#: Sampling is sound here because the shapes this separates are homogeneous:
#: a file manager hands over a list of paths and a compiler hands over a list of
#: diagnostics, so the first few hundred lines are representative of the rest.
#: The failure it admits is a paste whose first 256 lines are all whole paths
#: and whose 257th is not, which stays raw - and staying raw is the safe
#: direction, being what every paste did before this feature existed.
_MAX_DRAG_LINES = 256


def _all_segments_are_paths(line: str) -> bool:
    """Is every whitespace-separated segment of ``line`` a WHOLE path?

    THE one definition of "this text is paths", shared by the two callers that
    have to agree about it: :func:`_pasted_paths`, which turns a drag into
    attachments, and :func:`_looks_path_shaped`, which refuses to collapse one.

    Extracted because the two had grown their own copies of it, sharing only
    ``_PATH_SEGMENT``. That is precisely the drift
    :func:`_looks_path_shaped`'s own docstring warned about - "two notions of
    'this paste is paths' is how the refused-drag case would drift back open" -
    and it is the root cause of the D5 boundary defect above (review round 2).
    One predicate, so the pair cannot disagree.

    ``shlex`` does the splitting because it is the grammar terminals quote for:
    a dropped file arrives shell-quoted with spaces backslash-escaped, and
    hand-rolled unescaping is how one path with a space becomes two that do not
    exist. Unbalanced quotes mean prose, not a path list.

    Both words in "whole path" are load-bearing. Asking only that a line OPEN
    with a separator is true of most build output, which left a 500-line mypy
    log (``/usr/local/lib/pkg/mod.py:12: error: …``) refusing to collapse -
    "paste 500 log lines" being the case this feature exists for (round 1,
    MAJOR 2). ``error:`` is not a path, so that line is not a path list.
    """
    try:
        segments = shlex.split(line)
    except ValueError:
        return False
    return bool(segments) and all(_PATH_SEGMENT.match(segment) for segment in segments)


def _looks_path_shaped(pasted: str) -> bool:
    """Could ``pasted`` be a drag of files, as opposed to tool output?

    The collapse guard for design D5: :meth:`_attach_pasted_images` returns
    ``None`` both for "not an image" and for "refused", so a multi-file drag
    where one file is a PDF lands in the text branch, and collapsing it would
    hide the very paths the user needs in order to see what went wrong. It holds
    at ANY size - a 300-file drag is as much a refused drag as a 40-file one,
    and the design's position is that it stays readable whatever its length.

    Deliberately NOT :func:`_pasted_paths` itself, whose 4096-character bound is
    right for its own job but wrong here, because a paste only reaches this
    predicate when it is LARGE: a 40-file drag of ordinary macOS paths is 5-6 KB
    and comes back from that helper as "not paths", which collapsed the exact
    gesture D5 protects. The two now share the PREDICATE
    (:func:`_all_segments_are_paths`) while keeping their own bounds, which is
    the arrangement that stops them drifting apart again.

    THE PAYLOAD CLASS THIS PUTS OUT OF SCOPE, named because someone will paste
    one, notice it did not collapse, and go looking for the bug: a listing of
    BARE paths - ``find`` output, ``ls -1``, ``git ls-files``. It is
    byte-identical, line by line, to a drag of the same files. There is nothing
    outside the text to key on either: :meth:`_attach_pasted_images` returns
    ``None`` for "not images" and for "refused" alike (all-or-nothing across the
    paste), so a refused 300-file drag and a ``find /`` dump arrive here by the
    identical route carrying identical bytes. No route flag, no clipboard
    signal. Size was the only discriminator available, and the round-2 MAJOR is
    exactly the finding that size must not be allowed to decide it.

    So the tie is broken by D5, and the failure modes are asymmetric enough that
    it is not close. Collapsing a refused drag hides the very information the
    user needs to diagnose a failure at the moment they hit it - they cannot
    even see which file was rejected. Declining to collapse a ``find`` dump
    leaves them with the composer they had before this feature existed: nothing
    hidden, nothing lost, and no need for the expand action because nothing
    collapsed. One is a NEW HARM this feature would introduce; the other is a
    benefit it declines to extend, which decides it independently of which
    paste is more common.

    Path-PREFIXED tool output is unaffected and still collapses - a mypy line,
    a compiler warning, a stack frame - because ``error:`` is not a path, so the
    line is not a path list. That is the case the feature exists for.
    """
    sampled = 0
    for raw in pasted.splitlines():
        line = raw.strip()
        if not line:
            continue
        if not _all_segments_are_paths(line):
            return False
        sampled += 1
        if sampled >= _MAX_DRAG_LINES:
            # Every line looked at is a whole path. Stopping here bounds the
            # cost WITHOUT changing the verdict - see `_MAX_DRAG_LINES`.
            return True
    return sampled > 0


def _paste_label(payload: str) -> str:
    """The marker's tail: ``240 lines``, or ``1240 chars`` for a single line.

    The same job the image marker's ``1568x200`` does - make the receipt
    checkable at a glance, so a user can tell one paste from another and see
    that the big one landed once rather than twice. A bare ``[Paste #3]`` could
    be anything.

    Lines for a multi-line paste because that is what the user watched vanish
    off the top of the field; characters for a single long line, where a line
    count of 1 says nothing at all.
    """
    lines = payload.count("\n") + 1
    if lines > 1:
        return f"{lines} lines"
    return f"{len(payload)} chars"


def _credential_label(value: str) -> str:
    """A credential's receipt tail: ALWAYS ``<n> chars``, never ``<n> lines``.

    Deliberately NOT :func:`_paste_label`, which is the only place this feature
    departs from the paste vocabulary, and the departure is the point. The two
    labels answer different questions. A paste's label describes what the user
    watched scroll off the field, and a line count is the right unit for that.
    A credential's label is an INTEGRITY CHECK: with the value gone from the
    buffer and ``ctrl+r`` refusing to put it back, the length is the operator's
    only opportunity to notice that what got captured is not what they meant to
    capture (a truncated token, the wrong clipboard).

    A line count is a much weaker check than a character count for exactly the
    payloads where truncation is hardest to spot — a PEM block or a multi-line
    service-account key read ``27 lines`` whether or not the tail arrived, while
    the character count moves for every lost byte (agent review round 1, R5).
    """
    return f"{len(value)} chars"


#: The arming token, matched case-insensitively at a word boundary anywhere in
#: the line. The ALIAS is included because ``/cred`` completes to ``credential``
#: in the picker but a user who typed the alias and pasted without completing
#: never went through the picker at all — and the gesture must not depend on
#: having accepted a completion.
#: Lookbehind rather than a consuming ``\s`` so the match STARTS at the ``/``:
#: the span is spliced out of the buffer, and eating the separating space with
#: it would glue the marker onto the previous word.
CREDENTIAL_ARM = re.compile(r"(?:^|(?<=\s))/(?:credential|cred)[ \t]*$", re.IGNORECASE)

#: The same token WITHOUT the end-of-line anchor, used to RE-LOCATE a token
#: that has already armed. Arming itself still asks :data:`CREDENTIAL_ARM`, so
#: a token that merely ARRIVES in the buffer — a recalled prompt, a restored
#: draft, a completion — never arms; this one only answers "where did the token
#: I already armed on move to" after the operator kept typing (design round 1,
#: D2).
#:
#: It is matched NEAREST the latched offset rather than by a whole-buffer
#: ``search`` (see :meth:`Editor._sync_credential_arm`). A whole-buffer
#: ``search`` returns the FIRST token in the text, which is unrelated to the
#: one that armed: a buffer replaced while armed re-anchored the latch onto a
#: token the operator never typed, and the next ordinary paste was swallowed as
#: a secret (review round 2, R6b/R6c; QA round 2, Q4). Nearest is a TIE-BREAK
#: among tokens, never a distance test — see ``_relocate_armed_token`` for why
#: bounding it by a distance re-opened the leak (review round 3, R7; QA Q5).
#:
#: NOTE the token typed as prose — ``fix the /credential command`` — DOES arm,
#: and deliberately so: it passes through ``/credential`` at end-of-line while
#: being typed, which is the arming gesture, and the latch is what makes the
#: arm survive the words typed after it. That is the same keystroke shape as
#: ``deploy with /credential the prod key``, which MUST stay armed (design
#: round 1, D2), so no rule keyed on the buffer can separate the two. See
#: :meth:`Editor._sync_credential_arm` for why the latch is kept anyway.
#:
#: The negative lookahead is the same partition ``CREDENTIAL_ARM``'s ``[ \t]*$``
#: draws: ``/credential`` and ``/cred`` are the token, ``/credentials`` is not.
CREDENTIAL_TOKEN = re.compile(r"(?:^|(?<=\s))/(?:credential|cred)(?!\S)", re.IGNORECASE)

#: The word at a latched anchor, used ONLY to ask "is the operator still typing
#: this same token?" — never to arm.
#:
#: ``/cred`` is a token and ``/credential`` is a token, but the five spellings
#: BETWEEN them are not: an operator typing a second ``/credential`` passes
#: through ``/crede``, ``/creden``, ``/credent``, ``/credenti``, ``/credentia``,
#: none of which match :data:`CREDENTIAL_TOKEN`. During that window the latched
#: arm had no match at its own anchor, so the nearest-match tie-break handed it
#: to a DIFFERENT token earlier on the line — and it never came back, because
#: from then on the anchor was the earlier token and "nearest" kept choosing it.
#: The caret-at-span-end gate in :meth:`Editor._open_credential_typing` then
#: could not fire (the arm covered a span the caret was not in), the opening
#: space was just a space, and the secret typed next landed in the CLEAR
#: (UX round 2, U6).
#:
#: The rule is a PREFIX-OF relation, not a starts-with one, and the difference
#: is the whole containment argument. ``/credentials`` starts with the token but
#: is NOT a prefix of it, so it stays disarmed exactly as it is today — a
#: starts-with test would have widened the armed set onto a word the gesture
#: has never covered. ``/cre`` is below the token floor and also fails, which is
#: correct: shortening past ``/cred`` is the operator deleting the gesture, the
#: visible way to withdraw it.
CREDENTIAL_TOKEN_WORD = re.compile(r"(?:^|(?<=\s))(/[A-Za-z]*)", re.IGNORECASE)

#: The shortest spelling that still reads as the token (``/cred``). Below this,
#: a word at the anchor is a deletion rather than a gesture in progress.
CREDENTIAL_TOKEN_FLOOR = "/cred"

#: The full spelling the typed-through window walks toward.
CREDENTIAL_TOKEN_FULL = "/credential"

#: What DISARMS a latched capture: a flag-shaped argument on the token's own
#: line. Nothing else does — see :meth:`Editor._sync_credential_arm`.
#:
#: The arm has to survive ordinary typing, because the failure it prevents is
#: ASYMMETRIC: a false negative ("I thought I was armed") puts the secret on
#: screen and in scrollback and cannot be undone, while a false positive costs
#: one backspace. Under the original end-of-line rule a newline or one more
#: typed word silently disarmed and the next paste landed in plaintext, with
#: nothing on screen having changed (design round 1, D2 — reproduced on the
#: real app in both forms).
#:
#: A LEADING ``-`` is the one continuation that is unambiguously the COMMAND
#: rather than a description, and it is unambiguous by construction: the
#: credential verbs are flag-shaped (``--forget``, ``--forget-all``) precisely
#: so they can never collide with a key, because keys normalize to
#: ``[A-Z0-9_]`` and cannot begin with ``-`` (see ``variables.py``). So the
#: operator who wants the destructive verb still reaches it by typing it, and
#: the operator writing ``deploy with /credential the prod key`` stays armed.
CREDENTIAL_ARGUMENT = re.compile(r"[ \t]+-", re.IGNORECASE)

#: The cell painted in place of each character of a TYPED secret.
#:
#: One mask cell per typed character, so the operator can see their typing is
#: being received and can count what they have entered — the same feedback a
#: password field gives, and the reason a fixed-width blob was rejected: an
#: operator who cannot see the count cannot tell a swallowed keystroke from a
#: registered one, and the whole point of the length in the chip label is that
#: a capture is verifiable without being visible.
#:
#: U+2022 BULLET rather than ``*``: it is the idiom every password field in
#: this app and outside it already uses, and it is visually distinct from the
#: prose around it so the masked span reads as a distinct region rather than as
#: typed punctuation. It is a single-width cell in every font the composer is
#: rendered in, which matters because the mask must be a 1:1 substitution for
#: the character it hides — a wide glyph would make the span's width disagree
#: with the count the chip later reports.
CREDENTIAL_MASK_CHAR = "•"

#: What OPENS a typed capture: a single space typed at the end of an armed
#: token. Space rather than the token itself because the operator must be able
#: to type ``/credential`` as prose, to reach the picker, and to complete the
#: word — none of which should start swallowing keystrokes. The space is the
#: operator committing to the gesture, and it is the same separator the command
#: has always taken its argument after, so nothing new has to be learned.
#:
#: BOTH ROUTES INTO IT ARE THE SAME KEYSTROKE by construction: a hand-typed
#: space and the trailing space `_apply_command` inserts when a picker row is
#: accepted are the same character at the same place, so the capture opens from
#: the completion route without that route knowing anything about credentials.
#: See :meth:`_open_credential_typing` for why that equivalence is enforced at
#: the buffer rather than at the two call sites.
CREDENTIAL_OPEN_SPACE = " "

#: The command words whose completion ARMS a capture rather than running the
#: command. The same two spellings ``CREDENTIAL_ARM`` matches, kept beside it so
#: the completion route and the typing route can never come to disagree about
#: what the token is — they are two doors into one mode, and a mode reachable by
#: one spelling through one door is the kind of asymmetry this feature's history
#: is made of.
CREDENTIAL_COMMAND_NAMES = frozenset({"credential", "cred"})

#: Random-name alphabet: Crockford-ish base32 WITHOUT the letters that read as
#: digits. The name is quoted back to the operator in a notice and may be typed
#: into a shell by hand, so ``0/O`` and ``1/I/L`` confusions are worth the
#: entropy they cost. THIRTY symbols, not 32 — the exclusions are ``O``, ``I``,
#: ``L``, ``U``, ``0`` and ``1`` against base32's own 32 — so 8 characters is
#: **39.3 bits**, not the 40 an earlier comment claimed by counting the
#: alphabet it described rather than the one it defines (review round 1, R3).
_KEY_ALPHABET = "ABCDEFGHJKMNPQRSTVWXYZ23456789"

#: Prefix from ``docs/design/secret-store.md`` §11. Env-var-shaped so the name
#: drops straight into ``credential_env()`` injection and round-trips through
#: ``normalize_credential_key`` unchanged — verified by test, because a name the
#: store renormalises would advertise one key to the model and hold another.
CREDENTIAL_KEY_PREFIX = "LOP_SECRET_"


def generate_credential_key(taken: Iterable[str] = ()) -> str:
    """A fresh ``LOP_SECRET_XXXXXXXX`` name, avoiding ``taken``.

    The operator does not invent a name for an inline capture — that is the
    point of the gesture — so the store does. 39.3 bits makes a collision
    negligible, but ``taken`` is still consulted rather than trusted to
    probability: a collision would SILENTLY REPLACE a live credential
    (``store_credential`` overwrites), and a secret the operator handed over
    ten minutes ago disappearing is not a failure mode worth a birthday-paradox
    argument. Bounded retries, then a widened name, so this can never spin.

    ``taken`` MUST include the credentials the session store already holds, not
    only the ones this composer is carrying. The composer's map resets on every
    submit (:meth:`Editor.clear_content`), so a set drawn from it alone cannot
    see the credential the operator handed over ten minutes ago — which is
    precisely the live credential this guard exists to protect. Passing only
    the composer's own keys made the guard narrower than the argument above,
    reducing it to the probability bet the argument declines to make (review
    round 1, R3). :meth:`Editor._capture_credential` unions both sets.

    ``secrets`` rather than ``random``: this names a credential, and a
    predictable name lets anything that can read the model's context guess the
    env var to look for.
    """
    used = set(taken)
    for _ in range(16):
        candidate = CREDENTIAL_KEY_PREFIX + "".join(secrets.choice(_KEY_ALPHABET) for _ in range(8))
        if candidate not in used:
            return candidate
    # Unreachable in practice (it needs 16 collisions against a set the
    # operator would have had to fill by hand); widening rather than raising
    # keeps a capture that has already taken the secret out of the composer
    # from failing at the naming step.
    return CREDENTIAL_KEY_PREFIX + "".join(secrets.choice(_KEY_ALPHABET) for _ in range(16))


def credential_payloads(text: str, attachments: Mapping[int, Marked]) -> list[PastedCredential]:
    """The credentials ``text`` still cites, in citation order.

    The submit-side counterpart of :func:`resolve_markers`: one walk, keyed on
    the payload type and on :func:`cite`, so "what is chipped is what is
    stored" is the same predicate the composer paints. A marker the user
    backspaced away is not cited, so its secret is never stored — which is the
    same rule that drops an uncited image.
    """
    cited = [
        (span[0], payload)
        for index, payload in attachments.items()
        if isinstance(payload, PastedCredential)
        and (span := cite(text, index, payload)) is not None
    ]
    return [payload for _, payload in sorted(cited, key=lambda item: item[0])]


def describe_unstored(reason: str | None) -> str:
    """The citation a credential gets when its value did NOT reach the store.

    ONE authority for the phrase, because two paths write it — the whole-message
    degrade (:meth:`OperatorApp._mark_credentials_unstored`) and the
    per-credential rewrite below — and a model reading two different sentences
    for one outcome would have to guess whether they mean different things.

    ``reason`` is ``None`` when the round-trip to the session failed — the
    runtime was lost or could not be reached between the paste and the submit —
    and a :data:`~local_operator.variables.CredentialStoreFailure` when the
    store was reached and refused the write. Naming which is not cosmetic: the
    sentence used to hard-code "no session store available" for both, so a
    store that WAS reached and refused an empty value told the model the store
    was unavailable and sent any diagnosis after the wrong subsystem (QA round
    1, Q3).

    In every form the sentence states the OUTCOME the agent must act on — there
    is no usable credential here — before it explains the cause, because an
    agent that reads only the first clause must still not go hunting an env var
    nobody set. And no form names a privileged process: the failure is stated
    as what happened (the store could not be reached), never as a topology the
    operator is invited to think about.
    """
    if reason is None:
        return "[credential NOT stored — the session could not be reached; try again]"
    if reason == "empty-key":
        return "[credential NOT stored — the store rejected its name]"
    # `empty-value`, the reachable one: a draft that spilled to disk comes back
    # without its bytes by design, and the store refuses a blank rather than
    # holding an empty env var a tool would silently fall back from.
    return "[credential NOT stored — its value did not survive; ask the operator to paste it again]"


def substitute_credentials(
    text: str,
    attachments: Mapping[int, Marked],
    refused: Mapping[str, str] | None = None,
) -> str:
    """``text`` with each credential citation rewritten to NAME the credential.

    The one transformation a credential marker gets on its way to the model,
    and it is a substitution rather than an expansion: the VALUE is replaced by
    the store key, never by the secret. ``[Credential #1, 64 chars]`` becomes
    ``[credential LOP_SECRET_K3RQ7WZM (64 chars) — available to bash and eval as
    $LOP_SECRET_K3RQ7WZM; its value cannot be read]``.

    Why the marker is rewritten at all, when §11 of the design doc has the
    marker text pass through unchanged: ``#1`` is a COMPOSER-local label that
    resets every submit, so a model told only ``[Credential #1]`` learns that a
    secret exists and has no way to USE it — it cannot name the env var, which
    is the entire point of the session credential store. Substituting the key
    turns the marker into the three facts the agent needs (it exists, what it
    is called, how to reach it) while keeping the operator's own description,
    typed around the marker, exactly where they typed it.

    Spliced by :func:`cite`'s span and DESCENDING, for the same two reasons
    :func:`expand_pastes` documents: only the app's OWN citation is rewritten
    (a hand-typed lookalike is prose), and an ascending walk would invalidate
    every later offset.

    ``refused`` maps a key to why the store would not take it. EVERY citation is
    rewritten either way — leaving one alone would send a composer-local
    ``[Credential #1, 52 chars]`` the model cannot use — but a refused one gets
    :func:`describe_unstored` instead of the confident form. Taking the outcome
    PER PAYLOAD is the fix for the defect two independent review streams found:
    the caller used to decide once for the whole message, so one refusal among
    several successes still advertised ``$LOP_SECRET_…`` for a key nothing held
    (review round 1 R1, QA round 1 Q1).

    Defaulted to ``None`` so the pure-success call site and every existing test
    read unchanged — an empty map means every citation stored, which is the
    overwhelmingly common case.
    """
    spans = [
        (span, payload)
        for index, payload in attachments.items()
        if isinstance(payload, PastedCredential)
        and (span := cite(text, index, payload)) is not None
    ]
    for (start, end), payload in sorted(spans, reverse=True):
        reason = (refused or {}).get(payload.key)
        if reason is not None:
            named = describe_unstored(reason)
        else:
            named = (
                f"[credential {payload.key} ({_credential_label(payload.value)}) — available to "
                f"bash and eval as ${payload.key}; its value cannot be read]"
            )
        text = text[:start] + named + text[end:]
    return text


def strip_paste_citations(text: str, attachments: Mapping[int, Marked]) -> str:
    """``text`` with the app's own citations of collapsed pastes REMOVED.

    The sibling of :func:`expand_pastes`, over the same spans and by the same
    predicate: :func:`cite` returns the ONE citation per number that the app
    itself wrote, which is exactly the set ``_marker_cells`` paints. So a
    hand-typed ``[Paste #1, 240 lines]`` sitting in the same text is prose here
    too - it does not paint, it does not expand, and it is not stripped.

    For text on its way INTO the prompt history, where the payload cannot
    follow it (see :meth:`Editor._navigate_history`). Descending for the reason
    :func:`expand_pastes` is: each removal invalidates every later offset.

    Takes the trailing space the marker was issued with, so
    ``[Paste #1, 240 lines] why does this fail?`` records as
    ``why does this fail?`` rather than with a leading gap.

    A CREDENTIAL citation is stripped by the same walk, and for a stronger
    reason than the paste it shares the rule with. A recalled
    ``[Credential #1, 64 chars]`` resolves to nothing (the map is cleared on
    submit), so Up-arrow-Enter would send a chip-shaped string claiming a
    secret that is not attached — the operator believes they re-sent the
    credential and the agent is told nothing exists. Removing the citation at
    the record seam means the recalled line reads as the description alone,
    which is true, visible BEFORE Enter, and re-armable by typing
    ``/credential`` and pasting again. This is the deliberate answer to the
    "marker recalled from history" edge case: strip rather than refuse, because
    a refusal at submit could not tell the app's own recalled marker from the
    operator writing ABOUT one (at that seam the map is empty and the two are
    byte-identical), and would silently eat the sentence.
    """
    spans = [
        span
        for index, pasted in attachments.items()
        if isinstance(pasted, (PastedText, PastedCredential))
        and (span := cite(text, index, pasted)) is not None
    ]
    for start, end in sorted(spans, reverse=True):
        if text[end : end + 1] == " ":
            end += 1
        text = text[:start] + text[end:]
    return text


def _marker_indices(text: str) -> list[int]:
    """Every marker number in ``text``, in order, without duplicates.

    One walk of the buffer, shared by everything that has to agree about which
    markers exist. Two implementations of "the markers in this text" is exactly
    what let a restore rebind images one marker left (review round 18).

    Both payload shapes, because they share one number space: the counter this
    feeds must never hand out a number an ``[Image #N]`` is already standing on,
    and vice versa.
    """
    indices: list[int] = []
    for match in ATTACHMENT_MARKER.finditer(text):
        index = int(match.group("index"))
        if index not in indices:
            indices.append(index)
    return indices


@dataclass(frozen=True)
class Attachment:
    """An image, and the marker text the app wrote to cite it.

    The marker is kept because the NUMBER alone cannot say which citation is
    the app's. A prompt drag-copied out of the transcript and pasted back
    carries `[Image #1, 1568x200]` verbatim, so a draft can hold two citations
    of one number where only one of them is the app's own claim; picking by
    document order gave the chip - and, through the atomic-token gate, the
    editing behaviour - to whichever landed first, which is the impostor as
    soon as the user pastes at the top of the draft (design round 19, D4).

    Kept ON the attachment rather than in a parallel dict so it rides every
    round trip the images already make: the aside stash, the compaction hold,
    `EditorSubmitted`, and the `/reload` hand-back. A parallel dict is the
    thing this feature has repeatedly got wrong.
    """

    image: ImageContent
    #: Exactly the text issued at :meth:`_attach_pasted_images`, e.g.
    #: ``[Image #1, 1568x200]``.
    marker: str


@dataclass(frozen=True)
class PastedText:
    """A collapsed paste, and the marker text the app wrote to cite it.

    The text sibling of :class:`Attachment`, and deliberately a SIBLING rather
    than an ``image: ImageContent | None`` field on it: one dataclass carrying
    both would make ``both None`` and ``both set`` representable in the exact
    type whose invariants this feature has repeatedly got wrong.

    The marker is kept here for the same reason it is kept on ``Attachment`` -
    the NUMBER alone cannot say which citation is the app's own - and so that
    :func:`cite` needs no branch: both shapes carry ``.marker``, which is the
    only field it reads.
    """

    #: The payload, verbatim, as the model must receive it. Newlines are
    #: normalised at capture (see :meth:`Editor._collapse_paste`); nothing else
    #: about it is touched.
    text: str
    #: Exactly the text issued at :meth:`Editor._collapse_paste`, e.g.
    #: ``[Paste #1, 240 lines]``.
    marker: str


@dataclass(frozen=True)
class PastedCredential:
    """A SECRET captured out of the composer, and the marker citing it.

    The third variant of :data:`Marked`, and deliberately a sibling of
    :class:`PastedText` rather than a flag on it. The two differ in the one
    property that matters most here: a ``PastedText`` payload is spliced BACK
    into the outgoing prompt at submit, and a ``PastedCredential`` payload must
    never be. Making that a boolean field on one dataclass would put "expand
    me" and "never expand me" in the same type, so every seam would need a
    predicate that reads a flag instead of a type — and a seam that forgot the
    flag would leak the secret rather than merely mislabel a paste. As distinct
    types the existing ``isinstance(..., PastedText)`` filters at every
    expansion seam exclude a credential BY CONSTRUCTION.

    ``key`` is the randomly generated env-var-shaped name the value is stored
    under (see :func:`generate_credential_key`). It is not a secret — it is
    exactly what the model is told, so it rides in the message like any other
    marker metadata. ``value`` is the secret and must reach only
    ``VariableStore.store_credential``.
    """

    #: The secret, verbatim. NEVER put this in a transcript row, a history
    #: entry, a journal record, a notice, or anything the model receives.
    value: str
    #: The generated store key, e.g. ``LOP_SECRET_K3RQ7WZM``. Model-visible.
    key: str
    #: Exactly the text issued at :meth:`Editor._capture_credential`, e.g.
    #: ``[Credential #1, 64 chars]``.
    marker: str


#: One map, three payload shapes. Everything that keys on the marker NUMBER -
#: the counter, the chip, the atomic-token gate, the release rule, the aside
#: stash, the compaction hold, ``EditorSubmitted``, ``/reload`` - is unchanged
#: and payload-agnostic.
#:
#: A SECOND MAP (``_pastes: dict[int, str]``) is the trap this feature has
#: fallen into three times over (see :class:`Attachment`, and rounds 18/19):
#: ``_sync_next_marker`` derives the counter from the buffer, but
#: ``adopt_attachments``, the aside stash, the compaction hold and
#: ``EditorSubmitted.attachments`` would each need a second parameter threaded
#: through, and every one of those is a round trip an earlier round broke.
#: :class:`PastedCredential` was added HERE for the same reason, and it buys
#: the release rule (backspacing the marker forgets the secret) at no cost.
Marked = Attachment | PastedText | PastedCredential


def cite(text: str, index: int, attachment: Marked) -> tuple[int, int] | None:
    """The span of the APP's citation of ``index`` in ``text``, or ``None``.

    A SPAN, not an offset, because the citation in the buffer is not always the
    recorded marker: the fallback below resolves a differently-tailed one, and
    a caller that assumed `len(attachment.marker)` measured a marker the user
    had lengthened as if it were still short (review round 26).

    Prefers the citation whose text matches the marker byte for byte, and only
    falls back to the first citation of the number when no exact match
    survives. That fallback is deliberate: the marker's tail is matched loosely
    on purpose so that editing `1568x200` cannot orphan a draft, and keying
    only on an exact match would reverse that decision. Degrading to document
    order needs BOTH an impostor and an edited tail, and lands on the previous
    behaviour rather than on something worse.
    """
    exact = text.find(attachment.marker)
    if exact != -1:
        return exact, exact + len(attachment.marker)
    for match in ATTACHMENT_MARKER.finditer(text):
        if int(match.group("index")) == index:
            return match.span()
    return None


def resolve_markers(text: str, attachments: Mapping[int, Marked]) -> list[ImageContent]:
    """The IMAGES ``text`` cites, in the order it cites them.

    THE one place a marker becomes an image, shared by the composer and by any
    caller holding a stashed prompt. A second implementation of this walk is
    what let a restore bind images to the wrong markers (review round 18), so
    there is deliberately only one.

    Ordered by where the APP's citation sits, which is the same order and the
    same set the chip paints - "what is chipped is what is sent" is one
    predicate, not two that happen to agree.

    A collapsed paste is skipped, not resolved to anything: it is not an image,
    and its payload reaches the model through :func:`expand_pastes` on the text
    itself. Filtered on the PAYLOAD TYPE rather than on the marker's ``kind``,
    so this stays one predicate - a map entry either holds an image or it does
    not, whatever its marker happens to read.

    THE MARKER NUMBER RIDES THE IMAGE from here, because this is the one walk
    that still knows it: past this point an image is a positional entry in a
    list and the chip it came from is unrecoverable. The transport needs it to
    name the right attachment when it has to refuse one - markers do not
    renumber on delete, so wire position 2 can be the chip labelled `#3`
    (design round 1 D4, round 2 D8). Stamped on a COPY: the map's own
    `ImageContent` is shared with the chip, the aside stash and the compaction
    hold, and mutating it here would write presentation state into objects
    those round trips compare.
    """
    cited = [
        (span[0], index, attachment.image)
        for index, attachment in attachments.items()
        if isinstance(attachment, Attachment)
        and (span := cite(text, index, attachment)) is not None
    ]
    return [
        image.model_copy(update={"marker": index})
        for _, index, image in sorted(cited, key=lambda item: item[0])
    ]


def expand_pastes(text: str, attachments: Mapping[int, Marked]) -> str:
    """``text`` with every APP citation of a collapsed paste replaced by its payload.

    The inverse of the collapse, and the last thing that happens to a prompt
    before it is sent. Two properties, both load-bearing.

    **Spliced by :func:`cite`'s span, not substituted.** Expansion obeys the
    same predicate as the chip, the atomic-token gate and
    :func:`resolve_markers` - what is chipped is what is sent. A hand-typed
    ``[Paste #1, 240 lines]``, or a prompt copied out of the transcript and
    pasted back, is PROSE: it does not paint, it does not delete atomically, and
    it must not expand either (rounds 16-19, D1/D4).

    **Never ``re.sub`` with a string template.** A template interprets ``\\1``
    and ``\\g<...>`` found in the PASTED CONTENT, so a diff or a regex in the
    payload would be silently rewritten on its way to the model - a corruption
    with no error and no frame to notice it on. Splicing by span cannot express
    that bug; the reference implementation hit it and fixed it with a function
    replacer (omp editor.ts:2070-2077).

    DESCENDING, so each splice lands before any span it has not yet used: an
    ascending walk invalidates every later offset the moment the first payload
    (longer than its marker, always) is written in.
    """
    spans = [
        (span, pasted.text)
        for index, pasted in attachments.items()
        if isinstance(pasted, PastedText) and (span := cite(text, index, pasted)) is not None
    ]
    for (start, end), payload in sorted(spans, reverse=True):
        text = text[:start] + payload + text[end:]
    return text


def _marker_runs(
    start: int,
    end: int,
    selected: tuple[int, int],
    caret: int | None,
) -> list[tuple[int, int, bool]]:
    """``[start, end)`` split into painted runs of one style each.

    Three things want a say over the same cells — the chip, the selection over
    part of it, and the caret standing in it — and they interleave in any
    order, so this walks the columns rather than trying to do interval algebra
    on three overlapping ranges. A marker is at most a few dozen characters and
    a composer at most eight rows, so the walk costs nothing worth optimising
    and is checkable by reading it.

    ``caret`` is DROPPED rather than given a style: ``TextArea`` has already
    painted that one cell inverted, and the chip must not paint over it.
    """
    runs: list[tuple[int, int, bool]] = []
    for column in range(start, end):
        if column == caret:
            continue
        is_selected = selected[0] <= column < selected[1]
        if runs and runs[-1][1] == column and runs[-1][2] is is_selected:
            runs[-1] = (runs[-1][0], column + 1, is_selected)
        else:
            runs.append((column, column + 1, is_selected))
    return runs


def _pasted_paths(pasted: str) -> list[str]:
    """The paste read as a list of filesystem paths, or ``[]``.

    Terminals deliver a DROPPED file as its path, shell-quoted, with spaces
    backslash-escaped. ``shlex`` is exactly the grammar they are quoting for,
    so it is what unpicks it — hand-rolled unescaping is how a path with a
    space becomes two paths that do not exist.

    This branch handles drag-and-drop, and it also catches the one terminal
    that synthesises a path for a clipboard IMAGE: **cmux** watches the
    pasteboard, writes ``$TMPDIR/clipboard-<stamp>-<hash>.png``, and
    bracket-pastes that filename. No other emulator does this — Ghostty,
    Terminal.app and iTerm2 all paste text only — so a path is not how a
    clipboard image usually arrives, and :meth:`Editor._attach_clipboard_image`
    is the terminal-independent route (issue #372).

    Newlines separate multi-file drops on some terminals and are inside a
    filename on none of them, so they split first.
    """
    text = pasted.strip()
    if not text or len(text) > 4096:
        # A real path list is short. This bound is what stops a pasted essay
        # being shlex-parsed on the keystroke that pasted it.
        return []
    segments: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # ONE predicate with the collapse guard - see
        # :func:`_all_segments_are_paths`. Re-split rather than threaded back
        # out of it: this is a bounded 4096-character payload, so the second
        # tokenise is free, and a shared *rule* with separate bounds is what
        # keeps the two callers from drifting (round 2, MINOR).
        if not _all_segments_are_paths(line):
            return []
        segments.extend(shlex.split(line))
    if not segments:
        return []
    return [str(Path(segment).expanduser()) for segment in segments]


class EditorSubmitted(Message):
    """Posted when the user submits the editor (Enter without Shift)."""

    def __init__(
        self,
        text: str,
        images: list[ImageContent] | None = None,
        attachments: Mapping[int, Marked] | None = None,
        *,
        shell: bool = False,
        delivery: str | None = None,
    ) -> None:
        super().__init__()
        self.text = text
        #: Attachments pasted into this prompt, in marker order. Defaulted so
        #: every existing construction site (and every test) keeps working
        #: unchanged — a submit with nothing attached is still the common case.
        self.images = images or []
        #: The same attachments as an index→image MAP, for a handler that may
        #: have to hand this prompt BACK to the composer — held through a
        #: compaction, or restored by `/reload`. It has to ride the message:
        #: `Editor._submit` clears the buffer synchronously right after posting,
        #: and Textual delivers on a later tick, so a handler that re-reads the
        #: widget sees an empty map and silently drops the images (review round
        #: 19). Restores need the numbers, which the ordered list has lost.
        self.attachments = dict(attachments or {})
        #: True when this submit is a SHELL command, not a prompt. The editor
        #: is the authority: it alone knows whether the bang-mode flag was on
        #: at Enter, and the buffer is cleared before the app sees the
        #: message, so the flag has to ride along the same way attachments do.
        #: Defaulted so every existing construction site keeps working.
        self.shell = shell
        #: The busy-send delivery mode the send chord named (``steer`` /
        #: ``queue`` / ``both``), or ``None`` for a plain Enter. The app's
        #: busy branch uses ``msg.delivery or _busy_delivery_mode()``; an
        #: idle session, a shell submit and every non-prompt exit ignore it.
        #: Defaulted like ``shell`` so every existing construction site
        #: keeps working unchanged.
        self.delivery = delivery


class EditorDraftStarted(Message):
    """Posted the first time a buffer becomes non-empty after being empty.

    The signal a VIEWER uses to warm a runtime speculatively: a user who has
    begun typing is about to need a session, and starting it now hides the
    ~1.2 s of construction that would otherwise be paid after they press Enter,
    with the composer already cleared.

    Posted from :meth:`Editor.edit`, the documented funnel every buffer
    mutation passes through (keystrokes, pastes, history recall), rather than
    from a key handler — a key handler on the App intercepts dispatch and
    breaks every widget that binds keys of its own.

    Carries nothing, and is deliberately EDGE-triggered (empty → non-empty)
    rather than sent on every edit: the app's own guard is idempotent, but a
    message per keystroke would be a message per keystroke.
    """


class EditorPageRequested(Message):
    """A page key had no cursor or viewport movement left in the draft."""

    def __init__(self, editor: Editor, *, upward: bool) -> None:
        super().__init__()
        self.editor = editor
        self.upward = upward


class EditorCopyStale(Message):
    """Posted when the buffer is edited after a copy receipt was raised.

    The receipt is a claim about text the user can see. Editing that text makes
    the claim false while it is still on screen, so the app drops the card —
    the clipboard is untouched, only the assertion about it is withdrawn.

    Carries nothing: "what I said a moment ago no longer holds" needs no
    payload, and the app decides whether a card of its own is still showing.
    """

    def __init__(self) -> None:
        super().__init__()


#: Name of the app hook the composer calls to raise and retire the in-flight
#: read card. Looked up with ``getattr`` so a host without one (the widget
#: tests, any embedder) simply has no progress card rather than an error.
#:
#: **THE TIMER MUST BE SET ON THIS WIDGET, AND THAT IS THE WHOLE POINT.**
#: ``self.set_timer(...)`` here is load-bearing in a way the call site cannot
#: show, so the mechanism is recorded here rather than left to be rediscovered.
#:
#: The first revision posted an ``EditorPasteReading`` message from the timer \u2014
#: the idiom every other notice in this widget uses \u2014 and the card reached the
#: screen 2-3 ms before the paste it was meant to narrate, at every read
#: duration (2.018 s for a 2.0 s read, 5.020 s for a 5.0 s read; ux round 2,
#: U3). Measured on this exact shape, with the read on a worker thread and the
#: action awaiting it:
#:
#: =============================  ==========  ================================
#: how the callback is scheduled  when it ran  against a 1.5 s read
#: =============================  ==========  ================================
#: ``self.set_timer``             0.153 s      DURING the read  <- what we use
#: ``self.post_message``          1.510 s      after the read
#: ``self.app.call_next``         1.510 s      after the read
#: ``self.app.set_timer``         1.510 s      after the read
#: =============================  ==========  ================================
#:
#: The discriminator is WHICH PUMP the awaited action occupies, not "the
#: Editor's pump is blocked and the App's is free". Bindings dispatch via
#: ``App._check_bindings``, so the awaited ``action_system_paste`` runs on
#: the App's pump; ``MessagePump.set_timer`` wraps every callback in
#: ``partial(self.call_next, callback)``, so ``self.set_timer`` is a
#: ``call_next`` on the EDITOR's pump. ``call_next`` queues onto
#: ``_next_callbacks``, which is flushed by ``_flush_next_callbacks`` after
#: each dispatched message rather than through the message queue — and the
#: Editor is the pump whose flush still runs while this action is
#: suspended on the App. The App's flush does not, which is why
#: ``self.app.set_timer`` and ``self.app.call_next`` both land late. A
#: message posted to THIS widget and handled by THIS widget arrives on
#: time at 0.000 s rather than late: messages take the queue, and the
#: queue that is held is the App's, not the Editor's. The late cases in
#: the table are the ones that occupy the App's pump.
#:
#: The practical consequence, stated plainly because it is the thing a future
#: reader will get wrong: **"simplify" this to ``self.app.set_timer`` and U3
#: returns exactly**, with every test still passing except
#: ``test_the_reading_card_is_on_screen_while_the_read_is_still_running``. The
#: event loop is fine throughout \u2014 timers keep firing \u2014 so the card is
#: verifiably on screen at 0.4 s, 0.7 s and 1.0 s of a 1.3 s read.
#:
#: This rests on Textual internals (``set_timer`` \u2192 ``call_next``, and where
#: ``_flush_next_callbacks`` is driven from) that are not part of its public
#: contract, so it is pinned by a test that asserts VISIBILITY DURING the
#: stall rather than delivery, and would fail if a future Textual changed the
#: scheduling (code round 3, F8).
PASTE_READING_HOOK = "show_clipboard_reading_notice"


class EditorPasteAttached(Message):
    """Posted when a clipboard paste DID attach an image.

    Exists so the app can retire a paste notice that is still held behind an
    actionable card. Without it that notice surfaces when the slot frees and
    contradicts a composer the user can see holding the image (design round 1,
    D3) — the same staleness :class:`EditorCopyStale` answers for the copy
    receipt, and it uses the same machinery.

    Posted by BOTH ingestion routes. An earlier version reasoned that the path
    route "cannot leave a stale notice behind because it never raises one",
    which conflates RAISING a notice with FALSIFYING one: the path route never
    raises the card, but it does make a held one false, and the held card
    belongs to the composer's paste slot regardless of which route filled the
    buffer. That gap left the original stale-toast frame reachable through the
    route cmux users actually hit — and through the very gesture the notice
    recommends (round 2, D8/D3).
    """

    def __init__(self) -> None:
        super().__init__()


class EditorPasteEmpty(Message):
    """Posted when a paste that could only have been an image attached nothing.

    Raised ONLY from the empty-paste branch — the payload the terminal sends
    when ``Cmd+V`` had no text to give, which on macOS means the pasteboard
    held image bytes, a file URL, or nothing at all. It is deliberately NOT
    raised for an ordinary text paste that happens not to be a path: that paste
    inserts its text, so the user can already see what happened, and a notice
    there would fire on every quote pasted into a prompt.

    That narrowness is the whole design of this notice. The reported bug (issue
    #372) is that a failed image paste was indistinguishable from a dead
    keystroke: nothing inserted, nothing said. The empty-paste branch is the
    only place where the user performed a gesture and the composer can end up
    with literally no visible response, so it is the only place that owes them
    one. It fires at most once per keypress, and only for a keypress that
    otherwise produces nothing at all.

    ``reason`` names the outcome, and only where the code genuinely knows it
    (review round 1, D2/U2). The first version said "no image on the clipboard"
    for every case, which is false in two reachable ones: over SSH the
    clipboard was never read, and an oversized screenshot IS on the clipboard.
    Both mislead a user into the one move that cannot help — re-copying.

    **A CLOSED SET, and the list is the record of how it got closed.** One
    value per outcome this code can honestly name, no more and no fewer. It
    started at three and has grown one value per case a single value would have
    described WRONGLY; that history is why the bar for a new one is not "is
    this interesting" but "does the user's next move differ from every move
    already on the list". Two of the values below exist only because the reason
    they replace sent the user to the one action that could not work
    (``"timeout"``, ``"too_large"``), and the two newest exist for exactly the
    same reason:

    * ``"nothing"`` — the clipboard was read and had nothing attachable on it.
      This is the deliberately vague one: an empty clipboard, a text-only one,
      a missing ``xclip`` and a wedged daemon are indistinguishable by design
      (see :mod:`local_operator.clipboard`) and a message naming a cause here
      would be guessing.
    * ``"unattachable"`` — image BYTES were found and refused: too large even
      after bounding, undecodable, or a decompression bomb.
    * ``"unreadable"`` — a copied FILE was found and could not be attached.
      Distinct from ``"unattachable"`` because the causes differ (a non-image
      file, an unreadable path, a mixed selection hitting the all-or-nothing
      rule) and so does the advice that would help (round 2, D10).
    * ``"remote"`` — the read was refused because the session is remote. Not a
      statement about the clipboard at all.
    * ``"too_large"`` — the clipboard held TEXT past the paste budget. Declined
      rather than truncated, because a silently shortened paste is damage the
      user cannot see until they read back what they sent; named rather than
      collapsed into ``"nothing"``, because the clipboard was not empty (code
      round 2, F7).
    * ``"credential-blank"`` — a paste made while a capture was ARMED carried
      no value. The one reason on this message that is not about the clipboard
      being unreadable: the payload arrived and was declined, because a
      zero-length credential would advertise a key that can never hold
      anything. It rides here because it is the same shape as every other
      reason — a gesture the operator performed that produces no visible
      response — and the notice must also say the arm SURVIVED (design round 1,
      D3).
    * ``"credential-sealed"`` — ``ctrl+r`` was pressed on a credential chip.
      The refusal is a security property (that key is the one gesture that puts
      a payload back in the visible buffer), but a silent refusal reads as a
      missed keystroke, so it is stated (design round 1, D6).
    * ``"timeout"`` — the clipboard did not answer inside
      :data:`~local_operator.clipboard.CLIPBOARD_TIMEOUT_S`. Also not a
      statement about what was on it. Split out of ``"nothing"`` because the
      collapse was actively misleading on the shape users hit most: under CPU
      load 8 of 10 reads timed out, and every one told a user holding a valid
      screenshot that their clipboard was empty (ux round 1, U3). A retry is
      the move that helps here and the move that cannot help there, so one
      sentence could not serve both.
    * ``"read-no-space"`` — the read never happened because there was no room
      to stage it: the scratch directory the file-based backends need could not
      be allocated and the OS said the volume or the quota was full. The move
      is to free space, and it is the ONLY move: ``copy again``, which is what
      every other down-the-list reason implies, cannot help on a full disk, and
      the failure surfaces as a paste that kills the app rather than as
      anything about a disk (2026-09-17).
    * ``"read-failed"`` — the read never happened for any other reason: a
      scratch allocation refused for something other than space, an allocation
      refused while the scratch bases looked writable to a probe, or an
      exception escaping a backend and caught by the guard in
      :func:`~local_operator.clipboard.read_clipboard`. One value for all of
      them because the distinction is not one this code can establish, and the
      honest thing for the app to say is exactly what it knows: the clipboard
      was not read. The remedy is the PATH route, not a retry — half of this
      value is a permanent refusal (a read-only or missing scratch base) where
      a retry cannot work, and pasting a file path never touches the clipboard
      at all (review round 1, NIT-5 / QA Q2).

    The app owns the wording, the same way :class:`EditorCopyStale` leaves the
    card to the app; this only says which of them happened.

    THIS NOTICE IS NOT A DISCOVERY SURFACE, and an earlier revision's attempt
    to make it one is recorded here because the reasoning looks right and is
    not. It carried a ``suggest_system_paste`` flag that appended "Try
    ctrl+v." on the empty-paste route only, on the argument that telling a user
    who just pressed ``Ctrl+V`` to press ``Ctrl+V`` reads as the app missing
    the key. The flag was unsalvageable in both directions (design/ux round 1,
    D1/U1):

    * The route it fired on requires a bare ``ESC[200~ ESC[201~``, which only
      cmux and multiplexers send \u2014 and there ``Cmd+V`` already works, so the
      hint reached exactly the users who did not need it.
    * The route where a user IS stranded delivers zero bytes, so no ``Paste``
      event exists and no notice of any kind can be raised.
    * Even on the route it did fire on, ``reason="nothing"`` means the
      clipboard held nothing attachable \u2014 so ``Ctrl+V`` would return the same
      empty answer. The advice could not have helped even where it appeared.

    ``ctrl+v`` is taught ambiently instead, by
    :data:`~local_operator.tui.widgets.welcome.TIPS` and ``/help``, which do
    not depend on an event the terminal never sends.
    """

    def __init__(self, reason: str = "nothing") -> None:
        super().__init__()
        self.reason = reason


class EditorCopied(Message):
    """Posted when a composer drag finishes on a real selection AND copy is armed.

    Posted only by :meth:`Editor.action_copy` (the highlight-then-Ctrl+C
    press). A drag never reaches this: drag-copy is the transcript's
    gesture, not the composer's.

    Carries the text rather than leaving the app to re-read the widget: the
    selection is live state, and by the time a message is delivered a later
    keystroke may already have moved the caret — which, through
    ``TextArea._watch_selection``, is exactly the thing that collapses it. The
    same "ride the message" rule as :class:`EditorSubmitted`'s attachments.

    Separate from ``TextSelected`` (the transcript's copy trigger) because the
    composer never reaches ``Screen.selections`` at all; see
    :meth:`Editor._copy_drag` for why. The app answers both with one
    clipboard write and one toast, so the two gestures stay one behaviour.
    """

    def __init__(self, text: str) -> None:
        super().__init__()
        #: The document text the drag covered, as ``TextArea.selected_text``
        #: reports it at release.
        self.text = text


class InterruptRequested(Message):
    """Posted on Ctrl+C: abort the running turn, never exit the app."""

    def __init__(self) -> None:
        super().__init__()


class StopRequested(Message):
    """Posted on Esc with no picker open: stop whatever the agent is doing.

    Separate from :class:`InterruptRequested` (Ctrl+C) because the app answers
    them differently: Esc first refuses a pending tool-approval prompt, and only
    aborts when there is a turn to abort, while Ctrl+C always interrupts.
    """

    def __init__(self) -> None:
        super().__init__()


class CredentialArmChanged(Message):
    """Posted when the composer arms (or disarms) an inline credential capture.

    The armed state changes what the next PASTE means, so it owes the operator
    the same legibility bang-mode owes them for what the next ENTER means — and
    for a sharper reason: bang-mode's worst misread runs a command the user can
    see, while a misread arm puts a plaintext secret in scrollback that no
    keystroke can recall (design round 1, D2).

    The editor owns the STATE (it alone sees the paste and the token) and the
    app owns the VOICE, the same split :class:`EditorPasteEmpty` and
    :class:`ShellModeChanged` already draw.

    ``reason`` is why the arm ENDED, and is empty on the arming edge. The app
    speaks only for a disarm the operator might not expect: ``"captured"``
    needs no words (the marker is the receipt) and ``"gone"`` was the operator
    deleting the token, but ``"argument"`` is the one where they typed on and
    the mode changed under them.

    ``typing`` distinguishes the TWO armed states, which owe the operator
    different words: merely armed is "the next paste is captured", while typing
    is "the keys you are pressing right now are being masked". Carried on the
    message rather than read back off the editor because the app's handler is
    where the hint is chosen, and a handler that asked the widget would race the
    next keystroke — the state it painted would be the one after the transition
    it was told about.
    """

    def __init__(self, active: bool, *, reason: str = "", typing: bool = False) -> None:
        super().__init__()
        self.active = active
        self.reason = reason
        self.typing = typing


class CredentialUnredacted(Message):
    """Posted when Esc restored a typed secret into the composer as plaintext.

    The one exit that ENDS with the secret in the document. Every other way out
    of a capture either mints a chip or leaves inert mask cells, so this is the
    only transition after which the buffer holds something the operator must be
    told is now visible and sendable.

    It exists because the frame cannot say it on its own: the unredact reverts
    the amber marker and drops the masking notice, so the composer looks
    ORDINARY at exactly the moment it is holding a plaintext credential — and
    the next Enter, the single most likely keystroke, submits it. Measured on
    this branch, that Enter reproduced the pre-fix leak byte for byte (design
    round 1, D1).

    Carries the LENGTH and never the value, the same discipline the chip label
    and the journal follow: the app needs to say how much came back, not what.

    Editor owns the state, app owns the voice — the split
    :class:`CredentialArmChanged` and :class:`ShellModeChanged` already draw.
    """

    def __init__(self, length: int) -> None:
        super().__init__()
        self.length = length


class ShellModeChanged(Message):
    """Posted when bang-mode is entered or left.

    The editor owns the mode (it is a property of the composer, like the
    slash picker) and the app owns the chrome that has to follow it — the
    dock class that recolors the chevron. The message is the seam: a
    widget that reached into ``#input-dock`` would invert the dependency
    this module is arranged around.
    """

    def __init__(self, active: bool) -> None:
        super().__init__()
        self.active = active


class EditorQuit(Message):
    """Posted on Ctrl+D or Cmd+D with an empty buffer."""

    def __init__(self) -> None:
        super().__init__()


class InlineCommandRequested(Message):
    """Posted when an INLINE slash command is run out of the middle of a draft.

    A command typed at the start of the buffer runs through the ordinary submit
    path (``EditorSubmitted`` with a slash-shaped ``text``): the whole buffer IS
    the command, so submitting and clearing is exactly right. An INLINE command
    is different — the user typed a message and then remembered to route it, so
    the ``/command`` token is spliced OUT of the draft and the rest of the
    message is left in the composer untouched. This message carries just the
    command text (``/team ops``) for the app to dispatch, while the editor keeps
    ownership of the surviving draft.

    Split from ``EditorSubmitted`` deliberately: a submit clears the buffer and
    records history, neither of which an inline run wants — the draft is still
    unsent, and the command is not a prompt the user would page back to.
    """

    def __init__(self, command_text: str) -> None:
        super().__init__()
        self.command_text = command_text


class ModelQueryOpened(Message):
    """Posted when the buffer enters ``/model …`` and the model list appears.

    The editor knows WHEN the list opens (it parses the buffer) but nothing about
    what belongs in it, and the app knows the catalogue but not the keystrokes.
    This message is the seam. It fires on the closed→open TRANSITION only, so
    typing a query does not re-trigger a provider fetch per character.
    """

    def __init__(self) -> None:
        super().__init__()


class ArgumentQueryOpened(Message):
    """Posted when the buffer enters ``/<command> …`` for a list-taking command.

    Carries the command WORD because every list is a different set — every
    loginable provider, only the ones holding a credential, the two approval
    modes, the rungs THIS model accepts — and the app cannot recover which one
    from the buffer once the message is queued.

    Like :class:`ModelQueryOpened` it fires on the TRANSITION only, so the app
    builds the rows once per opening rather than once per keystroke. That is
    what makes a list affordable when filling it costs a credential-store read.
    """

    def __init__(self, command: str) -> None:
        super().__init__()
        self.command = command


class SkillQueryOpened(Message):
    """Posted when the buffer enters a ``$skill`` token, so the app fills rows.

    Carries nothing: there is exactly one skill vocabulary per session, unlike
    the per-command argument sets :class:`ArgumentQueryOpened` has to name.

    Transition-only, for the same economy: discovery walks the filesystem, so
    it happens once per token rather than once per keystroke. Leaving the token
    re-arms it (``Editor._skill_choices_requested``), which is what lets the
    app re-answer with a fresh set on the next ``$``.
    """


class FileQueryOpened(Message):
    """Posted when the buffer enters an ``@path`` token, so the app fills rows.

    CARRIES THE DIRECTORY PART, unlike :class:`SkillQueryOpened`, which carries
    nothing. That difference is the whole design of this message. A skill
    vocabulary is fixed for the session, so one message per token is enough. A
    file vocabulary is not: ``@src/`` and ``@src/ap`` list the SAME directory,
    but ``@src/`` and ``@src/sub/`` list DIFFERENT ones. Keying the re-arm on
    the token — the rule ``SkillQueryOpened`` uses — would list the parent
    forever as the user typed deeper.

    So the editor re-posts this whenever the directory part changes, not merely
    when the token opens. That is the same problem
    :class:`RefreshArgumentChoices` solves for a two-level argument whose choice
    set changes under a standing command word, and the economy it documents is
    preserved the same way: one scan per DIRECTORY, not one per keystroke.
    """

    def __init__(self, directory: str) -> None:
        super().__init__()
        #: The directory part of the token, as :func:`split_token` reads it —
        #: ``""`` for a bare ``@``, ``"src/"`` for ``@src/ap``. The app resolves
        #: it against the session cwd; it is never an absolute path of the
        #: app's choosing.
        self.directory = directory


class RefreshArgumentChoices(Message):
    """Posted when the rows an open argument list should offer have changed
    UNDER the same command word — which :class:`ArgumentQueryOpened` can never
    see, because it fires on the command-word transition only.

    Exists for two-level arguments: ``/mcp`` offers its subcommands in the
    first argument slot and the servers that subcommand can act on in the
    second, so the choice set changes when the subcommand is completed while
    the command word stands still. The editor tracks the SUBCOMMAND slot and
    posts this when it changes; the app refills the picker exactly like an
    opening. Keeping this per-command and explicit (rather than refilling
    every list per keystroke) preserves the cost argument
    :class:`ArgumentQueryOpened` documents — a credential-store read per
    character typed.
    """

    def __init__(self, command: str, caret: int) -> None:
        super().__init__()
        self.command = command
        #: Whole-buffer offset the editor parsed at when it posted this. The
        #: app's refill builder re-parses at the LIVE caret, so a message that
        #: sat queued across a caret-only move (``home`` then ``end`` on an
        #: open ``/mcp `` list) would refill against a position that no longer
        #: has an argument — and close the list the later key just reopened
        #: (#393). The handler drops a message whose caret no longer matches.
        self.caret = caret


class ArgumentHighlightChanged(Message):
    """Posted when the row the user's eye is on in an ARGUMENT list changes.

    Carries the command word and the highlighted value name (``None`` when the
    list closed or emptied). The one consumer is live preview: ``/theme``
    applies the highlighted theme as the user arrows or hovers through the
    rows, and restores the real one when the list goes away. Every other
    command ignores it — previewing is an explicit opt-in on the app side,
    because most argument rows (a credential to remove, a provider to log
    into) have no meaningful "try it on" semantics.
    """

    def __init__(self, command: str, name: str | None) -> None:
        super().__init__()
        self.command = command
        self.name = name


#: The composer's resting prose. Named rather than inlined because the app
#: swaps it for :func:`read_only_placeholder` while the full-page subagent
#: view is open and has to be able to put this one back.
#:
#: It carried a ``ctrl+v pastes an image`` suffix for one release, added as the
#: discoverability answer for a user whose `Cmd+V` was swallowed by the
#: terminal with no way to learn the key that worked. That argument no longer
#: holds: `Cmd+V` is now bound and arrives on every terminal implementing the
#: kitty keyboard protocol, so the Mac gesture a user already knows simply
#: works and needs no teaching. Terminal.app still cannot deliver the chord,
#: and ``/help`` names ``ctrl+v`` as the fallback there — a conditional
#: statement needs room to qualify itself, which a one-line placeholder does
#: not have and a help table does. Removed rather than reworded because
#: permanent composer real estate is the most expensive surface in the app.
#:
#: KEYED (``tui.composer.placeholder_default``) and resolved at paint time. The
#: module constant below is the rendering at import / last locale move, kept for
#: callers (tests, the e2e harness) that name it; EVERY runtime reader goes
#: through :func:`default_placeholder` — :attr:`Editor.resting_placeholder` and
#: the constructor default — so a live ``/language`` switch is not shadowed by
#: the language the process booted in (the by-value-at-import bug class that
#: ``tui.notify._reload_copy`` documents). The read-only hint below also resolves
#: at render time; the remaining mode placeholders are not keyed yet.
_composer_t = tr("tui.composer")


def default_placeholder() -> str:
    """The resting composer invitation in the ACTIVE language, resolved now."""
    return _composer_t(_composer_keys.placeholder_default())


DEFAULT_PLACEHOLDER = default_placeholder()


def _reload_copy() -> None:
    """Re-materialise :data:`DEFAULT_PLACEHOLDER` after a locale move."""
    global DEFAULT_PLACEHOLDER
    DEFAULT_PLACEHOLDER = default_placeholder()


register_refresh(_reload_copy)


#: What the composer says while it refuses input. It names the state AND the
#: consequence, because the only useful thing to tell someone whose keys are
#: being ignored is how to get a composer that accepts them.
def read_only_placeholder() -> str:
    """Resolve the read-only hint now, not in the language of module import.

    The key token belongs to the keyboard binding, not the translator. The app
    also calls this through its mode ladder when a mounted locale changes.
    """
    from local_operator.i18n.keys import tui_editor_readonly

    return tr("tui.editor_readonly")(tui_editor_readonly.hint(key="esc"))


#: What the composer says while the `/btw` aside card owns it — what the FIELD
#: does, in ``DEFAULT_PLACEHOLDER``'s shape, and nothing about how to leave.
#:
#: It used to read "Aside — esc returns to the chat". That was right while the
#: card floated 88 cells wide four rows away; once the two share a column and
#: sit one row apart, the card's own pinned footer already says `esc back to
#: the chat` two rows above, and two nearly consecutive rows both opening with
#: `esc`, in two different verbs, read as repetition in a unit whose whole
#: argument is that it is one thing. The card keeps the exit — its footer is
#: chrome and `esc` is never shed from it — and this says what typing here
#: will do. Half the cells, so it also survives a narrow terminal.
ASIDE_PLACEHOLDER = "Ask the aside…"

#: What the composer says in bang-mode. The first clause is opencode's
#: sentence — what typing here WILL DO — and the second names the way out,
#: because entry is taught three ways (tip, placeholder, and the ``$``
#: marker — a shape change, not a hue, so it survives ``NO_COLOR``; #385)
#: while exit was taught by nothing on screen (design round 1, D2): the
#: placeholder is the one surface guaranteed visible the moment the mode
#: opens on an empty buffer, which is exactly when a first-timer looks
#: for the door.
SHELL_PLACEHOLDER = "Run a command… — esc to leave"


@dataclass(frozen=True)
class RecallState:
    """Prompt-history recall position and the draft it displaced.

    ``index`` is ``None`` when the user is not navigating. The stash is the
    unsent buffer saved when Up first left it, so Down past the newest entry
    can bring it back; it belongs to the session that was being edited, which
    is why it rides on the session's draft across a sidebar switch.
    """

    index: int | None
    stash: str
    stash_attachments: dict[int, Marked]


class Editor(TextArea):
    """Multiline prompt editor with submit-on-Enter, history, slash-completion."""

    #: Word-wise caret movement on the macOS chord, ADDED to the ``ctrl+arrow``
    #: bindings ``TextArea`` already ships rather than replacing them: the ctrl
    #: chord is the Linux/Windows convention and costs nothing to keep, so both
    #: platforms' muscle memory works in the same build.
    #:
    #: This half only covers terminals that encode option+arrow as a CSI
    #: sequence with modifier 3 (``\x1b[1;3D``), which Textual's parser resolves
    #: to the ``alt+left`` key name. The other encodings are handled elsewhere:
    #: the ``Esc``-prefixed form arrives as two separate events and is coalesced
    #: in :meth:`_on_key`, and the readline meta form is bound below. All four
    #: are pinned in ``tests/unit/tui/test_word_caret.py``.
    #:
    #: ``alt+b``/``alt+f`` are the readline word-motion chords, and they are
    #: bound because a terminal may REWRITE the arrow away before this app ever
    #: sees a key. Ghostty ships exactly that as a factory default (verified
    #: with ``ghostty +show-config --default``, which ignores user config, on
    #: 1.3.1)::
    #:
    #:     keybind = alt+arrow_left=esc:b
    #:     keybind = alt+arrow_right=esc:f
    #:
    #: so ``⌥←`` is turned into meta-b upstream and the fact that it was an
    #: arrow is destroyed. What reaches Textual then depends on the keyboard
    #: protocol, and ONLY the legacy row was covered before:
    #:
    #: ==================  ================  ==============  =============
    #: terminal state      bytes             Textual key     bound by
    #: ==================  ================  ==============  =============
    #: legacy encoding     ``\x1bb``         ``ctrl+left``   ``TextArea``
    #: kitty protocol      ``\x1b[98;3u``    ``alt+b``       this table
    #: ==================  ================  ==============  =============
    #:
    #: Textual negotiates the kitty protocol, so the second row is the one a
    #: default Ghostty actually lands on; the first is why the bug hides so
    #: well, since the same corrupted bytes happen to decode to a bound key
    #: once the protocol is off. Nothing about the chord differs to the user —
    #: only the protocol state — which is why this looked like it worked in a
    #: plain terminal and failed under a multiplexer speaking kitty.
    #:
    #: This is NOT multiplexer-specific: a multiplexer that re-encodes
    #: faithfully still forwards ``alt+b``, because ``alt+b`` is genuinely what
    #: the terminal handed it. The same keys are also what iTerm2 and
    #: Terminal.app send with "Use Option as Meta" enabled, so binding them is
    #: correct on its own terms rather than a workaround for one terminal.
    #:
    #: There is no shift variant to add: Ghostty has no ``alt+shift+arrow``
    #: default, so ``⌥⇧←`` survives intact as ``\x1b[1;4D``. That asymmetry —
    #: selection-by-word working while movement-by-word did not — is the
    #: signature of this bug (see #518).
    #:
    #: ``show=False`` to match every other binding in this app — the footer is
    #: not a key reference here (see ``OperatorApp.BINDINGS``).
    #:
    #: Textual MERGES a subclass's ``BINDINGS`` with its bases' rather than
    #: overriding them, so declaring this attribute does not cost the editor any
    #: inherited key (verified against textual 8.2.8: the instance's resolved
    #: binding map holds ``alt+left`` AND ``ctrl+left``).
    #: NOTE the vertical chords are deliberately ABSENT from this table. They
    #: are handled in :meth:`_on_key` by :attr:`VERTICAL_CHORD_KEYS` instead,
    #: because a key with a ``Binding`` and NO ``_on_key`` branch reaches the
    #: action and nothing else — which is exactly how a previous revision
    #: destroyed a typed slash command (code round 2 F5, ux round 2 U6). See
    #: that table.
    #: ``ctrl+v`` is THE clipboard paste in this composer, and it OVERRIDES
    #: ``TextArea``'s own ``ctrl+v`` → ``action_paste`` rather than sitting
    #: beside it. Two separate facts make this binding the whole fix for
    #: issue #372 outside cmux, and both were measured rather than assumed:
    #:
    #: 1. **``Cmd+V`` is only reachable on some terminals.** With an image-only
    #:    pasteboard, Terminal.app delivers ZERO bytes on ``Cmd+V`` and beeps —
    #:    not an empty bracketed paste, nothing at all, captured with a
    #:    raw-mode PTY probe — so there it is unreachable by any application.
    #:    Ghostty, which speaks the kitty keyboard protocol, instead FORWARDS
    #:    it as ``ESC[118;9u`` (Super+v), which Textual decodes as ``super+v``.
    #:    ``Ctrl+V`` delivers on both, so it is the portable key; ``super+v``
    #:    is bound beside it below rather than instead of it. An earlier
    #:    revision of this note claimed both terminals sent nothing, which was
    #:    true only of Terminal.app. See
    #:    ``docs/evidence/cmd-chords/MEASURED.md``.
    #: 2. **Textual's ``ctrl+v`` pastes the WRONG buffer.**
    #:    ``TextArea.action_paste`` inserts ``App.clipboard``, Textual's
    #:    INTERNAL buffer, which a copy made in any other application never
    #:    fills. Left in place it makes ``Ctrl+V`` a key that silently does
    #:    nothing on exactly the gesture a user means by it.
    #:
    #: Overriding works because Textual RESOLVES A KEY TO THE MOST DERIVED
    #: BINDING even though it merges the tables: verified against textual
    #: 8.2.8 by inspecting the resolved binding map (``ctrl+v`` maps to this
    #: action alone) and by pressing the key in a pilot (``action_paste`` does
    #: not run). That is the opposite of the ``alt+left`` note above, where
    #: merging was the point — same mechanism, different consequence, because
    #: here the keys collide.
    #:
    #: ``super+v`` rides the SAME binding, and that placement is deliberate.
    #:
    #: THE DISPATCH RULE, measured against textual 8.2.8 rather than assumed,
    #: because an earlier revision of this file stated it backwards and the
    #: wrong version is load-bearing enough to mislead: ``_on_key`` runs
    #: FIRST, and a binding fires only if ``_on_key`` did not consume the key
    #: with ``event.stop()``. A normal ``Binding`` does not bypass ``_on_key``
    #: at all — ``super+v`` enters it exactly like ``ctrl+v``, finds no branch
    #: claiming the key, and falls through to this action. (The one shape that
    #: genuinely skips ``_on_key`` is a PRIORITY binding, which is dispatched
    #: ahead of the focused widget entirely. None here are priority.)
    #:
    #: So the choice is not "binding or ``_on_key``" but whether the press has
    #: to be read against state ``_on_key`` owns. Paste does not: NOTHING in
    #: ``_on_key`` inspects ``ctrl+v``, no other handler claims the key, and no
    #: picker or mode changes what it means. The binding is therefore the whole
    #: behaviour. ``super+c`` is the case that goes the other way — see
    #: :meth:`_on_key`, where it joins ``ctrl+c``.
    #:
    #: Binding it CANNOT double-paste, which is the load-bearing measurement.
    #: Ghostty forwards ``super+v`` only when it has nothing to paste itself:
    #: with TEXT on the clipboard it consumes the key and bracket-pastes (21
    #: bytes, ``ESC[200~…ESC[201~``, no key event), and only with an
    #: image-only pasteboard does the app see ``ESC[118;9u``. The two cases are
    #: disjoint, so this action and the terminal's own paste can never both
    #: run for one press.
    #:
    #: Cmd+D joins Ctrl+D's native forward-delete binding for non-empty drafts.
    #: The empty-buffer quit is consumed by ``_on_key`` first; leaving the
    #: Textual binding in place here keeps both meanings on one dispatch path.
    #:
    #: Do NOT recommend ``performable:super+v=paste_from_clipboard`` to make
    #: this more reliable: measured, that prefix makes the image-only case
    #: deliver ZERO bytes, i.e. strictly worse. The default binding already
    #: forwards.
    #:
    #: ``show=False`` to match every other binding in this app; the key is
    #: taught in ``/help`` and in the paste notice instead.
    BINDINGS = [
        Binding("alt+left", "cursor_word_left", "Cursor word left", show=False),
        Binding("alt+right", "cursor_word_right", "Cursor word right", show=False),
        Binding("alt+shift+left", "cursor_word_left(True)", "Select word left", show=False),
        Binding("alt+shift+right", "cursor_word_right(True)", "Select word right", show=False),
        Binding("alt+b", "cursor_word_left", "Cursor word left", show=False),
        Binding("alt+f", "cursor_word_right", "Cursor word right", show=False),
        Binding("ctrl+v,super+v", "system_paste", "Paste from the system clipboard", show=False),
        Binding("super+d", "delete_right", "Delete character right", show=False),
        # The inverse of the collapse: put a collapsed paste's text back in the
        # buffer. This is the whole reason the feature ships with no setting -
        # "I wanted that paste raw" is a per-PASTE want, not a per-user one, and
        # a global boolean cannot express it. So this key has to work.
        #
        # `ctrl+o` audited against textual 8.2.8's RESOLVED binding map in a
        # live pilot, the way the `ctrl+home`/`ctrl+end` note in
        # `OperatorApp.BINDINGS` documents, rather than assumed: the editor
        # instance answers `ctrl+e` with `cursor_line_end` (TextArea binds
        # `end,ctrl+e`) and `ctrl+v` with `system_paste`, while `ctrl+o` is
        # bound by nothing on the editor, the Screen (`tab`, `shift+tab`,
        # `ctrl+c`, `super+c`) or the App (`ctrl+q`, `ctrl+c`, `ctrl+p`). The
        # other free chords were rejected on meaning, not availability:
        # `ctrl+r` is reverse-history-search everywhere and this composer HAS
        # history, `ctrl+j` is LF and risks aliasing Enter, `ctrl+s` reads as
        # save. `ctrl+t/g/b/f/l` are already claimed by the app.
        #
        # A binding rather than an `_on_key` branch, by the rule recorded above
        # for `ctrl+v`: nothing in `_on_key` inspects this key and no picker
        # changes what it means, so the binding is the whole behaviour.
        Binding("ctrl+o", "expand_paste", "Expand the paste at the cursor", show=False),
    ]

    #: The CSI-modifier spelling of every vertical option chord, mapped to the
    #: plain key it must be INDISTINGUISHABLE from.
    #:
    #: Vertical chords are normalised to their plain arrow at the top of
    #: :meth:`_on_key` rather than bound as actions, and the distinction is
    #: load-bearing. ``up``/``down`` are claimed by FOUR handlers in this widget
    #: — the model picker, the command picker, history navigation, and finally
    #: TextArea's caret move — and every one of them lives inside ``_on_key``
    #: and gates on the literal key name. A bound chord with no ``_on_key``
    #: branch of its own passes straight through those four rungs to its
    #: action, so ``alt+up`` reached only a reimplementation of the last two
    #: and silently closed an open picker, overwriting a half-typed slash
    #: command with a history entry on exactly the terminals where the key had
    #: previously been a harmless no-op.
    #:
    #: Rewriting the key is therefore not a shortcut but the correctness
    #: argument: there is ONE implementation of what ``up`` means, and the chord
    #: cannot drift from it because it does not have its own. Anything added to
    #: the plain-arrow path in future is inherited for free.
    VERTICAL_CHORD_KEYS = {
        "alt+up": "up",
        "alt+down": "down",
        "alt+shift+up": "shift+up",
        "alt+shift+down": "shift+down",
    }

    #: Every key that, arriving on the message pump turn after an ``escape``,
    #: proves that escape was the first half of an option+arrow chord rather
    #: than a press of its own. Maps the key to what the chord should DO.
    #:
    #: ``None`` means "cancel the escape and let the key through to its ordinary
    #: handler". The vertical arrows use it: ``⌥↑``/``⌥↓`` is a real macOS chord
    #: (move by paragraph), so a user who has just learned ``⌥←`` works will try
    #: it, and on an Esc-prefixed terminal that used to stop the turn AND
    #: overwrite the draft from history — strictly worse than the bug this class
    #: set out to fix (ux round 1, U2). They map to ``None`` rather than to a
    #: paragraph action deliberately: this composer's ``up``/``down`` already
    #: carry history navigation and caret movement, and inventing a paragraph
    #: motion here would be a second, competing meaning for the same physical
    #: key. Cancelling the stop and passing the key through gives ``⌥↑`` exactly
    #: the behaviour of ``↑``, which is the conservative reading and never
    #: destroys a turn or a draft.
    #:
    #: An earlier revision excluded the vertical arrows entirely, reasoning that
    #: swallowing an Esc for them would lose a stop. That was written when the
    #: deferral was a 100 ms wall-clock window; at one pump turn the race is
    #: microseconds wide and the same argument that admits ``left``/``right``
    #: admits these.
    #:
    #: Values are UNBOUND METHODS, not action-name strings. A string went
    #: through ``getattr(self, f"action_{name}")`` and could only fail at
    #: keypress time if an action were ever renamed (code round 1, F4); a
    #: direct reference fails at import instead.
    ESCAPE_CHORD_KEYS: dict[str, tuple[Callable[..., None], bool] | None] = {
        "left": (TextArea.action_cursor_word_left, False),
        "right": (TextArea.action_cursor_word_right, False),
        "shift+left": (TextArea.action_cursor_word_left, True),
        "shift+right": (TextArea.action_cursor_word_right, True),
        "up": None,
        "down": None,
        "shift+up": None,
        "shift+down": None,
    }

    #: Maximum remembered prompts.
    HISTORY_LIMIT = 200

    #: Command words whose ARGUMENT is a model selector. Both spellings, because
    #: `/models` is a registered alias and a user who typed the alias should get
    #: the same list.
    MODEL_COMMANDS = ("model", "models")

    #: Commands that DESTROY what a chosen row names. `/logout` removes a
    #: credential and an OAuth one costs another browser round trip to get back,
    #: so its rows are gated harder than the shared ambiguity rule gates the
    #: rest: see :meth:`_picker_choice_is_unambiguous` and :meth:`_apply_command`.
    #:
    #: `/delete` joins it for the plainest reason in the tuple's history: its one
    #: row IS the confirmation, and a single Enter on a highlighted row must not
    #: be able to remove a conversation. The gate turns that Enter into a FILL of
    #: the word `yes`, so the deletion is authorised by a second submission
    #: rather than by a keystroke — the shape `/logout`'s rows already have,
    #: reused rather than a second confirmation mechanism.
    DESTRUCTIVE_COMMANDS = ("logout", "delete")

    #: Commands whose ARGUMENT is a NAME optionally followed by a free-text
    #: message (`/team <name> <request>`, `/agent <name> <message>`). Completing
    #: the name adds a trailing SPACE and parks the caret after it so the user
    #: can keep typing the message — it does NOT submit, unlike the enum-tail
    #: argument commands (`/login`, `/effort`, the model list) where the
    #: argument IS the whole command and Enter runs it. A blank Enter after that
    #: space is the attach-only switch, and a typed message then Enter sends it:
    #: both already emerge from the tokenizer closing the argument list on the
    #: space and the app's dispatch collapsing a bare name to attach-only, so no
    #: dispatch/registry change is needed — only completion inserts the space.
    #:
    #: A local class tuple mirroring ``MODEL_COMMANDS`` rather than a new
    #: ``ArgumentMode`` member: the mode enum is a shared surface (the mobile
    #: daemon projects it, ``set_commands``/``opens_a_list`` branch on it), and a
    #: new member would force a re-audit of every ``arguments is/==`` site for a
    #: two-command editor-local exception. Both spellings, because the alias is
    #: itself a runnable command — same reason ``MODEL_COMMANDS`` lists
    #: ``models``.
    #:
    #: It mirrors the registry's ``SlashCommand.name_argument`` flag, which is what
    #: `set_commands` derives ``_name_prompt_commands`` from: the flag exists
    #: because "has a name slot" and "has a value list" stopped being the same
    #: question once `/goal` and `/loop` gained a flag row. This tuple stays the
    #: editor's own vocabulary for the completion and highlight paths, and
    #: ``test_slash_goal_loop_flags`` pins the two to each other so the mirror
    #: cannot drift.
    NAME_ARGUMENT_COMMANDS = ("team", "teams", "agent", "agents")

    #: The discoverability hint shown the moment a NAME+message name is completed
    #: with an empty tail (ux round 1, U1/U2). Names both outcomes of the parked
    #: caret — a blank Enter switches, a typed message sends — so the divergence
    #: from the enum-tail commands (Enter-on-a-row runs immediately) is visible
    #: BEFORE the user commits, not inferred from a transcript notice afterwards.
    #: Shown in the picker's own notice row and withdrawn as soon as a message
    #: character is typed. See :meth:`_name_switch_hint`.
    NAME_SWITCH_HINT = "Enter to switch · type a message to send"

    #: The attachment chip's two grounds, on top of everything ``TextArea``
    #: already declares. Component classes rather than hexes in Python so the
    #: colours sit in the stylesheet beside every other composer colour and
    #: follow the theme's ``$lo-*`` variables through a theme switch.
    COMPONENT_CLASSES = TextArea.COMPONENT_CLASSES | {
        "text-area--attachment-marker",
        "text-area--attachment-marker-selected",
        # Slash-command syntax highlighting (see :meth:`_paint_slash`). Component
        # classes rather than Python hexes for the same reason the chip uses
        # them: the colours live in the stylesheet beside every other composer
        # colour and follow the theme's ``$lo-*`` variables through a theme
        # switch for free.
        "text-area--slash-command",  # recognized /command word
        "text-area--slash-argument",  # recognized team/agent NAME
        "text-area--slash-unknown",  # a leading /word that is NOT a command
        "text-area--credential-armed",  # a /credential token arming a capture
        # A resolvable `@path` reference. The fourth member of the same
        # family as the three above — a span of the buffer the composer can
        # name as structure rather than prose — and the only one that was
        # missing its ink (design round 1, D2: measured 1.00:1 against the
        # prose beside it, because there was no rule at all). See
        # `_reference_runs` for what "resolvable" is asked, and why.
        "text-area--at-reference",
        # The `$skill` pair (see `_skill_runs`): a `$name` the submit trigger
        # ACCEPTS, wherever it sits on a line that will be scanned — the fifth
        # sentence in the composer's vocabulary of "structure that will NOT be
        # sent as message text" — and the muted ink for one that will not. The
        # same component-class/stylesheet reason as the five above.
        "text-area--skill",
        "text-area--skill-unknown",
    }

    def __init__(
        self,
        placeholder: str | None = None,
        commands: list[SlashCommand] | None = None,
    ) -> None:
        # Built BEFORE super().__init__: TextArea's constructor loads its
        # initial document, which funnels through load_text() and therefore
        # through _sync_picker().
        self._picker = CommandPicker(
            self._apply_command, self._on_picker_highlight, self._on_picker_preview
        )
        # What an accept key would DO to a highlighted row is a question about
        # this buffer and caret, so the editor owns the answer and the picker
        # asks it per painted row (design round 1, D5). Installed here rather
        # than set at each sync: a flag would have to be refreshed after the
        # arrow keys, after the app's one-tick-later refill and after every
        # buffer mutation, and one missed site is a row whose mark lies.
        self._picker.set_send_predicate(self._file_row_would_send)
        self._model_picker = ModelPicker(self._apply_model)
        # Which list-taking command the argument list is currently open for, or
        # None when the buffer is not in one. This is the transition edge the
        # ArgumentQueryOpened message rides: without it the app would rebuild
        # the rows on every character typed into the query. Assigned here for
        # the same reason as the pickers — _sync_picker() reads it during
        # super().__init__().
        self._argument_command: str | None = None
        #: The first argument SLOT of a two-level command (``/mcp login``)
        #: whose choice set depends on it; ``None`` for one-level commands.
        self._argument_subcommand: str | None = None
        #: The argument text a `/tag` refresh was last posted for. Unlike the
        #: two-level commands, `/tag`'s row set includes a CREATE row whose
        #: name is the typed query, so every keystroke can change the rows.
        self._tag_query: str | None = None
        #: True while a :class:`SkillQueryOpened` has been posted for the token
        #: the caret is in. The transition latch for the skill list, mirroring
        #: ``_argument_command``'s role for argument lists; cleared on leaving
        #: the token so the next ``$`` asks again. Assigned here because
        #: ``_sync_picker`` reads it during ``super().__init__()``.
        self._skill_choices_requested: bool = False
        #: The DIRECTORY a :class:`FileQueryOpened` has been posted for, or
        #: ``None`` outside an ``@`` token. The file list's re-arm latch, and it
        #: holds a directory rather than a bool because the file vocabulary
        #: changes UNDER a standing token: ``@src/`` and ``@src/ap`` are the same
        #: scan, ``@src/sub/`` is a different one. A bool latch — the rule the
        #: skill list can afford — would list the parent directory forever as
        #: the user typed deeper. Assigned here because ``_sync_picker`` reads
        #: it during ``super().__init__()``.
        self._file_choices_requested: str | None = None
        # Command words (primaries AND aliases) whose argument opens the value
        # list, and the subset of those the bare command cannot stand without.
        # DERIVED from the registry in :meth:`set_commands` rather than listed
        # here: a hand-kept tuple beside a registry that already states the fact
        # is a second source of truth, and the way it fails is a command whose
        # description advertises options the editor never offers.
        self._argument_commands: tuple[str, ...] = ()
        self._required_argument_commands: tuple[str, ...] = ()
        # Every registered command word (primaries AND aliases), lower-cased,
        # for the highlighter's "is this leading /word a real command?" oracle,
        # AND for the inline tokenizer's nested-slash rule (a slash inside an
        # engaged command's argument is plain text). Derived from the registry in
        # :meth:`set_commands` — the render pass must not import the app (which
        # owns ``slash_command_for``): editor.py is imported BY app.py, so the
        # dependency only goes one way. The same name-in-``names`` membership
        # ``slash_command_for`` uses is reproduced here so the highlight cannot
        # claim a command the dispatch would reject.
        self._command_names: frozenset[str] = frozenset()
        # Commands whose argument is a prompt (goal/loop/team/agent/btw). Same
        # derive-from-registry reason as the tuples above; read during the
        # inline run to decide reassemble-to-front vs splice-and-run.
        self._prompt_commands: tuple[str, ...] = ()
        self._prompt_command_names: frozenset[str] = frozenset()
        self._name_prompt_commands: frozenset[str] = frozenset()
        # The team/agent NAMES the open argument list is offering, pushed by the
        # app in ``on_argument_query_opened`` (see :meth:`set_name_choices`).
        # A frozenset so the render pass tests membership in O(1): the render
        # path must never walk the team/agent registries itself — that is I/O,
        # and ``render_line`` runs on every keystroke-frame. Empty until the
        # list has opened at least once. Empty-only catch-up asks the app again
        # when a registry arrives late, so a hand-typed exact name lights as soon
        # as the roster snapshot exists without putting I/O on the render path.
        self._name_choices: frozenset[str] = frozenset()
        # Which command FAMILY (`team` vs `agent`) the snapshot above was filled
        # for. The two families offer disjoint rosters, so a snapshot is only
        # valid to paint against the family it came from. Tracked because the
        # multiline branch of ``_sync_picker`` preserves the snapshot across a
        # newline, and an atomic word-swap `/team <name>\n…` → `/agent <name>\n…`
        # while already multiline would otherwise keep the team roster in place
        # and paint a team name green under `/agent` (a name that is not a valid
        # agent). ``None`` until a list has filled the snapshot.
        self._name_choices_family: str | None = None
        #: The discovered skill names the `$` ink resolves against, lower-cased,
        #: or ``None`` until the app has pushed a vocabulary at least once. The
        #: distinction is load-bearing: an empty frozenset is a SETTLED answer
        #: ("no skills installed" — nothing resolves, and the inert dim is
        #: still allowed), while ``None`` means the vocabulary is UNKNOWN, so no
        #: ink at all is claimed — the same no-claims-while-unanswered rule the
        #: desktop's loading state gets (and no dim flash before the answer
        #: lands). Pushed by the app where it fills the picker's skill rows (see
        #: :meth:`set_skill_names`); the render pass must never walk the skills
        #: tree itself — that is I/O on every keystroke-frame.
        self._skill_names: frozenset[str] | None = None
        # Per-render-pass memo for :meth:`_slash_runs` (CR1). ``render_line`` is
        # called once per visible screen row and the runs are identical for every
        # row of a frame; this caches the parse against a key of every input it
        # reads, so the compute runs once and the other rows reuse it. ``None``
        # until the first row of the first frame that asks.
        # The key is a heterogeneous snapshot of every input _slash_runs reads
        # (text, two frozensets, the argument-commands tuple, picker mode/flags),
        # so it is typed ``tuple[object, ...]`` — it is only ever compared for
        # equality, never indexed.
        self._slash_runs_cache: (
            tuple[tuple[object, ...], tuple[int, list[tuple[int, int, str]]] | None] | None
        ) = None
        # Memo for :meth:`_reference_runs` (design round 1, D2), deduping the
        # `stat` a `@` token costs across the rows of one frame — `render_line`
        # runs once per visible screen row and the reference spans are identical
        # for every row of a frame. Keyed on the inputs that DECIDE the spans
        # (text, cwd, kill switch) and not on the one it cannot see, whether the
        # paths exist right now: see `_reference_runs` for why that is left
        # stale on purpose and what it bounds. ``None`` until the first row of
        # the first frame that asks.
        self._reference_runs_cache: (
            tuple[tuple[object, ...], dict[int, list[tuple[int, int]]]] | None
        ) = None
        # Memo for :meth:`_skill_runs`, the same render-pass shape as the two
        # above: ``render_line`` runs once per visible screen row and the spans
        # are identical for every row of a frame. ``None`` until the first row
        # of the first frame that asks.
        self._skill_runs_cache: (
            tuple[tuple[object, ...], dict[int, list[tuple[int, int, str]]]] | None
        ) = None
        # Guards the picker resync inside ``load_text`` so ``_set_text_and_caret``
        # can move the caret first and sync ONCE at the final position (D5). Set
        # BEFORE ``super().__init__`` because TextArea's constructor loads the
        # initial document through ``load_text`` → ``_sync_picker``.
        self._suspend_picker_sync = False
        # Last (phase, query) pair `_sync_picker` settled on, compared by
        # `_sync_picker_if_phase_changed`. BOTH halves are in the key, and the
        # second one is the caret `@` TOKEN rather than the phase: a caret move
        # that starts and ends inside `@` tokens is `"file" -> "file"`, so a key
        # of the phase alone let the previous token's rows stand under the
        # caret's token, with Enter then rewriting the draft into a path that
        # does not exist or sending it (design round 1, D1). The DIRECTORY alone
        # was still too coarse when two tokens share one (round 1, R1), which is
        # why the key carries the whole query — see `_picker_sync_key`. A motion
        # that stays inside ONE token — the case the phase gate exists for — is
        # still a no-op, which is what keeps Esc a dismissal.
        #
        # Set BEFORE ``super().__init__`` because that constructor syncs.
        self._picker_key_at_last_sync: tuple[str | None, str | None] | None = None
        # The escape action held for one pump turn, or ``None`` when no escape
        # is in flight (the resting state). See the escape-coalescing block
        # below :meth:`_on_key` for why an escape is ever held at all.
        # Typed as returning ``object`` because the actions held here are
        # usually ``post_message`` calls, which return ``bool``; the return is
        # discarded either way.
        self._pending_escape: Callable[[], object] | None = None
        # tab_behavior="indent": Tab NEVER moves focus (TUI-013). Command
        # completion consumes the key first; otherwise it indents.
        # ``None`` means "the resting invitation", resolved HERE rather than as a
        # ``= DEFAULT_PLACEHOLDER`` default, which Python binds once at class
        # definition and would pin to the boot language.
        super().__init__(
            placeholder=default_placeholder() if placeholder is None else placeholder,
            soft_wrap=True,
            tab_behavior="indent",
        )
        # The caret is SOLID and never blinks. Blinking made the caret cell flip
        # twice a second, and on the boot splash — where nothing else repaints —
        # that 2 Hz invert beside a static logo WAS the startup animation users
        # called obnoxious. Blink-off pays a second time: stock blink runs
        # `refresh_lines` every 500 ms for the life of the app, so a completely
        # idle session was writing a row down the ssh pipe twice a second for a
        # caret that had not moved.
        #
        # Blink-off is NOT the same lever as whether a caret is drawn at all.
        # An earlier pass suppressed the caret on an empty buffer, because
        # Textual has nowhere to put one in a cell grid except ON a character:
        # the placeholder branch of `TextArea.render_line` inverts cell 0 of
        # `Message Local Operator…`, so the copy read `▉essage Local Operator…`
        # with the block measuring 13.76:1 against the panel — the loudest thing
        # on the identity screen, sitting on a word (D-05).
        #
        # Suppressing it was the wrong half to give up. It left the composer
        # with NO focus affordance in the state a first-time user meets it in:
        # clicking the empty field changed nothing on the frame, so there was no
        # way to tell whether the next keystroke would land in it. The caret is
        # back, and the collision is resolved where it actually is — the cell
        # grid — by giving the caret its OWN cell and starting the placeholder
        # at column 1 while it is drawn. See :meth:`render_line`.
        self.cursor_blink = False
        self._history: list[str] = []
        self._history_index: int | None = None  # None = not navigating
        # See :meth:`set_records_history`. On by default; the aside turns it
        # off for as long as it owns the composer.
        self._records_history = True
        self._draft: str = ""  # buffer text saved when history nav starts
        #: and its attachments, saved with it. Kept together because they are
        #: one unsent message: restoring the text without these resolves its
        #: markers to nothing, and restoring neither loses the user's work.
        self._draft_attachments: dict[int, Marked] = {}
        self._on_model_chosen: Callable[[ModelRow], None] | None = None
        #: Attachments pasted into the current draft, keyed by the number in
        #: their ``[Image #N, WxH]`` marker. A DICT rather than a list because
        #: the marker in the text is the authority on what gets sent: deleting
        #: it deletes the attachment, so the two cannot be kept in step by
        #: position. A number in use is never handed out twice, so nothing
        #: renumbers under the cursor; a number the draft has stopped citing
        #: IS reused, which the next comment explains.
        self._attachments: dict[int, Marked] = {}
        #: Next marker number to hand out. Fully DERIVED — `_sync_next_marker`
        #: recomputes it from the buffer immediately before every issuance, so
        #: the field only carries the value between those two lines and the
        #: other writes to it cannot affect any number actually issued.
        #:
        #: A consequence worth stating because it reverses what this comment
        #: used to claim: numbers are no longer monotonic. Paste, paste, delete
        #: #2, paste now yields #1 and #2 rather than #1 and #3. Nothing
        #: renumbers — the surviving markers do not move, which is the property
        #: the old monotonic rule existed to protect — the freed label is
        #: simply available again. Safe by construction: the sync returns
        #: `max(cited) + 1`, which cannot collide with a number the text still
        #: cites (review round 20).
        self._next_marker = 1
        #: The marker a mouse press landed inside, as ``(row, start, end)``,
        #: held until the button comes back up. The press alone cannot decide:
        #: the same press also arms ``TextArea``'s drag-selection, and a drag
        #: that begins inside a marker has to stay a drag. See
        #: :meth:`_on_mouse_up`.
        self._pressed_marker: tuple[int, int, int] | None = None
        #: Whether this widget has announced a copy that the buffer has not yet
        #: been edited past. The receipt on screen is a claim about text the
        #: user can see, so the first edit after a copy withdraws it. A flag and
        #: not the text itself: nothing reads the content, and holding the
        #: user's copied draft on the widget buys nothing (review round 2, F9).
        #: See :meth:`edit` and :meth:`load_text`.
        self._copied = False
        #: The range the CLICK CHAIN made, while it is still the live one.
        #:
        #: A double-click is reflexive where a drag or shift+arrow is
        #: deliberate, so the two get different answers on the second Ctrl+C:
        #: an accidental range gives the key back to the exit ladder once it
        #: has been copied, a deliberate one keeps copying (R1-2). Holding the
        #: SELECTION rather than a bare flag is what makes "still the same
        #: highlight" checkable, after three flag lifetimes in this widget each
        #: cost a lost draft.
        self._click_selection: Selection | None = None
        #: When a multi-click last produced NO RANGE, as a monotonic timestamp.
        #:
        #: The narrowest fact that covers both remaining draft-loss paths: the
        #: blank LAST row `_line_break_span` cannot give a range to without
        #: breaking D7, and the near-miss pair Textual scores as two singles
        #: (design round 2, D2 and D2-1). Both end the same way — a deliberate
        #: gesture, a frame identical to the one before it, then Ctrl+C clears
        #: the draft.
        #:
        #: A TIMESTAMP and not a flag, because the question the Ctrl+C rung asks
        #: is "did a multi-click JUST happen and produce nothing?" — bounded,
        #: recent and gesture-scoped. Gating on live selection STATE instead is
        #: D17's lost-draft bug, where a highlight made minutes ago diverted the
        #: key and the second reflexive tap exited the app. This claim expires
        #: on its own (:data:`BARREN_CLICK_WINDOW_S`), so it cannot outlive the
        #: gesture the way three earlier flag lifetimes each did.
        self._barren_click_at: float | None = None
        #: The last SINGLE click as `(monotonic, screen offset)`, for detecting
        #: the near-miss pair described in `_on_click`. Only ever read to decide
        #: whether two singles were one gesture; it never makes a selection.
        self._single_click_at: tuple[float, Offset] | None = None
        #: Bang-mode: Enter runs a local shell command instead of sending a
        #: prompt. Owned here because it is a property of the COMPOSER (the
        #: same way the slash picker is), not of the app: the key that enters
        #: it is intercepted before TextArea inserts, and the key that leaves
        #: it has to win over Esc-means-stop. The app follows via
        #: :class:`ShellModeChanged`.
        self._shell_mode = False
        #: The aside turns this off for as long as it owns the composer: a
        #: bang-mode command run from a card that promised "off the record"
        #: would both break the promise and eat the ``!`` the user typed as
        #: the start of a question. Default on; the main chat is the only
        #: surface that runs commands.
        self._allows_shell = True
        #: Off while the ``/btw`` aside owns this composer. Submit hands the
        #: aside its text WITHOUT the skill expansion (`on_editor_submitted`'s
        #: aside branch returns first), so a `$name` in an aside question is
        #: literal — and the ink must not claim otherwise any more than it does
        #: in bang mode.
        self._allows_skill_expansion = True
        #: Buffer offsets of the ``/credential`` token that has ARMED the next
        #: paste, or ``None``. Latched (see :meth:`_arm_credential`) rather
        #: than re-derived at paste time, because an invisible rule that
        #: silently stops matching is a safety property that silently stops
        #: holding: under the derive-per-paste version a newline or one more
        #: typed word disarmed with the frame unchanged, and the next paste put
        #: the secret on screen (design round 1, D2). The app follows via
        #: :class:`CredentialArmChanged`, exactly as it follows bang-mode.
        self._credential_arm: tuple[int, int] | None = None
        #: WHERE the typed secret begins, once the operator has opened the
        #: masked span by pressing SPACE after an armed token — or ``None``
        #: while no typed capture is open.
        #:
        #: This is the TYPED half of the gesture, and it needs its own state
        #: because the armed span cannot express it. ``_credential_arm`` covers
        #: the TOKEN (the range spliced out at capture time); this covers the
        #: SECRET being typed after it. An offset rather than a span because
        #: only the START is stable — the end is implied by how much has been
        #: typed, so there are never two values to disagree.
        #:
        #: THE SECRET IS HELD OUT OF THE DOCUMENT. Characters typed while this
        #: is open never enter ``self.text``; they accumulate in
        #: :attr:`_credential_typed` and the buffer gets mask cells in their
        #: place. That is the whole safety property, and it is why the mask is
        #: not a render-time effect painted over real characters: a buffer that
        #: HELD the secret would leak it through every seam that reads the
        #: buffer — history, the draft store, undo, ``ctrl+o``, and the submit
        #: path that leaked it in the first place. Nothing can read a secret
        #: out of a document that never contained it.
        #:
        #: Delivery mode the current key's send chord named, or ``None``.
        #: Set at the top of :meth:`_on_key` from the resolved send-chord map
        #: and consumed once by :meth:`_submit` into ``EditorSubmitted``;
        #: reset at the START of every ``_on_key`` so it can never leak to
        #: the next key. The map itself is pushed by the app's
        #: ``_apply_keymap`` (see :meth:`set_send_chords`).
        self._chord_delivery: str | None = None
        #: Resolved send chords, ``event.key`` -> mode, for the three
        #: ``keymap.send_*`` ids. Empty means no chord fires. Pushed, not
        #: pulled, so the editor never reads the config itself.
        self._send_chords: dict[str, str] = {}
        self._credential_typing: int | None = None
        #: The characters typed into the open masked span, in order. The ONLY
        #: place a typed secret lives before it becomes a `PastedCredential`.
        #:
        #: POSITIONALLY MIRRORED against the mask cells by :meth:`edit`, not
        #: appended to. An append-only value plus a caret-positioned mask is the
        #: one arrangement that can disagree SILENTLY: the count stays right
        #: while the order goes wrong, so the chip's length — documented as an
        #: integrity check — passes on a value that is not what was typed, and
        #: the value can never be shown again to catch it (UX round 1, U1).
        self._credential_typed: str = ""
        #: The true character a mask cell about to be inserted stands for.
        #:
        #: Set by :meth:`_type_credential_char` for exactly the length of one
        #: edit and read by the mirror in :meth:`edit`, because the buffer edit
        #: carries :data:`CREDENTIAL_MASK_CHAR` and the mirror needs the
        #: character it replaced. A field rather than a parameter because the
        #: edit funnel is Textual's, reached through ``insert``/``replace``.
        self._credential_pending_char: str | None = None
        #: Set while a credential exit is performing its OWN buffer edit.
        #:
        #: The cancel replaces the mask cells with the restored plaintext, and
        #: that replacement re-enters the edit funnel — which re-derived the arm
        #: from a buffer still ending in ``/credential `` and re-opened the
        #: capture the cancel had just closed, making Esc inert on an empty span
        #: (review round 1, R1; UX round 1, U2). The same suspend idiom
        #: ``_suspend_picker_sync`` uses, and for the same reason: a handler's
        #: own edit must not be read as the operator's.
        self._suspend_credential_sync: bool = False
        self.set_commands(commands or [])

    def render_line(self, y: int) -> Strip:
        """Draw the empty composer's caret in a cell of its OWN.

        Textual's placeholder branch inverts cell 0 of the placeholder when the
        caret is drawn, which paints the block on top of the ``M`` of
        ``Message Local Operator…`` — the caret and the copy competing for one
        cell. Nothing in a cell grid can hold both, so the placeholder moves one
        cell right while the caret is on screen and the caret takes the column
        the first typed character will occupy. Both survive: a solid block at
        the head of the field, and the invitation still readable as words.

        The shift is conditional on the caret being drawn rather than permanent
        so the resting (blurred) composer keeps its copy aligned with the column
        typed text starts in; the one-cell move IS the focus transition, and it
        happens on the same frame as the chevron going accent.

        This mirrors ``TextArea.render_line``'s own placeholder branch — padding
        is the only difference — because that branch runs BEFORE any hook a
        subclass could reach and owns the wrap. Every other row is the base
        class's, then post-processed by :meth:`_paint_markers` so an attachment
        marker reads as an object rather than as text the user typed.
        """
        if not self.text and self.placeholder:
            theme = self._theme
            cursor_style = theme.cursor_style if theme else None
            # ONE condition for both the reserved cell and the block painted in
            # it. Computing them separately would indent the copy by a cell
            # with nothing in it on any frame where the caret cannot be drawn.
            caret = bool(self._draw_cursor) and cursor_style is not None
            placeholder = Content.from_text(self.placeholder)
            if caret:
                placeholder = placeholder.pad_left(1)
            lines = placeholder.wrap(self.content_size.width)
            if y < len(lines):
                content = lines[y].stylize(self.get_visual_style("text-area--placeholder"))
                if caret and y == 0:
                    assert cursor_style is not None  # narrowed by `caret`
                    content = content.stylize(ContentStyle.from_rich_style(cursor_style), 0, 1)
                return Strip(content.render_segments(self.visual_style), content.cell_length)
        # Slash highlighting LAST so its own line-0/leading-`/` bail is the cheap
        # rejection on the common prose path. The three sigil passes never
        # contend for the same cells: a marker opens with `[` and lives in the
        # message tail, the command word and name open with `/` on line 0, and
        # a `$` opens only after whitespace — where a `/` word has already
        # ended — so order is immaterial for correctness (see
        # :meth:`_paint_slash`).
        #
        # NO ghost-specific caret pass runs here, and adding one back is a
        # regression, not a fix. #378 shipped `_paint_ghost_caret`, which moved
        # the block one cell LEFT so it sat on the last typed character instead
        # of on the ghost's first cell. Users read a block ON a committed
        # character as the vi-normal-mode / overwrite idiom — "the next
        # keystroke replaces this `e`" — even though the text was fully
        # committed and the caret genuinely belonged after it. The composer
        # contradicted itself between its GHOSTED and UN-GHOSTED states: a
        # buffer with no completion on offer put the caret after the text,
        # while every buffer carrying a ghost pulled it one cell back.
        #
        # Every autosuggestion implementation surveyed keeps the caret at the
        # TRUE insertion point, which is exactly where the ghost starts: fish
        # renders the suggestion after the cursor; zsh-autosuggestions holds
        # `CURSOR == $#BUFFER` with the ghost in `POSTDISPLAY`;
        # prompt_toolkit's `AppendAutoSuggestion` appends fragments and leaves
        # `cursor_position` at the end of the text; Textual's own
        # `Input.render_line` builds `value + suggestion[len(value):]` and then
        # applies the cursor style ON TOP of the first ghost cell. There is no
        # precedent, terminal or GUI, for retreating the caret a cell. (Browser
        # URL bars use the other coherent convention — insert the completion and
        # SELECT it — which is a selection, not a displaced caret.)
        # So the base class's paint stands: block at the insertion point, on the
        # ghost's first cell. :meth:`_paint_ghost_ink` only re-inks that one
        # cell; it does not move the caret.
        return self._paint_ghost_ink(
            self._paint_skill(
                self._paint_reference_ink(
                    self._paint_slash(self._paint_markers(super().render_line(y), y), y),
                    y,
                ),
                y,
            ),
            y,
        )

    def _paint_ghost_ink(self, strip: Strip, y: int) -> Strip:
        """Dim the ONE ghost cell the caret block covers. The caret does not move.

        The caret belongs at the insertion point (see :meth:`render_line`), and
        with a block caret that cell is the ghost's first character. Textual
        applies ``text-area--cursor`` on top of it wholesale, so the ghost's
        head is painted in the caret's full ink — measured ``#1e1a14`` on
        ``#e9e5db``, a 13.76:1 contrast, byte-identical to a caret sitting on a
        character the user actually typed. Rendered frames of ``/resum`` show
        the previewed ``e`` as solid black-on-cream while its own trailing
        ``' '`` stays dim: the boundary between committed and previewed text
        lands INSIDE the ghost, so the first suggested character reads as
        already-typed.

        The fix is ink, not position: keep the caret's background (the block is
        load-bearing — the boot composer, the read-only composer and the
        attachment chip all assert an inverted caret cell) and restore the
        suggestion's own foreground over it. That is 3.29:1 against the cursor
        ground — comfortably legible, and visibly not the 13.76:1 of committed
        text — so the cell reads as "caret, on previewed text", which is
        exactly what it is.

        A post-pass over the finished ``Strip``, matching the idiom
        :meth:`_paint_markers` and :meth:`_paint_slash` already establish, and
        gated on a ghost being shown so ordinary editing pays one boolean.
        """
        if not self.suggestion or not self._draw_cursor:
            return strip
        row, column = self.selection.end
        # The ghost's gates guarantee a single line with the caret at its end,
        # but the wrap still decides WHICH screen row carries that column, and
        # only that row may be repainted.
        wrapped = self.wrapped_document
        absolute_y = self.scroll_offset.y + y
        if absolute_y >= wrapped.height:
            return strip
        row_line, _section_start = wrapped.offset_to_location(Offset(0, absolute_y))
        if row_line != row:
            return strip
        caret_x = wrapped.location_to_offset((row, column)).x + self.gutter_width
        if caret_x >= strip.cell_length:
            return strip
        # Foreground ONLY. ``post_style`` merges, so giving it just the colour
        # leaves the cursor background the base class painted intact — the
        # block keeps its shape and only the glyph inside it changes ink.
        ghost_ink = RichStyle(color=self.get_component_rich_style("text-area--suggestion").color)
        left, rest = strip.divide([caret_x, strip.cell_length])
        caret_cell, right = rest.divide([1, rest.cell_length])
        return Strip.join(
            [
                left,
                Strip(Segment.apply_style(caret_cell, post_style=ghost_ink)),
                right,
            ]
        )

    # -- public API ---------------------------------------------------------
    @property
    def picker(self) -> CommandPicker:
        """The slash-command picker. The app mounts it below the input row."""
        return self._picker

    @property
    def model_picker(self) -> ModelPicker:
        """The model list shown while the buffer holds ``/model <query>``."""
        return self._model_picker

    @property
    def argument_command(self) -> str | None:
        """Which command the buffer's argument list is open for, if any.

        Exposed so the app can check that an ``ArgumentQueryOpened`` it is
        handling still describes the buffer. The message is one message-loop tick
        old, and a tick is enough for the user to have typed over the command —
        answering a stale one attaches rows to a command that no longer exists.
        The buffer stays the single authority; this is how a reader outside the
        widget asks it, rather than parsing the text a second time.
        """
        return self._argument_command

    def set_model_handler(self, handler: Callable[[ModelRow], None] | None) -> None:
        """Install what a chosen model DOES.

        A callback rather than a message, because the two outcomes are different
        kinds of thing — switching the session model, or starting a login for a
        provider that has no credential — and only the app knows how to do either.
        The editor's job ends at "the user chose this row".
        """
        self._on_model_chosen = handler

    def prompt_history(self) -> list[str]:
        """Recorded prompts, oldest first.

        Named ``prompt_history`` rather than ``history``: ``TextArea`` already
        owns a ``history`` attribute for its undo stack, and shadowing it with
        a method of an unrelated type is a live footgun for anything that
        reaches for the base class's own edit history.
        """
        return list(self._history)

    def set_records_history(self, records: bool) -> None:
        """Whether a submitted line joins the recallable prompt history.

        Off while the `/btw` aside owns the composer, and that is a CONTRACT
        rather than a preference: the card prints "off the record — nothing
        here joins the chat, esc discards it", and a question still sitting in
        the UP history after Esc falsifies it — one press recalls it and the
        next Enter sends it to the agent as a real turn. It also stops the
        aside burying the last thing the user actually said to the agent, which
        is what UP is for.

        Borrowed and returned the same way the placeholder, the draft and the
        command list are (``OperatorApp._open_aside`` / ``_close_aside``).
        Suppressed at the RECORD, not unwound afterwards: ``_submit`` records
        before it posts, so anything that unwinds has to guess how many entries
        to remove and gets it wrong the moment two asides repeat a question.
        """
        self._records_history = records

    def forget_last_prompt(self, text: str) -> None:
        """Retract the entry ``text`` just recorded, if it is still the newest.

        The one case :meth:`set_records_history` cannot cover: the line that
        OPENS the aside (``/btw <question>``) is submitted while the aside is
        still closed, so ``_submit`` has already recorded it by the time the
        handler runs — and it carries the question verbatim, which the card
        then promises to discard.

        Exact rather than a blind pop: the caller passes the line it is
        retracting and nothing happens unless that is still the newest entry,
        so a race that recorded something else in between cannot silently eat
        a real prompt. Note ``_record_history`` drops a consecutive duplicate,
        so re-asking the same question twice leaves nothing to retract the
        second time and the guard is what makes that a no-op instead of a bug.
        """
        stripped = text.strip()
        if stripped and self._history and self._history[-1] == stripped:
            self._history.pop()
        self._history_index = None

    def forget_prompt(self, text: str) -> None:
        """Remove the newest history entry equal to ``text``, wherever it sits.

        The recall seam: an Esc-recalled steer is UNSENT — it goes back to the
        composer as a draft — so Up-arrow must not offer it as a past prompt
        while the composer already holds it as the present one. Unlike
        :meth:`forget_last_prompt` the entry need not be the newest: the user
        can submit something else between the steer and the recall, and the
        recalled line then sits mid-history. One entry per call: the same text
        sent twice is two sends, and recalling one of them retracts one.

        Navigation is reset rather than re-aimed: a parked index would shift
        under the removal, and a recall replaces the buffer anyway, so the
        draft navigation was stashing is already gone.
        """
        stripped = text.strip()
        if not stripped:
            return
        for index in reversed(range(len(self._history))):
            if self._history[index] == stripped:
                del self._history[index]
                break
        self._history_index = None

    def remember_draft(self) -> bool:
        """Push the CURRENT buffer into prompt history without submitting it.

        For the paths that throw a draft away on the user's behalf — Ctrl+C on
        a half-typed prompt. Discarding text the user typed should never be
        final when making it recoverable costs one entry: after this, ``up``
        brings it straight back.

        History is the right home rather than a bespoke stash because it is
        already the place a user looks for "what I typed a moment ago", and it
        already de-duplicates, caps itself at ``HISTORY_LIMIT`` and drops
        blanks. ``_record_history`` also resets ``_history_index``, so the next
        ``up`` starts from this entry rather than from wherever an interrupted
        history walk had got to.

        HONOURS ``_records_history``, and returns whether it recorded. While
        the aside owns the composer that flag is off, and it is a contract the
        card states out loud — "off the record — nothing here joins the chat".
        Recording there would put a question the user explicitly kept out of
        the conversation one ``up`` and one Enter away from being sent to the
        agent as a real turn, which is the exact failure
        :meth:`set_records_history` exists to prevent. The caller uses the
        return value to decide whether the draft is safe to discard.
        """
        if not self._records_history:
            return False
        self._record_history(self.text)
        return True

    def set_commands(self, commands: list[SlashCommand]) -> None:
        """Slash commands offered to the picker (sync, no I/O).

        Also re-derives which words open a VALUE list after their space, and
        which of those the bare command cannot stand without. Both sets include
        aliases, because a user who typed the alias must get the same list —
        that is the bug ``MODEL_COMMANDS`` spells ``models`` out for.
        """
        self._picker.set_commands(commands)
        self._argument_commands = tuple(
            name
            for command in commands
            if command.arguments is not ArgumentMode.NONE
            for name in command.names
        )
        self._required_argument_commands = tuple(
            name
            for command in commands
            if command.arguments is ArgumentMode.REQUIRED
            for name in command.names
        )
        # Commands whose argument is a PROMPT (goal/loop/team/agent/btw). Engaging
        # one inline reassembles it to the FRONT of the composer with the draft as
        # its argument, rather than splicing-and-running — see
        # :meth:`_reassemble_prompt_command`. Derived from the registry (aliases
        # included) so the set cannot drift from the flag it reads.
        self._prompt_commands = tuple(
            name for command in commands if command.consumes_prompt for name in command.names
        )
        # The same flag as a lower-cased SET, for the `$` parsers: inside one of
        # these commands the argument is free text destined for the model, which
        # is exactly where reaching for a skill makes sense, so the command's
        # claim on its line is partially lifted there. Kept separate from the
        # tuple above rather than repointing its readers, because that one
        # answers a different question (which command to reassemble) and its
        # callers depend on the ordering.
        self._prompt_command_names = frozenset(
            name.lower()
            for command in commands
            if command.consumes_prompt
            for name in command.names
        )
        # Those of the above whose argument list is a NAME slot, so the `$` floor
        # knows a name has to be passed first. Read from the registry's
        # ``name_argument`` flag rather than inferred from "has a value list":
        # `/goal` and `/loop` now offer a flag row too, and neither has a name
        # slot, so the proxy would have made `/goal $skill` refuse a `$` that
        # belongs to the goal text the user is writing (see the flag's own note).
        self._name_prompt_commands = frozenset(
            name.lower()
            for command in commands
            if command.consumes_prompt and command.name_argument
            for name in command.names
        )
        # Lower-cased vocabulary (primaries AND aliases), shared by the
        # highlighter's "is this a real command?" oracle and the inline
        # tokenizer's nested-slash rule (a slash inside an engaged command's
        # argument is plain text). Matches the case-insensitive way
        # ``slash_command_for`` resolves a typed word, so the highlight cannot
        # claim a command the dispatch would reject.
        self._command_names = frozenset(
            name.lower() for command in commands for name in command.names
        )
        # Re-derive what the picker PAINTS, not only what it would paint on the
        # next keystroke. ``set_commands`` is how a live language move re-hands
        # the rows (``OperatorApp._refresh_offered_commands``), and the picker
        # stores a copy of the list AND of its matches: without this, an already
        # open list kept painting the boot language until the user typed
        # (QA round 1, Q1 — measured 5.6 s of stale rows after a watcher-driven
        # move). The buffer is the authority for which list is showing, so this
        # is the one seam that can re-derive it. Only when a list is OPEN: a
        # dismissed one must stay dismissed (the Esc contract
        # ``_sync_picker_if_phase_changed`` guards), and a pre-mount call has no
        # rows and no screen to repaint.
        if self._picker.is_open():
            self._sync_picker()

    def current_argument(self) -> str:
        """The text after the active command word, anchored on the caret.

        The public half of the parse the picker already performs per keystroke,
        for the app's `/tag` refill: a create row's name IS this text, so the
        handler must read the same argument the editor ranked.
        """
        return (
            slash_argument(
                self.text,
                self._argument_commands,
                self._caret_offset(),
                self._command_names,
            )
            or ""
        )

    def open_command_arguments(self, name: str) -> None:
        """Put ``/<name> `` in the buffer and open that command's value list.

        Used by a REQUIRED command's no-argument handler (a bare `/tag` that
        arrived through /resume or a hand-typed submit) so the surface the
        command names is opened rather than reported as a no-op. The caller
        owns the decision to replace the buffer; this is the same
        `_set_text_and_caret` funnel every completion uses, so exactly one
        picker sync runs at the settled caret.
        """
        text = f"/{name} "
        self._set_text_and_caret(text, len(text))
        self.focus()

    def opens_a_list(self, name: str) -> bool:
        """Whether completing the command word ``name`` opens a list INSTEAD of
        running it.

        True for the model picker's words and for every ``REQUIRED`` argument
        command: there, opening the list IS the outcome of the keystroke, and
        submitting as well would run a no-op and clear the buffer the list was
        just drawn over. An ``OPTIONAL`` one answers something when bare
        (``/approvals`` reports the mode, ``/effort`` the ladder), so Enter
        still sends it and the list is left as an offer for the next keystroke.
        """
        lowered = name.lower()
        return lowered in self.MODEL_COMMANDS or lowered in self._required_argument_commands

    def arms_a_capture(self, name: str) -> bool:
        """Whether completing ``name`` opens a credential capture instead of running.

        The same shape as :meth:`opens_a_list` and for the same reason: for these
        commands, completing the word IS the outcome of the keystroke, so an
        Enter that also submitted would run a command the operator was in the
        middle of using as a gesture.

        THIS IS WHAT SEPARATES THE TWO ENTERS. Accepting the row inserts
        ``/credential `` and that trailing space opens the masked span; the NEXT
        Enter mints the chip, and it reaches a completely different handler
        because a capture is open by then. Without this predicate the accepting
        Enter fell through to `_run_command_from_buffer`, which submitted
        ``/credential `` on the spot — so the operator's very next keystrokes
        were typed into an ordinary, unmasked composer and the secret went to the
        model in plaintext. That was one of the three reproduced leaks.
        """
        return name.lower() in CREDENTIAL_COMMAND_NAMES

    def _is_name_argument_command(self, name: str | None) -> bool:
        """Whether ``name``'s argument is a NAME followed by a free-text message.

        The one predicate behind both asks: completion routes team/agent rows to
        :meth:`_complete_name_argument` (space, no submit), and the highlighter
        only paints an argument NAME for these commands. ``name`` may be ``None``
        because ``_apply_command`` reads ``_argument_command`` while a list is
        open — defensive, mirroring :meth:`opens_a_list`'s lowercase test.
        """
        return (name or "").lower() in self.NAME_ARGUMENT_COMMANDS

    @staticmethod
    def _name_command_family(name: str | None) -> str | None:
        """The roster FAMILY a NAME+message command word belongs to.

        ``team``/``teams`` share the team roster and ``agent``/``agents`` share
        the agent roster, but the two rosters are disjoint — a team name is not a
        valid agent and vice versa. The highlighter's name snapshot is therefore
        only valid to paint against the family it was filled for, so both the
        snapshot and the buffer's LEADING command word are reduced to a family
        key and compared. ``None`` for anything that is not a NAME+message
        command (its argument is not a roster name at all).
        """
        lowered = (name or "").lower()
        if lowered in ("team", "teams"):
            return "team"
        if lowered in ("agent", "agents"):
            return "agent"
        return None

    def _leading_command_word(self) -> str | None:
        """The lower-cased command word on the buffer's FIRST non-blank line.

        Distinct from :meth:`_command_word`, which #250 made caret-anchored (it
        answers "which slash token is the caret on", for the inline mid-draft
        picker). The highlighter and its snapshot preservation are about the
        LEADING command — the one on ``first`` that owns a multi-line body — so
        they must read that line regardless of where the caret sits (on the
        message body the caret-anchored word would be ``None`` and the name would
        wrongly go dark). Mirrors the parse in :meth:`_compute_slash_runs`.
        """
        line = next((line for line in self.text.split("\n") if line.strip()), "")
        stripped = line.lstrip()
        if not stripped.startswith("/"):
            return None
        return stripped[1:].partition(" ")[0].lower()

    def _name_switch_hint(self, list_argument: str) -> str | None:
        """The U1/U2 hint, or ``None`` when it must not show.

        Shows ONLY in the one state it answers: a NAME+message command whose
        argument is a completed name followed by a single terminating space and
        nothing else — i.e. exactly the parked-caret resting state
        ``_complete_name_argument`` produces. ``list_argument`` is the picker's
        current argument query (everything after ``/<cmd> ``), so:

        * a bare ``/team `` (empty argument) is still choosing a NAME — the row
          list is up and answers the question, no hint;
        * ``/team frontend-guild `` (name + one trailing space) is the moment the
          two outcomes appear — HINT;
        * ``/team frontend-guild fix`` (a message is being typed) has a non-empty
          tail past the space — the user has chosen "send", withdraw the hint.

        Gated on the command being a NAME+message one so it never intrudes on the
        enum-tail argument lists, and returned as text the caller feeds to the
        picker notice channel (empty tail only, so it cannot cover a real row).
        """
        if not self._is_name_argument_command(self._argument_command):
            return None
        # A completed name reads as `<name> ` — one internal space that
        # terminates the name and an empty tail. `rstrip(" ")` then a re-add of a
        # single space would be fragile; instead require exactly: a non-empty
        # first token, and everything after the FIRST space is blank.
        name, sep, tail = list_argument.partition(" ")
        if not name or not sep or tail.strip():
            return None
        # A reserved FIRST WORD is not a completed name: `/team chart ` opens
        # the second-slot list that feeds the chart, and `/agent class ` the
        # profile list that feeds the class report — neither is the
        # attach-or-send choice this hint names, so it must not show. (A team
        # literally named `chart` is talked to with `/team =chart …`, and an
        # agent named `class` with `/agent =class …`: the leading `=` keeps the
        # first token from matching either reserved word.)
        reserved_first_words: dict[str, frozenset[str]] = {
            "team": frozenset({"chart", "new", "edit"}),
            "teams": frozenset({"chart", "new", "edit"}),
            "agent": frozenset({"class"}),
            "agents": frozenset({"class"}),
        }
        if name.lower() in reserved_first_words.get(self._argument_command or "", frozenset()):
            return None
        return self.NAME_SWITCH_HINT

    def set_name_choices(self, names: frozenset[str]) -> None:
        """The team/agent names the OPEN argument list is offering, for the
        highlighter.

        Pushed by the app from ``on_argument_query_opened`` beside the
        ``picker.set_choices`` call — the same "app fills the rows when the list
        opens" contract, extended to hand the widget a cheap immutable snapshot
        it can test membership against on the render path. The render pass must
        never walk the registries itself (that is app-side I/O on every frame),
        so name recognition rides this snapshot; it is cleared when the argument
        command changes to a non-name one (see :meth:`_sync_picker`).

        Refreshes the composer when the snapshot actually changes: the names
        arrive one message-loop tick AFTER the keystroke that opened the list
        (the app answers ``ArgumentQueryOpened``), by which point ``render_line``
        has already painted — and cached — the line without them. Without the
        refresh the name would only light up on the NEXT keystroke, a visible
        lag. Gated on a real change so an unchanged re-push is not a repaint.
        """
        # The family the snapshot is valid for: the command whose argument list
        # is open right now. Recorded alongside the names so the multiline
        # preservation in ``_sync_picker`` can reject a snapshot inherited across
        # a family switch (see :attr:`_name_choices_family`).
        family = self._name_command_family(self._argument_command)
        if names == self._name_choices and family == self._name_choices_family:
            return
        self._name_choices = names
        self._name_choices_family = family
        self.refresh()

    def set_skill_names(self, names: frozenset[str]) -> None:
        """The discovered skill names the ``$`` ink resolves against (sync, no I/O).

        Pushed by the app where it fills the picker's skill rows — the answer
        to ``SkillQueryOpened`` — and again whenever a rescan replaces the
        vocabulary at submit, so the ink can never resolve against a set older
        than the one a submit would read.

        EXACT names, not lower-cased: the trigger resolves case at the position
        the token sits in (a leading token keeps the legacy case-insensitive
        rule; an inline one needs a lowercase letter), so a lower-cased set here
        would claim ``$RESEARCH`` fires inline when the resolver says it does
        not. A frozenset so the render pass tests membership in O(1).

        Refreshes when the snapshot actually changes, mirroring
        :meth:`set_name_choices` and for its measured reason: the names arrive
        one message-loop tick AFTER the keystroke that opened the token, by
        which point ``render_line`` has already painted — and cached — the
        line without them, so without the refresh the ink would only settle on
        the NEXT keystroke. Gated on a real change so an unchanged re-push is
        not a repaint.
        """
        if names == self._skill_names:
            return
        self._skill_names = names
        self._skill_runs_cache = None
        self.refresh()

    @property
    def shell_mode(self) -> bool:
        """Whether Enter will run a local shell command instead of a prompt."""
        return self._shell_mode

    def set_shell_mode(self, active: bool) -> None:
        """Enter or leave bang-mode. No-op when already in that state.

        The placeholder swap is the mode's own voice, the same way the aside
        and the subagent page each have one. Restoring goes through
        :data:`DEFAULT_PLACEHOLDER` rather than whatever was showing, because
        the only other placeholders are modes that refuse this one (the aside
        owns the composer; the subagent page is read-only) and a user leaving
        bang-mode is returning to the resting composer.
        """
        if self._shell_mode == active:
            return
        self._shell_mode = active
        self.placeholder = SHELL_PLACEHOLDER if active else self.resting_placeholder
        self.post_message(ShellModeChanged(active))

    def set_aside_owns(self, owns: bool) -> None:
        """Borrow the composer for the ``/btw`` aside, or give it back.

        ONE call for both affordances the aside withdraws. Bang-mode and
        `$skill` expansion are the same fact — "this text is a question to the
        aside, not a chat turn" — and as two separate setters the sidebar's
        park/restore path kept one and lost the other: a restored source with
        no parked aside was left with expansion off in the main chat, and a
        restored aside inked tokens whose submit never expands them (review
        round 2, M2). The pair cannot drift when there is only one.

        Returning does NOT restore bang-mode: the caller restores that from the
        source's own draft, because "allowed" and "active" are different
        questions.
        """
        if owns:
            self.set_shell_mode(False)
        self._allows_shell = not owns
        if self._allows_skill_expansion == (not owns):
            return
        self._allows_skill_expansion = not owns
        self._skill_runs_cache = None
        self.refresh()

    def clear_content(self) -> None:
        """Empty the buffer and leave history navigation."""
        self.text = ""
        self._history_index = None
        # Attachments belong to the text that referenced them. A draft cleared
        # without dropping them would send the previous prompt's screenshots
        # along with the next unrelated question. The counter resets too, so
        # each prompt numbers from #1 rather than carrying a running total the
        # user never sees the start of.
        self._attachments.clear()
        self._draft_attachments.clear()
        self._next_marker = 1
        # The arm belongs to the text that armed it. A submit or a `/clear`
        # takes that text away, so leaving the latch set would carry "the next
        # paste is a secret" into a buffer the operator never typed a gesture
        # into — the false POSITIVE direction, which costs a backspace rather
        # than a leak, but is still a mode nothing on screen would explain.
        self._disarm_credential("gone")

    def begin_model_query(self) -> None:
        """Put the buffer into the state that shows the model list.

        Exists so the app can reopen the list after ``/model`` has been submitted
        (the command picker completes the word, which terminates it, which submits
        it and clears the buffer) without reaching into the editor's private cursor
        helpers. Writing the text rather than poking the widget is deliberate: the
        buffer is what decides which picker is open, so anything that opens one has
        to go through the buffer or be undone by the next resync.
        """
        # Through the shared helper so the picker is re-derived with the caret at
        # the end (in the argument slot), not at the origin the ``text`` setter
        # leaves it at. Caret-anchored detection means a sync at the origin would
        # read ``/model `` as the command WORD and never post ``ModelQueryOpened``,
        # so the list would stay empty until the next keystroke.
        self._set_text_and_caret("/model ", len("/model "))
        self._history_index = None

    # -- key interception ---------------------------------------------------
    async def _on_key(self, event: events.Key) -> None:
        """Handle chat keys before TextArea's insert path sees them."""
        # Reset FIRST: a chord mode is one key's meaning, and letting it
        # survive into the next key would steer a submit the operator sent
        # plain. Every return below leaves it ``None`` unless THIS key set it.
        self._chord_delivery = None
        key = event.key
        # A send chord (``ctrl+enter``, ``alt+s``, …) IS Enter with a delivery
        # mode attached, by the same precedent as the ``ctrl+j`` rewrite just
        # below: every Enter owner — credential capture, both pickers, the
        # ambiguity gate, the live-prompt router — treats it as Enter, so a
        # chord with a picker open accepts the pick and sends nothing, and a
        # chord in a masked capture confirms only. The mode rides on
        # :attr:`_chord_delivery` to exactly one :meth:`_submit`. The event
        # is rewritten as well as the local name so the router, which
        # re-reads ``event.key``, sees the same Enter.
        if self._send_chords and key in self._send_chords:
            self._chord_delivery = self._send_chords[key]
            key = "enter"
            event.key = "enter"
        # LF is Enter. sidekick.nvim, tmux send-keys, expect and every editor
        # integration end a line with LF (0x0a); textual 8.2.8 decodes that to
        # the key name `ctrl+j`, and every Enter meaning below gated on the
        # literal "enter", so the byte did nothing at all (measured on the
        # composer: `"alpha"` + `\n` left "alpha" in the buffer, unsubmitted,
        # while `"alpha"` + `\r` submitted). Normalised HERE, ahead of every
        # branch, rather than as a second arm on the submit site: the credential
        # mint, both pickers and the ambiguity gate all own Enter, and a
        # submit-only branch would send the draft from states where Enter does
        # something else — measured, an LF with the `/credential` picker open
        # submitted the bare command word, and one during a live masked capture
        # submitted the mask and dropped the capture.
        #
        # The EVENT is rewritten as well as the local name, and that is not
        # belt-and-braces: `_on_key` is not the only reader of the byte's
        # spelling. The live-prompt router is handed this very event and
        # re-reads its own `event.key == "enter"` (`route_key_to_live_prompt`,
        # `app.py`), so a local-only rewrite still left it reading `ctrl+j`,
        # which is not that branch: the router cancelled the held answer key,
        # restored its character into the composer, and this method then
        # submitted that character as a CHAT PROMPT while the question stayed up
        # unanswered — measured as `prompts == ["y"]` with the approval card
        # still mounted. The end state matched the pre-fix path, which did the
        # same thing for the same reason once the held key reached the router as
        # the next keystroke; what it diverged from is CR, which answers the
        # question and submits nothing. It is deterministic rather than a race,
        # because both events of one `"y\n"` write arrive in the same parse
        # pass, so the terminator is always the key that cancels the hold.
        # Rewriting the event, and not only the local name, is what closes that
        # divergence and makes the byte indistinguishable from Enter, which is
        # the whole point.
        if key == "ctrl+j":
            key = "enter"
            event.key = "enter"
        # A CSI-modifier vertical chord IS its plain arrow, and is rewritten to
        # one here so that every handler below — both pickers, history, the
        # caret — sees the key it already gates on. This is the whole fix for
        # F5/U6: the alternative (binding `alt+up` to an action) skips `_on_key`
        # and therefore skips the pickers, which is how `⌥↑` came to close an
        # open list and overwrite a half-typed slash command from history.
        #
        # The Esc-prefixed encoding needs no rewrite: `ESCAPE_CHORD_KEYS` maps
        # its arrows to a pass-through, so it arrives here already spelled
        # `up`/`down`. Both encodings therefore converge on ONE implementation
        # of what the arrow means, which is the property that stops them
        # drifting apart again.
        #
        # THE INVARIANT, stated because getting it wrong has now caused a defect
        # in three consecutive rounds, each time on the encoding the previous
        # fix did not touch:
        #
        #   A key that arrived as its own SELF-CONTAINED chord must never be
        #   treated as the tail of an escape chord.
        #
        # The two encodings carry the same intent in structurally different
        # shapes. `\x1b[1;3A` is ONE event that already means "option+up";
        # `\x1b\x1b[A` is TWO events whose first is indistinguishable from a
        # real Escape until the second arrives. Only the second kind is
        # evidence about a pending escape. `self_contained` records which kind
        # this was BEFORE the rewrite erases the distinction, because after the
        # rewrite both spellings read as `up` and the difference is
        # unrecoverable (code round 3, F8).
        self_contained = key in self.VERTICAL_CHORD_KEYS
        if self_contained:
            key = self.VERTICAL_CHORD_KEYS[key]
        # FIRST, ahead of every other branch: an arrow completing a held escape
        # is the second half of an option+arrow chord, and it must be read as
        # that before any picker or history handler claims it. See the
        # escape-coalescing block below `_on_key` for the whole rationale.
        #
        # `not self_contained` is the invariant above doing its work. Without
        # it a rewritten `alt+up` landing while an escape was held was read as
        # that escape's second half and CANCELLED it, silently dropping every
        # meaning Esc has — the turn kept running, bang-mode stayed on, an open
        # list refused to dismiss. The horizontal chords never had the bug only
        # because `alt+left` is not rewritten and so was never in this table.
        if (
            self._pending_escape is not None
            and not self_contained
            and key in self.ESCAPE_CHORD_KEYS
        ):
            chord = self.ESCAPE_CHORD_KEYS[key]
            # The escape is DROPPED, not run: the user pressed one chord, so
            # whatever that escape would have done — stop the turn, leave shell
            # mode, dismiss a list — must not also happen.
            self._cancel_escape()
            if chord is None:
                # A chord with no motion of its own (the vertical arrows): the
                # key carries on to its ordinary handler below, so `⌥↑` behaves
                # exactly like `↑`. Not consumed, deliberately.
                pass
            else:
                action, select = chord
                action(self, select)
                event.stop()
                event.prevent_default()
                return
        # Any other key ends the chord window: the escape stood alone, so its
        # action is owed now and must land BEFORE this key is handled (an Esc
        # then a typed character must stop the turn, then type the character).
        if self._pending_escape is not None:
            self._flush_escape()
        # A LIVE TYPED CAPTURE OWNS THE KEYBOARD, ahead of the prompt router,
        # both pickers, history and submit. It has to be first, and the reason
        # is the defect this whole mode exists to close rather than a matter of
        # precedence: every branch below can put the pressed character somewhere
        # the operator can read it — the prompt router answers a question with
        # it, a picker completes on it, `_submit` sends the line. While the mask
        # is up the ONLY safe default is that no other handler sees the key at
        # all, so this block returns on every key it recognises and falls
        # through only for the ones it has deliberately decided to allow.
        if self._credential_typing is not None:
            if key == "escape":
                # NOT deferred, unlike every other Esc in this handler. The
                # deferral exists so an Esc-prefixed `⌥←` is not read as a bare
                # Escape, and it costs a message-loop tick — during which, here,
                # the operator would keep typing INTO A CAPTURE THEY HAVE ALREADY
                # CANCELLED, and those keystrokes would be masked and then
                # restored in the wrong order. Cancelling synchronously is also
                # what makes the unredaction land on the frame the operator
                # pressed the key for. The chord risk is accepted knowingly: the
                # worst case is that `⌥←` cancels a capture and returns the
                # operator's own text, which is visible and one keystroke from
                # being redone, whereas a tick of ambiguity while masking is a
                # keystroke landing in the wrong buffer.
                self._cancel_credential_typing()
                event.stop()
                event.prevent_default()
                return
            if key == "enter":
                # THE SECOND OF THE TWO ENTERS (see `_mint_typed_credential`).
                # The first is the picker's accept, which cannot reach here: a
                # capture is only open once the completion has been applied and
                # the picker closed, so the two Enters are separated by STATE,
                # not by timing or by a flag. That is what makes them impossible
                # to confuse — at any instant exactly one of "a picker is open"
                # and "a capture is typing" is true, and each owns Enter in its
                # own state. `_open_credential_typing` closes the picker as it
                # opens the capture precisely so this stays an invariant rather
                # than an ordering accident.
                if self._mint_typed_credential():
                    event.stop()
                    event.prevent_default()
                    return
                # Empty secret: fall through to the ordinary Enter. The capture
                # stays open (see the method), so this is a submit of whatever
                # the draft already held, not a silent disarm.
            elif key in ("backspace", "ctrl+h"):
                if self._credential_typed:
                    # Falls through to TextArea's own delete, and the MIRROR in
                    # `edit` retracts the held character the deleted cell stood
                    # for. It used to drop the LAST character here regardless of
                    # where the caret was, so a backspace mid-span removed the
                    # wrong one silently (UX round 1, U1) — the mirror answers
                    # positionally and covers `delete` and select-and-replace by
                    # the same rule.
                    pass
                else:
                    # Backspace at the START of the span deletes the delimiting
                    # space, which un-terminates the token — the operator is
                    # backing out of the gesture, so the capture closes and the
                    # ordinary delete takes the space. `_sync_credential_arm`
                    # then re-derives the arm from the shortened buffer.
                    self._abandon_credential_typing("gone")
            elif event.is_printable and event.character is not None:
                # `event.is_printable`/`event.character` and NEVER the key NAME.
                # Textual spells punctuation keys as words — `minus`,
                # `full_stop`, `plus`, `equals_sign` — so a `len(key) == 1` gate
                # masks letters and digits while every punctuation character
                # falls straight through into the document. MEASURED: the canary
                # `zQ7-TYPED-LEAK-CANARY-4417` rendered as `•••-TYPED-LEAK-
                # CANARY-4417`, i.e. the first hyphen ended the masking and the
                # rest of the secret was typed in PLAINTEXT and submitted. Real
                # credentials are full of `-`, `_`, `.` and `/`, so that gate
                # leaked almost every actual secret while looking correct
                # against an alphanumeric test value.
                if not self._credential_typed and event.character == "-":
                    # A LEADING ``-`` IS THE COMMAND, NOT A SECRET, and it must
                    # escape the mask before it is masked. This is the same
                    # partition `CREDENTIAL_ARGUMENT` already draws for the
                    # pasted path, honoured here so the two agree: the credential
                    # verbs are flag-shaped (`--forget`, `--forget-all`)
                    # PRECISELY so they can never collide with a key, because
                    # keys normalize to `[A-Z0-9_]` and cannot begin with `-`
                    # (see variables.py).
                    #
                    # Without this the destructive verbs became untypable: the
                    # opening space starts masking, so `/credential --forget-all`
                    # went in as a masked eight-character "secret" and Enter
                    # minted a chip instead of forgetting anything. That is a
                    # regression of the shipped command, which the brief requires
                    # stay reachable exactly as it was.
                    #
                    # Only the FIRST character is tested. A `-` inside a secret is
                    # an ordinary character (and common in base64url), so once any
                    # character has been typed the operator is entering a value
                    # and the flag reading is gone.
                    self._abandon_credential_typing("argument")
                    self._disarm_credential("argument")
                    # Falls through: the `-` is inserted as ordinary text.
                else:
                    # THE MASKING ITSELF. One printable character is held out of
                    # the document and a mask cell takes its place.
                    #
                    # THIS INCLUDES THE SPACE, which is deliberate: a space
                    # inside the span is part of the SECRET, not a terminator.
                    # Passphrases contain spaces, and the operator has an
                    # explicit, advertised Enter to end the entry, so there is no
                    # need to overload the space with a second meaning.
                    # Overloading it would fail in the unrecoverable direction —
                    # a passphrase would be truncated at its first space and the
                    # remainder typed in PLAINTEXT, which is this feature's
                    # original defect reappearing inside its own fix.
                    self._type_credential_char(event.character)
                    event.stop()
                    event.prevent_default()
                    return
            elif key == "tab":
                # Tab has no completion meaning inside a secret (no list is
                # open), and a literal tab in the middle of a masked span is far
                # more likely to be a reach for a picker that is not there.
                # Swallowed so it can neither insert whitespace into the value
                # nor move focus out of the composer mid-capture.
                event.stop()
                event.prevent_default()
                return
            elif key == "shift+enter":
                # AN EXPLICIT NEWLINE ENDS THE CAPTURE, and this is a
                # correctness requirement rather than a preference. The masked
                # span is a CONTIGUOUS run of cells starting at
                # `_credential_typing`, and the mint splices
                # ``[token_start, _credential_typing + len(typed))``. A newline
                # inserted mid-capture occupies an offset that is NOT a mask
                # cell, so every character typed after it puts the computed end
                # one further out of step with the cells actually on screen —
                # measured: the splice then left an orphaned bullet in the
                # buffer and mis-reported the span.
                #
                # Ending it is also the honest reading of the gesture: a secret
                # is a single-line value, Enter already terminates it, and an
                # operator pressing shift+enter is composing the prose around the
                # chip. Abandoned rather than cancelled, for the same reason a
                # caret move is — they did not ask for the plaintext back.
                self._abandon_credential_typing("moved")
                # Falls through: the newline is inserted as usual.
        # An advertised answer key, while a question is up and the buffer is
        # empty, answers the question instead of being typed.
        #
        # Routed rather than implemented here: the app owns which prompt is
        # live and which keys it advertises. This is the FIRST thing checked so
        # the key never reaches TextArea's insert path, and it is scoped to an
        # empty buffer, so the moment there is a draft the composer takes
        # everything again.
        #
        # The alternative — moving FOCUS to the prompt whenever the composer was
        # empty — is what this replaces, and it was worse than the defect it
        # fixed: the composer is empty exactly when a user is about to type, so
        # the first character of an intended steer landed on the card and `y`
        # AUTHORISED a pending `rm -rf` (F3, agent review round 2).
        # ...but the pickers own their keys first. `_sync_picker` has not run
        # yet at this point, so an OPEN picker is asked directly: while a slash
        # or model list is up, Tab COMPLETES the row and belongs to it. Routed
        # ahead of that, the prompt's Tab swallow silently broke completion for
        # as long as any question was live — `/mod` + Tab left `/mod` (found by
        # driving the combination rather than reasoning about it).
        picker_open = self._model_picker.is_open() or self._picker.is_open()
        router = None if picker_open else getattr(self.app, "route_key_to_live_prompt", None)
        if callable(router):
            try:
                if router(event):
                    event.stop()
                    event.prevent_default()
                    return
            except Exception:  # pragma: no cover - hosts with no prompt surface
                pass
        # Re-derive the picker state from the buffer BEFORE routing. The
        # buffer is the only authority on whether a command word is open, and
        # syncing here means routing never depends on a queued Changed
        # message having been drained first.
        self._sync_picker()
        if self._model_picker.is_open():
            # Checked BEFORE the command picker, though the two are mutually
            # exclusive by construction (`slash_context` closes on the space that
            # `slash_argument` opens on). Ordering it first makes that invariant
            # cheap to keep: if the two ever did overlap, the picker the user is
            # looking at is the one holding a query they just typed into.
            if key == "escape":
                # Esc closes the LIST, not the command: the text survives so a
                # user who wanted to type the id by hand can carry on.
                #
                # Deferred like every other escape meaning, so `⌥←` with the
                # model list open moves by word instead of closing the list and
                # nudging one character (ux round 1, U3).
                #
                # `dismiss`, not `close`: the text survives, so the next key's
                # pre-routing resync sees the same `/model …` and would reopen
                # the list (and re-announce it) — dismissal is what makes the
                # resync decline until the query changes.
                self._defer_escape(self._model_picker.dismiss)
                event.stop()
                event.prevent_default()
                return
            if key in ("up", "down"):
                self._model_picker.move(-1 if key == "up" else +1)
                event.stop()
                event.prevent_default()
                return
            if key in ("pageup", "pagedown"):
                self._model_picker.page(-1 if key == "pageup" else +1)
                event.stop()
                event.prevent_default()
                return
            if key in ("home", "end"):
                self._model_picker.jump(to_end=key == "end")
                event.stop()
                event.prevent_default()
                return
            # NO printable key is an action in this picker, and `d` in
            # particular must not become one again. It briefly saved the
            # highlighted row as the boot default (#369), gated on an empty
            # query so that `/model d` → deepseek kept filtering. The gate
            # worked and the affordance still had to go: a key that filters in
            # one state and writes config in another is a mode the user cannot
            # see, so the first `d` of a model they were about to type landed
            # as a config write on whatever row the cursor happened to be on.
            # The two supported routes to a default are both explicit and both
            # undoable by re-reading them — `/model default` and the
            # `/settings` model rows — and they are what `app.PERSIST_HINT`
            # advertises. Do not re-add a key here; #369's ambiguity is closed
            # by `/model default` writing again, not by a keystroke.
            #
            # (#624 had narrowed the key further with a `navigated()` gate on
            # the picker so the `d` of a typed `default` was not eaten; that
            # gate and the picker flag behind it went with the key.)
            if key in ("tab", "enter"):
                row = self._model_picker.highlighted()
                if row is not None:
                    # Tab COMPLETES the selector into the buffer, Enter ACTS on
                    # it. Unlike the command picker there is no ambiguity gate:
                    # every row here names one concrete model, and the worst case
                    # of a wrong pick is a switch the user reverses with another
                    # `/model` — not autonomous work or a deleted credential.
                    if key == "tab":
                        self._complete_model(row)
                    else:
                        self._model_picker.choose(self._model_picker.selected_index)
                    event.stop()
                    event.prevent_default()
                    return
                if key == "tab":
                    # A COMPLETION KEY WITH NOTHING TO COMPLETE IS A NO-OP
                    # (UX review round 1, U1) — the open-list twin of the
                    # latched-Esc guard below, and the same defect class: with
                    # zero matches the branches above do not fire and Tab fell
                    # through to ``TextArea``, inserting four spaces INTO the
                    # query (`/model -` became `/model -    `) while the footer
                    # still invited finishing the word. The miss state is not
                    # exotic — it is where a user types a model they cannot yet
                    # see, and where the feature's own primary path (finish the
                    # word, then Enter) lives, so the first Tab there must not
                    # edit the command. Tab ONLY: Enter still submits, because
                    # with no row to act on the buffer is a complete command the
                    # user means to run (`/model --all` is exactly this shape),
                    # and swallowing Enter would strand it.
                    event.stop()
                    event.prevent_default()
                    return
        if key == "tab" and self._latched_picker_at_caret():
            # A COMPLETION KEY WITH A LATCHED ESC IS A NO-OP, not a tab (UX
            # review round 3, U13). Esc hides the list but leaves the token in
            # the buffer, so the branches above — which are gated on a list
            # being open — do not run, and Tab fell through to ``TextArea``'s
            # own handling and inserted literal whitespace INTO the query
            # (`/model ` became `/model  `, `/no` became `/no    `). The user
            # then pressed Tab again, the second press hit a picker that had
            # reopened on the changed query, and the completion finally landed —
            # one gesture needing two presses and silently corrupting the word
            # in between. Consumed as a no-op so the buffer survives exactly as
            # typed, which is the same discipline the loading-reserve branch
            # below applies for the same class of premature completion.
            #
            # SCOPED TO THE CARET'S OWN PHASE, not to latch state alone (code
            # review round 1, R1). Gating on `is_dismissed()` by itself was
            # correct only while a latch expired as soon as the caret moved;
            # R10 deliberately made the model latch STICKY (it survives until
            # the buffer holds no `/model` token anywhere), so the two fixes
            # together turned Tab into a permanent no-op everywhere else in the
            # buffer — `/model ` Esc, newline, `/them` left the command picker
            # open and offering `theme` while Tab did nothing, and plain prose
            # lost the literal indent this widget is constructed with
            # (`tab_behavior="indent"`). Both reproduced against the base tree,
            # neither is visible to the user when it happens. The latch may
            # only swallow Tab where its OWN list would have been showing.
            #
            # Tab ONLY. Enter still submits: with the list dismissed a typed
            # `/model anthropic/claude-opus-5` is a complete command the user
            # means to run, and swallowing Enter would strand it.
            event.stop()
            event.prevent_default()
            return
        if key in ("tab", "enter") and self._picker.is_loading():
            # U2-2: the one dim row on screen is a TRANSIENT loading reserve,
            # not an answer — real rows replace it the moment the session
            # adopts a registry. Both keys act on a highlighted row, and with
            # no rows yet Tab completed the empty query into trailing spaces
            # (which then matched nothing once the roster landed) while Enter
            # submitted and discarded the draft outright. Consumed as no-ops
            # so the buffer and caret survive EXACTLY as typed; the catch-up
            # the reserve exists to protect stays intact. Scoped to
            # ``is_loading`` on purpose — ``is_pending`` also covers the
            # one-tick fill window of ordinary argument lists, whose keys
            # must keep passing through.
            event.stop()
            event.prevent_default()
            return
        if key == "escape" and self._picker.is_pending():
            # The rows are one message-loop tick behind the keystroke that opened
            # the list — the app answers ArgumentQueryOpened — and for that tick
            # the picker is in argument mode holding nothing, so an `is_open()`
            # gate DROPPED the Esc: the user dismissed the list and then watched
            # it appear anyway. Dismissing an empty argument list records the
            # query, which is what the arriving rows are checked against.
            self._defer_escape(self._picker.dismiss)
            event.stop()
            event.prevent_default()
            return
        if self._picker.is_open():
            if key == "escape":
                self._defer_escape(self._picker.dismiss)
                event.stop()
                event.prevent_default()
                return
            if key in ("up", "down"):
                # The picker owns the arrows while it is open: history nav and
                # caret movement both stay reachable one Esc away, and an open
                # list that ignored Up/Down would look broken.
                self._picker.move(-1 if key == "up" else +1)
                event.stop()
                event.prevent_default()
                return
            if key in ("tab", "enter"):
                # Both keys insert the SAME completion, so the highlighted row
                # can never mean two different commands depending on the key.
                #
                # Enter only SENDS when the choice is unambiguous: one match, or
                # a name the user typed in full. The registry's blast radius is
                # not uniform — `/loop` starts autonomous work and `/logout`
                # removes credentials — and with a fuzzy matcher `/lo` highlights
                # `loop` while `login` and `logout` also match, so "Enter runs
                # whatever the matcher picked" could start a loop for a user
                # reaching for login, rewriting their text and running it in one
                # keystroke. When it is ambiguous, Enter completes (Tab's
                # behaviour) and a second Enter sends — the extra keystroke only
                # appears where the intent genuinely is not clear (D16).
                name = self._picker.highlighted_name()
                if name is not None:
                    # Decided BEFORE the completion is applied: completing
                    # rewrites the text and re-syncs the picker, so asking
                    # afterwards would measure the completed word (always one
                    # exact match) and submit unconditionally.
                    unambiguous = self._picker_choice_is_unambiguous(name)
                    if self._picker.mode is PickerMode.FILE:
                        # NO trailing space is inserted, unlike SKILL below, so
                        # a completed token stays OPEN under the caret and the
                        # list re-opens on the very name it just completed —
                        # that is the mid-path rule, and it is what makes
                        # `@src/` one keystroke from `@src/app.py`.
                        #
                        # It also means Enter alone can never terminate the
                        # token, so the escape hatch is: ENTER SENDS WHEN THERE
                        # IS NOTHING LEFT TO ACCEPT. A row that is already what
                        # the buffer holds changes nothing, so the keystroke
                        # means what Enter means everywhere else in the app. A
                        # row that would APPEND anything still completes, which
                        # leaves the mid-path case above exactly as it was — and
                        # submitting a `@src/` the user is still typing is the
                        # mis-send the no-submit rule exists to prevent.
                        #
                        # Without this the two rules composed into a keyboard
                        # trap rather than a preference: `summarise @README.md`
                        # + Enter ×3 sent nothing at all, forever (QA round 1,
                        # Q-1), and every ordinary submission in this feature's
                        # own test file had to press Escape first — which is
                        # exactly how a green suite missed the headline flow.
                        if key == "enter" and self._file_row_is_already_in_the_buffer(name):
                            # Submitted HERE rather than left to fall out of the
                            # picker block: the ctrl+c/super+c branch below ends
                            # in an unconditional `event.stop()` + return, so
                            # bubbling out would SWALLOW the press instead of
                            # submitting it.
                            self._submit()
                            event.stop()
                            event.prevent_default()
                            return
                        self._complete_file(name)
                    elif self._picker.mode is PickerMode.SKILL:
                        # NEITHER key ever submits here, ambiguous or not. A
                        # completed `$skill ` is not a runnable thing the way
                        # `/logout anthropic` is — it is the opening of a
                        # prompt the user is still writing, so Enter fills the
                        # name and waits, exactly as it does for a NAME+message
                        # command. Submitting on the one-match case would send
                        # a bare invocation the moment the name resolved,
                        # discarding the request the user was about to type.
                        self._complete_skill(name)
                    elif self._picker.mode is PickerMode.ARGUMENT:
                        self._resolve_argument(name, key, unambiguous)
                    elif unambiguous:
                        self._apply_command(name)
                        # A command whose ARGUMENT drives its own list is not run
                        # by completing it — completing it IS opening the list. The
                        # trailing space `_apply_command` adds is what opens the
                        # model picker, so submitting as well echoed `/model` into
                        # the transcript, cleared the buffer, and made the app put
                        # the query back to reopen a list the keystroke had already
                        # opened. One keystroke, one outcome.
                        #
                        # Runs through the shared run path so an inline command is
                        # spliced out and its draft kept, exactly like the
                        # argument phase — `_apply_command` moved the caret to the
                        # end of the completed word, so the run path re-parses at
                        # that caret and finds this token.
                        #
                        # `arms_a_capture` joins `opens_a_list` for the same
                        # reason it exists: completing `/credential` OPENS the
                        # masked span (the trailing space does it), so running
                        # the command as well would submit the bare word and
                        # drop the operator into an unmasked composer with a
                        # secret half-typed. See that predicate for the leak.
                        if (
                            key == "enter"
                            and not self.opens_a_list(name)
                            and not self.arms_a_capture(name)
                        ):
                            self._run_command_from_buffer()
                    elif key == "tab":
                        # Tab never sends, so it can safely take the highlighted
                        # row: that is the whole point of a completion key.
                        self._apply_command(name)
                    else:
                        # Ambiguous Enter. Grow the word to the matches' longest
                        # COMMON prefix and leave the list open, rather than
                        # completing to the highlighted row.
                        #
                        # Completing to the row put the highest-blast-radius
                        # candidate into the buffer ready to run — `/lo`
                        # highlights `loop`, so a reflex double-Enter started
                        # autonomous work for a user reaching for `/login`. The
                        # common prefix cannot be the wrong command by
                        # construction: it is the part every candidate agrees on.
                        # This is also the shell idiom, which means the two-Enter
                        # rule stops being a special case users have to learn.
                        self._extend_to_common_prefix()
                    event.stop()
                    event.prevent_default()
                    return
        if key == "escape":
            # LAST escape branch on purpose: every picker case above has already
            # returned, so this is Esc with nothing on screen to dismiss.
            #
            # Bang-mode takes it first, and keeps the draft. opencode's Esc in
            # shell mode is "leave the mode", not "scrap the command": a user
            # who typed `ls` and changed their mind still has `ls` to send as
            # a prompt, and a user who entered the mode by accident is one
            # keystroke from the resting composer. Stop is one Esc away after.
            if self._shell_mode:
                # Deferred, and this is the branch where it matters most.
                # Bang-mode is a full-width editable buffer with a visible
                # caret, so fixing a typo in a half-typed command is exactly why
                # someone reaches for `⌥←`. Running this synchronously ejected
                # the user from shell mode on an Esc-prefixed terminal, and the
                # ejection is INVISIBLE — the mode's only indicator is the
                # placeholder, which is hidden the moment the buffer has text.
                # The user saw an identical frame and their next Enter sent the
                # command to the model as a prompt instead of running it
                # (code round 1 F1, ux round 1 U1).
                self._defer_escape(lambda: self.set_shell_mode(False))
                event.stop()
                event.prevent_default()
                return
            # It has to be handled rather than left to bubble, because
            # ``TextArea`` binds Escape to ``blur``. That made Esc a silent trap:
            # the first press moved focus out of the composer (so the user's next
            # keystrokes went nowhere) and only a LATER press, once focus had
            # already left, reached the app's stop. Consuming the key here keeps
            # focus put and gives Esc one meaning — stop what the agent is doing.
            #
            # DEFERRED, not posted: on an Esc-prefixed terminal this same
            # `escape` may be the first half of an option+arrow chord, and
            # stopping the turn because the user moved the caret by a word is
            # issue #370. The key is still consumed immediately (focus stays
            # put); only the message is held. See the escape-coalescing block
            # below `_on_key` for the window, the terminals, and the limits.
            self._defer_escape(lambda: self.post_message(StopRequested()))
            event.stop()
            event.prevent_default()
            return
        if key == "enter":
            self._submit()
            event.stop()
            event.prevent_default()
            return
        if key == "shift+enter":
            # Explicit newline; TextArea's stock path would also submit here,
            # so insert the newline ourselves and consume the key.
            self.insert("\n")
            event.stop()
            event.prevent_default()
            return
        if key in ("ctrl+c", "super+c"):
            # BOTH chords copy, and `super+c` is routed HERE rather than left
            # to the binding it already had. `TextArea.BINDINGS` carries
            # `ctrl+c,super+c` -> `copy`, so Cmd+C already reached
            # `action_copy` on a kitty-protocol terminal and already produced
            # the receipt — but with no `super+c` branch here to consume it,
            # the key fell straight through to that binding, so it reached ONLY
            # `action_copy` and skipped the click-chain collapse below. (The
            # rule is that `_on_key` runs FIRST and a binding fires only on the
            # keys it does not consume; adding this branch is what claims the
            # chord.) Measured on the tree
            # before this change, with a double-click selection live: `ctrl+c`
            # left the selection collapsed at `((0,11),(0,11))` while
            # `super+c` left it at `((0,6),(0,11))`. A range that never
            # collapses is a Cmd+C that can never hand the key back to the
            # draft and interrupt rungs — R1-2's bug, reintroduced for the
            # other chord. One route for both keys is what stops the two
            # drifting apart again.
            #
            # `super+c` deliberately carries NO interrupt meaning: the `else`
            # branch below is gated on the key. Cmd+C is not an interrupt
            # gesture on macOS, nothing binds `super+c` at app level, and the
            # exit ladder stays Ctrl+C's alone — a Cmd+C that cleared the draft
            # would be a new way to lose work, not a convenience.
            #
            # A REAL RANGE makes this press a copy, ahead of its interrupt
            # meaning. ``TextArea``'s ``ctrl+c`` binding never runs — the key
            # is consumed here first — so the highlight-then-Ctrl+C sequence
            # the field report names would otherwise be the one copy gesture
            # with no effect at all. Only a real range qualifies: a selection
            # is STATE that persists until the caret moves, but a collapsed
            # caret is the resting state of the composer, and gating the
            # interrupt on "some range is live" is D17's lost-draft bug this
            # ordering exists to avoid. A stale LIVE range is safe to copy
            # through: it has start != end, so it survives the checks in the
            # app's interrupt rung that guard the exit ladder, and the press
            # means "take this", not "scrap my draft".
            if self.selected_text:
                clicked = self._click_selection is not None
                self.action_copy()
                if clicked:
                    # A range made by the CLICK CHAIN collapses once it has been
                    # copied, which hands the key back to the draft and
                    # interrupt rungs on the very next press.
                    #
                    # Scoped to the multi-click gesture on purpose, because the
                    # two kinds of range differ in what the user meant. A drag
                    # or shift+arrow range is DELIBERATE: `action_copy`'s rule
                    # that a live range keeps copying, and that the highlight
                    # stays up as the receipt's visible subject, is written for
                    # those and is load-bearing (D25 pins that a blurred
                    # composer still paints the copy it defers to).
                    #
                    # A double-click is REFLEXIVE, and this change made it the
                    # gesture users reach for first. The range it leaves
                    # persists until the caret moves, so without this collapse
                    # Ctrl+C could never interrupt a running turn at any number
                    # of presses (agent review round 1, R1-2). Esc still stopped
                    # the agent, but Ctrl+C is the first rung of the exit ladder
                    # and a user reaching for it repeatedly got silence.
                    #
                    # So the accidental range gives the key back after one copy
                    # while the deliberate one keeps the documented behaviour.
                    # One press still copies exactly once either way.
                    #
                    # THE MEASURED LADDER, re-measured because round 1's own
                    # figures did not reproduce and the corrected numbers are
                    # what a future reader should trust (agent review round 2,
                    # R2-2). Same harness, `session.running = True`, counting
                    # interrupts after a double-click on a word:
                    #
                    #   press 1  copies, draft intact       interrupts 0
                    #   press 2  clears the draft           interrupts 0
                    #   press 3  interrupts                 interrupts 1
                    #   press 4  interrupts and EXITS       interrupts 2
                    #
                    # An UNTOUCHED composer reaches its first interrupt on press
                    # 2 and exits on press 3. The residual cost is therefore
                    # ONE EXTRA TAP: a user mid-turn who reflexively
                    # double-clicks needs three presses to interrupt where an
                    # untouched composer needs two.
                    #
                    # That cost is ACCEPTED deliberately. The press it adds is
                    # the copy the user actually asked for by double-clicking,
                    # and the alternative — a copy that also interrupts — makes
                    # one keystroke mean two things and is worse. The ladder
                    # stays reachable and monotonic in every case, which is the
                    # property that matters; it is one rung longer, not broken.
                    #
                    # To the END, not the start: that is where a caret lands
                    # after any other "act on this selection" edit, and it
                    # leaves the user positioned to type on after the text they
                    # just took.
                    self.selection = Selection(self.selection.end, self.selection.end)
            elif key == "ctrl+c":
                self.post_message(InterruptRequested())
            else:
                # `super+c` with nothing selected: do nothing, and consume the
                # key so it cannot fall through to `TextArea`'s own
                # `ctrl+c,super+c` -> `copy` binding, which would raise
                # `SkipAction` and let the press keep walking the chain. There
                # is no app-level `super+c` to reach, so the visible result is
                # the same either way — but consuming it here keeps this method
                # the single authority on what the chord means rather than
                # leaving half the answer in an inherited binding.
                pass
            event.stop()
            event.prevent_default()
            return
        # Textual names the macOS Command modifier ``super``. On an empty buffer
        # consume either quit chord here; for draft text let TextArea's matching
        # forward-delete bindings handle Ctrl+D and Cmd+D without quitting.
        if key in ("ctrl+d", "super+d") and not self.text:
            self.post_message(EditorQuit())
            event.stop()
            event.prevent_default()
            return
        # Transcript scrolling chords while the composer owns the caret.
        # `alt+<letter>` is PRINTABLE, so without this claim TextArea inserts
        # the letter before any app binding runs. What the key MEANS is read
        # from the LIVE binding map rather than written here as a chord: the
        # map is already filtered by `check_action` (keymap capture keeps the
        # key) and already rebuilt by `set_keymap`, so a remap moves the claim
        # with it and there is no second list to drift. Only APP-level
        # bindings qualify — a picker's own chord with the same spelling keeps
        # first refusal because a focused picker is not this widget.
        active = self.screen.active_bindings.get(key)
        if active is not None and active.node is self.app and active.enabled:
            action = active.binding.action
            if action.startswith("keymap_transcript_") or action in (
                "transcript_home",
                "transcript_end",
            ):
                await self.app.run_action(action, default_namespace=self.app)
                event.stop()
                event.prevent_default()
                return
        # Bang-mode entry. Consumed rather than inserted, matching opencode:
        # the bang is the MODE SWITCH, not the first character of the command,
        # so the buffer the user then types is the command itself. Gated on an
        # EMPTY buffer so a `!` in `echo hi!` or a mid-sentence `wow!` is just
        # a character, and on `_allows_shell` so the aside cannot eat one.
        if (
            not self._shell_mode
            and self._allows_shell
            and not self.read_only
            and not self.text
            and event.character == "!"
        ):
            self.set_shell_mode(True)
            event.stop()
            event.prevent_default()
            return
        if key == "up" and self._caret_at_top_edge() and self._history:
            self._navigate_history(-1)
            event.stop()
            event.prevent_default()
            return
        if (
            key == "down"
            and self._caret_at_bottom_edge()
            and (self._history_index is not None or self._history)
        ):
            self._navigate_history(+1)
            event.stop()
            event.prevent_default()
            return
        if key != event.key:
            # A rewritten vertical chord that no branch above claimed. It cannot
            # be handed to ``super()``, which would resolve the ORIGINAL
            # `alt+up` against TextArea's bindings and find nothing — the silent
            # no-op this rewrite exists to remove. Run the plain arrow's own
            # action instead, which is where TextArea's `up`/`down` bindings
            # would have landed anyway.
            moves = {
                "up": self.action_cursor_up,
                "down": self.action_cursor_down,
                "shift+up": lambda: self.action_cursor_up(True),
                "shift+down": lambda: self.action_cursor_down(True),
            }
            move = moves.get(key)
            if move is not None:
                # `_restart_blink` for the same reason the rest of this method
                # exists: `TextArea._on_key` calls it on every cursor key, and
                # the whole correctness argument for the rewrite is that a
                # chord is INDISTINGUISHABLE from its plain arrow. Inert today
                # — this composer ships `cursor_blink = False`, so there is no
                # timer to reset — but leaving it out would make that claim
                # true only by accident of a setting somewhere else, and the
                # divergence would surface as `⌥↑` parking the caret mid-blink
                # where `↑` leaves it solid (ux round 3, U10).
                self._restart_blink()
                move()
                event.stop()
                event.prevent_default()
                return
        await super()._on_key(event)

    # -- escape/arrow chord coalescing ---------------------------------------
    #
    # WHY THIS EXISTS. There is no single byte sequence for option+arrow. Three
    # encodings are in the field and which one a user gets is a terminal
    # preference, not a platform fact:
    #
    #   \x1b[1;3D   CSI with modifier 3  -> parses to `alt+left`
    #               (Ghostty, kitty, WezTerm, iTerm2 in CSI mode)
    #   \x1bb       readline meta-b      -> parses to `ctrl+left`
    #               (iTerm2's default ⌥← preset, Terminal.app "Option as Meta")
    #   \x1b\x1b[D  Esc-prefixed         -> parses to TWO events: `escape`,
    #               then `left` (iTerm2 and Terminal.app "Esc+", a very common
    #               setting; also what the CSI form degrades to whenever
    #               TEXTUAL_DISABLE_KITTY_KEY is set)
    #
    # The first two reach a binding on their own. The third does not, and before
    # this code it was actively DESTRUCTIVE: the composer saw a bare `escape`,
    # ran its escape action — which at the bottom of `_on_key` posts
    # `StopRequested` — and then moved the caret one character. On that terminal
    # config, pressing ⌥← to fix a typo ABORTED THE AGENT'S TURN (issue #370).
    #
    # THE KEY INSIGHT: THE PARSER HAS ALREADY RESOLVED THE TIMING AMBIGUITY.
    # This widget does not need a wall-clock window at all, because by the time
    # a key reaches `_on_key` the question "was anything typed after that Esc?"
    # is settled. Measured against textual 8.2.8's `XTermParser.feed`:
    #
    #   feed("\x1b")       -> []                      nothing emitted at all
    #   feed("\x1b\x1b[D") -> escape @+0.030ms,       both from ONE parse pass,
    #                         left   @+0.060ms        ~30 MICROseconds apart
    #
    # A lone `\x1b` emits NOTHING until the parser has waited out its own
    # `ESCAPE_DELAY` and concluded that no sequence followed. So a bare `escape`
    # arriving here is already proof that nothing came after it. Conversely the
    # chord's `escape` and `left` are emitted together and land on the message
    # queue back to back, in order — when `_on_key` handles that `escape`, the
    # `left` is ALREADY QUEUED behind it.
    #
    # Therefore the escape action is deferred by exactly ONE message-pump turn
    # (`call_later`), not by a duration. That is sufficient by construction: a
    # queued arrow overtakes the deferred callback and cancels it, and if no
    # arrow was queued the callback runs on the very next turn. Esc-to-stop
    # costs one loop turn instead of 100 ms of wall clock — measured at 9 ms
    # mean / 14 ms worst case even with the event loop under sustained load,
    # against 37 ms / 197 ms for `call_after_refresh`, which waits for a repaint
    # and was rejected for exactly that reason. `set_timer(0, ...)` is not an
    # option: it raises ZeroDivisionError in this version of Textual.
    #
    # WHAT BREAKS IF THE DEFERRAL IS REMOVED: ⌥←/⌥→ goes back to stopping the
    # agent on every Esc-prefixed terminal. Replacing it with a wall-clock delay
    # is a regression in the opposite direction — it makes the app's stop key
    # perceptibly late to buy certainty the parser already provides for free.
    #
    # THE INHERENT LIMIT, stated plainly: a user who presses Esc and then an
    # arrow so quickly that both land in one pump turn is byte-indistinguishable
    # from the chord, and is read as the chord. That is a far tighter race than
    # the old window (one event-loop turn, not a tenth of a second) and cannot
    # realistically be hit by hand.
    #
    # EVERY ESCAPE MEANING IS DEFERRED, not just the bottom one. An earlier
    # revision deferred only the stop-the-turn branch and let the picker-dismiss,
    # model-picker-close and shell-mode-exit branches run synchronously, arguing
    # that a visible list closing late would read as lag and that those presses
    # were unambiguous anyway. Both halves of that argument were wrong:
    #
    #   - The lag argument was sized against a 100 ms wall-clock window. At one
    #     pump turn the delay is ~4 ms and measurably inside the noise of the
    #     synchronous path, so there is no perceptible cost to paying it
    #     everywhere.
    #   - The unambiguity argument does not survive contact with shell mode,
    #     which is a full-width editable buffer with a visible caret — the state
    #     where word movement is MOST useful, not least. It left `⌥←` ejecting
    #     the user from bang-mode with an identical frame, flipping what Enter
    #     does (F1/U1). The picker case was the same defect with visible
    #     feedback (U3).
    #
    # Deferring uniformly also removes a whole class of future bug: any escape
    # meaning added later is covered by default instead of silently becoming the
    # next uncovered branch. The cost is that an escape's effect lands one pump
    # turn later than the keypress, which is not observable to a user.

    def _defer_escape(self, action: Callable[[], object]) -> None:
        """Hold ``action`` for one pump turn, in case a queued arrow follows.

        A second escape arriving while one is pending FLUSHES the first
        immediately rather than replacing it: two presses must produce two
        actions (Esc-Esc is the subagent-cancel escalation ladder, where
        collapsing the pair would silently drop a rung).
        """
        self._flush_escape()
        self._pending_escape = action
        # `call_later`, not `call_after_refresh`: both order correctly behind a
        # queued arrow, but `call_after_refresh` waits for a repaint, which under
        # a busy loop pushed the stop out to ~197 ms — reintroducing the very
        # latency this mechanism exists to avoid.
        self.call_later(self._flush_escape)

    def _flush_escape(self) -> None:
        """Run a held escape action now, if one is still pending.

        Safe to call more than once, and safe to call after
        :meth:`_cancel_escape` has already dropped the action: the queued
        ``call_later`` callback cannot be unscheduled, so it always arrives and
        finds the pending slot empty when the chord claimed it.
        """
        action = self._pending_escape
        # Cleared BEFORE the action runs: the action can post messages that
        # re-enter the composer, and a half-cleared pending state would let the
        # same escape fire twice.
        self._pending_escape = None
        if action is not None:
            action()

    def _cancel_escape(self) -> None:
        """Drop a held escape action without running it — the chord case."""
        self._pending_escape = None

    # NO ``super()`` CALL IN EITHER HOOK BELOW, deliberately. Textual dispatches
    # EVERY matching handler it finds walking the MRO (see
    # ``MessagePump._get_dispatch_methods``), so ``Widget._on_blur`` already runs
    # on its own — calling it here as well runs the base handler TWICE, which
    # posts a second ``DescendantBlur`` and left the app mis-tracking focus (it
    # showed "session is still starting" for a booted session). These override
    # points ADD behaviour; they do not chain.

    def _on_blur(self, event: events.Blur) -> None:
        # A held escape must not outlive the composer's focus. Losing focus
        # means the arrow that would have completed the chord is never coming,
        # so the press was a real Esc and its action is owed now — a deferral
        # resolving later would stop a turn the user started after looking away.
        self._flush_escape()
        # Same argument for the click gesture: focus moving elsewhere ends it,
        # and a claim carried across the boundary would absorb a press aimed at
        # whatever the user turned to (R3-3).
        self.retire_barren_click()

    def _on_unmount(self) -> None:
        # Teardown drops the action rather than flushing it: there is no surface
        # left for a stop, a steer-recall or a mode exit to act on.
        #
        # In practice this is a BACKSTOP, not the usual path. A real
        # ``remove()`` blurs the widget first, so ``_on_blur`` has already
        # flushed by the time this runs; only an unfocused teardown reaches here
        # with something still pending. Kept because the invariant it guarantees
        # — the slot is always settled by teardown, so no queued ``call_later``
        # can fire into a widget that is gone — must not depend on focus state.
        self._cancel_escape()

    # -- submit -------------------------------------------------------------
    def _submits_as_shell(self) -> bool:
        """Whether Enter would run the current buffer as a shell command.

        THE definition, used by :meth:`_submit` to decide what to post and by
        the `$` ink to decide whether any skill can fire — a shell line is
        never scanned, so painting a `$name` there would claim an attachment
        that cannot happen. Bang-mode is a mode, but a recalled ``! ls`` is
        TEXT that still means the same thing; both are covered.
        """
        stripped = self.text.lstrip()
        return self._shell_mode or (
            self._allows_shell and stripped.startswith("!") and not stripped.startswith("/")
        )

    def set_send_chords(self, chords: dict[str, str]) -> None:
        """Replace the resolved send-chord map (``event.key`` -> mode).

        Pushed from the app's ``_apply_keymap`` so a config write takes
        effect on the next key with no relaunch. A copy is held: the app's
        mapping must not alias the widget's, or a later app-side mutation
        would move the widget's without a call.
        """
        self._send_chords = dict(chords)

    def _submit(self) -> None:
        # Consumed ONCE here: the chord named a mode for THIS submit, and a
        # second Enter on the cleared buffer must read plain. Cleared before
        # the blocked check below so even a refused submit cannot carry it.
        delivery, self._chord_delivery = self._chord_delivery, None
        # A session transition leaves the ordinary composer visible and editable,
        # but Enter must not post an event that can still reach the old session.
        # Keeping the draft in place also makes both success and failure paths
        # explicit user decisions without introducing a visible transition mode.
        blocked = getattr(self.app, "composer_submission_blocked", None)
        if callable(blocked) and blocked():
            refused = getattr(self.app, "composer_submission_refused", None)
            if callable(refused):
                refused()
            return
        text = self.text
        # Bang-mode is a MODE, but a recalled `! ls` is TEXT that still means
        # the same thing — omp's submit path, which treats a leading bang as
        # the command even when the dedicated mode is off. Detected HERE so
        # the history entry and the message agree about what was sent.
        shell = self._submits_as_shell()
        recorded = text
        if shell and self._shell_mode and text.strip() and not text.lstrip().startswith("!"):
            # History of a dedicated-mode submit is stored WITH the bang so
            # Up-arrow recall re-runs as a command rather than as a prompt
            # that happens to look like one. The buffer itself never held
            # the bang (it was consumed on entry), so it is prefixed here.
            recorded = f"! {text}"
        # Checked HERE, before the post, because that is the only place the
        # entry can be prevented rather than removed afterwards — see
        # :meth:`set_records_history`.
        if recorded.strip() and self._records_history:
            self._record_history(recorded)
        self._picker.close()
        # Only the attachments the text STILL REFERS TO. The marker is the
        # authority: pasting three screenshots and deleting two must send one,
        # because the deleted markers are the user saying they changed their
        # mind, and silently sending all three is both surprising and expensive.
        self.post_message(
            EditorSubmitted(
                text,
                self.referenced_images(),
                self._attachments,
                shell=shell,
                delivery=delivery,
            )
        )
        # Leave the mode WITH the buffer: a submit that stayed in bang-mode
        # would leave the placeholder saying "Run a command…" over an empty
        # field the next Enter would treat as a no-op, which reads as a
        # stuck mode. opencode resets to normal on submit for the same reason.
        self.set_shell_mode(False)
        self.clear_content()
        # The submit seam. The composer the claim described is now empty and a
        # turn is starting, so the next Ctrl+C is aimed at that turn — absorbing
        # it would eat a genuine interrupt on a prompt the user just decided was
        # wrong, which is well inside a reaction-time budget (R3-3).
        self.retire_barren_click()

    def referenced_images(self) -> list[ImageContent]:
        """The attachments the buffer still cites, in the order it cites them.

        Reading the TEXT rather than a parallel list is what makes deleting a
        marker delete the attachment, with no bookkeeping on every keystroke to
        keep the two in step. Order comes from the text too, so moving a marker
        moves its image with it.

        A marker the user retyped or duplicated by hand resolves to the same
        image; one whose number was never issued resolves to nothing. Both are
        the same rule — the number names an attachment, and text that names
        nothing sends nothing.
        """
        return resolve_markers(self.text, self._attachments)

    def attachments(self) -> dict[int, Marked]:
        """The index→image map, for a caller that will hand the draft back.

        A COPY of the mapping, not a list, because identity is the thing that
        has to survive the round trip. Handing back a list and re-keying it by
        position is how the aside came to rebind every image one marker left
        when a single marker did not resolve (review round 18): two walks of
        the buffer under different rules cannot be relied on to agree.
        """
        return dict(self._attachments)

    def adopt_attachments(self, attachments: Mapping[int, Marked]) -> None:
        """Restore an index→image map onto the buffer's markers.

        For handing a prompt BACK — a draft the aside borrowed, or one restored
        after a reload. Only the numbers the text actually cites are kept, so a
        stash that outlived an edit cannot resurrect an attachment the text no
        longer mentions.
        """
        cited = _marker_indices(self.text)
        self._attachments = {index: attachments[index] for index in cited if index in attachments}
        self._sync_next_marker()

    def _sync_next_marker(self) -> None:
        """Never hand out a number already standing in the text.

        Derived from the BUFFER, never from ``_attachments``: a marker whose
        attachment was dropped but whose text survives — delete then undo — is
        invisible to the map, and numbering over it revived the dead marker
        onto the next pasted image (review round 18). Called at every seam that
        replaces the text wholesale AND immediately before issuing a number:
        markers can arrive as ordinary text — a prompt copied out of the
        transcript and pasted back — which no replacement seam ever sees.
        """
        self._next_marker = max(_marker_indices(self.text), default=0) + 1

    # -- attachment markers as atomic tokens ----------------------------------
    def _marker_span(self, row: int, column: int, *, before: bool) -> tuple[int, int] | None:
        """The marker the caret is about to eat, as ``(start, end)`` columns.

        ``before`` asks about backspace (the marker ending at the caret, or the
        one the caret is standing inside); otherwise about delete (the marker
        starting at the caret, or the one it is inside).

        Standing INSIDE counts for both. A caret in the middle of
        ``[Image #2, 15|68x200]`` is not editing text the user typed — there is
        nothing meaningful to change one character of — so either key takes the
        whole token.

        Which markers get that treatment is the whole subtlety, and the two
        rules below read like a contradiction until you see what separates
        them: **the fragment is forbidden for text the app wrote, and permitted
        for text that merely looks like it.**

        - The app's own marker is ATOMIC. Backspace inside it used to remove
          the closing bracket and leave ``[Image #2, 1568x20`` hanging, which
          is neither prose nor a resolvable reference — the originally reported
          bug, and still the reason this method exists.
        - Anything else is PROSE, and editable one character at a time, even
          though it matches the same grammar. A number that resolves to
          nothing, or a second citation of one that does, is text as far as the
          frame is concerned; a click that selected all nineteen characters of
          it made the gesture disagree with the paint (design round 18, D7).
          Leaving a fragment there is not a defect: the user is editing their
          own text and we have no claim on it.

        So the chip, this gate and :func:`resolve_markers` are one predicate —
        what is chipped is what is atomic is what is sent — and ``cite()``
        decides it in one place.

        The honest caveat, because a reader will otherwise find it from a
        frame: the app's marker leaves the protected set whenever ``cite()``
        falls back. Edit the tail of the app's own marker while a copy of that
        number is also in the draft and the fallback hands the chip, and this
        gate, to the copy — so the app's marker becomes prose and CAN be
        fragmented (design round 20, D4 residual, ``d4w``). That is the known
        cost of keeping the tail loosely matched; see :func:`cite`.
        """
        line = self.document.get_line(row)
        if "[" not in line:
            # Every keystroke lands here, and a marker always opens with a
            # bracket. `_marker_cells` keeps the same guard for the same reason.
            return None
        for match in ATTACHMENT_MARKER.finditer(line):
            start, end = match.span()
            if not (
                start < column < end
                or (before and column == end)
                or (not before and column == start)
            ):
                continue
            # Resolved only once a candidate EXISTS. `_first_citation_columns`
            # walks the document prefix, and this runs on backspace, delete,
            # ctrl+w and every mouse-down: asking it unconditionally took the
            # common keystroke from O(line) to O(document), measured at 0.34 ms
            # on a 2000-line paste, which is exactly the draft a user then
            # holds backspace through (review round 20).
            #
            # Markers cannot overlap, so this candidate is the only one the
            # caret can be touching - not chipped means not atomic, full stop.
            if start not in self._first_citation_columns(row):
                return None
            return start, end
        return None

    def _delete_marker(self, *, before: bool) -> bool:
        """Delete the marker at the caret, if there is one. Reports whether."""
        if self.selection.start != self.selection.end:
            # A real selection is the user's own range; never widen it.
            return False
        row, column = self.selection.end
        span = self._marker_span(row, column, before=before)
        if span is None:
            return False
        start, end = span
        match = ATTACHMENT_MARKER.match(self.document.get_line(row)[start:end])
        self.delete((row, start), (row, end), maintain_selection_offset=False)
        # The attachment goes with its marker. This is the whole contract:
        # what the text no longer cites is no longer sent, so removing the
        # reference has to remove the payload rather than orphan it.
        #
        # Measured AFTER the delete, and the guard is a UNION because the two
        # halves answer different questions. Four narrower rules were tried and
        # each was wrong in a way the next round found:
        #
        # - On the NUMBER: a foreign citation - a copy of a different prompt's
        #   marker - inherited an attachment it never named (design round 19).
        # - On the marker TEXT: deleting the stale copy that `cite`'s fallback
        #   had chipped took the live image with it, while the marker naming it
        #   was still in the buffer (round 20, D11).
        # - On the deleted TOKEN matching the marker: editing the tail first
        #   made the token differ, so the pop was skipped and the attachment
        #   leaked - then hand-typing any `[Image #1...]` resurrected it, which
        #   design round 16's D1 forbids (round 22).
        # - On `cite` ALONE: its fallback resolves any citation of the number,
        #   so deleting the app's own marker handed the image, the chip and the
        #   send to whatever else mentioned that number - reachable by typing a
        #   bare `[Image #1]` and then deleting the real marker, which is the
        #   previous bullet's forbidden state two keystrokes apart (round 23).
        #
        # So: release when the buffer can no longer cite this attachment AT ALL,
        # OR when the token just deleted was the app's own marker and no copy of
        # it survives. D6's exact duplicate fails both and keeps the image.
        if match is not None:
            self._release_deleted(int(match.group("index")), match.group(0))
        return True

    def _release_deleted(self, index: int, token: str) -> None:
        """Apply the release rule to a marker that was just removed as a token."""
        attachment = self._attachments.get(index)
        if attachment is not None and (
            cite(self.text, index, attachment) is None
            or (token == attachment.marker and attachment.marker not in self.text)
        ):
            del self._attachments[index]

    def _delete_marker_past_spaces(self, *, before: bool) -> bool:
        """Delete the marker separated from the caret only by spaces.

        For ctrl+w, and only for ctrl+w. A paste inserts ``[Image #1, 10x20] ``
        WITH a trailing space, so the caret it leaves is one column past the
        marker's end and :meth:`_marker_span` - which asks about the character
        the caret is touching - correctly finds nothing. Textual's word-delete
        then ate ``] `` and stopped, rebuilding the hanging fragment this whole
        mechanism exists to prevent AND orphaning the attachment, which any
        later ``[Image #1]`` revived (design round 22, D13).

        Backspace and delete deliberately do NOT come through here: at that
        caret the character before really is a space, and eating a whole marker
        instead of it would be a surprise. A word-delete has already said it
        will cross whitespace to find the thing it removes.
        """
        if self.selection.start != self.selection.end:
            return False
        row, column = self.selection.end
        line = self.document.get_line(row)
        span = self._marker_span_past_spaces(row, column, before=before)
        if span is None:
            return False
        start, end = span
        match = ATTACHMENT_MARKER.match(line[start:end])
        # The spaces go with it: ctrl+w removes the word AND the run it crossed.
        self.delete((row, start), (row, column), maintain_selection_offset=False)
        if match is not None:
            self._release_deleted(int(match.group("index")), match.group(0))
        return True

    def _marker_span_past_spaces(
        self, row: int, column: int, *, before: bool = True
    ) -> tuple[int, int] | None:
        """The marker separated from ``(row, column)`` only by spaces.

        The shared reach of the two gestures that NAME a marker rather than
        touching it: ctrl+w (:meth:`_delete_marker_past_spaces`) and the expand
        action (:meth:`action_expand_paste`). Both are reached at the caret a
        paste leaves - one column past the marker, on the trailing space the
        insertion itself added - where :meth:`_marker_span` correctly finds
        nothing because the character the caret touches is a space.

        One implementation because it is one rule. Two copies of "walk back over
        the spaces and ask again" is how the pair would drift, and this file's
        recurring lesson is that a second walk under slightly different rules
        cannot be relied on to agree with the first (review round 18).

        Backspace and delete stay OUT of this deliberately, and the split is the
        whole point: at that caret the character before really is a space, and
        eating a marker instead of it would be a surprise (round 22, D13).
        """
        line = self.document.get_line(row)
        edge = column
        while edge > 0 and line[edge - 1] == " ":
            edge -= 1
        if edge == column:
            return None  # no whitespace to cross; the plain check already ran
        return self._marker_span(row, edge, before=before)

    def _offset_at(self, row: int, column: int) -> int:
        """``(row, column)`` as an offset into :attr:`text`.

        `+ len(newline)`, not `+ 1`: `self.text` joins with the document's OWN
        separator, and a CRLF buffer - which a paste can carry in - shifted
        every offset by one per preceding line, putting the chip two cells off
        the marker it belongs to (review round 22).
        """
        separator = len(self.document.newline)
        return sum(len(self.document.get_line(r)) + separator for r in range(row)) + column

    def _release_uncited(self, indices: Iterable[int]) -> None:
        """Drop the named attachments if the buffer no longer cites them.

        ``indices`` is the whole guard. :meth:`edit` passes only the
        attachments the removal actually TOUCHED, so an edit elsewhere in the
        draft cannot adjudicate a marker it never went near. Two earlier rules
        both failed by asking a question about the buffer as a whole:

        - "does it still parse" released a marker the user was mid-way through
          repairing, so a backspace thirty columns away destroyed an image
          whose next keystroke restored the text perfectly (round 24);
        - "is the number mentioned anywhere" fixed that only for damage AFTER
          `#N` - damage inside the `[Image #` prefix breaks the mention too -
          while letting an unrelated bare `[Image #1` fragment elsewhere in the
          draft keep a properly deleted image alive for a typed marker to
          revive (round 25).

        Scoping to the touched range answers both, and needs no threshold for
        how damaged a marker may be before it stops counting.
        """
        text = self.text
        for index in indices:
            attachment = self._attachments.get(index)
            if attachment is not None and cite(text, index, attachment) is None:
                del self._attachments[index]

    def action_delete_left(self) -> None:
        # Empty-buffer backspace leaves bang-mode, matching opencode. The
        # bang was consumed on entry, so there is no character to delete:
        # the mode IS the character, and backspace on nothing is the
        # honest inverse of the key that entered.
        if self._shell_mode and not self.text:
            self.set_shell_mode(False)
            return
        if not self._delete_marker(before=True):
            super().action_delete_left()

    def action_delete_right(self) -> None:
        if not self._delete_marker(before=False):
            super().action_delete_right()

    def action_delete_word_left(self) -> None:
        # A marker is ONE word for this purpose too: ctrl+w stopping inside it
        # leaves the same broken fragment backspace used to.
        if self._delete_marker(before=True) or self._delete_marker_past_spaces(before=True):
            return
        super().action_delete_word_left()

    # -- attachment markers as painted objects --------------------------------
    def _first_citation_columns(self, line_index: int) -> set[int]:
        """Columns on ``line_index`` that open the APP's own citation of a marker.

        The chip, the atomic-token gate and the send all have to name the same
        citation, so all three go through :func:`cite`. Keying on "first in
        document order" instead handed the chip to an impostor pasted above the
        real one (design round 19, D4); keying on the number alone chipped a
        hand-typed duplicate (round 18, D4).

        Only called for rows that contain a bracket, so ordinary prose never
        pays for it, and a composer draft is a handful of lines.
        """
        line = self.document.get_line(line_index)
        # Document offset of this line's first column, so a citation found in
        # whole-buffer coordinates can be tested against this row.
        base = self._offset_at(line_index, 0)
        text = self.text
        columns: set[int] = set()
        for index, attachment in self._attachments.items():
            span = cite(text, index, attachment)
            if span is not None and base <= span[0] < base + len(line):
                columns.add(span[0] - base)
        return columns

    def _marker_edges(self, row: int) -> set[int]:
        """Both edge columns of every ATOMIC marker on ``row``.

        The same predicate the chip and the atomic-token gate use — only a
        citation the app itself owns is protected, so a hand-typed lookalike
        stays ordinary prose that a word span may cross (design round 18, D7).

        Used to stop a word span straddling a marker; see :meth:`_word_span`.
        """
        line = self.document.get_line(row)
        if "[" not in line:
            # Same cheap guard as `_marker_span`: no bracket, no marker, and
            # this runs on every multi-click.
            return set()
        chipped = self._first_citation_columns(row)
        edges: set[int] = set()
        for match in ATTACHMENT_MARKER.finditer(line):
            if match.start() in chipped:
                edges.update(match.span())
        return edges

    def _marker_cells(self, y: int) -> list[tuple[int, int, bool]]:
        """``(x_start, x_end, selected)`` for marker cells drawn on screen row ``y``.

        SCREEN row, not document line. The composer soft-wraps, so one document
        line is one-or-more rows and a marker can straddle a break — the wrap
        lands on the space inside ``[Image #1, 1568x200]`` often enough that
        assuming row == line would leave half a chip unpainted at 60 columns.
        ``wrapped_document`` is the only thing that knows where a document
        column ended up once wrapping moved it.

        Cells are reported per SELECTION state rather than per marker, so a
        drag that covers half a marker paints half of it. That is deliberate:
        :meth:`_delete_marker` refuses to widen a real selection, so a
        half-covered marker really does delete by halves, and painting it whole
        would promise an atomicity the next keystroke does not honour.

        The caret's own cell is left out entirely. The chip is opaque, so the
        first version swallowed the caret whole: parking it inside
        ``[Image #1, 1568x200]`` painted all twenty cells one flat navy and the
        composer stopped saying where the next keystroke would land.
        """
        wrapped = self.wrapped_document
        absolute_y = self.scroll_offset.y + y
        if absolute_y >= wrapped.height:
            return []
        # x=0 resolves to the first document column drawn on this row, which is
        # also the wrap offset that opened its section.
        line_index, section_start = wrapped.offset_to_location(Offset(0, absolute_y))
        line = self.document.get_line(line_index)
        if "[" not in line:
            # The hot path — render_line runs on every frame of every keystroke
            # and most composer lines are prose. A marker always opens with a
            # bracket, so this rejects without re-deriving the grammar.
            return []
        offsets = wrapped.get_offsets(line_index)
        section_index = bisect_right(offsets, section_start)
        wraps_on = section_index < len(offsets)
        section_end = offsets[section_index] if wraps_on else len(line)

        selection_start, selection_end = self._selected_columns(line_index, len(line))
        theme = self._theme
        caret_row, caret_column = self.selection.end
        caret = (
            caret_column
            if self._draw_cursor
            and caret_row == line_index
            and theme is not None
            and theme.cursor_style is not None
            else None
        )
        gutter = self.gutter_width
        cells: list[tuple[int, int, bool]] = []
        chipped = self._first_citation_columns(line_index)
        for match in ATTACHMENT_MARKER.finditer(line):
            # A chip is a claim that an image is attached here, so it is painted
            # only when the number RESOLVES, and only at the citation that
            # actually carries it. Painting from the text pattern alone drew a
            # full chip for a marker typed by hand, and for one brought back by
            # undo after its attachment had been dropped (design round 16, D1);
            # painting every resolving citation then drew a second chip for a
            # hand-typed duplicate of a live number, advertising dimensions for
            # an image that `referenced_images` sends once (design round 17,
            # D4). Same rule both times: what is chipped is what is sent.
            if match.start() not in chipped:
                continue
            start = max(match.start(), section_start)
            end = min(match.end(), section_end)
            if start >= end:
                continue  # this marker lives entirely on another row
            runs = _marker_runs(start, end, (selection_start, selection_end), caret)
            for run_start, run_end, selected in runs:
                x_start = wrapped.location_to_offset((line_index, run_start)).x
                if wraps_on and run_end >= section_end:
                    # `run_end` IS the wrap offset, and location_to_offset reads
                    # that as column 0 of the NEXT row. The chip runs to the end
                    # of this row's text instead.
                    x_end = cell_len(
                        expand_tabs_inline(line[section_start:section_end], self.indent_width)
                    )
                else:
                    x_end = wrapped.location_to_offset((line_index, run_end)).x
                cells.append((x_start + gutter, x_end + gutter, selected))
        return cells

    def _selected_columns(self, row: int, line_length: int) -> tuple[int, int]:
        """The columns of document line ``row`` the selection covers.

        An empty range (``(0, 0)`` when the caret is a point, or when the
        selection is on other lines entirely) means "nothing on this line".
        """
        top, bottom = sorted(self.selection)
        if top == bottom or not top[0] <= row <= bottom[0]:
            return 0, 0
        return (
            top[1] if row == top[0] else 0,
            bottom[1] if row == bottom[0] else line_length,
        )

    def _paint_markers(self, strip: Strip, y: int) -> Strip:
        """Repaint the marker cells of an already-rendered row.

        Post-processing rather than a hook into ``TextArea._render_line``: that
        method owns wrapping, tab expansion, the caret and the selection, and
        the only seam a subclass gets is the finished :class:`Strip`.

        The styles go on as ``post_style``. ``Strip.apply_style`` applies its
        argument as the BASE, and every segment ``TextArea`` hands back already
        carries an explicit fg and bg from the theme, so a base style is
        discarded on arrival and the chip would never appear.
        """
        cells = self._marker_cells(y)
        if not cells:
            return strip
        width = strip.cell_length
        edges = sorted({0, width} | {x for start, end, _ in cells for x in (start, end)})
        styles = {
            False: self.get_component_rich_style("text-area--attachment-marker"),
            True: self.get_component_rich_style("text-area--attachment-marker-selected"),
        }
        pieces: list[Strip] = []
        for left, piece in zip(edges, strip.divide(edges[1:])):
            selected = next((state for start, end, state in cells if start <= left < end), None)
            if selected is None:
                pieces.append(piece)
                continue
            pieces.append(self._overlay(piece, styles[selected]))
        return Strip.join(pieces)

    @staticmethod
    def _overlay(strip: Strip, style: RichStyle) -> Strip:
        """``strip`` with ``style`` laid ON TOP of each segment's own style."""
        return Strip(Segment.apply_style(strip, post_style=style), strip.cell_length)

    def _slash_runs(self) -> tuple[int, list[tuple[int, int, str]]] | None:
        """The document-column spans to highlight, and the line they sit on.

        Returns ``(line_index, [(col_start, col_end, component_class), …])`` or
        ``None`` when nothing on the buffer is a slash surface. The runs are the
        leading ``/command`` token (always, when the line starts with ``/``) and,
        for a NAME+message command whose typed name is a known team/agent, the
        NAME token — never the free-text message tail, which is the whole point:
        the user sees what is command versus what will be sent.

        Memoized per render pass (CR1). ``render_line(y)`` calls this once per
        VISIBLE screen row, and the runs are identical for every row of a frame —
        they are a property of the buffer and picker state, not of ``y``. The
        cache key captures every input the computation reads, so a keystroke that
        changes any of them (buffer text, the name/command snapshots, the picker
        state that gates the unknown treatment) recomputes on the next row that
        asks, while the other rows of the same frame reuse the result. Composer
        buffers are small, so this is a micro-optimisation, not a hot-path fix —
        but it makes the "cheap on the hot path" claim exact and stops the
        per-row line-list allocation on prose frames.
        """
        # Every value the compute reads, so a stale run can never survive an
        # input change. ``_command_names``/``_name_choices`` are frozensets and
        # ``_argument_commands`` a tuple — all hashable and cheap to compare.
        key = (
            self.text,
            self._command_names,
            self._name_choices,
            self._argument_commands,
            self._picker.mode,
            self._picker.is_open(),
            self._picker.is_pending(),
            # The armed span is an input to the runs now (see
            # `_compute_slash_runs`), and it is the one input that can change
            # while the buffer does not — so it has to be in the key or the
            # armed ink would lag its own state by a keystroke.
            self._credential_arm,
        )
        cached = self._slash_runs_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        runs = self._compute_slash_runs()
        self._slash_runs_cache = (key, runs)
        return runs

    def _compute_slash_runs(self) -> tuple[int, list[tuple[int, int, str]]] | None:
        """The uncached body of :meth:`_slash_runs` — see its docstring.

        "Recognized" for the command word is membership in ``_command_names`` —
        the same case-insensitive ``name in entry.names`` test the app's
        ``slash_command_for`` uses, reproduced here because editor.py cannot
        import the app it is imported by. An unrecognized word gets the muted
        ``slash-unknown`` treatment so an inert ``/teem`` reads as text that WILL
        be sent — EXCEPT while the command picker is still choosing (``/te``),
        where the word is a prefix in progress, not yet a typo.
        """
        # THE ARMED TOKEN FIRST, and returned on its own, because it is not a
        # leading-command rule and every rule below is. `/credential` typed
        # mid-line is the headline of this gesture and got NO ink at all: the
        # composer looked identical armed and disarmed, which is exactly what
        # made a silent disarm unreadable (design round 1, D2).
        #
        # It also OUTRANKS the leading-command highlight for the same token,
        # which is a correction rather than a preference. `text-area--slash-
        # command` says "this is a recognized command that will run", and an
        # ARMED token is precisely what will NOT run — it is consumed by the
        # capture (see `_credential_arm_span`). Painting the two states
        # identically is the false-negative direction: the operator reads
        # "command recognized" and cannot tell whether the next paste is
        # captured or lands in plaintext.
        if self._credential_arm is not None:
            start, end = self._credential_arm
            # The masked span is painted as ONE run with the token, so the
            # amber ink covers the whole gesture rather than stopping at the
            # command word. The bullets are the part the operator is actually
            # looking at while they type, and leaving them in ordinary prose
            # colour made the mask read as characters that had simply come out
            # wrong — the ink is what says "this region is the mode".
            if self._credential_typing is not None:
                end = max(end, self._credential_typing + len(self._credential_typed))
            before = self.text[:start]
            line_index = before.count("\n")
            line_start = len(before) - len(before.rpartition("\n")[2])
            return (
                line_index,
                [(start - line_start, end - line_start, "text-area--credential-armed")],
            )
        lines = self.text.split("\n")
        first = next((i for i, line in enumerate(lines) if line.strip()), None)
        if first is None:
            return None
        line = lines[first]
        indent = len(line) - len(line.lstrip())
        rest = line[indent:]
        if not rest.startswith("/"):
            return None
        # The command token runs from the slash through the first whitespace.
        word_end = next((i for i, ch in enumerate(rest) if i > 0 and ch.isspace()), len(rest))
        cmd_start, cmd_end = indent, indent + word_end
        word = rest[1:word_end].lower()
        # Single content-line discipline, identical to ``slash_context`` — once a
        # newline follows the command line the buffer is a message body, and a
        # stray command highlight there would contradict "this is prose".
        #
        # EXCEPT for the NAME+message commands. ``/team``·``/agent`` are DEFINED as
        # ``/<cmd> <name> <free-text message>`` where the message is expected to
        # span lines, and the command on the FIRST content line still dispatches
        # as that command across the newline (``slash_command_for`` splits on
        # ``maxsplit=1``, so ``/team lopdev\n…`` is still ``/team``). The command
        # is therefore still live, so its command and name tokens must keep their
        # highlight over a multi-line body — otherwise every token goes dark the
        # instant the user adds a newline, which is exactly the reported bug.
        # Only these commands are exempt; every ordinary command still goes dark
        # on the newline that turns it into abandoned-command prose. This is a
        # LEADING-command rule (the command on ``first``): #250's inline
        # mid-draft commands are a separate, caret-anchored concern that the
        # highlighter has never painted and this change does not touch.
        multiline = len(lines) > first + 1
        if multiline and not self._is_name_argument_command(word):
            return None
        runs: list[tuple[int, int, str]] = []
        if word in self._command_names:
            runs.append((cmd_start, cmd_end, "text-area--slash-command"))
        else:
            # Suppress the "unknown" flash while the word is still being picked:
            # a prefix under an open command list is in progress, not wrong. The
            # recognized and name highlights are unaffected by this gate. On a
            # multi-line buffer the picker is already closed (``slash_context``
            # returns None once a newline follows the leading word), so
            # ``picking`` is naturally False — and an unknown word never reaches
            # here on multiline anyway, since only recognized NAME+message words
            # clear the guard above.
            picking = self._picker.mode is PickerMode.COMMAND and (
                self._picker.is_open() or self._picker.is_pending()
            )
            if not picking:
                runs.append((cmd_start, cmd_end, "text-area--slash-unknown"))
        # The NAME token, only for /team·/agent and only when the typed name is a
        # known team/agent (an exact snapshot hit — a half-typed name stays prose
        # rather than flickering). The name is the first whitespace-delimited
        # token of the command line's argument, read straight from the command
        # line (``rest``) rather than through ``slash_argument``: that helper is
        # caret-anchored and single-line (#250) and returns None both on the
        # multi-line body these commands carry AND whenever the caret sits on the
        # message rather than the name. Deriving from the first content line is
        # byte-for-byte identical to the old single-line ``slash_argument`` path
        # on a single-line buffer (that line IS the whole command there) and
        # keeps painting the name once the message wraps or moves the caret away.
        if self._is_name_argument_command(word):
            _, sep, argument = rest[1:].partition(" ")
            if sep:
                lead = len(argument) - len(argument.lstrip())
                name = argument[lead:].split(" ", 1)[0]
                # ``/team chart`` is #258's two-level form: ``chart`` is a
                # RESERVED subcommand in the first argument slot (the team name
                # the chart wants lives in the SECOND slot, after ``chart ``), so
                # the first token is never a roster name to paint. Guarding it
                # here — mirroring the same reserved-word exclusion in
                # :meth:`_name_switch_hint` — keeps the highlight correct even if
                # a team were literally registered as ``chart`` (talked to as
                # ``/team =chart``, whose first token is ``=chart`` not ``chart``)
                # and, more importantly, means a future change that widened the
                # snapshot or read the second-slot token could not resurrect a
                # ``chart`` mispaint. The first-token rule already makes the
                # realistic case correct (``chart`` is not in the roster); this
                # makes it correct by construction.
                reserved = word in ("team", "teams") and name.lower() == "chart"
                if name and not reserved and name.lower() in self._name_choices:
                    # The argument tail begins one cell past the command token
                    # (its terminating space), then any extra spaces the user
                    # typed before the name.
                    name_start = cmd_end + 1 + lead
                    runs.append((name_start, name_start + len(name), "text-area--slash-argument"))
        return (first, runs) if runs else None

    def _slash_cells(self, y: int) -> list[tuple[int, int, str]]:
        """``(x_start, x_end, component_class)`` for slash cells on screen row ``y``.

        Mirrors :meth:`_marker_cells`: SCREEN row, not document line, so a long
        ``/team <name> <message>`` that soft-wraps maps its document columns to
        the right screen x on whichever wrapped row carries them. The command
        token is short and rarely wraps; the name token can, so the same
        wrap-boundary math the marker pass uses is reused here.
        """
        runs = self._slash_runs()
        if runs is None:
            return []
        line_index, spans = runs
        wrapped = self.wrapped_document
        absolute_y = self.scroll_offset.y + y
        if absolute_y >= wrapped.height:
            return []
        row_line, section_start = wrapped.offset_to_location(Offset(0, absolute_y))
        if row_line != line_index:
            # Only the command line's screen rows can carry the tokens.
            return []
        line = self.document.get_line(line_index)
        offsets = wrapped.get_offsets(line_index)
        section_index = bisect_right(offsets, section_start)
        wraps_on = section_index < len(offsets)
        section_end = offsets[section_index] if wraps_on else len(line)
        gutter = self.gutter_width
        cells: list[tuple[int, int, str]] = []
        for col_start, col_end, component in spans:
            start = max(col_start, section_start)
            end = min(col_end, section_end)
            if start >= end:
                continue  # this token lives entirely on another wrapped row
            x_start = wrapped.location_to_offset((line_index, start)).x
            if wraps_on and end >= section_end:
                # ``end`` IS the wrap offset, which location_to_offset reads as
                # column 0 of the NEXT row; the token runs to this row's text end.
                x_end = cell_len(
                    expand_tabs_inline(line[section_start:section_end], self.indent_width)
                )
            else:
                x_end = wrapped.location_to_offset((line_index, end)).x
            cells.append((x_start + gutter, x_end + gutter, component))
        return cells

    def _overlay_runs(self, strip: Strip, cells: list[tuple[int, int, str]]) -> Strip:
        """Overlay foreground-only component runs on an already-rendered row.

        ``cells`` is ``(x_start, x_end, component_class)`` in screen columns —
        the shape both the slash pass and the reference pass derive from their
        own span tables. Shared rather than spelled twice because the two passes
        differ only in which spans they carry: the divide/join math, the
        "post_style, not base style" reason and the edges mattering are all
        properties of overlaying on a `TextArea` strip, not of a particular
        token kind.
        """
        if not cells:
            return strip
        width = strip.cell_length
        edges = sorted({0, width} | {x for start, end, _ in cells for x in (start, end)})
        styles = {component: self.get_component_rich_style(component) for _, _, component in cells}
        pieces: list[Strip] = []
        for left, piece in zip(edges, strip.divide(edges[1:])):
            component = next((comp for start, end, comp in cells if start <= left < end), None)
            if component is None:
                pieces.append(piece)
                continue
            pieces.append(self._overlay(piece, styles[component]))
        return Strip.join(pieces)

    def _paint_slash(self, strip: Strip, y: int) -> Strip:
        """Overlay the slash-command / name highlight on an already-rendered row.

        Foreground-only component styles (see the tcss) laid on as ``post_style``
        for the same reason as the chip: every segment ``TextArea`` returns
        carries an explicit fg/bg, so a base style is discarded on arrival.
        Foreground-only is deliberate — it composes with the cursor's inverse and
        the selection ground without fighting them, so the pass need not exclude
        the caret cell the way the opaque chip does.
        """
        return self._overlay_runs(strip, self._slash_cells(y))

    def _reference_cwd(self) -> str:
        """The directory `@path` tokens resolve against — the SESSION's, not the process's.

        It has to be the session's: the file list scans that directory and
        `Session.prompt` expands the token against it (`app.session_cwd`), so a
        second opinion here would let the ink disagree with both. Read through the
        app the way the composer reads its other session facts — a published hook
        looked up with ``getattr`` — so a bare widget host in a test answers with
        the process cwd instead of raising, and a `/move` is picked up on the next
        frame rather than cached at construction.
        """
        hook = getattr(self.app, "session_cwd", None)
        if callable(hook):
            value = hook()
            if isinstance(value, str) and value:
                return value
        return os.getcwd()

    def _reference_runs(self) -> dict[int, list[tuple[int, int]]]:
        """Document line -> the column spans on it that are RESOLVING `@path` tokens.

        RESOLVING, not merely well-formed, and that distinction is the finding's
        own ruling rather than a refinement of it. The ink claims "this is a
        reference", and the resolver calls a token whose path does not exist
        PROSE — it is sent as written, with a notice saying so (`@me — no such
        path`) — so painting `@me` would assert something false about precisely
        the token the Q-2 fix exists to keep as prose. `references.reference_resolves`
        is the resolver's question asked with the resolver's own steps, so the
        ink cannot promise an expansion that will not happen. The visible
        consequence is that a half-typed path has no ink until it names
        something; the ink arrives with the file, which is when the claim
        becomes true.

        Per LINE rather than per buffer, because a reference can sit on any line
        of a multi-line draft while the parse that feeds the picker only ever
        looks at the caret's — `at_token_spans` is the same grammar over one
        line, so a wrapped or multi-line draft paints every reference it holds.
        (It is imported from `local_operator.sigils`, the module that owns the
        grammar, rather than through `command_picker`'s re-export the way
        `at_token` and `split_token` arrive: one rule, one question about where a
        token starts and ends.)

        Memoized on the inputs the PARSE reads — the text, the cwd and the kill
        switch — and deliberately not re-derived per render pass. The one
        remaining input the answer depends on is whether each path exists NOW,
        and the key cannot carry it: nothing signals a filesystem change (there
        is no watcher) and `render_line` is handed a row index rather than a
        frame identity, so a `time.monotonic()` bucket is the only mechanical
        alternative — and it would make the ink's appearance depend on paint
        timing instead of on state a test can set, which is exactly the property
        D2's evidence relies on (the ink appears when the token starts naming a
        file). Cached at all because `render_line` runs once per visible row and
        each `@` token costs a `stat`: the memo is what makes that one `stat`
        per token per FRAME rather than one per token per screen row.

        The staleness is therefore INTENDED, and this is its bound. While the
        text, the cwd and the switch are all unchanged, a path appearing or
        disappearing under an untouched draft does not move the ink until the
        next text mutation — any keystroke, a paste, or a submit clearing the
        buffer. The ink can lag by exactly one draft edit, in either direction,
        and nothing else depends on it: `expand_references` re-stats at submit,
        so a stale reference ink never expands a path that is gone — measured,
        the prompt carries the token verbatim — and a stale prose ink never
        blocks a path that does exist. The ink is a hint about what the resolver
        will do; the resolver's own verdict, not the hint, decides what is sent.

        THE PROJECT ARM IS NOT LEFT TO THAT BOUND, because it does not have to
        be: the store read hands over a publish counter that rides the memo key
        (`project_ink_epoch`), so a store read that lands while the draft sits
        untouched re-asks the question on the very next evaluation instead of
        waiting for a keystroke. The path arm keeps the one-edit lag — nothing
        tells the editor a file appeared on disk — and this entry is the only
        difference between them.
        """
        if "@" not in self.text:
            # No token can resolve in a draft without an `@`, whatever the kill
            # switch says -- and answering that here is what keeps
            # `local_operator.references` (which drags `tools.builtin` in, ~260 ms)
            # off the first paint: `render_line` reaches this on every frame,
            # including the empty composer at boot (backend load report B-F10).
            return {}
        from local_operator.references import (
            at_references_enabled,
            project_ink_epoch,
            reference_resolves,
        )

        cwd = self._reference_cwd()
        enabled = at_references_enabled()
        # The project store's publish counter rides the key: a store read that
        # LANDS while the draft sits untouched invalidates a memo taken before
        # it, so the project arm does not share the path arm's one-draft-edit
        # lag (`project_ink_epoch` documents why the path arm must). This entry
        # only re-ENABLES the question — the predicate still answers it.
        key: tuple[object, ...] = (self.text, cwd, enabled, project_ink_epoch())
        cached = self._reference_runs_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        runs: dict[int, list[tuple[int, int]]] = {}
        if enabled:
            for line_index, line in enumerate(self.text.split("\n")):
                for start, end, query in at_token_spans(line):
                    if reference_resolves(query, cwd):
                        runs.setdefault(line_index, []).append((start, end))
        self._reference_runs_cache = (key, runs)
        return runs

    def _reference_cells(self, y: int) -> list[tuple[int, int]]:
        """``(x_start, x_end)`` of every resolving `@path` run on screen row ``y``.

        The same screen-row -> document-column mapping :meth:`_slash_cells` uses,
        including the wrap boundary: a reference in a long draft that soft-wraps
        must paint on whichever wrapped row carries it. What differs is the line
        filter — the slash pass is restricted to the command line, where a
        reference is not.
        """
        runs = self._reference_runs()
        if not runs:
            return []
        wrapped = self.wrapped_document
        absolute_y = self.scroll_offset.y + y
        if absolute_y >= wrapped.height:
            return []
        row_line, section_start = wrapped.offset_to_location(Offset(0, absolute_y))
        spans = runs.get(row_line)
        if not spans:
            return []
        line = self.document.get_line(row_line)
        offsets = wrapped.get_offsets(row_line)
        section_index = bisect_right(offsets, section_start)
        wraps_on = section_index < len(offsets)
        section_end = offsets[section_index] if wraps_on else len(line)
        gutter = self.gutter_width
        cells: list[tuple[int, int]] = []
        for col_start, col_end in spans:
            start = max(col_start, section_start)
            end = min(col_end, section_end)
            if start >= end:
                continue  # this token lives entirely on another wrapped row
            x_start = wrapped.location_to_offset((row_line, start)).x
            if wraps_on and end >= section_end:
                # ``end`` IS the wrap offset, which location_to_offset reads as
                # column 0 of the NEXT row; the token runs to this row's text end.
                x_end = cell_len(
                    expand_tabs_inline(line[section_start:section_end], self.indent_width)
                )
            else:
                x_end = wrapped.location_to_offset((row_line, end)).x
            cells.append((x_start + gutter, x_end + gutter))
        return cells

    def _paint_reference_ink(self, strip: Strip, y: int) -> Strip:
        """Overlay the reference ink on every resolving `@path` run of a rendered row.

        Foreground-only, like the slash pass and for the same reason — see
        :meth:`_overlay_runs`. That it composes rather than replaces is what lets
        a reference sit inside a selection or under the caret without either
        losing its own state.
        """
        return self._overlay_runs(
            strip,
            [(start, end, "text-area--at-reference") for start, end in self._reference_cells(y)],
        )

    def _skill_runs(self) -> dict[int, list[tuple[int, int, str]]]:
        """Document line -> the `$name` spans to ink, with their component class.

        Spans and treatment are ONE computation: which ink a token takes
        (resolved or inert) is decided where the vocabulary and the picker
        state are at hand, and the paint carries it — unlike the reference
        pass, whose single class is attached at paint time.

        Memoized per render pass, keyed on every input the computation reads —
        the text, the vocabulary snapshot, and the picker state that gates the
        inert treatment. The picker terms are in the key because the list
        OPENING or CLOSING on an unchanged buffer moves the ink (a suppressed
        prefix becomes an inert word once the list closes): `_slash_runs`
        carries the same three flags for the same reason. ``render_line`` runs
        once per visible screen row and the spans are identical for every row
        of a frame, so the memo is what makes the parse once per frame rather
        than once per row.
        """
        key = (
            self.text,
            self._skill_names,
            self._picker.mode,
            self._picker.is_open(),
            self._picker.is_pending(),
            # Shell is an input the computation reads through the surface rule,
            # and it changes without the text changing (Esc leaves bang mode
            # with the line kept). Left out of the key, the stale empty runs
            # survived until the next keystroke although the same text would
            # now send as a prompt that attaches the skill (review round 2, m2).
            self._submits_as_shell(),
        )
        cached = self._skill_runs_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        runs = self._compute_skill_runs()
        self._skill_runs_cache = (key, runs)
        return runs

    def _compute_skill_runs(self) -> dict[int, list[tuple[int, int, str]]]:
        """The uncached body of :meth:`_skill_runs` — see its docstring.

        The trigger is :func:`local_operator.sigils.skill_mentions`, the SAME
        function the submit path calls, so what is inked and what fires are one
        decision, not two that agree today. The SURFACE gate is
        :func:`command_picker.skill_scan_region`: bang/shell lines, a `/btw`
        aside and every leading command that does not expand a skill ink
        nothing, while a `/team`/`/agent`/`/goal` argument tail is scanned as its
        own string — so a `$RESEARCH` opening that tail is *leading* there and
        gets the legacy case-insensitive rule, exactly as submit resolves it.

        Elision is the point: the rule is

        - a name the trigger ACCEPTS paints resolved, wherever the token sits;
        - an unresolved token paints NOTHING while the skill list owns it (rows
          offered, or the one-tick fill window): a prefix under an open list is
          in progress, not a typo;
        - otherwise the INERT muted ink, but only for the narrow shape its
          sentence is true of: the token IS the whole trimmed draft, so a
          submit would send exactly this word as prose. `$zzz fix this` is prose
          too, but dimming its head would say "inert" about a line that is going
          somewhere. Lowercase evidence is required as well, which is what keeps
          `$5` and `$PATH` — money and shell — out.

        The inert pass reads the UNTRIMMED span (:func:`skill_token_spans`)
        because :func:`skill_mentions` only returns tokens that resolve; a token
        whose start the trigger accepted is skipped so the two inks cannot
        paint the same characters.
        """
        names = self._skill_names
        if names is None or "$" not in self.text:
            # ``None``: the app has not answered for this session's vocabulary
            # yet, so any claim — green or dim — would be a guess. No ``$``:
            # nothing to decide, and the early out is what keeps the split and
            # the per-line scan off every prose frame.
            return {}
        if not self._allows_skill_expansion:
            # The aside borrows this composer and its submit never expands a
            # skill, so a `$name` there is literal text.
            return {}
        region = skill_scan_region(
            self.text,
            self._command_names,
            self._prompt_command_names,
            self._name_prompt_commands,
            shell=self._submits_as_shell(),
        )
        if region is None:
            return {}
        picking = self._picker.mode is PickerMode.SKILL and (
            self._picker.is_open() or self._picker.is_pending()
        )
        trimmed = self.text.strip()
        segment = self.text[region.start : region.end]
        line_starts = [0]
        for index, char in enumerate(self.text):
            if char == "\n":
                line_starts.append(index + 1)
        resolved = skill_mentions(segment, names)
        resolved_starts = {region.start + mention.start for mention in resolved}
        spans: list[tuple[int, int, str]] = [
            (region.start + mention.start, region.start + mention.end, "text-area--skill")
            for mention in resolved
        ]
        offset = region.start
        for line in segment.split("\n"):
            for start, end, name in skill_token_spans(line):
                absolute = offset + start
                if absolute in resolved_starts:
                    continue
                if (
                    not picking
                    and line[start:end] == trimmed
                    and any(char.islower() for char in name)
                ):
                    spans.append((absolute, offset + end, "text-area--skill-unknown"))
            offset += len(line) + 1
        runs: dict[int, list[tuple[int, int, str]]] = {}
        for start, end, component in spans:
            line_index = bisect_right(line_starts, start) - 1
            line_start = line_starts[line_index]
            runs.setdefault(line_index, []).append(
                (start - line_start, end - line_start, component)
            )
        return runs

    def _skill_cells(self, y: int) -> list[tuple[int, int, str]]:
        """``(x_start, x_end, component_class)`` for skill cells on screen row ``y``.

        The third projection of the same screen-row -> document-column mapping
        :meth:`_slash_cells` and :meth:`_reference_cells` use, including the
        wrap boundary: a `$skill` token in a long draft that soft-wraps must
        paint on whichever wrapped row carries it. What differs is the line
        filter — the skill pass carries spans on EVERY line, so it asks the map
        per row rather than restricting to one — and the per-span component,
        which rides the span because the compute decided it.
        """
        runs = self._skill_runs()
        if not runs:
            return []
        wrapped = self.wrapped_document
        absolute_y = self.scroll_offset.y + y
        if absolute_y >= wrapped.height:
            return []
        row_line, section_start = wrapped.offset_to_location(Offset(0, absolute_y))
        spans = runs.get(row_line)
        if not spans:
            return []
        line = self.document.get_line(row_line)
        offsets = wrapped.get_offsets(row_line)
        section_index = bisect_right(offsets, section_start)
        wraps_on = section_index < len(offsets)
        section_end = offsets[section_index] if wraps_on else len(line)
        gutter = self.gutter_width
        cells: list[tuple[int, int, str]] = []
        for col_start, col_end, component in spans:
            start = max(col_start, section_start)
            end = min(col_end, section_end)
            if start >= end:
                continue  # this token lives entirely on another wrapped row
            x_start = wrapped.location_to_offset((row_line, start)).x
            if wraps_on and end >= section_end:
                # ``end`` IS the wrap offset, which location_to_offset reads as
                # column 0 of the NEXT row; the token runs to this row's text end.
                x_end = cell_len(
                    expand_tabs_inline(line[section_start:section_end], self.indent_width)
                )
            else:
                x_end = wrapped.location_to_offset((row_line, end)).x
            cells.append((x_start + gutter, x_end + gutter, component))
        return cells

    def _paint_skill(self, strip: Strip, y: int) -> Strip:
        """Overlay the resolved/inert `$skill` ink on an already-rendered row.

        Foreground-only, like the slash and reference passes and for the same
        reason — see :meth:`_overlay_runs`. Composing rather than replacing is
        what lets a skill token sit inside a selection or under the caret
        without either losing its own state.
        """
        return self._overlay_runs(strip, self._skill_cells(y))

    async def _on_mouse_down(self, event: events.MouseDown) -> None:
        """Note a press that landed inside a marker; the release decides.

        Neither ``super()`` nor ``prevent_default``: Textual invokes EVERY
        ``_on_mouse_down`` up the MRO, so ``TextArea``'s still places the caret
        and arms its drag-selection. This only records.
        """
        row, column = self.get_target_document_location(event)
        # `before=False` reads as "at the start of, or inside", which is exactly
        # the marker's own cells — clicking the cell one past the closing
        # bracket is a click on the next character, not on the marker.
        span = self._marker_span(row, column, before=False)
        self._pressed_marker = None if span is None else (row, *span)

    async def _on_mouse_up(self, event: events.MouseUp) -> None:
        """A press and release inside one marker selects the whole marker.

        Selecting it is what makes it removable by the obvious gesture: the
        selection is a real one, so :meth:`_delete_marker` stands aside and
        backspace deletes exactly the span — click, backspace, gone.

        Runs BEFORE ``TextArea._on_mouse_up`` (Editor is first on the MRO), so
        the base class still finalises ``_selecting`` and releases the mouse
        afterwards; it never touches the selection, so nothing overwrites this.

        A drag over the composer is NEVER a copy. Drag-copy is the
        transcript's gesture, where a highlight is read-only text being taken;
        in the composer a highlight is usually the first half of a replace or
        delete, so copying on release clobbered the clipboard with text the
        user was about to throw away. The copy gesture here is explicit:
        highlight, then Ctrl+C — see :meth:`action_copy`.
        """
        pressed = self._pressed_marker
        self._pressed_marker = None
        # A press that became a drag keeps the range ``_on_mouse_move`` built:
        # that range is the user's, not ours.
        if pressed is not None and self.selection.start == self.selection.end:
            row, start, end = pressed
            self.selection = Selection((row, start), (row, end))
            # Not a copy. This selection is the app's own doing — the user
            # clicked one marker, which means "act on this chip" (the gesture
            # exists so backspace can delete it whole), not "take a copy of
            # it". Copying here would put text on the clipboard and raise a
            # receipt for it on a CLICK, which is the same noise a drag-copy
            # would be.
            return

    async def _on_click(self, event: events.Click) -> None:
        """Double-click selects the WORD, triple-click selects the LINE.

        The reported defect: "I can't properly copy via ctrl/cmd+C on
        highlighted text in the composer." Measured under a real pty, the
        highlight the user made by double-clicking was never a composer
        selection at all, so the Ctrl+C that followed found nothing to copy and
        fell through to the interrupt rung — which CLEARS THE DRAFT. The user
        was not failing to copy a selection; they were destroying their prompt
        by asking for one.

        The mechanism is entirely in Textual 8.2.8 and is worth stating,
        because reasoning about it from the widget's own code gets it wrong.
        ``Widget._on_click`` (``textual/widget.py``) reacts to a click chain by
        calling ``text_select_all()`` on chain 2 and on the container at chain
        3. Those are SCREEN selections — ``Screen.selections``, the read-only
        band the transcript uses — and for a ``TextArea`` they are inert twice
        over:

        * the entry it writes is ``Selection(start=None, end=None)``, and
          ``Widget.get_selection`` returns text only for a ``Text``/``Content``
          visual, so a ``TextArea`` contributes nothing to
          ``Screen.get_selected_text()``;
        * nothing paints. The band is applied by ``Content.render_strips``,
          and this widget renders its own lines, so the frame after a
          double-click is IDENTICAL to the frame before it (captured: the
          caret moved, no highlight appeared).

        Meanwhile ``TextArea``'s own ``selection`` — the reactive that both
        paints the composer's highlight and backs ``selected_text`` — is left
        collapsed by the mouse-down, and no base-class handler ever widens it:
        ``TextArea`` binds word/line selection to ``f5``/``f6``/``f7`` only and
        has no click-chain handling whatsoever. So the gesture every user
        reaches for first in an input box selected nothing, showed nothing, and
        then ate the draft.

        Fixed at the source rather than by teaching Ctrl+C to look somewhere
        else: the press is right to ask for ``selected_text``, and the bug is
        that the double-click never produced one. This handler gives the chain
        the document meaning it has in every other editor, using
        ``TextArea``'s own primitives — ``select_line`` for the line, and the
        base class's ``_word_pattern`` boundaries for the word, so what counts
        as a word here is what counts as one for ctrl+arrow navigation rather
        than a second definition drifting beside it.

        ``super()`` is deliberately NOT called. Its only behaviour for this
        widget is the inert screen selection above, and leaving it in place
        costs a real defect: the entry puts this widget in the map the app's
        transcript-copy path walks, so a copy would join text from a widget
        that painted no band. A selection that cannot render and cannot be
        copied is not worth keeping for symmetry.

        Verified empirically rather than reasoned about: with ``super()`` the
        screen map holds ``{Editor(): Selection(start=None, end=None)}``;
        without it the map stays empty while ``selected_text`` is the word
        either way. Note that ``Screen.clear_selection()`` is NOT part of this
        argument — it fires from ``Screen``'s MouseUp handler whenever the
        down and up offsets match, unconditionally, whether or not
        ``selections`` holds anything (``screen.py``), so the entry does not
        cause it. An earlier version of this note claimed it did (agent review
        round 1, R1-5).

        Chains beyond 3 are folded onto the line: ``CLICK_CHAIN_TIME_THRESHOLD``
        keeps counting for as long as the user keeps clicking in place, and a
        fourth click that silently collapsed the selection would read as the
        highlight flickering off.

        Two shapes of row are NOT prose and are answered before the word span,
        because running a word span over either is what turns this gesture back
        into the defect it fixes:

        * **An attachment marker is ATOMIC.** ``[Image #1, 1568x200]`` is a
          token the app put in the buffer, not text the user typed, and
          :meth:`_marker_span` is the one predicate that decides which markers
          get that treatment. A word span over it selected ``Image`` alone, so
          the commonest edit after a double-click — typing over the selection —
          left ``[x #1, 1568x200]`` in the draft: that no longer matches
          ``ATTACHMENT_MARKER``, so :func:`resolve_markers` drops it and THE IMAGE
          IS SILENTLY NOT SENT, with a corrupted token left behind that is
          neither chip nor prose (agent review round 1, R1-1). Chain 1 already
          selected the whole marker through :meth:`_on_mouse_up`; this asks the
          same question rather than inventing a second answer. Only chain 2
          needs to ask — chain 3 takes the whole line, which contains the
          marker entire.
        * **An EMPTY row has no word and no line to take**, so both chains fell
          through to a collapsed range: the frame after the gesture was
          byte-identical to the frame before it, and the Ctrl+C that followed
          found no range and CLEARED THE DRAFT — the reported defect, reached
          through the new gesture on the commonest shape of a real prompt,
          paragraphs split by a blank line (design round 1, D2). A deliberate
          selection gesture answers with a live range; see
          :meth:`_line_break_span`.

        The selection this makes is an ORDINARY one — the same state a drag
        leaves — so every rule that already governs a composer highlight applies
        unchanged: backspace deletes the span, typing replaces it, and Ctrl+C
        copies it through :meth:`action_copy`. It is explicitly NOT a copy on
        its own: like the marker click in :meth:`_on_mouse_up`, selecting is the
        app's response to the gesture, and putting text on the clipboard from a
        CLICK is the same unasked-for write that :meth:`_copy_drag` exists to
        refuse.
        """
        if event.chain < 2:
            # A single click is a caret move, which the base class's mouse-down
            # has already done. Nothing to widen.
            #
            # But a NEAR-MISS PAIR arrives here as two chain-1 clicks, and it is
            # the same user making the same gesture. Textual's chain needs an
            # EXACT cell match as well as its time window (`App._on_event`
            # compares `_click_chain_last_offset`), so a fast double-click that
            # drifts ONE COLUMN is two singles: no range, then Ctrl+C, then the
            # draft is gone (design round 2, D2-1). The jittery clicker and the
            # slow clicker are the same person, and widening only the time
            # window bought them half the protection.
            #
            # So a second click that lands within the chain WINDOW but off by a
            # few cells still counts as a barren multi-click for the purpose of
            # the next Ctrl+C. It deliberately does NOT select — guessing a
            # range from a gesture Textual scored as two singles would paint a
            # highlight the user did not ask for. It only declines to let the
            # next press clear the draft.
            now = time.monotonic()
            previous = self._single_click_at
            self._single_click_at = (now, event.screen_offset)
            if previous is not None:
                elapsed = now - previous[0]
                # ABSOLUTE distance on BOTH axes. `Offset.clamped` restricts x
                # and y to values above zero rather than taking a magnitude, so
                # every negative component read as ZERO drift and a second click
                # ANY distance to the left — or on an earlier row — landed
                # inside the band and armed the claim (agent review round 3,
                # R3-2). The stated bound is a radius around the first click,
                # and a radius has no sign; measured end to end, `dx=-6` and
                # `dy=-3` both armed while their positive twins correctly did
                # not.
                offset = event.screen_offset - previous[1]
                drift = max(abs(offset.x), abs(offset.y))
                if elapsed <= _NEAR_MISS_WINDOW_S and drift <= _NEAR_MISS_CELLS:
                    self._barren_click_at = now
            return
        # A real chain supersedes the near-miss bookkeeping.
        self._single_click_at = None
        row, column = self.get_target_document_location(event)
        try:
            line = self.document[row]
        except IndexError:  # pragma: no cover - the resolver clamps to a real row
            # `get_target_document_location` clamps BOTH coordinates through
            # `wrapped_document.offset_to_location`, so a click below the last
            # line resolves to the last line rather than raising (measured: a
            # click 40 rows below a one-line document answers `(0, 3)`). Kept
            # as a guard because that clamp is Textual's promise and not this
            # widget's — the earlier comment here claimed instead that a click
            # always lands on a real row, which is not what makes this safe
            # (agent review round 1, R1-4).
            return
        # CLAMPED ONCE, BEFORE THE GATE, so the marker predicate and the word
        # span ask about the SAME column. The composer is wider than its text,
        # so a click to the right of a line resolves to a column PAST its last
        # character. `_word_span` clamps internally and `_marker_span` does not,
        # and that disagreement reintroduced R1-1's exact data loss: on
        # `look at [Image #1, 1568x200]` the gate answered `None` for raw column
        # 28/33/68 while the word path clamped straight back INTO the marker and
        # took the closing `]` as its own punctuation span. Typing over that
        # bracket corrupts the token, `resolve_markers` drops it, and the image
        # is silently not sent — reachable from a bare paste with no editing at
        # all (agent review round 2, R2-1).
        #
        # The clamp is the word path's own rule (`min(column, len(line) - 1)`),
        # lifted here so one column feeds both branches rather than each
        # deciding separately where the line ends. `max(..., 0)` keeps an empty
        # line at column 0, which is the row `_line_break_span` answers.
        column = min(column, max(len(line) - 1, 0))
        if not line:
            self.selection = self._line_break_span(row)
        elif event.chain == 2:
            # Computed INSIDE the chain-2 branch: chain 3 takes the whole line
            # and the blank row takes its break, so neither can use a marker
            # span, and evaluating one for them read as though they consulted it
            # (agent review round 2, R2-6).
            marker = self._marker_span(row, column, before=False)
            if marker is not None:
                start, end = marker
            else:
                # Not ON a marker, but a word span may still RUN INTO one: the
                # bracket and the space beside it are both non-word characters,
                # so `_word_pattern` merges them into a span that eats a
                # marker's edge. The edges go in as barriers so the span stops
                # at the token instead of straddling it (R2-1).
                start, end = self._word_span(line, column, self._marker_edges(row))
            self.selection = Selection((row, start), (row, end))
        else:
            self.select_line(row)
        # Record that THIS range came from the click chain, so the Ctrl+C rung
        # can tell a reflexive selection from a deliberate one (R1-2). Written
        # after the assignment because `watch_selection` clears it on every
        # change — including the one just made.
        self._click_selection = self.selection
        # A multi-click that produced NO RANGE is a BARREN gesture, and the next
        # Ctrl+C must not take the interrupt rung. See `barren_multi_click`.
        self._barren_click_at = (
            None if self.selection.start != self.selection.end else time.monotonic()
        )
        # Consumed so the base class's screen-selection path never runs; see the
        # docstring on why its result is inert for a TextArea and actively
        # harmful to keep.
        event.stop()
        event.prevent_default()

    def _line_break_span(self, row: int) -> Selection:
        """A LIVE range for a multi-click on an empty row.

        An empty row has no word and no line content, so both chains previously
        left the selection collapsed. That is the reported defect in miniature:
        a deliberate selection gesture answered with a frame byte-identical to
        the one before it, after which the user presses Ctrl+C, finds no range,
        and the press falls through to the rung that CLEARS THE DRAFT (design
        round 1, D2). The blank line between two paragraphs is the commonest
        shape of a real prompt, so this is reachable by ordinary use.

        The range taken is the row's own LINE BREAK — ``(row, 0)`` to
        ``(row + 1, 0)`` — which is the honest answer to "select this line":
        the only character the line has is the newline that ends it, so a copy
        yields ``\\n`` and a backspace deletes the blank line. That keeps the
        gesture's meaning (a range over what was pointed at) and keeps D17's
        ladder intact for the case D17 is about — a SINGLE click still leaves
        no range, so Ctrl+C still interrupts and still clears the draft.

        The LAST row is the exception and must stay collapsed: there is no
        following row to reach, so a range there would have to run backwards
        into the previous line and take a character the user did not point at.
        That also keeps the empty composer correct — one empty row, no break to
        take, nothing selected, which design round 1 (D7) verified as good and
        which this must not regress.
        """
        if row + 1 >= self.document.line_count:
            return Selection((row, 0), (row, 0))
        return Selection((row, 0), (row + 1, 0))

    def _word_span(self, line: str, column: int, barriers: Iterable[int] = ()) -> tuple[int, int]:
        """The word around ``column``, as ``(start, end)`` columns of ``line``.

        Boundaries come from ``TextArea``'s own ``_word_pattern`` so a
        double-click selects exactly what ctrl+left/ctrl+right treat as a word;
        defining "word" a second time here is how the two would drift.

        ``barriers`` are extra columns a span may not CROSS — the edges of the
        app's own attachment markers. **They are expected to be TOKEN
        BOUNDARIES: a barrier landing inside a word splits it**, so
        ``barriers=[12]`` on ``look at [Image #1, …]`` yields ``'Ima'`` rather
        than ``'Image'``. That is correct for marker edges, which never fall
        mid-word, and it is the precondition a future caller has to meet —
        passing, say, syntax-highlight offsets would return half words rather
        than misbehave visibly (agent review round 3, R3-5). Out-of-range,
        negative, unsorted and duplicated values are filtered and degrade to the
        ordinary word span.

        ``_word_pattern`` sees a line as
        characters, so it happily runs one span across a marker edge: ``]`` and
        the space after it are both non-word characters, so a bare paste's
        ``[Image #1, 1568x200] `` gave the trailing space the span ``'] '``,
        taking the closing bracket of an ATOMIC token with it. Typing over that
        corrupts the marker, :func:`resolve_markers` drops it, and the image is
        silently not sent — R1-1's data loss reached from the other side of the
        token (agent review round 2, R2-1). The same run at the opening edge
        gave ``' ['``.

        Passing the edges as barriers keeps ONE definition of "word" rather than
        adding a second: the boundaries are still ``_word_pattern``'s, with the
        marker's own edges added to them. That is what atomicity already means
        everywhere else in this widget — a marker is a single object, so a span
        either takes it whole (the gate above does that) or does not touch it.

        A click on whitespace selects the whitespace run rather than jumping to
        a neighbouring word: the user pointed at a gap, and silently selecting
        the word to its left would take text they did not point at. Clamped to
        the line so a click past the last character (the composer is wider than
        its text) selects the final word rather than an empty range at the end.

        Two consequences of deferring to ``_word_pattern`` are known and
        ACCEPTED, both recorded in design round 1 rather than demanded:

        * a punctuation run is its own span, so ``run the thing. then`` takes
          ``". "`` including the trailing space, and ``don't``/``well-known``
          split at the apostrophe and the hyphen where macOS and browsers would
          take the whole word (D5). Fixing that means a SECOND definition of
          "word" living beside ctrl+arrow's, and the two drifting apart is a
          worse defect than the one it cures: the boundary a user learns from
          navigating is the boundary they then expect from a double-click.
        * a click in a gap yields one space and a truthful ``copied 1
          character`` receipt (D6). It follows from the whitespace rule above
          and is the honest answer to where the pointer was.

        The vertical analogue of the clamp is NOT a defect here: the composer
        auto-sizes to its content (`height: auto`, capped at 8 rows), so it
        never owns a row below its last line and a click cannot land in empty
        space under a short draft. Measured on one-, two- and thirty-line
        drafts: spare rows are always zero (agent review round 1, R1-3).
        """
        if not line:
            return (0, 0)
        column = min(column, len(line) - 1)
        # Boundaries are the ZERO-WIDTH positions between a word and a non-word
        # character, which is what `_word_pattern` matches; bracketing them with
        # the line's own ends turns them into spans. Marker edges join them as
        # boundaries of the same kind, deduplicated and ordered so the pairwise
        # walk below still sees ascending, non-overlapping spans.
        bounds = sorted(
            {
                0,
                len(line),
                *(m.start() for m in self._word_pattern.finditer(line)),
                *(edge for edge in barriers if 0 < edge < len(line)),
            }
        )
        for start, end in zip(bounds, bounds[1:]):
            if start <= column < end:
                return (start, end)
        return (bounds[-2], bounds[-1])  # pragma: no cover - column is clamped above

    def _copy_drag(self) -> None:
        """A composer drag never copies. Kept as a named no-op so the tests
        that used to drive this path still have a method to name, and so a
        future reader looking for the old release-copies rule finds the
        reason it is gone rather than a silent absence.

        The release-copies rule was imported from the transcript, where it is
        right: a highlight over an answer is read-only text being taken, and no
        key can carry it (below). In the composer the same gesture is usually
        the first half of an EDIT — drag a phrase to retype it, drag a word to
        delete it — so a copy on release clobbered the user's clipboard with
        text they were about to throw away. Reported: "when you highlight in
        the composer it automatically copies … often you're just highlighting
        to select and potentially cut/delete a part, the copy can end up
        clearing something you have in the clipboard." So the release copies
        NOTHING: a composer highlight is selection, not copy. The copy gesture
        is explicit — highlight, then Ctrl+C — see :meth:`action_copy`.

        Why no other key can substitute, and therefore why the transcript's
        release-copies rule exists there at all:

        * **The release does not reach the app.** ``OperatorApp.on_text_selected``
          copies ``Screen.get_selected_text()``, but a ``TextArea`` never
          contributes to a screen selection. ``TextArea._watch_selection`` calls
          ``app.clear_selection()`` on every caret move, and the mouse-down that
          begins a composer drag moves the caret — so ``Screen.selections`` is
          wiped on the first event of the gesture and stays empty for the rest
          of it. The base class also captures the mouse on press, so ``Screen``'s
          own select machinery is bypassed and ``_select_state`` never leaves
          ``None``.

        * **No key can rescue it on its own.** ``TextArea`` binds
          ``ctrl+c,super+c`` to ``action_copy``, and neither binding is what
          runs here: :meth:`_on_key` consumes BOTH chords first, Ctrl+C
          because it is also this app's interrupt and Cmd+C so the two keys
          share one route. That is deliberate — the interrupt cannot become
          conditional on a live highlight, and a copy chord that skipped
          ``_on_key`` skipped the click-chain collapse with it.
          :meth:`_on_key` therefore routes the press to :meth:`action_copy`
          itself when a real range is live, which is the one copy sequence the
          composer has.

          Whether cmd+C ARRIVES at all is the terminal's decision, not this
          widget's: a kitty-protocol terminal forwards it as ``super+c``
          (Ghostty measured; kitty, WezTerm, foot, Alacritty and contour
          reported), and Terminal.app consumes it and delivers zero bytes
          (measured). Ctrl+C is the chord that works on both, which is why it is
          the one the UI advertises. An earlier version of this note said cmd+C
          never arrives anywhere; that was measured only against Terminal.app.
          See ``docs/evidence/cmd-chords/MEASURED.md``.

        An earlier version of this method copied on an ARMED release
        (``copy_on_release``, set by an explicit copy so the next drag
        matched the transcript's). That was a hidden mode whose lifetime
        could not be stated correctly: the arm outlived the highlight that
        authorised it (review round 1, F1) and nothing on screen showed it
        was on (design round 1, D2). Dropped rather than patched — a
        composer copy is always the explicit press, never a drag.
        """
        return

    @property
    def copy_in_flight(self) -> bool:
        """Is a copy gesture still in progress?

        THE predicate the app's Ctrl+C rung asks, named once here rather than
        duck-typed from outside. It was previously two `getattr` probes into
        this class's privates, which a rename would have degraded silently to
        "no copy in flight" — i.e. to always clearing the draft — with no test
        failing (R17 MINOR-2). A property breaks loudly instead, and gives the
        question a name that says what it means.

        ONE moment, not two. This used to also test a `_copy_gesture` flag
        covering the window after a release in which the copied highlight was
        still on screen — the release-copies rule the composer no longer has.
        Dropping that rule (see :meth:`_copy_drag`) removed the only place the
        flag was ever set, so it sat permanently False and this predicate had
        quietly reduced to `_selecting` alone. It is spelled that way now: a
        term that can never be true is not protection, it is a reader being
        told the key is deferred through a window that does not exist.

        The explicit press needs no window of its own. `action_copy` documents
        why the press deliberately claims no gesture flag: a highlight outlives
        the press that copied it, so deferring the NEXT Ctrl+C for as long as
        the highlight happens to remain is D17/D20's lost draft. A live range
        makes the next press a copy on its own merits, and collapsing the caret
        hands the key back to the draft and interrupt rungs.
        """
        return self._selecting

    @property
    def barren_multi_click(self) -> bool:
        """Did a multi-click JUST happen and produce no range?

        The predicate the app's Ctrl+C rung asks before clearing the draft,
        named here for the same reason :attr:`copy_in_flight` is: the app must
        not reach into this widget's privates and degrade silently to "no" — the
        answer that costs a draft — if a field is ever renamed.

        It covers the two remaining paths to the sentence this whole change
        exists to eliminate, "my draft disappeared" (design round 2):

        * **D2** — the blank LAST row. :meth:`_line_break_span` must stay
          collapsed there (there is no following row to reach, and widening
          backwards would take a character the user did not point at, which is
          also what keeps the empty composer correct — D7). But shift+enter is
          this composer's newline, so a user starting a second paragraph SITS on
          a blank last row while they think. Double-clicking there painted a
          byte-identical frame and the Ctrl+C that followed cleared the draft.
        * **D2-1** — the near-miss pair. See :meth:`_on_click`.

        Deliberately NOT "is some selection live". That is D17's lost-draft bug:
        a selection is STATE that persists until the caret moves, so a highlight
        made minutes ago diverted the interrupt, armed nothing, and the second
        reflexive tap exited the app with the draft never filed. This is a
        bounded, recent, GESTURE-scoped fact instead — it expires on its own
        after :data:`BARREN_CLICK_WINDOW_S`, so the exit ladder is always at
        most one stale window away and never permanently unreachable.

        It suppresses exactly ONE press. The claim is retired by the rung that
        reads it, so a user who genuinely wants to interrupt presses again and
        gets the ordinary ladder.

        THREE BOUNDS, and the property only holds with all three (agent review
        round 3, which found one defect per missing bound):

        * **Armed narrowly.** The near-miss branch measures an absolute radius
          on both axes; `Offset.clamped` made it one-sided, so any leftward or
          upward drift armed it from any distance (R3-2).
        * **Read narrowly.** The app's rung takes it only when there is a draft
          to protect. On an empty composer it protected nothing and swallowed a
          genuine interrupt, chainably (R3-1).
        * **Retired eagerly.** :meth:`retire_barren_click` drops it at every
          seam that ends the gesture — an edit, a whole-buffer replacement, a
          submit, a blur, a turn starting — rather than waiting for the window.
          The window bounds how long the claim can be wrong; it does not stop it
          being wrong (R3-3, and R4-1 for the replacement seam).
        """
        at = self._barren_click_at
        return at is not None and (time.monotonic() - at) < BARREN_CLICK_WINDOW_S

    def retire_barren_click(self) -> None:
        """Spend the barren claim, so it suppresses one press and no more.

        Separate from reading it because the rung that declines to clear the
        draft is also the moment the gesture is over: leaving the claim up would
        make a SECOND press a no-op too, and two silent presses is the shape of
        an unreachable exit ladder.

        ALSO CALLED FROM EVERY SEAM THAT ENDS THE GESTURE, not only from the
        rung that spends it. The claim answers "did a multi-click JUST happen
        and produce nothing?", and the window alone does not make that true — it
        only bounds how long it can be wrong for. A user who clicked, TYPED,
        submitted and then reached for Ctrl+C to stop the turn they had just
        started was still inside the window and lost the interrupt (agent review
        round 3, R3-3).

        So it retires wherever the gesture provably ended: a document edit (the
        hand is on the keyboard, the click is over), a whole-buffer replacement
        (:meth:`load_text` — the funnel ``edit()`` does NOT run for, so history
        recall and a compaction hand-back reach it and nothing else, R4-1), a
        submit (the composer it described has been emptied and a turn has
        started), a blur, and a turn starting under it. Each of those makes the
        next Ctrl+C mean something the click cannot speak for.
        """
        self._barren_click_at = None
        # The near-miss bookkeeping is half of the same claim: leaving the first
        # click's timestamp behind lets a later, unrelated click pair with it and
        # re-arm from a gesture the user has already moved on from.
        self._single_click_at = None

    def action_copy(self) -> None:
        """Copy the live range. THE composer's copy gesture.

        The composer cannot rely on Textual's binding reaching this method on
        its own: Ctrl+C is the app's interrupt (see :meth:`_copy_drag`), and
        the inherited ``ctrl+c,super+c`` binding reaches this action WITHOUT
        passing any :meth:`_on_key` branch, so the click-chain collapse is
        skipped. (`_on_key` runs first and a binding fires only on the keys it
        does not consume — see the BINDINGS table for the measurement. The
        earlier wording here said the binding "bypasses" `_on_key`, which
        inverts the rule; code round 2, F6.) So :meth:`_on_key` routes both
        copy chords here directly. This override exists so
        that path — and any other caller of the ``copy`` action — writes the
        clipboard through the SAME message a transcript copy uses, rather than
        ``super().action_copy()``: Textual's base writes silently, and this
        app's rule is that a copy says so. One clipboard write and one receipt
        for every gesture, or the toast becomes evidence about which key
        carried it.

        No gesture claim is raised here, and that is deliberate rather than an
        omission. A press is over the instant it lands, but the highlight it
        copied outlives it — that range sits there until the caret moves — so a
        claim armed by the press would defer the NEXT Ctrl+C for as long as the
        stale highlight happened to remain: the user presses on a minutes-old
        range expecting the draft rung and gets a re-copy instead, with the exit
        ladder's second tap a lost draft away (D17/D20). A flag for that window
        did once exist (``_copy_gesture``) and was deleted once the composer
        stopped copying on release, because nothing set it any more. The receipt
        flag IS set — the toast it drives is a claim about the clipboard, and
        editing the copied text falsifies it (D3).

        A live range on a subsequent press copies AGAIN rather than
        interrupting: that is the explicit-copy rule itself, not a leftover
        deferral. Collapsing the caret (an arrow, a click) is what hands the
        key back to the draft/interrupt rungs.
        """
        text = self.selected_text
        if not text:
            raise SkipAction()
        self._copied = True
        self.post_message(EditorCopied(text))

    @property
    def resting_placeholder(self) -> str:
        """The placeholder for a composer in no special mode.

        ONE answer now: :data:`DEFAULT_PLACEHOLDER`. This used to choose
        between that and a variant naming the paste key, retiring the hint once
        the user had pasted. The hint is gone — the native ``Cmd+V`` works on
        every terminal that forwards it, so a Mac user reaches for the gesture
        they already know and it simply works, and permanent composer real
        estate is too expensive for a key that no longer needs teaching.
        Terminal.app still cannot deliver the chord and ``ctrl+v`` remains the
        fallback there; ``/help`` documents both, which is the right home for a
        conditional statement.

        Kept as a PROPERTY rather than inlined at its four call sites: the
        modes that own the composer's voice (bang-mode, the aside, read-only,
        the subagent page hand-back) each need to ask "what does a resting
        composer say?" on the way out, and one authority is what stops them
        drifting apart if that answer ever gains a second case again.
        """
        return default_placeholder()

    def watch_selection(self, selection: Selection) -> None:
        """Retire the CLICK-CHAIN claim when the highlight it describes changes.

        ``_copied`` is edit-scoped and deliberately survives this seam: `edit`
        and `load_text` clear it, because the receipt on screen is a claim about
        text the user can still see, and moving the caret is not the user
        editing that text. Posting ``EditorCopyStale`` here would take down a
        toast that is still perfectly true (design round 1, D3; R18-1).

        This seam used to also retire a ``_copy_gesture`` flag standing for "a
        hand is still completing a copy", which covered the window between a
        release-copy and its highlight leaving the screen. The composer has no
        release-copy any more (see :meth:`_copy_drag`), so nothing set that flag
        and nothing here could retire it; it and its ``_copied_selection``
        companion are gone rather than left as a lifetime rule with no subject.
        The explicit press needs no such window — see :attr:`copy_in_flight`.
        """
        super_watch = getattr(super(), "watch_selection", None)
        if super_watch is not None:
            super_watch(selection)
        # The click-chain claim has the same lifetime for the same reason: it
        # describes ONE highlight, so it ends the moment that stops being the
        # highlight on screen. A bare flag would outlive its subject and hand
        # the exit ladder a range the user made some other way (R1-2).
        # Spelled as an explicit `!=`: `not in (None, selection)` reads as a
        # set-membership test on a field whose whole point is the identity of
        # ONE specific range (agent review round 2, R2-4).
        claim = getattr(self, "_click_selection", None)
        if claim is not None and claim != selection:
            self._click_selection = None
        # THE CARET LEAVING A MASKED SPAN ENDS THE CAPTURE, and the question is
        # asked HERE — at the reactive that every caret move funnels through —
        # rather than on the caret KEYS. Key-level checks covered only the keys
        # they enumerated: `move_cursor` from a completion, a mouse click, a
        # selection set by the app and `ctrl+u`-style edits all moved the caret
        # without pressing one, leaving the capture open with its span no longer
        # under the caret. The next typed character was then appended to the
        # secret while its mask cell was inserted somewhere else entirely, and
        # the mint spliced a range that did not match what was on screen.
        #
        # The span is contiguous and ends at `_credential_typing + len(typed)`,
        # so "still inside" is a position test: anywhere from the start of the
        # secret to its end is fine (the operator may be mid-word), anything
        # outside is a departure. Abandoned, never cancelled — a caret move is
        # not a request for the plaintext back, so the value is dropped rather
        # than written into the buffer behind them.
        start = getattr(self, "_credential_typing", None)
        if start is not None:
            end = start + len(self._credential_typed)
            caret = self._offset_at(*selection.end)
            if not start <= caret <= end:
                self._abandon_credential_typing("moved")
        elif getattr(self, "_credential_arm", None) is not None:
            # AND THE CARET RETURNING RE-OPENS IT. The pair makes the masked
            # span POSITIONAL — it is open exactly while the caret is in it —
            # which is the only rule that behaves the same however the caret
            # got there. Without the reopen, leaving and coming back left an
            # armed token whose next typed character landed in PLAINTEXT: the
            # capture only ever opened on the edit that inserted the space, and
            # that space had already been typed.
            #
            # Cheap and safe to ask on every caret move: `_open_credential_typing`
            # re-derives from the buffer and refuses unless the caret is exactly
            # at the end of the armed token's trailing space, so a caret parked
            # anywhere else is a no-op.
            self._open_credential_typing()
        # A caret move changes the ghost's answer: it renders AT the caret, so
        # one set while the caret sat at the end of `/mcp login` renders
        # mid-word once the caret moves back into it (`/mcp loGHOSTgin notion`,
        # reproduced) — gate 1 is what refuses that, and this is where the
        # question gets re-asked.
        #
        # RE-DERIVED, not merely cleared. Clearing was cheaper but made two
        # routes to the same caret position disagree: `left` then `right`
        # restored the preview (``action_cursor_right`` re-derives in its
        # `finally`) while `left` then `end` left it blank, with the same caret
        # and the same open list (review round 1, U5). Asking the gates is the
        # only answer that cannot depend on which key got you here.
        #
        # `getattr` for the same reason as above — a reactive watcher can fire
        # during base-class construction, before this subclass's attributes
        # exist, and `_ghost_completion` reads several of them.
        #
        # Re-derive the PICKER here, not just the ghost — but ONLY when the
        # caret has crossed a parse PHASE. `_on_key` syncs BEFORE the
        # caret-moving binding runs, so a round trip of `home` then `end`
        # used to close an ARGUMENT list at the start of the line and never
        # ask again once the caret was back in the argument (#393). Asking
        # at the settled caret is the reopen path that cannot depend on
        # which key got you here.
        #
        # Unconditional `_sync_picker` here is the wrong answer: that helper
        # re-opens a list whose query still matches, so an Esc-dismissed
        # model/command list came back on the next caret move (`shift+up`
        # in the model picker, CI 3.12/3.13). The phase check is what
        # keeps a dismissal a dismissal: `home` on `/mcp ` leaves the
        # argument, `end` re-enters it, and a motion that stays inside
        # the same phase (or outside every list) is a no-op for the
        # picker. Skipped while `_set_text_and_caret` is parking the caret
        # so that helper's one-sync-at-the-final-position contract (D5)
        # holds.
        if hasattr(self, "_picker") and not getattr(self, "_suspend_picker_sync", False):
            self._sync_picker_if_phase_changed()

    # -- paste ----------------------------------------------------------------
    async def _on_paste(self, event: events.Paste) -> None:
        """Attach a pasted image, from a path OR from the system clipboard.

        Textual's ``Paste`` carries TEXT only — there is no binary channel at
        the terminal, so an image never arrives as bytes here. There are two
        ways it can still reach the composer, and both are handled:

        **A path in the text.** A drag-and-drop lands this way on every
        terminal, and a clipboard image lands this way in **cmux**, which
        watches the pasteboard, writes
        ``$TMPDIR/clipboard-<stamp>-<hash>.png`` and bracket-pastes that
        filename. That is the branch this widget shipped with, and it is why
        the gap below stayed invisible: cmux is where this code was developed,
        so ``Cmd+V`` on a screenshot appeared to work everywhere.

        **An EMPTY paste.** Kept as belt and braces, NOT as the fix it was
        once claimed to be. The original reasoning here — that a textless
        pasteboard makes the terminal send a bare ``ESC[200~ ESC[201~``, which
        Textual's ``XTermParser`` turns into ``Paste(text='')`` — is false
        about the terminal, and the parser half of it is true but irrelevant.
        MEASURED with a raw-mode PTY probe: with a PNG on the pasteboard,
        Terminal.app delivers **zero bytes** on ``Cmd+V`` and beeps, and a
        kitty-protocol terminal forwards the chord as ``super+v`` rather than
        as a paste. Either way there is no ``Paste`` event, so this branch
        never ran on the emulators it was written for and issue #372 stayed
        open. The reachable routes are ``Ctrl+V`` and ``Cmd+V`` ->
        :meth:`action_system_paste`; see this class's ``BINDINGS`` and
        :mod:`local_operator.clipboard` for the byte table.

        This branch survives because a host that DOES synthesise an empty paste
        (a multiplexer, a helper bracketing an empty selection) still reaches
        the clipboard through it, it costs nothing when nothing sends one, and
        deleting it would drop a working route on the strength of two
        emulators' behaviour — the exact single-environment reasoning that
        caused the original bug. Finder's ``Cmd+C`` is handled on both routes
        alike: it puts a ``public.file-url`` flavor on the pasteboard and is
        routed back into the path branch.

        Anything that is not a readable image path is left alone: this returns
        without touching the event, and ``TextArea._on_paste`` inserts it as
        usual.

        NOTE the dispatch rule, which is not obvious and cost a real bug here.
        Textual calls EVERY ``_on_paste`` up the MRO, so the base handler runs
        on its own — ``await super()._on_paste(event)`` does not delegate to
        it, it runs it a second time, and an ordinary text paste came out
        duplicated. Suppressing the base is ``prevent_default``; letting it run
        is doing nothing.

        The ``await`` below is safe against that rule even though it lands
        BEFORE ``prevent_default``. ``MessagePump._get_dispatch_methods`` is a
        generator that re-checks ``_no_default_action`` at the top of each MRO
        step, and the pump fully awaits one handler before resuming it, so the
        base handler cannot start while this one is suspended. The same
        sequencing is why two fast pastes cannot interleave: the pump dispatches
        one message at a time, so marker issuance stays in paste order.

        THE CREDENTIAL GATE COMES FIRST, ahead of every branch below including
        the whitespace one. It is a MODE question ("did the operator just type
        ``/credential`` here?"), not a question about the payload, and the size
        thresholds the other branches ask cannot answer it: a one-line API key
        is nowhere near ``COLLAPSE_ROWS``/``MIN_PASTE_ROWS``, so asking the
        size question first would insert the secret into the buffer verbatim
        and the redaction would never happen at all.

        No :class:`EditorPasteAttached` or :class:`EditorPasteEmpty` is posted
        on this route. Those toasts describe IMAGE attachment ("attached" /
        "nothing on the clipboard to attach"), and a credential capture is
        neither; the receipt the operator needs is the marker itself, which is
        already in the buffer where they are looking.
        """
        arm = self._credential_arm
        if arm is not None:
            if self._credential_typing is not None and self._credential_typed:
                # PASTING INTO A SPAN THE OPERATOR HAS ALREADY TYPED INTO appends
                # to the secret rather than minting beside it. Typing a prefix
                # and pasting the rest is an ordinary way to enter a key that is
                # partly memorised, and two chips would split one credential into
                # two values the model cannot recombine. Masked through the same
                # path as typing, so the pasted characters never enter the
                # document either.
                #
                # Scoped to a NON-EMPTY typed value on purpose. The opening space
                # now starts a capture immediately, so a plain `/credential ` +
                # paste — the gesture that shipped in v0.53.0 and the one most
                # operators have in their fingers — arrives here with an OPEN but
                # EMPTY span. That must still mint instantly in place, so it
                # falls through to `_capture_credential` below exactly as it did
                # before this mode existed. Appending there instead would have
                # left the paste masked and unchipped until a further Enter,
                # which is a regression of the paste path dressed up as
                # consistency.
                pasted = event.text
                if pasted:
                    event.prevent_default()
                    event.stop()
                    for char in pasted:
                        self._type_credential_char(char)
                    return
            if self._credential_typing is not None:
                # An empty open span is closed before the paste mints, so the
                # capture state cannot outlive the chip that supersedes it and
                # leave the composer masking keystrokes after a visible receipt.
                self._close_credential_typing()
            captured = self._capture_credential(event.text)
            if captured is not None:
                event.prevent_default()
                event.stop()
                # The arming token is selected and REPLACED by the marker, so
                # one edit does both halves of the gesture: the command word
                # disappears and the receipt takes its place, leaving the caret
                # past the trailing space ready for the description. Going
                # through `replace` (not `_replace_selection`) keeps this a
                # single undoable edit rather than a delete the operator could
                # undo into a buffer holding the secret — which the buffer never
                # held in the first place.
                start, end = arm
                self.replace(
                    captured,
                    self._offset_to_location(start),
                    self._offset_to_location(end),
                    maintain_selection_offset=False,
                )
                self.move_cursor(self._offset_to_location(start + len(captured)))
                return
            # Empty/whitespace-only while armed: fall through, so the operator
            # gets the characters they actually copied rather than a
            # zero-length credential. See :meth:`_capture_credential`.
            #
            # Falling through is still the right DECISION, but it used to be a
            # SILENT one: the operator who fumbled the copy (took the trailing
            # selection, not the token) saw a frame that was neither "captured"
            # nor "failed", and nothing said the arm had survived (design round
            # 1, D3). Posted before the fall-through so the notice describes the
            # gesture they made rather than the whitespace that lands.
            self.post_message(EditorPasteEmpty(reason="credential-blank"))
        if not event.text.strip():
            # A payload with no text in it is the clipboard-image signal. The
            # clipboard is consulted, but the event is consumed ONLY if that
            # produced an attachment — the same shape the path branch below
            # uses, and the correction from review round 1 (F1/D1).
            #
            # Consuming unconditionally was a real regression on a gesture that
            # has nothing to do with images: an indent, a tab or a blank line
            # copied and pasted into the composer is ordinary in a multi-line
            # prompt, it worked before this feature existed, and it silently
            # vanished with a toast about images the user was not pasting. The
            # code cannot tell a terminal-synthesised `""` from user-authored
            # whitespace by inspecting the payload, so it stops trying: falling
            # through inserts whitespace the user did have on their clipboard,
            # and for the genuinely empty payload inserting `""` is a no-op
            # nobody can see.
            if event.text:
                # WHITESPACE THE USER COPIED. It reaches this branch because
                # the payload has no text in it, but it is not the terminal's
                # empty-paste signal, and the clipboard is not consulted at
                # all: whatever an image read found, the user asked for these
                # characters on this keypress and trading them for a marker
                # they did not request is the round-1 D1 defect at one tenth
                # the reach (round 2, D9 — reproduced here before fixing:
                # pasting an indent with a PNG on the pasteboard replaced the
                # indent with `[Image #1, 1568x200]`).
                #
                # Skipping the read also makes an ordinary indent paste cost
                # nothing again, rather than paying a clipboard round trip an
                # editing gesture never needed (round 2, U7).
                #
                # It still gets the SIZE question asked of it, though, because
                # this guard tests emptiness and the collapse is about how much
                # room the payload takes. Forty blank lines strip to nothing
                # exactly like a one-tab indent does, so returning here put a
                # 41-row payload into an eight-row field and scrolled the
                # user's question off the top - verbatim the legibility defect
                # this feature exists to fix, reached through the one shape of
                # it that never asks (QA round 1, DEFECT-1).
                #
                # The predicate is the discriminator the payload text cannot
                # be: an indent, a tab or a blank line is one row and falls
                # through to Textual untouched, while only a payload that
                # actually swamps the field is chipped. D9 is preserved by
                # being small, not by being whitespace.
                collapsed = self._collapse_paste(event.text)
                if collapsed is None:
                    return
                event.prevent_default()
                event.stop()
                self._replace_selection(collapsed)
                return
            attached = await self._attach_clipboard_image()
            if attached is None:
                return
            event.prevent_default()
            event.stop()
            self._replace_selection(attached)
            return
        attached = await self._attach_pasted_images(event.text)
        if attached is None:
            # Not an image paste. It may still be a LARGE one, which the
            # composer collapses to a marker for the same reason it collapses
            # an image: eight rows of anonymous payload is not a draft the user
            # can check before pressing Enter.
            collapsed = self._collapse_paste(event.text)
            if collapsed is None:
                return
            event.prevent_default()
            event.stop()
            self._replace_selection(collapsed)
            return
        event.prevent_default()
        event.stop()
        # Posted from the PATH branch too, not just the clipboard one. A held
        # notice is falsified by an image arriving, whichever route delivered
        # it — and this is the route the notice's own advice sends the user
        # down ("paste a file path instead"), so without this the card that
        # gave the instruction reappears to deny it worked (round 2, D8/D3).
        self.post_message(EditorPasteAttached())
        self._replace_selection(attached)

    async def _attach_clipboard_image(self, *, allow_text: bool = False) -> str | None:
        """Read the clipboard and attach (or insert) whatever is on it.

        Shared by both callers: the empty-paste branch above, and
        :meth:`action_system_paste`, which is the one that actually fires
        outside cmux. ONE implementation deliberately — the two routes must
        produce byte for byte the same marker, the same bounds and the same
        notices, and the original bug was precisely a second route behaving
        differently from the one that got tested.

        Shapes, tried in the order they are likely. IMAGE BYTES first, the
        reported case — a screenshot on the pasteboard. Then FILE URLS, which
        is Finder's ``Cmd+C``, routed into :meth:`_attach_pasted_images` so a
        copied file behaves exactly like the same file dragged in, down to the
        all-or-nothing rule for a multi-file selection.

        ``allow_text`` is what separates the two callers, and the difference is
        not cosmetic. The empty-paste branch is reached only for a payload the
        TERMINAL sent, so inserting clipboard text there would type characters
        the terminal never delivered. A ``Ctrl+V`` is the user asking for the
        system clipboard by name, and text is the ordinary thing on it —
        declining to insert it would leave the key silently useless in the
        common case, which is the defect Textual's own ``ctrl+v`` already has
        here (it pastes ``App.clipboard``, a buffer nothing outside the app
        writes). Off by default so the narrower caller cannot acquire the
        broader behaviour by accident.

        The read runs in a thread for the same reason the decode does: it
        shells out to ``osascript``/``wl-paste``/``xclip``/PowerShell, and this
        is the keystroke handler. The measured macOS read is ~0.6 s for an 8 MB
        Retina screenshot, which is a visible freeze inline and nothing at all
        off the loop. ``local_operator.clipboard`` bounds the WHOLE read \u2014 both
        shapes, every subprocess \u2014 with one 2 s deadline and never raises, so a
        wedged clipboard daemon costs one pause.

        The read is bounded by :data:`~local_operator.clipboard.
        MAX_CLIPBOARD_READ_BYTES` and NOT by :data:`MAX_ATTACHMENT_BYTES`.
        Those are different budgets and conflating them broke the exact gesture
        this branch exists for (review round 1, U1): a native screenshot on a
        Retina display is 8.4-8.5 MB on the pasteboard and bounds down to
        0.28 MB, so capping the READ at the 4 MB attachment budget threw the
        screenshot away before :func:`~local_operator.imaging.
        bound_image_for_model` \u2014 whose entire job is to make it attachable \u2014
        could run. ``_attach_image_bytes`` remains the authority on what may be
        attached, and applies the attachment cap after the resize.

        Returns ``None`` when nothing was attached, and posts
        :class:`EditorPasteEmpty` on the way out so the app can say so. That
        notice is the other half of the reported bug: before it, a ``Cmd+V``
        that attached nothing was indistinguishable from a broken keyboard. It
        carries the outcomes the app can honestly name \u2014 see
        :class:`EditorPasteEmpty`.

        Every outcome below belongs to a keypress that would otherwise produce
        no visible response at all \u2014 an empty payload the terminal sent, or a
        ``Ctrl+V`` that found nothing to insert \u2014 which is what makes a notice
        right here and noise anywhere else. Whitespace the user copied is
        handled by :meth:`_on_paste` and never reaches this method.
        """
        # ACKNOWLEDGE A SLOW READ. The await below holds this widget's input
        # until the clipboard answers, so a read that outlives
        # `PASTE_READING_NOTICE_DELAY_S` gets a card explaining the pause
        # rather than leaving the composer looking hung (ux round 1, U3).
        #
        # `self.set_timer` and NOT `self.app.set_timer`: the timer has to be
        # set on THIS widget, whose `call_next` queue is still flushed while
        # this action is suspended. The App's is not, and neither is a message
        # posted to this widget. See `PASTE_READING_HOOK` for the measured
        # table and why the obvious simplification reintroduces U3.
        #
        # A timer rather than an unconditional call, because the fast read is
        # the common one and a card that appears and vanishes on every paste is
        # worse than the pause it explains. `set_timer` is stopped in the
        # `finally`, so a read that beats the delay never raises anything.
        notice: Callable[..., object | None] | None = getattr(self.app, PASTE_READING_HOOK, None)
        raised = False
        raised_at = 0.0
        reading_notice = None
        # The owner of the card THIS paste raised, returned by the hook.
        # Carried onto the deferred retirement so a later paste's card
        # cannot be dismissed by this one's timer (D15 / issue #422). Same
        # class as the steer-receipt guard (PR #452): the owning context
        # rides the event, and a mismatch drops the delivery.
        paste_owner: object | None = None

        def _raise_reading_notice(show: Callable[..., object | None]) -> None:
            # Nonlocal rather than a return value: a timer callback's result
            # goes nowhere, and the `finally` below has to know whether there
            # is a card to retire. Retiring one that was never raised would
            # withdraw whatever else happens to hold the shared slot.
            nonlocal raised, raised_at, paste_owner
            raised = True
            raised_at = time.monotonic()
            paste_owner = show(True)

        if notice is not None:
            # `notice` is bound as an argument rather than closed over, so the
            # narrowing this branch establishes survives into the callback.
            reading_notice = self.set_timer(
                PASTE_READING_NOTICE_DELAY_S, partial(_raise_reading_notice, notice)
            )
        try:
            contents = await asyncio.to_thread(read_clipboard)
        finally:
            if reading_notice is not None:
                reading_notice.stop()
            if raised and notice is not None:
                # RETIRED HERE, on every outcome, rather than by each branch
                # below. The text branch posts no `EditorPasteAttached` (it
                # attaches nothing to falsify a failure claim) and so left the
                # progress card sitting over a completed paste for its full 5 s
                # on the most common ctrl+v shape there is (design round 2,
                # D7). A progress card is retired by ANY outcome, not only by
                # outcomes that contradict it, so the retirement belongs on the
                # one path every outcome passes through.
                #
                # Held for `PASTE_READING_NOTICE_MIN_S` from when it was
                # RAISED, so a read that finishes just past the delay does not
                # flash the card for a few milliseconds (D10). Scheduled rather
                # than slept: the paste must land now, and only the card waits.
                #
                # SAFE ONLY BECAUSE THE TWO CARDS HAVE DIFFERENT OWNERS. This
                # retirement is a `Toast.withdraw`, which matches on owner and
                # fires late by construction — after an outcome has already
                # replaced the progress card with its own notice. While they
                # shared an owner it destroyed that notice for reads landing in
                # `[DELAY, DELAY + MIN)`, showing the failure card for 0 ms at a
                # 0.74 s read: a keypress with a visible pause and no response,
                # which is issue #372's own symptom (design round 3, D14).
                #
                # Owner matching is not enough against a LATER card of the
                # SAME owner (D15): a second ctrl+v raises another progress
                # card, and this timer would retire it. The per-paste token
                # the hook returned at raise is what names THIS paste's card;
                # a mismatch is a no-op. `self.set_timer` for the same pump
                # reason as above.
                shown_for = time.monotonic() - raised_at
                owned = paste_owner

                def _retire_this_card(
                    show: Callable[..., object | None] = notice,
                    token: object | None = owned,
                ) -> None:
                    show(False, owner=token)

                if shown_for >= PASTE_READING_NOTICE_MIN_S:
                    _retire_this_card()
                else:
                    self.set_timer(PASTE_READING_NOTICE_MIN_S - shown_for, _retire_this_card)
        if contents.read_failed:
            # FIRST, ahead of every shape below. A read that never happened has
            # no image, no paths and no text, so it would fall through the text
            # branch into the reason block at the bottom and be reported as
            # ``"nothing"`` — telling a user who is holding a screenshot that
            # their clipboard is empty. That is the exact wrong-diagnosis class
            # ``"timeout"`` and ``"too_large"`` were split out to end, and on
            # the incident that produced these two values the user's clipboard
            # did hold a valid image; what was empty was the disk (2026-09-17).
            #
            # Nothing below can be reachable honestly once this is set, which is
            # why this is a guard at the top rather than another ``elif`` at the
            # bottom beside the other reasons: the ordering is the claim, not a
            # detail of which branch happens to win.
            self.post_message(
                EditorPasteEmpty(
                    reason=_CLIPBOARD_READ_FAILURE_REASONS.get(
                        contents.read_failed, DEFAULT_CLIPBOARD_READ_FAILURE_REASON
                    )
                )
            )
            return None
        if contents.image is not None:
            markers = await self._attach_image_bytes([contents.image.data])
            if markers is not None:
                self.post_message(EditorPasteAttached())
                return markers
            # An image WAS on the clipboard and could not be attached: too
            # large even after bounding, an undecodable payload, a
            # decompression bomb. Reported as its own outcome rather than as
            # "no image", because the two lead to different moves — cropping
            # versus copying something (review round 1, D2/U2).
            self.post_message(EditorPasteEmpty(reason="unattachable"))
            return None
        if contents.paths:
            # Rejoins the path branch rather than duplicating it: shell quoting
            # is what `_pasted_paths` exists to undo, and these paths come from
            # an API rather than a terminal, so they are quoted here to keep one
            # parser rather than two.
            markers = await self._attach_pasted_images(
                " ".join(shlex.quote(path) for path in contents.paths)
            )
            if markers is not None:
                self.post_message(EditorPasteAttached())
                return markers
            # A COPIED FILE that would not attach, which is a different failure
            # from an oversized image: the usual causes are a non-image file,
            # an unreadable path, or a mixed multi-file selection hitting the
            # all-or-nothing rule. "Try a smaller one" answers none of them,
            # and neither does "paste its file path" \u2014 the path is exactly what
            # this branch just tried (round 2, D10).
            self.post_message(EditorPasteEmpty(reason="unreadable"))
            return None
        if allow_text and contents.text:
            # Returned as the "attached" string so the caller inserts it the
            # same way it inserts markers: one insertion point for every
            # clipboard shape, rather than a second `insert` call that could
            # drift on selection-replacement semantics.
            #
            # No `EditorPasteAttached` here. That message exists to retire a
            # notice claiming an IMAGE could not be attached, and pasting text
            # does not falsify such a claim \u2014 the image the user was told about
            # is still unattached.
            return contents.text
        if contents.refused_remote:
            reason = "remote"
        elif contents.text_too_large:
            # Checked before "nothing" for the same reason as the timeout: the
            # clipboard was NOT empty, it held text the composer declined, and
            # reporting an empty clipboard sent a user who had copied several
            # megabytes looking for a clipboard problem they did not have
            # (code round 2, F7).
            reason = "too_large"
        elif contents.timed_out:
            # Checked BEFORE "nothing": a read that never finished cannot
            # report what was on the clipboard, and saying it was empty is a
            # claim about a question that was never answered (U3).
            reason = "timeout"
        else:
            reason = "nothing"
        self.post_message(EditorPasteEmpty(reason=reason))
        return None

    async def action_system_paste(self) -> None:
        """``Ctrl+V``: paste what is on the SYSTEM clipboard.

        The reachable half of issue #372, and the reason this action exists
        rather than the composer relying on the terminal's own paste: with an
        image on the pasteboard Terminal.app swallows ``Cmd+V`` and sends the
        app NOTHING at all (measured \u2014 see this class's ``BINDINGS`` for the
        byte table). ``Ctrl+V`` is the paste keystroke every terminal delivers,
        so it is the portable one; ``Cmd+V`` is bound to this same action and
        reaches it on terminals that speak the kitty keyboard protocol, where
        it arrives as ``super+v``. **Do not "simplify" this back onto the paste
        event**; that is the shape that shipped broken.

        It REPLACES ``TextArea.action_paste``, which inserts ``App.clipboard``
        \u2014 Textual's internal buffer, written by this app's own copy gestures
        and by nothing else. On the gesture a user means by ``Ctrl+V`` (copy in
        a browser, paste here) the inherited action inserts nothing whatsoever,
        so reading the system clipboard is strictly more correct for every
        shape, text included.

        The read is threaded and bounded by :meth:`_attach_clipboard_image`,
        and so are the notices, so ``Ctrl+V`` and an empty bracketed paste
        report an unusable clipboard identically.

        ``read_only`` is honoured because the base action honours it: this is a
        keyboard edit, and a read-only composer must not become writable just
        because the key was rebound.

        **A live selection is REPLACED, not inserted into.** "Select the thing
        you want to swap out, then paste over it" is universal text-editing
        behaviour; it is what `Cmd+V` does through ``TextArea._on_paste`` and
        what stock ``TextArea.action_paste`` does. An earlier revision called
        ``insert`` here on the argument that one insertion point for every
        clipboard shape avoids drift on selection-replacement semantics — but
        ``insert`` is the branch that does NOT replace, so that reasoning
        picked the drift instead of avoiding it and shipped a paste that
        corrupts the buffer: selecting `WORD` and pasting `NEW` gave
        `keep WORDNEW keep` against `keep NEW keep` on every other route
        (ux round 1, U2 — reproduced before fixing, both the text and the
        image shape).

        ``_replace_via_keyboard`` is the exact call the base class's own paste
        makes, so this route now shares its semantics rather than approximating
        them: an empty selection degenerates to an insert at the caret, which
        is why one call serves both cases.
        """
        if self.read_only:
            return
        pasted = await self._attach_clipboard_image(allow_text=True)
        if pasted is None:
            # Nothing usable was found. `_attach_clipboard_image` has already
            # posted the notice that says so, and inserting nothing is the
            # honest outcome.
            return
        self._replace_selection(pasted)

    def action_expand_paste(self) -> None:
        """Replace the collapsed paste at the caret with its text.

        The no-setting escape hatch (design §1). A user who wanted THIS paste
        raw - a 40-line function pasted to edit two lines of it - presses one
        key and gets it, where a global toggle would force them to choose once,
        for every future paste, on the evidence of this one.

        Scoped to the marker at the caret through :meth:`_marker_span`, the same
        predicate backspace uses, so "the thing this key acts on" is exactly the
        thing the chip is drawn around. An unscoped "expand everything" would
        act on markers the user cannot see, several screens up.

        The map entry goes with it. Once the text is in the buffer it IS the
        draft: leaving the entry behind would let a later hand-typed
        ``[Paste #N]`` splice the payload in a second time at submit.

        ``SkipAction`` when there is no collapsed paste at the caret, so the key
        keeps walking the chain instead of silently doing nothing - a
        read-only composer and a caret in prose both fall through here.
        """
        if self.read_only or self.selection.start != self.selection.end:
            raise SkipAction()
        row, column = self.selection.end
        # `before=False` then `before=True`: the caret may be standing at the
        # start of the marker, inside it, or just past its end, and a user who
        # can see the chip means the chip whichever edge they are touching.
        span = self._marker_span(row, column, before=False) or self._marker_span(
            row, column, before=True
        )
        if span is None:
            # THE caret this key is reached from, and it was the one position
            # that did not work. `_collapse_paste` returns `<marker> `, so the
            # paste itself parks the caret one column past the marker, on the
            # trailing space - and `_marker_span` asks about the character the
            # caret is touching, which there is a space. The gesture this key
            # exists for is "that collapsed and I did not want it to", pressed
            # by reflex the instant after pasting, so the key did nothing at
            # the only caret it is reached from by reflex (QA round 1,
            # DEFECT-2). The whole no-setting recommendation rests on this key
            # working, which is what makes an unreachable escape hatch worse
            # than its severity looks.
            #
            # Crossing the space rather than widening `_marker_span`: the same
            # split `_delete_marker_past_spaces` draws for ctrl+w (round 22,
            # D13). Backspace and delete must NOT cross it - at that caret the
            # character before really is a space and eating a whole marker
            # instead would be a surprise - but a gesture that names the marker
            # has already said it will reach across whitespace to find it.
            span = self._marker_span_past_spaces(row, column)
        if span is None:
            raise SkipAction()
        start, end = span
        match = ATTACHMENT_MARKER.match(self.document.get_line(row)[start:end])
        if match is None:
            raise SkipAction()
        index = int(match.group("index"))
        pasted = self._attachments.get(index)
        if not isinstance(pasted, PastedText):
            # An image marker, or a number that resolves to nothing. There is
            # no text to put back, and expanding an image is not a thing.
            #
            # A CREDENTIAL is refused by this same predicate, and that is a
            # SECURITY property rather than a missing feature: this key is the
            # one gesture that puts a stashed payload back into the visible
            # buffer, and the whole point of the capture is that the secret is
            # out of the buffer. The escape hatch for a credential pasted by
            # mistake is backspace, which forgets it (`_release_uncited`).
            #
            # SAID OUT LOUD, unlike the other two refusals this branch serves.
            # A bare SkipAction leaves the frame byte-unchanged, and every other
            # marker kind answers this key — so the operator's read is "the
            # keystroke missed" and the natural next move is to press it again
            # or hunt the marker with the mouse (design round 1, D6). One
            # sentence turns a dead key into a statement of the security
            # property AND advertises the recovery gesture. An image marker
            # keeps the silent refusal: nothing was ever hidden there, so there
            # is no property to state and no recovery to point at.
            if isinstance(pasted, PastedCredential):
                self.post_message(EditorPasteEmpty(reason="credential-sealed"))
            raise SkipAction()
        # Dropped BEFORE the edit. `edit()` runs `_release_uncited` over the
        # attachments this removal touches, and the entry is gone by then
        # anyway; removing it first means there is no window in which the buffer
        # holds the payload AND the map still offers to splice it in again.
        del self._attachments[index]
        self.replace(pasted.text, (row, start), (row, end), maintain_selection_offset=False)
        self.move_cursor(self._offset_to_location(self._offset_at(row, start) + len(pasted.text)))

    def _offset_to_location(self, offset: int) -> tuple[int, int]:
        """A document offset as ``(row, column)`` - the inverse of :meth:`_offset_at`.

        Walks lines rather than using ``wrapped_document``, which answers in
        SCREEN coordinates; the caret is set in document ones.
        """
        separator = len(self.document.newline)
        for row in range(self.document.line_count):
            span = len(self.document.get_line(row)) + separator
            if offset < span:
                return row, offset
            offset -= span
        return self._end_of_buffer()

    def _replace_selection(self, pasted: str) -> None:
        """Put ``pasted`` at the caret, replacing a live selection if there is one.

        THE one insertion point for every paste that this widget owns — the
        empty-paste clipboard branch, the path/cmux branch, and
        :meth:`action_system_paste`. ``insert`` is the branch that does NOT
        replace, so a path that called it while a range was live stuffed the
        marker into the selection instead of swapping it (#424 U7, the same
        defect #402 U2 already fixed on the ``ctrl+v`` route). Sharing the
        helper is what keeps the three from drifting apart again.

        ``_replace_via_keyboard`` is the exact call the base class's own paste
        makes, so an empty selection degenerates to an insert at the caret.
        ``move_cursor`` to the edit's end mirrors ``TextArea._on_paste``:
        without it ``maintain_selection_offset=False`` leaves the caret where
        the replaced range began, so the next keystroke types BEFORE the text
        just pasted.
        """
        result = self._replace_via_keyboard(pasted, *self.selection)
        if result is not None:
            self.move_cursor(result.end_location)

    def credential_armed(self) -> bool:
        """True while the next paste will be captured as a secret.

        The PUBLIC read of the armed state, for the app (which paints the
        chevron and the placeholder from it) and for tests. A property of the
        composer, exactly as :attr:`shell_mode` is, and for the same reason:
        it changes what the next gesture MEANS, so it must be legible without
        the picker — which Esc dismisses (design round 1, D2).
        """
        return self._credential_arm is not None

    def credential_cited(self) -> bool:
        """True while the buffer still CITES a credential this composer holds.

        The second public read of credential state, and the counterpart to
        :meth:`credential_armed`: "armed" is *before* the secret arrives, this
        is *after*. Both change what a destructive verb would MEAN, so both
        gate the same rows (design round 3, D9).

        Asked through :func:`credential_payloads` rather than by scanning
        ``_attachments`` directly, because the two answer different questions.
        The map keeps a payload until the edit funnel releases it, so a marker
        the operator has already backspaced away can still be IN the map — and
        a capture the buffer no longer cites is one the operator has visibly
        withdrawn, which must not keep the verbs suppressed. Citation is also
        the predicate submit uses to decide what is stored, so "what is
        chipped" is exactly what this reports and the guard cannot outlive the
        chip that justifies it.
        """
        return bool(credential_payloads(self.text, self._attachments))

    def _credential_names_taken(self) -> frozenset[str]:
        """Every credential name a fresh key must avoid.

        The union of this composer's own captures and the names the SESSION
        STORE already holds. The composer's map resets on every submit, so it
        alone cannot see the credential the operator handed over ten minutes
        ago — the exact live credential a collision would silently replace
        (review round 1, R3).

        Reached through the app by ``getattr`` rather than an import: this
        widget is imported BY the app, so it cannot import it back, and the
        same duck-typed reach is how :meth:`_submit` asks about submission
        blocking. Any failure degrades to the composer-local set, which is the
        behaviour before this guard existed — a name generator must never be
        the thing that fails a capture whose secret is already out of the
        buffer.
        """
        taken = {
            payload.key
            for payload in self._attachments.values()
            if isinstance(payload, PastedCredential)
        }
        names = getattr(self.app, "session_credential_names", None)
        if callable(names):
            try:
                # Untyped by construction — the host may be any App (the
                # widget's own test host has no such method), so the result is
                # narrowed here rather than trusted.
                reported = names()
                if isinstance(reported, (list, tuple, set, frozenset)):
                    taken.update(str(name) for name in reported)
            except Exception:  # noqa: BLE001 — an unreadable store is an empty set
                # Not logged here: the app-side helper already logs the store
                # read it owns, and this widget has no logger of its own. A
                # second record of one failure is noise, and the degraded
                # behaviour (a composer-local `taken` set) is the documented
                # fallback rather than an error.
                pass
        return frozenset(taken)

    def _arm_credential(self, span: tuple[int, int]) -> None:
        """LATCH the armed state onto the token at ``span``.

        Latched rather than re-derived per paste because the whole defect D2
        names is that the derivation is invisible: the operator cannot read
        an end-of-line anchor off the screen, so a rule that quietly stops
        matching is a rule that quietly drops the safety property. Once
        latched, only :meth:`_disarm_credential` ends it, and every route
        through it is either the capture itself or something the operator can
        see.
        """
        if self._credential_arm == span:
            return
        self._credential_arm = span
        self._invalidate_slash_runs()
        self.post_message(CredentialArmChanged(True))

    def _disarm_credential(self, reason: str) -> None:
        """End the armed state, saying WHY so the app can speak for it.

        ``reason`` is ``"captured"`` (the secret landed — the marker is the
        receipt, so nothing more is said), ``"argument"`` (the operator typed a
        flag, so they are addressing the command rather than arming), or
        ``"gone"`` (the token itself was deleted). The app decides which of
        those is worth a word; the editor only reports the transition, the same
        split :class:`EditorPasteEmpty` draws.
        """
        if self._credential_arm is None:
            return
        self._credential_arm = None
        self._invalidate_slash_runs()
        self.post_message(CredentialArmChanged(False, reason=reason))

    def _invalidate_slash_runs(self) -> None:
        """Drop the per-render memo so the armed ink repaints this frame.

        :meth:`_slash_runs` keys its cache on every input the computation
        reads, and the armed state is now one of them — but it is set from
        outside the buffer edit that would otherwise change the key, so a
        latch or a disarm on an UNCHANGED buffer (Esc, a completed argument)
        would repaint from the stale entry and the ink would lag a keystroke.
        """
        self._slash_runs_cache = None
        self.refresh()

    def _sync_credential_arm(self) -> None:
        """Re-derive the latched arm after a buffer mutation.

        Runs on the same funnel the picker syncs on, so the arm can never be
        one keystroke behind the text it describes.

        Three questions, in the order that makes each one cheap:

        1. Nothing latched? Ask :data:`CREDENTIAL_ARM` at the caret — the
           original, unchanged arming rule. This is the ONLY way to arm.
        2. Latched, but the token is gone from the buffer? Disarm: the
           operator deleted the gesture, which is the visible way to withdraw
           it.
        3. Latched, token still there, and a flag-shaped argument now follows
           it? Disarm: ``/credential --forget-all`` is the operator addressing
           the COMMAND, not arming a capture, and the two intents are mutually
           exclusive (design round 1, D1).

        Everything else KEEPS the arm — a newline, a typed word, a caret move,
        an Esc that closes the picker. That is the whole point: those are the
        edits that used to disarm silently and land the secret in plaintext.

        Question 2 asks about THE TOKEN THAT ARMED, not about any token. The
        re-anchor used to be ``CREDENTIAL_TOKEN.search(self.text)`` — the first
        match in the whole buffer, which has no relation to the latched one. A
        buffer replaced while armed (a recalled prompt, a restored draft) then
        MIGRATED the arm onto a token the operator never typed, and the next
        ordinary paste was swallowed as a secret: unrecoverable, because
        ``ctrl+o`` refuses to expand a credential and a submit stores the blob
        (review round 2, R6b/R6c; QA round 2, Q4). Matching nearest the latched
        offset keeps the "token slides as you type before it" case working
        while making an arriving token unable to inherit the arm.

        "Gone" here means GONE FROM THE BUFFER, not "moved further than some
        window". :meth:`_relocate_armed_token` answers by identity and never by
        distance, so this branch cannot fire on a token the operator can still
        see — which it did, silently, while a distance bound stood there
        (review round 3, R7; QA round 3, Q5).
        """
        if self._credential_arm is None:
            # THE GATE COMES FIRST, before the arming rule, and before any secret
            # could be taken (U11/D2).
            if not self._credential_capturable():
                return
            span = self._credential_arm_span()
            if span is not None:
                self._arm_credential(span)
            return
        match = self._relocate_armed_token()
        if match is None:
            self._disarm_credential("gone")
            return
        # Re-anchored on every sync: the token slides as the operator edits
        # text before it, and a stale span would splice the wrong range out of
        # the buffer at capture time.
        start, end = match
        line_end = self.text.find("\n", end)
        tail = self.text[end : line_end if line_end != -1 else len(self.text)]
        if CREDENTIAL_ARGUMENT.match(tail):
            self._disarm_credential("argument")
            return
        # The span CONSUMES the token's trailing spaces, which is what the
        # caret-anchored version got for free by ending at the caret. The
        # marker replaces the whole span and carries its own trailing space, so
        # stopping at the token would leave the operator's space behind and the
        # buffer would read `[Credential #1, 64 chars]  ` — two spaces, one of
        # them theirs and now meaningless.
        self._credential_arm = (start, end + (len(tail) - len(tail.lstrip(" \t"))))

    def _credential_capturable(self) -> bool:
        """Whether the host says a masked capture may open at all (U11/D2).

        ``/credential`` in the setup state refuses up front — there is no session
        to store a secret in — but that refusal only ran when the command was
        DISPATCHED, and arming happens on the keystroke before. So the gesture a
        first-run user makes (type ``/credential``, press Enter) took a secret
        into a masked span first, and the refusal they were meant to see arrived
        as a store failure with an impossible remedy. Asking the host the same
        question at the ARM closes it: no masked capture, no chip, no user row,
        and Enter lands on the refusal it was always meant to reach.

        ``getattr``-reached like :meth:`_credential_names_taken` (the widget is
        imported by the app and cannot import it back), and permissive whenever
        the answer cannot be read — a host that does not model this, an editor
        constructed outside an app (``Editor(...)`` in a unit test raises
        ``NoActiveAppError`` on ``self.app``), or a gate that itself fails: all
        of them must keep arming exactly as before.
        """
        try:
            gate = getattr(self.app, "credentials_capturable", None)
            if not callable(gate):
                return True
            return bool(gate())
        except Exception:  # noqa: BLE001 — an unreadable gate must not block capture
            return True

    def _relocate_armed_token(self) -> tuple[int, int] | None:
        """Where the LATCHED token is now, or ``None`` if it is gone.

        The identity the arm owns. ``_credential_arm`` holds the span the token
        occupied at the last sync, and the token moves only as the operator
        edits the text BEFORE it — one keystroke at a time, since every edit
        re-syncs. So the token that armed is the ``CREDENTIAL_TOKEN`` match
        nearest the latched offset, and a match far from it is a DIFFERENT
        token that happens to share the spelling.

        That distinction is the fix for R6b/R6c (QA Q4): the old whole-buffer
        ``search`` took the first token in the text, so replacing the buffer
        while armed — history recall, a restored draft — handed the arm to a
        token the operator never typed, and the next ordinary paste was
        swallowed as a secret with no way to get it back.

        Nearest is a TIE-BREAK among the tokens present, NOT a distance test.
        There used to be an ``_ARM_DRIFT = 64`` window here, and a distance
        bound of any size is unsafe in this direction: a SINGLE edit can move
        the token arbitrarily far while it is still plainly in the buffer —
        ``shift+home`` over a long line above it, ``ctrl+x`` of a block,
        ``ctrl+u``, ``delete_line``, an ordinary paste of context before it —
        and past the bound this returned ``None``, which
        :meth:`_sync_credential_arm` reads as "the operator deleted the
        gesture" and disarms. SILENTLY: ``reason="gone"`` has no notice branch.
        The next paste then landed in the composer, in scrollback and in the
        prompt SENT TO THE MODEL in plaintext — measured at exactly N=64 on the
        line above, N=63 still capturing (review round 3, R7; QA round 3, Q5).
        Every finite window has that cliff, and the cliff fails in the one
        direction D2 calls unrecoverable, so there is no window to tune.

        WHEN THE BUFFER HOLDS EXACTLY ONE MATCH THERE IS NO AMBIGUITY: it is
        the token that armed, however far the text before it moved, so it is
        returned regardless of distance. That single case is what the drift
        window was breaking, and it is the overwhelmingly common one.

        With two or more, the arm is genuinely ambiguous — the operator typed a
        second mention — and nearest-to-the-latch is the right reading, because
        the token slides only as text before it is edited while an added
        mention appears somewhere else entirely. That is the property
        ``test_the_arm_stays_on_its_own_token_when_an_earlier_one_is_typed_in``
        pins. Ambiguity still resolves to STAYING ARMED rather than to
        ``None``: a wrong-but-armed token costs a swallowed paste the operator
        can see and redo, while disarming costs a disclosure that no keystroke
        undoes. The arriving-text routes that a window was defending against
        are already closed upstream and by construction — :meth:`load_text`
        DISARMS rather than re-syncing, so a recalled prompt, a restored draft
        or a completion never reaches this function with a live arm at all
        (review round 2, R6b/R6c).
        """
        anchor = self._credential_arm[0] if self._credential_arm is not None else 0
        # THE ANCHOR'S OWN WORD WINS BEFORE ANY TIE-BREAK RUNS. While the
        # operator types the token out — `/cred` -> `/crede` -> … ->
        # `/credential` — the middle spellings do not match CREDENTIAL_TOKEN,
        # so without this the latched arm found no match at its anchor and the
        # nearest-match tie-break below migrated it onto a different token
        # earlier in the line. That migration is one-way: the anchor moved with
        # it, so "nearest" kept choosing the earlier token and the arm never
        # came home. Held in place instead, the arm re-anchors normally on the
        # very next keystroke that completes the token (UX round 2, U6).
        typed_through = self._token_being_typed_at(anchor)
        if typed_through is not None:
            return typed_through
        nearest: tuple[int, int] | None = None
        best = -1
        for match in CREDENTIAL_TOKEN.finditer(self.text):
            distance = abs(match.start() - anchor)
            if nearest is None or distance < best:
                best = distance
                nearest = match.span()
            else:
                # `finditer` walks left to right, so once the distance stops
                # shrinking every later match is further away still.
                break
        return nearest

    def _token_being_typed_at(self, anchor: int) -> tuple[int, int] | None:
        """The word at ``anchor`` when it is this token MID-TYPING, else ``None``.

        Answers one question for :meth:`_relocate_armed_token`: is the word
        sitting at the latched offset the operator's own gesture, caught partly
        typed? ``/crede`` is — it is a prefix of ``/credential`` and at or above
        the ``/cred`` floor — so the arm stays on it rather than migrating.

        DELIBERATELY NOT AN ARMING RULE. Arming still asks
        :data:`CREDENTIAL_ARM` at the caret and nothing else, so this cannot
        arm a token that merely arrived in the buffer; it only keeps an arm the
        operator already made. It also cannot widen the armed set sideways: the
        test is PREFIX-OF the token, so ``/credentials`` (a longer word that
        merely starts with it) fails here exactly as it fails
        ``CREDENTIAL_TOKEN``, and a word shortened past ``/cred`` fails too
        because that is the operator deleting the gesture.
        """
        if self._credential_arm is None:
            return None
        match = CREDENTIAL_TOKEN_WORD.match(self.text, anchor)
        if match is None:
            return None
        word = match.group(1)
        lowered = word.lower()
        if len(lowered) < len(CREDENTIAL_TOKEN_FLOOR):
            return None
        if not CREDENTIAL_TOKEN_FULL.startswith(lowered):
            return None
        return match.start(1), match.end(1)

    def _credential_arm_span(self) -> tuple[int, int] | None:
        """Buffer offsets of the ``/credential`` token arming the next paste.

        The MODE GATE for the next paste. Anchored at the caret and at the end
        of the token, so it answers "is the operator pasting a secret RIGHT
        HERE" rather than "does this draft mention the command anywhere".

        It is the ONLY way to arm, but it is not the only thing that decides
        whether an arm is live: once it latches, the arm survives the words
        typed after the token (:meth:`_arm_credential`). So a draft that says
        ``fix the /credential command`` and then pastes a log four words later
        DOES capture that log — the prose passes through ``/credential`` at
        end-of-line as it is typed, which is exactly the arming gesture, and it
        is the same keystroke shape as ``deploy with /credential the prod key``,
        which must stay armed (design round 1, D2). No rule keyed on the buffer
        separates the two, so this docstring no longer promises that it does
        (review round 2, R6a; corrected review round 3, R8). See
        ``CREDENTIAL_TOKEN`` and :meth:`_sync_credential_arm` for the same note
        at the two other places the rule is written down.

        Deliberately NOT routed through ``slash_command_for`` /
        ``consumes_prompt``. ``consumes_prompt=True`` (``/team``, ``/agent``)
        HOISTS the draft to the front of the line, which is the exact opposite
        of "keep typing in place" that this gesture is specified as; and
        ``ArgumentMode`` handles a LEADING slash command, while this token is
        inline by construction. Per ``docs/design/secret-store.md`` §11 the
        inline form is an editor-level concern, and the existing leading
        ``/credential KEYNAME`` masked-paste command is untouched by it.

        Trailing spaces and tabs are allowed but a newline is not: the token
        must be on the caret's own line, otherwise a ``/credential`` used three
        lines up would arm a paste the operator is making somewhere else
        entirely.

        A SPAN rather than a boolean because the token is CONSUMED by the
        capture, exactly as the pasted secret is. Two reasons, and the second is
        a correctness bug rather than a preference:

        - It is an arming GESTURE, not prose. Leaving it behind would send
          ``deploy with /credential [credential LOP_SECRET_…]`` to the model,
          where an image paste — the style this marker is specified to match —
          leaves no command word behind.
        - A capture armed at the START of the line would otherwise leave the
          submitted text beginning with ``/credential``, which
          ``_dispatchable_slash`` routes to the masked-paste command with the
          marker as its KEY argument. Consuming the token means the leading and
          the mid-line gestures behave identically, and a bare
          ``/credential <KEY>`` line that arrives with no capture open — a
          PASTED whole line, a recalled prompt, a restored draft — still
          dispatches exactly as it always has. TYPING that line no longer
          reaches the command: the space after the token opens a capture, so
          the key name is minted as a short secret instead (QA round 1, Q1).
          The form is retired for typing, not removed.
        """
        offset = self._caret_offset()
        before = self.text[:offset]
        line_start = len(before) - len(before.rpartition("\n")[2])
        match = CREDENTIAL_ARM.search(before[line_start:])
        if match is None:
            return None
        return line_start + match.start(), offset

    def _capture_credential(self, pasted: str) -> str | None:
        """Stash ``pasted`` as a secret; return the marker to put in its place.

        ``None`` when there is nothing to capture, which the caller treats as
        "not a credential paste" and lets fall through to the ordinary
        branches. That is the answer for an EMPTY OR WHITESPACE-ONLY paste
        while armed: ``store_credential`` refuses a blank value anyway (a blank
        env var is how a tool silently falls back to another credential), so
        minting a zero-length ``[Credential #1, 0 chars]`` would advertise a key
        to the model that can never hold anything. Falling through inserts the
        whitespace the operator actually had on their clipboard, exactly as an
        unarmed paste would.

        A SECOND paste while still armed captures a SECOND credential, with its
        own number and its own key. It is not a replacement: the first marker is
        still in the buffer and still cited, so replacing its payload would make
        a visible receipt point at bytes the operator never put behind it. Two
        markers is also the honest reading of two pastes — the operator handing
        over a key and a secret is an ordinary thing to do, and both reach the
        agent named and described.
        """
        value = pasted.strip()
        if not value:
            return None
        self._disarm_credential("captured")
        self._sync_next_marker()
        index = self._next_marker
        self._next_marker += 1
        # `_credential_label`, NOT `_paste_label`: always characters. The
        # LENGTH is the whole receipt — it is what lets the operator see the
        # paste landed intact without seeing the value — and a line count is
        # the weakest form of that check exactly where truncation hides best
        # (R5; see the function's own docstring).
        marker = f"[Credential #{index}, {_credential_label(value)}]"
        key = generate_credential_key(self._credential_names_taken())
        self._attachments[index] = PastedCredential(value, key, marker)
        # The trailing space is load-bearing exactly as it is for the other two
        # marker kinds (`_delete_marker_past_spaces`, `action_expand_paste`),
        # and here it is also what leaves the caret ready for the description
        # the operator keeps typing inline.
        return marker + " "

    # -- the TYPED capture ----------------------------------------------------
    #
    # THE STATE MACHINE, written down once here because a future agent has to be
    # able to reconstruct why each key does what it does:
    #
    #     (1) token typed / completed      ->  ARMED      (`_credential_arm`)
    #     (2) SPACE at the end of the token ->  TYPING     (`_credential_typing`)
    #     (3) printable key while TYPING    ->  held in `_credential_typed`,
    #                                           one mask cell into the buffer
    #     (4) Enter while TYPING            ->  MINT the chip, leave the caret
    #                                           in the composer (state: ARMED
    #                                           ends, composer keeps the draft)
    #     (5) Esc while TYPING              ->  CANCEL: the typed characters are
    #                                           restored as ordinary text, and
    #                                           the app SAYS SO (they are now
    #                                           plaintext in the composer)
    #     (5a) Esc on an EMPTY span         ->  the same cancel, ending the mode
    #                                           with `/credential ` left inert.
    #                                           Called out because it is the case
    #                                           the table's prose covered and the
    #                                           code did not: with no characters
    #                                           to restore, the cancel's own
    #                                           `replace()` re-entered the edit
    #                                           funnel and re-armed, so Esc was
    #                                           INERT and the prose typed next
    #                                           became a credential (R1/U2).
    #     (5b) an EDIT INSIDE the span      ->  applied POSITIONALLY to the held
    #                                           value by the mirror in `edit()`:
    #                                           arrow-then-type, backspace,
    #                                           delete and select-and-replace all
    #                                           land where the operator sees them
    #                                           land (U1)
    #     (6) Paste while ARMED             ->  chip in place, unchanged
    #
    # (1), (2) and (6) already existed or are one predicate each; (3), (4) and
    # (5) are what this feature adds. The invariant that makes the whole thing
    # safe is stated at `_credential_typing`: BETWEEN (2) AND (4) THE SECRET IS
    # NEVER IN THE DOCUMENT. Every seam that could disclose it reads the
    # document, so holding it outside closes all of them at once rather than one
    # at a time — which is the failure mode the pasted path had to be audited
    # for across six separate expansion seams.

    def credential_typing(self) -> bool:
        """True while a TYPED secret is open and being masked.

        The third public read of credential state, beside
        :meth:`credential_armed` and :meth:`credential_cited`, and it is a
        distinct question from both: "armed" is *before* the secret arrives,
        "typing" is *while it arrives*, "cited" is *after*. The app paints a
        different hint for each, so collapsing any two would make the composer
        say the wrong thing about what the next keystroke means.
        """
        return self._credential_typing is not None

    def _open_credential_typing(self) -> bool:
        """Turn the space just typed after an armed token into a masked span.

        Returns whether the capture opened, so the caller knows whether the
        space was consumed as the mode's opening delimiter.

        THE SPACE IS A DELIMITER, NOT PART OF THE SECRET. It stays in the
        buffer (the token still needs terminating, and the picker closes on it)
        and the masked span begins at the offset AFTER it. That is what keeps
        the chip's reported length honest: ``K`` counts the characters of the
        secret, and a leading space silently included would make the receipt
        disagree with the value by one — precisely the kind of off-by-one an
        operator cannot check, because they can never see the value again.

        ONE OPENING RULE FOR BOTH ROUTES, and it is enforced HERE rather than at
        the two call sites, which is the reason this reads the buffer instead of
        taking a flag. The hand-typed route arrives as a `space` keystroke; the
        accepted-completion route arrives as the trailing space
        :meth:`_apply_command` appends. Those are the same character at the same
        offset, so a rule stated about the BUFFER cannot treat them differently
        — whereas two call-site flags would be two rules that drift, and the
        divergence would be invisible until one route silently stopped masking.
        """
        arm = self._credential_arm
        if arm is None or self._credential_typing is not None:
            return False
        offset = self._caret_offset()
        # The space must be the character the caret just passed, and it must sit
        # at the END of the armed token: `/credential ` opens, but a caret parked
        # mid-line after an unrelated space does not. `_sync_credential_arm` has
        # already extended the arm over the token's trailing whitespace, so the
        # armed span's own end IS the offset after the space.
        if offset != arm[1] or not self.text[:offset].endswith(CREDENTIAL_OPEN_SPACE):
            return False
        self._credential_typing = offset
        self._credential_typed = ""
        # THE PICKER IS DELIBERATELY LEFT OPEN. It is the surface that says what
        # the mode is doing — its notice row carries
        # `CREDENTIAL_TYPING_NOTICE` — and closing it would remove the guidance
        # at the exact moment the composer starts turning keystrokes into
        # bullets, which is when the operator most needs telling why.
        #
        # It cannot claim the keys that matter: `_on_key` routes a live capture
        # AHEAD of the picker, so Enter mints and Esc cancels regardless of what
        # the list is showing. And the rows it would offer are already withheld
        # while armed (`_credential_choices`), so there is no highlighted row for
        # a stray key to act on either.
        self._invalidate_slash_runs()
        self.post_message(CredentialArmChanged(True, typing=True))
        return True

    def _credential_edit_mirror(self, edit: Edit) -> str | None:
        """The held secret after ``edit``, or ``None`` to leave it alone.

        THE HELD VALUE IS A MIRROR OF THE MASK CELLS, and this is the one place
        the two are kept in step. Every buffer mutation the OPERATOR makes
        funnels through :meth:`edit`, so an edit that moves, removes or splits
        mask cells is applied to :attr:`_credential_typed` at the SAME index —
        which makes arrow-then-type, backspace, delete and select-and-replace
        all correct by one rule instead of four agreeing key handlers.

        UNDO AND REDO ARE THE FUNNEL'S ONE EXCEPTION, and the claim is stated
        with it rather than without it. Textual's ``undo()``/``redo()`` call
        ``edit.undo(self)``/``edit.do(self)`` DIRECTLY (``_text_area.py``), so
        they bypass this override and the mirror never runs for them — measured
        with a positive control: eight typed characters produce eight ``edit()``
        calls and eight mirror calls, while ``ctrl+z``/``ctrl+y`` produce zero
        of each. The reachable outcome is inert (``ctrl+z`` mid-capture empties
        buffer and value together; ``ctrl+y`` repaints mask cells with an empty
        held value — bullets that stand for nothing), nothing leaks and no
        payload is minted, and the behaviour is byte-identical on the
        pre-remediation tree, so this is pre-existing rather than introduced by
        the mirror. It is named here because this codebase's own standard is
        that prose asserting an invariant is not a mechanism enforcing it, and
        the mirror's correctness argument should not rest on a funnel claim with
        an unstated exception (review round 2, R6).

        Why a mirror and not an append (UX round 1, U1). The mask cell was
        always inserted AT THE CARET while the value appended to the END, and
        `_credential_caret_left_span` deliberately keeps the capture open
        anywhere inside the span — so the interaction INVITES the edit that the
        value then mis-applies. Measured: typed ``ABCDEFGH``, ``←←``, typed
        ``xy`` stored ``ABCDEFGHxy`` for an intended ``ABCDEFxyGH``. The chip
        reported the right LENGTH with the wrong ORDER, so the documented
        integrity check passed on a wrong value that can never be displayed
        again to catch it; it surfaces days later as an auth failure with
        nothing tying it to the keystroke. Ending the capture on any caret move
        was the other acceptable fix and is rejected here: mid-secret typo
        correction is exactly what an operator does with a 40-character token,
        and taking the mask away mid-value fails toward plaintext.

        Computed from OLD offsets, before ``super().edit()`` runs, because the
        mapping from a buffer position to an index in the held value only exists
        while the buffer still holds the cells the value stands for.

        ``None`` for every edit that cannot touch the span — no capture open, an
        edit entirely outside it — so the common keystroke pays one comparison.
        """
        start = self._credential_typing
        if start is None:
            return None
        held = self._credential_typed
        end = start + len(held)
        top = self._offset_at(*edit.top)
        bottom = self._offset_at(*edit.bottom)
        # Wholly outside the span, on either side. `>` and `<` rather than `>=`
        # and `<=`: an edit that merely ABUTS the span (a character typed at its
        # end, the commonest keystroke of all) does touch it.
        if top > end or bottom < start:
            return None
        inserted = edit.text
        # What the inserted text stands for in the HELD value. A mask cell being
        # painted carries its true character in `_credential_pending_char`;
        # anything else reaching the span is literal text, which only happens on
        # a route that has already closed the capture.
        pending = self._credential_pending_char
        if pending is not None and inserted == CREDENTIAL_MASK_CHAR:
            replacement = pending
        elif inserted == "":
            replacement = ""
        else:
            # Text arriving into an open span that is NOT a mask cell would put
            # real characters among the bullets and desynchronise the two. No
            # such route exists (every printable key is masked, and the exits
            # close the capture first), so this is a guard rather than a case:
            # leave the value untouched rather than silently corrupting it.
            return None
        # Clamped into the span, so an edit STRADDLING its edge (a selection
        # begun in the token and dragged into the secret) removes only the part
        # that was actually held.
        cut_from = max(top, start) - start
        cut_to = min(bottom, end) - start
        return held[:cut_from] + replacement + held[cut_to:]

    def _type_credential_char(self, char: str) -> None:
        """Absorb one typed character into the secret; paint one mask cell.

        The buffer receives :data:`CREDENTIAL_MASK_CHAR`, never ``char``. The
        substitution is 1:1 so the span's width tracks the secret's length,
        which is what lets the operator verify the count against the chip label
        the mint produces.

        Inserted through the ordinary edit funnel rather than by assigning to
        ``text``, so the mask cells participate in the document exactly as typed
        text does — the caret advances, the width recomputes, and the arm
        re-syncs — while the value itself accumulates out of band.

        THE VALUE IS NOT APPENDED HERE. ``char`` is handed to the mirror in
        :meth:`edit` through :attr:`_credential_pending_char`, which splices it
        in at the position the mask cell lands — so a character typed after an
        arrow key goes where the operator watched it appear, not on the end (UX
        round 1, U1). ``finally`` because the value must not survive the edit:
        a stale pending character would be spliced in by an unrelated later
        edit.
        """
        self._credential_pending_char = char
        try:
            # REPLACES THE SELECTION when there is one, exactly as TextArea's own
            # printable-key path does (`_replace_via_keyboard(insert, *selection)`).
            # `insert()` alone ignores the selection, so selecting two mask cells
            # and typing left them in the buffer and appended a third — the
            # buffer and the held value then disagreed on the secret's LENGTH,
            # not merely its order. The span the caret sits in is the one the
            # mirror maps, so a replacement inside it is spliced positionally.
            start, end = self.selection
            self.replace(
                CREDENTIAL_MASK_CHAR,
                start,
                end,
                maintain_selection_offset=False,
            )
        finally:
            self._credential_pending_char = None

    def _mint_typed_credential(self) -> bool:
        """Enter while TYPING: turn token + masked span into a chip.

        Returns whether a chip was minted, so the caller knows whether Enter was
        consumed by the capture or should fall through to submit.

        ENTER ENDS THE SECRET; IT DOES NOT SUBMIT THE MESSAGE. The gesture is
        specified as "hand over a secret and then describe it" — the operator
        types ``/credential``, the secret, Enter, and then keeps typing prose
        around the chip. An Enter that also submitted would make that
        description impossible to write: the message would leave the moment the
        secret ended, so the only reachable prompt would be a bare chip with no
        explanation of what the credential is for. The operator presses Enter a
        SECOND time to send, which is the same shape as every other completion
        in this composer (a picker row, a name argument) — Enter finishes the
        thing you are in the middle of, and sends only when you are in the
        middle of nothing.

        AN EMPTY SECRET MINTS NOTHING. ``/credential `` + Enter with no
        characters typed falls through as an ordinary Enter, matching the empty
        PASTE decision at :meth:`_capture_credential`: a zero-length credential
        would advertise a key to the model that can never hold anything, and
        `store_credential` refuses a blank value regardless. The capture stays
        open rather than closing, so the operator who simply has not typed yet
        is not silently disarmed by a stray keypress.
        """
        if self._credential_typing is None:
            return False
        secret = self._credential_typed
        if not secret:
            return False
        arm = self._credential_arm
        start = arm[0] if arm is not None else self._credential_typing
        end = self._credential_typing + len(secret)
        marker = self._capture_credential(secret)
        self._close_credential_typing()
        if marker is None:
            return False
        # ONE edit replaces the token, the delimiting space AND every mask cell.
        # Doing it as a single `replace` (rather than a delete plus an insert)
        # keeps it a single undoable step, and there is no intermediate document
        # state in which some of the mask cells have been resolved — an undo
        # therefore returns the operator to the buffer as it was before the
        # gesture, never to one holding a partially revealed secret. It cannot
        # reveal the secret in any case: the document never held it.
        self.replace(
            marker,
            self._offset_to_location(start),
            self._offset_to_location(end),
            maintain_selection_offset=False,
        )
        self.move_cursor(self._offset_to_location(start + len(marker)))
        return True

    def _cancel_credential_typing(self) -> bool:
        """Esc while TYPING: give the operator their characters back.

        Returns whether a capture was cancelled, so Esc falls through to its
        other meanings (dismiss a list, leave shell mode, stop the turn) when no
        capture is open.

        UNREDACTS RATHER THAN DISCARDS. The spec says Esc "unredacts and/or
        cancels", and restoring the text is the reading that cannot lose work:
        an operator who typed a long secret and pressed Esc because they meant
        it as prose gets exactly what they typed, while an operator who wanted
        it gone deletes it with the keystrokes they would use for any other
        text. Discarding silently would be unrecoverable in the one direction
        that matters — retyping a secret is precisely what an operator cannot do
        from memory.

        THE ARM ENDS TOO. Esc means "I am not handing over a secret", so leaving
        the token armed would put the composer in a state where the next paste
        is still swallowed as a credential after the operator has visibly backed
        out. That is the false-POSITIVE direction, which costs one backspace;
        the alternative (staying armed) is the direction D2 calls unrecoverable.

        AND IT WORKS ON AN EMPTY SPAN, which it did not. The `replace()` below
        re-entered the edit funnel, which re-derived the arm from a buffer still
        ending in ``/credential `` with the caret still at its end and RE-OPENED
        the capture this method had just closed — so Esc was inert before any
        character was typed, on the exact key the on-screen notice advertises,
        and the prose the operator then wrote was captured as a secret (review
        round 1, R1; UX round 1, U2). Every one of the file's 95 tests passed
        with that live, because the Esc test typed characters first. The suspend
        below is the mechanism; the empty-span regression test is the guard.
        """
        if self._credential_typing is None:
            return False
        secret = self._credential_typed
        start = self._credential_typing
        end = start + len(secret)
        self._close_credential_typing()
        self._disarm_credential("cancelled")
        # The mask cells become the characters they were standing in for. This
        # is the ONLY route by which the typed secret enters the document, and
        # it is the operator explicitly asking for it — at which point it is
        # their prose, not a credential.
        #
        # Suspended across THIS WIDGET'S OWN edit so the cancel cannot re-arm
        # itself. Restored in `finally`: an exception mid-replace that left the
        # flag set would silently stop every later keystroke from arming, which
        # is the unrecoverable direction (a paste landing in plaintext).
        self._suspend_credential_sync = True
        try:
            self.replace(
                secret,
                self._offset_to_location(start),
                self._offset_to_location(end),
                maintain_selection_offset=False,
            )
            self.move_cursor(self._offset_to_location(start + len(secret)))
        finally:
            self._suspend_credential_sync = False
        # THE EXIT ANNOUNCES ITSELF, because it is the one exit that puts a
        # plaintext secret in the composer. After the unredact the frame looks
        # completely ordinary — the amber marker reverts, the masking notice
        # goes — while the buffer now holds the secret and the very next Enter
        # re-commits the original leak this feature exists to close; measured,
        # HEAD-after-Esc-then-Enter was byte-identical to BASE-after-Enter
        # (design round 1, D1). The word `cancels` promises the gesture is off,
        # so the state it actually leaves has to be said out loud. Only when
        # there were characters to restore: an empty cancel puts nothing in the
        # buffer and owes no warning.
        if secret:
            self.post_message(CredentialUnredacted(len(secret)))
        return True

    def _close_credential_typing(self, reason: str = "") -> None:
        """Drop the typed-capture state and the secret it held.

        Called by every exit from the TYPING state. The value is cleared here
        and nowhere else, so there is exactly one place a secret stops being
        held — a second clearing site is how one path comes to leave it behind.

        ``reason`` rides the message, matching the sibling
        :meth:`_disarm_credential`. It used to stop at
        :meth:`_abandon_credential_typing`'s signature, which accepted four
        distinct reasons from four call sites and read none of them — a channel
        that existed only in the parameter list (review round 1, R4).
        """
        if self._credential_typing is None:
            return
        self._credential_typing = None
        self._credential_typed = ""
        self._invalidate_slash_runs()
        self.post_message(CredentialArmChanged(self._credential_arm is not None, reason=reason))

    def _abandon_credential_typing(self, reason: str) -> None:
        """End a typed capture WITHOUT restoring the secret, leaving the mask.

        The exit for the states where the operator has moved on rather than
        cancelled: the caret left the masked span, the buffer was replaced, the
        draft was submitted. Restoring the plaintext there would push a secret
        into the document behind the operator's back, at a moment they are not
        looking at the span — the opposite of what Esc does, and deliberately
        so, because Esc is an explicit request and these are not.

        The mask cells are LEFT IN THE BUFFER as ordinary bullets. They are not
        the secret and carry no way back to it: the value is dropped here, so
        what remains is a visible run of ``•`` the operator can see and delete.
        Silently deleting them instead would make a caret movement erase text
        the operator watched themselves type, which reads as data loss even
        though the characters were never real.

        THE ARM IS LEFT ALONE, which is the whole difference between this and
        :meth:`_cancel_credential_typing`. The token is still in the buffer and
        the operator has not withdrawn it, so disarming here would silently
        revoke the safety property while the gesture is still on screen — the
        false-NEGATIVE direction D2 calls unrecoverable, and it is reachable by
        something as ordinary as clicking elsewhere in the draft and clicking
        back. The routes that genuinely end the gesture (the buffer being
        replaced, a submit) disarm on their own account at their own call site.
        """
        # `getattr`, because `load_text` calls this and TextArea's constructor
        # calls `load_text` BEFORE this widget's own `__init__` body has run —
        # the same ordering `_picker` is built ahead of `super().__init__()` for.
        # A capture cannot be open at that point, so "absent" and "closed" are
        # the same answer.
        if getattr(self, "_credential_typing", None) is None:
            return
        # `reason` reaches the message rather than stopping here (R4).
        self._close_credential_typing(reason)

    async def _attach_pasted_images(self, pasted: str) -> str | None:
        """Load every path in ``pasted`` as an attachment; return the markers.

        ``None`` means "this was not an image paste" — the caller then lets
        Textual insert the text verbatim. That is the common case and it must
        stay cheap and lossless.

        ALL-or-nothing across the paste. A multi-file drag where one file is a
        PDF becomes a plain text paste of every path, rather than silently
        attaching two of three and leaving the user to notice which. Mixed
        results are the shape a user cannot see and cannot correct.

        Async because the bytes are BOUNDED before they are attached, and
        bounding means decoding — see :func:`~local_operator.imaging.
        bound_image_for_model`. This is a keystroke handler, so a
        multi-hundred-millisecond decode inline would freeze the whole app: a
        20 MP screenshot measures ~315 ms.

        Be precise about what the thread buys, because it is not everything
        (review round 1, F3). The LOOP keeps running — the transcript still
        paints, other widgets still respond, a running turn still streams. This
        WIDGET's own input does not: the pump awaits one handler before
        dispatching the next message to the same widget, so keystrokes typed
        during the decode are queued and flush when it ends. Nothing is lost and
        the order is preserved, but the composer does go quiet for the duration,
        which it did not before this bound existed. Accepted rather than hidden
        behind a worker + late marker insertion, because a marker that appears
        after the user has typed past its position is a worse bug than a pause.
        """
        candidates = _pasted_paths(pasted)
        if not candidates:
            return None

        payloads: list[bytes] = []
        for path in candidates:
            # STAT FIRST. Two things this closes, both measured in review round
            # 17 against the previous read-then-check order:
            #
            # - The 4 MB cap ran on `len(data)`, i.e. AFTER the cost it exists
            #   to prevent. A 601 MB file behind a valid 100x100 PNG header
            #   took peak RSS to 618 MB before the cap fired, allocated
            #   synchronously on the keystroke that pasted it.
            # - `open()` on a FIFO blocks forever, and this runs inline on the
            #   event loop, so a named pipe (or a stalled network mount) is a
            #   HUNG UI rather than a failed paste.
            #
            # `sniff_image_file` cannot help with either: it reads 64 KB, and a
            # header is not a size bound.
            try:
                stat = Path(path).stat()
            except (OSError, ValueError):
                # ValueError for a NUL byte in the name, which is not an
                # OSError and would otherwise escape onto the keystroke.
                return None
            # Bounded by the INGEST ceiling, not the attachment budget. Those
            # are different bounds (see `MAX_CLIPBOARD_READ_BYTES`) and using
            # the smaller one here refused files the resize was about to make
            # attachable — the same mistake U1 found on the clipboard route,
            # left behind on this one. It produced a contradiction between two
            # of this feature's own paths: one 8.6 MB screenshot attached as
            # `[Image #1, 1568x523 ↓]` via Cmd+V and was refused via Finder
            # Cmd+C, which lands here (round 3, D12).
            #
            # The gate itself stays, and stays BEFORE the read, because that is
            # what it was for: a 601 MB file behind a valid PNG header took
            # peak RSS to 618 MB before the cap fired, and `open()` on a FIFO
            # blocks forever on the event loop. Both are still closed; only the
            # threshold moves to the bound that is actually about ingest.
            if not S_ISREG(stat.st_mode) or stat.st_size > MAX_CLIPBOARD_READ_BYTES:
                return None
            # An EARLY gate, not the authoritative one: `_attach_image_bytes`
            # sniffs again below, and that second sniff is what actually decides
            # sendability for both routes. This one exists to avoid reading a
            # 4 MB file that was never going to be attachable — a header read of
            # 64 KB is much cheaper than the whole file.
            #
            # `sendable` and not merely "recognised": HEIC sniffs fine and no
            # provider will take it, so attaching it would trade a readable
            # path in the prompt for a 400 later in the turn.
            info = sniff_image_file(path)
            if info is None or not info.sendable:
                return None
            try:
                data = Path(path).read_bytes()
            except (OSError, ValueError):
                return None
            if len(data) > MAX_CLIPBOARD_READ_BYTES:
                # The stat above is the real gate; this catches a file that grew
                # between the two calls. Same ceiling as the stat, for the same
                # reason: `_attach_image_bytes` applies the ATTACHMENT cap after
                # bounding, which is the only place it belongs.
                return None
            payloads.append(data)

        return await self._attach_image_bytes(payloads)

    async def _attach_image_bytes(self, payloads: list[bytes]) -> str | None:
        """Bound each payload, attach it, and return the markers it earned.

        The shared tail of BOTH ingestion routes — a path in the paste text and
        the system clipboard — so the two cannot drift. They must produce byte
        for byte the same marker, apply the same bound, and honour the same
        all-or-nothing rule, because from the user's side they are one gesture
        (``Cmd+V`` on a screenshot) that merely takes different roads depending
        on which terminal is running. Two copies of this tail is exactly how
        one route would quietly start attaching unbounded bytes.

        ``None`` means nothing was attached, and NOTHING has been mutated: the
        loop below completes every bound before a single marker is issued, so a
        refusal in the third image cannot leave the first two attached with
        markers the caller then discards.

        Sniffs the BYTES rather than trusting the caller. The path branch has
        already sniffed the file, and the clipboard backend already knows what
        it asked for, but this is the last gate before an ``ImageContent``
        reaches the history, and an unsendable block there is not a failed
        paste — it is a session that answers every later prompt with the same
        provider 400 (see :mod:`local_operator.imaging`).
        """
        loaded: list[tuple[ImageContent, str]] = []
        for data in payloads:
            info = sniff_image(data)
            # `sendable` and not merely "recognised": HEIC sniffs fine and no
            # provider will take it, so attaching it would trade a readable
            # path in the prompt for a 400 later in the turn.
            if info is None or not info.sendable:
                return None
            # BOUND before attaching, in a thread. The bytes are whatever the
            # screen produced, and a provider refuses an image over 2000 pixels
            # on its long edge as soon as the request carries more than twenty
            # of them (see local_operator.imaging). Forwarding verbatim was
            # therefore not "lossless", it was a delayed fault: a 2206x266
            # paste sat harmlessly in the history for a hundred turns and then
            # wedged the session permanently the moment the twenty first
            # screenshot arrived, because the block is in the HISTORY and every
            # later request — including the compaction that is supposed to be
            # the escape hatch — re-sends it and earns the same 400.
            #
            # `to_thread` and not an inline call: this runs on the keystroke
            # that pasted, and a 20 MP screenshot decodes in ~315 ms.
            try:
                payload, wire_mime, _summary = await asyncio.to_thread(
                    bound_image_for_model, data, info
                )
            except ValueError:
                # Undecodable, a decompression bomb, or too large to send with
                # no decoder available. A text paste of the path is the honest
                # outcome: the user keeps what they pasted and can see it was
                # not attached, where a silently dropped attachment is the shape
                # nobody notices until the model answers about nothing.
                return None
            if len(payload) > MAX_ATTACHMENT_BYTES:
                # AFTER the bound, which is the only place this cap belongs.
                # Applied to the SOURCE bytes it refuses images the resize was
                # about to make attachable: a Retina screenshot is 8.4-8.5 MB
                # on the pasteboard and 0.28 MB once bounded, so a pre-bound
                # gate discarded the exact gesture this feature exists for
                # (review round 1, U1). What must not reach a provider is the
                # payload actually sent, and this is it.
                return None
            loaded.append(
                (
                    ImageContent(
                        data=base64.b64encode(payload).decode("ascii"),
                        mime_type=wire_mime,
                    ),
                    # The marker reports what was ATTACHED, not what was on the
                    # clipboard or on disk. A marker reading 2560x1440 beside a
                    # 1024x576 attachment is a receipt for something that was
                    # never sent, and the whole point of the dimensions is that
                    # the user can check them at a glance.
                    _bounded_dimensions(payload, info),
                )
            )
        if not loaded:
            return None

        # From the BUFFER, immediately before issuing. Every OTHER seam derives
        # the counter, but issuance read it blind, so text carrying a marker
        # that arrived as TEXT — a prompt drag-copied out of the transcript and
        # pasted back to re-run it, which is a gesture this branch built — was
        # invisible to the counter, and the next paste re-issued a number
        # already on screen. The chip then landed on last turn's marker while
        # the real attachment rendered as prose (design round 18, D4). Deriving
        # here as well means a draft can never hold the same number twice.
        self._sync_next_marker()
        markers = []
        for image, dimensions in loaded:
            index = self._next_marker
            self._next_marker += 1
            # The dimensions are for the USER, not the model — the model gets
            # the pixels. They are what makes the marker checkable at a glance:
            # "1568x200" is recognisably the screenshot just taken, where a
            # bare "[Image #3]" could be anything. Omitted rather than faked
            # when the header did not carry them.
            marker = f"[Image #{index}, {dimensions}]" if dimensions else f"[Image #{index}]"
            # Recorded with the image, not derived later: this exact string is
            # what tells the app's own citation apart from a copy of it.
            self._attachments[index] = Attachment(image, marker)
            markers.append(marker)
        return " ".join(markers) + " "

    # -- collapsing a large paste ---------------------------------------------
    def _overflows_composer(self, pasted: str) -> bool:
        """Would ``pasted``, spliced at the selection, overrun the field badly?

        Measured as WRAPPED ROWS of the PROSPECTIVE buffer - what the composer
        would hold after the paste - not as a line or character count. A
        character count is width-dependent and therefore wrong at both ends:
        the field overflows at 576 characters on an 80-column terminal and at
        1,536 on a 200-column one, so any stored number is nearly 2x too
        permissive on one and too eager on the other. Rows ask the question the
        user actually has ("does my draft still fit?") and follow the tcss on
        their own if ``max-height`` ever moves.

        PROSPECTIVE, because the fragment alone is the wrong subject: six lines
        pasted into a draft already holding twenty overflows the field just as
        surely, and the user loses their question just the same.

        SHORT-CIRCUITED, and this is the performance-critical part.
        ``WrappedDocument`` wraps every line eagerly, so building a prospective
        one costs a second O(total chars) pass - fine at 20k lines, wasteful on
        a 10 MB paste. The predicate is a boolean, so the count starts from the
        widget's own already-computed ``wrapped_document.height`` and stops the
        moment it exceeds the budget: O(rows) on exactly the pastes where cost
        would matter. It uses the same tab expansion ``_marker_cells`` applies,
        so the count and the paint agree about how wide a line is.
        """
        width = self.wrap_width
        if width <= 0:
            # No soft wrap (or not yet laid out): there is no row budget to
            # overrun, and dividing by it below would raise.
            return False
        # The rows already on screen. The pasted text REPLACES the selection, so
        # a paste over a selected range is measured a little high - it cannot be
        # measured exactly without wrapping the prospective document, which is
        # the O(n) pass this avoids, and erring high only means a paste that
        # would have exactly filled the field collapses.
        rows = self.wrapped_document.height
        # The paste's OWN rows, tracked separately. Two conditions have to hold
        # together - see :data:`MIN_PASTE_ROWS` - and the running total cannot
        # answer the second one because it has the draft baked into it.
        pasted_rows = 0
        for line in pasted.splitlines() or [pasted]:
            # `or 1`: an empty line still occupies one row.
            cells = cell_len(expand_tabs_inline(line, self.indent_width))
            pasted_rows += max(1, -(-cells // width))
            rows += max(1, -(-cells // width))
            if rows > COLLAPSE_ROWS and pasted_rows >= MIN_PASTE_ROWS:
                # Still short-circuits on the pastes where cost matters: the
                # floor is reached within the first few lines of any paste big
                # enough to be worth collapsing, so this exits early for exactly
                # the same inputs it did before.
                return True
        return False

    def _collapse_paste(self, pasted: str) -> str | None:
        """Collapse a large text paste to a marker, or ``None`` to insert it raw.

        ``None`` is the common case and must stay cheap: an ordinary paste falls
        through to ``TextArea``'s own handling, byte for byte as before.

        NEVER collapses a PATH-SHAPED paste, whatever its size. That branch is
        the dangerous one: :meth:`_attach_pasted_images` returns ``None`` both
        for "not an image" and for "refused", so a 40-file drag where one file
        is a PDF lands here as 40 lines of text under the all-or-nothing rule -
        and hiding the very paths the user needs in order to see what went wrong
        would make this feature complicit in the mistake (design round D5). A
        deliberate 40-path paste should stay readable too, so the guard is right
        for the unrefused case as well. See :func:`_looks_path_shaped` for why
        that guard is not :func:`_pasted_paths` itself.
        """
        if not pasted or _looks_path_shaped(pasted) or not self._overflows_composer(pasted):
            return None
        # NEWLINES NORMALISED HERE, and nowhere else, because this payload is
        # the one that BYPASSES the document. Textual normalises CRLF for text
        # that goes through the buffer (verified against textual 8.2.8: pasting
        # `a\r\nb` yields the two lines `a`, `b` and the text `a\nb`), but a
        # collapsed payload is held in the map and spliced back in at submit, so
        # a raw `\r\n` would reach the model for the first time BECAUSE the
        # paste was large. Normalising keeps collapsed and uncollapsed pastes
        # delivering identical bytes - it preserves today's behaviour rather
        # than changing it.
        #
        # Deliberately nothing else: no NFC, no tab expansion, no control-
        # character stripping. Every one of those would change what the model
        # receives versus an uncollapsed paste today, which is a separate change
        # with its own evidence (see the paste-sanitisation follow-up).
        payload = pasted.replace("\r\n", "\n").replace("\r", "\n")
        # From the BUFFER, immediately before issuing, for the reason
        # `_attach_image_bytes` records: a marker that arrived as TEXT is
        # invisible to the map, and numbering over it hands out a number already
        # standing on screen (design round 18, D4). Images and pastes share one
        # number space, so this counts both.
        self._sync_next_marker()
        index = self._next_marker
        self._next_marker += 1
        marker = f"[Paste #{index}, {_paste_label(payload)}]"
        self._attachments[index] = PastedText(payload, marker)
        # The trailing space matches the image branch: it separates the marker
        # from whatever the user types next, and `_delete_marker_past_spaces`
        # already knows to cross it for ctrl+w (design round 22, D13).
        return marker + " "

    # -- command completion -------------------------------------------------
    def edit(self, edit: Edit) -> EditResult:
        """Every operator buffer mutation funnels through here — resync the picker.

        Hooking the two mutation funnels (:meth:`edit` for inserts and deletes,
        :meth:`load_text` for whole-buffer replacement) keeps the picker exact
        for keystrokes, pastes, and history navigation alike, and does it
        synchronously.

        NOT undo/redo: Textual calls ``edit.undo``/``edit.do`` directly and
        never reaches this override, so neither the picker nor the credential
        mirror runs for them. Measured, not assumed, and unchanged from before
        the credential work (review round 2, R6). This docstring previously
        listed ``undo`` as one of the things it hooks, which was never true.

        Listening for ``TextArea.Changed`` instead would put the picker one
        message-loop tick behind the buffer, which is the tick in which Enter
        decides whether to complete.
        """
        # Only a REMOVAL can uncite an attachment, and only the attachments it
        # touched. Both halves are measured BEFORE the edit, because afterwards
        # the range is gone and the citation positions have moved.
        touched = self._attachments_touched_by(edit)
        # Select-to-overwrite is the commonest edit in any input, and when it
        # follows a copy it falsifies the copy's receipt: the user drags a word
        # to replace it, types, and a receipt asserting a copy of characters
        # that no longer exist sits on screen for another five seconds (design
        # round 1, D3). The clipboard keeps what it took — that is what a copy
        # IS, and silently un-copying would be worse — but the CLAIM is retired
        # the moment its subject is edited away.
        stale_receipt = self._copied
        # A buffer mutation means the hand has left the mouse, so the barren
        # click is over whatever the window still says (R3-3). This is the
        # keystroke seam, and it covers paste and history recall too, because
        # they funnel through here as well.
        self.retire_barren_click()
        # Measured BEFORE the edit for the same reason the citation spans are:
        # afterwards there is no way to tell a first keystroke from the tenth.
        was_empty = not self.text.strip()
        # THE HELD SECRET IS MIRRORED ON THE SAME EDIT THAT MOVES ITS MASK
        # CELLS. Computed from OLD offsets (the mapping only exists while the
        # buffer still holds the cells the value stands for) and applied BEFORE
        # the edit runs, which is load-bearing rather than tidy: `super().edit()`
        # sets the selection inside `edit.after()`, which fires
        # `_credential_caret_left_span` — so a value updated afterwards would be
        # measured against the NEW caret while still the OLD length, and the
        # watcher would read the caret as having left the span and abandon the
        # capture. Measured when this was ordered the other way: every character
        # after the first landed in the buffer as PLAINTEXT.
        mirror = self._credential_edit_mirror(edit)
        if mirror is not None:
            self._credential_typed = mirror
        result = super().edit(edit)
        if stale_receipt:
            self._copied = False
            self.post_message(EditorCopyStale())
        if was_empty and self.text.strip():
            # Edge-triggered: the draft just began. A viewer takes this as its
            # cue to start a runtime while the user is still typing.
            self.post_message(EditorDraftStarted())
        self._sync_picker()
        # AFTER the picker, on the same funnel and for the same reason: the arm
        # is derived from the buffer, so deriving it anywhere but here would
        # leave it a message-loop tick behind the text — and that tick is the
        # one in which a paste decides whether it is a secret.
        #
        # SUSPENDED while a credential exit performs its own edit: the cancel's
        # `replace()` funnels through here, and re-deriving from the buffer it
        # is halfway through rewriting re-armed and re-opened the capture the
        # cancel had just closed (R1/U2). Skipped rather than reordered, because
        # the arm must still be derived on the operator's own edits.
        if not self._suspend_credential_sync:
            self._sync_credential_arm()
            # THE OPENING SPACE, asked on the funnel BOTH routes converge on. The
            # hand-typed space and the trailing space `_apply_command` appends when
            # a picker row is accepted are the same insertion at the same offset, so
            # asking here is what makes the two routes identical by construction
            # rather than by two call sites agreeing. Asking in `_on_key` instead
            # would have covered only the typed route and left the completion route
            # silently unmasked — which is exactly the shape of the defect being
            # fixed, one level down.
            #
            # After `_sync_credential_arm`, because the arm's span is what the
            # open is checked against and the space is the character that just
            # extended it.
            if self._credential_typing is None and self._credential_arm is not None:
                self._open_credential_typing()
        if touched:
            self._release_uncited(touched)
        return result

    def _attachments_touched_by(self, edit: Edit) -> list[int]:
        """Which attachments a pending edit could plausibly uncite.

        ONE rule: the removal's range overlaps the citation's span. Empty for a
        pure insertion, because adding text cannot remove a citation and
        sweeping there would adjudicate a marker the user is typing through -
        every printable character breaks the grammar while it is being typed
        into.

        There was a second clause - release an ALREADY uncitable attachment
        when the cut text names its number, so the map could not keep an image
        no text can reach. It is gone, because a text test cannot tell the
        damaged marker the user is clearing away from ordinary prose that
        happens to say `#1`, and in a draft about images that is ordinary prose.
        Deleting `screenshot #1 from yesterday` destroyed a repairable
        attachment, irreversibly, since a retyped marker may not revive it
        (review round 26).

        The cost of dropping it is that an attachment whose marker was damaged
        and then cleared away stays in the map, uncited and unsent, until the
        draft is submitted or cleared. It is invisible and it is never sent;
        the only way to reach it is to type its number, which is `cite`'s
        documented fallback and the residual already recorded there. Holding an
        image nobody can see is a smaller wrong than destroying one the user
        is halfway through repairing.
        """
        if edit.from_location == edit.to_location or not self._attachments:
            return []
        top, bottom = sorted((edit.from_location, edit.to_location))
        cut = self.get_text_range(top, bottom)
        if not cut:
            return []
        start = self._offset_at(*top)
        end = start + len(cut)
        text = self.text
        touched: list[int] = []
        for index, attachment in self._attachments.items():
            span = cite(text, index, attachment)
            # SPAN overlap, and the span comes from `cite` rather than from
            # `len(attachment.marker)`. Two separate lessons: a containment test
            # missed a tail delete, because the head stays outside the cut
            # (design round 24, D16); and measuring with the RECORDED marker's
            # length misjudged a citation the user had lengthened, so a cut past
            # the old end escaped the test and reopened D16 (round 26).
            if span is not None and start < span[1] and span[0] < end:
                touched.append(index)
        return touched

    def recall_state(self) -> RecallState:
        """Where the user is in prompt-history recall, plus the stash it hides.

        Captured beside the draft when a sidebar switch parks a session.
        Without it, Up×2 in A, switch to B, switch back and Down would
        "restore" whatever stash B had left in the one shared editor — the
        other session's draft — because ``_history_index``, ``_draft`` and
        ``_draft_attachments`` all lived only on the widget. The list itself
        (``_history``) stays editor-global: shell-history semantics, and the
        clamp in :meth:`restore_recall_state` covers the case where more
        prompts were submitted meanwhile and the indices shifted.
        """
        return RecallState(
            index=self._history_index,
            stash=self._draft,
            stash_attachments=dict(self._draft_attachments),
        )

    def restore_recall_state(self, state: RecallState) -> None:
        """Re-enter recall exactly where the parked session left it.

        Called AFTER ``load_text`` has put the session's own text back, so a
        session that was not navigating is untouched. An index past the end
        of the (possibly shorter — the cap pops from the front) list exits
        navigation rather than pointing at a prompt that has moved: the user
        sees their draft, which is the honest state, instead of a recalled
        entry that is not the one they were looking at.
        """
        if state.index is None:
            self._history_index = None
            self._draft = ""
            self._draft_attachments = {}
            return
        if not self._history or state.index >= len(self._history):
            self._history_index = None
            self._draft = ""
            self._draft_attachments = {}
            return
        self._history_index = max(0, state.index)
        self._draft = state.stash
        self._draft_attachments = dict(state.stash_attachments)

    def load_text(self, text: str) -> None:
        """Whole-buffer replacement — the OTHER mutation funnel.

        ``edit()`` does not run for this path (Textual's ``text`` setter calls
        ``load_text`` directly), so the copy receipt has to be stood down here
        too. Without it the flag survived every submit, ``/clear``, history
        step and ``begin_model_query``, and the next keystroke — whenever it
        came — withdrew whatever receipt happened to be on screen by then
        (review round 2, F5).

        No ``EditorCopyStale`` is posted: replacing the buffer is not the user
        editing the text their receipt describes, and the card, if it is still
        up, is about a copy that remains perfectly true.
        """
        self._copied = False
        # The FIFTH retirement seam, for the same reason the receipt is stood
        # down here: this funnel bypasses ``edit()`` entirely, so the keystroke
        # seam never runs for it. A barren claim raised just before an Up-arrow
        # history recall, a ``/clear``, or a compaction/aside/steer hand-back
        # therefore survived a whole-buffer swap and absorbed the next Ctrl+C —
        # aimed at text the click had never seen (agent review round 4, R4-1).
        # One no-op press rather than a lost draft, but the claim is wrong the
        # instant the buffer it described is gone, so it ends here too.
        self.retire_barren_click()
        super().load_text(text)
        # Suppressed by :meth:`_set_text_and_caret`, which moves the caret AFTER
        # this returns and then syncs ONCE at the final position. Without the
        # guard this sync runs with the caret still at the origin: for a
        # completion that leaves an argument (``/team security ``) it sees no
        # active command there, NULLS ``_argument_command``, and the later
        # caret-anchored sync then re-posts ``ArgumentQueryOpened`` — whose app
        # handler calls ``set_notice("")`` and erases the U1/U2 parked-caret hint
        # the editor set for /team·/agent (design review round 3, D5). One sync at
        # the right place is both correct and cheaper.
        if not self._suspend_picker_sync:
            self._sync_picker()
        # A whole-buffer replacement ENDS an arm, it never carries or moves
        # one. This funnel is precisely "text that did not come from the
        # operator's keystrokes" — a history recall, a restored draft, a
        # `/reload` hand-back, a sidebar session switch — and the arming
        # gesture is something the operator TYPES. Re-syncing here instead let
        # a latched arm re-anchor onto whatever `/credential` the arriving text
        # happened to contain, so a recalled prompt that merely MENTIONED the
        # command swallowed the next ordinary paste as a secret, unrecoverably
        # (review round 2, R6b/R6c; QA round 2, Q4).
        #
        # Disarming rather than syncing is also the conservative half of the
        # pair: it fails toward "not armed", where a paste lands as ordinary
        # text the operator can see and re-do. `clear_content` already draws
        # this exact line for submit and `/clear`, and the reason is the same —
        # the arm belongs to the text that armed it.
        #
        # `_set_text_and_caret` is NOT exempted. It funnels the completions,
        # which replace the buffer for `/team`, `/model` and friends; a
        # completion is not the arming gesture either, and letting one preserve
        # an arm would reopen the migration route through a second door.
        #
        # A TYPED CAPTURE ENDS HERE TOO, and it is ABANDONED rather than
        # cancelled: the buffer is being replaced wholesale, so restoring the
        # plaintext would write a secret into a document the operator is in the
        # middle of navigating away from — into a recalled prompt, or a draft
        # about to be stored. The held value is dropped instead, which is the
        # only outcome that cannot disclose it. This must run BEFORE the text is
        # gone, and it does: the state is closed here on the same call.
        self._abandon_credential_typing("gone")
        self._disarm_credential("gone")

    def _caret_offset(self) -> int:
        """The caret as a whole-buffer offset, for the slash parsers.

        Inline detection keys on WHERE the caret is: which slash token the user
        is editing depends on it, so every parse the picker runs is anchored
        here rather than at the end of the buffer. Reuses the same
        ``_offset_at`` the attachment chips measure with, so a CRLF buffer a
        paste carried in is counted the same way in both places.
        """
        row, column = self.selection.end
        return self._offset_at(row, column)

    def _set_text_and_caret(self, text: str, caret_offset: int) -> None:
        """Replace the buffer and park the caret, then re-derive the pickers.

        The ``text`` setter re-syncs the picker BEFORE the caret has moved (it
        runs inside ``load_text``, and ``move_cursor`` comes after), so with
        caret-anchored detection that sync reads the OLD caret position — for a
        completion, the origin, which names the wrong token or none. Every
        completion therefore has to re-sync once the caret is where the
        completion put it; funnelling that through one helper is what keeps the
        rule from being forgotten at one of the several completion sites.

        The setter's own sync is SUPPRESSED (not merely repeated): a stray
        origin-anchored sync does not just waste work, it nulls
        ``_argument_command`` and makes the final sync look like a fresh argument
        opening, which re-fires ``ArgumentQueryOpened`` and wipes an editor-set
        notice (D5). So exactly one sync runs, at the final caret.
        """
        self._suspend_picker_sync = True
        try:
            self.text = text
            self.move_cursor(self._location_at_offset(caret_offset))
        finally:
            self._suspend_picker_sync = False
        self._sync_picker()
        # THE ARM IS RE-DERIVED AT THE SETTLED CARET, and only here, for exactly
        # the reason the picker is: `load_text` DISARMS (deliberately — arriving
        # text must never inherit an arm), and it runs with the caret still at
        # the origin, so a completion that just wrote `/credential ` ended with
        # no arm at all. That is why accepting the picker row produced no chip
        # and leaked: the gesture was complete on screen and the state said
        # otherwise.
        #
        # Safe against the migration route `load_text`'s disarm exists to close.
        # That route is about an arm SURVIVING a buffer swap and re-anchoring
        # onto a token the operator never typed; this re-derives from scratch at
        # the caret the completion just placed, using the same `CREDENTIAL_ARM`
        # end-of-line rule a hand-typed token must satisfy. So a recalled prompt
        # or a restored draft still cannot arm — neither routes through here, and
        # neither leaves the caret at the end of a `/credential` token.
        self._sync_credential_arm()
        # The completion's own trailing space is the opening delimiter, and it
        # was inserted by the buffer replacement above rather than by `edit()`,
        # so the funnel that normally opens the capture never saw it. Asking here
        # is what makes the accepted-completion route land in the SAME masked
        # state as the hand-typed one.
        if self._credential_typing is None and self._credential_arm is not None:
            self._open_credential_typing()

    def _location_at_offset(self, offset: int) -> tuple[int, int]:
        """A whole-buffer ``offset`` as a ``(row, column)`` document location.

        The inverse of :meth:`_offset_at`, so a completion that computed WHERE to
        put the caret as an offset (the splice point of an inline command) can
        hand it back to ``move_cursor``. Walks lines counting the document's own
        separator, matching ``_offset_at`` exactly, so the two agree on a CRLF
        buffer a paste carried in. Clamped so a stale offset lands at the buffer
        end rather than raising.
        """
        separator = len(self.document.newline)
        remaining = max(0, offset)
        for row in range(self.document.line_count):
            length = len(self.document.get_line(row))
            if remaining <= length:
                return row, remaining
            remaining -= length + separator
        return self._end_of_buffer()

    def _splice_command(self, token_start: int, token_end: int) -> None:
        """Remove the ``[token_start, token_end)`` command token from the draft.

        The heart of "a command run mid-text is removed from the text where it
        was entered": the user typed a message and then a ``/command`` to route
        it, so once the command runs the token has done its job and must not be
        left sitting in the prose that is about to be sent. One adjoining
        whitespace character is removed with it — the space or newline the user
        typed to set the command apart from the message — so ``fix this /team``
        becomes ``fix this`` rather than ``fix this ``, ``/team fix this``
        becomes ``fix this`` rather than `` fix this``, and a command on its OWN
        line above a draft collapses that line away instead of leaving a blank
        one. The PRECEDING separator is preferred (that is the one the inline
        gesture adds — a space before an appended command, a newline above a
        message); the following one is taken only when the token opened the
        buffer.
        """
        text = self.text
        start, end = token_start, token_end
        if start > 0 and text[start - 1] in " \t\n":
            start -= 1
        elif end < len(text) and text[end] in " \t\n":
            end += 1
        self.text = f"{text[:start]}{text[end:]}"
        self.move_cursor(self._location_at_offset(start))

    def _picker_phase(self) -> str | None:
        """Which list the caret is currently inside, or ``None``.

        ``"file"`` while :func:`at_token` matches, ``"argument"`` while
        :func:`slash_argument` matches, ``"command"`` while
        :func:`slash_context` matches, ``None`` otherwise. Used by
        :meth:`_sync_picker_if_phase_changed` so a caret move that stays
        inside one phase does not re-open an Esc-dismissed list.

        ``"file"`` is the FOURTH answer and it is mutually exclusive with the
        other three for the cheapest possible reason: a boundary ``@`` is not a
        boundary ``$`` and not a boundary ``/``. The sigils are distinct
        characters, so no buffer position can open two of these tokens at once
        and the order below decides only who is ASKED first, never who wins.

        The three answers are still mutually exclusive, but the claim alone no
        longer delivers that. A prompt command's claim is now PARTIAL: a ``$``
        inside ``/team delivery …`` does open a skill token. What keeps the
        phases disjoint is ``_skill_argument_floor``, which refuses the NAME
        SLOT — while ``/team del`` is being typed there is no skill token at
        all, so the roster list answers alone and cannot be hijacked. Past the
        name the argument is free text, where the roster list has nothing to
        say. The order below therefore still decides only who is ASKED first,
        never who wins.
        """
        cursor = self._caret_offset()
        # Asked first because it is the cheapest parse of the four and cannot
        # collide with them: `at_token` matches only a boundary `@`, a character
        # none of the other three parsers reads as a sigil.
        if at_token(self.text, cursor) is not None:
            return "file"
        # Checked FIRST and short-circuiting, but the reason is no longer "a `$`
        # is anchored at offset 0": it is inline now, so `/team ops $research`
        # puts both sigils on one line. `skill_token` takes the recognised
        # vocabulary and declines whenever a terminated command has CLAIMED the
        # caret's position, which is the same claim `slash_context` and
        # `slash_argument` resolve their own nested slashes with. The two answers
        # are therefore disjoint by construction, and this order only decides who
        # is asked first — not who wins.
        if (
            skill_token(
                self.text,
                cursor,
                self._command_names,
                self._prompt_command_names,
                self._name_prompt_commands,
            )
            is not None
        ):
            return "skill"
        if (
            slash_argument(self.text, self._argument_commands, cursor, self._command_names)
            is not None
        ):
            return "argument"
        if slash_context(self.text, cursor, self._command_names) is not None:
            return "command"
        return None

    def _latched_picker_at_caret(self) -> bool:
        """Whether the list the CARET is inside is holding an Esc.

        The U13 no-op's gate. Latch state alone is not enough (code review
        round 1, R1): R10 made the model latch survive until the buffer holds
        no `/model` token *anywhere*, so `is_dismissed()` stays true while the
        user goes on to type something unrelated. Answering "is the caret
        inside the latched list's own phase?" keeps U13's no-op exactly where
        it belongs — the token the Esc was pressed over — and lets every other
        Tab through, including a live command picker on a second line and the
        literal indent in plain prose.

        Each latch is asked about with the SAME parse that decides whether its
        own list is live, so this cannot drift from what the user sees. The
        model list is driven by ``slash_argument`` over ``MODEL_COMMANDS`` in
        :meth:`_sync_picker` — deliberately not by :meth:`_picker_phase`, whose
        ``"argument"`` answer covers ``_argument_commands`` and reports ``None``
        on a `/model` argument, because the model list is a separate widget
        with its own vocabulary.

        ``self._picker`` is asked with ANY non-``None`` phase, not just
        ``"command"`` (round 2, R14). That widget serves FIVE lists — the
        command word, an argument list (`/theme `, `/effort `, `/login `,
        `/mcp `, `/team `…), the `$skill` list, the `@path` list and the
        loading reserve — and every one of them can hold an Esc. The `@path`
        list cost this site NO edit, which is the point of asking a total
        question: it became live the moment :meth:`_picker_phase` learned to
        answer ``"file"``. Narrowing the question to the
        command word answered it for one list and returned the other three to
        the literal-whitespace corruption U13 exists to prevent: `/theme d`
        became `/theme d    `. ``_picker_phase()`` returning non-``None`` is
        precisely "this widget's list is live at the caret", which is the same
        question the model half asks of its own parse — one rule for both
        pickers rather than a per-phase allowlist that the next new list would
        silently fall out of.

        The model half is asked at the caret's LINE END rather than at the
        caret, which is the same question :meth:`_text_holds_model_token` asks
        and for the same reason (R10): the terminating space of `/model ` sits
        OUTSIDE the argument span, so a caret resting on it — where a single
        `←` after Esc puts it — reads as having left the command and would let
        Tab fall through to ``TextArea`` and type into the query U13 exists to
        protect. Scoping to the line rather than to the buffer is what keeps
        R10's sticky latch from swallowing Tab everywhere else (R1): line 1's
        Esc has no claim on a `/them` the user is typing on line 2.

        What is left over is PLAIN PROSE, and only plain prose: a caret that no
        parse claims returns ``False`` and Tab keeps its ordinary
        ``TextArea`` meaning — the literal indent. A `$skill` token and another
        command's argument are NOT in that leftover; R14 moved both under
        ``self._picker`` above, so each is answered by its own list's latch
        rather than falling through. That is the intended split: every live
        list holds its own Esc, and the only Tab that still reaches the buffer
        is one pressed where no list exists.
        """
        text = self.text
        cursor = self._caret_offset()
        newline = text.find("\n", cursor)
        line_end = len(text) if newline == -1 else newline
        if slash_argument(text, self.MODEL_COMMANDS, line_end, self._command_names) is not None:
            return self._model_picker.is_dismissed()
        if self._picker_phase() is not None:
            return self._picker.is_dismissed()
        return False

    def _picker_sync_key(self) -> tuple[str | None, str | None]:
        """The parse state a picker re-derivation is a function of: (phase, QUERY).

        The phase alone is not that state, and this function exists because
        assuming it was one is design round 1's D1. `@README.md` and `@src/`
        are both phase ``"file"``, so a caret that moves between them is
        ``"file" -> "file"``, and a gate reading only the phase left the
        previous token's rows on screen under the caret's token. Enter then
        acted on a row that cannot be accepted at this caret —
        ``_file_row_is_already_in_the_buffer`` is False — so control fell
        through to the ordinary submit and the draft went out; the same staleness
        on a caret-only move into the second token (a click, `home`/`end`, or an
        `up`-recall, none of which is a paste — a paste re-derives at the caret
        it leaves) rewrote the draft into ``@src/README.md``, a path that does
        not exist, silently.

        The QUERY rather than the directory it contains, because the directory
        is only half of what the rows are a function of: `sync_files` fills them
        from the directory's scan and then matches them against
        `split_token(token.query)[1]`, the caret token's NAME query
        (`command_picker.py:1848`). A directory-only key — this function's first
        form, and round 1's R1 — left a second, narrower no-op: two tokens in
        the SAME directory are one directory and two different row sets. Typed
        `@src/app.py and @src/ed`, then a caret-only move back into
        `@src/app.py`, is ``"file" -> "file"`` and ``"src/" -> "src/"``, so the
        gate stayed shut and the list went on offering `editor.py` — the token
        the caret LEFT — under a caret inside `app.py`. A mouse click on one of
        those rows then rewrote the reference the caret was in
        (`@src/editor.py and @src/ed`), silently, with nothing sent and no
        notice. The query answers both halves, so one parse still answers the
        whole key.

        It is also the axis the picker itself dismisses on: for FILE mode
        `_apply` is handed `split_token(token.query)[1]`, the NAME part, and
        clears Esc's "not now" when that moves. So the gate is now at least as
        fine as the question the widget answers — it cannot be coarser than the
        thing it is guarding — and the one case where it is finer (same name,
        different directory) resolves the way the picker already wanted: the
        dismissal is kept rather than undone.

        CONTAINMENT is what keeps a dismissal a dismissal, and it survives:
        the query is the token's TEXT, not the caret's offset within it, so a
        motion inside one token does not move the key. Only crossing into a
        token whose text differs does — a different question, not a dismissal
        being undone.

        ``None`` for the query outside an `@` token, which is every other
        phase: the three slash parses and the `@` parse are mutually exclusive
        by construction (`_picker_phase` asks `at_token` FIRST and returns
        ``"file"`` whenever it matches), so a non-`@` phase cannot hide a
        query and a `@` phase cannot hide behind one.
        """
        token = at_token(self.text, self._caret_offset())
        if token is not None:
            return "file", token.query
        return self._picker_phase(), None

    def _sync_picker_if_phase_changed(self) -> None:
        """Re-sync the picker only when the caret crossed a parse phase, or an `@` token.

        The #393 reopen (`end` after `home` on `/mcp `) is a phase change:
        column 0 is outside the argument, the end of the line is inside
        it. A motion that stays in the same phase — arrows inside a word,
        `shift+up` with a model list dismissed — must not call
        :meth:`_sync_picker`, because that helper treats a matching query
        as "show the list" and would undo Esc.

        The caret's `@` TOKEN is in the key for the reason
        :meth:`_picker_sync_key` records: a caret move that stays inside `@`
        tokens is a phase no-op, and the rows follow the token's directory AND
        its name query — so the key is the query, which answers both.
        The Esc property above is unaffected — arrows inside one token change no
        half of the key, and crossing into a token with different text moves the
        caret into a genuinely different candidate set, which is a new question
        rather than a dismissal being undone.
        """
        if self._picker_sync_key() == self._picker_key_at_last_sync:
            self._sync_ghost()
            return
        self._sync_picker()

    def _sync_picker(self) -> None:
        """Re-derive EVERY list from the buffer.

        The buffer is the single authority, so no picker holds state another could
        contradict: `slash_context` is live while the command word is open and
        `slash_argument` takes over on the terminating space, which makes "exactly
        one list is showing" a property of the parse rather than a rule the widgets
        have to cooperate on. The command picker serves both the word and a
        provider argument, so the branch below is which LIST it derives, not which
        widget is visible.

        Every parse is anchored at the CARET (:meth:`_caret_offset`): inline
        detection means "which slash token is active" is a question about where
        the caret sits, not just what the buffer contains.
        """
        cursor = self._caret_offset()
        # The `@path` list is derived first, for the reason `_picker_phase`
        # gives: `@` is a character no other parser here reads as a sigil, so
        # this branch cannot take a token another list wanted.
        file_token = at_token(self.text, cursor)
        if file_token is not None:
            # Re-posted on a DIRECTORY change, not once per token. This is the
            # `RefreshArgumentChoices` problem in a new place: that message
            # exists because a two-level argument's choice set changes while the
            # command word stands still, and a file token does the same thing —
            # `@src/` then `sub/` is the same token and a different directory.
            # Keying the latch on the token alone (what the `$` branch below can
            # safely do, because a session has one skill vocabulary) would list
            # the parent forever.
            directory = split_token(file_token.query)[0]
            if self._file_choices_requested != directory:
                self._file_choices_requested = directory
                self.post_message(FileQueryOpened(directory))
            self._picker.sync_files(self.text, cursor)
            self._picker_key_at_last_sync = self._picker_sync_key()
            self._sync_ghost()
            return
        # Left the token: the next `@` asks for rows again, so a file created
        # between two references is not invisible for the rest of the session.
        # `None` rather than `""` because `""` is a REAL directory here — the
        # cwd, what a bare `@` scans — and using it as the "nothing requested"
        # value would suppress the post for the most common token of all.
        self._file_choices_requested = None
        # The `$skill` list is derived before either slash list, and the
        # arbitration that makes that safe is inside the parse rather than in
        # this ordering — see `_picker_phase`: an inline `$` sitting in an
        # engaged command's argument is claimed by that command and never
        # answers here. The rows themselves are pushed by the app
        # (SkillQueryOpened), exactly as an argument list's are.
        if (
            skill_token(
                self.text,
                cursor,
                self._command_names,
                self._prompt_command_names,
                self._name_prompt_commands,
            )
            is not None
        ):
            if not self._skill_choices_requested:
                self._skill_choices_requested = True
                self.post_message(SkillQueryOpened())
            self._picker.sync_skills(self.text, cursor)
            self._picker_key_at_last_sync = self._picker_sync_key()
            self._sync_ghost()
            return
        # Left the token: the next `$` asks for rows again, so a skill added
        # between two invocations is not invisible for the rest of the session.
        self._skill_choices_requested = False
        list_argument = slash_argument(
            self.text, self._argument_commands, cursor, self._command_names
        )
        if list_argument is None:
            self._argument_command = None
            self._argument_subcommand = None
            # No argument list is open, so the name snapshot is ordinarily stale:
            # drop it so a highlight can never outlive the list that filled it
            # (e.g. the command word was deleted back to `/tea`).
            #
            # EXCEPT for a LEADING NAME+message command WHOSE FAMILY MATCHES the
            # snapshot. `slash_argument` is caret-anchored, so it returns None
            # whenever inline completion reassembles `/team <name> <draft>` to the
            # front and leaves the caret in the message — on one line or many.
            # The leading command still dispatches, so clearing the snapshot here
            # would make the exact team/agent name fall back to prose immediately
            # after completion. Keep it while the leading command still owns the
            # same roster family.
            #
            # The family gate is what makes the within-family "cannot mispaint"
            # guarantee hold across a family switch: an atomic word-swap
            # `/team <team-name> …` → `/agent <team-name> …` while the caret is
            # in the message never re-opens a list, so
            # without this the team roster would survive and paint a team name
            # green under `/agent`. Dropping the snapshot on a family mismatch
            # falls the name token back to prose, which is correct: the name is
            # not a valid member of the new family, and no list is open to
            # re-derive the right roster until the buffer returns to a single
            # line. Uses the LEADING word, not the caret-anchored one, because the
            # caret is normally down in the message body. The leading family is
            # named out so the guard below reads as its two conditions: "still a
            # leading name command" AND "same roster family".
            leading_family = self._name_command_family(self._leading_command_word())
            keep = leading_family is not None and self._name_choices_family == leading_family
            if not keep:
                self._name_choices = frozenset()
                self._name_choices_family = None
            self._picker.sync(self.text, cursor)
        else:
            command = self._command_word()
            if command != self._argument_command:
                self._argument_command = command
                self._argument_subcommand = None
                # Drop the previous command's rows before asking for this one's.
                # `/login` offers every provider and `/logout` only the ones with a
                # credential, so carrying them across would briefly offer a logout
                # from an account the user never had.
                self._picker.set_choices([])
                # Clear the name snapshot too: the app re-pushes it for a
                # NAME+message command in ``on_argument_query_opened``; leaving
                # the previous command's names would highlight `/agent frontend`
                # against team names.
                self._name_choices = frozenset()
                self._name_choices_family = None
                self.post_message(ArgumentQueryOpened(command or ""))
            elif command in (
                "mcp",
                "team",
                "teams",
                "project",
                "agent",
                "agents",
                "sound",
                "network",
            ):
                # `/mcp`, `/team`, `/project` and `/agent` are two-level: `/mcp`
                # reserves verbs in the first argument slot and offers servers
                # in the second; `/team` reserves the `chart` subcommand in the
                # first slot and, once `chart ` is present, re-offers TEAM NAMES
                # in the second (the [name] the chart wants); `/project`
                # reserves its six verbs and re-offers PROJECT NAMES once a
                # name-taking verb's space is typed; `/agent` reserves `class`
                # and, once `class ` is present, re-offers the profile names as
                # `class <name>` compounds (UX round 2, U5: unlisted here, the
                # crossing never posted a refresh and the second slot stayed
                # unreachable). ArgumentQueryOpened fires on the
                # command WORD, so without this the first-slot rows would stay
                # up after the subcommand was completed and the second slot
                # would have nothing to offer. Tracked rather than refreshed per
                # keystroke: the row set only changes when the sub-slot does.
                first_tok, sep, _tail = (list_argument or "").partition(" ")
                if command == "mcp":
                    # `/mcp` is per-verb: every verb has a distinct server list,
                    # so the tracking key is the verb token and any change posts
                    # a refresh (verbs while it is bare, servers once a verb is
                    # chosen — the builder reads the space itself).
                    #
                    # The SEPARATOR is part of the key, not just the token. The
                    # builder flips from the verb rows to that verb's server
                    # rows precisely on the terminating space, so a token-only
                    # key made `login` and `login ` the same state and posted no
                    # refresh across the one transition that changes the answer:
                    # the server rows were unreachable by typing, and the picker
                    # sat empty and closed. This is the identical trap the
                    # `/team` branch below documents for `chart` → `chart `,
                    # which is why that branch tracks a boundary rather than a
                    # token (#377 review round 2). Keyed on the whole
                    # `verb + sep` so both edges cross: entering the server slot
                    # and backspacing out of it.
                    subcommand = f"{first_tok.lower()}{sep}" if list_argument else ""
                    # ``None`` (never tracked, the state after ArgumentQueryOpened
                    # resets the slot) and ``""`` (first slot, no verb) are the
                    # same list. Treating them as different posted a refresh on
                    # the first caret-only key after `/mcp ` — `home` — and the
                    # handler then rebuilt the rows at the NEW caret, which for
                    # `home` is the `/` where `slash_argument` is None, so the
                    # verb list closed under the user's fingers (#393). Same
                    # None/"" normalisation the `/team` branch below already
                    # does for the chart slot.
                    if subcommand != (self._argument_subcommand or ""):
                        self._argument_subcommand = subcommand
                        self.post_message(RefreshArgumentChoices(command, cursor))
                elif command in ("project", "sound"):
                    # `/sound` follows `/project` exactly: verbs in the first
                    # slot, sound ids once `use `/`preview `/`rename `/`remove `
                    # is typed (UX round 1, U2).
                    #
                    # `/project` is two-level exactly as `/mcp` is: reserved
                    # verbs in the first slot, that verb's project NAMES in the
                    # second — for the NAME-TAKING verbs only; `list` and `new`
                    # offer nothing once their space is there, and the builder
                    # is what decides (it reads the space itself, like
                    # `/mcp`'s). Keyed on `verb + sep` for the whole transition,
                    # the `/mcp` branch's rule: the builder flips precisely on
                    # the terminating space, so a token-only key would never
                    # fire the edge that changes the answer (#377), and a key
                    # that only tracked name-taking verbs would leave the verb
                    # rows standing after `/project new ` instead of clearing
                    # them.
                    project_key = f"{first_tok.casefold()}{sep}" if list_argument else ""
                    if project_key != (self._argument_subcommand or ""):
                        self._argument_subcommand = project_key
                        self.post_message(RefreshArgumentChoices(command, cursor))
                elif command in ("agent", "agents"):
                    # `/agent`'s reserved verb opens a second slot exactly as
                    # `chart ` does — the builder flips from the verb rows to
                    # the `class <name>` compounds precisely on the terminating
                    # space, so the crossing is tracked as a BOUNDARY, not the
                    # token (`class`→`class ` leaves the token unchanged; a
                    # token-keyed tracker would never fire on the space that
                    # opens slot two — the identical trap the `/mcp` branch
                    # documents). A name-first token (`/agent security `) is the
                    # talk path whose choice set never changes and must NOT
                    # post a refresh: the handler clears the notice, which
                    # would wipe the switch/send parked hint (D5, #250).
                    class_second_slot = "class" if (first_tok.casefold() == "class" and sep) else ""
                    was_class_slot = self._argument_subcommand == "class"
                    is_class_slot = class_second_slot == "class"
                    self._argument_subcommand = class_second_slot
                    if was_class_slot != is_class_slot:
                        self.post_message(RefreshArgumentChoices(command, cursor))
                elif command == "network":
                    # `/network cloud ` crosses into the cloud subcommand slot
                    # (`new` / `cheap` / `fast`); track that boolean boundary so
                    # typing a space after `cloud` refills the picker.
                    net_cloud_slot = "cloud" if (first_tok.casefold() == "cloud" and sep) else ""
                    was_net_cloud = self._argument_subcommand == "cloud"
                    is_net_cloud = net_cloud_slot == "cloud"
                    self._argument_subcommand = net_cloud_slot
                    if was_net_cloud != is_net_cloud:
                        self.post_message(RefreshArgumentChoices(command, cursor))
                else:
                    # `/team` has exactly ONE thing that changes its choice set:
                    # crossing into or out of the `chart ` SECOND slot (first
                    # token is the reserved `chart` word AND a space follows —
                    # first-slot team names ⇄ second-slot chart targets). Track
                    # that boolean, not the raw first token: a team-NAME first
                    # token (`/team security `) is the talk path whose choice set
                    # never changes, so it must NOT post a refresh. The refresh
                    # handler clears the notice, which would wipe the switch/send
                    # parked-caret hint the block below sets — the exact D5
                    # regression #250 guards
                    # (`test_completing_a_team_name_keeps_the_parked_hint`). And
                    # tracking the boolean (not the token) is what makes the
                    # second slot refill at all: `chart`→`chart ` leaves the
                    # token unchanged but flips the boundary, so a token-keyed
                    # tracker would never fire on the space that opens slot two.
                    chart_second_slot = "chart" if (first_tok.lower() == "chart" and sep) else ""
                    # Normalize the prior state: both ``None`` (never tracked)
                    # and ``""`` (first slot) mean "not in the chart second
                    # slot", so entering ``/team `` for the first time is NOT a
                    # boundary crossing and must not post a refresh — otherwise
                    # the very first sync would clear the switch/send notice
                    # before it is set (D5). Only a real cross into or out of
                    # ``chart `` fires.
                    was_chart_slot = self._argument_subcommand == "chart"
                    is_chart_slot = chart_second_slot == "chart"
                    self._argument_subcommand = chart_second_slot
                    if was_chart_slot != is_chart_slot:
                        self.post_message(RefreshArgumentChoices(command, cursor))
            elif command == "tag":
                # `/tag`'s create row is named AFTER the query, so the row
                # set is a function of the text rather than of a slot
                # boundary. Repost only when the argument actually moved;
                # the app rebuilds the applied-first list plus the exact
                # create action from this text.
                if (list_argument or "") != (self._tag_query or ""):
                    self._tag_query = list_argument or None
                    self.post_message(RefreshArgumentChoices(command, cursor))
            self._picker.sync_argument(list_argument)
            # The opening message can race session adoption or an in-flight
            # registry load. Retry ONLY these cheap name registries while their
            # row set is still empty; credential-backed lists deliberately remain
            # transition-only, and a filled name list must never be refreshed on
            # later keystrokes because that would erase the parked D5 hint.
            if (
                command is not None
                and self._is_name_argument_command(command)
                and " " not in list_argument
                and not self._picker._choices
                and self._picker._dismissed_query is None
            ):
                self.post_message(RefreshArgumentChoices(command, cursor))
            # U1/U2 discoverability hint. The moment a NAME+message name is
            # autofilled (or hand-typed) to `/<cmd> <name> ` with an empty tail,
            # the picker closes and NOTHING on screen says the two outcomes now
            # available: a blank Enter SWITCHES (attach-only), a typed message
            # SENDS. That divergence from the enum-tail commands (where Enter on a
            # row runs immediately) is invisible, so a first-timer reads the park
            # as a dropped keystroke. We reuse the picker's own notice row — the
            # codebase's bounded, self-clearing "say it where the list was" idiom
            # (see CommandPicker.set_notice) — rather than inventing a widget. It
            # shows only in the name-complete-empty-tail state and is withdrawn
            # the instant a message character is typed (the tail stops being
            # empty) or the name is edited (the space is gone), so it never sits
            # over a live message. Managed here because for these commands the
            # notice channel is otherwise unused (the app sets it to "").
            #
            # GATED to NAME+message commands only (CR4, round 2). `set_notice`
            # runs on EVERY keystroke of the argument, but the app owns the
            # notice channel for the OTHER argument commands — `/logout` ("no
            # stored credentials…"), `/effort` ("this model takes no effort
            # setting"), `/mcp`'s builder notices — and sets them ONCE on the
            # command-word change (`on_argument_query_opened`), never per
            # keystroke. An unconditional write here called `set_notice("")` on
            # each resync of those commands and erased a notice that is, for an
            # empty-by-construction list, the entire content the user is reading.
            # Only `/team`·`/agent` reach this write, and for those the app
            # always sets the notice to "", so the hint owns the channel cleanly.
            if (
                self._is_name_argument_command(self._argument_command)
                and not self._picker.is_loading()
            ):
                # The transient loading reserve owns the notice channel until
                # the roster lands. Writing the normal parked-name hint here
                # would clear that reserve on the key-routing pre-sync — before
                # `_on_key` can consume pending Tab/Enter (U2-2).
                self._picker.set_notice(self._name_switch_hint(list_argument) or "")
        # The ghost is re-derived from the freshly synced picker, on the one
        # path every keystroke already takes. Placed after both list branches so
        # it reads the picker state this sync just settled, never the previous
        # keystroke's.
        self._sync_ghost()
        argument = slash_argument(self.text, self.MODEL_COMMANDS, cursor, self._command_names)
        if argument is None:
            if self._model_picker.is_open():
                self._model_picker.close()
            # Leaving `/model …` expires an Esc, exactly as `CommandPicker.sync`
            # forgets its dismissal when the caret leaves slash context: the
            # next entry into the argument is a fresh opening.
            #
            # Asked of the TEXT, not of the caret (code review round 2, R10).
            # The argument parse is caret-anchored, and the terminating space is
            # NOT in the argument (`slash_argument_context` requires the column
            # to be past it), so on `/model ` a single `←` parked the caret on
            # that space and read as having left the command entirely. The Esc
            # was forgotten, the following `→` re-entered the argument, and the
            # list reopened and re-announced itself — while `CommandPicker` on
            # the same gesture stayed dismissed, because its word phase spans
            # the whole word and a caret inside it never leaves slash context.
            # A latch that a caret move can clear is not a dismissal, so the
            # question here is the one the user would ask: is this still a
            # `/model` line? Only when the buffer holds no model token at all
            # is the Esc genuinely spent.
            #
            # Guarded on the latch FIRST, because the scan is O(lines) with a
            # real `slash_argument` parse per line and this branch is the one
            # every ordinary prose keystroke takes (code review round 1, R3).
            # Measured on the keystroke path: 0.19 ms at 50 lines, 7.46 ms at
            # 500, 14.05 ms at 2000 — pasted drafts that size are ordinary in
            # this composer. `forget_dismissal()` is a no-op when nothing is
            # latched, so the scan bought nothing in exactly the common case;
            # the short-circuit leaves the cost only where the answer is used.
            if self._model_picker.is_dismissed() and not self._text_holds_model_token():
                self._model_picker.forget_dismissal()
            self._picker_key_at_last_sync = self._picker_sync_key()
            return
        if self._model_picker.is_open():
            self._model_picker.set_query(argument)
        elif self._model_picker.open(argument):
            # Transition only, and only a REAL one. Posting per keystroke would
            # re-fetch every provider for each character the user types into
            # the query; posting on a declined open (the picker holding an Esc
            # for this same query) announced a list that never appeared, once
            # per Esc-then-edit cycle, and the app printed the persist-hint
            # notice for each (UX review round 2, U8). This pre-routing sync
            # runs on EVERY key, so that decline is the common case after Esc.
            self.post_message(ModelQueryOpened())
        # Recorded after both list branches so a later caret-only move can
        # tell whether the parse PHASE changed (#393 reopen vs. an
        # Esc-dismissed list that must stay closed) — and, inside `@`, whether
        # the caret token's QUERY did (see `_picker_sync_key`).
        self._picker_key_at_last_sync = self._picker_sync_key()

    def _on_picker_highlight(self, name: str | None) -> None:
        """Relay the picker's highlight to the app (see ArgumentHighlightChanged).

        The picker reports a display NAME with no idea which command's list it
        is; the buffer knows, and this widget owns the buffer, so the pairing
        happens here. A ``None`` command (the word was deleted under the open
        list) is reported as a close — the preview must not outlive its list.
        """
        command = self._argument_command
        self.post_message(ArgumentHighlightChanged(command or "", name if command else None))

    def _on_picker_preview(self, name: str | None) -> None:
        """Re-derive the ghost whenever the ACCEPT TARGET moves.

        THE one place the ghost answers to the picker, and the reason it is a
        separate channel from :meth:`_on_picker_highlight`: the ghost is a
        prediction about Tab, not a report of what the eye is on. The picker
        fires this from every site that can move the selection or take the rows
        away — arrows, wheel, page/home/end, a refilled list, dismissal, close
        — so "the ghost is re-derived only on keystrokes" stops being true.
        Four separate defects (a stale row after an arrow, a hover-driven
        preview, a ghost outliving Esc, and a preview that never came back)
        were all that one gap (review round 1, U1-U3).

        ``name`` is passed through because the picker reports it before
        ``highlighted_name()`` would return it, and ``None`` means the list is
        no longer offering anything — which clears the ghost.
        """
        if name is None:
            self.suggestion = ""
            return
        self._sync_ghost(name)

    def _command_word(self) -> str | None:
        """The lower-cased command word of the slash token AT THE CARET.

        Caret-anchored to match every other parse: with inline detection the
        active command is wherever the caret is, so reading the first non-blank
        line would name the wrong token for ``fix this /model`` or a command
        dropped on a later line. Both the word phase and the argument phase
        resolve through :func:`slash_argument`'s companion by sharing the same
        line/slash split.
        """
        return slash_word(self.text, self._caret_offset(), self._command_names)

    def _text_holds_model_token(self) -> bool:
        """Whether the BUFFER still contains a ``/model …`` argument anywhere.

        Deliberately caret-independent, and that is the whole point: it answers
        the question the model list's dismissal latch needs (R10) — "is this
        still a `/model` line?" — which the caret-anchored
        :func:`slash_argument` cannot, because the terminating space sits
        outside the argument span and a caret resting on it reads as having
        left the command.

        Implemented by re-asking the ordinary parse at each line's END rather
        than by matching text: the line end is always inside the argument phase
        when a terminated command word is on that line, so this inherits every
        rule the real parse already encodes (inline slashes, the nested-slash
        vocabulary, CRLF tolerance) instead of introducing a second, drifting
        notion of what counts as a model token.
        """
        offset = 0
        for line in self.text.split("\n"):
            if (
                slash_argument(
                    self.text, self.MODEL_COMMANDS, offset + len(line), self._command_names
                )
                is not None
            ):
                return True
            offset += len(line) + 1  # +1 for the newline the split consumed
        return False

    def _complete_model(self, row: ModelRow) -> None:
        """Put ``row``'s selector in the ``/model`` argument without acting on it.

        No trailing space, unlike a command completion: the selector IS the whole
        argument, and a trailing space would terminate it and close the list — so
        Tab would appear to both fill the field and give up on it.

        Splices only the argument span so an inline ``/model`` keeps any trailing
        message; falls back to rewriting the whole buffer when the parse cannot
        locate the argument (the caret raced a delete), which is the pre-inline
        behaviour and still correct for the common start-of-buffer case.
        """
        context = slash_argument_context(
            self.text, self.MODEL_COMMANDS, self._caret_offset(), self._command_names
        )
        if context is None:
            self.text = f"/model {row.selector}"
            self.move_cursor(self._end_of_buffer())
            return
        text = self.text
        self._set_text_and_caret(
            f"{text[: context.start]}{row.selector}{text[context.end :]}",
            context.start + len(row.selector),
        )

    def _apply_model(self, row: ModelRow) -> None:
        """Hand a chosen row to the app and clear (or splice) the buffer.

        The buffer is emptied HERE rather than by the handler because the command
        never reaches the submit path: choosing from the list is the whole
        interaction, so leaving `/model anthropic/claude-opus-5` behind would
        invite a second Enter that ran the switch again.

        Inline, only the ``/model <selector>`` token is spliced out and the rest
        of the draft is kept — the same rule every other inline command follows,
        so choosing a model to switch to mid-draft does not throw the message
        away. Whole-buffer (the ordinary case) still clears completely.
        """
        self._model_picker.close()
        handler = self._on_model_chosen
        context = slash_argument_context(
            self.text, self.MODEL_COMMANDS, self._caret_offset(), self._command_names
        )
        surviving = (
            (self.text[: context.token_start] + self.text[context.end :]).strip()
            if context is not None
            else ""
        )
        if context is not None and surviving:
            self._splice_command(context.token_start, context.end)
        else:
            self.clear_content()
        if handler is not None:
            handler(row)

    def _picker_choice_is_unambiguous(self, name: str) -> bool:
        """Whether Enter may SEND the highlighted command, not just insert it.

        Unambiguous means one of three things:

        * the user ARROWED onto this row. The gate exists because the matcher may
          have picked the row on the user's behalf, and an explicit move is the
          direct answer to that — the user read the list and chose. It is also the
          muscle memory every comparable picker (fzf, an editor command palette)
          has already taught: move, Enter, done;
        * the user typed the name in full, so they named it rather than letting
          the matcher choose; or
        * there is exactly one match, so the highlighted row is the only command
          the query could mean — EXCEPT on a destructive list, below.

        Everything else completes and waits for a second Enter. The point is the
        registry's uneven blast radius: `/usage` is harmless and `/loop` and
        `/logout` are not, so a fuzzy pick must not be *run* on one keystroke.

        "Exactly one match" is not evidence on a DESTRUCTIVE list, and that is the
        one place the distinction pays. The matcher is a subsequence matcher, so a
        query that spells nothing can still leave a single survivor: `/logout oer`
        reached openrouter, `/logout dpsk` deepseek and `/logout xoh` xai-oauth —
        each one Enter away from deleting a credential the user never named. A
        typo one letter off a real id lands in exactly this shape. So `/logout`
        asks for the id in full or an explicit move, and nothing else counts.
        """
        query = self._picker_query()
        if query is None:
            return False
        if self._picker.chosen_by_hand:
            return True
        if query.strip().lower() == name.strip().lower():
            return True
        # A FLAG row is named with its dashes (`--clear`, `--stop`) while the same
        # action has a BARE spelling these commands have always honoured and
        # still do (`clear`, `stop`). Spelled either way the user named the
        # action, so both count as "typed in full" — they are the same word, and
        # the bare one is what a user most often types. Without this the flag ROW
        # would have turned `/goal clear` + Enter, one keystroke before the row
        # existed, into a completion needing a second Enter, i.e. the gate would
        # have cost the documented bare forms a keystroke instead of only gating
        # the IMPLICIT one (round 1: the designer's D1 fix, and the two
        # pre-existing tests its first cut broke).
        if query.strip().lower().lstrip("-") == name.strip().lower().lstrip("-"):
            return True
        return not self._argument_is_destructive() and len(self._picker.suggestions()) <= 1

    def _argument_is_destructive(self) -> bool:
        """Whether the OPEN argument list removes something when a row is chosen.

        TWO conditions, OR-ed — the command WORD, or the highlighted ROW's own
        ``alert`` flag. Both, because they protect different things and neither
        subsumes the other:

        * ``DESTRUCTIVE_COMMANDS`` is the FLOOR. It is a property of the command
          and holds however the app filled the rows in, so a list that arrives
          empty, late, or without flags is still gated. It must not be replaced
          by the row check: that would make credential safety depend on data the
          app happened to set, and any `/logout` row that ever shipped without
          ``alert=True`` would silently lose the protection it has today.

        * The ROW flag is the PRECISION. A command word is the wrong
          granularity for a two-level command: under `/mcp`, `remove` and
          `logout` destroy outright and `reauth` forgets the stored credential
          before re-authorizing (`_cmd_mcp` runs `_mcp_logout` first), while
          `login` only ever adds a grant. Adding `mcp` to the tuple would tax
          that one harmless sibling — `/mcp login lin` + Enter would fill
          instead of running. ``ArgumentChoice.alert`` is set per row, so the
          gate follows what a row actually does rather than what its command
          word is called, using machinery that already exists rather than a
          second confirmation mechanism.

        Without the row condition, `/mcp remove fsy` — three characters that
        spell nothing, narrowed by the fuzzy matcher to one survivor — deleted a
        server config from disk on a single Enter, because the command word is
        `mcp` and not `logout`. That is the `/logout oer` → openrouter hazard
        this gate was written for, reached through a word the tuple could not
        see. The same hole existed for `/mcp logout`.

        Note ``alert`` is also set on rows that are merely CONSEQUENTIAL rather
        than deleting (`/approvals default auto`, whose effect outlives the
        window). Gating those the same way is the safe direction: the only cost
        is that Enter fills and a second Enter runs.
        """
        if self._picker.mode is not PickerMode.ARGUMENT:
            return False
        if self._argument_command in self.DESTRUCTIVE_COMMANDS:
            return True
        choice = self._picker.highlighted_choice()
        return choice is not None and choice.alert

    def _picker_query(self) -> str | None:
        """The text the open list is matching against, or ``None`` when closed.

        One gate, two lists: the command word and a provider argument are parsed
        by different functions but judged by the same rule, so the destructive
        case each protects (`/lo` reaching `loop`, `/logout an` reaching a stored
        credential) cannot drift apart.
        """
        cursor = self._caret_offset()
        if self._picker.mode is PickerMode.ARGUMENT:
            return slash_argument(self.text, self._argument_commands, cursor, self._command_names)
        context = slash_context(self.text, cursor, self._command_names)
        return None if context is None else context.query

    def _completion_for(self, mode: CompletionMode, name: str) -> tuple[str, int] | None:
        """``(new_text, new_caret)`` for accepting ``name``, or ``None``.

        The widget-side adapter over the pure :func:`completion_for`: it supplies
        this editor's vocabulary and live caret so both the completion sites and
        the ghost ask the question the same way. Everything else about a
        completion (running the command, the inline reassembly, the
        trailing-space policy) stays where it was.
        """
        return completion_for(
            self.text,
            self._caret_offset(),
            mode,
            name,
            self._argument_commands,
            self._command_names,
            self._prompt_command_names,
            self._name_prompt_commands,
        )

    def _completion_mode(self) -> CompletionMode | None:
        """Which slot the OPEN picker would complete into, or ``None``.

        Reads the picker's own mode rather than re-parsing, so the ghost can
        never describe a different slot from the one Tab would act on.
        """
        if not self._picker.is_open():
            return None
        # ABOVE the two tests below, and that position is load-bearing rather
        # than stylistic. The ARGUMENT test two lines down is a FALLTHROUGH —
        # `is not ARGUMENT` returns COMMAND — so a FILE mode reaching it would
        # be described as a command completion, and since `_ghost_completion`
        # reads this function the user would see ghost text for a `/command`
        # dimmed over a path token. Do not move this below it.
        if self._picker.mode is PickerMode.FILE:
            return CompletionMode.FILE
        if self._picker.mode is PickerMode.SKILL:
            return CompletionMode.SKILL
        if self._picker.mode is not PickerMode.ARGUMENT:
            return CompletionMode.COMMAND
        if self._is_name_argument_command(self._argument_command):
            return CompletionMode.NAME_ARGUMENT
        return CompletionMode.ARGUMENT

    def _ghost_completion(self, name: str | None = None) -> str:
        """The dimmed inline preview of what Tab would insert, or ``""``.

        Ghost text is rendered by Textual's own ``suggestion`` reactive (the
        ``text-area--suggestion`` component, inserted at the caret in
        ``TextArea._render_line``). Nothing here paints: a bespoke render pass
        would duplicate the framework AND could not be ordered correctly against
        :meth:`_paint_markers`/:meth:`_paint_slash`, which post-process a
        finished ``Strip``.

        Using the native path means living with two of its properties, and
        gates 1-3 below are what put both out of reach. They are not caution;
        removing any one of them reintroduces a specific, reproduced defect.
        Gate 4 is a later addition of a different KIND — not a wrap hazard that
        would mispaint, but an honest preview that renders to nothing — so its
        full reasoning lives at the code site rather than here, where it would
        outweigh the three gates that prevent actual corruption.

        1. **Caret at the END of the command's line, with no selection.** The
           ghost adds cells the DOCUMENT does not have, while
           :meth:`_slash_cells` and :meth:`_marker_cells` compute their x-ranges
           from document columns. Any highlighted run at or after the caret
           therefore slides against the rendered strip — observed as the ghost
           painted in the command colour with the real text's highlight stripped
           off. With the caret at the line end there is no such run left to
           misalign. **Relaxing this gate silently reintroduces that mispaint**:
           driving the widget with the gate bypassed renders ``/mc`` + ghost
           ``p `` as ``/p mc``, and no test of the ghost's TEXT would catch it.
        2. **The ghost fits the remaining width.** Textual injects the
           suggestion AFTER the wrap sections are divided, so a long ghost
           neither wraps nor crops and simply overruns the composer.
        3. **Single-line buffer.** Same wrap machinery, and a multi-line draft is
           not a state the command lists are live in anyway.
        4. **The ghost has a visible character.** A completion that appends only
           the command's trailing space paints nothing at all, so it is withheld
           rather than rendered as an empty preview. See the comment at the gate
           itself for why this is a rendering judgement and not a change to what
           Tab commits.

        Beyond the gates, the ghost is shown only when accepting the row is a
        pure APPEND to the buffer (see :func:`ghost_for`) — a fuzzy match
        rewrites typed characters, so no ghost can honestly describe it.
        """
        mode = self._completion_mode()
        if mode is None:
            return ""
        row = name if name is not None else self._picker.highlighted_name()
        if row is None:
            return ""
        # Nothing typed to complete FROM, and no row deliberately chosen. A
        # bare `/` offers the whole registry in registration order, so ghosting
        # its first row is not extending a query, it is naming the top of an
        # unfiltered list — the feature's first frame spent on a coin flip
        # (review round 1, U7). The picker already models "too little typed to
        # guess" for its fuzzy tail (`FUZZY_MIN_QUERY_CHARS`); this is the same
        # judgement one keystroke earlier.
        #
        # `chosen_by_hand` is the exemption, and it is the same signal the
        # ambiguity gate trusts to let Enter send: once the user has ARROWED to
        # a row they have named it themselves, so previewing it is reporting
        # their choice rather than guessing at one. An ARGUMENT slot is exempt
        # outright — its empty-query list enumerates that command's own values
        # (`/mcp ` → the verbs), which IS the answer to what was typed.
        if (
            mode is CompletionMode.COMMAND
            and not self._picker_query()
            and not self._picker.chosen_by_hand
        ):
            return ""
        text = self.text
        # Gate 3, and gate 1's selection half. A selection means Tab's edit is
        # not an insertion at a caret at all.
        if "\n" in text or self.selection.start != self.selection.end:
            return ""
        caret = self._caret_offset()
        if caret != len(text):
            return ""
        ghost = ghost_for(self._completion_for(mode, row), text)
        if not ghost:
            return ""
        # Gate 4: a ghost carrying no VISIBLE information is not shown.
        #
        # Every command's completion ends in a trailing space, so a fully typed
        # command (`/resume`, `/mcp`) has the single-character ghost `' '` —
        # the state every user passes through on the way to Enter. It draws
        # zero dim pixels by construction, so with the caret back at the true
        # insertion point (see :meth:`render_line`) the frame is a block on a
        # blank cell one past the text: pixel-identical to the composer with no
        # ghost at all. Painting it therefore communicates nothing, while the
        # attempt to make it visible is what motivated #378's caret
        # displacement and the overwrite misreading that followed.
        #
        # THIS DOES NOT CHANGE WHAT TAB DOES. The invariant is
        # ``buffer + ghost == buffer after Tab``, stated over a ghost that IS
        # shown; withholding a preview is not an edit to the completion, and
        # Tab still inserts the trailing space here exactly as before. The
        # honesty rule (a ghost must be a pure append — :func:`ghost_for`)
        # stays where it is, in the completion module, which answers "can this
        # completion be described as an append?" from the completion alone.
        # Whether an honest append is worth PAINTING depends on the rendered
        # frame, so it belongs here with gates 1-3 (caret position, width,
        # single line), all of which are likewise about what the composer can
        # legibly show rather than about what Tab commits.
        if not ghost.strip():
            return ""
        # Gate 2. The row's text cells are ``content_size.width`` less the
        # gutter, and the caret sits at ``column`` within them (single-line by
        # gate 3, so the document column IS the screen column). A ghost that
        # would not fit is dropped ENTIRELY rather than rendered overrunning:
        # cropping it would show fewer characters than Tab inserts, which breaks
        # the same invariant from the other direction.
        width = self.content_size.width - self.gutter_width
        column = self.selection.end[1]
        # ``>=``, not ``>``. Textual reserves the cell AT the caret for the
        # caret itself, so a ghost ending exactly at the content edge still
        # pushes the rendered strip one cell past the box — measured at w=19
        # (`/analytic` + `s `) and w=13 (`/mc` + `p `), where the strip came
        # back one wider than the same row with no ghost. The boundary case is
        # the only one that matters here, and it was the one the original
        # comparison admitted (review round 1, B2).
        if width <= 0 or column + len(ghost) >= width:
            return ""
        return ghost

    def _sync_ghost(self, name: str | None = None) -> None:
        """Push the current ghost into Textual's ``suggestion`` reactive.

        The whole write, and the ONE place it happens. Its inputs are the
        buffer, the picker's accept target, and the available width, so it is
        driven from exactly the three things that can change those:
        :meth:`_sync_picker` (a keystroke), :meth:`_on_picker_preview` (the
        selection moved or the rows went away), and :meth:`_on_resize` (the
        width gate's answer changed). Anything re-deriving the ghost from a
        fourth place is a path waiting to go stale.
        """
        self.suggestion = self._ghost_completion(name)

    def _on_resize(self) -> None:
        """Re-check the width gate when the composer's width changes.

        Gate 2's answer is a function of the terminal width, and nothing else
        re-asked it: a ghost admitted at 100 columns stayed painted when the
        terminal was narrowed to 13, where it overran and cropped the user's
        own text (``/usage`` rendering as ``/usag``) — the exact failure the
        gate exists to prevent. The inverse was equally wrong: a ghost
        correctly withheld at 18 columns did not come back on widening until
        the user typed another character (review round 1, U4).

        Cheap and idempotent, so it needs no guard. ``super()`` first because
        the base class re-wraps here, and the gate measures against the wrapped
        geometry.
        """
        super()._on_resize()
        self._sync_ghost()

    def action_cursor_page_up(self) -> None:
        self._page_draft_or_transcript(upward=True)

    def action_cursor_page_down(self) -> None:
        self._page_draft_or_transcript(upward=False)

    def _page_draft_or_transcript(self, *, upward: bool) -> None:
        # Keep TextArea's cursor/selection and scroll behavior first. A page
        # that had nothing left to move in the draft (the common one-line
        # composer, or the edge of a longer draft) can read the transcript
        # without giving up focus. The app owns that separate viewport.
        selection = self.selection
        at_edge = self.scroll_y == 0 if upward else self.scroll_y >= self.max_scroll_y
        if upward:
            super().action_cursor_page_up()
        else:
            super().action_cursor_page_down()
        if at_edge and self.selection == selection:
            self.post_message(EditorPageRequested(self, upward=upward))

    def action_cursor_right(self, select: bool = False) -> None:
        """Move the caret one cell right. NEVER accept the ghost.

        ``TextArea.action_cursor_right`` inserts ``suggestion`` when one is set,
        which is the fish/zsh-autosuggest convention. This widget deliberately
        does not take it: Tab is the single accept key the ghost's invariant
        (``buffer + ghost == buffer after Tab``) is stated over, and issue #370
        wants ``alt+←/→`` and ``cmd+←/→`` as caret motion in this same composer.
        A ``→`` that sometimes types five characters and sometimes moves one cell
        would make that family of chords mean two different things depending on
        whether a list happens to be open.

        Clearing the suggestion around the super() call is what skips the insert
        without reimplementing the caret arithmetic, which is non-trivial
        (selection collapse, soft-wrap, end-of-document). The ghost is then
        re-derived rather than restored: the caret has moved, so whether it is
        still honest is exactly the question :meth:`_ghost_completion` answers.
        """
        self.suggestion = ""
        try:
            super().action_cursor_right(select)
        finally:
            self._sync_ghost()

    def _apply_command(self, name: str) -> None:
        """What CHOOSING a row does — the picker's ``on_choose`` callback.

        A command word is completed into the buffer and left there. A NON-
        destructive argument row is RUN, matching the model picker: a click names
        one exact row with a pointer, which is not the guess the keyboard
        ambiguity gate protects against, and a click that only filled the field
        would leave the user reaching for Enter to finish a choice they already
        made.

        A `/logout` row is filled in instead. The picker sits directly above the
        input row — the row a user clicks to place the caret — so "one click, one
        credential gone" is a misclick away, and an OAuth credential is not
        recoverable without another browser login. Confirming with Enter is the
        same two-step the keyboard gate already requires of the same command, so
        the mouse is not learning a separate rule.

        For a command the trailing space is load-bearing, not cosmetic: most
        commands take an argument (``/model provider/id``), and it is also what
        closes the picker — the word is now whitespace-terminated, so the list
        drops away on the same keystroke that chose from it.
        """
        if self._picker.mode is PickerMode.FILE:
            # A clicked file row FILLS AND WAITS, never submits — the same rule
            # the keyboard gets, because the path may be mid-segment.
            #
            # This arm is required, not symmetry: without it FILE falls through
            # to the COMMAND completion at the end of this method, which looks
            # `src/app.py` up in the command vocabulary, gets `None` back from
            # `completion_for`, and returns at the `completed is None` guard.
            # The click would then do NOTHING — no row inserted, no error, no
            # clue — which is the worst failure shape available here.
            self._complete_file(name)
            return
        if self._picker.mode is PickerMode.ARGUMENT:
            # A clicked team/agent row fills the name and a space and waits for
            # the message, exactly like Tab/Enter on the same row — a click on a
            # NAME+message row is "chosen, now type the message", never "switch
            # and discard whatever you were about to say".
            if self._is_name_argument_command(self._argument_command):
                self._complete_name_argument(name)
                return
            if self._argument_is_destructive():
                self._complete_argument(name)
                return
            self._run_argument(name)
            return
        # The string arithmetic lives in ``completion_for`` so the inline ghost
        # is derived from the SAME function this commits: the dimmed cells the
        # user sees are exactly the characters Tab writes, by construction
        # rather than by two builders agreeing (see :meth:`_ghost_completion`).
        # It replaces ONLY the command token ``[start, end)``, because inline
        # detection means a message may follow it and that prose must survive.
        completed = self._completion_for(CompletionMode.COMMAND, name)
        if completed is None:
            return
        self._set_text_and_caret(*completed)

    def _resolve_argument(self, name: str, key: str, unambiguous: bool) -> None:
        """Tab/Enter on an argument row: complete it, or run it.

        Enter runs only what the same gate calls unambiguous, for the reason the
        gate exists at all: `/logout` DELETES a credential, so acting on a row the
        fuzzy matcher guessed would make one mis-keystroke destructive. An
        ambiguous Enter completes instead — the buffer then holds the exact id,
        which is one match, so the second Enter runs it.

        A NAME+message command (`/team`, `/agent`) short-circuits ALL of that:
        Tab and Enter, ambiguous or not, fill the name and a space and never
        submit — "one match" is not "run" for these, it is "ready for the
        message". See :meth:`_complete_name_argument`.
        """
        if self._is_name_argument_command(self._argument_command):
            self._complete_name_argument(name)
            return
        if key == "tab" or not unambiguous:
            self._complete_argument(name)
            return
        self._run_argument(name)

    def _complete_skill(self, name: str) -> None:
        """Put ``$name`` in the buffer in place, leaving the caret in the request.

        A SPAN replacement and nothing else: the token at the caret becomes
        ``$<name>`` and every other character the user typed survives verbatim,
        including a line break after the token. The trailing space goes in only
        when no whitespace already terminates the token; it is what closes the
        list on the same keystroke that chose from it.

        Nothing submits: neither Tab nor Enter ever does for a skill row,
        because a completed ``$skill`` is the opening of a prompt the user is
        still writing (see the key routing). The user reads the line and presses
        Enter.

        ``completion_for`` models the same edit, so the buffer written here is
        exactly the buffer the ghost predicted, structurally rather than by two
        edits happening to agree (review round 1, B1).
        """
        completed = self._completion_for(CompletionMode.SKILL, name)
        if completed is None:
            return
        self._set_text_and_caret(*completed)

    def _file_row_is_already_in_the_buffer(self, name: str) -> bool:
        """Whether accepting file row ``name`` would leave the buffer unchanged.

        The FILE list's Enter rule needs this because a FILE completion inserts
        no trailing space: the token stays open, the list re-opens on the name
        it just completed, and without a termination condition the next Enter
        completes it again — measured, `summarise @README.md` + Enter ×3 kept
        the buffer byte-identical and sent nothing (QA round 1, Q-1). A row the
        buffer already holds has nothing left to accept, so Enter sends.

        Compared on the TEXT the completion would produce, never on the row
        name, because the two deliberately differ in two shapes: the directory
        part survives (`@src/` + `app.py` is `@src/app.py`) and a name with a
        space is emitted quoted (`@"my file.txt"`). A name comparison would
        therefore report "not yet accepted" forever for exactly the rows a
        path list is most useful for.
        """
        completed = self._completion_for(CompletionMode.FILE, name)
        return completed is not None and completed[0] == self.text

    def _file_row_would_send(self, name: str) -> bool:
        """Whether an accept key on row ``name`` would SEND instead of completing.

        The picker's own question, in the picker's own terms: it is handed to
        ``CommandPicker.set_send_predicate`` and asked once per painted row, so
        the `↵` gutter mark cannot lag a highlight, a refill or a buffer edit.
        A value here is what :meth:`_file_row_is_already_in_the_buffer` answers
        at the moment Enter would be pressed, which is the point — the mark
        states the consequence rather than a heuristic about it.

        Gated on the FILE list because that is the only list where an accept key
        has two meanings; a COMMAND or ARGUMENT row is completed by definition
        (their completion always changes the buffer), so they answer False and
        keep the plain cursor.
        """
        if self._picker.mode is not PickerMode.FILE:
            return False
        return self._file_row_is_already_in_the_buffer(name)

    def _complete_file(self, name: str) -> None:
        """Put ``@name`` in the buffer, leaving the caret at the token's end.

        NO TRAILING SPACE, unlike :meth:`_complete_skill`. A path segment may
        continue — ``@src/`` is very often one keystroke from ``@src/app.py`` —
        and a space would terminate the token, closing the very list the user is
        still navigating down. This is the rule an enum-tail ARGUMENT gets, and
        for the identical reason.

        NO REASSEMBLY, exactly like :meth:`_complete_skill` now. Both replace
        only their own token's span: a reference is resolved wherever it sits,
        and a `$name` is accepted wherever it sits, so the user's draft is never
        reordered around either.

        Nothing submits here, on either key or a click. Enter SENDS instead of
        completing only when the row is already what the buffer holds — see
        :meth:`_file_row_is_already_in_the_buffer` — and a click never reaches
        the submit path at all.
        """
        completed = self._completion_for(CompletionMode.FILE, name)
        if completed is None:
            return
        self._set_text_and_caret(*completed)

    def _complete_argument(self, name: str) -> None:
        """Put ``name`` in the argument slot without acting on it.

        No trailing space, for the same reason as :meth:`_complete_model`: the
        space terminates the argument, so the matcher would stop matching and Tab
        would appear to fill the field and abandon it in one keystroke.
        """
        # Shared with the ghost through ``completion_for`` (see
        # :meth:`_apply_command`). It replaces the argument SPAN ``[start,
        # end)`` rather than the buffer tail: inline detection means the command
        # may not be the last thing in the draft, so trimming the argument's
        # length off the end would corrupt a trailing message.
        completed = self._completion_for(CompletionMode.ARGUMENT, name)
        if completed is None:
            return
        self._set_text_and_caret(*completed)

    def _run_argument(self, name: str) -> None:
        """Complete ``name`` and run, so the command's own handler runs it.

        Dispatching the finished text rather than calling a callback keeps ONE
        implementation of what `/login anthropic` means: the app's slash dispatch.
        A second path would be a second place for the login flow to drift.
        """
        self._complete_argument(name)
        self._run_command_from_buffer()

    def _run_command_from_buffer(self) -> None:
        """Run the slash command the caret is on — inline-splice or whole-buffer.

        The ONE run path both the word phase and the argument phase funnel into,
        so "how a command runs" is decided in one place regardless of which list
        chose it. Two shapes, told apart by whether ANY of the draft survives
        once the command token is removed:

        * whole-buffer — the command is all the user typed (``/usage``,
          ``/logout anthropic``). Goes through :meth:`_submit`, which clears the
          buffer and records history, exactly as a start-of-line command always
          has. The app dispatches the slash-shaped ``EditorSubmitted.text``.

        * inline — the user typed a message and then a command to route it
          (``fix this /team ops``). The token is spliced OUT (see
          :meth:`_splice_command`), the surviving message is LEFT in the
          composer, and the command is dispatched through
          :class:`InlineCommandRequested`. No clear, no history entry: the draft
          is still unsent, and the command was not a prompt to page back to.

        The command's argument, by the inline contract, is everything from the
        word to the END OF ITS LINE (see :func:`slash_argument_context`), so a
        message kept apart from the command sits before the slash or on another
        line.
        """
        span = slash_token_span(self.text, self._caret_offset(), self._command_names)
        if span is None:
            # No command token at the caret — nothing to extract. Fall back to a
            # plain submit so a stray call still does the least surprising thing.
            self._submit()
            return
        token_start, token_end = span
        command_text = self.text[token_start:token_end].strip()
        remainder = self.text[:token_start] + self.text[token_end:]
        if not remainder.strip():
            # Whole-buffer command: the command IS the draft. Ordinary submit.
            self._submit()
            return
        # Inline. A PROMPT command (goal/loop/team/agent/btw) reassembles to the
        # front with the draft as its argument and STAGES — never auto-runs —
        # because its argument is free text the user is still writing, and
        # treating the trailing draft as a name/request would silently consume it
        # (the D1 data-loss). A non-prompt command (a selector or a listing, like
        # `/usage`) splices out and runs, keeping the surrounding draft.
        word, _, typed_argument = command_text[1:].partition(" ")
        word = word.lower()
        if word in self._prompt_commands:
            # A prompt command with a NAME slot (``/team``/``/agent``) and no
            # name chosen yet does not reassemble on the word alone — the name is
            # picked from the autofill first. `_apply_command` already completed
            # the word to ``/team `` and opened that list; leaving it open is the
            # whole interaction. Reassembly happens when the NAME row is chosen
            # (see :meth:`_resolve_argument`). A prompt command with no name slot
            # (``/goal``/``/loop``/``/btw``) reassembles now: the draft is its
            # argument directly.
            #
            # Asked of the NAME SLOT, not of "has a value list" (the old
            # `word in self._argument_commands` test, which read the two as the
            # same thing): `/goal` and `/loop` now open a flag row at the space
            # and still reassemble on the bare word, because there is no name to
            # wait for. See :attr:`NAME_ARGUMENT_COMMANDS`.
            if self._is_name_argument_command(word) and not typed_argument.strip():
                return
            self._reassemble_prompt_command(token_start, token_end)
            return
        self._picker.close()
        self._splice_command(token_start, token_end)
        self.post_message(InlineCommandRequested(command_text))

    def _reassemble_prompt_command(self, token_start: int, token_end: int) -> None:
        """Move an inline PROMPT command to the front, draft as its argument.

        The safe resolution of "a message typed, then a command to route it" for
        commands whose argument is FREE TEXT (``/goal``, ``/loop``, ``/team``,
        ``/agent``, ``/btw``). Rather than guess which trailing words are a name
        and which are the message — the guess that silently ate a user's request
        when ``/team`` treated ``and then ship it`` as a team name (D1) — the
        composer is rewritten to ``/<command> <the rest of the draft>`` and left
        STAGED: nothing is submitted, the caret lands at the end, and the command
        word paints as recognised (the resync below). The user reads the
        assembled line and presses Enter when it is right.

        These commands are "start of the composer" commands by nature; this is
        the affordance that lets them be reached by typing anywhere and then
        assembled, without losing a keystroke of the draft.
        """
        text = self.text
        # ``command`` is the whole token — ``/goal`` when no argument was typed,
        # or ``/team ops`` when the user hand-typed one before engaging. In the
        # intended flow (word engaged, name picked from the autofill) there is no
        # typed argument, so ``command`` is just ``/<word>`` and the draft becomes
        # its argument cleanly. If a user DID hand-type an argument and then
        # engage inline, the draft is appended AFTER it (``/team ops`` + ``review
        # this`` -> ``/team ops review this``): the two read in the opposite order
        # to how they were typed, but the result still parses (name ``ops``,
        # request ``review this``) and is STAGED not run, so the user sees and can
        # fix it before sending — deliberately preferred over guessing which
        # typed words to reorder (review round 2, minor-1).
        command = text[token_start:token_end].strip()
        # The rest of the draft, with the command token and one adjoining
        # separator removed, is what becomes the command's argument. Reuse the
        # same separator rule the splice uses so ``msg /goal`` and ``/goal\nmsg``
        # both collapse to just ``msg``.
        start, end = token_start, token_end
        if start > 0 and text[start - 1] in " \t\n":
            start -= 1
        elif end < len(text) and text[end] in " \t\n":
            end += 1
        rest = (text[:start] + text[end:]).strip()
        assembled = f"{command} {rest}" if rest else f"{command} "
        # Staged, not submitted: the user reviews the assembled prompt and sends
        # it themselves. ``_set_text_and_caret`` re-derives the pickers so the
        # command word at the front is recognised and, for a list-taking command
        # with no argument yet, its argument list opens.
        self._set_text_and_caret(assembled, len(assembled))

    def _complete_name_argument(self, name: str) -> None:
        """Fill a team/agent NAME and a trailing space, WITHOUT submitting.

        The inverse of :meth:`_complete_argument`'s "no space so the matcher
        keeps matching". Here the space is load-bearing in the other direction:
        it terminates the name so the argument list closes (``slash_argument``
        goes to an empty match set, verified), and it opens the free-text
        message tail the user now types. Parking the caret after it is what lets
        `/team frontend-guild ` become either an attach-only switch (a blank
        Enter — the app's dispatch strips the bare name) or `/team frontend-guild
        fix the bug` (a typed message then Enter) without either being a picker
        gesture. Neither Tab nor Enter ever submits for these commands, because
        for a NAME+message command "the name is chosen" is not "run it", it is
        "ready for the message" — see :attr:`NAME_ARGUMENT_COMMANDS`.

        Setting the buffer funnels through ``_set_text_and_caret`` →
        ``_sync_picker``, which re-derives the picker as an argument list with no
        matches, so the list closes on the same keystroke that completed the name.

        INLINE (a draft typed before the command) reassembles instead: the whole
        ``/<cmd> <name>`` construct moves to the FRONT with the surviving draft as
        its message, so ``review this /team`` + picking ``frontend-guild`` becomes
        ``/team frontend-guild review this`` staged — the same safe reassembly
        every prompt command uses, never consuming the draft as a name.
        """
        context = slash_argument_context(
            self.text, self._argument_commands, self._caret_offset(), self._command_names
        )
        if context is None:
            return
        # Fill the name+space through the shared helper (see
        # :meth:`_apply_command`). ``completion_for`` models BOTH edits this
        # completion can make — the span replacement, and the inline
        # reassembly that moves the whole construct to the front when a draft
        # survives outside the token — so the buffer this writes is the exact
        # buffer the ghost predicted (review round 1, B1). Reading the answer
        # from there rather than recomputing the reassembly here is what makes
        # that guarantee structural instead of a coincidence of two edits
        # happening to agree.
        # An INLINE engage (a draft outside the token) therefore arrives here
        # already reassembled, and is STAGED rather than submitted — the user
        # reads the assembled line and presses Enter themselves.
        # ``_set_text_and_caret`` re-derives the pickers either way, so the
        # command word paints as recognised and a list-taking command opens its
        # argument list.
        completed = self._completion_for(CompletionMode.NAME_ARGUMENT, name)
        if completed is None:
            return
        self._set_text_and_caret(*completed)

    def _extend_to_common_prefix(self) -> None:
        """Grow the typed word to the matches' longest common prefix, no further.

        No trailing space and NO close, unlike :meth:`_apply_command`: the word is
        still a prefix of several commands, so the list has to stay up for the
        user to keep narrowing. Returns having changed nothing when the query is
        already the common prefix — the honest outcome, since there is no
        keystroke-free way to tell the candidates apart at that point.
        """
        context = slash_context(self.text, self._caret_offset(), self._command_names)
        if context is None:
            return
        names = [name for name, _ in self._picker.suggestions()]
        if not names:
            return
        # Case-insensitively, since the query is matched that way. The surviving
        # prefix is taken from the FIRST name so the inserted text keeps the
        # registry's own casing rather than the user's.
        shared = names[0]
        for name in names[1:]:
            while shared and not name.lower().startswith(shared.lower()):
                shared = shared[:-1]
            if not shared:
                return
        if len(shared) <= len(context.query):
            return
        # Grow only the word SPAN ``[start, end)``; a trailing inline message
        # survives untouched, and the caret lands at the new end of the word so
        # the user keeps narrowing where they were typing.
        text = self.text
        self._set_text_and_caret(
            f"{text[: context.start]}/{shared}{text[context.end :]}",
            context.start + len(shared) + 1,
        )

    # -- history ------------------------------------------------------------
    def _caret_row(self) -> int:
        return self.selection.end[0]

    def _caret_at_top_edge(self) -> bool:
        return self._caret_row() == 0

    def _caret_at_bottom_edge(self) -> bool:
        return self._caret_row() == self.document.line_count - 1

    def _record_history(self, text: str) -> None:
        # The payload cannot follow the text into the history list, so its
        # citation must not either: numbering restarts at #1 every submit and
        # `_navigate_history` clears the map, so a recorded `[Paste #1, 240
        # lines]` comes back as a chip-shaped string that sends twenty-five
        # characters in place of the paste. Stripped HERE because this is the
        # last seam where the map is still live and `cite()` can therefore tell
        # the app's own citation from a hand-typed lookalike; see
        # :meth:`_navigate_history` for the full argument and for why images
        # are deliberately left alone.
        text = strip_paste_citations(text, self._attachments)
        stripped = text.strip()
        if stripped and (not self._history or self._history[-1] != stripped):
            self._history.append(stripped)
            if len(self._history) > self.HISTORY_LIMIT:
                self._history.pop(0)
        self._history_index = None

    def _navigate_history(self, direction: int) -> None:
        """Recall a previous prompt, WITHOUT carrying this draft's attachments.

        Marker numbers restart at #1 on every submit, so a recalled prompt's
        ``[Image #1]`` and the current draft's ``[Image #1]`` are different
        images with the same name. Leaving ``_attachments`` alone while
        replacing the text therefore resolved the recalled marker against
        whatever the live draft happened to hold: review round 17 reproduced
        paste-submit-paste-Up-Enter sending the SECOND screenshot under the
        first one's label, which is the worst possible failure for this feature
        — silent, and the model answers about a picture the user did not send.

        Recalled prompts have no attachments at all. The images went with the
        message when it was submitted, and the transcript owns them now; the
        text comes back as a starting point, and its markers resolve to nothing
        until the user pastes again. The DRAFT's attachments are stashed and
        restored with its text, because that is still the same unsent message.

        A COLLAPSED PASTE cannot survive that rule the way an image can, which
        is why its citation is stripped before the text is ever recorded (see
        :meth:`_record_history`) rather than coming back here to resolve to
        nothing. The asymmetry is deliberate and it is about which failure the
        user can SEE:

        - An orphaned ``[Image #1, 1568x200]`` fails LOUDLY. The chip does not
          paint, because painting is gated on the number resolving ("what is
          chipped is what is sent"), no image rides the submit, and the prompt
          never implied a picture in the first place — the marker is an ADJUNCT
          to the message.
        - An orphaned ``[Paste #1, 240 lines]`` IS the message. The user sees a
          chip-shaped string in their recalled prompt, presses Enter, and the
          model receives twenty-five characters where two hundred and forty
          lines were meant. Silent, and round 17 judged exactly this class —
          the model answering about content the user did not send — the worst
          failure this feature has.

        Stripping at the RECORD seam and not at submit is what keeps this from
        becoming a second rule that drifts from :func:`cite`. At submit a
        recalled marker and a user's own prose about one ("the
        ``[Paste #1, 240 lines]`` chip confused me") are byte-identical in the
        text AND in the now-empty map, so no predicate can separate them and a
        submit-time strip would silently eat the sentence. At the record seam
        the map is still live, so :func:`strip_paste_citations` asks the same
        first-citation question the chip asks and removes only what the app
        itself wrote. It also means the user SEES the recalled prompt without
        its paste, before Enter, instead of having their message rewritten on
        the way out.
        """
        if not self._history:
            return
        if self._history_index is None:
            if direction < 0:
                self._draft = self.text
                self._draft_attachments = dict(self._attachments)
                self._history_index = len(self._history) - 1
            else:
                return  # Down with no navigation active: nothing to restore
        else:
            self._history_index += direction
        if self._history_index >= len(self._history):
            # Past the newest entry: restore the draft and exit navigation.
            self._history_index = None
            self.text = self._draft
            self._attachments = dict(self._draft_attachments)
            self._sync_next_marker()
            self.move_cursor(self._end_of_buffer())
            return
        self._history_index = max(0, self._history_index)
        self.text = self._history[self._history_index]
        self._attachments.clear()
        # From the BUFFER, not from the now-empty map: history entries number
        # from #1 too, so leaving the counter alone issued a number already
        # standing in the recalled text and the next paste stole its marker
        # (review round 18).
        self._sync_next_marker()
        self.move_cursor(self._end_of_buffer())

    def _end_of_buffer(self) -> tuple[int, int]:
        last_row = self.document.line_count - 1
        return last_row, len(self.document.get_line(last_row))
