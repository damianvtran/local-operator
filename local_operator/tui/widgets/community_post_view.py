"""Full approval details before the owner may Allow a clipped card.

WHY (review R1-5, RFC T6: the card "never approves text you haven't read in
full"). A chief of staff's ``community_post`` card can carry up to 4000
characters (``agent_ops.MAX_TEXT_CHARS``), and the approval card bounds its
question to whatever the dock can spare: at 80x24 that is five rows, which is
the header alone. So the card cannot be where a long post is read. This screen
is: the card's header (title, audience, "shown as your own post", why it asks)
is PINNED at the top, the post text SCROLLS beneath it, and the keys line is
pinned at the bottom — the header can never be scrolled away from the text it
describes.

THE RULE IT FEEDS. Post and music-upload views report that the reader reached
the end. For a credential, every wrapped row must have been visible: jumping to
End must not hide an identifier's distinguishing middle. A body that fits
counts on its first frame. ``ApprovalPrompt`` opens this screen instead of
allowing an unread target. The screen itself never answers the gate: Allow
and Deny stay on the card, so there is one answer path.

Keys: ``↑↓``/``pgup``/``pgdn``/``home``/``end`` scroll; ``esc``, ``q`` or ``v``
go back to the card. ``y``/``n`` do nothing here (a habitual double-press of
``y`` must not approve through a screen that is still showing the top).
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

from local_operator.i18n import keys as i18n_keys
from local_operator.tui.i18n_status import display_tr

_k = i18n_keys.tui_community
_t = display_tr("tui.community")

#: The card's body rows carry this prefix (``agent_ops.post_card``); every
#: other row is header. Splitting on it keeps the card text the single source.
BODY_PREFIX = "┊ "


def split_card(card: str) -> tuple[list[str], list[str]]:
    """``(header lines, body lines)`` of a post card's question text."""

    header: list[str] = []
    body: list[str] = []
    for line in card.splitlines():
        (body if line.startswith(BODY_PREFIX) or body else header).append(line)
    return header, body


class ApprovalDetailScreen(ModalScreen[bool]):
    """Full details as literal text, with an optional pinned header."""

    BINDINGS = [
        Binding("escape", "back", "Back", show=False),
        Binding("q", "back", "Back", show=False),
        Binding("v", "back", "Back", show=False),
        # Own the movement keys rather than letting the focused scroll area
        # animate an End jump through rows the operator cannot review.
        Binding("up", "scroll_by(-1)", "Up", show=False, priority=True),
        Binding("down", "scroll_by(1)", "Down", show=False, priority=True),
        Binding("pageup", "page(-1)", "Page up", show=False, priority=True),
        Binding("pagedown", "page(1)", "Page down", show=False, priority=True),
        Binding("space", "page(1)", "Page down", show=False, priority=True),
        Binding("home", "edge(0)", "Top", show=False, priority=True),
        Binding("end", "edge(1)", "Bottom", show=False, priority=True),
    ]

    def __init__(self, body: str, *, header: str = "", require_all_rows: bool = True) -> None:
        super().__init__()
        self._header = header
        self._body = body
        self._require_all_rows = require_all_rows
        self._layout_shape: tuple[int, int, int] | None = None
        self._read_through = 0
        #: Whether the end of the text has been on screen. Monotonic: scrolling
        #: back up after reading to the end does not un-read it.
        self.read_to_end = False

    def compose(self) -> ComposeResult:
        with Container(classes="analytics-panel"):
            if self._header:
                yield Static(Text(self._header, style="bold"), id="post-view-head")
            with VerticalScroll(id="post-view-scroll") as scroll:
                self._scroll = scroll
                yield Static(Text(self._body), id="post-view-body")
            self._hint = Static(self._hint_text(), id="post-view-hint")
            if not self._header:
                # A narrow screen must still show how to return to the decision.
                self._hint.styles.height = "auto"
            yield self._hint

    def on_mount(self) -> None:
        self.watch(self._scroll, "scroll_y", self._after_scroll, init=False)
        # A body that fits is read on its first laid-out frame.
        self.call_after_refresh(self._note_position)

    def _after_scroll(self, *_: object) -> None:
        self.call_after_refresh(self._note_position)

    def _note_position(self) -> None:
        scroll = self._scroll
        if self.read_to_end or not scroll.is_mounted or not scroll.size.height:
            return
        if self._require_all_rows:
            # A jump to End can leave the only distinguishing part of a long
            # identifier unseen. Advance only from overlapping viewports, and
            # reset partial progress if resizing rewraps the content.
            region = scroll.scrollable_content_region
            total = scroll.virtual_size.height
            if not region.height or not total:
                return
            shape = (region.width, region.height, total)
            if shape != self._layout_shape:
                self._layout_shape = shape
                self._read_through = 0
            top = scroll.scroll_offset.y
            if top <= self._read_through:
                self._read_through = max(self._read_through, top + region.height)
            complete = self._read_through >= total
        else:
            complete = scroll.scroll_y >= scroll.max_scroll_y
        if complete:
            self.read_to_end = True
            self._hint.update(self._hint_text())

    def _hint_text(self) -> Text:
        maker = _k.post_view_keys_read if self.read_to_end else _k.post_view_keys
        return Text(_t(maker()), style="dim")

    def action_scroll_by(self, rows: int) -> None:
        self._scroll.scroll_relative(y=rows, animate=False)

    def action_page(self, direction: int) -> None:
        height = max(1, self._scroll.size.height - 1)
        self._scroll.scroll_relative(y=direction * height, animate=False)

    def action_edge(self, end: int) -> None:
        if end:
            self._scroll.scroll_end(animate=False)
        else:
            self._scroll.scroll_home(animate=False)

    def action_back(self) -> None:
        self._note_position()  # a resize can reveal more without scrolling
        self.dismiss(self.read_to_end)


class CommunityPostScreen(ApprovalDetailScreen):
    """Keep the post's audience and authorship visible while reading its body."""

    def __init__(self, card: str, *, scroll_all: bool = False) -> None:
        # Upload terms have no post delimiter. Pinning them as a header would
        # leave an empty scroll body that wrongly appears read on the first frame.
        header, body = ([], card.splitlines()) if scroll_all else split_card(card)
        super().__init__("\n".join(body), header="\n".join(header), require_all_rows=False)


__all__ = ["ApprovalDetailScreen", "BODY_PREFIX", "CommunityPostScreen", "split_card"]
