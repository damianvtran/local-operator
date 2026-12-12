"""The confirmation card shown BEFORE a Settings change first turns Keenable on.

WHY A CARD AND NOT THE PAGE'S NOTICE ROW (review round 3, M1): the Settings page
paints one truncated row for a message, and at 80 columns the data-handling and
billing clauses of the disclosure were not visible, after the choice had already
been saved. This card shows the WHOLE notice, wrapped, before anything is
written, and the change is saved only on an explicit confirm.

THE ANSWER: ``True`` only for the Confirm button; Esc, Cancel and anything else
answer ``False`` and the caller leaves Settings exactly as it was. Focus starts on
Cancel, so Enter alone never opts in.

LAYOUT CONTRACT: the title and the buttons sit OUTSIDE the scrolling body, so
they paint at any terminal size; only the disclosure scrolls (the same shape as
``move_workset_confirm``). The body is rendered from a ``Content`` with
``markup=False``: the notice carries literal ``[`` ... ``]`` free text (commands,
URLs) that must never be parsed as markup.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, VerticalScroll
from textual.content import Content
from textual.events import Resize
from textual.geometry import Size
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from local_operator.i18n.keys import web_search as _copy
from local_operator.i18n.text import tr

_t = tr("web_search")

#: Mirrored from ``local_operator.tcss`` (``.keenable-confirm``): the card's width
#: cap, its share of the screen, padding, and the fixed rows besides the title
#: text (the blank row above the body, the blank row above the buttons, and a
#: 3-row button).
_CARD_WIDTH = 86
_CARD_SHARE = 0.9
_CARD_PAD_Y = 2
_CARD_PAD_X = 4
_FIXED_ROWS = 1 + 1 + 3


class KeenableConfirmScreen(ModalScreen[bool]):
    """Answer ``True`` (turn it on) or ``False`` (cancel); see the module docstring."""

    #: Esc cancels. The arrows and page keys scroll the disclosure from wherever
    #: focus is (it starts on Cancel), so a short terminal never hides a clause.
    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("up", "scroll_body('up')", show=False),
        Binding("down", "scroll_body('down')", show=False),
        Binding("pageup", "scroll_body('pageup')", show=False),
        Binding("pagedown", "scroll_body('pagedown')", show=False),
    ]

    def __init__(self, notice: str) -> None:
        super().__init__()
        self._notice = notice

    # -- copy ----------------------------------------------------------------

    def title_text(self) -> str:
        return _t(_copy.keenable_confirm_title())

    def body_text(self) -> str:
        return self._notice

    # -- layout --------------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Container(classes="keenable-confirm"):
            yield Static(Content(self.title_text()), id="keenable-confirm-title", markup=False)
            with VerticalScroll(id="keenable-confirm-body", classes="gap-above"):
                yield Static(Content(self.body_text()), id="keenable-confirm-text", markup=False)
            with Horizontal(id="keenable-confirm-buttons", classes="gap-above"):
                yield Button(
                    _t(_copy.keenable_confirm_button()),
                    id="keenable-confirm-yes",
                    variant="warning",
                )
                yield Button(_t(_copy.keenable_cancel_button()), id="keenable-confirm-no")

    def on_mount(self) -> None:
        self._fit(self.app.size)
        # The safe default: Enter on first paint cancels.
        self.query_one("#keenable-confirm-no").focus()

    def on_resize(self, event: Resize) -> None:
        self._fit(event.size)

    def _fit(self, size: Size) -> None:
        """Give the disclosure exactly the rows the card has left.

        Measured at the card's real inner width (the screen's gutter is taken
        off first, as ``move_workset_confirm._fit`` documents), so the title may
        wrap without pushing the buttons off the screen and the body scrolls
        instead of clipping when the terminal is short.
        """
        gutter = self.styles.gutter
        width = max(1, size.width - gutter.width)
        height = max(1, size.height - gutter.height)
        inner = max(10, min(_CARD_WIDTH, int(width * 0.95)) - _CARD_PAD_X)
        rows = _CARD_PAD_Y + _FIXED_ROWS + len(Content(self.title_text()).wrap(inner))
        budget = max(3, int(height * _CARD_SHARE) - rows)
        self.query_one("#keenable-confirm-body").styles.max_height = budget

    # -- behaviour -----------------------------------------------------------

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(event.button.id == "keenable-confirm-yes")

    def action_cancel(self) -> None:
        self.dismiss(False)

    def action_scroll_body(self, direction: str) -> None:
        body = self.query_one("#keenable-confirm-body", VerticalScroll)
        if direction == "up":
            body.scroll_up(animate=False)
        elif direction == "down":
            body.scroll_down(animate=False)
        elif direction == "pageup":
            body.scroll_page_up(animate=False)
        else:
            body.scroll_page_down(animate=False)
