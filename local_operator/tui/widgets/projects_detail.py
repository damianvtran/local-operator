"""The projects page's DETAIL state (S6d parity P2): one project as a page.

The detail shows the record a reader asked about — overview, description,
milestones (``↵`` toggles completion), todos and sessions — inside the same
mode as the canvases, so the mode's invariants (focus restore, greyed dock,
one page per screen, ``r`` recomposition) hold here too (spec §1/§10.1).
LOH-19 P2 adds `e` (edit the project), `a` (add a milestone) and `x` (remove
the selected one behind an inline y/n question) as the VIEW's keys; this page
owns only the confirm's key discipline, so the question can swallow `y`/`n`
before any row action or view binding reads them.

Why a WIDGET TREE and not a painted canvas like the canvases are: the
description is rendered through the transcript's own rich-``Markdown`` path,
rows are individual click targets, and Textual's own scroll container gives
the page wheel, scrollbars and ``scroll_visible`` for free (the settings
mechanics the spec names). The page stays I/O-free like the rest of the
mode: it renders the ONE composed view row it was handed and relays row
actions through the callback ``ProjectsView`` installs — it never reads the
store, the runtime, or a session directory. The ``r`` key and every message
belong to the host.

The ruler is NOT painted here: the view paints the rule row from
:meth:`ProjectDetailPage.section_anchors` — the same zero-row sticky
counterpart the canvases use (design §6, "on the detail page the same row
names the current in-page section").
"""

from __future__ import annotations

from typing import Any, Callable

from rich.markdown import Markdown
from rich.text import Text
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.geometry import Region
from textual.widgets import Static

# i18n: the empty-state placeholders below are user-facing detail-page
# copy; they live in tui.projects with the rest of the projects surface.
from local_operator.i18n.keys import tui_projects as _x
from local_operator.i18n.text import tr
from local_operator.logger import get_logger
from local_operator.tui.link_markup import autolink_bare_urls
from local_operator.tui.projects_render import (
    UPDATE_BODY_LINES,
    UPDATES_PER_PAGE,
    StyleFor,
    attachment_path_text,
    attachment_row_text,
    detail_meta_line,
    detail_milestone_row_text,
    detail_section_heading,
    detail_session_row_text,
    detail_todo_lines,
    older_updates_text,
    update_body_is_clamped,
    update_body_lines,
    update_day_label,
    update_more_lines_text,
    update_stamp_text,
)
from local_operator.tui.widgets.image_block import ImageBlock

_t = tr("tui.projects")

logger = get_logger(__name__)

#: How many opened image payloads the page keeps for re-shows. An attachment
#: may be 5 MB (``ATTACHMENT_MAX_BYTES``) and its base64 a third larger again,
#: so the cache is bounded rather than trusting the per-update cap: the reader
#: who opens a fourth picture loses the first, and the row says so by painting
#: its closed state again rather than a stale frame.
PREVIEW_CACHE_MAX = 3

#: How many deferred passes the preview's reveal may take. The re-show mounts
#: the picture in the SAME turn the reveal is queued for, so the first pass
#: scrolls against a scroller that is still one layout behind it: its
#: ``max_scroll_y`` is the OLD content's, the clamp eats the delta (measured: no
#: movement at all) and the block lands wherever the settle leaves it — QA
#: round 2's Q2-1, where the same code landed right on the pin's own feed and
#: left 0 of 18 picture rows visible at the 60-column floor on a longer one.
#: Each pass re-derives the geometry, so the second lands and the third
#: confirms; the bound keeps a page that cannot satisfy the anchor (a block at
#: the very start of the content) from spinning.
PREVIEW_REVEAL_PASSES = 3

#: A row action the page relays to its host: ``(kind, row)`` with kind
#: ``"session"`` (open the conversation), ``"milestone"`` (toggle it) or
#: ``"attachment"`` (hand the copied file to the platform opener). The two
#: other row-scoped keys (`y` copy, `space` preview) never travel this path:
#: they act on the SELECTED row through the page's own accessors, so they
#: need no row of their own to be clicked.
RowAction = Callable[[str, dict[str, Any]], None]


class DetailRow(Static):
    """One row of the detail page.

    ``selectable`` decides whether the cursor may land here; ``action_label``
    is what the ``↵`` hint spells for the row (``open`` / ``toggle``), and
    ``activate`` is what ``↵`` — or a row's second click — does. Rows that are
    informational only (headings, prose, meta, todo lines) keep the defaults.
    """

    selectable = False
    #: ``(label, count)`` of the section this row starts, on heading rows only.
    section: tuple[str, str | None] | None = None
    #: The section a SELECTABLE row belongs to — the label of the last heading
    #: before it, read by the section jumps.
    section_label: str = ""

    def __init__(self, *, classes: str = "") -> None:
        super().__init__(classes=f"projects-detail-row {classes}".strip())

    def set_selected(self, selected: bool) -> None:
        """Repaint for the cursor landing on / leaving this row (no-op base)."""

    def action_label(self) -> str | None:
        return None

    def action_verb(self) -> str | None:
        """The bare verb — the hint's fallback when the named form cannot fit."""
        return None

    def activate(self) -> None:
        return None


class DetailHeadingRow(DetailRow):
    """``milestones (1/3)`` and its underline — the section's first row."""

    def __init__(
        self, name: str, count: str | None, style_for: StyleFor, *, gap: bool = True
    ) -> None:
        """``gap`` carries the blank row above the heading (``.gap-above``).

        That class is the sheet's ONLY vertical spacing declaration — the
        minimalism guard pins the count at one, so a rule-level margin here
        would be a second source AND could silently double with the class.
        The page withholds it from its first row: the heading that opens the
        page must not push every following row (and every section anchor)
        down one.
        """
        super().__init__(
            classes="projects-detail-heading gap-above" if gap else "projects-detail-heading"
        )
        self.section = (name, count)
        head, underline = detail_section_heading(name, count)
        text = Text(no_wrap=True)
        text.append(head, style=style_for("name"))
        text.append("\n" + underline, style=style_for("dim"))
        self.update(text)


class DetailSentenceRow(DetailRow):
    """One dim honest sentence (``no milestones set``, ``no sessions linked``)."""

    def __init__(self, sentence: str, style_for: StyleFor) -> None:
        super().__init__(classes="projects-detail-sentence")
        self.update(Text(sentence, style=style_for("dim"), no_wrap=True))


class DetailDayRow(DetailRow):
    """A day group's header inside the updates feed (spec §7.3).

    Not selectable and not a section: it groups the entries under it the way
    the timeline's axis rows group cards, so the ruler (which names SECTIONS)
    never reports it.

    ``gap`` carries the blank row above it (``.gap-above``, the sheet's single
    sanctioned spacing declaration): a day boundary is the feed's LARGER unit,
    and without it a body's own paragraph break read as the same gap as a new
    day (design review round 1, D3).
    """

    def __init__(self, label: str, style_for: StyleFor, *, gap: bool = True) -> None:
        super().__init__(classes="projects-detail-day gap-above" if gap else "projects-detail-day")
        self.update(Text(label, style=style_for("dim"), no_wrap=True))


class DetailUpdateStampRow(DetailRow):
    """One feed entry's stamp line — ``↵`` toggles its clamped body (§7.3).

    The verb exists only when there is a tail to open (design review round 1,
    D1): a one-line entry advertised ``↵ expand`` and its press flipped the
    label while the painted rows stayed byte-identical — a hint for a key that
    does nothing, which is exactly what this page's own rule forbids.
    """

    selectable = True

    def __init__(
        self,
        entry: dict[str, Any],
        *,
        key: str,
        expandable: bool,
        expanded: bool,
        on_toggle: Callable[[str], None],
        style_for: StyleFor,
    ) -> None:
        super().__init__(classes="projects-detail-update")
        self._entry = entry
        # The entry's stable identity, not its ordinal: the toggle keys the
        # expanded set by this (agent review round 1, MINOR-1).
        self._key = key
        self._expandable = expandable
        self._expanded = expanded and expandable
        self._on_toggle = on_toggle
        self._style_for = style_for
        self.section_label = "updates"
        self.set_selected(False)

    def set_selected(self, selected: bool) -> None:
        self.update(update_stamp_text(self._entry, selected=selected, style_for=self._style_for))

    def action_label(self) -> str | None:
        """The verb NAMED at its effect, or none when nothing would happen."""
        if not self._expandable:
            return None
        return "collapse" if self._expanded else "expand"

    def action_verb(self) -> str | None:
        return self.action_label()

    def activate(self) -> None:
        if not self._expandable:
            return
        self._on_toggle(self._key)


class DetailUpdateBodyRow(DetailRow):
    """One feed entry's markdown body, clamped to :data:`UPDATE_BODY_LINES`.

    The body goes through the transcript's rich-Markdown path, the same one
    the description uses. Unclamped, a long entry would dominate the page and
    push the sections below it off the viewport; the marker row under it names
    the key that opens the rest.
    """

    def __init__(self, text: str, *, expanded: bool, style_for: StyleFor) -> None:
        super().__init__(classes="projects-detail-update-body")
        lines = update_body_lines(text)
        self._shown = "\n".join(lines if expanded else lines[:UPDATE_BODY_LINES]).strip()
        if self._shown:
            self.update(Markdown(autolink_bare_urls(self._shown)))
        else:
            self.update(Text(_t(_x.detail_no_text()), style=style_for("dim"), no_wrap=True))

    def readback(self) -> str | None:
        """The body's source, for ``painted_rows`` (the prose row's reason)."""
        return self._shown or None


class DetailUpdateMarkerRow(DetailRow):
    """The clamp marker under an overflowing entry (spec §7.3)."""

    def __init__(self, count: int, *, expanded: bool, style_for: StyleFor) -> None:
        super().__init__(classes="projects-detail-update-marker")
        self.update(update_more_lines_text(count, expanded=expanded, style_for=style_for))


class DetailAttachmentRow(DetailRow):
    """One attachment affordance — ``↵`` opens the file with the OS (§7.4).

    The path is NOT part of this widget: a two-line ``Text`` inside one ``Static``
    measured as four rows and painted the path's continuation as a bare ``→``
    (caught in the frame pass). The path gets its own row under this one
    (:class:`DetailAttachmentPathRow`), which is also why the row's own verb
    stays the affordance's.
    """

    selectable = True

    def __init__(
        self,
        attachment: dict[str, Any],
        *,
        on_action: RowAction,
        style_for: StyleFor,
        preview_open: bool = False,
    ) -> None:
        super().__init__(classes="projects-detail-attachment")
        self._attachment = attachment
        self._on_action = on_action
        self._style_for = style_for
        self.section_label = "updates"
        #: Whether this row's own picture is mounted just now — the affordance
        #: reads `· space hide` rather than `· space` while it is (agent review
        #: round 2, N2: the row and the ladder must not name the same key two
        #: ways). It is set at construction because every open and close
        #: rebuilds the rows through ``_reshow``.
        self._preview_open = preview_open
        #: The box width the row last fit itself to (``None`` until measured),
        #: and whether the cursor is on it — both feed :meth:`set_selected`.
        self._width: int | None = None
        self._selected = False
        self.set_selected(False)

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self.update(
            attachment_row_text(
                self._attachment,
                selected=selected,
                style_for=self._style_for,
                width=self._width,
                previewable=self.can_preview(),
                preview_open=self._preview_open,
            )
        )

    def fit_width(self, width: int) -> None:
        """Fit the row to the box — the path row's rule (spec §7.4).

        The row carries the `· space` affordance while selected (design review
        round 1, D1) and it must not wrap: a ``Static`` wraps what it is given
        whatever its ``no_wrap`` says, which is the defect that put the path on
        its own fitted row in the first place (see ``attachment_path_text``).

        ``width`` is the PAGE's content width, and it is one cell wider than
        this row's own box whenever the vertical scrollbar is up (measured: 96
        against 95), so fitting to it left the fitted line a cell too wide and
        Textual wrapped the tail — the size on an unselected row, the `· space`
        affordance on the selected one, taking a row from the page above the
        path line (agent review round 2, A1). The row's own CONTENT REGION is
        the box it renders into; the argument is only the fallback for a row
        that has not been laid out yet.

        Nothing here re-fits on the row's OWN resize INLINE, deliberately: the
        page already fits after every re-show and every page resize through
        ``call_after_refresh(self._fit_meta)``, but the vertical scrollbar
        arriving narrows this row's content region without touching the page's,
        so the fit it was handed then is one cell too wide (a stored 94 against
        a settled 93 is what wraps the tail). :meth:`on_resize` closes that gap
        with a DEFERRED refit: doing it inside the layout pass re-enters it,
        which was measured inflating a boundary-length row to three blank rows
        at 100x30 and four at 60 columns.
        """
        gutter_w = int(self.styles.gutter.width)
        if self.content_region.width > 0:
            target = self.content_region.width
        elif self.size.width > 0:
            target = max(1, self.size.width - gutter_w)
        elif width > 0:
            target = max(1, width - gutter_w)
        else:
            return
        if target <= 0:
            return
        if self._width == target:
            # If a pre-fit layout pass left the Static stuck at a multi-line
            # box height even after fitting to `target`, re-request layout so
            # Textual re-measures the 1-line content instead of short-circuiting.
            if self.size.height > 1:
                self.refresh(layout=True)
            return
        self._width = target
        self.set_selected(self._selected)

    def _refit_after_resize(self) -> None:
        self.fit_width(self.size.width)

    def on_resize(self) -> None:
        """Re-fit when this row's own box moves — deferred, never inline."""
        self.call_after_refresh(self._refit_after_resize)

    def action_label(self) -> str | None:
        """No verb while the copy is gone (UX round 1, U3).

        The row cannot do what ``open`` promises, so it stops offering the
        key — the same rule the page's other verbs follow — and the path row's
        ``[missing on disk]`` is what says why.
        """
        return None if self._attachment.get("missing") else "open"

    def action_verb(self) -> str | None:
        return self.action_label()

    def activate(self) -> None:
        if self._attachment.get("missing"):
            return
        self._on_action("attachment", self._attachment)

    def has_path(self) -> bool:
        """Whether there is an absolute path to copy or to read (spec §7.4).

        A pathless record — a hand-edited store row, or one whose copy step
        died before the path was written — has nothing to put on the
        clipboard and nothing to read, so the two row-scoped keys are not
        offered for it. The path line already says ``(no path recorded)``,
        which is the honest account of why.
        """
        return bool(str(self._attachment.get("path") or ""))

    def can_preview(self) -> bool:
        """Whether ``space`` may show this file's pixels (spec §7.4, staged part).

        Images only: a data file has no pixels to show, and a copy that is
        gone cannot be read at all. The page says which of the two applies
        rather than offering a verb it cannot honour (the row's ``open`` rule).
        """
        return (
            str(self._attachment.get("kind") or "data") == "image"
            and self.has_path()
            and not self._attachment.get("missing")
        )

    def attachment(self) -> dict[str, Any]:
        """The store row this affordance stands for — the view's payload."""
        return self._attachment


class DetailAttachmentPreviewRow(DetailRow):
    """The inline preview of one image attachment (spec §7.4, staged part).

    Terminals CAN show pixels when the terminal and the transport allow it,
    and the repo already owns that stack (:mod:`local_operator.tui.images` +
    :class:`ImageBlock`). The row is a thin container: the block makes every
    rendering decision — kitty placement, half-cells, the one-row receipt on
    a terminal that cannot take pixels, and the ``unavailable`` receipt for
    bytes that will not decode — so the page cannot disagree with the
    transcript about what "rendering an image" means.

    Not selectable, like the path row above it: the affordance that owns the
    verb is the attachment row, and a cursor stop inside a picture would make
    `↑↓` cost a press per pixel row.
    """

    selectable = False

    def __init__(
        self,
        attachment: dict[str, Any],
        *,
        data_b64: str,
        mime_type: str,
        style_for: StyleFor,
    ) -> None:
        super().__init__(classes="projects-detail-attachment-preview")
        self._attachment = attachment
        self._style_for = style_for
        #: Built here, mounted by ``compose``: the block must exist before the
        #: row is mounted so the page can answer "is this file on screen?"
        #: without reaching into the widget tree.
        self._block = ImageBlock(
            data_b64,
            mime_type,
            label=str(attachment.get("name") or ""),
        )
        self.section_label = "updates"

    def compose(self):  # type: ignore[override]
        yield self._block

    def block(self) -> ImageBlock:
        """The image widget this row mounted — what the tests and the app read."""
        return self._block

    def path(self) -> str:
        """The stored copy this preview shows — the row's own identity.

        The same key the page's preview state is held under, so the reveal can
        find the row a keypress just added without a second lookup table.
        """
        return str(self._attachment.get("path") or "")

    def readback(self) -> str | None:
        """What the preview actually paints: its pixels' cell grid or a receipt.

        The block owns the text; reading it through ``content`` is the same
        accessor ``painted_rows`` already uses for ``Static`` children, so the
        page's readback and its frame cannot disagree.
        """
        content = getattr(self._block, "content", None)
        plain = getattr(content, "plain", None)
        return str(plain) if plain else None


class DetailAttachmentPathRow(DetailRow):
    """``→ <path>`` under its attachment, always shown (spec §7.4).

    Not selectable: the affordance above it carries the verb, so a second
    cursor stop on the same file would make `↑↓` cost two presses per
    attachment. The ``[missing on disk]`` marker rides this line.
    """

    def __init__(self, attachment: dict[str, Any], style_for: StyleFor) -> None:
        super().__init__(classes="projects-detail-attachment-path")
        self._attachment = attachment
        self._style_for = style_for
        #: The box width this row last fit itself to, so a resize that does not
        #: move the box does not re-cut the text (``None`` until measured).
        self._width: int | None = None
        self.update(attachment_path_text(attachment, style_for=style_for))

    def fit_width(self, width: int) -> None:
        """Re-fit the path to the width the ROW actually has, not the page's.

        Textual wraps a ``Static``'s text regardless of ``no_wrap``, so a long
        path must be cut HERE, with an ellipsis; the two widths differ by the
        scrollbar's column (measured: the page's content box is 96 cells while
        the row's own region is 95), and fitting to the larger one left the
        last cell to wrap onto a row of its own.
        """
        # The CONTENT REGION — the box minus its padding — not the outer size
        # and not `content_size` (which is the TEXT's own size, so fitting to it
        # is circular: measured at 60 cols it answered the un-padded width and
        # the fitted path wrapped onto a second row). The stored width also
        # keeps a second fit at the same box from re-cutting the text.
        gutter_w = int(self.styles.gutter.width)
        if self.content_region.width > 0:
            target = self.content_region.width
        elif self.size.width > 0:
            target = max(1, self.size.width - gutter_w)
        elif width > 0:
            target = max(1, width - gutter_w)
        else:
            return
        if target <= 0:
            return
        if target == self._width:
            if self.size.height > 1:
                self.refresh(layout=True)
            return
        self._width = target
        self.update(attachment_path_text(self._attachment, width=target, style_for=self._style_for))

    def _refit_after_resize(self) -> None:
        self.fit_width(self.size.width)

    def on_resize(self) -> None:
        """Re-fit when this row's own box moves — deferred, never inline.

        The page fits after its own resizes and after every re-show, but the
        vertical scrollbar arriving narrows this row's box without resizing the
        page, and the fit it was handed then is one cell too wide (the trap the
        docstring above records — agent review round 2's A1 is the same one on
        the affordance row). The refit runs on the next refresh: doing it inside
        the layout pass re-enters it.
        """
        self.call_after_refresh(self._refit_after_resize)

    def readback(self) -> str | None:
        """The path line as plain text, for ``painted_rows``."""
        return attachment_path_text(self._attachment).plain or None


class DetailMetaRow(DetailRow):
    """The overview sentence; rebuilt on resize because it sheds by width."""

    def __init__(self, view: dict[str, Any], style_for: StyleFor) -> None:
        super().__init__(classes="projects-detail-meta")
        self._view = view
        self._style_for = style_for
        self.fit_width(self.size.width)

    def fit_width(self, width: int) -> None:
        if width > 0:
            self.update(detail_meta_line(self._view, width=width, style_for=self._style_for))


class DetailProseRow(DetailRow):
    """The description, through the transcript's own rich-Markdown path.

    Empty reads the honest sentence — WITHOUT the spec's `— e edits one`
    tail, which advertises a key that arrives with the form slice (P4); the
    copy lands with it.
    """

    def __init__(self, description: str, style_for: StyleFor) -> None:
        super().__init__(classes="projects-detail-prose")
        self._source = description
        if description.strip():
            self.update(Markdown(autolink_bare_urls(description)))
        else:
            self.update(Text(_t(_x.detail_no_description()), style=style_for("dim"), no_wrap=True))

    def readback(self) -> str | None:
        """The description's source text for ``painted_rows`` (UX round 1, U6).

        The row holds a rich ``Markdown`` renderable, which carries no
        ``.plain``; without this the page's own readback showed ``""`` for the
        description — the slice's headline feature, unassertable. ``None`` on
        the empty case, so the honest sentence still reads from the row's
        plain ``Text``.
        """
        return self._source if self._source.strip() else None


class DetailMilestoneRow(DetailRow):
    """One milestone; ``↵`` toggles completion (the store op the tool uses)."""

    selectable = True

    def __init__(
        self,
        row: dict[str, Any],
        *,
        section_label: str,
        on_action: RowAction,
        style_for: StyleFor,
    ) -> None:
        super().__init__(classes="projects-detail-milestone")
        self._row = row
        self._style_for = style_for
        self._on_action = on_action
        self.section_label = section_label
        self.set_selected(False)

    def set_selected(self, selected: bool) -> None:
        self.update(
            detail_milestone_row_text(self._row, selected=selected, style_for=self._style_for)
        )

    def action_label(self) -> str | None:
        """The verb NAMED at its target (UX round 1, U3).

        ``toggle step 00`` rather than a bare ``toggle``: a reader scrolled
        away from the row cursor could not predict what the press would
        change — or that it would yank the viewport back to the row. The bare
        verb is the hint ladder's low rung (``action_verb``), so a long name
        sheds before the key does.
        """
        name = str(self._row.get("name") or "")
        return f"toggle {name}" if name else "toggle"

    def action_verb(self) -> str | None:
        return "toggle"

    def activate(self) -> None:
        self._on_action("milestone", self._row)

    @property
    def milestone_payload(self) -> dict[str, Any]:
        """The row's payload, for the remove key's confirm (LOH-19 P2)."""
        return self._row


class DetailSessionRow(DetailRow):
    """One linked session; ``↵`` runs the shipped conversation ladder for it."""

    selectable = True

    def __init__(
        self,
        row: dict[str, Any],
        *,
        own_session: str | None,
        section_label: str,
        on_action: RowAction,
        style_for: StyleFor,
    ) -> None:
        super().__init__(classes="projects-detail-session")
        self._row = row
        self._own_session = own_session
        self._style_for = style_for
        self._on_action = on_action
        self.section_label = section_label
        self.set_selected(False)

    def set_selected(self, selected: bool) -> None:
        self.update(
            detail_session_row_text(
                self._row,
                selected=selected,
                own_session=self._own_session,
                style_for=self._style_for,
            )
        )

    def action_label(self) -> str | None:
        return "open"

    def action_verb(self) -> str | None:
        return "open"

    def activate(self) -> None:
        self._on_action("session", self._row)

    @property
    def session_payload(self) -> dict[str, Any]:
        """The row's payload, for the quick-send target (spec §7.5.1)."""
        return self._row


class DetailTodoRow(DetailRow):
    """One ``todos`` line (information only, like the spec says: no actions)."""

    def __init__(self, text: Text) -> None:
        super().__init__(classes="projects-detail-todo")
        self.update(text)


class ProjectDetailPage(VerticalScroll):
    """The detail state's body: a scroll of rows with a clamped row cursor.

    Cursor semantics follow the settings page the spec cites: ``↑↓`` move the
    cursor (CLAMPED) and reveal it, page keys and the wheel scroll the
    viewport and leave the cursor alone. ``esc``/``r``/section jumps are the
    view's (one binding list); this widget answers the queries those actions
    need and repaints when the selection moves.

    ``up``/``down`` are bound HERE, not only on the view: a focused scroll
    container consumes the arrows for its own default scrolling before an
    ancestor binding sees them (measured: the row cursor never moved), so the
    page routes them back through the host's nav callback — the same ``move``
    path the hint arming shares. ``pgup``/``pgdn`` are deliberately left to
    the container: on this page a page key scrolls the viewport and leaves
    the row cursor, which is the shipped split.
    """

    can_focus = True

    BINDINGS = [
        Binding("up", "cursor_up", "Move up", show=False),
        Binding("down", "cursor_down", "Move down", show=False),
    ]

    def __init__(
        self,
        on_action: RowAction,
        style_for: StyleFor,
        on_nav: Callable[[int], None] | None = None,
        on_state_change: Callable[[], None] | None = None,
        on_confirm: Callable[[bool, str], None] | None = None,
    ) -> None:
        super().__init__(classes="projects-detail")
        self._on_action = on_action
        self._style_for = style_for
        self._on_nav = on_nav
        #: The remove-milestone y/n answer, relayed to the host (LOH-19 P2).
        #: The page owns the KEYBOARD discipline (y/n/esc while the question is
        #: up); the VIEW owns the question row, because the page is the scroll
        #: container and a child row would scroll away from the reader.
        self._on_confirm = on_confirm
        #: The milestone name the confirm is about, or ``None`` when it is down.
        self._confirm_name: str | None = None
        self._view: dict[str, Any] | None = None
        self._own_session: str | None = None
        self._project_id: str | None = None
        self._project_name = ""
        #: Feed entries the reader has opened past the clamp, keyed by the
        #: entry's own ``(project, stamp, length)`` rather than by its ordinal.
        #: Page-local VIEW state (never written anywhere): `↵` on an entry's
        #: stamp toggles it and a re-show keeps what the reader opened. An
        #: ORDINAL was the first spelling and it leaked twice (agent review
        #: round 1, MINOR-1): ordinals are positions in the reversed feed, so
        #: the key set is what keeps one project's expansion out of the next
        #: and what survives an update being appended underneath the reader.
        self._expanded: set[str] = set()
        #: The project whose entries the expanded set belongs to.
        self._expanded_project: str | None = None
        #: Image previews the reader opened — page-local VIEW state like the
        #: expansion set above, never written to the store. Keyed by the
        #: stored copy's own path (the one thing unique to one attachment
        #: row), holding the base64 the host read for us. Bounded on purpose:
        #: an attachment may be 5 MB, so the retained payload is capped at
        #: :data:`PREVIEW_CACHE_MAX` open pictures, oldest dropped first. The
        #: rows are re-shown out of it, which is what keeps a preview on
        #: screen across `r` instead of silently collapsing under the reader.
        self._previews: dict[str, tuple[str, str]] = {}
        self._preview_open: list[str] = []
        #: Paths whose payload the host is reading right now, and the ones the
        #: reader dismissed while that read was in flight. Without them a
        #: second `space` started a second read of a 5 MB copy and looked like
        #: a dead key, and the first read's answer would re-open what the
        #: reader had just closed (agent review round 1, M2).
        self._preview_pending: set[str] = set()
        self._preview_cancelled: set[str] = set()
        #: The project whose previews these are (same rule as the expansion set).
        self._previews_project: str | None = None
        #: The host's chrome refresh, installed by the view: a toggle changes
        #: the selected row's verb, and the hint row must re-sync with it
        #: (UX review round 1, U2).
        self._on_state_change: Callable[[], None] | None = on_state_change
        self._selectables: list[DetailRow] = []
        self._selected = 0

    @property
    def project_id(self) -> str | None:
        """The project every row on this page was built from (write provenance).

        The row verbs relay THIS id, not the canvas cursor's current row:
        bound to the same snapshot that built the rows, a write can never
        land on a project the row did not come from (QA round 1, Q1).
        """
        return self._project_id

    @property
    def project_name(self) -> str:
        """The built project's name — the jump sentence's subject."""
        return self._project_name

    def action_cursor_up(self) -> None:
        if self._on_nav is not None:
            self._on_nav(-1)

    def action_cursor_down(self) -> None:
        if self._on_nav is not None:
            self._on_nav(1)

    # -- composition --------------------------------------------------------
    def show(
        self,
        view: dict[str, Any],
        *,
        own_session: str | None,
        selected: int | None = None,
        style_for: StyleFor | None = None,
    ) -> None:
        """(Re)build the page for one composed project view.

        ``selected`` keeps the cursor across a refresh; a fresh entry lands on
        the first selectable row. ``style_for`` re-binds the row styles for
        every show: the resolver is built AT THIS MOMENT, so a theme switch
        under an open page repaints in the new palette on the next re-show
        (UX round 1, U2 — the org chart's rule, which the constructor-only
        capture had defeated).
        """
        if style_for is not None:
            self._style_for = style_for
        self._view = view
        self._own_session = own_session
        # The rows' provenance, captured in the SAME snapshot the rows are
        # built from: the id and name every row verb must target (QA round 1,
        # Q1 — a retarget once let `↵` write into the project under the
        # cursor while the body showed another).
        project_value = view.get("project")
        project = project_value if isinstance(project_value, dict) else {}
        self._project_id = str(project.get("id") or "") or None
        self._project_name = str(project.get("name") or "")
        # Expansion is per-project VIEW state: land on a different row and the
        # set starts over (agent review round 1, MINOR-1 — the ordinals leaked
        # across projects, and drifted when an update was appended).
        if self._project_id != self._expanded_project:
            self._expanded.clear()
            self._expanded_project = self._project_id
            # A question about one project's milestone must never outlive the
            # page it was asked on.
            self._confirm_name = None
        # Previews are per-project view state on the same rule: the payloads
        # are the previous project's files, and a row that outlived them would
        # paint a picture under a heading it no longer belongs to.
        if self._project_id != self._previews_project:
            self._previews.clear()
            self._preview_open.clear()
            self._preview_pending.clear()
            self._preview_cancelled.clear()
            self._previews_project = self._project_id
        children = self._build(view, own_session)
        self.remove_children()
        self.mount_all(children)
        self._selectables = [row for row in children if getattr(row, "selectable", False)]
        self._selected = max(
            0, min(selected if selected is not None else 0, max(len(self._selectables) - 1, 0))
        )
        self._restyle()
        self.call_after_refresh(self._reveal_selected)
        self.call_after_refresh(self._fit_meta)

    def _build(self, view: dict[str, Any], own_session: str | None) -> list[DetailRow]:
        project_value = view.get("project")
        project = project_value if isinstance(project_value, dict) else {}
        rows: list[DetailRow] = []

        rows.append(DetailHeadingRow("overview", None, self._style_for, gap=False))
        rows.append(DetailMetaRow(view, self._style_for))

        rows.append(DetailHeadingRow("description", None, self._style_for))
        rows.append(DetailProseRow(str(project.get("description") or ""), self._style_for))

        rows.extend(self._update_rows(project))

        milestones = [m for m in project.get("milestones") or [] if isinstance(m, dict)]
        done = sum(1 for m in milestones if m.get("completed_at"))
        rows.append(
            DetailHeadingRow(
                "milestones",
                f"{done}/{len(milestones)}" if milestones else None,
                self._style_for,
            )
        )
        if milestones:
            for milestone in milestones:
                rows.append(
                    DetailMilestoneRow(
                        milestone,
                        section_label="milestones",
                        on_action=self._on_action,
                        style_for=self._style_for,
                    )
                )
        else:
            rows.append(DetailSentenceRow("no milestones set", self._style_for))

        rows.append(DetailHeadingRow("todos", None, self._style_for))
        for line in detail_todo_lines(view, own_session=own_session, style_for=self._style_for):
            rows.append(DetailTodoRow(line))

        sessions_value = view.get("sessions")
        sessions: list[Any] = sessions_value if isinstance(sessions_value, list) else []
        working = [
            row
            for row in sessions
            if not (isinstance(row, dict) and row.get("role") == "coordination")
        ]
        filed = [
            row for row in sessions if isinstance(row, dict) and row.get("role") == "coordination"
        ]
        # The count is the split's, in the same words the canvases and the
        # footer strip use: a filing must never be read as one of the count's
        # working sessions.
        if not sessions:
            count = None
        elif working and filed:
            count = f"{len(working)} working · {len(filed)} filed"
        elif filed:
            count = f"{len(filed)} filed"
        else:
            count = str(len(working))
        rows.append(DetailHeadingRow("sessions", count, self._style_for))
        if sessions:
            for session_row in sessions:
                if not isinstance(session_row, dict):
                    continue
                rows.append(
                    DetailSessionRow(
                        session_row,
                        own_session=own_session,
                        section_label="sessions",
                        on_action=self._on_action,
                        style_for=self._style_for,
                    )
                )
        else:
            rows.append(DetailSentenceRow("no sessions linked", self._style_for))
        return rows

    def _update_rows(self, project: dict[str, Any]) -> list[DetailRow]:
        """The ``updates`` section: day-grouped entries, newest first (spec §7.3).

        The store keeps the log oldest-first; the page reverses it and groups
        by LOCAL day, because the feed is read as a diary. An entry's body is
        clamped (``↵`` on its stamp opens the rest), and its attachments are
        child rows carrying the kind, the size and the path. The render cap
        keeps one trailing row naming whatever the page did not draw — the
        store still has it.
        """
        entries = [e for e in project.get("updates") or [] if isinstance(e, dict)]
        rows: list[DetailRow] = [
            DetailHeadingRow("updates", str(len(entries)) if entries else None, self._style_for)
        ]
        if not entries:
            rows.append(DetailSentenceRow("no updates recorded yet", self._style_for))
            return rows
        newest_first = list(reversed(entries))
        shown = newest_first[:UPDATES_PER_PAGE]
        day = ""
        for entry in shown:
            label = update_day_label(str(entry.get("at") or ""))
            if label != day:
                day = label
                # The day group is the LARGER unit, so it gets the blank row
                # before it (design review round 1, D3): the sheet's single
                # sanctioned spacing declaration, applied like every heading's.
                rows.append(DetailDayRow(f"── {label} ──", self._style_for, gap=True))
            body = str(entry.get("text") or "")
            key = self._entry_key(entry)
            expandable = update_body_is_clamped(body)
            expanded = expandable and key in self._expanded
            rows.append(
                DetailUpdateStampRow(
                    entry,
                    key=key,
                    expandable=expandable,
                    expanded=expanded,
                    on_toggle=self._toggle_entry,
                    style_for=self._style_for,
                )
            )
            rows.append(DetailUpdateBodyRow(body, expanded=expanded, style_for=self._style_for))
            hidden = len(update_body_lines(body)) - UPDATE_BODY_LINES
            if hidden > 0:
                rows.append(
                    DetailUpdateMarkerRow(hidden, expanded=expanded, style_for=self._style_for)
                )
            attachments = [a for a in entry.get("attachments") or [] if isinstance(a, dict)]
            for attachment in attachments:
                path = str(attachment.get("path") or "")
                rows.append(
                    DetailAttachmentRow(
                        attachment,
                        on_action=self._on_action,
                        style_for=self._style_for,
                        # The row's affordance flips to `space hide` while its
                        # own picture is mounted (agent review round 2, N2).
                        preview_open=bool(path) and path in self._preview_open,
                    )
                )
                rows.append(DetailAttachmentPathRow(attachment, self._style_for))
                # The preview rides directly under the path line it belongs to,
                # and only while the reader has it open: the feed's rhythm is
                # the row the reader asked for, not a picture per attachment
                # (spec §7.4 — the affordance row stays the baseline).
                preview = self._preview_payload(attachment)
                if preview is not None:
                    # Construction is GUARDED the way the transcript guards it
                    # (`append_image_blocks`): a block whose bytes will not
                    # decode still mounts as its own receipt, but a failure
                    # CONSTRUCTING one must not take down the re-show that
                    # carried a perfectly good page (agent review round 1, M3).
                    try:
                        rows.append(
                            DetailAttachmentPreviewRow(
                                attachment,
                                data_b64=preview[0],
                                mime_type=preview[1],
                                style_for=self._style_for,
                            )
                        )
                    except Exception:  # noqa: BLE001 — the row above still stands
                        logger.debug("preview block construction failed", exc_info=True)
        older = len(newest_first) - len(shown)
        if older > 0:
            rows.append(DetailSentenceRow(older_updates_text(older).plain, self._style_for))
        return rows

    def _entry_key(self, entry: dict[str, Any]) -> str:
        """A feed entry's identity for the expanded set: stable across re-shows.

        ``(project, stamp, body length)`` — the stamp is the store's own record
        of when the entry was written, and the length separates two entries
        stored inside the same second. An ordinal moves whenever an update is
        appended; this does not.
        """
        return "{}\x00{}\x00{}".format(
            self._project_id or "",
            str(entry.get("at") or ""),
            len(str(entry.get("text") or "")),
        )

    def _toggle_entry(self, key: str) -> None:
        """`↵` on an entry's stamp: show or hide the clamped tail (spec §7.3).

        Pure VIEW state, held here rather than in the host: nothing is written
        and no store read is needed, so the page stays the I/O-free renderer
        it is. The re-show keeps the row cursor — the selectable order does not
        change when a body's tail appears — and then tells the host, because
        the verb it just changed is the hint row's own input (UX review round
        1, U2: the footer kept offering `↵ expand` on a row that now
        collapses).
        """
        if key in self._expanded:
            self._expanded.discard(key)
        else:
            self._expanded.add(key)
        self._reshow()

    # -- previews -----------------------------------------------------------
    def _preview_payload(self, attachment: dict[str, Any]) -> tuple[str, str] | None:
        """The host-read pixels for this row, when the reader has them open.

        The page never reads a file: the host hands the payload back through
        :meth:`apply_preview`, and this is the lookup that decides whether the
        row was one of them. Keyed by the stored COPY's path, which is the one
        value unique to a single attachment row.
        """
        path = str(attachment.get("path") or "")
        if not path or path not in self._preview_open:
            return None
        return self._previews.get(path)

    def request_preview(self, path: str) -> bool:
        """Note that a read is now in flight for ``path``.

        ``False`` when one already is — the caller must not start a second
        read of the same copy, and the page needs to know whether the answer
        it is about to receive is the one it asked for.
        """
        if path in self._preview_pending:
            return False
        self._preview_pending.add(path)
        self._preview_cancelled.discard(path)
        return True

    def preview_pending(self, path: str) -> bool:
        """Whether the host is reading this copy just now."""
        return path in self._preview_pending

    def cancel_pending_preview(self, path: str) -> None:
        """The reader dismissed a preview whose bytes are still being read.

        The read itself is not aborted (it is a bounded worker the host owns);
        its answer is dropped instead, which is what the reader asked for by
        pressing the key a second time.
        """
        self._preview_pending.discard(path)
        self._preview_cancelled.add(path)

    def preview_failed(self, path: str) -> None:
        """The host could not read ``path`` — stop treating it as in flight."""
        self._preview_pending.discard(path)
        self._preview_cancelled.discard(path)

    def apply_preview(
        self, path: str, *, data_b64: str, mime_type: str, project_name: str = ""
    ) -> None:
        """Show the image the host just read for ``path`` (spec §7.4, staged).

        Called back by the app-side reader, off the UI loop; a re-show keeps
        the row cursor. The payload is cached so a later re-show — `r`, or a
        toggle on a neighbouring row — rebuilds the same picture instead of
        dropping it under the reader (the cache bound is
        :data:`PREVIEW_CACHE_MAX`).

        Two answers are DROPPED rather than shown: one for a copy the reader
        dismissed while it was being read, and one that arrives after they
        have moved to another project — the row it names is not on this page
        any more, so mounting it would paint a picture under the wrong
        headings.
        """
        self._preview_pending.discard(path)
        if path in self._preview_cancelled:
            # `discard` is not a predicate — it returns None — so the test is
            # membership, not the call's return value.
            self._preview_cancelled.discard(path)
            return
        if project_name and project_name != self._project_name:
            return
        self._remember_preview(path, data_b64, mime_type)
        if path not in self._preview_open:
            self._preview_open.append(path)
        self._reshow()
        self.call_after_refresh(lambda: self._reveal_preview(path))

    def preview_unit(self, path: str) -> tuple[DetailRow, DetailAttachmentPreviewRow] | None:
        """The block a preview belongs to: its affordance row and the picture.

        The path line between them is implied rather than returned: it carries
        no state, but the reveal treats the three as ONE unit, because the row
        and its path line are what NAME the picture (in half-cell and kitty
        mode ``ImageBlock`` paints its caption only on the unavailable
        receipt), so a reveal that shows the picture without them leaves it
        anonymous (design observation, filed with QA round 1's Q1).
        """
        preview = next(
            (
                child
                for child in self.children
                if isinstance(child, DetailAttachmentPreviewRow) and child.path() == path
            ),
            None,
        )
        if preview is None:
            return None
        index = list(self.children).index(preview)
        for back in range(index - 1, -1, -1):
            candidate = self.children[back]
            if isinstance(candidate, DetailRow) and not isinstance(
                candidate, DetailAttachmentPreviewRow
            ):
                if callable(getattr(candidate, "attachment", None)):
                    return candidate, preview
        return None

    def _reveal_preview(self, path: str, *, pass_number: int = 1) -> None:
        """Bring a just-opened preview's BLOCK into view; the cursor does not move.

        ONE authority, and the unit is the attachment row, its path line and
        the picture. Two measured failures shape the rule (QA round 1, Q1):

        * Textual's own ``scroll_visible`` keeps the widget's ORIGIN in view,
          which over-scrolled by exactly the amount that pushed the owning row
          out of the box — at 60x24 with the feed paged away the picture sat at
          screen rows −4..1 against a box of 4..12, i.e. the reader pressed
          `space` and saw NOTHING, and the picture on screen named nothing.
        * A block TALLER than the box cannot be shown whole, so the useful end
          is its TOP: the owning row and the path line stay on screen and the
          picture reads from its first row down.

        A block that FITS keeps Textual's minimal scroll, so an
        already-visible preview does not jump. ``region`` rows are compared
        only as a SPAN (screen rows subtracted from screen rows); nothing here
        mixes a screen row with ``scroll_offset``, which is the mistake the row
        cursor's own reveal documents.

        A pass that does not LAND is retried, bounded by
        :data:`PREVIEW_REVEAL_PASSES` — and the retry is what makes the reveal
        feed-independent. The scroll is the least reliable part of this: it is
        computed against the scroller's metrics and CLAMPED against
        ``max_scroll_y``, and the mount that carried the picture had not been
        laid out for the first pass, so the clamp swallowed the delta and the
        block stayed wherever the settle left it. Verification is the same
        geometry the reveal promises, read live, so a pass that landed costs
        nothing and one that did not gets a second, now-settled attempt.
        """
        unit = self.preview_unit(path)
        if unit is None:
            return
        owner, preview = unit
        box = self.content_region
        try:
            span = preview.region.y + preview.region.height - owner.region.y
            taller = span > box.height
            if taller:
                owner.scroll_visible(animate=False, top=True)
            else:
                # The WHOLE unit, in the scroller's own virtual space. Revealing
                # the picture alone scrolls the row that NAMES it off the top
                # (measured at 60x24: owner y=2 against a box at 4), and the two
                # widgets' regions are screen rows — handing those to
                # ``scroll_to_region`` is the mixed-space mistake this page
                # documents, so the union comes from the virtual regions.
                whole = owner.virtual_region_with_margin.union(preview.virtual_region_with_margin)
                self.scroll_to_region(whole, animate=False)
            landed = self._preview_landed(owner, preview, box=box, taller=taller)
        except Exception:  # noqa: BLE001 — a reveal is a bonus, never a failure
            return
        # The FIRST pass reads the layout the re-show replaced: the picture was
        # mounted in this turn, so the rows it measures are the PREVIOUS
        # layout's — measured on a case that fits, a unit read as 12 rows when
        # it is 8, so it took the taller branch and reported itself landed with
        # the owner row at −2. Its verdict is therefore not trusted and the
        # confirmation pass is unconditional; from the second pass the numbers
        # have settled and a landed block stops the chain.
        if pass_number < PREVIEW_REVEAL_PASSES and (pass_number == 1 or not landed):
            self.call_after_refresh(lambda: self._reveal_preview(path, pass_number=pass_number + 1))

    def _preview_landed(
        self, owner: DetailRow, preview: DetailAttachmentPreviewRow, *, box: Region, taller: bool
    ) -> bool:
        """Whether the block sits where the reveal promises, read live.

        The promise in the same screen rows the reveal compares: a block that
        FITS is wholly inside the box; a TALLER one has its owning row on the
        box's first row, so the path line under it still names the picture.
        ``scroll_offset.y <= 0`` counts as landed for the taller case — the
        content cannot move any further down, so the owner is as high as the
        scroll can put it and another pass would only spin.
        """
        if taller:
            return owner.region.y == box.y or self.scroll_offset.y <= 0
        return owner.region.y >= box.y and preview.region.bottom <= box.bottom

    def close_preview(self, path: str) -> None:
        """Hide one open preview. The payload stays cached for a re-open."""
        self._preview_open = [open_path for open_path in self._preview_open if open_path != path]
        self._preview_cancelled.discard(path)
        self._reshow()

    def _remember_preview(self, path: str, data_b64: str, mime_type: str) -> None:
        """Cache one payload, evicting the oldest past the cap.

        An attachment may be 5 MB, and its base64 a third larger again, so the
        cache is bounded rather than trusting the feed's 10-per-update cap: the
        reader who opens an eleventh picture loses the first, which is the
        behaviour a scroll back up would show anyway. Eviction drops the row
        from the OPEN set too, so the row that loses its payload paints closed
        rather than mounted-with-nothing.
        """
        self._previews.pop(path, None)
        self._previews[path] = (data_b64, mime_type)
        while len(self._previews) > PREVIEW_CACHE_MAX:
            oldest = next(iter(self._previews))
            self._previews.pop(oldest, None)
            self._preview_open = [
                open_path for open_path in self._preview_open if open_path != oldest
            ]
            self._preview_pending.discard(oldest)
            self._preview_cancelled.discard(oldest)

    def _reshow(self) -> None:
        """Rebuild the rows in place, keeping the row cursor and the hints.

        The same shape :meth:`_toggle_entry` uses: the expansion toggle and a
        preview both change what the page draws without changing what the
        store says, so both must leave the cursor and the host's chrome alone
        except for the state-change note.
        """
        if self._view is None:
            return
        self.show(
            self._view,
            own_session=self._own_session,
            selected=self._selected,
            style_for=self._style_for,
        )
        if self._on_state_change is not None:
            self._on_state_change()

    # -- cursor -------------------------------------------------------------
    def painted_rows(self) -> list[str]:
        """The page as plain strings, one entry per child — assertable.

        The view's ``rendered_rows`` reads chrome through ``Static.content``;
        this is the same accessor over this page's children, so tests and
        evidence read the rows the page actually holds rather than a second
        rendering of them.
        """
        rows: list[str] = []
        for child in self.children:
            # Rows may carry their own plain readback (the prose row's rich
            # ``Markdown`` has no ``.plain``) — duck-typed, so narrow by hand.
            readback = getattr(child, "readback", None)
            value: str | None = None
            if callable(readback):
                result = readback()
                if result is not None:
                    value = str(result)
            if value is None:
                for candidate in (getattr(child, "content", None), child.render()):
                    plain = getattr(candidate, "plain", None)
                    if plain is not None:
                        value = str(plain)
                        break
            rows.append(value if value is not None else "")
        return rows

    @property
    def selectable_count(self) -> int:
        """Rows the cursor can land on (the arming rule for `↑↓ move`)."""
        return len(self._selectables)

    @property
    def selected_index(self) -> int:
        """Where the cursor sits among selectables — the refresh anchor."""
        return self._selected

    def selected_session(self) -> dict[str, Any] | None:
        """The selected row's SESSION payload, when a session row has the cursor.

        `m` sends straight to this row (spec §7.5.1) — one keystroke from the
        row you are reading to a message to it — and ``None`` means the cursor
        is somewhere else, so the page asks for a target instead of guessing.
        """
        row = self._current()
        payload = getattr(row, "session_payload", None)
        return payload if isinstance(payload, dict) else None

    def selected_milestone(self) -> dict[str, Any] | None:
        """The selected row's MILESTONE payload, when a milestone row has the cursor.

        ``x`` removes only what the cursor is on: a heading or a session row
        has no milestone to remove, and guessing the neighbour's would be the
        same class of write the page's provenance rule forbids.
        """
        row = self._current()
        payload = getattr(row, "milestone_payload", None)
        return payload if isinstance(payload, dict) else None

    # -- the remove confirm (LOH-19 P2) -------------------------------------
    @property
    def confirming(self) -> bool:
        """Whether the inline y/n question is up (and owns the keyboard)."""
        return self._confirm_name is not None

    @property
    def confirm_name(self) -> str:
        """The milestone the question names (``""`` when it is down)."""
        return self._confirm_name or ""

    def arm_confirm(self, name: str) -> None:
        """Ask the y/n question about one milestone. The VIEW paints the row."""
        self._confirm_name = name
        try:
            self.focus()
        except Exception:  # noqa: BLE001 — focus is a nicety
            pass
        if self._on_state_change is not None:
            self._on_state_change()

    def disarm_confirm(self) -> None:
        """Put the question away without answering it (``n``/esc)."""
        if self._confirm_name is None:
            return
        self._confirm_name = None
        if self._on_state_change is not None:
            self._on_state_change()

    def on_key(self, event: Any) -> None:
        """The confirm row OWNS the keyboard while it is up.

        Same rule as the form's discard confirm: ``y`` answers yes, ``n`` /
        ``esc`` / ``enter`` answer no (the honest outcome a reader reaches for
        must not be swallowed in silence), and every other printable key is
        swallowed rather than left to bubble — with the question up the reader
        is answering it, not editing the page. Without the swallow, ``y`` would
        also fire the view's attachment-copy binding on a milestone row and the
        other letters would be interpreted as meanings.
        """
        if self._confirm_name is None:
            return
        name = self._confirm_name
        if event.key == "y":
            event.stop()
            event.prevent_default()
            self.disarm_confirm()
            if self._on_confirm is not None:
                self._on_confirm(True, name)
            return
        if event.key in ("n", "escape", "enter"):
            event.stop()
            event.prevent_default()
            self.disarm_confirm()
            if self._on_confirm is not None:
                self._on_confirm(False, name)
            return
        if event.is_printable:
            event.stop()
            event.prevent_default()

    def selected_action_label(self) -> str | None:
        row = self._current()
        return row.action_label() if row is not None else None

    def selected_action_verb(self) -> str | None:
        """The bare verb — the ``↵`` hint's fallback label (UX round 1, U3)."""
        row = self._current()
        return row.action_verb() if row is not None else None

    def selected_attachment(self) -> dict[str, Any] | None:
        """The selected row's ATTACHMENT payload, when an attachment row has
        the cursor (spec §7.4). ``None`` means the cursor is elsewhere, so the
        row-scoped keys (`y`, `space`) are inert rather than guessing at a
        neighbour's file.
        """
        row = self._current()
        payload = getattr(row, "attachment", None)
        if not callable(payload):
            return None
        value = payload()
        return value if isinstance(value, dict) else None

    def selected_can_copy(self) -> bool:
        """Whether `y` has an absolute path to put on the clipboard."""
        row = self._current()
        check = getattr(row, "has_path", None)
        return bool(check()) if callable(check) else False

    def selected_can_preview(self) -> bool:
        """Whether `space` has an image it could show pixels of."""
        row = self._current()
        check = getattr(row, "can_preview", None)
        return bool(check()) if callable(check) else False

    def selected_preview_open(self) -> bool:
        """Whether the selected attachment's preview is on screen just now."""
        attachment = self.selected_attachment()
        if attachment is None:
            return False
        return str(attachment.get("path") or "") in self._preview_open

    def _current(self) -> DetailRow | None:
        if not self._selectables:
            return None
        return self._selectables[self._selected]

    def move(self, delta: int) -> None:
        if not self._selectables:
            return
        position = max(0, min(self._selected + delta, len(self._selectables) - 1))
        if position == self._selected:
            return
        self._selected = position
        self._restyle()
        self._reveal_selected()

    def on_click(self, event: Any) -> None:
        """The page's click map (design §4): select + reveal; a second click acts.

        The canvas one ``esc`` away has done this since P1, and the feed's rows
        are full-width affordances that look exactly like it — but the page had
        no click handling at all, so `↵ expand` / `↵ open` were keyboard-only
        (UX review round 1, U4). Same gesture vocabulary as the canvas: the
        first click moves the cursor here, a second click on the same row
        activates it — and only when the row HAS a verb, so a one-line entry
        and a missing file stay inert rather than promising an action.

        Rows that are not cursor stops (headings, prose, path lines) are left
        alone: the click bubbles on, as before.
        """
        if getattr(event, "button", 1) != 1:
            return
        target = event.widget
        row = next((item for item in self._selectables if item is target), None)
        if row is None:
            return
        event.stop()
        index = self._selectables.index(row)
        if index != self._selected:
            self._selected = index
            self._restyle()
            self._reveal_selected()
            if self._on_state_change is not None:
                self._on_state_change()
        if getattr(event, "chain", 1) == 2 and row.action_label() is not None:
            row.activate()

    def jump_to_section(self, direction: int) -> None:
        """Cursor to the next/previous section's first selectable row (clamped)."""
        if not self._selectables:
            return
        order: list[str] = []
        for row in self._selectables:
            if row.section_label not in order:
                order.append(row.section_label)
        current = self._selectables[self._selected]
        if current.section_label not in order:
            return
        index = order.index(current.section_label)
        target = index + direction
        if not 0 <= target < len(order):
            return
        wanted = order[target]
        for position, row in enumerate(self._selectables):
            if row.section_label == wanted:
                if position != self._selected:
                    self._selected = position
                    self._restyle()
                    self._reveal_selected()
                return

    def activate(self) -> None:
        row = self._current()
        if row is not None:
            row.activate()

    def _restyle(self) -> None:
        for position, row in enumerate(self._selectables):
            row.set_selected(position == self._selected)

    def _reveal_selected(self) -> None:
        """Scroll the cursor's row into view — Textual's own one-liner.

        Deliberately unclamped: an earlier revision compared the row's
        ``region.y`` (a SCREEN row) against ``scroll_offset.y`` (a virtual one)
        and scrolled itself, which pushed the cursor off-screen at 4/14 stops
        (100x30) and 8/14 (60x24) while the footer still advertised a verb
        (UX review round 1, U1 — measured, and reverted here). The view's
        deferred second pass covers what the one-liner alone cannot: a page
        revealed while it was still hidden, whose rows have no regions yet.
        """
        row = self._current()
        if row is None:
            return
        try:
            row.scroll_visible(animate=False)
        except Exception:  # noqa: BLE001 — a reveal is a bonus, never a failure
            pass

    def reveal_selected(self) -> None:
        """Scroll the cursor's row into view — the view's DEFERRED re-reveal.

        ``show`` reveals once, but a page being ENTERED is still hidden while
        it builds, so its rows have no regions yet and that reveal is a no-op;
        the first layout can then leave the selected row below the fold.
        Measured at 60x24: the selected entry sat one row under the box, so
        the feed looked empty until the reader pressed a key. The canvas
        solves the same problem with a deferred second pass (``load``'s
        ``_scroll_cursor_into_view``); this is that pass for the page.
        """
        self._reveal_selected()

    # -- ruler anchors ------------------------------------------------------
    def section_anchors(self) -> list[tuple[int, str, str | None]]:
        """``(start_row, label, count)`` per section, in paint order.

        ``start_row`` is the heading's own row in the scrollable content's
        coordinate space: ``child.region.y`` is SCREEN-translated (it slides
        with the scroll), so the settled offset is added back — measured: the
        description heading's ``region.y`` moves 6 → −4 across offsets 2 → 12
        while ``content_region.y`` stays put, so region-minus-content alone is
        scroll-DEPENDENT and the ruler read a later section than the one the
        viewport actually shows (design review round 1, D1). No ``max(0, …)``:
        a settled content row is ≥ 0 by construction and clamping was what let
        the wrong reading look plausible. A ``scroll_y`` watch can fire BEFORE
        the children move — the caller repaints after the refresh, not inside
        the watcher (``ProjectsView._detail_scroll_changed``). Unlaid rows
        (region height 0) answer the empty list, so the caller paints the
        plain rule for that frame instead of a guess.

        A heading's ``.gap-above`` blank row counts as PART of its section
        (design review round 1, D6): the ruler is read as "what is on screen",
        and when the viewport's first row is that blank the heading below it is
        the section the reader is looking at — measured at 100x24, where the
        page opened showing the updates heading while the ruler still named
        the description the reader had scrolled past.
        """
        anchors: list[tuple[int, str, str | None]] = []
        base = self.content_region.y
        offset = int(self.scroll_offset.y)
        for child in self.children:
            section = getattr(child, "section", None)
            if section is None:
                continue
            if child.region.height <= 0:
                return []
            gap = 1 if "gap-above" in child.classes else 0
            anchors.append((child.region.y - base + offset - gap, section[0], section[1]))
        return anchors

    def _fit_meta(self) -> None:
        width = self.content_size.width
        if width <= 0:
            return
        for child in self.children:
            if isinstance(child, DetailMetaRow):
                child.fit_width(width)
            elif isinstance(child, (DetailAttachmentPathRow, DetailAttachmentRow)):
                # The path is a whole-line fit like the meta sentence: both
                # must be cut at the box, because a Static wraps what it is
                # given (see `attachment_path_text`). The attachment row joins
                # them because the `· space` affordance it reveals on select
                # (design round 1, D1) must not be what tips a long name over
                # the box.
                child.fit_width(width)

    def on_resize(self) -> None:
        self.call_after_refresh(self._fit_meta)
