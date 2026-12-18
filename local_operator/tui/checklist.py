"""Assistant checklist presentation: Rich owns the wrap, the conversation owns the ticks."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING
from weakref import WeakSet

from markdown_it.token import Token
from rich.console import Console, ConsoleOptions, RenderResult
from rich.markdown import ListItem, Markdown, Paragraph
from rich.segment import Segment
from rich.style import Style
from textual.geometry import Region

from local_operator.i18n.keys import tui_transcript
from local_operator.paths import config_dir
from local_operator.session import checklist, compression
from local_operator.tui.i18n_status import display_tr
from local_operator.tui.theme import semantic_color

_t = display_tr("tui.transcript")

if TYPE_CHECKING:
    from local_operator.tui.widgets.assistant import AssistantBlock
    from local_operator.tui.widgets.transcript import TranscriptView


class _TaskItem(ListItem):
    """Use the actual marker column for the box, including on ordered lists."""

    index: int
    checked: bool
    focused: bool
    hovered: bool

    @classmethod
    def create(cls, markdown: Markdown, token: Token) -> _TaskItem:
        item = cls()
        item.index, item.checked, item.focused, item.hovered = token.meta["task"]
        return item

    def render_number(
        self, console: Console, options: ConsoleOptions, number: int, last_number: int
    ) -> RenderResult:
        yield from self.render_bullet(console, options)

    def render_bullet(self, console: Console, options: ConsoleOptions) -> RenderResult:
        meta = {"task": self.index}
        box = Style(
            color=semantic_color(
                "accent" if self.checked or self.focused or self.hovered else "muted"
            ),
            reverse=self.focused,
            underline=self.hovered and not self.focused,
            bold=True,
            meta=meta,
        )
        label = Style(
            color=semantic_color("muted") if self.checked else None,
            strike=True if self.checked else None,
            meta=meta,
        )
        lane = options.update(width=max(1, options.max_width - 4))
        for i, child in enumerate(self.elements.__iter__()):
            # Only the first paragraph belongs to this hit target. A nested
            # list has its own style and action, and links keep theirs too.
            own = i == 0 and isinstance(child, Paragraph)
            for j, row in enumerate(console.render_lines(child, lane, style=self.style, pad=False)):
                if own and j == 0:
                    yield Segment("  ")
                    yield Segment("✓" if self.checked else "○", box)
                    yield Segment(" ")
                else:
                    yield Segment("    ")
                for segment in row:
                    if own and segment.text.strip() and not (segment.style and segment.style.link):
                        yield Segment(segment.text, (segment.style or Style()) + label)
                    else:
                        yield segment
                yield Segment("\n")


class TaskMarkdown(Markdown):
    # Never mutate Rich's global element registry, or any provider text. Only
    # this one render's parsed tokens lose the literal source prefix.
    elements = {**Markdown.elements, "task_open": _TaskItem}

    def decorate(
        self,
        tasks: dict[int, checklist.Marker],
        checked: dict[int, bool],
        focused: int | None,
        hovered: int | None,
    ) -> None:
        for i, token in enumerate(self.parsed):
            if token.type != "list_item_open" or not token.map:
                continue
            task = tasks.get(token.map[0])
            if task is None:
                continue
            children = self.parsed[i + 2].children
            if not children or children[0].type != "text":
                continue
            first = children[0]
            if not first.content.startswith(("[ ]", "[x]", "[X]")):
                continue
            first.content = first.content[3:].lstrip()
            token.type = "task_open"
            token.meta["task"] = (
                task.index,
                checked.get(task.index, task.initial),
                focused == task.index,
                hovered == task.index,
            )


class ChecklistSession:
    """One reader for the mounted conversation. No work on a normal transcript."""

    def __init__(self, view: TranscriptView, session_id: str) -> None:
        self.view = view
        self.session_id = session_id
        self.directory = config_dir() / "sessions" / session_id
        self.blocks: WeakSet[AssistantBlock] = WeakSet()
        self.lock = asyncio.Lock()
        self.state: checklist.State | None = None

    def attach(self, block: AssistantBlock) -> None:
        first = not self.blocks
        self.blocks.add(block)
        if self.state is not None:
            self.apply(block, self.state)
        if first:
            self.poll()

    def active(self) -> bool:
        return (
            self.view.checklists is self
            and self.view.work_session_id == self.session_id
            and self.view.is_attached
            and getattr(getattr(self.view.app, "_session", None), "runtime_locality", None)
            != "another-machine"
            and bool(self.blocks)
        )

    def poll(self) -> None:
        if self.active() and not self.lock.locked():
            self.view.run_worker(self.refresh())

    async def refresh(self) -> None:
        async with self.lock:
            if not self.active():
                return
            try:
                state = await asyncio.to_thread(checklist.read, self.directory)
            except (OSError, KeyError):
                return  # A transient read error must not clear confirmed ticks.
            self.publish(state)

    def publish(self, state: checklist.State) -> None:
        if not self.active() or (self.state and self.state.revision >= state.revision):
            return
        self.state = state
        for block in self.blocks:
            self.apply(block, state)

    @staticmethod
    def apply(block: AssistantBlock, state: checklist.State) -> None:
        items = state.items.get(block.completion_anchor_id, {})
        values = {
            task.index: item.checked
            for task in block.tasks.values()
            if (item := items.get(str(task.index))) is not None
            and item.source == task.source
            and item.checked is not None
        }
        if block.checked != values:
            block.checked = values
            block.repaint_tasks()

    async def toggle(self, block: AssistantBlock, index: int) -> None:
        # Serialize presses but not the message pump. A double tap sees the
        # first receipt before choosing the second desired state.
        async with self.lock:
            if not self.active() or block not in self.blocks:
                return
            task = next((m for m in block.tasks.values() if m.index == index), None)
            if task is None:
                return
            try:
                if self.state is None:
                    self.publish(await asyncio.to_thread(checklist.read, self.directory))
                if self.state is None or not self.active():
                    return
                item = self.state.items.get(block.completion_anchor_id, {}).get(str(index))
                change = checklist.Change(
                    message_id=block.completion_anchor_id,
                    source=task.source,
                    index=index,
                    checked=not block.checked.get(index, task.initial),
                    expected_revision=item.revision if item and item.source == task.source else 0,
                )
                self.publish(await asyncio.to_thread(checklist.update, self.directory, change))
            except (checklist.Conflict, KeyError, OSError, compression.ArchiveError):
                if self.active():
                    block.notify(_t(tui_transcript.checklist_failed()), severity="error")

    def focus_task(self, block: AssistantBlock | None = None, delta: int = 1) -> None:
        # The query gives visual order, not insertion order (older pages are
        # prepended). Do not walk through a collapsed group or a child page.
        from local_operator.tui.widgets.assistant import AssistantBlock

        rows = [
            row
            for row in self.view.query(AssistantBlock)
            if row in self.blocks and row.is_on_screen and row.display
        ]
        if not rows or not self.active():
            return
        choices = [(row, task.index) for row in rows for task in row.tasks.values()]
        if block is not None and (block, block.task_cursor) in choices:
            row, index = choices[(choices.index((block, block.task_cursor)) + delta) % len(choices)]
        else:
            row = rows[-1]
            index = next(iter(row.tasks.values())).index
        row.task_cursor = index
        if row.has_focus:
            row.repaint_tasks()
        else:
            row.focus(scroll_visible=False)
        self.view.scroll_to_region(
            Region(0, row.virtual_region.y + row.task_row(index), 1, 1), animate=False
        )


def attach(block: AssistantBlock) -> None:
    from local_operator.tui.widgets.transcript import TranscriptView

    view = next((v for v in block.ancestors if isinstance(v, TranscriptView)), None)
    if view is None or not re.fullmatch(r"[a-f0-9]{12}", view.work_session_id or ""):
        return
    if view.checklists is None:
        view.checklists = ChecklistSession(view, str(view.work_session_id))
    block.checklist = view.checklists
    block.can_focus = True
    view.checklists.attach(block)
