"""Opt-in replies to settled assistant cards, never a second Ask or approval.

Keep the answer sheet with its transcript block. The dock just borrows it: a
session swap, a gate or Esc can give the ordinary draft back immediately.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from rich.style import Style
from rich.text import Text
from textual import events
from textual.widgets import Static, TextArea

from local_operator.i18n.keys import tui_composer as copy
from local_operator.tui.i18n_status import display_tr, strip_display_controls
from local_operator.tui.theme import semantic_color

# Only the UI chrome gets bidi isolates. Never mix them into a user's answer.
_t = display_tr("tui.composer", technical_literals=("F3", "Space", "Tab", "Esc", "Enter"))


@dataclass(eq=False)
class ReplySheet:
    """Identity matters: two identically worded cards have independent drafts."""

    card: dict[str, Any]
    selected: dict[int, list[str]] = field(default_factory=dict)
    notes: dict[int, str] = field(default_factory=dict)
    prompts: dict[int, str] = field(default_factory=dict)
    sent: bool = False

    def __post_init__(self) -> None:
        # Match desktop: seed the visible, editable answers exactly once, not
        # every time a field reopens. A cleared default must stay cleared and
        # editing a multi-select must never mutate the validated source list.
        for index, item in enumerate(self.card.get("fields", [])):
            if "default" not in item:
                continue
            default = item["default"]
            if item["kind"] == "text":
                self.notes[index] = default
            elif item["kind"] == "multi":
                self.selected[index] = list(default)
            else:
                self.selected[index] = [default]

    def response(self) -> str:
        # Review displays this exact text. Only the explicit Send on that
        # screen may commit a preference reply, even if every field is seeded.
        lines = []
        for index, item in enumerate(self.card["fields"]):
            parts = [*self.selected.get(index, []), self.notes.get(index, "")]
            value = ", ".join(part.strip() for part in parts if part.strip())
            if value:
                lines.append(f"- {item['label']}: {value}")
        return "\n".join([self.card["title"] + ":", *lines]) if lines else ""


class ReplyInput(TextArea):
    """Plain-text document in the primary input row, with its own undo stack.

    The normal Editor stays mounted with its selection, attachments and history
    intact. Model text must never arm its slash, shell, credential or skill paths,
    including by paste, undo, history recall or a send chord.
    """

    def __init__(self, bar: InlineReplies) -> None:
        super().__init__(tab_behavior="indent", show_cursor=False)
        self.bar = bar
        self.display = False

    async def _on_key(self, event: events.Key) -> None:
        if self.bar.reply_key(event.key):
            event.stop()
            event.prevent_default()
            return
        await super()._on_key(event)

    def on_click(self, event: events.Click) -> None:
        # ComposerDock must not forward a caret click to the hidden Editor.
        event.stop()

    def on_blur(self) -> None:
        # A different surface took the keyboard. Don't take it back.
        self.bar.close(focus=False)


class InlineReplies(Static):
    """A one-row invitation until explicitly opened from the focused composer."""

    def __init__(
        self, send: Callable[[ReplySheet, str], bool], handoff: Callable[[], None]
    ) -> None:
        super().__init__(markup=False)
        self.send = send
        self.handoff = handoff
        self.buffer = ReplyInput(self)
        self.display = False
        self.sheets: list[ReplySheet] = []
        self.editor: TextArea | None = None
        self.sheet: ReplySheet | None = None
        self.field = 0
        self.cursor = 0
        self.mode = "closed"
        self._blocked = False
        self.shortcut = "f3"

    def set_shortcut(self, key: str) -> None:
        self.shortcut = key
        if self.mode == "closed":
            self._invitation()
        elif self.mode == "list":
            self._paint_choices()

    def _open_label(self) -> str:
        return _t(copy.inline_reply_open(count=len(self.sheets))).replace(
            "F3", self.shortcut.upper() or "↗"
        )

    async def on_click(self, event: events.Click) -> None:
        event.stop()
        if self.mode == "closed":
            await self.app.run_action("app.inline_reply")

    def set_sheets(self, sheets: list[ReplySheet]) -> None:
        if not sheets or (self.sheet is not None and self.sheet not in sheets):
            self.close()
        elif self.mode == "list":
            # An inbound card must not move a user's cursor to a different answer.
            current = self.sheets[self.cursor]
            if current in sheets:
                self.cursor = sheets.index(current)
            else:
                self.close()
        self.sheets = sheets
        if self.mode == "closed":
            self._invitation()
        elif self.mode == "list":
            self._paint_choices()

    def block(self, blocked: bool) -> None:
        if blocked == self._blocked:
            return
        self._blocked = blocked
        if blocked and self.buffer.has_focus:
            # Never swap a document out from under a typist. In particular,
            # the next `y` or Enter belongs to this field, not to an approval
            # that arrived between keys. Tab explicitly hands over the caret.
            self.display = False
            if self.buffer.read_only:
                self.buffer.load_text(_t(copy.inline_reply_edit()))
            return
        self.close()
        self._invitation()

    def _invitation(self) -> None:
        self.display = bool(self.sheets) and not self._blocked
        if self.display:
            text = Text(no_wrap=True, overflow="ellipsis")
            text.append(
                self._open_label(),
                style=Style(bold=True, color=semantic_color("accent")),
            )
            text.append(
                "  " + " · ".join(self._titles()), style=Style(color=semantic_color("muted"))
            )
            self.update(text)

    def _titles(self) -> list[str]:
        return [" ".join(sheet.card["title"].split()) for sheet in self.sheets]

    def open(self, editor: TextArea) -> None:
        if not self.display or self.editor is not None:
            return
        self.editor = editor
        self.buffer.display = True
        editor.display = False
        self.buffer.focus()
        self._start()

    def close(self, *, focus: bool = True) -> None:
        if self.editor is None:
            return
        self._save_edit()
        editor, self.editor = self.editor, None
        self.sheet = None
        self.mode = "closed"
        editor.display = True
        if focus and self.buffer.has_focus:
            editor.focus()
        self.buffer.display = False
        self.buffer.load_text("")
        self._invitation()

    def _start(self) -> None:
        if len(self.sheets) == 1:
            self._pick(self.sheets[0])
        else:
            self.sheet = None
            self._choose("list")

    def _pick(self, sheet: ReplySheet) -> None:
        self.sheet = sheet
        if sheet.card["type"] == "actions":
            self._choose("actions")
        else:
            self._field(0)

    def _field(self, index: int) -> None:
        sheet = self.sheet
        assert sheet is not None
        fields = sheet.card["fields"]
        if index == len(fields):
            if response := sheet.response():
                self._edit("review", _t(copy.inline_reply_review()), response)
            else:
                self._field(0)
            return
        self.field = index
        item = fields[index]
        if item["kind"] == "text":
            self._edit(
                "text", item["label"], sheet.notes.get(index, ""), item.get("placeholder", "")
            )
        else:
            self._choose("options")

    def _edit(self, mode: str, label: str, text: str, placeholder: str = "") -> None:
        self.mode = mode
        send = mode in ("prompt", "review")
        self.buffer.read_only = mode == "review"
        self.buffer.placeholder = placeholder
        self.buffer.load_text(text)
        if mode != "review":
            self.buffer.move_cursor(self.buffer.document.end)
        hint = _t(copy.inline_reply_send() if send else copy.inline_reply_edit())
        header = Text(no_wrap=True, overflow="ellipsis")
        header.append(hint, style=Style(color=semantic_color("accent"), bold=True))
        header.append("  " + " ".join(label.split()))
        self.update(header)

    def _save_edit(self) -> None:
        sheet = self.sheet
        if sheet is None:
            return
        if self.mode == "prompt":
            sheet.prompts[self.cursor] = self.buffer.text
        elif self.mode in ("text", "other"):
            sheet.notes[self.field] = self.buffer.text
            if self.mode == "other" and self.buffer.text.strip():
                if sheet.card["fields"][self.field]["kind"] == "single":
                    sheet.selected.pop(self.field, None)

    def _choose(self, mode: str) -> None:
        self.mode = mode
        self.cursor = 0
        self.buffer.read_only = True
        self.buffer.placeholder = ""
        self.buffer.load_text(_t(copy.inline_reply_choose()))
        self._paint_choices()

    def _actions(self) -> list[dict[str, str]]:
        assert self.sheet is not None
        return [item for item in self.sheet.card["items"] if "prompt" in item]

    def _choices(self) -> list[str]:
        if self.mode == "list":
            return self._titles()
        if self.mode == "actions":
            return [item["label"] for item in self._actions()]
        assert self.sheet is not None
        options = self.sheet.card["fields"][self.field]["options"]
        other = _t(copy.inline_reply_other())
        # A model may already have included the localized Other choice.
        # Keep its ordinal and make it edit the note rather than submitting
        # the word "Other" or offering two indistinguishable rows.
        if any(self._is_other(option) for option in options):
            return list(options)
        return [*options, other]

    @staticmethod
    def _is_other(label: str) -> bool:
        return (
            strip_display_controls(label).strip().casefold()
            == strip_display_controls(_t(copy.inline_reply_other())).casefold()
        )

    def on_resize(self) -> None:
        if self.mode in ("list", "actions", "options"):
            self._paint_choices()

    def _paint_choices(self) -> None:
        accent = Style(color=semantic_color("accent"), bold=True)
        muted = Style(color=semantic_color("muted"))
        dim = Style(color=semantic_color("dim"))
        rows = self._choices()
        self.cursor %= len(rows)
        header = Text(no_wrap=True, overflow="ellipsis")
        if self.sheet is None:
            header.append(self._open_label(), style=accent)
        else:
            card = self.sheet.card
            if self.mode == "options":
                fields = card["fields"]
                item = fields[self.field]
                kind = (
                    copy.inline_reply_multi if item["kind"] == "multi" else copy.inline_reply_single
                )
                header.append(f"{self.field + 1}/{len(fields)}  ", style=muted)
                header.append(" ".join(item["label"].split()), style=accent)
                header.append(f"  ·  {_t(kind())}  ·  ", style=muted)
            header.append(
                " ".join(card["title"].split()), style=accent if self.mode == "actions" else muted
            )
        # Keep the cursor in view even on short terminals. Reserve room for
        # the transcript and the composer rather than stacking six fieldsets.
        room = max(1, self.app.size.height // 4)
        start = max(0, min(self.cursor - room // 2, len(rows) - room))
        if len(rows) > room:
            header = Text(f"{self.cursor + 1}/{len(rows)}  ", style=muted) + header
        for i, label in enumerate(rows[start : start + room], start):
            current = i == self.cursor
            checked = False
            header.append("\n› " if current else "\n  ", style=accent)
            header.append(f"{i + 1:>2}  ", style=accent if current else dim)
            if self.mode == "options" and self.sheet is not None:
                checked = label in self.sheet.selected.get(self.field, [])
                if self._is_other(label):
                    note = self.sheet.notes.get(self.field, "").strip()
                    if note:
                        checked = True
                        label += f": {note}"
                header.append("[✓] " if checked else "[ ] ", style=accent if checked else muted)
            header.append(" ".join(label.split()), style=accent if current or checked else muted)
        self.update(header)

    def _select(self) -> None:
        sheet = self.sheet
        if sheet is None:
            self._pick(self.sheets[self.cursor])
        elif self.mode == "actions":
            item = self._actions()[self.cursor]
            self._edit("prompt", item["label"], sheet.prompts.get(self.cursor, item["prompt"]))
        else:
            item = sheet.card["fields"][self.field]
            value = self._choices()[self.cursor]
            selected = sheet.selected.setdefault(self.field, [])
            if self._is_other(value):
                # A literal Other may itself have been the owner's default.
                # Move it into the document so it can be edited or erased.
                if value in selected:
                    selected[:] = [choice for choice in selected if choice != value]
                    sheet.notes[self.field] = value
                self._edit("other", item["label"], sheet.notes.get(self.field, ""))
                return
            if value in selected:
                selected[:] = [choice for choice in selected if choice != value]
            elif item["kind"] == "single":
                sheet.notes.pop(self.field, None)
                selected[:] = [value]
            else:
                selected.append(value)
            self._paint_choices()

    def reply_key(self, key: str) -> bool:
        if self.editor is None:
            return False
        sheet = self.sheet
        if self._blocked:
            if key == "tab":
                self.handoff()
            elif key in ("escape", self.shortcut):
                self.close()
            else:
                return key in ("enter", "ctrl+j")
        elif key == self.shortcut:
            self.close()
        elif key == "escape":
            self._save_edit()
            if self.mode == "prompt":
                self._choose("actions")
            elif self.mode in ("review", "other"):
                self._field(self.field)
            elif sheet is not None and self.mode != "actions" and self.field:
                self._field(self.field - 1)
            elif sheet is not None and len(self.sheets) > 1:
                self._start()
            else:
                self.close()
        elif self.mode in ("review", "prompt"):
            if key != "enter":
                return False
            assert sheet is not None
            self._save_edit()
            text = sheet.response() if self.mode == "review" else self.buffer.text.strip()
            if text and self.send(sheet, text):
                sheet.sent = True
                self.sheets = [pending for pending in self.sheets if pending is not sheet]
                self.close()
        elif (key == "tab" and self.mode not in ("list", "actions")) or (
            key == "enter" and self.mode in ("text", "other")
        ):
            self._save_edit()
            self._field(self.field + 1)
        elif self.mode in ("text", "other"):
            return False
        elif key in ("up", "down"):
            self.cursor += 1 if key == "down" else -1
            self._paint_choices()
        elif key in ("enter", "space", "tab"):
            self._select()
        elif len(key) == 1 and key in "1234567890":
            index = "1234567890".index(key)
            if index < len(self._choices()):
                self.cursor = index
                self._select()
        else:
            return False
        return True
