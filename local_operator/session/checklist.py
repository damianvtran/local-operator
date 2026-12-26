"""Conversation-local Markdown task overrides. Never append to model history.

The wire index counts *candidate lines* in the whole assistant message, including
examples. This is intentional: an inline widget may split one list into several
renders, and different Markdown parsers don't agree on every list. A client that
skips one must never shift every later press. Only a CommonMark list item may be
written; the source stamp detects a stale projection, it is not authorization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from local_operator.atomic_files import atomic_write_text, is_link
from local_operator.config_writer import config_write_lock
from local_operator.harness.types import Message
from local_operator.session import transcript
from local_operator.session.inline_ui_text import project_inline_ui

_MARKER = re.compile(r"^[ \t]*(?:[-*+]|[0-9]{1,9}[.)])[ \t]+\[([ xX])\](?:[ \t]+|$)")
_FILE = "checklist.json"


class Conflict(Exception):
    """The source changed or another surface changed this item first."""

    def __init__(
        self,
        *args: object,
        reason: str = "revision",
        source: str | None = None,
        revision: int = 0,
    ) -> None:
        super().__init__(*args or ("checklist conflict",))
        self.reason = reason
        self.source = source
        self.revision = revision


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    message_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    source: str = Field(pattern=r"^[0-9a-f]{8}$")
    checked: bool
    expected_revision: int = Field(ge=0)


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    source: str
    checked: bool | None
    revision: int


class State(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    revision: int = 0
    items: dict[str, dict[str, Item]] = Field(default_factory=dict)


@dataclass(frozen=True)
class Marker:
    index: int
    source: str
    initial: bool


def markers(text: str) -> dict[int, Marker]:
    """Physical line -> validated occurrence. Keep the stamp portable to JS/Hermes."""
    from markdown_it import MarkdownIt

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    candidates = {
        number: match.group(1) != " "
        for number, line in enumerate(lines)
        if (match := _MARKER.match(line))
    }
    if not candidates:
        return {}
    # FNV-1a on UTF-16LE bytes. Hash only the marker lines: terminal widget
    # fallbacks, rich placements and plain text have different prose offsets.
    stamp = 2166136261
    for number in candidates:
        for byte in (lines[number].strip(" \t") + "\n").encode("utf-16-le"):
            stamp = ((stamp ^ byte) * 16777619) & 0xFFFFFFFF
    source = f"{stamp:08x}"
    tokens = MarkdownIt("commonmark").parse(text)
    valid = {
        token.map[0]
        for i, token in enumerate(tokens)
        if token.type == "list_item_open"
        and token.map
        and tokens[i + 1].type == "paragraph_open"
        and tokens[i + 2].type == "inline"
        and tokens[i + 2].content.startswith(("[ ]", "[x]", "[X]"))
    }
    return {
        line: Marker(index, source, initial)
        for index, (line, initial) in enumerate(candidates.items())
        if line in valid
    }


def read(directory: Path) -> State:
    path = directory / _FILE
    if is_link(directory) or not directory.is_dir():
        raise KeyError(directory.name)
    if is_link(path):
        raise OSError(_FILE)
    try:
        return State.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return State()
    except ValueError as exc:
        # A broken store is not permission to replace every other item's state.
        raise OSError(_FILE) from exc


def update(directory: Path, change: Change) -> State:
    if is_link(directory) or not directory.is_dir():
        raise KeyError(directory.name)
    row = transcript.read_entry_by_id(directory, change.message_id, read_only=True)
    message = transcript._entry_to_message(row) if row is not None else None
    if not isinstance(message, Message) or message.role != "assistant":
        raise KeyError(change.message_id)
    text = project_inline_ui(
        message.text,
        streaming=False,
        source_version=message._inline_ui_source_version,
        capabilities=frozenset(),
    )["text"]
    # Journal rows are append-only once persisted, so marker.source here is
    # final. Name the conflict kind so clients can heal their own stale stamp
    # without rebasing another device's revision edit.
    all_markers = markers(text)
    marker = next((m for m in all_markers.values() if m.index == change.index), None)
    if marker is None:
        raise Conflict("checklist conflict", reason="index")

    # Reuse the kernel + thread lock, scoped to this conversation, not the
    # profile. Only the short read/modify/replace transaction is serialized.
    with config_write_lock(directory):
        state = read(directory)
        key = str(change.index)
        item = state.items.get(change.message_id, {}).get(key)
        if item and item.source != marker.source:
            item = None
        current_rev = item.revision if item else 0
        override = None if change.checked == marker.initial else change.checked
        if marker.source == change.source and (item.checked if item else None) == override:
            return state
        if change.expected_revision != current_rev:
            raise Conflict(
                "checklist conflict", reason="revision", source=marker.source, revision=current_rev
            )
        if marker.source != change.source:
            raise Conflict(
                "checklist conflict", reason="source", source=marker.source, revision=current_rev
            )
        # Keep a revision even when restoring the authored default: otherwise
        # a delayed retry could resurrect an earlier override (the ABA race).
        state.revision += 1
        # Keep a revision even when restoring the authored default: otherwise
        # a delayed retry could resurrect an earlier override (the ABA race).
        state.items.setdefault(change.message_id, {})[key] = Item(
            source=marker.source, checked=override, revision=state.revision
        )
        atomic_write_text(directory / _FILE, state.model_dump_json(), mode=0o600, fsync=True)
        return state
