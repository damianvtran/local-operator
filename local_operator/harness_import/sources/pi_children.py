"""Pi's two subagent formats: persisted runs and embedded --no-session results."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator.harness_import.sources.base import json_list, json_object, parse_ts
from local_operator.harness_import.titles import topic_title
from local_operator.harness_import.types import SourceSession


def run_parent(path: Path) -> Path | None:
    """pi-subagents c49012e0: <launcher stem>/<run id>/run-<n>/session.jsonl.

    Derive the expected launcher from the discovered path, not from any path
    in the transcript. The launcher must separately be discovered and match.
    """
    if path.name != "session.jsonl" or not re.fullmatch(r"run-[0-9]+", path.parent.name):
        return None
    stem = path.parent.parent.parent
    return stem.with_name(stem.name + ".jsonl") if stem.name else None


@dataclass(slots=True, kw_only=True)
class EmbeddedSession(SourceSession):
    """Private locator, never a copy of the parent journal or a sibling body."""

    stamp: tuple[int, ...]
    position: int
    slots: tuple[int, ...]


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _results(message: dict[str, Any]) -> list[Any]:
    if message.get("role") != "toolResult" or message.get("toolName") != "subagent":
        return []
    return json_list(json_object(message.get("details")).get("results"))


def _messages(result: dict[str, Any]) -> list[dict[str, Any]]:
    # A persisted run can also have a summary here. Never double-import it,
    # or use a path in the result to discover a file outside the session root.
    if result.get("sessionFile"):
        return []
    messages = json_list(result.get("messages"))
    if any(
        not isinstance(msg, dict)
        or msg.get("role") not in ("user", "assistant", "toolResult")
        or not isinstance(msg.get("content"), (str, list))
        for msg in messages
    ):
        return []
    return messages


def _snapshot(result: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    # details can itself contain other agents. The transcript consumes only
    # message content, not private tool details, stderr, or a sibling's output.
    return _digest(
        [
            result.get("agent"),
            result.get("task"),
            result.get("model"),
            [{k: v for k, v in msg.items() if k != "details"} for msg in messages],
        ]
    )


def embedded_rows(
    message: dict[str, Any],
    *,
    path: Path,
    stamp: tuple[int, ...],
    position: int,
    parent: str,
    entry: str,
    ts: float,
    cwd: str | None,
    slots: tuple[int, ...] = (),
) -> Iterator[EmbeddedSession]:
    """Pi's example extension records message_end events in original slot order."""
    for slot, raw in enumerate(_results(message)):
        result = json_object(raw)
        messages = _messages(result)
        if not messages:
            continue
        sid = "pi-agent:" + _digest([parent, entry, slot])
        locator = (*slots, slot)
        task = result.get("task") or result.get("agent")
        model = result.get("model")
        times = [parse_ts(msg.get("timestamp")) for msg in messages]
        yield EmbeddedSession(
            source="pi",
            source_id=sid,
            path=path,
            parent_source_id=parent,
            kind="subagent",
            topic=topic_title(task, sid) if isinstance(task, str) else "",
            cwd=cwd,
            message_count=len(messages),
            created_ts=times[0] or ts,
            updated_ts=times[-1] or ts,
            model=model if isinstance(model, str) else None,
            stamp=stamp,
            position=position,
            slots=locator,
            snapshot_digest=_snapshot(result, messages),
        )
        for index, child in enumerate(messages):
            if child.get("role") == "toolResult":
                yield from embedded_rows(
                    child,
                    path=path,
                    stamp=stamp,
                    position=position,
                    parent=sid,
                    entry=f"message:{index}",
                    ts=times[index] or ts,
                    cwd=cwd,
                    slots=(*locator, index),
                )


def embedded_records(row: EmbeddedSession, record: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Revalidate the selected slot, then adapt its messages to ordinary Pi events."""
    message = json_object(record.get("message"))
    for offset in range(0, len(row.slots), 2):
        slot = row.slots[offset]
        result = json_object(_results(message)[slot])
        messages = _messages(result)
        if offset + 1 == len(row.slots):
            if not messages or _snapshot(result, messages) != row.snapshot_digest:
                raise ValueError("embedded_pi_session_changed")
            for index, item in enumerate(messages):
                yield {
                    "type": "message",
                    "message": item,
                    "id": f"message:{index}",
                    "parentId": f"message:{index - 1}" if index else None,
                    "timestamp": parse_ts(item.get("timestamp")) or row.created_ts,
                }
            return
        message = messages[row.slots[offset + 1]]
