"""A side conversation is a real fork, not a second transcript format.

The child owns its marker: closing a tab, restarting the desktop or deleting
another session cannot silently grant delegation. Its immediate parent never
changes. The visible root is derived, so promoting an intermediate node moves
its subtree without a multi-file rewrite.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator.atomic_files import atomic_write_text

_MARK = "side-conversation.json"
_PROMOTED = "promoted-side-conversation.json"


@dataclass(frozen=True)
class SideSnapshot:
    # Never propagate permission to auto-approve. A stricter live gate must
    # survive even when the device default would be more permissive.
    require_approval: bool
    cut_entry_id: str | None = None


def is_side(directory: str | Path) -> bool:
    # Presence, NOT successful decoding, is the delegation/visibility gate.
    return os.path.lexists(os.path.join(directory, _MARK))


def mark(directory: Path, parent_id: str, snapshot: SideSnapshot) -> None:
    from local_operator.session.approval_policy import read_override, write_override

    atomic_write_text(
        directory / _MARK,
        json.dumps(
            {
                "parent_id": parent_id,
                "cut_entry_id": snapshot.cut_entry_id,
                "created_at": time.time(),
            }
        ),
        mode=0o600,
        fsync=True,
    )
    if snapshot.require_approval or read_override(directory.parent / parent_id)[0] == "ask":
        write_override(directory, "ask")


def promote(directory: Path) -> bool:
    # Atomic, replayable after a lost acknowledgement. An ordinary session
    # without either record is not a valid promotion target.
    try:
        (directory / _MARK).replace(directory / _PROMOTED)
    except FileNotFoundError:
        return (directory / _PROMOTED).is_file()
    return True


def list_branches(root: Path, root_id: str) -> list[dict[str, Any]]:
    """Return only the saved branches under this sidebar row, oldest first."""
    from local_operator.resume import ORIGIN_FORK, session_origin, stored_session_title

    sessions = root / "sessions"
    branches: dict[str, dict[str, Any]] = {}
    with os.scandir(sessions) as entries:
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False) or not is_side(entry.path):
                continue
            directory = Path(entry.path)
            try:
                record = json.loads((directory / _MARK).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict) or not isinstance(record.get("parent_id"), str):
                continue
            # The origin is written last. Do not hand out a half-copied child.
            if session_origin(directory) != ORIGIN_FORK:
                continue
            branches[entry.name] = {
                "session_id": entry.name,
                "parent_id": record["parent_id"],
                "cut_entry_id": record.get("cut_entry_id"),
                "created_at": record.get("created_at", 0),
            }
    family = []
    for branch in branches.values():
        parent = branch["parent_id"]
        seen = set()
        while parent in branches and parent not in seen:
            seen.add(parent)
            parent = branches[parent]["parent_id"]
        if parent == root_id:
            family.append(
                {**branch, "title": stored_session_title(sessions / branch["session_id"])}
            )
    return sorted(family, key=lambda row: row["created_at"])
