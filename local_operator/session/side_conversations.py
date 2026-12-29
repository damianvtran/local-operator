"""A side conversation is a real fork, not a second transcript format.

The child owns its marker: closing a tab, restarting the desktop or deleting
another session cannot silently grant delegation. Its immediate parent never
changes. The visible root is derived, so promoting an intermediate node moves
its subtree without a multi-file rewrite.
"""

from __future__ import annotations

import json
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator.atomic_files import atomic_write_text, is_link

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


_DEFAULT_IS_SIDE = is_side


def can_snapshot(directory: Path) -> bool:
    # This is admission, not picker visibility. A purpose-bound editor must
    # not be reopened with conversation tools. Either durable witness rules
    # it out, including an unfamiliar purpose or an unreadable origin.
    from local_operator.resume import ORIGIN_NAME, USER_ORIGINS, session_origin
    from local_operator.session.retention import read_desktop_purpose

    if read_desktop_purpose(directory):
        return False
    try:
        (directory / ORIGIN_NAME).lstat()
    except FileNotFoundError:
        return True  # Ordinary conversations have no origin marker.
    except OSError:
        return False
    return session_origin(directory) in USER_ORIGINS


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
    from local_operator.session import _search_dirty

    _search_dirty.note_session(directory)


def inherited_rows(directory: Path) -> int:
    # The desktop's journal_seq counts every complete physical line from
    # zero, including invisible rows. Count the actual byte-preserved copy
    # after filtering incomplete tool batches, not the replay or paint rows.
    from local_operator.session.compression import transcript_for_read

    path = transcript_for_read(directory)
    if path is None:
        raise OSError("side conversation transcript is missing")
    with path.open("rb") as source:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: source.read(1024 * 1024), b""))


def promote(directory: Path) -> bool:
    # Atomic, replayable after a lost acknowledgement. An ordinary session
    # without either record is not a valid promotion target.
    marker = directory / _MARK
    receipt = directory / _PROMOTED
    try:
        # Only ever rename a regular marker FILE. A directory, symlink or
        # corrupt store layout must not turn promotion into a directory move.
        if not stat.S_ISREG(marker.lstat().st_mode):
            return False
        marker.replace(receipt)
    except FileNotFoundError:
        return not is_side(directory) and receipt.is_file() and not is_link(receipt)
    except OSError:
        return False
    from local_operator.session import _search_dirty

    _search_dirty.note_session(directory)
    return True


def list_branches(root: Path, root_id: str) -> list[dict[str, Any]]:
    """Return only the saved branches under this sidebar row, oldest first."""
    from local_operator.fork import first_child_seq
    from local_operator.resume import stored_session_title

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
            seq = first_child_seq(directory)
            if seq is None:
                continue
            branches[entry.name] = {
                "session_id": entry.name,
                "parent_id": record["parent_id"],
                "cut_entry_id": record.get("cut_entry_id"),
                "first_child_seq": seq,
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
