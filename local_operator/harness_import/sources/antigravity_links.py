"""Native Antigravity ancestry, scoped to independently discovered brain folders."""

from __future__ import annotations

import json
import os
import stat
from typing import Any

from local_operator.harness_import import store
from local_operator.harness_import.sources.antigravity_titles import (
    CONVERSATION_ID,
    ConversationIndex,
)
from local_operator.harness_import.sources.children import acyclic


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("ambiguous subagent descriptor")
    return obj


def _verified_sidecar(directory: int, filename: str, child: str) -> bool:
    # The child comes from a discovered folder AND the filename, not from
    # arbitrary JSON. Ignore task text, status messages and descriptor paths.
    try:
        with store.open_source_file(directory, name=filename) as handle:
            info = os.fstat(handle.fileno())
            if info.st_nlink != 1 or info.st_size > store.MAX_LINE_BYTES:
                return False
            raw = handle.read(info.st_size + 1)
            current = os.stat(filename, dir_fd=directory, follow_symlinks=False)
            if (
                len(raw) != info.st_size
                or not os.path.samestat(info, current)
                or current.st_mtime_ns != info.st_mtime_ns
                or current.st_ctime_ns != info.st_ctime_ns
                or current.st_size != info.st_size
            ):
                return False
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (OSError, ValueError, RecursionError):
        return False
    if not isinstance(data, dict) or data.get("conversationId") != child:
        return False
    spawn = data.get("spawnStepIndex", 0)  # Absent on some native descriptors.
    return (
        isinstance(data.get("subagentDescriptor"), dict)
        and isinstance(data.get("state"), str)
        and bool(data["state"])
        and type(spawn) is int
        and spawn >= 0
    )


def product_links(brain: int, names: set[str], index: ConversationIndex) -> dict[str, str]:
    """Combine independent native claims, excluding roots, conflicts and cycles."""
    claims = index.parents.copy()
    for parent in names:
        # Most folders have no sidecars. A negative stat saves opening three
        # directories for each of them. Positive hints never authorize a read:
        # pin *each* component with O_NOFOLLOW before scanning or opening files.
        try:
            generated = f"{parent}/.system_generated"
            if not stat.S_ISDIR(os.stat(generated, dir_fd=brain, follow_symlinks=False).st_mode):
                continue
            if not stat.S_ISDIR(
                os.stat(f"{generated}/subagents", dir_fd=brain, follow_symlinks=False).st_mode
            ):
                continue
            with (
                store.open_source_directory(brain, parent, ".system_generated", "subagents") as sub,
                os.scandir(sub) as entries,
            ):
                for entry in entries:
                    child, ext = os.path.splitext(entry.name)
                    if ext != ".json" or child not in names or child == parent:
                        continue
                    # A matching DB record already proves this link. Only open
                    # sidecars to fill gaps or check a potential disagreement.
                    if child in claims and claims[child] in (None, parent):
                        continue
                    if _verified_sidecar(sub, entry.name, child):
                        claims[child] = None if child in claims else parent
        except OSError:
            continue
    return acyclic(
        {
            child: parent
            for child, parent in claims.items()
            if child in names and parent is not None and parent in names
        }
    )


def conversation_names(brain: int, status: store.BrowseStatus | None) -> set[str]:
    names: set[str] = set()
    with os.scandir(brain) as entries:
        for entry in entries:
            if not CONVERSATION_ID.fullmatch(entry.name):
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    names.add(entry.name)
            except OSError:
                if status is not None:
                    status.complete = False
    return names
