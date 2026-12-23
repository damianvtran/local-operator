"""Does the projects store hold a row the coordination re-kind would change?

WHY THIS EXISTS. :func:`local_operator.projects.migrate_coordination_links` runs
at the start of every ``lop`` command and had no cheap way to say "nothing to
do": it imported pydantic and validated every project row to find that out. On a
store of 1,600 rows (39 MB) that was +127 MB and 1.1 s of CPU, in EVERY process,
including each ``lop services heavy run`` that then sat in the queue for hours
holding it.

This module answers the question from the raw JSON with the standard library
only. It never decides a demotion: it returns True whenever it is unsure, and the
migration then runs exactly as before.
"""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Sequence

#: The store writes ``schema`` first, so a migrated row is recognised from its
#: opening bytes and the rest of the file is never read. A row that opens any
#: other way is read whole.
_HEAD_BYTES = 128
_SCHEMA_HEAD = re.compile(rb'\s*\{\s*"schema"\s*:\s*(\d+)\s*[,}]')
#: A second ``"schema"`` key anywhere after the opening one. Searching for
#: the bare token (no colon) is deliberate: a false hit only makes the row
#: take the slow whole-row read, never the wrong answer, and it cannot miss
#: a token split across a read boundary. ``_KEY_OVERLAP`` is one byte short
#: of the token, so any occurrence spanning two chunks is still seen.
_SCHEMA_KEY = re.compile(rb'"schema"')
_KEY_OVERLAP = len(b'"schema"') - 1
#: Bytes read per step while looking for a later ``"schema"`` key. A row
#: whose opening schema is not 1 is scanned, not loaded, so a migrated store
#: of 1,600 rows still costs no whole-row reads.
_SCAN_CHUNK = 64 * 1024


def keep_rule(
    *,
    owner: str | None,
    sessions: Sequence[str],
    authors: Sequence[str],
    cos_session_id: str,
    cos_display_name: str,
) -> str | None:
    """The KEEP clause that protects a row from demotion, or ``None`` to demote.

    The three clauses, in the ruling's order:

    1. ``owner`` names her — casefold against her CURRENT display name. A
       rename since the row was written breaks the match; the dry run shows
       it, and a wrong demotion is one ``op='link'`` from restored.
    2. She is the SOLE linked session — the row is hers (nothing else can
       work on it, so demoting her would leave it unowned).
    3. She authored EVERY non-empty ``by`` entry on the row (at least one) —
       the record is hers even where other session files exist.

    The ONE copy of the rule: the migration applies it to validated rows and
    :func:`rekind_due` to raw ones.
    """
    named = (owner or "").strip().casefold()
    if cos_display_name and named and named == cos_display_name.strip().casefold():
        return "owner"
    if len(sessions) == 1:
        return "sole_link"
    present = [author.strip() for author in authors if author.strip()]
    if present and all(author == cos_session_id for author in present):
        return "authored_all"
    return None


def rekind_due(config_dir: Path | str) -> bool:
    """Whether the coordination migration has a row to look at. Read-only.

    Raises ``OSError`` only for a store that exists and cannot be listed; a
    single unreadable or malformed row is skipped, because the registry refuses
    to load it too.
    """
    from local_operator.aida.state import session_id_of

    root = Path(config_dir)
    cos_session_id = session_id_of(root)
    if not cos_session_id:
        return False
    try:
        entries = os.scandir(root / "projects")
    except FileNotFoundError:
        return False
    with entries:
        for entry in entries:
            # The registry's own neighbourhood rules (``_row_files``).
            if entry.name.startswith(".") or not entry.name.endswith(".json"):
                continue
            try:
                if not stat.S_ISREG(entry.stat(follow_symlinks=False).st_mode):
                    continue
                row = _candidate(entry.path, cos_session_id)
            except (OSError, ValueError, RecursionError):
                continue
            if row is not None and _may_demote(row, cos_session_id, root):
                return True
    return False


def _candidate(path: str, cos_session_id: str) -> dict[str, Any] | None:
    """The raw row when it is old enough and mentions her at all, else ``None``."""
    with open(path, "rb", buffering=0) as handle:
        head = handle.read(_HEAD_BYTES) or b""
        opening = _SCHEMA_HEAD.match(head)
        if opening is not None and int(opening.group(1)) != 1:
            # ``json.loads`` keeps the LAST duplicate key, so an opening
            # ``"schema": 2`` settles the row only when no later
            # ``"schema"`` key exists (one made by a merge or a hand edit).
            # Scan the rest; only the unique opening key is authoritative.
            data = _whole_row_if_repeated_schema(handle, head, head[opening.end() :])
            if data is None:
                return None
        else:
            data = head + (handle.read() or b"")
    # A session id is plain ASCII, which no JSON writer escapes.
    if cos_session_id.encode() not in data:
        return None
    row = json.loads(data)
    return row if isinstance(row, dict) else None


def _whole_row_if_repeated_schema(handle: Any, head: bytes, tail: bytes) -> bytes | None:
    """The whole row when it may repeat a ``schema`` key, else ``None``.

    Streams the rest of the file in chunks, keeping the last ``_KEY_OVERLAP``
    bytes of each chunk as the next window, so a ``"schema"`` token split
    across the 128-byte head or a chunk boundary is still found. The bytes
    are collected only once a later key is seen.
    """
    window = tail
    parts: list[bytes] = []
    while True:
        chunk = handle.read(_SCAN_CHUNK)
        if not chunk:
            return head + b"".join(parts) if _SCHEMA_KEY.search(window) else None
        parts.append(chunk)
        hay = window + chunk
        if _SCHEMA_KEY.search(hay):
            return head + b"".join(parts) + (handle.read() or b"")
        window = hay[-_KEY_OVERLAP:]


def _may_demote(row: dict[str, Any], cos_session_id: str, root: Path) -> bool:
    """False only when the validated row would certainly be left alone."""
    # ``schema`` is absent only on rows that default to the current version.
    version = row.get("schema", row.get("schema_version"))
    if version is None or (type(version) is int and version != 1):
        return False
    owner, sessions = row.get("owner"), row.get("sessions", [])
    updates = row.get("updates", [])
    if not (owner is None or isinstance(owner, str)):
        return True
    if not isinstance(sessions, list) or not all(isinstance(item, str) for item in sessions):
        return True
    if not isinstance(updates, list) or not all(isinstance(item, dict) for item in updates):
        return True
    authors = [item.get("by", "") for item in updates]
    if not all(isinstance(author, str) for author in authors):
        return True
    if cos_session_id not in (item.strip() for item in sessions):
        return False

    def kept(cos_display_name: str) -> bool:
        rule = keep_rule(
            owner=owner,
            sessions=sessions,
            authors=authors,
            cos_session_id=cos_session_id,
            cos_display_name=cos_display_name,
        )
        return rule is not None

    # Her display name last: validating a custom one loads the settings registry.
    if kept(""):
        return False
    if not (owner or "").strip():
        return True
    from local_operator.aida.naming import display_name

    return not kept(display_name(root))
