"""Read-only display anchor for a fork. Never change the journal or model history."""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from local_operator.session import compression


@dataclass
class _Cursor:
    lock: threading.Lock = field(default_factory=threading.Lock)
    size: int = 0
    mtime_ns: int = 0
    offset: int = 0
    seq: int = 0
    anchor: str | None = None


@lru_cache
def _origin(directory: Path, stamp: tuple[int, int, int]) -> tuple[float | None, int | None]:
    # A dial can repaint at token rate. Re-parse the sidecar only when it
    # changes, including replacement by a newer fork or a non-fork origin.
    from local_operator.fork import first_child_seq, fork_instant

    instant = fork_instant(directory)
    return instant, first_child_seq(directory) if instant is not None else None


@lru_cache
def _cursor(path: Path, device: int, inode: int, instant: float, boundary: int | None) -> _Cursor:
    # Session roots are part of the key: a replica or a test store can have
    # the same session and even the same message IDs as a different owner.
    return _Cursor()


def _candidate(line: bytes | str, instant: float, seq: int, boundary: int | None) -> str | None:
    if boundary is not None and seq < boundary:
        return None
    # The writer emits literal JSON role names. Avoid decoding potentially
    # huge inherited tool results and bookkeeping payloads on a cold open.
    has_user = b'"user"' in line if isinstance(line, bytes) else '"user"' in line
    if not has_user:
        return None
    try:
        row = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(row, dict) or row.get("type") != "message":
        return None
    payload = row.get("payload")
    entry_id = row.get("id")
    if not isinstance(entry_id, str) or not entry_id or not isinstance(payload, dict):
        return None
    if payload.get("role") != "user" or payload.get("kind", "message") != "message":
        return None
    if boundary is None:
        ts = row.get("ts")
        if (
            isinstance(ts, bool)
            or not isinstance(ts, (int, float))
            or not (instant <= ts < math.inf)
        ):
            return None

    from local_operator.compaction.cutpoint import PRESERVED_USER_TURN_KEY
    from local_operator.harness.comms import extract_parent_message
    from local_operator.harness.hub_receipts import (
        hub_receipt_marker,
        hub_receipt_stamped,
    )
    from local_operator.harness.rows import user_row_text
    from local_operator.session.transcript import ATTACHMENT_KEY
    from local_operator.session.transcript_index import (
        _content_text,
        _is_harness_user_row,
    )

    # A role-user envelope can paint as a hub card, or not paint at all.
    # Match replay without resolving attachments (even image-only prompts count).
    provider = payload.get("provider_payload")
    if isinstance(provider, dict) and provider.get(PRESERVED_USER_TURN_KEY):
        return None
    text = _content_text(payload)
    if _is_harness_user_row(entry_id, payload, text) or hub_receipt_marker(payload) is not None:
        return None
    if not hub_receipt_stamped(payload) and extract_parent_message(text) is not None:
        return None
    if not user_row_text(text):
        # An empty send has no bubble to anchor. An attachment-only send
        # does, whether the writer kept its bytes inline or stored a ref.
        content = payload.get("content")
        if not isinstance(content, list) or not any(
            isinstance(block, dict) and (block.get("data") or block.get(ATTACHMENT_KEY))
            for block in content
        ):
            return None
    return entry_id


def fork_point_id(directory: Path) -> str | None:
    """First visible operator entry unique to this fork, independent of the page.

    Call on a worker. A side fork has an exact physical line boundary; ordinary
    forks use the desktop's inclusive journal timestamp boundary.
    The journal is append-only: once found, an anchor cannot advance with the
    render window. While waiting for the first send, read only new whole lines.
    """
    from local_operator.resume import ORIGIN_NAME

    try:
        origin = (directory / ORIGIN_NAME).stat()
        origin_stamp = (origin.st_ino, origin.st_mtime_ns, origin.st_ctime_ns)
        instant, boundary = _origin(directory, origin_stamp)
        if instant is None:
            return None
        path, codec = compression.transcript_source(directory)
        stat = path.stat()
        cursor = _cursor(path, stat.st_dev, stat.st_ino, instant, boundary)
        with cursor.lock:
            if (stat.st_size, stat.st_mtime_ns) == (cursor.size, cursor.mtime_ns):
                return cursor.anchor
            if codec or stat.st_size <= cursor.size:
                cursor.offset = cursor.seq = 0
                cursor.anchor = None
            if cursor.anchor is None:
                if codec:
                    for seq, line in enumerate(compression.iter_lines(directory)):
                        cursor.anchor = _candidate(line, instant, seq, boundary)
                        if cursor.anchor:
                            break
                else:
                    with path.open("rb") as source:
                        # An atomic replacement between stat and open belongs
                        # to another cursor. Never cache its ID in this one.
                        if not os.path.samestat(os.fstat(source.fileno()), stat):
                            return None
                        source.seek(cursor.offset)
                        while cursor.offset < stat.st_size:
                            raw = source.readline(stat.st_size - cursor.offset)
                            if not raw.endswith(b"\n"):
                                break
                            cursor.anchor = _candidate(raw, instant, cursor.seq, boundary)
                            cursor.offset += len(raw)
                            cursor.seq += 1
                            if cursor.anchor:
                                break
            cursor.size, cursor.mtime_ns = stat.st_size, stat.st_mtime_ns
            return cursor.anchor
    except (OSError, compression.ArchiveError):
        return None
