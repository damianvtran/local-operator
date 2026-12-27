"""Tiny stdlib-only dirty-SID registry shared with canonical store writers.

``write_session_title`` and ``mark_session_origin`` deliberately restore a
session directory's ``mtime`` after atomic sidecar replacement, and on Windows
``st_ctime_ns`` is creation time rather than an inode change clock. A store-level
``run/session_list_epoch`` doorbell only proves *some* session changed — never
*which* one — so without recording the affected ``sid`` an immediate search for a
brand-new title on a 3,000-directory store cannot locate the renamed row without
walking the whole store.

``resume``, ``temporary`` and ``side_conversations`` call :func:`note_session`
after a successful mutation. Foreground ``search_store`` drains the affected
root's set and re-reads/upserts ONLY those session rows in one short transaction.
This module must stay stdlib-only and must NEVER raise into a writer.
"""

from __future__ import annotations

import os
import threading

_LOCK = threading.Lock()
_MAX_PER_ROOT = 4096
#: realpath(config_root) -> insertion-ordered {sid: None} (FIFO eviction on cap)
_DIRTY: dict[str, dict[str, None]] = {}
_BG_DIRTY: dict[str, dict[str, None]] = {}
_OVERFLOW: set[str] = set()
_BG_OVERFLOW: set[str] = set()


def note_session(session_dir: str | os.PathLike[str]) -> None:
    """Record that one session's title, origin, or visibility markers changed.

    Best-effort and never raising: a bookkeeping hint must never fail a title
    write or marker commit. Overflow (more than 4,096 dirty sids for one root)
    marks the root for a background maintenance pass rather than growing RAM.
    """
    try:
        raw = os.fspath(session_dir)
        sdir = os.path.normpath(raw)
        sid = os.path.basename(sdir)
        parent = os.path.dirname(sdir)
        if not sid or sid.startswith(".") or os.path.basename(parent) != "sessions":
            return
        root = os.path.realpath(os.path.dirname(parent))
        with _LOCK:
            for table, over in ((_DIRTY, _OVERFLOW), (_BG_DIRTY, _BG_OVERFLOW)):
                d = table.setdefault(root, {})
                if sid not in d and len(d) >= _MAX_PER_ROOT:
                    # Evict the oldest hint; maintenance keyset pass covers any drop.
                    d.pop(next(iter(d)))
                    over.add(root)
                d[sid] = None
    except Exception:  # noqa: BLE001 — never break a filesystem writer
        return


def _drain_table(
    table: dict[str, dict[str, None]],
    overflow: set[str],
    config_root: str | os.PathLike[str],
) -> tuple[list[str], bool]:
    root = os.path.realpath(os.path.normpath(os.fspath(config_root)))
    with _LOCK:
        d = table.pop(root, None)
        overflowed = root in overflow
        overflow.discard(root)
    return (sorted(d) if d else [], overflowed)


def drain_dirty(config_root: str | os.PathLike[str]) -> tuple[list[str], bool]:
    """Atomically take and clear FOREGROUND dirty sids for ``config_root``.

    Independent of the background maintenance queue: neither consumer can steal
    or drop another consumer's unprocessed hints. Returns ``(sids, overflowed)``.
    """
    return _drain_table(_DIRTY, _OVERFLOW, config_root)


def drain_bg_dirty(config_root: str | os.PathLike[str]) -> tuple[list[str], bool]:
    """Atomically take and clear BACKGROUND maintenance dirty sids."""
    return _drain_table(_BG_DIRTY, _BG_OVERFLOW, config_root)


def peek_dirty(config_root: str | os.PathLike[str]) -> list[str]:
    """Non-destructive snapshot of currently queued dirty sids (for tests/tools)."""
    root = os.path.realpath(os.path.normpath(os.fspath(config_root)))
    with _LOCK:
        return sorted(_DIRTY.get(root, {}))
