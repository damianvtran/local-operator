"""Warn ONCE per (session id, exception type) that a listing row could not be read.

WHY A MEMO. The catalogue and the relay listing guard each row so one bad row
costs only itself, and a row that keeps raising is deliberately not cached, so
it re-raises on EVERY poll (the desktop sidebar's is about 2 s). Logged at
WARNING with a traceback each time, one damaged session filled the log. The
first occurrence per process keeps its WARNING and traceback; repeats drop to
DEBUG. Same shape and bound as ``session.archived``'s warn-once memo: cleared
past 64 keys, because only new (id, type) pairs add keys and re-warning after a
clear costs one line. An unlocked race between threads can at worst warn twice.
"""

from __future__ import annotations

import logging
import sys

_WARNED: set[tuple[str, str]] = set()
_WARNED_MAX = 64


def warn_unreadable_row(logger: logging.Logger, where: str, session_id: str) -> None:
    """Log the exception being handled for ``session_id``: WARNING once, then DEBUG.

    Call from inside an ``except`` block; the active exception supplies the
    type (the memo key) and the traceback.
    """
    exc_type = sys.exc_info()[0]
    key = (session_id, exc_type.__name__ if exc_type is not None else "")
    if key in _WARNED:
        logger.debug("%s: skipped unreadable session %s", where, session_id, exc_info=True)
        return
    if len(_WARNED) >= _WARNED_MAX:
        _WARNED.clear()
    _WARNED.add(key)
    logger.warning("%s: skipped unreadable session %s", where, session_id, exc_info=True)
