"""Cross-process doorbell stamp for session-list-visible sidecar changes.

WHY THIS EXISTS. ``write_session_title`` (``title.json``) and
``write_session_attachment`` (``attachment.json``) atomically replace their
sidecar and restore ``session_dir``'s mtime; ``ensure_session_created_at``
publishes ``created_at.json`` once per directory. None of those necessarily moves
``sessions/``'s mtime or name set, transcript mtime, or child dir mtimes, so a
reader in another process (desktop ``DesktopFeed`` or the phone's mobile daemon)
cannot see a cold/idle rename, team/agent regrouping, or non-registry birth by
watching directory mtimes.

``<config_root>/run/session_list_epoch`` lives OUTSIDE ``sessions/`` (so touching
it NEVER perturbs ``sessions/``'s name set, mtime, or retention scans) and is
atomically replaced ONLY on a real list-visible change: title text, team/agent
binding, or first ``created_at.json`` publish — never manifest-only or no-op
rewrites, and never speculative deferred prewarm. Consumers stat this one tiny
file on their EXISTING probe/scan cadence (no new timers, tasks or client polls).
"""

from __future__ import annotations

import time
from pathlib import Path

from local_operator.atomic_files import atomic_write_text

SESSION_LIST_EPOCH_NAME = "session_list_epoch"
SESSION_LIST_EPOCH_RELATIVE = Path("run") / SESSION_LIST_EPOCH_NAME

__all__ = [
    "SESSION_LIST_EPOCH_NAME",
    "SESSION_LIST_EPOCH_RELATIVE",
    "session_list_epoch_path",
    "session_list_epoch_path_for_session",
    "session_list_root_for_session",
    "touch_session_list_epoch",
    "touch_session_list_for_session",
]


def session_list_epoch_path(config_root: Path) -> Path:
    """The doorbell stamp path for ``config_root`` (``<root>/run/session_list_epoch``)."""
    return Path(config_root) / SESSION_LIST_EPOCH_RELATIVE


def session_list_root_for_session(session_dir: Path) -> Path | None:
    """Config root for ``<root>/sessions/<id>``, or ``None`` outside a session store.

    Only a directory directly inside ``sessions/`` maps to a store's
    ``<root>/run/session_list_epoch`` (agreeing with
    ``session_list_epoch_path(config_root)``). Other layouts — e.g. ``--train``
    agent profiles under ``<root>/agents/<id>`` or bare directories under a
    shared parent — return ``None`` so touching never creates a stray ``run/``
    directory that no session-list feed watches (and that ``AgentRegistry``
    would skip as a non-agent child on every scan).
    """
    parent = Path(session_dir).parent
    if parent.name != "sessions":
        return None
    return parent.parent


def session_list_epoch_path_for_session(session_dir: Path) -> Path | None:
    """Doorbell stamp path for a session directory, or ``None`` outside ``sessions/``."""
    root = session_list_root_for_session(session_dir)
    return None if root is None else session_list_epoch_path(root)


def touch_session_list_epoch(config_root: Path) -> None:
    """Atomically replace ``config_root``'s list doorbell, best-effort.

    Uses ``atomic_write_text`` (unique sibling temp + ``os.replace``) with a
    ``time.time_ns()`` payload so ``(st_ino, st_size, st_mtime_ns)`` moves on every
    real touch. Writes ONLY when ``<root>/run`` ALREADY exists as a directory:
    real hosts always have ``<config>/run/`` (``run/host``, ``run/mobile``,
    ``run/attest``), while bare stores without a runtime ``run/`` dir (tests and
    offline fixtures) must NEVER grow one — attention run-record invariants rely
    on ``not (root / "run").exists()`` (e.g. ``test_attention.py``). Never creates
    ``run/`` or any parent directory (``atomic_write_text`` only writes a sibling
    temp + ``os.replace`` and never ``mkdir``s parents). Swallows ``OSError``,
    ``TypeError`` and ``ValueError``: ringing the list is decoration and must
    NEVER fail a turn or a strict transfer write.
    """
    target = session_list_epoch_path(config_root)
    try:
        if not target.parent.is_dir():
            return
        atomic_write_text(target, f"{time.time_ns()}\n", mode=0o600)
    except (OSError, TypeError, ValueError):
        pass


def touch_session_list_for_session(session_dir: Path) -> None:
    """Ring the store's doorbell for ``<root>/sessions/<id>`` (best-effort, else no-op)."""
    from local_operator.session import _search_dirty

    _search_dirty.note_session(session_dir)
    root = session_list_root_for_session(session_dir)
    if root is not None:
        touch_session_list_epoch(root)
