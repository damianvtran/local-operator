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


def session_list_root_for_session(session_dir: Path) -> Path:
    """Config root for ``<root>/sessions/<id>`` (best-effort for other layouts).

    For the standard ``sessions/`` parent this is ``Path(session_dir).parent.parent``
    so it agrees with ``session_list_epoch_path(config_root)``. When a session
    directory is not directly inside a ``sessions`` folder (bare test directories
    or alternate layouts), its immediate parent is used rather than climbing two
    levels above the caller's directory.
    """
    parent = Path(session_dir).parent
    return parent.parent if parent.name == "sessions" else parent


def session_list_epoch_path_for_session(session_dir: Path) -> Path:
    """Derive the doorbell stamp path from a session directory."""
    return session_list_epoch_path(session_list_root_for_session(session_dir))


def touch_session_list_epoch(config_root: Path) -> None:
    """Atomically replace ``config_root``'s list doorbell, best-effort.

    Uses ``atomic_write_text`` (unique sibling temp + ``os.replace``) with a
    ``time.time_ns()`` payload so ``(st_ino, st_size, st_mtime_ns)`` moves on every
    real touch, and ``run/`` is created on demand. Swallows ``OSError``,
    ``TypeError`` and ``ValueError``: ringing the list is decoration and must
    NEVER fail a turn or a strict transfer write.
    """
    target = session_list_epoch_path(config_root)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(target, f"{time.time_ns()}\n", mode=0o600)
    except (OSError, TypeError, ValueError):
        pass


def touch_session_list_for_session(session_dir: Path) -> None:
    """Ring the doorbell of the store holding ``session_dir`` (best-effort)."""
    touch_session_list_epoch(session_list_root_for_session(session_dir))
