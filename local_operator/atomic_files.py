"""One temp-then-replace writer for every whole-file publish under ``local_operator/``.

WHY THIS MODULE EXISTS. Dozens of writers publish a file by writing a sibling
temp and ``os.replace``-ing it over the target, so a reader sees the old file or
the new one, never half of either. That only holds when each WRITE owns its
temp. Most of them named the temp from ``os.getpid()`` alone, and every thread of
a process shares that pid: two threads publishing the same target (the server's
worker threads, ``asyncio.to_thread`` refreshes, a TUI and its background
indexer) opened the SAME temp. The second truncates and streams into a file the
first has already renamed into place -- publishing a torn document -- and its own
``os.replace`` then raises ``FileNotFoundError`` because the temp is gone. PR
#4501 measured it in the Library (22 undecodable thumbnails across 8 threads x 50
iterations on main, 0 of 800 with per-write names) and fixed it there; this
module is that fix lifted out so the whole class closes in ONE place instead of
one patch per call site.

THE NAME. ``<target name>.<pid>.<thread id>.<random>.tmp``: the pid stays first
so a crashed process's leftovers are attributable and the existing dead-writer
sweeps (which parse it) keep working; the thread id and 32 random bits make two
writes in one process distinct even when a thread id is reused. ``hidden`` adds
a dot prefix for directories whose listing must not show a temp; ``marker``
keeps a site's legacy ``<name>.<marker>-<token>`` shape where a sweeper globs
for it (``update.py``'s ``current.tmp-*``).

CONSTRAINTS.

- The temp is a SIBLING of the target, never ``tempfile``'s directory, so the
  final ``os.replace`` is a same-filesystem atomic rename. Callers create the
  parent directory themselves, exactly as they did before; this module never
  ``mkdir``s, so a site that relied on a missing directory raising still does.
- No durability change: ``fsync`` happens only when the caller asks, i.e. only
  at sites that already fsynced.
- ``mode`` is the temp's mode FROM CREATION (``os.open`` with the mode, then
  :func:`set_descriptor_mode` so the umask cannot change it), never write-then-chmod: a secret
  is never readable by anyone else for even a moment. ``os.replace`` keeps it.
  ``mode=None`` is ``open(path, "w")``'s ``0o666 & ~umask``.
- On ANY failure (including ``KeyboardInterrupt``) the temp is removed and the
  error re-raised unchanged, so a caller's existing ``except OSError`` (or lack
  of one) behaves as before, minus the stranded temp.
- Text is encoded and written as bytes: no newline translation, which on POSIX
  is byte-identical to ``Path.write_text``.

HOW TO USE. Whole payload in hand: :func:`atomic_write_bytes` /
:func:`atomic_write_text`. Symlink flip: :func:`atomic_symlink`. A writer that
must fill the temp itself (SQLite, a copy fallback): name it with
:func:`unique_temp`, and on failure remove it with :func:`discard_temp` -- the one
cleanup the session-deletion guard allow-lists for this class.
"""

from __future__ import annotations

import os
import stat
import threading
import time
from pathlib import Path

from local_operator import procstate

__all__ = [
    "atomic_symlink",
    "atomic_write_bytes",
    "atomic_write_text",
    "discard_temp",
    "is_link",
    "set_descriptor_mode",
    "stat_is_link",
    "unique_temp",
    "unique_token",
]


def unique_token() -> str:
    """``<pid>.<thread id>.<8 hex>``: distinct per write across threads and processes."""
    return f"{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}"


def unique_temp(
    target: str | os.PathLike[str], *, hidden: bool = False, marker: str | None = None
) -> Path:
    """A sibling of ``target`` no other write -- thread or process -- will pick.

    ``hidden`` prefixes a dot. ``marker`` yields ``<name>.<marker>-<token>``
    instead of ``<name>.<token>.tmp``, for a site whose leftovers a sweeper finds
    by that legacy shape.
    """
    path = Path(target)
    prefix = "." if hidden else ""
    if marker is not None:
        return path.with_name(f"{prefix}{path.name}.{marker}-{unique_token()}")
    return path.with_name(f"{prefix}{path.name}.{unique_token()}.tmp")


def discard_temp(temp: str | os.PathLike[str]) -> None:
    """Remove this writer's own temp, if it is still there. Never raises.

    Only ever handed a name :func:`unique_temp` built, so it cannot reach a
    target, a peer's temp, or a directory (``unlink`` refuses directories).
    """
    try:
        os.unlink(temp)
    except OSError:
        pass


def set_descriptor_mode(fd: int, mode: int) -> None:
    """``os.fchmod`` where a mode is a permission; nothing on Windows.

    Windows Python has no ``os.fchmod`` before 3.13, so a bare call raised
    ``AttributeError`` out of every private write there. From 3.13 it exists and
    can only flip the read-only flag, which restricts no reader and would make a
    ``0o400`` file impossible to replace, so it is skipped by platform rather than
    by ``hasattr``. What protects a file there is the access list it inherits from
    its directory; a caller that must VERIFY that asks
    :func:`local_operator.operator.trust.private_path_refusal`.
    """
    if not procstate.is_windows():
        os.fchmod(fd, mode)


#: Windows refuses to rename over a file that anything else has open at that moment:
#: another writer, an indexer, a virus scanner. Ceilings, not measurements -- the same
#: five tries over ~0.15 s the roster sidecar uses (``session._replace_roster_sidecar``).
_REPLACE_ATTEMPTS = 5
_REPLACE_BACKOFF_S = 0.01
#: ``IO_REPARSE_TAG_MOUNT_POINT``, which :mod:`stat` names only on Windows.
_JUNCTION = 0xA0000003


def is_link(path: Path | os.DirEntry[str]) -> bool:
    """Whether what is done at ``path`` would happen somewhere else.

    Ask this, not ``is_symlink()``, before writing, moving or deleting: on Windows a
    folder can also be a junction, which any user may create and ``is_symlink()`` denies.
    """
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction()) if is_junction is not None else False


def stat_is_link(info: os.stat_result) -> bool:
    """:func:`is_link` for the result of an ``lstat``."""
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) == _JUNCTION


def replace_waited(
    source: Path, target: Path, *, seconds: float = 2.0, interval: float = 0.05
) -> None:
    """A folder rename that waits briefly while a program holds it.

    Windows refuses to rename a folder while a file in it is open, or while a
    terminal is inside it; a short hold is common (an editor saving, a scanner).
    """
    replace_file(source, target, seconds=seconds, interval=interval)


def replace_file(
    temp: Path,
    target: str | os.PathLike[str],
    *,
    seconds: float | None = None,
    interval: float | None = None,
) -> None:
    """``os.replace``, waiting out a momentary Windows sharing violation.

    Two sessions saving one file at once lost one of the writes there. On POSIX a
    ``PermissionError`` is a real answer, so it is raised at once; a lasting refusal
    on Windows is raised too, after the last try. ``seconds`` waits that long instead
    of the five default tries (folder renames held by a program use it).
    """
    deadline = None if seconds is None else time.monotonic() + seconds
    attempt = 0
    while True:
        try:
            os.replace(temp, target)
            return
        except PermissionError:
            if not procstate.is_windows():
                raise
            if deadline is not None:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(interval if interval is not None else _REPLACE_BACKOFF_S)
            else:
                if attempt == _REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(_REPLACE_BACKOFF_S * 2**attempt)
                attempt += 1


def atomic_write_bytes(
    target: str | os.PathLike[str],
    data: bytes,
    *,
    mode: int | None = None,
    fsync: bool = False,
    hidden: bool = False,
    marker: str | None = None,
) -> None:
    """Publish ``data`` at ``target`` via a per-write sibling temp + ``os.replace``.

    Raises whatever the write or rename raised, after removing the temp.
    """
    temp = unique_temp(target, hidden=hidden, marker=marker)
    try:
        # O_EXCL: the name is unique, so an existing file there is never ours to
        # overwrite -- fail rather than write through someone else's inode.
        # Windows reads only the owner-write bit of a mode, as "read-only file", and
        # then nothing can replace that file again: the next write would be refused.
        create = 0o666 if mode is None or procstate.is_windows() else mode
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, create)
        with os.fdopen(fd, "wb") as handle:
            if mode is not None:
                set_descriptor_mode(handle.fileno(), mode)
            handle.write(data)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        replace_file(temp, target)
    except BaseException:
        discard_temp(temp)
        raise


def atomic_write_text(
    target: str | os.PathLike[str],
    text: str,
    *,
    encoding: str = "utf-8",
    mode: int | None = None,
    fsync: bool = False,
    hidden: bool = False,
    marker: str | None = None,
) -> None:
    """:func:`atomic_write_bytes` for ``text`` encoded with ``encoding``."""
    atomic_write_bytes(
        target, text.encode(encoding), mode=mode, fsync=fsync, hidden=hidden, marker=marker
    )


def atomic_symlink(
    link: str | os.PathLike[str],
    source: str | os.PathLike[str],
    *,
    target_is_directory: bool = False,
    hidden: bool = False,
    marker: str | None = None,
) -> None:
    """Point ``link`` at ``source`` with a rename, so no reader sees a gap.

    The link is created at a per-write sibling name and renamed over ``link``;
    two threads flipping one link each rename their own, and the later wins.
    """
    temp = unique_temp(link, hidden=hidden, marker=marker)
    try:
        os.symlink(source, temp, target_is_directory=target_is_directory)
        replace_file(temp, link)
    except BaseException:
        discard_temp(temp)
        raise
