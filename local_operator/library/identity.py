"""Asset identity: the key, the opaque id, and the display-safe reference.

The design fixes three rules, and each exists to prevent a specific defect:

1. **Path key** ``p:<realpath>`` — a file named through two spellings, a
   symlink, or a relative path from two sessions is ONE asset. ``realpath``
   is resolved when the file exists; a missing file keeps its normalised
   absolute spelling, because two missing spellings cannot be proven equal.
2. **Digest key** ``a:<digest>`` — content-addressed media has no path at
   all until a surface materialises it, and the digest is already the store's
   identity.
3. **Asset id** ``la_`` + ``sha256(key)[:16]`` — opaque, stable and URL-safe.
   The id is what every route and surface carries; the key never leaves the
   backend, and an absolute path never appears in a phone projection.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from typing import Final

ASSET_ID_PREFIX: Final = "la_"
_ASSET_ID_RE: Final = re.compile(r"^la_[0-9a-f]{16}$")


def asset_id(key: str) -> str:
    """The opaque id for a canonical key. Deterministic across processes."""
    return ASSET_ID_PREFIX + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def is_asset_id(value: str) -> bool:
    """True for a syntactically valid opaque id; never consults the store."""
    return bool(value) and _ASSET_ID_RE.match(value) is not None


def _resolve_realpath(absolute: str, realpath_cache: dict[str, str] | None) -> str:
    """Resolve ``absolute`` with optional per-pass exact + parent-dir memoization.

    When ``realpath_cache`` is supplied, exact repeated paths cost 0 syscalls
    and siblings inside an already-canonicalized parent directory cost 1
    ``os.lstat`` on the leaf (verifying it is not a symlink) instead of walking
    every ancestor component from ``/``. Symlink leaves fall back to full
    ``os.path.realpath``, preserving identical handling for symlinks and
    dangling links with zero cross-pass staleness.
    """
    if realpath_cache is None:
        try:
            return os.path.realpath(absolute)
        except (OSError, ValueError):
            return absolute

    cached = realpath_cache.get(absolute)
    if cached is not None:
        return cached

    parent, name = os.path.split(absolute)
    if parent and name and parent != absolute:
        resolved_parent = realpath_cache.get(parent)
        if resolved_parent is None:
            try:
                resolved_parent = os.path.realpath(parent)
            except (OSError, ValueError):
                resolved_parent = parent
            realpath_cache[parent] = resolved_parent
        candidate = os.path.join(resolved_parent, name)
        try:
            info = os.lstat(candidate)
        except (FileNotFoundError, NotADirectoryError):
            # Parent is already canonical and the leaf does not exist, so
            # ``os.path.realpath(absolute)`` appends ``name`` verbatim.
            realpath_cache[absolute] = candidate
            return candidate
        except (OSError, ValueError):
            pass
        else:
            if not stat.S_ISLNK(info.st_mode):
                realpath_cache[absolute] = candidate
                return candidate

    try:
        resolved = os.path.realpath(absolute)
    except (OSError, ValueError):
        resolved = absolute
    realpath_cache[absolute] = resolved
    return resolved


def path_key(path: str, *, realpath_cache: dict[str, str] | None = None) -> str:
    """``p:<realpath>`` for a path the scanner recorded.

    ``realpath`` is best-effort and deliberately never raises: a dangling
    symlink on a removed volume still has a stable textual spelling, and a
    catalog read must not fail because one file moved.
    """
    if not path:
        raise ValueError("an empty path has no asset key")
    absolute = os.path.abspath(path)
    resolved = _resolve_realpath(absolute, realpath_cache)
    return f"p:{resolved}"


def digest_key(digest: str) -> str:
    if not digest:
        raise ValueError("an empty digest has no asset key")
    return f"a:{digest}"


def key_for(
    path: str | None,
    digest: str | None,
    *,
    realpath_cache: dict[str, str] | None = None,
) -> str:
    """The canonical key for a scanned reference. Digest wins when both exist.

    A record never carries both today (a path row has no digest, an artifact
    row has no path), but the ordering is fixed so a future producer that
    writes both cannot make the identity depend on field order.
    """
    if digest:
        return digest_key(digest)
    if path:
        return path_key(path, realpath_cache=realpath_cache)
    raise ValueError("a reference needs a path or a digest")


def remote_key(device_id: str, session_id: str, display_path: str) -> str:
    """``r:<device>:<session>:<display path>`` for a PEER session's path row.

    Remote files parity §5 (I5-1): a path on another device's disk is never a
    ``p:`` key, because ``path_key`` would ``realpath`` it on THIS disk — the owner's
    ``~/x.png`` would then be identified with (and resolve to) an unrelated local
    file. Its occurrence stores ``path`` NULL; the content route reaches the bytes
    through the owner's Files-index row id instead.
    """
    if not device_id or not session_id or not display_path:
        raise ValueError("a remote key needs a device, a session and a path")
    return f"r:{device_id}:{session_id}:{display_path}"
