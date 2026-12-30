"""Content-addressed pinned store for `image_grid` rasters.

An ``image_grid`` widget names LOCAL raster paths (usually files an agent wrote
to its scratchpad). Both readers — the mobile relay's ``GET /api/sessions/{id}/
inline-image?path=`` route and the desktop UI — resolve that path at read time
through :func:`local_operator.session.media.resolve_inline_image`, so a grid
whose scratchpad was later reclaimed (or whose ``after.png`` was overwritten)
shows "Image no longer available." forever.

This module is the durability half. At transcript-write time
:func:`pin_inline_image` copies each grid raster the route would serve right
now into ``<config_dir>/inline-images/<sha256[:32]>.<ext>`` (0600 files, 0700
directory, atomic publication, never deleted and outside ``attachment_gc``'s
root) and the stored fence's ``src`` is rewritten to that immutable path (see
:func:`local_operator.session.inline_ui_text.rewrite_image_grid_srcs`). Pinned
names are content-addressed, so overwriting or deleting the original leaves
the transcript's bytes intact; re-pinning the same bytes is idempotent.

The resolver accepts a pinned file only as the exact, literal store path with
a digest-verified name (see ``media.py``'s pinned-store carve-out); every other
config-dir path keeps the existing denylist refusal.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

INLINE_IMAGES_DIRNAME = "inline-images"
#: A pinned filename is the first 32 hex chars of the sha256 of its bytes plus
#: the lowercase raster suffix. Anything else in the store is not a pin.
PINNED_IMAGE_NAME = re.compile(r"^[0-9a-f]{32}\.[a-z0-9]+$")
_PINNED_DIGEST_CHARS = 32


def inline_images_dir() -> Path:
    """The pinned store directory: ``<config_dir>/inline-images``.

    Reads ``paths.config_dir()`` per call (never a cached module constant) so
    a relocated config dir or a test monkeypatch is honoured, matching the
    attachment store's root.
    """
    from local_operator import paths

    return paths.config_dir() / INLINE_IMAGES_DIRNAME


def pin_inline_image(directory: Path, src: str, *, cwd: str) -> str | None:
    """Copy the raster at ``src`` into the pinned store and return its path.

    Gated on :func:`local_operator.session.media.resolve_inline_image` with the
    SAME ``directory`` and ``cwd`` the reader will use: only bytes the route
    would serve right now may be pinned, so this cannot become a read
    primitive for paths the policy refuses (outside allowed roots, denylisted,
    wrong suffix, missing, empty, over 20 MiB).

    The stored file's name is ``<sha256(data)[:32]><suffix>`` where ``suffix``
    is the lowercase written extension, which must be in the grid allowlist
    (:data:`local_operator.session.inline_ui_text.ALLOWED_GRID_EXTENSIONS`) and
    agree with the MIME type the resolver saw (a symlink swapping ``.png`` for
    ``.jpg`` is refused rather than mislabeled). Publication is atomic with
    0600 files; an identical digest already present is reused, so pinning is
    idempotent. Returns the absolute pinned path, or ``None`` on any refusal
    or filesystem error (never raises: pinning is best-effort and a failure
    must never fail a transcript write).
    """
    try:
        from local_operator.session.inline_ui_text import ALLOWED_GRID_EXTENSIONS
        from local_operator.session.media import (
            INLINE_IMAGE_TYPES,
            SessionMedia,
            resolve_inline_image,
        )

        resolved = resolve_inline_image(directory, src, cwd=cwd)
        if not isinstance(resolved, SessionMedia) or not resolved.data:
            return None
        suffix = Path(src.strip()).suffix.lower()
        if suffix not in ALLOWED_GRID_EXTENSIONS or suffix not in INLINE_IMAGE_TYPES:
            return None
        if INLINE_IMAGE_TYPES[suffix] != resolved.mime:
            return None
        digest = hashlib.sha256(resolved.data).hexdigest()[:_PINNED_DIGEST_CHARS]
        store = inline_images_dir()
        store.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = store / f"{digest}{suffix}"
        absolute = Path(target.absolute())
        if target.is_file() and not target.is_symlink():
            try:
                existing = target.read_bytes()
            except OSError:
                existing = b""
            if hashlib.sha256(existing).hexdigest()[:_PINNED_DIGEST_CHARS] == digest:
                return str(absolute)
        from local_operator.session.attachments import _atomic_write_bytes

        _atomic_write_bytes(target, resolved.data)
        return str(absolute)
    except Exception:  # noqa: BLE001 -- pinning must never fail a transcript write
        return None
