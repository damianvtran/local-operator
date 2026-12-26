"""Generate the mobile relay ``favicon.ico`` from ``mark.png``.

Run when ``local_operator/mobile/static/mark.png`` changes:

```sh
.venv/bin/python scripts/build_mobile_favicon.py
```

Writes byte-identical multi-resolution ICO files to
``local_operator/mobile/static/favicon.ico`` (served by the daemon at
``/favicon.ico`` and in slimmed release wheels) and
``local_operator/mobile/web/public/favicon.ico`` (copied by Vite into
``dist/favicon.ico`` and served by Vite dev). Both copies are COMMITTED so a
user's machine never needs Pillow to serve or rebuild the icon.

Why 48x48, 32x32, 16x16 in that exact (largest-first) order, each PNG-encoded:
* Chromium/Electron desktop ``page-favicon-updated`` ignores
  ``apple-touch-icon`` and probes ``/favicon.ico``; a 404 leaves Local Operator
  UI tabs and ``web_search``/``web_fetch`` header icons (which fetch
  ``<origin>/favicon.ico`` cookieless) on the fallback glyph.
* Local Operator UI's ``TabFaviconStore`` decodes multi-size ICO via
  ``extractIcoImage`` (prefers the 48x48 frame for downscaling to a crisp
  32x32 tab icon), while byte-0 ICO readers such as link-preview
  ``sniff_raster`` read ``body[6]`` (the FIRST directory entry's width) — so a
  16x16-first ICO misreports 16x16. Leading with 48x48 serves both.
* ``wPlanes=1``/``wBitCount=32`` and PNG frames (all sizes < 256 fit directly in
  ``bWidth``/``bHeight``) match what modern browsers and ICO decoders expect.
"""

from __future__ import annotations

import io
import struct
from pathlib import Path

#: Largest first: byte-0 readers read entry 0, and 48 -> 32 downscales cleanly.
_SIZES = (48, 32, 16)

_ICO_HEADER = struct.Struct("<HHH")  # reserved=0, type=1 (icon), count
_ICO_ENTRY = struct.Struct("<BBBBHHII")
#  dwBytesInRes and dwImageOffset are the trailing I, I: bWidth, bHeight,
#  bColorCount (0 = RGBA palette-free), bReserved (0), wPlanes (1), wBitCount
#  (32), dwBytesInRes, dwImageOffset.


def build_ico(mark_png: Path) -> bytes:
    """Encode ``mark.png`` downscaled to 48/32/16 into one multi-size ICO."""
    from PIL import Image

    with Image.open(mark_png) as opened:
        art = opened.convert("RGBA")

    frames: list[bytes] = []
    for size in _SIZES:
        buf = io.BytesIO()
        # Pin compress_level so re-running with the same Pillow version emits
        # deterministic bytes rather than depending on a library default.
        art.resize((size, size), Image.Resampling.LANCZOS).save(buf, format="PNG", compress_level=9)
        frames.append(buf.getvalue())

    offset = _ICO_HEADER.size + _ICO_ENTRY.size * len(frames)
    entries: list[bytes] = []
    body = bytearray()
    for size, png in zip(_SIZES, frames, strict=True):
        entries.append(_ICO_ENTRY.pack(size, size, 0, 0, 1, 32, len(png), offset + len(body)))
        body.extend(png)

    return _ICO_HEADER.pack(0, 1, len(frames)) + b"".join(entries) + bytes(body)


def build(repo_root: Path) -> list[Path]:
    ico = build_ico(repo_root / "local_operator" / "mobile" / "static" / "mark.png")
    targets = [
        repo_root / "local_operator" / "mobile" / "static" / "favicon.ico",
        repo_root / "local_operator" / "mobile" / "web" / "public" / "favicon.ico",
    ]
    for path in targets:
        path.write_bytes(ico)
    return targets


if __name__ == "__main__":
    for written in build(Path(__file__).resolve().parents[1]):
        print(f"wrote {written} ({written.stat().st_size} bytes)")
