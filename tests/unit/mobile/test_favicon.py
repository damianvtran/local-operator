"""Multi-resolution favicon asset, unauthenticated route, and <link> contracts."""

from __future__ import annotations

import base64
import re
import struct
import zlib
from html.parser import HTMLParser
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from local_operator.mobile import daemon as daemon_module
from local_operator.mobile.daemon import MobileDaemon, build_app

MOBILE_DIR = Path(daemon_module.__file__).resolve().parent
STATIC_DIR = MOBILE_DIR / "static"
WEB_DIR = MOBILE_DIR / "web"

_ICO_HEADER = struct.Struct("<HHH")
_ICO_ENTRY = struct.Struct("<BBBBHHII")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Matches local-operator-ui's MAX_FAVICON_DATA_URL_CHARS budget for inline data icons.
_MAX_DATA_URI_CHARS = 262144


class _LinkParser(HTMLParser):
    """Collect <link> attribute dicts without coupling assertions to attr order."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "link":
            self.links.append({name: value or "" for name, value in attrs})


def _links(markup: str) -> list[dict[str, str]]:
    parser = _LinkParser()
    parser.feed(markup)
    return parser.links


def _client() -> TestClient:
    daemon = MobileDaemon(port=0, password="pw123")
    return TestClient(build_app(daemon), follow_redirects=False)


def test_favicon_ico_served_unauthenticated_with_no_store() -> None:
    """Cold cookieless GET of /favicon.ico must return the ICO itself (not a 401
    redirect to /login or HTML): Chromium's implicit probe and Local Operator UI's
    origin-favicon fetcher send no session cookie."""
    response = _client().get("/favicon.ico")

    assert response.status_code == 200
    assert not response.is_redirect
    assert not response.history
    assert response.headers["content-type"].startswith("image/x-icon")
    assert response.headers["cache-control"] == "no-store"
    assert response.content[:4] == b"\x00\x00\x01\x00"
    assert response.content == (STATIC_DIR / "favicon.ico").read_bytes()


def test_favicon_ico_missing_file_answers_plain_404(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(daemon_module, "_STATIC_DIR", tmp_path)
    response = _client().get("/favicon.ico")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/plain")


def test_committed_ico_is_48_32_16_png_frames_and_mirrored() -> None:
    """Pins the exact binary contract consumers rely on without needing Pillow:
    order [48, 32, 16], planes=1/bpp=32, contiguous offsets from 54, PNG IHDR
    dimensions matching each entry, and last frame ending at EOF."""
    static_bytes = (STATIC_DIR / "favicon.ico").read_bytes()
    public_bytes = (WEB_DIR / "public" / "favicon.ico").read_bytes()
    assert static_bytes == public_bytes

    ico = static_bytes
    assert len(ico) > _ICO_HEADER.size + 3 * _ICO_ENTRY.size
    reserved, ico_type, count = _ICO_HEADER.unpack_from(ico, 0)
    assert (reserved, ico_type, count) == (0, 1, 3)

    expected_offset = _ICO_HEADER.size + count * _ICO_ENTRY.size
    assert expected_offset == 54
    for index, expected_size in enumerate((48, 32, 16)):
        (
            width,
            height,
            color_count,
            entry_reserved,
            planes,
            bpp,
            size_in_bytes,
            offset,
        ) = _ICO_ENTRY.unpack_from(ico, _ICO_HEADER.size + index * _ICO_ENTRY.size)
        assert (width, height) == (expected_size, expected_size)
        assert (color_count, entry_reserved, planes, bpp) == (0, 0, 1, 32)
        assert offset == expected_offset, f"entry {index} is not contiguous"
        assert size_in_bytes > 33

        frame = ico[offset : offset + size_in_bytes]
        assert frame[:8] == _PNG_SIGNATURE
        assert frame[12:16] == b"IHDR"
        ihdr_width, ihdr_height = struct.unpack(">II", frame[16:24])
        assert (ihdr_width, ihdr_height) == (expected_size, expected_size)
        ihdr_crc = struct.unpack(">I", frame[29:33])[0]
        assert zlib.crc32(frame[12:29]) == ihdr_crc
        expected_offset += size_in_bytes

    assert expected_offset == len(ico), "trailing or truncated bytes after last ICO frame"


def _assert_declared_icons(markup: str, mark_png: bytes) -> None:
    links = _links(markup)
    apple = [link for link in links if "apple-touch-icon" in link["rel"].split()]
    assert len(apple) == 1 and apple[0]["href"] == "mark.png"

    # Token membership on `rel`: "icon" does not match "apple-touch-icon".
    icons = [link for link in links if "icon" in link["rel"].split()]
    png_icons = [link for link in icons if link.get("type") == "image/png"]
    ico_icons = [link for link in icons if link.get("type") == "image/x-icon"]
    assert len(png_icons) == 1 and len(ico_icons) == 1 and len(icons) == 2

    png_link = png_icons[0]
    assert png_link.get("rel") == "icon"
    assert png_link.get("sizes") == "256x256"
    href = png_link.get("href", "")
    prefix = "data:image/png;base64,"
    assert href.startswith(prefix)
    assert len(href) <= _MAX_DATA_URI_CHARS
    assert base64.b64decode(href[len(prefix) :], validate=True) == mark_png

    ico_link = ico_icons[0]
    assert ico_link.get("rel") == "icon"
    assert ico_link.get("sizes") == "16x16 32x32 48x48"
    ico_href = ico_link.get("href", "")
    assert ico_href.endswith("favicon.ico")
    # Relative, never root-absolute: a tunnel may mount the app under a subpath.
    assert not ico_href.startswith("/")


def test_web_shell_and_rendered_login_declare_favicons_without_leftover_tokens() -> None:
    """Both entry documents declare explicit typed/sized rel=icon links while
    keeping apple-touch-icon unchanged; rendered login substitutes every token."""
    mark_png = (STATIC_DIR / "mark.png").read_bytes()
    assert mark_png == (WEB_DIR / "public" / "mark.png").read_bytes()

    shell = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    client = _client()
    login_get = client.get("/login")
    login_post_error = client.post("/login", data={"password": "wrong-password"})
    assert login_get.status_code == 200
    assert login_post_error.status_code == 401

    _assert_declared_icons(shell, mark_png)
    for markup in (login_get.text, login_post_error.text):
        _assert_declared_icons(markup, mark_png)
        assert "__MARK_DATA_URI__" not in markup
        assert not re.search(r"__[A-Z_]+__", markup), "unsubstituted login placeholder"


def test_inline_favicon_block_isolates_data_uri_from_relative_ico_link() -> None:
    """Pins the marker boundary inline-mark.mjs relies on: the data: link lives
    inside the markers and the relative .ico link stays outside them, so prebuild
    regeneration can neither duplicate nor drop favicon.ico."""
    shell = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    start = "<!-- lo-favicon:start -->"
    end = "<!-- lo-favicon:end -->"
    assert shell.count(start) == 1 and shell.count(end) == 1
    block = shell[shell.index(start) : shell.index(end)]
    outside = shell[: shell.index(start)] + shell[shell.index(end) + len(end) :]
    assert 'type="image/png"' in block and "data:image/png;base64," in block
    outside_links = _links(outside)
    assert not [
        link
        for link in outside_links
        if "icon" in link["rel"].split() and link.get("type") == "image/png"
    ]
    assert [link for link in outside_links if link.get("href") == "favicon.ico"]


@pytest.mark.skipif(
    not (WEB_DIR / "dist" / "index.html").is_file(),
    reason="web dist bundle is not built in this checkout",
)
def test_built_shell_carries_favicon_links_and_dist_ico() -> None:
    """What `/` actually serves once built: Vite keeps data: links intact, writes
    a relative .ico href, and copies public/favicon.ico into dist byte-for-byte."""
    _assert_declared_icons(
        (WEB_DIR / "dist" / "index.html").read_text(encoding="utf-8"),
        (STATIC_DIR / "mark.png").read_bytes(),
    )
    assert (WEB_DIR / "dist" / "favicon.ico").read_bytes() == (
        WEB_DIR / "public" / "favicon.ico"
    ).read_bytes()
