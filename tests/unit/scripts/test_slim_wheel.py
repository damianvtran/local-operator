"""``scripts/slim_wheel.py`` minifies the i18n message catalogues losslessly.

``local_operator/i18n/catalogues/**.json`` is committed pretty-printed (indent 2) so a
reviewer reads a readable diff, and read back with ``json.loads``
(``local_operator/i18n/catalogues.py``), which ignores whitespace — so the indentation
is dead weight against the wheel size budget. The slimmer rewrites ONLY those ``.json``
files to compact UTF-8 JSON, verified against the original value. Every wheel here is
a tiny synthetic one built in ``tmp_path``, loaded with ``runpy.run_path`` like
``tests/unit/test_slim_wheel.py`` does: the properties need no 20 MB real wheel.
"""

from __future__ import annotations

import hashlib
import json
import runpy
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SLIM: dict[str, Any] = runpy.run_path(str(REPO_ROOT / "scripts" / "slim_wheel.py"))

DIST_INFO = "demo-1.0.dist-info"
CATALOGUE = "local_operator/i18n/catalogues/ur/cli.sessions_help.json"
#: A real non-catalogue JSON, and the prefix boundary: ``catalogues.json`` sits beside
#: the ``catalogues/`` directory, not under it, so neither may be minified.
OTHER_JSONS = (
    "local_operator/i18n/deferred_wire_inventory.json",
    "local_operator/i18n/catalogues.json",
)

_URDU = (
    "فعال lop سیشنز اور ان کے وسائل کا استعمال دکھائیں؛ `sessions resume` محفوظ شدہ "
    "سیشنز کا ایک سیٹ ایک محدود بیچ میں دوبارہ کھولتا ہے"
)
_CHINESE = (
    "显示活动的 lop 会话及其资源使用情况；`sessions resume` 会在限定批次中重新打开已保存的会话"
)


def _messages(stamp: int) -> dict[str, str]:
    """A catalogue's shape: flat message keys, non-ASCII values, ``{placeholders}``."""
    return {
        "cli.sessions_help.sessions": f"{_URDU} ({stamp})",
        "cli.sessions_help.resume": f"محفوظ شدہ سیشنز ({stamp})",
        "cli.sessions_help.cleanup": f"پرانے سیشنز صاف کریں ({stamp})",
        "cli.sessions_help.zh": f"{_CHINESE} ({stamp})",
    }


def _pretty(messages: dict[str, str]) -> bytes:
    """A catalogue as the repository stores it: indent 2, non-ASCII verbatim, newline."""
    return (json.dumps(messages, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _compact(messages: dict[str, str]) -> bytes:
    return json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _build_wheel(directory: Path, members: dict[str, bytes]) -> Path:
    """A minimal ``py3-none-any`` wheel whose RECORD matches its members, at level 9.

    Level 9 here as well: the slimmer re-packs every member at 9, so a slimmed wheel
    differs from its input only by the bytes the slimming itself changed.
    """
    directory.mkdir(parents=True, exist_ok=True)
    wheel = directory / "demo-1.0-py3-none-any.whl"
    record_name = f"{DIST_INFO}/RECORD"
    members = {**members, f"{DIST_INFO}/WHEEL": b"Wheel-Version: 1.0\nTag: py3-none-any\n"}
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, data in members.items():
            info = zipfile.ZipInfo(name, date_time=(2020, 2, 3, 4, 5, 6))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data, compresslevel=9)
        rows = [",".join(SLIM["_record_row"](n, d)) for n, d in members.items()]
        zf.writestr(record_name, "\n".join(rows + [f"{record_name},,"]) + "\n")
    return wheel


def _read(wheel: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(wheel) as zf:
        return {name: zf.read(name) for name in zf.namelist()}


def test_pretty_catalogue_json_is_minified_to_the_same_object(tmp_path: Path) -> None:
    pretty = _pretty(_messages(0))
    wheel = _build_wheel(tmp_path, {CATALOGUE: pretty})

    SLIM["slim_wheel"](wheel)

    slimmed = _read(wheel)[CATALOGUE]
    assert slimmed == _compact(_messages(0))
    assert json.loads(slimmed) == json.loads(pretty)
    # Key order is kept, not re-sorted by the rewrite.
    assert list(json.loads(slimmed)) == list(_messages(0))
    # Non-ASCII stays UTF-8, not \uXXXX escapes (which would grow the file).
    assert "فعال".encode() in slimmed
    assert b"\\u" not in slimmed
    # Compact JSON: one line, no trailing newline, no space after the separators.
    assert b"\n" not in slimmed
    assert slimmed.startswith(b'{"cli.sessions_help.sessions":"')


def test_json_outside_the_catalogues_is_left_untouched(tmp_path: Path) -> None:
    members = {CATALOGUE: _pretty(_messages(0))}
    members.update({name: _pretty({"demo.key": "value"}) for name in OTHER_JSONS})
    wheel = _build_wheel(tmp_path, members)

    SLIM["slim_wheel"](wheel)

    after = _read(wheel)
    for name in OTHER_JSONS:
        assert after[name] == members[name], name
    # The catalogue beside them did move, so the rewrite ran on this wheel.
    assert after[CATALOGUE] != members[CATALOGUE]


def test_minifying_a_catalogue_is_idempotent(tmp_path: Path) -> None:
    wheel = _build_wheel(tmp_path, {CATALOGUE: _pretty(_messages(0))})
    SLIM["slim_wheel"](wheel)
    once = wheel.read_bytes()

    before, after = SLIM["slim_wheel"](wheel)

    assert wheel.read_bytes() == once
    assert before == after


def test_slimming_pretty_catalogues_shrinks_the_wheel(tmp_path: Path) -> None:
    # A wheel carries one catalogue per locale and namespace (1,904 of them in the
    # 0.130.24 wheel); 32 here is enough for the whitespace saving to dwarf the ZIP
    # framing noise.
    pretty_members = {
        f"local_operator/i18n/catalogues/ur/messages_{i}.json": _pretty(_messages(i))
        for i in range(32)
    }
    compact_members = {name: _compact(json.loads(data)) for name, data in pretty_members.items()}
    pretty = _build_wheel(tmp_path / "pretty", pretty_members)
    compact = _build_wheel(tmp_path / "compact", compact_members)

    before, after = SLIM["slim_wheel"](pretty)
    SLIM["slim_wheel"](compact)

    assert after < before
    assert before - after >= 100
    # The bytes recovered are exactly the indentation removed: a wheel that shipped
    # compact catalogues already slims to the very same bytes.
    assert pretty.read_bytes() == compact.read_bytes()


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b'{"demo.key": "unterminated', id="invalid-json"),
        pytest.param(b'{"demo.key": "first",\n "demo.key": "second"}\n', id="duplicate-key"),
    ],
)
def test_a_catalogue_that_cannot_be_minified_losslessly_fails_closed(
    tmp_path: Path, data: bytes
) -> None:
    wheel = _build_wheel(tmp_path, {CATALOGUE: data})
    original = wheel.read_bytes()

    with pytest.raises(SLIM["SlimError"], match="cannot be parsed as JSON"):
        SLIM["slim_wheel"](wheel)

    assert wheel.read_bytes() == original
    assert SLIM["main"]([str(wheel)]) == 1


TCSS = "local_operator/tui/local_operator.tcss"
_STYLESHEET = (
    "/* A leading block comment\n"
    " * spanning two lines, naming `Screen` and $tokens.\n"
    " */\n"
    "Screen {\n"
    "    background: $surface; /* inline note */\n"
    "    /* a whole-line note */\n"
    "    color: $text;\n"
    "}\n"
)
_STYLESHEET_STRIPPED = (
    "\n\n\n"
    "Screen {\n"
    "    background: $surface; \n"
    "    \n"
    "    color: $text;\n"
    "}\n"
)


def test_tcss_comments_are_stripped_preserving_code_and_line_count(tmp_path: Path) -> None:
    wheel = _build_wheel(tmp_path, {TCSS: _STYLESHEET.encode(), "demo/notes.txt": b"/* keep */\n"})

    SLIM["slim_wheel"](wheel)

    after = _read(wheel)
    stripped = after[TCSS].decode()
    assert stripped == _STYLESHEET_STRIPPED
    assert "/*" not in stripped and "*/" not in stripped
    # Same number of lines; each surviving code line is still on its original line.
    assert stripped.count("\n") == _STYLESHEET.count("\n")
    for number, (line, original) in enumerate(
        zip(stripped.split("\n"), _STYLESHEET.split("\n")), start=1
    ):
        if line.strip():
            assert original.startswith(line), number
    # Only ``.tcss`` entries are comment-stripped.
    assert after["demo/notes.txt"] == b"/* keep */\n"


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"Screen {\n    color: $text;\n/* never closed\n}\n", id="unclosed"),
        pytest.param(b"Screen {\n    /* closed */ color: $text;\n*/\n", id="stray-close"),
        pytest.param(b"Screen {\n    /* nested /* comment */\n*/\n", id="stray-close-after-nested"),
    ],
)
def test_an_unbalanced_tcss_comment_fails_closed_leaving_the_wheel_untouched(
    tmp_path: Path, data: bytes
) -> None:
    wheel = _build_wheel(tmp_path, {TCSS: data})
    original = wheel.read_bytes()

    with pytest.raises(SLIM["SlimError"], match="unbalanced"):
        SLIM["slim_wheel"](wheel)

    assert wheel.read_bytes() == original
    assert SLIM["main"]([str(wheel)]) == 1


def test_stripping_tcss_comments_is_idempotent(tmp_path: Path) -> None:
    wheel = _build_wheel(tmp_path, {TCSS: _STYLESHEET.encode()})
    SLIM["slim_wheel"](wheel)
    once = wheel.read_bytes()

    before, after = SLIM["slim_wheel"](wheel)

    assert wheel.read_bytes() == once
    assert before == after


def test_stripping_tcss_comments_shrinks_the_wheel(tmp_path: Path) -> None:
    # Comments are prose: high-entropy text deflate can barely touch, unlike the
    # repeated selectors and declarations they sit beside.
    notes = "\n".join(
        f" * note {i}: {hashlib.sha256(str(i).encode()).hexdigest()} why this rule is here"
        for i in range(256)
    )
    stylesheet = (
        f"/*\n{notes}\n */\n" + "".join(f"Screen_{i} {{\n    color: $text;\n}}\n" for i in range(8))
    ).encode("utf-8")
    stripped = SLIM["strip_tcss_comments"](stylesheet.decode()).encode("utf-8")
    commented = _build_wheel(tmp_path / "commented", {TCSS: stylesheet})
    _build_wheel(tmp_path / "stripped", {TCSS: stripped})

    before, after = SLIM["slim_wheel"](commented)

    assert after < before
    assert before - after >= 100
    # The bytes recovered are exactly the comments: a wheel that shipped a
    # comment-free stylesheet already slims to the same members.
    plain = tmp_path / "stripped" / "demo-1.0-py3-none-any.whl"
    SLIM["slim_wheel"](plain)
    assert _read(commented) == _read(plain)
