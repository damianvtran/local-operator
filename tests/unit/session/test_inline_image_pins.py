"""Transcript-write pinning of `image_grid` rasters into the content-addressed store."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import Message, TextContent
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.session.inline_image_store import INLINE_IMAGES_DIRNAME
from local_operator.session.media import (
    INLINE_IMAGE_MISSING,
    SessionMedia,
    resolve_inline_image,
)
from local_operator.session.transcript import Transcript
from local_operator.tools.search_guard import SCRATCHPAD_ENV

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
PNG_AFTER = b"\x89PNG\r\n\x1a\n" + b"\x01" * 24


@contextmanager
def _outside_dir() -> Iterator[Path]:
    """A real writable directory that is NOT under any default allowed root."""
    base = Path("/Users/Shared") if sys.platform == "darwin" else Path("/dev/shm")
    if not base.is_dir():
        pytest.skip(f"no non-/tmp writable base for cwd-root test: {base}")
    directory = base / f"lop-inline-pin-{uuid.uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _fence(value: object) -> str:
    return "```lop-ui\n" + json.dumps(value) + "\n```\n"


def _grid_fence(images: list[dict[str, str]], title: str = "Before & after") -> str:
    return _fence({"type": "image_grid", "title": title, "columns": 2, "images": images})


def _assistant(source: str) -> Message:
    message = Message(role="assistant", content=[TextContent(text=source)])
    message._inline_ui_source_version = 1
    return message


def _pinned_path(cfg: Path, data: bytes) -> Path:
    return cfg / INLINE_IMAGES_DIRNAME / f"{hashlib.sha256(data).hexdigest()[:32]}.png"


def _stored_payload(entry: object) -> dict[str, Any]:
    blocks = getattr(entry, "inline_ui_source_blocks")
    assert len(blocks) == 1
    body = blocks[0][1].split("```lop-ui\n", 1)[1].split("\n```", 1)[0]
    return json.loads(body)


def _fallback_text(entry: object) -> str:
    payload = getattr(entry, "payload")
    return "".join(
        block["text"] for block in payload["content"] if block.get("type", "text") == "text"
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    home = tmp_path / "home"
    home.mkdir()
    cfg = tmp_path / "cfg"
    session_dir = cfg / "sessions" / "s1"
    pad = session_dir / "scratchpad"
    pad.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(CONFIG_DIR_ENV, str(cfg))
    monkeypatch.delenv(SCRATCHPAD_ENV, raising=False)
    return {
        "home": home,
        "cfg": cfg,
        "work": work,
        "dir": session_dir,
        "pad": pad,
        "root": tmp_path,
    }


@pytest.mark.asyncio
async def test_append_pins_image_grid_and_stores_rewritten_fence(
    env: dict[str, Path],
) -> None:
    before = env["pad"] / "before.png"
    after = env["pad"] / "after.png"
    before.write_bytes(PNG)
    after.write_bytes(PNG_AFTER)
    source = _grid_fence([{"src": str(before)}, {"src": str(after), "label": "After"}])
    message = _assistant(source)
    journal = Transcript(env["dir"])
    try:
        await journal.append_messages([message])
        row = next(entry for entry in journal.entries() if entry.id == message.id)
    finally:
        journal.close()

    pinned_before = _pinned_path(env["cfg"], PNG)
    pinned_after = _pinned_path(env["cfg"], PNG_AFTER)
    assert pinned_before.read_bytes() == PNG
    assert pinned_after.read_bytes() == PNG_AFTER
    assert row.inline_ui_source_version == 1
    assert _stored_payload(row)["images"] == [
        {"src": str(pinned_before), "label": "before.png"},
        {"src": str(pinned_after), "label": "After"},
    ]
    fallback = _fallback_text(row)
    assert f"![before.png]({pinned_before})" in fallback
    assert f"![After]({pinned_after})" in fallback
    assert "lop-ui" not in fallback


@pytest.mark.asyncio
async def test_pinned_tile_survives_scratchpad_deletion_and_overwrite(
    env: dict[str, Path],
) -> None:
    before = env["pad"] / "before.png"
    before.write_bytes(PNG)
    message = _assistant(_grid_fence([{"src": str(before)}]))
    journal = Transcript(env["dir"])
    try:
        await journal.append_messages([message])
        row = next(entry for entry in journal.entries() if entry.id == message.id)
    finally:
        journal.close()
    pinned_src = str(_pinned_path(env["cfg"], PNG))
    assert _stored_payload(row)["images"] == [{"src": pinned_src, "label": "before.png"}]

    # Overwriting the original does not change the pinned bytes...
    before.write_bytes(PNG_AFTER)
    media = resolve_inline_image(env["dir"], pinned_src, cwd=str(env["work"]))
    assert isinstance(media, SessionMedia) and media.data == PNG

    # ...and deleting the whole scratchpad leaves the pinned tile resolvable
    # while the original path is reported missing.
    shutil.rmtree(env["pad"])
    media = resolve_inline_image(env["dir"], pinned_src, cwd=str(env["work"]))
    assert isinstance(media, SessionMedia) and media.data == PNG
    assert media.media_id == hashlib.sha256(PNG).hexdigest()
    assert (
        resolve_inline_image(env["dir"], str(before), cwd=str(env["work"])) == INLINE_IMAGE_MISSING
    )


@pytest.mark.asyncio
async def test_unwritable_store_or_missing_src_keeps_row_unchanged(
    env: dict[str, Path],
) -> None:
    before = env["pad"] / "before.png"
    before.write_bytes(PNG)
    # A regular file where the store directory should be makes pinning fail.
    (env["cfg"] / INLINE_IMAGES_DIRNAME).write_bytes(b"not a directory")
    source = _grid_fence([{"src": str(before)}, {"src": str(env["pad"] / "absent.png")}])
    message = _assistant(source)
    journal = Transcript(env["dir"])
    try:
        await journal.append_messages([message])
        row = next(entry for entry in journal.entries() if entry.id == message.id)
    finally:
        journal.close()
    assert row.inline_ui_source_version == 1
    assert row.inline_ui_source_blocks == ((0, source),)
    assert f"![before.png]({before})" in _fallback_text(row)

    # Missing src with a writable store: append still succeeds, row unchanged.
    (env["cfg"] / INLINE_IMAGES_DIRNAME).unlink()
    missing_source = _grid_fence([{"src": str(env["pad"] / "absent.png")}])
    missing = _assistant(missing_source)
    journal = Transcript(env["dir"])
    try:
        await journal.append_messages([missing])
        row = next(entry for entry in journal.entries() if entry.id == missing.id)
    finally:
        journal.close()
    assert row.inline_ui_source_version == 1
    assert row.inline_ui_source_blocks == ((0, missing_source),)
    assert not (env["cfg"] / INLINE_IMAGES_DIRNAME).exists()


@pytest.mark.asyncio
async def test_rows_without_image_grid_stay_byte_identical(env: dict[str, Path]) -> None:
    plain_source = "Summary only.\n"
    plain = _assistant(plain_source)
    bar = _fence({"type": "bar", "title": "Counts", "data": [["A", 1]]})
    bar_source = f"Chart.\n\n{bar}\n"
    chart = _assistant(bar_source)
    journal = Transcript(env["dir"])
    try:
        await journal.append_messages([plain, chart])
        rows = {entry.id: entry for entry in journal.entries()}
    finally:
        journal.close()

    plain_row = rows[plain.id]
    assert plain_row.inline_ui_source_version is None
    assert plain_row.inline_ui_source_blocks == ()
    assert not (env["cfg"] / INLINE_IMAGES_DIRNAME).exists()

    # A non-grid widget keeps its existing behavior: blocks recorded verbatim,
    # no pinning, no store created.
    chart_row = rows[chart.id]
    assert chart_row.inline_ui_source_version == 1
    assert chart_row.inline_ui_source_blocks == ((0, bar_source),)
    assert not (env["cfg"] / INLINE_IMAGES_DIRNAME).exists()


@pytest.mark.asyncio
async def test_recorded_session_cwd_gates_pinning(env: dict[str, Path]) -> None:
    with _outside_dir() as outside:
        picture = outside / "shot.png"
        picture.write_bytes(PNG)
        source = _grid_fence([{"src": str(picture)}])
        # The durable cwd record is the only allowed root covering `outside`.
        message = _assistant(source)
        journal = Transcript(env["dir"], cwd=str(outside))
        try:
            await journal.append_messages([message])
            row = next(entry for entry in journal.entries() if entry.id == message.id)
        finally:
            journal.close()
    pinned = _pinned_path(env["cfg"], PNG)
    assert pinned.read_bytes() == PNG
    assert _stored_payload(row)["images"] == [{"src": str(pinned), "label": "shot.png"}]


@pytest.mark.asyncio
async def test_fence_split_across_text_blocks_is_left_unchanged(env: dict[str, Path]) -> None:
    before = env["pad"] / "before.png"
    before.write_bytes(PNG)
    payload = {
        "type": "image_grid",
        "title": "Split",
        "columns": 2,
        "images": [{"src": str(before)}],
    }
    body = json.dumps(payload)
    midpoint = len(body) // 2
    part1 = "Lead.\n\n```lop-ui\n" + body[:midpoint]
    part2 = body[midpoint:] + "\n```\n\nTail."
    message = Message(
        role="assistant", content=[TextContent(text=part1), TextContent(text=part2)]
    )
    message._inline_ui_source_version = 1
    journal = Transcript(env["dir"])
    try:
        await journal.append_messages([message])
        row = next(entry for entry in journal.entries() if entry.id == message.id)
    finally:
        journal.close()

    # Readers project the joined text (a valid grid), but per-block rewrites
    # cannot reproduce that projection: the ORIGINAL blocks are kept (no
    # partial/incorrect stored rewrite) and the fallback links the original.
    assert row.inline_ui_source_version == 1
    assert row.inline_ui_source_blocks == ((0, part1), (1, part2))
    fallback = _fallback_text(row)
    assert "**Split**" in fallback
    assert f"![before.png]({before})" in fallback
    stored_text = "".join(text for _, text in row.inline_ui_source_blocks)
    assert str(env["cfg"] / INLINE_IMAGES_DIRNAME) not in stored_text


@pytest.mark.asyncio
async def test_block_boundary_that_breaks_the_joined_fence_is_not_rewritten(
    env: dict[str, Path],
) -> None:
    before = env["pad"] / "before.png"
    before.write_bytes(PNG)
    part1 = "Lead with no newline"
    part2 = _grid_fence([{"src": str(before)}])
    message = Message(
        role="assistant", content=[TextContent(text=part1), TextContent(text=part2)]
    )
    message._inline_ui_source_version = 1
    journal = Transcript(env["dir"])
    try:
        await journal.append_messages([message])
        row = next(entry for entry in journal.entries() if entry.id == message.id)
    finally:
        journal.close()

    # Joined text is NOT a fence ("...newline```lop-ui"), so block 2 must not
    # be rewritten and the row must not be stamped with an inline-UI sidecar.
    assert row.inline_ui_source_version is None
    assert row.inline_ui_source_blocks == ()
    assert not (env["cfg"] / INLINE_IMAGES_DIRNAME).exists()


@pytest.mark.asyncio
async def test_fence_inside_one_of_two_blocks_still_pins(env: dict[str, Path]) -> None:
    before = env["pad"] / "before.png"
    before.write_bytes(PNG)
    part1 = "Intro prose.\n\n"
    part2 = _grid_fence([{"src": str(before)}])
    message = Message(
        role="assistant", content=[TextContent(text=part1), TextContent(text=part2)]
    )
    message._inline_ui_source_version = 1
    journal = Transcript(env["dir"])
    try:
        await journal.append_messages([message])
        row = next(entry for entry in journal.entries() if entry.id == message.id)
    finally:
        journal.close()

    pinned = _pinned_path(env["cfg"], PNG)
    blocks = row.inline_ui_source_blocks
    assert len(blocks) == 2 and blocks[0] == (0, part1)
    assert blocks[1][0] == 1
    assert json.loads(
        blocks[1][1].split("```lop-ui\n", 1)[1].split("\n```", 1)[0]
    )["images"] == [{"src": str(pinned), "label": "before.png"}]
