"""Path, symlink, suffix, denylist and size policy for `image_grid` bytes."""

from __future__ import annotations

import hashlib
import shutil
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from local_operator.session.media import (
    INLINE_IMAGE_MAX_BYTES,
    INLINE_IMAGE_MISSING,
    INLINE_IMAGE_TOO_LARGE,
    INLINE_IMAGE_TYPES,
    SessionMedia,
    resolve_inline_image,
)
from local_operator.tools.search_guard import SCRATCHPAD_ENV

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


@contextmanager
def _outside_dir() -> Iterator[Path]:
    """A real writable directory that is NOT under any allowed root (or /tmp)."""
    base = Path("/Users/Shared") if sys.platform == "darwin" else Path("/dev/shm")
    if not base.is_dir():
        pytest.skip(f"no non-/tmp writable base for root-policy test: {base}")
    directory = base / f"lop-inline-outside-{uuid.uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    home = tmp_path / "home"
    home.mkdir()
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    session_dir = tmp_path / "sessions" / "s1"
    session_dir.mkdir(parents=True)
    pad = session_dir / "scratchpad"
    pad.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(SCRATCHPAD_ENV, raising=False)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: cfg)
    return {
        "home": home,
        "cfg": cfg,
        "work": work,
        "dir": session_dir,
        "pad": pad,
        "root": tmp_path,
    }


def test_all_nine_raster_suffixes_and_case_insensitive(roots: dict[str, Path]) -> None:
    assert set(INLINE_IMAGE_TYPES) == {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".heic",
        ".heif",
        ".avif",
    }
    assert not {".svg", ".html", ".xml", ".txt", ".mp4"} & set(INLINE_IMAGE_TYPES)
    for suffix, mime in INLINE_IMAGE_TYPES.items():
        path = roots["work"] / f"sample{suffix}"
        payload = PNG + suffix.encode()
        path.write_bytes(payload)
        media = resolve_inline_image(roots["dir"], str(path), cwd=str(roots["work"]))
        assert isinstance(media, SessionMedia)
        assert media.mime == mime
        assert media.data == payload
        assert media.total == len(payload)
        assert media.media_id == hashlib.sha256(payload).hexdigest()
        assert media.read(0, media.total) == payload
    upper = roots["work"] / "UPPER.PNG"
    upper.write_bytes(PNG)
    media = resolve_inline_image(roots["dir"], str(upper), cwd=str(roots["work"]))
    assert isinstance(media, SessionMedia) and media.mime == "image/png"


def test_home_tilde_and_own_scratchpad_allowed(roots: dict[str, Path]) -> None:
    home_pic = roots["home"] / "home pic.png"
    home_pic.write_bytes(PNG)
    media = resolve_inline_image(roots["dir"], "~/home pic.png", cwd="")
    assert isinstance(media, SessionMedia) and media.data == PNG

    pad_pic = roots["pad"] / "step.png"
    pad_pic.write_bytes(PNG)
    media = resolve_inline_image(roots["dir"], str(pad_pic), cwd=str(roots["work"]))
    assert isinstance(media, SessionMedia) and media.data == PNG


def test_tmp_and_tempdir_roots_allowed(roots: dict[str, Path]) -> None:
    import tempfile
    import uuid

    for index, base in enumerate({Path(tempfile.gettempdir()), Path("/tmp"), Path("/var/tmp")}):
        target = base / f"lop-inline-test-{uuid.uuid4().hex[:12]}-{index}.png"
        try:
            target.write_bytes(PNG)
            media = resolve_inline_image(roots["dir"], str(target), cwd="")
            assert isinstance(media, SessionMedia) and media.data == PNG
            assert target.exists()
        finally:
            target.unlink(missing_ok=True)


def test_outside_roots_and_other_session_scratchpad_refused(roots: dict[str, Path]) -> None:
    with _outside_dir() as out_dir:
        # A file outside cwd (work), home (~) and system /tmp is refused regardless of cwd.
        outside = out_dir / "outside.png"
        outside.write_bytes(PNG)
        assert (
            resolve_inline_image(roots["dir"], str(outside), cwd=str(roots["work"]))
            == INLINE_IMAGE_MISSING
        )
        assert resolve_inline_image(roots["dir"], str(outside), cwd="") == INLINE_IMAGE_MISSING

        # A symlink inside cwd pointing outside all allowed roots resolves outside roots.
        escaping = roots["work"] / "escape.png"
        escaping.symlink_to(outside)
        assert (
            resolve_inline_image(roots["dir"], str(escaping), cwd=str(roots["work"]))
            == INLINE_IMAGE_MISSING
        )

    # Another session's scratchpad OUTSIDE every root (not under /tmp here):
    with _outside_dir() as out_dir:
        other_pad = out_dir / "sessions" / "s2" / "scratchpad"
        other_pad.mkdir(parents=True)
        other_pic = other_pad / "other.png"
        other_pic.write_bytes(PNG)
        assert (
            resolve_inline_image(roots["dir"], str(other_pic), cwd=str(roots["work"]))
            == INLINE_IMAGE_MISSING
        )

    # Inside /tmp (an allowed root) but under the session store's config dir or
    # ANOTHER session's scratchpad: refused by the sensitive-path denylist, whose
    # scratchpad carve-out lifts ONLY this session's own scratchpad root.
    other_cfg_pad = roots["cfg"] / "sessions" / "s2" / "scratchpad"
    other_cfg_pad.mkdir(parents=True)
    sibling_pic = other_cfg_pad / "sibling.png"
    sibling_pic.write_bytes(PNG)
    assert (
        resolve_inline_image(roots["dir"], str(sibling_pic), cwd=str(roots["work"]))
        == INLINE_IMAGE_MISSING
    )

    cfg_pic = roots["cfg"] / "store.png"
    cfg_pic.write_bytes(PNG)
    assert (
        resolve_inline_image(roots["dir"], str(cfg_pic), cwd=str(roots["work"]))
        == INLINE_IMAGE_MISSING
    )


def test_symlinks_resolved_before_roots_and_suffix_checks(roots: dict[str, Path]) -> None:
    with _outside_dir() as out_dir:
        outside_target = out_dir / "outside-target.png"
        outside_target.write_bytes(PNG)
        escaping = roots["work"] / "escape2.png"
        escaping.symlink_to(outside_target)
        assert (
            resolve_inline_image(roots["dir"], str(escaping), cwd=str(roots["work"]))
            == INLINE_IMAGE_MISSING
        )

    # Link inside cwd pointing to an allowed ~ target with allowed suffix passes.
    home_target = roots["home"] / "real.png"
    home_target.write_bytes(PNG)
    benign_link = roots["work"] / "alias.png"
    benign_link.symlink_to(home_target)
    media = resolve_inline_image(roots["dir"], str(benign_link), cwd=str(roots["work"]))
    assert isinstance(media, SessionMedia) and media.data == PNG

    # Link named .png targeting .txt is refused on the resolved suffix.
    txt_target = roots["work"] / "notes.txt"
    txt_target.write_bytes(PNG)
    disguised = roots["work"] / "disguised.png"
    disguised.symlink_to(txt_target)
    assert (
        resolve_inline_image(roots["dir"], str(disguised), cwd=str(roots["work"]))
        == INLINE_IMAGE_MISSING
    )

    # Link named .svg targeting .png is refused on the written suffix.
    png_target = roots["work"] / "photo.png"
    png_target.write_bytes(PNG)
    svg_link = roots["work"] / "trick.svg"
    svg_link.symlink_to(png_target)
    assert (
        resolve_inline_image(roots["dir"], str(svg_link), cwd=str(roots["work"]))
        == INLINE_IMAGE_MISSING
    )


@pytest.mark.parametrize(
    "name",
    ["my_token.png", "my_secret.png", ".env", "token-in-pad.png"],
)
def test_denylist_applies_even_under_allowed_roots_and_scratchpad(
    roots: dict[str, Path], name: str
) -> None:
    folder = roots["pad"] if "pad" in name else roots["work"]
    path = folder / name
    path.write_bytes(PNG)
    assert (
        resolve_inline_image(roots["dir"], str(path), cwd=str(roots["work"]))
        == INLINE_IMAGE_MISSING
    )

    ssh_dir = roots["home"] / ".ssh"
    ssh_dir.mkdir(exist_ok=True)
    key_pic = ssh_dir / "id.png"
    key_pic.write_bytes(PNG)
    assert (
        resolve_inline_image(roots["dir"], str(key_pic), cwd=str(roots["work"]))
        == INLINE_IMAGE_MISSING
    )


@pytest.mark.parametrize(
    "src",
    [
        "",
        "   ",
        "relative.png",
        "./shot.png",
        "work/shot.png",
        "//server/share.png",
        "https://example.com/a.png",
        "file:///tmp/a.png",
        "../a.png",
        "/tmp/../etc/a.png",
        "/tmp/a/../b.png",
        "/tmp/<script>.png",
        "/tmp/a>b.png",
        "/tmp/a\nb.png",
        "/tmp/a\tb.png",
        "/tmp/\x00a.png",
        "/tmp/\u200ba.png",  # 0x200b format char inside name
        "\ufeff/tmp/a.png",  # BOM before trim
        "/tmp/\ufeffa.png",  # BOM inside path
        "/tmp/\ue000a.png",  # BMP private use (Co)
        "/tmp/\u202ea.png",  # bidi override
        "/tmp/\u2060a.png",  # word joiner (0x2060..0x206f)
        "/tmp/\ud800.png",  # lone surrogate must refuse without raising
        "/tmp/" + "a" * 1020,  # 1025 UTF-16 units
        "/tmp/" + "🚀" * 520,  # 520 code points but 1040 UTF-16 units
        "/tmp/vector.svg",
        "/tmp/page.html",
        "/tmp/data.xml",
        "/tmp/notes.txt",
        "/tmp/clip.mp4",
        "/tmp/",
    ],
)
def test_grammar_and_suffix_refusals(roots: dict[str, Path], src: str) -> None:
    assert resolve_inline_image(roots["dir"], src, cwd=str(roots["work"])) == INLINE_IMAGE_MISSING


def test_non_string_src_does_not_raise(roots: dict[str, Path]) -> None:
    for value in (None, 123, ["/tmp/a.png"], {"path": "/tmp/a.png"}):
        non_str: Any = value
        assert (
            resolve_inline_image(roots["dir"], non_str, cwd=str(roots["work"]))
            == INLINE_IMAGE_MISSING
        )


def test_missing_zero_byte_directory_and_size_cap(roots: dict[str, Path]) -> None:
    work = roots["work"]
    assert (
        resolve_inline_image(roots["dir"], str(work / "absent.png"), cwd=str(work))
        == INLINE_IMAGE_MISSING
    )

    empty = work / "empty.png"
    empty.write_bytes(b"")
    assert resolve_inline_image(roots["dir"], str(empty), cwd=str(work)) == INLINE_IMAGE_MISSING

    directory = work / "folder.png"
    directory.mkdir()
    assert resolve_inline_image(roots["dir"], str(directory), cwd=str(work)) == INLINE_IMAGE_MISSING

    oversized = work / "huge.png"
    with oversized.open("wb") as handle:
        handle.truncate(INLINE_IMAGE_MAX_BYTES + 1)
    assert (
        resolve_inline_image(roots["dir"], str(oversized), cwd=str(work)) == INLINE_IMAGE_TOO_LARGE
    )

    exact = work / "exact.png"
    with exact.open("wb") as handle:
        handle.truncate(INLINE_IMAGE_MAX_BYTES)
    media = resolve_inline_image(roots["dir"], str(exact), cwd=str(work))
    assert isinstance(media, SessionMedia) and media.total == INLINE_IMAGE_MAX_BYTES


def test_overwrite_returns_fresh_bytes_without_memo_staleness(roots: dict[str, Path]) -> None:
    path = roots["work"] / "after.png"
    path.write_bytes(PNG + b"v1")
    first = resolve_inline_image(roots["dir"], str(path), cwd=str(roots["work"]))
    assert isinstance(first, SessionMedia)
    second_bytes = PNG + b"v2-longer"
    path.write_bytes(second_bytes)
    second = resolve_inline_image(roots["dir"], str(path), cwd=str(roots["work"]))
    assert isinstance(second, SessionMedia)
    assert second.data == second_bytes and second.media_id != first.media_id


def _pinned_file(cfg: Path, data: bytes, suffix: str = ".png") -> Path:
    store = cfg / "inline-images"
    store.mkdir(parents=True, exist_ok=True)
    path = store / f"{hashlib.sha256(data).hexdigest()[:32]}{suffix}"
    path.write_bytes(data)
    return path


def test_pinned_store_accepts_digest_verified_file(roots: dict[str, Path]) -> None:
    pinned = _pinned_file(roots["cfg"], PNG)
    media = resolve_inline_image(roots["dir"], str(pinned), cwd=str(roots["work"]))
    assert isinstance(media, SessionMedia)
    assert media.data == PNG
    assert media.mime == "image/png"
    assert media.media_id == hashlib.sha256(PNG).hexdigest()
    # The pinned store is its own root even with no live cwd.
    again = resolve_inline_image(roots["dir"], str(pinned), cwd="")
    assert isinstance(again, SessionMedia) and again.data == PNG


def test_pinned_store_refuses_wrong_digest_name(roots: dict[str, Path]) -> None:
    work = str(roots["work"])
    pinned = _pinned_file(roots["cfg"], PNG)
    # Right shape, wrong digest prefix.
    wrong = pinned.with_name("0" * 32 + ".png")
    wrong.write_bytes(PNG)
    assert resolve_inline_image(roots["dir"], str(wrong), cwd=work) == INLINE_IMAGE_MISSING
    # Right digest name, different bytes (a tampered/overwritten store file).
    pinned.write_bytes(PNG + b"changed")
    assert resolve_inline_image(roots["dir"], str(pinned), cwd=work) == INLINE_IMAGE_MISSING


def test_pinned_store_refuses_non_digest_names_subdirs_and_other_config_files(
    roots: dict[str, Path],
) -> None:
    work = str(roots["work"])
    store = roots["cfg"] / "inline-images"
    store.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(PNG).hexdigest()[:32]
    for name in ("before.png", digest[:31] + ".png", digest.upper() + ".png", digest + ".tar.gz"):
        plain = store / name
        plain.write_bytes(PNG)
        assert resolve_inline_image(roots["dir"], str(plain), cwd=work) == INLINE_IMAGE_MISSING

    nested = store / "sub"
    nested.mkdir()
    nested_pin = nested / f"{digest}.png"
    nested_pin.write_bytes(PNG)
    assert resolve_inline_image(roots["dir"], str(nested_pin), cwd=work) == INLINE_IMAGE_MISSING

    # Unrelated config-dir files keep the existing denylist refusal, even with
    # a raster suffix and content whose digest matches its own name.
    secrets = roots["cfg"] / "secrets"
    secrets.mkdir()
    secret_pin = secrets / f"{digest}.png"
    secret_pin.write_bytes(PNG)
    assert resolve_inline_image(roots["dir"], str(secret_pin), cwd=work) == INLINE_IMAGE_MISSING
    cfg_pic = roots["cfg"] / "store.png"
    cfg_pic.write_bytes(PNG)
    assert resolve_inline_image(roots["dir"], str(cfg_pic), cwd=work) == INLINE_IMAGE_MISSING


def test_pinned_store_refuses_symlinks_and_wrong_suffix(roots: dict[str, Path]) -> None:
    work = str(roots["work"])
    pinned = _pinned_file(roots["cfg"], PNG)
    # A symlink in an allowed root pointing into the store must not borrow its
    # acceptance: the literal written path is judged by the normal policy.
    alias = roots["work"] / "alias.png"
    alias.symlink_to(pinned)
    assert resolve_inline_image(roots["dir"], str(alias), cwd=work) == INLINE_IMAGE_MISSING
    # A symlink planted INSIDE the store is refused too.
    inside = pinned.with_name(hashlib.sha256(PNG + b"x").hexdigest()[:32] + ".png")
    inside.symlink_to(pinned)
    assert resolve_inline_image(roots["dir"], str(inside), cwd=work) == INLINE_IMAGE_MISSING
    # Only raster suffixes in INLINE_IMAGE_TYPES pass; the suffix allowlist and
    # denylist are unchanged for everything else.
    for suffix in (".txt", ".svg", ".html"):
        wrong_ext = pinned.with_name(pinned.stem + suffix)
        wrong_ext.write_bytes(PNG)
        assert resolve_inline_image(roots["dir"], str(wrong_ext), cwd=work) == INLINE_IMAGE_MISSING


def test_pinned_store_respects_size_cap(
    roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    data = PNG + b"x" * 64
    pinned = _pinned_file(roots["cfg"], data)
    monkeypatch.setattr("local_operator.session.media.INLINE_IMAGE_MAX_BYTES", 32)
    assert (
        resolve_inline_image(roots["dir"], str(pinned), cwd=str(roots["work"]))
        == INLINE_IMAGE_TOO_LARGE
    )
