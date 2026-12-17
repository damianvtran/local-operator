"""Comprehensive tests for tiered attachment lifecycle, fail-closed GC & project attachments."""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image
from starlette.testclient import TestClient

from local_operator.harness.types import ImageContent, Message
from local_operator.projects import (
    ProjectEdit,
    ProjectRegistry,
    read_project_attachment,
    sweep_project_attachments,
)
from local_operator.session import attachment_gc
from local_operator.session.attachments import ATTACHMENTS_DIRNAME, AttachmentStore
from local_operator.session.compression import zstd_decoder
from local_operator.session.media import session_media, supplement_digest_media
from local_operator.session.transcript import Transcript

NOW = 1_800_000_000.0
HOUR = 3600.0
DAY = 86400.0


def _make_compressible_png(width: int = 2400, height: int = 1800, *, rgba: bool = False) -> bytes:
    """Create a realistic >128 KiB smooth photographic-style PNG that WebP shrinks >5x."""
    mode = "RGBA" if rgba else "RGB"
    img = Image.new(mode, (width, height))
    # Smooth photographic bilinear gradient with gentle low-frequency noise so
    # PNG (lossless deflate) stays >200 KiB while lossy WebP (DCT/VP8) drops >5x.
    pixels = bytearray(width * height * (4 if rgba else 3))
    stride = 4 if rgba else 3
    for y in range(height):
        row_off = y * width * stride
        gy = (y * 255) // max(1, height - 1)
        for x in range(width):
            off = row_off + x * stride
            gx = (x * 255) // max(1, width - 1)
            # Small deterministic dither defeats PNG RLE/Paeth without hurting WebP DCT.
            dither = ((x * 37 + y * 53 + (x ^ y) * 11) >> 4) & 7
            pixels[off] = min(255, gx + dither)
            pixels[off + 1] = min(255, gy + dither)
            pixels[off + 2] = min(255, ((gx + gy) >> 1) + dither)
            if rgba:
                pixels[off + 3] = 220 if (y < height // 2) else 255
    img.frombytes(bytes(pixels))
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    raw = buf.getvalue()
    assert len(raw) > 128 * 1024, f"fixture PNG unexpectedly small: {len(raw)}"
    return raw


def _set_mtime(path: Path, ts: float) -> None:
    os.utime(path, (ts, ts))


def _age_blob(store: AttachmentStore, digest: str, ts: float) -> None:
    """Stamp mtime on every on-disk file for ``digest``."""
    for p in (
        store._flat_content_path(digest),
        store._flat_meta_path(digest),
        store._flat_peaks_path(digest),
        store.root / f"{digest}.txt",
        store._sharded_content_path(digest),
        store._sharded_meta_path(digest),
        store._sharded_peaks_path(digest),
        store.root / digest[:2] / f"{digest}.txt",
    ):
        if p.exists():
            _set_mtime(p, ts)


def _write_session(
    root: Path,
    sid: str,
    digests: list[str],
    *,
    activity_ts: float,
    codec: str | None = None,
    row_style: str = "image",
) -> Path:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, d in enumerate(digests):
        if row_style == "artifact":
            row: dict[str, Any] = {
                "id": f"m-{idx}",
                "ts": activity_ts,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "tool",
                    "content": [{"type": "text", "text": "pruned"}],
                    "provider_payload": {
                        "details": {"artifacts": [{"digest": d, "kind": "image"}]}
                    },
                },
            }
        elif row_style == "supplement":
            row = {
                "id": f"s-{idx}",
                "ts": activity_ts,
                "type": "custom",
                "payload": {
                    "custom_type": "supplement_v1",
                    "details": {
                        "job": "abcdef012345",
                        "version": 1,
                        "state": "ready",
                        "component": {"attachment": d},
                    },
                },
            }
        else:
            row = {
                "id": f"m-{idx}",
                "ts": activity_ts,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see attached"},
                        {"type": "image", "attachment": d, "mime_type": "image/png"},
                    ],
                },
            }
        lines.append(json.dumps(row, separators=(",", ":")))
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    if codec == "zstd":
        zmod = zstd_decoder()
        assert zmod is not None
        target = sdir / "transcript.jsonl.zst"
        target.write_bytes(bytes(zmod.compress(raw, level=3)))
    elif codec == "gzip":
        target = sdir / "transcript.jsonl.gz"
        target.write_bytes(gzip.compress(raw))
    else:
        target = sdir / "transcript.jsonl"
        target.write_bytes(raw)
    _set_mtime(target, activity_ts)
    return sdir


def _seed_library_db(
    root: Path,
    *,
    idx_digests: Sequence[str] = (),
    meta_digests: Sequence[str] = (),
) -> Path:
    db_path = root / "library" / "library.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS idx_assets(asset_id TEXT PRIMARY KEY, digest TEXT)"
        )
        conn.execute("CREATE TABLE IF NOT EXISTS assets(asset_id TEXT PRIMARY KEY, key TEXT)")
        for idx, d in enumerate(idx_digests):
            conn.execute(
                "INSERT INTO idx_assets(asset_id, digest) VALUES (?, ?)",
                (f"la_i{idx:015d}", d),
            )
        for idx, d in enumerate(meta_digests):
            conn.execute(
                "INSERT INTO assets(asset_id, key) VALUES (?, ?)",
                (f"la_m{idx:015d}", f"a:{d}"),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path


# ---------------------------------------------------------------------------
# Tier 0: All-Root Orphan GC & Fail-Closed Guards
# ---------------------------------------------------------------------------


def test_tier0_orphan_gc_flat_sharded_grace_and_unlink_order(tmp_path: Path, monkeypatch):
    """Tier 0 deletes >24h unreferenced flat/sharded blobs (.json first), keeping <24h ones."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    # Flat old orphan with peaks & extracted .txt
    ref_old = store.put_bytes(b"old-orphan-flat" * 100, "application/octet-stream")
    assert ref_old is not None
    (store.root / f"{ref_old.digest}.peaks.json").write_text('{"version":1,"bars":1,"peaks":[0.5]}')
    (store.root / f"{ref_old.digest}.txt").write_text("extracted text")
    _age_blob(store, ref_old.digest, NOW - 25 * HOUR)

    # Sharded old orphan
    monkeypatch.setenv("LOP_SHARD_ATTACHMENTS", "1")
    ref_shard = store.put_bytes(b"old-orphan-shard" * 100, "application/octet-stream")
    assert ref_shard is not None
    _age_blob(store, ref_shard.digest, NOW - 26 * HOUR)
    monkeypatch.delenv("LOP_SHARD_ATTACHMENTS", raising=False)

    # Young orphan (<24h): .bin is old, .json is fresh -> BOTH mtimes checked, must survive!
    ref_fresh_meta = store.put_bytes(b"fresh-meta-orphan" * 100, "application/octet-stream")
    assert ref_fresh_meta is not None
    _set_mtime(store._flat_content_path(ref_fresh_meta.digest), NOW - 48 * HOUR)
    _set_mtime(store._flat_meta_path(ref_fresh_meta.digest), NOW - 2 * HOUR)

    # Track unlink order to verify .json is unlinked BEFORE .bin.
    unlinked: list[str] = []
    real_unlink = attachment_gc._unlink_regular_within

    def spy_unlink(path: Path, allowed_root: Path) -> bool:
        unlinked.append(path.name)
        return real_unlink(path, allowed_root)

    monkeypatch.setattr(attachment_gc, "_unlink_regular_within", spy_unlink)

    res = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res.aborted_reason == ""
    assert res.orphans_deleted == 2
    assert not store.has(ref_old.digest)
    assert not (store.root / f"{ref_old.digest}.bin").exists()
    assert not (store.root / f"{ref_old.digest}.peaks.json").exists()
    assert not (store.root / f"{ref_old.digest}.txt").exists()
    assert not store.has(ref_shard.digest)
    # Fresh sidecar survived grace check.
    assert store.has(ref_fresh_meta.digest)
    # .json unlinked strictly before .bin for both deleted blobs.
    assert unlinked.index(f"{ref_old.digest}.json") < unlinked.index(f"{ref_old.digest}.bin")
    assert unlinked.index(f"{ref_shard.digest}.json") < unlinked.index(f"{ref_shard.digest}.bin")


def test_tier0_protects_all_live_reference_roots_without_cache_materialization(tmp_path: Path):
    """Every root protects its digest, and archived transcripts never materialize cache."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    refs = {}
    for key in (
        "plain",
        "zst",
        "gz",
        "artifact",
        "asks",
        "inbox",
        "spooled",
        "lib_idx",
        "lib_meta",
        "project",
        "agent",
        "orphan",
    ):
        r = store.put_bytes(f"payload-{key}-".encode() * 64, "application/octet-stream")
        assert r is not None
        _age_blob(store, r.digest, NOW - 48 * HOUR)
        refs[key] = r.digest

    # 1. Plain, .zst, .gz, and pruned details.artifacts transcripts
    _write_session(root, "aaaa11111111", [refs["plain"]], activity_ts=NOW - 5 * DAY)
    _write_session(root, "aaaa22222222", [refs["zst"]], activity_ts=NOW - 5 * DAY, codec="zstd")
    _write_session(root, "aaaa33333333", [refs["gz"]], activity_ts=NOW - 5 * DAY, codec="gzip")
    _write_session(
        root, "aaaa44444444", [refs["artifact"]], activity_ts=NOW - 5 * DAY, row_style="artifact"
    )

    # 2. asks.jsonl and inbox.jsonl
    s_aux = _write_session(root, "aaaa55555555", [], activity_ts=NOW - 5 * DAY)
    (s_aux / "asks.jsonl").write_text(
        json.dumps({"event": "answered", "attachments": {"q1": [{"attachment": refs["asks"]}]}})
        + "\n",
        encoding="utf-8",
    )
    (s_aux / "inbox.jsonl").write_text(
        json.dumps({"source": "user", "image_refs": [{"digest": refs["inbox"]}]}) + "\n",
        encoding="utf-8",
    )

    # 3. wakes/spooled/*.json
    spooled_dir = root / "wakes" / "spooled"
    spooled_dir.mkdir(parents=True, exist_ok=True)
    (spooled_dir / "aaaa66666666.json").write_text(
        json.dumps({"digest": refs["spooled"]}), encoding="utf-8"
    )

    # 4. library/library.sqlite3 (both idx_assets and authoritative assets tables)
    _seed_library_db(root, idx_digests=[refs["lib_idx"]], meta_digests=[refs["lib_meta"]])

    # 5. projects/*.json and agents/*/transcript.jsonl
    proj_dir = root / "projects"
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "proj1.json").write_text(
        json.dumps({"id": "proj1", "status": "done", "note": {"digest": refs["project"]}}),
        encoding="utf-8",
    )
    agent_dir = root / "agents" / "agent1"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "transcript.jsonl").write_text(
        json.dumps({"attachment": refs["agent"]}) + "\n", encoding="utf-8"
    )

    res = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res.aborted_reason == ""
    assert res.orphans_deleted == 1
    assert not store.has(refs["orphan"])
    for key, digest in refs.items():
        if key != "orphan":
            assert store.has(digest), f"root {key} must protect its attachment"
    # Streaming via _open_archive_reader must NEVER materialize cache/decompressed/.
    assert not (root / "cache" / "decompressed").exists()


@pytest.mark.parametrize(
    "broken_root",
    ["corrupt_zst", "corrupt_library", "unreadable_asks", "corrupt_project", "corrupt_holds"],
)
def test_tier0_and_tier2_fail_closed_on_any_unreadable_root(tmp_path: Path, broken_root: str):
    """Any unreadable root aborts Tier 0 & Tier 2 cleanly with ZERO deletions."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    orphan = store.put_bytes(b"would-be-orphan" * 100, "application/octet-stream")
    expired = store.put_bytes(b"would-be-expired" * 100, "application/octet-stream")
    assert orphan is not None and expired is not None
    _age_blob(store, orphan.digest, NOW - 40 * DAY)
    _age_blob(store, expired.digest, NOW - 40 * DAY)
    sdir = _write_session(root, "bbbb11111111", [expired.digest], activity_ts=NOW - 40 * DAY)

    chmod_restore: Path | None = None
    if broken_root == "corrupt_zst":
        bad = root / "sessions" / "bbbb22222222"
        bad.mkdir(parents=True)
        (bad / "transcript.jsonl.zst").write_bytes(b"not-valid-zstd-frame-bytes")
    elif broken_root == "corrupt_library":
        lib_dir = root / "library"
        lib_dir.mkdir(parents=True)
        (lib_dir / "library.sqlite3").write_bytes(b"corrupt-not-sqlite")
    elif broken_root == "unreadable_asks":
        asks_path = sdir / "asks.jsonl"
        asks_path.write_text('{"event":"asked"}\n', encoding="utf-8")
        asks_path.chmod(0o000)
        chmod_restore = asks_path
    elif broken_root == "corrupt_project":
        pdir = root / "projects"
        pdir.mkdir(parents=True)
        (pdir / "broken.json").write_text("{corrupt json", encoding="utf-8")
    elif broken_root == "corrupt_holds":
        (root / "sessions" / ".session-holds.json").write_text("{broken holds", encoding="utf-8")

    try:
        res = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
        assert res.aborted_reason.startswith("scan:")
        assert res.orphans_deleted == 0
        assert res.expired_deleted == 0
        assert store.has(orphan.digest)
        assert store.has(expired.digest)
    finally:
        if chmod_restore is not None:
            chmod_restore.chmod(0o600)


# ---------------------------------------------------------------------------
# Tier 1: Lossless Zstd & Lossy WebP + Direct Reader / HTTP Serving Proof
# ---------------------------------------------------------------------------


def test_tier1_lossless_zstd_roundtrip_and_readers(tmp_path: Path):
    """Compressible text/HTML/JSON >8 KiB & >24h compresses losslessly and reads seamlessly."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    html_raw = (
        "<!doctype html><html><body>" + ("<p>Repeated report line.</p>\n" * 600) + "</body></html>"
    ).encode("utf-8")
    small_raw = b'{"small": true}' * 10  # < 8 KiB
    young_raw = ("young text " * 2000).encode("utf-8")
    incomp_raw = os.urandom(16 * 1024)  # random -> >=80% ratio

    r_html = store.put_bytes(html_raw, "text/html")
    r_small = store.put_bytes(small_raw, "application/json")
    r_young = store.put_bytes(young_raw, "text/plain")
    r_incomp = store.put_bytes(incomp_raw, "text/plain")
    assert r_html and r_small and r_young and r_incomp

    orig_ts = NOW - 48 * HOUR
    _age_blob(store, r_html.digest, orig_ts)
    _age_blob(store, r_small.digest, orig_ts)
    _age_blob(store, r_young.digest, NOW - 2 * HOUR)
    _age_blob(store, r_incomp.digest, orig_ts)

    sid = "cccc11111111"
    _write_session(
        root,
        sid,
        [r_html.digest, r_small.digest, r_young.digest, r_incomp.digest],
        activity_ts=NOW - 2 * DAY,
        row_style="supplement",
    )

    res = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res.aborted_reason == ""
    assert res.lossless_compressed == 1
    assert res.compression_bytes_freed > 0

    desc = store.describe_blob(r_html.digest)
    assert desc is not None
    assert desc.encoding == "zstd"
    assert desc.tier == "lossless"
    assert desc.size_bytes < int(len(html_raw) * 0.80)
    assert desc.original_bytes == len(html_raw)
    assert desc.original_mime_type == "text/html"
    assert len(desc.expected_disk_sha256) == 64
    assert int(desc.path.stat().st_mtime) == int(orig_ts)

    # Uneligible blobs stay raw.
    assert store.describe_blob(r_small.digest).encoding == "raw"  # type: ignore[union-attr]
    assert store.describe_blob(r_young.digest).encoding == "raw"  # type: ignore[union-attr]
    assert store.describe_blob(r_incomp.digest).encoding == "raw"  # type: ignore[union-attr]

    # Transparent decode via AttachmentStore + media.supplement_digest_media + library.previews
    assert store.get_bytes(r_html.digest) == (html_raw, "text/html")
    media = supplement_digest_media(root, sid, r_html.digest, "document")
    assert not isinstance(media, str)
    assert media.mime == "text/html"
    assert media.read(0, media.total) == html_raw

    from local_operator.library.previews import extract_preview

    preview = extract_preview(desc.path, "html", "report.html", config_dir=root, allow_heavy=False)
    assert preview is not None and preview.snippet and "Repeated report line" in preview.snippet


def test_tier1_lossy_webp_session_vs_library_profiles_and_http_serving(tmp_path: Path, monkeypatch):
    """Session-only images get q75/1600px (>7d, idle>24h); Library/open get q80/2048px (>14d)."""
    root = tmp_path / "cfg"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    png_session = _make_compressible_png(2400, 1800, rgba=True)
    png_active = _make_compressible_png(2400, 1790, rgba=False)
    png_library = _make_compressible_png(2400, 1780, rgba=False)
    png_open_proj = _make_compressible_png(2400, 1770, rgba=False)

    r_sess = store.put_bytes(png_session, "image/png")
    r_act = store.put_bytes(png_active, "image/png")
    r_lib = store.put_bytes(png_library, "image/png")
    r_proj = store.put_bytes(png_open_proj, "image/png")
    assert r_sess and r_act and r_lib and r_proj

    # Age: session & active & library at 10d (>7d, <14d); open_proj at 16d (>14d)
    _age_blob(store, r_sess.digest, NOW - 10 * DAY)
    _age_blob(store, r_act.digest, NOW - 10 * DAY)
    _age_blob(store, r_lib.digest, NOW - 10 * DAY)
    _age_blob(store, r_proj.digest, NOW - 16 * DAY)

    sid_idle = "dddd11111111"
    sid_active = "dddd22222222"
    sid_proj = "dddd33333333"
    _write_session(root, sid_idle, [r_sess.digest, r_lib.digest], activity_ts=NOW - 3 * DAY)
    _write_session(root, sid_active, [r_act.digest], activity_ts=NOW - 2 * HOUR)
    _write_session(root, sid_proj, [r_proj.digest], activity_ts=NOW - 3 * DAY)

    _seed_library_db(root, idx_digests=[r_lib.digest])
    proj_dir = root / "projects"
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "open1.json").write_text(
        json.dumps({"id": "open1", "status": "active", "sessions": [sid_proj]}),
        encoding="utf-8",
    )

    # First pass: r_sess (10d, idle>24h -> 1600px q75) and r_proj (16d open project -> 2048px q80)
    # transcode; r_act (session active 2h ago) and r_lib (only 10d < 14d Library gate) stay PNG!
    res1 = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res1.aborted_reason == ""
    assert res1.lossy_compressed == 2

    desc_sess = store.describe_blob(r_sess.digest)
    assert desc_sess is not None
    assert desc_sess.tier == "lossy"
    assert desc_sess.mime_type == "image/webp"
    assert desc_sess.encoding == "raw"
    assert desc_sess.original_mime_type == "image/png"
    assert desc_sess.original_bytes == len(png_session)
    with Image.open(desc_sess.path) as im:
        assert im.format == "WEBP"
        assert max(im.width, im.height) <= 1600
        assert im.mode == "RGBA"  # alpha preserved!

    desc_proj = store.describe_blob(r_proj.digest)
    assert desc_proj is not None and desc_proj.tier == "lossy"
    with Image.open(desc_proj.path) as im:
        assert im.format == "WEBP"
        assert 1600 < max(im.width, im.height) <= 2048  # Library/open-project 2048px profile!

    assert store.describe_blob(r_act.digest).tier == "raw"  # type: ignore[union-attr]
    assert store.describe_blob(r_lib.digest).tier == "raw"  # type: ignore[union-attr]

    # Age library image past 14d -> now transcodes under 2048px q80 profile.
    _age_blob(store, r_lib.digest, NOW - 16 * DAY)
    res2 = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res2.lossy_compressed == 1
    desc_lib = store.describe_blob(r_lib.digest)
    assert desc_lib is not None and desc_lib.tier == "lossy" and desc_lib.mime_type == "image/webp"
    with Image.open(desc_lib.path) as im:
        assert 1600 < max(im.width, im.height) <= 2048

    # Verify session_media serves dynamic image/webp MIME (overriding stale transcript image/png)
    # and streams from disk verifying expected_disk_sha256.
    media = session_media(root, sid_idle, "m-0", 0, "image")
    assert media is not None
    assert media.mime == "image/webp"
    assert media.path == desc_sess.path
    webp_bytes = media.read(0, media.total)
    assert webp_bytes[:4] == b"RIFF" and webp_bytes[8:12] == b"WEBP"
    assert media.media_id == desc_sess.expected_disk_sha256

    # Verify mobile HTTP serving emits image/webp, ETag, Cache-Control must-revalidate, and 304!
    from local_operator.mobile.daemon import MobileDaemon, build_app

    monkeypatch.setattr("local_operator.paths.config_dir", lambda: root)
    daemon = MobileDaemon(port=0, password="pw123")
    client = TestClient(build_app(daemon), follow_redirects=False)
    assert client.post("/login", data={"password": "pw123"}).status_code == 303

    img_resp = client.get(f"/api/sessions/{sid_idle}/image", params={"entry": "m-0", "i": "0"})
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/webp"
    assert img_resp.headers["cache-control"] == "private, max-age=86400, must-revalidate"
    assert img_resp.headers["etag"] == f'"{hashlib.sha256(webp_bytes).hexdigest()}"'
    assert img_resp.content == webp_bytes

    not_mod = client.get(
        f"/api/sessions/{sid_idle}/image",
        params={"entry": "m-0", "i": "0"},
        headers={"If-None-Match": img_resp.headers["etag"]},
    )
    assert not_mod.status_code == 304

    # Corrupting one byte on disk makes BOTH AttachmentStore and session_media reject it cleanly.
    desc_sess.path.write_bytes(webp_bytes[:-1] + bytes([webp_bytes[-1] ^ 0xFF]))
    assert store.get_bytes(r_sess.digest) is None
    assert session_media(root, sid_idle, "m-0", 0, "image") is None


@pytest.mark.asyncio
async def test_desktop_library_serves_lossy_webp_and_lossless_zstd_transparently(
    tmp_path: Path, monkeypatch
):
    """Desktop Library ``/content`` serves dynamic WebP + ETag and decodes zstd text blobs."""
    from local_operator.config import ConfigManager
    from local_operator.library import identity
    from local_operator.library.store import LibraryStore
    from local_operator.server.routes import desktop_library

    root = tmp_path / "cfg"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "test-desktop-token")
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    png_raw = _make_compressible_png(2200, 1600)
    html_raw = ("<html><body>" + "<p>Library doc content</p>\n" * 500 + "</body></html>").encode(
        "utf-8"
    )
    r_png = store.put_bytes(png_raw, "image/png")
    r_html = store.put_bytes(html_raw, "text/html")
    assert r_png and r_html
    _age_blob(store, r_png.digest, NOW - 20 * DAY)
    _age_blob(store, r_html.digest, NOW - 5 * DAY)

    # Seed real LibraryStore rows pointing at both digests (indexed as original MIME).
    lib_store = LibraryStore(root)
    img_key = identity.digest_key(r_png.digest)
    img_id = identity.asset_id(img_key)
    doc_key = identity.digest_key(r_html.digest)
    doc_id = identity.asset_id(doc_key)
    with lib_store.write() as conn:
        conn.execute(
            "INSERT INTO idx_assets(asset_id, key, digest, derived_name, effective_name, "
            "category, kind, content_type, origin, origin_group, indexed_at) "
            "VALUES (?, ?, ?, 'shot.png', 'shot.png', 'image', 'image', 'image/png', "
            "'generated', 'generated', ?)",
            (img_id, img_key, r_png.digest, NOW - 20 * DAY),
        )
        conn.execute(
            "INSERT INTO idx_assets(asset_id, key, digest, derived_name, effective_name, "
            "category, kind, content_type, origin, origin_group, indexed_at) "
            "VALUES (?, ?, ?, 'doc.html', 'doc.html', 'document', 'html', 'text/html', "
            "'generated', 'generated', ?)",
            (doc_id, doc_key, r_html.digest, NOW - 5 * DAY),
        )

    res = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res.lossy_compressed == 1
    assert res.lossless_compressed == 1

    app = FastAPI()
    app.state.config_manager = ConfigManager(root)
    app.include_router(desktop_library.router)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://localhost",
        headers={"Authorization": "Bearer test-desktop-token"},
    ) as client:
        # WebP image: dynamic Content-Type image/webp + ETag + must-revalidate + 304
        r1 = await client.get(f"/v1/desktop/library/assets/{img_id}/content")
        assert r1.status_code == 200
        assert r1.headers["content-type"] == "image/webp"
        assert r1.headers["cache-control"] == "private, max-age=86400, must-revalidate"
        assert r1.headers["etag"].startswith('"')
        assert r1.content[:4] == b"RIFF" and r1.content[8:12] == b"WEBP"

        r1_304 = await client.get(
            f"/v1/desktop/library/assets/{img_id}/content",
            headers={"If-None-Match": r1.headers["etag"]},
        )
        assert r1_304.status_code == 304

        # Zstd HTML document: decoded transparently + Range 206 support
        r2 = await client.get(f"/v1/desktop/library/assets/{doc_id}/content")
        assert r2.status_code == 200
        assert r2.headers["content-type"].startswith("text/html")
        assert r2.content == html_raw

        r2_range = await client.get(
            f"/v1/desktop/library/assets/{doc_id}/content", headers={"Range": "bytes=0-11"}
        )
        assert r2_range.status_code == 206
        assert r2_range.content == html_raw[:12]


# ---------------------------------------------------------------------------
# Tier 2: Inactive-Only Expiration & Protection Vetoes
# ---------------------------------------------------------------------------


def test_tier2_expires_inactive_unprotected_only_and_honors_all_vetoes(tmp_path: Path):
    """Tier 2 expires >30d blobs ONLY on unprotected sessions idle >30d; every veto holds."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    def make_old(tag: str) -> str:
        ref = store.put_bytes(f"tier2-{tag}-".encode() * 120, "application/octet-stream")
        assert ref is not None
        _age_blob(store, ref.digest, NOW - 35 * DAY)
        return ref.digest

    d_expire = make_old("expire")
    d_library = make_old("library")
    d_open_proj = make_old("open-proj")
    d_wake = make_old("wake")
    d_monitor = make_old("monitor")
    d_held = make_old("held")
    d_pinned = make_old("pinned")
    d_aida = make_old("aida")
    d_librarian = make_old("librarian")
    d_inbox = make_old("inbox")
    d_open_ask = make_old("open-ask")
    d_shared_recent = make_old("shared-recent")

    # Eligible inactive unprotected session (>30d idle)
    s_dead = _write_session(root, "eeee00000001", [d_expire], activity_ts=NOW - 35 * DAY)

    # Veto 1: Library
    _write_session(root, "eeee00000002", [d_library], activity_ts=NOW - 35 * DAY)
    _seed_library_db(root, idx_digests=[d_library])

    # Veto 2: Open project
    _write_session(root, "eeee00000003", [d_open_proj], activity_ts=NOW - 35 * DAY)
    (root / "projects").mkdir(parents=True, exist_ok=True)
    (root / "projects" / "p_open.json").write_text(
        json.dumps({"id": "p_open", "status": "active", "sessions": ["eeee00000003"]}),
        encoding="utf-8",
    )

    # Veto 3: Armed wake
    _write_session(root, "eeee00000004", [d_wake], activity_ts=NOW - 35 * DAY)
    (root / "wakes").mkdir(parents=True, exist_ok=True)
    (root / "wakes" / "eeee00000004.json").write_text(
        json.dumps({"session_id": "eeee00000004", "schedules": [{"id": "w1"}]}), encoding="utf-8"
    )

    # Veto 4: Armed monitor
    _write_session(root, "eeee00000005", [d_monitor], activity_ts=NOW - 35 * DAY)
    (root / "monitors").mkdir(parents=True, exist_ok=True)
    (root / "monitors" / "eeee00000005.json").write_text(
        json.dumps({"session_id": "eeee00000005", "monitors": [{"id": "mon1"}]}), encoding="utf-8"
    )

    # Veto 5: Operator hold (written via real cleanup.set_hold)
    from local_operator.session.cleanup import set_hold

    _write_session(root, "eeee00000006", [d_held], activity_ts=NOW - 35 * DAY)
    assert set_hold(
        root / "sessions", "eeee00000006", reason="evidence", by="test", kind="evidence"
    )

    # Veto 6: Pinned session (bare JSON array per sidebar_pins.py contract)
    _write_session(root, "eeee00000007", [d_pinned], activity_ts=NOW - 35 * DAY)
    (root / "sidebar-pins.json").write_text(json.dumps(["eeee00000007"]), encoding="utf-8")

    # Veto 7: Aida & Librarian
    _write_session(root, "eeee00000008", [d_aida], activity_ts=NOW - 35 * DAY)
    (root / "aida").mkdir(parents=True, exist_ok=True)
    (root / "aida" / "state.json").write_text(
        json.dumps({"session_id": "eeee00000008"}), encoding="utf-8"
    )
    _write_session(root, "eeee00000009", [d_librarian], activity_ts=NOW - 35 * DAY)
    (root / "librarian").mkdir(parents=True, exist_ok=True)
    (root / "librarian" / "state.json").write_text(
        json.dumps({"session_id": "eeee00000009"}), encoding="utf-8"
    )

    # Veto 8: Unread inbox
    s_inb = _write_session(root, "eeee00000010", [d_inbox], activity_ts=NOW - 35 * DAY)
    (s_inb / "inbox.jsonl").write_text('{"text":"unread"}\n', encoding="utf-8")

    # Veto 9: Open ask (real asks.store ``queued`` event schema)
    s_ask = _write_session(root, "eeee00000011", [d_open_ask], activity_ts=NOW - 35 * DAY)
    (s_ask / "asks.jsonl").write_text(
        json.dumps(
            {
                "kind": "queued",
                "ask_id": "ask1",
                "at": int((NOW - 35 * DAY) * 1000),
                "expires_at": int((NOW + 7 * DAY) * 1000),
                "questions": [{"id": "q1", "text": "ok?"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Veto 10: Shared between an idle >30d session AND a recently active session (5d ago)
    _write_session(root, "eeee00000012", [d_shared_recent], activity_ts=NOW - 35 * DAY)
    _write_session(root, "eeee00000013", [d_shared_recent], activity_ts=NOW - 5 * DAY)

    res = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res.aborted_reason == ""
    assert res.expired_deleted == 1
    assert not store.has(d_expire)

    for label, digest in (
        ("library", d_library),
        ("open_proj", d_open_proj),
        ("wake", d_wake),
        ("monitor", d_monitor),
        ("held", d_held),
        ("pinned", d_pinned),
        ("aida", d_aida),
        ("librarian", d_librarian),
        ("inbox", d_inbox),
        ("open_ask", d_open_ask),
        ("shared_recent", d_shared_recent),
    ):
        assert store.has(digest), f"Tier 2 must veto expiration for {label}"

    # Verify expired digest replays cleanly as an unavailable placeholder, never crashing!
    transcript = Transcript(s_dead)
    transcript._attachments = store
    history = transcript.build_llm_history()
    msgs = [m for m in history if isinstance(m, Message)]
    assert len(msgs) == 1
    img_blocks = [b for b in msgs[0].content if isinstance(b, ImageContent)]
    assert len(img_blocks) == 1 and img_blocks[0].data == ""


# ---------------------------------------------------------------------------
# projects/attachments/ Optimization, Fail-Closed GC & .zst Serving
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_project_attachments_orphan_gc_webp_and_closed_zstd_roundtrip(
    tmp_path: Path, monkeypatch
):
    """End-to-end proof for ``projects/attachments/`` orphan GC, PNG->WebP, and closed .zst."""
    from local_operator.config import ConfigManager
    from local_operator.server.routes import desktop_projects

    root = tmp_path / "cfg"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "test-desktop-token")

    registry = ProjectRegistry(root)
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    png_raw = _make_compressible_png(2400, 1800, rgba=True)
    png_open_src = src_dir / "open_shot.png"
    png_open_src.write_bytes(png_raw)
    png_closed_src = src_dir / "closed_shot.png"
    png_closed_src.write_bytes(png_raw)
    json_payload = json.dumps(
        {"entries": [{"id": i, "msg": "log line " * 10} for i in range(900)]}
    ).encode("utf-8")
    assert len(json_payload) > 64 * 1024
    json_src = src_dir / "trace.json"
    json_src.write_bytes(json_payload)

    p_open = registry.create_project(ProjectEdit(name="open-proj", status="active"))
    registry.update_project(
        p_open.id,
        ProjectEdit(progress="added open shot"),
        reporter="aaaa11111111",
        attachments=[png_open_src],
    )
    p_closed = registry.create_project(ProjectEdit(name="closed-proj", status="done"))
    registry.update_project(
        p_closed.id,
        ProjectEdit(progress="final bundle"),
        reporter="aaaa11111111",
        attachments=[png_closed_src, json_src],
    )

    # Plant orphans: one old (>24h) + one young (<24h) in p_open, plus a deleted-project orphan.
    open_att_dir = registry.projects_dir / "attachments" / p_open.id
    orphan_old = open_att_dir / "deadbeef0001.bin"
    orphan_old.write_bytes(b"stale-orphan" * 100)
    _set_mtime(orphan_old, NOW - 30 * HOUR)
    orphan_young = open_att_dir / "deadbeef0002.bin"
    orphan_young.write_bytes(b"fresh-orphan" * 100)
    _set_mtime(orphan_young, NOW - 2 * HOUR)

    ghost_dir = registry.projects_dir / "attachments" / "ghostproj123"
    ghost_dir.mkdir(parents=True)
    ghost_file = ghost_dir / "orphan.txt"
    ghost_file.write_bytes(b"deleted project artifact" * 50)
    _set_mtime(ghost_file, NOW - 48 * HOUR)

    # Corrupt project row -> fail-closed (never delete its attachments!)
    corrupt_pid = "corruptproj1"
    (registry.projects_dir / f"{corrupt_pid}.json").write_text("{corrupt", encoding="utf-8")
    corrupt_att_dir = registry.projects_dir / "attachments" / corrupt_pid
    corrupt_att_dir.mkdir(parents=True)
    corrupt_file = corrupt_att_dir / "keepme.png"
    corrupt_file.write_bytes(b"must survive corrupt json" * 50)
    _set_mtime(corrupt_file, NOW - 48 * HOUR)

    # Age attachments: open PNG at 16d (>14d), closed PNG at 36h (>24h), closed JSON at 2h
    open_att_path = Path(registry.get_project(p_open.id).updates[-1].attachments[0].path)
    _set_mtime(open_att_path, NOW - 16 * DAY)
    closed_atts = registry.get_project(p_closed.id).updates[-1].attachments
    closed_png_path = Path(closed_atts[0].path)
    closed_json_path = Path(closed_atts[1].path)
    _set_mtime(closed_png_path, NOW - 36 * HOUR)
    _set_mtime(closed_json_path, NOW - 2 * HOUR)

    res = sweep_project_attachments(root, now=NOW)
    assert res.orphans_deleted == 2
    assert res.images_transcoded == 2
    assert res.text_compressed == 1
    assert res.skipped_corrupt == 1

    # Orphans checked
    assert not orphan_old.exists()
    assert orphan_young.exists()
    assert not ghost_file.exists()
    assert corrupt_file.exists()

    # Open project PNG -> WebP q80/2048px, old PNG unlinked
    fresh_open = ProjectRegistry(root).get_project(p_open.id)
    new_open_att = fresh_open.updates[-1].attachments[0]
    assert new_open_att.path.endswith(".webp")
    assert not open_att_path.exists()
    with Image.open(new_open_att.path) as im:
        assert im.format == "WEBP"
        assert 1600 < max(im.width, im.height) <= 2048
        assert im.mode == "RGBA"

    # Closed project PNG -> WebP q75/1600px, JSON -> .json.zst
    fresh_closed = ProjectRegistry(root).get_project(p_closed.id)
    c_webp_att, c_zst_att = fresh_closed.updates[-1].attachments
    assert c_webp_att.path.endswith(".webp")
    assert not closed_png_path.exists()
    with Image.open(c_webp_att.path) as im:
        assert im.format == "WEBP"
        assert max(im.width, im.height) <= 1600

    assert c_zst_att.path.endswith(".json.zst")
    assert not closed_json_path.exists()
    assert c_zst_att.bytes == Path(c_zst_att.path).stat().st_size
    assert c_zst_att.bytes < int(len(json_payload) * 0.80)

    # Reader transparently decompresses .zst and returns underlying MIME type.
    decoded, mime = read_project_attachment(c_zst_att.path)
    assert decoded == json_payload
    assert mime == "application/json"

    # TUI preview reader also handles .zst transparently.
    from local_operator.tui.attachments import read_attachment_for_preview

    preview = read_attachment_for_preview(c_zst_att.path)
    assert preview is not None
    assert base64.b64decode(preview[0]) == json_payload
    assert preview[1] == "application/json"

    # Desktop HTTP route transparently serves .zst decompressed with underlying Content-Type!
    from local_operator.notifications import items as inbox_items

    app = FastAPI()
    app.state.config_manager = ConfigManager(root)
    app.include_router(desktop_projects.router)

    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://localhost",
            headers={"Authorization": "Bearer test-desktop-token"},
        ) as client:
            zst_name = Path(c_zst_att.path).name
            resp = await client.get(f"/v1/desktop/projects/{p_closed.id}/attachments/{zst_name}")
            assert resp.status_code == 200
            assert resp.headers["content-type"] == "application/json"
            assert resp.headers["x-content-type-options"] == "nosniff"
            assert resp.content == json_payload

            webp_name = Path(c_webp_att.path).name
            wresp = await client.get(f"/v1/desktop/projects/{p_closed.id}/attachments/{webp_name}")
            assert wresp.status_code == 200
            assert wresp.headers["content-type"] == "image/webp"

            # Negative cases: unreferenced filename & traversal refused with 404.
            bad1 = await client.get(f"/v1/desktop/projects/{p_closed.id}/attachments/nope.json")
            assert bad1.status_code == 404
            bad2 = await client.get(f"/v1/desktop/projects/{p_closed.id}/attachments/.hidden")
            assert bad2.status_code == 404
    finally:
        with inbox_items._SHARED_REGISTRIES_LOCK:
            project_reader = inbox_items._SHARED_REGISTRIES.pop(str(root), None)
        if project_reader is not None:
            project_reader.close()
            project_reader._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Locking, Freshness Stamp & Graceful Missing-Dependency Handling
# ---------------------------------------------------------------------------


def test_lock_freshness_cadence_and_stop_event(tmp_path: Path):
    """``run_attachment_gc_if_due`` respects 6h cadence, flock contention, and stop_event."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)
    ref = store.put_bytes(b"orphan-cadence" * 100, "application/octet-stream")
    assert ref is not None
    _age_blob(store, ref.digest, NOW - 48 * HOUR)

    # First run executes & stamps state.
    first = attachment_gc.run_attachment_gc_if_due(root, now=NOW)
    assert first is not None and first.orphans_deleted == 1
    assert (root / attachment_gc.STATE_NAME).is_file()

    # Within 6h window -> fresh no-op.
    second = attachment_gc.run_attachment_gc_if_due(root, now=NOW + 2 * HOUR)
    assert second is None

    # After 6h window -> runs again.
    third = attachment_gc.run_attachment_gc_if_due(root, now=NOW + 7 * HOUR)
    assert third is not None

    # Contended lock -> returns None cleanly without blocking.
    held_fd = attachment_gc._acquire_gc_lock(root)
    assert held_fd is not None
    try:
        assert attachment_gc.run_attachment_gc_if_due(root, now=NOW + 20 * HOUR) is None
    finally:
        attachment_gc._release_gc_lock(held_fd)

    # Recurring loop exits promptly on stop_event.
    stop = threading.Event()
    waits: list[float] = []

    def fake_wait(delay: float) -> bool:
        waits.append(delay)
        stop.set()
        return True

    outcome = attachment_gc.run_attachment_gc_sweeps(root, should_stop=stop.is_set, wait=fake_wait)
    assert outcome == "stopped"
    assert waits == [attachment_gc.STEADY_SWEEP_S]


def test_graceful_skip_when_pillow_or_zstd_unavailable(tmp_path: Path, monkeypatch):
    """Missing Pillow or missing zstd decoder skips Tier 1 gracefully without errors."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)
    html_raw = ("<html>" + "abc" * 5000 + "</html>").encode("utf-8")
    png_raw = _make_compressible_png(2000, 1500)
    r_html = store.put_bytes(html_raw, "text/html")
    r_png = store.put_bytes(png_raw, "image/png")
    assert r_html and r_png
    _age_blob(store, r_html.digest, NOW - 10 * DAY)
    _age_blob(store, r_png.digest, NOW - 10 * DAY)
    _write_session(root, "ffff11111111", [r_html.digest, r_png.digest], activity_ts=NOW - 3 * DAY)

    monkeypatch.setattr("local_operator.session.compression.zstd_decoder", lambda: None)
    monkeypatch.setattr(attachment_gc, "_encode_lossy_webp", lambda *a, **k: None)

    res = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res.aborted_reason == ""
    assert res.lossless_compressed == 0
    assert res.lossy_compressed == 0
    assert store.get_bytes(r_html.digest) == (html_raw, "text/html")
    assert store.get_bytes(r_png.digest) == (png_raw, "image/png")


def test_session_factory_runs_attachment_gc_on_maintenance_thread(tmp_path: Path, monkeypatch):
    """Store maintenance thread invokes attachment GC sweeps sharing ``stop_event``."""
    from local_operator import session_factory

    root = tmp_path / "cfg"
    root.mkdir()
    stop = threading.Event()
    done = threading.Event()
    called: list[Path] = []

    monkeypatch.setattr(session_factory, "_STORE_MAINTENANCE_IDLE_DELAY_SECONDS", 0)
    monkeypatch.setattr(session_factory, "_run_store_maintenance", lambda *a, **k: True)
    monkeypatch.setattr(session_factory, "_run_delegated_sweeps", lambda *a, **k: None)

    def fake_gc_sweeps(
        config_dir: Path, live_dir: Path | None, stop_event: threading.Event
    ) -> None:
        called.append(config_dir)
        assert done.is_set()
        assert not stop_event.is_set()
        stop_event.set()

    monkeypatch.setattr(session_factory, "_run_attachment_gc_sweeps", fake_gc_sweeps)
    session_factory._store_maintenance_thread_main(
        object(),  # type: ignore[arg-type]
        root,
        None,
        stop,
        done,
    )
    assert called == [root]
    assert stop.is_set()


# ---------------------------------------------------------------------------
# Wave-1 Remediation Regressions (B1, M1, M2, M3, m3)
# ---------------------------------------------------------------------------


def test_b1_reupload_refreshes_mtime_and_concurrent_touch_aborts_gc_delete(
    tmp_path: Path, monkeypatch
):
    """B1: re-uploading a 48h orphan spares it; concurrent touch/replace during GC aborts delete."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    # (a) Re-putting a 48h orphan refreshes mtime so GC spares it under real-time now.
    real_now = time.time()
    raw_a = b"reupload-spares-orphan-" * 40
    ref_a = store.put_bytes(raw_a, "text/plain")
    assert ref_a is not None
    _age_blob(store, ref_a.digest, real_now - 48 * HOUR)
    assert store.put_bytes(raw_a, "text/plain") is not None
    res_a = attachment_gc.run_attachment_gc_pass(
        root, now=real_now, include_project_attachments=False
    )
    assert res_a.orphans_deleted == 0
    assert store.get_bytes(ref_a.digest) == (raw_a, "text/plain")

    # (b) Concurrent touch/re-put between discovery and `_delete_blob_group` aborts via re-stat.
    root_b = tmp_path / "cfg_b"
    store_b = AttachmentStore(root_b / ATTACHMENTS_DIRNAME)
    raw_b = b"concurrent-touch-race-" * 40
    ref_b = store_b.put_bytes(raw_b, "text/plain")
    assert ref_b is not None
    _age_blob(store_b, ref_b.digest, NOW - 48 * HOUR)
    orig_collect = attachment_gc.collect_live_attachment_refs

    def touch_during_scan(*args, **kwargs):
        live = orig_collect(*args, **kwargs)
        # Simulate a concurrent writer touching the blob while scan was running.
        _age_blob(store_b, ref_b.digest, NOW - 30)
        return live

    monkeypatch.setattr(attachment_gc, "collect_live_attachment_refs", touch_during_scan)
    res_b = attachment_gc.run_attachment_gc_pass(root_b, now=NOW, include_project_attachments=False)
    assert res_b.orphans_deleted == 0
    assert store_b.has(ref_b.digest)
    assert store_b.get_bytes(ref_b.digest) == (raw_b, "text/plain")


def test_m1_incompressible_jpegs_do_not_livelock_or_starve_compressible_png(tmp_path: Path):
    """M1: 6 incompressible old JPEGs + 1 compressible PNG under tight budget converge cleanly."""
    from PIL import Image

    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    # Create 6 incompressible high-entropy JPEGs (>64 KiB) that fail the <80% WebP savings gate.
    rng = os.urandom
    jpeg_digests: list[str] = []
    for i in range(6):
        pixels = rng(420 * 420 * 3)
        img = Image.frombytes("RGB", (420, 420), pixels)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=55)
        jpg_bytes = buf.getvalue()
        assert len(jpg_bytes) > attachment_gc.LOSSY_MIN_BYTES
        ref = store.put_bytes(jpg_bytes, "image/jpeg")
        assert ref is not None
        # Age older than the PNG so oldest-first visits all 6 JPEGs first.
        _age_blob(store, ref.digest, NOW - (20 - i) * DAY)
        jpeg_digests.append(ref.digest)

    png_raw = _make_compressible_png(2200, 1400)
    png_ref = store.put_bytes(png_raw, "image/png")
    assert png_ref is not None
    _age_blob(store, png_ref.digest, NOW - 10 * DAY)

    _write_session(root, "1234567890ab", [*jpeg_digests, png_ref.digest], activity_ts=NOW - 3 * DAY)

    # Run bounded passes via run_attachment_gc_if_due with a tight per-pass budget.
    passes = 0
    total_lossy = 0
    for step in range(20):
        res = attachment_gc.run_attachment_gc_if_due(root, now=NOW + step * 35.0, budget_s=0.05)
        if res is None:
            break
        passes += 1
        total_lossy += res.lossy_compressed
        if not res.budget_exhausted:
            break

    assert passes >= 1
    assert passes < 20, "drain livelocked instead of converging"
    assert total_lossy == 1
    png_desc = store.describe_blob(png_ref.digest)
    assert png_desc is not None and png_desc.tier == "lossy" and png_desc.mime_type == "image/webp"

    # Subsequent sweep does NOT re-encode the stamped incompressible JPEGs.
    for jd in jpeg_digests:
        jdesc = store.describe_blob(jd)
        assert jdesc is not None and jdesc.tier == "raw" and jdesc.skip_tier1 == "webp:q75:d1600"

    # Zero-progress sweep (budget_s=0) backs off to STEADY_SWEEP_S instead of spinning at 30s.
    stop = threading.Event()
    delays: list[float] = []

    def record_wait(delay: float) -> bool:
        delays.append(delay)
        stop.set()
        return True

    # Force freshness stale so sweep runs with budget_s=0.
    (root / attachment_gc.STATE_NAME).unlink(missing_ok=True)
    outcome = attachment_gc.run_attachment_gc_sweeps(
        root, should_stop=stop.is_set, wait=record_wait, budget_s=0.0
    )
    assert outcome == "stopped"
    assert delays == [attachment_gc.STEADY_SWEEP_S]


def test_m2_legacy_multi_video_digests_array_survives_orphan_gc(tmp_path: Path):
    """M2: legacy multi-video ``"digests": [v0, v1]`` refs keep BOTH blobs alive across Tier 0."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)
    r0 = store.put_bytes(b"video-stream-zero" * 100, "video/webm")
    r1 = store.put_bytes(b"video-stream-one-" * 100, "video/webm")
    r_orphan = store.put_bytes(b"unreferenced-vid" * 100, "video/webm")
    assert r0 and r1 and r_orphan
    for r in (r0, r1, r_orphan):
        _age_blob(store, r.digest, NOW - 48 * HOUR)

    sdir = root / "sessions" / "aaaa99998888"
    sdir.mkdir(parents=True)
    row = {
        "id": "e_vid",
        "ts": NOW - 2 * HOUR,
        "type": "tool_result",
        "payload": {
            "details": {
                "job": "vid_legacy",
                "content_type": "video/webm",
                "digests": [r0.digest, r1.digest],
            }
        },
    }
    (sdir / "transcript.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    res = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res.aborted_reason == ""
    assert res.orphans_deleted == 1
    assert store.has(r0.digest)
    assert store.has(r1.digest)
    assert not store.has(r_orphan.digest)


@pytest.mark.parametrize("corrupt_target", ["asks", "inbox", "spooled"])
def test_m3_corrupt_aux_files_fail_closed_for_tier0_and_tier2(tmp_path: Path, corrupt_target: str):
    """M3: corrupt bytes in asks.jsonl, inbox.jsonl, or wakes/spooled/*.json abort Tier 0 & 2."""
    root = tmp_path / "cfg"
    store = AttachmentStore(root / ATTACHMENTS_DIRNAME)

    orphan = store.put_bytes(b"orphan-must-survive-corrupt-aux" * 30, "application/octet-stream")
    expired = store.put_bytes(b"expired-must-survive-corrupt-aux" * 30, "application/octet-stream")
    assert orphan and expired
    _age_blob(store, orphan.digest, NOW - 45 * DAY)
    _age_blob(store, expired.digest, NOW - 45 * DAY)

    sdir = _write_session(root, "bbbb77776666", [expired.digest], activity_ts=NOW - 45 * DAY)
    corrupt_bytes = b"{corrupt...\x00\xffbad\n"
    if corrupt_target == "asks":
        (sdir / "asks.jsonl").write_bytes(corrupt_bytes)
    elif corrupt_target == "inbox":
        (sdir / "inbox.jsonl").write_bytes(corrupt_bytes)
    else:
        spooled_dir = root / "wakes" / "spooled"
        spooled_dir.mkdir(parents=True, exist_ok=True)
        (spooled_dir / "cccc11112222.json").write_bytes(corrupt_bytes)

    res = attachment_gc.run_attachment_gc_pass(root, now=NOW, include_project_attachments=False)
    assert res.aborted_reason != ""
    assert res.orphans_deleted == 0
    assert res.expired_deleted == 0
    assert store.has(orphan.digest)
    assert store.has(expired.digest)


def test_m3_minor_reopened_project_aborts_closed_profile_webp_commit(tmp_path: Path, monkeypatch):
    """m3: reopening a closed project mid-sweep rolls back closed-profile WebP transcoding."""
    from local_operator import projects as projects_mod
    from local_operator.projects import (
        ProjectEdit,
        ProjectRegistry,
        sweep_project_attachments,
    )

    root = tmp_path / "cfg"
    registry = ProjectRegistry(root)
    src = tmp_path / "shot.png"
    src.write_bytes(_make_compressible_png(2200, 1400))

    proj = registry.create_project(ProjectEdit(name="reopen-race", status="done"))
    registry.update_project(
        proj.id, ProjectEdit(progress="shot"), reporter="aaaa11111111", attachments=[src]
    )
    att_path = Path(registry.get_project(proj.id).updates[-1].attachments[0].path)
    # Age 36h: eligible ONLY under closed-project rules (>24h), NOT open-project (>14d).
    _set_mtime(att_path, NOW - 36 * HOUR)

    orig_transcode = projects_mod._transcode_project_png_to_webp

    def reopen_while_encoding(raw: bytes, *, quality: int, max_dim: int):
        webp = orig_transcode(raw, quality=quality, max_dim=max_dim)
        # Reopen the project while encoding was running outside the lock.
        ProjectRegistry(root).update_project(proj.id, ProjectEdit(status="active"))
        return webp

    monkeypatch.setattr(projects_mod, "_transcode_project_png_to_webp", reopen_while_encoding)
    res = sweep_project_attachments(root, now=NOW)
    assert res.images_transcoded == 0
    fresh = ProjectRegistry(root).get_project(proj.id)
    assert fresh.updates[-1].attachments[0].path == str(att_path)
    assert att_path.is_file()
    assert not att_path.with_suffix(".webp").exists()
