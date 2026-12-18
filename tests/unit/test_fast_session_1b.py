"""Focused regression tests for Slice 1B fast-session loading and admission."""

from __future__ import annotations

import asyncio
import base64
import fcntl
import io
import json
import os
import sqlite3
import struct
import types
from contextlib import closing
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from local_operator.harness.types import ImageContent, Message
from local_operator.server.features import DESKTOP_ONLY_FEATURES, static_feature_flags
from local_operator.server.models.desktop_sessions import StoredFile
from local_operator.server.routes.desktop_sessions import AnswerImage
from local_operator.server.routes.desktop_sessions import Image as WireImage
from local_operator.server.routes.desktop_sessions import PromptImage
from local_operator.session import index_read_model as irm
from local_operator.session import prefix_cache
from local_operator.session import transcript_index as ti
from local_operator.session.attached import _hydrate_image_refs_inline
from local_operator.session.attachment_hints import _block_row
from local_operator.session.attachments import AttachmentStore
from local_operator.session.runtime.inbox import (
    SOURCE_USER,
    InboxLine,
    append_inbox,
    peek_inbox,
)
from local_operator.session.runtime.server import image_blocks
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.runtime.types import (
    AUTO_STEER_CAPABILITY,
    IMAGE_REFS_CAPABILITY,
    INBOX_IMAGE_REFS_CAPABILITY,
)
from local_operator.session.transcript import (
    COMPACT_FILE_THRESHOLD_BYTES,
    OPEN_FOLD_EMERGENCY_BYTES,
    Transcript,
    _open_fold_policy,
    flush_pending_prefix_saves,
)

SID = "abcd12345678"


def _write_row(fh: Any, row: dict[str, Any]) -> None:
    fh.write((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))


def _make_sample_journal(root: Path, sid: str = SID, turns: int = 3) -> Path:
    sdir = root / "sessions" / sid
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    ts = 1760000000.0
    with jpath.open("wb") as fh:
        for i in range(turns):
            _write_row(
                fh,
                {
                    "id": f"u{i}",
                    "ts": ts + i * 2,
                    "type": "message",
                    "payload": {
                        "role": "user",
                        "content": [{"type": "text", "text": f"prompt {i}"}],
                    },
                },
            )
            _write_row(
                fh,
                {
                    "id": f"a{i}",
                    "ts": ts + i * 2 + 1,
                    "type": "message",
                    "payload": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"reply {i}"}],
                        "usage": {"input_tokens": 100 + i, "context_tokens": 500 + i * 50},
                    },
                },
            )
    return jpath


def _tiny_png_bytes(width: int = 32, height: int = 24) -> bytes:
    from PIL import Image as PILImage

    buf = io.BytesIO()
    PILImage.new("RGB", (width, height), color=(20, 120, 220)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. SQLite companion SCHEMA = 5, CoW incremental append, single-flight, prefix
# ---------------------------------------------------------------------------


def test_schema_5_ascending_seq_pk_and_cow_incremental_publish(tmp_path: Path) -> None:
    irm.reset_for_tests()
    assert irm.SCHEMA == 5
    jpath = _make_sample_journal(tmp_path, turns=4)
    idx1 = ti.refresh_index(tmp_path, SID)
    assert idx1 is not None
    tok1 = irm.publish(tmp_path, SID, idx1)
    assert tok1 is not None

    db1 = irm._path(tmp_path, SID, tok1)
    assert db1.is_file()
    with closing(sqlite3.connect(db1)) as conn:
        cols = conn.execute("PRAGMA table_info(nodes)").fetchall()
        assert [c[1] for c in cols] == [
            "id",
            "seq",
            "role",
            "injected",
            "byte_start",
            "byte_end",
        ]
        # seq is the INTEGER PRIMARY KEY (pk == 1)
        pk_cols = [c[1] for c in cols if c[5] == 1]
        assert pk_cols == ["seq"]

    # Append 2 rows and verify incremental publish matches fresh rebuild exactly.
    with jpath.open("ab") as fh:
        _write_row(
            fh,
            {
                "id": "u_inc",
                "ts": 1760000100.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "next"}]},
            },
        )
        _write_row(
            fh,
            {
                "id": "a_inc",
                "ts": 1760000101.0,
                "type": "message",
                "payload": {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            },
        )

    idx2 = ti.refresh_index(tmp_path, SID)
    assert idx2 is not None
    tok2 = irm.publish(tmp_path, SID, idx2)
    assert tok2 is not None and tok2 != tok1
    inc_manifest = irm.checkpoint_manifest(tmp_path, SID)
    assert inc_manifest.state == "ready"
    inc_ids = [c["id"] for c in inc_manifest.value["checkpoints"]]
    assert "u_inc" in inc_ids

    # Remove all companions and force a fresh build to verify identical node rows.
    db2 = irm._path(tmp_path, SID, tok2)
    with closing(sqlite3.connect(db2)) as conn:
        inc_nodes = conn.execute("SELECT id, seq, role FROM nodes ORDER BY seq").fetchall()

    for p in db2.parent.glob("*.sqlite"):
        p.unlink()
    tok2_fresh = irm.publish(tmp_path, SID, idx2)
    assert tok2_fresh == tok2
    with closing(sqlite3.connect(db2)) as conn:
        fresh_nodes = conn.execute("SELECT id, seq, role FROM nodes ORDER BY seq").fetchall()
    assert inc_nodes == fresh_nodes


def test_single_flight_in_process_and_cross_process_flock(tmp_path: Path) -> None:
    irm.reset_for_tests()
    _make_sample_journal(tmp_path, turns=2)
    idx = ti.refresh_index(tmp_path, SID)
    assert idx is not None
    key = (str(tmp_path), SID)

    # In-process single-flight rejects concurrent publish for same (root, sid).
    with irm._MEMO_LOCK:
        irm._BUILDING.add(key)
    try:
        assert irm.publish(tmp_path, SID, idx) is None
    finally:
        with irm._MEMO_LOCK:
            irm._BUILDING.discard(key)

    # Cross-process non-blocking advisory flock skips when held by another FD.
    lock_dir = irm._directory(tmp_path) / SID
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".build.lock"
    with lock_path.open("a+b") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            assert irm.publish(tmp_path, SID, idx) is None
        finally:
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)

    # Once released, publish succeeds cleanly.
    assert irm.publish(tmp_path, SID, idx) is not None


def test_prefix_survival_latest_json_and_checkpoint_manifest_prefix_ok(tmp_path: Path) -> None:
    irm.reset_for_tests()
    jpath = _make_sample_journal(tmp_path, turns=2)
    idx1 = ti.refresh_index(tmp_path, SID)
    assert idx1 is not None

    # Advance the journal and index head BEFORE publishing idx1 (simulating active append).
    with jpath.open("ab") as fh:
        _write_row(
            fh,
            {
                "id": "neutral_1",
                "ts": 1760000200.0,
                "type": "custom",
                "payload": {"custom_type": "bench_neutral", "details": {}},
            },
        )
    ti.refresh_index(tmp_path, SID)

    # idx1's companion still survives via latest.json because live journal extends idx1.
    tok1 = irm.publish(tmp_path, SID, idx1)
    assert tok1 is not None
    latest = irm._latest_path(tmp_path, SID)
    assert latest.is_file()
    payload = json.loads(latest.read_text(encoding="utf-8"))
    assert payload["token"] == tok1
    assert payload["schema"] == irm.SCHEMA

    # Neutral tail row: header(prefix_ok=True) returns ("stale", fallback_pub)
    # and checkpoint_manifest(prefix_ok=True) verifies the neutral tail -> "ready".
    hdr = irm.header(tmp_path, SID, prefix_ok=True)
    assert hdr.state == "stale" and hdr.value is not None and hdr.value.token == tok1
    res_neutral = irm.checkpoint_manifest(tmp_path, SID, prefix_ok=True)
    assert res_neutral.state == "ready"
    assert [c["id"] for c in res_neutral.value["checkpoints"]] == ["u0", "a0", "u1", "a1"]

    # Non-neutral tail row (user message): prefix_ok=True returns "building" + prefix checkpoints.
    with jpath.open("ab") as fh:
        _write_row(
            fh,
            {
                "id": "u_late",
                "ts": 1760000205.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "late"}]},
            },
        )
    res_non_neutral = irm.checkpoint_manifest(tmp_path, SID, prefix_ok=True)
    assert res_non_neutral.state == "building"
    assert [c["id"] for c in res_non_neutral.value["checkpoints"]] == ["u0", "a0", "u1", "a1"]


def test_checkpoints_view_paint_hold_skips_large_snapshot_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    irm.reset_for_tests()
    monkeypatch.setattr(ti, "_STORE_MIN_BYTES", 1)
    _make_sample_journal(tmp_path, turns=2)
    ti.refresh_index(tmp_path, SID)
    ti._RESIDENT.clear()
    ti._RESIDENT_STAMP.clear()

    # Artificially raise snapshot_bytes above the 4 MiB hold ceiling in head JSON.
    ipath = ti.index_path(tmp_path, SID)
    head = json.loads(ipath.read_text(encoding="utf-8"))
    head["store"]["snapshot_bytes"] = 8 * 1024 * 1024
    ipath.write_text(json.dumps(head, separators=(",", ":")), encoding="utf-8")
    ti._PARSED.clear()

    # Ensure no companion exists so checkpoints_view reaches the probe guard.
    rm_dir = irm._directory(tmp_path) / SID
    if rm_dir.exists():
        for p in rm_dir.iterdir():
            p.unlink()

    started: list[Any] = []
    with (
        patch.object(ti, "refresh_paused_for_paint", return_value=True),
        patch.object(ti, "probe_index", side_effect=AssertionError("must not decode snapshot")),
        patch.object(
            ti,
            "start_refresh",
            side_effect=lambda *a, **kw: (started.append((a, kw)) or MagicMock(), False),
        ),
    ):
        view = asyncio.run(ti.checkpoints_view(tmp_path, SID, wait_s=0.05))
    assert view["index"]["state"] == "building"
    assert len(started) == 1


def test_zlib_compact_snapshot_roundtrip_legacy_compat_and_long_run_watermark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ti, "_STORE_MIN_BYTES", 1)
    # Write a 300-row trailing run (>= _LONG_RUN_WINDOW_ROWS=256) to activate watermark resume.
    sdir = tmp_path / "sessions" / SID
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    with jpath.open("wb") as fh:
        _write_row(
            fh,
            {
                "id": "u_long",
                "ts": 1760000000.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "start"}]},
            },
        )
        for i in range(280):
            _write_row(
                fh,
                {
                    "id": f"a_long_{i}",
                    "ts": 1760000001.0 + i,
                    "type": "message",
                    "payload": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"step {i}"}],
                    },
                },
            )

    idx1 = ti.refresh_index(tmp_path, SID)
    assert idx1 is not None
    head = json.loads(ti.index_path(tmp_path, SID).read_text(encoding="utf-8"))
    assert head["version"] == ti.TRANSCRIPT_INDEX_VERSION
    expected_encoding = "zstd" if ti._zstd is not None else "zlib"
    assert head["store"]["encoding"] == expected_encoding
    assert head["store"]["compact"] == 1
    assert idx1.scan.watermark_offset is not None
    assert idx1.scan.watermark_rows == 281

    # Drop resident cache, append 5 rows, and verify incremental watermark scan matches full scan.
    with jpath.open("ab") as fh:
        for i in range(280, 285):
            _write_row(
                fh,
                {
                    "id": f"a_long_{i}",
                    "ts": 1760000001.0 + i,
                    "type": "message",
                    "payload": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"step {i}"}],
                    },
                },
            )
    idx_inc = ti.refresh_index(tmp_path, SID)
    assert idx_inc is not None

    # Reload via legacy plain JSON snapshot to confirm backward compatibility.
    snap_path, _delta_path = ti._store_paths(
        ti.index_path(tmp_path, SID).parent, SID, head["store"]
    )
    import zlib

    snap_bytes = snap_path.read_bytes()
    if head["store"]["encoding"] == "zstd" and ti._zstd is not None:
        raw_snap = json.loads(ti._zstd.decompress(snap_bytes).decode("utf-8"))
    else:
        raw_snap = json.loads(zlib.decompress(snap_bytes).decode("utf-8"))
    raw_snap["journal_rows"] = {
        f["id"]: f["seq"] for f in raw_snap["source_projection_facts"] if f.get("id")
    }
    snap_path.write_bytes(json.dumps(raw_snap).encode("utf-8"))
    head["store"].pop("encoding", None)
    head["store"].pop("compact", None)
    ti.index_path(tmp_path, SID).write_text(json.dumps(head), encoding="utf-8")
    ti._RESIDENT.clear()
    ti._RESIDENT_STAMP.clear()
    probe = ti.probe_index(tmp_path, SID)
    assert probe.index is not None
    assert probe.index.scan.rows == 281

    # Full fresh scan parity against incremental watermark result.
    ti.index_path(tmp_path, SID).unlink()
    ti._RESIDENT.clear()
    ti._RESIDENT_STAMP.clear()
    idx_full = ti.refresh_index(tmp_path, SID)
    assert idx_full is not None
    assert idx_inc.scan.rows == idx_full.scan.rows
    assert idx_inc.journal_rows == idx_full.journal_rows
    assert idx_inc.journal_ranges == idx_full.journal_ranges
    assert [c.id for c in idx_inc.checkpoints] == [c.id for c in idx_full.checkpoints]


# ---------------------------------------------------------------------------
# 2. Witnessed non-pickle prefix_cache, ratio-gated fold, binary/CR, O(1) ctx
# ---------------------------------------------------------------------------


def test_prefix_cache_is_non_pickle_and_witness_fails_closed(tmp_path: Path) -> None:
    src = Path(prefix_cache.__file__).read_text(encoding="utf-8")
    assert "import pickle" not in src

    sdir = tmp_path / "sessions" / SID
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    with jpath.open("wb") as fh:
        for i in range(4):
            _write_row(
                fh,
                {
                    "id": f"m{i}",
                    "ts": 1760000000.0 + i,
                    "type": "message",
                    "payload": {
                        "role": "assistant" if i % 2 else "user",
                        "content": [{"type": "text", "text": f"msg {i}"}],
                        **(
                            {"usage": {"input_tokens": 50, "context_tokens": 777 + i}}
                            if i % 2
                            else {}
                        ),
                    },
                },
            )
        _write_row(
            fh,
            {
                "id": "cmp1",
                "ts": 1760000010.0,
                "type": "compaction",
                "payload": {"summary": "sum", "first_kept_entry_id": "m3"},
            },
        )
        _write_row(
            fh,
            {
                "id": "m_tail",
                "ts": 1760000011.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "after"}]},
            },
        )

    # Cold open schedules witnessed sidecar write off Transcript.__init__.
    tr_cold = Transcript(sdir)
    assert flush_pending_prefix_saves(timeout_s=5.0)
    cpath = prefix_cache.cache_path_for_session_dir(sdir)
    assert cpath is not None and cpath.is_file()
    assert cpath.read_bytes()[:8] == b"LOPPFX01"
    assert tr_cold.first_context_tokens() == 778
    cold_ids = [e.id for e in tr_cold.entries()]
    tr_cold.close()

    # Warm open loads from sidecar and produces identical state + O(1) first_context_tokens.
    before_mm = prefix_cache.mismatch_count
    tr_warm = Transcript(sdir)
    assert prefix_cache.mismatch_count == before_mm
    assert tr_warm.first_context_tokens() == 778
    assert tr_warm.has_entry("m0")
    assert tr_warm.has_entry("m_tail")
    assert [e.id for e in tr_warm.entries()] == cold_ids
    tr_warm.close()

    # Corrupting 1 byte of the sidecar body trips CRC32 and falls back cleanly.
    raw = bytearray(cpath.read_bytes())
    raw[-1] ^= 0xFF
    cpath.write_bytes(bytes(raw))
    tr_corrupt = Transcript(sdir)
    assert prefix_cache.mismatch_count > before_mm
    assert [e.id for e in tr_corrupt.entries()] == cold_ids
    tr_corrupt.close()

    # Modifying header last_prefix_id trips witness check cleanly.
    raw2 = cpath.read_bytes()
    hlen = struct.unpack_from("<I", raw2, 8)[0]
    hdr = json.loads(raw2[12 : 12 + hlen].decode("utf-8"))
    hdr["last_prefix_id"] = "wrong-id"
    new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    cpath.write_bytes(b"LOPPFX01" + struct.pack("<I", len(new_hdr)) + new_hdr + raw2[12 + hlen :])
    mm2 = prefix_cache.mismatch_count
    tr_bad_id = Transcript(sdir)
    assert prefix_cache.mismatch_count > mm2
    assert [e.id for e in tr_bad_id.entries()] == cold_ids
    tr_bad_id.close()

    # Replacing inode (copy + replace) trips inode witness cleanly.
    tmp_j = sdir / "transcript.jsonl.swap"
    tmp_j.write_bytes(jpath.read_bytes())
    os.replace(tmp_j, jpath)
    mm3 = prefix_cache.mismatch_count
    tr_new_ino = Transcript(sdir)
    assert prefix_cache.mismatch_count > mm3
    assert [e.id for e in tr_new_ino.entries()] == cold_ids
    tr_new_ino.close()


def test_open_fold_policy_thresholds_and_bare_cr_fallback(tmp_path: Path) -> None:
    floor = COMPACT_FILE_THRESHOLD_BYTES
    # 1 MB dead inside 660 MB journal (< 20%, < 64 MiB) -> skip (0 rewrite, 0 inode swap)
    assert _open_fold_policy(1_140_000, 660 * 1024 * 1024) == "skip"
    # 25% dead (>= 20%, < 50%) -> defer idle compact
    assert _open_fold_policy(2 * 1024 * 1024, 8 * 1024 * 1024) == "defer"
    # 64 MiB dead inside 660 MB (< 20% ratio, >= 64 MiB absolute) -> defer idle compact
    assert _open_fold_policy(OPEN_FOLD_EMERGENCY_BYTES, 660 * 1024 * 1024) == "defer"
    # 60% dead (>= 50%, >= 256 KiB) -> immediate synchronous fold
    assert _open_fold_policy(600 * 1024, 1000 * 1024) == "immediate"
    # Tiny journal (< 256 KiB) -> skip even at high ratio
    assert _open_fold_policy(floor - 1, floor) == "skip"

    # Bare CR line inside transcript falls back cleanly to text loader.
    sdir = tmp_path / "sessions" / "barecr000001"
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    row1 = json.dumps(
        {"id": "r1", "ts": 1.0, "type": "message", "payload": {"role": "user", "content": []}}
    ).encode("utf-8")
    row2 = json.dumps(
        {"id": "r2", "ts": 2.0, "type": "message", "payload": {"role": "user", "content": []}}
    ).encode("utf-8")
    jpath.write_bytes(row1 + b"\r" + row2 + b"\n")
    tr = Transcript(sdir)
    assert [e.id for e in tr.entries()] == ["r1", "r2"]
    tr.close()


# ---------------------------------------------------------------------------
# 3. Digest image refs, sharded AttachmentStore, hints, inbox, auto-steer, batch
# ---------------------------------------------------------------------------


def test_capabilities_flag_and_prompt_image_validation() -> None:
    flags = static_feature_flags()
    assert flags["image_refs"] == 1
    assert "image_refs" in DESKTOP_ONLY_FEATURES

    assert IMAGE_REFS_CAPABILITY == "image-refs-v1"
    assert INBOX_IMAGE_REFS_CAPABILITY == "inbox-image-refs-v1"
    assert AUTO_STEER_CAPABILITY == "auto-steer-v1"

    # Inline only -> valid
    p_inline = PromptImage(data_b64="AAAA", mime_type="image/png")
    assert p_inline.model_dump() == {"data_b64": "AAAA", "mime_type": "image/png"}

    # Digest only -> valid (32 lowercase hex chars)
    dig = "0123456789abcdef0123456789abcdef"
    p_ref = PromptImage(digest=dig, mime_type="image/webp", bytes=1234)
    assert p_ref.model_dump() == {"digest": dig, "mime_type": "image/webp", "bytes": 1234}

    # Both, neither, uppercase/short hex -> rejected
    with pytest.raises(ValidationError):
        PromptImage(data_b64="AAAA", digest=dig, mime_type="image/png")
    with pytest.raises(ValidationError):
        PromptImage(mime_type="image/png")
    with pytest.raises(ValidationError):
        PromptImage(digest="NOTHEX", mime_type="image/png")
    with pytest.raises(ValidationError):
        PromptImage(digest=dig.upper(), mime_type="image/png")

    # WireImage and AnswerImage remain untouched (still require data_b64).
    with pytest.raises(ValidationError):
        WireImage(mime_type="image/png")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        AnswerImage(mime_type="image/png")  # type: ignore[call-arg]

    # StoredFile omits None width/height and includes ints when set.
    sf_plain = StoredFile(
        digest=dig,
        name="a.txt",
        mime_type="text/plain",
        bytes=5,
        stored_path=f"/tmp/{dig}.bin",
    )
    assert "width" not in sf_plain.model_dump()
    assert "height" not in sf_plain.model_dump()
    sf_img = StoredFile(
        digest=dig,
        name="a.png",
        mime_type="image/png",
        bytes=50,
        stored_path=f"/tmp/{dig}.bin",
        width=320,
        height=240,
    )
    dumped = sf_img.model_dump()
    assert dumped["width"] == 320 and dumped["height"] == 240


def test_sharded_attachment_store_and_prestaged_image_hints_and_hydration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    png = _tiny_png_bytes(40, 30)
    b64 = base64.b64encode(png).decode("ascii")

    # Default writer is flat (2-release upgrade safety).
    monkeypatch.delenv("LOP_SHARD_ATTACHMENTS", raising=False)
    store = AttachmentStore(tmp_path / "attachments")
    ref = store.put(b64, "image/png")
    assert ref is not None
    assert (tmp_path / "attachments" / f"{ref.digest}.bin").is_file()
    assert store.has(ref.digest)
    assert store.size_for(ref.digest) == len(png)

    # Sharded reader finds <digest[:2]>/<digest>.{bin,json} first when moved there.
    shard_dir = tmp_path / "attachments" / ref.digest[:2]
    shard_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "attachments" / f"{ref.digest}.bin").rename(shard_dir / f"{ref.digest}.bin")
    (tmp_path / "attachments" / f"{ref.digest}.json").rename(shard_dir / f"{ref.digest}.json")
    assert store.has(ref.digest)
    assert store.size_for(ref.digest) == len(png)
    assert store.get(ref.digest) == (b64, "image/png")

    # Opt-in sharded writer writes directly into <digest[:2]>/<digest>.bin.
    monkeypatch.setenv("LOP_SHARD_ATTACHMENTS", "1")
    png2 = _tiny_png_bytes(16, 16)
    ref2 = store.put(base64.b64encode(png2).decode("ascii"), "image/png")
    assert ref2 is not None
    assert (tmp_path / "attachments" / ref2.digest[:2] / f"{ref2.digest}.bin").is_file()

    # ImageContent non-wire digest skips store.locate() inside _block_row.
    block = ImageContent(data="", mime_type="image/png", digest=ref.digest, byte_len=len(png))
    assert "digest" not in block.model_dump()
    assert "byte_len" not in block.model_dump()
    with patch.object(store, "locate", side_effect=AssertionError("must not call locate")):
        row = _block_row(store, block, None)
    assert row is not None
    assert ref.digest in row[0]

    # server.image_blocks resolves digest refs without base64 decode / PIL.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    blocks = image_blocks([{"digest": ref.digest, "mime_type": "image/png"}])
    assert len(blocks) == 1
    assert blocks[0].digest == ref.digest
    assert blocks[0].data == ""
    assert blocks[0].byte_len == len(png)

    # Transparent inline hydration for peers / legacy runtimes without image-refs-v1.
    with patch(
        "local_operator.session.attachments.AttachmentStore",
        return_value=store,
    ):
        hydrated = asyncio.run(
            _hydrate_image_refs_inline(
                [{"digest": ref.digest, "mime_type": "image/png"}],
                root=tmp_path,
            )
        )
    assert hydrated[0]["data_b64"] == b64
    assert "digest" not in hydrated[0]


def test_inbox_image_refs_roundtrip_and_transcript_append_batch_single_fsync(
    tmp_path: Path,
) -> None:
    sdir = tmp_path / "sessions" / SID
    sdir.mkdir(parents=True, exist_ok=True)
    dig = "abcdef0123456789abcdef0123456789"
    append_inbox(
        sdir,
        InboxLine(
            text="check this",
            sender={},
            source=SOURCE_USER,
            written_at=1760000000.0,
            image_refs=({"digest": dig, "mime_type": "image/png"},),
            file_refs=({"digest": dig, "name": "notes.md", "mime_type": "text/markdown"},),
        ),
    )
    lines = peek_inbox(sdir)
    assert len(lines) == 1
    assert isinstance(lines[0], InboxLine)
    assert lines[0].image_refs == ({"digest": dig, "mime_type": "image/png"},)
    assert lines[0].file_refs == (
        {"digest": dig, "name": "notes.md", "mime_type": "text/markdown"},
    )

    # Batched [attention_started, user_message] performs ONE fsync in exact order.
    tr = Transcript(sdir)
    real_fsync = os.fsync
    try:
        # Prime the journal file so we count exact transcript.jsonl fsyncs on append_batch.
        asyncio.run(tr.append_message(Message.user("prime")))
        j_ino = (sdir / "transcript.jsonl").stat().st_ino
        journal_fsyncs = 0

        def _counting_journal_fsync(fd: int) -> None:
            nonlocal journal_fsyncs
            if os.fstat(fd).st_ino == j_ino:
                journal_fsyncs += 1
            real_fsync(fd)

        with patch("os.fsync", side_effect=_counting_journal_fsync):
            entries = asyncio.run(
                tr.append_batch(
                    [
                        ("attention_started", {"turn": 1}),
                        Message.user("hello batched"),
                    ]
                )
            )
        assert len(entries) == 2
        assert entries[0].type == "custom"
        assert entries[0].payload["custom_type"] == "attention_started"
        assert entries[1].type == "message"
        assert journal_fsyncs == 1
    finally:
        tr.close()


def test_serving_handle_supports_image_refs_and_auto_steer() -> None:
    assert ServingSessionHandle.supports_image_refs is True

    async def _run() -> None:
        handle = object.__new__(ServingSessionHandle)
        handle._loop = asyncio.get_running_loop()  # type: ignore[attr-defined]
        handle._prompt_commands = {}  # type: ignore[attr-defined]
        handle._command_reservations = types.SimpleNamespace(  # type: ignore[attr-defined]
            reserve=lambda cid, kind="prompt": True,
            reject=lambda cid: None,
        )
        handle._refuse_admitted = MagicMock()  # type: ignore[method-assign]
        handle._disposing = False  # type: ignore[attr-defined]
        handle._retiring_cause = ""  # type: ignore[attr-defined]
        handle._updating = False  # type: ignore[attr-defined]
        handle._draining = False  # type: ignore[attr-defined]
        handle._prompt_queue = []  # type: ignore[attr-defined]
        handle._session = types.SimpleNamespace(  # type: ignore[attr-defined]
            is_streaming=True,
            model=None,
            agent_registry=None,
            _pending_moved_team=None,
            _pending_local_instructions=None,
            _turn_lock=None,
            _transcript=None,
            prompt=lambda *a, **kw: None,
        )
        handle.steer = AsyncMock(return_value="cmd-steer-1")  # type: ignore[method-assign]
        res = await handle.prompt("hi while busy", auto_steer=True)
        assert res == "cmd-steer-1"
        handle._refuse_admitted.assert_called_once()
        handle.steer.assert_awaited_once()

    asyncio.run(_run())


def test_upload_attachment_kind_image_normalizes_and_returns_dimensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import UploadFile

    from local_operator.server.routes.desktop_sessions import upload_attachment

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    png = _tiny_png_bytes(64, 48)
    upload = UploadFile(file=io.BytesIO(png), filename="shot.png")
    fake_request = types.SimpleNamespace(
        app=types.SimpleNamespace(state=types.SimpleNamespace(config_dir=tmp_path)),
        headers={},
    )
    with patch(
        "local_operator.server.routes.desktop_sessions._config_dir",
        return_value=tmp_path,
        create=True,
    ):
        result = asyncio.run(
            upload_attachment(
                cast(Any, fake_request), file=upload, name=None, origin_path=None, kind="image"
            )
        )
    stored = result.result
    assert stored is not None
    assert stored.width == 64
    assert stored.height == 48
    assert stored.mime_type == "image/png"
    assert len(stored.digest) == 32


def test_tui_sidebar_presentation_current_allows_streaming_and_gated() -> None:
    from local_operator.tui.app import OperatorApp

    cached = types.SimpleNamespace(
        source_token="tok-1",
        replay_revision=3,
        history_size=10,
    )
    session = types.SimpleNamespace(
        display_history_revision=3,
        history_message_count=12,
        streaming=True,
    )
    source = types.SimpleNamespace(
        token="tok-1",
        session=session,
        attached=None,
    )
    assert (
        OperatorApp._sidebar_presentation_current(cast(Any, cached), cast(Any, source), None)
        is True
    )
    assert (
        OperatorApp._sidebar_presentation_current(cast(Any, cached), cast(Any, source), object())
        is True
    )
    # Shrunk history or mismatched display_history_revision still forces rebuild.
    source_stale = types.SimpleNamespace(
        token="tok-1",
        session=types.SimpleNamespace(
            display_history_revision=4,
            history_message_count=12,
            streaming=True,
        ),
        attached=None,
    )
    assert (
        OperatorApp._sidebar_presentation_current(cast(Any, cached), cast(Any, source_stale), None)
        is False
    )
    source_shrunk = types.SimpleNamespace(
        token="tok-1",
        session=types.SimpleNamespace(
            display_history_revision=3,
            history_message_count=9,
            streaming=True,
        ),
        attached=None,
    )
    assert (
        OperatorApp._sidebar_presentation_current(cast(Any, cached), cast(Any, source_shrunk), None)
        is False
    )


def test_idle_compact_after_boot_defers_until_idle() -> None:
    from local_operator.session.runtime.process import _idle_compact_after_boot

    busy_states = iter([True, False])
    handle = types.SimpleNamespace(is_busy=lambda: next(busy_states, False))
    compacted = 0

    class FakeTranscript:
        _needs_idle_compact = True

        async def compact_file(self) -> int:
            nonlocal compacted
            compacted += 1
            self._needs_idle_compact = False
            return 1024

    async def _run() -> None:
        stop = asyncio.Event()
        await _idle_compact_after_boot(
            handle, FakeTranscript(), stop, initial_delay_s=0.005, retry_delay_s=0.005
        )

    asyncio.run(_run())
    assert compacted == 1


def test_hydrate_image_refs_missing_digest_raises_attachment_missing(tmp_path: Path) -> None:
    from local_operator.session.errors import AttachmentMissing

    missing_digest = "f" * 32
    with pytest.raises(AttachmentMissing) as exc_info:
        asyncio.run(
            _hydrate_image_refs_inline(
                [{"digest": missing_digest, "mime_type": "image/png"}],
                root=tmp_path,
            )
        )
    assert missing_digest in exc_info.value.filename


def test_mega_condensed_run_uncollapsed_and_incremental_extension_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.session import condensed_projection as cp

    monkeypatch.setattr(cp, "MAX_CONDENSED_SINGLE_RUN_ROWS", 4)
    raw_rows = [
        cp.RawRunRow(
            seq=i,
            entry_id=f"r{i}",
            ts_s=1760000000.0 + i,
            record=cp.CondenseRecord(
                id=f"r{i}",
                seq=i,
                kind="user" if i == 0 else "assistant",
                text=f"msg {i}",
            ),
        )
        for i in range(7)
    ]
    base = cp.project_run(raw_rows[:5], settled=True, is_tail_run=True)
    assert base is not None
    assert base.settled is False and base.complete is False
    extended = cp.extend_uncollapsed_mega_run(base, raw_rows[5:])
    full = cp.project_run(raw_rows, settled=True, is_tail_run=True)
    assert extended == full


# ---------------------------------------------------------------------------
# Wave 1 review regression tests (B2, M2, M3, M4, M5, M6, M7, m1)
# ---------------------------------------------------------------------------


def test_wave1_adopt_file_colocates_sidecar_and_image_blocks_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from local_operator.session.errors import AttachmentMissing

    monkeypatch.delenv("LOP_SHARD_ATTACHMENTS", raising=False)
    store = AttachmentStore(tmp_path / "attachments")
    png = _tiny_png_bytes(10, 10)
    sha = hashlib.sha256(png).hexdigest()
    digest = sha[:32]
    shard = tmp_path / "attachments" / digest[:2]
    shard.mkdir(parents=True, exist_ok=True)
    (shard / f"{digest}.bin").write_bytes(png)
    staged = tmp_path / "staged.bin"
    staged.write_bytes(png)
    store.adopt_file(staged, "image/png", expected_sha256=sha)
    assert store.has(digest)
    assert (shard / f"{digest}.json").is_file()
    assert not (tmp_path / "attachments" / f"{digest}.json").exists()

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    with pytest.raises(AttachmentMissing):
        image_blocks([{"digest": "deadbeef" * 4, "mime_type": "image/png"}])
    pdf = store.put_bytes(b"%PDF-1.7 fake body", "application/pdf")
    assert pdf is not None
    with pytest.raises(ValueError, match="allowed image type"):
        image_blocks([{"digest": pdf.digest, "mime_type": "image/png"}])


def test_wave1_prefix_cache_crc_before_read_and_malformed_payloads(tmp_path: Path) -> None:
    import zlib

    sdir = tmp_path / "sessions" / SID
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    rows = [
        {
            "id": "m0",
            "ts": 1.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "a"}]},
        },
        {
            "id": "m1",
            "ts": 2.0,
            "type": "message",
            "payload": {"role": "assistant", "content": [{"type": "text", "text": "b"}]},
        },
        {
            "id": "cmp",
            "ts": 3.0,
            "type": "compaction",
            "payload": {"summary": "s", "first_kept_entry_id": "m1"},
        },
        {
            "id": "m2",
            "ts": 4.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "c"}]},
        },
    ]
    jpath.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8"
    )
    tx = Transcript(sdir)
    tx.close()
    cpath = prefix_cache.cache_path_for_session_dir(sdir)
    assert cpath is not None and cpath.is_file()
    orig = cpath.read_bytes()
    (hlen,) = struct.unpack_from("<I", orig, 8)
    hdr = json.loads(orig[12 : 12 + hlen])
    bstart = 12 + hlen
    i_end = bstart + hdr["offsets_len"] + hdr["lengths_len"] + hdr["ts_len"] + hdr["ids_z_len"]
    m_end = i_end + hdr["meta_z_len"]

    # Valid-CRC malformed compactions falls back cleanly instead of raising TypeError.
    bad_meta = json.loads(zlib.decompress(orig[i_end:m_end]))
    bad_meta["compactions"] = [123]
    bad_meta_z = zlib.compress(json.dumps(bad_meta).encode("utf-8"), 1)
    body1 = orig[bstart:i_end] + bad_meta_z + orig[m_end:]
    hdr1 = {**hdr, "meta_z_len": len(bad_meta_z), "body_crc32": zlib.crc32(body1) & 0xFFFFFFFF}
    nh1 = json.dumps(hdr1, separators=(",", ":")).encode("utf-8")
    cpath.write_bytes(b"LOPPFX01" + struct.pack("<I", len(nh1)) + nh1 + body1)
    tx1 = Transcript(sdir)
    assert [e.id for e in tx1.entries()] == ["m0", "m1", "cmp", "m2"]
    tx1.close()

    # Valid-CRC corrupt residue_z falls back cleanly instead of raising zlib.error lazily.
    body2 = orig[bstart:m_end] + b"not-valid-zlib"
    hdr2 = {
        **hdr,
        "residue_z_len": len(b"not-valid-zlib"),
        "body_crc32": zlib.crc32(body2) & 0xFFFFFFFF,
    }
    nh2 = json.dumps(hdr2, separators=(",", ":")).encode("utf-8")
    cpath.write_bytes(b"LOPPFX01" + struct.pack("<I", len(nh2)) + nh2 + body2)
    tx2 = Transcript(sdir)
    _ = tx2.history_projection()
    tx2.close()


@pytest.mark.asyncio
async def test_wave1_deferred_prefix_compact_reclaims_dead_bytes(tmp_path: Path) -> None:
    sdir = tmp_path / "sessions" / SID
    sdir.mkdir(parents=True, exist_ok=True)
    jpath = sdir / "transcript.jsonl"
    rows = [
        {
            "id": "d0",
            "ts": 1.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "B" * (800 * 1024)}]},
        },
        {
            "id": "d_dead",
            "ts": 2.0,
            "type": "custom",
            "payload": {"custom_type": "subagent_roster", "details": {"blob": "A" * (300 * 1024)}},
        },
        {
            "id": "d_keep",
            "ts": 3.0,
            "type": "custom",
            "payload": {"custom_type": "subagent_roster", "details": {"blob": "small"}},
        },
        {
            "id": "d1",
            "ts": 4.0,
            "type": "message",
            "payload": {"role": "assistant", "content": [{"type": "text", "text": "anchor"}]},
        },
        {
            "id": "cmp",
            "ts": 5.0,
            "type": "compaction",
            "payload": {"summary": "s", "first_kept_entry_id": "d1"},
        },
        {
            "id": "d2",
            "ts": 6.0,
            "type": "message",
            "payload": {"role": "user", "content": [{"type": "text", "text": "tail"}]},
        },
    ]
    jpath.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8"
    )
    before = jpath.stat().st_size
    tx = Transcript(sdir)
    try:
        assert tx._needs_idle_compact is True
        est = tx.reclaimable_bytes()
        assert est >= 300 * 1024
        reclaimed = await tx.compact_file()
        assert reclaimed == est
        assert jpath.stat().st_size == before - reclaimed
        assert tx._prefix is not None and tx._prefix.skip_bytes == 0
    finally:
        tx.close()
    # Reopen warm from refreshed prefix sidecar and verify exact entry list.
    tx_after = Transcript(sdir)
    try:
        assert [e.id for e in tx_after.entries()] == ["d0", "d_keep", "d1", "cmp", "d2"]
        assert tx_after.has_entry("d0") and tx_after.has_entry("d_keep")
        assert not tx_after.has_entry("d_dead")
    finally:
        tx_after.close()


def test_wave1_checkpoint_manifest_memo_race_and_watermark_torn_tail(tmp_path: Path) -> None:
    irm.reset_for_tests()
    jpath = _make_sample_journal(tmp_path, turns=1)
    idx1 = ti.refresh_index(tmp_path, SID)
    assert idx1 is not None
    assert irm.publish(tmp_path, SID, idx1) is not None
    # Seed memo on tok1, then append new user turn so header(prefix_ok=True) returns stale.
    assert irm.checkpoint_manifest(tmp_path, SID, prefix_ok=True).state == "ready"
    with jpath.open("ab") as fh:
        _write_row(
            fh,
            {
                "id": "u_race",
                "ts": 1760000999.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "race"}]},
            },
        )
    orig_read = irm._read
    published_tok2 = False

    def racing_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal published_tok2
        if not published_tok2:
            published_tok2 = True
            idx2 = ti.refresh_index(tmp_path, SID)
            assert idx2 is not None
            irm.publish(tmp_path, SID, idx2)
        return orig_read(*args, **kwargs)

    with patch.object(irm, "_read", side_effect=racing_read):
        raced = irm.checkpoint_manifest(tmp_path, SID, prefix_ok=True)
    assert raced.state == "ready"
    assert any(c["id"] == "u_race" for c in raced.value["checkpoints"])

    # Watermark torn trailing append preserves previous.sig["last_id"].
    sid_long = "10a900000001"
    sdir_long = tmp_path / "sessions" / sid_long
    sdir_long.mkdir(parents=True, exist_ok=True)
    lpath = sdir_long / "transcript.jsonl"
    with lpath.open("wb") as fh:
        _write_row(
            fh,
            {
                "id": "lu0",
                "ts": 1.0,
                "type": "message",
                "payload": {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            },
        )
        for i in range(280):
            _write_row(
                fh,
                {
                    "id": f"lc{i}",
                    "ts": 2.0 + i,
                    "type": "custom",
                    "payload": {"custom_type": "session_spend.v1", "details": {"usd": 0.0}},
                },
            )
    l_idx1 = ti.refresh_index(tmp_path, sid_long)
    assert l_idx1 is not None and l_idx1.scan.watermark_offset is not None
    assert l_idx1.sig["last_id"] == "lc279"
    with lpath.open("ab") as fh:
        fh.write(b'{"id":"torn","ts":999')
    l_idx2 = ti._scan_incremental(lpath, l_idx1, None)
    assert l_idx2.sig["last_id"] == "lc279"
    assert l_idx2.coverage["last_id"] == "lc279"


@pytest.mark.asyncio
async def test_wave1_session_hydrates_before_message_start_and_emits_agent_end_on_fail(
    tmp_path: Path,
) -> None:
    from local_operator.harness.types import AgentEndEvent, MessageStartEvent, ModelSpec
    from local_operator.session.session import Session

    sdir = tmp_path / "sessions" / SID
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "transcript.jsonl").write_bytes(b"")
    tx = Transcript(sdir)
    assert tx._attachments is not None
    img_ref = tx._attachments.put_bytes(_tiny_png_bytes(8, 8), "image/png")
    assert img_ref is not None

    async def noop_stream(*_a: Any, **_kw: Any):
        if False:
            yield None

    spec = ModelSpec(
        provider="test",
        model_id="noop",
        display_name="Noop",
        context_window=8192,
        max_output_tokens=1024,
        supports_images=True,
    )
    sess = Session(
        transcript=tx,
        model=spec,
        tools=[],
        stream_fn=noop_stream,
        system_blocks_provider=lambda: [],
    )
    wire_imgs: list[dict[str, Any]] = []
    sess.subscribe(
        lambda ev: wire_imgs.extend(
            b
            for b in ev.model_dump()["message"]["content"]
            if isinstance(ev, MessageStartEvent)
            and getattr(ev.message, "role", None) == "user"
            and b.get("type") == "image"
        )
    )
    deferred = ImageContent(
        data="", mime_type="image/png", digest=img_ref.digest, byte_len=img_ref.bytes
    )
    admitted: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    with patch.object(sess, "_ensure_selected_model", new=AsyncMock(return_value=None)):
        try:
            await sess.prompt("hi", images=[deferred], admitted=admitted)
        except Exception:
            pass
    assert admitted.done()
    assert wire_imgs and len(wire_imgs[0]["data"]) > 0
    tx.close()

    # Post-admission failure in _ensure_selected_model emits terminal AgentEndEvent.
    sdir2 = tmp_path / "sessions" / "fa1100000001"
    sdir2.mkdir(parents=True, exist_ok=True)
    (sdir2 / "transcript.jsonl").write_bytes(b"")
    tx2 = Transcript(sdir2)
    sess2 = Session(
        transcript=tx2,
        model=spec,
        tools=[],
        stream_fn=noop_stream,
        system_blocks_provider=lambda: [],
    )
    events: list[Any] = []
    sess2.subscribe(events.append)
    adm2: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    with patch.object(sess2, "_ensure_selected_model", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            await sess2.prompt("fail", admitted=adm2)
    tx2.close()
    assert adm2.done()
    end_events = [e for e in events if isinstance(e, AgentEndEvent)]
    assert end_events and end_events[-1].error == "boom"
