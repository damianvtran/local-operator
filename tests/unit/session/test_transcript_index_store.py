"""The incremental index store: snapshot + checksummed delta + small head.

WHY THESE TESTS EXIST. ``write_index`` used to serialise the WHOLE derived
document on every refresh; on a real 470 MB journal that was 62.9 MB per
one-row append. The store publishes only the re-derived suffix as a delta frame
and commits by replacing a small head. These tests pin what that must not cost:
every reader still sees exactly the document a whole write would have produced
(paging/tail order, search docs, rows/ranges), a torn delta is never read, a
damaged committed frame sends the reader to a rescan rather than a wrong answer,
a concurrent reader always sees one whole publication, and an existing v8
document migrates without a forced rebuild.

The store only engages above ``_STORE_MIN_BYTES``; the fixture lowers it so a
small synthetic journal exercises the real path.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest

from local_operator.session import batched_json
from local_operator.session import transcript_index as ti

SID = "aabbccddee02"


@pytest.fixture(autouse=True)
def _store(monkeypatch):
    ti._reset_for_tests()
    monkeypatch.setattr(ti, "_STORE_MIN_BYTES", 0)
    yield
    ti._reset_for_tests()


def _journal(root: Path) -> Path:
    return root / "sessions" / SID / "transcript.jsonl"


def _rows(start: int, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for turn in range(start, start + count):
        rows.append(
            {
                "id": f"u{turn:05d}",
                "ts": float(turn),
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "user",
                    "content": [{"text": f"question {turn} needle{turn}"}],
                },
            }
        )
        rows.append(
            {
                "id": f"a{turn:05d}",
                "ts": turn + 0.5,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "assistant",
                    "content": [{"text": f"answer {turn}"}],
                },
            }
        )
    return rows


def _append(root: Path, rows: list[dict[str, Any]]) -> None:
    path = _journal(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def _comparable(index: ti.TranscriptIndex) -> dict[str, Any]:
    """Everything a reader consumes, minus the per-scan lineage token."""
    document = ti._document(index)
    document.pop("journal_generation")
    document["journal_ranges"] = {k: list(v) for k, v in index.journal_ranges.items()}
    return json.loads(json.dumps(document))


def _full_scan(root: Path) -> ti.TranscriptIndex:
    return ti._scan_full(_journal(root), None)


def _store_of(root: Path) -> dict[str, Any] | None:
    head = json.loads(ti.index_path(root, SID).read_text())
    return head.get("store")


def _cold(root: Path) -> ti.TranscriptIndex | None:
    """A reader in ANOTHER process: no parse memo, only the disk."""
    with ti._PARSED_LOCK:
        ti._PARSED.clear()
    return ti.read_index(root, SID)


def test_appends_publish_frames_and_a_cold_reader_sees_the_full_scan(tmp_path):
    _append(tmp_path, _rows(0, 40))
    assert ti.refresh_index(tmp_path, SID) is not None
    store = _store_of(tmp_path)
    assert store is not None and store["frames"] == 0, "the first build is a snapshot"
    head_bytes = []
    for step in range(5):
        _append(tmp_path, _rows(40 + step, 1))
        assert ti.refresh_index(tmp_path, SID) is not None
        head_bytes.append(ti.index_path(tmp_path, SID).stat().st_size)
    store = _store_of(tmp_path)
    assert store is not None and store["frames"] == 5, store
    # The commit point stays a few hundred bytes however long the history is.
    assert max(head_bytes) < 2048, head_bytes
    cold = _cold(tmp_path)
    assert cold is not None
    assert _comparable(cold) == _comparable(_full_scan(tmp_path))


def test_tail_paging_order_and_search_docs_survive_the_store(tmp_path):
    _append(tmp_path, _rows(0, 30))
    ti.refresh_index(tmp_path, SID)
    for step in range(3):
        _append(tmp_path, _rows(30 + 2 * step, 2))
        ti.refresh_index(tmp_path, SID)
    cold = _cold(tmp_path)
    assert cold is not None
    # Ordering: the rail and the tail anchor read checkpoints/messages by seq.
    seqs = [m.seq for m in cold.messages]
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))
    assert [c.seq for c in cold.checkpoints] == sorted(c.seq for c in cold.checkpoints)
    # Paging from the tail: the last page's ids map to the journal ordinals the
    # full scan assigns, and their byte spans are the same.
    full = _full_scan(tmp_path)
    tail_ids = [m.id for m in cold.messages[-10:]]
    assert [cold.journal_rows[i] for i in tail_ids] == [full.journal_rows[i] for i in tail_ids]
    assert [cold.journal_ranges[i] for i in tail_ids] == [full.journal_ranges[i] for i in tail_ids]
    # Search reads MessageDoc text: a needle from a frame-only row is found.
    assert any("needle35" in m.text for m in cold.messages)
    assert cold.scan == full.scan


def test_a_torn_delta_tail_is_ignored_and_the_next_append_repairs_it(tmp_path):
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    _append(tmp_path, _rows(20, 1))
    ti.refresh_index(tmp_path, SID)
    store = _store_of(tmp_path)
    assert store is not None and store["frames"] == 1
    delta = ti._store_paths(ti._index_dir(tmp_path), SID, store)[1]
    # A writer died mid-append: bytes past the committed length, never headed.
    with delta.open("ab") as handle:
        handle.write(b'99999 deadbeef\n{"keep":')
    before = _cold(tmp_path)
    assert before is not None and before.coverage["last_id"] == "a00020"
    _append(tmp_path, _rows(21, 1))
    assert ti.refresh_index(tmp_path, SID) is not None
    store = _store_of(tmp_path)
    assert store is not None and store["frames"] == 2
    assert delta.stat().st_size == store["length"], "the torn tail was not truncated"
    cold = _cold(tmp_path)
    assert cold is not None
    assert _comparable(cold) == _comparable(_full_scan(tmp_path))


def test_a_crash_before_the_head_commit_serves_the_previous_publication(tmp_path, monkeypatch):
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    committed = ti.index_path(tmp_path, SID).read_bytes()
    _append(tmp_path, _rows(20, 1))
    real_replace = Path.replace

    def crash(self, target):
        if Path(target) == ti.index_path(tmp_path, SID):
            raise OSError("simulated crash before the head replace")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", crash)
    ti.refresh_index(tmp_path, SID)  # frame durable, head never replaced
    monkeypatch.setattr(Path, "replace", real_replace)
    assert ti.index_path(tmp_path, SID).read_bytes() == committed
    old = _cold(tmp_path)
    assert old is not None and old.coverage["last_id"] == "a00019"
    # The next refresh re-derives the same suffix over the orphaned frame bytes.
    rebuilt = ti.refresh_index(tmp_path, SID)
    assert rebuilt is not None
    cold = _cold(tmp_path)
    assert cold is not None
    assert _comparable(cold) == _comparable(_full_scan(tmp_path))


def test_a_damaged_committed_frame_is_unusable_and_the_refresh_rebuilds(tmp_path):
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    _append(tmp_path, _rows(20, 1))
    ti.refresh_index(tmp_path, SID)
    store = _store_of(tmp_path)
    assert store is not None
    delta = ti._store_paths(ti._index_dir(tmp_path), SID, store)[1]
    data = bytearray(delta.read_bytes())
    data[-5] ^= 0x01  # flip a bit INSIDE the committed frame body
    delta.write_bytes(bytes(data))
    assert _cold(tmp_path) is None, "a frame failing its CRC must never be served"
    rebuilt = ti.refresh_index(tmp_path, SID)
    assert rebuilt is not None
    assert _comparable(rebuilt) == _comparable(_full_scan(tmp_path))
    assert _cold(tmp_path) is not None


def test_a_missing_snapshot_is_unusable_not_a_crash(tmp_path):
    _append(tmp_path, _rows(0, 10))
    ti.refresh_index(tmp_path, SID)
    store = _store_of(tmp_path)
    assert store is not None
    ti._store_paths(ti._index_dir(tmp_path), SID, store)[0].unlink()
    assert _cold(tmp_path) is None
    assert ti.refresh_index(tmp_path, SID) is not None
    assert _cold(tmp_path) is not None


def test_a_concurrent_reader_always_sees_one_whole_publication(tmp_path):
    _append(tmp_path, _rows(0, 30))
    ti.refresh_index(tmp_path, SID)
    stop = threading.Event()
    seen: list[tuple[int, int]] = []
    errors: list[BaseException] = []

    def reader():
        while not stop.is_set():
            try:
                raw = ti._read_raw(tmp_path, SID)  # never the memo: always the disk
                index = ti._index_from_raw(raw)
                if index is None:
                    errors.append(AssertionError("a reader saw an unusable publication"))
                    return
                # A whole publication: the scan's row total matches its facts and
                # every message's ordinal is a known row.
                assert index.scan.rows == len(index.source_projection_facts)
                assert all(index.journal_rows.get(m.id) == m.seq for m in index.messages)
                seen.append((index.scan.rows, len(index.messages)))
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)
                return

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        for step in range(25):
            _append(tmp_path, _rows(30 + step, 1))
            ti.refresh_index(tmp_path, SID)
    finally:
        stop.set()
        thread.join(10)
    assert not errors, errors[:1]
    assert seen, "the reader never completed a read"


def test_compaction_folds_the_delta_into_a_new_snapshot_and_retires_the_old(tmp_path, monkeypatch):
    monkeypatch.setattr(ti, "_DELTA_COMPACT_FRAMES", 3)
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    first = _store_of(tmp_path)
    assert first is not None
    for step in range(4):
        _append(tmp_path, _rows(20 + step, 1))
        ti.refresh_index(tmp_path, SID)
    store = _store_of(tmp_path)
    assert store is not None and store["snapshot"] != first["snapshot"]
    assert store["frames"] <= 1
    names = sorted(p.name for p in ti._index_dir(tmp_path).iterdir())
    assert not any(first["snapshot"] in name for name in names), names
    assert len([n for n in names if ".snap." in n]) == 1, names
    assert len([n for n in names if ".delta." in n]) <= 1, names
    cold = _cold(tmp_path)
    assert cold is not None
    assert _comparable(cold) == _comparable(_full_scan(tmp_path))


def test_a_classic_v8_document_migrates_by_link_without_a_rebuild(tmp_path, monkeypatch):
    """Migration: an existing whole document reads as before, and the first
    append links it as the snapshot instead of re-serialising it."""
    _append(tmp_path, _rows(0, 20))
    monkeypatch.setattr(ti, "_STORE_MIN_BYTES", 1 << 40)  # write the classic layout
    ti.refresh_index(tmp_path, SID)
    path = ti.index_path(tmp_path, SID)
    classic = json.loads(path.read_text())
    assert "store" not in classic and classic["version"] == ti.TRANSCRIPT_INDEX_VERSION
    old_inode = path.stat().st_ino
    monkeypatch.setattr(ti, "_STORE_MIN_BYTES", 0)
    ti._reset_for_tests()  # a fresh process after the upgrade
    assert ti.read_index(tmp_path, SID) is not None, "the v8 document must still read"
    scans: list[int] = []
    real_full = ti._scan_full
    monkeypatch.setattr(ti, "_scan_full", lambda *a: scans.append(1) or real_full(*a))
    _append(tmp_path, _rows(20, 1))
    assert ti.refresh_index(tmp_path, SID) is not None
    assert scans == [], "migration forced a full rescan"
    store = _store_of(tmp_path)
    assert store is not None and store["frames"] == 1
    snapshot = ti._store_paths(ti._index_dir(tmp_path), SID, store)[0]
    assert snapshot.stat().st_ino == old_inode, "the snapshot is the linked v8 file"
    cold = _cold(tmp_path)
    assert cold is not None
    assert _comparable(cold) == _comparable(_full_scan(tmp_path))


def test_a_naming_patch_rewrites_only_the_head(tmp_path):
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    _append(tmp_path, _rows(20, 1))
    ti.refresh_index(tmp_path, SID)
    before = _store_of(tmp_path)
    assert ti.patch_naming(tmp_path, SID, {"u00003": {"name": "Named", "summary": "s"}})
    after = _store_of(tmp_path)
    assert after == before, "a naming-only write appended or compacted"
    cold = _cold(tmp_path)
    assert cold is not None and cold.naming["items"]["u00003"]["name"] == "Named"


def test_the_receipt_names_the_head_and_moves_on_every_publication(tmp_path):
    """``_publication_identity`` (patch_naming's compare-and-merge receipt) is the
    HEAD's identity, so it moves on a frame-only publication exactly as it moved
    on a whole rewrite."""
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    first = ti._read_raw(tmp_path, SID)
    assert first is not None
    _append(tmp_path, _rows(20, 1))
    ti.refresh_index(tmp_path, SID)
    second = ti._read_raw(tmp_path, SID)
    assert second is not None
    st = ti.index_path(tmp_path, SID).stat()
    assert second["_publication_identity"] == (st.st_ino, st.st_size, st.st_mtime_ns)
    assert first["_publication_identity"] != second["_publication_identity"]
    served = ti.read_index(tmp_path, SID)
    assert served is not None
    assert served.publication_identity == second["_publication_identity"]


def test_the_resume_head_prices_hydration_from_the_store(tmp_path):
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    _append(tmp_path, _rows(20, 1))
    ti.refresh_index(tmp_path, SID)
    store = _store_of(tmp_path)
    assert store is not None
    head = ti._read_resume_head(tmp_path, SID)
    assert head is not None
    head_bytes = ti.index_path(tmp_path, SID).stat().st_size
    assert head[3] == head_bytes + store["snapshot_bytes"] + store["length"]


def test_sweep_missing_reclaims_store_files_of_deleted_sessions_only(tmp_path):
    _append(tmp_path, _rows(0, 10))
    ti.refresh_index(tmp_path, SID)
    directory = ti._index_dir(tmp_path)
    orphan = directory / f"deadbeef0001.snap.{'0' * 32}.snapshot"
    orphan.write_text("{}")
    live = sorted(p.name for p in directory.iterdir() if p.name != orphan.name)
    ti._sweep_missing(tmp_path)
    assert not orphan.exists()
    assert sorted(p.name for p in directory.iterdir()) == live


def test_a_shrunk_journal_rebuilds_into_a_fresh_snapshot(tmp_path):
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    first = _store_of(tmp_path)
    path = _journal(tmp_path)
    lines = path.read_text().splitlines(keepends=True)
    temp = path.with_suffix(".rewrite")
    temp.write_text("".join(lines[:10]))
    os.replace(temp, path)  # compact_file's shape: a NEW inode
    rebuilt = ti.refresh_index(tmp_path, SID)
    assert rebuilt is not None
    store = _store_of(tmp_path)
    assert store is not None and first is not None and store["snapshot"] != first["snapshot"]
    cold = _cold(tmp_path)
    assert cold is not None
    assert _comparable(cold) == _comparable(_full_scan(tmp_path))


def _origin_main_sweep(config_dir: Path) -> None:
    """VERBATIM predicate of ``_sweep_missing`` as shipped before the store
    (origin/main 756d853a4bf, transcript_index.py): every older build that can
    still be running beside this one sweeps the shared cache directory so."""
    entries = list((config_dir / "cache" / "transcript_index").iterdir())
    sessions = config_dir / "sessions"
    for entry in entries:
        if entry.suffix != ".json":
            continue
        try:
            if not (sessions / entry.stem).is_dir():
                entry.unlink()
        except OSError:
            continue


def test_an_old_builds_sweep_leaves_store_files_alone(tmp_path):
    """Review R2 / QA Q1: a pre-store build's full scan must not strip snapshots."""
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    _append(tmp_path, _rows(20, 1))
    ti.refresh_index(tmp_path, SID)
    store = _store_of(tmp_path)
    assert store is not None and store["frames"] == 1
    snapshot, delta = ti._store_paths(ti._index_dir(tmp_path), SID, store)
    _origin_main_sweep(tmp_path)
    assert snapshot.exists() and delta.exists(), "an old build's sweep deleted the store"
    cold = _cold(tmp_path)
    assert cold is not None
    assert _comparable(cold) == _comparable(_full_scan(tmp_path))


def test_a_read_only_probe_does_not_retain_a_parse(tmp_path):
    """Review R1: probes/reads hit the memo but never fill it (memory)."""
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    with ti._PARSED_LOCK:
        ti._PARSED.clear()
    assert ti.probe_index(tmp_path, SID).state == "ready"
    assert ti.read_index(tmp_path, SID) is not None
    assert ti.patch_naming(tmp_path, SID, {"u00001": {"name": "n", "summary": "s"}})
    with ti._PARSED_LOCK:
        # patch_naming PUBLISHES, so its write is remembered; the reads are not.
        assert len(ti._PARSED) <= 1
        ti._PARSED.clear()
    assert ti.probe_index(tmp_path, SID).state == "ready"
    assert ti.read_index(tmp_path, SID) is not None
    with ti._PARSED_LOCK:
        assert not ti._PARSED, "a read-only probe retained a whole parsed index"


def test_a_missing_delta_with_committed_bytes_resnapshots_instead_of_padding(tmp_path):
    """Review R5: never append after zero padding to a vanished delta."""
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    _append(tmp_path, _rows(20, 1))
    ti.refresh_index(tmp_path, SID)
    store = _store_of(tmp_path)
    assert store is not None and store["length"] > 0
    ti._store_paths(ti._index_dir(tmp_path), SID, store)[1].unlink()
    _append(tmp_path, _rows(21, 1))
    assert ti.refresh_index(tmp_path, SID) is not None
    fresh = _store_of(tmp_path)
    assert fresh is not None and fresh["snapshot"] != store["snapshot"] and fresh["frames"] == 0
    cold = _cold(tmp_path)
    assert cold is not None
    assert _comparable(cold) == _comparable(_full_scan(tmp_path))


def test_an_orphaned_staged_snapshot_is_reclaimed(tmp_path):
    """Review R4: a dead writer's staged snapshot does not leak forever."""
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    directory = ti._index_dir(tmp_path)
    dead = directory / f"{SID}.snap.{'a' * 32}.snapshot.999999999.tmp"
    dead.write_text("partial")
    other = directory / f"deadbeef0002.snap.{'b' * 32}.snapshot.999999999.tmp"
    other.write_text("partial")
    # Force a moved publication (rebuild) so _retire runs for this session.
    path = _journal(tmp_path)
    temp = path.with_suffix(".rewrite")
    temp.write_text(path.read_text())
    os.replace(temp, path)
    assert ti.refresh_index(tmp_path, SID) is not None
    assert not dead.exists(), "a dead pid's staged snapshot survived"
    assert other.exists(), "another session's staged file was touched"


def test_frame_exactness_rejects_a_kept_id_that_moved_below_the_cut():
    """Q3's O(suffix) check must still refuse what the O(history) one refused."""

    def fact(id_: str, seq: int) -> dict[str, Any]:
        return {"id": id_, "seq": seq, "source_class": "plain_message", "flags": []}

    def index(facts: list[dict[str, Any]]) -> ti.TranscriptIndex:
        rows = {f["id"]: f["seq"] for f in facts}
        return ti.TranscriptIndex(
            checkpoints=[],
            messages=[],
            sig={"size": 100, "mtime": 1.0, "inode": 7, "last_id": facts[-1]["id"]},
            coverage={},
            naming={},
            scan=ti.ScanState(rows=len(facts), offset=100, window_offset=0, window_rows=0),
            journal_rows=rows,
            journal_ranges={k: (v, v + 1) for k, v in rows.items()},
            source_projection_facts=facts,
        )

    base = index([fact("a", 0), fact("b", 1), fact("x", 2)])
    grown = index([fact("a", 0), fact("b", 1), fact("x", 2), fact("c", 3)])
    frame = ti._delta_frame(base, grown)
    assert ti._frame_is_exact(base, grown, frame)
    # A suffix rewrite that keeps the ordinals below the cut is exact too, and
    # applying it reproduces the rewritten map.
    rewritten = index([fact("a", 0), fact("b", 1), fact("c", 2)])
    frame = ti._delta_frame(base, rewritten)
    assert frame["keep"]["rows"] == 2 and ti._frame_is_exact(base, rewritten, frame)
    applied = json.loads(json.dumps(ti._document(base)))
    ti._apply_frame(applied, json.loads(json.dumps(frame)))
    assert applied["journal_rows"] == rewritten.journal_rows
    # The shape the count exists for: ``a`` recurs past the cut in ``base`` (its
    # LAST ordinal is 2), and in ``index`` only its ordinal-0 row survives.
    # Applying the frame would drop ``a`` entirely, so exactness must refuse.
    dup = index([fact("a", 0), fact("b", 1), fact("a", 2)])
    survivor = index([fact("a", 0), fact("b", 1), fact("c", 2)])
    frame = ti._delta_frame(dup, survivor)
    assert frame["keep"]["rows"] == 2
    assert not ti._frame_is_exact(dup, survivor, frame)
    # Review round 2 (R2-m1): a kept id recurring in the tail must not balance a
    # dropped one. ``a`` survives only below the cut, while ``b`` reappears.
    base2 = index([fact("a", 0), fact("b", 1), fact("a", 2)])
    new2 = index([fact("a", 0), fact("b", 1), fact("c", 2), fact("b", 3)])
    frame = ti._delta_frame(base2, new2)
    assert frame["keep"]["rows"] == 2
    assert not ti._frame_is_exact(base2, new2, frame), "a count-cancelled frame was accepted"


def test_a_cold_process_naming_patch_writes_only_the_head(tmp_path):
    """Review round 2 (R2-M1): no memo (fresh process, or another process
    published last) must not turn a naming patch into a whole snapshot write."""
    _append(tmp_path, _rows(0, 30))
    ti.refresh_index(tmp_path, SID)
    _append(tmp_path, _rows(30, 1))
    ti.refresh_index(tmp_path, SID)
    before = _store_of(tmp_path)
    assert before is not None and before["frames"] == 1
    snapshot = ti._store_paths(ti._index_dir(tmp_path), SID, before)[0]
    snapshot_inode = snapshot.stat().st_ino
    ti._reset_for_tests()  # a cold process: nothing memoised
    assert ti.read_index(tmp_path, SID) is not None  # a read-only look first
    assert ti.patch_naming(tmp_path, SID, {"u00004": {"name": "Cold", "summary": "s"}})
    after = _store_of(tmp_path)
    assert after == before, "a cold naming patch rewrote the snapshot or delta"
    assert snapshot.stat().st_ino == snapshot_inode
    snapshots = [
        p
        for p in ti._index_dir(tmp_path).iterdir()
        if p.name.endswith((".snapshot", ".snapshot.zst", ".snapshot.gz"))
    ]
    assert snapshots == [snapshot]
    cold = _cold(tmp_path)
    assert cold is not None and cold.naming["items"]["u00004"]["name"] == "Cold"


def test_snapshot_compression_roundtrip_and_legacy_snapshot_cleanup(tmp_path):
    """Snapshots write .snapshot.zst (3.14+) or .snapshot zlib-1 (<3.14), read legacy
    .snapshot transparently, and clean up legacy .snapshot files on rewrite."""
    import sys

    _append(tmp_path, _rows(0, 20))
    assert ti.refresh_index(tmp_path, SID) is not None
    store = _store_of(tmp_path)
    assert store is not None
    snap_path, _delta = ti._store_paths(ti._index_dir(tmp_path), SID, store)
    if sys.version_info >= (3, 14):
        assert store["encoding"] == "zstd"
        assert snap_path.name.endswith(".snapshot.zst")
    else:
        assert store["encoding"] == "zlib"
        assert snap_path.name.endswith(".snapshot")
    assert snap_path.exists()

    # Craft a legacy zlib-encoded .snapshot file + head and verify transparent read.
    import zlib

    full_doc = ti._document(_full_scan(tmp_path))
    legacy_id = "f" * 32
    legacy_snap = ti._index_dir(tmp_path) / f"{SID}.snap.{legacy_id}.snapshot"
    legacy_body = json.dumps(full_doc, separators=(",", ":")).encode("utf-8")
    legacy_snap.write_bytes(zlib.compress(legacy_body, 1))
    head = json.loads(ti.index_path(tmp_path, SID).read_text())
    head["store"]["snapshot"] = legacy_id
    head["store"]["encoding"] = "zlib"
    head["store"]["frames"] = 0
    head["store"]["length"] = 0
    head["store"].pop("compact", None)
    ti.index_path(tmp_path, SID).write_text(json.dumps(head))
    ti._reset_for_tests()
    loaded_legacy = ti.read_index(tmp_path, SID)
    assert loaded_legacy is not None
    assert _comparable(loaded_legacy) == _comparable(_full_scan(tmp_path))

    # Rewrite via new inode (compact_file shape) -> replaces with new compressed snapshot
    # AND retires the legacy .snapshot file.
    path = _journal(tmp_path)
    tmp_j = path.with_suffix(".rewrite")
    tmp_j.write_text(path.read_text())
    os.replace(tmp_j, path)
    assert ti.refresh_index(tmp_path, SID) is not None
    assert not legacy_snap.exists(), "legacy .snapshot must be cleaned on rewrite"


def test_evict_transcript_index_cache_enforces_lru_and_skips_active_build_lock(tmp_path):
    """512 MiB LRU eviction drops oldest idle sessions first, holds build/publish
    locks while unlinking, skips locked sessions, and never unlinks lock files."""
    from local_operator.procstate import O_BINARY
    from local_operator.wakes.lock import _try_lock, _unlock

    index_dir = ti._index_dir(tmp_path)
    index_dir.mkdir(parents=True, exist_ok=True)
    rm_dir = index_dir / "read-models"
    rm_dir.mkdir(parents=True, exist_ok=True)

    now = 1_750_000_000.0
    specs = [
        ("s_oldest_locked", now - 4000),
        ("s_oldest_pub_locked", now - 3000),
        ("s_old_idle", now - 2000),
        ("s_mid_idle", now - 1000),
        ("s_newest", now - 10),
    ]
    for sid, mtime in specs:
        head = index_dir / f"{sid}.json"
        snap = index_dir / f"{sid}.snap.{'a' * 32}.snapshot.zst"
        head.write_bytes(b"h" * 100)
        snap.write_bytes(b"s" * 500)
        os.utime(head, (mtime, mtime))
        os.utime(snap, (mtime, mtime))
        s_rm = rm_dir / sid
        s_rm.mkdir(parents=True, exist_ok=True)
        rm_file = s_rm / "abc.sqlite"
        rm_file.write_bytes(b"r" * 400)
        os.utime(rm_file, (mtime, mtime))

    # Hold an active .build.lock on s_oldest_locked AND an active .publish.lock
    # on s_oldest_pub_locked.
    build_lock = index_dir / "s_oldest_locked.build.lock"
    pub_lock = index_dir / "s_oldest_pub_locked.publish.lock"
    bfd = os.open(build_lock, os.O_CREAT | os.O_RDWR | O_BINARY, 0o600)
    pfd = os.open(pub_lock, os.O_CREAT | os.O_RDWR | O_BINARY, 0o600)
    try:
        assert _try_lock(bfd)
        assert _try_lock(pfd)
        try:
            # Each session holds 1,000 bytes (5,000 total). Budget 3,200 -> evict 2 idle
            # oldest (s_old_idle, s_mid_idle) while preserving both locked sessions and s_newest!
            removed = ti.evict_transcript_index_cache(tmp_path, max_bytes=3200)
        finally:
            _unlock(pfd)
            _unlock(bfd)
    finally:
        os.close(pfd)
        os.close(bfd)

    assert removed == 6
    assert (index_dir / "s_oldest_locked.json").exists(), "build-locked session must be skipped"
    assert (
        index_dir / "s_oldest_pub_locked.json"
    ).exists(), "publish-locked session must be skipped"
    assert (index_dir / "s_newest.json").exists(), "newest session must remain under cap"
    assert not (index_dir / "s_old_idle.json").exists()
    assert not (rm_dir / "s_old_idle" / "abc.sqlite").exists()
    assert not (index_dir / "s_mid_idle.json").exists()
    assert (rm_dir / "s_old_idle").is_dir(), "eviction must leave directories in place"
    assert (index_dir / "s_old_idle.build.lock").exists(), "lock files must never be unlinked"
    assert (index_dir / "s_old_idle.publish.lock").exists(), "lock files must never be unlinked"


# ---------------------------------------------------------------------------
# Two processes publish one session's index: its runtime and the desktop server
# ---------------------------------------------------------------------------


@contextmanager
def _another_process() -> Iterator[None]:
    """Run the body with no parse memo, then give this process its own back."""
    with ti._PARSED_LOCK:
        mine = (dict(ti._PARSED), dict(ti._PARSED_SIZES), ti._PARSED_BYTES)
        ti._PARSED.clear()
        ti._PARSED_SIZES.clear()
        ti._PARSED_BYTES = 0
    try:
        yield
    finally:
        with ti._PARSED_LOCK:
            for live, kept in ((ti._PARSED, mine[0]), (ti._PARSED_SIZES, mine[1])):
                live.clear()
                live.update(kept)  # type: ignore[arg-type]
            ti._PARSED_BYTES = mine[2]


def _whole_decode(root: Path) -> ti.TranscriptIndex | None:
    with _another_process():
        return ti.read_index(root, SID)


@pytest.fixture
def decodes(monkeypatch) -> list[str]:
    """Every whole-document decode made while the test runs.

    A compaction replaces the snapshot, which rightly costs one; these snapshots are so
    small that a few frames would trigger it, so only the tests about it allow it.
    """
    monkeypatch.setattr(ti, "_DELTA_COMPACT_FRACTION", 100.0)
    seen: list[str] = []
    real = ti._read_raw
    monkeypatch.setattr(ti, "_read_raw", lambda *a: seen.append("decode") or real(*a))
    return seen


def _row(id_: str, **payload: Any) -> dict[str, Any]:
    type_ = payload.pop("type", "message")
    return {"id": id_, "ts": 9.0, "type": type_, "payload": payload}


def _assistant(id_: str, text: str = "", *calls: str) -> dict[str, Any]:
    return _row(
        id_,
        kind="message",
        role="assistant",
        content=[{"text": text}] if text else [],
        tool_calls=[{"id": call, "name": "bash", "arguments": {}} for call in calls],
    )


def _result(id_: str, call: str) -> dict[str, Any]:
    return _row(id_, kind="message", role="tool", tool_call_id=call, content=[{"text": "ok"}])


APPENDS: dict[str, list[list[dict[str, Any]]]] = {
    "one turn": [_rows(20, 1)],
    "one row at a time": [[row] for row in _rows(20, 3)],
    "tool calls answered later": [
        [_assistant("t1", "", "c1", "c2")],
        [_result("r1", "c1")],
        [_result("r2", "c2"), _assistant("t2", "done")],
    ],
    "a pruned row": [[_row("p1", type="prune", target="a00003")]],
    "a compaction that re-anchors": [
        [
            _row(
                "k1",
                type="compaction",
                summary="earlier work",
                first_kept_entry_id="u00018",
                preserved_user_turns=[{"id": "u00002"}],
            )
        ],
        _rows(20, 2),
    ],
    "an id written again": [[_rows(5, 1)[0]], _rows(20, 1)],
    "an unknown row": [[_row("x1", type="custom", custom_type="later.v9")], _rows(20, 1)],
}


@pytest.mark.parametrize("shape", sorted(APPENDS))
def test_another_writers_publications_are_caught_up_exactly(tmp_path, decodes, shape):
    """The server must not decode the whole index because a runtime appended to it.

    That decode costs ~1 s of GIL per 90k rows and was the server's longest pause.
    What replaces it has to be the same index, tables and derived views alike.
    """
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    for rows in APPENDS[shape]:
        with _another_process():
            _append(tmp_path, rows)
            ti.refresh_index(tmp_path, SID)
        decodes.clear()
        mine = ti.refresh_index(tmp_path, SID)
        assert decodes == []
        whole = _whole_decode(tmp_path)
        assert mine is not None and whole is not None
        assert _comparable(mine) == _comparable(whole) == _comparable(_full_scan(tmp_path))
        assert mine.source_views == whole.source_views
        assert mine.publication_identity == whole.publication_identity
        assert mine.journal_generation == whole.journal_generation


def test_many_foreign_frames_and_a_naming_write_are_caught_up_at_once(tmp_path, decodes):
    _append(tmp_path, _rows(0, 20))
    before = ti.refresh_index(tmp_path, SID)
    assert before is not None
    kept = _comparable(before)
    with _another_process():
        for turn in range(20, 45):
            _append(tmp_path, _rows(turn, 1))
            ti.refresh_index(tmp_path, SID)
        items = {"u00003": {"name": "Third question"}}
        assert ti.patch_naming(tmp_path, SID, items)
    decodes.clear()
    mine = ti.read_index(tmp_path, SID)
    assert decodes == []
    whole = _whole_decode(tmp_path)
    assert mine is not None and whole is not None
    assert "u00003" in mine.naming["items"]
    assert _comparable(mine) == _comparable(whole)
    assert mine.source_views == whole.source_views
    assert _comparable(before) == kept, "an index already handed out must not change"


def test_two_writers_taking_turns_never_decode_the_whole_index(tmp_path, decodes):
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    first = _store_of(tmp_path)
    assert first is not None
    with _another_process():
        ti.refresh_index(tmp_path, SID)
        theirs = (dict(ti._PARSED), dict(ti._PARSED_SIZES), ti._PARSED_BYTES)
    decodes.clear()
    for turn in range(20, 32):
        _append(tmp_path, _rows(turn, 1))
        if turn % 2:
            ti.refresh_index(tmp_path, SID)
            continue
        with _another_process():
            ti._PARSED.update(theirs[0])
            ti._PARSED_SIZES.update(theirs[1])
            ti._PARSED_BYTES = theirs[2]
            ti.refresh_index(tmp_path, SID)
            theirs = (dict(ti._PARSED), dict(ti._PARSED_SIZES), ti._PARSED_BYTES)
    mine = ti.refresh_index(tmp_path, SID)
    assert decodes == []
    store = _store_of(tmp_path)
    assert store is not None and store["snapshot"] == first["snapshot"]
    assert mine is not None and _comparable(mine) == _comparable(_full_scan(tmp_path))


def _new_snapshot(root: Path) -> None:
    ti._DELTA_COMPACT_FRAMES = 0  # restored by the caller's monkeypatch
    _append(root, _rows(21, 1))
    ti.refresh_index(root, SID)


def _new_journal(root: Path) -> None:
    _journal(root).unlink()
    _append(root, _rows(100, 25))
    ti.refresh_index(root, SID)


def _delta_of(root: Path) -> Path:
    """The delta file the current head names."""
    store = _store_of(root)
    assert store is not None
    return ti._store_paths(ti._index_dir(root), SID, store)[1]


def _damaged_frame(root: Path) -> None:
    delta = _delta_of(root)
    data = bytearray(delta.read_bytes())
    data[-10] ^= 1
    delta.write_bytes(bytes(data))


def _short_delta(root: Path) -> None:
    delta = _delta_of(root)
    delta.write_bytes(delta.read_bytes()[:-5])


def _torn_append(root: Path) -> None:
    delta = _delta_of(root)
    delta.write_bytes(delta.read_bytes() + b"999 0000")


@pytest.mark.parametrize(
    ("change", "decoded"),
    [
        (_new_snapshot, True),
        (_new_journal, True),
        (_damaged_frame, True),
        (_short_delta, True),
        (_torn_append, False),  # bytes past the committed length are not part of it
    ],
)
def test_anything_but_new_frames_gets_the_whole_decodes_answer(
    tmp_path, monkeypatch, decodes, change, decoded
):
    monkeypatch.setattr(ti, "_DELTA_COMPACT_FRAMES", ti._DELTA_COMPACT_FRAMES)
    _append(tmp_path, _rows(0, 20))
    ti.refresh_index(tmp_path, SID)
    with _another_process():
        _append(tmp_path, _rows(20, 1))
        ti.refresh_index(tmp_path, SID)
        change(tmp_path)
    decodes.clear()
    mine = ti.read_index(tmp_path, SID)
    assert bool(decodes) is decoded
    whole = _whole_decode(tmp_path)
    assert (mine is None) == (whole is None)
    if mine is not None and whole is not None:
        assert _comparable(mine) == _comparable(whole)
    rebuilt = ti.refresh_index(tmp_path, SID)
    assert rebuilt is not None and _comparable(rebuilt) == _comparable(_full_scan(tmp_path))


def test_reading_while_a_real_second_process_publishes(tmp_path, decodes):
    """Every read is one whole publication, and only the compactions cost a decode."""
    _append(tmp_path, _rows(0, 40))
    ti.refresh_index(tmp_path, SID)
    script = (
        "import sys; from pathlib import Path\n"
        "from local_operator.session import transcript_index as ti\n"
        "from tests.unit.session import test_transcript_index_store as t\n"
        "ti._STORE_MIN_BYTES = 0; ti._DELTA_COMPACT_FRACTION = 100.0\n"
        "root = Path(sys.argv[1])\n"
        "for turn in range(40, 100):\n"
        "    t._append(root, t._rows(turn, 1)); ti.refresh_index(root, t.SID)\n"
    )
    repo = Path(__file__).resolve().parents[3]
    writer = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo)},
    )
    sizes: list[int] = []
    decodes.clear()
    try:
        while writer.poll() is None:
            index = ti.read_index(tmp_path, SID)
            assert index is not None
            rows = len(index.source_projection_facts)
            assert index.scan.rows == rows == len(index.journal_rows) == len(index.journal_ranges)
            assert index.source_views.origins_complete
            assert not sizes or rows >= sizes[-1]
            sizes.append(rows)
    finally:
        writer.kill()
        writer.wait()
    assert writer.returncode == 0
    assert len(set(sizes)) > 3, "the reads never overlapped the writes"
    assert decodes == []
    mine = ti.refresh_index(tmp_path, SID)
    assert mine is not None and _comparable(mine) == _comparable(_full_scan(tmp_path))


def test_an_append_extends_the_views_instead_of_walking_every_row(tmp_path, monkeypatch):
    """Each append re-reads its open run; equal rows there must not cost a full rebuild."""
    _append(tmp_path, _rows(0, 200))
    ti.refresh_index(tmp_path, SID)
    walked: list[int] = []
    real = ti.SourceProjectionViews._add_fact

    def add(self, fact, cow_lists):
        walked.append(fact["seq"])
        real(self, fact, cow_lists)

    monkeypatch.setattr(ti.SourceProjectionViews, "_add_fact", add)
    _append(tmp_path, [_assistant("t1", "", "c1")])
    index = ti.refresh_index(tmp_path, SID)
    assert walked == [400]
    monkeypatch.undo()
    assert index is not None
    assert index.source_views == ti._scan_full(_journal(tmp_path), None).source_views


# ---------------------------------------------------------------------------
# Keeping a huge session's index while it is in use
# ---------------------------------------------------------------------------


@contextmanager
def _held_indexes(
    monkeypatch: pytest.MonkeyPatch, root: Path, *, sessions: int
) -> Iterator[tuple[list[str], int]]:
    """``sessions`` journals, an empty memo, and one index's weight.

    The budgets are set from that weight: two indexes are over the RESTING budget and
    three are over the ceiling, whatever the estimate says a row costs.
    """
    ti._reset_for_tests()
    names = [f"aabbccddee{n:02d}" for n in range(10, 10 + sessions)]
    for name in names:
        path = root / "sessions" / name / "transcript.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in _rows(0, 20)))
    index = ti.refresh_index(root, names[0])
    assert index is not None
    weight = ti._estimate_index_bytes(index)
    ti._reset_for_tests()
    monkeypatch.setattr(ti, "_PARSED_MAX_BYTES", int(weight * 1.5))
    monkeypatch.setattr(ti, "_PARSED_IN_USE_MAX_BYTES", int(weight * 2.5))
    try:
        yield names, weight
    finally:
        ti._reset_for_tests()


def _let_time_pass(seconds: float) -> None:
    """Age every entry, rather than freeze the clock the rest of the process reads."""
    with ti._PARSED_LOCK:
        for key in ti._PARSED_USED:
            ti._PARSED_USED[key] -= seconds


def _held(root: Path, names: list[str]) -> list[str]:
    with ti._PARSED_LOCK:
        return [name for name in names if str(ti.index_path(root, name)) in ti._PARSED]


def test_a_huge_session_in_use_survives_another_sessions_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decodes: list[str]
) -> None:
    """Over the resting budget, each refresh used to evict the other session's index.

    Its next append then decoded the whole document again, seconds of GIL for a
    session of 278k rows.
    """
    with _held_indexes(monkeypatch, tmp_path, sessions=2) as (names, _):
        for name in names:
            ti.refresh_index(tmp_path, name)
        decodes.clear()
        for turn in range(3):
            _let_time_pass(ti._PARSED_IDLE_S / 2)
            for name in names:
                path = tmp_path / "sessions" / name / "transcript.jsonl"
                with path.open("a") as handle:
                    for row in _rows(20 + turn, 1):
                        handle.write(json.dumps(row) + "\n")
                assert ti.refresh_index(tmp_path, name) is not None
        assert decodes == []


def test_a_huge_parse_survives_a_stream_of_small_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cost-aware retention: the 4-slot LRU dropped a big parse after 4 small refreshes.

    A daemon hosts dozens of live runtimes; under the old plain LRU touching
    four small sessions evicted the 80 MB aida index and its next append paid a
    whole re-hydration. Under the byte budgets a large entry is now retained
    while the total fits, and over the count cap the CHEAPEST entry goes first.
    """
    ti._reset_for_tests()
    big = "dd0000000001"
    smalls = [f"dd00000001{n:02d}" for n in range(10)]
    for name, count in ((big, 400), *((name, 4) for name in smalls)):
        path = tmp_path / "sessions" / name / "transcript.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in _rows(0, count)))
    big_index = ti.refresh_index(tmp_path, big)
    assert big_index is not None
    big_weight = ti._estimate_index_bytes(big_index)
    ti._reset_for_tests()
    monkeypatch.setattr(ti, "_PARSED_MAX_BYTES", big_weight * 2)
    monkeypatch.setattr(ti, "_PARSED_IN_USE_MAX_BYTES", big_weight * 4)
    ti.refresh_index(tmp_path, big)
    for name in smalls:
        assert ti.refresh_index(tmp_path, name) is not None
    assert _held(tmp_path, [big, *smalls]) == [big, *smalls], "a small stream evicted the big parse"
    assert ti._PARSED_BYTES == sum(ti._PARSED_SIZES.values())

    # The count cap is cost-aware too: over it the smallest entry goes, not the
    # biggest, and among equal sizes the least-recently-used goes first.
    monkeypatch.setattr(ti, "_PARSED_IN_USE_MAX_BYTES", big_weight * 100)
    monkeypatch.setattr(ti, "_PARSED_SESSIONS", 2)
    with ti._PARSED_LOCK:
        ti._trim_parsed_locked()
    assert _held(tmp_path, [big, *smalls]) == [big, smalls[-1]]

    # The ceiling still evicts at once: push the total over it and the oldest
    # entry is dropped even though it is in use and expensive.
    monkeypatch.setattr(ti, "_PARSED_SESSIONS", 64)
    monkeypatch.setattr(ti, "_PARSED_IN_USE_MAX_BYTES", ti._PARSED_BYTES - 1)
    with ti._PARSED_LOCK:
        ti._trim_parsed_locked()
    assert _held(tmp_path, [big]) == []
    assert ti._PARSED_BYTES <= ti._PARSED_IN_USE_MAX_BYTES

    # The idle release is unchanged: over the resting budget with nothing idle
    # the timer is armed and the entries stay; once idle they are released.
    ti._reset_for_tests()
    monkeypatch.setattr(ti, "_PARSED_MAX_BYTES", big_weight * 2)
    monkeypatch.setattr(ti, "_PARSED_IN_USE_MAX_BYTES", big_weight * 4)
    ti.refresh_index(tmp_path, big)
    assert ti.refresh_index(tmp_path, smalls[0]) is not None
    monkeypatch.setattr(ti, "_PARSED_MAX_BYTES", 1)
    with ti._PARSED_LOCK:
        ti._trim_parsed_locked()
    assert _held(tmp_path, [big]) == [big], "an in-use entry is kept until it goes idle"
    timer = ti._PARSED_TRIM
    assert timer is not None and timer.daemon
    timer.cancel()
    _let_time_pass(ti._PARSED_IDLE_S * 2)
    ti._trim_parsed_when_idle()
    assert _held(tmp_path, [big, smalls[0]]) == []
    assert ti._PARSED_BYTES == 0
    assert ti._PARSED_TRIM is None


def test_the_ceiling_evicts_the_oldest_even_while_it_is_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _held_indexes(monkeypatch, tmp_path, sessions=4) as (names, _):
        for name in names * 2:
            ti.refresh_index(tmp_path, name)
            assert ti._PARSED_BYTES <= ti._PARSED_IN_USE_MAX_BYTES
            assert ti._PARSED_BYTES == sum(ti._PARSED_SIZES.values())
        assert _held(tmp_path, names) == names[-2:]


def test_what_is_over_the_resting_budget_is_released_once_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timer does it: when every session goes quiet, no refresh comes to do it."""
    with _held_indexes(monkeypatch, tmp_path, sessions=2) as (names, _):
        for name in names:
            ti.refresh_index(tmp_path, name)
        timer = ti._PARSED_TRIM
        assert timer is not None and timer.daemon
        assert 0 < timer.interval <= ti._PARSED_IDLE_S
        timer.cancel()

        # The first session is still on screen, the second is not.
        _let_time_pass(ti._PARSED_IDLE_S * 0.6)
        key = ti._key(tmp_path, names[0])
        ti._RESIDENT[key] = ti._PARSED[str(ti.index_path(tmp_path, names[0]))][1]
        ti._touch_resident(key)
        _let_time_pass(ti._PARSED_IDLE_S * 0.6)
        ti._trim_parsed_when_idle()
        assert _held(tmp_path, names) == names[:1]
        assert ti._PARSED_TRIM is None, "nothing is left to release"


def test_one_session_over_the_resting_budget_is_released_once_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cap binds for the last entry too: being alone no longer keeps a huge index.

    It stays while in use (the timer is armed for the idle deadline), then the
    companion answers the next open with no whole decode.
    """
    with _held_indexes(monkeypatch, tmp_path, sessions=1) as (names, weight):
        monkeypatch.setattr(ti, "_PARSED_MAX_BYTES", weight // 2)
        monkeypatch.setattr(ti, "_PARSED_IN_USE_MAX_BYTES", weight * 4)
        ti.refresh_index(tmp_path, names[0])
        assert _held(tmp_path, names) == names
        timer = ti._PARSED_TRIM
        assert timer is not None and timer.daemon
        assert 0 < timer.interval <= ti._PARSED_IDLE_S
        timer.cancel()
        _let_time_pass(ti._PARSED_IDLE_S * 100)
        ti._trim_parsed_when_idle()
        assert _held(tmp_path, names) == []
        assert ti._PARSED_TRIM is None


def test_a_single_active_session_over_the_shared_ceiling_is_kept_until_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The active session's parse survives even when it alone exceeds the ceiling.

    With the calibrated byte weight a real 330 MB journal is 167 MB, over the
    96 MB shared in-use ceiling: dropping it at once made every refresh re-decode
    the whole snapshot (measured 1.1 s warm refresh instead of 0.5 ms). It stays
    while it is in use, up to the hard single-session cap, and is released on
    the same idle window as any entry over the resting budget.
    """
    with _held_indexes(monkeypatch, tmp_path, sessions=1) as (names, weight):
        monkeypatch.setattr(ti, "_PARSED_MAX_BYTES", weight // 2)
        monkeypatch.setattr(ti, "_PARSED_IN_USE_MAX_BYTES", weight // 2)
        ti.refresh_index(tmp_path, names[0])
        assert _held(tmp_path, names) == names
        timer = ti._PARSED_TRIM
        assert timer is not None and timer.daemon
        assert 0 < timer.interval <= ti._PARSED_IDLE_S
        timer.cancel()
        _let_time_pass(ti._PARSED_IDLE_S * 2)
        ti._trim_parsed_when_idle()
        assert _held(tmp_path, names) == []
        assert ti._PARSED_TRIM is None


def test_the_single_session_hard_cap_drops_an_in_use_entry_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past ``_SINGLE_SESSION_MAX_BYTES`` even the only, in-use entry goes; no timer."""
    with _held_indexes(monkeypatch, tmp_path, sessions=1) as (names, weight):
        monkeypatch.setattr(ti, "_PARSED_MAX_BYTES", weight // 2)
        monkeypatch.setattr(ti, "_PARSED_IN_USE_MAX_BYTES", weight // 2)
        monkeypatch.setattr(ti, "_SINGLE_SESSION_MAX_BYTES", weight - 1)
        ti.refresh_index(tmp_path, names[0])
        assert _held(tmp_path, names) == []
        assert ti._PARSED_BYTES == 0
        assert ti._PARSED_TRIM is None


def test_the_resident_cap_binds_for_a_single_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_RESIDENT`` follows the same policy: kept in use, released on idle or ceiling."""
    _append(tmp_path, _rows(0, 5))
    index = ti._scan_full(_journal(tmp_path), None)
    key = ti._key(tmp_path, SID)
    monkeypatch.setattr(ti, "_RESIDENT_MAX_BYTES", 100)
    monkeypatch.setattr(ti, "_RESIDENT_IN_USE_MAX_BYTES", 10**9)
    ti._remember(key, index, None)
    assert key in ti._RESIDENT
    timer = ti._PARSED_TRIM
    assert timer is not None
    timer.cancel()
    ti._RESIDENT_USED[key] -= ti._RESIDENT_IDLE_S * 10
    ti._trim_parsed_when_idle()
    assert key not in ti._RESIDENT
    monkeypatch.setattr(ti, "_RESIDENT_IN_USE_MAX_BYTES", 100)
    monkeypatch.setattr(ti, "_SINGLE_SESSION_MAX_BYTES", 100)
    ti._remember(key, index, None)
    assert key not in ti._RESIDENT


def test_the_resident_cache_is_consistent_under_concurrent_trimming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worker threads touch the resident cache while the trimmer runs on its own thread.

    Every ``_RESIDENT*`` access takes the same lock as the trimmer: without it the
    trimmer iterated an OrderedDict being mutated (``RuntimeError``), byte counters
    drifted, and ``move_to_end`` could raise after a concurrent drop.
    """
    _append(tmp_path, _rows(0, 5))
    index = ti._scan_full(_journal(tmp_path), None)
    key = ti._key(tmp_path, SID)
    ti._reset_for_tests()
    monkeypatch.setattr(ti, "_RESIDENT_MAX_BYTES", 100)
    monkeypatch.setattr(ti, "_RESIDENT_IN_USE_MAX_BYTES", 100)
    errors: list[BaseException] = []
    stop = threading.Event()

    def worker() -> None:
        try:
            for _ in range(300):
                ti._remember(key, index, 1.0)
                ti._touch_resident(key)
                ti.resident(tmp_path, SID)
        except BaseException as exc:  # surfaced by the assertion below
            errors.append(exc)

    def trimmer() -> None:
        try:
            while not stop.is_set():
                with ti._PARSED_LOCK:
                    ti._trim_parsed_locked()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=trimmer)
    thread.start()
    try:
        worker()
    finally:
        stop.set()
        thread.join(timeout=10)
    assert not errors, errors
    assert ti._RESIDENT_BYTES == sum(ti._RESIDENT_SIZES.values())
    assert set(ti._RESIDENT) == set(ti._RESIDENT_SIZES) == set(ti._RESIDENT_USED)
    ti._reset_for_tests()


def test_no_single_json_call_holds_the_gil_for_the_whole_snapshot(tmp_path, monkeypatch):
    """One call per document froze the server's event loop for its whole length."""
    monkeypatch.setattr(batched_json, "BATCH_BYTES", 4096)
    _append(tmp_path, _rows(0, 600))
    real_dumps, real_loads = json.dumps, json.loads
    calls: list[int] = []

    def dumps(value, **kwargs):
        text = real_dumps(value, **kwargs)
        calls.append(len(text))
        return text

    def loads(text, **kwargs):
        calls.append(len(text))
        return real_loads(text, **kwargs)

    monkeypatch.setattr(json, "dumps", dumps)
    ti.refresh_index(tmp_path, SID)
    monkeypatch.setattr(json, "dumps", real_dumps)
    store = _store_of(tmp_path)
    assert store is not None and store["snapshot_bytes"] > 40 * 4096
    # One batch may overshoot (items vary in size), never by much.
    assert max(calls) < 4 * 4096

    calls.clear()
    monkeypatch.setattr(json, "loads", loads)
    index = _cold(tmp_path)
    monkeypatch.setattr(json, "loads", real_loads)
    assert index is not None and max(calls) < 4 * 4096
    assert _comparable(index) == _comparable(_full_scan(tmp_path))


def test_a_build_without_batches_reads_the_same_snapshot(tmp_path):
    """Sessions keep their old build across an update and share this cache."""
    _append(tmp_path, _rows(0, 600))
    ti.refresh_index(tmp_path, SID)
    store = _store_of(tmp_path)
    assert store is not None
    snapshot, _delta = ti._store_paths(ti._index_dir(tmp_path), SID, store)
    raw = snapshot.read_bytes()
    text = ti._zstd_decoder.decompress(raw) if store["encoding"] == "zstd" else zlib.decompress(raw)
    assert len(text) == store["snapshot_bytes"] and text.count(b"\n") > 1
    document = json.loads(text)
    # ... and what an old build wrote, one long line, reads the same here.
    one_line = json.dumps(document, separators=(",", ":")).encode()
    assert batched_json.decode([one_line]) == batched_json.decode([text]) == document
    assert list(document) == [k for k in ti._document(_full_scan(tmp_path)) if k in document]


def test_a_cold_load_shares_row_strings_between_tables_as_a_scan_does(tmp_path):
    """Each process that opens a session holds these; JSON stores every use again."""
    _append(tmp_path, _rows(0, 50))
    ti.refresh_index(tmp_path, SID)
    index = _cold(tmp_path)
    assert index is not None
    facts = index.source_projection_facts
    ranges = {id_: id_ for id_ in index.journal_ranges}
    assert len(facts) == 100 and all(ranges[fact["id"]] is fact["id"] for fact in facts)
    assert len({id(fact["source_class"]) for fact in facts}) == 1
