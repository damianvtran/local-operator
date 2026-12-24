"""Regression tests for server-side stall fixes and background-storm bounds (PR A)."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import zlib
from contextlib import closing
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from local_operator.code_requests import cache as cr_cache
from local_operator.code_requests import ledger as cr_ledger
from local_operator.code_requests import service as cr_service
from local_operator.code_requests.refs import Ref
from local_operator.hub_sync.skill_bundle_storage import ManagedBundleStorage
from local_operator.hub_sync.skill_storage import (
    ManagedSkillStorage,
    managed_skill_read,
)
from local_operator.hub_sync.transactions import TransactionJournal
from local_operator.i18n import catalogues as i18n_catalogues
from local_operator.i18n import messages as i18n_messages
from local_operator.library import index as library_index
from local_operator.library import indexer as library_indexer
from local_operator.library.store import LibraryStore
from local_operator.notifications.items import SharedProjectRegistry
from local_operator.projects import ProjectRegistry
from local_operator.resume import SessionRow
from local_operator.server import registry as serve_registry
from local_operator.server.routes import desktop_catalogues, desktop_code_requests
from local_operator.server.utils import desktop_feed, desktop_presence, desktop_skills
from local_operator.session import catalog as session_catalog
from local_operator.session import cleanup as session_cleanup
from local_operator.session import compression, index_prewarm
from local_operator.session import index_read_model as rm
from local_operator.session import roster_sidecar
from local_operator.session import transcript_index as ti
from local_operator.session import user_attachments
from local_operator.session.runtime import presence as runtime_presence
from local_operator.session.runtime import registry as runtime_registry
from local_operator.session_files import ledger as sf_ledger


def _write_basic_journal(root: Path, sid: str, *, extra_rows: int = 0) -> Path:
    session_dir = root / "sessions" / sid
    session_dir.mkdir(parents=True, exist_ok=True)
    path = session_dir / "transcript.jsonl"
    rows: list[dict[str, Any]] = [
        {
            "id": "u1",
            "ts": 1.0,
            "type": "message",
            "payload": {"kind": "message", "role": "user", "content": [{"text": "hello"}]},
        },
        {
            "id": "a1",
            "ts": 1.1,
            "type": "message",
            "payload": {"kind": "message", "role": "assistant", "content": [{"text": "hi"}]},
        },
    ]
    for idx in range(extra_rows):
        rows.append(
            {
                "id": f"e{idx}",
                "ts": 2.0 + idx,
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "assistant",
                    "content": [{"text": f"row {idx}"}],
                },
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _build_schema4_companion(root: Path, sid: str, index: ti.TranscriptIndex) -> tuple[str, Path]:
    """Build a genuine SCHEMA = 4 SQLite companion (id PK on nodes, schema=4 meta/token)."""
    values = {
        "version": ti.TRANSCRIPT_INDEX_VERSION,
        "sig": index.sig,
        "scan": index.scan.to_payload(),
        "journal_generation": index.journal_generation,
    }
    tok4 = rm._token_for(values, schema=4)
    path4 = rm._path(root, sid, tok4)
    path4.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": 4,
        "projection": rm.PROJECTION,
        "publication_id": tok4,
        **values,
        "checkpoint_count": len(index.checkpoints),
        "run_count": len(index.runs),
        "last_run": len(index.runs) - 1,
        "condensed_run_count": len(index.condensed_runs),
        "tail_facts": index.tail_facts,
        "coverage_complete": True,
    }
    with closing(sqlite3.connect(path4)) as db:
        db.executescript("""
            CREATE TABLE meta(payload TEXT NOT NULL);
            CREATE TABLE nodes(id TEXT PRIMARY KEY, seq INTEGER UNIQUE NOT NULL,
                               role TEXT, injected INTEGER,
                               byte_start INTEGER NOT NULL,
                               byte_end INTEGER NOT NULL);
            CREATE TABLE runs(position INTEGER PRIMARY KEY, first_seq INTEGER, last_seq INTEGER,
                              payload BLOB NOT NULL);
            CREATE TABLE condensed_runs(position INTEGER PRIMARY KEY,
                                        first_seq INTEGER NOT NULL,
                                        last_seq INTEGER NOT NULL,
                                        payload BLOB NOT NULL);
            CREATE TABLE checkpoints(position INTEGER PRIMARY KEY, id TEXT, seq INTEGER,
                                     payload BLOB NOT NULL);
            """)
        db.execute("INSERT INTO meta VALUES (?)", (json.dumps(meta, separators=(",", ":")),))
        roles = {
            m.id: (m.role, int(m.injected))
            for m in index.messages
            if m.role in ("user", "assistant")
        }
        for row_id, seq in index.journal_rows.items():
            if row_id in index.journal_ranges:
                bs, be = index.journal_ranges[row_id]
                role, inj = roles.get(row_id) or (None, None)
                db.execute(
                    "INSERT INTO nodes VALUES (?,?,?,?,?,?)",
                    (row_id, seq, role, inj, bs, be),
                )
        for pos, run in enumerate(index.runs):
            db.execute(
                "INSERT INTO runs VALUES (?,?,?,?)",
                (
                    pos,
                    run.first_seq,
                    run.last_seq,
                    zlib.compress(json.dumps(run.to_payload()).encode("utf-8"), 6),
                ),
            )
        for pos, crun in enumerate(index.condensed_runs):
            db.execute(
                "INSERT INTO condensed_runs VALUES (?,?,?,?)",
                (
                    pos,
                    crun.first_seq,
                    crun.last_seq,
                    zlib.compress(json.dumps(crun.to_payload()).encode("utf-8"), 6),
                ),
            )
        for pos, cp in enumerate(index.checkpoints):
            db.execute(
                "INSERT INTO checkpoints VALUES (?,?,?,?)",
                (
                    pos,
                    cp.id,
                    cp.seq,
                    zlib.compress(json.dumps(cp.to_payload()).encode("utf-8"), 6),
                ),
            )
        db.execute("CREATE INDEX runs_first ON runs(first_seq)")
        db.execute("CREATE INDEX condensed_runs_first ON condensed_runs(first_seq)")
        db.execute("CREATE INDEX condensed_runs_last ON condensed_runs(last_seq)")
        db.execute("CREATE INDEX checkpoints_id ON checkpoints(id, position)")
        db.commit()
    naming4 = {
        "schema": 4,
        "publication_id": tok4,
        "prompt_version": ti.NAMING_PROMPT_VERSION,
        "items": {"u1": {"name": "Legacy title", "summary": "Old summary", "state": "ready"}},
    }
    path4.with_suffix(".naming.json").write_text(json.dumps(naming4), encoding="utf-8")
    return tok4, path4


# ---------------------------------------------------------------------------
# Slice 1: SCHEMA = 4 read-compat, _PENDING bound, _MANIFEST_MEMO byte budget
# ---------------------------------------------------------------------------


def test_schema4_companion_is_readable_and_sees_schema5_naming_updates(tmp_path: Path) -> None:
    sid = "a1b2c3d4e5f6"
    _write_basic_journal(tmp_path, sid)
    rm.reset_for_tests()
    ti._reset_for_tests()
    index = ti.refresh_index(tmp_path, sid)
    assert index is not None

    # Drop any SCHEMA=5 naming/companion files and seed only a SCHEMA=4 companion.
    sdir = rm._directory(tmp_path) / sid
    if sdir.exists():
        for child in list(sdir.iterdir()):
            child.unlink()
    tok4, path4 = _build_schema4_companion(tmp_path, sid, index)
    tok5 = rm.token_for(index)
    assert tok4 != tok5
    assert path4.is_file()

    probe = rm.header(tmp_path, sid)
    assert probe.state == "ready"
    assert probe.value.schema == 4
    assert probe.value.token_id == tok4
    assert rm._companion_exists(tmp_path, sid, index) is True

    # Order projection and manifest both read cleanly from SCHEMA=4.
    order = rm.order_facts(
        tmp_path, sid, collected_ids=["u1"], order_ids=["a1"], source=rm.source_of(index)
    )
    assert order.state == "ready"
    assert order.value.rows["u1"] == 0

    manifest1 = rm.checkpoint_manifest(tmp_path, sid)
    assert manifest1.state == "ready"
    legacy_naming = rm.naming_for_root(tmp_path, sid)
    assert legacy_naming is not None
    assert legacy_naming["items"]["u1"]["name"] == "Legacy title"

    # A SCHEMA=5 write_naming call updates visibility immediately without rebuilding the .sqlite.
    new_naming = {
        "prompt_version": ti.NAMING_PROMPT_VERSION,
        "items": {"u1": {"name": "Patched title", "summary": "New summary", "state": "ready"}},
    }
    assert rm.write_naming(tmp_path, sid, tok5, new_naming) is True
    patched_naming = rm.naming_for_root(tmp_path, sid)
    assert patched_naming is not None
    assert patched_naming["items"]["u1"]["name"] == "Patched title"
    manifest2 = rm.checkpoint_manifest(tmp_path, sid)
    assert manifest2.state == "ready"
    comp = [c for c in manifest2.value["checkpoints"] if c["kind"] == ti.KIND_COMPLETION]
    assert comp and comp[0]["naming"]["name"] == "Patched title"

    # Tampered schema inside a SCHEMA=4 file is still rejected (pub.schema == 4 != 3).
    with closing(sqlite3.connect(path4)) as db:
        (raw_meta,) = db.execute("SELECT payload FROM meta").fetchone()
        parsed_meta = json.loads(raw_meta)
        parsed_meta["schema"] = 3
        db.execute("UPDATE meta SET payload=?", (json.dumps(parsed_meta),))
        db.commit()
    bad = rm.order_facts(
        tmp_path, sid, collected_ids=["u1"], order_ids=[], source=rm.source_of(index)
    )
    assert bad.state == "corrupt"

    # Direct publish() always writes SCHEMA = 5.
    published = rm.publish(tmp_path, sid, index)
    assert published == tok5
    assert rm.header(tmp_path, sid).value.schema == 5


def test_schema4_companion_satisfies_prewarm_companion_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "b1b2c3d4e5f6"
    _write_basic_journal(tmp_path, sid)
    rm.reset_for_tests()
    ti._reset_for_tests()
    index = ti.refresh_index(tmp_path, sid)
    assert index is not None
    _build_schema4_companion(tmp_path, sid, index)
    monkeypatch.setattr(index_prewarm, "companion_first", lambda _r, _s: True)
    assert index_prewarm._companion_answers(tmp_path, sid) is True


@pytest.mark.asyncio
async def test_read_model_pending_is_bounded_and_cancels_evicted_timers(tmp_path: Path) -> None:
    rm.reset_for_tests()
    ti._reset_for_tests()
    sids = ["aa0000000001", "aa0000000002", "aa0000000003", "aa0000000004"]
    for sid in sids:
        _write_basic_journal(tmp_path, sid)
        idx = ti.refresh_index(tmp_path, sid)
        assert idx is not None
        rm.schedule_materialize(tmp_path, sid, idx)
    assert len(rm._PENDING) == rm._PENDING_MAX
    assert len(rm._TIMERS) == rm._PENDING_MAX
    assert {k[1] for k in rm._PENDING} == set(sids[-rm._PENDING_MAX :])
    rm.reset_for_tests()


def test_manifest_memo_respects_byte_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rm.reset_for_tests()
    monkeypatch.setattr(rm, "_MANIFEST_MEMO_MAX_BYTES", 1000)
    with rm._MEMO_LOCK:
        rm._memo_store_locked(("r", "s1"), ("t1",), 600)
        rm._memo_store_locked(("r", "s2"), ("t2",), 600)
        assert list(rm._MANIFEST_MEMO.keys()) == [("r", "s2")]
        assert rm._MANIFEST_MEMO_BYTES == 600
        # Oversized single entry is not stored and does not evict existing valid entry.
        rm._memo_store_locked(("r", "s3"), ("t3",), 1500)
        assert list(rm._MANIFEST_MEMO.keys()) == [("r", "s2")]
    rm.reset_for_tests()


# ---------------------------------------------------------------------------
# Slice 2: Stop infinite .zst LRU-eviction / inode-churn loop
# ---------------------------------------------------------------------------


def test_archived_signature_and_ledger_stream_without_decompressed_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "c1c2c3d4e5f6"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True)
    plain = sdir / "transcript.jsonl"
    row = {
        "id": "r1",
        "ts": 10.0,
        "type": "message",
        "payload": {"kind": "message", "role": "user", "content": [{"text": "hello archive"}]},
    }
    plain.write_text(json.dumps(row) + "\n", encoding="utf-8")
    compression.compress_session(sdir)
    archive = compression.archive_path(sdir)
    assert archive is not None and not plain.exists()

    cache_root = tmp_path / "cache" / "decompressed"
    called_for_read = 0
    real_for_read = compression.transcript_for_read

    def spy_for_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal called_for_read
        called_for_read += 1
        return real_for_read(*args, **kwargs)

    monkeypatch.setattr(compression, "transcript_for_read", spy_for_read)
    sf_ledger.forget_resident()

    sig = library_index._signature(sdir)
    assert sig is not None
    st = archive.stat()
    assert sig == {"size": st.st_size, "mtime": float(st.st_mtime), "inode": st.st_ino}
    assert called_for_read == 0

    snap1 = sf_ledger.refresh(tmp_path, sid, sdir, cwd=str(tmp_path), home=str(tmp_path))
    assert snap1 is not None and snap1.complete is True
    assert library_index._sig_matches(snap1.sig, sig)
    assert called_for_read == 0
    assert not cache_root.exists() or list(cache_root.iterdir()) == []

    # Second refresh hits exact physical signature with zero stream reads.
    monkeypatch.setattr(
        compression,
        "_open_archive_reader",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not reopen archive")),
    )
    sf_ledger.forget_resident()
    snap2 = sf_ledger.refresh(tmp_path, sid, sdir, cwd=str(tmp_path), home=str(tmp_path))
    assert snap2 is not None and snap2.complete is True
    assert snap2.sig["inode"] == st.st_ino


def test_session_files_read_into_hashes_tail_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = tmp_path / "sessions" / "d1d2d3d4e5f6"
    sdir.mkdir(parents=True)
    plain = _write_basic_journal(tmp_path, "d1d2d3d4e5f6", extra_rows=20)
    calls = 0
    real_digest = sf_ledger._line_digest

    def spy_digest(line: bytes) -> list[Any]:
        nonlocal calls
        calls += 1
        return real_digest(line)

    monkeypatch.setattr(sf_ledger, "_line_digest", spy_digest)
    sf_ledger.forget_resident()
    snap = sf_ledger.refresh(tmp_path, "d1d2d3d4e5f6", sdir, cwd=str(tmp_path), home=str(tmp_path))
    assert snap is not None and snap.complete is True
    assert calls == 1
    last_line = plain.read_bytes().splitlines(keepends=True)[-1]
    assert snap.sig["tail"] == [len(last_line), hashlib.sha1(last_line).hexdigest()]


# ---------------------------------------------------------------------------
# Slice 3: code_requests sweep cursor, single dumps, _MISSING, cleanup, off-loop
# ---------------------------------------------------------------------------


def test_code_requests_sweep_advances_within_single_large_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = time.time() - cr_cache.SWEEP_AGE_S - 60.0
    host = "github.com"
    for n in range(1, 13):
        p = cr_cache.entry_path(tmp_path, host=host, project="o/r", number=n)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
        if n > 8:
            os.utime(p, (stale, stale))
    # Top-level scan cache json should be skipped without error.
    (cr_cache.fetch_dir(tmp_path) / "top-level.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(cr_cache, "_SWEEP_LIMIT", 4)
    cr_cache._reset_for_tests()
    removed = 0
    for _ in range(4):
        removed += cr_cache.sweep(tmp_path, min_interval_s=0.0)
    assert removed == 4
    remaining = sorted(p.name for p in (cr_cache.fetch_dir(tmp_path) / host).glob("*.json"))
    assert len(remaining) == 8


def test_code_requests_write_entry_dumps_once_and_does_not_mask_sibling_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cr_cache._reset_for_tests()
    ref_b = Ref("github", "github.com", "o/r", 1, "https://github.com/o/r/pull/1", full=True)
    ref_a = Ref("github", "github.com", "o/r", 2, "https://github.com/o/r/pull/2", full=True)
    # Seed negative cache while host_dir does not exist yet (before_mtime_ns == -1).
    assert cr_cache.read_entry(tmp_path, ref_b) is None

    dumps_count = 0
    real_dumps = cr_cache.json.dumps

    def spy_dumps(*args: Any, **kwargs: Any) -> str:
        nonlocal dumps_count
        dumps_count += 1
        return real_dumps(*args, **kwargs)

    path_b = cr_cache.entry_path(
        tmp_path, host=ref_b.host, project=ref_b.project, number=ref_b.number
    )
    payload_b = json.dumps({"schema": cr_cache.ENTRY_SCHEMA, "key": ref_b.key, "pieces": {}})
    real_write_text = cr_cache._write_text

    def write_with_sibling_race(path: Path, text: str) -> bool:
        # Simulate a sibling process creating host_dir + ref_b.json during write_entry(ref_a).
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from pathlib import Path; import sys; "
                "p = Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); "
                "p.write_text(sys.argv[2], encoding='utf-8')",
                str(path_b),
                payload_b,
            ],
            check=True,
        )
        return real_write_text(path, text)

    monkeypatch.setattr(cr_cache.json, "dumps", spy_dumps)
    monkeypatch.setattr(cr_cache, "_write_text", write_with_sibling_race)
    assert cr_cache.write_entry(tmp_path, {"key": ref_a.key, "pieces": {}}, ref=ref_a)
    assert dumps_count == 1
    assert path_b.exists()
    # Sibling process write MUST be visible immediately (never hidden by negative cache).
    loaded_b = cr_cache.read_entry(tmp_path, ref_b)
    assert loaded_b is not None and loaded_b["key"] == ref_b.key

    # Repeat the race when host_dir already exists before write_entry().
    ref_c = Ref("github", "github.com", "o/r", 3, "https://github.com/o/r/pull/3", full=True)
    ref_d = Ref("github", "github.com", "o/r", 4, "https://github.com/o/r/pull/4", full=True)
    assert cr_cache.read_entry(tmp_path, ref_c) is None
    path_c = cr_cache.entry_path(
        tmp_path, host=ref_c.host, project=ref_c.project, number=ref_c.number
    )
    payload_c = json.dumps({"schema": cr_cache.ENTRY_SCHEMA, "key": ref_c.key, "pieces": {}})

    def write_with_existing_dir_race(path: Path, text: str) -> bool:
        path_c.write_text(payload_c, encoding="utf-8")
        return real_write_text(path, text)

    monkeypatch.setattr(cr_cache, "_write_text", write_with_existing_dir_race)
    assert cr_cache.write_entry(tmp_path, {"key": ref_d.key, "pieces": {}}, ref=ref_d)
    loaded_c = cr_cache.read_entry(tmp_path, ref_c)
    assert loaded_c is not None and loaded_c["key"] == ref_c.key
    assert cr_ledger._JSON_CACHE_MAX == 512


def test_cleanup_drops_code_requests_sidecars_and_dirty_file(tmp_path: Path) -> None:
    sid = "e1e2e3e4e5f6"
    idx_p = cr_ledger.index_path(tmp_path, sid)
    cache_p = cr_ledger.cache_path(tmp_path, sid)
    dirty_p = cr_cache.dirty_path(tmp_path, sid)
    for p in (idx_p, cache_p, dirty_p):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
    session_cleanup._drop_session_sidecars(tmp_path, sid)
    assert not idx_p.exists()
    assert not cache_p.exists()
    assert not dirty_p.exists()


@pytest.mark.asyncio
async def test_code_requests_refresh_session_offloads_io_to_worker_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop_tid = threading.get_ident()
    seen_tids: dict[str, int] = {}

    def spy_read_dirty(cfg: Any, sid: str) -> dict[str, Any]:
        seen_tids["read_dirty"] = threading.get_ident()
        return {"keys": [], "all": False, "at": 0.0}

    def spy_plan(*args: Any, **kwargs: Any) -> cr_service.Plan:
        seen_tids["plan"] = threading.get_ident()
        return cr_service.Plan()

    def spy_clear_dirty(*args: Any, **kwargs: Any) -> None:
        seen_tids["clear_dirty"] = threading.get_ident()

    def spy_sweep(*args: Any, **kwargs: Any) -> int:
        seen_tids["sweep"] = threading.get_ident()
        return 0

    monkeypatch.setattr(cr_cache, "read_dirty", spy_read_dirty)
    monkeypatch.setattr(cr_service, "plan", spy_plan)
    monkeypatch.setattr(cr_cache, "clear_dirty", spy_clear_dirty)
    monkeypatch.setattr(cr_cache, "sweep", spy_sweep)
    await cr_service.refresh_session(tmp_path, "f1f2f3f4f5f6", [])
    assert set(seen_tids) == {"read_dirty", "plan", "clear_dirty", "sweep"}
    for name, tid in seen_tids.items():
        assert tid != loop_tid, f"{name} ran on the event loop thread"


@pytest.mark.asyncio
async def test_desktop_code_requests_scan_semaphore_bounds_concurrency() -> None:
    sem = desktop_code_requests._scan_semaphore()
    assert isinstance(sem, asyncio.Semaphore)
    assert desktop_code_requests._scan_semaphore() is sem
    assert desktop_code_requests._SCAN_CONCURRENCY == 2


# ---------------------------------------------------------------------------
# Slice 4: i18n zero-stat shipped hit, zero-copy view, catalog aged shortcut
# ---------------------------------------------------------------------------


def test_i18n_shipped_site_packages_hit_skips_stat_and_view_is_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_root = tmp_path / "lib" / "python3.14" / "site-packages" / "local_operator" / "i18n"
    en_dir = fake_root / "en"
    en_dir.mkdir(parents=True)
    (en_dir / "wire.sample.json").write_text('{"wire.sample.hello": "Hello"}', encoding="utf-8")

    i18n_catalogues.clear_catalogue_cache()
    i18n_messages._namespace_for.cache_clear()
    monkeypatch.setattr(i18n_catalogues, "_CATALOGUES", fake_root)
    monkeypatch.setattr(i18n_catalogues, "_SHIPPED_CATALOGUES", fake_root)

    view1 = i18n_catalogues._load_catalogue_view("en", "wire.sample")
    assert isinstance(view1, MappingProxyType)
    assert view1["wire.sample.hello"] == "Hello"

    stat_calls = 0
    real_stamp = i18n_catalogues._direct_catalogue_stamp

    def spy_stamp(*args: Any, **kwargs: Any) -> Any:
        nonlocal stat_calls
        stat_calls += 1
        return real_stamp(*args, **kwargs)

    monkeypatch.setattr(i18n_catalogues, "_direct_catalogue_stamp", spy_stamp)
    view2 = i18n_catalogues._load_catalogue_view("en", "wire.sample")
    assert view2 is view1
    assert i18n_messages.render("wire.sample.hello", {}, locale="en") == "Hello"
    assert stat_calls == 0

    # Public load_catalogue still returns a fresh mutable copy.
    copied = i18n_catalogues.load_catalogue("en", "wire.sample")
    copied["wire.sample.hello"] = "Mutated"
    assert i18n_catalogues._load_catalogue_view("en", "wire.sample")["wire.sample.hello"] == "Hello"
    i18n_catalogues.clear_catalogue_cache()
    i18n_messages._namespace_for.cache_clear()


def test_catalog_status_and_order_keys_skips_dedupe_rebuild_unless_wedged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rebuilds = 0
    real_dedupe = session_catalog.status_dedupe_key

    def spy_dedupe(row: SessionRow, attention: Any) -> Any:
        nonlocal rebuilds
        rebuilds += 1
        return real_dedupe(row, attention)

    monkeypatch.setattr(session_catalog, "status_dedupe_key", spy_dedupe)
    live_row = SessionRow("s1", 10.0, "Name", False, live_state="busy", heartbeat_age_s=3.5)
    session_catalog.status_and_order_keys(live_row, None)
    assert rebuilds == 0

    wedged_row = SessionRow("s2", 10.0, "Name", False, live_state="wedged", heartbeat_age_s=120.0)
    session_catalog.status_and_order_keys(wedged_row, None)
    assert rebuilds == 1


# ---------------------------------------------------------------------------
# Slice 5: Offloaded heartbeat, presence generation guard & throttle, chmod skip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_serve_heartbeat_loop_runs_publisher_off_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_tid = threading.get_ident()
    beat_tids: list[int] = []
    done = asyncio.Event()

    class FakePublisher:
        def heartbeat(self) -> None:
            beat_tids.append(threading.get_ident())
            done.set()

    monkeypatch.setattr(serve_registry, "HEARTBEAT_INTERVAL_S", 0.01)
    fake_pub: Any = FakePublisher()
    task = asyncio.create_task(serve_registry.heartbeat_loop(fake_pub))
    await asyncio.wait_for(done.wait(), timeout=5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert beat_tids and all(tid != loop_tid for tid in beat_tids)


def test_desktop_presence_stale_generation_cannot_resurrect_closed_or_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pub = desktop_presence.DesktopDeliveryPublisher(tmp_path)
    prune_calls = 0
    real_prune = pub._prune_dead_records

    def spy_prune() -> None:
        nonlocal prune_calls
        prune_calls += 1
        real_prune()

    monkeypatch.setattr(pub, "_prune_dead_records", spy_prune)
    pub.update("sub-1", can_notify=True, can_notify_kinds=["complete"])
    pub.update("sub-1", can_notify=True, can_notify_kinds=["complete"])
    # Initial beat prunes; immediate second beat is throttled.
    assert prune_calls == 1
    stale_gen = pub._write_gen
    pub.drop("sub-1")
    assert not pub._record_path().exists()
    pub._write(expected_gen=stale_gen)
    assert not pub._record_path().exists(), "stale generation resurrected dropped record"

    pub.update("sub-2", can_notify=True, can_notify_kinds=["complete"])
    assert pub._record_path().exists()
    pub.close()
    assert not pub._record_path().exists()
    pub._write()
    assert not pub._record_path().exists(), "write after close resurrected record"


def test_ensure_run_and_delivery_dirs_skip_redundant_chmod(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime_registry.ensure_run_dir(tmp_path)
    runtime_presence.ensure_delivery_dir(tmp_path)
    chmods: list[Path] = []
    real_chmod = os.chmod

    def spy_chmod(path: Any, mode: int, *args: Any, **kwargs: Any) -> None:
        chmods.append(Path(path))
        real_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", spy_chmod)
    runtime_registry.ensure_run_dir(tmp_path)
    runtime_presence.ensure_delivery_dir(tmp_path)
    assert chmods == []


def test_desktop_feed_code_requests_probe_empty_dir_fast_path(tmp_path: Path) -> None:
    cr_dir = tmp_path / "code_requests"
    cr_dir.mkdir(parents=True)
    feed = desktop_feed.DesktopFeed(tmp_path)
    assert feed._code_requests_probe() == {}
    assert feed._code_requests_dir_empty_stamp is not None
    assert feed._code_requests_probe() == {}


# ---------------------------------------------------------------------------
# Slice 6: Secondary storms & memory caps
# ---------------------------------------------------------------------------


def test_user_attachments_hashes_once_and_prefilters_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = tmp_path / "sessions" / "112233445566"
    sdir.mkdir(parents=True)
    journal = sdir / "transcript.jsonl"
    lines = [
        json.dumps(
            {
                "id": f"m{i}",
                "ts": float(i),
                "type": "message",
                "payload": {
                    "kind": "message",
                    "role": "assistant",
                    "content": [{"text": "x" * 64}],
                },
            }
        )
        + "\n"
        for i in range(30)
    ]
    journal.write_text("".join(lines), encoding="utf-8")
    user_attachments._INVENTORY_CACHE.clear()
    digests = 0
    real_digest = user_attachments._digest

    def spy_digest(raw: bytes) -> str:
        nonlocal digests
        digests += 1
        return real_digest(raw)

    monkeypatch.setattr(user_attachments, "_digest", spy_digest)
    res = user_attachments.list_user_attachments(sdir)
    assert res == {"items": [], "truncated": False}
    assert digests == 1
    assert user_attachments._CACHE_SIZE == 64


def test_library_store_thumbnail_candidates_filters_svg_gif_and_missing(tmp_path: Path) -> None:
    store = LibraryStore(tmp_path)
    store.ensure_schema()
    real_img = tmp_path / "ok.png"
    real_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    svg_img = tmp_path / "icon.svg"
    svg_img.write_text("<svg/>", encoding="utf-8")
    gif_img = tmp_path / "anim.gif"
    gif_img.write_bytes(b"GIF89a")
    missing_img = tmp_path / "gone.png"

    now = time.time()
    with store.write() as conn:
        for aid, p, name in (
            ("a_ok", real_img, "ok.png"),
            ("a_svg", svg_img, "icon.svg"),
            ("a_gif", gif_img, "anim.gif"),
            ("a_missing", missing_img, "gone.png"),
        ):
            conn.execute(
                "INSERT INTO idx_assets(asset_id, key, path, digest, derived_name, kind, "
                "category, content_type, is_final, first_ts, last_ts, indexed_at) "
                "VALUES (?, ?, ?, NULL, ?, 'image', 'image', 'image/png', 0, ?, ?, ?)",
                (aid, f"p:{p}", str(p), name, now, now, now),
            )
    assert store.thumbnail_candidates(width=480) == [("a_ok", 480)]


def test_hub_transaction_pending_cache_and_skill_fingerprint_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = TransactionJournal(tmp_path)
    tx_dir = tmp_path / "hub" / "transactions"
    tx_dir.mkdir(parents=True)
    assert journal.pending(kind="skill") == []
    with managed_skill_read(tmp_path):
        # Re-entrant managed_skill_read is a no-op inside the outer context.
        with managed_skill_read(tmp_path):
            pass

    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("---\nname: demo\ndescription: demo skill\n---\nHello\n", encoding="utf-8")
    fp1, form1 = desktop_skills._fingerprint_and_form(skill_dir, None)
    assert fp1 is not None and form1 == "document"

    parse_calls = 0
    orig_from_dir = desktop_skills.SkillDocument.from_directory

    def spy_from_dir(path: Path) -> Any:
        nonlocal parse_calls
        parse_calls += 1
        return orig_from_dir(path)

    monkeypatch.setattr(desktop_skills.SkillDocument, "from_directory", staticmethod(spy_from_dir))
    fp2, form2 = desktop_skills._fingerprint_and_form(skill_dir, None)
    assert (fp2, form2) == (fp1, form1)
    assert parse_calls == 0

    # Editing a file inside the skill directory invalidates immediately.
    skill_md.write_text(
        "---\nname: demo\ndescription: demo skill\n---\nUpdated body\n", encoding="utf-8"
    )
    fp3, _ = desktop_skills._fingerprint_and_form(skill_dir, None)
    assert fp3 != fp1
    assert parse_calls == 1


@pytest.mark.asyncio
async def test_desktop_catalogues_read_skills_reuses_cache_and_sees_reference_edits(
    tmp_path: Path,
) -> None:
    skills_root = tmp_path / "skills"
    sdir = skills_root / "alpha"
    refs = sdir / "references"
    refs.mkdir(parents=True)
    (sdir / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: alpha skill\n---\nBody\n", encoding="utf-8"
    )
    ref_file = refs / "note.md"
    ref_file.write_text("v1\n", encoding="utf-8")

    first = await desktop_catalogues._read_skills([skills_root], None, config_dir=tmp_path)
    assert first["skills"][0]["name"] == "alpha"
    fp_v1 = first["skills"][0]["fingerprint"]

    second = await desktop_catalogues._read_skills([skills_root], None, config_dir=tmp_path)
    assert second["skills"][0]["fingerprint"] == fp_v1

    # Editing a reference file (without touching SKILL.md) updates the projected fingerprint.
    ref_file.write_text("v2 changed content\n", encoding="utf-8")
    third = await desktop_catalogues._read_skills([skills_root], None, config_dir=tmp_path)
    assert third["skills"][0]["fingerprint"] != fp_v1


def test_projects_row_files_uses_scandir_and_skips_symlinks_and_dotfiles(tmp_path: Path) -> None:
    reg = ProjectRegistry(tmp_path)
    pdir = reg.projects_dir
    pdir.mkdir(parents=True, exist_ok=True)
    good = pdir / "alpha.json"
    good.write_text("{}", encoding="utf-8")
    (pdir / ".hidden.json").write_text("{}", encoding="utf-8")
    (pdir / "notes.txt").write_text("hi", encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (pdir / "link.json").symlink_to(outside)

    rows = reg._row_files()
    assert [r.path.name for r in rows] == ["alpha.json"]


def test_notifications_project_snapshot_reload_skips_refresh_when_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap = SharedProjectRegistry(tmp_path)
    try:
        snap._interval = 3600.0
        calls = 0
        real_refresh = snap._registry.refresh

        def spy_refresh() -> None:
            nonlocal calls
            calls += 1
            real_refresh()

        monkeypatch.setattr(snap._registry, "refresh", spy_refresh)
        snap._reload()
        assert calls == 0
        snap.invalidate()
        snap._reload()
        assert calls == 1
    finally:
        snap.close()


@pytest.mark.asyncio
async def test_index_prewarm_head_only_and_hard_load_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "1234567890ab"
    _write_basic_journal(tmp_path, sid)
    assert ti.refresh_index(tmp_path, sid) is not None
    # Verify head-only check avoids calling _read_raw during sessions_needing_warm.
    monkeypatch.setattr(
        ti,
        "_read_raw",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("full decode called")),
    )
    assert index_prewarm._index_head_ready(
        tmp_path, sid, (tmp_path / "sessions" / sid / "transcript.jsonl").stat()
    )

    monkeypatch.setattr(index_prewarm, "load_per_cpu", lambda: 4.5)
    monkeypatch.setattr(index_prewarm, "free_bytes", lambda _r=None: 10 * 1024**3)
    sid2 = "2234567890ab"
    _write_basic_journal(tmp_path, sid2)
    started = await index_prewarm.warm_index_cache(tmp_path, limit=4)
    assert started == 0


def test_roster_and_transcript_index_caches_respect_byte_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roster_sidecar.clear_roster_sidecar_cache()
    monkeypatch.setattr(roster_sidecar, "_ROSTER_CACHE_MAX_BYTES", 2000)
    p1 = tmp_path / "r1.json"
    p2 = tmp_path / "r2.json"
    payload = {"version": 1, "generation": 1, "jobs": [], "records": ["x" * 400]}
    p1.write_text(json.dumps(payload), encoding="utf-8")
    p2.write_text(json.dumps(payload), encoding="utf-8")
    assert roster_sidecar.read_roster_sidecar(p1) is not None
    assert roster_sidecar.read_roster_sidecar(p2) is not None
    # Both exceed budget together (~1800 bytes each * 2 > 2000), keeping at least 1 newest entry.
    assert list(roster_sidecar._ROSTER_CACHE.keys()) == [os.fspath(p2)]
    roster_sidecar.clear_roster_sidecar_cache()

    ti._reset_for_tests()
    monkeypatch.setattr(ti, "_RESIDENT_MAX_BYTES", 5000)
    monkeypatch.setattr(ti, "_PARSED_MAX_BYTES", 5000)
    # The hard ceiling holds at once, for the last entry too. It sits between one
    # index (~14 KB) and two, so the second push drops the oldest and exactly one
    # stays. Between the resting and ceiling budgets an entry stays while in use
    # until it goes idle (test_transcript_index_store.py covers that release).
    monkeypatch.setattr(ti, "_PARSED_IN_USE_MAX_BYTES", 20000)
    monkeypatch.setattr(ti, "_RESIDENT_IN_USE_MAX_BYTES", 20000)
    for sid in ("330000000001", "330000000002"):
        _write_basic_journal(tmp_path, sid, extra_rows=25)
        idx = ti.refresh_index(tmp_path, sid)
        assert idx is not None
        ti._remember(ti._key(tmp_path, sid), idx, 1.0)
    assert len(ti._RESIDENT) == 1
    assert len(ti._PARSED) == 1
    ti._reset_for_tests()


def test_library_indexer_reconcile_counts_scannable_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for sid in ("440000000001", "440000000002"):
        _write_basic_journal(tmp_path, sid)
    (tmp_path / "sessions" / "440000000003").mkdir(parents=True)
    idx = library_indexer.LibraryIndexer(tmp_path, home=str(tmp_path))
    idx.store.ensure_schema()
    sig_calls: list[str] = []
    real_sig = library_index._signature

    def spy_sig(sdir: Path) -> Any:
        sig_calls.append(sdir.name)
        return real_sig(sdir)

    monkeypatch.setattr(library_index, "_signature", spy_sig)
    idx.reconcile()
    assert len(sig_calls) == len(set(sig_calls)) == 2
    assert int(idx.store.state()[library_indexer.STATE_SESSIONS_TOTAL]) == 2


# ---------------------------------------------------------------------------
# Wave 1 remediation regressions (PR #4912 round 1)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_desktop_presence_close_off_loop_debug_mode_and_locked_claims(
    tmp_path: Path,
) -> None:
    loop = asyncio.get_running_loop()
    prev_debug = loop.get_debug()
    loop.set_debug(True)
    try:
        pub = desktop_presence.DesktopDeliveryPublisher(tmp_path)
        pub.update("sub-1", can_notify=True, can_notify_kinds=["update", "complete"])
        beat_task = pub._beat_task
        assert beat_task is not None and not beat_task.done()
        # Let _beat_loop park inside asyncio.sleep(...).
        await asyncio.sleep(0)

        # Calling close() from a worker thread must NOT raise RuntimeError under debug mode.
        await asyncio.to_thread(pub.close)
        await asyncio.wait_for(asyncio.gather(beat_task, return_exceptions=True), timeout=5.0)
        assert beat_task.cancelled()

        # _ensure_beat() after close() must never spawn a zombie task.
        pub._ensure_beat()
        assert pub._beat_task is None

        # Concurrent claims mutations must not raise RuntimeError on readers or feed snapshot.
        feed = desktop_feed.DesktopFeed(tmp_path)
        feed_pub = feed.presence
        stop = threading.Event()
        errors: list[BaseException] = []

        def mutator() -> None:
            i = 0
            try:
                while not stop.is_set():
                    sid = f"sub-{i % 16}"
                    with feed_pub._lock:
                        if i % 2 == 0:
                            feed_pub.claims[sid] = desktop_presence.PresenceClaim(
                                can_notify=True, kinds=frozenset({"update"})
                            )
                        else:
                            feed_pub.claims.pop(sid, None)
                    i += 1
            except BaseException as exc:  # pragma: no cover - asserted empty below
                errors.append(exc)

        thread = threading.Thread(target=mutator)
        thread.start()
        try:
            for _ in range(400):
                _ = feed_pub.present()
                _ = feed_pub.kinds()
                _ = feed_pub.claims_snapshot()
                _ = feed._update_subscriptions()
        finally:
            stop.set()
            thread.join(timeout=5.0)
        assert errors == []

        feed.presence.update("sub-live", can_notify=True, can_notify_kinds=["update"])
        feed_beat = feed.presence._beat_task
        assert feed_beat is not None
        await asyncio.sleep(0)
        await feed.close()
        await asyncio.wait_for(asyncio.gather(feed_beat, return_exceptions=True), timeout=5.0)
        assert feed_beat.cancelled()
    finally:
        loop.set_debug(prev_debug)


def test_session_files_unbudgeted_corrupt_archives_raise_archive_corrupt(
    tmp_path: Path,
) -> None:
    sf_ledger.forget_resident()

    # 1. Corrupt .zst archive.
    if compression.zstd_decoder() is not None:
        sid_zst = "550000000001"
        sdir_zst = tmp_path / "sessions" / sid_zst
        sdir_zst.mkdir(parents=True)
        (sdir_zst / "transcript.jsonl.zst").write_bytes(b"not-a-valid-zstd-frame-at-all")
        with pytest.raises(compression.ArchiveCorrupt):
            sf_ledger.refresh(tmp_path, sid_zst, sdir_zst, cwd=str(tmp_path), home=str(tmp_path))

    # 2. Bad-magic .gz archive (gzip.BadGzipFile subclasses OSError — must not return None).
    sid_bad_gz = "550000000002"
    sdir_bad_gz = tmp_path / "sessions" / sid_bad_gz
    sdir_bad_gz.mkdir(parents=True)
    (sdir_bad_gz / "transcript.jsonl.gz").write_bytes(b"definitely-not-gzip-magic")
    with pytest.raises(compression.ArchiveCorrupt):
        sf_ledger.refresh(tmp_path, sid_bad_gz, sdir_bad_gz, cwd=str(tmp_path), home=str(tmp_path))

    # 3. Truncated .gz archive (EOFError / zlib.error).
    sid_trunc_gz = "550000000003"
    sdir_trunc_gz = tmp_path / "sessions" / sid_trunc_gz
    sdir_trunc_gz.mkdir(parents=True)
    valid_gz = gzip.compress(b'{"id":"1","type":"message","payload":{}}\n' * 10)
    (sdir_trunc_gz / "transcript.jsonl.gz").write_bytes(valid_gz[: len(valid_gz) // 2])
    with pytest.raises(compression.ArchiveCorrupt):
        sf_ledger.refresh(
            tmp_path, sid_trunc_gz, sdir_trunc_gz, cwd=str(tmp_path), home=str(tmp_path)
        )


@pytest.mark.asyncio
async def test_code_requests_post_refresh_drains_pre_arrival_coalesces_and_blocks_get_hijack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "660000000001"
    sdir = tmp_path / "sessions" / sid
    sdir.mkdir(parents=True)
    (sdir / "transcript.jsonl").write_text("", encoding="utf-8")
    req: Any = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=tmp_path))
        )
    )
    key = (str(tmp_path), sid)

    async def wait_force_waiters(expected: int) -> None:
        deadline = time.monotonic() + 5.0
        while desktop_code_requests._FORCE_WAITERS.get(key, 0) != expected:
            assert time.monotonic() < deadline, "timed out waiting for POST to enqueue"
            await asyncio.sleep(0.005)

    calls: list[tuple[str, bool]] = []
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    second_started = asyncio.Event()
    release_second = asyncio.Event()
    scan_num = 0

    async def fake_refresh_async(
        config_dir: Path, session_id: str, session_dir: Path, *, context: Any, force: bool
    ) -> None:
        nonlocal scan_num
        scan_num += 1
        idx = scan_num
        calls.append(("start", force))
        if idx == 1:
            first_started.set()
            await release_first.wait()
        elif idx == 2:
            second_started.set()
            await release_second.wait()
        calls.append(("end", force))

    async def fake_load_context_async(cwd: str) -> Any:
        return None

    monkeypatch.setattr(cr_ledger, "refresh_async", fake_refresh_async)
    monkeypatch.setattr(desktop_code_requests, "load_context_async", fake_load_context_async)
    monkeypatch.setattr(cr_ledger, "read_index", lambda *_a, **_kw: {"rows": []})

    # Start a pre-POST force=True scan, then enqueue TWO POST(force=True) callers.
    pre_task = desktop_code_requests._ensure_scan_task(tmp_path, sdir, sid, force=True)
    assert pre_task is not None
    await asyncio.wait_for(first_started.wait(), timeout=5.0)

    p1 = asyncio.create_task(
        desktop_code_requests.code_requests_refresh(
            sid, desktop_code_requests.RefreshBody(force=True), req
        )
    )
    p2 = asyncio.create_task(
        desktop_code_requests.code_requests_refresh(
            sid, desktop_code_requests.RefreshBody(force=True), req
        )
    )
    await wait_force_waiters(2)

    # Release the pre-arrival scan: both queued POSTs must trigger ONE fresh force=True scan.
    release_first.set()
    await asyncio.wait_for(second_started.wait(), timeout=5.0)
    release_second.set()
    await asyncio.wait_for(asyncio.gather(p1, p2), timeout=5.0)
    assert [c for c in calls if c[0] == "start"] == [("start", True), ("start", True)]

    # Now test concurrent GET trying to start force=False while POST(force=True) waits.
    calls.clear()
    scan_num = 0
    first_started.clear()
    release_first.clear()
    second_started.clear()
    release_second.clear()

    bg_task = desktop_code_requests._ensure_scan_task(tmp_path, sdir, sid, force=False)
    assert bg_task is not None
    await asyncio.wait_for(first_started.wait(), timeout=5.0)
    p_force = asyncio.create_task(
        desktop_code_requests.code_requests_refresh(
            sid, desktop_code_requests.RefreshBody(force=True), req
        )
    )
    await wait_force_waiters(1)

    # Hook completion of scan 1 to immediately trigger a concurrent GET scan (force=False).
    def sneak_get(_fut: Any) -> None:
        desktop_code_requests._start_scan(tmp_path, sdir, sid, force=False)

    bg_task.add_done_callback(sneak_get)
    release_first.set()
    await asyncio.wait_for(second_started.wait(), timeout=5.0)
    release_second.set()
    await asyncio.wait_for(p_force, timeout=5.0)
    starts = [force for kind, force in calls if kind == "start"]
    assert starts == [False, True]
    assert desktop_code_requests._FORCE_WAITERS.get(key, 0) == 0

    # Non-force POST also drains a pre-arrival running scan so fresh appends are scanned.
    calls.clear()
    scan_num = 0
    first_started.clear()
    release_first.clear()
    second_started.clear()
    release_second.clear()

    pre_nf = desktop_code_requests._ensure_scan_task(tmp_path, sdir, sid, force=False)
    assert pre_nf is not None
    await asyncio.wait_for(first_started.wait(), timeout=5.0)
    p_nf = asyncio.create_task(
        desktop_code_requests.code_requests_refresh(
            sid, desktop_code_requests.RefreshBody(force=False), req
        )
    )
    deadline = time.monotonic() + 5.0
    while not pre_nf.done() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
        break
    release_first.set()
    await asyncio.wait_for(second_started.wait(), timeout=5.0)
    release_second.set()
    await asyncio.wait_for(p_nf, timeout=5.0)
    assert [c for c in calls if c[0] == "start"] == [("start", False), ("start", False)]


@pytest.mark.asyncio
async def test_desktop_catalogues_read_skills_skips_cache_on_mid_build_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skills_root = tmp_path / "skills"
    sdir = skills_root / "beta"
    refs = sdir / "references"
    refs.mkdir(parents=True)
    (sdir / "SKILL.md").write_text(
        "---\nname: beta\ndescription: beta skill\n---\nBody\n", encoding="utf-8"
    )
    ref_file = refs / "ref.md"
    ref_file.write_text("gen-1\n", encoding="utf-8")

    desktop_catalogues._SKILLS_CATALOGUE_CACHE.clear()
    desktop_catalogues._SKILLS_DISCOVERY_CACHE.clear()

    build_calls = 0
    real_build_rows = desktop_skills.build_rows

    def racing_build_rows(discovered: Any, classifier: Any, links: Any) -> list[dict[str, Any]]:
        nonlocal build_calls
        build_calls += 1
        rows = real_build_rows(discovered, classifier, links)
        if build_calls == 1:
            # Mutate the reference file mid-build (after rows were computed, before caching).
            ref_file.write_text("gen-2-updated-content\n", encoding="utf-8")
        return rows

    monkeypatch.setattr(desktop_skills, "build_rows", racing_build_rows)

    first = await desktop_catalogues._read_skills([skills_root], None, config_dir=tmp_path)
    second = await desktop_catalogues._read_skills([skills_root], None, config_dir=tmp_path)
    assert build_calls == 2
    assert first["skills"][0]["fingerprint"] != second["skills"][0]["fingerprint"]

    # Third steady-state call now hits the cache populated by the clean second build.
    third = await desktop_catalogues._read_skills([skills_root], None, config_dir=tmp_path)
    assert build_calls == 2
    assert third["skills"][0]["fingerprint"] == second["skills"][0]["fingerprint"]


def test_hub_sync_class_monkeypatches_bypass_default_shortcuts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx_dir = tmp_path / "hub" / "transactions"
    tx_dir.mkdir(parents=True)
    (tx_dir / "tx1.json").write_text("{}", encoding="utf-8")
    journal = TransactionJournal(tmp_path)

    # Seed _PENDING_CACHE via class-monkeypatched read vs default read.
    read_calls = 0

    def fake_read(self: TransactionJournal, tx_id: str) -> Any:
        nonlocal read_calls
        read_calls += 1
        return None

    monkeypatch.setattr(TransactionJournal, "read", fake_read)
    assert journal.pending(kind="skill") == []
    assert journal.pending(kind="skill") == []
    assert read_calls == 2

    # Remove the placeholder file before restoring the default journal reader.
    (tx_dir / "tx1.json").unlink()

    # Class-level recover monkeypatches must still run even when journal is empty.
    doc_recovered: list[Path] = []
    bundle_recovered: list[Path] = []

    def fake_doc_recover(self: ManagedSkillStorage) -> None:
        doc_recovered.append(self.config_dir)

    def fake_bundle_recover(self: ManagedBundleStorage) -> None:
        bundle_recovered.append(self.config_dir)

    monkeypatch.setattr(ManagedSkillStorage, "recover", fake_doc_recover)
    with managed_skill_read(tmp_path):
        pass
    assert doc_recovered == [tmp_path]

    monkeypatch.undo()
    monkeypatch.setattr(ManagedBundleStorage, "recover", fake_bundle_recover)
    with managed_skill_read(tmp_path):
        pass
    assert bundle_recovered == [tmp_path]


def test_publication_schema_tracks_dynamic_override_and_memo_touch_keeps_newer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rm.reset_for_tests()
    bumped = rm.SCHEMA + 1
    monkeypatch.setattr(rm, "SCHEMA", bumped)
    sid = "770000000001"
    jpath = _write_basic_journal(tmp_path, sid)
    idx = ti.refresh_index(tmp_path, sid)
    assert idx is not None
    assert rm.publish(tmp_path, sid, idx) is not None
    # Append one row on the same inode so the live journal strictly extends the companion.
    with jpath.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "id": "u2",
                    "ts": 2.0,
                    "type": "message",
                    "payload": {"kind": "message", "role": "user", "content": [{"text": "next"}]},
                }
            )
            + "\n"
        )
    head_values = {
        "version": ti.TRANSCRIPT_INDEX_VERSION,
        "sig": dict(idx.sig),
        "scan": idx.scan.to_payload(),
        "journal_generation": idx.journal_generation,
    }
    lp = rm._latest_publication(tmp_path, sid, head_values, (1, 1, 1), 1.0)
    assert lp is not None and lp.schema == bumped

    # Direct Publication() default also tracks dynamic rm.SCHEMA rather than import-time 5.
    direct = rm.Publication(tmp_path, sid, head_values, (1, 1, 1), 1.0, tmp_path / "x.sqlite")
    assert direct.schema == bumped

    # Stale _memo_touch_locked must never overwrite a newer memo stored under the same key.
    old_memo = ("old_tok",)
    new_memo = ("new_tok",)
    with rm._MEMO_LOCK:
        rm._memo_store_locked(("r", sid), old_memo, 100)
        rm._memo_store_locked(("r", sid), new_memo, 500)
        rm._memo_touch_locked(("r", sid), old_memo)
        assert rm._MANIFEST_MEMO[("r", sid)] is new_memo
        assert rm._MANIFEST_MEMO_SIZES[("r", sid)] == 500
    rm.reset_for_tests()
