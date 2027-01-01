"""Focused regression tests for Workstream 4 hot-path performance optimizations."""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# 1. StatDirCache Belady thrashing (> 1,024 entries) + batched publish + LRU
# ---------------------------------------------------------------------------


def test_stat_dir_cache_auto_expands_past_1024_entries_without_belady_thrashing(
    tmp_path: Path,
) -> None:
    """A directory larger than initial ``maxsize=1024`` must not thrash at 0% hit rate."""
    from local_operator.stat_cache import StatDirCache

    store = tmp_path / "flat"
    store.mkdir()
    count = 1150
    for i in range(count):
        (store / f"item_{i:04d}.json").write_text(f'{{"i":{i}}}', encoding="utf-8")

    # Even callers passing legacy maxsize=1024 must auto-expand cleanly.
    cache: StatDirCache[dict[str, int]] = StatDirCache(maxsize=1024)

    lock_acquires = 0
    real_lock = cache._files._lock

    class CountingLock:
        def __enter__(self) -> Any:
            nonlocal lock_acquires
            lock_acquires += 1
            return real_lock.__enter__()

        def __exit__(self, *exc: Any) -> Any:
            return real_lock.__exit__(*exc)

    cache._files._lock = CountingLock()  # type: ignore[assignment]
    loads = 0

    def load(path: Path) -> dict[str, int]:
        nonlocal loads
        loads += 1
        return json.loads(path.read_text(encoding="utf-8"))

    try:
        first = cache.scan_entries(store, load, copy_fn=None)
        assert len(first) == count
        assert loads == count
        # 1 lock for auto-expand + 1 lock for the single batched publish.
        assert lock_acquires <= 2, f"expected batched publish, got {lock_acquires} lock acquires"
        assert len(cache) == count
        assert cache._files.maxsize >= count

        # Second scan must hit 100% of entries with 0 loader calls and 0 lock acquires.
        loads = 0
        lock_acquires = 0
        second = cache.scan_entries(store, load, copy_fn=None)
        assert len(second) == count
        assert loads == 0
        assert lock_acquires == 0
    finally:
        cache._files._lock = real_lock


def test_stat_dir_cache_default_maxsize_is_8192() -> None:
    from local_operator.stat_cache import StatDirCache

    cache: StatDirCache[Any] = StatDirCache()
    assert cache._files.maxsize == 8192


# ---------------------------------------------------------------------------
# 2. O(1) registry.recorded_cwd_for_session & ledger._cwd_from_runtime_record
# ---------------------------------------------------------------------------


def test_recorded_cwd_for_session_is_o1_and_never_creates_or_leaks_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.code_requests import ledger
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    # Absent run_dir: returns "" without creating run_dir.
    assert registry.recorded_cwd_for_session(tmp_path, "missing-sid") == ""
    assert not registry.run_dir(tmp_path).exists()

    for idx in range(5):
        rec = SessionRecord(
            pid=90_000 + idx,
            kind="tui",
            session_id=f"sess-{idx}",
            conversation_name=f"conv-{idx}",
            cwd=f"/work/project-{idx}",
            model_label="test/model",
            control_port=12345 + idx,
            control_key=f"secret-key-{idx}",
        )
        registry.publish(rec, root=tmp_path)

    # First lookup populates the directory-mtime snapshot.
    assert registry.recorded_cwd_for_session(tmp_path, "sess-2") == "/work/project-2"
    assert ledger._cwd_from_runtime_record(tmp_path, "sess-4") == "/work/project-4"

    # Subsequent lookups on an unchanged run_dir must not call os.scandir at all.
    scandir_calls = 0
    real_scandir = os.scandir

    def counting_scandir(*args: Any, **kwargs: Any) -> Any:
        nonlocal scandir_calls
        scandir_calls += 1
        return real_scandir(*args, **kwargs)

    monkeypatch.setattr(os, "scandir", counting_scandir)
    for idx in range(5):
        assert registry.recorded_cwd_for_session(tmp_path, f"sess-{idx}") == f"/work/project-{idx}"
    assert registry.recorded_cwd_for_session(tmp_path, "unknown-sid") == ""
    assert scandir_calls == 0

    # Verify control_key is never cached in _CWD_SNAPSHOTS.
    dir_key = os.fspath(registry.run_dir(tmp_path))
    snap = registry._CWD_SNAPSHOTS.get(dir_key)
    assert snap is not None
    assert "secret-key-" not in repr(snap)

    # Unpublish invalidates immediately.
    registry.unpublish(90_002, root=tmp_path)
    assert registry.recorded_cwd_for_session(tmp_path, "sess-2") == ""


# ---------------------------------------------------------------------------
# 3. wire_size and _entry_wire_size exact parity with json.dumps
# ---------------------------------------------------------------------------


def test_wire_size_exact_parity_across_scalars_escapes_unicode_and_containers() -> None:
    from local_operator.session.condensed_reader import _entry_wire_size
    from local_operator.session.open_frame import StripMemo
    from local_operator.session.row_clip import wire_size

    samples: list[Any] = [
        "",
        "plain_ascii-0123456789/id:ok",
        'quote"and\\backslash',
        "\x00\x01\x08\x09\x0a\x0b\x0c\x0d\x1f\x7f",
        "café résumé — 日本語 🌊🚀",
        "".join(chr(cp) for cp in range(128)),
        0,
        -1,
        1234567890123456789,
        True,
        False,
        None,
        0.0,
        -0.0,
        3.1415926535,
        1e25,
        float("inf"),
        float("-inf"),
        float("nan"),
        {"id": "e1", "ts": 1700000000.25, "type": "message", "payload": {"k": ["a", 1, None]}},
        [1, "two", {"three": [True, False, None, "🌊"]}],
    ]
    for sample in samples:
        expected = len(json.dumps(sample, separators=(",", ":")))
        assert wire_size(sample) == expected, f"mismatch for {sample!r}"

    memo = StripMemo()
    rows = [
        {
            "id": "row-1",
            "ts": 1767000000.125,
            "ts_source": "entry",
            "type": "message",
            "payload": {"role": "assistant", "content": "hi 🌊"},
            "journal_seq": 42,
            "invocation_start": True,
        },
        {
            "id": 'weird"id\\1',
            "ts": None,
            "ts_source": "wall",
            "type": "custom",
            "payload": {"custom_type": "x"},
            "extra_key": {"nested": [1, 2, "é"]},
        },
    ]
    for row in rows:
        expected = len(json.dumps(row, separators=(",", ":")))
        assert _entry_wire_size(row, memo) == expected


# ---------------------------------------------------------------------------
# 4. skill_document._text_bytes regex exact parity
# ---------------------------------------------------------------------------


def test_skill_document_text_bytes_regex_parity_across_all_control_and_ascii_chars() -> None:
    from local_operator.hub_sync.skill_document import SkillValidationError, _text_bytes

    allowed_ctrl = {"\t", "\n", "\r"}
    for cp in range(256):
        ch = chr(cp)
        should_reject = (cp < 32 and ch not in allowed_ctrl) or cp == 127
        if should_reject:
            with pytest.raises(SkillValidationError):
                _text_bytes(f"prefix{ch}suffix")
        else:
            assert _text_bytes(f"prefix{ch}suffix") == f"prefix{ch}suffix".encode("utf-8")


# ---------------------------------------------------------------------------
# 5. profile_proposals StatDirCache hit on second read & isolation
# ---------------------------------------------------------------------------


def test_profile_proposals_iter_raw_caches_unchanged_files_and_invalidates_on_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import profile_proposals as pp

    prop_dir = pp.proposals_dir(tmp_path)
    prop_dir.mkdir(parents=True)
    for idx in range(5):
        pid = f"pp_{idx:016x}"
        payload = {
            "schema": pp.SCHEMA,
            "id": pid,
            "kind": "agent",
            "operation": "update",
            "target_id": f"agent-{idx}",
            "name": f"Agent {idx}",
            "state": pp.STATE_REJECTED,
            "created_at": 1000.0 + idx,
            "expires_at": 2000.0 + idx,
            "origin": {"session_id": "s1"},
        }
        (prop_dir / f"{pid}.json").write_text(json.dumps(payload), encoding="utf-8")
    # Non-proposal JSON and mismatched id/schema files must still be skipped.
    (prop_dir / "other.json").write_text("{}", encoding="utf-8")
    (prop_dir / "pp_badschema.json").write_text(
        json.dumps({"schema": 999, "id": "pp_badschema"}), encoding="utf-8"
    )

    pp._PROPOSALS_CACHE.clear()
    reads = 0
    real_read = pp._read

    def counting_read(path: Path) -> dict[str, Any] | None:
        nonlocal reads
        reads += 1
        return real_read(path)

    monkeypatch.setattr(pp, "_read", counting_read)

    first = list(pp._iter_raw(tmp_path))
    assert len(first) == 5
    # Only pp_*.json entries are passed to _read (5 valid + 1 badschema; other.json skipped).
    assert reads == 6

    # Mutate returned copy -> cache must stay isolated.
    first[0]["origin"]["session_id"] = "mutated"

    # Second scan re-reads ONLY the uncached badschema file (never caches None), 0 valid files!
    reads = 0
    second = list(pp._iter_raw(tmp_path))
    assert len(second) == 5
    assert reads == 1
    assert second[0]["origin"]["session_id"] == "s1"

    # Editing one proposal file re-reads ONLY that file (plus badschema).
    edited = prop_dir / "pp_0000000000000000.json"
    doc = json.loads(edited.read_text(encoding="utf-8"))
    doc["name"] = "Updated Agent 0"
    edited.write_text(json.dumps(doc), encoding="utf-8")

    reads = 0
    third = list(pp._iter_raw(tmp_path))
    assert reads == 2
    assert any(row["name"] == "Updated Agent 0" for row in third)


# ---------------------------------------------------------------------------
# 6. update._distribution_at PathDistribution fast path
# ---------------------------------------------------------------------------


def test_update_distribution_at_fast_path_skips_unrelated_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import update as update_mod

    site = tmp_path / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    # Create 40 unrelated dist-info packages and 1 local_operator dist-info.
    for i in range(40):
        d = site / f"other_pkg_{i:02d}-1.0.0.dist-info"
        d.mkdir()
        (d / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: other-pkg-{i:02d}\nVersion: 1.0.0\n",
            encoding="utf-8",
        )
    ours = site / "local_operator-9.8.7.dist-info"
    ours.mkdir()
    (ours / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: local-operator\nVersion: 9.8.7\n",
        encoding="utf-8",
    )

    opened_metadata: list[str] = []
    real_open = Path.open

    def tracking_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "METADATA":
            opened_metadata.append(self.parent.name)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracking_open)
    found = update_mod._distribution_at(tmp_path)
    assert found is not None
    assert found.version == "9.8.7"
    assert opened_metadata and set(opened_metadata) == {"local_operator-9.8.7.dist-info"}


# ---------------------------------------------------------------------------
# 7. condensed_reader zero-deepcopy parity & _condensed_run LRU cache
# ---------------------------------------------------------------------------


def test_condensed_reader_avoids_deepcopy_when_optional_inline_ui_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session import condensed_reader
    from local_operator.session.transcript import TranscriptEntry

    sdir = tmp_path / "sessions" / "sess-no-deepcopy"
    sdir.mkdir(parents=True)
    entries = [
        TranscriptEntry(
            id="u1",
            ts=1_700_000_001.0,
            type="message",
            payload={"role": "user", "content": "show card"},
        ),
        TranscriptEntry(
            id="a1",
            ts=1_700_000_002.0,
            type="message",
            payload={"role": "assistant", "content": "Here is your reply."},
            inline_ui_source_version=1,
            inline_ui_source_blocks=((0, "Here is your reply."),),
        ),
    ]
    (sdir / "transcript.jsonl").write_text(
        "".join(e.to_json() + "\n" for e in entries), encoding="utf-8"
    )

    deepcopy_calls = 0
    real_deepcopy = copy.deepcopy

    def counting_deepcopy(obj: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal deepcopy_calls
        deepcopy_calls += 1
        return real_deepcopy(obj, *args, **kwargs)

    monkeypatch.setattr(copy, "deepcopy", counting_deepcopy)
    page = condensed_reader.read_condensed_page(
        sdir,
        live=True,
        inline_ui=True,
        inline_ui_provider_login=True,
        inline_ui_image_grid=True,
    )
    assert len(page.entries) == 2
    assert deepcopy_calls == 0


def test_condensed_run_lru_caches_immutable_run_summaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.session import index_read_model as irm
    from local_operator.session.condensed_projection import CondensedRunSummary

    run = CondensedRunSummary(
        run_key="r1",
        first_seq=0,
        last_seq=1,
        first_id="u1",
        last_id="a1",
        opening_user_id="u1",
        closing_answer_id="a1",
        quiet_close_id=None,
        settled=True,
        complete=True,
        has_narration_rows=False,
        visible_seqs_by_turn=(0, 1),
        narration_seqs=(),
        cross_session_visible_seqs=(),
        segments_by_turn=(),
    )
    blob = irm._packed(run.to_payload())
    with irm._CONDENSED_RUN_CACHE_LOCK:
        irm._CONDENSED_RUN_CACHE.clear()
        irm._CONDENSED_RUN_CACHE_BYTES = 0

    decodes = 0
    real_from_payload = CondensedRunSummary.from_payload

    def counting_from_payload(raw: Any) -> Any:
        nonlocal decodes
        decodes += 1
        return real_from_payload(raw)

    monkeypatch.setattr(CondensedRunSummary, "from_payload", staticmethod(counting_from_payload))
    first = irm._condensed_run(blob)
    second = irm._condensed_run(blob)
    assert first is second
    assert decodes == 1


def _retention_segment(idx: int, buckets: int = 0) -> Any:
    from local_operator.session.condensed_projection import (
        ActionBucket,
        CondensedSegmentSummary,
    )

    return CondensedSegmentSummary(
        id=f"seg-span:a{idx}",
        run_key="run-1",
        segment_key=f"seg-{idx}",
        first_id=f"a{idx}",
        span_start_id=f"a{idx}",
        span_end_id=f"b{idx}",
        first_seq=idx * 2,
        last_seq=idx * 2 + 1,
        first_ts=1.0,
        last_ts=1.5,
        row_count=2,
        paintable_count=2,
        saw_work=True,
        is_step=False,
        closes_quietly=False,
        quiet_close_id=None,
        after_answer=False,
        completed=True,
        has_narration_rows=False,
        all_cross_session=False,
        label_kind=None,
        action_count=buckets,
        failed_count=0,
        worked_seconds=1.0,
        partial=False,
        complete=True,
        cross_session_action_count=0,
        cross_session_worked_seconds=None,
        action_buckets=tuple(ActionBucket(name="bash", op=None, count=1) for _ in range(buckets)),
        group=None,
        internal=None,
        media_seqs=(),
        media_count=0,
        stamp_ts=None,
        carries_turn_head=False,
    )


def _retention_run(run_key: str, segments: int, buckets: int = 2) -> Any:
    from local_operator.session.condensed_projection import CondensedRunSummary

    return CondensedRunSummary(
        run_key=run_key,
        first_seq=0,
        last_seq=1000,
        first_id="u1",
        last_id="a1",
        opening_user_id="u1",
        closing_answer_id="a1",
        quiet_close_id=None,
        settled=True,
        complete=True,
        has_narration_rows=False,
        visible_seqs_by_turn=(0, 1),
        narration_seqs=(),
        cross_session_visible_seqs=(),
        segments_by_turn=tuple(
            _retention_segment(i * 2 + (0 if run_key == "run-1" else 1), buckets)
            for i in range(segments)
        ),
    )


def test_condensed_run_cache_weighs_parsed_object_graph_not_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run cache budget counts parsed segments/buckets, and evicts LRU.

    A packed run blob is compressed JSON (~5 KiB for 40 segments) while the
    parsed ``CondensedRunSummary`` retains ~57 KiB of ``CondensedSegmentSummary``
    and ``ActionBucket`` objects. Charging the blob let a 16 MB budget retain
    100+ MB of tracked objects.
    """
    from local_operator.session import condensed_reader as cr
    from local_operator.session import index_read_model as irm
    from local_operator.session.condensed_projection import condensed_run_bytes

    run1 = _retention_run("run-1", segments=40, buckets=2)
    blob1 = irm._packed(run1.to_payload())
    weight1 = condensed_run_bytes(run1)
    assert weight1 >= 40 * 1024
    assert weight1 > 3 * len(blob1), "parsed graph dwarfs the packed blob"

    # One run fits; a second one over the budget evicts the LRU (oldest) entry.
    monkeypatch.setattr(irm, "_CONDENSED_RUN_CACHE_MAX_BYTES", weight1 + 1024)
    with irm._CONDENSED_RUN_CACHE_LOCK:
        irm._CONDENSED_RUN_CACHE.clear()
        irm._CONDENSED_RUN_CACHE_BYTES = 0
    first = irm._condensed_run(blob1)
    assert first.segments_by_turn[0].id == run1.segments_by_turn[0].id
    assert irm._CONDENSED_RUN_CACHE_BYTES >= weight1

    run2 = _retention_run("run-2", segments=41, buckets=2)
    blob2 = irm._packed(run2.to_payload())
    second = irm._condensed_run(blob2)
    assert second is not run1
    assert list(irm._CONDENSED_RUN_CACHE) == [blob2]
    assert irm._CONDENSED_RUN_CACHE_BYTES == condensed_run_bytes(run2) + sys.getsizeof(blob2)

    # The newest entry stays even when it ALONE exceeds the budget (one active
    # open still hits its parsed run); it is the next insertion that evicts it.
    with irm._CONDENSED_RUN_CACHE_LOCK:
        irm._CONDENSED_RUN_CACHE.clear()
        irm._CONDENSED_RUN_CACHE_BYTES = 0
    monkeypatch.setattr(irm, "_CONDENSED_RUN_CACHE_MAX_BYTES", max(1, weight1 // 2))
    irm._condensed_run(blob1)
    assert list(irm._CONDENSED_RUN_CACHE) == [blob1]
    assert irm._CONDENSED_RUN_CACHE_BYTES > irm._CONDENSED_RUN_CACHE_MAX_BYTES
    irm._condensed_run(blob2)
    assert list(irm._CONDENSED_RUN_CACHE) == [blob2]
    with irm._CONDENSED_RUN_CACHE_LOCK:
        irm._CONDENSED_RUN_CACHE.clear()
        irm._CONDENSED_RUN_CACHE_BYTES = 0

    # The hide-cross reprojection memo weighs the same parsed graph, buckets
    # included, instead of a flat 512 B per segment.
    small = _retention_run("run-3", segments=2, buckets=0)
    big = _retention_run("run-4", segments=2, buckets=2)
    assert cr._reproject_summary_units(big) - cr._reproject_summary_units(small) == (
        condensed_run_bytes(big) - condensed_run_bytes(small)
    )
    assert cr._reproject_summary_units(big) > 2 * 512 + 4 * 208


# ---------------------------------------------------------------------------
# 8. library/identity realpath_cache parity & desktop_feed quiet fast paths
# ---------------------------------------------------------------------------


def test_library_identity_realpath_cache_matches_uncached_across_symlinks(
    tmp_path: Path,
) -> None:
    from local_operator.library import identity

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    file_a = real_dir / "a.txt"
    file_b = real_dir / "b.txt"
    file_a.write_text("a", encoding="utf-8")
    file_b.write_text("b", encoding="utf-8")

    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    sym_file = real_dir / "link_a.txt"
    sym_file.symlink_to(file_a)
    dangling = real_dir / "dangling.txt"
    dangling.symlink_to(real_dir / "nonexistent_target.txt")

    paths = [
        str(file_a),
        str(file_b),
        str(sym_dir / "a.txt"),
        str(sym_dir / "b.txt"),
        str(sym_dir / "missing.txt"),
        str(sym_file),
        str(dangling),
        str(tmp_path / "no_such_dir" / "x.txt"),
    ]
    cache: dict[str, str] = {}
    for p in paths:
        assert identity.path_key(p, realpath_cache=cache) == identity.path_key(p)
    # Second pass hits exact cache with identical answers.
    for p in paths:
        assert identity.path_key(p, realpath_cache=cache) == identity.path_key(p)


def test_desktop_feed_quiet_dir_fast_paths_avoid_rescan_and_invalidate_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.server.utils.desktop_feed import DesktopFeed

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    (sessions_dir / "aaaaaaaaaaaa").mkdir()
    cr_dir = tmp_path / "code_requests"
    cr_dir.mkdir()
    (cr_dir / "aaaaaaaaaaaa.json").write_text(
        json.dumps({"schema": 1, "session_id": "aaaaaaaaaaaa", "updated_at": 100.0, "rows": []}),
        encoding="utf-8",
    )
    # Backdate directories so quiet-window guard recognizes them as quiet.
    past = time.time() - 10.0
    os.utime(sessions_dir, (past, past))
    os.utime(cr_dir, (past, past))

    feed = DesktopFeed(tmp_path)
    tok1, names1 = feed._catalogue_probe()
    cr1 = feed._code_requests_probe()
    assert names1 == ("aaaaaaaaaaaa",)
    assert list(cr1) == ["aaaaaaaaaaaa"]

    listdir_calls = 0
    scandir_calls = 0
    real_listdir = os.listdir
    real_scandir = os.scandir

    def spy_listdir(p: Any) -> Any:
        nonlocal listdir_calls
        listdir_calls += 1
        return real_listdir(p)

    def spy_scandir(p: Any = ".") -> Any:
        nonlocal scandir_calls
        scandir_calls += 1
        return real_scandir(p)

    monkeypatch.setattr(os, "listdir", spy_listdir)
    monkeypatch.setattr(os, "scandir", spy_scandir)

    tok2, names2 = feed._catalogue_probe()
    cr2 = feed._code_requests_probe()
    assert (tok2, names2) == (tok1, names1)
    assert cr2 == cr1
    assert listdir_calls == 0
    assert scandir_calls == 0

    # Creating a new session / code request bumps dir mtime -> immediate invalidation.
    (sessions_dir / "bbbbbbbbbbbb").mkdir()
    tok3, names3 = feed._catalogue_probe()
    assert tok3 != tok1
    assert names3 == ("aaaaaaaaaaaa", "bbbbbbbbbbbb")
    assert listdir_calls == 1


# ---------------------------------------------------------------------------
# 9. POSIX directory-presence memo in resume._scan_sessions_with_unlisted
# ---------------------------------------------------------------------------


def test_resume_dir_presence_memo_drops_warm_syscalls_and_preserves_exact_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Steady user dirs cost <=2 stat/lstat syscalls warm while keeping 100% freshness."""
    import sys

    if sys.platform == "win32":
        pytest.skip("POSIX ctime_ns directory-presence memo only runs on POSIX")

    from local_operator import resume as resume_mod
    from local_operator.session import side_conversations, temporary

    sessions_dir = tmp_path / "sessions"
    count = 30
    for i in range(count):
        sdir = sessions_dir / f"user{i:08x}"
        sdir.mkdir(parents=True)
        tfile = sdir / "transcript.jsonl"
        tfile.write_text("{}\n", encoding="utf-8")
        os.utime(tfile, (1000.0 + i, 1000.0 + i))

    # (a0) Fresh directories within the 2 s quiet window must NEVER read or write
    # _DIR_PRESENCE_MEMO — even if a stale memo entry carries the exact same
    # stat signature (protecting coarse-timer POSIX filesystems against same-tick
    # writes).
    target0 = sessions_dir / "user00000000"
    t0_st = os.lstat(target0)
    spoof_sig = (t0_st.st_dev, t0_st.st_ino, t0_st.st_mtime_ns, t0_st.st_ctime_ns)
    with resume_mod._DIR_PRESENCE_MEMO_LOCK:
        # Pretend target0 has no activity; a fresh dir (<2 s old) must ignore it.
        resume_mod._DIR_PRESENCE_MEMO[os.fspath(target0)] = (spoof_sig, False, False, False, ())
    rows_fresh, _, _ = resume_mod._scan_sessions_with_unlisted(tmp_path)
    assert len(rows_fresh) == count
    assert "user00000000" in {r[0] for r in rows_fresh}
    assert os.fspath(target0) not in resume_mod._DIR_PRESENCE_MEMO

    # Now advance clock past the 2 s quiet window (simulating quiet directories on disk).
    real_time_ns = time.time_ns
    clock_offset_ns = 10_000_000_000
    monkeypatch.setattr(resume_mod.time, "time_ns", lambda: real_time_ns() + clock_offset_ns)

    # First quiet scan populates _DIR_PRESENCE_MEMO; next scan hits it warm.
    rows1, _hidden, _unlisted = resume_mod._scan_sessions_with_unlisted(tmp_path)
    assert len(rows1) == count

    stat_calls = 0
    lstat_calls = 0
    real_stat = os.stat
    real_lstat = os.lstat

    def spy_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal stat_calls
        stat_calls += 1
        return real_stat(path, *args, **kwargs)

    def spy_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal lstat_calls
        lstat_calls += 1
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", spy_stat)
    monkeypatch.setattr(os, "lstat", spy_lstat)

    rows2, _hidden2, _unlisted2 = resume_mod._scan_sessions_with_unlisted(tmp_path)
    assert len(rows2) == count
    # (a) <= 2 stat/lstat syscalls per steady user session (1 lstat(dir) + 1 stat(transcript))
    # plus at most 2 constant store-level stats (origin-verdicts.json + archived index).
    assert lstat_calls == count, f"expected {count} dir lstats, got {lstat_calls}"
    assert stat_calls <= count + 2, f"expected <= {count + 2} stats, got {stat_calls}"

    monkeypatch.setattr(os, "stat", real_stat)
    monkeypatch.setattr(os, "lstat", real_lstat)

    # (b) Appending to transcript.jsonl updates activity mtime immediately on the next scan.
    with (target0 / "transcript.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    os.utime(target0 / "transcript.jsonl", (9999.0, 9999.0))
    rows_appended, _, _ = resume_mod._scan_sessions_with_unlisted(tmp_path)
    assert rows_appended[0][0] == "user00000000"
    assert rows_appended[0][1] == 9999.0

    # (c) Writing temporary.json WITH exact os.utime restoring dir mtime STILL invalidates
    # immediately via POSIX st_ctime_ns!
    target1 = sessions_dir / "user00000001"
    before_st = os.lstat(target1)
    result = temporary.write_mark(tmp_path, "user00000001", True, by="cli")
    assert result.ok
    # Even explicitly pinning exact nanosecond mtime back must still advance ctime_ns.
    os.utime(target1, ns=(before_st.st_atime_ns, before_st.st_mtime_ns))
    after_st = os.lstat(target1)
    assert after_st.st_mtime_ns == before_st.st_mtime_ns
    assert after_st.st_ctime_ns != before_st.st_ctime_ns
    rows_temp, _, _ = resume_mod._scan_sessions_with_unlisted(tmp_path)
    assert "user00000001" not in {r[0] for r in rows_temp}

    # (d1) Creating origin.json (subagent) invalidates immediately even with restored mtime.
    target2 = sessions_dir / "user00000002"
    before_st2 = os.lstat(target2)
    (target2 / resume_mod.ORIGIN_NAME).write_text(
        json.dumps({"origin": "subagent"}), encoding="utf-8"
    )
    os.utime(target2, ns=(before_st2.st_atime_ns, before_st2.st_mtime_ns))
    rows_origin, hidden_origin, _ = resume_mod._scan_sessions_with_unlisted(tmp_path)
    assert "user00000002" not in {r[0] for r in rows_origin}
    assert "user00000002" in hidden_origin

    # (d2) Creating side-conversation.json invalidates immediately.
    target3 = sessions_dir / "user00000003"
    (target3 / side_conversations._MARK).write_text("{}", encoding="utf-8")
    rows_side, _, _ = resume_mod._scan_sessions_with_unlisted(tmp_path)
    assert "user00000003" not in {r[0] for r in rows_side}


def test_resume_scan_honors_monkeypatched_side_conversations_is_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Monkeypatching ``side_conversations.is_side`` must not be bypassed by ``fast_side``."""
    from local_operator import resume as resume_mod
    from local_operator.session import side_conversations

    sdir = tmp_path / "sessions" / "user000000aa"
    sdir.mkdir(parents=True)
    (sdir / "transcript.jsonl").write_text("{}\n", encoding="utf-8")

    seen: list[str] = []

    def fake_is_side(directory: str | Path) -> bool:
        seen.append(Path(directory).name)
        return True

    monkeypatch.setattr(side_conversations, "is_side", fake_is_side)
    rows, _, _ = resume_mod._scan_sessions_with_unlisted(tmp_path)
    assert seen == ["user000000aa"]
    assert rows == []


def test_library_identity_realpath_cache_handles_nul_byte_like_uncached() -> None:
    """Embedded NUL byte paths must not raise unhandled ValueError when realpath_cache is set."""
    from local_operator.library import identity

    bad_path = "/tmp/dir/bad\x00name.txt"
    expected = identity.path_key(bad_path)
    cache: dict[str, str] = {}
    assert identity.path_key(bad_path, realpath_cache=cache) == expected
    assert identity.path_key(bad_path, realpath_cache=cache) == expected


# ---------------------------------------------------------------------------
# 10. Cold-import fast paths & birth fallback single-read (Iteration 3)
# ---------------------------------------------------------------------------


def test_harness_rows_plain_text_never_imports_references_or_sigils() -> None:
    """Plain user rows must not trigger cold imports of references/tools.builtin/sigils."""
    import subprocess
    import sys

    repo = Path(__file__).resolve().parent.parent.parent
    probe = (
        "import json, sys; "
        "from local_operator.harness.rows import user_row_text; "
        "out = user_row_text('hello plain world'); "
        "assert out == 'hello plain world', out; "
        "print(json.dumps({"
        "'references': 'local_operator.references' in sys.modules, "
        "'builtin': 'local_operator.tools.builtin' in sys.modules, "
        "'sigils': 'local_operator.sigils' in sys.modules, "
        "'skills_invoke': 'local_operator.skills.invoke' in sys.modules, "
        "'skills_embeddings': 'local_operator.skills.embeddings' in sys.modules"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(repo),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert loaded == {
        "references": False,
        "builtin": False,
        "sigils": False,
        "skills_invoke": False,
        "skills_embeddings": False,
    }, loaded


def test_memoized_bindings_and_plain_attachments_never_import_skills_manifest(
    tmp_path: Path,
) -> None:
    """Catalog census bindings and manifest-less attachments must not import skills.manifest."""
    import subprocess
    import sys

    repo = Path(__file__).resolve().parent.parent.parent
    sessions = tmp_path / "sessions"
    s1 = sessions / "sess00000001"
    s2 = sessions / "sess00000002"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)
    (s1 / "attachment.json").write_text(
        json.dumps({"team": " lopdev ", "agent": " coder ", "goal": "fast"}),
        encoding="utf-8",
    )
    # Even when skill_manifest IS a dict, _memoized_bindings_batch must not import skills.manifest.
    valid_fp = "a" * 64
    (s2 / "attachment.json").write_text(
        json.dumps(
            {
                "team": "minervadev",
                "agent": "",
                "skill_manifest": {"foo": valid_fp},
                "skill_manifest_pinned": True,
            }
        ),
        encoding="utf-8",
    )

    probe = (
        "import json, sys; from pathlib import Path; "
        "from local_operator.resume import _load_session_attachment_file; "
        "from local_operator.session.catalog import _memoized_bindings_batch; "
        f"sessions = Path({str(sessions)!r}); "
        "bindings = _memoized_bindings_batch(sessions, ['sess00000001', 'sess00000002']); "
        "assert bindings == {'sess00000001': ('lopdev', 'coder'), "
        "'sess00000002': ('minervadev', '')}, bindings; "
        "att1 = _load_session_attachment_file(sessions / 'sess00000001' / 'attachment.json'); "
        "assert att1 is not None and att1.team == 'lopdev' and att1.skill_manifest is None; "
        "print(json.dumps({"
        "'skills_manifest': 'local_operator.skills.manifest' in sys.modules, "
        "'skills_embeddings': 'local_operator.skills.embeddings' in sys.modules"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(repo),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert loaded == {"skills_manifest": False, "skills_embeddings": False}, loaded

    # In-process parity check when skill_manifest IS a valid dict.
    from local_operator.resume import _load_session_attachment_file

    att2 = _load_session_attachment_file(s2 / "attachment.json")
    assert att2 is not None
    assert att2.team == "minervadev"
    assert att2.skill_manifest == {"foo": valid_fp}
    assert att2.skill_manifest_pinned is True


def test_memoized_birth_avoids_double_stored_read_on_missing_or_corrupt_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing or corrupt created_at.json falls back directly without re-calling _stored."""
    from local_operator.session import catalog as catalog_mod
    from local_operator.session import creation as creation_mod

    sessions = tmp_path / "sessions"
    s_missing = sessions / "missing00001"
    s_corrupt = sessions / "corrupt00002"
    s_missing.mkdir(parents=True)
    s_corrupt.mkdir(parents=True)
    (s_missing / "origin.json").write_text(
        json.dumps({"origin": "fork", "forked_at": 1234.5}), encoding="utf-8"
    )
    (s_corrupt / "created_at.json").write_text("{corrupt", encoding="utf-8")
    (s_corrupt / "origin.json").write_text(
        json.dumps({"origin": "fork", "forked_at": 5678.5}), encoding="utf-8"
    )

    stored_calls: list[str] = []
    real_stored = creation_mod._stored

    def counting_stored(directory: Path) -> float | None:
        stored_calls.append(directory.name)
        return real_stored(directory)

    monkeypatch.setattr(creation_mod, "_stored", counting_stored)
    monkeypatch.setattr(catalog_mod, "_stored", counting_stored)

    catalog_mod._BIRTH_MEMO.clear()
    births = catalog_mod._memoized_births_batch(sessions, ["missing00001", "corrupt00002"])
    assert births == {"missing00001": 1234.5, "corrupt00002": 5678.5}
    # Missing sidecar failed os.stat (0 _stored calls); corrupt sidecar read once.
    assert stored_calls == ["corrupt00002"]

    stored_calls.clear()
    assert catalog_mod._memoized_birth(sessions, "missing00001") == 1234.5
    assert catalog_mod._memoized_birth(sessions, "corrupt00002") == 5678.5
    assert stored_calls == ["corrupt00002"]
    assert creation_mod.session_created_at(s_missing) == 1234.5
    assert creation_mod.session_created_at(s_corrupt) == 5678.5
