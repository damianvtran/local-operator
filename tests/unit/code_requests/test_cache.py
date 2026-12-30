"""The cache: disk round-trips, bounds, TTLs, dirty marks, the two throttles."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.code_requests import cache
from local_operator.code_requests.adapters.base import FetchOutcome
from local_operator.code_requests.refs import Ref, parse_any


def _ref(url: str) -> Ref:
    """A parsed ref, typed: ``parse_any`` returns ``Ref | None`` and a module
    constant narrowed by an ``assert`` does not stay narrowed inside functions,
    which is exactly where these tests consume it."""
    ref = parse_any(url)
    assert ref is not None, url
    return ref


REF = _ref("https://github.com/o/r/pull/7")
GLREF = _ref("https://gitlab.com/g/s/p/-/merge_requests/4")


@pytest.fixture(autouse=True)
def _clean_memory():
    cache._reset_for_tests()
    yield
    cache._reset_for_tests()


def test_entry_round_trips_memory_and_disk(tmp_path: Path) -> None:
    entry = {
        "key": REF.key,
        "pieces": {"summary": {"title": "t"}},
        "validators": {"summary": {"etag": "x"}},
    }
    assert cache.write_entry(tmp_path, entry, ref=REF)
    read = cache.read_entry(tmp_path, REF)
    assert read is not None and read["pieces"]["summary"]["title"] == "t"
    assert read["schema"] == cache.ENTRY_SCHEMA
    # The memory copy is only a memo of the disk file: clearing memory (a
    # restart) makes the next read go to disk, which repopulates memory, and
    # drop_entry clears both tiers.
    cache._reset_for_tests()
    assert cache.read_entry(tmp_path, REF) is not None
    cache.drop_entry(tmp_path, REF)
    assert cache.read_entry(tmp_path, REF) is None


def _state_entry(state: str) -> dict[str, Any]:
    return {"key": REF.key, "pieces": {"summary": {"title": "t", "raw_state": state}}}


def _summary_state(tmp_path: Path) -> str | None:
    read = cache.read_entry(tmp_path, REF)
    assert read is not None
    return read["pieces"]["summary"]["raw_state"]


def _disk_payload(state: str, **extra: Any) -> str:
    return json.dumps(
        {
            "schema": cache.ENTRY_SCHEMA,
            "key": REF.key,
            "pieces": {"summary": {"title": "t", "raw_state": state, **extra}},
        }
    )


def test_sibling_atomic_replace_invalidates_the_memory_copy(tmp_path: Path) -> None:
    # The desktop backend and a session runtime share this cache dir: a memory
    # hit must never shadow a sibling process's newer disk entry (an MR that was
    # memoized as closed while merging, then merged by the runtime).
    path = cache.entry_path(tmp_path, host=REF.host, project=REF.project, number=REF.number)
    assert cache.write_entry(tmp_path, _state_entry("closed"), ref=REF)
    assert _summary_state(tmp_path) == "closed"

    # A sibling process's atomic write: temp file in the same dir + os.replace.
    sibling = path.with_name(path.name + ".sibling.tmp")
    sibling.write_text(_disk_payload("merged"), encoding="utf-8")
    os.replace(sibling, path)
    assert _summary_state(tmp_path) == "merged"


def test_sibling_removal_invalidates_the_memory_copy(tmp_path: Path) -> None:
    path = cache.entry_path(tmp_path, host=REF.host, project=REF.project, number=REF.number)
    assert cache.write_entry(tmp_path, _state_entry("open"), ref=REF)
    assert cache.read_entry(tmp_path, REF) is not None
    path.unlink()
    assert cache.read_entry(tmp_path, REF) is None


def test_in_place_rewrite_same_inode_is_detected(tmp_path: Path) -> None:
    # A plain (non-atomic) rewrite keeps the inode; the size/mtime change must
    # still invalidate the memoized copy.
    path = cache.entry_path(tmp_path, host=REF.host, project=REF.project, number=REF.number)
    assert cache.write_entry(tmp_path, _state_entry("closed"), ref=REF)
    inode = path.stat().st_ino
    assert _summary_state(tmp_path) == "closed"
    path.write_text(_disk_payload("merged", note="rewritten in place"), encoding="utf-8")
    assert path.stat().st_ino == inode
    assert _summary_state(tmp_path) == "merged"


def test_warm_unchanged_hit_is_served_from_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cache.write_entry(tmp_path, _state_entry("open"), ref=REF)
    reads = 0
    real_read_disk_entry = cache._read_disk_entry

    def counting_read_disk_entry(path: Path):
        nonlocal reads
        reads += 1
        return real_read_disk_entry(path)

    monkeypatch.setattr(cache, "_read_disk_entry", counting_read_disk_entry)
    assert _summary_state(tmp_path) == "open"
    assert _summary_state(tmp_path) == "open"
    assert reads == 0


def test_failed_write_leaves_no_servable_memory_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "_write_text", lambda path, text: False)
    assert cache.write_entry(tmp_path, _state_entry("open"), ref=REF) is False
    # Nothing landed on disk, so there is no disk identity to validate the
    # memory copy against: disk decides, and disk has nothing.
    assert cache.read_entry(tmp_path, REF) is None


def test_failed_write_over_prior_entry_does_not_memoize_the_unpersisted_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MINOR-1: with an older entry already on disk, a failed write must not
    # leave memory serving the content that never landed.
    assert cache.write_entry(tmp_path, _state_entry("closed"), ref=REF)
    cache._reset_for_tests()  # cold memory: nothing but the write could memoize
    monkeypatch.setattr(cache, "_write_text", lambda path, text: False)
    assert cache.write_entry(tmp_path, _state_entry("merged"), ref=REF) is False
    assert _summary_state(tmp_path) == "closed"
    assert _summary_state(tmp_path) == "closed"


def test_read_race_with_sibling_replace_does_not_pin_stale_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MAJOR-2 (read path): a sibling atomic replace landing right after our
    # content snapshot must not memoize the sibling's file token over our older
    # bytes — such a pair would validate forever and serve the stale copy.
    path = cache.entry_path(tmp_path, host=REF.host, project=REF.project, number=REF.number)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_disk_payload("closed"), encoding="utf-8")
    real_read = cache._read_disk_entry
    raced = False

    def racing_read(target: Path) -> tuple[dict[str, Any] | None, tuple[int, int, int] | None]:
        nonlocal raced
        data, token = real_read(target)
        if not raced and target == path:
            raced = True
            sibling = path.with_name(path.name + ".sibling.tmp")
            sibling.write_text(_disk_payload("merged"), encoding="utf-8")
            os.replace(sibling, path)
        return data, token

    monkeypatch.setattr(cache, "_read_disk_entry", racing_read)
    first = cache.read_entry(tmp_path, REF)
    assert first is not None
    assert first["pieces"]["summary"]["raw_state"] == "closed"
    assert raced
    # The next reads must see the sibling's state, not the pinned old snapshot.
    assert _summary_state(tmp_path) == "merged"
    assert _summary_state(tmp_path) == "merged"
    # And once the memo pair exists, a further sibling write is still seen.
    sibling = path.with_name(path.name + ".sibling2.tmp")
    sibling.write_text(_disk_payload("closed", note="reopened"), encoding="utf-8")
    os.replace(sibling, path)
    assert _summary_state(tmp_path) == "closed"


def test_write_race_with_sibling_replace_never_pins_our_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MAJOR-2 (write path): a sibling replace landing right after our atomic
    # write must not have our content memoized under the sibling's token.
    path = cache.entry_path(tmp_path, host=REF.host, project=REF.project, number=REF.number)
    real_write = cache._write_text
    raced = False

    def racing_write(target: Path, text: str) -> bool:
        nonlocal raced
        ok = real_write(target, text)
        if ok and not raced and target == path:
            raced = True
            sibling = path.with_name(path.name + ".sibling.tmp")
            sibling.write_text(_disk_payload("merged"), encoding="utf-8")
            os.replace(sibling, path)
        return ok

    monkeypatch.setattr(cache, "_write_text", racing_write)
    assert cache.write_entry(tmp_path, _state_entry("closed"), ref=REF)
    assert raced
    assert json.loads(path.read_text(encoding="utf-8"))["pieces"]["summary"]["raw_state"] == (
        "merged"
    )
    assert _summary_state(tmp_path) == "merged"
    assert _summary_state(tmp_path) == "merged"


def test_schema_mismatch_is_ignored_not_misread(tmp_path: Path) -> None:
    path = cache.entry_path(tmp_path, host=REF.host, project=REF.project, number=REF.number)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": cache.ENTRY_SCHEMA + 1, "pieces": {}}), encoding="utf-8")
    assert cache.read_entry(tmp_path, REF) is None


def test_bound_keeps_newest_comments_and_caps_bodies(tmp_path: Path) -> None:
    long_body = "x" * (cache.COMMENT_BODY_MAX + 50)
    comments = [{"id": f"c{i}", "body": long_body, "created_at": i} for i in range(60)]
    entry = {"pieces": {"comments": comments, "summary": {"title": "t"}}}
    cache.write_entry(tmp_path, entry, ref=REF)
    read = cache.read_entry(tmp_path, REF)
    assert read is not None
    stored = read["pieces"]["comments"]
    assert len(stored) == cache.COMMENT_KEEP_MAX
    # Newest kept: the last id survives, the earliest do not.
    assert stored[-1]["id"] == "c59"
    assert stored[0]["id"] == f"c{60 - cache.COMMENT_KEEP_MAX}"
    # Body capped with the marker, and the marker is honest about truncation.
    assert stored[0]["body"].endswith("[truncated]")
    assert len(stored[0]["body"]) == cache.COMMENT_BODY_MAX + len("\n[truncated]")


def test_ttl_table_matches_the_design(tmp_path: Path) -> None:
    open_pending = {"state": "open", "ci": {"status": "pending"}}
    open_settled = {"state": "open", "ci": {"status": "success"}}
    assert cache.ttl_seconds(open_pending, forge="github") == 60.0
    assert cache.ttl_seconds(open_pending, forge="gitlab") == 90.0
    assert cache.ttl_seconds(open_settled, forge="github") == 300.0
    assert cache.ttl_seconds({"state": "merged"}, forge="github") == 86400.0
    assert cache.ttl_seconds(None, forge="github") is None


def test_is_expired_follows_checked_at() -> None:
    now = time.time()
    entry = {"state": "open", "ci": {"status": "success"}, "checked_at": now - 301}
    assert cache.is_expired(entry, forge="github")
    fresh = {"state": "open", "ci": {"status": "success"}, "checked_at": now}
    assert not cache.is_expired(fresh, forge="github")


def test_dirty_marks_merge_consume_and_respect_since(tmp_path: Path) -> None:
    key = REF.key
    assert cache.mark_dirty(tmp_path, "s1", keys=[key])
    assert cache.mark_dirty(tmp_path, "s1", keys=["other"])
    info = cache.read_dirty(tmp_path, "s1")
    assert info["keys"] == [key, "other"]
    snapshot = info["at"]
    # A mark that landed AFTER the snapshot survives the consume (the race the
    # ``since`` guard exists for).
    time.sleep(0.01)
    assert cache.mark_dirty(tmp_path, "s1", keys=["late"])
    cache.clear_dirty(tmp_path, "s1", keys=[key], since=snapshot)
    assert cache.read_dirty(tmp_path, "s1")["keys"] == [key, "other", "late"]
    later = cache.read_dirty(tmp_path, "s1")["at"]
    cache.clear_dirty(tmp_path, "s1", keys=[key, "other"], since=later)
    assert cache.read_dirty(tmp_path, "s1")["keys"] == ["late"]


def test_dirty_all_is_a_noop_without_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A session with no tracked rows must not litter the store: the mark's own
    # ledger check gates it (``ledger.read_index`` returns None here).
    assert cache.mark_dirty(tmp_path, "s1", all_rows=True) is False
    assert cache.read_dirty(tmp_path, "s1")["all"] is False


def test_cooling_until_reset_and_exponential_fallback() -> None:
    # REAL time here, not a synthetic epoch: ``cooling_map`` stamps against the
    # wall clock, so a 1970-era value would be filtered out as already-lifted.
    now = time.time()
    # A GitHub reset header wins.
    until = cache.note_rate_limited("github.com", reset_at=now + 120, now=now)
    assert until == now + 120
    assert cache.cooling_map() == {"github.com": now + 120}
    cache.note_host_success("github.com")
    assert cache.cooling_map() == {}
    # No headers: 30 s, then 60 s for an immediate second offence (doubling).
    first = cache.note_rate_limited("gitlab.com", now=now)
    assert first == now + cache.BACKOFF_BASE_S
    second = cache.note_rate_limited("gitlab.com", now=now)
    assert second == now + 2 * cache.BACKOFF_BASE_S
    # Retry-After wins when present.
    third = cache.note_rate_limited("gitlab.com", retry_after=45, now=now)
    assert third == now + 45


def test_key_backoff_doubles_and_clears() -> None:
    now = 2_000_000.0
    assert cache.note_key_failure("k", now=now) == now + cache.BACKOFF_BASE_S
    assert cache.note_key_failure("k", now=now) == now + 2 * cache.BACKOFF_BASE_S
    assert cache.key_backoff_until("k", now=now) is not None
    cache.clear_key_backoff("k")
    assert cache.key_backoff_until("k", now=now) is None


def test_merge_pieces_replaces_keeps_and_preserves_stored_validators() -> None:
    stored = {
        "pieces": {"summary": {"title": "old"}, "comments": [{"id": "c1"}]},
        "validators": {"summary": {"etag": "s1"}, "comments": {"etag": "c1"}},
    }
    outcome = FetchOutcome()
    outcome.pieces["summary"] = {"title": "new"}
    outcome.not_modified.add("comments")
    outcome.validators["summary"] = {"etag": "s2"}
    pieces, validators = cache.merge_pieces(stored, outcome)
    assert pieces["summary"]["title"] == "new"
    assert pieces["comments"] == [{"id": "c1"}]  # untouched piece kept
    assert validators["comments"] == {"etag": "c1"}  # its validator kept
    assert validators["summary"] == {"etag": "s2"}  # replaced by the fetch


def test_fetch_dir_is_per_host_and_project_encoded(tmp_path: Path) -> None:
    path = cache.entry_path(tmp_path, host="gitlab.com", project="a/b/c", number=4)
    assert path.parent.name == "gitlab.com"
    assert path.name == "a%2Fb%2Fc__4.json"
    dirty = cache.dirty_path(tmp_path, "abcdef123456")
    assert dirty.parent.name == ".dirty"


# ---------------------------------------------------------------------------
# review round 1: F2 (the `all` mark is consumable), F10 (the sweep rotates),
# F5 (the LRU bound is exercised)
# ---------------------------------------------------------------------------


def _seed_index(tmp_path: Path, session_id: str = "s1") -> None:
    """An index with one row: ``mark_dirty(all_rows=True)`` is a no-op without rows."""
    from local_operator.code_requests import ledger
    from local_operator.code_requests.scan import Row, ScanResult

    assert ledger.write_index(tmp_path, session_id, ScanResult(rows=[Row(ref=REF)]))


def test_clear_dirty_consume_all_removes_the_whole_mark(tmp_path: Path) -> None:
    _seed_index(tmp_path)
    cache.mark_dirty(tmp_path, "s1", all_rows=True)
    cache.clear_dirty(tmp_path, "s1", keys=["k1", "k2"], consume_all=True)
    assert not cache.dirty_path(tmp_path, "s1").exists()


def test_clear_dirty_consume_all_still_respects_since(tmp_path: Path) -> None:
    _seed_index(tmp_path)
    cache.mark_dirty(tmp_path, "s1", all_rows=True)
    snapshot = cache.read_dirty(tmp_path, "s1")["at"] - 1.0
    time.sleep(0.01)
    cache.mark_dirty(tmp_path, "s1", all_rows=True)  # a newer mark
    cache.clear_dirty(tmp_path, "s1", keys=["k1"], since=snapshot, consume_all=True)
    assert cache.read_dirty(tmp_path, "s1")["all"] is True  # newer mark survived
    cache.clear_dirty(tmp_path, "s1", keys=None)
    assert not cache.dirty_path(tmp_path, "s1").exists()


def test_clear_dirty_without_consume_all_leaves_the_all_flag(tmp_path: Path) -> None:
    _seed_index(tmp_path)
    cache.mark_dirty(tmp_path, "s1", all_rows=True)
    cache.clear_dirty(tmp_path, "s1", keys=["k1"])
    assert cache.read_dirty(tmp_path, "s1")["all"] is True


def test_sweep_rotates_across_hosts(tmp_path: Path, monkeypatch) -> None:
    """A store whose unremovable prefix trips the budget still reaches the rest.

    The stale files live in ``c.example``, and hosts ``a``/``b`` hold FRESH
    files that the walk counts but cannot remove. Without rotation the walk
    dies in the same first hosts pass after pass and ``c`` is never visited
    (review round 1, F10); the cursor resumes past the host the limit fired in.
    """
    stale = time.time() - cache.SWEEP_AGE_S - 10
    for host, count, old in (
        ("a.example", 4, False),
        ("b.example", 1, False),
        ("c.example", 2, True),
    ):
        for n in range(1, count + 1):
            path = cache.entry_path(tmp_path, host=host, project="p", number=n)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
            if old:
                os.utime(path, (stale, stale))
    monkeypatch.setattr(cache, "_SWEEP_LIMIT", 4)
    cache._reset_for_tests()  # other tests may have moved the cursor
    for _ in range(2):
        cache.sweep(tmp_path, min_interval_s=0.0)
    remaining = {p.name for p in cache.fetch_dir(tmp_path).glob("c.example/*.json")}
    assert remaining == set(), "after the rotation reaches it, host c is swept"


def test_lru_eviction_keeps_the_newest_entries(tmp_path: Path) -> None:
    cap = cache.MEM_ENTRIES_PER_HOST
    for n in range(1, cap + 6):
        ref = _ref(f"https://github.com/o/r/pull/{n}")
        entry = {"key": ref.key, "pieces": {"summary": {"number": n}}}
        assert cache.write_entry(tmp_path, entry, ref=ref)
    bucket = cache._MEMORY.get("github.com")
    assert bucket is not None
    assert len(bucket) == cap
    first = _ref("https://github.com/o/r/pull/1")
    assert first.key not in bucket  # evicted from MEMORY
    read = cache.read_entry(tmp_path, first)
    assert read is not None, "the evicted entry is still on disk"


def test_gitea_pending_ttl_is_explicitly_90s() -> None:
    pending = {"state": "open", "ci": {"status": "pending"}}
    assert cache.ttl_seconds(pending, forge="gitea") == cache.TTL_OPEN_PENDING_GITEA_S
    assert cache.ttl_seconds(pending, forge="gitea") == 90.0
    assert cache.ttl_seconds(pending, forge="github") == cache.TTL_OPEN_PENDING_GITHUB_S
    assert cache.ttl_seconds(pending, forge="gitlab") == cache.TTL_OPEN_PENDING_GITLAB_S


def test_sweep_enforces_byte_cap_preferring_over_7d_then_oldest(tmp_path: Path) -> None:
    """sweep(..., max_bytes=...) evicts >7d entries first, then oldest overall until under cap."""
    cache._reset_for_tests()
    now = 1_800_000_000.0
    specs = [
        ("github.com", 1, now - 10 * 86400.0, 400),  # >7d oldest
        ("gitlab.com", 2, now - 8 * 86400.0, 400),  # >7d second
        ("github.com", 3, now - 3 * 86400.0, 400),  # <=7d older
        ("gitlab.com", 4, now - 1 * 86400.0, 400),  # <=7d newest
    ]
    paths: list[Path] = []
    for host, num, mtime, size in specs:
        p = cache.entry_path(tmp_path, host=host, project="p", number=num)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * size)
        os.utime(p, (mtime, mtime))
        paths.append(p)

    # Total is 1600 bytes; cap at 500 -> evicts #1, #2 (>7d) and #3 (older <=7d), keeping #4.
    removed = cache.sweep(tmp_path, now=now, min_interval_s=0.0, max_bytes=500)
    assert removed == 3
    assert [p.exists() for p in paths] == [False, False, False, True]


def test_sweep_byte_cap_includes_top_level_scan_caches_evicting_orphans_first(
    tmp_path: Path,
) -> None:
    """Top-level <sid>.json scan-cache files count toward max_bytes, with orphaned
    sessions evicted before >7d live caches and <=7d live caches, even with no host dirs."""
    cache._reset_for_tests()
    now = 1_800_000_000.0
    root = cache.fetch_dir(tmp_path)
    root.mkdir(parents=True, exist_ok=True)
    sessions = tmp_path / "sessions"
    (sessions / "live_old").mkdir(parents=True)
    (sessions / "live_fresh").mkdir(parents=True)

    # Orphaned scan cache is the NEWEST file, yet must evict FIRST (bucket 0).
    orphan_new = root / "gone_session.json"
    orphan_new.write_bytes(b"o" * 400)
    os.utime(orphan_new, (now - 60.0, now - 60.0))

    # Live >7d scan cache (bucket 1, oldest).
    live_old = root / "live_old.json"
    live_old.write_bytes(b"l" * 400)
    os.utime(live_old, (now - 10 * 86400.0, now - 10 * 86400.0))

    # Host >7d cache (bucket 1, second oldest).
    host_old = cache.entry_path(tmp_path, host="github.com", project="p", number=1)
    host_old.parent.mkdir(parents=True, exist_ok=True)
    host_old.write_bytes(b"h" * 400)
    os.utime(host_old, (now - 8 * 86400.0, now - 8 * 86400.0))

    # Live <=7d scan cache (bucket 2, kept).
    live_fresh = root / "live_fresh.json"
    live_fresh.write_bytes(b"f" * 400)
    os.utime(live_fresh, (now - 1 * 86400.0, now - 1 * 86400.0))

    # Total = 1600 B, cap = 900 B -> evicts orphan_new (400) then live_old (400) -> 800 <= 900.
    removed = cache.sweep(tmp_path, now=now, min_interval_s=0.0, max_bytes=900)
    assert removed == 2
    assert not orphan_new.exists()
    assert not live_old.exists()
    assert host_old.exists()
    assert live_fresh.exists()

    # Also works when NO host subdirectories exist at all.
    cfg2 = tmp_path / "no_hosts"
    root2 = cache.fetch_dir(cfg2)
    root2.mkdir(parents=True, exist_ok=True)
    (cfg2 / "sessions" / "keep_me").mkdir(parents=True)
    orph2 = root2 / "dead_sid.json"
    keep2 = root2 / "keep_me.json"
    orph2.write_bytes(b"a" * 500)
    keep2.write_bytes(b"b" * 500)
    os.utime(orph2, (now - 10.0, now - 10.0))
    os.utime(keep2, (now - 3600.0, now - 3600.0))
    cache._reset_for_tests()
    assert cache.sweep(cfg2, now=now, min_interval_s=0.0, max_bytes=600) == 1
    assert not orph2.exists()
    assert keep2.exists()


def test_negative_hits_only_probe_the_host_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = [REF, *(_ref(f"https://github.com/o/r/pull/{n}") for n in range(1, 5))]
    for ref in refs:
        assert cache.read_entry(tmp_path, ref) is None

    original = Path.stat
    stats: list[Path] = []

    def count_stat(path: Path, **kwargs: Any) -> os.stat_result:
        if path.is_relative_to(tmp_path):
            stats.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(Path, "stat", count_stat)
    with cache.batch_dir_mtimes():
        for ref in refs:
            assert cache.read_entry(tmp_path, ref) is None
    host_dir = cache.fetch_dir(tmp_path) / "github.com"
    assert stats == [host_dir]

    # A sibling process creates the host directory and populates a missing
    # entry. The next batch sees it even though this reader never wrote it.
    host_dir.mkdir(parents=True)
    path = cache.entry_path(tmp_path, host=REF.host, project=REF.project, number=REF.number)
    path.write_text(_disk_payload("open"), encoding="utf-8")
    assert cache.read_entry(tmp_path, REF) is not None


def test_project_prefix_reuse_is_scoped_and_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = cache.quote
    calls = 0

    def count_quote(value: str, *, safe: str) -> str:
        nonlocal calls
        calls += 1
        return original(value, safe=safe)

    monkeypatch.setattr(cache, "quote", count_quote)

    def path(root: Path, host: str, project: str, number: int) -> Path:
        return cache.entry_path(root, host=host, project=project, number=number)

    first = path(tmp_path, "example.org", "a/b", 1)
    assert path(tmp_path, "example.org", "a/b", 2) == first.with_name("a%2Fb__2.json")
    assert calls == 1
    info = cache._cached_project_prefix.cache_info
    assert path(tmp_path / "other", "example.org", "a/b", 1) != first
    assert path(tmp_path, "other.org", "a/b", 1) != first
    assert path(tmp_path, "example.org", "a%2Fb", 1) != first

    # A long externally supplied name keeps its ordinary spelling without
    # retaining it. An unbounded stream of different projects stays capped.
    before = info()
    large = "x" * (cache._PREFIX_KEY_MAX_CHARS + 1)
    assert path(tmp_path, "example.org", large, 1).name == large + "__1.json"
    assert info() == before
    for number in range(1500):
        path(tmp_path, "example.org", f"a/{number}", number)
    assert info().currsize == 128
