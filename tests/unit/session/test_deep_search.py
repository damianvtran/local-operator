"""Real SQLite, journal and codec tests; never depend on a sleeper finishing."""

from __future__ import annotations

import gzip
import json
import os
import sqlite3
import stat
import threading
from contextlib import closing
from pathlib import Path

import pytest

from local_operator import resume
from local_operator.session import compression
from local_operator.session import deep_search as deep
from local_operator.session import temporary
from local_operator.session.search_index import SCAN_BYTES, digest_transcript
from local_operator.session.session_search import search_store


def _message(text: str, role: str = "user", **extras: object) -> bytes:
    payload = {"role": role, "content": [{"text": text}], **extras}
    return json.dumps({"type": "message", "payload": payload}).encode() + b"\n"


def _write(root: Path, sid: str, data: bytes, codec: str | None = None) -> Path:
    directory = root / "sessions" / sid
    directory.mkdir(parents=True, exist_ok=True)
    path = compression.plain_path(directory)
    if codec == "gzip":
        path = path.with_suffix(".jsonl.gz")
        data = gzip.compress(data)
    elif codec == "zstd":
        path = path.with_suffix(".jsonl.zst")
        data = compression.zstd_decoder().compress(data)
    path.write_bytes(data)
    return path


def _sources(root: Path, *sids: str) -> deep.SearchSources:
    result = {}
    for sid in sids:
        path, codec = compression.transcript_source(root / "sessions" / sid)
        info = path.stat()
        result[sid] = (path, codec, compression.journal_file_stamp(info))
    return result


def _warm(root: Path, sources: deep.SearchSources, query: str) -> dict[str, float]:
    deep.deep_matches(root, sources, query)
    deep.drain()
    return deep.deep_matches(root, sources, query)


@pytest.mark.parametrize("codec", [None, "gzip", "zstd"])
def test_unbounded_middle_recall_without_materializing_archives(tmp_path: Path, codec: str | None):
    pad = _message("x" * (SCAN_BYTES + 1), "tool")
    data = pad + _message("Optimize desktop icons", "assistant") + pad
    path = _write(tmp_path, "middle", data, codec)
    if codec is None:
        assert "desktop" not in digest_transcript(path)
    sources = _sources(tmp_path, "middle")
    assert _warm(tmp_path, sources, "desktop icon")["middle"] > 1
    assert list(path.parent.iterdir()) == [path]
    # Porter stems icon, icons and iconic together, but not an arbitrary prefix.
    assert _warm(tmp_path, sources, "ico") == {}
    assert _warm(tmp_path, sources, "where was the chat about desktop icons?")["middle"] > 1


def test_late_words_use_the_same_unicode_and_topic_boundaries_as_the_query(tmp_path: Path):
    sid = "a" * 12
    pad = _message("x" * (SCAN_BYTES + 1), "tool")
    path = _write(
        tmp_path,
        sid,
        _message("opener") + pad + _message("Straße Ｆｉｌｅｓ İstanbul menu_bar"),
    )
    assert digest_transcript(path) == "opener"
    search_store(tmp_path, "Straße")
    deep.drain()
    for query in (
        "Straße",
        "STRASSE",
        "Ｆｉｌｅｓ",
        "files",
        "İstanbul",
        "istanbul",
        "which conversation was about menu bar",
        "what chat did we discuss menu bar in",
    ):
        assert [hit.row.id for hit in search_store(tmp_path, query)] == [sid], query


def test_late_acronyms_and_news_do_not_match_their_stems(tmp_path: Path):
    _write(tmp_path, "wrong", _message("Async IO new HTTP"))
    _write(tmp_path, "right", _message("iOS news HTTPS"))
    sources = _sources(tmp_path, "wrong", "right")
    for query in ("ios", "news", "https", "iOS news"):
        assert set(_warm(tmp_path, sources, query)) == {"right"}, query
    assert deep.deep_matches(tmp_path, sources, "ios news")["right"] > 1


def test_evidence_is_local_to_one_message_phrase_then_weighted_bm25(tmp_path: Path):
    _write(tmp_path, "user", _message("desktop icons"))
    _write(tmp_path, "assistant", _message("desktop icons", "assistant"))
    _write(tmp_path, "other", _message("icons on desktop"))
    _write(tmp_path, "unrelated", _message("desktop") + _message("icons"))
    sources = _sources(tmp_path, "user", "other", "assistant", "unrelated")
    result = _warm(tmp_path, sources, "desktop icon")
    assert result["user"] > result["assistant"] > 1 > result["other"] > 0
    assert "unrelated" not in result
    for query in ('desktop" OR "absent', "desktop NOT icons", "NEAR(icons absent)", '*:()"'):
        assert not deep.deep_matches(tmp_path, sources, query)


def test_only_visible_prose_survives_large_rows_damage_and_host_envelopes(tmp_path: Path):
    from local_operator.session.transcript_index import _MAX_KEPT_LINE_BYTES

    reference = (
        "please fix badges\n\n<operator-references>\n\n"
        "The operator's message references these paths. Content is included below.\n\n"
        "omittedref\n\n</operator-references>"
    )
    body = (
        _message("omittedtool" + "a" * (2 * _MAX_KEPT_LINE_BYTES), "tool")
        + b"{malformed\n"
        + _message("omittednotice", provider_payload={"harness_injected": True})
        + _message("[model switch] omittedlegacy")
        + _message("omittedcustom", kind="custom", custom_type="peer_message")
        + _message("omittedwake", custom_type="wake_prompt", details={"hidden": True})
        + _message("omittedtool", "tool")
        + _message("omittedsystem", "system")
        + _message("omittedhidden", "assistant", hidden=True)
        + _message("omittedinjected", injected=True)
        + _message(
            "",
            "assistant",
            content=[
                {"type": "reasoning", "text": "omittedthought"},
                {"type": "image", "text": "omittedimage", "data": "omitteddata"},
                {"type": "text", "text": "navbar"},
            ],
            tool_calls=[{"name": "omittedcall"}],
        )
        + _message(reference)
        + _message("", content="legacyformat")
    )
    _write(tmp_path, "a", body)
    sources = _sources(tmp_path, "a")
    assert _warm(tmp_path, sources, "navbar")
    assert deep.deep_matches(tmp_path, sources, "badges")
    assert deep.deep_matches(tmp_path, sources, "legacyformat")
    with closing(sqlite3.connect(deep._index_path(tmp_path))) as db:
        db.execute("CREATE VIRTUAL TABLE v USING fts5vocab(terms, 'row')")
        assert not db.execute("SELECT term FROM v WHERE term LIKE 'omitted%'").fetchall()


def test_wide_mtime_keeps_only_exact_generation_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = "a" * 12
    path = _write(tmp_path, sid, _message("earlier"))
    # Windows FILETIME starts in 1601, before the signed int64 ns range.
    # Supply that timestamp at the OS boundary, including both writer checks.
    native = compression.journal_file_stamp
    mtime = -11_644_473_600_000_000_000
    monkeypatch.setattr(compression, "journal_file_stamp", lambda st: (*native(st)[:3], mtime))
    sources = _sources(tmp_path, sid)
    assert _warm(tmp_path, sources, "earlier")
    with closing(sqlite3.connect(deep._index_path(tmp_path))) as db:
        assert deep._manifest(db)[sid][3] == mtime
        # A writer racing a completed refresh must recognize the same stamp
        # and do no work, not delete and replace an already-current index.
        deep._index(db, sid, sources[sid])
        assert db.total_changes == 0
    path.write_bytes(_message("updated"))  # same file ID and size, new time only
    mtime += 100
    changed = _sources(tmp_path, sid)
    assert not deep.deep_matches(tmp_path, changed, "earlier")
    deep.drain()
    assert deep.deep_matches(tmp_path, changed, "updated")
    assert not deep.deep_matches(tmp_path, changed, "earlier")


def test_damaged_mtime_reindexes_only_its_source(tmp_path: Path) -> None:
    for sid in ("good", "damaged"):
        _write(tmp_path, sid, _message("lunarpine"))
    sources = _sources(tmp_path, "good", "damaged")
    assert set(_warm(tmp_path, sources, "lunarpine")) == {"good", "damaged"}
    rounded = 1.6582292655021697e19  # what a wide value rounds to in an INTEGER column
    with closing(sqlite3.connect(deep._index_path(tmp_path))) as db:
        with db:
            db.execute("UPDATE sources SET mtime = ? WHERE sid = 'damaged'", (rounded,))
        known = deep._manifest(db)
        assert known["good"] == deep._stamp(sources["good"])
        assert known["damaged"][3] != int(rounded)
    # The good source answers at once; the damaged one waits for its reindex.
    assert set(deep.deep_matches(tmp_path, sources, "lunarpine")) == {"good"}
    deep.drain()
    assert set(deep.deep_matches(tmp_path, sources, "lunarpine")) == {"good", "damaged"}
    with closing(sqlite3.connect(deep._index_path(tmp_path))) as db:
        assert deep._manifest(db)["damaged"] == deep._stamp(sources["damaged"])
        # Replaced, not indexed a second time beside the stale messages.
        assert db.execute("SELECT count(*) FROM docs WHERE sid = 'damaged'").fetchone() == (1,)


def test_append_reads_only_suffix_and_rotation_replaces_prior_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = _write(tmp_path, "active", _message("earlier"))
    assert _warm(tmp_path, _sources(tmp_path, "active"), "earlier")
    scanned = []
    parse = deep._message

    def record(line: bytes):
        scanned.append(line)
        return parse(line)

    monkeypatch.setattr(deep, "_message", record)
    addition = _message("newtopic")
    with path.open("ab") as out:
        out.write(addition)
    appended = _sources(tmp_path, "active")
    assert not deep.deep_matches(tmp_path, appended, "earlier")
    deep.drain()
    assert deep.deep_matches(tmp_path, appended, "earlier")
    assert deep.deep_matches(tmp_path, appended, "newtopic")
    assert scanned == [addition]
    rotated = path.with_suffix(".new")
    rotated.write_bytes(_message("current " * 10))
    rotated.replace(path)
    updated = _sources(tmp_path, "active")
    assert not deep.deep_matches(tmp_path, updated, "newtopic")
    deep.drain()
    assert deep.deep_matches(tmp_path, updated, "current")
    assert not deep.deep_matches(tmp_path, updated, "earlier")
    assert not deep.deep_matches(tmp_path, updated, "newtopic")


def test_same_size_and_mtime_replacement_retires_deleted_terms(tmp_path: Path):
    sid = "a" * 12
    head = _message("opener") + _message("x" * (SCAN_BYTES + 1), "tool")
    path = _write(tmp_path, sid, head + _message("nebula nectarine"))
    before = path.stat()
    search_store(tmp_path, "nectarine")
    deep.drain()
    assert [hit.row.id for hit in search_store(tmp_path, "nectarine")] == [sid]
    replacement = path.with_suffix(".new")
    replacement.write_bytes(head + _message("nebula raspberry"))
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(path)
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert not os.path.samestat(before, after)
    assert not search_store(tmp_path, "nectarine")
    deep.drain()
    assert not search_store(tmp_path, "nectarine")
    assert [hit.row.id for hit in search_store(tmp_path, "raspberry")] == [sid]


@pytest.mark.parametrize("change", ["temporary", "hidden", "append"])
def test_queued_source_needs_both_the_approved_stamp_and_visibility(tmp_path: Path, change: str):
    sid = "b" * 12
    path = _write(tmp_path, sid, _message("privateword"))
    queued = _sources(tmp_path, sid)
    if change == "temporary":
        assert temporary.write_mark(tmp_path, sid, True, by="tui").ok
    elif change == "hidden":
        resume.mark_session_origin(path.parent, resume.ORIGIN_SUBAGENT)
    else:
        # No marker to catch this case: an approved path isn't approval to
        # read a different generation even if the chat is still visible.
        with path.open("ab") as out:
            out.write(_message("later"))
    deep.deep_matches(tmp_path, queued, "privateword")
    deep.drain()
    with closing(sqlite3.connect(deep._index_path(tmp_path))) as db:
        assert not deep._manifest(db)


@pytest.mark.parametrize("when", ["queued", "open"])
def test_a_queued_generation_never_persists_later_temporary_prose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
):
    sid = "b" * 12
    path = _write(tmp_path, sid, _message("public"))
    paused, release = threading.Event(), threading.Event()
    target = "_index" if when == "queued" else "_message"
    original = getattr(deep, target)

    def pause(*args):
        paused.set()
        release.wait(timeout=10)
        return original(*args)

    monkeypatch.setattr(deep, target, pause)
    try:
        assert search_store(tmp_path, "public")
        assert paused.wait(timeout=10)
        assert temporary.write_mark(tmp_path, sid, True, by="tui").ok
        with path.open("ab") as out:
            out.write(_message("postmarklychee"))
    finally:
        release.set()
        deep.drain()
    assert not search_store(tmp_path, "postmarklychee")
    with closing(sqlite3.connect(deep._index_path(tmp_path))) as db:
        hits = db.execute("SELECT rowid FROM terms WHERE terms MATCH 'postmarklychee'")
        assert not hits.fetchall()


def test_append_during_scan_commits_a_bounded_prefix_for_next_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    first = _message("before")
    last = _message("after")
    path = _write(tmp_path, "active", first)
    parse = deep._message
    scanned = []

    def grow(line: bytes):
        scanned.append(line)
        if len(scanned) == 1:
            with path.open("ab") as out:
                out.write(last)
        return parse(line)

    monkeypatch.setattr(deep, "_message", grow)
    deep.deep_matches(tmp_path, _sources(tmp_path, "active"), "before")
    deep.drain()
    current = _sources(tmp_path, "active")
    assert not deep.deep_matches(tmp_path, current, "before")
    deep.drain()
    assert deep.deep_matches(tmp_path, current, "after")
    assert deep.deep_matches(tmp_path, current, "before")
    assert scanned == [first, last]


def test_deleted_is_reclaimed_but_narrow_views_do_not_invalidate_archived(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = _write(tmp_path, "gone", _message("apricot"))
    _write(tmp_path, "kept", _message("apricot"), "gzip")
    all_rows = _sources(tmp_path, "gone", "kept")
    assert set(_warm(tmp_path, all_rows, "apricot")) == set(all_rows)
    with monkeypatch.context() as mp:
        mp.setattr(deep, "_schedule", lambda *_: pytest.fail("unchanged view enqueued work"))
        assert not deep.deep_matches(tmp_path, {}, "apricot")
        assert set(deep.deep_matches(tmp_path, _sources(tmp_path, "gone"), "apricot")) == {"gone"}
        assert set(deep.deep_matches(tmp_path, all_rows, "apricot")) == set(all_rows)
    path.unlink()
    path.parent.rmdir()
    assert set(deep.deep_matches(tmp_path, _sources(tmp_path, "kept"), "apricot")) == {"kept"}
    deep.drain()
    with closing(sqlite3.connect(deep._index_path(tmp_path))) as db:
        assert set(deep._manifest(db)) == {"kept"}


def test_cold_read_does_not_block_or_drop_other_roots_and_queued_subsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    alpha, beta = tmp_path / "alpha", tmp_path / "beta"
    _write(alpha, "same", _message("oranges"))
    _write(beta, "same", _message("pears"))
    _write(alpha, "late", _message("cherries"))
    _write(alpha, "last", _message("berries"))
    assert _warm(alpha, _sources(alpha, "same"), "orange")
    entered, release = threading.Event(), threading.Event()
    parse = deep._message
    seen = []

    def pause(line: bytes):
        seen.append(line)
        entered.set()
        release.wait(timeout=10)
        return parse(line)

    monkeypatch.setattr(deep, "_message", pause)
    try:
        assert not deep.deep_matches(alpha, _sources(alpha, "late"), "cherries")
        assert entered.wait(timeout=10)
        assert deep.deep_matches(alpha, _sources(alpha, "same", "late"), "oranges")
        assert not deep.deep_matches(beta, _sources(beta, "same"), "oranges")
        assert not deep.deep_matches(alpha, _sources(alpha, "last"), "berries")
        assert len(seen) == 1
    finally:
        release.set()
        deep.drain()
    assert len(seen) == 3
    assert deep.deep_matches(beta, _sources(beta, "same"), "pears")
    assert not deep.deep_matches(alpha, _sources(alpha, "same"), "pears")
    assert deep.deep_matches(alpha, _sources(alpha, "late"), "cherries")
    assert deep.deep_matches(alpha, _sources(alpha, "last"), "berries")


def test_damaged_archive_does_not_publish_partial_or_starve_following_source(tmp_path: Path):
    path = _write(tmp_path, "bad", _message("partial"), "gzip")
    path.write_bytes(path.read_bytes()[:-2])
    _write(tmp_path, "ok", _message("fine"))
    sources = _sources(tmp_path, "bad", "ok")
    assert deep.deep_matches(tmp_path, sources, "partial") == {}
    deep.drain()
    index = deep._index_path(tmp_path)
    if os.name == "posix":
        assert stat.S_IMODE(index.stat().st_mode) == 0o600
        assert stat.S_IMODE(index.parent.stat().st_mode) == 0o700
    with closing(sqlite3.connect(index)) as db:
        assert set(deep._manifest(db)) == {"ok"}
        count = db.execute("SELECT count(*) FROM terms WHERE terms MATCH 'partial'").fetchone()
        assert count == (0,)
    assert deep.deep_matches(tmp_path, _sources(tmp_path, "ok"), "fine")


def test_cache_errors_cannot_break_normal_search(tmp_path: Path):
    _write(tmp_path, "a", _message("unchanged"))
    sources = _sources(tmp_path, "a")
    index = deep._index_path(tmp_path)
    index.parent.mkdir(mode=0o700, parents=True)
    index.touch(mode=0o600)
    index.write_bytes(b"not a database")
    assert not deep.deep_matches(tmp_path, sources, "unchanged")
    deep.drain()
    assert index.read_bytes() == b"not a database"


def test_foreground_pauses_the_worker_without_blocking_or_starvation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    entered, progressed = threading.Event(), threading.Event()
    pause = deep._yield_to_search

    def report():
        entered.set()
        pause()
        progressed.set()

    monkeypatch.setattr(deep, "_yield_to_search", report)
    _write(tmp_path, "a", _message("statuses"))
    sources = _sources(tmp_path, "a")
    try:
        with deep.foreground():
            with deep.foreground():
                assert not deep.deep_matches(tmp_path, sources, "status")
                assert entered.wait(timeout=10)
                assert not progressed.is_set()
            assert progressed.wait(timeout=10)
    finally:
        deep.drain()
    assert deep.deep_matches(tmp_path, sources, "status")


def test_same_store_via_alias_reuses_physical_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = tmp_path / "store"
    alias = tmp_path / "alias"
    _write(root, "same", _message("menu bar"), "gzip")
    alias.symlink_to(root, target_is_directory=True)
    assert _warm(alias, _sources(alias, "same"), "menu bar")
    monkeypatch.setattr(deep, "_schedule", lambda *_: pytest.fail("alias triggered a rebuild"))
    assert deep.deep_matches(root, _sources(root, "same"), "menu bar")["same"] > 1
