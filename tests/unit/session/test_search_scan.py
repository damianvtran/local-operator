"""The store search scan shares observations, never membership, between its stages."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import pytest

from local_operator import resume
from local_operator.harness.types import Message, TextContent
from local_operator.session import archived, search_index, side_conversations, temporary
from local_operator.session.deep_search import SearchSources
from local_operator.session.errors import SessionStoreUnavailable
from local_operator.session.transcript import Transcript

A = "a" * 12
B = "b" * 12


def _append(directory: Path, text: str) -> None:
    transcript = Transcript(directory)
    asyncio.run(transcript.append_message(Message(role="user", content=[TextContent(text=text)])))


def _query(root: Path, *, include_archived: bool = False):
    scan: resume.SearchScan = {}
    rows = resume.recent_session_rows(
        root, include_opened_by=False, include_archived=include_archived, scan=scan, strict=True
    )
    sources: SearchSources = {}
    digests = search_index.build_index(root, [row.id for row in rows], scan=scan, sources=sources)
    assert not scan, "observations must be consumed, not retained for another query"
    return {row.id: row for row in rows}, digests, sources


def test_restart_and_warm_search_reuse_names_and_probe_each_source_once(tmp_path, monkeypatch):
    first, second = (tmp_path / "sessions" / sid for sid in (A, B))
    _append(first, "first topic")
    _append(second, "compressed opener")
    resume.write_session_title(first, "Workstream", user_set=True, past_names=["Old topic"])
    opened_by = {"label": "project", "agent": "coder", "session": B}
    resume.mark_session_origin(first, resume.ORIGIN_AGENT_WORKSTREAM, opened_by=opened_by)
    plain = first / "transcript.jsonl"
    other = second / "transcript.jsonl"
    archive = second / "transcript.jsonl.gz"
    archive.write_bytes(gzip.compress(other.read_bytes()))
    other.unlink()

    # On a virgin cache, absent sidecars must not cost another open for aliases.
    read_names = search_index.read_title_names
    name_reads = []

    def track_names(directory):
        name_reads.append(directory)
        return read_names(directory)

    with monkeypatch.context() as patch:
        patch.setattr(search_index, "read_title_names", track_names)
        cold = _query(tmp_path)
    assert name_reads == [first]
    rows, digests, sources = cold
    assert rows[A].opened_by is None and rows[A].name == "Workstream"
    assert rows[B].name == "compressed opener" and "Old topic" in digests[A]
    assert {row.id: row for row in resume.recent_session_rows(tmp_path)}[A].opened_by == opened_by
    for sid, source, codec in ((A, plain, None), (B, archive, "gzip")):
        info = source.stat()
        assert sources[sid] == (
            source,
            codec,
            (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns),
        )

    # A new process has only the on-disk projections. Neither the workstream
    # attribution nor the opener-only archive should need opening even then.
    monkeypatch.setattr(resume, "_TITLE_MEMO", {})
    monkeypatch.setattr(resume, "_OPENER_MEMO", {})
    resume._SEARCH_NAMES.clear()
    search_index._INDEX_CACHE.clear()
    opened: list[Path] = []
    stats: Counter[Path] = Counter()
    real_open, real_stat = io.open, os.stat

    def track_open(path, *args, **kwargs):
        if not isinstance(path, int):
            opened.append(Path(path))
        return real_open(path, *args, **kwargs)

    def track_stat(path, *args, **kwargs):
        if not isinstance(path, int):
            stats[Path(path)] += 1
        return real_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(io, "open", track_open)
        assert _query(tmp_path) == cold
        assert search_index.index_path(tmp_path) in opened
        assert not any(path.parent in (first, second) for path in opened)
        opened.clear()
        patch.setattr(os, "stat", track_stat)
        assert _query(tmp_path) == cold
    assert not opened
    assert stats[first] == stats[second] == 0
    for directory in (first, second):
        for name in (
            "title.json",
            "transcript.jsonl",
            "transcript.jsonl.gz",
            "transcript.jsonl.zst",
        ):
            assert stats[directory / name] == 1


def test_renames_new_messages_archive_restore_and_disposal_are_immediate(tmp_path):
    session = tmp_path / "sessions" / A
    _append(session, "original opener")
    plain = session / "transcript.jsonl"
    archive = session / "transcript.jsonl.gz"
    archive.write_bytes(gzip.compress(plain.read_bytes()))
    plain.unlink()
    assert _query(tmp_path)[2][A][0] == archive

    # A restored plain file wins even before the old archive is retired.
    plain.write_bytes(gzip.decompress(archive.read_bytes()))
    _append(session, "new subject")
    rows, digests, sources = _query(tmp_path)
    assert sources[A][0] == plain and "new subject" in digests[A]
    assert rows[A].name == "original opener"
    resume.write_session_title(session, "New label", user_set=True, past_names=["Alias"])
    rows, digests, _ = _query(tmp_path)
    assert rows[A].name == "New label" and "Alias" in digests[A]
    title = session / "title.json"
    old = title.stat()
    resume.write_session_title(session, "New title", user_set=True, past_names=["Topic"])
    os.utime(title, ns=(old.st_atime_ns, old.st_mtime_ns))
    rows, digests, _ = _query(tmp_path)
    assert rows[A].name == "New title" and "Topic" in digests[A] and "Alias" not in digests[A]
    title.unlink()
    assert _query(tmp_path)[0][A].name == "original opener"
    shutil.rmtree(session)
    assert _query(tmp_path) == ({}, {}, {})
    assert json.loads(search_index.index_path(tmp_path).read_text())["entries"] == {}
    assert json.loads((tmp_path / "cache/session_search_names.v1.json").read_text()) == {}


def test_membership_is_live_even_if_a_wider_query_cached_the_body(tmp_path):
    session = tmp_path / "sessions" / A
    _append(session, "a remembered topic")
    resume.mark_session_origin(session, resume.ORIGIN_FORK, forked_at=1.0)
    assert _query(tmp_path)[0][A].forked
    archived.set_archived(tmp_path, A, True)
    assert _query(tmp_path) == ({}, {}, {})
    assert _query(tmp_path, include_archived=True)[0][A].archived
    archived.set_archived(tmp_path, A, False)
    assert temporary.write_mark(tmp_path, A, True, by="tui").ok
    assert _query(tmp_path, include_archived=True) == ({}, {}, {})
    assert temporary.write_mark(tmp_path, A, False, by="tui").ok
    resume.mark_session_origin(session, resume.ORIGIN_SUBAGENT)
    assert _query(tmp_path) == ({}, {}, {})
    (session / resume.ORIGIN_NAME).unlink()
    assert A in _query(tmp_path)[2]  # Do not wait for the next sidebar epoch.
    side_conversations.mark(session, B, side_conversations.SideSnapshot(require_approval=False))
    assert _query(tmp_path) == ({}, {}, {})
    assert side_conversations.promote(session)
    assert A in _query(tmp_path)[2]


def test_failed_read_is_not_indexed_and_cannot_poison_a_later_query(tmp_path, monkeypatch):
    session = tmp_path / "sessions" / A
    _append(session, "original opener")
    resume.write_session_title(session, "Real title", user_set=True, past_names=[])
    real_open = io.open

    def denied(path, *args, **kwargs):
        if path in (session / "title.json", session / "transcript.jsonl"):
            raise PermissionError
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(io, "open", denied)
        rows, digests, sources = _query(tmp_path)
        assert rows[A].name == digests[A] == ""
        assert sources == {}
    rows, digests, sources = _query(tmp_path)
    assert rows[A].name == "Real title" and "original opener" in digests[A]
    assert set(sources) == {A}
    # A cached readable body must not authorize a changed permission mode.
    plain = session / "transcript.jsonl"
    plain.chmod(0)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(io, "open", denied)
            assert _query(tmp_path)[2] == {}
    finally:
        plain.chmod(0o600)
    assert _query(tmp_path)[2][A][0] == plain


def test_an_incomplete_scan_does_not_choose_an_older_archive(tmp_path, monkeypatch):
    session = tmp_path / "sessions" / A
    _append(session, "current plain content")
    plain = session / "transcript.jsonl"
    (session / "transcript.jsonl.gz").write_bytes(gzip.compress(b""))
    real_stat = os.stat

    def failed(path, *args, **kwargs):
        if path == plain or path == str(plain):
            raise PermissionError
        return real_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", failed)
        assert _query(tmp_path)[2] == {}
    assert _query(tmp_path)[2][A][0] == plain


def test_supplied_rows_never_use_observations_from_a_different_store(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    _append(first / "sessions" / A, "one")
    _append(second / "sessions" / A, "two")
    scan: resume.SearchScan = {}
    resume.recent_session_rows(first, scan=scan)
    assert scan
    sources: SearchSources = {}
    assert search_index.build_index(second, [A], scan=scan, sources=sources)[A] == "two"
    assert sources[A][0].is_relative_to(second)
    assert search_index.build_index(second, [], sources=sources) == {}
    assert not sources
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "sessions").touch()
    with pytest.raises(SessionStoreUnavailable):
        resume.recent_session_rows(broken, strict=True, scan=scan)
    assert not scan
