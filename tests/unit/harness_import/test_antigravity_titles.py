"""Only the matching Antigravity product's sidebar title decorates a journal."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from local_operator import resume
from local_operator.harness_import import store
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources.antigravity import AntigravityAdapter
from local_operator.harness_import.sources.antigravity_titles import ConversationTitles
from local_operator.harness_import.types import ImportRequest
from local_operator.redaction_shapes import REDACTION_MARKER

_ID = "ab13ebf9-0cba-4100-8142-c61503f6c587"
_OTHER = "ab13ebf9-0cba-4100-8142-c61503f6c588"
_DB = "conversation_summaries.db"
_SNIPPET = "Check the sample drawing."
_FIXTURE = Path(__file__).parent / "fixtures" / "antigravity" / "antigravity-native.jsonl"


def _journal(root: Path, sid: str = _ID) -> Path:
    path = root / "brain" / sid / ".system_generated" / "logs" / "transcript.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(_FIXTURE.read_bytes())
    return path


def _database(root: Path, title: str | bytes | None) -> Path:
    path = root / _DB
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY, "
            "title TEXT, preview TEXT)"
        )
        db.executemany(
            "INSERT INTO conversation_summaries VALUES (?, ?, 'Private preview')",
            [(_ID, title), (_OTHER, "Index alone")],
        )
    return path


def test_private_snapshot_replays_wal_and_caches_only_unchanged_files(isolated, monkeypatch):
    home, _ = isolated
    root = home / ".gemini" / "antigravity"
    root.mkdir(parents=True)
    path = _database(root, "Original")
    titles = ConversationTitles()
    snapshots = []
    connect = sqlite3.connect

    def private_connect(database, **kwargs):
        copied = Path(unquote(urlsplit(database).path))
        assert copied.parent != root and copied.parent.stat().st_mode & 0o077 == 0
        assert not (copied.parent / (_DB + "-shm")).exists()
        snapshots.append(copied.parent)
        return connect(database, **kwargs)

    with closing(connect(path)) as db, store.open_source_directory(root) as fd:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        monkeypatch.setattr(sqlite3, "connect", private_connect)
        for count, title in enumerate(("First edit", "Next edit"), 1):
            db.execute(
                "UPDATE conversation_summaries SET title=? WHERE conversation_id=?", (title, _ID)
            )
            db.commit()
            assert title.encode() not in path.read_bytes()
            original = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}
            assert titles.for_root("app", fd)[_ID] == title
            assert titles.for_root("app", fd)[_ID] == title
            assert len(snapshots) == count and not snapshots[-1].exists()
            assert {
                p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()
            } == original


@pytest.mark.asyncio
async def test_sidebar_title_wins_in_search_selection_preview_and_new_target(isolated):
    home, config = isolated
    root = home / ".gemini" / "antigravity"
    path = _journal(root)
    original = path.read_bytes()
    index = _database(root, "  Roof\u202eplan\nSYNTHETIC_API_TOKEN=synthetic-sidebar-secret")
    title = f"Roof plan SYNTHETIC_API_TOKEN={REDACTION_MARKER}"
    sid = f"app:{_ID}"
    service = HarnessImportService(config)
    for _ in range(2):
        (row,) = (await service.browse_page("antigravity", query="ROOF plan")).sessions
        assert (row.source_id, row.display_title) == (sid, title)
    for needle in (_SNIPPET, "Private preview", "synthetic-sidebar-secret", "Index alone"):
        assert not (await service.browse_page("antigravity", query=needle)).sessions
    for full in (False, True):
        (row,), complete = await service.resolve_sessions(
            "antigravity", [sid], full_validation=full
        )
        assert complete and row.display_title == title
    request = ImportRequest(sources=["antigravity"], session_ids={"antigravity": [sid]})
    (preview,) = (await service.preview(request)).sessions
    assert preview["title"] == title and preview["availability"] == "full"
    (result,) = (await service.import_sessions(request)).sessions
    assert result.outcome == "imported" and path.read_bytes() == original
    directory = config / "sessions" / result.target_session_id
    saved = directory / "title.json"
    assert json.loads(saved.read_text())["text"] == title

    resume.write_session_title(directory, "Local rename", user_set=True, past_names=[title])
    with closing(sqlite3.connect(index)) as db, db:
        db.execute(
            "UPDATE conversation_summaries SET title='New subject' WHERE conversation_id=?", (_ID,)
        )
    (renamed,) = (await service.browse_page("antigravity", query="new subject")).sessions
    assert renamed.source_id == sid
    (retry,) = (await service.import_sessions(request)).sessions
    assert (retry.outcome, retry.target_session_id) == ("skipped_already_imported", directory.name)
    followup = {
        "step_index": 9,
        "type": "USER_INPUT",
        "source": "USER_EXPLICIT",
        "content": "Continue",
    }
    path.write_bytes(original + json.dumps(followup).encode() + b"\n")
    (grown,) = (await service.import_sessions(request)).sessions
    assert (grown.outcome, grown.target_session_id) == ("resumed", directory.name)
    assert json.loads(saved.read_text())["text"] == "Local rename"
    index.unlink()
    (fallback,) = (await service.browse_page("antigravity")).sessions
    assert fallback.display_title == _SNIPPET


def test_exact_uuid_is_product_scoped_and_index_cannot_create_sessions(isolated):
    home, _ = isolated
    roots = home / ".gemini"
    for product, title in (("antigravity", "Desktop"), ("antigravity-cli", "Terminal")):
        _journal(roots / product)
        _database(roots / product, title)
    ide = roots / "antigravity-ide"
    _journal(ide, _ID.upper())
    _database(ide, "Not this UUID spelling")
    adapter = AntigravityAdapter()
    expected = {f"app:{_ID}": "Desktop", f"cli:{_ID}": "Terminal", f"ide:{_ID.upper()}": _SNIPPET}
    for rows in (adapter.list_sessions(), adapter.browse_page().sessions):
        assert {row.source_id: row.display_title for row in rows} == expected
    assert not adapter.resolve_sessions([f"app:{_OTHER}"])
    # Existing directories with missing journals stay metadata-only, even
    # when a matching index row provides a real title.
    (roots / "antigravity" / "brain" / _OTHER).mkdir()
    (missing,) = adapter.resolve_sessions([f"app:{_OTHER}"])
    assert (missing.display_title, missing.availability) == ("Index alone", "metadata_only")


@pytest.mark.parametrize("title", [None, "  \n  ", _ID, b"Not a text title"])
def test_unusable_names_never_fall_through_to_preview(isolated, title):
    home, _ = isolated
    root = home / ".gemini" / "antigravity"
    _journal(root)
    _database(root, title)
    (row,) = AntigravityAdapter().browse_page().sessions
    assert row.display_title == _SNIPPET


@pytest.mark.parametrize(
    "problem",
    [
        "absent",
        "corrupt",
        "link",
        "hardlink",
        "wal-link",
        "oversize",
        "view",
        "generated",
        "duplicate",
        "invalid-utf8",
    ],
)
def test_bad_optional_index_preserves_valid_journal_and_scan_status(isolated, monkeypatch, problem):
    home, _ = isolated
    root = home / ".gemini" / "antigravity"
    _journal(root)
    path = root / _DB
    if problem == "corrupt":
        path.write_bytes(b"not sqlite")
    elif problem == "link":
        path.symlink_to(_database(home, "Outside root"))
    elif problem == "hardlink":
        path.hardlink_to(_database(home, "Outside root"))
    elif problem == "wal-link":
        _database(root, "Do not trust a partial copy")
        (root / (_DB + "-wal")).symlink_to(home / "missing")
    elif problem == "oversize":
        _database(root, "Too big")
        monkeypatch.setattr(store, "MAX_SOURCE_BYTES", path.stat().st_size - 1)
    elif problem == "view":
        with closing(sqlite3.connect(path)) as db:
            db.execute(
                "CREATE VIEW conversation_summaries AS "
                f"SELECT '{_ID}' conversation_id, 'Fake' title"
            )
    elif problem == "generated":
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY, "
                "preview TEXT, title TEXT AS (preview))"
            )
            db.execute("INSERT INTO conversation_summaries VALUES (?, 'Private preview')", (_ID,))
    elif problem == "duplicate":
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE conversation_summaries (conversation_id TEXT, title TEXT)")
            db.executemany(
                "INSERT INTO conversation_summaries VALUES (?, ?)",
                [(_ID, "First"), (_ID, "Second")],
            )
    elif problem == "invalid-utf8":
        with closing(sqlite3.connect(_database(root, "Old"))) as db, db:
            db.execute("UPDATE conversation_summaries SET title=CAST(X'80' AS TEXT)")
    page = AntigravityAdapter().browse_page()
    (row,) = page.sessions
    assert page.complete and row.availability == "full" and row.display_title == _SNIPPET
