"""Only product-local native parent evidence can add Antigravity selections."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from local_operator.harness_import import store
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources import antigravity
from local_operator.harness_import.types import ImportRequest
from local_operator.tools.harness_import_tool import execute_harness_import

_PARENT, _CHILD, _NEXT, _MISSING, _OTHER = [f"00000000-0000-4000-8000-{i:012d}" for i in range(5)]


def _journal(root: Path, uid: str, label: str) -> Path:
    path = root / "brain" / uid / ".system_generated" / "logs" / "transcript.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"step_index": 0, "type": "PLANNER_RESPONSE", "source": "MODEL", "content": label}
    path.write_text(json.dumps(row) + "\n")
    return path


def _sidecar(root: Path, parent: str, child: str) -> Path:
    path = root / "brain" / parent / ".system_generated" / "subagents" / f"{child}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"conversationId": child, "subagentDescriptor": {}, "state": "DONE"})
    )
    return path


def _index(root: Path, *rows) -> Path:
    path = root / "conversation_summaries.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY, title TEXT, "
            "parent_conversation_id TEXT, nesting_depth INTEGER)"
        )
        db.executemany("INSERT INTO conversation_summaries VALUES (?, ?, ?, ?)", rows)
    return path


@pytest.mark.asyncio
async def test_link_sources_and_explicit_standalone_selection(isolated):
    home, config = isolated
    root = home / ".gemini" / "antigravity"
    for uid in (_PARENT, _CHILD, _NEXT):
        _journal(root, uid, "Visible response")
    (root / "brain" / _MISSING).mkdir()
    _index(
        root,
        (_PARENT, "Native parent", "", 0),
        (_CHILD, "", _PARENT, 1),  # No sidecar on some releases.
        (_MISSING, "", _PARENT, 1),
        (_OTHER, "DB-only", _PARENT, 1),
    )
    _sidecar(root, _CHILD, _NEXT)  # A newer journal not indexed yet.
    _sidecar(root, _PARENT, _MISSING)
    service = HarnessImportService(config)
    parent, child, nested = [f"app:{uid}" for uid in (_PARENT, _CHILD, _NEXT)]
    adapter = antigravity.AntigravityAdapter()
    assert adapter.child_links() == {child: parent, nested: child}
    assert [s.source_id for s in adapter.list_sessions()] == [parent]
    rows = {s.source_id: s for s in adapter.list_sessions(include_subagents=True)}
    assert rows[child].parent_source_id == parent and rows[nested].parent_source_id == child
    assert rows[f"app:{_MISSING}"].availability == "metadata_only"
    (direct,) = adapter.resolve_sessions([child])
    assert direct.source_id == child and direct.availability == "full"
    for include in (False, True):
        listed = await execute_harness_import(
            "synthetic-list",
            {"op": "sessions", "source": "antigravity", "include_subagents": include},
        )
        assert listed.details is not None
        public = {r["source_id"]: r["kind"] for r in listed.details["sessions"]}
        assert public == (
            {
                parent: "conversation",
                child: "subagent",
                nested: "subagent",
                f"app:{_MISSING}": "subagent",
            }
            if include
            else {parent: "conversation"}
        )
        request = ImportRequest(
            sources=["antigravity"],
            session_ids={"antigravity": [parent]},
            include_subagents=include,
        )
        preview = await service.preview(request)
        assert {row["source_id"] for row in preview.sessions} == (
            {parent, child, nested} if include else {parent}
        )
    # Missing, same-product journals must not fan out, nor block the valid sibling.
    _journal(root, _MISSING, "Now present")
    assert adapter.child_links()[f"app:{_MISSING}"] == parent


def test_unambiguous_links_only_and_never_an_identity_from_message_text(isolated):
    home, _ = isolated
    root = home / ".gemini" / "antigravity"
    for uid in (_PARENT, _CHILD, _NEXT, _OTHER):
        _journal(root, uid, f"Parent conversation: {_PARENT}")
    _journal(home / ".gemini" / "antigravity-cli", _MISSING, "Other product")
    _sidecar(root, _PARENT, _MISSING)
    _sidecar(root, _PARENT, _CHILD)
    competing = _sidecar(root, _OTHER, _CHILD)
    _sidecar(root, _NEXT, _OTHER)
    _sidecar(root, _OTHER, _NEXT)
    adapter = antigravity.AntigravityAdapter()
    assert adapter.child_links() == {}
    competing.unlink()
    assert adapter.child_links() == {f"app:{_CHILD}": f"app:{_PARENT}"}
    # A conflicting DB claim, a root, or inconsistent depth cannot authorize
    # expansion. Changing metadata must also invalidate a warm link lookup.
    path = _index(root, (_CHILD, None, _OTHER, 1), (_PARENT, "Parent", "", 0))
    with closing(sqlite3.connect(path)) as db:
        for parent, depth, valid in [
            (_OTHER, 1, False),
            ("", 0, False),
            (_PARENT, 2, False),
            (_PARENT, 1, True),
        ]:
            db.execute(
                "UPDATE conversation_summaries SET parent_conversation_id=?, nesting_depth=? "
                "WHERE conversation_id=?",
                (parent, depth, _CHILD),
            )
            db.commit()
            assert adapter.child_links() == ({f"app:{_CHILD}": f"app:{_PARENT}"} if valid else {})


@pytest.mark.parametrize(
    "fault",
    ["symlink", "directory", "journal", "duplicate", "mismatch", "oversize", "spawn", "traversal"],
)
def test_unsafe_claims_and_journals_never_expand(isolated, monkeypatch, fault):
    home, _ = isolated
    root = home / ".gemini" / "antigravity"
    _journal(root, _PARENT, "Parent")
    journal = _journal(root, _CHILD, "Reply")
    file = _sidecar(root, _PARENT, _CHILD)
    adapter = antigravity.AntigravityAdapter()
    assert adapter.child_links() == {f"app:{_CHILD}": f"app:{_PARENT}"}
    if fault in ("symlink", "directory", "journal"):
        target = {"symlink": file, "directory": file.parent, "journal": journal.parent}[fault]
        moved = target.rename(home / "outside")
        target.symlink_to(moved)
    elif fault == "duplicate":
        file.write_text('{"conversationId":"other",' + file.read_text()[1:])
    elif fault == "oversize":
        monkeypatch.setattr(store, "MAX_LINE_BYTES", file.stat().st_size - 1)
    else:
        data = json.loads(file.read_bytes())
        if fault == "spawn":
            data["spawnStepIndex"] = False
        else:
            data["conversationId"] = _OTHER if fault == "mismatch" else "../../" + _CHILD
        file.write_text(json.dumps(data))
    assert adapter.child_links() == {}


def test_indexed_primary_browse_skips_hidden_journals_and_fallback_work(isolated, monkeypatch):
    home, _ = isolated
    root = home / ".gemini" / "antigravity"
    for uid in (_PARENT, _CHILD, _NEXT, _OTHER):
        journal = _journal(root, uid, "Hidden label")
        stamp = 1_700_000_000_000_000_000
        os.utime(journal, ns=(stamp, stamp))
    (root / "brain" / _MISSING).mkdir()
    _index(
        root,
        (_PARENT, "Visible subject", "", 0),
        (_CHILD, "", _PARENT, 1),
        (_NEXT, "Subject two", "", 0),
        (_OTHER, "Independent", "", 0),
    )
    _sidecar(root, _PARENT, _CHILD)
    opened = []
    original = store.open_source_file

    def count_open(root, *parts, name):
        if name == "transcript.jsonl":
            opened.append(parts[0])
        return original(root, *parts, name=name)

    monkeypatch.setattr(store, "open_source_file", count_open)
    monkeypatch.setattr(antigravity, "topic_title", lambda *_: pytest.fail("hidden fallback"))
    monkeypatch.setattr(
        antigravity, "product_links", lambda *_: pytest.fail("redundant sidecar pass")
    )
    adapter = antigravity.AntigravityAdapter()
    assert not adapter.browse_page(query="Hidden label").sessions and opened == []
    (empty,) = adapter.browse_page(query="Antigravity · APP").sessions
    assert empty.availability == "metadata_only" and opened == []
    assert empty.warnings == ["antigravity_transcript_missing"]
    page = adapter.browse_page(query="subject", limit=1)
    assert page.complete and page.has_more and page.next_cursor
    assert sorted(opened) == sorted([_PARENT, _NEXT])
    more = adapter.browse_page(query="SUBJECT", limit=1, cursor=page.next_cursor)
    assert more.complete and not more.has_more and more.next_cursor is None
    assert {s.display_title for s in page.sessions + more.sessions} == {
        "Visible subject",
        "Subject two",
    }
    assert len(opened) == 2
    assert not adapter.browse_page(query="Hidden label").sessions and len(opened) == 2


def test_cached_fallback_invalidates_after_rename_and_body_changes(isolated):
    home, _ = isolated
    root = home / ".gemini" / "antigravity"
    journal = _journal(root, _PARENT, "Initial heading")
    adapter = antigravity.AntigravityAdapter()
    assert not adapter.browse_page(query="later").sessions
    (first,) = adapter.browse_page(query="initial").sessions
    assert first.display_title == "Initial heading"
    db = _index(root, (_PARENT, "Sidebar name", "", 0))
    assert not adapter.browse_page(query="initial").sessions
    assert adapter.browse_page(query="sidebar").sessions
    _journal(root, _PARENT, "Updated heading")
    assert adapter.browse_page(query="sidebar").sessions
    db.unlink()
    assert not adapter.browse_page(query="sidebar").sessions
    (updated,) = adapter.browse_page(query="updated").sessions
    assert updated.display_title == "Updated heading"
    _journal(root, _PARENT, "Changed heading")
    assert not adapter.browse_page(query="updated").sessions
    assert adapter.browse_page(query="changed").sessions
    # Selection must validate the middle of the body even after a warm hit.
    journal.write_bytes(journal.read_bytes() + b" " * 70_000 + b"\nnot-json\n" + b" " * 70_000)
    (resolved,) = adapter.resolve_sessions([updated.source_id])
    assert resolved.availability == "unsupported"
