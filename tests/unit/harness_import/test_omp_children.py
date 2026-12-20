"""Synthetic omp artifact sessions: discovery, selection and native replay."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_operator.harness_import import manifest
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources.omp import OmpAdapter
from local_operator.harness_import.types import ImportRequest
from local_operator.session.transcript import Transcript


def _session(path: Path, sid: str, parent: Path | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        {"type": "title", "v": 1, "title": f"Synthetic {sid}"},
        {
            "type": "session",
            "id": sid,
            "version": 3,
            "parentSession": str(parent) if parent else None,
        },
        {"type": "message", "id": "a", "message": {"role": "user", "content": f"Only {sid}"}},
    ]
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    return path


@pytest.mark.asyncio
async def test_omp_only_verified_descendants_follow_the_parent(isolated):
    home, config = isolated
    root = home / ".omp/agent/sessions/--cwd--"
    parent = _session(root / "journal.jsonl", "parent")
    _session(root / "fork.jsonl", "fork", parent)
    child = _session(root / "journal/helper.jsonl", "child", parent)
    _session(root / "journal/helper/research.jsonl", "grandchild", child)
    _session(root / "journal/orphan.jsonl", "orphan", home / "outside.jsonl")
    adapter = OmpAdapter()
    assert {row.source_id for row in adapter.list_sessions()} == {"parent", "fork"}
    links = {"child": "parent", "grandchild": "child"}
    assert adapter.child_links() == links
    for sessions in (
        adapter.list_sessions(include_subagents=True),
        adapter.browse_page(include_subagents=True).sessions,
        adapter.resolve_sessions(["child", "grandchild"], include_subagents=True),
    ):
        assert {s.source_id: s.parent_source_id for s in sessions if s.parent_source_id} == links
        assert all(s.kind == "subagent" for s in sessions if s.source_id in links)
    (found,) = adapter.browse_page(limit=1, query="grandchild", include_subagents=True).sessions
    assert found.parent_source_id == "child"

    request = ImportRequest(
        sources=["omp"], session_ids={"omp": ["parent"]}, include_subagents=True
    )
    service = HarnessImportService(config)
    preview = await service.preview(request)
    assert preview.total_sessions == preview.total_messages == 3
    result = await service.import_sessions(request)
    assert {s.source_id for s in result.sessions} == {"parent", "child", "grandchild"}
    for row in result.sessions:
        assert row.outcome == "imported"
        directory = config / "sessions" / row.target_session_id
        data = manifest.read_manifest(directory)
        assert data and data["parent_source_session_id"] == links.get(row.source_id)
        assert f"Only {row.source_id}" in Transcript(directory).path.read_text()
    retry = await service.import_sessions(request)
    assert [s.outcome for s in retry.sessions] == ["skipped_already_imported"] * 3


def test_omp_never_links_duplicates_cycles_or_symlinks(isolated):
    home, _ = isolated
    root = home / ".omp/agent/sessions/--cwd--"
    parent = _session(root / "p.jsonl", "p")
    _session(root / "p/one.jsonl", "same", parent)
    _session(root / "p/two.jsonl", "same", parent)
    one = _session(root / "p/a.jsonl", "a", root / "p/b.jsonl")
    _session(root / "p/b.jsonl", "b", one)
    outside = _session(home / "other/secret.jsonl", "not-ours", parent)
    (root / "p/escape.jsonl").symlink_to(outside)
    (root / "p/escaped-dir").symlink_to(outside.parent, target_is_directory=True)
    adapter = OmpAdapter()
    assert adapter.child_links() == {}
    assert not adapter.resolve_sessions(["not-ours"], include_subagents=True)
