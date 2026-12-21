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


def _session(path: Path, sid: str, parent: Path | None = None, *, pi: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        {
            "type": "session",
            "id": sid,
            "version": 3,
            "parentSession": str(parent) if parent else None,
        },
        {"type": "message", "id": "a", "message": {"role": "user", "content": f"Only {sid}"}},
    ]
    if not pi:
        entries.insert(0, {"type": "title", "v": 1, "title": f"Synthetic {sid}"})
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


@pytest.mark.asyncio
async def test_omp_requires_the_launcher_at_each_artifact_stem(isolated):
    home, config = isolated
    sessions = home / ".omp/agent/sessions"
    a, b = sessions / "--a--", sessions / "--b--"
    alpha = _session(a / "alpha.jsonl", "alpha")
    beta = _session(b / "beta.jsonl", "beta")
    helper = _session(a / "alpha/helper.jsonl", "helper", alpha)
    _session(a / "alpha/helper/task.jsonl", "task", helper)
    _session(b / "beta/helper.jsonl", "other-helper", beta)
    _session(b / "beta/unrelated.jsonl", "cross-project", alpha)
    _session(b / "beta/helper/task.jsonl", "nested-cross-project", helper)
    _session(a / "alpha/helper/skip.jsonl", "skips-launcher", alpha)
    _session(a / "missing/false.jsonl", "missing-launcher", alpha)

    adapter = OmpAdapter()
    assert adapter.child_links() == {"helper": "alpha", "task": "helper", "other-helper": "beta"}
    assert not adapter.resolve_sessions(
        ["cross-project", "nested-cross-project", "skips-launcher", "missing-launcher"],
        include_subagents=True,
    )
    request = ImportRequest(sources=["omp"], session_ids={"omp": ["alpha"]}, include_subagents=True)
    result = await HarnessImportService(config).import_sessions(request)
    assert {r.source_id for r in result.sessions if r.outcome == "imported"} == {
        "alpha",
        "helper",
        "task",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["omp", "pi"])
@pytest.mark.parametrize("change", ["id", "parent", "launcher", "second_header", "append"])
async def test_file_backed_child_revalidates_identity_at_mapping(isolated, source, change):
    home, config = isolated
    root = home / f".{source}/agent/sessions/--cwd--"
    pi = source == "pi"
    parent = _session(root / "launcher.jsonl", "launcher", pi=pi)
    path = root / ("launcher/job/run-0/session.jsonl" if pi else "launcher/job.jsonl")
    _session(path, "worker", parent, pi=pi)
    changed = False

    def rotate(progress):
        nonlocal changed
        if changed or progress.phase != "session" or progress.session_id != "worker":
            return
        changed = True
        if change == "launcher":
            _session(home / "rotated.jsonl", "new-launcher", pi=pi).replace(parent)
        if change in {"id", "parent"}:
            # Replace the directory entry after selection, before the first mapped record.
            replacement = _session(
                home / "replacement.jsonl",
                "different" if change == "id" else "worker",
                parent if change == "id" else root / "other.jsonl",
                pi=pi,
            )
            replacement.replace(path)
        with path.open("a") as stream:
            if change == "second_header":
                stream.write(
                    json.dumps({"type": "session", "id": "different", "version": 3}) + "\n"
                )
            entry = {
                "type": "message",
                "id": "b",
                "parentId": "a",
                "message": {"role": "user", "content": "later text"},
            }
            stream.write(json.dumps(entry) + "\n")

    request = ImportRequest(
        sources=[source], session_ids={source: ["launcher"]}, include_subagents=True
    )
    result = await HarnessImportService(config).import_sessions(request, progress=rotate)
    assert changed
    rows = {row.source_id: row for row in result.sessions}
    assert rows["launcher"].outcome == "imported"
    worker = rows["worker"]
    sessions = config / "sessions"
    if change == "append":
        assert worker.outcome == "imported"
        body = Transcript(sessions / worker.target_session_id).path.read_text()
        assert "Only worker" in body and "later text" in body
    else:
        assert worker.outcome == "failed" and worker.warnings
        # The service may allocate a prospective target ID before mapping,
        # but a rejected journal must leave no materialized session.
        assert not worker.target_session_id or not (sessions / worker.target_session_id).exists()
        assert not any("later text" in path.read_text() for path in sessions.rglob("*.jsonl"))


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
