"""Synthetic consent, discovery, projection and source-link regressions."""

from __future__ import annotations

import json
import time

import pytest

from local_operator.harness_import import manifest
from local_operator.harness_import.service import (
    HarnessImportService,
    target_session_id,
)
from local_operator.harness_import.sources import codex
from local_operator.harness_import.types import ImportRequest
from local_operator.session.transcript import Transcript
from tests.unit.harness_import.test_api import _client
from tests.unit.harness_import.test_pagination import _write_codex_db
from tests.unit.tools.test_harness_import_tool import _call, _details, _wait_for_job


def _journal(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def _rollout(home, sid, parent=None, **meta):
    def question(text):
        return {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        }

    if parent:
        meta["source"] = {"subagent": {"thread_spawn": {"parent_thread_id": parent}}}
    inherited = [question("inherited context")] if parent else []
    if parent:
        meta["subagent_history_start_ordinal"] = 2
    return _journal(
        home / ".codex/sessions" / f"rollout-{sid}.jsonl",
        {"type": "session_meta", "payload": {"id": sid, **meta}},
        *inherited,
        question(f"local {sid}"),
    )


def _agent(home, agent, *, owner=None, parent="root", record_id=None):
    folder = home / ".claude/projects/project" / parent / "subagents"
    if owner:
        folder = folder / "workflows/run-one"
    ids = {"sessionId": parent, "agentId": record_id or agent, "isSidechain": True}
    path = _journal(
        folder / f"agent-{agent}.jsonl",
        dict(ids, type="user", uuid="u", message={"role": "user", "content": "child request"}),
        dict(
            ids,
            type="assistant",
            uuid="a",
            parentUuid="u",
            message={
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hidden reasoning"},
                    {"type": "text", "text": "child reply"},
                ],
            },
        ),
        dict(ids, type="user", sessionId="other", uuid="x", message={"content": "wrong parent"}),
    )
    if owner:
        path.with_suffix(".meta.json").write_text(json.dumps({"parentAgentId": owner}))
    return path


def _parent(home):
    return _journal(
        home / ".claude/projects/project/root.jsonl",
        {
            "type": "user",
            "uuid": "p",
            "sessionId": "root",
            "timestamp": "2026-01-02T00:00:00Z",
            "message": {"role": "user", "content": "parent request"},
        },
    )


@pytest.mark.asyncio
async def test_claude_sidecar_not_canonical_and_imports_only_verified_branch(isolated):
    home, config = isolated
    parent = _parent(home)
    first = _agent(home, "a")
    untrusted = home / "unrelated"
    notes = untrusted / ".claude/agent-memory/notes.md"
    notes.parent.mkdir(parents=True)
    notes.write_text("- Must not be imported via the agent cwd.\n")
    _journal(
        first,
        *(dict(json.loads(line), cwd=str(untrusted)) for line in first.read_text().splitlines()),
    )
    _agent(home, "b", owner="a")
    _agent(home, "orphan", owner="absent")
    _agent(home, "cycle", owner="cycle")
    _agent(home, "mismatch", record_id="another-agent")
    _agent(home, "missing", parent="missing-parent")
    (first.parent / "agent-symlink.jsonl").symlink_to(parent)
    (first.parent / "agent-metadata.meta.json").symlink_to(parent)
    _agent(home, "metadata")
    service = HarnessImportService(config)
    (ordinary,) = await service.list_sessions("claude")
    assert ordinary.path == parent and ordinary.message_count == 1
    rows = await service.list_sessions("claude", browse=True, include_subagents=True)
    root, a, b = "root", "claude-agent:root:a", "claude-agent:root:b"
    assert {s.source_id: s.parent_source_id for s in rows} == {root: None, a: root, b: a}
    assert not (await service.preview(ImportRequest(session_ids={"claude": [a]}))).sessions
    selection = ImportRequest(
        session_ids={"claude": [root, a, root]}, include_subagents=True, include_memory=True
    )
    preview = await service.preview(selection)
    assert preview.total_memory_records == 0
    assert preview.total_sessions == 3 and preview.total_messages == 5
    assert {row["source_id"] for row in preview.sessions} == {root, a, b}
    selection.max_sessions = 1
    assert [r["source_id"] for r in (await service.preview(selection)).sessions] == [root]
    selection.max_sessions = None
    result = await service.import_sessions(selection)
    assert len(result.sessions) == 3
    for row in result.sessions:
        assert row.outcome == "imported"
        directory = config / "sessions" / row.target_session_id
        body = Transcript(directory).path.read_text()
        assert "hidden reasoning" not in body and "wrong parent" not in body
        assert ("child reply" in body) == (row.source_id != root)
        assert ("parent request" in body) == (row.source_id == root)
        info = manifest.read_manifest(directory)
        assert (
            info and info["parent_source_session_id"] == {root: None, a: root, b: a}[row.source_id]
        )
    again = await service.import_sessions(selection)
    assert len(again.sessions) == 3
    assert all(s.outcome == "skipped_already_imported" for s in again.sessions)


@pytest.mark.asyncio
async def test_codex_recursive_spawn_not_fork_and_no_inherited_replay(isolated):
    home, config = isolated
    _rollout(home, "root")
    _rollout(home, "a", "root", parent_thread_id="root", forked_from_id="root")
    _rollout(home, "b", "a")
    _rollout(home, "another")
    _rollout(home, "unrelated", "another")
    _rollout(home, "fork", forked_from_id="root", parent_thread_id="root")
    _rollout(home, "conflict", "root", parent_thread_id="another")
    _rollout(home, "orphan", "absent")
    service = HarnessImportService(config)
    request = ImportRequest(session_ids={"codex": ["root"]}, include_memory=False)
    assert (await service.preview(request)).total_sessions == 1
    request.include_subagents = True
    preview = await service.preview(request)
    assert preview.total_sessions == preview.total_messages == 3
    assert {s["source_id"]: s["parent_source_id"] for s in preview.sessions} == {
        "root": None,
        "a": "root",
        "b": "a",
    }
    request.session_ids = {"codex": ["absent"]}
    assert not (await service.preview(request)).sessions
    request.session_ids = {"codex": ["root", "a", "a"]}
    result = await service.import_sessions(request)
    assert len(result.sessions) == 3
    for session in result.sessions:
        assert session.outcome == "imported" and session.messages == 1
        raw = Transcript(config / "sessions" / session.target_session_id).path.read_text()
        assert "inherited context" not in raw and f"local {session.source_id}" in raw


def test_codex_trusts_neither_external_index_paths_nor_symlinks(isolated):
    home, config = isolated
    root = _rollout(home, "root")
    other = _rollout(home, "external", "root").rename(home / "external.jsonl")
    link = root.with_name("rollout-link.jsonl")
    link.symlink_to(other)
    _write_codex_db(home, [("external", str(other), 42, ""), ("linked", str(link), 11, "")])
    rows = codex.CodexAdapter(config).list_sessions(include_subagents=True)
    assert [row.source_id for row in rows if row.availability == "full"] == ["root"]


def test_codex_search_skips_superseded_fallback_and_rechecks_sidebar(isolated, monkeypatch):
    home, config = isolated
    _write_codex_db(home, [("root", "", 10, "fallback")])
    index = home / ".codex/session_index.jsonl"
    _journal(index, {"id": "root", "thread_name": "current", "updated_at": "now"})
    adapter = codex.CodexAdapter(config)
    seen = []
    original = codex.usable_title

    def track(text, sid):
        seen.append(text)
        return original(text, sid)

    monkeypatch.setattr(codex, "usable_title", track)
    assert not adapter.browse_page(query="fallback").sessions and "fallback" not in seen
    index.write_text("")
    assert not adapter.browse_page(query="performance").sessions and "fallback" not in seen
    assert len(adapter.browse_page(query="fallback").sessions) == 1
    assert not adapter.browse_page(query="unknown").sessions and seen.count("fallback") == 1


def test_codex_fast_negatives_agree_with_visible_title(isolated):
    home, config = isolated
    values = [
        "",
        "A B",
        "Bridge\nBearer " + "z" * 40,
        "hidden" + "x" * 150 + "tail",
        "Résumé",
        "MIXED Case",
        "\u2028first line",
        "a\tperformance",
        "{structured}",
    ]
    _write_codex_db(home, [(str(i), "", 100, value) for i, value in enumerate(values)])
    adapter = codex.CodexAdapter(config)
    all_rows = adapter.browse_page().sessions
    for needle in [
        "missing",
        "redacted",
        "utc",
        "codex",
        "a performance",
        "case",
        "tail",
        "first line",
        "résumé",
        "bridge bearer",
        "zzz",
        "structured",
    ]:
        expected = [row.source_id for row in all_rows if needle in row.display_title.lower()]
        assert [row.source_id for row in adapter.browse_page(query=needle).sessions] == expected


@pytest.mark.asyncio
async def test_agent_import_cannot_reexpand_after_preview(isolated):
    home, config = isolated
    _parent(home)
    _agent(home, "one")
    options = {
        "session_ids": {"claude": ["root"]},
        "include_subagents": True,
        "include_memory": False,
    }
    preview = _details(await _call({"op": "preview", **options}))
    assert preview["total_sessions"] == 2
    _agent(home, "late")
    job_id = await _wait_for_job(
        await _call(
            {"op": "import", **options, "confirm": True, "preview_token": preview["preview_token"]}
        )
    )
    result = _details(await _call({"op": "status", "job_id": job_id}))["result"]
    assert len(result["sessions"]) == 2
    assert not (
        config / "sessions" / target_session_id("claude", "claude-agent:root:late")
    ).exists()


def test_desktop_requires_explicit_preview_cohort_and_never_reexpands(isolated, monkeypatch):
    home, config = isolated
    _rollout(home, "root")
    _rollout(home, "first", "root")
    base = "/v1/desktop/imports"
    body = {"sources": ["codex"], "all": True, "include_subagents": True, "include_memory": False}
    with _client(monkeypatch, config) as client:
        client.headers["Authorization"] = "Bearer token"
        sources = client.get(f"{base}/sources?presence_only=true").json()["result"]["sources"]
        assert {s["source"] for s in sources if s.get("supports_subagent_expansion")} == {
            "claude",
            "codex",
            "omp",
            "opencode",
            "pi",
            "antigravity",
        }
        preview = client.post(f"{base}/preview", json=body).json()["result"]
        assert preview["total_sessions"] == 2
        _rollout(home, "late", "first")
        assert client.post(f"{base}/jobs", json=body).status_code == 422
        ids = [s["source_id"] for s in preview["sessions"]]
        body.update(all=False, session_ids={"codex": ids})
        job = client.post(f"{base}/jobs", json=body).json()["result"]["job_id"]
        payload = {}
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            payload = client.get(f"{base}/jobs/{job}").json()["result"]
            if payload["state"] in ("done", "cancelled", "failed"):
                break
            time.sleep(0.02)
        assert payload["state"] == "done"
        assert {row["source_id"] for row in payload["result"]["sessions"]} == {"root", "first"}
