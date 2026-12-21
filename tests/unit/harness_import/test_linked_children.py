"""Synthetic consent, discovery, projection and source-link regressions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.harness_import import manifest
from local_operator.harness_import.jobs import JOBS
from local_operator.harness_import.service import (
    HarnessImportService,
    target_session_id,
)
from local_operator.harness_import.sources import codex
from local_operator.harness_import.types import ImportRequest
from local_operator.server.routes import desktop_imports
from local_operator.session.transcript import Transcript
from tests.unit.harness_import.test_antigravity_links import (
    _CHILD,
    _MISSING,
    _OTHER,
    _PARENT,
)
from tests.unit.harness_import.test_antigravity_links import _journal as _ag_journal
from tests.unit.harness_import.test_antigravity_links import _sidecar
from tests.unit.harness_import.test_omp_children import _session
from tests.unit.harness_import.test_pagination import _write_codex_db
from tests.unit.harness_import.test_pi import _message, _write
from tests.unit.harness_import.test_pi_children import _embed, _result, _run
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


def _agent(home, agent, *, owner=None, parent="root", record_id=None, project="project"):
    folder = home / ".claude/projects" / project / parent / "subagents"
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
async def test_claude_large_first_record_and_conflicting_sdk_keys(isolated):
    home, config = isolated
    parent = _parent(home)
    parent.write_text(parent.read_text().replace("parent request", "x" * 70_000))
    _agent(home, "one")
    _agent(home, "two")
    _agent(home, "verified", owner="one")
    meta = _agent(home, "conflict", owner="one").with_suffix(".meta.json")
    service = HarnessImportService(config)
    request = ImportRequest(session_ids={"claude": ["root"]}, include_subagents=True)
    for first, last in (("one", "two"), ("two", "one")):
        meta.write_text(f'{{"parentAgentId":"{first}","parentAgentId":"{last}"}}')
        preview = await service.preview(request)
        assert {s["source_id"] for s in preview.sessions} == {
            "root",
            "claude-agent:root:one",
            "claude-agent:root:two",
            "claude-agent:root:verified",
        }
    result = await service.import_sessions(preview.worker_request(request))
    assert len(result.sessions) == 4 and all(s.outcome == "imported" for s in result.sessions)


@pytest.mark.asyncio
async def test_claude_sdk_parent_cannot_cross_project_or_shadow_canonical(isolated):
    home, config = isolated
    parent = _parent(home)
    _agent(home, "one")
    other = parent.parent.with_name("second")
    other.mkdir()
    # Even before B has a canonical journal it cannot borrow A's parent.
    _agent(home, "three", owner="one", project=other.name)
    service = HarnessImportService(config)
    request = ImportRequest(
        session_ids={"claude": ["claude-agent:root:one"]}, include_subagents=True
    )
    assert [s["source_id"] for s in (await service.preview(request)).sessions] == [
        "claude-agent:root:one"
    ]
    (other / parent.name).write_text(parent.read_text().replace("parent request", "second project"))
    assert not (await service.preview(request)).sessions
    request.session_ids = {"claude": ["root"]}
    assert [s["source_id"] for s in (await service.preview(request)).sessions] == ["root"]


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


def _client(monkeypatch, config):
    # Use the production router without global startup creating unrelated
    # built-in sessions in the synthetic directory under inspection.
    app = FastAPI()
    app.include_router(desktop_imports.router)
    app.state.config_manager = SimpleNamespace(config_dir=config)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    JOBS.jobs.clear()
    return TestClient(app, headers={"Host": "127.0.0.1:1111", "Authorization": "Bearer token"})


def _desktop_job(client, body):
    base = "/v1/desktop/imports/jobs"
    started = client.post(base, json=body)
    assert started.status_code == 200
    job_id = started.json()["result"]["job_id"]

    async def finish():
        job = JOBS.get(job_id)
        assert job is not None and job.task is not None
        await job.task

    client.portal.call(finish)
    payload = client.get(f"{base}/{job_id}").json()["result"]
    assert payload["state"] == "done"
    return payload["result"]


def _drift_case(home):
    # The grandchild's own edge stays valid, but its path back to the
    # selected root does not. A separate explicit child is independent.
    _rollout(home, "root")
    _rollout(home, "other")
    _rollout(home, "child", "root")
    _rollout(home, "grandchild", "child")
    _rollout(home, "explicit", "other")
    ag = home / ".gemini/antigravity"
    for uid in (_PARENT, _CHILD, _OTHER):
        _ag_journal(ag, uid, "Verified body")
    _sidecar(ag, _PARENT, _CHILD)
    return {
        "session_ids": {"antigravity": [f"app:{_PARENT}"], "codex": ["root", "explicit"]},
        "include_subagents": True,
        "include_memory": False,
    }


def _drift(home):
    _sidecar(home / ".gemini/antigravity", _OTHER, _CHILD)
    _rollout(home, "child", "other")


def _assert_drift_rejected(result, config):
    rejected = {("antigravity", f"app:{_CHILD}"), ("codex", "child"), ("codex", "grandchild")}
    accepted = {("antigravity", f"app:{_PARENT}"), ("codex", "root"), ("codex", "explicit")}
    assert {(r["source"], r["source_id"]): r["outcome"] for r in result["sessions"]} == {
        **dict.fromkeys(accepted, "imported"),
        **dict.fromkeys(rejected, "failed"),
    }
    assert {(w["source"], w["session_id"]) for w in result["warnings"]} == rejected
    assert {p.name for p in (config / "sessions").iterdir()} == {
        target_session_id(source, sid) for source, sid in accepted
    }


@pytest.mark.asyncio
async def test_agent_rechecks_parent_chain_before_writes(isolated):
    home, config = isolated
    body = _drift_case(home)
    preview = _details(await _call({"op": "preview", **body}))
    assert preview["total_sessions"] == 6
    _drift(home)
    job_id = await _wait_for_job(
        await _call(
            {"op": "import", **body, "confirm": True, "preview_token": preview["preview_token"]}
        )
    )
    result = _details(await _call({"op": "status", "job_id": job_id}))["result"]
    _assert_drift_rejected(result, config)


def test_desktop_rechecks_parent_chain_and_direct_check_does_not_expand(isolated, monkeypatch):
    home, config = isolated
    body = _drift_case(home)
    base = "/v1/desktop/imports"
    with _client(monkeypatch, config) as client:
        check = {
            "source": "antigravity",
            "session_ids": [f"app:{_CHILD}"],
            "include_subagents": True,
        }
        (child,) = client.post(f"{base}/sessions/check", json=check).json()["result"]["sessions"]
        assert child["kind"] == "subagent" and child["parent_source_id"] == f"app:{_PARENT}"
        root = home / ".gemini/antigravity"
        (root / "brain" / _MISSING).mkdir()
        _sidecar(root, _PARENT, _MISSING)
        check["session_ids"] = [f"app:{_MISSING}"]
        (missing,) = client.post(f"{base}/sessions/check", json=check).json()["result"]["sessions"]
        assert missing["availability"] == "metadata_only" and missing["kind"] == "subagent"
        preview = client.post(f"{base}/preview", json=body).json()["result"]
        assert preview["total_sessions"] == 6
        _drift(home)
        ids = {}
        for row in preview["sessions"]:
            ids.setdefault(row["source"], []).append(row["source_id"])
        result = _desktop_job(
            client, {**body, "session_ids": ids, "preview_token": preview["preview_token"]}
        )
        _assert_drift_rejected(result, config)


def test_desktop_requires_explicit_preview_cohort_and_never_reexpands(isolated, monkeypatch):
    home, config = isolated
    _rollout(home, "root")
    _rollout(home, "first", "root")
    base = "/v1/desktop/imports"
    body = {"sources": ["codex"], "all": True, "include_subagents": True, "include_memory": False}
    with _client(monkeypatch, config) as client:
        sources = client.get(f"{base}/sources?presence_only=true").json()["result"]["sources"]
        assert {s["source"] for s in sources if s.get("supports_subagent_expansion")} == {
            "claude",
            "codex",
            "omp",
            "opencode",
            "pi",
            "antigravity",
        }
        ordinary = client.post(f"{base}/preview", json={**body, "include_subagents": False})
        assert "preview_token" not in ordinary.json()["result"]
        preview = client.post(f"{base}/preview", json=body).json()["result"]
        assert preview["total_sessions"] == 2
        _rollout(home, "late", "first")
        assert client.post(f"{base}/jobs", json=body).status_code == 422
        ids = [s["source_id"] for s in preview["sessions"]]
        body.update(all=False, session_ids={"codex": ids})
        assert client.post(f"{base}/jobs", json=body).status_code == 422
        body["preview_token"] = preview["preview_token"]
        for changed in (
            {"all": True},
            {"session_ids": {"codex": ["first"]}},
            {"session_ids": {"codex": [*ids, "late"]}},
            {"session_ids": {"codex": [*ids, "first"]}},
            {"sources": ["codex", "pi"]},
            {"sources": []},
            {"include_subagents": False},
            {"include_instructions": False},
            {"include_memory": True},
            {"include_cleared_segments": True},
            {"memory_status": "candidate"},
            {"max_sessions": 1},
            {"preview_token": "wrong"},
        ):
            refused = client.post(f"{base}/jobs", json={**body, **changed})
            assert refused.status_code == 422
        assert not JOBS.jobs
        with monkeypatch.context() as occupied:
            occupied.setattr(JOBS, "running", lambda: object())
            assert client.post(f"{base}/jobs", json=body).status_code == 409
        body["session_ids"] = {"codex": list(reversed(ids))}
        result = _desktop_job(client, body)
        assert {row["source_id"] for row in result["sessions"]} == {"root", "first"}
        assert client.post(f"{base}/jobs", json=body).status_code == 422


@pytest.mark.parametrize("current", [("right", "left"), ("new", "right"), ("left", "new")])
def test_desktop_pi_slot_requires_own_snapshot_not_sibling(isolated, monkeypatch, current):
    home, config = isolated
    agent = home / ".pi/agent"
    base = "/v1/desktop/imports"

    def write_results(names):
        _write(agent, "launcher", [_embed("dispatch", None, *map(_result, names))])

    write_results(("left", "right"))
    with _client(monkeypatch, config) as client:
        rows = client.get(f"{base}/sessions?source=pi&include_subagents=true").json()["result"]
        child = next(row["source_id"] for row in rows["sessions"] if row["title"] == "left")
        body = {"session_ids": {"pi": [child]}, "include_subagents": True, "include_memory": False}

        def prepare():
            response = client.post(f"{base}/preview", json=body)
            assert response.status_code == 200
            public = response.json()["result"]
            assert [s["source_id"] for s in public["sessions"]] == [child]
            assert (
                not {"snapshot_identities", "approved_sessions", "claude_project_pins"}
                & public.keys()
            )
            return {**body, "preview_token": public["preview_token"]}

        approved = prepare()
        write_results(current)
        result = _desktop_job(client, approved)
        (row,) = result["sessions"]
        if current[0] != "left":
            assert row["outcome"] == "failed" and not (config / "sessions").exists()
            assert [w["code"] for w in result["warnings"]] == ["snapshot_changed_since_preview"]
            (row,) = _desktop_job(client, prepare())["sessions"]
        assert row["outcome"] == "imported"
        transcript = Transcript(config / "sessions" / row["target_session_id"]).path.read_text()
        assert f"prompt {current[0]}" in transcript and f"prompt {current[1]}" not in transcript


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["claude", "codex", "pi", "omp"])
async def test_rotated_descendant_never_uses_path_fingerprint(isolated, monkeypatch, source):
    home, config = isolated
    sid = "child"
    if source == "claude":
        _parent(home)
        child = _agent(home, sid)
        sid = "claude-agent:root:child"
    elif source == "codex":
        _rollout(home, "parent")
        child = _rollout(home, sid, "parent")
    elif source == "pi":
        parent = _write(home / ".pi/agent", "parent", [_message("m", None, "user", "root")])
        child = _run(
            parent.with_suffix("") / "run-id/run-0/session.jsonl",
            sid,
            parent,
            _message("a", None, "user", "child"),
        )
    else:
        parent = _session(home / ".omp/agent/sessions/--a--/root.jsonl", "parent")
        child = _session(parent.with_suffix("") / "worker.jsonl", sid, parent)

    request = ImportRequest(
        session_ids={source: [sid]}, include_subagents=True, include_memory=False
    )
    service = HarnessImportService(config)
    preview = await service.preview(request)
    assert preview.total_sessions == 1
    rotated = False
    unsafe = []
    original_open = Path.open

    def observe(path, *args, **kwargs):
        if rotated and path == child:
            unsafe.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)

    def rotate(state):
        nonlocal rotated
        if not rotated and state.phase == "session" and state.session_id == sid:
            # Move the verified original outside the trusted directory. Even
            # hashing it through the swapped link would be an unapproved read.
            outside = child.rename(home / "outside.jsonl")
            child.symlink_to(outside)
            rotated = True

    result = await service.import_sessions(preview.worker_request(request), rotate)
    assert rotated and not unsafe
    assert [r.outcome for r in result.sessions] == ["failed"]
    assert not (config / "sessions" / target_session_id(source, sid)).exists()


@pytest.mark.asyncio
async def test_preview_authority_is_bounded_and_local_to_service(isolated, monkeypatch):
    home, config = isolated
    _parent(home)
    service = HarnessImportService(config)
    request = ImportRequest(session_ids={"claude": ["root"]}, include_subagents=True)
    preview = await service.preview(request)
    monkeypatch.setattr("local_operator.harness_import.service.PREVIEW_TOKENS_MAX", 1)
    old = service.remember_preview(request, preview)
    current = service.remember_preview(request, preview)
    assert service.prepared_import(old, request) is None
    assert HarnessImportService(config).prepared_import(current, request) is None
    assert service.prepared_import(current, request) is not None
    monkeypatch.setattr("local_operator.harness_import.service.PREVIEW_TTL_SECONDS", 0)
    expired = service.remember_preview(request, preview)
    assert service.prepared_import(expired, request) is None
