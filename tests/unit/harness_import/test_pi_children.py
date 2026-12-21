"""Synthetic fixtures for Pi's upstream subagent example and pi-subagents."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from local_operator.harness_import import manifest, store
from local_operator.harness_import.jobs import ImportJobRegistry
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources.pi import PiAdapter
from local_operator.harness_import.types import ImportRequest
from local_operator.session.transcript import Transcript

from .test_pi import _message, _write


def _result(name: str):
    return {
        "agent": "worker",
        "task": name,
        "model": "synthetic",
        "messages": [
            {"role": "user", "content": f"prompt {name}", "timestamp": 1767402000000},
            {
                "role": "assistant",
                "content": [{"type": "toolCall", "name": "check", "id": "x", "arguments": {}}],
            },
            {
                "role": "toolResult",
                "toolCallId": "x",
                "toolName": "check",
                "content": f"checked {name}",
            },
            {"role": "assistant", "content": [{"type": "text", "text": f"reply {name}"}]},
        ],
    }


def _embed(entry, parent, *results, tool="subagent"):
    return _message(
        entry,
        parent,
        "toolResult",
        "Summary only",
        toolName=tool,
        toolCallId=entry,
        details={"mode": "parallel", "results": list(results)},
    )


def _run(path: Path, sid: str, parent: Path, *entries, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"type": "session", "id": sid, "version": 3, "parentSession": str(parent), **extra}
    path.write_text("".join(json.dumps(item) + "\n" for item in (header, *entries)))
    return path


@pytest.mark.asyncio
async def test_pi_slots_are_active_isolated_snapshots_not_parent_appends(isolated):
    home, config = isolated
    agent = home / ".pi/agent"
    left = _result("left")
    left["messages"][2] = _embed("x", None, _result("grandchild"))["message"]
    results = [_result("right"), {"messages": []}, left]
    entries = [
        _message("turn", None, "user", "parent only"),
        _embed("inactive", "turn", _result("abandoned")),
        _embed("other", "turn", _result("unrelated"), tool="different-tool"),
        _embed("active", "other", *results),
        _message("answer", "active", "assistant", "done"),
    ]
    path = _write(agent, "launcher", entries)
    original = path.read_bytes()
    service = HarnessImportService(config)
    adapter = service.adapters["pi"]
    assert [s.source_id for s in adapter.list_sessions()] == ["launcher"]
    rows = {
        r.topic: r for r in adapter.list_sessions(include_subagents=True) if r.kind == "subagent"
    }
    assert set(rows) == {"left", "right", "grandchild"}
    left_id, right_id = rows["left"].source_id, rows["right"].source_id
    grandchild_id = rows["grandchild"].source_id
    assert rows["grandchild"].parent_source_id == left_id
    assert rows["left"].created_ts == 1767402000
    assert not (await service.browse_page("pi", query="grandchild")).sessions
    (hit,) = (await service.browse_page("pi", query="grandchild", include_subagents=True)).sessions
    assert hit.source_id == grandchild_id
    request = ImportRequest(
        sources=["pi"], session_ids={"pi": ["launcher"]}, include_subagents=True
    )
    preview = await service.preview(request)
    assert {row["source_id"] for row in preview.sessions} == {
        "launcher",
        left_id,
        right_id,
        grandchild_id,
    }
    assert all("snapshot_digest" not in row for row in preview.sessions)
    assert set(preview.snapshot_identities) == {
        ("pi", sid) for sid in (left_id, right_id, grandchild_id)
    }
    assert not (config / "sessions").exists()
    result = await service.import_sessions(request)
    assert len(result.sessions) == 4 and all(r.outcome == "imported" for r in result.sessions)
    targets = {r.source_id: config / "sessions" / r.target_session_id for r in result.sessions}
    for label, row in rows.items():
        directory = targets[row.source_id]
        data = manifest.read_manifest(directory)
        assert data and data["parent_source_session_id"] == row.parent_source_id
        assert data["active_leaf_source_id"] == "message:3"
        transcript = Transcript(directory).path.read_text()
        assert f"prompt {label}" in transcript and f"reply {label}" in transcript
        assert all(f"reply {other}" not in transcript for other in set(rows) - {label})
        assert "parent only" not in transcript
    assert "reply " not in Transcript(targets["launcher"]).path.read_text()
    assert path.read_bytes() == original
    retry = await service.import_sessions(request)
    assert [r.outcome for r in retry.sessions] == ["skipped_already_imported"] * 4

    # Keep the exact approved left slot even if its sibling is rewritten. A
    # nested child follows a normal selection but not a pinned worker request.
    exact = replace(
        request,
        session_ids={"pi": [left_id]},
        exact_session_ids=True,
        snapshot_identities=tuple(preview.snapshot_identities.items()),
    )
    entries[3]["message"]["details"]["results"][0] = _result("new right")
    _write(agent, "launcher", entries)
    (same,) = (await service.import_sessions(exact)).sessions
    assert (
        same.outcome == "skipped_already_imported"
        and same.target_session_id == targets[left_id].name
    )
    changed = replace(exact, session_ids={"pi": [right_id]})
    rejected = await service.import_sessions(changed)
    assert [w.code for w in rejected.warnings] == ["snapshot_changed_since_preview"]
    assert [r.outcome for r in rejected.sessions] == ["failed"]
    (replacement,) = (
        await service.import_sessions(replace(changed, snapshot_identities=()))
    ).sessions
    assert (
        replacement.outcome == "imported"
        and replacement.target_session_id != targets[right_id].name
    )
    assert "reply right" in Transcript(targets[right_id]).path.read_text()
    assert (
        "reply new right"
        in Transcript(config / "sessions" / replacement.target_session_id).path.read_text()
    )


@pytest.mark.asyncio
async def test_pi_run_layout_requires_confirmed_launcher_and_never_follows_forks(
    isolated, monkeypatch
):
    home, config = isolated
    agent = home / ".pi/agent"
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent))
    parent = _write(agent, "journal", [_message("start", None, "user", "launcher")])
    _write(agent, "fork", [], parentSession=str(parent))
    root = parent.with_suffix("") / "run-id"
    child = _run(
        root / "run-0/session.jsonl", "worker", parent, _message("a", None, "user", "child")
    )
    _run(
        child.with_suffix("") / "nested/run-2/session.jsonl",
        "nested",
        child,
        _embed("b", None, _result("embedded")),
    )
    _run(root / "run-1/session.jsonl", "mismatch", parent.with_name("fork.jsonl"))
    _run(root / "run-2/session.jsonl", "legacy", parent, version=2)
    _run(root / "not-a-run/session.jsonl", "other", parent)
    _run(root / "run-3/session.jsonl", "outside", home / "not-a-session.jsonl")
    outside = _run(home / "elsewhere/session.jsonl", "linked", parent)
    (root / "run-4").symlink_to(outside.parent, target_is_directory=True)
    (root / "run-5").mkdir()
    (root / "run-5/session.jsonl").symlink_to(outside)
    service = HarnessImportService(config)
    assert not await service.list_sessions("omp", include_subagents=True)
    assert {r.source_id for r in await service.list_sessions("pi")} == {"journal", "fork"}
    rows = {r.source_id: r for r in await service.list_sessions("pi", include_subagents=True)}
    (embedded,) = [sid for sid in rows if sid.startswith("pi-agent:")]
    assert set(rows) == {"journal", "fork", "worker", "nested", embedded}
    assert rows["fork"].fork_parent_source_id == "journal" and rows["fork"].kind == "conversation"
    assert rows["worker"].parent_source_id == "journal"
    assert rows["nested"].parent_source_id == "worker"
    assert rows[embedded].parent_source_id == "nested"
    request = ImportRequest(sources=["pi"], session_ids={"pi": ["journal"]}, include_subagents=True)
    result = await service.import_sessions(request)
    assert {r.source_id for r in result.sessions if r.outcome == "imported"} == set(rows) - {"fork"}


def test_pi_revalidates_branch_and_rejects_stale_or_ambiguous_locators(isolated):
    home, _ = isolated
    agent = home / ".pi/agent"
    entry = _embed("dispatch", None, _result("visible"))
    path = _write(agent, "journal", [entry])
    adapter = PiAdapter()
    (child,) = [s for s in adapter.list_sessions(include_subagents=True) if s.kind == "subagent"]
    with path.open("a") as handle:
        handle.write(json.dumps(_message("new-branch", None, "user", "unrelated")) + "\n")
    with pytest.raises(ValueError, match="embedded_pi_session_changed"):
        list(adapter.read_session(child))
    assert not adapter.child_links()
    assert not adapter.resolve_sessions([child.source_id], include_subagents=True)
    _write(agent, "journal", [entry, entry])
    assert not adapter.child_links()
    _write(agent, "journal", [_embed("dispatch", "missing", _result("broken"))])
    assert not adapter.child_links()


def test_pi_marker_scan_handles_split_and_escaped_names_and_skips_invalid_slots(
    isolated, monkeypatch
):
    home, _ = isolated
    agent = home / ".pi/agent"
    entry = _embed(
        "agent",
        None,
        {**_result("persisted"), "sessionFile": "/not/a/launcher"},
        {"messages": [{"role": "system", "content": "instructions"}]},
        _result("real"),
    )
    path = _write(agent, "primary", [entry])
    raw = path.read_bytes()
    # Force the actual tool name across the scan boundary. A JSON escape can
    # likewise split the name, and must not be a false negative.
    monkeypatch.setattr(store, "FINGERPRINT_PREFIX", raw.index(b'"subagent"') + 4)
    adapter = PiAdapter()
    (sid,) = adapter.child_links()
    path.write_bytes(raw.replace(b'"subagent"', rb'"sub\u0061gent"'))
    assert adapter.child_links() == {sid: "primary"}
    _write(agent, "second", [entry])
    assert sorted(adapter.child_links().values()) == ["primary", "second"]


def test_desktop_exact_pi_job_retries_only_previewed_slots(isolated, monkeypatch):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from local_operator.server.routes import desktop_imports

    home, config = isolated
    app = FastAPI()
    jobs = ImportJobRegistry()
    monkeypatch.setattr(desktop_imports, "JOBS", jobs)
    app.include_router(desktop_imports.router)
    app.state.config_manager = SimpleNamespace(config_dir=config)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "token")
    agent = home / ".pi/agent"
    entry = _embed("dispatch", None, _result("approved"))
    _write(agent, "primary", [entry])
    base = "/v1/desktop/imports"
    body = {"sources": ["pi"], "session_ids": {"pi": ["primary"]}, "include_subagents": True}
    headers = {"Host": "127.0.0.1:1111", "Authorization": "Bearer token"}
    with TestClient(app, headers=headers) as client:

        def approve():
            preview = client.post(f"{base}/preview", json=body)
            assert preview.status_code == 200
            result = preview.json()["result"]
            rows = result["sessions"]
            assert len(rows) == 2
            (child,) = [row["source_id"] for row in rows if row["kind"] == "subagent"]
            private = any(key in preview.text for key in ("snapshot_digest", "snapshot_identities"))
            assert not private
            return child, {
                **body,
                "session_ids": {"pi": [r["source_id"] for r in rows]},
                "preview_token": result["preview_token"],
            }

        # Each job consumes one approval. Both previews must precede the late
        # arrival or the retry would legitimately include another child.
        approvals = (approve(), approve())
        entry["message"]["details"]["results"].append(_result("too late"))
        _write(agent, "primary", [entry])

        async def finish(job_id: str):
            job = jobs.get(job_id)
            assert job is not None and job.task is not None
            await job.task

        for (child, approval), expected in zip(
            approvals, ("imported", "skipped_already_imported"), strict=True
        ):
            started = client.post(f"{base}/jobs", json=approval)
            assert started.status_code == 200 and client.portal is not None
            job_id = started.json()["result"]["job_id"]
            client.portal.call(finish, job_id)
            settled = client.get(f"{base}/jobs/{job_id}").json()["result"]
            assert settled["state"] == "done"
            imported = settled["result"]["sessions"]
            assert {r["source_id"]: r["outcome"] for r in imported} == {
                "primary": expected,
                child: expected,
            }
            (slot,) = [r for r in imported if r["source_id"] == child]
            transcript = Transcript(
                config / "sessions" / slot["target_session_id"]
            ).path.read_text()
            assert "prompt approved" in transcript and "prompt too late" not in transcript
