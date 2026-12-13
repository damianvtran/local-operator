"""Settings discovery: structural I/O invariants, not shared-host timing assertions."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.harness_import import store
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources import claude
from local_operator.harness_import.types import ImportRequest
from local_operator.i18n import resolve
from local_operator.server.routes import desktop_imports

BASE = "/v1/desktop/imports"


def test_presence_uses_no_listings_and_refresh_rechecks_staged_files(
    claude_store, omp_store, codex_store, monkeypatch
):
    home, config = claude_store
    (home / ".gemini/antigravity-cli/brain").mkdir(parents=True)
    (home / ".pi/agent/sessions").mkdir(parents=True)
    (config / "imports/inbox/opencode").mkdir(parents=True)
    inbox = config / "imports/inbox/chatgpt"
    inbox.mkdir()
    (inbox / "other.json").write_text("[]")
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "test")
    app = FastAPI()
    app.include_router(desktop_imports.router)
    app.state.config_manager = SimpleNamespace(config_dir=config)
    service = desktop_imports.service_for_app(app, config)

    def forbidden(*args, **kwargs):
        pytest.fail("presence read a transcript or snapshot")

    with TestClient(app, headers={"Host": "127.0.0.1:1111"}) as client:
        url = f"{BASE}/sources?presence_only=true"
        assert client.get(url).status_code == 401
        client.headers.update({"Authorization": "Bearer test"})

        def sources(path):
            return {row["source"]: row for row in client.get(path).json()["result"]["sources"]}

        counted = sources(f"{BASE}/sources")
        assert counted["claude"]["session_count"] == 1
        assert counted["claude"]["availability"] == "full"
        assert not counted["chatgpt"]["detected"]
        staged = inbox / "conversations-000.json"
        fixture = Path(__file__).parent / "fixtures/chatgpt" / staged.name
        staged.write_bytes(fixture.read_bytes())
        with monkeypatch.context() as patch:
            patch.setattr(store, "iter_jsonl", forbidden)
            patch.setattr(store, "sqlite_snapshot", forbidden)
            for adapter in service.adapters.values():
                patch.setattr(adapter, "detect", forbidden)
                patch.setattr(adapter, "list_sessions", forbidden)
                if hasattr(adapter, "scan"):
                    patch.setattr(adapter, "scan", forbidden)
            rows = sources(url)
            assert [source for source, row in rows.items() if row["detected"]] == [
                "claude",
                "codex",
                "omp",
                "opencode",
                "pi",
                "antigravity",
                "chatgpt",
            ]
            assert all(row["session_count"] is row["availability"] is None for row in rows.values())
            assert rows["chatgpt"]["root"] == "imports/inbox/chatgpt"
        calls = []
        monkeypatch.setattr(resolve, "resolve_language", lambda: calls.append(1) or "en")
        sessions = client.get(f"{BASE}/sessions?source=chatgpt").json()["result"]["sessions"]
        assert len(sessions) == 2 and sum(len(row["warnings"]) for row in sessions) > 1
        assert len(calls) == 1
        staged.unlink()
        assert not sources(url)["chatgpt"]["detected"]
        assert not client.get(f"{BASE}/sessions?source=chatgpt").json()["result"]["sessions"]
        assert not (config / "sessions").exists()


@pytest.mark.asyncio
async def test_failed_probe_is_not_an_absence_and_does_not_hide_other_stores(
    claude_store, monkeypatch, caplog
):
    home, config = claude_store
    service = HarnessImportService(config)

    def broken():
        raise ValueError("synthetic private text")

    monkeypatch.setattr(service.adapters["codex"], "probe", broken)
    rows = {row.source: row for row in await service.sources(presence_only=True)}
    assert "codex" not in rows and rows["claude"].detected and not rows["chatgpt"].detected
    assert "synthetic private text" not in caplog.text


@pytest.mark.asyncio
async def test_claude_probe_recognizes_only_confined_history(isolated):
    home, config = isolated
    service = HarnessImportService(config)
    history = home / ".claude/history.jsonl"
    history.parent.mkdir()
    other = home / "other.jsonl"
    other.write_text(json.dumps({"sessionId": "history-only", "display": "old title"}))
    history.symlink_to(other)
    assert not (await service.sources(presence_only=True))[0].detected
    history.unlink()
    history.write_bytes(other.read_bytes())
    assert (await service.sources(presence_only=True))[0].detected
    info = (await service.sources())[0]
    assert info.session_count == 1 and info.availability == "metadata_only"


@pytest.mark.asyncio
async def test_claude_warm_index_is_browse_only_and_revalidates_files(claude_store, monkeypatch):
    home, config = claude_store
    service = HarnessImportService(config)
    path = home / ".claude/projects/encoded/sess-claude.jsonl"
    original = path.read_text()
    scans = []
    summarize = claude._summarize

    def count(*args, **kwargs):
        scans.append(threading.get_ident())
        return summarize(*args, **kwargs)

    monkeypatch.setattr(claude, "_summarize", count)
    await asyncio.to_thread(service.warm_browse, threading.Event())
    assert len(scans) == 1 and scans[0] != threading.get_ident()
    assert path.read_text() == original and not (config / "imports").exists()
    rows = await service.list_sessions("claude", browse=True)
    assert len(scans) == 1 and rows[0].title == "Synthetic Claude session"
    assert rows[0].compaction_count == 2 and not rows[0].warnings
    other = path.with_name("added.jsonl")
    other.write_text(original.replace("sess-claude", "new-id"))
    first, second = await asyncio.gather(
        service.list_sessions("claude", browse=True),
        service.list_sessions("claude", browse=True, include_subagents=True),
    )
    assert len(scans) == 2 and len(first) == len(second) == 2
    assert all(row.warnings for row in second) and not any(row.warnings for row in first)
    other.unlink()
    stamp = path.stat()
    replacement = path.with_suffix(".new")
    replacement.write_text(original.replace("Synthetic Claude session", "Refreshed Claude session"))
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(path)
    (updated,) = await service.list_sessions("claude", browse=True)
    assert updated.title == "Refreshed Claude session" and len(scans) == 3
    request = ImportRequest(sources=["claude"], all=True, include_memory=False)
    assert (await service.preview(request)).total_sessions == 1
    before_import = len(scans)
    assert before_import > 3
    assert (await service.import_sessions(request)).sessions[0].outcome == "imported"
    assert len(scans) > before_import


def test_cancelled_or_out_of_budget_warmup_never_publishes_partial_metadata(
    claude_store, monkeypatch
):
    home, config = claude_store
    service = HarnessImportService(config)
    adapter = service.adapters["claude"]
    assert isinstance(adapter, claude.ClaudeAdapter)
    stop = threading.Event()
    with monkeypatch.context() as patch:
        patch.setattr(store, "MAX_SOURCE_BYTES", 1)
        service.warm_browse(stop)
        assert not adapter._index
    stream = store.iter_jsonl_stream

    def cancel_after_first(*args, **kwargs):
        rows = stream(*args, **kwargs)
        yield next(rows)
        stop.set()
        yield from rows

    with monkeypatch.context() as patch:
        patch.setattr(store, "iter_jsonl_stream", cancel_after_first)
        service.warm_browse(stop)
        assert stop.is_set() and not adapter._index
    assert adapter.browse_sessions()[0].compaction_count == 2
