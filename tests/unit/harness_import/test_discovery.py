"""Settings discovery: structural I/O invariants, not shared-host timing assertions."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.harness_import import store
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources import claude
from local_operator.harness_import.sources.base import SnapshotSourceAdapter
from local_operator.harness_import.types import SOURCES, ImportRequest, ImportWarning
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
        # Some snapshot adapters attach diagnostics to every listed session.
        # Those are not skipped shards and must not disable reconciliation.
        adapter = service.adapters["chatgpt"]
        assert isinstance(adapter, SnapshotSourceAdapter)
        scan = adapter.scan

        def with_diagnostic(*, snapshot_ids):
            listing = scan(snapshot_ids=snapshot_ids)
            listing.warnings.append(
                ImportWarning("chatgpt", listing.sessions[0].source_id, "info", "info")
            )
            return listing

        with monkeypatch.context() as patch:
            patch.setattr(adapter, "scan", with_diagnostic)
            assert _listing(client, "chatgpt") == (True, 2)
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


@pytest.fixture
def desktop(isolated, monkeypatch):
    _, config = isolated
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "test")
    app = FastAPI()
    app.include_router(desktop_imports.router)
    app.state.config_manager = SimpleNamespace(config_dir=config)
    with TestClient(
        app,
        headers={"Host": "127.0.0.1:1111", "Authorization": "Bearer test"},
        raise_server_exceptions=False,
    ) as client:
        yield client


def _sources(client):
    result = client.get(f"{BASE}/sources?presence_only=true").json()["result"]
    return {row["source"]: row["detected"] for row in result["sources"]}


def _listing(client, source):
    result = client.get(f"{BASE}/sessions?source={source}").json()["result"]
    return result["complete"], len(result["sessions"])


@contextmanager
def _denied(directory):
    mode = directory.stat().st_mode
    directory.chmod(0)
    try:
        try:
            os.listdir(directory)
        except PermissionError:
            yield
        else:
            pytest.skip("test user bypasses directory modes")
    finally:
        directory.chmod(mode)


def test_access_denied_is_neither_absence_nor_a_complete_scan(desktop, isolated):
    home, config = isolated
    fixtures = Path(__file__).parent / "fixtures"
    gemini = home / ".gemini"
    for variant in ("antigravity", "antigravity-ide", "antigravity-cli"):
        brain = gemini / variant / "brain"
        logs = brain / "ab13ebf9-0cba-4100-8142-c61503f6c587/.system_generated/logs"
        logs.mkdir(parents=True)
        (logs / "transcript.jsonl").write_bytes(
            (fixtures / "antigravity/antigravity-native.jsonl").read_bytes()
        )
    with _denied(gemini / "antigravity/brain"):
        assert _sources(desktop)["antigravity"]
        assert _listing(desktop, "antigravity") == (False, 2)
    roots = {"antigravity": gemini}
    for source, name in (("opencode", "v2-session.json"), ("chatgpt", "conversations-000.json")):
        inbox = config / "imports/inbox" / source
        roots[source] = inbox
        inbox.mkdir(parents=True)
        (inbox / name).write_bytes((fixtures / source / name).read_bytes())
    for source, expected in (("antigravity", 3), ("opencode", 1), ("chatgpt", 2)):
        with _denied(roots[source]):
            assert set(_sources(desktop)) == set(SOURCES) - {source}
            assert _listing(desktop, source) == (False, 0)
        assert _sources(desktop)[source]
        assert _listing(desktop, source) == (True, expected)
    for source, name, count in (
        ("chatgpt", "conversations-001.json", 2),
        ("opencode", "broken.json", 1),
    ):
        broken = roots[source] / name
        broken.write_text("[{")
        assert _listing(desktop, source) == (False, count)
        broken.unlink()
        assert _listing(desktop, source) == (True, count)


@pytest.mark.parametrize(
    "source,root",
    [
        ("claude", ".claude/projects"),
        ("codex", ".codex/sessions"),
        ("omp", ".omp/agent/sessions"),
        ("pi", ".pi/agent/sessions"),
    ],
)
def test_native_probe_and_nested_listing_deny_are_not_deletions(desktop, isolated, source, root):
    home, _ = isolated
    sessions = home / root
    subtree = sessions / "private"
    subtree.mkdir(parents=True)
    with _denied(sessions.parent):
        assert source not in _sources(desktop)
    with _denied(subtree):
        assert _sources(desktop)[source]
        assert _listing(desktop, source) == (False, 0)
    assert _listing(desktop, source) == (True, 0)
    sessions.rename(sessions.with_name("gone"))
    assert not _sources(desktop)[source]


def test_counted_failure_does_not_publish_or_cache_a_short_inventory(desktop, claude_store):
    home, _ = claude_store
    broken = home / ".claude/projects/encoded/overflow.jsonl"
    broken.write_text(json.dumps({"sessionId": "broken", "timestamp": 10**500}))
    assert desktop.get(f"{BASE}/sources").status_code == 500
    assert _sources(desktop)["claude"]
    broken.unlink()
    rows = desktop.get(f"{BASE}/sources").json()["result"]["sources"]
    assert [row["source"] for row in rows] == list(SOURCES)


def test_warm_scan_never_enumerates_linked_directories_and_cancels_without_files(
    isolated, monkeypatch
):
    home, _ = isolated
    root = home / ".claude"
    outside = home / "outside"
    (outside / "tmp/deep").mkdir(parents=True)
    (outside / "tmp/hidden.jsonl").write_text('{"sessionId":"external"}')
    (root / "jobs/job").mkdir(parents=True)
    for path in (root / "projects", root / "jobs/job/tmp", root / "jobs/linked"):
        path.symlink_to(outside, target_is_directory=True)
    original = os.scandir
    visits = []
    stop = threading.Event()
    cancel = False

    def observed(path):
        info = os.fstat(path) if isinstance(path, int) else os.stat(path)
        visits.append(info.st_ino)
        if cancel:
            stop.set()
        return original(path)

    monkeypatch.setattr(os, "scandir", observed)
    monkeypatch.setattr(os, "supports_fd", os.supports_fd | {observed})
    adapter = claude.ClaudeAdapter()
    adapter.warm_browse(stop)
    assert visits and set(visits) == {
        (root / "jobs").stat().st_ino,
        (root / "jobs/job").stat().st_ino,
    }
    assert not adapter._index
    visits.clear()
    cancel = True
    adapter.warm_browse(stop)
    assert len(visits) == 1 and stop.is_set() and not adapter._index


def test_warm_hits_avoid_path_resolution_but_replaced_links_are_rechecked(
    claude_store, monkeypatch
):
    home, _ = claude_store
    path = home / ".claude/projects/encoded/sess-claude.jsonl"
    adapter = claude.ClaudeAdapter()
    adapter.warm_browse(threading.Event())
    original = store.is_confined
    checks = []

    def observe(root, candidate):
        checks.append(candidate)
        return original(root, candidate)

    monkeypatch.setattr(store, "is_confined", observe)
    assert len(adapter.browse_sessions()) == 1
    assert path not in checks
    outside = home / path.name
    path.rename(outside)
    path.symlink_to(outside)
    assert adapter.browse_sessions() == []
    assert path in checks and not adapter._index
