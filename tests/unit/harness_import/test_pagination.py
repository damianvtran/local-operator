"""Paginated newest-first browse, server-side query, O(K) resolve, and symlink safety."""

from __future__ import annotations

import base64
import io
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.harness_import import store
from local_operator.harness_import.mapping import MappedSession
from local_operator.harness_import.service import HarnessImportService
from local_operator.harness_import.sources import (
    antigravity,
    claude,
    codex,
    grokbot,
    omp,
    pi,
)
from local_operator.harness_import.sources.base import (
    InvalidCursorError,
    decode_cursor,
    encode_cursor,
)
from local_operator.harness_import.sources.claude_project_memory import ClaudeSession
from local_operator.harness_import.types import ImportRequest, SourceSession
from local_operator.server.routes import desktop_imports

BASE = "/v1/desktop/imports"


def _ag_step(index: int, kind: str, content: str, ts: str) -> str:
    source = {
        "USER_INPUT": "USER_EXPLICIT",
        "PLANNER_RESPONSE": "MODEL",
        "SYSTEM_MESSAGE": "SYSTEM",
    }[kind]
    return json.dumps(
        {
            "step_index": index,
            "type": kind,
            "source": source,
            "created_at": ts,
            "content": content,
        }
    )


def _write_ag_session(
    home: Path,
    uuid_str: str,
    title: str,
    *,
    mtime_ns: int,
    ts: str = "2026-06-01T00:00:00Z",
    product: str = "antigravity",
    extra_lines: list[str] | None = None,
) -> Path:
    path = (
        home
        / ".gemini"
        / product
        / "brain"
        / uuid_str
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = extra_lines or [
        _ag_step(0, "USER_INPUT", title, ts),
        _ag_step(1, "PLANNER_RESPONSE", "ok", ts),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def _write_omp_session(
    home: Path,
    sid: str,
    title: str,
    *,
    mtime_ns: int,
    ts: str = "2026-06-01T00:00:00Z",
    cwd: str = "/hidden/work/secret-cwd",
    nested_under: str | None = None,
    pad_bytes: int = 0,
) -> Path:
    base = home / ".omp" / "agent" / "sessions" / "--hidden-work--"
    if nested_under:
        base = base / nested_under
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"2026-06-01_{sid}.jsonl"
    records: list[dict[str, Any]] = [
        {"type": "session", "id": sid, "timestamp": ts, "cwd": cwd},
        {"type": "title", "title": title, "source": "user", "timestamp": ts},
        {
            "type": "message",
            "id": "m1",
            "timestamp": ts,
            "message": {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        },
    ]
    if pad_bytes > 0:
        # Push file above 96 KiB while keeping valid JSONL lines.
        chunk = "x" * 2048
        for i in range(pad_bytes // 2048 + 2):
            records.append(
                {
                    "type": "message",
                    "id": f"pad-{i}",
                    "parentId": "m1",
                    "timestamp": ts,
                    "message": {"role": "assistant", "content": [{"type": "text", "text": chunk}]},
                }
            )
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def _write_claude_session(
    home: Path,
    sid: str,
    title: str,
    *,
    mtime_ns: int,
    ts: str = "2026-06-01T00:00:00Z",
    cwd: str = "/secret/claude/cwd",
    pad_bytes: int = 0,
) -> Path:
    proj = home / ".claude" / "projects" / "encoded"
    proj.mkdir(parents=True, exist_ok=True)
    path = proj / f"{sid}.jsonl"
    records: list[dict[str, Any]] = [
        {
            "sessionId": sid,
            "uuid": "u1",
            "type": "user",
            "cwd": cwd,
            "timestamp": ts,
            "message": {"role": "user", "content": "hi"},
        },
        {
            "sessionId": sid,
            "uuid": "u2",
            "parentUuid": "u1",
            "type": "assistant",
            "timestamp": ts,
            "message": {"role": "assistant", "model": "claude-sonnet", "content": []},
        },
        {"sessionId": sid, "type": "custom-title", "customTitle": title, "timestamp": ts},
    ]
    if pad_bytes > 0:
        chunk = "y" * 2048
        for i in range(pad_bytes // 2048 + 2):
            records.append(
                {
                    "sessionId": sid,
                    "uuid": f"pad-{i}",
                    "parentUuid": "u2",
                    "type": "assistant",
                    "timestamp": ts,
                    "message": {
                        "role": "assistant",
                        "model": "claude-sonnet",
                        "content": [{"type": "text", "text": chunk}],
                    },
                }
            )
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def _write_codex_db(home: Path, rows: list[tuple[str, str, int, str]]) -> Path:
    root = home / ".codex"
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "state_5.sqlite"
    db = sqlite3.connect(db_path)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS threads ("
            "id TEXT, rollout_path TEXT, created_at INTEGER, updated_at INTEGER, "
            "cwd TEXT, title TEXT, archived INTEGER, cli_version TEXT, "
            "first_user_message TEXT, model TEXT, model_provider TEXT)"
        )
        for sid, rollout_path, updated_at, title in rows:
            db.execute(
                "INSERT INTO threads VALUES "
                "(?, ?, ?, ?, '/hidden/codex/cwd', ?, 0, '1', '', 'o3', 'openai')",
                (sid, rollout_path, updated_at - 10, updated_at, title),
            )
        db.commit()
    finally:
        db.close()
    return db_path


def _write_chatgpt_inbox(config: Path, count: int) -> Path:
    inbox = config / "imports" / "inbox" / "chatgpt"
    inbox.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(count):
        ts = 1_700_000_000 + i * 100
        records.append(
            {
                "conversation_id": f"cgpt-{i:02d}",
                "title": f"ChatGPT Topic {i:02d}",
                "create_time": ts - 10,
                "update_time": ts,
                "current_node": "a1",
                "mapping": {
                    "root": {"id": "root", "parent": None, "message": None},
                    "u1": {
                        "id": "u1",
                        "parent": "root",
                        "message": {
                            "author": {"role": "user"},
                            "create_time": ts - 5,
                            "content": {"content_type": "text", "parts": ["hello"]},
                        },
                    },
                    "a1": {
                        "id": "a1",
                        "parent": "u1",
                        "message": {
                            "author": {"role": "assistant"},
                            "create_time": ts,
                            "content": {"content_type": "text", "parts": ["world"]},
                        },
                    },
                },
            }
        )
    shard = inbox / "conversations-000.json"
    shard.write_text(json.dumps(records), encoding="utf-8")
    return shard


def _write_opencode_inbox(config: Path, count: int) -> Path:
    inbox = config / "imports" / "inbox" / "opencode"
    inbox.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        ts_ms = (1_700_000_000 + i * 100) * 1000
        doc = {
            "info": {
                "id": f"ses_oc_{i:02d}",
                "projectID": "proj-1",
                "title": f"OpenCode Chat {i:02d}",
                "location": {"directory": "/hidden/oc/dir"},
                "time": {"created": ts_ms - 1000, "updated": ts_ms},
            },
            "messages": [
                {
                    "id": f"msg_u_{i:02d}",
                    "type": "user",
                    "text": "hello",
                    "time": {"created": ts_ms - 500},
                }
            ],
        }
        (inbox / f"export-{i:02d}.json").write_text(json.dumps(doc), encoding="utf-8")
    return inbox


def _grok_blob_name(index: int) -> str:
    uuid_hex = f"00000000-0000-0000-0000-{index:012x}"
    key = f"sand.client.slice.account.grok%7Cuser_test.transcript.replicas.{uuid_hex}".encode()
    return base64.b32encode(key).rstrip(b"=").decode("ascii").lower() + ".blob"


def _write_grokbot_inbox(config: Path, count: int) -> list[str]:
    inbox = config / "imports" / "inbox" / "grokbot"
    inbox.mkdir(parents=True, exist_ok=True)
    sids: list[str] = []
    for i in range(count):
        name = _grok_blob_name(i)
        sid = grokbot._identity(name)
        assert sid is not None
        sids.append(sid)
        ts_ms = (1_700_000_000 + i * 100) * 1000
        doc = {
            "schemaVersion": 1,
            "value": {
                "persistedAt": ts_ms,
                "entries": [
                    {
                        "id": "e1",
                        "kind": "message",
                        "role": "user",
                        "content": f"Grok Topic {i:02d}",
                        "timestampMs": ts_ms,
                    }
                ],
            },
        }
        path = inbox / name
        path.write_text(json.dumps(doc), encoding="utf-8")
        mtime_ns = (1_700_000_000 + i * 100) * 1_000_000_000
        os.utime(path, ns=(mtime_ns, mtime_ns))
    return sids


@pytest.fixture
def desktop_client(isolated, monkeypatch):
    home, config = isolated
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "secret-token")
    app = FastAPI()
    app.include_router(desktop_imports.router)
    app.state.config_manager = SimpleNamespace(config_dir=config)
    with TestClient(
        app,
        headers={"Host": "127.0.0.1:1111", "Authorization": "Bearer secret-token"},
        raise_server_exceptions=False,
    ) as client:
        yield client, app, home, config


@contextmanager
def _denied(directory: Path):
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


# -- 1. Unit tests for cursor & read_head_tail_lines ------------------------


def test_cursor_roundtrip_and_strict_validation():
    token = encode_cursor(1_700_000_000_123_456_789, "app:abc-123")
    assert decode_cursor(token) == (1_700_000_000_123_456_789, "app:abc-123")

    bad_payloads = [
        "",
        "not!base64",
        "a" * 513,
        base64.urlsafe_b64encode(b"not-json").rstrip(b"=").decode(),
        base64.urlsafe_b64encode(json.dumps({"v": 2, "k": 1, "id": "a"}).encode())
        .rstrip(b"=")
        .decode(),
        base64.urlsafe_b64encode(json.dumps({"v": 1, "k": True, "id": "a"}).encode())
        .rstrip(b"=")
        .decode(),
        base64.urlsafe_b64encode(json.dumps({"v": 1, "k": 1.5, "id": "a"}).encode())
        .rstrip(b"=")
        .decode(),
        base64.urlsafe_b64encode(json.dumps({"v": 1, "k": 1, "id": ""}).encode())
        .rstrip(b"=")
        .decode(),
        base64.urlsafe_b64encode(json.dumps({"v": 1, "k": 1, "id": "a", "extra": 1}).encode())
        .rstrip(b"=")
        .decode(),
    ]
    for bad in bad_payloads:
        with pytest.raises(InvalidCursorError):
            decode_cursor(bad)


def test_read_head_tail_lines_boundaries():
    assert store.read_head_tail_lines(io.BytesIO(b""), file_size=0) == ([], [], True)

    small = b'{"a":1}\n{"a":2}\n'
    head, tail, covered = store.read_head_tail_lines(io.BytesIO(small), file_size=len(small))
    assert covered is True and tail == [] and head == [b'{"a":1}\n', b'{"a":2}\n']

    # Large file (> head_bytes + tail_bytes) with complete head/tail lines and no overlap.
    lines = [f'{{"i":{i},"pad":"{"a" * 500}"}}\n'.encode() for i in range(400)]
    blob = b"".join(lines)
    head, tail, covered = store.read_head_tail_lines(
        io.BytesIO(blob), file_size=len(blob), head_bytes=4096, tail_bytes=2048
    )
    assert covered is False
    assert head[0] == lines[0]
    assert tail[-1] == lines[-1]
    assert all(line.endswith(b"\n") for line in head)
    assert all(line.endswith(b"\n") for line in tail)

    # Line 1 longer than head_bytes is extended bounded up to its newline.
    big_line1 = b'{"big":"' + b"z" * 8000 + b'"}\n'
    line2 = b'{"end":true}\n'
    blob2 = big_line1 + b'{"mid":1}\n' * 200 + line2
    head2, tail2, covered2 = store.read_head_tail_lines(
        io.BytesIO(blob2), file_size=len(blob2), head_bytes=4096, tail_bytes=2048
    )
    assert covered2 is False
    assert head2 == [big_line1]
    assert tail2[-1] == line2


def test_browse_label_normalises_unsafe_titles_before_truncating():
    sid = "00000000-0000-4000-8000-000000000001"
    row = SourceSession("claude", sid, Path("unused"), updated_ts=1_700_000_000)
    row.title = "\ue000  Hello\x00World \n\t\ud800\u200b next"
    assert row.display_title == "Hello World next"
    row.title = "x" * 105 + " Bearer " + "z" * 40
    assert len(row.display_title) == 120 and "z" not in row.display_title
    for row.title in (None, "\ue001\x07  ", sid, sid.upper(), "app:" + sid[:-1] + "2"):
        assert row.display_title.startswith("Claude Code · 2023-11-14 22:13 UTC · ")
        assert sid not in row.display_title


@pytest.mark.parametrize("heading", ["Bridge inspection " * 20, "A " + "文" * 200])
def test_derived_heading_clips_at_words_without_losing_unbroken_text(desktop_client, heading):
    client, _app, home, _ = desktop_client
    _write_ag_session(
        home, "00000000-0000-4000-8000-000000000001", heading, mtime_ns=1_700_000_000_000_000_000
    )
    (row,) = client.get(f"{BASE}/sessions", params={"source": "antigravity"}).json()["result"][
        "sessions"
    ]
    title = row["title"]
    assert 100 < len(title) <= 120 and title.endswith("…")
    assert heading.startswith(title[:-1])
    if heading.startswith("Bridge"):
        assert heading[len(title) - 1] == " "


def _write_pi_session(
    home: Path,
    sid: str,
    title: str,
    *,
    mtime_ns: int,
    ts: str = "2026-06-01T00:00:00Z",
) -> Path:
    base = home / ".pi" / "agent" / "sessions" / "--pi-work--"
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"2026-06-01_{sid}.jsonl"
    records = [
        {"type": "session", "version": 3, "id": sid, "timestamp": ts, "cwd": "/pi/work"},
        {"type": "session_info", "id": "info1", "name": title, "timestamp": ts},
        {
            "type": "message",
            "id": "m1",
            "parentId": "info1",
            "timestamp": ts,
            "message": {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


@pytest.mark.parametrize(
    "source", ["antigravity", "codex", "omp", "pi", "claude", "chatgpt", "opencode", "grokbot"]
)
def test_untitled_topics_match_across_browse_check_search_and_preview(desktop_client, source):
    client, _app, home, config = desktop_client
    stamp = 1_700_000_000_000_000_000
    sid = "deadbeef-1234-4000-8000-000000000001"
    request = "Review the bridge\nHiddenBody"
    if source == "antigravity":
        path = _write_ag_session(
            home,
            sid,
            "",
            mtime_ns=stamp,
            extra_lines=[
                _ag_step(0, "SYSTEM_MESSAGE", "HiddenSystem", ""),
                _ag_step(1, "PLANNER_RESPONSE", request, ""),
            ],
        )
        sid = "app:" + sid
    elif source == "codex":
        path = _write_codex_db(home, [(sid, "", stamp // 10**9, sid)])
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE threads SET first_user_message=?", (request,))
    elif source in ("omp", "pi", "claude"):
        writer = {
            "omp": _write_omp_session,
            "pi": _write_pi_session,
            "claude": _write_claude_session,
        }[source]
        path = writer(home, sid, "Cleared" if source == "pi" else sid, mtime_ns=stamp)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        user = next(r for r in records if r.get("message", {}).get("role") == "user")
        user["message"]["content"] = [
            {"type": "thinking", "thinking": "HiddenThought"},
            {"type": "text", "text": request},
        ]
        if source == "claude":
            hidden = {"role": "user", "content": "HiddenPrompt"}
            records[:0] = [
                dict(user, uuid=flag, message=hidden, **{flag: True})
                for flag in ("isSidechain", "isMeta", "isCompactSummary")
            ]
        if source == "pi":
            records.append({"type": "session_info", "id": "last", "parentId": "m1", "name": ""})
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
    elif source == "chatgpt":
        path = _write_chatgpt_inbox(config, 1)
        (chat,) = json.loads(path.read_text())
        sid = chat["conversation_id"]
        chat.pop("title")
        nodes = chat["mapping"]
        nodes["root"]["message"] = {
            "author": {"role": "user"},
            "metadata": {"is_visually_hidden_from_conversation": True},
            "content": {"content_type": "text", "parts": ["HiddenPrompt"]},
        }
        nodes["u1"]["message"]["content"]["parts"] = [request]
        path.write_text(json.dumps([chat]))
    elif source == "opencode":
        path = _write_opencode_inbox(config, 1) / "export-00.json"
        doc = json.loads(path.read_text())
        sid = doc["info"]["id"]
        doc["info"]["title"] = sid
        doc["messages"][0].update(text=request, skills=[{"text": "HiddenSkill"}])
        path.write_text(json.dumps(doc))
    else:
        (sid,) = _write_grokbot_inbox(config, 1)
        path = config / "imports" / "inbox" / "grokbot" / _grok_blob_name(0)
        path.write_text(path.read_text().replace("Grok Topic 00", json.dumps(request)[1:-1]))
    before = path.read_bytes(), path.stat().st_mtime_ns

    def browse(query):
        response = client.get(
            f"{BASE}/sessions", params={"source": source, "limit": 1, "query": query}
        )
        assert response.status_code == 200
        return response.json()["result"]["sessions"]

    (listed,) = browse("")
    assert (listed["source_id"], listed["title"]) == (sid, "Review the bridge")
    assert browse("THE BRIDGE") == [listed]
    assert not browse("Hidden") and not browse(sid)
    checked = client.post(f"{BASE}/sessions/check", json={"source": source, "session_ids": [sid]})
    assert checked.json()["result"]["sessions"] == [listed]
    preview = client.post(
        f"{BASE}/preview", json={"session_ids": {source: [sid]}, "include_memory": False}
    )
    (projected,) = preview.json()["result"]["sessions"]
    assert projected["title"] == listed["title"] and projected["source_id"] == sid
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


async def _assert_active_title(config, source, sid, *, listed, saved):
    service = HarnessImportService(config)
    (row,) = (await service.browse_page(source, limit=1)).sessions
    assert row.source_id == sid and row.availability == "full"
    if listed.endswith(" · "):
        assert row.display_title.startswith(listed)
    else:
        assert row.display_title == listed
    assert not (await service.browse_page(source, query="Discarded")).sessions
    (match,) = (await service.browse_page(source, query=row.display_title)).sessions
    (checked,), complete = await service.resolve_sessions(source, [sid])
    (unpaged,) = (await service.browse_page(source)).sessions
    assert complete
    for found in (match, checked, unpaged):
        assert (found.source_id, found.display_title) == (sid, row.display_title)
    request = ImportRequest(session_ids={source: [sid]}, include_memory=False)
    (preview,) = (await service.preview(request)).sessions
    assert "Discarded" not in preview["title"]
    (result,) = (await service.import_sessions(request)).sessions
    assert result.outcome == "imported"
    target = config / "sessions" / result.target_session_id
    assert json.loads((target / "title.json").read_text())["text"] == saved
    assert "Discarded" not in (target / "transcript.jsonl").read_text()


def test_mapped_user_outranks_a_tentative_topic_when_saving(isolated):
    home, config = isolated
    session = SourceSession(source="claude", source_id="fork", path=home, topic="Stale hint")
    mapped = MappedSession(first_user_text="Active heading\nNot the title")
    target = config / "sessions" / "synthetic"
    HarnessImportService(config)._materialise_target(target, session, mapped)
    assert json.loads((target / "title.json").read_text())["text"] == "Active heading"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["fork", "mixed", "compacted", "sampled", "alternate"])
async def test_claude_topic_requires_the_selected_sessions_active_branch(isolated, case):
    home, config = isolated
    sid = "claude-branch"
    path = _write_claude_session(home, sid, "", mtime_ns=1_700_000_000_000_000_000)
    old = dict(type="user", sessionId=sid, uuid="a", timestamp=1, message={"content": "Discarded"})
    current = dict(old, uuid="b", timestamp=2, message={"content": "Final request"})
    records = [old, current]
    if case == "mixed":
        old["sessionId"] = "other"
        records[:0] = [
            dict(type="system", sessionId=sid),
            dict(type="custom-title", sessionId="other", customTitle="Discarded name"),
        ]
    elif case == "compacted":
        # The boundary picks the older leaf despite the newer sibling.
        old["timestamp"] = 3
        records.append(dict(type="system", subtype="compact_boundary", logicalParentUuid="b"))
    elif case == "sampled":
        records.insert(1, dict(type="system", padding="x" * claude._BROWSE_FULL_THRESHOLD))
    elif case == "alternate":
        job = home / ".claude" / "jobs" / "copy" / "tmp" / path.name
        job.parent.mkdir(parents=True)
        job.write_text(json.dumps(records.pop()) + "\n")
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    listed = "Claude Code · " if case in ("sampled", "alternate") else "Final request"
    await _assert_active_title(config, "claude", sid, listed=listed, saved="Final request")


@pytest.mark.asyncio
@pytest.mark.parametrize("source,cursor_gap", [("omp", False), ("omp", True), ("pi", False)])
async def test_sampled_branch_never_advertises_an_unverified_leaf(isolated, source, cursor_gap):
    home, config = isolated
    sid = "large-branch"
    writer = _write_pi_session if source == "pi" else _write_omp_session
    path = writer(home, sid, "", mtime_ns=1_700_000_000_000_000_000)
    header = json.loads(path.read_text().splitlines()[0])

    def message(rid, role, text, parent=None, **kwargs):
        return dict(
            type="message", id=rid, parentId=parent, message=dict(role=role, content=text), **kwargs
        )

    # Hide the branch switch between the 64 KiB head and the 32 KiB tail.
    records = [
        header,
        message("old", "user", "Discarded"),
        message("a", "assistant", "x" * 67000, "old"),
    ]
    if source == "omp":
        records.append(dict(type="reset_boundary", id="reset", parentId="a"))
    records.extend(
        [
            message("current", "user", "New branch", "reset" if source == "omp" else None),
            message("b", "assistant", "y" * 40000, "current"),
        ]
    )
    if cursor_gap:
        records.append(message("c", "assistant", "Inactive", activeLeafId="current"))
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    label = "Pi · " if source == "pi" else "omp (oh-my-pi) · "
    await _assert_active_title(config, source, sid, listed=label, saved="New branch")


@pytest.mark.asyncio
@pytest.mark.parametrize("archived,title", [(False, ""), (True, ""), (False, "Custom heading")])
async def test_codex_rollback_never_uses_indexed_first_message(isolated, archived, title):
    home, config = isolated
    sid = "codex-undo"
    body = (
        home / ".codex" / ("archived_sessions" if archived else "sessions") / f"rollout-{sid}.jsonl"
    )
    body.parent.mkdir(parents=True)

    def prompt(text):
        content = [{"type": "input_text", "text": text}]
        return dict(
            type="response_item", payload=dict(type="message", role="user", content=content)
        )

    records = [
        dict(type="session_meta", payload={"id": sid}),
        prompt("Discarded"),
        dict(type="event_msg", payload=dict(type="thread_rolled_back", num_turns=1)),
        prompt("Updated plan"),
    ]
    body.write_text("".join(json.dumps(record) + "\n" for record in records))
    path = _write_codex_db(home, [(sid, "" if archived else str(body), 1_700_000_000, title)])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE threads SET first_user_message='Discarded'")
    await _assert_active_title(
        config, "codex", sid, listed=title or "Codex · ", saved=title or "Updated plan"
    )


def test_codex_query_uses_only_the_redacted_clipped_label(desktop_client):
    client, _app, home, _config = desktop_client
    title = "Bridge\n" + "Bearer " + "z" * 40 + " " + "x" * 200 + "HiddenTail"
    _write_codex_db(home, [("one", "", 1_700_000_000, title), ("two", "", 1_700_000_000, "")])

    def browse(query):
        response = client.get(f"{BASE}/sessions", params={"source": "codex", "query": query})
        return response.json()["result"]["sessions"]

    (named,) = browse("Bridge Bearer")
    assert len(named["title"]) == 120 and "zzz" not in named["title"]
    assert not browse("zzz") and not browse("HiddenTail")
    (fallback,) = browse("Codex · 2023-11-14")
    assert fallback["source_id"] == "two" and browse(fallback["title"]) == [fallback]


# -- 2. Multi-page newest-first traversal across all 8 adapters -------------


@pytest.mark.parametrize(
    "source", ["antigravity", "codex", "omp", "pi", "claude", "chatgpt", "opencode", "grokbot"]
)
def test_paginated_newest_first_traversal_and_no_trailing_empty_page(desktop_client, source):
    client, _app, home, config = desktop_client
    total = 9  # 9 items with limit=3 -> exactly 3 pages, page 3 has has_more=False!

    if source == "antigravity":
        for i in range(total):
            uid = f"00000000-0000-4000-8000-{i:012x}"
            _write_ag_session(
                home, uid, f"AG Chat {i:02d}", mtime_ns=(1_700_000_000 + i * 60) * 1_000_000_000
            )
    elif source == "codex":
        _write_codex_db(
            home,
            [
                (f"codex-{i:02d}", "", 1_700_000_000 + i * 60, f"Codex Chat {i:02d}")
                for i in range(total)
            ],
        )
    elif source == "omp":
        for i in range(total):
            _write_omp_session(
                home,
                f"omp-{i:02d}",
                f"\ue000OMP Chat {i:02d}",
                mtime_ns=(1_700_000_000 + i * 60) * 1_000_000_000,
                ts=f"2026-06-01T00:{i:02d}:00Z",
            )
    elif source == "pi":
        for i in range(total):
            _write_pi_session(
                home,
                f"pi-{i:02d}",
                f"Pi Chat {i:02d}",
                mtime_ns=(1_700_000_000 + i * 60) * 1_000_000_000,
                ts=f"2026-06-01T00:{i:02d}:00Z",
            )
    elif source == "claude":
        for i in range(total):
            _write_claude_session(
                home,
                f"claude-{i:02d}",
                f"Claude Chat {i:02d}",
                mtime_ns=(1_700_000_000 + i * 60) * 1_000_000_000,
                ts=f"2026-06-01T00:{i:02d}:00Z",
            )
    elif source == "chatgpt":
        _write_chatgpt_inbox(config, total)
    elif source == "opencode":
        _write_opencode_inbox(config, total)
    elif source == "grokbot":
        _write_grokbot_inbox(config, total)

    # Capabilities flag on /sources
    sources_resp = client.get(f"{BASE}/sources?presence_only=true")
    assert sources_resp.status_code == 200
    assert sources_resp.json()["result"]["supports_session_pagination"] is True

    # Walk with limit=3 -> exact 3 pages, no duplicates, newest-first, no trailing empty page.
    seen_ids: list[str] = []
    seen_titles: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        params: dict[str, Any] = {"source": source, "limit": 3}
        if cursor is not None:
            params["cursor"] = cursor
        resp = client.get(f"{BASE}/sessions", params=params)
        assert resp.status_code == 200, resp.text
        body = resp.json()["result"]
        assert body["complete"] is True
        rows = body["sessions"]
        assert len(rows) == 3
        pages += 1
        seen_ids.extend(r["source_id"] for r in rows)
        seen_titles.extend(r["title"] or "" for r in rows)
        if not body["has_more"]:
            assert body["next_cursor"] is None
            break
        assert isinstance(body["next_cursor"], str) and body["next_cursor"]
        cursor = body["next_cursor"]

    assert pages == 3
    assert len(seen_ids) == total and len(set(seen_ids)) == total
    # Newest item (08) first, oldest item (00) last.
    assert "08" in seen_titles[0] and "00" in seen_titles[-1]

    # Old-UI compatibility: limit=None returns all rows with has_more=False, next_cursor=None.
    unpaginated = client.get(f"{BASE}/sessions", params={"source": source})
    assert unpaginated.status_code == 200
    unpag_result = unpaginated.json()["result"]
    assert unpag_result["has_more"] is False
    assert unpag_result["next_cursor"] is None
    assert len(unpag_result["sessions"]) == total


# -- 3. Live mtime mutation between pages -> strict monotone progress -------


def test_live_mtime_mutation_between_pages_never_loops(desktop_client):
    client, _app, home, _config = desktop_client
    paths = []
    for i in range(6):
        uid = f"00000000-0000-4000-8000-{i:012x}"
        paths.append(
            _write_ag_session(
                home, uid, f"Session {i}", mtime_ns=(1_700_000_000 + i * 100) * 1_000_000_000
            )
        )

    p1 = client.get(f"{BASE}/sessions", params={"source": "antigravity", "limit": 2}).json()[
        "result"
    ]
    assert [r["title"] for r in p1["sessions"]] == ["Session 5", "Session 4"]
    cursor1 = p1["next_cursor"]
    assert p1["has_more"] is True and cursor1 is not None

    # Mutate an older file (Session 0) to become the newest, AND touch Session 4.
    newer_ns = (1_700_000_000 + 9999) * 1_000_000_000
    os.utime(paths[0], ns=(newer_ns, newer_ns))
    os.utime(paths[4], ns=(newer_ns + 1, newer_ns + 1))

    cursor = cursor1
    seen = [r["source_id"] for r in p1["sessions"]]
    steps = 0
    while cursor is not None:
        steps += 1
        assert steps < 10, "pagination did not terminate monotonically"
        nxt = client.get(
            f"{BASE}/sessions", params={"source": "antigravity", "limit": 2, "cursor": cursor}
        ).json()["result"]
        for row in nxt["sessions"]:
            assert row["source_id"] not in seen
            seen.append(row["source_id"])
        cursor = nxt["next_cursor"] if nxt["has_more"] else None

    # Older remaining sessions (3, 2, 1) were traversed cleanly without revisiting 4 or 0.
    assert len(seen) == 5


# -- 4. Malformed cursor -> HTTP 422 ----------------------------------------


@pytest.mark.parametrize(
    "bad_cursor",
    [
        "",
        "!!!invalid!!!",
        base64.urlsafe_b64encode(b'{"v":99,"k":1,"id":"x"}').rstrip(b"=").decode(),
        base64.urlsafe_b64encode(b'{"v":1,"k":"bad","id":"x"}').rstrip(b"=").decode(),
    ],
)
def test_malformed_cursor_returns_422(desktop_client, bad_cursor):
    client, _app, _home, _config = desktop_client
    resp = client.get(
        f"{BASE}/sessions", params={"source": "antigravity", "limit": 10, "cursor": bad_cursor}
    )
    assert resp.status_code == 422


# -- 5. Server-side query matches visible label, strips Co/Cc, ignores cwd --


def test_server_side_query_searches_older_pages_and_ignores_hidden_paths(desktop_client):
    client, _app, home, _config = desktop_client
    # Create 10 omp sessions; target is oldest (would be on page 3+), with private-use glyph.
    for i in range(10):
        title = "\ue001  Needle\x00Target  " if i == 0 else f"Ordinary Chat {i}"
        _write_omp_session(
            home,
            f"omp-id-{i:02d}",
            title,
            mtime_ns=(1_700_000_000 + i * 60) * 1_000_000_000,
            cwd="/secret/only-in-cwd/do-not-match",
        )
    # The untitled row now has a searchable date, not a visible source ID.
    untitled = home / ".omp" / "agent" / "sessions" / "--x--" / "fallback-id.jsonl"
    untitled.parent.mkdir(parents=True, exist_ok=True)
    untitled.write_text(
        json.dumps(
            {"type": "session", "id": "fallback-needle-99", "timestamp": "2026-01-01T00:00:00Z"}
        )
        + "\n",
        encoding="utf-8",
    )

    found = client.get(
        f"{BASE}/sessions", params={"source": "omp", "limit": 5, "query": "needle target"}
    ).json()["result"]
    assert [r["source_id"] for r in found["sessions"]] == ["omp-id-00"]
    assert found["has_more"] is False and found["total_count"] is None

    by_id = client.get(
        f"{BASE}/sessions", params={"source": "omp", "limit": 5, "query": "fallback-needle"}
    ).json()["result"]
    assert not by_id["sessions"]
    by_date = client.get(
        f"{BASE}/sessions", params={"source": "omp", "limit": 5, "query": "2026-01-01"}
    ).json()["result"]
    assert [r["source_id"] for r in by_date["sessions"]] == ["fallback-needle-99"]

    # Hidden cwd/path must NEVER match server-side query.
    hidden = client.get(
        f"{BASE}/sessions", params={"source": "omp", "limit": 20, "query": "do-not-match"}
    ).json()["result"]
    assert hidden["sessions"] == []


# -- 6. Structural O(page_size) & O(K) open-count assertions ----------------


@pytest.mark.asyncio
async def test_antigravity_open_count_is_o_page_size_and_o_k(desktop_client, monkeypatch):
    client, app, home, config = desktop_client
    uids = [f"00000000-0000-4000-8000-{i:012x}" for i in range(30)]
    for i, uid in enumerate(uids):
        _write_ag_session(
            home, uid, f"AG {i:02d}", mtime_ns=(1_700_000_000 + i * 10) * 1_000_000_000
        )

    opened: list[str] = []
    real_open = store.open_source_file

    @contextmanager
    def counted_open(root, *components, name):
        opened.append(f"{'/'.join(components)}/{name}")
        with real_open(root, *components, name=name) as handle:
            yield handle

    monkeypatch.setattr(store, "open_source_file", counted_open)

    # Page 1 with limit=5 opens only 6 files (+1 lookahead), NOT 30!
    p1 = client.get(f"{BASE}/sessions", params={"source": "antigravity", "limit": 5})
    assert p1.status_code == 200
    assert len(p1.json()["result"]["sessions"]) == 5
    assert p1.json()["result"]["has_more"] is True
    assert len(opened) == 6

    # Re-requesting Page 1 warm opens ZERO files (3-stat verification only)!
    opened.clear()
    p1_warm = client.get(f"{BASE}/sessions", params={"source": "antigravity", "limit": 5})
    assert p1_warm.status_code == 200 and len(p1_warm.json()["result"]["sessions"]) == 5
    assert len(opened) == 0

    # Preview for 1 explicit ID opens ONLY 1 file (fresh full validation, NOT 30)!
    opened.clear()
    target_id = f"app:{uids[0]}"
    prev = client.post(
        f"{BASE}/preview",
        json={"sources": ["antigravity"], "session_ids": {"antigravity": [target_id]}},
    )
    assert prev.status_code == 200
    assert prev.json()["result"]["total_sessions"] == 1
    assert len(opened) == 1

    # POST /sessions/check for 1 cold ID opens ONLY 1 file!
    opened.clear()
    chk_cold = client.post(
        f"{BASE}/sessions/check",
        json={"source": "antigravity", "session_ids": [f"app:{uids[1]}"]},
    )
    assert chk_cold.status_code == 200
    assert [r["source_id"] for r in chk_cold.json()["result"]["sessions"]] == [f"app:{uids[1]}"]
    assert len(opened) == 1

    # POST /sessions/check for 1 warm cached ID opens ZERO files!
    opened.clear()
    chk_warm = client.post(
        f"{BASE}/sessions/check",
        json={"source": "antigravity", "session_ids": [f"app:{uids[29]}"]},
    )
    assert chk_warm.status_code == 200
    assert [r["source_id"] for r in chk_warm.json()["result"]["sessions"]] == [f"app:{uids[29]}"]
    assert len(opened) == 0


def test_codex_sqlite_cache_and_o_1_archived_lookup(isolated, monkeypatch):
    home, config = isolated
    _write_codex_db(
        home, [(f"codex-{i:02d}", "", 1_700_000_000 + i * 10, f"T {i:02d}") for i in range(20)]
    )
    adapter = codex.CodexAdapter(config)
    snapshots = 0
    real_snapshot = store.sqlite_snapshot

    @contextmanager
    def counted_snapshot(cfg, db):
        nonlocal snapshots
        snapshots += 1
        with real_snapshot(cfg, db) as snap:
            yield snap

    monkeypatch.setattr(store, "sqlite_snapshot", counted_snapshot)
    page1 = adapter.browse_page(limit=5)
    assert len(page1.sessions) == 5 and page1.has_more and page1.total_count == 20
    assert snapshots == 1
    # Page 2 reuses stat-stamped SQLite cache -> ZERO additional sqlite_snapshot copies!
    page2 = adapter.browse_page(limit=5, cursor=page1.next_cursor)
    assert len(page2.sessions) == 5 and snapshots == 1


def test_omp_skips_nested_artifact_dirs_and_opens_o_page_size(isolated, monkeypatch):
    home, _config = isolated
    for i in range(15):
        _write_omp_session(
            home,
            f"omp-{i:02d}",
            f"Top {i:02d}",
            mtime_ns=(1_700_000_000 + i * 10) * 1_000_000_000,
        )
        _write_omp_session(
            home,
            f"sub-{i:02d}",
            f"Nested {i:02d}",
            mtime_ns=(1_700_000_000 + i * 10) * 1_000_000_000,
            nested_under=f"artifacts-{i:02d}",
        )
    opened: list[str] = []
    real_open = store.open_source_file

    @contextmanager
    def counted_open(root, *components, name):
        opened.append(name)
        with real_open(root, *components, name=name) as handle:
            yield handle

    monkeypatch.setattr(store, "open_source_file", counted_open)
    adapter = omp.OmpAdapter()
    p1 = adapter.browse_page(limit=4, include_subagents=False)
    assert len(p1.sessions) == 4 and p1.has_more
    assert all(s.kind == "conversation" for s in p1.sessions)
    assert len(opened) == 5  # limit + 1 only!


# -- 7. Symlink swap after warm cache immediately invalidates ---------------


@pytest.mark.parametrize("swap_part", ["transcript", "logs", "system_generated", "uuid_dir"])
def test_antigravity_symlink_swap_after_warm_cache_never_reads_outside(isolated, swap_part):
    home, _config = isolated
    uid = "11111111-2222-4333-8444-555555555555"
    transcript = _write_ag_session(
        home, uid, "Original Title", mtime_ns=1_700_000_000 * 1_000_000_000
    )
    adapter = antigravity.AntigravityAdapter()
    warm = adapter.browse_page(limit=5)
    assert [s.title for s in warm.sessions] == ["Original Title"]

    outside_dir = home / "outside_tree"
    outside_dir.mkdir()
    outside_file = outside_dir / "transcript.jsonl"
    outside_file.write_text(
        _ag_step(0, "USER_INPUT", "SECRET OUTSIDE", "2026-06-01T00:00:00Z") + "\n",
        encoding="utf-8",
    )

    if swap_part == "transcript":
        transcript.unlink()
        transcript.symlink_to(outside_file)
    elif swap_part == "logs":
        logs_dir = transcript.parent
        moved = home / "moved_logs"
        logs_dir.rename(moved)
        logs_dir.symlink_to(moved, target_is_directory=True)
    elif swap_part == "system_generated":
        sys_dir = transcript.parents[1]
        moved = home / "moved_sys"
        sys_dir.rename(moved)
        sys_dir.symlink_to(moved, target_is_directory=True)
    else:
        uuid_dir = transcript.parents[2]
        moved = home / "moved_uuid"
        uuid_dir.rename(moved)
        uuid_dir.symlink_to(moved, target_is_directory=True)

    after_browse = adapter.browse_page(limit=5)
    assert after_browse.sessions == [] and after_browse.complete is True

    after_check = adapter.resolve_sessions([f"app:{uid}"], full_validation=False)
    assert after_check == []


def test_omp_and_claude_symlink_swap_after_warm_cache_never_reads_outside(isolated):
    home, _config = isolated
    omp_file = _write_omp_session(
        home, "omp-live", "OMP Real", mtime_ns=1_700_000_000 * 1_000_000_000
    )
    omp_adapter = omp.OmpAdapter()
    assert [s.title for s in omp_adapter.browse_page(limit=5).sessions] == ["OMP Real"]

    outside_omp = home / "outside-omp.jsonl"
    omp_file.rename(outside_omp)
    omp_file.symlink_to(outside_omp)
    assert omp_adapter.browse_page(limit=5).sessions == []
    assert omp_adapter.resolve_sessions(["omp-live"], full_validation=False) == []

    claude_file = _write_claude_session(
        home, "claude-live", "Claude Real", mtime_ns=1_700_000_000 * 1_000_000_000
    )
    claude_adapter = claude.ClaudeAdapter()
    assert [s.title for s in claude_adapter.browse_page(limit=5).sessions] == ["Claude Real"]

    outside_claude = home / "outside-claude.jsonl"
    claude_file.rename(outside_claude)
    claude_file.symlink_to(outside_claude)
    assert claude_adapter.browse_page(limit=5).sessions == []
    assert not claude_adapter._index


# -- 8. POST /sessions/check auth, validation, found/missing, permission ----


def test_sessions_check_endpoint_contract_and_permissions(desktop_client):
    client, _app, home, _config = desktop_client
    uid1 = "aaaaaaaa-0000-4000-8000-000000000001"
    uid2 = "aaaaaaaa-0000-4000-8000-000000000002"
    _write_ag_session(home, uid1, "First", mtime_ns=1_700_000_000 * 1_000_000_000)

    # 401 without bearer token
    unauth = client.post(
        f"{BASE}/sessions/check",
        json={"source": "antigravity", "session_ids": [f"app:{uid1}"]},
        headers={"Authorization": "Bearer wrong"},
    )
    assert unauth.status_code == 401

    # 404 unknown source
    unknown = client.post(
        f"{BASE}/sessions/check",
        json={"source": "unknown", "session_ids": ["id-1"]},
    )
    assert unknown.status_code == 404

    # 422 invalid bodies (extra fields, empty list, whitespace id, >512 char id)
    for bad in (
        {"source": "antigravity", "session_ids": [f"app:{uid1}"], "extra": 1},
        {"source": "antigravity", "session_ids": []},
        {"source": "antigravity", "session_ids": ["   "]},
        {"source": "antigravity", "session_ids": ["x" * 513]},
    ):
        resp = client.post(f"{BASE}/sessions/check", json=bad)
        assert resp.status_code == 422, (bad, resp.text)

    # Found + missing IDs
    found = client.post(
        f"{BASE}/sessions/check",
        json={"source": "antigravity", "session_ids": [f"app:{uid1}", f"app:{uid2}"]},
    )
    assert found.status_code == 200
    body = found.json()["result"]
    assert body["complete"] is True
    assert [r["source_id"] for r in body["sessions"]] == [f"app:{uid1}"]

    # Permission denied -> complete=False
    with _denied(home / ".gemini" / "antigravity" / "brain"):
        denied = client.post(
            f"{BASE}/sessions/check",
            json={"source": "antigravity", "session_ids": [f"app:{uid1}"]},
        )
        assert denied.status_code == 200
        assert denied.json()["result"]["complete"] is False


# -- 9. Large-file head/tail browse vs full preview counts ------------------


@pytest.mark.asyncio
async def test_large_files_defer_message_counts_on_browse_and_validate_on_preview(isolated):
    home, config = isolated
    # Antigravity > 96 KiB with huge SYSTEM_MESSAGE on line 1 and USER_INPUT on line 2.
    uid = "bbbbbbbb-0000-4000-8000-000000000001"
    big_sys = _ag_step(0, "SYSTEM_MESSAGE", "S" * 70_000, "2026-06-01T00:00:00Z")
    user_line = _ag_step(1, "USER_INPUT", "Large AG Title", "2026-06-01T00:00:01Z")
    filler = [
        _ag_step(i + 2, "PLANNER_RESPONSE", "R" * 4000, f"2026-06-01T00:00:{(i % 50) + 2:02d}Z")
        for i in range(15)
    ]
    _write_ag_session(
        home,
        uid,
        "",
        mtime_ns=1_700_000_000 * 1_000_000_000,
        extra_lines=[big_sys, user_line, *filler],
    )
    _write_omp_session(
        home,
        "omp-big",
        "Large OMP Title",
        mtime_ns=1_700_000_000 * 1_000_000_000,
        pad_bytes=120_000,
    )
    _write_claude_session(
        home,
        "claude-big",
        "Large Claude Title",
        mtime_ns=1_700_000_000 * 1_000_000_000,
        pad_bytes=150_000,
    )

    service = HarnessImportService(config)

    ag_page = await service.browse_page("antigravity", limit=5)
    assert ag_page.sessions[0].title == "Large AG Title"
    assert ag_page.sessions[0].message_count is None
    ag_prev = await service.preview(
        ImportRequest(sources=["antigravity"], session_ids={"antigravity": [f"app:{uid}"]})
    )
    assert ag_prev.total_messages == 16  # 1 user + 15 planner responses

    omp_page = await service.browse_page("omp", limit=5)
    assert omp_page.sessions[0].title == "Large OMP Title"
    assert omp_page.sessions[0].message_count is None
    omp_prev = await service.preview(
        ImportRequest(sources=["omp"], session_ids={"omp": ["omp-big"]})
    )
    assert omp_prev.total_messages > 50

    claude_page = await service.browse_page("claude", limit=5)
    assert claude_page.sessions[0].title == "Large Claude Title"
    assert claude_page.sessions[0].message_count is None
    claude_prev = await service.preview(
        ImportRequest(sources=["claude"], session_ids={"claude": ["claude-big"]})
    )
    assert claude_prev.total_messages > 50


# -- 10. Wave 1 remediation regression tests --------------------------------


def test_claude_unreadable_root_and_sibling_subdir_return_200_incomplete(desktop_client):
    client, _app, home, _config = desktop_client
    _write_claude_session(home, "cl-ok", "OK Session", mtime_ns=1_700_000_000 * 1_000_000_000)
    (home / ".claude" / "history.jsonl").write_text(
        json.dumps({"sessionId": "hist-only", "display": "History", "timestamp": 1700000000})
        + "\n",
        encoding="utf-8",
    )

    # chmod 000 ~/.claude must return HTTP 200 with complete=False (never 500).
    with _denied(home / ".claude"):
        unpag = client.get(f"{BASE}/sessions", params={"source": "claude"})
        assert unpag.status_code == 200, unpag.text
        assert unpag.json()["result"]["complete"] is False
        assert unpag.json()["result"]["sessions"] == []

        pag = client.get(f"{BASE}/sessions", params={"source": "claude", "limit": 5})
        assert pag.status_code == 200, pag.text
        assert pag.json()["result"]["complete"] is False
        assert pag.json()["result"]["sessions"] == []

        chk = client.post(
            f"{BASE}/sessions/check",
            json={"source": "claude", "session_ids": ["cl-ok"]},
        )
        assert chk.status_code == 200, chk.text
        assert chk.json()["result"]["complete"] is False
        assert chk.json()["result"]["sessions"] == []

    # One unreadable project subdir must mark complete=False without hiding readable siblings.
    denied_proj = home / ".claude" / "projects" / "aaa_denied_proj"
    denied_proj.mkdir(parents=True)
    with _denied(denied_proj):
        chk_sib = client.post(
            f"{BASE}/sessions/check",
            json={"source": "claude", "session_ids": ["cl-ok"]},
        )
        assert chk_sib.status_code == 200, chk_sib.text
        body = chk_sib.json()["result"]
        assert body["complete"] is False
        assert [r["source_id"] for r in body["sessions"]] == ["cl-ok"]


def test_claude_multi_project_pagination_dedupes_and_merges_claims_and_titles(desktop_client):
    client, _app, home, _config = desktop_client
    base = home / ".claude" / "projects"
    # Create 4 sessions where cl-multi lives in two project directories;
    # proj-alpha has no title and proj-beta supplies custom-title.
    for proj, title, mtime in (
        ("proj-alpha", None, 1_700_000_300),
        ("proj-beta", "Title from proj-beta", 1_700_000_100),
    ):
        d = base / proj
        d.mkdir(parents=True, exist_ok=True)
        recs = [
            {
                "sessionId": "cl-multi",
                "uuid": f"u-{proj}",
                "type": "user",
                "timestamp": "2026-06-01T00:00:00Z",
                "message": {"role": "user", "content": "hello"},
            }
        ]
        if title:
            recs.append(
                {
                    "sessionId": "cl-multi",
                    "type": "custom-title",
                    "customTitle": title,
                    "timestamp": "2026-06-01T00:01:00Z",
                }
            )
        p = d / "cl-multi.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        os.utime(p, ns=(mtime * 1_000_000_000, mtime * 1_000_000_000))

    for i, mtime in ((1, 1_700_000_400), (2, 1_700_000_200), (3, 1_700_000_050)):
        _write_claude_session(home, f"cl-other-{i}", f"Other {i}", mtime_ns=mtime * 1_000_000_000)

    # Walk paginated with limit=2: zero cross-page duplicates and merged title!
    seen: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        params: dict[str, Any] = {"source": "claude", "limit": 2}
        if cursor is not None:
            params["cursor"] = cursor
        res = client.get(f"{BASE}/sessions", params=params).json()["result"]
        seen.extend(res["sessions"])
        if not res["has_more"]:
            break
        cursor = res["next_cursor"]

    ids = [r["source_id"] for r in seen]
    assert len(ids) == 4 and len(set(ids)) == 4
    multi_row = next(r for r in seen if r["source_id"] == "cl-multi")
    assert multi_row["title"] == "Title from proj-beta"

    # Direct adapter check confirms both project_claims survived pagination.
    adapter = claude.ClaudeAdapter()
    page = adapter.browse_page(limit=50)
    multi = next(s for s in page.sessions if s.source_id == "cl-multi")
    assert isinstance(multi, ClaudeSession)
    assert multi.project_claims == frozenset({"proj-alpha", "proj-beta"})
    assert multi.title == "Title from proj-beta"


def test_claude_mismatched_stem_not_shadowed_by_history_and_job_merges_project(desktop_client):
    client, _app, home, _config = desktop_client
    bad_dir = home / ".claude" / "projects" / "bad"
    bad_dir.mkdir(parents=True)
    misnamed = bad_dir / "wrong-id.jsonl"
    misnamed.write_text(
        json.dumps(
            {
                "sessionId": "sid-shadow",
                "uuid": "u1",
                "type": "user",
                "timestamp": "2026-06-01T00:00:00Z",
                "message": {"role": "user", "content": "full body"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    os.utime(misnamed, ns=(1_700_000_100 * 1_000_000_000, 1_700_000_100 * 1_000_000_000))
    _write_claude_session(home, "cl-newer", "Newer", mtime_ns=1_700_000_200 * 1_000_000_000)
    _write_claude_session(home, "cl-older", "Older", mtime_ns=1_700_000_050 * 1_000_000_000)

    # history.jsonl has a NEWER timestamp for sid-shadow AND a truly body-less entry.
    (home / ".claude" / "history.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sessionId": "sid-shadow",
                        "display": "Shadow History Title",
                        "timestamp": 1_700_000_500,
                    }
                ),
                json.dumps(
                    {
                        "sessionId": "sid-hist-only",
                        "display": "Real History Only",
                        "timestamp": 1_700_000_010,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Single page: full transcript wins, never downgraded to metadata_only.
    single = client.get(f"{BASE}/sessions", params={"source": "claude", "limit": 50}).json()[
        "result"
    ]["sessions"]
    by_id = {r["source_id"]: r for r in single}
    assert by_id["sid-shadow"]["availability"] == "full"
    assert by_id["sid-hist-only"]["availability"] == "metadata_only"
    assert len(single) == 4

    # Paginated (limit=2): zero cross-page duplicates and sid-shadow stays full.
    paged: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        params: dict[str, Any] = {"source": "claude", "limit": 2}
        if cursor is not None:
            params["cursor"] = cursor
        res = client.get(f"{BASE}/sessions", params=params).json()["result"]
        paged.extend(res["sessions"])
        if not res["has_more"]:
            break
        cursor = res["next_cursor"]
    assert len(paged) == 4 and len({r["source_id"] for r in paged}) == 4
    assert next(r for r in paged if r["source_id"] == "sid-shadow")["availability"] == "full"

    # Also verify MINOR-2: when jobs/ ALSO has a copy of sid-shadow, resolve_sessions
    # still locates the misnamed project file as canonical and attaches job as alternate.
    job_tmp = home / ".claude" / "jobs" / "job-1" / "tmp"
    job_tmp.mkdir(parents=True)
    job_copy = job_tmp / "copy.jsonl"
    job_copy.write_bytes(misnamed.read_bytes())
    resolved = claude.ClaudeAdapter().resolve_sessions(["sid-shadow"], full_validation=True)
    assert len(resolved) == 1
    assert resolved[0].path == misnamed
    assert resolved[0].alternate_paths == [job_copy]


def test_long_omp_nested_subagent_cursor_stays_within_512_chars(desktop_client):
    client, _app, home, _config = desktop_client
    slug = "--" + "a" * 180 + "--"
    artifact = "subagent_" + "b" * 150
    base = home / ".omp" / "agent" / "sessions" / slug / artifact
    base.mkdir(parents=True)
    for idx in range(2):
        fname = f"2026-06-01_{'c' * 80}_{idx}.jsonl"
        p = base / fname
        p.write_text(
            json.dumps(
                {"type": "session", "id": f"long-{idx}", "timestamp": "2026-06-01T00:00:00Z"}
            )
            + "\n"
            + json.dumps({"type": "title", "title": f"Long {idx}", "source": "user"})
            + "\n",
            encoding="utf-8",
        )
        mtime = (1_700_000_000 + idx * 100) * 1_000_000_000
        os.utime(p, ns=(mtime, mtime))

    p1_resp = client.get(
        f"{BASE}/sessions", params={"source": "omp", "limit": 1, "include_subagents": "true"}
    )
    assert p1_resp.status_code == 200
    p1 = p1_resp.json()["result"]
    assert p1["has_more"] is True and isinstance(p1["next_cursor"], str)
    assert len(p1["next_cursor"]) <= 512
    assert slug not in p1["next_cursor"]

    p2_resp = client.get(
        f"{BASE}/sessions",
        params={
            "source": "omp",
            "limit": 1,
            "include_subagents": "true",
            "cursor": p1["next_cursor"],
        },
    )
    assert p2_resp.status_code == 200, p2_resp.text
    p2 = p2_resp.json()["result"]
    assert len(p2["sessions"]) == 1 and p2["has_more"] is False
    assert {p1["sessions"][0]["source_id"], p2["sessions"][0]["source_id"]} == {
        "long-0",
        "long-1",
    }


def test_codex_resolve_sessions_with_stale_id_skips_indexed_rollouts(isolated, monkeypatch):
    home, config = isolated
    sessions_dir = home / ".codex" / "sessions" / "2026" / "06" / "01"
    sessions_dir.mkdir(parents=True)
    db_rows: list[tuple[str, str, int, str]] = []
    for i in range(20):
        sid = f"codex-{i:02d}"
        rollout = sessions_dir / f"rollout-2026-{i:02d}.jsonl"
        # Deliberately omit session_meta on one indexed rollout to prove it is never
        # re-scanned as an unindexed file or allowed to falsely flip complete=False.
        if i == 5:
            rollout.write_text(json.dumps({"type": "turn_context", "payload": {}}) + "\n")
        else:
            rollout.write_text(json.dumps({"type": "session_meta", "payload": {"id": sid}}) + "\n")
        db_rows.append((sid, str(rollout), 1_700_000_000 + i * 10, f"Codex {i:02d}"))
    _write_codex_db(home, db_rows)

    calls: list[Path] = []
    real_read_id = codex._source_id_from_body

    def counted_read_id(path: Path) -> str:
        calls.append(path)
        return real_read_id(path)

    monkeypatch.setattr(codex, "_source_id_from_body", counted_read_id)
    adapter = codex.CodexAdapter(config)

    for full_val in (False, True):
        calls.clear()
        status = store.BrowseStatus()
        found = adapter.resolve_sessions(
            ["codex-00", "stale-deleted-id"], status=status, full_validation=full_val
        )
        assert [r.source_id for r in found] == ["codex-00"]
        assert status.complete is True
        assert calls == []


def test_antigravity_verify_cached_transcript_catches_dir_swap_and_live_append(
    isolated, monkeypatch
):
    home, _config = isolated
    uid = "cccccccc-0000-4000-8000-000000000001"
    transcript = _write_ag_session(home, uid, "Original", mtime_ns=1_700_000_000 * 1_000_000_000)
    stamp = antigravity._journal_state(transcript.stat())
    with store.open_source_directory(home, ".gemini", "antigravity", "brain") as brain:
        assert antigravity._verify_cached_transcript(brain, uid, stamp) is True
        uuid_dir = transcript.parents[2]
        moved = home / "moved-conv-dir"
        uuid_dir.rename(moved)
        uuid_dir.symlink_to(moved, target_is_directory=True)
        # MINOR-5: _verify_cached_transcript directly rejects a symlinked conversation dir.
        assert antigravity._verify_cached_transcript(brain, uid, stamp) is False

    # MINOR-1: concurrent append during small-file browse reports changed_during_read + incomplete.
    uid2 = "cccccccc-0000-4000-8000-000000000002"
    t2 = _write_ag_session(home, uid2, "Live", mtime_ns=1_700_000_000 * 1_000_000_000)
    real_parse = antigravity._parse_step_line

    def mutate_then_malformed(raw: bytes, line: int, seen: set[int]):
        with t2.open("ab") as out:
            out.write(b'{"partial":')
        raise antigravity.UnsupportedBody("antigravity_malformed_json: line 1")

    monkeypatch.setattr(antigravity, "_parse_step_line", mutate_then_malformed)
    status = store.BrowseStatus()
    with store.open_source_directory(home, ".gemini", "antigravity", "brain") as brain:
        sess, cacheable = antigravity._browse_session_from_file(
            brain, uid2, SourceSession("antigravity", f"app:{uid2}", t2), status
        )
    monkeypatch.setattr(antigravity, "_parse_step_line", real_parse)
    assert sess is not None
    assert sess.availability == "unsupported"
    assert sess.warnings == ["antigravity_transcript_changed_during_read"]
    assert status.complete is False
    assert cacheable is None


def test_shared_pi_omp_store_disambiguates_on_browse_page_and_resolve(isolated, monkeypatch):
    home, _config = isolated
    shared_agent = home / ".pi" / "agent"
    proj = shared_agent / "sessions" / "--shared--"
    proj.mkdir(parents=True)
    # Pi v3 header-first file
    pi_file = proj / "pi-v3.jsonl"
    pi_file.write_text(
        json.dumps(
            {
                "type": "session",
                "version": 3,
                "id": "shared-pi",
                "timestamp": "2026-06-01T00:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # omp title-slot-first file
    omp_file = proj / "omp-title.jsonl"
    omp_file.write_text(
        json.dumps({"type": "title", "title": "Shared OMP", "source": "user"})
        + "\n"
        + json.dumps(
            {
                "type": "session",
                "version": 3,
                "id": "shared-omp",
                "timestamp": "2026-06-01T00:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(shared_agent))
    pi_adapter = pi.PiAdapter()
    omp_adapter = omp.OmpAdapter()
    assert [s.source_id for s in pi_adapter.browse_page(limit=10).sessions] == ["shared-pi"]
    assert [s.source_id for s in omp_adapter.browse_page(limit=10).sessions] == ["shared-omp"]
    assert [s.source_id for s in pi_adapter.resolve_sessions(["shared-pi", "shared-omp"])] == [
        "shared-pi"
    ]
    assert [s.source_id for s in omp_adapter.resolve_sessions(["shared-pi", "shared-omp"])] == [
        "shared-omp"
    ]
