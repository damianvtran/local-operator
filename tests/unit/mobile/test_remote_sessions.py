"""Remote mobile reads preserve owner identity, schema and HTTP auth semantics."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from local_operator.harness.types import Message
from local_operator.mobile import remote_sessions as remote
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.network.types import MeshRefusal
from local_operator.resume import SessionRow
from local_operator.session.transcript import Transcript


def build_history(root: Path, session_id: str = "remote-chat", count: int = 12) -> list[str]:
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    ids: list[str] = []

    async def append() -> None:
        for index in range(count):
            message = Message.user(f"turn {index}")
            ids.append(message.id)
            await transcript.append_message(message)

    asyncio.run(append())
    return ids


def test_owner_history_uses_mobile_rows_and_pages_to_beginning(tmp_path: Path) -> None:
    ids = build_history(tmp_path)
    seen: list[str] = []
    before = None
    while True:
        page = remote.owner_read(
            tmp_path,
            "remote-chat",
            {
                "mobile_session_read": "history",
                "before_id": before,
                "limit": 3,
            },
        )
        assert page["mobile_session_read"] == 1
        assert all("payload" not in row and "text" in row for row in page["entries"])
        seen = [row["id"] for row in page["entries"]] + seen
        if not page["has_more"]:
            break
        before = page["entries"][0]["id"]
    assert seen == ids
    assert not (tmp_path / "runtime").exists()


def test_owner_history_forward_and_projection_are_cold(tmp_path: Path) -> None:
    ids = build_history(tmp_path)
    page = remote.owner_read(
        tmp_path,
        "remote-chat",
        {
            "mobile_session_read": "history",
            "after_id": ids[3],
            "limit": 3,
        },
    )
    assert [row["id"] for row in page["entries"]] == ids[4:7]
    result = remote.owner_read(tmp_path, "remote-chat", {"mobile_session_read": "projection"})
    assert result["projection"]["session_id"] == "remote-chat"
    assert result["projection"]["pid"] == 0


@pytest.mark.parametrize("session_id", ["../outside", ".", "", "/outside"])
def test_resolution_refuses_paths_before_mesh(tmp_path: Path, session_id: str) -> None:
    with pytest.raises(remote.RemoteSessionError) as caught:
        remote.resolve_owner(tmp_path, session_id)
    assert caught.value.status == 404


def test_http_remote_failure_is_not_phone_logout(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    def unavailable(*_args: Any) -> Any:
        raise remote.RemoteSessionError("remote_owner_unresolved")

    monkeypatch.setattr(remote, "resolve_owner", unavailable)
    client = TestClient(build_app(MobileDaemon(port=0, password="test-only")))
    assert client.get("/api/sessions/remote-chat/history").status_code == 401
    client.post("/login", data={"password": "test-only"})
    response = client.get("/api/sessions/remote-chat/history")
    assert response.status_code == 503
    assert response.json()["remote"] is True
    assert response.json()["code"] == "remote_owner_unresolved"


def test_http_remote_history_forwards_exact_cursors(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    row = SessionRow(id="remote-chat", mtime=0.0, name="synthetic", owner_device="peer-b")
    monkeypatch.setattr(remote, "resolve_owner", lambda *_args: row)
    calls: list[dict[str, Any]] = []

    def read(
        root: Path, owner: Any, purpose: str, *, receipt_source: Any, **fields: Any
    ) -> dict[str, Any]:
        assert root == tmp_path and owner is row and purpose == "history" and receipt_source is None
        calls.append(fields)
        return {
            "mobile_session_read": 1,
            "entries": [{"id": "entry", "text": "remote"}],
            "has_more": False,
        }

    monkeypatch.setattr(remote, "mesh_read", read)
    client = TestClient(build_app(MobileDaemon(port=0, password="test-only")))
    client.post("/login", data={"password": "test-only"})
    response = client.get("/api/sessions/remote-chat/history?after=previous&limit=3")
    assert response.status_code == 200
    assert response.json()["entries"][0]["text"] == "remote"
    assert calls == [{"before_id": None, "after_id": "previous", "limit": 3}]


_WARNING = "[session warning] MCP server 'fixture' is unavailable"
_MARKER = "session_mcp_unavailable"


def _older_owner_rows(marker: str = _MARKER) -> list[dict[str, Any]]:
    return [
        {"id": "incident", "kind": "notice", "custom_type": "session_incident", "text": _WARNING},
        {"id": "tool", "kind": "tool", "is_error": True, "text": _WARNING},
        {"id": "quoted", "kind": "user", "text": _WARNING},
        {
            "id": "legacy-typed",
            "kind": "notice",
            "details": {"custom_kind": marker},
            "text": _WARNING,
        },
        {"id": "typed", "kind": "notice", "custom_type": marker, "text": _WARNING},
        {"id": "answer", "kind": "assistant", "text": "real answer"},
    ]


@pytest.mark.parametrize("journal", [False, True])
@pytest.mark.parametrize("receipt_bound", [False, True])
@pytest.mark.parametrize("marker", [_MARKER, "job_result"])
def test_http_peer_history_crosses_hidden_pages_with_owner_auth(
    tmp_path, monkeypatch, journal, receipt_bound, marker
):
    from local_operator.network import relay, store
    from local_operator.notification_claims import (
        TEAM_NOT_ATTACHED_SOURCE_FIELD,
        TeamRestoreSource,
    )
    from local_operator.notifications import team_restore
    from local_operator.session.peer_rows import TeamRestorePull, TeamRestoreView

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    row = SessionRow(id="remote-chat", mtime=0.0, name="synthetic", owner_device="peer-b")
    path = f"/api/sessions/{row.id}/history"
    source = TeamRestoreSource(row.owner_device, "n_fixture", 1)
    view = TeamRestoreView(row, source, TeamRestorePull((row,), (), frozenset({row.owner_device})))
    if receipt_bound:
        path = "/api/notifications/n_abcdefghijklmnop/history"
        admitted = team_restore.TeamRestoreOpen(row.id, row.owner_device, view)
        monkeypatch.setattr(team_restore, "check_team_restore_item", lambda *a, **kw: admitted)
    else:
        monkeypatch.setattr(
            remote, "resolve_owner", lambda _root, sid: row if sid == row.id else None
        )
    record = object()
    monkeypatch.setattr(store, "find_own_relay", lambda _root: record)
    rows = _older_owner_rows(marker)
    calls = []
    fault = None

    def owner(rec, op, *, peer, session_id, mobile_session_read, before_id, limit, **fields):
        assert (rec, op, peer, session_id) == (
            record,
            "peer_session_history",
            row.owner_device,
            row.id,
        )
        assert mobile_session_read == (remote.JOURNAL_HISTORY if journal else "history")
        # A hidden-only reply must not downgrade the next hop to the ordinary
        # alias resolver or strip the exact issuer link from a receipt read.
        assert fields.get(TEAM_NOT_ATTACHED_SOURCE_FIELD) == (
            vars(source) if receipt_bound else None
        )
        assert not journal or "after_id" not in fields
        after_id = fields.get("after_id")
        calls.append((before_id, after_id))
        if before_id == "typed" and fault == "refused":
            return {"op": "error", "code": "forbidden"}
        if before_id == "typed" and fault == "echo":
            limited, more = [rows[-2]], True
        else:
            bound = before_id or after_id
            index = next((i for i, entry in enumerate(rows) if entry["id"] == bound), len(rows))
            window = rows[index + 1 :] if after_id else rows[:index]
            limited = window[:limit] if after_id else window[-limit:]
            more = len(window) > limit
        return {
            "op": "ack",
            "detail": {
                "mobile_session_read": 1,
                "session_id": row.id,
                "entries": limited,
                "has_more": more,
                **({"journal_v1": True} if journal else {}),
            },
        }

    monkeypatch.setattr(relay, "control_request", owner)
    app = build_app(MobileDaemon(port=0, password="test-only", dial_registrants=False))
    client = TestClient(app)
    params = {"journal": "1"} if journal else {}
    assert client.get(path, params=params).status_code == 401 and calls == []
    client.post("/login", data={"password": "test-only"})
    response = client.get(path, params=params)
    assert response.status_code == 200
    assert response.json()["entries"] == [rows[0], rows[1], rows[2], rows[-1]]
    assert response.json().get("journal_v1", False) is journal
    if receipt_bound:
        assert response.headers["Cache-Control"] == "no-store" and "ETag" not in response.headers

    calls.clear()
    before_answer = {**params, "before": "answer", "limit": 1}
    previous = client.get(path, params=before_answer)
    assert previous.status_code == 200
    assert previous.json()["entries"] == [rows[2]] and previous.json()["has_more"]
    assert calls == [("answer", None), ("typed", None), ("legacy-typed", None)]
    previous = client.get(path, params={**params, "before": "quoted", "limit": 2})
    assert previous.json()["entries"] == rows[:2] and not previous.json()["has_more"]

    if not journal:
        calls.clear()
        newer = client.get(path, params={"after": "quoted", "limit": 1})
        assert newer.status_code == 200 and newer.json()["entries"] == [rows[-1]]
        assert calls == [(None, "quoted"), (None, "legacy-typed"), (None, "typed")]

    for fault, status, code in (
        ("refused", 403, "remote_forbidden"),
        ("echo", 503, "remote_unreachable"),
    ):
        calls.clear()
        response = client.get(path, params=before_answer)
        assert response.status_code == status and response.json()["code"] == code
        assert calls == [("answer", None), ("typed", None)]

    if marker == "job_result":
        # Split the same execution immediately after a run of hidden notices.
        # Only the first notice opens the invocation, so both directions have
        # to cross an unstamped hidden row, with the same issuer checks above.
        fault = None
        rows[2] = {"id": "work1", "kind": "tool", "invocation_start": True}
        rows[3]["invocation_start"] = True
        rows[-1] = {"id": "work2", "kind": "tool"}
        whole = client.get(path, params=params).json()["entries"]
        assert whole[-1] == {**rows[-1], "invocation_start": True}
        tail = client.get(path, params={**params, "limit": 1}).json()
        assert tail["has_more"] and tail["entries"] == whole[-1:]
        older = client.get(path, params={**params, "before": "work2"}).json()
        assert older["entries"] + tail["entries"] == whole
        if not journal:
            newer = client.get(path, params={"after": "work1", "limit": 1}).json()
            assert newer["entries"] == whole[-1:]
        fault = "refused"
        assert client.get(path, params={**params, "limit": 1}).status_code == 403


@pytest.mark.asyncio
async def test_pin_only_peer_seed_recovers_answer_once(tmp_path, monkeypatch):
    row = SessionRow(id="remote-chat", mtime=0.0, name="synthetic", owner_device="peer-b")
    view = remote.RemoteView(tmp_path, row)
    opener = {"id": "open", "kind": "user", "text": "question"}
    answer = {"id": "answer", "kind": "assistant", "text": "answer"}
    reports = [{"id": f"job{i}", "kind": "notice", "custom_type": "job_result"} for i in range(2)]

    def read(root, owner, purpose, *, before_id, limit, **kwargs):
        assert root == tmp_path and owner is row and purpose == "history"
        assert before_id == "job0" and limit == 2
        return {"entries": [opener, answer], "has_more": False}

    monkeypatch.setattr(remote, "mesh_read", read)
    await view._publish_seed(
        {"transcript_head_pinned": True, "transcript": [opener, *reports]}, keepalive=False
    )
    assert view.frame is not None and view.frame["transcript"] == [opener, answer]
    assert not view.frame["transcript_head_pinned"] and not view.frame["transcript_has_older"]


@pytest.mark.asyncio
@pytest.mark.parametrize("asks", [[{"ask_id": "a-1"}], []])
async def test_a_peers_yes_to_signed_answers_is_not_passed_on(tmp_path, monkeypatch, asks):
    """The owner's ``ask_proof`` is about ITS phone. This relay carries no proof (and
    today no ask answer) to another device, so repeating "yes" would be false."""
    from types import SimpleNamespace

    from local_operator.network import projection

    row = SessionRow(id="remote-chat", mtime=0.0, name="synthetic", owner_device="peer-b")
    owned = {"transcript": [], "asks": asks, "ask_proof": {"counts": True, "reason": "ok"}}
    if not asks:
        del owned["ask_proof"]
    monkeypatch.setattr(remote, "mesh_read", lambda *_args: {"projection": owned})
    monkeypatch.setattr(
        projection,
        "remote_owner_for",
        lambda *_args, **_kwargs: SimpleNamespace(locate=lambda: (None, None)),
    )
    view = remote.RemoteView(tmp_path, row)
    await view.connect()
    assert view.frame is not None
    told = {"counts": False, "reason": "session_on_other_device"} if asks else None
    assert view.frame.get("ask_proof") == told


@pytest.mark.asyncio
@pytest.mark.parametrize("query", [b"", b"tail=20&delta=1&have="])
@pytest.mark.parametrize("marker", [_MARKER, "session_model_switch", "fork_boundary", "job_result"])
async def test_peer_sse_filters_older_owner_seed_and_updates(tmp_path, monkeypatch, query, marker):
    import json
    from types import SimpleNamespace

    from starlette.types import Message as ASGIMessage

    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
    from local_operator.network import projection

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    row = SessionRow(id="remote-chat", mtime=0.0, name="synthetic", owner_device="peer-b")
    monkeypatch.setattr(remote, "resolve_owner", lambda _root, sid: row if sid == row.id else None)
    rows = _older_owner_rows(marker)
    # Leave the old notice at the newest raw edge so filtering after tail
    # slicing would displace the answer in the opted-in viewport.
    prefix = [
        {"id": f"prompt-{i}", "kind": "user", "text": "retained older prompt " * 8}
        for i in range(20)
    ]
    seed = {
        "session_id": row.id,
        "pid": 0,
        "version": 1,
        "transcript": [*prefix, *rows[:4], rows[-1], rows[-2]],
    }
    pool = remote.RemoteViews()
    monkeypatch.setattr(remote, "RemoteViews", lambda: pool)
    monkeypatch.setattr(remote, "mesh_read", lambda *_args: {"projection": seed})
    monkeypatch.setattr(
        projection,
        "remote_owner_for",
        lambda *_args, **_kwargs: SimpleNamespace(locate=lambda: (None, None)),
    )
    app = build_app(MobileDaemon(port=0, password="test-only", dial_registrants=False))
    path = f"/api/sessions/{row.id}/events"
    events = []

    async def receive() -> ASGIMessage:
        await asyncio.Future()
        return {"type": "http.disconnect"}

    async def send(frame):
        if frame["type"] == "http.response.start":
            assert frame["status"] == 200
        elif frame.get("body"):
            kind, data = frame["body"].strip().split(b"\n")
            events.append((kind, json.loads(data.removeprefix(b"data: "))))
            if len(events) == 1:
                view = pool.views[(row.owner_device, row.id)]
                view.publish(
                    {
                        **seed,
                        "version": 2,
                        "transcript": [
                            *seed["transcript"],
                            {
                                "id": "new-answer",
                                "kind": "assistant",
                                "text": "more output",
                            },
                        ],
                    }
                )
            else:
                raise asyncio.CancelledError

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query,
        "headers": [(b"cookie", f"{COOKIE_NAME}={sign_cookie('test-only')}".encode())],
        "server": ("localhost", 80),
        "client": ("test", 1),
    }
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(app(scope, receive, send), timeout=5)
    assert not pool.views and len(events) == 2
    kind, first = events[0]
    assert kind == b"event: projection"
    visible_ids = [entry["id"] for entry in prefix] + ["incident", "tool", "quoted", "answer"]
    assert [entry["id"] for entry in first["transcript"]] == (
        visible_ids[-20:] if query else visible_ids
    )
    assert ("digest" in first) is bool(query)
    wire = json.dumps(events[1][1])
    assert "new-answer" in wire and marker not in wire and "legacy-typed" not in wire
    assert seed["transcript"][-1]["id"] == "typed"  # upstream dict was not mutated


@pytest.mark.parametrize("huge_answer", [False, True])
def test_recovered_seed_stays_inside_its_original_projection_budget(huge_answer):
    from local_operator.mobile.projection import (
        PROJECTION_FRAME_SOFT_CAP_BYTES,
        _frame_bytes,
    )

    cap = PROJECTION_FRAME_SOFT_CAP_BYTES
    opener = {"id": "open", "kind": "user", "text": "opener"}
    control = {"id": "err-control", "kind": "notice", "text": "keep"}
    frame = {
        "transcript": [opener, control],
        "transcript_head_pinned": True,
        "transcript_has_older": True,
        "pending": {"description": "p" * (cap // 4)},
    }
    answer = {
        "id": "answer",
        "kind": "assistant",
        "text": "a" * (cap if huge_answer else cap // 2),
    }
    page = {
        "entries": [opener, {"id": "dropped", "kind": "user", "text": "u" * (cap // 3)}, answer],
        "has_more": False,
    }
    out = remote._splice_seed_history(frame, page, pinned=True, limit=3)
    expected = (
        ["open", "dropped", "answer", "err-control"]
        if huge_answer
        else ["open", "answer", "err-control"]
    )
    assert [r["id"] for r in out["transcript"]] == expected
    assert out["transcript_has_older"] is out["transcript_head_pinned"] is not huge_answer
    assert (out["transcript"][-2].get("text_complete") is False) is huge_answer
    assert _frame_bytes(out) <= cap and out["pending"] == frame["pending"]
    assert frame["transcript"] == [opener, control]


@pytest.mark.asyncio
@pytest.mark.parametrize("release_existing_first", [False, True])
async def test_cancelled_shared_authorization_unwinds_tentative_reference(
    tmp_path: Path, monkeypatch: Any, release_existing_first: bool
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    row = SessionRow(id="remote-chat", mtime=0.0, name="synthetic", owner_device="peer-b")
    pool = remote.RemoteViews()
    view = remote.RemoteView(tmp_path, row)
    upstream = SimpleNamespace(connected=True, close=Mock())
    view.client = upstream
    view.frame = {"session_id": row.id, "transcript": []}
    existing: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)
    view.queues.add(existing)
    view.readers = 1
    pool.views[(row.owner_device, row.id)] = view
    checking = asyncio.Event()

    async def pending_read(function: Any, *args: Any) -> Any:
        assert function is remote.mesh_read
        assert args == (tmp_path, row, "projection")
        checking.set()
        await asyncio.Future()

    # Hold precisely the new authorization await, not a wall-clock approximation
    # or a real worker thread that would outlive cancellation of its awaiter.
    monkeypatch.setattr(remote.asyncio, "to_thread", pending_read)
    joining = asyncio.create_task(pool.acquire(tmp_path, row))
    try:
        await asyncio.wait_for(checking.wait(), 5)
        assert view.readers == 2 and len(view.queues) == 1
        if release_existing_first:
            pool.release(view, existing)
            assert view.readers == 1 and view.client is upstream
            upstream.close.assert_not_called()
    finally:
        joining.cancel()
        with pytest.raises(asyncio.CancelledError):
            await joining
    if not release_existing_first:
        assert view.readers == 1 and view.client is upstream
        assert view.queues == {existing}
        upstream.close.assert_not_called()
        pool.release(view, existing)
    assert not pool.views and not view.queues and view.readers == 0
    assert view.client is None
    upstream.close.assert_called_once()


def test_unknown_mobile_purpose_refuses_not_legacy_page(tmp_path: Path) -> None:
    build_history(tmp_path)
    with pytest.raises(MeshRefusal):
        remote.owner_read(tmp_path, "remote-chat", {"mobile_session_read": "arbitrary-path"})


@pytest.mark.parametrize(
    "fields",
    [
        {"index": True},
        {"offset": True},
        {"length": True},
        {"offset": -1},
        {"length": 2**100},
        {"index": -1},
        {"path": "/etc/passwd"},
        {"digest": "a" * 32},
        {"before_id": "history-and-media"},
        {"source_read": "metadata"},
    ],
)
def test_media_coordinates_and_mixed_authority_refuse(fields: dict[str, Any]) -> None:
    frame = {
        "mobile_session_read": "media",
        "entry_id": "retained",
        "index": 0,
        "kind": "video",
        "offset": 0,
        "length": 1,
        **fields,
    }
    with pytest.raises(MeshRefusal):
        remote.validate_read(frame)


def test_document_media_is_retained_and_explicitly_rooted(tmp_path: Path, monkeypatch: Any) -> None:
    import base64

    from local_operator.harness.types import DocumentContent
    from local_operator.session.media import session_media

    owner = tmp_path / "owner"
    other = tmp_path / "other"
    directory = owner / "sessions" / "docs"
    directory.mkdir(parents=True)
    raw = b"%PDF-retained synthetic document\n" * 200
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(owner))
    transcript = Transcript(directory)
    message = Message(
        role="user",
        content=[
            DocumentContent(
                data=base64.b64encode(raw).decode(),
                filename="proof.pdf",
                mime_type="application/pdf",
                path="/untrusted/original/path",
            )
        ],
    )
    asyncio.run(transcript.append_message(message))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(other))
    source = session_media(owner, "docs", message.id, 0, "file")
    assert source is not None and source.mime == "application/pdf"
    assert source.read(2, 31) == raw[2:33]
    assert session_media(other, "docs", message.id, 0, "file") is None
    history = remote.owner_read(owner, "docs", {"mobile_session_read": "history", "limit": 3})
    assert history["entries"][0]["files"] == [
        {"index": 0, "filename": "proof.pdf", "mime_type": "application/pdf", "bytes": len(raw)}
    ]
    from local_operator.mobile.projection import fold_messages_to_entries

    assert fold_messages_to_entries([message])[0].files == history["entries"][0]["files"]
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(owner))
    client = TestClient(build_app(MobileDaemon(port=0, password="test-only")))
    client.post("/login", data={"password": "test-only"})
    fetched = client.get(
        "/api/sessions/docs/attachment", params={"kind": "file", "entry": message.id}
    )
    assert fetched.status_code == 200 and fetched.content == raw
    assert fetched.headers["content-disposition"] == "attachment"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(other))
    result = remote.owner_read(
        owner,
        "docs",
        {
            "mobile_session_read": "media",
            "entry_id": message.id,
            "index": 0,
            "kind": "file",
            "offset": 0,
            "length": 10,
        },
    )
    assert base64.b64decode(result["data_b64"]) == raw[:10]
    with pytest.raises(MeshRefusal) as caught:
        remote.owner_read(
            owner,
            "docs",
            {
                "mobile_session_read": "media",
                "entry_id": message.id,
                "index": 0,
                "kind": "file",
                "offset": 0,
                "length": 10,
                "expected_media_id": "0" * 64,
            },
        )
    assert caught.value.code == "media_changed"
    asyncio.run(transcript.append_prune(message.id, "redacted"))
    assert session_media(owner, "docs", message.id, 0, "file") is None


def test_oversized_mobile_history_row_keeps_cursor_and_incomplete_fact(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from local_operator.network import relay

    directory = tmp_path / "sessions" / "large"
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    message = Message.user("large message " * 20_000)
    asyncio.run(transcript.append_message(message))
    monkeypatch.setattr(relay, "SESSION_HISTORY_REPLY_BUDGET_BYTES", 64 * 1024)
    page = remote.owner_read(tmp_path, "large", {"mobile_session_read": "history", "limit": 3})
    row = page["entries"][0]
    assert row["id"] == message.id
    assert row["text_complete"] is False and "payload" not in row
    assert relay.session_history_reply_bytes(None, page) <= relay.SESSION_HISTORY_REPLY_BUDGET_BYTES


def test_transport_trimmed_forward_pages_do_not_skip_newer_rows(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from local_operator.network import relay

    directory = tmp_path / "sessions" / "forward"
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    messages = [Message.user(str(index) + "x" * 20_000) for index in range(6)]

    async def append() -> None:
        for message in messages:
            await transcript.append_message(message)

    asyncio.run(append())
    monkeypatch.setattr(relay, "SESSION_HISTORY_REPLY_BUDGET_BYTES", 64 * 1024)
    after = messages[0].id
    seen: list[str] = []
    while True:
        page = remote.owner_read(
            tmp_path, "forward", {"mobile_session_read": "history", "after_id": after, "limit": 6}
        )
        seen.extend(row["id"] for row in page["entries"])
        assert (
            relay.session_history_reply_bytes(None, page)
            <= relay.SESSION_HISTORY_REPLY_BUDGET_BYTES
        )
        if not page["has_more"]:
            break
        after = page["entries"][-1]["id"]
    assert seen == [message.id for message in messages[1:]]


def test_unknown_block_mime_uses_retained_sidecar_without_whole_body_read(tmp_path: Path) -> None:
    from local_operator.harness.types import AttachmentContent
    from local_operator.session.attachments import AttachmentStore
    from local_operator.session.media import session_media

    store = AttachmentStore(tmp_path / "attachments")
    ref = store.put_bytes(b"synthetic-webm-content", "video/webm")
    assert ref is not None
    directory = tmp_path / "sessions" / "mime"
    directory.mkdir(parents=True)
    transcript = Transcript(directory)
    message = Message(
        role="tool",
        tool_call_id="webm",
        content=[AttachmentContent(kind="video", attachment=ref.digest)],
    )
    asyncio.run(transcript.append_message(message))
    source = session_media(tmp_path, "mime", message.id, 0, "video")
    assert source is not None and source.mime == "video/webm"
    assert source.read(0, 9) == b"synthetic"
    assert store.mime_type_for("../not-a-digest") is None


def test_range_numbers_are_bounded_by_representation_not_integer_parser() -> None:
    from local_operator.mobile.daemon import _range_window

    enormous = "9" * 5000
    assert _range_window(f"bytes={enormous}-", 17) == "unsatisfiable"
    assert _range_window(f"bytes=-{enormous}", 17) == (0, 16)
    assert _range_window(f"bytes=2-{enormous}", 17) == (2, 16)
    assert _range_window("bytes=" + "0" * 5000 + "2-9", 17) == (2, 9)


def test_remote_capability_and_unsupported_actions_are_explicit(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    row = SessionRow(id="remote-chat", mtime=0.0, name="synthetic", owner_device="peer-b")
    monkeypatch.setattr(remote, "resolve_owner", lambda *_args: row)
    client = TestClient(build_app(MobileDaemon(port=0, password="test-only")))
    client.post("/login", data={"password": "test-only"})
    response = client.get("/api/sessions")
    assert response.status_code == 200
    capability = response.json()["capabilities"]["remote_sessions"]
    assert capability == {
        "available": True,
        "version": 1,
        "view": True,
        "history": True,
        "supported_command_ops": ["prompt", "steer"],
        "media": True,
        "supported_media_kinds": ["image", "video", "file"],
        "file_sources": ["retained_document"],
        "document_upload": False,
        "audio_upload": False,
        "skill_invocation": False,
        # Remote Highlight bytes (document/file/sound) on the local URLs; per-owner
        # support is negotiated on the mesh and refused as remote_unsupported.
        "supplements": True,
        "supplement_kinds": ["document", "file", "sound"],
    }
    for body in [
        {"op": "abort"},
        {"op": "prompt", "files": [{"path": "/must-not-be-read"}]},
        {"op": "prompt", "audio": [{"data": "must-not-be-dropped"}]},
        {"op": "prompt", "expand_skills": True},
    ]:
        refused = client.post("/api/sessions/remote-chat/command", json=body)
        assert refused.status_code == 409
        assert refused.json()["code"] == "remote_unsupported" and refused.json()["remote"] is True
    assert not (tmp_path / "sessions" / "remote-chat").exists()


def test_remote_command_drops_the_prompt_wake_opt_in(tmp_path: Path, monkeypatch: Any) -> None:
    """``accept_waking`` is a phone-to-THIS-relay transport flag (agent review
    round 2, R2-3): the remote branch drops it like the local path does, so the
    owner's admission never receives a key it does not define."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    row = SessionRow(id="remote-chat", mtime=0.0, name="synthetic", owner_device="peer-b")
    monkeypatch.setattr(remote, "resolve_owner", lambda *_args: row)
    seen: list[dict[str, Any]] = []

    async def admit(_root: Path, _row: SessionRow, op: str, body: dict[str, Any]) -> dict[str, Any]:
        seen.append({"op": op, **body})
        return {"ok": True, "detail": "admitted"}

    # Patched BEFORE ``build_app``, which binds the name when it builds routes.
    monkeypatch.setattr(remote, "admit_command", admit)
    client = TestClient(build_app(MobileDaemon(port=0, password="test-only")))
    client.post("/login", data={"password": "test-only"})
    response = client.post(
        "/api/sessions/remote-chat/command",
        json={
            "op": "prompt",
            "command_id": "12345678-1234-4678-9234-567812345678",
            "text": "hello",
            "accept_waking": True,
        },
    )
    assert response.status_code == 200, response.text
    assert len(seen) == 1
    assert seen[0]["op"] == "prompt" and seen[0]["text"] == "hello"
    assert "accept_waking" not in seen[0]
