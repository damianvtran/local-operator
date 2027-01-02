"""``GET .../checkpoints`` without a bridge, and the ``/events`` paint hold.

CORE-PROFILE L1 + L2 (project ``conversation-first-paint``, 2026-10-25):

* L1: the manifest route used to enter ``DesktopSessions.session``, which builds
  the whole cold facade (``AttachedSession.cold``) and holds the bridge lock, for
  an answer the index module gives by itself. These cells pin that it no longer
  does, and that every answer the door used to give -- the manifest bytes, the
  404s, the draft's empty manifest, the peer's ``unsupported``, the latch's
  503 -- is still given.
* L2: ``/events`` holds the session's paint hold until its snapshot frame is
  written, so a cold unpayable index scan starts after the first frame. These
  cells pin that the hold is released on every exit path (a disconnect before
  the snapshot included), so the scan starts promptly and never at the ceiling.

Everything runs under the test's own ``tmp_path`` root with synthetic ids.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.resume import SessionRow
from local_operator.server import retire
from local_operator.server.models.desktop_sessions import CheckpointManifest
from local_operator.server.routes import desktop_sessions
from local_operator.server.utils import desktop_sessions as module
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.session import open_trace
from local_operator.session import transcript_index as ti
from local_operator.session.attached import AttachedSession

TOKEN = "synthetic-checkpoints-token"
SID = "abcabc000001"
PEER_SID = "e" * 12


@pytest_asyncio.fixture
async def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    ti._reset_for_tests()
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.serve_retiring = False
    app.state.desktop_sessions = DesktopSessions(
        tmp_path,
        retiring=lambda: bool(getattr(app.state, retire.RETIRING_STATE_ATTR, False)),
    )
    app.include_router(desktop_sessions.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, app, tmp_path
    await app.state.desktop_sessions.close()
    ti._reset_for_tests()


def _write_session(root: Path, *, big: bool = False) -> None:
    """A canonical session: marker plus one completed run, in the journal's row shape."""
    session = root / "sessions" / SID
    session.mkdir(parents=True, exist_ok=True)
    (session / "desktop.json").write_text(json.dumps({"version": 1, "cwd": str(root)}))
    token = "t1"
    conv = f"session/{SID}"
    rows: list[dict[str, Any]] = [
        {
            "id": "s1",
            "ts": 1.0,
            "type": "custom",
            "payload": {
                "custom_type": "attention_started",
                "data": {"conversation_id": conv, "token": token},
            },
        },
        {
            "id": "u1",
            "ts": 1.1,
            "type": "message",
            "payload": {"kind": "message", "role": "user", "content": [{"text": "hi"}]},
        },
        {
            "id": "a1",
            "ts": 1.2,
            "type": "message",
            "payload": {
                "kind": "message",
                "role": "assistant",
                "content": [{"text": "x" * (6 << 20) if big else "hello"}],
            },
        },
        {
            "id": "m1",
            "ts": 1.3,
            "type": "custom",
            "payload": {
                "custom_type": "completion_attention",
                "data": {
                    "conversation_id": conv,
                    "token": token,
                    "anchor": "a1",
                    "kind": "complete",
                },
            },
        },
    ]
    with (session / "transcript.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def _count_cold(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    real = AttachedSession.cold.__func__  # type: ignore[attr-defined]

    async def counting(cls, *args: Any, **kwargs: Any) -> Any:
        calls.append("cold")
        return await real(cls, *args, **kwargs)

    monkeypatch.setattr(AttachedSession, "cold", classmethod(counting))
    return calls


async def _ready(client: AsyncClient, sid: str = SID) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + 30
    while True:
        response = await client.get(f"/v1/desktop/sessions/{sid}/checkpoints")
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        if result["index"]["state"] == "ready":
            return response.json()
        assert asyncio.get_running_loop().time() < deadline, result
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_the_manifest_builds_no_facade_and_takes_no_bridge(api, monkeypatch) -> None:
    """Acceptance: cold ``/checkpoints`` alone calls ``AttachedSession.cold`` 0 times."""
    client, app, root = api
    _write_session(root)
    cold = _count_cold(monkeypatch)
    body = await _ready(client)
    assert cold == [], "the manifest route built the cold facade"
    assert app.state.desktop_sessions.bridges == {}, "the manifest route built a bridge"
    assert [c["id"] for c in body["result"]["checkpoints"]] == ["u1", "a1"]


@pytest.mark.asyncio
async def test_the_answer_is_byte_identical_to_the_bridge_path(api) -> None:
    """Same bytes as the door + ``bridge.checkpoints()`` gave, for the same session."""
    client, app, root = api
    _write_session(root)
    body = await _ready(client)
    pool: DesktopSessions = app.state.desktop_sessions
    async with pool.session(SID, read=True, allow_draft=True) as bridge:
        via_bridge = await bridge.checkpoints()
    # Through the route's own response model, which is what the door path's
    # answer was serialised by on the wire.
    expected = CheckpointManifest.model_validate(via_bridge).model_dump(mode="json")
    assert body["result"] == expected
    # And with a RESIDENT bridge the bridge-free route still answers the same.
    async with pool.session(SID, read=True, allow_draft=True):
        again = await client.get(f"/v1/desktop/sessions/{SID}/checkpoints")
    assert again.json() == body


@pytest.mark.asyncio
async def test_unknown_and_malformed_ids_are_the_shared_404(api) -> None:
    client, _app, _root = api
    for bad in ("0123456789AB", "ffffffff9999"):
        response = await client.get(f"/v1/desktop/sessions/{bad}/checkpoints")
        assert response.status_code == 404, response.text


@pytest.mark.asyncio
async def test_a_draft_answers_the_empty_ready_manifest(api) -> None:
    client, app, root = api
    pool: DesktopSessions = app.state.desktop_sessions
    draft_id = await pool.mint_draft(str(root))
    response = await client.get(f"/v1/desktop/sessions/{draft_id}/checkpoints")
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["index"]["state"] == "ready" and result["checkpoints"] == []
    assert pool.bridges == {}


@pytest.mark.asyncio
async def test_a_peer_row_still_answers_unsupported(api, monkeypatch) -> None:
    """Invariant: a peer conversation is ``unsupported``, cold or resident."""
    from local_operator.session import remote_open

    client, _app, _root = api
    row = SessionRow(
        id=PEER_SID,
        mtime=1789400000.0,
        name="peer chat",
        live_state="idle",
        locality="remote",
        owner_device="d_" + "7" * 32,
        owner_device_name="build-box",
        reachable=True,
        unreachable_reason="",
    )
    asked: list[str] = []

    def fake(session_id: str, root: Any = None) -> tuple[SessionRow | None, tuple[Any, ...]]:
        asked.append(session_id)
        return (row if session_id == PEER_SID else None), ()

    monkeypatch.setattr(remote_open, "remote_row_and_silence", fake)
    response = await client.get(f"/v1/desktop/sessions/{PEER_SID}/checkpoints")
    assert response.status_code == 200, response.text
    # The exact bytes the bridge's peer branch produced through the route model.
    assert response.json()["result"] == {
        "session_id": PEER_SID,
        "index": {"state": "unsupported", "built_at": None},
        "checkpoints": [],
    }
    assert asked == [PEER_SID]


@pytest.mark.asyncio
async def test_a_retiring_daemon_still_refuses(api, monkeypatch) -> None:
    """Invariant: the latch refuses a known id; an unknown id stays the 404."""
    client, app, root = api
    _write_session(root)
    cold = _count_cold(monkeypatch)
    app.state.serve_retiring = True
    response = await client.get(f"/v1/desktop/sessions/{SID}/checkpoints")
    assert response.status_code == 503, response.text
    assert response.json()["detail"]["code"] == "daemon-retiring"
    unknown = await client.get("/v1/desktop/sessions/ffffffff9999/checkpoints")
    assert unknown.status_code == 404
    assert cold == []


@pytest.mark.asyncio
async def test_events_does_not_wait_on_the_manifest(api, monkeypatch) -> None:
    """The parallel burst: a manifest read in flight holds no bridge lock, so the
    snapshot path can take the lock while the manifest is still running."""
    client, app, root = api
    _write_session(root)
    gate = asyncio.Event()
    entered = asyncio.Event()
    real_view = ti.checkpoints_view

    async def slow_view(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        await gate.wait()
        return await real_view(*args, **kwargs)

    monkeypatch.setattr(module.transcript_index, "checkpoints_view", slow_view)
    manifest = asyncio.create_task(client.get(f"/v1/desktop/sessions/{SID}/checkpoints"))
    await asyncio.wait_for(entered.wait(), 10)
    pool: DesktopSessions = app.state.desktop_sessions
    # The door the /events route takes: it must not queue behind the manifest.
    async with asyncio.timeout(10):
        async with pool.session(SID, read=True, allow_draft=True) as bridge:
            assert not bridge.lock.locked()
    gate.set()
    response = await manifest
    assert response.status_code == 200, response.text


@pytest.mark.asyncio
async def test_a_client_gone_before_the_snapshot_releases_the_hold(api, monkeypatch) -> None:
    """Every exit releases the paint hold: an open whose body is never consumed
    (the client left between headers and snapshot) still lets the deferred scan
    start promptly -- far inside the ceiling, which is raised here to prove it."""
    client, app, root = api
    _write_session(root, big=True)
    monkeypatch.setattr(ti, "_PAINT_HOLD_CEILING_S", 60.0)

    async def no_frames(*_args: Any, **_kwargs: Any):
        if False:  # pragma: no cover - keeps this an async generator
            yield {}
        raise asyncio.CancelledError  # the client disconnected mid-open

    monkeypatch.setattr(module.DesktopSessionBridge, "events", no_frames)
    with pytest.raises(BaseException):
        await client.get(f"/v1/desktop/sessions/{SID}/events")
    assert ti._PAINT_HOLDS == {}, "a disconnected open leaked its paint hold"
    task, _ = ti.start_refresh(root, SID)
    assert not ti.refresh_deferred(root, SID)
    assert await asyncio.wait_for(task, 30) is not None


@pytest.mark.asyncio
async def test_a_failed_open_releases_the_hold(api) -> None:
    """An acquire refusal (unknown id) is an exit too."""
    client, _app, _root = api
    response = await client.get("/v1/desktop/sessions/ffffffff9999/events")
    assert response.status_code == 404
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_the_snapshot_frame_releases_the_hold_before_the_stream_ends(
    api, monkeypatch
) -> None:
    """The release point is the snapshot frame, not stream teardown: while the
    stream is still open after its snapshot, a held scan is already running."""
    client, app, root = api
    _write_session(root, big=True)
    after_snapshot = asyncio.Event()
    finish = asyncio.Event()
    seen: dict[str, Any] = {}

    async def frames(self, *_args: Any, **_kwargs: Any):
        task, _ = ti.start_refresh(self.root, self.session_id)
        seen["deferred_before"] = ti.refresh_deferred(self.root, self.session_id)
        seen["task"] = task
        yield {"type": "open", "session_id": self.session_id, "payload": {}}
        yield {"type": "snapshot", "session_id": self.session_id, "payload": {}}
        # The route releases the hold right after it serialises the snapshot;
        # the next resumption of this generator happens after that.
        seen["holds_after"] = dict(ti._PAINT_HOLDS)
        after_snapshot.set()
        await finish.wait()

    monkeypatch.setattr(module.DesktopSessionBridge, "events", frames)

    async def consume() -> None:
        async with client.stream("GET", f"/v1/desktop/sessions/{SID}/events") as response:
            async for _line in response.aiter_lines():
                if after_snapshot.is_set():
                    break

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(after_snapshot.wait(), 30)
    assert seen["deferred_before"] is True
    assert seen["holds_after"] == {}, "the hold outlived the snapshot frame"
    assert await asyncio.wait_for(seen["task"], 30) is not None
    finish.set()
    consumer.cancel()
    with pytest.raises((asyncio.CancelledError, Exception)):
        await consumer
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_cancellation_at_response_start_releases_before_generator_entry(api, monkeypatch):
    """ASGI can cancel the headers send before the generator ever starts.

    This drives the app's real HTTP request scope and aborts the response-start
    send, rather than pretending an unentered generator's finally will run.
    """
    _client, app, root = api
    _write_session(root, big=True)
    entered: list[str] = []
    real_snapshot = module.DesktopSessionBridge.snapshot

    async def snapshot(self, **kwargs):
        entered.append(self.session_id)
        return await real_snapshot(self, **kwargs)

    monkeypatch.setattr(module.DesktopSessionBridge, "snapshot", snapshot)

    async def receive():
        await asyncio.Event().wait()

    async def send(message):
        if message["type"] == "http.response.start":
            raise asyncio.CancelledError

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": f"/v1/desktop/sessions/{SID}/events",
        "query_string": b"",
        "headers": [(b"authorization", f"Bearer {TOKEN}".encode())],
        "server": ("localhost", 80),
        "client": ("127.0.0.1", 1234),
    }
    with pytest.raises(asyncio.CancelledError):
        await app(scope, receive, send)
    assert entered == [], "the test cancelled after, not before, generator entry"
    assert ti._PAINT_HOLDS == {}
    task, _ = ti.start_refresh(root, SID)
    assert not ti.refresh_deferred(root, SID)
    assert await asyncio.wait_for(task, 30) is not None


@pytest.mark.asyncio
async def test_snapshot_exception_releases_its_deferred_scan(api, monkeypatch):
    """A real /events request whose snapshot raises still releases promptly."""
    client, _app, root = api
    _write_session(root, big=True)
    monkeypatch.setattr(ti, "_PAINT_HOLD_CEILING_S", 60.0)
    tasks = []

    async def broken_snapshot(self, **kwargs):
        task, _ = ti.start_refresh(self.root, self.session_id)
        tasks.append(task)
        assert ti.refresh_deferred(self.root, self.session_id)
        raise RuntimeError("synthetic snapshot failure")

    monkeypatch.setattr(module.DesktopSessionBridge, "snapshot", broken_snapshot)
    with pytest.raises(RuntimeError, match="synthetic snapshot failure"):
        await client.get(f"/v1/desktop/sessions/{SID}/events")
    assert ti._PAINT_HOLDS == {}
    assert await asyncio.wait_for(tasks[0], 30) is not None


@pytest.mark.asyncio
async def test_two_http_opens_cancelled_mid_snapshot_release_only_their_own_hold(api, monkeypatch):
    """Two HTTP opens share one deferred scan; cancelling one cannot release
    the other's hold. Cancelling the second starts the scan before the ceiling.
    """
    client, _app, root = api
    _write_session(root, big=True)
    monkeypatch.setattr(ti, "_PAINT_HOLD_CEILING_S", 60.0)
    both_entered = asyncio.Event()
    tasks = []

    async def blocked_snapshot(self, **kwargs):
        task, _ = ti.start_refresh(self.root, self.session_id)
        tasks.append(task)
        if len(tasks) == 2:
            both_entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(module.DesktopSessionBridge, "snapshot", blocked_snapshot)
    opens = [
        asyncio.create_task(client.get(f"/v1/desktop/sessions/{SID}/events")) for _ in range(2)
    ]
    try:
        await asyncio.wait_for(both_entered.wait(), 30)
        assert tasks[0] is tasks[1], "concurrent opens started two index scans"
        opens[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await opens[0]
        assert ti._PAINT_HOLDS[ti._key(root, SID)] == 1
        assert ti.refresh_deferred(root, SID) and not tasks[0].done()
        opens[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await opens[1]
        assert ti._PAINT_HOLDS == {}
        assert await asyncio.wait_for(tasks[0], 30) is not None
    finally:
        for request in opens:
            if not request.done():
                request.cancel()
        await asyncio.gather(*opens, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_markerless_journal_never_reconstructs_the_unused_cwd(api, monkeypatch):
    """The gate8 case: no desktop.json means the ordinary door derives cwd by
    scanning frontend checkpoints. A manifest uses no cwd, so that pass is forbidden.
    """
    client, app, root = api
    _write_session(root)
    (root / "sessions" / SID / "desktop.json").unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("the manifest reconstructed cwd from a journal checkpoint")

    monkeypatch.setattr(module, "read_latest_custom", forbidden)
    cold = _count_cold(monkeypatch)
    body = await _ready(client)
    assert body["result"]["index"]["state"] == "ready"
    assert cold == [] and app.state.desktop_sessions.bridges == {}


# ---------------------------------------------------------------------------
# R1: the early paint hold, taken before the middleware stack
# ---------------------------------------------------------------------------
#
# The route's own hold starts only after every ``BaseHTTPMiddleware`` layer has
# run, which under load was 215-245 ms of GIL hand-offs against other
# conversations' background scans. These cells drive the early hold through a
# stand-in middleware stack (one ``BaseHTTPMiddleware`` layer, the kind the real
# app stacks five of) and pin: it is live before that stack, it is handed to the
# route's hold under the SAME key, both drop at the snapshot, every other exit
# releases it, and an unauthenticated request never takes it at all.

from starlette.middleware.base import BaseHTTPMiddleware  # noqa: E402

from local_operator.server import early_paint_hold  # noqa: E402

OPEN = f"/v1/desktop/sessions/{SID}/events?open_frame=1"
OLDER = f"/v1/desktop/sessions/{SID}/history?before_id=a1&condensed=1&journal_order=1"


@pytest_asyncio.fixture
async def early(api, monkeypatch: pytest.MonkeyPatch):
    """``api`` with the early hold outermost and one recording layer inside it."""
    client, app, root = api
    seen: dict[str, Any] = {"inner": []}

    async def inner(request, call_next):
        seen["inner"].append(dict(ti._PAINT_HOLDS))
        hook = seen.get("hook")
        if hook is not None:
            await hook()
        return await call_next(request)

    app.add_middleware(BaseHTTPMiddleware, dispatch=inner)
    app.add_middleware(early_paint_hold.EarlyPaintHoldMiddleware)
    yield client, app, root, seen


@pytest.mark.asyncio
async def test_the_real_app_takes_the_early_hold_outermost() -> None:
    """Mutant: registered anywhere but last -> some layer runs before the hold."""
    from local_operator.server.app import app as real_app

    assert real_app.user_middleware[0].cls is early_paint_hold.EarlyPaintHoldMiddleware


@pytest.mark.asyncio
async def test_the_early_hold_is_live_before_the_stack_and_handed_to_the_route(
    early, monkeypatch
) -> None:
    """The handoff counts: early (1) under the route's own key, then early +
    route (2) at the first frame, then nothing once the snapshot is written --
    the hold never outlives the snapshot, so this session's deferred scan starts
    exactly when it did before."""
    client, app, root, seen = early
    _write_session(root, big=True)
    key = ti._key(app.state.desktop_sessions.root, SID)
    after_snapshot = asyncio.Event()
    finish = asyncio.Event()

    async def frames(self, *_args: Any, **_kwargs: Any):
        seen["at_route"] = dict(ti._PAINT_HOLDS)
        task, _ = ti.start_refresh(self.root, self.session_id)
        seen["task"] = task
        yield {"type": "open", "session_id": self.session_id, "payload": {}}
        yield {"type": "snapshot", "session_id": self.session_id, "payload": {}}
        seen["after"] = dict(ti._PAINT_HOLDS)
        after_snapshot.set()
        await finish.wait()

    monkeypatch.setattr(module.DesktopSessionBridge, "events", frames)
    real_hand_off = early_paint_hold.hand_off
    handoffs: list[tuple[dict[Any, int], dict[Any, int]]] = []

    def spy(scope: Any) -> None:
        before = dict(ti._PAINT_HOLDS)
        real_hand_off(scope)
        handoffs.append((before, dict(ti._PAINT_HOLDS)))

    monkeypatch.setattr(early_paint_hold, "hand_off", spy)

    async def consume() -> None:
        async with client.stream("GET", OPEN) as response:
            async for _line in response.aiter_lines():
                if after_snapshot.is_set():
                    break

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(after_snapshot.wait(), 30)
    assert seen["inner"] == [{key: 1}], "the hold was not live before the middleware stack"
    assert handoffs == [({key: 2}, {key: 1})], "the handoff did not go 1 -> 2 -> 1 on one key"
    assert seen["at_route"] == {key: 1}
    assert seen["after"] == {}, "the early hold outlived the snapshot frame"
    assert await asyncio.wait_for(seen["task"], 30) is not None
    finish.set()
    consumer.cancel()
    with pytest.raises((asyncio.CancelledError, Exception)):
        await consumer
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_an_unauthorized_open_never_takes_the_early_hold(early) -> None:
    """A wrong bearer is refused by the route's 401 and must not have held
    anything on the way there: otherwise any local process could stall indexing
    by flooding opens. Mutant: no bearer gate -> the inner layer sees a hold."""
    client, _app, root, seen = early
    _write_session(root)
    response = await client.get(OPEN, headers={"Authorization": "Bearer wrong"})
    assert response.status_code == 401
    assert seen["inner"] == [{}]
    response = await client.get(OPEN, headers={"Authorization": ""})
    assert response.status_code == 401
    assert seen["inner"] == [{}, {}]
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_an_unknown_session_releases_the_early_hold(early) -> None:
    """Authenticated but unknown: the hold lives one request, then is gone."""
    client, _app, _root, seen = early
    response = await client.get("/v1/desktop/sessions/ffffffff9999/events?open_frame=1")
    assert response.status_code == 404
    assert len(seen["inner"]) == 1 and sum(seen["inner"][0].values()) == 1
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_a_client_gone_before_the_route_releases_the_early_hold(early) -> None:
    """Disconnect while still inside the middleware stack: the route never runs,
    so nothing but the early layer's own ``finally`` can release."""
    client, _app, root, seen = early
    _write_session(root)

    async def gone() -> None:
        raise asyncio.CancelledError

    seen["hook"] = gone
    with pytest.raises(BaseException):
        await client.get(OPEN)
    assert seen["inner"] and sum(seen["inner"][0].values()) == 1
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_an_exception_in_the_stack_releases_the_early_hold(early) -> None:
    client, _app, root, seen = early
    _write_session(root)

    async def boom() -> None:
        raise RuntimeError("synthetic middleware failure")

    seen["hook"] = boom
    with pytest.raises(RuntimeError, match="synthetic middleware failure"):
        await client.get(OPEN)
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_condensed_backscroll_yields_the_scan_not_the_page(early) -> None:
    """A cold page can stream before the expensive index is ready, even when
    the previous snapshot's refresh starts as the page enters the stack."""
    client, _app, root, seen = early
    _write_session(root, big=True)

    async def start_scan() -> None:
        seen["scan"], _ = ti.start_refresh(root, SID)
        seen["deferred"] = ti.refresh_deferred(root, SID)

    seen["hook"] = start_scan
    response = await client.get(OLDER)
    assert await asyncio.wait_for(seen["scan"], 30) is not None
    assert seen["deferred"] and seen["inner"] == [{ti._key(root, SID): 1}]
    assert ti._PAINT_HOLDS == {}
    assert response.status_code == 200
    page = response.json()["result"]
    assert page["condensed_state"] == "streaming" and not page["cursor_missing"]
    assert [row["id"] for row in page["entries"]] == ["u1"]


@pytest.mark.asyncio
async def test_cancelled_backscroll_releases_only_its_own_hold(early) -> None:
    client, app, root, seen = early
    _write_session(root)
    entered = asyncio.Event()

    async def park() -> None:
        entered.set()
        await asyncio.Future()

    seen["hook"] = park
    release_open = ti.hold_paint(root, SID)
    page = asyncio.create_task(client.get(OLDER))
    try:
        await asyncio.wait_for(entered.wait(), 30)
        assert seen["inner"] == [{ti._key(root, SID): 2}]
        # The pause is for background scans, not the session admission gate.
        assert app.state.desktop_sessions._interactive_opens == 0
    finally:
        page.cancel()
        await asyncio.gather(page, return_exceptions=True)
        remaining = dict(ti._PAINT_HOLDS)
        release_open()
    assert page.cancelled() and remaining == {ti._key(root, SID): 1}
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_non_paint_and_unauthorized_pages_never_defer_a_scan(early) -> None:
    client, _app, root, seen = early
    _write_session(root)
    await client.get(f"/v1/desktop/sessions/{SID}/checkpoints?open_frame=1")
    await client.get(f"/v1/desktop/sessions/{SID}/history?condensed=1")
    await client.get(f"/v1/desktop/sessions/{SID}/history?before_id=a1")
    assert (await client.get(OLDER, headers={"Authorization": ""})).status_code == 401
    assert seen["inner"] == [{}, {}, {}, {}]
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_a_settings_pick_makes_scans_yield_until_its_response(early) -> None:
    """The first pick after opening a conversation must not fight its index scan
    for the GIL. An unauthenticated pick, and any other POST, hold nothing."""
    client, _app, root, seen = early
    _write_session(root, big=True)
    pick = f"/v1/desktop/sessions/{SID}/settings-intents"
    body = {"request_id": "0" * 32, "kind": "model", "value": "nobody/nothing"}

    async def start_scan() -> None:
        seen["yielding"] = ti._young_hold_besides(None)
        seen["scan"], _ = ti.start_refresh(root, SID)
        seen["deferred"] = ti.refresh_deferred(root, SID)

    seen["hook"] = start_scan
    await client.post(pick, json=body)
    assert seen["yielding"] and not seen["deferred"]
    assert seen["inner"] == [{ti._key(root, f"pick:{SID}"): 1}]
    assert ti._PAINT_HOLDS == {}
    assert await asyncio.wait_for(seen["scan"], 30) is not None

    seen["hook"] = None
    await client.post(pick, json=body, headers={"Authorization": ""})
    await client.post(f"/v1/desktop/sessions/{SID}/messages", json={})
    assert seen["inner"][1:] == [{}, {}]
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["one stuck pick", "picks that never stop"])
async def test_a_scan_finishes_however_long_picks_go_on(
    api, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """The pause is a budget per scan, not a wait for the picks to end."""
    _client, _app, root = api
    _write_session(root, big=True)
    monkeypatch.setattr(ti, "_YIELD_BUDGET_S", 0.05)
    slept: list[float] = []
    real = ti._yield_to_other_opens

    def counted(*args: Any) -> Any:
        pause = real(*args)

        def timed() -> None:
            began = ti.time.monotonic()
            pause()
            slept.append(ti.time.monotonic() - began)

        return timed

    monkeypatch.setattr(ti, "_yield_to_other_opens", counted)
    holds = [ti.hold_pick(root, SID)]

    async def keep_picking() -> None:
        # Always at least one FRESH hold: the staleness cap never helps here.
        for number in itertools.count():
            holds.append(ti.hold_pick(root, f"{number:012x}"))
            holds.pop(0)()
            await asyncio.sleep(0.002)

    picking = asyncio.create_task(keep_picking()) if shape != "one stuck pick" else None
    try:
        scan, _ = ti.start_refresh(root, SID)
        assert not ti.refresh_deferred(root, SID)
        # Inside ``_PAINT_HOLD_CEILING_S``: a pick that deferred the start fails here.
        assert await asyncio.wait_for(asyncio.shield(scan), 10) is not None
        assert ti._PAINT_HOLDS, "the scan finished while a pick was still held"
        assert max(slept) >= 0.05, "the scan did pause"
        assert sum(part > 0.01 for part in slept) == 1, "and spent its budget only once"
    finally:
        if picking is not None:
            picking.cancel()
            await asyncio.gather(picking, return_exceptions=True)
        for release in holds:
            release()
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_a_rejected_query_releases_the_early_hold(early) -> None:
    """FastAPI refuses an invalid query (422) before the route body runs, so the
    route's handoff never happens and only the early layer's ``finally`` can
    release. (The 404 above is released through the handoff instead.)"""
    client, _app, root, seen = early
    _write_session(root)
    response = await client.get(OPEN + "&after_seq=-1")
    assert response.status_code == 422
    assert len(seen["inner"]) == 1 and sum(seen["inner"][0].values()) == 1
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("sink", ["on", "off", "unwritable"])
async def test_first_paint_ingress_trace_keeps_same_session_streams_distinct(
    early, monkeypatch, sink
) -> None:
    client, app, root, _seen = early
    _write_session(root)
    path = root / "trace.jsonl"
    monkeypatch.setattr(open_trace, "_PATH", {"on": path, "off": None, "unwritable": root}[sink])

    # Bound only the frame iterator; the authenticated route, shared pool,
    # competing acquisitions, and ASGI response-start are all real.
    if sink == "off":

        def unexpected(*_args, **_kwargs):
            pytest.fail("disabled ingress trace read a clock or parsed the header")

        monkeypatch.setattr(early_paint_hold, "_client_stream_id", unexpected, raising=False)
        monkeypatch.setattr(
            early_paint_hold, "time", SimpleNamespace(monotonic=unexpected, time=unexpected)
        )
    both_streaming = asyncio.Event()
    streams = 0

    async def frames(self, *_args: Any, **_kwargs: Any):
        nonlocal streams
        streams += 1
        if streams >= 2:
            both_streaming.set()
        yield {"type": "snapshot", "payload": {"message": "not-traced"}}
        await both_streaming.wait()

    monkeypatch.setattr(module.DesktopSessionBridge, "events", frames)
    headers = {"X-LOP-Open-Trace": "a" * 32} if sink == "off" else {}
    opened = await asyncio.wait_for(
        asyncio.gather(client.get(OPEN, headers=headers), client.get(OPEN)), timeout=30
    )
    for response in opened:
        assert response.status_code == 200
        assert response.text == 'data: {"type":"snapshot","payload":{"message":"not-traced"}}\n\n'
        assert "open_id" not in response.headers
    assert ti._PAINT_HOLDS == {}
    assert app.state.desktop_sessions.bridges[SID].users == 0

    if sink != "on":
        assert not path.exists()
        return

    def rows():
        from local_operator.session import open_trace

        open_trace.flush()
        return [json.loads(line) for line in path.read_text().splitlines()]

    original = rows()
    by_open: dict[str, list[dict[str, Any]]] = {}
    shared_fields = {"stage", "at", "pid", "ms", "open_id"}
    for row in original:
        if row["stage"].startswith("desktop.events."):
            by_open.setdefault(row["open_id"], []).append(row)
    assert len(by_open) == 2
    acquire_ids = set()
    for group in by_open.values():
        expected = [
            ("asgi_entry", set()),
            ("route", set()),
            ("pool", set()),
            ("acquire", {"acquire_id"}),
            ("response_start", {"status"}),
        ]
        assert [(r["stage"], r.keys() - shared_fields) for r in group] == [
            (f"desktop.events.{stage}", fields) for stage, fields in expected
        ]
        elapsed = [r["ms"] for r in group]
        assert elapsed[0] == 0 and elapsed == sorted(elapsed)
        assert group[0]["at"] > 0 and group[-1]["status"] == 200
        acquire_ids.add(group[3]["acquire_id"])
    assert len(acquire_ids) == 2
    for stage in ("a.acquire.start", "a.acquire"):
        spans = [r for r in original if r["stage"] == stage]
        assert len(spans) == 2 and {r["acquire_id"] for r in spans} == acquire_ids
        assert {r["session"] for r in spans} == {SID}

    assert (await client.get(OPEN, headers={"Authorization": "Bearer wrong"})).status_code == 401
    assert (await client.get(OPEN + "&after_seq=-1")).status_code == 422
    assert rows() == original
    header = {"X-LOP-Open-Trace": "a" * 32}
    assert (await client.get(OPEN.removesuffix("?open_frame=1"), headers=header)).status_code == 200
    # The raw query triggers the existing hold, but FastAPI resolves the last
    # value, so a duplicate ending in zero must not produce an ingress span.
    assert (await client.get(OPEN + "&open_frame=0", headers=header)).status_code == 200
    assert [r for r in rows() if r["stage"].startswith("desktop.events.")] == [
        r for r in original if r["stage"].startswith("desktop.events.")
    ]
    assert ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_client_stream_joins_only_its_first_authoritative_snapshot(early, monkeypatch):
    client, app, root, _seen = early
    _write_session(root)
    path = root / "trace.jsonl"
    monkeypatch.setattr(open_trace, "_PATH", path)
    bridge_class = module.DesktopSessionBridge
    real_events, real_subscribe = bridge_class.events, bridge_class.subscribe
    separate_streams = ("a" * 32, "b" * 32)
    header = "X-LOP-Open-Trace"
    both_reading = asyncio.Event()
    reads = 0
    stable_subscription = False

    async def history(self, *, entry_times, **kwargs):
        # Overlap both opens inside the real snapshot on one bridge. The distinct
        # payload lengths let the wire rows be checked against their own replies.
        nonlocal reads
        reads += 1
        if reads == 2:
            both_reading.set()
        await both_reading.wait()
        return {"entries": [], "has_more": entry_times, "cursor_missing": False}

    def subscribe(self, **kwargs):
        sub = real_subscribe(self, **kwargs)
        if stable_subscription:  # remove generated IDs only for the byte control
            del self.subscribers[sub.id]
            sub.id = "synthetic-stable-subscription"
            self.subscribers[sub.id] = sub
        return sub

    async def bounded_events(self, sub, **kwargs):
        async with aclosing(real_events(self, sub, **kwargs)) as frames:
            snapshots = 0
            async for frame in frames:
                yield frame
                if frame["type"] == "snapshot":
                    snapshots += 1
                    if snapshots == 2:
                        return
                    # Force the real in-band snapshot path and then end the rig.
                    sub.queue.put_nowait(
                        ({"type": module.RESYNC_MARKER, "seq": self.sequence + 1}, 0)
                    )

    def read_rows():
        from local_operator.session import open_trace

        open_trace.flush()
        return [json.loads(line) for line in path.read_text().splitlines()]

    def first_snapshot_chars(response):
        open_record, snapshot, gap, resync, end = response.text.split("\n\n")
        assert not end
        assert [
            json.loads(record.removeprefix("data: "))["type"]
            for record in (open_record, snapshot, gap, resync)
        ] == ["open", "snapshot", "gap", "snapshot"]
        return len(snapshot + "\n\n")

    monkeypatch.setattr(bridge_class, "history", history)
    monkeypatch.setattr(bridge_class, "events", bounded_events)
    monkeypatch.setattr(bridge_class, "subscribe", subscribe)
    replies = await asyncio.wait_for(
        asyncio.gather(
            client.get(OPEN, headers={header: separate_streams[0]}),
            client.get(OPEN + "&entry_ts=1", headers={header: separate_streams[1]}),
        ),
        timeout=30,
    )
    assert all(reply.status_code == 200 for reply in replies)
    lengths = [first_snapshot_chars(reply) for reply in replies]
    assert lengths[0] != lengths[1]
    rows = read_rows()
    entries = [r for r in rows if r["stage"] == "desktop.events.asgi_entry"]
    assert {r["client_stream"] for r in entries} == set(separate_streams)
    assert len({r["open_id"] for r in entries}) == 2
    assert [r for r in rows if "client_stream" in r] == entries
    acquire_ids = set()
    for stream_id, reply, length in zip(separate_streams, replies, lengths):
        [open_id] = [r["open_id"] for r in entries if r["client_stream"] == stream_id]
        joined = [r for r in rows if r.get("open_id") == open_id]
        assert open_id not in separate_streams
        assert open_id not in reply.text and stream_id not in reply.text
        assert not any(open_id in value or stream_id in value for value in reply.headers.values())
        assert [r["stage"] for r in joined] == [
            "desktop.events.asgi_entry",
            "desktop.events.route",
            "desktop.events.pool",
            "desktop.events.acquire",
            "desktop.events.response_start",
            "a.snap.attention",
            "a.snap.history",
            "a.snap.total",
            "a.gen.snapshot",
            "a.gen.open_yield",
            "a.gen.snapshot_yield",
            "a.wire.frame",
        ]
        assert joined[-1]["kind"] == "snapshot" and joined[-1]["chars"] == length
        acquire_ids.add(joined[3]["acquire_id"])
    [cold] = [r for r in rows if r["stage"] == "cold.summary" and r["span"] in acquire_ids]
    assert len(acquire_ids) == 2 and cold["session"] == SID
    assert len([r for r in rows if r["stage"] == "a.wire.frame"]) == 8
    assert len([r for r in rows if r["stage"] == "a.snap.total"]) == 4

    stable_subscription = True
    old_client = await asyncio.wait_for(client.get(OPEN), timeout=30)
    # Every control is a newly authenticated request against the same stable view.
    for headers, expected in (
        ({header: separate_streams[0]}, separate_streams[0]),
        ({header: "A" * 32}, None),
        ({header: "a" * 31}, None),
        ({header: "a" * 33}, None),
        ({header: "a" * 31 + "-"}, None),
        ({header: b"a" * 31 + b"\xff"}, None),
        ({header: separate_streams[0] + "," + separate_streams[1]}, None),
        ([(header, separate_streams[0]), (header, separate_streams[0])], None),
        ([(header, ""), (header, separate_streams[0])], None),
    ):
        before = len(read_rows())
        reply = await asyncio.wait_for(client.get(OPEN, headers=headers), timeout=30)
        assert reply.status_code == old_client.status_code == 200
        assert reply.headers == old_client.headers and reply.content == old_client.content
        [entry] = [r for r in read_rows()[before:] if r["stage"] == "desktop.events.asgi_entry"]
        assert entry.get("client_stream") == expected
        assert ("client_stream" in entry) is (expected is not None)

    bridge = app.state.desktop_sessions.bridges[SID]
    bridge.move_in_progress = True  # drive the real legacy-subscribe fence
    for url, extra_headers, status in (
        (OPEN, {"Authorization": "Bearer wrong"}, 401),
        (OPEN + "&after_seq=-1", {}, 422),
        (OPEN.replace(SID, "f" * 12), {}, 404),
        (OPEN, {}, 409),
    ):
        original = await client.get(url, headers=extra_headers)
        before = len(read_rows())
        traced = await client.get(url, headers={header: separate_streams[0], **extra_headers})
        assert traced.status_code == original.status_code == status
        assert traced.headers == original.headers and traced.content == original.content
        assert separate_streams[0].encode() not in traced.content
        if status in (401, 422):
            assert not read_rows()[before:]
    assert bridge.users == 0 and ti._PAINT_HOLDS == {}


@pytest.mark.asyncio
async def test_a_paint_open_restamps_the_interactive_window_for_its_own_session(
    api, monkeypatch
) -> None:
    """The /events route calls ``note_interactive_open(session_id)`` right before
    the cold facade build (after the paint hold), so the opening conversation's
    own cold build returns on its first compare of ``defer_to_interactive_open_async``
    instead of sleeping out a window its own click started."""
    client, _app, root = api
    _write_session(root)
    seen: dict[str, Any] = {}

    async def frames(self, *_args: Any, **_kwargs: Any):
        seen["session"] = ti._INTERACTIVE_SESSION
        seen["key"] = ti._INTERACTIVE_KEY
        seen["recent"] = ti.interactive_open_recent()
        seen["hold_remaining"] = ti.interactive_open_remaining(window_s=0.0)
        yielded.set()
        yield {"type": "snapshot", "session_id": self.session_id, "payload": {}}
        await asyncio.Event().wait()

    yielded = asyncio.Event()
    monkeypatch.setattr(module.DesktopSessionBridge, "events", frames)

    async def consume() -> None:
        async with client.stream(
            "GET", f"/v1/desktop/sessions/{SID}/events?open_frame=1"
        ) as response:
            async for _line in response.aiter_lines():
                break

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(yielded.wait(), 15)
        assert seen["session"] == SID
        assert seen["recent"] is True
        assert seen["key"] == ti._key(root, SID), "the restamp dropped the live hold binding"
        assert seen["hold_remaining"] > 0.0, "the live hold stopped covering the whole open"
    finally:
        consumer.cancel()
        with pytest.raises((asyncio.CancelledError, Exception)):
            await consumer
        await asyncio.sleep(0)
    assert ti._PAINT_HOLDS == {}
