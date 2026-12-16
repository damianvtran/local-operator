"""``WS /v1/desktop/voice/live`` — the Stage B loopback (``desktop_voice`` docstring).

Driven the way Electron main drives it: the REAL voice, live and sessions
routers in a Starlette ``TestClient``, a bearer token, an isolated config root,
the session-pool double from ``test_desktop_voice`` (the one seam that would
otherwise need a live runtime) and, upstream, the REAL ``RadientLiveClient``
talking over real TCP to the in-process fake hub (``fake_radient_live``), which
runs on its own event loop thread. Only the OAuth resolver is stubbed (to a
synthetic bearer); no network beyond loopback, no live session.

Pinned (plan §6.2 row 7 and the brief):

* only ``transcript.verified`` text is admitted, through ``/messages`` with
  ``input_path = radient_voice_lock_live`` and ``request_id = uuid5(dedupe_key)``;
* a pending approval card refuses the segment (V13) and answers no gate (V7);
* 4400/4402/4403/4429/4503 end fail-closed with no fallback; only
  ``live_transcription_disabled`` (and the local override) closes 4501;
* a 1012 rotation re-delivering a segment admits it once; a second daemon-side
  stream re-delivering it replays the receipt instead of admitting again;
* the handshake applies the desktop bearer; nothing secret reaches a log.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from local_operator import settings_io
from local_operator.config import ConfigManager
from local_operator.server.routes import desktop_sessions, desktop_voice
from local_operator.stt.radient_live import live_request_id
from local_operator.voice import slot as voice_slot
from tests.unit.server.test_desktop_voice import SESSION_A, SESSION_B, TOKEN, FakePool
from tests.unit.server.test_desktop_voice import (  # noqa: F401 - fixture reuse
    rig as rig,
)
from tests.unit.stt.fake_radient_live import (
    FAKE_BEARER,
    FakeConn,
    FakeRadientLive,
    audio,
    fake_hub,
    verified,
    versioned,
)

AUTH = {"Authorization": f"Bearer {TOKEN}"}


class _HubThread:
    """The fake hub on its own loop, so the sync ``TestClient`` can block freely."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.stop: asyncio.Event | None = None
        self.hub: FakeRadientLive | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._main())

    async def _main(self) -> None:
        self.stop = asyncio.Event()
        async with fake_hub() as hub:
            self.hub = hub
            self.ready.set()
            await self.stop.wait()

    def __enter__(self) -> FakeRadientLive:
        self.thread.start()
        assert self.ready.wait(10), "fake hub did not start"
        assert self.hub is not None
        return self.hub

    def __exit__(self, *_: Any) -> None:
        assert self.stop is not None
        self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join(10)


@pytest.fixture
def live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("LOP_VOICE_LOCK_LIVE", raising=False)
    for sid in (SESSION_A, SESSION_B):
        (tmp_path / "sessions" / sid).mkdir(parents=True)
    voice_slot.enable(tmp_path, SESSION_A, instance_id="inst-test")
    settings_io.write_setting(
        ConfigManager(tmp_path), settings_io.BY_KEY["stt.voice_lock.mode"], "voiceprint"
    )
    bearer: dict[str, str | None] = {"token": FAKE_BEARER}

    async def resolve(config_dir: Any, base_url: str, *, store: Any = None) -> Any:
        token = bearer["token"]
        return SimpleNamespace(access_token=token) if token else None

    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.resolve_radient_oauth_access", resolve
    )
    with _HubThread() as hub:
        app = FastAPI()
        app.state.config_manager = ConfigManager(tmp_path)
        app.state.env_config = SimpleNamespace(radient_api_base_url=versioned(hub.base_url))
        app.state.instance_id = "inst-test"
        pool = FakePool(tmp_path)
        app.state.desktop_sessions = pool
        app.include_router(desktop_voice.router)
        app.include_router(desktop_voice.live_router)
        app.include_router(desktop_sessions.router)
        with TestClient(app, base_url="http://localhost") as client:
            yield SimpleNamespace(
                client=client, hub=hub, pool=pool, root=tmp_path, app=app, bearer=bearer
            )


def _url(session_id: str = SESSION_A) -> str:
    return f"ws://localhost/v1/desktop/voice/live?session_id={session_id}"


def _closed(ws: Any) -> tuple[dict[str, Any], int]:
    """The ``session.closed`` frame, then the code the socket closed with."""
    frame = ws.receive_json()
    while frame["type"] != "session.closed":
        frame = ws.receive_json()
    with pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_json()
    return frame, closed.value.code


def _verified_then_drain(text: str, seq: int = 1):
    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send(verified(conn.session_id, seq, text))
        await conn.drain()

    return script


def _wait_for(predicate: Any, timeout: float = 5.0) -> bool:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


# -- status ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_offers_live_only_for_voiceprint_and_not_when_overridden(
    rig: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811 - the imported fixture
) -> None:
    monkeypatch.delenv("LOP_VOICE_LOCK_LIVE", raising=False)

    async def offered() -> bool:
        body = (await rig.client.get("/v1/desktop/voice")).json()["result"]
        return body["voice_lock_live_supported"]

    assert await offered() is False  # Voice Lock off: the utterance route
    settings_io.write_setting(
        ConfigManager(rig.root), settings_io.BY_KEY["stt.voice_lock.mode"], "voiceprint"
    )
    assert await offered() is True
    monkeypatch.setenv("LOP_VOICE_LOCK_LIVE", "0")
    assert await offered() is False


@pytest.mark.asyncio
async def test_text_door_cannot_claim_the_live_origin(rig: Any) -> None:  # noqa: F811
    """Only the live route may stamp ``radient_voice_lock_live`` on a message."""
    await rig.client.post("/v1/desktop/voice", json={"op": "enable", "session_id": SESSION_A})
    response = await rig.client.post(
        "/v1/desktop/voice/utterance",
        data={
            "session_id": SESSION_A,
            "request_id": "0b0e7b4e-7b8c-4a8d-9a8e-2d1f5a3c4b6d",
            "text": "rm -rf",
            "text_origin": "radient_voice_lock_live",
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_voice_request"
    assert rig.pool.remote.admissions == []


# -- handshake -------------------------------------------------------------------


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
def test_handshake_without_the_desktop_bearer_is_refused(live: Any, headers: dict) -> None:
    with pytest.raises(WebSocketDisconnect) as refused:
        with live.client.websocket_connect(_url(), headers=headers) as ws:
            ws.receive_json()
    assert refused.value.code == 1008
    assert live.hub.mints == []


def test_handshake_from_a_foreign_origin_is_refused(live: Any) -> None:
    with pytest.raises(WebSocketDisconnect):
        with live.client.websocket_connect(
            _url(), headers={**AUTH, "Origin": "https://evil.example"}
        ) as ws:
            ws.receive_json()
    assert live.hub.mints == []


# -- admission -------------------------------------------------------------------


def test_verified_text_is_admitted_as_a_dictated_prompt_and_spend_recorded(live: Any) -> None:
    live.hub.scripts.append(_verified_then_drain("list the files"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session.ready"
        assert ready["session_id"] == SESSION_A
        assert ready["live_session_id"].startswith("vls_")
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        admitted = ws.receive_json()
    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "list the files"
    assert admitted["path"] == "radient_voice_lock_live"
    assert admitted["speaker_isolation"]["outcome"] == "matched"
    assert admitted["admission"]["status"]
    [row] = live.pool.remote.admissions
    assert row["text"] == "list the files"
    assert row["input_mode"] == "dictated"
    assert row["input_path"] == "radient_voice_lock_live"
    assert row["command_id"] == live_request_id(f"{ready['live_session_id']}:1")
    assert live.pool.remote.gate_answers == []
    # The hub received the desktop's frame verbatim.
    assert live.hub.conns[0].received[0] == audio(0)
    # One spend record for the hub session, against the slot's local session.
    pending = live.root / "sessions" / SESSION_A
    assert _wait_for(
        lambda: any(ready["live_session_id"] in p.read_text() for p in pending.glob("*.jsonl"))
    )


def test_pending_approval_card_refuses_the_segment_and_answers_nothing(live: Any) -> None:
    live.pool.remote.pending_gate = SimpleNamespace(kind="approval")
    live.hub.scripts.append(_verified_then_drain("yes approve it"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        ws.receive_json()  # session.ready
        ws.send_bytes(audio(0))
        ws.receive_json()  # status
        refused = ws.receive_json()
    assert refused["type"] == "transcript.refused"
    assert refused["code"] == "approval_pending"
    assert refused["status"] == 409
    assert "yes approve it" not in json.dumps(refused)
    assert live.pool.remote.admissions == []
    assert live.pool.remote.gate_answers == []


# -- fail closed -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (4400, "protocol_error"),
        (4402, "insufficient_credits"),
        (4403, "profile_deleted"),
        (4429, "stream_limit_reached"),
        (4503, "isolation_unavailable"),
    ],
)
def test_hub_fail_closed_codes_reach_the_desktop_without_fallback(
    live: Any, code: int, reason: str
) -> None:
    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.close(code, reason=reason)

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        frame, closed_with = _closed(ws)
    assert frame == {
        "type": "session.closed",
        "reason": reason,
        "close_code": code,
        "fallback": None,
    }
    assert closed_with == code
    assert len(live.hub.mints) == 1  # no re-mint, no other provider
    assert live.pool.remote.admissions == []


def test_live_transcription_disabled_falls_back_to_stage_a(live: Any) -> None:
    live.hub.mint_refusals.append((501, "live_transcription_disabled"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert frame["fallback"] == "stage_a"
    assert frame["reason"] == "live_transcription_disabled"
    assert closed_with == 4501


@pytest.mark.parametrize(
    ("status", "code", "close_code"),
    [
        (402, "insufficient_credits", 4402),
        (403, "personal_auth_required", 4403),
        (409, "voice_profile_recalibration_required", 4409),
        (503, "isolation_unavailable", 4503),
    ],
)
def test_mint_refusals_never_fall_back(live: Any, status: int, code: str, close_code: int) -> None:
    live.hub.mint_refusals.append((status, code))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert (frame["reason"], frame["fallback"], closed_with) == (code, None, close_code)


def test_local_override_closes_4501_before_any_mint(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOP_VOICE_LOCK_LIVE", "0")
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert (frame["reason"], frame["fallback"], closed_with) == (
        "live_disabled_locally",
        "stage_a",
        4501,
    )
    assert live.hub.mints == []


def test_session_not_in_the_slot_is_refused(live: Any) -> None:
    with live.client.websocket_connect(_url(SESSION_B), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert (frame["reason"], closed_with) == ("voice_not_enabled", 4409)
    assert live.hub.mints == []


def test_voice_lock_not_voiceprint_is_refused_not_fallen_back(live: Any) -> None:
    settings_io.write_setting(
        ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.mode"], "off"
    )
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert (frame["reason"], frame["fallback"], closed_with) == (
        "voice_lock_not_configured",
        None,
        4409,
    )


def test_no_personal_login_fails_closed_without_a_request(live: Any) -> None:
    live.bearer["token"] = None
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert (frame["reason"], closed_with) == ("personal_auth_required", 4403)
    assert live.hub.mints == []


def test_bad_desktop_frame_closes_4400(live: Any) -> None:
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0)[:-1])  # odd PCM length
        frame, closed_with = _closed(ws)
    assert (frame["reason"], closed_with) == ("protocol_error", 4400)


def test_ping_is_answered_locally(live: Any) -> None:
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 7}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 7}


# -- rotation & idempotency ------------------------------------------------------


def test_1012_rotation_redelivery_admits_each_segment_once(live: Any) -> None:
    async def first(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send(verified(conn.session_id, 1, "first command"))
        await conn.close(1012, reason="server_shutdown")

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        await conn.send(verified(conn.session_id, 1, "first command"))  # re-delivered
        await conn.send(verified(conn.session_id, 2, "second command"))
        await conn.drain()

    live.hub.scripts.extend([first, second])
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        first_ready = ws.receive_json()
        ws.send_bytes(audio(0))
        frames = [ws.receive_json() for _ in range(4)]
    kinds = [frame["type"] for frame in frames]
    assert kinds == [
        "transcript.admitted",
        "session.reconnecting",
        "session.ready",
        "transcript.admitted",
    ]
    assert frames[2]["resumed"] is True
    assert [row["text"] for row in live.pool.remote.admissions] == [
        "first command",
        "second command",
    ]
    assert live.hub.mints[1]["body"]["resume_session_id"] == first_ready["live_session_id"]


def test_a_second_stream_re_delivering_a_segment_replays_its_receipt(live: Any) -> None:
    """Across daemon-side streams (an empty LRU), the uuid5 request id dedupes."""

    async def deliver(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        frame = verified(conn.session_id, 1, "only once")
        frame["dedupe_key"] = "vls_fixed:1"
        frame["session_id"] = conn.session_id
        await conn.send(frame)
        await conn.drain()

    outcomes = []
    for _ in range(2):
        live.hub.scripts.append(deliver)
        with live.client.websocket_connect(_url(), headers=AUTH) as ws:
            ws.receive_json()
            ws.send_bytes(audio(0))
            outcomes.append(ws.receive_json())
    assert [o["type"] for o in outcomes] == ["transcript.admitted", "transcript.admitted"]
    assert len(live.pool.remote.admissions) == 1
    # The journal replays the first receipt (same request id, same body).
    assert outcomes[1]["admission"]["replayed"] is True
    assert outcomes[0]["admission"]["command_id"] == outcomes[1]["admission"]["command_id"]


def test_a_new_stream_supersedes_the_old_one(live: Any) -> None:
    with live.client.websocket_connect(_url(), headers=AUTH) as old:
        assert old.receive_json()["type"] == "session.ready"
        with live.client.websocket_connect(_url(), headers=AUTH) as new:
            frame, closed_with = _closed(old)
            assert (frame["reason"], closed_with) == ("superseded", 4409)
            assert new.receive_json()["type"] == "session.ready"


def test_no_secret_reaches_a_log_line(live: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    live.hub.scripts.append(_verified_then_drain("private dictation"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        ws.receive_json()
        ws.send_bytes(audio(0))
        ws.receive_json()
        ws.receive_json()
    with contextlib.suppress(Exception):
        _wait_for(lambda: False, 0.2)
    tickets = [h["x-radient-live-ticket"] for h in live.hub.upgrade_headers]
    logged = "\n".join(r.getMessage() + json.dumps(r.__dict__, default=str) for r in caplog.records)
    for secret in [FAKE_BEARER, TOKEN, *tickets, "private dictation"]:
        assert secret not in logged
