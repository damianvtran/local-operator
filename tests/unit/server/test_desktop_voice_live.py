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
* a hub reconnect carries an open verifying turn across
  ``session.reconnecting`` / ``session.ready``: the utterance still admits once
  after the resume or still ends with the visible ``turn_timeout`` outcome;
* the handshake applies the desktop bearer; nothing secret reaches a log.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import threading
import time
import uuid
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
from tests.unit.server.test_desktop_voice import (
    SESSION_A,
    SESSION_B,
    TOKEN,
    FakePool,
    _choose,
    _computer,
    _wav_bytes,
)
from tests.unit.server.test_desktop_voice import (  # noqa: F401 - fixture reuse
    rig as rig,
)
from tests.unit.stt.fake_radient_live import (
    COST,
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
        try:
            self.loop.run_until_complete(self._main())
        finally:
            with contextlib.suppress(Exception):
                self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.close()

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
        if self.stop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join(10)
        if not self.loop.is_closed():
            self.loop.close()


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
def test_handshake_without_the_desktop_bearer_is_refused(
    live: Any, headers: dict[str, str]
) -> None:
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
    # An ordinary session's live segment is NOT an on-screen turn.
    assert row["on_screen"] is False
    # The hub received the desktop's frame verbatim.
    assert live.hub.conns[0].received[0] == audio(0)
    # One spend record for the hub session, against the slot's local session.
    pending = live.root / "sessions" / SESSION_A
    assert _wait_for(
        lambda: any(ready["live_session_id"] in p.read_text() for p in pending.glob("*.jsonl"))
    )


def test_a_computer_session_live_segment_is_admitted_as_an_on_screen_turn(live: Any) -> None:
    """The Option+Space HUD's live loopback into a Computer session: on_screen."""
    _computer(live)  # makes SESSION_A a Computer-shaped session
    live.hub.scripts.append(_verified_then_drain("buy a gift card"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        ws.receive_json()  # status: verifying
        admitted = ws.receive_json()
    assert admitted["type"] == "transcript.admitted"
    [row] = live.pool.remote.admissions
    assert row["text"] == "buy a gift card"
    assert row["input_path"] == "radient_voice_lock_live"
    assert row["on_screen"] is True


def test_ambient_wordlist_is_gone_and_its_phrases_are_admitted(live: Any) -> None:
    """Design §4.8: the ambient wordlist is removed. Phrases it used to drop
    ("Hey Siri, ...", "[chatter] ...", "thanks for watching") are admitted as
    spoken, in order, on the same seam as any other verified segment."""
    _computer(live)
    live.pool.remote.is_streaming = True
    phrases = [
        "Hey Siri, play music.",
        "[chatter] (typing) [door closes]",
        "[cough] [music playing]",
        "thanks for watching",
    ]

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for seq, text in enumerate(phrases, start=1):
            await conn.send(verified(conn.session_id, seq, text, episode_id=seq))
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        admitted = [ws.receive_json() for _ in phrases]
    assert [frame["type"] for frame in admitted] == ["transcript.admitted"] * len(phrases)
    assert [frame["text"] for frame in admitted] == phrases
    assert [row["text"] for row in live.pool.remote.admissions] == phrases
    assert all(row["steer"] for row in live.pool.remote.admissions)


def test_reenabled_same_session_refuses_old_live_audio(live: Any) -> None:
    live.hub.scripts.append(_verified_then_drain("Stop"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        voice_slot.enable(live.root, SESSION_B)
        voice_slot.enable(live.root, SESSION_A, now_ms=1)
        ws.send_bytes(audio(0))
        assert ws.receive_json()["type"] == "status"
        refused = ws.receive_json()
        assert refused["type"] == "transcript.refused" and refused["code"] == "voice_not_enabled"
        assert _closed(ws)[1] == 4409
    assert not live.pool.remote.admissions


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


def test_pending_approval_card_admits_a_spoken_stop(live: Any) -> None:
    """Design §4.8: stopping must always work. With a card parked, ordinary
    speech is refused (V13); a bare stop/cancel segment is admitted."""
    live.pool.remote.pending_gate = SimpleNamespace(kind="approval")

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send(verified(conn.session_id, 1, "yes approve it", episode_id=1))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 2})
        await conn.send(verified(conn.session_id, 2, "stop", episode_id=2))
        await conn.drain()

    live.hub.scripts.append(script)
    frames: list[dict[str, Any]] = []
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        while not any(frame["type"] == "transcript.admitted" for frame in frames):
            frames.append(ws.receive_json())
    refused = [frame for frame in frames if frame["type"] == "transcript.refused"]
    admitted = [frame for frame in frames if frame["type"] == "transcript.admitted"]
    assert len(refused) == 1 and refused[0]["code"] == "approval_pending"
    assert refused[0]["episode_id"] == 1 and refused[0]["status"] == 409
    assert len(admitted) == 1 and admitted[0]["text"] == "stop"
    assert admitted[0]["episode_id"] == 2
    assert [row["text"] for row in live.pool.remote.admissions] == ["stop"]


def test_verifying_emits_no_early_outcome_and_admits_a_slow_verdict_unverified(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Design §4.8: Voice Lock verification is advisory and gets a verdict budget
    (<= 500 ms), never a visible outcome. A transcript that lands well past that
    budget is admitted unverified while the pill is still ``verifying``: the turn
    stays open until its transcript arrives or the turn deadline ends it, so the
    client is never returned to listening while a transcript can still arrive."""
    import time

    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 1.2)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        # The verdict lands well past the 500 ms advisory verdict budget.
        await asyncio.sleep(0.25)
        late = verified(conn.session_id, 1, "open notes", episode_id=1)
        late["speaker_isolation"] = {
            **late["speaker_isolation"],
            "applied": False,
            "degraded": True,
            "outcome": "degraded_passthrough",
            "degraded_reason": "verifier_unavailable",
        }
        await conn.send(late)
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        started = time.monotonic()
        # No ``listening`` / ``reason`` between verifying and the transcript.
        admitted = ws.receive_json()
        elapsed = time.monotonic() - started
    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "open notes"
    assert elapsed < 1.2, f"admission waited past the turn deadline ({elapsed:.2f}s)"
    isolation = admitted["speaker_isolation"]
    assert isolation["applied"] is False and isolation["degraded"] is True
    assert isolation["outcome"] == "degraded_passthrough"
    assert isolation["degraded_reason"] == "verifier_unavailable"
    assert [row["text"] for row in live.pool.remote.admissions] == ["open notes"]


def test_admitted_without_a_clean_verdict_is_recorded_unverified(live: Any) -> None:
    """A segment whose speaker_isolation is not a clean voiceprint match (here an
    old hub that ignored voiceprint) is admitted — verification is advisory — and
    the daemon records the unverified marker on the admission."""
    live.hub.scripts.append(_advisory_verdict_script("open notes"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        admitted = ws.receive_json()
    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "open notes"
    isolation = admitted["speaker_isolation"]
    assert isolation["applied"] is False and isolation["degraded"] is True
    assert isolation["mode"] == "voiceprint"
    assert isolation["outcome"] == "degraded_passthrough"
    assert isolation["degraded_reason"] == "verifier_unavailable"
    assert [row["text"] for row in live.pool.remote.admissions] == ["open notes"]


def _advisory_verdict_script(text: str):
    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        frame = verified(conn.session_id, 1, text)
        frame["speaker_isolation"] = {"mode": "first_speaker"}
        await conn.send(frame)
        await conn.drain()

    return script


# -- fail closed -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "reason", "expected_default_fallback"),
    [
        (4400, "protocol_error", None),
        (4402, "insufficient_credits", None),
        (4403, "profile_deleted", "stage_a"),
        (4429, "stream_limit_reached", "stage_a"),
        (4503, "isolation_unavailable", "stage_a"),
        (4503, "live_transport_unavailable", "stage_a"),
    ],
)
def test_hub_fail_closed_codes_reach_the_desktop_without_fallback(
    live: Any, code: int, reason: str, expected_default_fallback: str | None
) -> None:
    """Default fail_mode='degraded_passthrough' falls back to Stage A on Voice Lock/service outages;
    explicit fail_mode='closed' keeps fallback=None."""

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
        "fallback": expected_default_fallback,
    }
    assert closed_with == code
    assert len(live.hub.mints) == 1  # no re-mint, no other provider
    assert live.pool.remote.admissions == []

    # Under explicit fail_mode="closed", NONE of these hub close codes offer Stage A fallback.
    settings_io.write_setting(
        ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.fail_mode"], "closed"
    )
    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        closed_frame, closed_code = _closed(ws)
    assert closed_frame == {
        "type": "session.closed",
        "reason": reason,
        "close_code": code,
        "fallback": None,
    }
    assert closed_code == code


@pytest.mark.parametrize(
    "owner", ["computer", "ordinary", "wrong_provider", "disabled", "stale", "policy", "provider"]
)
def test_exhausted_upgrade_transport_offers_stage_a_without_replaying_audio(
    live: Any, monkeypatch: pytest.MonkeyPatch, owner: str
) -> None:
    """Exhausted live transport offers Stage A fallback unless slot moved or fail_mode='closed'."""
    from local_operator.stt import radient_live as rl

    if owner != "ordinary":
        _computer(live)
    _choose(live, "elevenlabs" if owner in {"wrong_provider", "provider"} else "radient")

    async def refused(*args: Any, **kwargs: Any) -> None:
        if owner == "stale":
            voice_slot.enable(live.root, SESSION_B)
            voice_slot.enable(live.root, SESSION_A, now_ms=1)
        if owner == "provider":
            _choose(live, "radient")
        if owner == "policy":
            settings_io.write_setting(
                ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.fail_mode"], "closed"
            )
        if owner == "disabled":
            settings_io.write_setting(
                ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.mode"], "off"
            )
        raise ConnectionRefusedError()

    monkeypatch.setattr(rl, "_default_ws_connect", refused)
    monkeypatch.setattr(rl, "RECONNECT_BACKOFF_S", (0,) * rl.MAX_RECONNECT_ATTEMPTS)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        ws.send_bytes(audio(0))
        frame, closed_with = _closed(ws)
    expected_fallback = None if owner in {"stale", "policy"} else "stage_a"
    assert frame == {
        "type": "session.closed",
        "reason": "live_transport_unavailable",
        "fallback": expected_fallback,
        "close_code": 4503,
    }
    assert closed_with == 4503
    assert len(live.hub.mints) == rl.MAX_RECONNECT_ATTEMPTS + 1
    assert live.hub.conns == []
    assert live.pool.remote.admissions == []


@pytest.mark.parametrize("change", ["lock", "provider", "slot", "policy", "origin"])
def test_verified_batch_handoff_is_fenced_before_stt(
    live: Any, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt.cascade import AudioPath, SttOutcome
    from local_operator.stt.voice_lock import SpeakerIsolationResult

    _computer(live)
    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    live.hub.mint_refusals.append((501, "live_transcription_disabled"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert _closed(ws)[0]["fallback"] == "stage_a"

    calls = []

    async def transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        calls.append(kwargs)
        return SttOutcome(
            text="Back",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            speaker_isolation=SpeakerIsolationResult(
                applied=True, mode="voiceprint", outcome="matched"
            ),
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", transcribe)

    def utter() -> Any:
        return live.client.post(
            "/v1/desktop/voice/utterance",
            headers=AUTH,
            data={
                "session_id": SESSION_A,
                "request_id": str(uuid.uuid4()),
                "require_voiceprint": "true",
            },
            files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
        )

    assert utter().status_code == 200
    assert calls[0]["voice_lock"].is_voiceprint
    assert calls[0]["only"] == AudioPath.PROVIDER_STT_RADIENT
    if change == "slot":
        voice_slot.enable(live.root, SESSION_B)
        voice_slot.enable(live.root, SESSION_A, now_ms=1)
    elif change == "provider":
        _choose(live, "elevenlabs")
    elif change == "origin":
        (live.root / "sessions" / SESSION_A / "origin.json").write_text('{"origin":"agent-config"}')
    else:
        key, value = ("mode", "off") if change == "lock" else ("fail_mode", "closed")
        settings_io.write_setting(
            ConfigManager(live.root), settings_io.BY_KEY[f"stt.voice_lock.{key}"], value
        )
    refused = utter()
    assert refused.status_code == 409
    assert refused.json() == {"detail": {"code": "voice_capture_stale"}}
    assert len(calls) == len(live.pool.remote.admissions) == 1


def test_live_transcription_disabled_falls_back_to_stage_a(live: Any) -> None:
    live.hub.mint_refusals.append((501, "live_transcription_disabled"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert frame["fallback"] == "stage_a"
    assert frame["reason"] == "live_transcription_disabled"
    assert closed_with == 4501


@pytest.mark.parametrize(
    ("status", "code", "close_code", "expected_default_fallback"),
    [
        (402, "insufficient_credits", 4402, None),
        (403, "personal_auth_required", 4403, "stage_a"),
        (404, "voice_profile_not_found", 4404, "stage_a"),
        (409, "voice_profile_recalibration_required", 4409, "stage_a"),
        (503, "isolation_unavailable", 4503, "stage_a"),
    ],
)
def test_mint_refusals_fail_open_by_default_and_fail_closed_under_closed_mode(
    live: Any,
    status: int,
    code: str,
    close_code: int,
    expected_default_fallback: str | None,
) -> None:
    live.hub.mint_refusals.append((status, code))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert (frame["reason"], frame["fallback"], closed_with) == (
        code,
        expected_default_fallback,
        close_code,
    )

    settings_io.write_setting(
        ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.fail_mode"], "closed"
    )
    live.hub.mint_refusals.append((status, code))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        closed_frame, closed_code = _closed(ws)
    assert (closed_frame["reason"], closed_frame["fallback"], closed_code) == (
        code,
        None,
        close_code,
    )


def test_stage_b_4503_fallback_hands_off_cleanly_to_stage_a_utterance(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Stage B live closes 4503 isolation_unavailable, Stage A fallback admits cleanly."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt.cascade import AudioPath, SttOutcome
    from local_operator.stt.voice_lock import SpeakerIsolationResult

    _computer(live)
    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    live.hub.mint_refusals.append((503, "isolation_unavailable"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert (frame["reason"], frame["fallback"], closed_with) == (
        "isolation_unavailable",
        "stage_a",
        4503,
    )

    async def transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        return SttOutcome(
            text="Open Slack instead",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            speaker_isolation=SpeakerIsolationResult(
                applied=False,
                mode="voiceprint",
                outcome="degraded_passthrough",
                degraded=True,
                degraded_reason="verifier_unavailable",
            ),
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", transcribe)
    resp = live.client.post(
        "/v1/desktop/voice/utterance",
        headers=AUTH,
        data={
            "session_id": SESSION_A,
            "request_id": str(uuid.uuid4()),
            "require_voiceprint": "true",
        },
        files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["result"]["text"] == "Open Slack instead"
    assert live.pool.remote.admissions[-1]["text"] == "Open Slack instead"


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


def test_voice_lock_not_voiceprint_falls_back_by_default_and_refuses_when_closed(live: Any) -> None:
    settings_io.write_setting(
        ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.mode"], "off"
    )
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert (frame["reason"], frame["fallback"], closed_with) == (
        "voice_lock_not_configured",
        "stage_a",
        4409,
    )

    settings_io.write_setting(
        ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.fail_mode"], "closed"
    )
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        closed_frame, closed_code = _closed(ws)
    assert (closed_frame["reason"], closed_frame["fallback"], closed_code) == (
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


def test_1012_reused_session_id_records_both_spend_settlements(live: Any) -> None:
    """When the hub reuses session_id across a 1012 resume, both settlements record."""

    async def first(conn: FakeConn) -> None:
        await conn.ready()
        await conn.close(
            1012,
            reason="server_shutdown",
            cost={**COST, "usage_record_id": "ur_same_1"},
        )

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        await conn.close(
            1000,
            reason="normal",
            cost={**COST, "usage_record_id": "ur_same_2"},
        )

    live.hub.scripts.extend([first, second])
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frames: list[dict[str, Any]] = []
        with pytest.raises(WebSocketDisconnect):
            while True:
                frames.append(ws.receive_json())

    pending = live.root / "sessions" / SESSION_A / "channel_pending.jsonl"
    assert _wait_for(
        lambda: pending.exists()
        and "stt:ur_same_1" in pending.read_text()
        and "stt:ur_same_2" in pending.read_text()
    )


def test_three_way_supersede_closes_middle_stream_without_starting_a_client(
    live: Any,
) -> None:
    """If C arrives while B is awaiting A's teardown, B closes 4409 with zero mints."""
    gate_entered = threading.Event()
    release_gate = threading.Event()
    b_closed_result: list[tuple[dict[str, Any], int]] = []
    c_ready_result: list[dict[str, Any]] = []

    with live.client.websocket_connect(_url(), headers=AUTH) as stream_a:
        assert stream_a.receive_json()["type"] == "session.ready"
        active_a = getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR)
        orig_close = active_a.client.close

        async def slow_close() -> None:
            gate_entered.set()
            while not release_gate.is_set():
                await asyncio.sleep(0.01)
            await orig_close()

        active_a.client.close = slow_close

        def run_b() -> None:
            with live.client.websocket_connect(_url(), headers=AUTH) as stream_b:
                b_closed_result.append(_closed(stream_b))

        def run_c() -> None:
            with live.client.websocket_connect(_url(), headers=AUTH) as stream_c:
                c_ready_result.append(stream_c.receive_json())

        tb = threading.Thread(target=run_b)
        tb.start()
        assert gate_entered.wait(5), "B did not enter A's close"
        stream_b_obj = getattr(live.app.state, desktop_voice._LIVE_LATEST_ATTR, None)
        assert stream_b_obj not in (None, active_a)

        tc = threading.Thread(target=run_c)
        tc.start()
        # Wait until C has registered itself as the latest stream ahead of the lock.
        assert _wait_for(
            lambda: getattr(live.app.state, desktop_voice._LIVE_LATEST_ATTR, None)
            not in (None, active_a, stream_b_obj)
            and getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR, None) is active_a
        )
        release_gate.set()
        frame_a, code_a = _closed(stream_a)
        tb.join(10)
        tc.join(10)

    assert (frame_a["reason"], code_a) == ("superseded", 4409)
    assert len(b_closed_result) == 1
    assert (b_closed_result[0][0]["reason"], b_closed_result[0][1]) == ("superseded", 4409)
    assert len(c_ready_result) == 1
    assert c_ready_result[0]["type"] == "session.ready"
    # Only A and C minted hub tickets; superseded B never started a RadientLiveClient.
    assert len(live.hub.mints) == 2


@pytest.mark.asyncio
async def test_admit_live_drops_segment_when_stream_is_closed(live: Any) -> None:
    """A superseded stream's queued LiveTranscript must never be admitted."""
    from local_operator.stt.radient_live import LiveTranscript
    from local_operator.stt.voice_lock import SpeakerIsolationResult

    fake_ws = SimpleNamespace(
        scope={"type": "websocket", "headers": [], "path_params": {}, "app": live.app},
        app=live.app,
        send_text=lambda _: None,
        close=lambda code=1000: None,
    )
    stream = desktop_voice._LiveStream(fake_ws, SESSION_A)  # type: ignore[arg-type]
    stream.closed = True
    event = LiveTranscript(
        session_id="vls_stale",
        segment_seq=1,
        episode_id=1,
        segment_index=0,
        dedupe_key="vls_stale:1",
        text="should never be admitted",
        speaker_isolation=SpeakerIsolationResult(
            applied=True, mode="voiceprint", outcome="matched"
        ),
        forwarded_secs_total=1.0,
    )
    await desktop_voice._admit_live(stream, fake_ws, event)  # type: ignore[arg-type]
    assert live.pool.remote.admissions == []


@pytest.mark.asyncio
async def test_pump_desktop_closes_client_on_runtime_error() -> None:
    """Starlette raises RuntimeError on receive() after close; client.close() still runs."""
    closed = False

    class _ExplodingWs:
        async def receive(self) -> dict[str, Any]:
            raise RuntimeError("WebSocket is not connected.")

    class _FakeClient:
        async def close(self) -> None:
            nonlocal closed
            closed = True

    stream = desktop_voice._LiveStream(_ExplodingWs(), SESSION_A)  # type: ignore[arg-type]
    await desktop_voice._pump_desktop(stream, _FakeClient())
    assert closed is True


def test_unexpected_admission_error_includes_text_key(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """500 admission_failed transcript.refused keeps the frozen ``text`` key (None)."""

    async def boom(*_: Any, **__: Any) -> dict[str, Any]:
        raise RuntimeError("unexpected boom")

    monkeypatch.setattr(desktop_voice, "_admit", boom)
    live.hub.scripts.append(_verified_then_drain("hello"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        ws.receive_json()  # session.ready
        ws.send_bytes(audio(0))
        ws.receive_json()  # status
        refused = ws.receive_json()
    assert refused["type"] == "transcript.refused"
    assert refused["status"] == 500
    assert refused["code"] == "admission_failed"
    assert "text" in refused and refused["text"] is None


# -- Stage B insufficient_audio fail-open (short commands) -----------------------


def _voiced_pcm_frames(
    *,
    duration_ms: int = 400,
    start_offset_samples: int = 0,
    sample_value: int = 1200,
    chunk_ms: int = 40,
) -> tuple[list[bytes], int]:
    """Build valid Hop 1 binary frames carrying non-zero 16 kHz mono PCM16 LE."""
    import struct

    from local_operator.stt.radient_live import pack_audio_frame

    samples_per_chunk = 16 * chunk_ms
    total_samples = 16 * duration_ms
    offset = start_offset_samples
    frames: list[bytes] = []
    remaining = total_samples
    while remaining > 0:
        n = min(samples_per_chunk, remaining)
        pcm = struct.pack(f"<{n}h", *([sample_value] * n))
        frames.append(pack_audio_frame(offset, pcm))
        offset += n
        remaining -= n
    return frames, offset


def test_live_insufficient_audio_fails_open_via_buffered_pcm_to_admitted(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Short command (<0.8s) insufficient_audio under degraded_passthrough transcribes
    buffered PCM via unfiltered STT (pinned provider) and emits transcript.admitted."""
    import io
    import wave

    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    seen_calls: list[dict[str, Any]] = []
    seen_wavs: list[bytes] = []

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        seen_calls.append(dict(kwargs))
        seen_wavs.append(path.read_bytes())
        return SttOutcome(
            text="Open Steam",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)

    frames, _ = _voiced_pcm_frames(duration_ms=400, sample_value=1500)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 7})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 7})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 7})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 7}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 7}
        # Must NOT emit status: insufficient_audio; admits directly.
        admitted = ws.receive_json()

    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "Open Steam"
    assert admitted["episode_id"] == 7
    assert isinstance(admitted["segment_seq"], int) and admitted["segment_seq"] >= 1
    assert admitted["path"] == "radient_voice_lock_live"
    iso = admitted["speaker_isolation"]
    assert iso["applied"] is False
    assert iso["mode"] == "voiceprint"
    assert iso["outcome"] == "degraded_passthrough"
    assert iso["degraded"] is True
    assert iso["degraded_reason"] == "insufficient_audio"
    from local_operator.stt.voice_lock import validate_voiceprint_response

    validated = validate_voiceprint_response(
        iso,
        fail_mode="degraded_passthrough",
        attended_composer=True,
    )
    assert validated.applied is False
    assert validated.degraded is True
    assert validated.outcome == "degraded_passthrough"
    assert validated.degraded_reason == "insufficient_audio"
    assert len(seen_calls) == 1
    assert seen_calls[0]["only"] == AudioPath.PROVIDER_STT_RADIENT
    assert seen_calls[0]["voice_lock"].mode == "off"
    # Verify the uploaded bytes are a valid 16 kHz mono 16-bit WAV matching our 400 ms PCM.
    assert len(seen_wavs) == 1
    with wave.open(io.BytesIO(seen_wavs[0]), "rb") as wav_in:
        assert wav_in.getnchannels() == 1
        assert wav_in.getsampwidth() == 2
        assert wav_in.getframerate() == 16_000
        assert wav_in.getnframes() == 16 * 400
    [row] = live.pool.remote.admissions
    assert row["text"] == "Open Steam"
    assert row["input_mode"] == "dictated"
    assert row["input_path"] == "radient_voice_lock_live"


@pytest.fixture
def short_pcm(live: Any, monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """Capture exactly which synthetic samples cross the unfiltered STT boundary."""
    import wave

    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    seen: list[bytes] = []

    async def transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        with wave.open(str(path), "rb") as wav:
            seen.append(wav.readframes(wav.getnframes()))
        return SttOutcome(
            text=f"short command {len(seen[-1]) // 2} samples",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="radient",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", transcribe)
    return seen


@pytest.mark.parametrize("first_verdict", ["insufficient_audio", "verified"])
def test_live_verdict_consumes_only_the_committed_short_burst(
    live: Any, short_pcm: list[bytes], first_verdict: str
) -> None:
    """The next command arrives while the previous verdict is still in flight."""
    from local_operator.stt.radient_live import AUDIO_HEADER_BYTES

    first, offset = _voiced_pcm_frames(duration_ms=280, sample_value=800)
    second, _ = _voiced_pcm_frames(duration_ms=320, start_offset_samples=offset, sample_value=1700)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in first:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        for _ in second:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        if first_verdict == "verified":
            await conn.send(verified(conn.session_id, 1, "first command"))
        else:
            await conn.send({"type": "status", "state": first_verdict, "episode_id": 1})
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 2})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 2})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 2})
        await conn.close(1000)

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in first:
            ws.send_bytes(frame)
        assert ws.receive_json()["state"] == "verifying"
        for frame in second:
            ws.send_bytes(frame)
        results = _collect_until(ws, lambda frame: frame["type"] == "session.closed")

    admitted = [(r["episode_id"], r["text"]) for r in results if r["type"] == "transcript.admitted"]
    first_text = "first command" if first_verdict == "verified" else "short command 4480 samples"
    assert sorted(admitted) == [(1, first_text), (2, "short command 5120 samples")]
    bursts = [second] if first_verdict == "verified" else [first, second]
    expected = [b"".join(f[AUDIO_HEADER_BYTES:] for f in burst) for burst in bursts]
    assert sorted(short_pcm) == sorted(expected)


@pytest.mark.parametrize("cue", ["filtered_bystander", "insufficient_audio"])
@pytest.mark.parametrize("has_transcript", [True, False])
def test_live_pre_gate_rejection_does_not_end_a_numbered_verification(
    live: Any, short_pcm: list[bytes], cue: str, has_transcript: bool
) -> None:
    """An unnumbered rejection neither claims the committed audio nor vetoes its transcript."""
    frames, _ = _voiced_pcm_frames(duration_ms=280)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send({"type": "status", "state": cue})
        if has_transcript:
            await conn.send(verified(conn.session_id, 1, "verified command"))
        else:
            # A subsequent numbered fallback request cannot resurrect rejected PCM.
            await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        await conn.close(1000)

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        results = _collect_until(ws, lambda frame: frame["type"] == "session.closed")

    assert results[1] == {"type": "status", "state": cue, "episode_id": None}
    assert short_pcm == []
    expected = ["verified command"] if has_transcript else []
    assert [r["text"] for r in live.pool.remote.admissions] == expected


@pytest.mark.parametrize("rejection", ["other_episode", "pre_gate", "pre_gate_idle"])
def test_live_unowned_rolling_audio_never_reaches_short_stt(
    live: Any, short_pcm: list[bytes], rejection: str
) -> None:
    """Only the committed and fresh commands can cross STT, never the burst between."""
    from local_operator.stt.radient_live import AUDIO_HEADER_BYTES

    _computer(live)
    first, offset = _voiced_pcm_frames(duration_ms=280, sample_value=800)
    rejected, offset = _voiced_pcm_frames(
        duration_ms=320, start_offset_samples=offset, sample_value=1700
    )
    fresh, _ = _voiced_pcm_frames(duration_ms=240, start_offset_samples=offset, sample_value=2500)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in first:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        for _ in rejected:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        if rejection == "other_episode":
            await conn.send({"type": "status", "state": "filtered_bystander", "episode_id": 2})
            await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        else:
            await conn.send(verified(conn.session_id, 1, "first"))
            # Wait for the receipt so the pre-gate rejection arrives after resolution.
            await conn.receive_until(lambda item: item == {"type": "session.flush"})
            if rejection == "pre_gate_idle":
                await conn.send({"type": "status", "state": "listening", "episode_id": 1})
            await conn.send({"type": "status", "state": "insufficient_audio"})
        for _ in fresh:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 3})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 3})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 3})
        await conn.close(1000)

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in first:
            ws.send_bytes(frame)
        assert ws.receive_json()["state"] == "verifying"
        for frame in rejected:
            ws.send_bytes(frame)
        if rejection == "other_episode":
            assert ws.receive_json()["state"] == "filtered_bystander"
        assert ws.receive_json()["type"] == "transcript.admitted"
        if rejection != "other_episode":
            ws.send_json({"type": "session.flush"})
            if rejection == "pre_gate_idle":
                assert ws.receive_json()["state"] == "listening"
            assert ws.receive_json().get("state") == "insufficient_audio"
        for frame in fresh:
            ws.send_bytes(frame)
        _collect_until(ws, lambda frame: frame["type"] == "session.closed")

    expected = [first, fresh] if rejection == "other_episode" else [fresh]
    assert short_pcm == [b"".join(f[AUDIO_HEADER_BYTES:] for f in burst) for burst in expected]
    assert len(live.pool.remote.admissions) == 2


@pytest.mark.parametrize("sequence", ["rejected", "queued", "admitted"])
def test_live_anonymous_verification_is_not_a_wildcard(
    live: Any, short_pcm: list[bytes], sequence: str
) -> None:
    """Missing IDs match each other, but can't rescue anonymously rejected PCM."""
    frames, _ = _voiced_pcm_frames(duration_ms=280)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying"})
        if sequence == "rejected":
            await conn.send({"type": "status", "state": "filtered_bystander", "episode_id": 1})
        else:
            transcript = verified(conn.session_id, 1, "verified once")
            del transcript["episode_id"]
            await conn.send(transcript)
            if sequence == "admitted":
                await conn.receive_until(lambda item: item == {"type": "session.flush"})
        await conn.send({"type": "status", "state": "insufficient_audio"})
        await conn.close(1000)

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json()["state"] == "verifying"
        if sequence == "admitted":
            assert ws.receive_json()["type"] == "transcript.admitted"
            stream = getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR)
            assert stream._verifying_watchdog_task is None
            ws.send_json({"type": "session.flush"})
        _collect_until(ws, lambda frame: frame["type"] == "session.closed")

    assert short_pcm == []
    expected = [] if sequence == "rejected" else ["verified once"]
    assert [r["text"] for r in live.pool.remote.admissions] == expected


@pytest.mark.parametrize("rotate", [False, True])
def test_live_replayed_verifying_keeps_pcm_and_deadline(
    live: Any, short_pcm: list[bytes], rotate: bool
) -> None:
    """Repeated status, locally or across a 1012, cannot replace a pending commit."""
    from local_operator.stt.radient_live import AUDIO_HEADER_BYTES

    frames, _ = _voiced_pcm_frames(duration_ms=280)
    cue = {"type": "status", "state": "verifying", "episode_id": 1}

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        if conn.index == 0:
            for _ in frames:
                await conn.receive_until(lambda item: isinstance(item, bytes))
            await conn.send(cue)
            await conn.receive_until(lambda item: item == {"type": "session.flush"})
            if rotate:
                await conn.close(1012, reason="server_shutdown", reconnect_after_ms=1)
                return
        await conn.send(cue)
        await conn.receive_until(lambda item: item == {"type": "session.flush"})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        await conn.close(1000)

    live.hub.scripts.extend([script, script])
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == cue
        stream = getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR)
        deadline = stream._turn_deadline_at
        assert deadline is not None
        ws.send_json({"type": "session.flush"})
        if rotate:
            assert ws.receive_json()["type"] == "session.reconnecting"
            assert ws.receive_json()["resumed"] is True
        assert ws.receive_json() == cue
        assert stream._turn_deadline_at == deadline
        ws.send_json({"type": "session.flush"})
        assert ws.receive_json()["type"] == "transcript.admitted"

    assert short_pcm == [b"".join(f[AUDIO_HEADER_BYTES:] for f in frames)]
    assert len(live.pool.remote.admissions) == 1


def test_live_late_episode_events_cannot_take_the_next_commands_audio(
    live: Any, short_pcm: list[bytes]
) -> None:
    """After a fallback admission, neither a late transcript nor unrelated statuses own #2."""
    from local_operator.stt.radient_live import AUDIO_HEADER_BYTES

    first, offset = _voiced_pcm_frames(duration_ms=280, sample_value=800)
    second, _ = _voiced_pcm_frames(duration_ms=320, start_offset_samples=offset, sample_value=1700)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in first:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        for _ in second:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 2})
        await conn.send(verified(conn.session_id, 1, "duplicate first command"))
        await conn.send({"type": "status", "state": "filtered_bystander", "episode_id": 1})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 3})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 2})
        await conn.close(1000)

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in first:
            ws.send_bytes(frame)
        assert ws.receive_json()["state"] == "verifying"
        assert ws.receive_json()["segment_seq"] == 1_000_001
        for frame in second:
            ws.send_bytes(frame)
        results = _collect_until(ws, lambda frame: frame["type"] == "session.closed")

    assert [r["episode_id"] for r in results if r["type"] == "transcript.admitted"] == [2]
    assert len(live.pool.remote.admissions) == 2
    assert short_pcm == [
        b"".join(f[AUDIO_HEADER_BYTES:] for f in burst) for burst in (first, second)
    ]


@pytest.mark.parametrize("hub_first", [False, True])
def test_live_overlapping_fallback_and_hub_transcript_dispatch_once(
    live: Any, monkeypatch: pytest.MonkeyPatch, hub_first: bool
) -> None:
    """A new speech cue must not orphan the prior generation's admission fence."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    started, release = threading.Event(), threading.Event()

    async def delayed(path: Path, **kwargs: Any) -> SttOutcome:
        started.set()
        assert await asyncio.to_thread(release.wait, 5)
        return SttOutcome(
            text="fallback first",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="radient",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", delayed)
    frames, offset = _voiced_pcm_frames(duration_ms=280)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        assert await asyncio.to_thread(started.wait, 5)
        # A replay while STT is still busy must not read an empty buffer and end #1.
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 2})
        if hub_first:
            await conn.send(verified(conn.session_id, 1, "hub first"))
        await conn.receive_until(lambda item: isinstance(item, bytes))
        if not hub_first:
            await conn.send(verified(conn.session_id, 1, "hub first"))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 2})
        await conn.send(verified(conn.session_id, 2, "second", episode_id=2))
        await conn.close(1000)

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        try:
            assert ws.receive_json()["state"] == "verifying"
            assert ws.receive_json()["state"] == "speech_detected"
            if not hub_first:
                release.set()
            assert ws.receive_json()["type"] == "transcript.admitted"
        finally:
            release.set()
        ws.send_bytes(audio(offset))
        _collect_until(ws, lambda frame: frame["type"] == "session.closed")

    assert [r["text"] for r in live.pool.remote.admissions] == [
        "hub first" if hub_first else "fallback first",
        "second",
    ]


def _onset_preroll_frames() -> tuple[list[bytes], int]:
    """2.3 s of buffered pre-roll with the speech onset (a loud marker) at 0.3 s.

    Mirrors the first live utterance (session b78fd6119b59): the 20.48 s
    companion pre-roll drained into the stream, speech started ~0.85 s after
    the hotkey, and the hub sat ~2 s behind the live edge when it flagged
    ``speech_detected``. Returns the frames plus the onset's byte offset in
    the buffered PCM16 payload.
    """
    import struct

    from local_operator.stt.radient_live import pack_audio_frame

    onset_samples = int(0.3 * 16_000)  # marker starts at 0.3 s = speech onset
    marker_samples = int(0.3 * 16_000)
    preroll_samples = int(2.3 * 16_000)  # total pre-roll before the live frames
    silence_after_marker = preroll_samples - onset_samples - marker_samples
    live_samples = int(0.6 * 16_000)
    samples = (
        [0] * onset_samples
        + [3000] * marker_samples
        + [0] * silence_after_marker
        + [2] * live_samples
    )
    chunk = 640  # 40 ms at 16 kHz
    frames: list[bytes] = []
    for offset in range(0, len(samples), chunk):
        pcm_chunk = samples[offset : offset + chunk]
        pcm = struct.pack(f"<{len(pcm_chunk)}h", *pcm_chunk)
        frames.append(pack_audio_frame(offset, pcm))
    return frames, onset_samples * 2


def test_first_utterance_preroll_keeps_speech_onset_for_fallback_stt(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session b78fd6119b59: the first utterance's onset sat ~2 s behind the live
    edge when ``speech_detected`` arrived, and the old 1.5 s pre-speech trim cut
    the onset — the fallback STT heard only the tail ("Go to Slack" -> "Black").
    The fallback WAV must still start at/before the onset marker.
    """
    import io
    import struct
    import wave

    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    seen_wavs: list[bytes] = []

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del kwargs
        seen_wavs.append(path.read_bytes())
        return SttOutcome(
            text="Go to Slack",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)
    frames, onset_byte_offset = _onset_preroll_frames()

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 3})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 3})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 3})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 3}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 3}
        admitted = ws.receive_json()
    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "Go to Slack"
    assert len(seen_wavs) == 1
    with wave.open(io.BytesIO(seen_wavs[0]), "rb") as wav_in:
        assert wav_in.getnframes() == 16 * 2900  # 2.3 s pre-roll + 0.6 s live
        payload = wav_in.readframes(wav_in.getnframes())
    assert payload[:onset_byte_offset] == bytes(onset_byte_offset)  # quiet lead-in intact
    assert struct.unpack_from("<h", payload, onset_byte_offset)[0] == 3000  # onset marker


@pytest.mark.asyncio
async def test_speech_detected_does_not_trim_pre_speech_onset_from_pcm_buffer(live: Any) -> None:
    """The ``speech_detected`` transition must leave the buffered pre-roll intact.

    A 2.3 s pre-roll with the onset marker at 0.3 s plus 0.6 s of live frames is
    ~2.9 s long; the removed 1.5 s pre-speech trim cut everything before 1.4 s
    and took the onset marker with it.
    """
    import struct

    from local_operator.stt import radient_live as rl

    fake_ws = SimpleNamespace(
        scope={"type": "websocket", "headers": [], "path_params": {}, "app": live.app},
        app=live.app,
        send_text=lambda _: None,
        close=lambda code=1000: None,
    )
    stream = desktop_voice._LiveStream(fake_ws, SESSION_A)  # type: ignore[arg-type]
    frames, onset_byte_offset = _onset_preroll_frames()
    for frame in frames:
        stream.append_pcm_frame(frame)
    assert stream.live_state == "listening"

    await desktop_voice._on_live_event(
        stream,
        fake_ws,  # type: ignore[arg-type]
        live.app.state.config_manager,
        rl.LiveStatus(state="speech_detected", episode_id=1),
    )
    assert stream.live_state == "speech_detected"
    snapshot = stream.take_pcm_snapshot()
    assert len(snapshot) == 16 * 2900 * 2
    assert struct.unpack_from("<h", snapshot, onset_byte_offset)[0] == 3000


# -- turn deadline (design §4.8): honest visible outcome, no orphan admission -----


def test_turn_watchdog_does_not_fire_while_fallback_stt_can_still_yield(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The turn deadline covers the WHOLE fallback STT stage (design §4.8: STT
    8 s). A fallback transcript that lands inside the deadline admits with no
    premature ``listening`` outcome — the watchdog used to fire at 1.5 s, ~6 s
    before a slow fallback transcript was admitted anyway."""
    import time

    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.9)

    async def slowish_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path, kwargs
        await asyncio.sleep(0.4)
        return SttOutcome(
            text="Open Steam",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", slowish_transcribe)
    frames, _ = _voiced_pcm_frames(duration_ms=400, sample_value=1500)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        started = time.monotonic()
        admitted = ws.receive_json()
        elapsed = time.monotonic() - started
    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "Open Steam"
    # Admitted once the STT yielded, inside the deadline — never after a
    # premature visible outcome.
    assert 0.35 <= elapsed < 0.9, f"fallback admission timing off: {elapsed:.2f}s"
    assert [row["text"] for row in live.pool.remote.admissions] == ["Open Steam"]


def test_turn_timeout_cancels_the_fallback_and_drops_its_transcript(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Trace 2026-12-25: the visible outcome fired at 1.5 s while the fallback STT
    was still running, and ~6 s later that episode's transcript was admitted as a
    turn anyway. Now the outcome fires only at the turn deadline, cancels the
    fallback spending it, and the late transcript is dropped: no orphan dispatch,
    no steer onto the operator's retry."""
    import time

    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.3)

    stt_started = threading.Event()
    stt_cancelled = threading.Event()

    async def hung_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path, kwargs
        stt_started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            stt_cancelled.set()
            raise
        return SttOutcome(
            text="Open Steam",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", hung_transcribe)
    frames, _ = _voiced_pcm_frames(duration_ms=400, sample_value=1500)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        assert await asyncio.to_thread(stt_started.wait, 5.0)
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        stream = getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR)
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        started = time.monotonic()
        outcome = ws.receive_json()
        elapsed = time.monotonic() - started
        assert outcome == {
            "type": "status",
            "state": "listening",
            "episode_id": 1,
            "reason": "turn_timeout",
        }
        assert stt_cancelled.wait(5.0), "fallback STT was not cancelled with the turn deadline"
        # Nothing else arrives for the ended turn: the next frame is the pong.
        time.sleep(0.2)
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 7}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 7}
        assert _wait_for(lambda: len(stream._fallback_tasks) == 0, timeout=3.0)

    assert 0.25 <= elapsed < 1.2, f"outcome timing off: {elapsed:.2f}s"
    assert live.pool.remote.admissions == []


def test_hub_transcript_after_turn_timeout_is_dropped_not_admitted(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """A hub transcript that lands after the turn deadline's visible outcome is
    not admitted as a turn: the client was already returned to listening."""
    import time

    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.2)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        # The transcript lands well past the turn deadline.
        await asyncio.sleep(0.4)
        await conn.send(verified(conn.session_id, 1, "late ghost turn", episode_id=1))
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        assert ws.receive_json() == {
            "type": "status",
            "state": "listening",
            "episode_id": 1,
            "reason": "turn_timeout",
        }
        # Past the late transcript: the next frame is the pong, nothing was admitted.
        time.sleep(0.3)
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 8}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 8}

    assert live.pool.remote.admissions == []


def test_late_hub_transcript_after_fallback_admission_dispatches_once(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """No double dispatch: once the fallback transcript admitted the turn, a hub
    transcript for that same episode arriving afterwards is dropped, not sent as
    a second turn / steer onto the first."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    async def instant_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path, kwargs
        return SttOutcome(
            text="Open Steam",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", instant_transcribe)
    frames, _ = _voiced_pcm_frames(duration_ms=400, sample_value=1500)
    admitted_seen = threading.Event()

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        assert await asyncio.to_thread(admitted_seen.wait, 5.0)
        # The hub's own transcript for the same episode arrives after admission.
        await conn.send(verified(conn.session_id, 1, "Open Steam", episode_id=1))
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        admitted = ws.receive_json()
        assert admitted["type"] == "transcript.admitted"
        assert admitted["segment_seq"] == 1000001
        admitted_seen.set()
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 9}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 9}

    assert [row["text"] for row in live.pool.remote.admissions] == ["Open Steam"]


# -- hub reconnect carries an open verifying turn (never a silent HUD reset) ----


def _collect_until(ws: Any, predicate: Any) -> list[dict[str, Any]]:
    """Read desktop frames until one satisfies ``predicate`` (inclusive)."""
    frames: list[dict[str, Any]] = []
    while True:
        frame = ws.receive_json()
        frames.append(frame)
        if predicate(frame):
            return frames


def _turn_timeout_outcomes(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [frame for frame in frames if frame.get("reason") == "turn_timeout"]


def test_hub_reconnect_during_verifying_still_ends_with_the_visible_timeout_outcome(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Gap B: the hub socket rotates right at speech end (1012 while verifying).

    The desktop WS stays up across ``session.reconnecting`` / ``session.ready``,
    so the open verifying turn is carried across the reconnect with its original
    deadline. When no transcript can arrive anymore (the resumed session has
    none), the turn ends with the visible ``listening`` + ``reason: turn_timeout``
    outcome the desktop renders as its retry note — never a silent HUD reset.
    """
    import time

    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.6)

    async def first(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.close(1012, reason="server_shutdown")

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        await conn.drain()

    live.hub.scripts.extend([first, second])
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        assert ws.receive_json()["type"] == "session.reconnecting"
        frames = _collect_until(ws, lambda f: f["type"] == "session.ready")
        assert frames[-1]["resumed"] is True
        time.sleep(1.0)  # past the 0.6 s turn deadline from speech end
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 11}))
        # Past the deadline the visible outcome is already queued ahead of the
        # pong; a silent drop would leave the pong as the next frame.
        frames += _collect_until(ws, lambda f: f["type"] == "pong")
    assert _turn_timeout_outcomes(frames) == [
        {
            "type": "status",
            "state": "listening",
            "episode_id": 1,
            "reason": "turn_timeout",
        }
    ]
    assert live.pool.remote.admissions == []


def test_hub_reconnect_while_fallback_stt_is_in_flight_still_ends_the_turn(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Gap B with the short-utterance fallback STT still in flight across the
    hub rotation: the carried verifying turn keeps its deadline, so an STT stage
    that outlives the budget still ends the turn visibly (and is cancelled)
    instead of vanishing behind the reconnect's HUD reset."""
    import time

    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.8)

    stt_started = threading.Event()
    stt_cancelled = threading.Event()

    async def hung_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path, kwargs
        stt_started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            stt_cancelled.set()
            raise
        return SttOutcome(
            text="Open Steam",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", hung_transcribe)
    frames, _ = _voiced_pcm_frames(duration_ms=400, sample_value=1500)

    async def first(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        assert await asyncio.to_thread(stt_started.wait, 5.0)
        await conn.close(1012, reason="server_shutdown")

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        await conn.drain()

    live.hub.scripts.extend([first, second])
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        assert ws.receive_json()["type"] == "session.reconnecting"
        seen = _collect_until(ws, lambda f: f["type"] == "session.ready")
        time.sleep(1.2)  # past the 0.8 s turn deadline from speech end
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 12}))
        seen += _collect_until(ws, lambda f: f["type"] == "pong")
        assert stt_cancelled.wait(5.0), "fallback STT was not cancelled with the turn deadline"
    assert _turn_timeout_outcomes(seen) == [
        {
            "type": "status",
            "state": "listening",
            "episode_id": 1,
            "reason": "turn_timeout",
        }
    ]
    assert live.pool.remote.admissions == []


def test_hub_reconnect_during_verifying_still_admits_the_transcript_once_when_resumed(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Gap B, preferred path: the rotated hub session re-delivers the pending
    transcript after the resume. The carried turn keeps its generation, so the
    transcript is admitted exactly once and no ``turn_timeout`` follows it."""
    import time

    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 1.2)

    async def first(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.close(1012, reason="server_shutdown")

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        await asyncio.sleep(0.1)
        await conn.send(verified(conn.session_id, 1, "open notes", episode_id=1))
        await conn.drain()

    live.hub.scripts.extend([first, second])
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        assert ws.receive_json()["type"] == "session.reconnecting"
        frames = _collect_until(ws, lambda f: f["type"] == "transcript.admitted")
        assert [f["type"] for f in frames] == ["session.ready", "transcript.admitted"]
        admitted = frames[-1]
        assert admitted["text"] == "open notes"
        assert admitted["episode_id"] == 1
        time.sleep(1.5)  # past the 1.2 s turn deadline: the turn already settled
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 13}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 13}
    assert [row["text"] for row in live.pool.remote.admissions] == ["open notes"]


@pytest.mark.parametrize("park_when", ["before_stt", "during_stt"])
def test_live_insufficient_audio_respects_v13_approval_pending(
    live: Any, monkeypatch: pytest.MonkeyPatch, park_when: str
) -> None:
    """V13: pending approval card blocks Stage B short-utterance fallback cleanly."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    if park_when == "before_stt":
        live.pool.remote.pending_gate = SimpleNamespace(kind="approval")

    stt_calls = 0

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        nonlocal stt_calls
        del path, kwargs
        stt_calls += 1
        if park_when == "during_stt":
            live.pool.remote.pending_gate = SimpleNamespace(kind="approval")
        return SttOutcome(
            text="yes approve it",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)
    frames, _ = _voiced_pcm_frames(duration_ms=320)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 2})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 2})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 2}
        # Quietly emits status: insufficient_audio — no error frame, stream stays open.
        assert ws.receive_json() == {
            "type": "status",
            "state": "insufficient_audio",
            "episode_id": 2,
        }
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 42}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 42}

    assert live.pool.remote.admissions == []
    assert live.pool.remote.gate_answers == []
    assert stt_calls == (0 if park_when == "before_stt" else 1)


def test_live_filtered_bystander_wipes_pcm_without_transcribing(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """filtered_bystander scrubs the buffered PCM so bystander audio is never transcribed."""
    from local_operator.server.dependencies import get_provider_auth_store

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    stt_calls = 0

    async def fail_if_called(path: Path, **kwargs: Any) -> Any:
        nonlocal stt_calls
        del path, kwargs
        stt_calls += 1
        raise AssertionError("STT must not be called on filtered_bystander")

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fail_if_called)
    frames, _ = _voiced_pcm_frames(duration_ms=400)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "filtered_bystander", "episode_id": 3})
        # Even if insufficient_audio immediately follows with no new speech, the
        # wiped buffer must not resurrect the bystander audio.
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 4})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {
            "type": "status",
            "state": "filtered_bystander",
            "episode_id": 3,
        }
        assert ws.receive_json() == {
            "type": "status",
            "state": "insufficient_audio",
            "episode_id": 4,
        }

    assert stt_calls == 0
    assert live.pool.remote.admissions == []


def test_live_insufficient_audio_stays_silent_under_fail_mode_closed(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit fail_mode='closed' forwards status: insufficient_audio without calling STT."""
    from local_operator.server.dependencies import get_provider_auth_store

    _choose(live, "radient")
    settings_io.write_setting(
        ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.fail_mode"], "closed"
    )
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    stt_calls = 0

    async def fail_if_called(path: Path, **kwargs: Any) -> Any:
        nonlocal stt_calls
        del path, kwargs
        stt_calls += 1
        raise AssertionError("STT must not be called under fail_mode='closed'")

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fail_if_called)
    frames, _ = _voiced_pcm_frames(duration_ms=400)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 5})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 5})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 5}
        assert ws.receive_json() == {
            "type": "status",
            "state": "insufficient_audio",
            "episode_id": 5,
        }

    assert stt_calls == 0
    assert live.pool.remote.admissions == []


@pytest.mark.parametrize("kind", ["too_short", "all_zero_silence"])
def test_live_insufficient_audio_skips_stt_for_tiny_or_silent_buffer(
    live: Any, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Buffers below 160 ms (5,120 B) or containing only zero samples skip STT."""
    from local_operator.server.dependencies import get_provider_auth_store

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    stt_calls = 0

    async def fail_if_called(path: Path, **kwargs: Any) -> Any:
        nonlocal stt_calls
        del path, kwargs
        stt_calls += 1
        raise AssertionError("STT must not be called on tiny or silent PCM")

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fail_if_called)
    frames, _ = (
        _voiced_pcm_frames(duration_ms=80, sample_value=1000)
        if kind == "too_short"
        else _voiced_pcm_frames(duration_ms=320, sample_value=0)
    )

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 6})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {
            "type": "status",
            "state": "insufficient_audio",
            "episode_id": 6,
        }

    assert stt_calls == 0
    assert live.pool.remote.admissions == []


def test_live_idle_silence_gap_prevents_stale_pre_gap_audio_bleed(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle audio.silence_gap trims stale pre-gap audio when the next episode starts."""
    import io
    import wave

    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    seen_wavs: list[bytes] = []

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del kwargs
        seen_wavs.append(path.read_bytes())
        return SttOutcome(
            text="Open Slack",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)

    stale_frames, offset_after_stale = _voiced_pcm_frames(
        duration_ms=600, start_offset_samples=0, sample_value=500
    )
    fresh_frames, _ = _voiced_pcm_frames(
        duration_ms=240, start_offset_samples=offset_after_stale + 16_000, sample_value=2200
    )

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in stale_frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.receive_until(
            lambda item: isinstance(item, dict) and item.get("type") == "audio.silence_gap"
        )
        for _ in fresh_frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 9})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in stale_frames:
            ws.send_bytes(frame)
        ws.send_text(
            json.dumps(
                {
                    "type": "audio.silence_gap",
                    "duration_ms": 1000,
                    "pcm_offset_samples": offset_after_stale + 16_000,
                }
            )
        )
        for frame in fresh_frames:
            ws.send_bytes(frame)
        admitted = ws.receive_json()

    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "Open Slack"
    assert len(seen_wavs) == 1
    with wave.open(io.BytesIO(seen_wavs[0]), "rb") as wav_in:
        # Only the 240 ms post-gap burst was transcribed, not the 600 ms stale pre-gap audio.
        assert wav_in.getnframes() == 16 * 240


def test_live_trailing_silence_gap_before_insufficient_audio_preserves_short_burst(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trailing audio.silence_gap right after a short command preserves the burst for fallback."""
    import io
    import wave

    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    seen_wavs: list[bytes] = []

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del kwargs
        seen_wavs.append(path.read_bytes())
        return SttOutcome(
            text="Open Steam",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)

    short_frames, offset_after_short = _voiced_pcm_frames(
        duration_ms=320, start_offset_samples=0, sample_value=1800
    )

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in short_frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.receive_until(
            lambda item: isinstance(item, dict) and item.get("type") == "audio.silence_gap"
        )
        await conn.send({"type": "status", "state": "verifying", "episode_id": 10})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 10})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in short_frames:
            ws.send_bytes(frame)
        ws.send_text(
            json.dumps(
                {
                    "type": "audio.silence_gap",
                    "duration_ms": 400,
                    "pcm_offset_samples": offset_after_short,
                }
            )
        )
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 10}
        admitted = ws.receive_json()

    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "Open Steam"
    assert len(seen_wavs) == 1
    with wave.open(io.BytesIO(seen_wavs[0]), "rb") as wav_in:
        assert wav_in.getnframes() == 16 * 320


def test_live_disconnect_cancels_in_flight_insufficient_audio_fallback_cleanly(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disconnecting cancels any in-flight insufficient_audio fallback task with zero admissions."""
    from local_operator.server.dependencies import get_provider_auth_store

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    started = threading.Event()
    cancelled = threading.Event()

    async def slow_transcribe(path: Path, **kwargs: Any) -> Any:
        del path, kwargs
        started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", slow_transcribe)
    frames, _ = _voiced_pcm_frames(duration_ms=320)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 11})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 11})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 11}
        assert started.wait(5), "fallback task did not start"
        # Closing the context disconnects the desktop WS mid-fallback.

    assert cancelled.wait(5), "in-flight fallback task was not cancelled on disconnect"
    assert live.pool.remote.admissions == []


def test_live_insufficient_audio_fallback_error_is_quiet_and_keeps_stream_open(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing fallback STT call quietly emits status: insufficient_audio without error frames."""
    from local_operator.server.dependencies import get_provider_auth_store

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    async def broken_transcribe(path: Path, **kwargs: Any) -> Any:
        del path, kwargs
        raise RuntimeError("transient stt boom")

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", broken_transcribe)
    frames, _ = _voiced_pcm_frames(duration_ms=320)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 12})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 12})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 12}
        assert ws.receive_json() == {
            "type": "status",
            "state": "insufficient_audio",
            "episode_id": 12,
        }
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 99}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 99}

    assert live.pool.remote.admissions == []


def test_live_back_to_back_insufficient_audio_same_episode_id_both_admit(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 MAJOR-1: two short commands in the same hysteresis episode_id get distinct
    request_ids and both admit cleanly without 409 collision or silent replay dedupe."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    transcripts = iter(["Open Steam", "Open Slack"])

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path, kwargs
        return SttOutcome(
            text=next(transcripts),
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)

    first_frames, next_offset = _voiced_pcm_frames(
        duration_ms=280, start_offset_samples=0, sample_value=1400
    )
    second_frames, _ = _voiced_pcm_frames(
        duration_ms=280, start_offset_samples=next_offset, sample_value=1900
    )

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in first_frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 15})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 15})
        for _ in second_frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 15})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 15})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in first_frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 15}
        first_admitted = ws.receive_json()
        for frame in second_frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 15}
        second_admitted = ws.receive_json()

    assert first_admitted["type"] == "transcript.admitted"
    assert first_admitted["text"] == "Open Steam"
    assert second_admitted["type"] == "transcript.admitted"
    assert second_admitted["text"] == "Open Slack"
    assert first_admitted["segment_seq"] != second_admitted["segment_seq"]
    assert first_admitted["admission"]["command_id"] != second_admitted["admission"]["command_id"]
    assert [row["text"] for row in live.pool.remote.admissions] == ["Open Steam", "Open Slack"]
    assert len({row["command_id"] for row in live.pool.remote.admissions}) == 2


def test_live_transcript_resets_state_so_ep1_tail_never_bleeds_into_ep2(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 MAJOR-3: LiveTranscript resets live_state to 'listening' so trailing Ep1 tail
    followed by audio.silence_gap is discarded before Ep2's insufficient_audio fallback."""
    import io
    import wave

    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    seen_wavs: list[bytes] = []

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del kwargs
        seen_wavs.append(path.read_bytes())
        return SttOutcome(
            text="Open Steam",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)

    ep1_frames, off1 = _voiced_pcm_frames(duration_ms=200, start_offset_samples=0, sample_value=800)
    ep1_tail_frames, off2 = _voiced_pcm_frames(
        duration_ms=600, start_offset_samples=off1, sample_value=400
    )
    ep2_frames, _ = _voiced_pcm_frames(
        duration_ms=240, start_offset_samples=off2 + 16_000, sample_value=2400
    )

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in ep1_frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send(verified(conn.session_id, 1, "check the logs"))
        # Hub does NOT emit status: listening before Ep1 trailing tail + silence_gap arrive.
        for _ in ep1_tail_frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.receive_until(
            lambda item: isinstance(item, dict) and item.get("type") == "audio.silence_gap"
        )
        for _ in ep2_frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 2})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 2})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in ep1_frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        ep1_admitted = ws.receive_json()
        assert ep1_admitted["type"] == "transcript.admitted"
        assert ep1_admitted["text"] == "check the logs"

        # Now send Ep1 trailing squelch tail, then silence_gap, then Ep2 short burst.
        for frame in ep1_tail_frames:
            ws.send_bytes(frame)
        ws.send_text(
            json.dumps(
                {
                    "type": "audio.silence_gap",
                    "duration_ms": 1000,
                    "pcm_offset_samples": off2 + 16_000,
                }
            )
        )
        for frame in ep2_frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 2}
        ep2_admitted = ws.receive_json()

    assert ep2_admitted["type"] == "transcript.admitted"
    assert ep2_admitted["text"] == "Open Steam"
    assert len(seen_wavs) == 1
    with wave.open(io.BytesIO(seen_wavs[0]), "rb") as wav_in:
        # Only Ep2's 240 ms PCM reached unfiltered STT; Ep1's 600 ms tail was discarded.
        assert wav_in.getnframes() == 16 * 240


def test_live_insufficient_audio_admits_when_speech_provider_unset(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Short command insufficient_audio falls back to Radient STT when speech.provider is unset."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome
    from local_operator.voice import provider as speech_provider

    assert speech_provider.configured_provider(live.root) is None
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    seen_calls: list[dict[str, Any]] = []

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path
        seen_calls.append(dict(kwargs))
        return SttOutcome(
            text="Open Slack.",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="radient",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)

    frames, _ = _voiced_pcm_frames(duration_ms=400, sample_value=1600)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 20})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 20})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 20})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 20}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 20}
        admitted = ws.receive_json()

    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "Open Slack."
    assert admitted["episode_id"] == 20
    iso = admitted["speaker_isolation"]
    assert iso["applied"] is False
    assert iso["degraded"] is True
    assert iso["outcome"] == "degraded_passthrough"
    assert iso["degraded_reason"] == "insufficient_audio"
    assert len(seen_calls) == 1
    assert seen_calls[0]["only"] == AudioPath.PROVIDER_STT_RADIENT
    assert seen_calls[0]["voice_lock"].mode == "off"
    [row] = live.pool.remote.admissions
    assert row["text"] == "Open Slack."


def test_live_insufficient_audio_closed_mode_refuses_when_speech_provider_unset(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fail_mode='closed' still refuses insufficient_audio without fallback when provider=None."""
    from local_operator.voice import provider as speech_provider

    assert speech_provider.configured_provider(live.root) is None
    settings_io.write_setting(
        ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.fail_mode"], "closed"
    )

    called = False

    async def forbid_stt(path: Path, **kwargs: Any) -> Any:
        nonlocal called
        del path, kwargs
        called = True
        raise AssertionError("STT must not run under fail_mode='closed'")

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", forbid_stt)

    frames, _ = _voiced_pcm_frames(duration_ms=400, sample_value=1600)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 21})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 21})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 21})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 21}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 21}
        assert ws.receive_json() == {
            "type": "status",
            "state": "insufficient_audio",
            "episode_id": 21,
        }

    assert called is False
    assert live.pool.remote.admissions == []


def test_live_listening_suppressed_during_fallback_while_speech_detected_flows(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Premature status: listening during active fallback is suppressed, while
    speech_detected still flows immediately and transcript.admitted lands cleanly."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome
    from local_operator.voice import provider as speech_provider

    assert speech_provider.configured_provider(live.root) is None
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    stt_started = threading.Event()
    release_stt = threading.Event()

    async def slow_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path, kwargs
        stt_started.set()
        while not release_stt.is_set():
            await asyncio.sleep(0.01)
        return SttOutcome(
            text="Open Slack.",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="radient",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", slow_transcribe)

    frames, _ = _voiced_pcm_frames(duration_ms=400, sample_value=1600)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 31})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 31})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 31})
        assert await asyncio.to_thread(stt_started.wait, 5.0)
        # Hub returns to idle listening while fallback STT is still in flight -> must NOT
        # flicker the UI back to listening; subsequent speech_detected MUST still flow!
        await conn.send({"type": "status", "state": "listening", "episode_id": 31})
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 32})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 31}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 31}
        # Next frame MUST be speech_detected(32), NOT premature listening(31)!
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 32}
        release_stt.set()
        admitted = ws.receive_json()

    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "Open Slack."
    assert admitted["episode_id"] == 31


def test_pinned_live_to_stage_a_handoff_defaults_to_radient_when_provider_unset(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pinned live->Stage A fallback (require_voiceprint='true') resolves to Radient STT
    when speech.provider is unset, while plain Stage A still returns 409 voice_provider_unset."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt.cascade import AudioPath, SttOutcome
    from local_operator.stt.voice_lock import SpeakerIsolationResult
    from local_operator.voice import provider as speech_provider

    assert speech_provider.configured_provider(live.root) is None
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    calls: list[dict[str, Any]] = []

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path
        calls.append(dict(kwargs))
        return SttOutcome(
            text="Open Slack.",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            speaker_isolation=SpeakerIsolationResult(
                applied=True, mode="voiceprint", outcome="matched"
            ),
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)

    # 1. Plain Stage A (no require_voiceprint) with provider unset still refuses 409.
    plain = live.client.post(
        "/v1/desktop/voice/utterance",
        headers=AUTH,
        data={"session_id": SESSION_A, "request_id": str(uuid.uuid4())},
        files={"file": ("plain.wav", _wav_bytes(), "audio/wav")},
    )
    assert plain.status_code == 409
    assert plain.json()["detail"]["code"] == "voice_provider_unset"
    assert calls == []

    # 2. Live stream closes with stage_a fallback -> pinned handoff resolves to Radient STT.
    live.hub.mint_refusals.append((501, "live_transcription_disabled"))
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert _closed(ws)[0]["fallback"] == "stage_a"

    handoff = live.client.post(
        "/v1/desktop/voice/utterance",
        headers=AUTH,
        data={
            "session_id": SESSION_A,
            "request_id": str(uuid.uuid4()),
            "require_voiceprint": "true",
        },
        files={"file": ("handoff.wav", _wav_bytes(), "audio/wav")},
    )
    assert handoff.status_code == 200
    assert len(calls) == 1
    assert calls[0]["only"] == AudioPath.PROVIDER_STT_RADIENT
    assert calls[0]["voice_lock"].is_voiceprint is True
    assert [row["text"] for row in live.pool.remote.admissions] == ["Open Slack."]


def test_live_handoff_refuses_provider_unset_when_voice_lock_is_off(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When speech.provider is unset AND stt.voice_lock.mode='off', /voice/live
    populates _LIVE_FALLBACK_ATTR on 4409 fallback='stage_a', but /voice/utterance
    with require_voiceprint='true' must still refuse 409 voice_provider_unset."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.voice import provider as speech_provider

    assert speech_provider.configured_provider(live.root) is None
    settings_io.write_setting(
        ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.mode"], "off"
    )
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    called = False

    async def forbid_stt(path: Path, **kwargs: Any) -> Any:
        nonlocal called
        del path, kwargs
        called = True
        raise AssertionError("STT must not run when provider is unset and voice_lock is off")

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", forbid_stt)

    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        frame, closed_with = _closed(ws)
    assert closed_with == 4409
    assert frame["reason"] == "voice_lock_not_configured"
    assert frame["fallback"] == "stage_a"
    assert getattr(live.app.state, desktop_voice._LIVE_FALLBACK_ATTR, None) is not None

    refused = live.client.post(
        "/v1/desktop/voice/utterance",
        headers=AUTH,
        data={
            "session_id": SESSION_A,
            "request_id": str(uuid.uuid4()),
            "require_voiceprint": "true",
        },
        files={"file": ("handoff-off.wav", _wav_bytes(), "audio/wav")},
    )
    assert refused.status_code == 409
    assert refused.json()["detail"]["code"] == "voice_provider_unset"
    assert called is False
    assert live.pool.remote.admissions == []


def test_computer_voiceprint_stage_a_fail_open_defaults_to_radient_when_provider_unset(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Computer session with voiceprint lock and unset speech.provider succeeds on
    Stage A POST /v1/desktop/voice/utterance WITHOUT require_voiceprint='true',
    using AudioPath.PROVIDER_STT_RADIENT and voice_lock.is_voiceprint=True."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt.cascade import AudioPath, SttOutcome
    from local_operator.stt.voice_lock import SpeakerIsolationResult
    from local_operator.voice import provider as speech_provider

    _computer(live)
    assert speech_provider.configured_provider(live.root) is None
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    calls: list[dict[str, Any]] = []

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path
        calls.append(dict(kwargs))
        return SttOutcome(
            text="Open Slack.",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            speaker_isolation=SpeakerIsolationResult(
                applied=True, mode="voiceprint", outcome="matched"
            ),
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)

    resp = live.client.post(
        "/v1/desktop/voice/utterance",
        headers=AUTH,
        data={"session_id": SESSION_A, "request_id": str(uuid.uuid4())},
        files={"file": ("computer-stage-a.wav", _wav_bytes(), "audio/wav")},
    )
    assert resp.status_code == 200, resp.text
    assert len(calls) == 1
    assert calls[0]["only"] == AudioPath.PROVIDER_STT_RADIENT
    assert calls[0]["voice_lock"].is_voiceprint is True
    assert [row["text"] for row in live.pool.remote.admissions] == ["Open Slack."]


def test_computer_stage_a_refuses_provider_unset_when_voice_lock_is_off(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Computer session with speech.provider=None and voice_lock.mode='off' still
    refuses Stage A POST /v1/desktop/voice/utterance with 409 voice_provider_unset."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.voice import provider as speech_provider

    _computer(live)
    assert speech_provider.configured_provider(live.root) is None
    settings_io.write_setting(
        ConfigManager(live.root), settings_io.BY_KEY["stt.voice_lock.mode"], "off"
    )
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    called = False

    async def forbid_stt(path: Path, **kwargs: Any) -> Any:
        nonlocal called
        del path, kwargs
        called = True
        raise AssertionError("STT must not run when provider is unset and voice_lock is off")

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", forbid_stt)

    resp = live.client.post(
        "/v1/desktop/voice/utterance",
        headers=AUTH,
        data={"session_id": SESSION_A, "request_id": str(uuid.uuid4())},
        files={"file": ("computer-off.wav", _wav_bytes(), "audio/wav")},
    )
    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "voice_provider_unset"
    assert called is False
    assert live.pool.remote.admissions == []


def test_non_computer_voiceprint_stage_a_still_refuses_provider_unset(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-computer session with speech.provider=None and voice_lock.mode='voiceprint'
    still refuses plain Stage A POST /v1/desktop/voice/utterance with 409 voice_provider_unset."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.voice import provider as speech_provider

    assert speech_provider.configured_provider(live.root) is None
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    called = False

    async def forbid_stt(path: Path, **kwargs: Any) -> Any:
        nonlocal called
        del path, kwargs
        called = True
        raise AssertionError("STT must not run for plain non-computer Stage A with provider unset")

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", forbid_stt)

    resp = live.client.post(
        "/v1/desktop/voice/utterance",
        headers=AUTH,
        data={"session_id": SESSION_A, "request_id": str(uuid.uuid4())},
        files={"file": ("chat-voiceprint.wav", _wav_bytes(), "audio/wav")},
    )
    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "voice_provider_unset"
    assert called is False
    assert live.pool.remote.admissions == []


# -- short owner-ACK budget for live admission ------------------------------------


def test_live_owner_ack_budget_keeps_the_visible_receipt_sub_second() -> None:
    """The live ACK budget is the gate on the HUD's first visible reaction.

    ``_admit_live`` sends ``transcript.admitted`` (desktop: ``admitted`` ->
    ``dispatch`` -> ``working_applied`` -> ``first_hud``) only after ``_admit``
    returns, and a slow owner stretches ``_admit`` by the whole budget.
    Measured 2026-12-27 12:07 (host load 41-78): budget 2.0 s, admission
    returned at 2.04 s with ``status=queued`` -> ``working_applied`` 24.766 /
    ``first_hud`` 24.831 = 2.2 s after speech end (22.613). The words are
    already durable in the inbox on expiry (at-most-once by command id), so
    the budget only bounds the answer's latency and must stay well inside the
    1-2 s target after speech end.
    """
    assert (
        0 < desktop_voice._LIVE_OWNER_ACK_TIMEOUT_S <= 0.75
    ), desktop_voice._LIVE_OWNER_ACK_TIMEOUT_S


def test_busy_owner_answers_queued_inside_the_short_live_ack_budget(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-12-25: a loaded host's late ack stalled "Open Slack." for 15.1 s.

    Live voice hands the owner its OWN short ack budget
    (``desktop_voice._LIVE_OWNER_ACK_TIMEOUT_S``) instead of the generic 15 s
    ``attach_client.ACK_TIMEOUT_S``: the owner here does not acknowledge inside
    it, ``OwnerAckTimeout`` reaches the existing ``_queue_or_refuse`` inbox
    spool, and the desktop gets ``transcript.admitted`` with
    ``admission.status == 'queued'`` (never an ``admission_timeout`` refusal)
    well inside the generic envelope. The words then land exactly once: one
    spooled inbox row, one owner op, and a re-delivery of the same segment
    replays the queued receipt instead of reaching the owner or spooling again.
    """
    from local_operator.mobile.attach_client import OwnerAckTimeout
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.inbox import (
        SOURCE_USER,
        SPOOL_RECEIPT_LIVE,
        peek_inbox,
    )
    from local_operator.session.runtime.types import (
        LIVE_INBOX_CAPABILITY,
        SessionRecord,
    )

    # A running owner that drains its inbox live: the spool is honest only for one.
    registry.publish(
        SessionRecord(
            pid=os.getpid(),
            kind="tui",
            session_id=SESSION_A,
            conversation_name="busy live-voice owner",
            cwd=str(live.root),
            model_label="test/model",
            control_port=1,
            control_key="synthetic-key",
            capabilities=[LIVE_INBOX_CAPABILITY],
        ),
        live.root,
    )
    release = threading.Event()  # set only after the queued receipt: the owner frees up
    owner_calls: list[dict[str, Any]] = []

    async def busy_owner(
        text: str, *, command_id: str, steer: bool = False, **fields: Any
    ) -> tuple[str, bool]:
        owner_calls.append({"text": text, "command_id": command_id, "steer": steer, **fields})
        budget = fields.get("ack_timeout_s")
        if release.is_set():
            return ("prompt admitted", False)
        # Live voice must hand its OWN short budget; a missing override would
        # silently re-arm the 15 s stall this cell exists for.
        assert isinstance(budget, (int, float)), budget
        assert budget == desktop_voice._LIVE_OWNER_ACK_TIMEOUT_S, budget
        loop = asyncio.get_running_loop()
        deadline = loop.time() + float(budget)
        while not release.is_set() and loop.time() < deadline:
            await asyncio.sleep(0.02)
        if not release.is_set():
            raise OwnerAckTimeout(f"owner did not answer 'prompt' within {float(budget):g}s")
        return ("prompt admitted", False)

    monkeypatch.setattr(live.pool.remote, "admit_prompt", busy_owner)

    async def deliver(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        frame = verified(conn.session_id, 1, "open slack")
        frame["dedupe_key"] = "vls_busy:1"
        await conn.send(frame)
        await conn.drain()

    live.hub.scripts.append(deliver)
    started = time.monotonic()
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        admitted = ws.receive_json()
        elapsed = time.monotonic() - started
    assert admitted["type"] == "transcript.admitted"
    admission = admitted["admission"]
    assert admission["status"] == "queued"
    assert admission["detail"] == SPOOL_RECEIPT_LIVE
    assert admission["command_id"] == live_request_id("vls_busy:1")
    # Answered inside the short budget — the generic 15 s envelope would still
    # be waiting here (the bound is generous for a loaded host, far below 15 s).
    assert elapsed < 8.0, elapsed

    [row] = peek_inbox(live.root / "sessions" / SESSION_A)
    assert (row.text, row.source, row.command_id, row.mode) == (
        "open slack",
        SOURCE_USER,
        admission["command_id"],
        "mailbox",
    )
    assert [call["text"] for call in owner_calls] == ["open slack"]
    assert owner_calls[0]["ack_timeout_s"] == desktop_voice._LIVE_OWNER_ACK_TIMEOUT_S

    # The owner frees up and the SAME segment is re-delivered (a 1012 rotation):
    # the receipt journal replays the queued receipt — no second owner op, no
    # second inbox row. The words land exactly once.
    release.set()
    live.hub.scripts.append(deliver)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        again = ws.receive_json()
    assert again["type"] == "transcript.admitted"
    assert again["admission"]["status"] == "queued"
    assert again["admission"]["replayed"] is True
    assert len(owner_calls) == 1
    assert len(peek_inbox(live.root / "sessions" / SESSION_A)) == 1


@pytest.mark.asyncio
async def test_admit_prompt_ack_timeout_reaches_the_frame_waiter_only() -> None:
    """``ack_timeout_s`` is a local waiter deadline: never a wire field."""
    from local_operator.mobile.attach_client import ACK_TIMEOUT_S
    from local_operator.session.attached import AttachedSession

    class _Client:
        connected = True
        _auto_steer_supported = False

        def __init__(self) -> None:
            self.calls: list[tuple[str, float, dict[str, Any]]] = []

        async def request_ack_with_duplicate(
            self, op: str, *, deadline_s: float = ACK_TIMEOUT_S, **fields: Any
        ) -> tuple[str, bool]:
            self.calls.append((op, deadline_s, fields))
            return ("prompt admitted", False)

    async def _bound() -> None:
        return None

    session = AttachedSession.__new__(AttachedSession)
    client = _Client()
    session._client = client  # type: ignore[assignment]
    session._ensure_bound = _bound  # type: ignore[method-assign]
    await session.admit_prompt("open slack", command_id="c1", images=[], ack_timeout_s=2.0)
    await session.admit_prompt("typed words", command_id="c2", images=[])
    (op1, deadline1, fields1), (op2, deadline2, fields2) = client.calls
    assert op1 == op2 == "prompt"
    assert deadline1 == 2.0
    assert "ack_timeout_s" not in fields1 and "deadline_s" not in fields1
    assert fields1["text"] == "open slack"
    # No override: the generic envelope (15 s) is unchanged for every other caller.
    assert deadline2 == ACK_TIMEOUT_S
    assert fields2["text"] == "typed words"
