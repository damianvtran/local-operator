"""Parallel FIFO admission queue, timeout, watchdog, and suppressed-listening tests
for ``WS /v1/desktop/voice/live``.

Covers the four Stage B live loopback fixes in ``local_operator/server/routes/desktop_voice.py``:
1. Non-blocking ordered FIFO admission queue (``_admit_queue`` + ``_admit_worker_task``)
   so slow ``messages_route`` admissions never stall ``client.events()`` or parallel speech.
2. Bounded admission timeout (``_LIVE_ADMIT_TIMEOUT_S``) emitting 504 ``admission_timeout``
   and immediately draining the next queued utterance.
3. One turn deadline (design §4.8: STT 8 s; every stage has a deadline; a
   visible outcome must mean the turn is over): the watchdog armed at
   ``verifying`` (``_LIVE_TURN_DEADLINE_S`` = ``_LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S``)
   hands the client a visible ``listening`` + ``reason: turn_timeout`` outcome
   only when no transcript can arrive anymore, cancels the fallback STT still
   spending that budget, and a transcript that still lands for the ended turn
   is dropped (never admitted as a ghost turn or a steer onto the next ask).
4. Suppressed ``listening`` recovery once ``insufficient_audio`` fallbacks (up to 4 concurrent)
   and queued admissions drain, plus leak-free teardown of all stream-owned background tasks.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.mobile import attach_client
from local_operator.server.routes import desktop_voice
from local_operator.stt.radient_live import LiveReady, LiveTranscript, live_request_id
from local_operator.stt.voice_lock import SpeakerIsolationResult
from tests.unit.server.test_desktop_voice import SESSION_A, _choose
from tests.unit.server.test_desktop_voice_live import (
    AUTH,
    _closed,
    _url,
    _voiced_pcm_frames,
    _wait_for,
)
from tests.unit.server.test_desktop_voice_live import (  # noqa: F401 - fixture reuse
    live as live,
)
from tests.unit.stt.fake_radient_live import FakeConn, audio, verified


def test_parallel_non_blocking_admission_preserves_fifo_order(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Slow _admit on utterance #1 must NOT block phrase #2's Hub events;
    both utterances emit transcript.admitted in strict FIFO order."""
    orig_admit = desktop_voice._admit
    first_entered = threading.Event()
    release_first = threading.Event()
    admit_order: list[str] = []

    async def gated_admit(
        request: Any,
        session_id: str,
        request_id: str,
        text: str,
        path: str | None,
        *,
        check_card: bool = False,
        capture: Any = None,
        owner_ack_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        admit_order.append(text)
        if text == "first phrase":
            first_entered.set()
            while not release_first.is_set():
                await asyncio.sleep(0.01)
        return await orig_admit(
            request,
            session_id,
            request_id,
            text,
            path,
            check_card=check_card,
            capture=capture,
            owner_ack_timeout_s=owner_ack_timeout_s,
        )

    monkeypatch.setattr(desktop_voice, "_admit", gated_admit)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        # Phrase #1 arrives and enters the slow admission worker.
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send(verified(conn.session_id, 1, "first phrase", episode_id=1))
        await conn.send({"type": "status", "state": "listening", "episode_id": 1})
        assert await asyncio.to_thread(first_entered.wait, 5.0)
        # While phrase #1 is STILL blocked inside _admit, phrase #2's events must
        # flow through client.events() and reach desktop immediately.
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 2})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 2})
        await conn.send(verified(conn.session_id, 2, "second phrase", episode_id=2))
        await conn.send({"type": "status", "state": "listening", "episode_id": 2})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        # All phrase #1 and phrase #2 status frames arrive BEFORE phrase #1's
        # admission gate is released — proving client.events() never stalled.
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "listening", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 2}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 2}
        assert ws.receive_json() == {"type": "status", "state": "listening", "episode_id": 2}

        # Still only phrase #1 has entered _admit (strict FIFO, not concurrent admission).
        assert admit_order == ["first phrase"]
        release_first.set()

        admitted_1 = ws.receive_json()
        admitted_2 = ws.receive_json()

    assert admitted_1["type"] == "transcript.admitted"
    assert admitted_1["segment_seq"] == 1
    assert admitted_1["episode_id"] == 1
    assert admitted_1["text"] == "first phrase"
    assert admitted_2["type"] == "transcript.admitted"
    assert admitted_2["segment_seq"] == 2
    assert admitted_2["episode_id"] == 2
    assert admitted_2["text"] == "second phrase"
    assert admit_order == ["first phrase", "second phrase"]
    assert [row["text"] for row in live.pool.remote.admissions] == [
        "first phrase",
        "second phrase",
    ]


def test_bounded_admission_timeout_refuses_504_and_drains_next_utterance(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """An _admit exceeding _LIVE_ADMIT_TIMEOUT_S emits 504 admission_timeout
    (with text=None) and immediately drains the next queued utterance."""
    assert desktop_voice._LIVE_ADMIT_TIMEOUT_S > attach_client.ACK_TIMEOUT_S
    orig_admit = desktop_voice._admit
    # Warm the SQLite receipt store once so slow CI disk fsync never eats into
    # utterance #2's timeout budget under heavy host load.
    desktop_voice.receipts(SimpleNamespace(app=live.app))  # type: ignore[arg-type]
    monkeypatch.setattr(desktop_voice, "_LIVE_ADMIT_TIMEOUT_S", 0.5)

    async def slow_first_admit(
        request: Any,
        session_id: str,
        request_id: str,
        text: str,
        path: str | None,
        *,
        check_card: bool = False,
        capture: Any = None,
        owner_ack_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        if text == "wedged first phrase":
            await asyncio.sleep(5.0)
        return await orig_admit(
            request,
            session_id,
            request_id,
            text,
            path,
            check_card=check_card,
            capture=capture,
            owner_ack_timeout_s=owner_ack_timeout_s,
        )

    monkeypatch.setattr(desktop_voice, "_admit", slow_first_admit)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send(verified(conn.session_id, 1, "wedged first phrase", episode_id=1))
        await conn.send(verified(conn.session_id, 2, "queued second phrase", episode_id=2))
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        refused = ws.receive_json()
        admitted = ws.receive_json()

    assert refused["type"] == "transcript.refused"
    assert refused["segment_seq"] == 1
    assert refused["episode_id"] == 1
    assert refused["status"] == 504
    assert refused["code"] == "admission_timeout"
    assert "detail" not in refused
    assert "text" in refused and refused["text"] is None
    assert "wedged first phrase" not in json.dumps(refused)

    assert admitted["type"] == "transcript.admitted"
    assert admitted["segment_seq"] == 2
    assert admitted["episode_id"] == 2
    assert admitted["text"] == "queued second phrase"
    assert [row["text"] for row in live.pool.remote.admissions] == ["queued second phrase"]


def test_admit_timeout_resolves_dangling_viewer_acknowledgement(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """When outer _LIVE_ADMIT_TIMEOUT_S cancels messages_route after it published
    admission.accepted, _admit_live resolves the viewer ack via
    announce_admission_failure so mounted viewers never hang."""
    assert desktop_voice._LIVE_ADMIT_TIMEOUT_S > attach_client.ACK_TIMEOUT_S
    desktop_voice.receipts(SimpleNamespace(app=live.app))  # type: ignore[arg-type]
    monkeypatch.setattr(desktop_voice, "_LIVE_ADMIT_TIMEOUT_S", 0.35)

    announced_calls: list[dict[str, Any]] = []
    failed_calls: list[dict[str, Any]] = []

    async def fake_announce(session_id: str, *, request_id: str, mode: str) -> bool:
        announced_calls.append({"session_id": session_id, "request_id": request_id, "mode": mode})
        return True

    async def fake_announce_failure(
        session_id: str, *, request_id: str, mode: str, detail: str
    ) -> bool:
        failed_calls.append(
            {"session_id": session_id, "request_id": request_id, "mode": mode, "detail": detail}
        )
        return True

    orig_admit_prompt = live.pool.remote.admit_prompt

    async def hanging_first_prompt(text: str, **kwargs: Any) -> tuple[str, bool]:
        if text == "hang inside owner":
            await asyncio.sleep(5.0)
        return await orig_admit_prompt(text, **kwargs)

    monkeypatch.setattr(live.pool, "announce_admission", fake_announce)
    monkeypatch.setattr(live.pool, "announce_admission_failure", fake_announce_failure)
    monkeypatch.setattr(live.pool.remote, "admit_prompt", hanging_first_prompt)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send(verified(conn.session_id, 1, "hang inside owner", episode_id=1))
        await conn.send(verified(conn.session_id, 2, "next healthy turn", episode_id=2))
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        ready = ws.receive_json()
        ws.send_bytes(audio(0))
        refused = ws.receive_json()
        admitted = ws.receive_json()

    expected_req_1 = live_request_id(f"{ready['live_session_id']}:1")
    assert refused == {
        "type": "transcript.refused",
        "segment_seq": 1,
        "episode_id": 1,
        "status": 504,
        "code": "admission_timeout",
        "text": None,
    }
    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "next healthy turn"
    assert any(c["request_id"] == expected_req_1 for c in announced_calls)
    assert failed_calls == [
        {
            "session_id": SESSION_A,
            "request_id": expected_req_1,
            "mode": "prompt",
            "detail": "failed; the owner did not answer in time",
        }
    ]
    assert [row["text"] for row in live.pool.remote.admissions] == ["next healthy turn"]


def test_verifying_watchdog_recovers_stalled_episode_to_listening(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """When Hub stalls in verifying past the turn deadline, server self-heals
    the client back to status: listening (design §4.8: STT 8 s)."""
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.06)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 4})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 4})
        # Hub stalls without sending transcript or listening.
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 4}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 4}
        recovered = ws.receive_json()
        assert recovered == {
            "type": "status",
            "state": "listening",
            "episode_id": 4,
            "reason": "turn_timeout",
        }
        # Stream stays healthy after watchdog recovery.
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 123}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 123}


def test_verifying_watchdog_cancelled_by_newer_episode_never_clobbers(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """A newer speech_detected / verifying episode cancels the prior episode's
    watchdog so the stale timer never emits listening over the newer episode."""
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.30)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        # Before ep=1's 300ms watchdog fires, ep=2 starts speaking.
        await asyncio.sleep(0.05)
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 2})
        # Wait past ep=1's original 300ms deadline; ep=1's watchdog MUST NOT fire.
        await asyncio.sleep(0.35)
        await conn.send({"type": "status", "state": "verifying", "episode_id": 2})
        await conn.send(verified(conn.session_id, 1, "second episode words", episode_id=2))
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 2}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 2}
        admitted = ws.receive_json()
        assert admitted["type"] == "transcript.admitted"
        assert admitted["episode_id"] == 2
        assert admitted["text"] == "second episode words"
        # Wait past ep=2's watchdog deadline too; transcript.admitted disarmed it.
        time.sleep(0.35)
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 77}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 77}


def test_verifying_watchdog_armed_when_insufficient_audio_held_for_fallback(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Holding back insufficient_audio for fallback STT arms the turn watchdog on
    the SAME turn deadline. A stalled fallback recovers the UI to listening at
    that deadline, is cancelled with it, and its transcript is never admitted
    afterwards (trace 2026-12-25: the outcome fired at 1.5 s and the transcript
    was admitted ~6 s later anyway)."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.25)
    monkeypatch.setattr(desktop_voice, "_LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S", 5.0)

    stt_started = threading.Event()
    stt_cancelled = threading.Event()
    release_stt = threading.Event()
    listening_sent = threading.Event()

    async def slow_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path, kwargs
        stt_started.set()
        try:
            while not release_stt.is_set():
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            stt_cancelled.set()
            raise
        return SttOutcome(
            text="Open Notes",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="radient",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", slow_transcribe)
    frames, _ = _voiced_pcm_frames(duration_ms=320, sample_value=1400)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 9})
        assert await asyncio.to_thread(stt_started.wait, 5.0)
        await conn.send({"type": "status", "state": "listening", "episode_id": 9})
        listening_sent.set()
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        # Wait for Hub's listening(9) to be sent while fallback is active, then
        # let the watchdog fire and recover the client to listening.
        assert listening_sent.wait(5.0)
        # The held-turn watchdog's visible outcome carries its reason.
        assert ws.receive_json() == {
            "type": "status",
            "state": "listening",
            "episode_id": 9,
            "reason": "turn_timeout",
        }
        # Ensure daemon processed Hub's listening(9) while fallback is still active
        # so both watchdog-before-listening and listening-before-watchdog stay duplicate-free.
        stream = getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR)
        assert _wait_for(lambda: stream.live_state == "listening", timeout=5.0)
        assert stt_cancelled.wait(5.0), "fallback STT was not cancelled with the turn deadline"
        release_stt.set()
        # The ended turn admits nothing: the next frame is the pong, not a transcript.
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 11}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 11}

    assert live.pool.remote.admissions == []


@pytest.mark.parametrize("failure_mode", ["empty", "error", "timeout"])
def test_suppressed_listening_replayed_when_fallback_fails_or_returns_empty(
    live: Any, monkeypatch: pytest.MonkeyPatch, failure_mode: str  # noqa: F811
) -> None:
    """When Hub sends listening while fallback STT is active, and fallback resolves
    to empty/error without admitting, server replays status: listening so
    clients are never stranded in verifying. A fallback whose STT budget is
    spent ends the turn with the watchdog's own visible outcome
    (``listening`` + ``reason: turn_timeout``) instead."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()
    if failure_mode == "timeout":
        monkeypatch.setattr(desktop_voice, "_LIVE_INSUFFICIENT_AUDIO_TIMEOUT_S", 0.35)

    stt_started = threading.Event()
    release_stt = threading.Event()

    async def failing_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path, kwargs
        stt_started.set()
        if failure_mode == "timeout":
            await asyncio.sleep(5.0)
        while not release_stt.is_set():
            await asyncio.sleep(0.01)
        if failure_mode == "error":
            raise RuntimeError("stt provider failure")
        return SttOutcome(
            text="   ",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="radient",
        )

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", failing_transcribe)
    frames, _ = _voiced_pcm_frames(duration_ms=320, sample_value=1500)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 10})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 10})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 10})
        assert await asyncio.to_thread(stt_started.wait, 5.0)
        # Hub moves back to listening while fallback is active -> suppressed at first.
        await conn.send({"type": "status", "state": "listening", "episode_id": 10})
        if failure_mode != "timeout":
            stream = getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR)
            assert await asyncio.to_thread(
                _wait_for, lambda: stream._suppressed_listening is True, 5.0
            )
            release_stt.set()
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 10}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 10}
        if failure_mode == "timeout":
            # The STT stage deadline is a turn-ending deadline: one outcome,
            # carrying the reason (no insufficient_audio cue first).
            assert ws.receive_json() == {
                "type": "status",
                "state": "listening",
                "episode_id": 10,
                "reason": "turn_timeout",
            }
        else:
            assert ws.receive_json() == {
                "type": "status",
                "state": "insufficient_audio",
                "episode_id": 10,
            }
            assert ws.receive_json() == {"type": "status", "state": "listening", "episode_id": 10}
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 55}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 55}

    assert live.pool.remote.admissions == []


def test_suppressed_listening_replayed_after_fallback_admission_drains(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """When Hub suppresses listening during fallback and fallback succeeds,
    suppressed listening is delivered cleanly once _admit_live finishes."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    orig_admit = desktop_voice._admit
    stt_started = threading.Event()
    release_stt = threading.Event()
    admit_entered = threading.Event()
    release_admit = threading.Event()

    async def fake_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        del path, kwargs
        stt_started.set()
        while not release_stt.is_set():
            await asyncio.sleep(0.01)
        return SttOutcome(
            text="Open Slack",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="radient",
        )

    async def gated_admit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        admit_entered.set()
        while not release_admit.is_set():
            await asyncio.sleep(0.01)
        return await orig_admit(*args, **kwargs)

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", fake_transcribe)
    monkeypatch.setattr(desktop_voice, "_admit", gated_admit)
    frames, _ = _voiced_pcm_frames(duration_ms=320, sample_value=1500)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for _ in frames:
            await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 11})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 11})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 11})
        assert await asyncio.to_thread(stt_started.wait, 5.0)
        await conn.send({"type": "status", "state": "listening", "episode_id": 11})
        stream = getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR)
        assert await asyncio.to_thread(_wait_for, lambda: stream._suppressed_listening is True, 5.0)
        release_stt.set()
        assert await asyncio.to_thread(admit_entered.wait, 5.0)
        # Fallback slot must already be freed while _admit is still in flight!
        assert _wait_for(lambda: len(stream._fallback_tasks) == 0, timeout=2.0)
        release_admit.set()
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for frame in frames:
            ws.send_bytes(frame)
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 11}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 11}
        admitted = ws.receive_json()
        assert admitted["type"] == "transcript.admitted"
        assert admitted["text"] == "Open Slack"
        assert ws.receive_json() == {"type": "status", "state": "listening", "episode_id": 11}


def test_four_concurrent_fallbacks_and_immediate_speech_detected(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Up to 4 insufficient_audio fallbacks run concurrently, phrase #2..#4
    speech_detected flows immediately while phrase #1's fallback is in flight,
    a 5th simultaneous insufficient_audio falls back immediately to status, and
    all 4 transcripts admit through the FIFO queue."""
    from local_operator.server.dependencies import get_provider_auth_store
    from local_operator.stt import AudioPath, SttOutcome

    assert desktop_voice._LIVE_MAX_CONCURRENT_FALLBACKS == 4
    _choose(live, "radient")
    live.app.dependency_overrides[get_provider_auth_store] = lambda: object()

    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    started_count = 0
    all_four_started = threading.Event()
    release_events = [threading.Event() for _ in range(4)]

    async def gated_transcribe(path: Path, **kwargs: Any) -> SttOutcome:
        nonlocal in_flight, max_in_flight, started_count
        del path, kwargs
        with lock:
            idx = started_count
            started_count += 1
            in_flight += 1
            if in_flight > max_in_flight:
                max_in_flight = in_flight
            if started_count == 4:
                all_four_started.set()
        try:
            while not release_events[idx].is_set():
                await asyncio.sleep(0.01)
            return SttOutcome(
                text=f"short command {idx + 1}",
                path=AudioPath.PROVIDER_STT_RADIENT,
                attempts=(),
                provider="radient",
            )
        finally:
            with lock:
                in_flight -= 1

    monkeypatch.setattr("local_operator.stt.cascade.transcribe_audio", gated_transcribe)

    episode_frames: list[list[bytes]] = []
    offset = 0
    for ep in range(1, 6):
        burst, offset = _voiced_pcm_frames(
            duration_ms=240, start_offset_samples=offset, sample_value=1200 + ep * 100
        )
        episode_frames.append(burst)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        for idx, burst in enumerate(episode_frames, start=1):
            for _ in burst:
                await conn.receive_until(lambda item: isinstance(item, bytes))
            await conn.send({"type": "status", "state": "speech_detected", "episode_id": idx})
            await conn.send({"type": "status", "state": "verifying", "episode_id": idx})
            await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": idx})
            if idx == 4:
                assert await asyncio.to_thread(all_four_started.wait, 5.0)
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        for idx, burst in enumerate(episode_frames, start=1):
            for frame in burst:
                ws.send_bytes(frame)
            # Every speech_detected & verifying cue arrives immediately even
            # while earlier fallback tasks are still in flight.
            assert ws.receive_json() == {
                "type": "status",
                "state": "speech_detected",
                "episode_id": idx,
            }
            assert ws.receive_json() == {
                "type": "status",
                "state": "verifying",
                "episode_id": idx,
            }
            if idx == 5:
                # Cap of 4 reached: 5th emits status: insufficient_audio immediately.
                assert ws.receive_json() == {
                    "type": "status",
                    "state": "insufficient_audio",
                    "episode_id": 5,
                }

        assert max_in_flight == 4
        # Release in deterministic order 1 -> 2 -> 3 -> 4 and check FIFO admission.
        admitted: list[dict[str, Any]] = []
        for idx in range(4):
            release_events[idx].set()
            admitted.append(ws.receive_json())

    assert [f["type"] for f in admitted] == ["transcript.admitted"] * 4
    assert [f["text"] for f in admitted] == [
        "short command 1",
        "short command 2",
        "short command 3",
        "short command 4",
    ]
    assert [row["text"] for row in live.pool.remote.admissions] == [
        "short command 1",
        "short command 2",
        "short command 3",
        "short command 4",
    ]


def test_websocket_disconnect_cleanly_cancels_admit_worker_and_watchdog(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Closing the WebSocket mid-admission with an active verifying watchdog
    cancels worker and watchdog cleanly with zero admissions or leaked tasks."""
    admit_started = threading.Event()
    admit_cancelled = threading.Event()
    captured_stream: list[desktop_voice._LiveStream] = []

    async def slow_admit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        admit_started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            admit_cancelled.set()
            raise
        return {}

    monkeypatch.setattr(desktop_voice, "_admit", slow_admit)
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 30.0)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        await conn.send(verified(conn.session_id, 1, "in-flight phrase", episode_id=1))
        await conn.send(verified(conn.session_id, 2, "queued phrase", episode_id=2))
        await conn.send({"type": "status", "state": "verifying", "episode_id": 3})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        stream = getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR)
        captured_stream.append(stream)
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 3}
        assert admit_started.wait(5.0), "admit worker did not start"
        assert stream._admit_worker_task is not None
        assert stream._verifying_watchdog_task is not None
        # Leaving context closes the WebSocket while admit worker + watchdog are active.

    assert admit_cancelled.wait(5.0), "in-flight _admit was not cancelled on disconnect"
    [stream] = captured_stream
    assert _wait_for(
        lambda: stream.closed
        and len(stream._all_tasks) == 0
        and stream._admit_worker_task is None
        and stream._verifying_watchdog_task is None
        and stream._admit_queue.empty()
        and stream._pending_admissions == 0
        and len(desktop_voice._LIVE_CLOSERS) == 0,
        timeout=5.0,
    )
    assert live.pool.remote.admissions == []


@pytest.mark.asyncio
async def test_live_stream_end_reaps_admit_worker_and_watchdog_directly(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Direct _LiveStream.end() cancels and awaits active admit worker and
    verifying watchdog with zero pending tasks or unhandled exceptions."""
    sent: list[dict[str, Any]] = []
    admit_started = asyncio.Event()
    admit_cancelled = asyncio.Event()

    class _FakeWs:
        def __init__(self, app: Any) -> None:
            self.app = app
            self.scope = {"type": "websocket", "headers": [], "path_params": {}, "app": app}

        async def send_text(self, payload: str) -> None:
            sent.append(json.loads(payload))

        async def close(self, code: int = 1000) -> None:
            del code

    async def slow_admit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        admit_started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            admit_cancelled.set()
            raise
        return {}

    monkeypatch.setattr(desktop_voice, "_admit", slow_admit)
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 30.0)

    fake_ws = _FakeWs(live.app)
    stream = desktop_voice._LiveStream(fake_ws, SESSION_A)  # type: ignore[arg-type]
    slot = desktop_voice._live_slot(live.root)
    assert slot is not None
    stream.capture = desktop_voice._CaptureAuthority.read(live.root, slot)

    stream.begin_verifying_episode(1)
    watchdog_task = stream._verifying_watchdog_task
    assert watchdog_task is not None and not watchdog_task.done()

    for seq in (1, 2):
        stream.enqueue_admission(
            fake_ws,  # type: ignore[arg-type]
            LiveTranscript(
                session_id="vls_teardown",
                segment_seq=seq,
                episode_id=seq,
                segment_index=seq - 1,
                dedupe_key=f"vls_teardown:{seq}",
                text=f"phrase {seq}",
                speaker_isolation=SpeakerIsolationResult(
                    applied=True, mode="voiceprint", outcome="matched"
                ),
                forwarded_secs_total=1.0,
            ),
            episode_gen=1 if seq == 1 else None,
        )
    worker_task = stream._admit_worker_task
    assert worker_task is not None

    await asyncio.wait_for(admit_started.wait(), timeout=2.0)
    await stream.end(1000, "normal")

    assert admit_cancelled.is_set()
    assert watchdog_task.done()
    assert worker_task.done()
    assert stream._all_tasks == set()
    assert stream._admit_queue.empty()
    assert stream._pending_admissions == 0
    assert sent[-1]["type"] == "session.closed"
    assert sent[-1]["close_code"] == 1000


def test_hub_live_ended_drains_queued_verified_transcript_before_session_closed(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """BLOCKER-1: Hub sending LiveTranscript immediately followed by
    session.closed(max_duration) + close 1000 must drain pending admissions
    and deliver transcript.admitted BEFORE session.closed."""
    orig_admit = desktop_voice._admit

    async def delayed_admit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(0.06)
        return await orig_admit(*args, **kwargs)

    monkeypatch.setattr(desktop_voice, "_admit", delayed_admit)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send(verified(conn.session_id, 1, "final paid utterance", episode_id=1))
        await conn.close(1000, reason="max_duration")

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        admitted = ws.receive_json()
        closed_frame, closed_code = _closed(ws)

    assert admitted["type"] == "transcript.admitted"
    assert admitted["text"] == "final paid utterance"
    assert closed_frame == {
        "type": "session.closed",
        "reason": "max_duration",
        "close_code": 1000,
        "fallback": None,
    }
    assert closed_code == 1000
    assert [row["text"] for row in live.pool.remote.admissions] == ["final paid utterance"]


def test_desktop_disconnect_during_hub_live_ended_drain_aborts_immediately(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """BLOCKER-1 abort path: if desktop disconnects while LiveEnded is draining
    a slow admission, drain aborts immediately via _desktop_disconnect_event."""
    admit_started = threading.Event()
    admit_cancelled = threading.Event()
    captured_stream: list[desktop_voice._LiveStream] = []

    async def wedged_admit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        admit_started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            admit_cancelled.set()
            raise
        return {}

    monkeypatch.setattr(desktop_voice, "_admit", wedged_admit)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send(verified(conn.session_id, 1, "slow final utterance", episode_id=1))
        await conn.close(1000, reason="max_duration")

    live.hub.scripts.append(script)
    started_close = 0.0
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        stream = getattr(live.app.state, desktop_voice._LIVE_STREAM_ATTR)
        captured_stream.append(stream)
        ws.send_bytes(audio(0))
        assert admit_started.wait(5.0)
        # Allow LiveEnded to enter its admission drain wait, then close desktop WS.
        time.sleep(0.05)
        started_close = time.monotonic()

    elapsed = time.monotonic() - started_close
    assert admit_cancelled.wait(5.0), "slow admission was not cancelled on desktop disconnect"
    assert elapsed < 5.0, f"disconnect hung during LiveEnded drain ({elapsed:.2f}s)"
    [stream] = captured_stream
    assert _wait_for(
        lambda: stream.closed
        and len(stream._all_tasks) == 0
        and len(desktop_voice._LIVE_CLOSERS) == 0,
        timeout=5.0,
    )
    assert live.pool.remote.admissions == []


def test_reconnecting_carries_open_verifying_turn_to_its_visible_outcome(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Verifying followed by 1012 LiveReconnecting carries the open turn across
    the reconnect with its original deadline (gap B supersedes MAJOR-1's drop):
    a reconnect delay longer than the watchdog still ends the turn with the
    visible ``turn_timeout`` outcome instead of a silent HUD reset, and once the
    turn has settled a further reconnect emits no stale ``status: listening``
    that could clobber ``session.reconnecting``."""
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.12)

    async def first(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 1})
        # Reconnect delay (300ms) deliberately exceeds the 120ms watchdog window.
        await conn.close(1012, reason="server_shutdown", reconnect_after_ms=300)

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        await asyncio.sleep(0.2)
        # A later rotation happens after the turn already settled: nothing may
        # be emitted for it over the reconnecting / resumed-ready HUD states.
        await conn.close(1012, reason="server_shutdown", reconnect_after_ms=100)

    async def third(conn: FakeConn) -> None:
        await conn.ready()
        await conn.drain()

    live.hub.scripts.extend([first, second, third])
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 1}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 1}
        reconnecting = ws.receive_json()
        assert reconnecting["type"] == "session.reconnecting"
        # The carried turn's deadline expires while the hub socket is still down,
        # so the visible outcome lands ahead of the resumed ``session.ready``.
        assert ws.receive_json() == {
            "type": "status",
            "state": "listening",
            "episode_id": 1,
            "reason": "turn_timeout",
        }
        resumed_ready = ws.receive_json()
        assert resumed_ready["type"] == "session.ready"
        assert resumed_ready["resumed"] is True
        # Second rotation of the settled turn: only session.reconnecting and the
        # resumed session.ready reach the desktop, then nothing stale.
        assert ws.receive_json()["type"] == "session.reconnecting"
        second_ready = ws.receive_json()
        assert second_ready["type"] == "session.ready"
        assert second_ready["resumed"] is True
        time.sleep(0.18)
        ws.send_text(json.dumps({"type": "ping", "ts_ms": 88}))
        assert ws.receive_json() == {"type": "pong", "ts_ms": 88}
    assert live.pool.remote.admissions == []


@pytest.mark.asyncio
async def test_live_ready_disarms_stale_watchdog_even_when_fallback_is_active(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """MAJOR-1: LiveReady unconditionally disarms any stale pre-reconnect
    verifying watchdog even when an earlier fallback task is still in flight."""
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.10)
    sent: list[dict[str, Any]] = []

    class _FakeWs:
        def __init__(self, app: Any) -> None:
            self.app = app
            self.scope = {"type": "websocket", "headers": [], "path_params": {}, "app": app}

        async def send_text(self, payload: str) -> None:
            sent.append(json.loads(payload))

        async def close(self, code: int = 1000) -> None:
            del code

    fake_ws = _FakeWs(live.app)
    stream = desktop_voice._LiveStream(fake_ws, SESSION_A)  # type: ignore[arg-type]
    fallback_gate = asyncio.Event()

    async def _wait_fallback() -> None:
        await fallback_gate.wait()

    fallback_task = asyncio.create_task(_wait_fallback())
    stream.register_fallback_task(fallback_task)
    stream.begin_fallback_episode(7)
    watchdog = stream._verifying_watchdog_task
    assert watchdog is not None and not watchdog.done()

    await desktop_voice._on_live_event(
        stream,
        fake_ws,  # type: ignore[arg-type]
        live.app.state.config_manager,
        LiveReady(
            session_id="vls_resumed",
            profile_id="vp_test",
            model_id="campp",
            sensitivity="standard",
            heartbeat_interval_ms=25000,
            max_duration_secs=3600,
            resumed=True,
        ),
    )
    await asyncio.sleep(0.16)
    assert watchdog.done()
    assert stream._client_state == "listening"
    assert fallback_task in stream._fallback_tasks
    assert [f["type"] for f in sent] == ["session.ready"]

    fallback_gate.set()
    await stream.end(1000, "normal")


def test_stale_filtered_bystander_and_insufficient_audio_do_not_disarm_newer_verifying(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """MINOR-1: stale filtered_bystander / ineligible insufficient_audio for an
    older episode_id must not disarm a newer active verifying episode's watchdog."""
    monkeypatch.setattr(desktop_voice, "_LIVE_TURN_DEADLINE_S", 0.18)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 2})
        await conn.send({"type": "status", "state": "verifying", "episode_id": 2})
        # Stale cues for older episode 1 arrive while episode 2 is verifying.
        await conn.send({"type": "status", "state": "filtered_bystander", "episode_id": 1})
        await conn.send({"type": "status", "state": "insufficient_audio", "episode_id": 1})
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        assert ws.receive_json() == {"type": "status", "state": "speech_detected", "episode_id": 2}
        assert ws.receive_json() == {"type": "status", "state": "verifying", "episode_id": 2}
        assert ws.receive_json() == {
            "type": "status",
            "state": "filtered_bystander",
            "episode_id": 1,
        }
        assert ws.receive_json() == {
            "type": "status",
            "state": "insufficient_audio",
            "episode_id": 1,
        }
        # Episode 2's verification budget was NOT disarmed by stale ep=1 cues and
        # still hands the client the visible outcome for ep=2.
        assert ws.receive_json() == {
            "type": "status",
            "state": "listening",
            "episode_id": 2,
            "reason": "turn_timeout",
        }


def test_admit_queue_saturation_emits_429_refusal_without_crashing(
    live: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """MINOR-2: saturating the bounded _admit_queue refuses excess segments cleanly
    with 429 admission_queue_full (text=None) while draining queued turns in FIFO order."""
    orig_admit = desktop_voice._admit
    monkeypatch.setattr(desktop_voice, "_LIVE_ADMIT_QUEUE_MAXSIZE", 2)
    first_entered = threading.Event()
    release_first = threading.Event()

    async def gated_admit(
        request: Any,
        session_id: str,
        request_id: str,
        text: str,
        path: str | None,
        *,
        check_card: bool = False,
        capture: Any = None,
        owner_ack_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        if text == "phrase 1":
            first_entered.set()
            while not release_first.is_set():
                await asyncio.sleep(0.01)
        return await orig_admit(
            request,
            session_id,
            request_id,
            text,
            path,
            check_card=check_card,
            capture=capture,
            owner_ack_timeout_s=owner_ack_timeout_s,
        )

    monkeypatch.setattr(desktop_voice, "_admit", gated_admit)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: isinstance(item, bytes))
        # Segment 1 enters the worker and blocks on the gate.
        await conn.send(verified(conn.session_id, 1, "phrase 1", episode_id=1))
        assert await asyncio.to_thread(first_entered.wait, 5.0)
        # Segments 2 and 3 fill the maxsize=2 queue; segment 4 overflows cleanly.
        await conn.send(verified(conn.session_id, 2, "phrase 2", episode_id=2))
        await conn.send(verified(conn.session_id, 3, "phrase 3", episode_id=3))
        await conn.send(verified(conn.session_id, 4, "phrase 4", episode_id=4))
        await conn.drain()

    live.hub.scripts.append(script)
    with live.client.websocket_connect(_url(), headers=AUTH) as ws:
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_bytes(audio(0))
        # Overflow refusal arrives immediately while segment 1 is still gated.
        overflow = ws.receive_json()
        assert overflow == {
            "type": "transcript.refused",
            "segment_seq": 4,
            "episode_id": 4,
            "status": 429,
            "code": "admission_queue_full",
            "text": None,
        }
        release_first.set()
        admitted = [ws.receive_json() for _ in range(3)]

    assert [f["type"] for f in admitted] == ["transcript.admitted"] * 3
    assert [f["text"] for f in admitted] == ["phrase 1", "phrase 2", "phrase 3"]
    assert [row["text"] for row in live.pool.remote.admissions] == [
        "phrase 1",
        "phrase 2",
        "phrase 3",
    ]
