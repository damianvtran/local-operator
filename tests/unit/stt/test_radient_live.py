"""``RadientLiveClient`` against an in-process fake of the Stage B hub (plan §3.1).

Every cell goes through real httpx, a real WebSocket upgrade and real close
frames (``fake_radient_live``). The client's contract, pinned here:

* only ``transcript.verified`` frames that acknowledge a voiceprint match become
  text; a contradictory one ends the stream fail-closed;
* 4400/4402/4403/4429/4503 (and every mint refusal) end fail-closed with NO
  fallback; ``live_transcription_disabled`` (501) is the only fallback trigger;
* 1012 re-mints with ``resume_session_id`` and reconnects, and the 256-entry LRU
  drops a segment re-delivered after the rotation;
* 401/4401 re-mints once, then fails closed; 4408 retries at most 3 times;
* the ticket rides a header (never the query) and neither it nor the bearer
  reaches a log line, even with DEBUG logging on.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

import pytest

from local_operator.stt import radient_live as rl
from tests.unit.stt.fake_radient_live import (
    FAKE_BEARER,
    FakeConn,
    audio,
    fake_hub,
    verified,
    versioned,
)

_EVENT_TIMEOUT_S = 10.0


async def _bearer() -> str:
    return FAKE_BEARER


async def _no_sleep(_: float) -> None:
    return None


def _client(hub: Any, **kwargs: Any) -> rl.RadientLiveClient:
    defaults: dict[str, Any] = {
        "base_url": versioned(hub.base_url),
        "access_resolver": _bearer,
        "profile_id": "default",
        "sensitivity": "standard",
        "correlation_session_id": "a1a1a1a1a1a1",
        "sleep": _no_sleep,
    }
    defaults.update(kwargs)
    return rl.RadientLiveClient(**defaults)


async def _collect(client: rl.RadientLiveClient) -> list[Any]:
    async def run() -> list[Any]:
        return [event async for event in client.events()]

    return await asyncio.wait_for(run(), _EVENT_TIMEOUT_S)


def _of(events: list[Any], kind: type) -> list[Any]:
    return [event for event in events if isinstance(event, kind)]


@pytest.mark.asyncio
async def test_happy_path_streams_frames_and_surfaces_only_verified_text() -> None:
    got_audio = asyncio.Event()

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.receive_until(lambda item: item == {"type": "session.flush"})
        got_audio.set()
        await conn.send({"type": "status", "state": "speech_detected", "episode_id": 1})
        # UI-only frames that carry words must never become text.
        await conn.send({"type": "partial_transcript", "text": "bystander words"})
        await conn.send({"type": "status", "state": "made_up_state", "text": "x"})
        await conn.send(verified(conn.session_id, 1, "Open Chrome and check my calendar."))
        await conn.close(1000, reason="normal")

    async with fake_hub() as hub:
        hub.scripts.append(script)
        client = _client(hub)
        client.start()
        client.send_audio_frame(audio(0))
        client.send_silence_gap(5000, 640)
        client.send_audio_frame(audio(128_640))
        client.flush()
        events = await _collect(client)
        await client.close()

    mint = hub.mints[0]
    assert mint["headers"]["authorization"] == f"Bearer {FAKE_BEARER}"
    assert mint["body"] == {
        "voice_profile_id": "default",
        "sensitivity": "standard",
        "language_code": None,
        "remove_disfluencies": True,
        "include_audio_events": False,
        "resume_session_id": None,
    }
    assert mint["headers"]["x-radient-client-session-id"] == "a1a1a1a1a1a1"
    # The ticket travels in the header, never in the query string.
    assert hub.upgrade_queries == [""]
    assert hub.upgrade_headers[0]["x-radient-live-ticket"].startswith("vlt_")
    conn = hub.conns[0]
    assert conn.received == [
        audio(0),
        {"type": "audio.silence_gap", "duration_ms": 5000, "pcm_offset_samples": 640},
        audio(128_640),
        {"type": "session.flush"},
    ]
    assert [e.state for e in _of(events, rl.LiveStatus)] == ["speech_detected"]
    texts = _of(events, rl.LiveTranscript)
    assert [t.text for t in texts] == ["Open Chrome and check my calendar."]
    assert texts[0].dedupe_key == f"{conn.session_id}:1"
    assert texts[0].speaker_isolation.outcome == "matched"
    settled = _of(events, rl.LiveSettled)
    assert len(settled) == 1 and settled[0].cost is not None
    assert settled[0].cost.usage_record_id == "ur_synthetic_1"
    assert settled[0].cost.amount_micro == 417
    ended = events[-1]
    assert isinstance(ended, rl.LiveEnded)
    assert (ended.close_code, ended.reason, ended.fallback) == (1000, "normal", False)


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (4400, "protocol_error"),
        (4402, "insufficient_credits"),
        (4403, "profile_deleted"),
        (4403, "account_deleted"),
        (4429, "stream_limit_reached"),
        (4503, "isolation_unavailable"),
        (4503, "upstream_error"),
    ],
)
@pytest.mark.asyncio
async def test_fail_closed_close_codes_end_without_fallback_or_reconnect(
    code: int, reason: str
) -> None:
    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.close(code, reason=reason)

    async with fake_hub() as hub:
        hub.scripts.append(script)
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()

    ended = events[-1]
    assert isinstance(ended, rl.LiveEnded)
    assert (ended.close_code, ended.reason, ended.fallback) == (code, reason, False)
    assert len(hub.mints) == 1 and len(hub.conns) == 1  # never re-minted, never retried
    assert not _of(events, rl.LiveTranscript)


@pytest.mark.parametrize(
    ("status", "code", "close_code", "reason"),
    [
        (402, "insufficient_credits", 4402, "insufficient_credits"),
        (403, "personal_auth_required", 4403, "personal_auth_required"),
        (404, "voice_profile_not_found", 4404, "voice_profile_not_found"),
        (409, "voice_profile_recalibration_required", 4409, "voice_profile_recalibration_required"),
        (429, "stream_limit_reached", 4429, "stream_limit_reached"),
        (503, "isolation_unavailable", 4503, "isolation_unavailable"),
        # A 501 that is NOT the dark switch is a failure, not a fallback.
        (501, "not_implemented", 4503, "not_implemented"),
    ],
)
@pytest.mark.asyncio
async def test_mint_refusals_fail_closed_without_fallback(
    status: int, code: str, close_code: int, reason: str
) -> None:
    async with fake_hub() as hub:
        hub.mint_refusals.append((status, code))
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()

    assert len(events) == 1
    ended = events[0]
    assert (ended.close_code, ended.reason, ended.fallback, ended.status) == (
        close_code,
        reason,
        False,
        status,
    )
    assert hub.conns == []  # nothing was ever streamed


@pytest.mark.asyncio
async def test_live_transcription_disabled_is_the_only_fallback() -> None:
    async with fake_hub() as hub:
        hub.mint_refusals.append((501, "live_transcription_disabled"))
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()
    assert events == [rl.LiveEnded(4501, "live_transcription_disabled", fallback=True, status=501)]


@pytest.mark.asyncio
async def test_disabled_on_the_upgrade_also_falls_back() -> None:
    async with fake_hub() as hub:
        hub.upgrade_refusals.append((501, "live_transcription_disabled"))
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()
    assert events[-1].fallback is True and events[-1].close_code == 4501


@pytest.mark.asyncio
async def test_1012_rotation_resumes_and_never_redelivers_a_segment() -> None:
    first_done = asyncio.Event()

    async def first(conn: FakeConn) -> None:
        await conn.ready()
        await conn.send(verified(conn.session_id, 1, "first command"))
        await conn.close(1012, reason="max_duration")
        first_done.set()

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        # The rotation re-delivers seq 1 (same dedupe_key) before the new one.
        await conn.send(verified(conn.session_id, 1, "first command"))
        await conn.send(verified(conn.session_id, 2, "second command"))
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.close(1000, reason="normal")

    async with fake_hub() as hub:
        hub.scripts.extend([first, second])
        client = _client(hub)
        client.start()
        await asyncio.wait_for(first_done.wait(), _EVENT_TIMEOUT_S)
        client.send_audio_frame(audio(32_000))  # queued across the rotation
        events = await _collect(client)
        await client.close()

    assert [t.text for t in _of(events, rl.LiveTranscript)] == ["first command", "second command"]
    assert client.duplicates_dropped == 1
    session_id = hub.conns[0].session_id
    assert hub.mints[1]["body"]["resume_session_id"] == session_id
    assert [e.reason for e in _of(events, rl.LiveReconnecting)] == ["max_duration"]
    assert [e.resumed for e in _of(events, rl.LiveReady)] == [False, True]
    assert audio(32_000) in hub.conns[1].received
    # One settlement per hub session, from the draining frame's cost.
    assert len(_of(events, rl.LiveSettled)) == 1


@pytest.mark.asyncio
async def test_wrong_ticket_re_mints_once_then_succeeds() -> None:
    async with fake_hub() as hub:
        hub.upgrade_refusals.append((401, "live_ticket_invalid"))

        async def script(conn: FakeConn) -> None:
            await conn.ready()
            await conn.close(1000, reason="normal", cost=False)

        hub.scripts.append(script)
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()
    assert len(hub.mints) == 2
    assert _of(events, rl.LiveReady)
    assert events[-1].close_code == 1000


@pytest.mark.parametrize("via", ["upgrade", "close"])
@pytest.mark.asyncio
async def test_expired_ticket_twice_fails_closed(via: str) -> None:
    async def refuse(conn: FakeConn) -> None:
        await conn.close(4401, reason="live_ticket_invalid", cost=False)

    async with fake_hub() as hub:
        if via == "upgrade":
            hub.upgrade_refusals.extend([(401, "live_ticket_invalid")] * 2)
        else:
            hub.scripts.extend([refuse, refuse])
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()
    ended = events[-1]
    assert (ended.close_code, ended.reason, ended.fallback) == (4401, "live_ticket_invalid", False)
    assert len(hub.mints) == 2  # one re-mint, never a third


@pytest.mark.asyncio
async def test_heartbeat_timeout_retries_three_times_then_fails_closed() -> None:
    async def timeout(conn: FakeConn) -> None:
        await conn.close(4408, reason="heartbeat_timeout", cost=False)

    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    async with fake_hub() as hub:
        hub.scripts.extend([timeout] * 4)
        client = _client(hub, sleep=record)
        client.start()
        events = await _collect(client)
        await client.close()
    assert len(hub.conns) == 4  # the first try + 3 bounded reconnects
    assert delays == list(rl.RECONNECT_BACKOFF_S)
    ended = events[-1]
    assert (ended.close_code, ended.reason, ended.fallback) == (4408, "heartbeat_timeout", False)


@pytest.mark.parametrize(
    "isolation",
    [
        {"applied": False, "degraded": True, "outcome": "degraded_passthrough"},
        {"outcome": "no_target_speech"},
        {"mode": "first_speaker"},
        {"applied": "true"},
    ],
)
@pytest.mark.asyncio
async def test_unacknowledged_verified_frame_is_never_text(isolation: dict[str, Any]) -> None:
    async def script(conn: FakeConn) -> None:
        await conn.ready()
        frame = verified(conn.session_id, 1, "unverified words")
        frame["speaker_isolation"] = {**frame["speaker_isolation"], **isolation}
        await conn.send(frame)
        await conn.drain()

    async with fake_hub() as hub:
        hub.scripts.append(script)
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()
    assert not _of(events, rl.LiveTranscript)
    ended = events[-1]
    assert (ended.close_code, ended.reason, ended.fallback) == (
        4503,
        "isolation_unacknowledged",
        False,
    )


@pytest.mark.asyncio
async def test_no_personal_login_sends_nothing() -> None:
    async def nobody() -> None:
        return None

    async with fake_hub() as hub:
        client = _client(hub, access_resolver=nobody)
        client.start()
        events = await _collect(client)
        await client.close()
    assert events == [rl.LiveEnded(4403, "personal_auth_required", status=403)]
    assert hub.mints == []


@pytest.mark.asyncio
async def test_ticket_naming_another_host_is_refused() -> None:
    async with fake_hub() as hub:
        hub.base_url = hub.base_url.replace("127.0.0.1", "localhost")
        # The fake mints ws_url from base_url; point the client at the IP form.
        client = _client(hub, base_url=versioned(hub.base_url.replace("localhost", "127.0.0.1")))
        client.start()
        events = await _collect(client)
        await client.close()
    assert events[-1].close_code == 4503 and hub.conns == []


def test_local_frame_validation_mirrors_the_hub_4400_rules() -> None:
    client = rl.RadientLiveClient(
        base_url="https://api.radienthq.com",
        access_resolver=_bearer,
        profile_id="default",
        sensitivity="standard",
        ws_connect=lambda *a, **k: None,
    )
    with pytest.raises(rl.LiveProtocolError, match="odd_length"):
        client.send_audio_frame(audio(0)[:-1])
    with pytest.raises(rl.LiveProtocolError, match="too_large"):
        client.send_audio_frame(rl.pack_audio_frame(0, b"\x00" * (rl.MAX_PCM_BYTES + 2)))
    with pytest.raises(rl.LiveProtocolError, match="too_short"):
        client.send_audio_frame(b"\x00" * 8)
    client.send_audio_frame(audio(100))
    with pytest.raises(rl.LiveProtocolError, match="monotonic"):
        client.send_audio_frame(audio(99))
    with pytest.raises(rl.LiveProtocolError, match="duration"):
        client.send_silence_gap(0, 200)
    with pytest.raises(rl.LiveProtocolError, match="monotonic"):
        client.send_silence_gap(500, 50)


def test_request_id_namespace_is_pinned() -> None:
    assert rl.VOICE_LOCK_LIVE_NS == uuid.uuid5(
        uuid.NAMESPACE_URL, "https://radienthq.com/ns/voice-lock-live"
    )
    assert rl.live_request_id("vls_1:1") == rl.live_request_id("vls_1:1")
    assert rl.live_request_id("vls_1:1") != rl.live_request_id("vls_1:2")
    assert len(rl.live_request_id("vls_1:1")) == 36


@pytest.mark.asyncio
async def test_no_secret_reaches_any_log_line(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        await conn.send(verified(conn.session_id, 1, "private words"))
        await conn.close(4402, reason="insufficient_credits")

    async with fake_hub() as hub:
        hub.upgrade_refusals.append((401, "live_ticket_invalid"))
        hub.scripts.append(script)
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()

    assert events[-1].close_code == 4402
    tickets = [h["x-radient-live-ticket"] for h in hub.upgrade_headers]
    logged = "\n".join(
        record.getMessage() + json.dumps(record.__dict__, default=str) for record in caplog.records
    )
    assert caplog.records  # the run did log
    for secret in [FAKE_BEARER, *tickets, "vlt_SYNTHETIC_TICKET", "private words"]:
        assert secret not in logged
    assert all(secret not in repr(event) for event in events for secret in tickets)


@pytest.mark.parametrize("root", ["versioned", "bare"])
@pytest.mark.asyncio
async def test_mint_is_addressed_once_under_the_versioned_root(root: str) -> None:
    """``EnvConfig`` hands the daemon ``.../v1``; the mint must not become ``/v1/v1``.

    Found by the real-path rig: the fake hub (like the real one) serves ONLY
    ``/v1/tools/transcriptions/live-ticket``, so a doubled prefix is a 404.
    """
    async with fake_hub() as hub:
        base = versioned(hub.base_url) if root == "versioned" else hub.base_url
        client = _client(hub, base_url=base)
        client.start()
        await asyncio.wait_for(client.events().__anext__(), _EVENT_TIMEOUT_S)  # LiveReady
        await client.close()
    assert len(hub.mints) == 1 and len(hub.conns) == 1
