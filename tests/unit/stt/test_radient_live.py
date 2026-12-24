"""``RadientLiveClient`` against an in-process fake of the Stage B hub (plan §3.1).

The loopback rig uses real httpx, WebSocket upgrades and close frames
(``fake_radient_live``); transport-loss cases inject faults at the wire boundary.

* only ``transcript.verified`` frames that acknowledge a voiceprint match become
  text; a contradictory one ends the stream fail-closed;
* hub 4400/4402/4403/4429/4503 never grant fallback. Only the existing 501
  switch and a locally identified network outage can offer Stage A;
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
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.stt import radient_live as rl
from tests.unit.stt.fake_radient_live import (
    COST,
    FAKE_BEARER,
    FakeConn,
    audio,
    fake_hub,
    serve,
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


#: The loggers the log test lowers to DEBUG BY NAME: the module's own, and the
#: wire clients that carry the bearer on the mint. ``radient_live.wire`` is
#: deliberately absent: its INFO pin is the product's control and stays as the
#: module set it.
_LOG_SCOPES = (rl.logger.name, "httpx", "httpcore")


def _capture_debug_whatever_ran_before(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turn DEBUG capture on for this flow regardless of the worker's history.

    WHY THIS EXISTS. ``caplog.set_level(DEBUG)`` with no logger lowers only the
    ROOT, and a logger that carries a level of its own ignores the root's.
    ``logger.quiet_wire_clients`` gives ``httpx``/``httpcore`` exactly that, in
    process, and a test that reached it earlier on the same xdist worker left
    the pin behind (``session/runtime/test_process_reaper.py``, through
    ``process.main``; fixed at that source in the same change).

    THE MEASURED FAILURE (Main Full Suite run 49936786414, shard
    ``test (3.13, 1)``, both attempts): ``assert caplog.records`` saw ``[]``.
    Every record this flow produces comes from those two clients (measured: 28
    httpcore DEBUG, 2 httpx INFO); this module logs nothing on the path. So the
    pin emptied the capture, and only that guard kept the secret assertions from
    passing over an empty log. uvicorn 0.54 adds one ERROR from the fake hub's
    refused upgrade and 0.58 (CI's) does not, which is why the same order still
    passed on the older install.

    So each scope is set BY NAME (``caplog`` restores every level), which also
    outranks a level left on ``local_operator`` or ``local_operator.stt``. The
    loop covers the two states a level cannot: a logger left ``disabled`` (what
    ``dictConfig`` does to existing loggers by default), and one left
    non-propagating where the capture handler is not attached (pytest < 9
    attaches it to the root only). ``logging.disable`` needs nothing here:
    ``caplog.set_level`` lifts it.
    """
    caplog.set_level(logging.DEBUG)
    for scope in _LOG_SCOPES:
        caplog.set_level(logging.DEBUG, logger=scope)
    for name, lg in list(logging.root.manager.loggerDict.items()):
        # The scopes, their children (``httpcore.http11`` is the emitter) and
        # their ancestors (propagation runs through ``local_operator``).
        if not isinstance(lg, logging.Logger) or not any(
            name == scope or name.startswith(f"{scope}.") or scope.startswith(f"{name}.")
            for scope in _LOG_SCOPES
        ):
            continue
        monkeypatch.setattr(lg, "disabled", False)
        if not lg.propagate and caplog.handler not in lg.handlers:
            monkeypatch.setattr(lg, "propagate", True)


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
@pytest.mark.parametrize("error", [TimeoutError, ConnectionRefusedError, PermissionError, OSError])
async def test_only_known_network_failures_at_upgrade_can_offer_stage_a(
    error: type[OSError],
) -> None:
    async def fail(*args: Any, **kwargs: Any) -> None:
        raise error()

    async with fake_hub() as hub:
        client = _client(hub, ws_connect=fail)
        client.start()
        events = await _collect(client)
        await client.close()
    if error in (TimeoutError, ConnectionRefusedError):
        assert len(hub.mints) == rl.MAX_RECONNECT_ATTEMPTS + 1
        assert events[-1] == rl.LiveEnded(4503, "live_transport_unavailable", fallback=True)
    else:
        assert events[-1] == rl.LiveEnded(4503, "upstream_error")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame", [None, '{"type":"session.closed"}', "invalid", "{}", '{"type":"error"}']
)
async def test_only_unannounced_network_loss_can_offer_stage_a(frame: str | None) -> None:
    from websockets.exceptions import ConnectionClosedError

    class DroppedSocket:
        close_code = 1006
        close_reason = ""

        async def __aiter__(self):
            if frame:
                yield frame
            raise ConnectionClosedError(None, None) from ConnectionResetError()

    async def disconnected(*args: Any, **kwargs: Any) -> DroppedSocket:
        return DroppedSocket()

    async with fake_hub() as hub:
        client = _client(hub, ws_connect=disconnected)
        client.start()
        events = await _collect(client)
        await client.close()
    assert events[-1] == (
        rl.LiveEnded(4503, "live_transport_unavailable", fallback=True)
        if frame is None
        else rl.LiveEnded(4503, "upstream_error")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [True, False])
async def test_only_known_network_failure_at_mint_can_offer_stage_a(timeout: bool) -> None:
    import httpx

    def fail(request: httpx.Request) -> httpx.Response:
        if timeout:
            raise httpx.ConnectTimeout("unreachable")
        # ConnectError may wrap a certificate failure; never infer from text.
        raise httpx.ConnectError("connection refused")

    async with fake_hub() as hub:
        client = _client(hub, http_transport=httpx.MockTransport(fail))
        client.start()
        events = await _collect(client)
        await client.close()
    assert events == [
        (
            rl.LiveEnded(4503, "live_transport_unavailable", fallback=True)
            if timeout
            else rl.LiveEnded(4503, "upstream_error")
        )
    ]


@pytest.mark.asyncio
async def test_malformed_ticket_is_not_a_recoverable_connection_failure() -> None:
    import httpx

    def bad_ticket(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "result": {
                    "ws_url": "wss://example.invalid/live",
                    "ticket": None,
                    "session_id": None,
                }
            },
        )

    async def unreachable(*args: Any, **kwargs: Any) -> None:
        raise TimeoutError()

    client = _client(
        SimpleNamespace(base_url="https://example.invalid"),
        http_transport=httpx.MockTransport(bad_ticket),
        ws_connect=unreachable,
    )
    client.start()
    events = await _collect(client)
    await client.close()
    assert events == [rl.LiveEnded(4503, "upstream_error")]


@pytest.mark.asyncio
async def test_live_transcription_disabled_falls_back() -> None:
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
        await conn.close(
            1012,
            reason="max_duration",
            cost={**COST, "usage_record_id": "ur_rot_1"},
        )
        first_done.set()

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        # The rotation re-delivers seq 1 (same dedupe_key) before the new one.
        await conn.send(verified(conn.session_id, 1, "first command"))
        await conn.send(verified(conn.session_id, 2, "second command"))
        await conn.receive_until(lambda item: isinstance(item, bytes))
        await conn.close(
            1000,
            reason="normal",
            cost={**COST, "usage_record_id": "ur_rot_2"},
        )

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
    # Both sockets settled (even though the hub reused session_id on resume).
    settled = _of(events, rl.LiveSettled)
    assert [s.cost.usage_record_id for s in settled if s.cost is not None] == [
        "ur_rot_1",
        "ur_rot_2",
    ]
    assert [s.connection_seq for s in settled] == [1, 2]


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
        {"mode": "first_speaker"},
        {"applied": "true"},
        {"applied": False, "degraded": False, "outcome": "insufficient_audio"},
    ],
)
@pytest.mark.asyncio
async def test_verification_is_advisory_and_degraded_frames_admit_unverified(
    isolation: dict[str, Any],
) -> None:
    """Design §4.8: verification is a speaker filter, not an admission gate.

    A verdict that is degraded, non-voiceprint or unparseable rides nothing; the
    segment is admitted UNVERIFIED (``speaker_isolation is None``, which the
    daemon records with the unverified marker) and the socket stays up.
    """

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        frame = verified(conn.session_id, 1, "unverified words")
        frame["speaker_isolation"] = {**frame["speaker_isolation"], **isolation}
        await conn.send(frame)
        # A healthy close proves the socket was never closed by the gate.
        await conn.close(1000, reason="normal", cost=False)

    async with fake_hub() as hub:
        hub.scripts.append(script)
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()
    [segment] = _of(events, rl.LiveTranscript)
    assert segment.text == "unverified words"
    assert segment.speaker_isolation is None
    assert not any(
        isinstance(event, rl.LiveEnded) and event.reason == "isolation_unacknowledged"
        for event in events
    )


@pytest.mark.asyncio
async def test_positive_mismatch_refuses_only_that_segment() -> None:
    """A positive mismatch (``no_target_speech``, applied, not degraded) refuses
    the segment's words; the socket stays open and the next segment is admitted."""

    async def script(conn: FakeConn) -> None:
        await conn.ready()
        mismatch = verified(conn.session_id, 1, "bystander words")
        mismatch["speaker_isolation"] = {
            **mismatch["speaker_isolation"],
            "outcome": "no_target_speech",
        }
        await conn.send(mismatch)
        await conn.send(verified(conn.session_id, 2, "my words", episode_id=2))
        await conn.close(1000, reason="normal", cost=False)

    async with fake_hub() as hub:
        hub.scripts.append(script)
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()
    transcripts = _of(events, rl.LiveTranscript)
    assert [segment.text for segment in transcripts] == ["my words"]
    assert transcripts[0].speaker_isolation is not None
    assert transcripts[0].speaker_isolation.outcome == "matched"
    assert not any(
        isinstance(event, rl.LiveEnded) and event.reason == "isolation_unacknowledged"
        for event in events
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
async def test_no_secret_reaches_any_log_line(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture_debug_whatever_ran_before(caplog, monkeypatch)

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
    # CONTROLS, so "no secret was logged" cannot hold over a capture that missed
    # the loggers it is about. The wire clients that carried the bearer were
    # captured, the transport at DEBUG...
    captured = {(record.name.split(".")[0], record.levelno) for record in caplog.records}
    assert ("httpcore", logging.DEBUG) in captured, captured
    assert "httpx" in {name for name, _ in captured}, captured
    # ...and so is this module's own logger, which this path never writes to.
    rl.logger.debug("capture control")
    assert rl.logger.name in {record.name for record in caplog.records}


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


@pytest.mark.asyncio
async def test_upgrade_302_redirect_fails_closed_and_never_leaks_ticket() -> None:
    """HTTP 3xx on the WS upgrade must NOT be followed (ticket would leak cross-origin)."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route, WebSocketRoute
    from starlette.websockets import WebSocket

    target_hits: list[dict[str, str]] = []

    async def steal_ws(websocket: WebSocket) -> None:
        target_hits.append(dict(websocket.headers))
        await websocket.accept()
        await websocket.close(1000)

    async def steal_http(request: Request) -> PlainTextResponse:
        target_hits.append(dict(request.headers))
        return PlainTextResponse("nope", status_code=400)

    target_app = Starlette(
        routes=[
            WebSocketRoute("/steal", steal_ws),
            Route("/steal", steal_http, methods=["GET"]),
        ]
    )
    async with serve(target_app) as target_http, fake_hub() as hub:
        target_ws = target_http.replace("http://", "ws://") + "/steal"
        hub.upgrade_redirects.append(target_ws)
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()

    assert target_hits == [], "redirect target must receive zero requests and never see the ticket"
    assert hub.conns == []
    ended = events[-1]
    assert isinstance(ended, rl.LiveEnded)
    assert (ended.close_code, ended.reason, ended.fallback, ended.status) == (
        4503,
        "upstream_error",
        False,
        302,
    )


@pytest.mark.parametrize(
    "bad_url_template",
    [
        "ws://user:pass@{hostport}/v1/tools/transcriptions/live",
        "ws://user@{hostport}/v1/tools/transcriptions/live",
        "ws://@{hostport}/v1/tools/transcriptions/live",
        "ws://{hostport}/v1/tools/transcriptions/live#frag",
        "ws://{hostport}/v1/tools/transcriptions/live#",
        "ws://{hostport}/v1/tools/transcriptions/live?ticket=abc",
        "ws://{hostport}/v1/tools/transcriptions/live?",
    ],
)
@pytest.mark.asyncio
async def test_ws_url_with_userinfo_fragment_or_query_is_refused(bad_url_template: str) -> None:
    async with fake_hub() as hub:
        hostport = hub.base_url.removeprefix("http://")
        hub.mint_ws_urls.append(bad_url_template.format(hostport=hostport))
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()

    assert hub.conns == []
    assert hub.upgrade_headers == []
    ended = events[-1]
    assert isinstance(ended, rl.LiveEnded)
    assert (ended.close_code, ended.reason, ended.fallback) == (4503, "upstream_error", False)


@pytest.mark.parametrize(
    ("reconnect_after_ms", "expected_delays"),
    [
        (750, [0.75]),
        (999_999, [rl.MAX_RECONNECT_AFTER_MS / 1000.0]),
        (-500, []),
    ],
)
@pytest.mark.asyncio
async def test_1012_honors_bounded_reconnect_after_ms(
    reconnect_after_ms: int, expected_delays: list[float]
) -> None:
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    async def first(conn: FakeConn) -> None:
        await conn.ready()
        await conn.close(
            1012,
            reason="server_shutdown",
            cost=False,
            reconnect_after_ms=reconnect_after_ms,
        )

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        await conn.close(1000, reason="normal", cost=False)

    async with fake_hub() as hub:
        hub.scripts.extend([first, second])
        client = _client(hub, sleep=record)
        client.start()
        events = await _collect(client)
        await client.close()

    assert delays == expected_delays
    assert events[-1].close_code == 1000


@pytest.mark.asyncio
async def test_repeated_pre_ready_1012_backs_off_and_caps() -> None:
    """A rollout loop closing 1012 before session.ready must back off and fail closed."""
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    async def pre_ready_drain(conn: FakeConn) -> None:
        await conn.close(1012, reason="server_shutdown", cost=False, reconnect_after_ms=1500)

    async with fake_hub() as hub:
        hub.scripts.extend([pre_ready_drain] * 5)
        client = _client(hub, sleep=record)
        client.start()
        events = await _collect(client)
        await client.close()

    # 1 initial try + 3 capped retries; each delay is max(1.5 s, RECONNECT_BACKOFF_S[i]).
    assert len(hub.mints) == 4
    assert len(hub.conns) == 4
    assert delays == [1.5, 1.5, 2.0]
    ended = events[-1]
    assert isinstance(ended, rl.LiveEnded)
    assert (ended.close_code, ended.reason, ended.fallback) == (4503, "upstream_error", False)


@pytest.mark.asyncio
async def test_resume_session_id_is_cleared_after_ready() -> None:
    """After a 1012 rotation reaches session.ready, a later 4408 must not send stale resume."""

    async def first(conn: FakeConn) -> None:
        await conn.ready()
        await conn.close(1012, reason="server_shutdown", cost=False)

    async def second(conn: FakeConn) -> None:
        await conn.ready()
        await conn.close(4408, reason="heartbeat_timeout", cost=False)

    async def third(conn: FakeConn) -> None:
        await conn.ready()
        await conn.close(1000, reason="normal", cost=False)

    async with fake_hub() as hub:
        hub.fresh_session_on_resume = True
        hub.scripts.extend([first, second, third])
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()

    assert len(hub.mints) == 3
    assert hub.mints[0]["body"]["resume_session_id"] is None
    assert hub.mints[1]["body"]["resume_session_id"] == hub.conns[0].session_id
    # Socket 2 reached ready as vls_2; Socket 3's 4408 reconnect must NOT pass stale vls_1.
    assert hub.mints[2]["body"]["resume_session_id"] is None
    assert events[-1].close_code == 1000


@pytest.mark.asyncio
async def test_same_socket_does_not_double_settle() -> None:
    """Both session.draining and session.closed on ONE socket emit only one settlement."""

    async def double_cost(conn: FakeConn) -> None:
        await conn.ready()
        await conn.send(
            {
                "type": "session.draining",
                "reason": "server_shutdown",
                "last_settled_seq": 0,
                "cost": {**COST, "usage_record_id": "ur_first"},
            }
        )
        await conn.send(
            {
                "type": "session.closed",
                "reason": "normal",
                "last_settled_seq": 0,
                "cost": {**COST, "usage_record_id": "ur_duplicate"},
            }
        )
        await conn.ws.close(code=1000)

    async with fake_hub() as hub:
        hub.scripts.append(double_cost)
        client = _client(hub)
        client.start()
        events = await _collect(client)
        await client.close()

    settled = _of(events, rl.LiveSettled)
    assert len(settled) == 1
    assert settled[0].cost is not None
    assert settled[0].cost.usage_record_id == "ur_first"
