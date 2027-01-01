"""A message typed to a BUSY session is queued, never rejected.

THE INCIDENT THESE TESTS PIN (2026-11-04). The operator typed two messages to a
session whose runtime was alive but mid-turn on a host at load ~100; the owner
did not acknowledge inside the desktop control envelope, ``POST /messages``
answered ``503 runtime_busy``, the renderer's bounded resends were spent the same
way, and the composer showed "The agent is busy, so your message wasn't sent" —
the two messages never reached the transcript.

The route now QUEUES such a message into the owner's own inbox
(``routes.desktop_sessions._queue_or_refuse``) when the owner drains it live
(``live-inbox-v1``), answering ``status: "queued"``. These cells drive the REAL
route against a REAL loopback owner (``_FakeOwner``) that parks the admission,
so the ack genuinely times out — no route double.

The at-most-once half (the owner took the socket write AND the spooled copy
exists) is proved against a real ``Session`` in
``tests/unit/session/runtime/test_live_inbox_drain.py``.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from local_operator.mobile import attach_client
from local_operator.session.inline_ui_text import INLINE_UI_V1
from local_operator.session.runtime import registry
from local_operator.session.runtime.inbox import SOURCE_USER, inbox_path, peek_inbox
from local_operator.session.runtime.types import (
    BUSY_DELIVERY_CAPABILITY,
    BUSY_DELIVERY_UNSUPPORTED,
    LIVE_INBOX_CAPABILITY,
)
from tests.unit.server.test_desktop_admission_ack import (
    DEADLOCK_GUARD_S,
    TOKEN,
    _Harness,
    _post,
)
from tests.unit.session.test_ownerless_read import _FakeOwner, _record

#: The admission ack bound for these cells. The production value is 15 s
#: (``attach_client.ACK_TIMEOUT_S``); the property under test is what the route
#: does once it expires, not how long it takes, so it is shortened.
ACK_S = 0.5


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetic token, isolated config dir and HOME: no live session is reachable."""
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)


@pytest.fixture(autouse=True)
def _short_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    original = attach_client.AttachClient._request_frame

    async def bounded(self, op, *, deadline_s=attach_client.ACK_TIMEOUT_S, **fields):
        if op in ("prompt", "steer"):
            deadline_s = ACK_S
        return await original(self, op, deadline_s=deadline_s, **fields)

    monkeypatch.setattr(attach_client.AttachClient, "_request_frame", bounded)


def _publish(
    root: Path,
    owner: _FakeOwner,
    session_id: str,
    *,
    live_inbox: bool,
    busy_delivery: bool = False,
    inline_ui: bool = False,
) -> None:
    record = _record(session_id, owner.port, cwd=root)
    if inline_ui:
        record.capabilities = [*record.capabilities, INLINE_UI_V1]
    if live_inbox:
        record.capabilities = [*record.capabilities, LIVE_INBOX_CAPABILITY]
    if busy_delivery:
        record.capabilities = [*record.capabilities, BUSY_DELIVERY_CAPABILITY]
    registry.publish(record, root)
    (root / "sessions" / session_id / ".session.pid").write_text(str(record.pid))


@pytest.mark.asyncio
@pytest.mark.parametrize("inline_ui", [False, True])
async def test_a_busy_owner_that_drains_live_gets_the_message_queued(
    tmp_path: Path, inline_ui: bool
) -> None:
    """503 runtime_busy before the fix; a durable queued receipt after it."""
    park = asyncio.Event()  # never set: the owner takes the frame and never acks
    async with _Harness(tmp_path) as harness:
        owner = _FakeOwner(
            harness.session_id,
            tmp_path,
            sync_on_connect=True,
            answer_prompts=True,
            park_prompts=park,
        )
        await owner.start()
        _publish(tmp_path, owner, harness.session_id, live_inbox=True)
        try:
            request_id = str(uuid.uuid4())
            assert harness.client is not None
            url = f"/v1/desktop/sessions/{harness.session_id}/messages"
            body = {"request_id": request_id, "text": "are you there?"}
            response = await asyncio.wait_for(
                harness.client.post(
                    url, json={**body, **({"inline_ui": True} if inline_ui else {})}
                ),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "queued", result
            assert result["command_id"] == request_id
            assert "busy" in result["detail"]

            rows = peek_inbox(tmp_path / "sessions" / harness.session_id)
            assert [(r.text, r.source, r.command_id, r.mode) for r in rows] == [
                ("are you there?", SOURCE_USER, request_id, "mailbox")
            ]

            # A RETRY OF THE SAME REQUEST REPLAYS THE RECEIPT, it does not spool
            # a second row (the receipt journal keys on the request id).
            assert rows[0].inline_ui is inline_ui
            assert rows[0].sender["input_surface"] == "desktop"
            again = await asyncio.wait_for(
                harness.client.post(url, json={**body, "inline_ui": not inline_ui}),
                DEADLOCK_GUARD_S,
            )
            assert again.status_code == 200, again.text
            assert again.json()["result"]["status"] == "queued"
            assert again.json()["result"]["replayed"] is True
            assert len(peek_inbox(tmp_path / "sessions" / harness.session_id)) == 1
        finally:
            park.set()
            await owner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("retry_handoff", [False, True])
async def test_only_local_admission_claims_the_draft_stt_receipts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: bool, retry_handoff: bool
) -> None:
    """Real HTTP cascade → daemon restart → desktop admit/spool → owner journal."""
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace

    from pydantic import SecretStr

    from local_operator.analytics import recorder as recorder_module
    from local_operator.analytics.store import AnalyticsStore
    from local_operator.server import dependencies as deps
    from local_operator.server.routes import stt
    from local_operator.server.utils.desktop_receipts import DesktopReceipts
    from local_operator.server.utils.desktop_sessions import DesktopSessions
    from local_operator.session.channel_spend import (
        PENDING_SIDECAR_NAME,
        read_pending_records,
    )
    from local_operator.stt import cascade
    from tests.unit.server.test_server_stt import _WAV_BYTES, FakeStore, FakeUpstream
    from tests.unit.session.test_channel_spend_session import (
        _settle,
        make_session,
        published,
    )

    async def available(*args, **kwargs):
        return True

    async def keyed(*args, **kwargs):
        return SecretStr("synthetic")

    monkeypatch.setattr(cascade, "has_persisted_radient_credential", available)
    monkeypatch.setattr(cascade, "resolve_radient_credential", keyed)
    hub = FakeUpstream(
        lambda request: (
            200,
            {
                "result": {
                    "text": "dictated words",
                    "provider": "elevenlabs",
                    "status": "completed",
                    "model": "scribe_v2",
                    "duration": 2.21,
                    "cost": {
                        "v": 1,
                        "unit": "second",
                        "amount_usd": "0.000183",
                        "basis": "subscription-api-equivalent",
                        "usage_record_id": "synthetic-use",
                    },
                }
            },
        )
    )
    db = tmp_path / "analytics.db"
    recorder = recorder_module.reset_recorder_for_test(AnalyticsStore(db_path=db))
    park = asyncio.Event()
    try:
        async with _Harness(tmp_path) as harness:
            harness.app.include_router(stt.router)
            harness.app.state.env_config = SimpleNamespace(radient_api_base_url=hub.base_url)
            harness.app.dependency_overrides[deps.get_provider_auth_store] = lambda: FakeStore()
            client = harness.client
            assert client is not None
            sessions = tmp_path / "sessions"
            directory = sessions / harness.session_id
            # Exercise both a cold draft and a viewer that named a speculative
            # warm (its residual directory does NOT prove materialisation).
            form = {"composer": "true", "audio_duration_s": "59", "amount_micro": "42"}
            warm = await harness.pool.mint_draft(str(harness.inputs))
            if busy:
                (sessions / warm).mkdir()
                (sessions / warm / ".execution-lease").touch()
                form["session_id"] = warm
                if retry_handoff:
                    # A daemon restart loses the registry, not the speculative
                    # directory. It must still receive no owner-side charge.
                    await harness.pool.close()
                    harness.app.state.desktop_sessions = DesktopSessions(tmp_path)
            before = set(sessions.iterdir())
            response = await client.post(
                "/v1/stt/transcriptions",
                files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
                data=form,
            )
            assert response.status_code == 200, response.text
            take = response.json()["result"]
            spend, key = take["spend"], take["stt_receipt_id"]
            assert take["path"] == "provider_stt_radient"
            assert len(key) == 32 and key != spend["record_id"]
            assert spend["funding"] == "subscription" and spend["session_id"] == ""
            assert spend["billing_basis"] == "subscription_api_equivalent"
            assert spend["units"] == 3 and spend["amount_micro"] == 183
            assert set(sessions.iterdir()) == before and not read_pending_records(directory)
            assert not read_pending_records(sessions / warm)
            assert len(hub.requests) == 1 and hub.requests[0]["path"].endswith(
                "/tools/transcriptions"
            )
            harness.app.state.desktop_receipts.close()
            harness.app.state.desktop_receipts = DesktopReceipts(tmp_path)
            owner = _FakeOwner(
                harness.session_id,
                tmp_path,
                sync_on_connect=True,
                answer_prompts=True,
                park_prompts=park if busy else None,
            )
            await owner.start()
            _publish(tmp_path, owner, harness.session_id, live_inbox=True)
            try:
                url = f"/v1/desktop/sessions/{harness.session_id}/messages"
                body = {
                    "request_id": str(uuid.uuid4()),
                    "text": "edited words",
                    "stt_receipt_ids": [key, key, "missing"],
                }
                denied = await client.post(
                    url, json=body, headers={"Authorization": "Bearer wrong"}
                )
                assert denied.status_code in {401, 403} and not read_pending_records(directory)
                sidecar = directory / PENDING_SIDECAR_NAME
                if retry_handoff:
                    # Fail the real append even on a runner that ignores chmod.
                    sidecar.mkdir()
                sent = await client.post(url, json=body)
                assert sent.status_code == 200, sent.text
                assert sent.json()["result"]["status"] == ("queued" if busy else "admitted")
                assert "stt_receipt_ids" not in owner.prompts[0]
                if retry_handoff:
                    sidecar.rmdir()
                    harness.app.state.desktop_receipts.close()
                    harness.app.state.desktop_receipts = DesktopReceipts(tmp_path)
                    assert not read_pending_records(directory)
                again = await client.post(url, json=body)
                assert again.json()["result"]["replayed"] is True
                assert len(owner.prompts) == 1
                assert len(peek_inbox(directory)) == int(busy)
                changed = await client.post(url, json={**body, "stt_receipt_ids": []})
                assert changed.status_code == 409
                assert len(read_pending_records(directory)) == 1
                other = sessions / "other"
                other.mkdir()
                (other / "desktop.json").write_text("{}")
                harness.app.state.desktop_receipts.claim_stt("other", [key])
                assert read_pending_records(other) == []
            finally:
                park.set()
                await owner.stop()
                await harness.app.state.desktop_sessions.close()
            session = make_session(sessions, session_name=harness.session_id)
            await session.ingest_stt_handoffs()
            await _settle(session)
            payload = published(session._frontend_state_store)
            assert payload.total_micro == 183 and payload.pending is None
            assert payload.by_funding == {"subscription": 183}
            assert len(session.transcript.channel_spend_rows()) == 1
            session.transcript.close()
            recorder.flush_for_test()
            with closing(sqlite3.connect(db)) as conn:
                assert conn.execute(
                    "SELECT record_id, rev, session_id, amount_micro FROM channel_calls"
                ).fetchall() == [(spend["record_id"], 1, harness.session_id, 183)]
    finally:
        hub.stop()
        recorder_module.reset_recorder_for_test()


@pytest.mark.asyncio
async def test_remote_admission_replay_cannot_acquire_a_local_stt_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prior peer success is not a local admission, even if the chat moves home."""
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from local_operator.server.utils.desktop_receipts import DesktopReceipts
    from local_operator.session.channel_spend import (
        ChannelSpendRecord,
        read_pending_records,
    )

    async with _Harness(tmp_path) as harness:
        receipts = DesktopReceipts(tmp_path)
        harness.app.state.desktop_receipts = receipts
        record = ChannelSpendRecord(record_id="stt:peer", channel="stt", amount_micro=127)
        _, key = receipts.issue_stt(record)
        assert key
        admit = AsyncMock(return_value=("accepted", False))
        bridge = SimpleNamespace(
            remote_row=object(),
            remote=SimpleNamespace(admit_prompt=admit),
            prepare_peer_images=AsyncMock(return_value=[]),
            refresh_watch=AsyncMock(),
        )

        @asynccontextmanager
        async def destination(*args, **kwargs):
            yield bridge

        monkeypatch.setattr(harness.pool, "session", destination)
        assert harness.client is not None
        url = f"/v1/desktop/sessions/{harness.session_id}/messages"
        body = {"text": "peer", "request_id": str(uuid.uuid4()), "stt_receipt_ids": [key]}
        sent = await harness.client.post(url, json=body)
        assert sent.status_code == 200, sent.text
        for placement in (object(), None):
            bridge.remote_row = placement
            replay = await harness.client.post(url, json=body)
            assert replay.json()["result"]["replayed"] is True
        admit.assert_awaited_once()
        assert not read_pending_records(tmp_path / "sessions" / harness.session_id)
        assert receipts.issue_stt(record)[1] == key


@pytest.mark.asyncio
async def test_an_owner_that_does_not_drain_live_keeps_the_busy_refusal(tmp_path: Path) -> None:
    """No ``live-inbox-v1`` -> nothing would read the row; the honest answer stays 503."""
    park = asyncio.Event()
    async with _Harness(tmp_path) as harness:
        owner = _FakeOwner(
            harness.session_id,
            tmp_path,
            sync_on_connect=True,
            answer_prompts=True,
            park_prompts=park,
        )
        await owner.start()
        _publish(tmp_path, owner, harness.session_id, live_inbox=False)
        try:
            response = await asyncio.wait_for(
                _post(harness, request_id=str(uuid.uuid4())), DEADLOCK_GUARD_S
            )
            assert response.status_code == 503, response.text
            assert response.json()["detail"]["code"] == "runtime_busy"
            assert not inbox_path(tmp_path / "sessions" / harness.session_id).exists() or not (
                peek_inbox(tmp_path / "sessions" / harness.session_id)
            )
        finally:
            park.set()
            await owner.stop()


@pytest.mark.asyncio
async def test_a_steer_to_a_busy_owner_is_queued_as_a_steer(tmp_path: Path) -> None:
    """The mode rides the row, so the live drain joins it to the turn in flight."""
    park = asyncio.Event()
    async with _Harness(tmp_path) as harness:
        owner = _FakeOwner(
            harness.session_id,
            tmp_path,
            sync_on_connect=True,
            answer_prompts=True,
            park_prompts=park,
        )
        await owner.start()
        _publish(tmp_path, owner, harness.session_id, live_inbox=True)
        try:
            assert harness.client is not None
            request_id = str(uuid.uuid4())
            response = await asyncio.wait_for(
                harness.client.post(
                    f"/v1/desktop/sessions/{harness.session_id}/messages",
                    json={
                        "request_id": request_id,
                        "text": "also check X",
                        "mode": "steer",
                        "inline_ui": True,
                    },
                ),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 200, response.text
            assert response.json()["result"]["status"] == "queued"
            raw = inbox_path(tmp_path / "sessions" / harness.session_id).read_text()
            assert json.loads(raw.splitlines()[0])["mode"] == "steer"
            assert peek_inbox(tmp_path / "sessions" / harness.session_id)[0].inline_ui is True
        finally:
            park.set()
            await owner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["queue", "both"])
async def test_a_capable_owner_busy_delivery_to_a_busy_owner_is_refused_not_downgraded(
    tmp_path: Path, delivery: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``queue``/``both`` send to a CAPABLE busy owner keeps the busy refusal (F2).

    The owner advertises ``busy-delivery-v1`` so the 409 capability gate
    (``attached.admit_prompt``) lets the frame through; the parked admission
    then times out, and ``_queue_or_refuse`` must refuse at its own F2 arm
    (``if body.delivery in ("queue", "both")``) because the spool row
    (``InboxLine(mode='steer'|...)``) carries no delivery mode — queueing
    would deliver the message as an URGENT steer while the receipt says
    "queued", the silent downgrade the delivery modes exist to prevent.
    The spy proves the F2 arm was reached (not the capability gate), the
    response is the re-raised 503 ``runtime_busy``, and no row is spooled.
    """
    from local_operator.server.routes import desktop_sessions as ds

    calls: list[str | None] = []
    real = ds._queue_or_refuse

    async def spy(request, session_id, body, error, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(body.delivery)
        return await real(request, session_id, body, error, **kwargs)

    monkeypatch.setattr(ds, "_queue_or_refuse", spy)
    park = asyncio.Event()
    async with _Harness(tmp_path) as harness:
        owner = _FakeOwner(
            harness.session_id,
            tmp_path,
            sync_on_connect=True,
            answer_prompts=True,
            park_prompts=park,
        )
        await owner.start()
        _publish(
            tmp_path, owner, harness.session_id, live_inbox=True, busy_delivery=True, inline_ui=True
        )
        try:
            assert harness.client is not None
            response = await asyncio.wait_for(
                harness.client.post(
                    f"/v1/desktop/sessions/{harness.session_id}/messages",
                    json={
                        "request_id": str(uuid.uuid4()),
                        "text": "hold this, do not interrupt",
                        "delivery": delivery,
                        "inline_ui": True,
                    },
                ),
                DEADLOCK_GUARD_S,
            )
            assert calls == [delivery], "the F2 arm in _queue_or_refuse must be reached"
            # The advertising owner gets both flags on one admission, even
            # though this non-urgent mode cannot safely fall back to the spool.
            (frame,) = owner.prompts
            assert frame["delivery"] == delivery and frame["inline_ui"] is True
            assert response.status_code == 503, response.text
            assert response.json()["detail"]["code"] == "runtime_busy"
            rows = peek_inbox(tmp_path / "sessions" / harness.session_id)
            assert rows == [], "a refused delivery must not be spooled"
        finally:
            park.set()
            await owner.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["queue", "both"])
async def test_a_non_capable_owner_delivery_is_refused_at_the_capability_gate(
    tmp_path: Path, delivery: str
) -> None:
    """A ``queue``/``both`` send to an owner WITHOUT ``busy-delivery-v1`` is 409.

    Pins the desktop admit path's own capability gate (``attached.py``): the
    owner never advertised the token, so the send is refused before the
    frame is sent and ``_queue_or_refuse`` is never reached — no busy-owner
    refusal, no spool row.
    """
    park = asyncio.Event()
    async with _Harness(tmp_path) as harness:
        owner = _FakeOwner(
            harness.session_id,
            tmp_path,
            sync_on_connect=True,
            answer_prompts=True,
            park_prompts=park,
        )
        await owner.start()
        _publish(tmp_path, owner, harness.session_id, live_inbox=True)
        try:
            assert harness.client is not None
            response = await asyncio.wait_for(
                harness.client.post(
                    f"/v1/desktop/sessions/{harness.session_id}/messages",
                    json={
                        "request_id": str(uuid.uuid4()),
                        "text": "hold this, do not interrupt",
                        "delivery": delivery,
                    },
                ),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 409, response.text
            assert response.json()["detail"] == BUSY_DELIVERY_UNSUPPORTED
            rows = peek_inbox(tmp_path / "sessions" / harness.session_id)
            assert rows == [], "a refused delivery must not be spooled"
        finally:
            park.set()
            await owner.stop()


@pytest.mark.asyncio
async def test_admit_prompt_converts_turn_in_flight_to_steer_preserving_all_metadata() -> None:
    """``admit_prompt`` sends ``wait_for_turn=False`` and steers on ``TurnInFlight``.

    Verifies same ``command_id`` and full attachment/metadata preservation across
    ``images``, ``files``, ``audio``, ``input_mode``, ``input_path``, ``delivery``,
    and ``inline_ui``, while omitting ``wait_for_turn`` on the ``steer`` resend.
    """
    from types import SimpleNamespace
    from typing import Any, cast

    from local_operator.session.attached import AttachedSession
    from local_operator.session.errors import TURN_IN_FLIGHT

    class _TurnInFlightClient:
        connected = True
        _document_attachments_supported = True
        _busy_delivery_supported = True

        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        async def request_ack_with_duplicate(self, op: str, **fields: Any) -> tuple[str, bool]:
            self.calls.append((op, dict(fields)))
            if op == "prompt":
                assert fields.get("wait_for_turn") is False
                # Wire-shape refusal (plain RuntimeError carrying TURN_IN_FLIGHT).
                raise RuntimeError(TURN_IN_FLIGHT)
            return ("steered", False)

    session = object.__new__(AttachedSession)
    client = _TurnInFlightClient()
    cast(Any, session)._client = client
    cast(Any, session)._owner = SimpleNamespace(placement=SimpleNamespace(is_local=True))

    async def _bound() -> None:
        return None

    cast(Any, session)._ensure_bound = _bound

    cmd_id = str(uuid.uuid4())
    images = [{"data": "aGVsbG8=", "mime_type": "image/png"}]
    files = [{"digest": "a" * 32, "name": "spec.pdf", "bytes": 42}]
    audio = [{"data": "AAAA", "mime_type": "audio/wav"}]
    detail, duplicate = await session.admit_prompt(
        "follow up",
        command_id=cmd_id,
        images=images,
        steer=False,
        input_mode="dictated",
        input_path="provider_stt_radient",
        audio=audio,
        files=files,
        delivery="queue",
        inline_ui=True,
    )

    assert (detail, duplicate) == ("steered", False)
    assert [op for op, _ in client.calls] == ["prompt", "steer"]
    prompt_fields = client.calls[0][1]
    steer_fields = client.calls[1][1]
    assert prompt_fields["wait_for_turn"] is False
    assert "wait_for_turn" not in steer_fields
    expected_shared = {
        "text": "follow up",
        "images": images,
        "command_id": cmd_id,
        "input_mode": "dictated",
        "input_path": "provider_stt_radient",
        "audio": audio,
        "files": files,
        "delivery": "queue",
        "inline_ui": True,
    }
    assert steer_fields == expected_shared
    assert {k: v for k, v in prompt_fields.items() if k != "wait_for_turn"} == expected_shared


@pytest.mark.asyncio
async def test_admit_prompt_does_not_convert_other_runtime_errors_to_steer() -> None:
    """Negative control: unrelated RuntimeErrors propagate instead of steering."""
    from types import SimpleNamespace
    from typing import Any, cast

    from local_operator.session.attached import AttachedSession

    class _RefusingClient:
        connected = True

        def __init__(self) -> None:
            self.ops: list[str] = []

        async def request_ack_with_duplicate(self, op: str, **fields: Any) -> tuple[str, bool]:
            self.ops.append(op)
            raise RuntimeError("context compaction is running")

    session = object.__new__(AttachedSession)
    client = _RefusingClient()
    cast(Any, session)._client = client
    cast(Any, session)._owner = SimpleNamespace(placement=SimpleNamespace(is_local=True))

    async def _bound() -> None:
        return None

    cast(Any, session)._ensure_bound = _bound

    with pytest.raises(RuntimeError, match="context compaction is running"):
        await session.admit_prompt("hello", command_id=str(uuid.uuid4()), images=[])
    assert client.ops == ["prompt"]


@pytest.mark.asyncio
async def test_busy_runtime_returning_turn_in_flight_admits_immediately_over_http(
    tmp_path: Path,
) -> None:
    """Real desktop ``POST /messages`` against a busy owner that answers ``TurnInFlight``.

    Proves the message is steered under the same ``command_id`` and returns HTTP
    200 ``admitted`` immediately (no 15 s ``OwnerAckTimeout`` and zero inbox
    spooling).
    """
    from local_operator.session.errors import TURN_IN_FLIGHT

    class _TurnInFlightOwner(_FakeOwner):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.received: list[dict[str, Any]] = []

        async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            self.conns += 1
            self._writers.append(writer)
            try:
                await reader.readline()
                await self._write(
                    writer,
                    {
                        "op": "welcome",
                        "data": {
                            "session_id": self.welcome_session_id,
                            "cwd": self.cwd,
                            "pid": 0,
                        },
                    },
                )
                await self._write(writer, self._sync_frame())
                while True:
                    line = await reader.readline()
                    if not line:
                        return
                    frame = json.loads(line.decode("utf-8", "replace"))
                    op = frame.get("op")
                    if op == "desktop_watch":
                        await self._write(
                            writer, {"op": "ack", "req": frame.get("req"), "data": {}}
                        )
                    elif op == "prompt":
                        self.received.append(frame)
                        await self._write(
                            writer,
                            {
                                "op": "error",
                                "req": frame.get("req"),
                                "message": TURN_IN_FLIGHT,
                            },
                        )
                    elif op == "steer":
                        self.received.append(frame)
                        await self._write(
                            writer,
                            {
                                "op": "ack",
                                "req": frame.get("req"),
                                "detail": "steered",
                                "duplicate": False,
                            },
                        )
            finally:
                writer.close()

    async with _Harness(tmp_path) as harness:
        owner = _TurnInFlightOwner(harness.session_id, tmp_path, sync_on_connect=True)
        await owner.start()
        _publish(tmp_path, owner, harness.session_id, live_inbox=True, busy_delivery=True)
        try:
            assert harness.client is not None
            request_id = str(uuid.uuid4())
            response = await asyncio.wait_for(
                harness.client.post(
                    f"/v1/desktop/sessions/{harness.session_id}/messages",
                    json={"request_id": request_id, "text": "quick follow-up"},
                ),
                DEADLOCK_GUARD_S,
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert result["status"] == "admitted", result
            assert result["command_id"] == request_id
            assert [f["op"] for f in owner.received] == ["prompt", "steer"]
            assert owner.received[0].get("wait_for_turn") is False
            assert "wait_for_turn" not in owner.received[1]
            assert owner.received[0]["command_id"] == owner.received[1]["command_id"] == request_id
            assert peek_inbox(tmp_path / "sessions" / harness.session_id) == []
        finally:
            await owner.stop()


# -- C: _queue_or_refuse during boot/transition when live_inbox_owner is None --


@pytest.mark.asyncio
async def test_queue_or_refuse_during_boot_queues_with_raise_reader_and_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """live_inbox_owner is None while a runtime record/pid exists and bridge is cold:
    write durably with raise_reader=True, warm in background, answer queued."""
    from types import SimpleNamespace

    from local_operator.server.routes import desktop_sessions as ds
    from local_operator.session.attached import RuntimeUnresponsiveError
    from local_operator.session.runtime import inbox as inbox_module
    from local_operator.session.runtime.inbox import SPOOL_RECEIPT_PROMPT
    from local_operator.wakes import spooled as spooled_module

    raised: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        spooled_module, "_raise_reader", lambda cfg, sid: raised.append((Path(cfg), sid))
    )
    async with _Harness(tmp_path) as harness:
        directory = tmp_path / "sessions" / harness.session_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ".session.pid").write_text("4242")
        # Booting cold bridge, no live_inbox_owner.
        monkeypatch.setattr(
            "local_operator.session.runtime.inbox.live_inbox_owner", lambda *_a: None
        )
        from local_operator.session.runtime.types import LIVE_INBOX_CAPABILITY

        monkeypatch.setattr(
            attach_client,
            "find_runtime_record",
            lambda *_a, **_k: (
                SimpleNamespace(pid=4242, capabilities=(LIVE_INBOX_CAPABILITY,)),
                4242,
            ),
        )
        warm_calls: list[int] = []

        class _Remote:
            is_cold = True
            owner_reachable = False
            cwd = str(harness.inputs)

            async def session_was_stopped(self) -> bool:
                return False

        class _Bridge:
            remote_row = None
            warm_task = None
            cwd = str(harness.inputs)
            remote = _Remote()

            def __init__(self) -> None:
                self.users = 1

            async def acquire(self, **_kw: Any) -> Any:
                self.users += 1
                return self.remote

            async def release(self) -> None:
                self.users -= 1

            async def warm(self) -> str:
                warm_calls.append(1)
                return "warming"

        body = ds.Prompt(request_id=str(uuid.uuid4()), text="queued while booting")
        err = RuntimeUnresponsiveError("owner is still starting")
        bridge_obj = _Bridge()
        out = await ds._queue_or_refuse(
            _fake_req(tmp_path), harness.session_id, body, err, bridge=bridge_obj
        )
        assert out["status"] == "queued" and out["detail"] == SPOOL_RECEIPT_PROMPT
        rows = peek_inbox(directory)
        assert len(rows) == 1 and rows[0].command_id == body.request_id

        # ``_raise_reader`` is offloaded to a coalesced background task so
        # ``launchctl`` never blocks HTTP send(200); wait for it to settle.
        raise_task = ds._RAISE_READER_TASKS.get(str(tmp_path))
        if raise_task is not None:
            await asyncio.wait_for(raise_task, timeout=5.0)
        assert len(raised) == 1 and raised[0][1] == harness.session_id

        # Pinned delivery and stopped sessions keep the refusal, unchanged.
        pinned = ds.Prompt(request_id=str(uuid.uuid4()), text="hold", delivery="queue")
        with pytest.raises(RuntimeUnresponsiveError):
            await ds._queue_or_refuse(
                _fake_req(tmp_path), harness.session_id, pinned, err, bridge=_Bridge()
            )
        assert len(peek_inbox(directory)) == 1
        for _ in range(100):
            if warm_calls == [1]:
                break
            await asyncio.sleep(0.02)
        assert warm_calls == [1]
        assert bridge_obj.users == 2
        # Simulate successor drain consuming the row -> hold task releases its ref.
        inbox_module.remove_owner_row(directory, body.request_id)
        for _ in range(200):
            if bridge_obj.users == 1 and not ds._COLD_QUEUE_WARM_TASKS:
                break
            await asyncio.sleep(0.02)
        assert bridge_obj.users == 1, f"hold ref not released after drain: {bridge_obj.users}"


def _fake_req(root: Path) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(config_manager=SimpleNamespace(config_dir=root)))
    )


@pytest_asyncio.fixture(autouse=True)
async def _cleanup_cold_queue_warm_tasks() -> Any:
    from local_operator.server.routes import desktop_sessions as ds

    yield
    tasks = list(ds._COLD_QUEUE_WARM_TASKS) + list(ds._RAISE_READER_TASKS.values())
    for t in tasks:
        t.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
