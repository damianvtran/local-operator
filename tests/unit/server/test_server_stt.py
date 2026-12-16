"""The /v1/stt surface: the paths report, the cascade POST, and its refusals."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from local_operator.server import dependencies as deps
from local_operator.server.app import _LEGACY_CONTROL_PATHS, _legacy_desktop_gated, app
from local_operator.server.routes import stt as stt_routes
from local_operator.stt import AudioPath


@pytest.fixture(autouse=True)
def _empty_radient(monkeypatch):
    """The app fixture arms a Radient store row; these tests want a clean slate.

    The cascade's Radient probe is stubbed empty by default so a rung's
    availability is what each test says it is; the test that wants Radient
    available overrides this stub.
    """
    from pydantic import SecretStr

    from local_operator.stt import cascade

    async def empty(_config_dir, _base_url, *, store=None):
        return SecretStr("")

    monkeypatch.setattr(cascade, "resolve_radient_credential", empty)

    async def no_probe(_config_dir, _base_url, *, store):
        return False

    monkeypatch.setattr(cascade, "has_persisted_radient_credential", no_probe)


#: A body whose header sniffs as wav, so the executor's mime derivation is
#: exercised through the real ``media.sniff_audio`` on every POST test.
_WAV_BYTES = b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x00" * 64


class FakeStore:
    def __init__(self, keys: dict[str, str] | None = None, *, oauth_access: Any = None):
        self.keys = dict(keys or {})
        self.oauth_access = oauth_access

    async def get_api_key(self, provider, session_id=None, *, read_only=False, **kwargs):
        return self.keys.get(provider)

    async def has_persisted_credential(self, provider, session_id=None):
        return bool(self.keys.get(provider)) or (
            provider == "radient" and self.oauth_access is not None
        )

    async def get_persisted_api_key(self, provider, session_id=None, *, kinds=None):
        return self.keys.get(provider)

    async def get_oauth_access(self, provider, session_id=None, *, read_only=False):
        if provider == "radient":
            return self.oauth_access
        return None


@pytest.fixture
def store_override():
    """Point the routes' store dependency at a fake, and clean up after."""

    def apply(store: FakeStore) -> None:
        async def override(request=None):
            return store

        app.dependency_overrides[deps.get_provider_auth_store] = override

    yield apply
    app.dependency_overrides.pop(deps.get_provider_auth_store, None)


class FakeUpstream:
    """A threaded HTTP server the real httpx clients are pointed at."""

    def __init__(self, responder: Callable[[dict[str, Any]], tuple[int, Any]]):
        self.requests: list[dict[str, Any]] = []
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler API
                pass

            def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
                length = int(self.headers.get("Content-Length", 0))
                record = {
                    "path": self.path,
                    "headers": dict(self.headers),
                    "body": self.rfile.read(length),
                }
                upstream.requests.append(record)
                status, payload = responder(record)
                data = (
                    payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def elevenlabs_upstream(monkeypatch):
    """Serve a fake ElevenLabs and point the real client at it."""
    servers: list[FakeUpstream] = []

    def serve(responder) -> FakeUpstream:
        upstream = FakeUpstream(responder)
        servers.append(upstream)
        from local_operator.stt import clients as stt_clients

        monkeypatch.setattr(stt_clients, "ELEVENLABS_STT_BASE_URL", upstream.base_url)
        return upstream

    yield serve
    for upstream in servers:
        upstream.stop()


# -- GET /v1/stt/paths -------------------------------------------------------


@pytest.mark.asyncio
async def test_paths_reports_every_rung_in_cascade_order(test_app_client, store_override) -> None:
    store_override(FakeStore())
    response = await test_app_client.get("/v1/stt/paths")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == 200
    result = body["result"]
    assert result["path"] == "none"
    assert result["model_audio_capable"] is False
    assert [rung["path"] for rung in result["rungs"]] == [
        "provider_stt_radient",
        "provider_stt_elevenlabs",
        "provider_stt_openai",
        "provider_stt_superwhisper",
        "model_audio_sidecar",
    ]
    superwhisper = next(r for r in result["rungs"] if r["path"] == "provider_stt_superwhisper")
    assert superwhisper["available"] is False


@pytest.mark.asyncio
async def test_paths_reflects_a_stored_elevenlabs_key(test_app_client, store_override) -> None:
    store_override(FakeStore({"elevenlabs": "el-key"}))
    response = await test_app_client.get("/v1/stt/paths")
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["path"] == "provider_stt_elevenlabs"
    assert result["reason"] == "An ElevenLabs API key is stored."


@pytest.mark.asyncio
async def test_paths_answers_for_the_named_model(
    test_app_client, store_override, monkeypatch
) -> None:
    store_override(FakeStore())
    monkeypatch.setattr(
        stt_routes,
        "_resolve_query_model",
        lambda provider, model: SimpleNamespace(supports_audio_input=True),
    )
    response = await test_app_client.get("/v1/stt/paths?provider=openrouter&model=some-audio-model")
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["path"] == "model_audio_sidecar"
    assert result["model_audio_capable"] is True


@pytest.mark.asyncio
async def test_paths_reports_radient_first_when_it_is_available(
    test_app_client, store_override, monkeypatch
) -> None:
    from pydantic import SecretStr

    from local_operator.stt import cascade

    async def present(_config_dir, _base_url, *, store=None):
        return SecretStr("r-key")

    monkeypatch.setattr(cascade, "resolve_radient_credential", present)

    async def probe(_config_dir, _base_url, *, store):
        return True

    monkeypatch.setattr(cascade, "has_persisted_radient_credential", probe)
    store_override(FakeStore())
    response = await test_app_client.get("/v1/stt/paths")
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["path"] == "provider_stt_radient"
    assert result["reason"] == "Signed in to Radient."


@pytest.mark.asyncio
async def test_paths_refuses_half_a_model_query(test_app_client, store_override) -> None:
    store_override(FakeStore())
    response = await test_app_client.get("/v1/stt/paths?provider=openrouter")
    assert response.status_code == 422
    assert response.json() == {
        "detail": {
            "code": "wire.errors.media.provider_model_pair",
            "params": {},
            "text": "provider and model must be provided together, or neither.",
        }
    }


@pytest.mark.asyncio
async def test_paths_exercises_the_real_model_spec_builder(test_app_client, store_override) -> None:
    """Without a monkeypatch the real builder runs; an unknown pair is a 422."""
    store_override(FakeStore())
    response = await test_app_client.get("/v1/stt/paths?provider=nope&model=nothing")
    assert response.status_code == 422


# -- POST /v1/stt/transcriptions --------------------------------------------


@pytest.mark.asyncio
async def test_transcriptions_200_through_the_real_client(
    test_app_client, store_override, elevenlabs_upstream
) -> None:
    store_override(FakeStore({"elevenlabs": "el-key"}))
    upstream = elevenlabs_upstream(
        lambda record: (200, {"text": "hello from the fake", "language_code": "eng"})
    )

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.webm", _WAV_BYTES, "audio/webm")},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    result = body["result"]
    assert result["text"] == "hello from the fake"
    assert result["path"] == "provider_stt_elevenlabs"
    assert [attempt["outcome"] for attempt in result["attempts"]] == ["ok"]
    assert result["attempts"][0]["path"] == "provider_stt_elevenlabs"
    assert result["duration_s"] >= 0

    assert len(upstream.requests) == 1
    sent = upstream.requests[0]
    assert sent["path"] == "/v1/speech-to-text"
    assert sent["headers"].get("xi-api-key") == "el-key"
    # The sniffed container (wav) governs the multipart, not the declared webm.
    assert b'filename="audio.wav"' in sent["body"]
    assert b"audio/wav" in sent["body"]
    # The default mode is the provider-native cleanup, and the response says so.
    assert b'name="no_verbatim"' in sent["body"] and b"\r\n\r\ntrue\r\n" in sent["body"]
    assert b'name="tag_audio_events"' in sent["body"] and b"\r\n\r\nfalse\r\n" in sent["body"]
    assert result["cleanup"] == "elevenlabs.no_verbatim"
    assert result["raw_text"] is None
    assert result["raw_unavailable"] == "provider_no_verbatim"
    assert result["language"] == "eng"
    assert result["removed"] == []


@pytest.mark.asyncio
async def test_transcriptions_cleanup_off_is_verbatim_on_the_wire(
    test_app_client, store_override, elevenlabs_upstream
) -> None:
    """The disabled path sends neither cleanup field and returns a raw copy."""
    store_override(FakeStore({"elevenlabs": "el-key"}))
    upstream = elevenlabs_upstream(lambda record: (200, {"text": "Um, hello."}))

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
        data={"cleanup": "off"},
    )

    assert response.status_code == 200, response.text
    result = response.json()["result"]
    body = upstream.requests[0]["body"]
    assert b"no_verbatim" not in body
    assert b"tag_audio_events" not in body
    assert result["text"] == "Um, hello."
    assert result["raw_text"] == "Um, hello."
    assert result["raw_unavailable"] == ""
    assert result["cleanup"] == "none"


@pytest.mark.asyncio
async def test_transcriptions_refuses_an_unknown_cleanup_mode(
    test_app_client, store_override, elevenlabs_upstream
) -> None:
    store_override(FakeStore({"elevenlabs": "el-key"}))
    elevenlabs_upstream(lambda record: (200, {"text": "x"}))

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
        data={"cleanup": "bogus"},
    )

    assert response.status_code == 422
    assert "Unknown transcription cleanup mode" in response.json()["detail"]["text"]


@pytest.mark.asyncio
async def test_transcriptions_refuses_edit_before_its_slice(
    test_app_client, store_override, elevenlabs_upstream
) -> None:
    """A recognized mode this build cannot execute is 422, never a fallback."""
    store_override(FakeStore({"elevenlabs": "el-key"}))
    upstream = elevenlabs_upstream(lambda record: (200, {"text": "x"}))

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
        data={"cleanup": "edit"},
    )

    assert response.status_code == 422
    assert "not available yet" in response.json()["detail"]["text"]
    assert upstream.requests == []


@pytest.mark.asyncio
async def test_transcriptions_maps_a_credit_refusal_to_402(
    test_app_client, store_override, elevenlabs_upstream
) -> None:
    store_override(FakeStore({"elevenlabs": "el-key"}))
    elevenlabs_upstream(lambda record: (402, {"detail": {"message": "payment required"}}))

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
    )

    assert response.status_code == 402
    sentence = (
        "Transcription is unavailable: your ElevenLabs credit balance is too low. "
        "Add credits to continue. Upstream responded 402: "
        '{"detail": {"message": "payment required"}}'
    )
    assert response.json()["detail"] == {
        "code": "wire.errors.media.media_refusal",
        "params": {"error": sentence},
        "text": sentence,
    }


@pytest.mark.asyncio
async def test_transcriptions_maps_an_upstream_fault_to_502(
    test_app_client, store_override, elevenlabs_upstream
) -> None:
    store_override(FakeStore({"elevenlabs": "el-key"}))
    elevenlabs_upstream(lambda record: (500, {"error": "the wire said no"}))

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
    )

    assert response.status_code == 502
    # A lower-layer classifier owns this prose. Pin the entire response so
    # extraction cannot lose either its diagnostic tail or the error param.
    sentence = (
        'Transcription failed upstream. Upstream responded 500: {"error": "the wire said no"}'
    )
    assert response.json()["detail"] == {
        "code": "wire.errors.media.media_refusal",
        "params": {"error": sentence},
        "text": sentence,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("model_audio", [False, True])
async def test_transcriptions_409_when_no_rung_exists(
    test_app_client, store_override, monkeypatch, model_audio
) -> None:
    store_override(FakeStore())
    query = "?provider=openrouter&model=audio-model" if model_audio else ""
    if model_audio:
        monkeypatch.setattr(
            stt_routes,
            "_resolve_query_model",
            lambda provider, model: SimpleNamespace(supports_audio_input=True),
        )
    response = await test_app_client.post(
        "/v1/stt/transcriptions" + query,
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
    )

    assert response.status_code == 409
    detail = response.json()["detail"]
    # The existing machine category and resolver extras must survive alongside
    # the new envelope. Compare all rungs, not just the first one's path.
    paths = (await test_app_client.get("/v1/stt/paths" + query)).json()["result"]
    sentence = (
        "The selected model accepts audio input."
        if model_audio
        else "No transcription provider is available and no model is selected for the audio path."
    )
    assert detail == {
        "code": "stt_unavailable",
        "params": {"error": sentence},
        "text": sentence,
        "rungs": paths["rungs"],
        "model_audio": model_audio,
    }


@pytest.mark.asyncio
async def test_transcriptions_forwards_language_and_prompt(
    test_app_client, store_override, elevenlabs_upstream
) -> None:
    store_override(FakeStore({"elevenlabs": "el-key"}))
    upstream = elevenlabs_upstream(lambda record: (200, {"text": "x"}))

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
        data={"language": "en"},
    )
    assert response.status_code == 200, response.text
    assert b'name="language_code"' in upstream.requests[0]["body"]


# -- the managed-mode gate ---------------------------------------------------


def test_the_stt_paths_are_gated_in_managed_mode() -> None:
    assert "/v1/stt/paths" in _LEGACY_CONTROL_PATHS
    assert "/v1/stt/transcriptions" in _LEGACY_CONTROL_PATHS
    assert _legacy_desktop_gated("/v1/stt/paths", "GET") is True
    assert _legacy_desktop_gated("/v1/stt/transcriptions", "POST") is True


def test_audio_path_vocabulary_is_closed() -> None:
    assert [path.value for path in AudioPath] == [
        "provider_stt_radient",
        "provider_stt_elevenlabs",
        "provider_stt_openai",
        "provider_stt_groq",
        "provider_stt_superwhisper",
        "model_audio_sidecar",
        "none",
    ]


# -- PR-3: the cascade route's spend emission (QA round 1, Q3/Q4/Q5) ----------


@pytest.mark.asyncio
async def test_the_cascade_route_records_the_envelope_provider_and_correlates(
    test_app_client, store_override, monkeypatch
) -> None:
    """Q3/Q4/Q5: envelope provider outranks the path label; the session id rides.

    Q3: the legacy route records ``elevenlabs`` for the same envelope while
    this route recorded ``''`` — the envelope's own ``provider`` field is the
    vendor witness, and the cost object (when one is stated) still wins inside
    the record builder. Q4: the caller's ``session_id`` goes OUT on the hub
    call as the client correlation header (proved at the client layer; this
    test proves the route passes it down at all). Q5: the emission itself —
    amount, units, basis, session — had no route-level test before this.
    """
    from pydantic import SecretStr

    from local_operator.clients.radient import RadientTranscriptionResponseData
    from local_operator.stt import cascade

    async def keyed(_config_dir, _base_url, *, store=None):
        return SecretStr("stub-key")

    async def available(_config_dir, _base_url, *, store):
        return True

    monkeypatch.setattr(cascade, "resolve_radient_credential", keyed)
    monkeypatch.setattr(cascade, "has_persisted_radient_credential", available)

    sent: list[dict[str, Any]] = []

    class FakeRadient:
        def __init__(self, api_key=None, base_url=None):
            """Same constructor surface the rung uses; nothing to store."""

        def create_transcription(self, **kwargs):
            sent.append(kwargs)
            return RadientTranscriptionResponseData.model_validate(
                {
                    "text": "hello from the stub hub",
                    "provider": "elevenlabs",
                    "status": "completed",
                    "duration": 2.832875,
                    "cost": {
                        "v": 1,
                        "amount_usd": "0.001",
                        "basis": "billed",
                        "units": 3,
                        "unit": "second",
                        "usage_record_id": "qa-cascade-0001",
                        "price_version": "transcription-rates@2026-10-01",
                    },
                }
            )

    async def not_reached(*args, **kwargs):
        pytest.fail("a signed-in successful Radient take must not reach the BYOK rung")

    monkeypatch.setattr(cascade, "RadientClient", FakeRadient)
    monkeypatch.setattr(cascade, "_run_elevenlabs_rung", not_reached)
    store_override(FakeStore({"radient": "stub", "elevenlabs": "fallback"}))
    captured: list[Any] = []
    monkeypatch.setattr(
        "local_operator.server.utils.voice_spend.enqueue_channel_record",
        captured.append,
    )

    from local_operator.session.channel_spend import read_pending_records

    directory = app.state.config_manager.config_dir / "sessions" / "sess-qa-cascade"
    directory.mkdir(parents=True)
    # A pre-desktop session has activity but no desktop marker.
    (directory / "transcript.jsonl").touch()
    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"session_id": "sess-qa-cascade", "composer": "true", "audio_duration_s": "56"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["result"]["path"] == "provider_stt_radient"
    # No owner-specific event may precede the receipt store's decision.
    assert [(item.session_id, item.rev) for item in captured] == [("", 0), ("sess-qa-cascade", 1)]
    record = captured[-1]
    assert response.json()["result"]["spend"] == record.to_details()
    assert response.json()["result"]["stt_receipt_id"] is None
    assert read_pending_records(directory)[0]["record"] == record.to_details()
    assert record.record_id == "stt:qa-cascade-0001"
    assert record.funding == "usage_based"
    assert record.provider == "elevenlabs", "Q3: the envelope's own provider field"
    assert record.units == 3.0 and record.unit == "seconds"
    assert record.amount_micro == 1000 and record.billing_basis == "billed"
    assert record.session_id == "sess-qa-cascade"
    assert sent, "the Radient rung must have run"
    assert sent[0]["session_id"] == "sess-qa-cascade", "Q4: the correlation id rides"
    assert len(sent[0]["client_request_id"]) == 32


@pytest.mark.asyncio
@pytest.mark.parametrize("amount", [None, "0"])
async def test_included_take_keeps_funding_and_serving_vendor_without_a_price(
    test_app_client, monkeypatch, amount
) -> None:
    from local_operator.clients.radient_cost import cost_from_payload
    from local_operator.stt import SttOutcome

    captured = []
    monkeypatch.setattr(
        "local_operator.server.utils.voice_spend.enqueue_channel_record", captured.append
    )
    cost = {"basis": "subscription-api-equivalent", "provider": "radient"}
    if amount is not None:
        cost["amount_usd"] = amount

    async def transcribe(*args, **kwargs):
        return SttOutcome(
            text="included",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            provider="elevenlabs",
            cost=cost_from_payload({"cost": cost}),
        )

    monkeypatch.setattr(stt_routes, "transcribe_audio", transcribe)
    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "true"},
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    spend = result["spend"]
    assert spend == captured[0].to_details()
    assert result["provider"] == "elevenlabs" and spend["provider"] == "radient"
    assert spend["funding"] == "subscription"
    assert spend["amount_micro"] == (None if amount is None else 0)
    assert spend["billing_basis"] == (
        "not_tracked" if amount is None else "subscription_api_equivalent"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("draft_first", [True, False])
async def test_one_usage_id_has_one_owner_across_current_and_draft_takes(
    test_app_client, monkeypatch, draft_first
) -> None:
    import sqlite3
    from contextlib import closing

    from local_operator.analytics import recorder as recorder_module
    from local_operator.analytics.store import AnalyticsStore
    from local_operator.clients.radient_cost import RadientCost
    from local_operator.server.utils.desktop_receipts import DesktopReceipts
    from local_operator.session.channel_spend import read_pending_records
    from local_operator.stt import SttOutcome
    from tests.unit.session.test_channel_spend_session import _settle, make_session

    root = app.state.config_manager.config_dir
    sessions = root / "sessions"
    for name in ("one", "two"):
        directory = sessions / name
        directory.mkdir(parents=True)
        (directory / "desktop.json").write_text("{}")
    usage = "replayed"

    async def transcribe(*args, **kwargs):
        return SttOutcome(
            text="words",
            path=AudioPath.PROVIDER_STT_RADIENT,
            attempts=(),
            cost=RadientCost(amount_micro=127, basis="billed", usage_record_id=usage),
        )

    async def take(session_id=""):
        response = await test_app_client.post(
            "/v1/stt/transcriptions",
            files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
            data={"composer": "true", "session_id": session_id},
        )
        assert response.status_code == 200, response.text
        return response.json()["result"]

    monkeypatch.setattr(stt_routes, "transcribe_audio", transcribe)
    db = root / "analytics.db"
    recorder = recorder_module.reset_recorder_for_test(AnalyticsStore(db_path=db))
    try:
        key = (await take())["stt_receipt_id"] if draft_first else None
        if draft_first:
            assert key
            # A replay may repair a bound charge but never claim a new one.
            app.state.desktop_receipts.claim_stt("two", [key], replay=True)
            assert not read_pending_records(sessions / "two")
        first = await take("one")
        assert first["spend"]["session_id"] == "one" and first["stt_receipt_id"] is None
        app.state.desktop_receipts.close()
        app.state.desktop_receipts = DesktopReceipts(root)
        if key:
            app.state.desktop_receipts.claim_stt("two", [key])
        for destination in ("one", "", "two"):
            repeated = await take(destination)
            assert repeated["stt_receipt_id"] is None
            assert repeated["spend"] == first["spend"]
        assert len(read_pending_records(sessions / "one")) == 1
        assert not read_pending_records(sessions / "two")
        usage = "distinct"
        await take("two")
        for name, record_id in (("one", "stt:replayed"), ("two", "stt:distinct")):
            session = make_session(sessions, session_name=name)
            await session.ingest_stt_handoffs()
            await _settle(session)
            rows = session.transcript.channel_spend_rows()
            assert [row["record_id"] for row in rows] == [record_id]
            session.transcript.close()
        recorder.flush_for_test()
        with closing(sqlite3.connect(db)) as conn:
            assert conn.execute(
                "SELECT record_id, session_id, amount_micro FROM channel_calls ORDER BY session_id"
            ).fetchall() == [("stt:replayed", "one", 127), ("stt:distinct", "two", 127)]
            assert conn.execute(
                "SELECT SUM(calls), SUM(amount_micro) FROM channel_daily"
            ).fetchone() == (2, 254)
    finally:
        recorder_module.reset_recorder_for_test()


@pytest.mark.asyncio
async def test_transcriptions_cleanup_client_cleans_elevenlabs(
    test_app_client, store_override, elevenlabs_upstream
) -> None:
    store_override(FakeStore({"elevenlabs": "el-key"}))
    upstream = elevenlabs_upstream(
        lambda record: (
            200,
            {"text": "Uh, so I think.", "language_code": "eng", "language_probability": 0.99},
        )
    )

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
        data={"cleanup": "client"},
    )

    assert response.status_code == 200, response.text
    result = response.json()["result"]
    body = upstream.requests[0]["body"]
    assert b'name="no_verbatim"' in body and b"\r\n\r\nfalse\r\n" in body
    assert result["text"] == "So I think."
    assert result["raw_text"] == "Uh, so I think."
    assert result["cleanup"] == "client.rules.v2"
    assert result["removed"] == [{"start": 0, "end": 2, "kind": "filler", "token": "Uh"}]


@pytest.mark.asyncio
async def test_transcriptions_use_the_settings_default_when_no_field_is_sent(
    test_app_client, store_override, elevenlabs_upstream, mock_config_manager
) -> None:
    from local_operator import settings_io

    setting = settings_io.BY_KEY["speech.transcription.cleanup"]
    settings_io.write_setting(mock_config_manager, setting, "off")
    store_override(FakeStore({"elevenlabs": "el-key"}))
    upstream = elevenlabs_upstream(lambda record: (200, {"text": "Um, hello."}))

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
    )

    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["text"] == "Um, hello."
    assert result["cleanup"] == "none"
    assert b"no_verbatim" not in upstream.requests[0]["body"]


@pytest.mark.asyncio
async def test_a_request_cleanup_field_still_wins_over_the_setting(
    test_app_client, store_override, elevenlabs_upstream, mock_config_manager
) -> None:
    from local_operator import settings_io

    setting = settings_io.BY_KEY["speech.transcription.cleanup"]
    settings_io.write_setting(mock_config_manager, setting, "off")
    store_override(FakeStore({"elevenlabs": "el-key"}))
    upstream = elevenlabs_upstream(
        lambda record: (
            200,
            {"text": "Uh, hello.", "language_code": "eng", "language_probability": 0.99},
        )
    )

    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("take.wav", _WAV_BYTES, "audio/wav")},
        data={"cleanup": "client"},
    )

    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["text"] == "Hello."
    assert result["cleanup"] == "client.rules.v2"
    assert b'name="no_verbatim"' in upstream.requests[0]["body"]
    assert b"\r\n\r\nfalse\r\n" in upstream.requests[0]["body"]


# -- Groq is opt-in: the generic paths payload is unchanged (session-voice-groq D1) --


@pytest.mark.asyncio
async def test_paths_never_lists_groq_even_with_a_stored_groq_key(
    test_app_client, store_override
) -> None:
    """The WHOLE body is the same with and without a Groq key, not only the rung list.

    A Groq key must change nothing the UI's strict parser reads: ``path``,
    ``reason``, ``servable`` and every rung's reason included.
    """
    store_override(FakeStore({}))
    baseline = (await test_app_client.get("/v1/stt/paths")).json()
    store_override(FakeStore({"groq": "gsk_stored"}))
    with_key = (await test_app_client.get("/v1/stt/paths")).json()
    assert with_key == baseline
    assert "groq" not in str(with_key).lower()
    composer = (await test_app_client.get("/v1/stt/paths?composer=true")).json()["result"]
    assert composer["path"] == "provider_stt_groq"
    assert [rung["path"] for rung in composer["rungs"]][:4] == [
        "provider_stt_radient",
        "provider_stt_elevenlabs",
        "provider_stt_openai",
        "provider_stt_groq",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key, model, payload, duration, units, micros",
    [
        ("elevenlabs", "scribe_v3", {}, "18", 18, 1000),
        ("openai-key", "gpt-4o-transcribe", {"usage": {"seconds": 7}}, "18", 7, 700),
        ("openai-key", "whisper-1", {"duration": 2.5}, "18", 2.5, 250),
        ("groq", "whisper-large-v3-turbo", {}, "1.2", 10, 111),
        ("elevenlabs", "scribe_v3", {}, "NaN", 0, None),
        ("openai-key", "gpt-4o-transcribe", {"usage": {"seconds": 0}}, "18", 0, None),
    ],
)
async def test_composer_prices_only_the_serving_byok_model(
    test_app_client,
    store_override,
    elevenlabs_upstream,
    monkeypatch,
    key,
    model,
    payload,
    duration,
    units,
    micros,
) -> None:
    from local_operator.stt import cascade, clients

    def respond(request):
        if model == "whisper-1" and b"gpt-4o-transcribe" in request["body"]:
            return 404, {"error": {"code": "model_not_found"}}
        return 200, {"text": "a draft", **payload}

    upstream = elevenlabs_upstream(respond)
    monkeypatch.setattr(clients, "OPENAI_STT_BASE_URL", upstream.base_url)
    monkeypatch.setattr(cascade, "GROQ_STT_BASE_URL", upstream.base_url)
    store_override(FakeStore({key: "synthetic"}))
    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "true", "audio_duration_s": duration, "amount_micro": "100000000"},
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    spend = result["spend"]
    assert result["stt_receipt_id"] and not spend["session_id"]
    assert spend["provider"] == key.removesuffix("-key")
    assert (spend["model"], spend["funding"]) == (model, "api_key")
    assert (spend["amount_micro"], spend["units"], spend["unit"]) == (micros, units, "seconds")
    assert spend["billing_basis"] == ("estimated" if micros else "not_tracked")
    assert spend["cost_source"] == ("catalogue" if micros else "none")


@pytest.mark.asyncio
async def test_composer_falls_forward_only_after_radient_fails(
    test_app_client, store_override, elevenlabs_upstream, monkeypatch
) -> None:
    from local_operator.clients._http import APIError
    from local_operator.stt import cascade

    async def available(*args, **kwargs):
        return True

    async def refused(*args, **kwargs):
        raise APIError("insufficient credits", status_code=402)

    monkeypatch.setattr(cascade, "has_persisted_radient_credential", available)
    monkeypatch.setattr(cascade, "_run_radient_rung", refused)
    store_override(FakeStore({"elevenlabs": "synthetic"}))
    elevenlabs_upstream(lambda request: (200, {"text": "fallback"}))
    response = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "true", "audio_duration_s": "9"},
    )
    result = response.json()["result"]
    assert [(a["path"], a["outcome"]) for a in result["attempts"]] == [
        ("provider_stt_radient", "failed"),
        ("provider_stt_elevenlabs", "ok"),
    ]
    assert result["spend"]["amount_micro"] == 500
    assert result["spend"]["funding"] == "api_key"


# -- Voice profile enrollment error promotion & sample_index propagation -----


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream_code,details,expected_code,expected_sample_index",
    [
        (
            "enrollment_audio_invalid",
            {"reason": "enrollment_too_short", "sample_index": 1},
            "enrollment_too_short",
            1,
        ),
        (
            "enrollment_audio_invalid",
            {"reason": "enrollment_low_snr", "sample_index": 0},
            "enrollment_low_snr",
            0,
        ),
        (
            "enrollment_audio_invalid",
            {"reason": "enrollment_clipped", "sample_index": 1},
            "enrollment_clipped",
            1,
        ),
        (
            "enrollment_audio_invalid",
            {"reason": "enrollment_too_long", "sample_index": 0},
            "enrollment_too_long",
            0,
        ),
        (
            "enrollment_multi_speaker_detected",
            {"sample_index": 1},
            "enrollment_multi_speaker_detected",
            1,
        ),
        (
            "enrollment_audio_invalid",
            {"reason": "unknown_untrusted_reason"},
            "enrollment_audio_invalid",
            None,
        ),
        (
            "enrollment_audio_invalid",
            None,
            "enrollment_audio_invalid",
            None,
        ),
    ],
)
async def test_voice_profile_enrollment_route_propagates_reason_and_sample_index(
    test_app_client,
    store_override,
    monkeypatch,
    upstream_code: str,
    details: dict[str, Any] | None,
    expected_code: str,
    expected_sample_index: int | None,
) -> None:
    """``POST /v1/stt/voice-profiles`` promotes known quality reasons and ``sample_index``."""
    from local_operator.env import EnvConfig
    from local_operator.providers.auth_store import OAuthAccess

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    payload: dict[str, Any] = {
        "error": "Sample failed quality validation.",
        "code": upstream_code,
    }
    if details is not None:
        payload["details"] = details

    upstream = FakeUpstream(lambda _req: (400, payload))
    try:
        base_url = f"{upstream.base_url}/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", base_url)
        app.state.env_config = EnvConfig(radient_api_base_url=base_url)
        store_override(
            FakeStore(
                oauth_access=OAuthAccess(
                    access_token="synthetic-personal-jwt",
                    credential_id=1,
                    kind="oauth",
                    account_id="acct_human_1",
                )
            )
        )

        response = await test_app_client.post(
            "/v1/stt/voice-profiles",
            files=[
                ("files", ("phrase-1.wav", _WAV_BYTES, "audio/wav")),
                ("files", ("phrase-2.wav", _WAV_BYTES, "audio/wav")),
            ],
            data={
                "consent_accepted": "true",
                "consent_version": "voice-lock-consent@2026-12-15",
            },
        )
    finally:
        upstream.stop()

    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert detail["code"] == expected_code
    assert detail["text"] == "Sample failed quality validation."
    assert detail["params"]["error"] == "Sample failed quality validation."
    if expected_sample_index is None:
        assert "sample_index" not in detail["params"]
    else:
        assert detail["params"]["sample_index"] == expected_sample_index


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream_code,details,expected_code,expected_sample_index",
    [
        (
            "enrollment_audio_invalid",
            {"reason": "enrollment_too_short", "sample_index": 1},
            "enrollment_too_short",
            1,
        ),
        (
            "enrollment_audio_invalid",
            {"reason": "enrollment_clipped", "sample_index": 0},
            "enrollment_clipped",
            0,
        ),
        (
            "enrollment_multi_speaker_detected",
            {"sample_index": 0},
            "enrollment_multi_speaker_detected",
            0,
        ),
        (
            "enrollment_audio_invalid",
            {"reason": "enrollment_low_snr"},
            "enrollment_low_snr",
            None,
        ),
    ],
)
async def test_voice_profile_add_sample_route_propagates_reason_and_sample_index(
    test_app_client,
    store_override,
    monkeypatch,
    upstream_code: str,
    details: dict[str, Any],
    expected_code: str,
    expected_sample_index: int | None,
) -> None:
    """``POST /v1/stt/voice-profiles/{id}/samples`` promotes reasons and ``sample_index``."""
    from local_operator.env import EnvConfig
    from local_operator.providers.auth_store import OAuthAccess

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    payload: dict[str, Any] = {
        "error": "Calibration clip rejected.",
        "code": upstream_code,
        "details": details,
    }

    upstream = FakeUpstream(lambda _req: (400, payload))
    try:
        base_url = f"{upstream.base_url}/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", base_url)
        app.state.env_config = EnvConfig(radient_api_base_url=base_url)
        store_override(
            FakeStore(
                oauth_access=OAuthAccess(
                    access_token="synthetic-personal-jwt",
                    credential_id=1,
                    kind="oauth",
                    account_id="acct_human_1",
                )
            )
        )

        response = await test_app_client.post(
            "/v1/stt/voice-profiles/vp_test_1/samples",
            files={"file": ("calibration.wav", _WAV_BYTES, "audio/wav")},
        )
    finally:
        upstream.stop()

    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert detail["code"] == expected_code
    assert detail["text"] == "Calibration clip rejected."
    assert detail["params"]["error"] == "Calibration clip rejected."
    if expected_sample_index is None:
        assert "sample_index" not in detail["params"]
    else:
        assert detail["params"]["sample_index"] == expected_sample_index
