"""Stage A Radient Voice Lock tests: fail-closed cascade, scribe_v3, proxy routes, mobile relay.

Covers RFC §5.1–§5.4 and §10.1 (B3):
- Strict fail-closed state machine for ``stt.voice_lock.mode == "voiceprint"``
  (personal OAuth only, zero BYOK/model-audio fallback on missing personal auth,
  HTTP 400/403/404/409/503, timeout, or old-server missing ``speaker_isolation``).
- Terminal empty success for ``no_target_speech`` and ``insufficient_audio``.
- ``degraded_passthrough`` strictly gated to ``attended_composer=True`` AND
  explicit server ``degraded=True, applied=False, outcome="degraded_passthrough"``.
- BYOK ``ElevenLabsSttClient`` upgraded to ``scribe_v3`` with token-faithful
  ``first_speaker`` word reconstruction (including CJK & unassigned-word drop).
- Thin personal-JWT proxy routes under ``/v1/stt/voice-profiles*`` and managed-mode gating.
- Mobile ``/api/transcribe`` forwarding of ``speaker_isolation`` metadata.
- Preservation of composer ``cost``/``provider``/``spend``/``stt_receipt_id`` (#5334).
- Zero ML runtime dependencies in ``pyproject.toml``.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import pytest
from starlette.testclient import TestClient

from local_operator import settings_io
from local_operator.clients._http import APIError
from local_operator.clients.radient import (
    RadientClient,
    RadientTranscriptionResponseData,
)
from local_operator.config import ConfigManager
from local_operator.mobile import stt as mobile_stt
from local_operator.mobile.daemon import MobileDaemon, build_app
from local_operator.providers.auth_store import OAuthAccess
from local_operator.server import dependencies as deps
from local_operator.server.app import _legacy_desktop_gated, app
from local_operator.stt import AudioPath, VoiceLockConfig, cascade, clients
from local_operator.stt.voice_lock import (
    CODE_ISOLATION_UNACKNOWLEDGED,
    CODE_ISOLATION_UNAVAILABLE,
    CODE_PERSONAL_AUTH_REQUIRED,
    CODE_VOICE_PROFILE_NOT_FOUND,
    CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED,
    RAW_UNAVAILABLE_NO_VERBATIM_AND_VOICE_LOCK_FILTERED,
    RAW_UNAVAILABLE_VOICE_LOCK_FILTERED,
    VoiceLockRejection,
    configured_voice_lock,
    reconstruct_first_speaker,
    validate_voiceprint_response,
)

_WAV_BYTES = b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x00" * 64


class FakeStore:
    """In-memory AuthStore double exposing both BYOK keys and optional personal OAuth."""

    def __init__(
        self,
        keys: dict[str, str] | None = None,
        *,
        oauth_access: OAuthAccess | None = None,
    ) -> None:
        self.keys = dict(keys or {})
        self.oauth_access = oauth_access

    async def get_api_key(self, provider: str, session_id=None, *, read_only=False, **kwargs):
        return self.keys.get(provider)

    async def has_persisted_credential(self, provider: str, session_id=None):
        return bool(self.keys.get(provider)) or (
            provider == "radient" and self.oauth_access is not None
        )

    async def get_persisted_api_key(self, provider: str, session_id=None, *, kinds=None):
        return self.keys.get(provider)

    async def get_oauth_access(self, provider: str, session_id=None, *, read_only=False):
        if provider == "radient":
            return self.oauth_access
        return None

    def close(self) -> None:
        pass


class _FakeHubServer:
    """Local HTTP server handling GET/POST/PATCH/DELETE for Radient proxy & STT tests."""

    def __init__(self, responder: Callable[[dict[str, Any]], tuple[int, Any]]) -> None:
        self.requests: list[dict[str, Any]] = []
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length", 0) or 0)
                body = self.rfile.read(length) if length > 0 else b""
                record = {
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
                hub.requests.append(record)
                status, payload = responder(record)
                raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                self._handle()

            def do_POST(self) -> None:  # noqa: N802
                self._handle()

            def do_PATCH(self) -> None:  # noqa: N802
                self._handle()

            def do_DELETE(self) -> None:  # noqa: N802
                self._handle()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self._server.server_address
        self.base_url = f"http://{host}:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def fake_hub():
    servers: list[_FakeHubServer] = []

    def start(responder: Callable[[dict[str, Any]], tuple[int, Any]]) -> _FakeHubServer:
        srv = _FakeHubServer(responder)
        servers.append(srv)
        return srv

    yield start
    for srv in servers:
        srv.close()


@pytest.fixture
def store_override():
    def apply(store: FakeStore) -> None:
        async def override(request=None):
            return store

        app.dependency_overrides[deps.get_provider_auth_store] = override

    yield apply
    app.dependency_overrides.pop(deps.get_provider_auth_store, None)


def _personal_oauth(token: str = "personal-jwt-token") -> OAuthAccess:
    return OAuthAccess(
        access_token=token,
        credential_id=1,
        kind="oauth",
        account_id="acct_human_1",
        credential_invalid=False,
    )


@pytest.fixture
def test_app_client(tmp_path: Path):
    """Isolated FastAPI ASGI client backed by a fresh temp ConfigManager."""
    from local_operator.env import EnvConfig

    original_cfg = getattr(app.state, "config_manager", None)
    original_env = getattr(app.state, "env_config", None)
    original_receipts = getattr(app.state, "desktop_receipts", None)
    original_auth = getattr(app.state, "desktop_auth", None)

    config_dir = tmp_path / "server-config"
    config_dir.mkdir(parents=True, exist_ok=True)
    app.state.config_manager = ConfigManager(config_dir=config_dir)
    app.state.env_config = EnvConfig(radient_api_base_url="https://api.radienthq.com/v1")
    app.state.desktop_receipts = None
    app.state.desktop_auth = None
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Host": "127.0.0.1:1111"},
    )
    try:
        yield client
    finally:
        created_receipts = getattr(app.state, "desktop_receipts", None)
        if created_receipts is not None and created_receipts is not original_receipts:
            created_receipts.close()
        created_auth = getattr(app.state, "desktop_auth", None)
        if created_auth is not None and created_auth is not original_auth:
            created_auth.store.close()
        app.state.desktop_receipts = original_receipts
        app.state.desktop_auth = original_auth
        if original_cfg is not None:
            app.state.config_manager = original_cfg
        elif hasattr(app.state, "config_manager"):
            delattr(app.state, "config_manager")
        if original_env is not None:
            app.state.env_config = original_env
        elif hasattr(app.state, "env_config"):
            delattr(app.state, "env_config")


def _verified_isolation(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "applied": True,
        "mode": "voiceprint",
        "profile_id": "vp_9f2c4d7e1a3b4c5d6e7f8a9b",
        "model_id": "campp_voxceleb_en_16k_v1",
        "sensitivity": "standard",
        "outcome": "matched",
        "degraded": False,
        "speakers_detected": 2,
        "target_speakers_kept": ["speaker_0"],
        "matched_speakers": ["speaker_0"],
        "rejected_speakers": ["speaker_1"],
        "top_match_confidence": 0.883,
        "unassigned_words_dropped": 0,
        "background_words_filtered": 11,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1. Policy, config reader, acceptance contract, and token reconstruction
# ---------------------------------------------------------------------------


def test_voice_lock_settings_round_trip_and_defaults(tmp_path: Path) -> None:
    manager = ConfigManager(tmp_path)
    cfg = configured_voice_lock(manager)
    assert cfg == VoiceLockConfig(
        mode="off", profile_id="default", sensitivity="standard", fail_mode="closed"
    )

    settings_io.write_setting(manager, settings_io.BY_KEY["stt.voice_lock.mode"], "voiceprint")
    settings_io.write_setting(
        manager, settings_io.BY_KEY["stt.voice_lock.profile_id"], "vp_abcdef1234567890abcdef12"
    )
    settings_io.write_setting(manager, settings_io.BY_KEY["stt.voice_lock.sensitivity"], "strict")
    settings_io.write_setting(
        manager, settings_io.BY_KEY["stt.voice_lock.fail_mode"], "degraded_passthrough"
    )

    updated = configured_voice_lock(tmp_path)
    assert updated == VoiceLockConfig(
        mode="voiceprint",
        profile_id="vp_abcdef1234567890abcdef12",
        sensitivity="strict",
        fail_mode="degraded_passthrough",
    )


def test_validate_voiceprint_response_contract() -> None:
    # Verified matched, no_target_speech, and insufficient_audio succeed.
    for outcome in ("matched", "no_target_speech", "insufficient_audio"):
        meta = validate_voiceprint_response(
            _verified_isolation(outcome=outcome),
            fail_mode="closed",
            attended_composer=False,
        )
        assert meta.applied is True
        assert meta.degraded is False
        assert meta.outcome == outcome

    # Missing or contradictory metadata fails closed as isolation_unacknowledged.
    for bad in (
        None,
        {},
        {"applied": True, "mode": "first_speaker", "degraded": False, "outcome": "matched"},
        {"applied": True, "mode": "voiceprint", "degraded": True, "outcome": "matched"},
        {"applied": False, "mode": "voiceprint", "degraded": False, "outcome": "matched"},
        {"applied": "true", "mode": "voiceprint", "degraded": False, "outcome": "matched"},
        {"applied": True, "mode": "voiceprint", "degraded": False, "outcome": "unknown"},
    ):
        with pytest.raises(VoiceLockRejection) as caught:
            validate_voiceprint_response(bad, fail_mode="closed", attended_composer=True)
        assert caught.value.code == CODE_ISOLATION_UNACKNOWLEDGED

    degraded = {
        "applied": False,
        "mode": "voiceprint",
        "degraded": True,
        "outcome": "degraded_passthrough",
    }
    # Rejected unless BOTH fail_mode=="degraded_passthrough" AND attended_composer==True.
    with pytest.raises(VoiceLockRejection) as caught_unattended:
        validate_voiceprint_response(
            degraded, fail_mode="degraded_passthrough", attended_composer=False
        )
    assert caught_unattended.value.code == CODE_ISOLATION_UNACKNOWLEDGED

    with pytest.raises(VoiceLockRejection) as caught_closed:
        validate_voiceprint_response(degraded, fail_mode="closed", attended_composer=True)
    assert caught_closed.value.code == CODE_ISOLATION_UNACKNOWLEDGED

    accepted = validate_voiceprint_response(
        degraded, fail_mode="degraded_passthrough", attended_composer=True
    )
    assert accepted.applied is False
    assert accepted.degraded is True
    assert accepted.outcome == "degraded_passthrough"


def test_reconstruct_first_speaker_token_faithful_and_drops_unassigned() -> None:
    words = [
        {"type": "word", "text": "ghost", "speaker_id": "", "start": 0.0, "end": 0.3},
        {"type": "spacing", "text": " "},
        {"type": "word", "text": "Open", "speaker_id": "speaker_1", "start": 0.4, "end": 0.7},
        {"type": "spacing", "text": " "},
        {"type": "word", "text": "bystander", "speaker_id": "speaker_2", "start": 0.8, "end": 1.1},
        {"type": "spacing", "text": " "},
        {"type": "word", "text": "chatter", "speaker_id": "speaker_2", "start": 1.1, "end": 1.4},
        {"type": "spacing", "text": " "},
        {"type": "word", "text": "settings.", "speaker_id": "speaker_1", "start": 1.5, "end": 1.9},
        {"type": "word", "text": "badts", "speaker_id": "speaker_1", "start": 2.0, "end": 1.5},
    ]
    text, meta = reconstruct_first_speaker(words, audio_duration_s=2.5)
    assert text == "Open settings."
    assert meta.applied is True
    assert meta.mode == "first_speaker"
    assert meta.outcome == "matched"
    assert meta.target_speakers_kept == ("speaker_1",)
    assert meta.rejected_speakers == ("speaker_2",)
    assert meta.background_words_filtered == 2
    assert meta.unassigned_words_dropped == 2

    # Non-space-delimited CJK tokens reconstruct without forced spaces.
    cjk_words = [
        {"type": "word", "text": "設定", "speaker_id": "speaker_0", "start": 0.0, "end": 0.5},
        {"type": "word", "text": "雑音", "speaker_id": "speaker_1", "start": 0.5, "end": 0.9},
        {"type": "word", "text": "を開く", "speaker_id": "speaker_0", "start": 0.9, "end": 1.4},
    ]
    cjk_text, cjk_meta = reconstruct_first_speaker(cjk_words)
    assert cjk_text == "設定を開く"
    assert cjk_meta.background_words_filtered == 1


# ---------------------------------------------------------------------------
# 2. BYOK ElevenLabsSttClient: scribe_v3 + first_speaker diarization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_elevenlabs_first_speaker_uses_scribe_v3_and_diarize() -> None:
    seen: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.read()
        return httpx.Response(
            200,
            json={
                "text": "Hello bystander world",
                "language_code": "eng",
                "words": [
                    {
                        "type": "word",
                        "text": "Hello",
                        "speaker_id": "speaker_0",
                        "start": 0.0,
                        "end": 0.4,
                    },
                    {"type": "spacing", "text": " "},
                    {
                        "type": "word",
                        "text": "bystander",
                        "speaker_id": "speaker_1",
                        "start": 0.5,
                        "end": 0.9,
                    },
                    {"type": "spacing", "text": " "},
                    {
                        "type": "word",
                        "text": "world",
                        "speaker_id": "speaker_0",
                        "start": 1.0,
                        "end": 1.4,
                    },
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = clients.ElevenLabsSttClient("el-key", client=http)
        result = await client.transcribe(
            b"RIFFdata",
            mime="audio/wav",
            no_verbatim=True,
            tag_audio_events=False,
            first_speaker_only=True,
        )

    body = seen["body"]
    assert b'name="model_id"' in body and b"scribe_v3" in body
    assert b'name="diarize"' in body and b"\r\n\r\ntrue\r\n" in body
    assert b'name="timestamps_granularity"' in body and b"\r\n\r\nword\r\n" in body
    assert result.model == "scribe_v3"
    assert result.text == "Hello world"
    assert result.raw_text is None
    assert result.raw_unavailable == RAW_UNAVAILABLE_NO_VERBATIM_AND_VOICE_LOCK_FILTERED
    assert result.speaker_isolation is not None
    assert result.speaker_isolation.applied is True
    assert result.speaker_isolation.mode == "first_speaker"
    assert result.speaker_isolation.background_words_filtered == 1


# ---------------------------------------------------------------------------
# 3. Fail-closed cascade state machine (zero BYOK fallback)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_voiceprint_missing_personal_auth_fails_closed_no_byok_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(_WAV_BYTES)

    byok_called: list[str] = []

    async def fail_if_called(*args, **kwargs):
        byok_called.append("byok")
        raise AssertionError("BYOK rung must NEVER be called in voiceprint mode")

    monkeypatch.setattr(cascade, "_run_elevenlabs_rung", fail_if_called)
    monkeypatch.setattr(cascade, "_run_openai_rung", fail_if_called)
    monkeypatch.setattr(cascade, "_run_groq_rung", fail_if_called)

    # Even with an org Radient API key AND ElevenLabs/OpenAI/Groq keys stored,
    # voiceprint requires personal OAuth and refuses with ZERO fallback.
    store = FakeStore(
        {"radient": "org-api-key", "elevenlabs": "el-key", "openai-key": "oai-key", "groq": "gsk"},
        oauth_access=None,
    )

    with pytest.raises(cascade.SttUnavailable) as caught:
        await cascade.transcribe_audio(
            audio,
            config_dir=tmp_path,
            store=store,
            include_groq=True,
            model=SimpleNamespace(supports_audio_input=True),
            voice_lock=VoiceLockConfig(mode="voiceprint"),
        )

    assert byok_called == []
    assert caught.value.code == CODE_PERSONAL_AUTH_REQUIRED
    assert caught.value.status_code == 403
    assert len(caught.value.attempts) == 1
    assert caught.value.attempts[0].path == AudioPath.PROVIDER_STT_RADIENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "error_code", "expected_status", "expected_code"),
    [
        (503, CODE_ISOLATION_UNAVAILABLE, 503, CODE_ISOLATION_UNAVAILABLE),
        (403, CODE_PERSONAL_AUTH_REQUIRED, 403, CODE_PERSONAL_AUTH_REQUIRED),
        (404, CODE_VOICE_PROFILE_NOT_FOUND, 404, CODE_VOICE_PROFILE_NOT_FOUND),
        (
            409,
            CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED,
            409,
            CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED,
        ),
        (400, "audio_duration_exceeded", 400, "audio_duration_exceeded"),
    ],
)
async def test_voiceprint_http_errors_fail_closed_no_byok_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    error_code: str,
    expected_status: int,
    expected_code: str,
) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(_WAV_BYTES)

    byok_called: list[str] = []

    async def fail_if_called(*args, **kwargs):
        byok_called.append("byok")
        raise AssertionError("BYOK rung must NEVER be called when voiceprint fails")

    monkeypatch.setattr(cascade, "_run_elevenlabs_rung", fail_if_called)
    monkeypatch.setattr(cascade, "_run_openai_rung", fail_if_called)
    monkeypatch.setattr(cascade, "_run_groq_rung", fail_if_called)

    def raise_api_error(self, *args, **kwargs):
        raise APIError(
            f"upstream error {error_code}",
            status_code=status_code,
            body=json.dumps({"error": f"failed: {error_code}", "error_code": error_code}),
        )

    monkeypatch.setattr(RadientClient, "create_transcription", raise_api_error)

    store = FakeStore(
        {"elevenlabs": "el-key", "openai-key": "oai-key", "groq": "gsk"},
        oauth_access=_personal_oauth(),
    )

    with pytest.raises(cascade.SttUnavailable) as caught:
        await cascade.transcribe_audio(
            audio,
            config_dir=tmp_path,
            store=store,
            include_groq=True,
            voice_lock=VoiceLockConfig(mode="voiceprint"),
        )

    assert byok_called == []
    assert caught.value.status_code == expected_status
    assert caught.value.code == expected_code


@pytest.mark.asyncio
async def test_voiceprint_timeout_and_old_server_missing_metadata_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(_WAV_BYTES)

    byok_called: list[str] = []

    async def fail_if_called(*args, **kwargs):
        byok_called.append("byok")
        raise AssertionError("BYOK must never run")

    monkeypatch.setattr(cascade, "_run_elevenlabs_rung", fail_if_called)
    monkeypatch.setattr(cascade, "_run_openai_rung", fail_if_called)

    store = FakeStore({"elevenlabs": "el-key"}, oauth_access=_personal_oauth())

    # 1. Timeout fails closed with 503 isolation_unavailable and zero fallback.
    async def hang_radient(*args, **kwargs):
        raise asyncio.TimeoutError

    monkeypatch.setattr(cascade, "_run_radient_rung", hang_radient)
    with pytest.raises(cascade.SttUnavailable) as caught_timeout:
        await cascade.transcribe_audio(
            audio,
            config_dir=tmp_path,
            store=store,
            voice_lock=VoiceLockConfig(mode="voiceprint"),
        )
    assert byok_called == []
    assert caught_timeout.value.status_code == 503
    assert caught_timeout.value.code == CODE_ISOLATION_UNAVAILABLE

    # 2. Old server omitting speaker_isolation fails closed as isolation_unacknowledged.
    monkeypatch.undo()
    monkeypatch.setattr(cascade, "_run_elevenlabs_rung", fail_if_called)

    def old_server_response(self, *args, **kwargs):
        return RadientTranscriptionResponseData(
            text="unfiltered bystander speech",
            provider="elevenlabs",
            status="completed",
            speaker_isolation=None,
        )

    monkeypatch.setattr(RadientClient, "create_transcription", old_server_response)
    with pytest.raises(cascade.SttUnavailable) as caught_old:
        await cascade.transcribe_audio(
            audio,
            config_dir=tmp_path,
            store=store,
            voice_lock=VoiceLockConfig(mode="voiceprint"),
        )
    assert byok_called == []
    assert caught_old.value.code == CODE_ISOLATION_UNACKNOWLEDGED


@pytest.mark.asyncio
async def test_voiceprint_no_target_speech_and_degraded_passthrough_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(_WAV_BYTES)
    store = FakeStore({"elevenlabs": "el-key"}, oauth_access=_personal_oauth())
    sent_fields: list[dict[str, Any]] = []

    def no_target_resp(self, *args, **kwargs):
        sent_fields.append(dict(kwargs))
        return RadientTranscriptionResponseData.model_validate(
            {
                "text": "should be cleared if server echoed anything",
                "provider": "elevenlabs",
                "status": "completed",
                "duration": 5.2,
                "model": "scribe_v3",
                "speaker_isolation": _verified_isolation(
                    outcome="no_target_speech", background_words_filtered=22
                ),
                "cost": {
                    "version": 1,
                    "currency": "USD",
                    "amount_micro": 367,
                    "units": 6,
                    "unit": "seconds",
                    "provider": "elevenlabs",
                    "model": "scribe_v3",
                    "basis": "usage_based",
                    "price_version": "stt@2026-12-15",
                },
            }
        )

    monkeypatch.setattr(RadientClient, "create_transcription", no_target_resp)
    outcome = await cascade.transcribe_audio(
        audio,
        config_dir=tmp_path,
        store=store,
        voice_lock=VoiceLockConfig(mode="voiceprint", sensitivity="strict"),
    )
    assert outcome.text == ""
    assert outcome.raw_text is None
    assert outcome.raw_unavailable == RAW_UNAVAILABLE_VOICE_LOCK_FILTERED
    assert outcome.path == AudioPath.PROVIDER_STT_RADIENT
    assert outcome.provider == "elevenlabs"
    assert outcome.cost is not None
    assert outcome.speaker_isolation is not None
    assert outcome.speaker_isolation.outcome == "no_target_speech"
    assert outcome.speaker_isolation.background_words_filtered == 22
    assert sent_fields[-1]["speaker_isolation"] == "voiceprint"
    assert sent_fields[-1]["isolation_sensitivity"] == "strict"
    assert sent_fields[-1]["isolation_fail_mode"] == "closed"

    # Now test degraded_passthrough: unattended caller MUST send closed and reject degraded.
    sent_fields.clear()

    def degraded_resp(self, *args, **kwargs):
        sent_fields.append(dict(kwargs))
        return RadientTranscriptionResponseData.model_validate(
            {
                "text": "unfiltered text",
                "provider": "elevenlabs",
                "status": "completed",
                "speaker_isolation": {
                    "applied": False,
                    "mode": "voiceprint",
                    "degraded": True,
                    "outcome": "degraded_passthrough",
                },
            }
        )

    monkeypatch.setattr(RadientClient, "create_transcription", degraded_resp)
    vl_degraded = VoiceLockConfig(mode="voiceprint", fail_mode="degraded_passthrough")

    with pytest.raises(cascade.SttUnavailable) as caught_unattended:
        await cascade.transcribe_audio(
            audio,
            config_dir=tmp_path,
            store=store,
            voice_lock=vl_degraded,
            attended_composer=False,
        )
    assert sent_fields[-1]["isolation_fail_mode"] == "closed"
    assert caught_unattended.value.code == CODE_ISOLATION_UNACKNOWLEDGED

    # Attended composer caller sends degraded_passthrough and accepts explicit degraded response.
    accepted = await cascade.transcribe_audio(
        audio,
        config_dir=tmp_path,
        store=store,
        voice_lock=vl_degraded,
        attended_composer=True,
    )
    assert sent_fields[-1]["isolation_fail_mode"] == "degraded_passthrough"
    assert accepted.text == "unfiltered text"
    assert accepted.speaker_isolation is not None
    assert accepted.speaker_isolation.degraded is True
    assert accepted.speaker_isolation.outcome == "degraded_passthrough"


# ---------------------------------------------------------------------------
# 4. Server routes: /v1/stt/transcriptions (#5334 attribution) + /v1/stt/voice-profiles*
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_server_stt_voiceprint_preserves_5334_attribution_and_fails_closed(
    test_app_client, store_override, fake_hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    mode_state = {"mode": "matched"}

    def hub_responder(req: dict[str, Any]) -> tuple[int, Any]:
        assert req["headers"].get("authorization") == "Bearer personal-jwt-token"
        if mode_state["mode"] == "matched":
            return (
                200,
                {
                    "msg": "Transcription completed successfully",
                    "result": {
                        "text": "Open the settings panel.",
                        "provider": "elevenlabs",
                        "status": "completed",
                        "duration": 9.4,
                        "model": "scribe_v3",
                        "raw_unavailable": "provider_no_verbatim_and_voice_lock_filtered",
                        "speaker_isolation": _verified_isolation(
                            outcome="matched", background_words_filtered=17
                        ),
                        "cost": {
                            "v": 1,
                            "amount_usd": "0.000611",
                            "units": 10,
                            "unit": "second",
                            "tool_type": "transcription",
                            "provider": "elevenlabs",
                            "model": "scribe_v3",
                            "basis": "billed",
                            "price_version": "stt@2026-12-15",
                            "usage_record_id": "usage_vl_matched",
                        },
                    },
                },
            )
        if mode_state["mode"] == "no_target_speech":
            return (
                200,
                {
                    "msg": "Transcription completed successfully",
                    "result": {
                        "text": "",
                        "provider": "elevenlabs",
                        "status": "completed",
                        "duration": 4.2,
                        "model": "scribe_v3",
                        "raw_unavailable": "voice_lock_filtered",
                        "speaker_isolation": _verified_isolation(
                            outcome="no_target_speech", background_words_filtered=19
                        ),
                        "cost": {
                            "v": 1,
                            "amount_usd": "0.000306",
                            "units": 5,
                            "unit": "second",
                            "tool_type": "transcription",
                            "provider": "elevenlabs",
                            "model": "scribe_v3",
                            "basis": "billed",
                            "price_version": "stt@2026-12-15",
                            "usage_record_id": "usage_vl_empty",
                        },
                    },
                },
            )
        return (
            503,
            {
                "error": "Voice Lock service temporarily unavailable",
                "error_code": CODE_ISOLATION_UNAVAILABLE,
            },
        )

    from local_operator.env import EnvConfig

    hub = fake_hub(hub_responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    app.state.env_config = EnvConfig(radient_api_base_url=hub.base_url)
    store_override(FakeStore({"elevenlabs": "el-key"}, oauth_access=_personal_oauth()))

    # 1. Verified matched response preserves #5334 attribution + speaker_isolation.
    resp = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "true", "speaker_isolation": "voiceprint"},
    )
    assert resp.status_code == 200, resp.text
    result = resp.json()["result"]
    assert result["text"] == "Open the settings panel."
    assert result["provider"] == "elevenlabs"
    assert result["stt_receipt_id"]
    assert result["spend"]["amount_micro"] == 611
    assert result["spend"]["provider"] == "elevenlabs"
    assert result["raw_text"] is None
    assert result["speaker_isolation"]["applied"] is True
    assert result["speaker_isolation"]["outcome"] == "matched"
    assert result["speaker_isolation"]["background_words_filtered"] == 17

    # 2. no_target_speech returns HTTP 200 terminal empty success with attribution intact.
    mode_state["mode"] = "no_target_speech"
    resp_empty = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "true", "speaker_isolation": "voiceprint"},
    )
    assert resp_empty.status_code == 200, resp_empty.text
    empty_result = resp_empty.json()["result"]
    assert empty_result["text"] == ""
    assert empty_result["provider"] == "elevenlabs"
    assert empty_result["stt_receipt_id"]
    assert empty_result["spend"]["amount_micro"] == 306
    assert empty_result["speaker_isolation"]["outcome"] == "no_target_speech"

    # 3. Upstream 503 fails closed with 503 isolation_unavailable (no 409/BYOK).
    mode_state["mode"] = "503"
    resp_503 = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "true", "speaker_isolation": "voiceprint"},
    )
    assert resp_503.status_code == 503
    assert resp_503.json()["detail"]["code"] == CODE_ISOLATION_UNAVAILABLE


@pytest.mark.asyncio
async def test_voice_profile_proxy_routes_and_managed_gating(
    test_app_client, store_override, fake_hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")

    # Verify managed-mode gate covers the entire /v1/stt/voice-profiles* family.
    for method, path in (
        ("GET", "/v1/stt/voice-profiles/consent"),
        ("GET", "/v1/stt/voice-profiles"),
        ("POST", "/v1/stt/voice-profiles"),
        ("PATCH", "/v1/stt/voice-profiles/vp_123"),
        ("POST", "/v1/stt/voice-profiles/vp_123/samples"),
        ("DELETE", "/v1/stt/voice-profiles/vp_123"),
        ("POST", "/v1/stt/voice-profiles/vp_123/test"),
    ):
        assert _legacy_desktop_gated(path, method) is True

    def hub_responder(req: dict[str, Any]) -> tuple[int, Any]:
        assert req["headers"].get("authorization") == "Bearer personal-jwt-token"
        method, path = req["method"], req["path"]
        if method == "GET" and path == "/v1/tools/voice-profiles/consent":
            return (
                200,
                {
                    "msg": "ok",
                    "result": {
                        "consent_version": "voice-lock-consent@2026-12-15",
                        "zero_retention_mode": True,
                        "inactivity_expiry_months": 18,
                    },
                },
            )
        if method == "GET" and path == "/v1/tools/voice-profiles":
            return 200, {"msg": "ok", "result": {"profiles": [{"id": "vp_1", "label": "My Voice"}]}}
        if method == "POST" and path == "/v1/tools/voice-profiles":
            assert b"voice-lock-consent@2026-12-15" in req["body"]
            return 201, {
                "msg": "created",
                "result": {"id": "vp_1", "label": "Laptop", "vector_count": 2},
            }
        if method == "PATCH" and path == "/v1/tools/voice-profiles/vp_1":
            body = json.loads(req["body"])
            assert body == {"label": "Desk Mic", "sensitivity": "strict", "is_default": True}
            return 200, {"msg": "updated", "result": {"id": "vp_1", "label": "Desk Mic"}}
        if method == "POST" and path == "/v1/tools/voice-profiles/vp_1/samples":
            return 200, {"msg": "added", "result": {"id": "vp_1", "vector_count": 3}}
        if method == "POST" and path == "/v1/tools/voice-profiles/vp_1/test":
            return 200, {
                "msg": "tested",
                "result": {"profile_id": "vp_1", "score": 0.87, "matched": True},
            }
        if method == "DELETE" and path == "/v1/tools/voice-profiles/vp_1":
            return 200, {"msg": "deleted", "result": {"id": "vp_1", "deleted": True}}
        return 404, {"error": f"unhandled {method} {path}"}

    from local_operator.env import EnvConfig

    hub = fake_hub(hub_responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    app.state.env_config = EnvConfig(radient_api_base_url=hub.base_url)

    # Without personal OAuth (even with an org API key), proxy returns 403.
    store_override(FakeStore({"radient": "org-api-key"}, oauth_access=None))
    unauth = await test_app_client.get("/v1/stt/voice-profiles")
    assert unauth.status_code == 403
    assert unauth.json()["detail"]["code"] == CODE_PERSONAL_AUTH_REQUIRED
    assert hub.requests == []

    # With personal OAuth, all 7 proxy routes succeed cleanly.
    store_override(FakeStore({}, oauth_access=_personal_oauth()))

    r_consent = await test_app_client.get("/v1/stt/voice-profiles/consent")
    assert r_consent.status_code == 200
    assert r_consent.json()["result"]["consent_version"] == "voice-lock-consent@2026-12-15"

    r_list = await test_app_client.get("/v1/stt/voice-profiles")
    assert r_list.status_code == 200
    assert r_list.json()["result"]["profiles"][0]["id"] == "vp_1"

    # Missing consent_accepted=true rejected before hitting hub.
    r_bad_consent = await test_app_client.post(
        "/v1/stt/voice-profiles",
        files=[("files", ("s1.wav", _WAV_BYTES, "audio/wav"))],
        data={"consent_accepted": "false", "consent_version": "voice-lock-consent@2026-12-15"},
    )
    assert r_bad_consent.status_code == 400
    assert r_bad_consent.json()["detail"]["code"] == "consent_required"

    r_create = await test_app_client.post(
        "/v1/stt/voice-profiles",
        files=[
            ("files", ("s1.wav", _WAV_BYTES, "audio/wav")),
            ("files", ("s2.wav", _WAV_BYTES, "audio/wav")),
        ],
        data={
            "label": "Laptop",
            "sensitivity": "standard",
            "consent_accepted": "true",
            "consent_version": "voice-lock-consent@2026-12-15",
            "is_default": "true",
        },
    )
    assert r_create.status_code == 201, r_create.text
    assert r_create.json()["result"]["id"] == "vp_1"

    r_patch = await test_app_client.patch(
        "/v1/stt/voice-profiles/vp_1",
        json={"label": "Desk Mic", "sensitivity": "strict", "is_default": True},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["result"]["label"] == "Desk Mic"

    r_sample = await test_app_client.post(
        "/v1/stt/voice-profiles/vp_1/samples",
        files={"file": ("airpods.wav", _WAV_BYTES, "audio/wav")},
    )
    assert r_sample.status_code == 200
    assert r_sample.json()["result"]["vector_count"] == 3

    r_test = await test_app_client.post(
        "/v1/stt/voice-profiles/vp_1/test",
        files={"file": ("check.wav", _WAV_BYTES, "audio/wav")},
        data={"sensitivity": "strict"},
    )
    assert r_test.status_code == 200
    assert r_test.json()["result"]["matched"] is True

    r_del = await test_app_client.delete("/v1/stt/voice-profiles/vp_1")
    assert r_del.status_code == 200
    assert r_del.json()["result"]["deleted"] is True


# ---------------------------------------------------------------------------
# 5. Mobile relay /api/transcribe forwards speaker_isolation cleanly
# ---------------------------------------------------------------------------


def test_mobile_transcribe_forwards_speaker_isolation_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch, fake_hub
) -> None:
    mobile_stt._reset_availability_cache()
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")

    state = {"kind": "no_target_speech"}

    def hub_responder(req: dict[str, Any]) -> tuple[int, Any]:
        if state["kind"] == "no_target_speech":
            return (
                200,
                {
                    "msg": "ok",
                    "result": {
                        "text": "",
                        "provider": "elevenlabs",
                        "status": "completed",
                        "model": "scribe_v3",
                        "speaker_isolation": _verified_isolation(
                            outcome="no_target_speech", background_words_filtered=9
                        ),
                    },
                },
            )
        return (
            200,
            {
                "msg": "ok",
                "result": {
                    "text": "unacknowledged legacy text",
                    "provider": "elevenlabs",
                    "status": "completed",
                },
            },
        )

    hub = fake_hub(hub_responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)

    async def fake_oauth(*args, **kwargs):
        return _personal_oauth()

    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.resolve_radient_oauth_access",
        fake_oauth,
    )

    async def avail(*args, **kwargs):
        return {"available": True, "path": "provider_stt_elevenlabs", "reason": ""}

    monkeypatch.setattr(mobile_stt, "stt_availability", avail)

    with TestClient(
        build_app(MobileDaemon(port=0, password="pw123")), follow_redirects=False
    ) as client:
        client.post("/login", data={"password": "pw123"})

        # Even though availability advertised BYOK elevenlabs, voiceprint mode pins Radient!
        resp = client.post(
            "/api/transcribe",
            files={"audio": ("clip.wav", _WAV_BYTES, "audio/wav")},
            data={"speaker_isolation": "voiceprint"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["text"] == ""
        assert body["path"] == "provider_stt_radient"
        assert body["speaker_isolation"]["applied"] is True
        assert body["speaker_isolation"]["degraded"] is False
        assert body["speaker_isolation"]["outcome"] == "no_target_speech"
        assert body["speaker_isolation"]["background_words_filtered"] == 9

        # Old server omitting speaker_isolation fails closed as isolation_unacknowledged.
        state["kind"] = "old_server"
        resp_old = client.post(
            "/api/transcribe",
            files={"audio": ("clip.wav", _WAV_BYTES, "audio/wav")},
            data={"speaker_isolation": "voiceprint"},
        )
        assert resp_old.status_code == 502
        assert resp_old.json()["code"] == CODE_ISOLATION_UNACKNOWLEDGED


# ---------------------------------------------------------------------------
# 6. Zero client-side ML weights/models/runtimes invariant (RFC §2, §10.2)
# ---------------------------------------------------------------------------


def test_pyproject_has_zero_ml_runtime_dependencies() -> None:
    pyproject_path = Path(__file__).resolve().parents[3] / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8").lower()
    for forbidden in ("onnxruntime", "sherpa-onnx", "sherpa_onnx", "tflite", ".onnx", ".ort"):
        assert forbidden not in text, f"Forbidden client ML dependency/asset found: {forbidden}"
