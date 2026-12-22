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
from typing import Any, Callable, cast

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
from local_operator.providers.auth_store import AuthStore, OAuthAccess
from local_operator.server import dependencies as deps
from local_operator.server.app import _legacy_desktop_gated, app
from local_operator.stt import AudioPath, VoiceLockConfig, cascade, clients
from local_operator.stt.voice_lock import (
    CODE_AUDIO_DURATION_EXCEEDED,
    CODE_CONSENT_REQUIRED,
    CODE_CONSENT_VERSION_STALE,
    CODE_ENROLLMENT_AUDIO_INVALID,
    CODE_ENROLLMENT_MULTI_SPEAKER_DETECTED,
    CODE_ISOLATION_UNACKNOWLEDGED,
    CODE_ISOLATION_UNAVAILABLE,
    CODE_PERSONAL_AUTH_REQUIRED,
    CODE_SPEAKER_ISOLATION_UNSUPPORTED_MODEL,
    CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER,
    CODE_VOICE_PROFILE_NOT_FOUND,
    CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED,
    DEFAULT_VOICE_LOCK_FAIL_MODE,
    DEGRADED_PASSTHROUGH_OUTCOME,
    DEGRADED_REASONS,
    ENROLLMENT_QUALITY_REASON_CODES,
    RAW_UNAVAILABLE_NO_VERBATIM_AND_VOICE_LOCK_FILTERED,
    RAW_UNAVAILABLE_VOICE_LOCK_FILTERED,
    InvalidVoiceLockConfig,
    SpeakerIsolationResult,
    VoiceLockRejection,
    configured_voice_lock,
    degraded_reason_for_voiceprint_api_error,
    degraded_reason_for_voiceprint_error,
    extract_radient_enrollment_error,
    extract_radient_error_code,
    reconstruct_first_speaker,
    resolve_voice_lock_config,
    resolve_voice_lock_fail_mode,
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

    def __init__(
        self,
        responder: Callable[
            [dict[str, Any]],
            tuple[int, Any] | tuple[int, Any, dict[str, str]],
        ],
    ) -> None:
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
                reply = responder(record)
                if len(reply) == 3:
                    status, payload, extra_headers = reply
                else:
                    status, payload = reply
                    extra_headers: dict[str, str] = {}
                raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                for hdr_key, hdr_val in extra_headers.items():
                    self.send_header(hdr_key, hdr_val)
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
        addr = self._server.server_address
        host, port = str(addr[0]), int(addr[1])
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
    assert DEFAULT_VOICE_LOCK_FAIL_MODE == "degraded_passthrough"
    assert settings_io.BY_KEY["stt.voice_lock.fail_mode"].default == "degraded_passthrough"
    assert cfg == VoiceLockConfig(
        mode="off",
        profile_id="default",
        sensitivity="standard",
        fail_mode="degraded_passthrough",
    )

    settings_io.write_setting(manager, settings_io.BY_KEY["stt.voice_lock.mode"], "voiceprint")
    settings_io.write_setting(
        manager, settings_io.BY_KEY["stt.voice_lock.profile_id"], "vp_abcdef1234567890abcdef12"
    )
    settings_io.write_setting(manager, settings_io.BY_KEY["stt.voice_lock.sensitivity"], "strict")
    settings_io.write_setting(manager, settings_io.BY_KEY["stt.voice_lock.fail_mode"], "closed")

    strict_cfg = configured_voice_lock(tmp_path)
    assert strict_cfg == VoiceLockConfig(
        mode="voiceprint",
        profile_id="vp_abcdef1234567890abcdef12",
        sensitivity="strict",
        fail_mode="closed",
    )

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
            store=cast(AuthStore, store),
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
            store=cast(AuthStore, store),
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
            store=cast(AuthStore, store),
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
            store=cast(AuthStore, store),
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
        store=cast(AuthStore, store),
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
            store=cast(AuthStore, store),
            voice_lock=vl_degraded,
            attended_composer=False,
        )
    assert sent_fields[-1]["isolation_fail_mode"] == "closed"
    assert caught_unattended.value.code == CODE_ISOLATION_UNACKNOWLEDGED

    # Attended composer caller sends degraded_passthrough and accepts explicit degraded response.
    accepted = await cascade.transcribe_audio(
        audio,
        config_dir=tmp_path,
        store=cast(AuthStore, store),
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
        if mode_state["mode"] == "503":
            # Only reject the voiceprint verification call with 503; a subsequent
            # standard fallback request (mode="off", no speaker_isolation field)
            # succeeds as plain Radient STT.
            if b'name="speaker_isolation"' in req["body"]:
                return (
                    503,
                    {
                        "error": "Voice Lock service temporarily unavailable",
                        "error_code": CODE_ISOLATION_UNAVAILABLE,
                    },
                )
            return (
                200,
                {
                    "msg": "Transcription completed successfully",
                    "result": {
                        "text": "Fallback composer transcript.",
                        "provider": "elevenlabs",
                        "status": "completed",
                        "duration": 3.0,
                        "model": "scribe_v3",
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

    # 3. Upstream 503 under strict opt-in (fail_mode="closed") fails closed with
    #    503 isolation_unavailable (no 409/BYOK), and unattended (composer=false)
    #    also stays strictly fail-closed even under the default fail_mode.
    mode_state["mode"] = "503"
    reqs_before = len(hub.requests)
    resp_503_closed = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={
            "composer": "true",
            "speaker_isolation": "voiceprint",
            "isolation_fail_mode": "closed",
        },
    )
    assert resp_503_closed.status_code == 503
    assert resp_503_closed.json()["detail"]["code"] == CODE_ISOLATION_UNAVAILABLE
    assert len(hub.requests) == reqs_before + 1

    resp_503_unattended = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "false", "speaker_isolation": "voiceprint"},
    )
    assert resp_503_unattended.status_code == 503
    assert resp_503_unattended.json()["detail"]["code"] == CODE_ISOLATION_UNAVAILABLE
    assert len(hub.requests) == reqs_before + 2

    # 4. Under the new default fail_mode="degraded_passthrough", attended composer
    #    (composer=true) falls back to standard transcription (mode="off") and
    #    tags the response with degraded=True + degraded_reason="verifier_unavailable".
    #    Drop the dummy ElevenLabs BYOK key used in steps 1-3 and expose the
    #    personal Radient OAuth token via get_api_key("radient") (matching real
    #    AuthStore). Standard Radient cascade (has_persisted_radient_credential /
    #    resolve_radient_credential) only reads AuthStore for canonical Radient
    #    destinations, so treat the local fake hub as canonical for this step.
    oauth = _personal_oauth()
    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.canonical_radient_destination",
        lambda *args, **kwargs: True,
    )
    store_override(FakeStore({"radient": oauth.access_token}, oauth_access=oauth))
    resp_fallback = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "true", "speaker_isolation": "voiceprint"},
    )
    assert resp_fallback.status_code == 200, resp_fallback.text
    fallback_result = resp_fallback.json()["result"]
    assert fallback_result["text"] == "Fallback composer transcript."
    iso = fallback_result["speaker_isolation"]
    assert iso["applied"] is False
    assert iso["mode"] == "voiceprint"
    assert iso["outcome"] == DEGRADED_PASSTHROUGH_OUTCOME
    assert iso["degraded"] is True
    assert iso["degraded_reason"] == "verifier_unavailable"
    # Second request in the fallback pair must NOT send speaker_isolation.
    assert b'name="speaker_isolation"' in hub.requests[-2]["body"]
    assert b'name="speaker_isolation"' not in hub.requests[-1]["body"]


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


# ---------------------------------------------------------------------------
# 7. Wave-1 remediation regressions (M1–M5, m1–m3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_metadata",
    [
        {"applied": "true", "mode": "voiceprint", "outcome": "matched"},
        {"applied": 1, "degraded": 0, "mode": "voiceprint", "outcome": "matched"},
        {"applied": True, "mode": "voiceprint", "outcome": "matched"},
        {"applied": "not-a-bool", "mode": "voiceprint", "outcome": "matched"},
        {},
        "malformed-scalar",
    ],
)
async def test_m1_coerced_and_malformed_speaker_isolation_fail_closed_http(
    test_app_client,
    store_override,
    fake_hub,
    monkeypatch: pytest.MonkeyPatch,
    bad_metadata: Any,
) -> None:
    """M1: desktop & mobile HTTP routes fail closed as ``isolation_unacknowledged``."""
    from local_operator.env import EnvConfig

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    mobile_stt._reset_availability_cache()

    def hub_responder(req: dict[str, Any]) -> tuple[int, Any]:
        return (
            200,
            {
                "msg": "ok",
                "result": {
                    "text": "COERCED UNFILTERED TEXT",
                    "provider": "elevenlabs",
                    "status": "completed",
                    "speaker_isolation": bad_metadata,
                },
            },
        )

    hub = fake_hub(hub_responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    app.state.env_config = EnvConfig(radient_api_base_url=hub.base_url)
    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.canonical_radient_destination",
        lambda *args, **kwargs: True,
    )
    store_override(
        FakeStore({"radient": "rad-key", "elevenlabs": "el-key"}, oauth_access=_personal_oauth())
    )

    # Desktop POST /v1/stt/transcriptions with voiceprint -> 502 isolation_unacknowledged.
    resp = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"speaker_isolation": "voiceprint"},
    )
    assert resp.status_code == 502, resp.text
    assert resp.json()["detail"]["code"] == CODE_ISOLATION_UNACKNOWLEDGED

    # Mode="off" ignores unexpected speaker_isolation shapes cleanly.
    resp_off = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"speaker_isolation": "off"},
    )
    assert resp_off.status_code == 200, resp_off.text
    assert resp_off.json()["result"]["text"] == "COERCED UNFILTERED TEXT"

    # Mobile POST /api/transcribe with voiceprint -> 502 isolation_unacknowledged.
    async def fake_oauth(*args, **kwargs):
        return _personal_oauth()

    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.resolve_radient_oauth_access",
        fake_oauth,
    )

    with TestClient(
        build_app(MobileDaemon(port=0, password="pw123")), follow_redirects=False
    ) as mobile_client:
        mobile_client.post("/login", data={"password": "pw123"})
        mresp = mobile_client.post(
            "/api/transcribe",
            files={"audio": ("clip.wav", _WAV_BYTES, "audio/wav")},
            data={"speaker_isolation": "voiceprint"},
        )
    assert mresp.status_code == 502, mresp.text
    assert mresp.json()["code"] == CODE_ISOLATION_UNACKNOWLEDGED


@pytest.mark.asyncio
async def test_m2_and_m3_bounded_ram_uploads_no_disk_rollover_and_windows_filename(
    test_app_client,
    store_override,
    fake_hub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2 + m3: pre-check Content-Length, bounded streaming in pure RAM, Windows filenames."""
    import tempfile as _tempfile

    from fastapi import HTTPException
    from starlette.requests import Request as StarletteRequest

    from local_operator.env import EnvConfig
    from local_operator.server.routes import stt as stt_routes

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    rollovers: list[int] = []
    orig_rollover = _tempfile.SpooledTemporaryFile.rollover

    def spy_rollover(self, *args, **kwargs):
        rollovers.append(1)
        return orig_rollover(self, *args, **kwargs)

    monkeypatch.setattr(_tempfile.SpooledTemporaryFile, "rollover", spy_rollover)

    def hub_responder(req: dict[str, Any]) -> tuple[int, Any]:
        if req["path"] == "/v1/tools/voice-profiles":
            return 201, {"msg": "created", "result": {"id": "vp_ram", "vector_count": 1}}
        if req["path"] == "/v1/tools/voice-profiles/vp_ram/samples":
            return 200, {"msg": "added", "result": {"id": "vp_ram", "vector_count": 2}}
        return 404, {"error": "unexpected"}

    hub = fake_hub(hub_responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    app.state.env_config = EnvConfig(radient_api_base_url=hub.base_url)
    store_override(FakeStore({}, oauth_access=_personal_oauth()))

    # 1. Valid 2 MiB clip (> 1 MiB Starlette SpooledTemporaryFile threshold) stays strictly in RAM.
    two_mib = b"RIFF" + (b"\x01" * (2 * 1024 * 1024 - 4))
    r_2m = await test_app_client.post(
        "/v1/stt/voice-profiles",
        files=[("files", ("enroll.wav", two_mib, "audio/wav"))],
        data={"consent_accepted": "true", "consent_version": "voice-lock-consent@2026-12-15"},
    )
    assert r_2m.status_code == 201, r_2m.text
    assert rollovers == [], "2 MiB enrollment clip must never roll to /tmp"
    assert len(hub.requests[-1]["body"]) > 2 * 1024 * 1024

    # 2. Declared Content-Length over cap returns 413 payload_too_large before
    #    parsing even an invalid multipart body.
    over_limit = (
        stt_routes._VOICE_PROFILE_MAX_ENROLL_FILES * stt_routes._VOICE_PROFILE_MAX_FILE_BYTES
        + stt_routes._VOICE_PROFILE_MULTIPART_SLACK
        + 1
    )
    r_cl = await test_app_client.post(
        "/v1/stt/voice-profiles",
        content=b"not-valid-multipart",
        headers={
            "content-type": "multipart/form-data; boundary=never-closed",
            "content-length": str(over_limit),
        },
    )
    assert r_cl.status_code == 413
    assert r_cl.json()["detail"]["code"] == "payload_too_large"

    # 3. Streaming chunked 15 MiB single clip (no Content-Length) aborts
    #    mid-stream without disk rollover.
    boundary = b"----VoiceLockBoundary"
    prefix = (
        b"--"
        + boundary
        + b'\r\nContent-Disposition: form-data; name="files"; filename="huge.wav"\r\n'
        b"Content-Type: audio/wav\r\n\r\n"
    )
    suffix = b"\r\n--" + boundary + b"--\r\n"
    chunk_size = 256 * 1024
    total_chunks = 60  # 15 MiB
    bytes_yielded = 0
    sent_prefix = False
    chunks_sent = 0
    sent_suffix = False

    async def receive() -> dict[str, Any]:
        nonlocal bytes_yielded, sent_prefix, chunks_sent, sent_suffix
        if not sent_prefix:
            sent_prefix = True
            bytes_yielded += len(prefix)
            return {"type": "http.request", "body": prefix, "more_body": True}
        if chunks_sent < total_chunks:
            chunks_sent += 1
            data = b"\x02" * chunk_size
            bytes_yielded += len(data)
            return {"type": "http.request", "body": data, "more_body": True}
        if not sent_suffix:
            sent_suffix = True
            bytes_yielded += len(suffix)
            return {"type": "http.request", "body": suffix, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/stt/voice-profiles",
        "headers": [
            (b"content-type", b"multipart/form-data; boundary=" + boundary),
        ],
    }
    req = StarletteRequest(scope, receive)
    with pytest.raises(HTTPException) as caught_413:
        await stt_routes._read_bounded_audio_uploads(req, max_files=2)
    assert caught_413.value.status_code == 413
    detail_413: Any = caught_413.value.detail
    assert isinstance(detail_413, dict)
    assert detail_413["code"] == "payload_too_large"
    assert bytes_yielded < 12 * 1024 * 1024, f"Stream was not aborted early: {bytes_yielded} bytes"
    assert rollovers == [], "Oversized streaming upload must never roll to /tmp"

    # 4. Non-multipart Content-Type returns 400 enrollment_audio_invalid.
    r_bad_ct = await test_app_client.post(
        "/v1/stt/voice-profiles",
        content=b"{}",
        headers={"content-type": "application/json"},
    )
    assert r_bad_ct.status_code == 400
    assert r_bad_ct.json()["detail"]["code"] == CODE_ENROLLMENT_AUDIO_INVALID

    # 5. m3: Windows backslash filename is normalized to its basename before forwarding.
    r_win = await test_app_client.post(
        "/v1/stt/voice-profiles/vp_ram/samples",
        files={"file": ("C:\\Users\\alice\\voice_sample.wav", _WAV_BYTES, "audio/wav")},
    )
    assert r_win.status_code == 200, r_win.text
    forwarded_body = hub.requests[-1]["body"]
    assert b'filename="voice_sample.wav"' in forwarded_body
    assert b"C:\\Users\\alice" not in forwarded_body


@pytest.mark.asyncio
async def test_m3_profile_id_implies_voiceprint_and_rejects_contradictions(
    test_app_client,
    store_override,
    fake_hub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3: ``voice_profile_id`` implies ``voiceprint`` and contradictory overrides return 422."""
    from local_operator.env import EnvConfig

    # 1. Pure policy tests on resolve_voice_lock_config.
    base_off = VoiceLockConfig(mode="off", profile_id="vp_saved", sensitivity="strict")
    # Persisted profile_id/sensitivity stay harmless when base.mode=="off" and no overrides passed.
    assert resolve_voice_lock_config(base_off) == base_off

    # Explicit per-request profile_id with omitted/blank mode implies voiceprint.
    implied = resolve_voice_lock_config(base_off, profile_id="vp_9f2c4d7e1a3b4c5d6e7f8a9b")
    assert implied.mode == "voiceprint"
    assert implied.profile_id == "vp_9f2c4d7e1a3b4c5d6e7f8a9b"

    implied_with_sens = resolve_voice_lock_config(
        VoiceLockConfig(mode="off"),
        mode="  ",
        profile_id="vp_9f2c4d7e1a3b4c5d6e7f8a9b",
        sensitivity="relaxed",
    )
    assert implied_with_sens.mode == "voiceprint"
    assert implied_with_sens.sensitivity == "relaxed"

    # Explicit mode="off" cleanly overrides persisted voiceprint without tripping on base fields.
    base_vp = VoiceLockConfig(mode="voiceprint", profile_id="vp_saved", sensitivity="strict")
    assert resolve_voice_lock_config(base_vp, mode="off").mode == "off"

    # Contradictory per-request combinations raise InvalidVoiceLockConfig.
    for kwargs in (
        {"mode": "first_speaker", "profile_id": "vp_1"},
        {"mode": "none", "profile_id": "vp_1"},
        {"mode": "off", "profile_id": "vp_1"},
        {"mode": "first_speaker", "sensitivity": "strict"},
        {"mode": "none", "sensitivity": "strict"},
        {"sensitivity": "strict"},  # base_off -> effective_mode="off"
    ):
        with pytest.raises(InvalidVoiceLockConfig):
            resolve_voice_lock_config(base_off, **kwargs)

    # 2. Real HTTP: default mode="off" + voice_profile_id pins Radient (no BYOK fallback).
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    mobile_stt._reset_availability_cache()
    byok_calls: list[str] = []

    async def fail_byok(*args, **kwargs):
        byok_calls.append("byok")
        raise AssertionError("BYOK must never run when voice_profile_id implies voiceprint")

    monkeypatch.setattr(cascade, "_run_elevenlabs_rung", fail_byok)

    def hub_responder(req: dict[str, Any]) -> tuple[int, Any]:
        return (
            200,
            {
                "msg": "ok",
                "result": {
                    "text": "Verified voiceprint.",
                    "provider": "elevenlabs",
                    "status": "completed",
                    "speaker_isolation": _verified_isolation(
                        profile_id="vp_9f2c4d7e1a3b4c5d6e7f8a9b"
                    ),
                },
            },
        )

    hub = fake_hub(hub_responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    app.state.env_config = EnvConfig(radient_api_base_url=hub.base_url)
    store_override(FakeStore({"elevenlabs": "el-key"}, oauth_access=_personal_oauth()))

    resp = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"voice_profile_id": "vp_9f2c4d7e1a3b4c5d6e7f8a9b"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["result"]["text"] == "Verified voiceprint."
    assert byok_calls == []
    assert len(hub.requests) == 1
    assert b"voiceprint" in hub.requests[0]["body"]
    assert b"vp_9f2c4d7e1a3b4c5d6e7f8a9b" in hub.requests[0]["body"]

    # Contradictory overrides return 422 on desktop route.
    for bad_data in (
        {"speaker_isolation": "first_speaker", "voice_profile_id": "vp_1"},
        {"speaker_isolation": "first_speaker", "isolation_sensitivity": "strict"},
        {"isolation_sensitivity": "strict"},
    ):
        bad_resp = await test_app_client.post(
            "/v1/stt/transcriptions",
            files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
            data=bad_data,
        )
        assert bad_resp.status_code == 422, bad_resp.text

    # Mobile POST /api/transcribe also implies voiceprint and rejects contradictions with 422.
    async def fake_oauth(*args, **kwargs):
        return _personal_oauth()

    async def avail_el(*args, **kwargs):
        return {"available": True, "path": "provider_stt_elevenlabs", "reason": ""}

    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.resolve_radient_oauth_access",
        fake_oauth,
    )
    monkeypatch.setattr(mobile_stt, "stt_availability", avail_el)

    with TestClient(
        build_app(MobileDaemon(port=0, password="pw123")), follow_redirects=False
    ) as mobile_client:
        mobile_client.post("/login", data={"password": "pw123"})
        m_ok = mobile_client.post(
            "/api/transcribe",
            files={"audio": ("clip.wav", _WAV_BYTES, "audio/wav")},
            data={"voice_profile_id": "vp_9f2c4d7e1a3b4c5d6e7f8a9b"},
        )
        assert m_ok.status_code == 200, m_ok.text
        assert m_ok.json()["path"] == "provider_stt_radient"
        assert m_ok.json()["speaker_isolation"]["applied"] is True

        m_bad = mobile_client.post(
            "/api/transcribe",
            files={"audio": ("clip.wav", _WAV_BYTES, "audio/wav")},
            data={"speaker_isolation": "first_speaker", "voice_profile_id": "vp_1"},
        )
        assert m_bad.status_code == 422


@pytest.mark.asyncio
async def test_m4_persisted_voiceprint_enforced_in_cascade_desktop_voice_and_stt_off_override(
    test_app_client,
    store_override,
    fake_hub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4: persisted ``stt.voice_lock.mode=voiceprint`` applies to cascade & Desktop Voice Mode."""
    import io

    from fastapi import HTTPException, UploadFile

    from local_operator.env import EnvConfig
    from local_operator.server.routes import desktop_voice

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    cfg_dir = app.state.config_manager.config_dir
    settings_io.write_setting(
        app.state.config_manager, settings_io.BY_KEY["stt.voice_lock.mode"], "voiceprint"
    )
    # Under explicit fail_mode="closed", Desktop Voice Mode fails strictly closed;
    # under default fail_mode="degraded_passthrough", it fails open silently.
    settings_io.write_setting(
        app.state.config_manager,
        settings_io.BY_KEY["stt.voice_lock.fail_mode"],
        "closed",
    )

    byok_calls: list[str] = []

    async def fail_byok(*args, **kwargs):
        byok_calls.append("byok")
        raise AssertionError("BYOK must never execute while stt.voice_lock.mode=voiceprint")

    monkeypatch.setattr(cascade, "_run_elevenlabs_rung", fail_byok)

    hub_mode = {"kind": "degraded"}

    def hub_responder(req: dict[str, Any]) -> tuple[int, Any]:
        if hub_mode["kind"] == "degraded":
            return (
                200,
                {
                    "msg": "ok",
                    "result": {
                        "text": "UNFILTERED DEGRADED",
                        "provider": "elevenlabs",
                        "status": "completed",
                        "speaker_isolation": {
                            "applied": False,
                            "mode": "voiceprint",
                            "degraded": True,
                            "outcome": "degraded_passthrough",
                        },
                    },
                },
            )
        return (
            200,
            {
                "msg": "ok",
                "result": {
                    "text": "Plain non-voiceprint transcript.",
                    "provider": "elevenlabs",
                    "status": "completed",
                },
            },
        )

    hub = fake_hub(hub_responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    app.state.env_config = EnvConfig(radient_api_base_url=hub.base_url)
    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.canonical_radient_destination",
        lambda *args, **kwargs: True,
    )
    store = FakeStore(
        {"radient": "rad-key", "elevenlabs": "el-key"}, oauth_access=_personal_oauth()
    )
    store_override(store)

    audio_path = tmp_path / "clip.wav"
    audio_path.write_bytes(_WAV_BYTES)

    # 1. Direct cascade.transcribe_audio (omitting voice_lock) enforces persisted voiceprint.
    with pytest.raises(cascade.SttUnavailable) as caught_el:
        await cascade.transcribe_audio(
            audio_path,
            config_dir=cfg_dir,
            base_url=hub.base_url,
            store=cast(AuthStore, store),
            only=AudioPath.PROVIDER_STT_ELEVENLABS,
        )
    assert caught_el.value.status_code == 400
    assert caught_el.value.code == CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER
    assert byok_calls == []
    assert hub.requests == []

    # 2. Under explicit fail_mode="closed", Desktop Voice Mode _transcribe pinned
    #    to ElevenLabs refuses & forwards exc.code.
    upload_el = UploadFile(file=io.BytesIO(_WAV_BYTES), filename="clip.wav")
    with pytest.raises(HTTPException) as dv_el:
        await desktop_voice._transcribe(
            upload_el,
            session_id="sess-dv",
            request_id="req-dv-1",
            config_manager=app.state.config_manager,
            env_config=app.state.env_config,
            store=cast(AuthStore, store),
            only=AudioPath.PROVIDER_STT_ELEVENLABS,
        )
    assert dv_el.value.status_code == 400
    detail_el: Any = dv_el.value.detail
    assert isinstance(detail_el, dict)
    assert detail_el["code"] == CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER
    assert byok_calls == []

    # 3. Under explicit fail_mode="closed", Desktop Voice Mode _transcribe pinned
    #    to Radient sends isolation_fail_mode="closed" and rejects degraded_passthrough.
    upload_rad = UploadFile(file=io.BytesIO(_WAV_BYTES), filename="clip.wav")
    with pytest.raises(HTTPException) as dv_rad:
        await desktop_voice._transcribe(
            upload_rad,
            session_id="sess-dv",
            request_id="req-dv-2",
            config_manager=app.state.config_manager,
            env_config=app.state.env_config,
            store=cast(AuthStore, store),
            only=AudioPath.PROVIDER_STT_RADIENT,
        )
    assert dv_rad.value.status_code == 503
    detail_rad: Any = dv_rad.value.detail
    assert isinstance(detail_rad, dict)
    assert detail_rad["code"] == CODE_ISOLATION_UNACKNOWLEDGED
    assert b"closed" in hub.requests[-1]["body"]

    # 3b. Under default fail_mode="degraded_passthrough", Desktop Voice Mode
    #     sends isolation_fail_mode="degraded_passthrough" and admits degraded
    #     passthrough directly without refusing.
    settings_io.write_setting(
        app.state.config_manager,
        settings_io.BY_KEY["stt.voice_lock.fail_mode"],
        "degraded_passthrough",
    )
    upload_open = UploadFile(file=io.BytesIO(_WAV_BYTES), filename="clip.wav")
    spoken, path_tok, iso_res = await desktop_voice._transcribe(
        upload_open,
        session_id="sess-dv",
        request_id="req-dv-3",
        config_manager=app.state.config_manager,
        env_config=app.state.env_config,
        store=cast(AuthStore, store),
        only=AudioPath.PROVIDER_STT_RADIENT,
    )
    assert spoken == "UNFILTERED DEGRADED"
    assert path_tok == AudioPath.PROVIDER_STT_RADIENT.value
    assert iso_res is not None and iso_res.degraded is True
    assert b"degraded_passthrough" in hub.requests[-1]["body"]

    # 4. Per-request speaker_isolation="off" on /v1/stt/transcriptions still overrides disk config.
    hub_mode["kind"] = "plain"
    resp_off = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"speaker_isolation": "off"},
    )
    assert resp_off.status_code == 200, resp_off.text
    assert resp_off.json()["result"]["text"] == "Plain non-voiceprint transcript."


@pytest.mark.asyncio
async def test_m5_desktop_stt_refuses_307_redirect_without_replaying_bearer_or_audio(
    test_app_client,
    store_override,
    fake_hub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M5: desktop ``/v1/stt/transcriptions`` refuses 307 redirect with zero replay."""
    from local_operator.env import EnvConfig

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")

    def hub_responder(req: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        if req["path"] == "/v1/tools/transcriptions":
            return (
                307,
                {"error": "moved"},
                {"Location": "/v1/tools/transcriptions/replayed"},
            )
        return (
            200,
            {"msg": "replayed!", "result": {"text": "REPLAYED", "provider": "x", "status": "ok"}},
            {},
        )

    hub = fake_hub(hub_responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    app.state.env_config = EnvConfig(radient_api_base_url=hub.base_url)
    store_override(FakeStore({}, oauth_access=_personal_oauth()))

    resp = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"speaker_isolation": "voiceprint"},
    )
    assert resp.status_code == 502, resp.text
    assert resp.json()["detail"]["code"] == "unexpected_redirect"
    assert [r["path"] for r in hub.requests] == ["/v1/tools/transcriptions"]


@pytest.mark.asyncio
async def test_m1_minor_voiceprint_value_error_is_400_bad_request_and_scrubs_secrets(
    test_app_client,
    store_override,
    fake_hub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """m1: client ValueError maps to 400 bad_request and exception strings are secret-scrubbed."""
    from local_operator.env import EnvConfig

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")

    hub = fake_hub(lambda req: (200, {"result": {"text": "ok", "provider": "x", "status": "ok"}}))
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    app.state.env_config = EnvConfig(radient_api_base_url=hub.base_url)
    store = FakeStore({}, oauth_access=_personal_oauth())
    store_override(store)

    # 1. Oversized prompt triggers RadientClient ValueError -> 400 bad_request (not 503).
    resp = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"speaker_isolation": "voiceprint", "prompt": "x" * 1001},
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"]["code"] == "bad_request"
    assert hub.requests == []

    # 2. Unexpected exception containing a Bearer secret has the secret scrubbed.
    audio_path = tmp_path / "clip.wav"
    audio_path.write_bytes(_WAV_BYTES)
    secret_tok = "synthetic_bearer_" + "9f" * 16

    async def boom(*args, **kwargs):
        raise RuntimeError(f"upstream crash with Authorization: Bearer {secret_tok}")

    monkeypatch.setattr(cascade, "_run_radient_rung", boom)
    with pytest.raises(cascade.SttUnavailable) as caught:
        await cascade.transcribe_audio(
            audio_path,
            config_dir=tmp_path,
            base_url=hub.base_url,
            store=cast(AuthStore, store),
            voice_lock=VoiceLockConfig(mode="voiceprint"),
        )
    assert caught.value.status_code == 503
    assert caught.value.code == CODE_ISOLATION_UNAVAILABLE
    assert secret_tok not in (caught.value.detail or "")
    assert secret_tok not in str(caught.value)


@pytest.mark.parametrize(
    "reason",
    [
        "enrollment_too_short",
        "enrollment_too_long",
        "enrollment_low_snr",
        "enrollment_clipped",
        "enrollment_multi_speaker_detected",
    ],
)
@pytest.mark.parametrize("sample_index", [0, 1])
def test_extract_radient_enrollment_error_promotes_known_reasons_and_sample_index(
    reason: str, sample_index: int
) -> None:
    """Known ``details.reason`` tokens promote from ``enrollment_audio_invalid`` with index."""
    assert reason in ENROLLMENT_QUALITY_REASON_CODES

    # 1. Structured ``APIError.details`` attribute.
    err_attr = APIError(
        "Sample rejected",
        status_code=400,
        code=CODE_ENROLLMENT_AUDIO_INVALID,
        details={"reason": reason, "sample_index": sample_index},
    )
    assert extract_radient_error_code(err_attr) == CODE_ENROLLMENT_AUDIO_INVALID
    assert extract_radient_enrollment_error(err_attr) == (reason, sample_index)

    # 2. Raw JSON ``APIError.body`` (the shape ``_voice_profile_request_error`` produces).
    payload = {
        "error": "Sample rejected",
        "code": CODE_ENROLLMENT_AUDIO_INVALID,
        "details": {"reason": reason, "sample_index": sample_index},
    }
    err_body = APIError(
        "Sample rejected",
        status_code=400,
        code=CODE_ENROLLMENT_AUDIO_INVALID,
        body=json.dumps(payload),
    )
    assert extract_radient_error_code(err_body) == CODE_ENROLLMENT_AUDIO_INVALID
    assert extract_radient_enrollment_error(err_body) == (reason, sample_index)

    # 3. Nested ``detail.details`` and ``error.details`` envelopes in JSON body.
    for container in ("detail", "error"):
        nested = {
            container: {
                "code": CODE_ENROLLMENT_AUDIO_INVALID,
                "details": {"reason": reason, "sample_index": sample_index},
            }
        }
        err_nested = APIError("Sample rejected", status_code=400, body=json.dumps(nested))
        assert extract_radient_enrollment_error(err_nested) == (reason, sample_index)


@pytest.mark.parametrize("sample_index", [0, 1])
def test_extract_radient_enrollment_error_preserves_sample_index_on_multi_speaker(
    sample_index: int,
) -> None:
    """Top-level ``enrollment_multi_speaker_detected`` keeps its code and ``sample_index``."""
    err_attr = APIError(
        "Multiple speakers detected",
        status_code=400,
        code=CODE_ENROLLMENT_MULTI_SPEAKER_DETECTED,
        details={"sample_index": sample_index},
    )
    assert extract_radient_enrollment_error(err_attr) == (
        CODE_ENROLLMENT_MULTI_SPEAKER_DETECTED,
        sample_index,
    )

    err_body = APIError(
        "Multiple speakers detected",
        status_code=400,
        body=json.dumps(
            {
                "error": "Multiple speakers detected",
                "code": CODE_ENROLLMENT_MULTI_SPEAKER_DETECTED,
                "details": {"sample_index": sample_index},
            }
        ),
    )
    assert extract_radient_enrollment_error(err_body) == (
        CODE_ENROLLMENT_MULTI_SPEAKER_DETECTED,
        sample_index,
    )


@pytest.mark.parametrize(
    "bad_reason",
    [
        "arbitrary_upstream_token",
        "enrollment_too_short_extra",
        "",
        "   ",
        None,
        42,
        True,
    ],
)
def test_extract_radient_enrollment_error_ignores_unknown_or_invalid_reasons(
    bad_reason: Any,
) -> None:
    """Unknown or non-string ``details.reason`` never leaks as a promoted machine code."""
    err = APIError(
        "Invalid enrollment audio",
        status_code=400,
        code=CODE_ENROLLMENT_AUDIO_INVALID,
        body=json.dumps(
            {
                "error": "Invalid enrollment audio",
                "code": CODE_ENROLLMENT_AUDIO_INVALID,
                "details": {"reason": bad_reason, "sample_index": 1},
            }
        ),
    )
    assert extract_radient_enrollment_error(err) == (CODE_ENROLLMENT_AUDIO_INVALID, 1)


def test_extract_radient_enrollment_error_does_not_promote_reason_for_other_codes() -> None:
    """``details.reason`` only promotes when top-level code is ``enrollment_audio_invalid``."""
    err = APIError(
        "Consent required",
        status_code=400,
        code="consent_required",
        details={"reason": "enrollment_too_short", "sample_index": 0},
    )
    assert extract_radient_enrollment_error(err) == ("consent_required", 0)


@pytest.mark.parametrize(
    "bad_index",
    [True, False, -1, 11, 100, "0", "1", 1.0, None, [0], {"index": 0}],
)
def test_extract_radient_enrollment_error_ignores_invalid_sample_index(bad_index: Any) -> None:
    """Boolean, negative, out-of-range, string, float, and missing ``sample_index`` yield None."""
    err = APIError(
        "Sample too quiet",
        status_code=400,
        code=CODE_ENROLLMENT_AUDIO_INVALID,
        details={"reason": "enrollment_low_snr", "sample_index": bad_index},
    )
    assert extract_radient_enrollment_error(err) == ("enrollment_low_snr", None)


def test_extract_radient_enrollment_error_bounds_and_missing_details() -> None:
    """Boundary ``sample_index=10`` is accepted; missing/malformed details return ``None``."""
    err_bound = APIError(
        "Sample clipped",
        status_code=400,
        code=CODE_ENROLLMENT_AUDIO_INVALID,
        details={"reason": "enrollment_clipped", "sample_index": 10},
    )
    assert extract_radient_enrollment_error(err_bound) == ("enrollment_clipped", 10)

    err_missing = APIError(
        "Sample rejected",
        status_code=400,
        code=CODE_ENROLLMENT_AUDIO_INVALID,
        body=json.dumps({"error": "Sample rejected", "code": CODE_ENROLLMENT_AUDIO_INVALID}),
    )
    assert extract_radient_enrollment_error(err_missing) == (CODE_ENROLLMENT_AUDIO_INVALID, None)

    err_malformed = APIError(
        "Gateway HTML",
        status_code=502,
        code=CODE_ENROLLMENT_AUDIO_INVALID,
        body="<html>bad gateway</html>",
    )
    assert extract_radient_enrollment_error(err_malformed) == (CODE_ENROLLMENT_AUDIO_INVALID, None)


# ---------------------------------------------------------------------------
# 8. Best-effort default, S-7 fail_mode hardening, degraded_reason & S-2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("yaml_value", "expected_fail_mode"),
    [
        (None, "degraded_passthrough"),
        ("", "degraded_passthrough"),
        ("   ", "degraded_passthrough"),
        ("degraded_passthrough", "degraded_passthrough"),
        ("DEGRADED_PASSTHROUGH", "degraded_passthrough"),
        ("closed", "closed"),
        ("CLOSED", "closed"),
        # S-7: any non-empty malformed string or non-string YAML scalar fails closed.
        ("closd", "closed"),
        ("strict", "closed"),
        ("open", "closed"),
        ("passthrough", "closed"),
        (True, "closed"),
        (False, "closed"),
        (0, "closed"),
        (1, "closed"),
        (["closed"], "closed"),
        ({"mode": "degraded_passthrough"}, "closed"),
    ],
)
def test_s7_configured_voice_lock_fail_mode_defaults_and_malformed_fails_closed(
    tmp_path: Path,
    yaml_value: Any,
    expected_fail_mode: str,
) -> None:
    """S-7: unset/empty fail_mode defaults to degraded_passthrough; malformed fails closed."""
    import yaml

    vl_cfg: dict[str, Any] = {"mode": "voiceprint"}
    if yaml_value is not None:
        vl_cfg["fail_mode"] = yaml_value
    (tmp_path / "config.yml").write_text(
        yaml.safe_dump({"values": {"stt": {"voice_lock": vl_cfg}}}),
        encoding="utf-8",
    )
    cfg = configured_voice_lock(tmp_path)
    assert cfg.mode == "voiceprint"
    assert cfg.fail_mode == expected_fail_mode

    # Explicit null in YAML also resolves to the default.
    if yaml_value is None:
        (tmp_path / "config.yml").write_text(
            "values:\n  stt:\n    voice_lock:\n      mode: voiceprint\n      fail_mode: null\n",
            encoding="utf-8",
        )
        assert configured_voice_lock(tmp_path).fail_mode == "degraded_passthrough"

    assert resolve_voice_lock_fail_mode(None) == "degraded_passthrough"
    assert resolve_voice_lock_fail_mode("") == "degraded_passthrough"
    assert resolve_voice_lock_fail_mode("  ") == "degraded_passthrough"
    with pytest.raises(InvalidVoiceLockConfig):
        resolve_voice_lock_fail_mode("closd")


def test_s3_configured_voice_lock_unreadable_or_wrong_type_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-3: corrupted/unreadable config.yml or wrong-type stt/voice_lock sections fail closed."""
    from local_operator import config as config_mod

    # 1. Genuinely absent config.yml -> default best-effort fail_mode.
    assert configured_voice_lock(tmp_path).fail_mode == "degraded_passthrough"

    # 2. Empty file and explicitly null/missing stt or voice_lock sections -> default.
    for valid_text in (
        "",
        "values: {}\n",
        "values:\n  stt: null\n",
        "values:\n  stt:\n    voice_lock: null\n",
    ):
        (tmp_path / "config.yml").write_text(valid_text, encoding="utf-8")
        assert configured_voice_lock(tmp_path).fail_mode == "degraded_passthrough", valid_text

    # 3. Corrupted YAML syntax -> fail closed.
    (tmp_path / "config.yml").write_text("values:\n  stt: [unclosed\n", encoding="utf-8")
    assert configured_voice_lock(tmp_path).fail_mode == "closed"

    # 4. Unreadable non-UTF-8 bytes -> fail closed.
    (tmp_path / "config.yml").write_bytes(b"\xff\xfe\x00not-utf8")
    assert configured_voice_lock(tmp_path).fail_mode == "closed"

    # 5. Non-mapping top-level YAML -> fail closed.
    (tmp_path / "config.yml").write_text("- not-a-mapping\n", encoding="utf-8")
    assert configured_voice_lock(tmp_path).fail_mode == "closed"

    # 6. Wrong-type non-None ``stt`` or ``stt.voice_lock`` sections -> fail closed.
    for bad_yaml in (
        'values:\n  stt: "bad"\n',
        "values:\n  stt: 123\n",
        "values:\n  stt:\n    - item\n",
        "values:\n  stt:\n    voice_lock: 123\n",
        'values:\n  stt:\n    voice_lock: "closed"\n',
        "values:\n  stt:\n    voice_lock:\n      - item\n",
    ):
        (tmp_path / "config.yml").write_text(bad_yaml, encoding="utf-8")
        assert configured_voice_lock(tmp_path).fail_mode == "closed", bad_yaml

    # 7. Exception raised by ``read_config_values`` -> fail closed.
    def _boom(_path: Path) -> Any:
        raise OSError("disk read failed")

    monkeypatch.setattr(config_mod, "read_config_values", _boom)
    assert configured_voice_lock(tmp_path).fail_mode == "closed"


def test_degraded_reason_regex_clearing_and_serialization() -> None:
    """``degraded_reason`` obeys ``^[a-z0-9_]{1,64}$``, clears when degraded=False, serializes."""
    from local_operator.server.routes.stt import SttSpeakerIsolationPayload

    # All canonical tokens parse and survive to_dict() + SttSpeakerIsolationPayload.
    for token in sorted(DEGRADED_REASONS):
        parsed = SpeakerIsolationResult.from_mapping(
            {
                "applied": False,
                "mode": "voiceprint",
                "outcome": DEGRADED_PASSTHROUGH_OUTCOME,
                "degraded": True,
                "degraded_reason": token.upper(),
            }
        )
        assert parsed is not None
        assert parsed.degraded_reason == token
        wire = parsed.to_dict()
        assert wire["degraded_reason"] == token
        payload = SttSpeakerIsolationPayload(**wire)
        assert payload.degraded_reason == token

    # Exact 64-char boundary token is accepted; 65-char and malformed tokens are cleared.
    exact_64 = "a" * 64
    res_64 = SpeakerIsolationResult.from_mapping(
        {
            "applied": False,
            "mode": "voiceprint",
            "outcome": DEGRADED_PASSTHROUGH_OUTCOME,
            "degraded": True,
            "degraded_reason": exact_64,
        }
    )
    assert res_64 is not None and res_64.degraded_reason == exact_64

    for bad_reason in (
        "",
        " " * 4,
        "a" * 65,
        "verifier unavailable",
        "verifier-unavailable",
        "verifier.unavailable",
        "verifier_unavailable\n",
        "verifier_unavailable!",
        " reason",
        123,
        True,
        ["verifier_unavailable"],
    ):
        parsed = SpeakerIsolationResult.from_mapping(
            {
                "applied": False,
                "mode": "voiceprint",
                "outcome": DEGRADED_PASSTHROUGH_OUTCOME,
                "degraded": True,
                "degraded_reason": bad_reason,
            }
        )
        assert parsed is not None
        assert parsed.degraded_reason is None
        assert "degraded_reason" not in parsed.to_dict()

    # Cleared whenever degraded=False (both from_mapping AND direct construction).
    non_degraded_map = SpeakerIsolationResult.from_mapping(
        _verified_isolation(degraded=False, degraded_reason="verifier_unavailable")
    )
    assert non_degraded_map is not None
    assert non_degraded_map.degraded is False
    assert non_degraded_map.degraded_reason is None
    assert "degraded_reason" not in non_degraded_map.to_dict()

    non_degraded_direct = SpeakerIsolationResult(
        applied=True,
        mode="voiceprint",
        outcome="matched",
        degraded=False,
        degraded_reason="verifier_unavailable",
    )
    assert non_degraded_direct.degraded_reason is None
    assert "degraded_reason" not in non_degraded_direct.to_dict()
    assert SttSpeakerIsolationPayload(**non_degraded_direct.to_dict()).degraded_reason is None


@pytest.mark.parametrize(
    ("code", "status_code", "expected"),
    [
        (CODE_PERSONAL_AUTH_REQUIRED, 403, "personal_auth_required"),
        (CODE_PERSONAL_AUTH_REQUIRED, 400, "personal_auth_required"),
        (CODE_SPEAKER_ISOLATION_UNSUPPORTED_PROVIDER, 400, "unsupported_provider"),
        (CODE_SPEAKER_ISOLATION_UNSUPPORTED_MODEL, 400, "unsupported_provider"),
        (CODE_VOICE_PROFILE_NOT_FOUND, 404, "profile_not_found"),
        (CODE_VOICE_PROFILE_RECALIBRATION_REQUIRED, 409, "profile_recalibration_required"),
        (CODE_CONSENT_REQUIRED, 403, "consent_required"),
        (CODE_CONSENT_VERSION_STALE, 403, "consent_required"),
        (CODE_ISOLATION_UNAVAILABLE, 503, "verifier_unavailable"),
        (CODE_AUDIO_DURATION_EXCEEDED, 400, "audio_duration_exceeded"),
        (CODE_ENROLLMENT_AUDIO_INVALID, 400, "audio_decode_failed"),
        # Terminal / non-eligible failures MUST return None (never fall back).
        (CODE_ISOLATION_UNACKNOWLEDGED, 502, None),
        (CODE_ISOLATION_UNACKNOWLEDGED, 503, None),
        (CODE_ISOLATION_UNACKNOWLEDGED, 200, None),
        (CODE_ISOLATION_UNAVAILABLE, 402, None),
        (CODE_ISOLATION_UNAVAILABLE, 413, None),
        (CODE_ISOLATION_UNAVAILABLE, 429, None),
        (CODE_ISOLATION_UNAVAILABLE, 200, None),
        (CODE_ISOLATION_UNAVAILABLE, 302, None),
        (CODE_ISOLATION_UNAVAILABLE, 307, None),
        ("bad_request", 400, None),
        ("rate_limited", 429, None),
        ("stt_quota", 402, None),
        ("unknown_error_code", 503, None),
        ("", 503, None),
    ],
)
def test_degraded_reason_for_voiceprint_error_classification(
    code: str, status_code: int, expected: str | None
) -> None:
    got = degraded_reason_for_voiceprint_error(code, status_code)
    assert got == expected
    if expected is not None:
        assert expected in DEGRADED_REASONS


@pytest.mark.parametrize(
    ("status_code", "body", "expected"),
    [
        # Explicit pre-STT Voice Lock error codes map cleanly.
        (503, '{"error_code": "isolation_unavailable"}', "verifier_unavailable"),
        (404, '{"error_code": "voice_profile_not_found"}', "profile_not_found"),
        (
            409,
            '{"error_code": "voice_profile_recalibration_required"}',
            "profile_recalibration_required",
        ),
        (403, '{"error_code": "consent_required"}', "consent_required"),
        (403, '{"error_code": "personal_auth_required"}', "personal_auth_required"),
        (400, '{"error_code": "audio_duration_exceeded"}', "audio_duration_exceeded"),
        # S-2: bare/HTML 503 and bodyless 401/403/404/409 without an explicit
        # allowlisted Voice Lock error_code MUST NOT trigger re-upload.
        (503, "<html><body>503 Service Unavailable</body></html>", None),
        (503, "{}", None),
        (503, "", None),
        (503, None, None),
        (401, "{}", None),
        (401, "", None),
        (401, None, None),
        (403, "{}", None),
        (403, "", None),
        (403, None, None),
        (404, "{}", None),
        (404, "", None),
        (404, None, None),
        (409, "{}", None),
        (409, "", None),
        (409, None, None),
        # S-2: vendor credit/quota markers on 401/403 MUST NOT trigger re-upload
        # even if a body also carries an allowlisted error_code.
        (
            401,
            '{"detail":{"status":"quota_exceeded","message":"Insufficient quota"}}',
            None,
        ),
        (
            403,
            '{"error_code":"personal_auth_required","error":"quota_exceeded"}',
            None,
        ),
        (
            401,
            '{"error_code":"personal_auth_required","message":"Your credit balance is too low"}',
            None,
        ),
        # S-2: 3xx redirects MUST NOT trigger re-upload even with an error_code.
        (301, '{"error_code": "isolation_unavailable"}', None),
        (302, '{"error_code": "personal_auth_required"}', None),
        (307, '{"error_code": "isolation_unavailable"}', None),
        (308, '{"error_code": "voice_profile_not_found"}', None),
        # S-3: transport errors (status_code=None) and generic 5xx/400/402/413/429 never fall back.
        (None, '{"error_code": "isolation_unavailable"}', None),
        (None, "", None),
        (500, "{}", None),
        (502, "{}", None),
        (504, "{}", None),
        (400, "{}", None),
        (402, '{"error_code": "isolation_unavailable"}', None),
        (413, '{"error_code": "audio_duration_exceeded"}', None),
        (429, '{"error_code": "isolation_unavailable"}', None),
        (429, "{}", None),
        (502, '{"error_code": "isolation_unacknowledged"}', None),
    ],
)
def test_degraded_reason_for_voiceprint_api_error_classification(
    status_code: int | None, body: str | None, expected: str | None
) -> None:
    exc = APIError("upstream", status_code=status_code, body=body)
    assert degraded_reason_for_voiceprint_api_error(exc) == expected


@pytest.mark.asyncio
async def test_s2_mixed_cluster_degraded_passthrough_clears_raw_text_in_cascade_and_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2: ``raw_text`` is cleared whenever ``applied`` OR ``background_words_filtered > 0``."""
    from local_operator.clients import stt as stt_backends
    from local_operator.providers import radient_credentials

    audio = tmp_path / "clip.wav"
    audio.write_bytes(_WAV_BYTES)
    store = FakeStore({}, oauth_access=_personal_oauth())

    def mixed_cluster_response(self, *args, **kwargs):
        return RadientTranscriptionResponseData.model_validate(
            {
                "text": "Keep this text.",
                "raw_text": "Uh keep this text bystander leak.",
                "provider": "elevenlabs",
                "status": "completed",
                "speaker_isolation": {
                    "applied": False,
                    "mode": "voiceprint",
                    "outcome": DEGRADED_PASSTHROUGH_OUTCOME,
                    "degraded": True,
                    "degraded_reason": "low_confidence_short_audio",
                    "background_words_filtered": 4,
                },
            }
        )

    monkeypatch.setattr(RadientClient, "create_transcription", mixed_cluster_response)
    vl = VoiceLockConfig(mode="voiceprint", fail_mode="degraded_passthrough")

    # 1. cascade._run_radient_rung via transcribe_audio.
    cascade_outcome = await cascade.transcribe_audio(
        audio,
        config_dir=tmp_path,
        store=cast(AuthStore, store),
        voice_lock=vl,
        attended_composer=True,
    )
    assert cascade_outcome.text == "Keep this text."
    assert cascade_outcome.raw_text is None
    assert cascade_outcome.raw_unavailable == RAW_UNAVAILABLE_VOICE_LOCK_FILTERED
    assert cascade_outcome.speaker_isolation is not None
    assert cascade_outcome.speaker_isolation.applied is False
    assert cascade_outcome.speaker_isolation.degraded is True
    assert cascade_outcome.speaker_isolation.degraded_reason == "low_confidence_short_audio"
    assert cascade_outcome.speaker_isolation.background_words_filtered == 4

    # 2. clients/stt.py::_transcribe_radient_sync via transcribe_with_backend.
    async def fake_oauth(*args, **kwargs):
        return _personal_oauth()

    monkeypatch.setattr(radient_credentials, "resolve_radient_oauth_access", fake_oauth)
    client_outcome = await stt_backends.transcribe_with_backend(
        "provider_stt_radient",
        _WAV_BYTES,
        "audio/wav",
        config_root=tmp_path,
        store=cast(AuthStore, store),
        voice_lock=vl,
        attended_composer=True,
    )
    assert client_outcome.text == "Keep this text."
    assert client_outcome.raw_text is None
    assert client_outcome.raw_unavailable == RAW_UNAVAILABLE_VOICE_LOCK_FILTERED
    assert client_outcome.speaker_isolation is not None
    assert client_outcome.speaker_isolation.degraded_reason == "low_confidence_short_audio"
    assert client_outcome.speaker_isolation.background_words_filtered == 4

    # 3. cascade._run_elevenlabs_rung also clears raw_text when background_words_filtered > 0.
    class _FakeElevenLabsClient:
        def __init__(self, api_key: str) -> None:
            pass

        async def transcribe(self, audio_bytes: bytes, **kwargs: Any) -> Any:
            return SimpleNamespace(
                text="Filtered text",
                raw_text="Filtered text plus bystander",
                raw_unavailable="",
                model="scribe_v3",
                language="eng",
                language_probability=0.99,
                cleanup="none",
                speaker_isolation=SpeakerIsolationResult(
                    applied=False,
                    mode="first_speaker",
                    outcome=DEGRADED_PASSTHROUGH_OUTCOME,
                    degraded=True,
                    degraded_reason="no_speaker_spans",
                    background_words_filtered=2,
                ),
            )

    monkeypatch.setattr(cascade, "ElevenLabsSttClient", _FakeElevenLabsClient)
    el_store = FakeStore({"elevenlabs": "el-key"})
    el_rung = await cascade._run_elevenlabs_rung(
        _WAV_BYTES,
        mime="audio/wav",
        store=cast(AuthStore, el_store),
        session_id=None,
        language="en",
        prompt=None,
        cleanup="off",
        timeout_s=10.0,
        voice_lock=VoiceLockConfig(mode="first_speaker"),
    )
    assert el_rung.text == "Filtered text"
    assert el_rung.raw_text is None
    assert el_rung.raw_unavailable == RAW_UNAVAILABLE_VOICE_LOCK_FILTERED


@pytest.mark.asyncio
async def test_server_stt_serializes_server_degraded_reason_in_payload(
    test_app_client, store_override, fake_hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``POST /v1/stt/transcriptions`` preserves ``speaker_isolation.degraded_reason``."""
    from local_operator.env import EnvConfig

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")

    def hub_responder(req: dict[str, Any]) -> tuple[int, Any]:
        return (
            200,
            {
                "msg": "ok",
                "result": {
                    "text": "Short clip transcript.",
                    "raw_text": "Should be cleared due to filtered bystander",
                    "provider": "elevenlabs",
                    "status": "completed",
                    "duration": 1.2,
                    "model": "scribe_v3",
                    "speaker_isolation": {
                        "applied": False,
                        "mode": "voiceprint",
                        "outcome": DEGRADED_PASSTHROUGH_OUTCOME,
                        "degraded": True,
                        "degraded_reason": "insufficient_audio",
                        "background_words_filtered": 3,
                    },
                },
            },
        )

    hub = fake_hub(hub_responder)
    monkeypatch.setenv("RADIENT_API_BASE_URL", hub.base_url)
    app.state.env_config = EnvConfig(radient_api_base_url=hub.base_url)
    store_override(FakeStore({}, oauth_access=_personal_oauth()))

    resp = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "true", "speaker_isolation": "voiceprint"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()["result"]
    assert body["text"] == "Short clip transcript."
    assert body["raw_text"] is None
    assert body["raw_unavailable"] == RAW_UNAVAILABLE_VOICE_LOCK_FILTERED
    assert body["speaker_isolation"]["degraded"] is True
    assert body["speaker_isolation"]["outcome"] == DEGRADED_PASSTHROUGH_OUTCOME
    assert body["speaker_isolation"]["degraded_reason"] == "insufficient_audio"


@pytest.mark.asyncio
async def test_s4_unassigned_words_dropped_strips_raw_text_in_cascade_clients_and_adopt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-4: ``unassigned_words_dropped > 0`` strips ``raw_text`` across cascade and clients."""
    from local_operator.clients import stt as stt_backends
    from local_operator.providers import radient_credentials

    audio = tmp_path / "clip.wav"
    audio.write_bytes(_WAV_BYTES)
    store = FakeStore({}, oauth_access=_personal_oauth())

    def unassigned_dropped_response(self, *args, **kwargs):
        return RadientTranscriptionResponseData.model_validate(
            {
                "text": "Assigned words only.",
                "raw_text": "Assigned words plus unassigned leak.",
                "provider": "elevenlabs",
                "status": "completed",
                "speaker_isolation": {
                    "applied": False,
                    "mode": "voiceprint",
                    "outcome": DEGRADED_PASSTHROUGH_OUTCOME,
                    "degraded": True,
                    "degraded_reason": "low_confidence_short_audio",
                    "background_words_filtered": 0,
                    "unassigned_words_dropped": 2,
                },
            }
        )

    monkeypatch.setattr(RadientClient, "create_transcription", unassigned_dropped_response)
    vl = VoiceLockConfig(mode="voiceprint", fail_mode="degraded_passthrough")

    # 1. cascade._run_radient_rung via transcribe_audio.
    cascade_outcome = await cascade.transcribe_audio(
        audio,
        config_dir=tmp_path,
        store=cast(AuthStore, store),
        voice_lock=vl,
        attended_composer=True,
    )
    assert cascade_outcome.raw_text is None
    assert cascade_outcome.raw_unavailable == RAW_UNAVAILABLE_VOICE_LOCK_FILTERED

    # 2. clients/stt.py::_transcribe_radient_sync via transcribe_with_backend.
    async def fake_oauth(*args, **kwargs):
        return _personal_oauth()

    monkeypatch.setattr(radient_credentials, "resolve_radient_oauth_access", fake_oauth)
    client_outcome = await stt_backends.transcribe_with_backend(
        "provider_stt_radient",
        _WAV_BYTES,
        "audio/wav",
        config_root=tmp_path,
        store=cast(AuthStore, store),
        voice_lock=vl,
        attended_composer=True,
    )
    assert client_outcome.raw_text is None
    assert client_outcome.raw_unavailable == RAW_UNAVAILABLE_VOICE_LOCK_FILTERED

    # 3. clients/stt.py::_adopt_outcome strips raw_text when unassigned_words_dropped > 0.
    adopted = stt_backends._adopt_outcome(
        SimpleNamespace(
            text="Assigned words only.",
            provider="elevenlabs",
            model="scribe_v3",
            path="provider_stt_elevenlabs",
            raw_text="Unassigned raw text leak.",
            raw_unavailable="",
            language="eng",
            cleanup="none",
            removed=(),
            speaker_isolation={
                "applied": False,
                "mode": "first_speaker",
                "outcome": DEGRADED_PASSTHROUGH_OUTCOME,
                "degraded": True,
                "background_words_filtered": 0,
                "unassigned_words_dropped": 3,
            },
        ),
        "provider_stt_elevenlabs",
    )
    assert adopted.raw_text is None
    assert adopted.raw_unavailable == RAW_UNAVAILABLE_VOICE_LOCK_FILTERED


@pytest.mark.asyncio
async def test_s5_empty_fallback_candidates_preserves_voiceprint_attempts_no_409_model_audio(
    test_app_client,
    store_override,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S-5: empty fallback candidates keep voiceprint attempts/code (no 409 model_audio)."""
    from local_operator.env import EnvConfig

    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    app.state.env_config = EnvConfig(radient_api_base_url="https://api.radienthq.com/v1")
    # Zero credentials stored -> voiceprint fails with personal_auth_required (403),
    # fallback candidate set is empty, and model_audio_capable is forced True to prove
    # the route STILL never opens the 409 model_audio sidecar door.
    store_override(FakeStore({}))
    monkeypatch.setattr(cascade, "_model_capable", lambda *args, **kwargs: True)

    resp = await test_app_client.post(
        "/v1/stt/transcriptions",
        files={"file": ("clip.wav", _WAV_BYTES, "audio/wav")},
        data={"composer": "true", "speaker_isolation": "voiceprint"},
    )
    assert resp.status_code == 403, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == CODE_PERSONAL_AUTH_REQUIRED
    assert "model_audio" not in detail


@pytest.mark.asyncio
async def test_desktop_fail_open_preserves_only_provider_pinning_both_directions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 1 MAJOR #2: desktop Voice Lock fail-open strictly preserves `only=` provider pinning."""
    audio = tmp_path / "clip.wav"
    audio.write_bytes(_WAV_BYTES)
    store = FakeStore(
        {"radient": "synthetic-radient", "elevenlabs": "synthetic-el"},
        oauth_access=_personal_oauth(),
    )
    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.canonical_radient_destination",
        lambda *args, **kwargs: True,
    )

    radient_calls: list[dict[str, Any]] = []
    el_calls: list[dict[str, Any]] = []
    radient_mode = {"fail_voiceprint": True, "fail_plain": False}
    el_mode = {"fail": False}

    def fake_radient(self: Any, **kwargs: Any) -> RadientTranscriptionResponseData:
        radient_calls.append(kwargs)
        if kwargs.get("speaker_isolation") == "voiceprint" and radient_mode["fail_voiceprint"]:
            raise APIError(
                "isolation unavailable",
                status_code=503,
                body='{"code":"isolation_unavailable"}',
            )
        if radient_mode["fail_plain"]:
            raise APIError("radient down", status_code=503, body='{"code":"upstream_error"}')
        return RadientTranscriptionResponseData(
            text="radient plain ok",
            provider="elevenlabs",
            status="completed",
        )

    async def fake_elevenlabs(*args: Any, **kwargs: Any) -> Any:
        el_calls.append(kwargs)
        if el_mode["fail"]:
            raise APIError("elevenlabs down", status_code=502, body='{"code":"upstream_error"}')
        return cascade._RungResult(text="elevenlabs plain ok", provider="elevenlabs")

    monkeypatch.setattr(RadientClient, "create_transcription", fake_radient)
    monkeypatch.setattr(cascade, "_run_elevenlabs_rung", fake_elevenlabs)
    vl = VoiceLockConfig(mode="voiceprint", fail_mode="degraded_passthrough")

    # 1a) only=PROVIDER_STT_ELEVENLABS succeeds on ElevenLabs and NEVER calls Radient.
    out_el = await cascade.transcribe_audio(
        audio,
        config_dir=tmp_path,
        store=cast(AuthStore, store),
        only=AudioPath.PROVIDER_STT_ELEVENLABS,
        voice_lock=vl,
        voice_lock_fail_open=True,
    )
    assert out_el.text == "elevenlabs plain ok"
    assert out_el.path == AudioPath.PROVIDER_STT_ELEVENLABS
    assert len(el_calls) == 1
    assert len(radient_calls) == 0

    # 1b) only=PROVIDER_STT_ELEVENLABS failing STILL NEVER crosses into or bills Radient.
    el_calls.clear()
    el_mode["fail"] = True
    with pytest.raises(cascade.SttUnavailable) as exc_el:
        await cascade.transcribe_audio(
            audio,
            config_dir=tmp_path,
            store=cast(AuthStore, store),
            only=AudioPath.PROVIDER_STT_ELEVENLABS,
            voice_lock=vl,
            voice_lock_fail_open=True,
        )
    assert exc_el.value.fallback_exhausted is True
    assert len(el_calls) == 1
    assert len(radient_calls) == 0
    el_mode["fail"] = False

    # 2a) only=PROVIDER_STT_RADIENT fails over from Voice Lock to Radient unfiltered STT,
    #     and NEVER calls ElevenLabs.
    el_calls.clear()
    radient_calls.clear()
    out_rad = await cascade.transcribe_audio(
        audio,
        config_dir=tmp_path,
        store=cast(AuthStore, store),
        only=AudioPath.PROVIDER_STT_RADIENT,
        voice_lock=vl,
        voice_lock_fail_open=True,
    )
    assert out_rad.text == "radient plain ok"
    assert out_rad.path == AudioPath.PROVIDER_STT_RADIENT
    assert len(radient_calls) == 2
    assert radient_calls[0].get("speaker_isolation") == "voiceprint"
    assert "speaker_isolation" not in radient_calls[1]
    assert len(el_calls) == 0

    # 2b) only=PROVIDER_STT_RADIENT failing on both Voice Lock and plain Radient STILL
    #     NEVER crosses into or bills ElevenLabs!
    radient_calls.clear()
    radient_mode["fail_plain"] = True
    with pytest.raises(cascade.SttUnavailable) as exc_rad:
        await cascade.transcribe_audio(
            audio,
            config_dir=tmp_path,
            store=cast(AuthStore, store),
            only=AudioPath.PROVIDER_STT_RADIENT,
            voice_lock=vl,
            voice_lock_fail_open=True,
        )
    assert exc_rad.value.fallback_exhausted is True
    assert len(radient_calls) == 2
    assert len(el_calls) == 0
