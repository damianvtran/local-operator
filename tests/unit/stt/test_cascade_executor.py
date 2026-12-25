"""Executor fall-forward, budgets, and the all-failed report."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional, cast

import pytest
from pydantic import SecretStr

from local_operator.clients._http import APIError
from local_operator.clients.radient import RadientTranscriptionResponseData
from local_operator.providers.auth_store import AuthStore
from local_operator.stt import AudioPath, SttAttempt, cascade

#: A file whose header verifies as wav AND whose suffix says wav, so the
#: sniff-first mime derivation and the suffix fallback agree by default.
_WAV_BYTES = b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x00" * 32


class FakeStore:
    def __init__(self, keys: Optional[dict[str, str]] = None):
        self.keys = dict(keys or {})
        self.raises = False
        self.probe_calls: list[tuple[str, Optional[str]]] = []

    async def get_api_key(self, provider, session_id=None, *, read_only=False, **kwargs):
        return self.keys.get(provider)

    async def has_persisted_credential(self, provider, session_id=None):
        """The probe seam: a fake's keys ARE its persisted rows."""
        self.probe_calls.append((provider, session_id))
        if self.raises:
            raise RuntimeError("store unavailable")
        return bool(self.keys.get(provider))

    async def get_persisted_api_key(self, provider, session_id=None, *, kinds=None):
        """Rung 3's probe AND call-time seam: the key, from persisted rows only."""
        self.probe_calls.append((provider, session_id))
        if self.raises:
            raise RuntimeError("store unavailable")
        return self.keys.get(provider)


class FakeRadientClient:
    """Drop-in for ``RadientClient`` as the rung runner uses it (sync client)."""

    def __init__(self, behavior: dict[str, Any], api_key: Any = None, base_url: Any = None):
        self.behavior = behavior
        self.api_key = str(api_key) if api_key is not None else None
        self.base_url = base_url
        self.calls: list[dict[str, Any]] = []

    def create_transcription(self, **kwargs):
        self.calls.append(kwargs)
        error = self.behavior.get("error")
        if error is not None:
            raise error
        return self.behavior.get("result") or RadientTranscriptionResponseData(
            text=self.behavior.get("text", "radient text"),
            provider="elevenlabs",
            status="completed",
        )


class FakeWireClient:
    """The shared ``transcribe`` contract of the ElevenLabs/OpenAI clients."""

    def __init__(self, kind: str, behavior: dict[str, Any], api_key: Any = None):
        self.kind = kind
        self.behavior = behavior
        self.api_key = str(api_key) if api_key is not None else None
        self.calls: list[dict[str, Any]] = []
        self.cancelled = False

    async def transcribe(
        self,
        audio,
        *,
        mime,
        model=None,
        language=None,
        prompt=None,
        no_verbatim=None,
        tag_audio_events=None,
        timeout_s=60.0,
    ):
        self.calls.append(
            {
                "audio": audio,
                "mime": mime,
                "model": model,
                "language": language,
                "prompt": prompt,
                "no_verbatim": no_verbatim,
                "tag_audio_events": tag_audio_events,
                "timeout_s": timeout_s,
            }
        )
        delay = self.behavior.get("delay", 0.0)
        if delay:
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        error = self.behavior.get("error")
        if error is not None:
            raise error
        text = self.behavior.get("text", f"{self.kind} text")
        return type(
            "Result",
            (),
            {
                "text": text,
                "model": model or "some-model",
                "provider": self.kind,
                "raw_text": None if no_verbatim else text,
                "raw_unavailable": "provider_no_verbatim" if no_verbatim else "",
                "language": "eng" if self.kind == "elevenlabs" else None,
                "language_probability": 0.99 if self.kind == "elevenlabs" else None,
                "cleanup": "elevenlabs.no_verbatim" if no_verbatim else "none",
            },
        )()


class Rig:
    def __init__(self, tmp_path, monkeypatch):
        self.audio_path = tmp_path / "take.wav"
        self.audio_path.write_bytes(_WAV_BYTES)
        self.behaviors: dict[str, dict[str, Any]] = {
            "radient": {},
            "elevenlabs": {},
            "openai": {},
        }
        self.clients: list[Any] = []
        self.radient_credential = {"value": SecretStr("radient-key")}

        async def fake_resolver(_config_dir, _base_url, *, store=None):
            return self.radient_credential["value"]

        monkeypatch.setattr(cascade, "resolve_radient_credential", fake_resolver)

        async def fake_probe(_config_dir, _base_url, *, store):
            return bool(self.radient_credential["value"].get_secret_value())

        monkeypatch.setattr(cascade, "has_persisted_radient_credential", fake_probe)

        rig = self

        def radient_factory(api_key=None, base_url=None):
            client = FakeRadientClient(rig.behaviors["radient"], api_key, base_url)
            rig.clients.append(client)
            return client

        def wire_factory(kind: str):
            def make(api_key=None, **kwargs):
                client = FakeWireClient(kind, rig.behaviors[kind], api_key)
                rig.clients.append(client)
                return client

            return make

        monkeypatch.setattr(cascade, "RadientClient", radient_factory)
        monkeypatch.setattr(cascade, "ElevenLabsSttClient", wire_factory("elevenlabs"))
        monkeypatch.setattr(cascade, "OpenAiSttClient", wire_factory("openai"))

    def client(self, kind: str):
        return next(client for client in self.clients if getattr(client, "kind", "radient") == kind)

    def run(self, store_keys=None, **kwargs):
        return cascade.transcribe_audio(
            self.audio_path,
            config_dir=self.audio_path.parent,
            base_url="https://api.radienthq.com/v1",
            store=cast("AuthStore", FakeStore(store_keys)),
            **kwargs,
        )


@pytest.fixture
def rig(tmp_path, monkeypatch) -> Rig:
    return Rig(tmp_path, monkeypatch)


@pytest.mark.asyncio
async def test_radient_success_stops_the_walk(rig) -> None:
    outcome = await rig.run()  # only the Radient credential is present
    assert outcome.path == AudioPath.PROVIDER_STT_RADIENT
    assert outcome.text == "radient text"
    assert [attempt.outcome for attempt in outcome.attempts] == ["ok"]
    assert rig.clients == [rig.client("radient")]  # no BYO client was built
    kwargs = rig.client("radient").calls[0]
    assert kwargs["file_path"] == str(rig.audio_path)
    assert kwargs["model"] is None and kwargs["provider"] is None


@pytest.mark.asyncio
async def test_radient_402_falls_forward_to_elevenlabs(rig) -> None:
    rig.behaviors["radient"]["error"] = APIError("up", status_code=402, body="out of credits")
    outcome = await rig.run({"elevenlabs": "el-key"})
    assert outcome.text == "elevenlabs text"
    assert outcome.path == AudioPath.PROVIDER_STT_ELEVENLABS
    assert [attempt.path for attempt in outcome.attempts] == [
        AudioPath.PROVIDER_STT_RADIENT,
        AudioPath.PROVIDER_STT_ELEVENLABS,
    ]
    assert [attempt.outcome for attempt in outcome.attempts] == ["failed", "ok"]
    assert "credit balance" in outcome.attempts[0].detail
    wire = rig.client("elevenlabs")
    assert wire.calls[0]["audio"] == _WAV_BYTES
    assert wire.calls[0]["mime"] == "audio/wav"


@pytest.mark.asyncio
async def test_all_rungs_fail_prefers_the_payment_refusal(rig) -> None:
    rig.behaviors["radient"]["error"] = APIError("up", status_code=402, body="out of credits")
    rig.behaviors["elevenlabs"]["error"] = APIError("up", status_code=401)
    rig.behaviors["openai"]["error"] = APIError("up", status_code=500)

    with pytest.raises(cascade.SttUnavailable) as caught:
        await rig.run({"elevenlabs": "el-key", "openai-key": "oai-key"})

    exc = caught.value
    assert [attempt.outcome for attempt in exc.attempts] == ["failed", "failed", "failed"]
    assert exc.error is rig.behaviors["radient"]["error"]
    assert exc.status_code == 402
    assert "credit balance" in (exc.detail or "")


@pytest.mark.asyncio
async def test_all_rungs_fail_reports_the_last_failure_without_a_payment_refusal(rig) -> None:
    rig.behaviors["radient"]["error"] = APIError("up", status_code=500)
    rig.behaviors["elevenlabs"]["error"] = APIError("up", status_code=401)

    with pytest.raises(cascade.SttUnavailable) as caught:
        await rig.run({"elevenlabs": "el-key"})

    exc = caught.value
    assert exc.error is rig.behaviors["elevenlabs"]["error"]
    assert exc.status_code == 502
    assert "ElevenLabs" in (exc.detail or "")


@pytest.mark.asyncio
async def test_no_rungs_available_raises_with_no_attempts(rig) -> None:
    rig.radient_credential["value"] = SecretStr("")
    with pytest.raises(cascade.SttUnavailable) as caught:
        await rig.run()

    exc = caught.value
    assert exc.attempts == ()
    assert exc.resolution.path == AudioPath.NONE
    assert exc.status_code is None and exc.error is None
    assert "No transcription provider is available" in str(exc)


@pytest.mark.asyncio
async def test_an_attempt_timeout_falls_forward(rig, monkeypatch) -> None:
    monkeypatch.setattr(cascade, "STT_ATTEMPT_TIMEOUT_S", 0.05)
    rig.radient_credential["value"] = SecretStr("")
    rig.behaviors["elevenlabs"]["delay"] = 5.0
    rig.behaviors["openai"]["text"] = "openai beats the stall"

    outcome = await rig.run({"elevenlabs": "el-key", "openai-key": "oai-key"})
    assert outcome.path == AudioPath.PROVIDER_STT_OPENAI
    assert outcome.text == "openai beats the stall"
    assert outcome.attempts[0].outcome == "failed"
    assert "did not respond within" in outcome.attempts[0].detail


@pytest.mark.asyncio
async def test_a_timeout_of_the_only_rung_classifies_as_a_transport_failure(
    rig, monkeypatch
) -> None:
    monkeypatch.setattr(cascade, "STT_ATTEMPT_TIMEOUT_S", 0.05)
    rig.radient_credential["value"] = SecretStr("")
    rig.behaviors["elevenlabs"]["delay"] = 5.0

    with pytest.raises(cascade.SttUnavailable) as caught:
        await rig.run({"elevenlabs": "el-key"})

    exc = caught.value
    assert exc.status_code == 502
    assert exc.error is not None and exc.error.status_code is None
    assert "did not respond within" in (exc.detail or "")


@pytest.mark.asyncio
async def test_the_overall_budget_skips_what_it_cannot_fund(rig, monkeypatch) -> None:
    monkeypatch.setattr(cascade, "STT_ATTEMPT_TIMEOUT_S", 5.0)
    monkeypatch.setattr(cascade, "STT_OVERALL_TIMEOUT_S", 0.05)
    rig.radient_credential["value"] = SecretStr("")
    rig.behaviors["elevenlabs"]["delay"] = 5.0

    with pytest.raises(cascade.SttUnavailable) as caught:
        await rig.run({"elevenlabs": "el-key", "openai-key": "oai-key"})

    attempts = caught.value.attempts
    assert [attempt.outcome for attempt in attempts] == ["failed", "skipped"]
    assert attempts[1].path == AudioPath.PROVIDER_STT_OPENAI
    assert "budget was spent" in attempts[1].detail


@pytest.mark.asyncio
async def test_an_outer_deadline_cancels_the_in_flight_pinned_rung(rig, monkeypatch) -> None:
    """The route's utterance budget cancels INSIDE the cascade, not around it.

    ``STT_ATTEMPT_TIMEOUT_S`` (60 s) and ``STT_OVERALL_TIMEOUT_S`` (120 s) both
    outlive the Electron client's 15 s abort, so the route-level deadline has to
    reach the running rung attempt: a cancelled STT must not leave the upstream
    call running as an orphan after the route has answered.
    """
    monkeypatch.setattr(cascade, "STT_ATTEMPT_TIMEOUT_S", 60.0)
    rig.radient_credential["value"] = SecretStr("")
    rig.behaviors["elevenlabs"]["delay"] = 5.0

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await rig.run({"elevenlabs": "el-key"}, only=AudioPath.PROVIDER_STT_ELEVENLABS)

    assert rig.client("elevenlabs").cancelled is True


@pytest.mark.asyncio
async def test_language_and_prompt_are_forwarded_to_the_rungs(rig) -> None:
    outcome = await rig.run(language="en", prompt="names please")
    assert outcome.path == AudioPath.PROVIDER_STT_RADIENT
    kwargs = rig.client("radient").calls[0]
    assert kwargs["language"] == "en"
    assert kwargs["prompt"] == "names please"
    assert kwargs["response_format"] == "json"
    assert kwargs["temperature"] == 0.0


@pytest.mark.asyncio
async def test_language_and_prompt_reach_the_byo_clients(rig) -> None:
    rig.behaviors["radient"]["error"] = APIError("up", status_code=500)
    await rig.run({"elevenlabs": "el-key"}, language="en", prompt="names please")
    call = rig.client("elevenlabs").calls[0]
    assert call["language"] == "en"
    assert call["prompt"] == "names please"


@pytest.mark.asyncio
async def test_elevenlabs_auto_sends_native_cleanup_and_carries_provenance(rig) -> None:
    """The default mode uses the provider switch and says so on the outcome."""
    rig.behaviors["radient"]["error"] = APIError("up", status_code=500)

    outcome = await rig.run({"elevenlabs": "el-key"})

    call = rig.client("elevenlabs").calls[0]
    assert call["no_verbatim"] is True
    assert call["tag_audio_events"] is False
    assert outcome.text == "elevenlabs text"
    assert outcome.cleanup == "elevenlabs.no_verbatim"
    assert outcome.raw_text is None
    assert outcome.raw_unavailable == "provider_no_verbatim"
    assert outcome.language == "eng"
    assert outcome.removed == ()


@pytest.mark.asyncio
async def test_cleanup_off_sends_no_provider_fields_and_returns_raw(rig) -> None:
    """``off`` is the verbatim escape hatch: no switch, raw equals text."""
    rig.behaviors["radient"]["error"] = APIError("up", status_code=500)

    outcome = await rig.run({"elevenlabs": "el-key"}, cleanup="off")

    call = rig.client("elevenlabs").calls[0]
    assert call["no_verbatim"] is None
    assert call["tag_audio_events"] is None
    assert outcome.text == "elevenlabs text"
    assert outcome.raw_text == "elevenlabs text"
    assert outcome.raw_unavailable == ""
    assert outcome.cleanup == "none"


@pytest.mark.asyncio
async def test_an_unknown_cleanup_mode_is_refused_before_any_call(rig) -> None:
    with pytest.raises(ValueError, match="Unknown transcription cleanup mode"):
        await rig.run({"elevenlabs": "el-key"}, cleanup="bogus")

    assert rig.clients == []


@pytest.mark.asyncio
async def test_cleanup_provider_sends_native_fields_without_client_rules(rig) -> None:
    rig.behaviors["radient"]["error"] = APIError("up", status_code=500)

    outcome = await rig.run({"elevenlabs": "el-key"}, cleanup="provider")

    call = rig.client("elevenlabs").calls[0]
    assert call["no_verbatim"] is True
    assert call["tag_audio_events"] is False
    assert outcome.cleanup == "elevenlabs.no_verbatim"
    assert outcome.raw_text is None
    assert outcome.raw_unavailable == "provider_no_verbatim"


@pytest.mark.asyncio
async def test_cleanup_edit_is_refused_until_its_slice(rig) -> None:
    """The +30% experimental mode is not silently mapped to provider or off."""
    with pytest.raises(ValueError, match="not available yet"):
        await rig.run({"elevenlabs": "el-key"}, cleanup="edit")

    assert rig.clients == []


@pytest.mark.asyncio
async def test_the_sniffed_container_beats_the_suffix(rig) -> None:
    """Content over extension: the header is the stronger evidence."""
    mangled = rig.audio_path.with_suffix(".mp3")
    mangled.write_bytes(_WAV_BYTES)  # wav bytes behind an mp3 suffix
    rig.radient_credential["value"] = SecretStr("")

    outcome = await cascade.transcribe_audio(
        mangled,
        config_dir=rig.audio_path.parent,
        base_url="https://api.radienthq.com/v1",
        store=cast("AuthStore", FakeStore({"elevenlabs": "el-key"})),
    )
    assert outcome.path == AudioPath.PROVIDER_STT_ELEVENLABS
    assert rig.client("elevenlabs").calls[0]["mime"] == "audio/wav"


@pytest.mark.asyncio
async def test_an_unrecognised_header_falls_back_to_the_suffix(rig) -> None:
    mangled = rig.audio_path.with_suffix(".mp3")
    mangled.write_bytes(b"\x00\x01\x02\x03 not a container")
    rig.radient_credential["value"] = SecretStr("")

    outcome = await cascade.transcribe_audio(
        mangled,
        config_dir=rig.audio_path.parent,
        base_url="https://api.radienthq.com/v1",
        store=cast("AuthStore", FakeStore({"elevenlabs": "el-key"})),
    )
    assert outcome.path == AudioPath.PROVIDER_STT_ELEVENLABS
    assert rig.client("elevenlabs").calls[0]["mime"] == "audio/mpeg"


# ---------------------------------------------------------------------------
# The token executor (``transcribe_backend`` — the mobile bridge's dispatch)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_token_executor_runs_only_the_named_rung(rig) -> None:
    """The surface named ONE token; exactly that rung runs (no walk, no
    fall-forward). The other BYO key is stored and still stays cold, which is
    the whole point of a token-targeted executor — a call can never land on a
    path the phone did not advertise."""
    store = FakeStore({"elevenlabs": "el-key", "openai-key": "oa-key"})

    outcome = await cascade.transcribe_backend(
        "provider_stt_elevenlabs",
        _WAV_BYTES,
        "audio/wav",
        config_dir=rig.audio_path.parent,
        store=cast("AuthStore", store),
        language="en",
        prompt="hint",
    )

    assert outcome.text == "elevenlabs text"
    assert outcome.path == AudioPath.PROVIDER_STT_ELEVENLABS
    assert outcome.attempts == (SttAttempt(path=AudioPath.PROVIDER_STT_ELEVENLABS, outcome="ok"),)
    call = rig.client("elevenlabs").calls[0]
    assert call["audio"] == _WAV_BYTES
    assert call["mime"] == "audio/wav"
    assert call["language"] == "en"
    assert call["prompt"] == "hint"
    assert call["no_verbatim"] is True
    assert call["tag_audio_events"] is False
    assert outcome.cleanup == "elevenlabs.no_verbatim"
    assert outcome.raw_text is None
    assert outcome.raw_unavailable == "provider_no_verbatim"
    assert not any(getattr(client, "kind", "") == "openai" for client in rig.clients)


@pytest.mark.asyncio
async def test_the_token_executor_refuses_a_rung_without_a_credential(rig) -> None:
    """Availability is re-checked through the resolver the surface read: a
    missing key is :class:`SttUnavailable` (the bridge's 503 class) with the
    rung's own sentence and the report attached — not a provider 401."""
    with pytest.raises(cascade.SttUnavailable) as caught:
        await cascade.transcribe_backend(
            "provider_stt_elevenlabs",
            _WAV_BYTES,
            "audio/wav",
            config_dir=rig.audio_path.parent,
            store=cast("AuthStore", FakeStore({})),
        )
    assert "No ElevenLabs API key is stored" in str(caught.value)
    assert caught.value.resolution is not None
    assert rig.clients == [], "the refusal must not spend a provider call"


@pytest.mark.asyncio
async def test_the_token_executor_refuses_a_token_it_cannot_run(rig) -> None:
    """A token outside the byte-runners (the Radient leg belongs to the
    bridge's own adapter) or outside the vocabulary at all is refused with
    the report attached — never silently run as something else."""
    for backend in ("provider_stt_radient", "provider_stt_deepgram"):
        with pytest.raises(cascade.SttUnavailable) as caught:
            await cascade.transcribe_backend(
                backend,
                _WAV_BYTES,
                "audio/wav",
                config_dir=rig.audio_path.parent,
                store=cast("AuthStore", FakeStore({"elevenlabs": "el-key"})),
            )
        assert "cannot run" in str(caught.value)
        assert caught.value.resolution is not None


@pytest.mark.asyncio
async def test_the_token_executor_bounds_a_hung_rung_as_a_transport_failure(
    rig, monkeypatch
) -> None:
    """The walk's timeout convention: no upstream status was reached, so the
    failure reads as transport (the phone classifier's 502), never a 401."""
    monkeypatch.setattr(cascade, "STT_ATTEMPT_TIMEOUT_S", 0.05)
    rig.behaviors["openai"] = {"delay": 5}

    with pytest.raises(APIError) as caught:
        await cascade.transcribe_backend(
            "provider_stt_openai",
            _WAV_BYTES,
            "audio/wav",
            config_dir=rig.audio_path.parent,
            store=cast("AuthStore", FakeStore({"openai-key": "oa-key"})),
        )
    assert caught.value.status_code is None
    assert "did not respond within" in str(caught.value)


class _RadientResult:
    """A Radient result carrying the extra language fields through ``model_dump``."""

    def __init__(self, text: str, language: str, probability: float):
        self.text = text
        self.provider = "radient"
        self._language = language
        self._probability = probability

    def model_dump(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "provider": self.provider,
            "language": self._language,
            "language_probability": self._probability,
        }


@pytest.mark.asyncio
async def test_auto_cleans_radient_fillers(rig) -> None:
    rig.behaviors["radient"]["text"] = "Uh, so I think we should ship."

    outcome = await rig.run(language="en")

    assert outcome.text == "So I think we should ship."
    assert outcome.raw_text == "Uh, so I think we should ship."
    assert outcome.cleanup == "client.rules.v2"
    assert [(span.kind, span.token) for span in outcome.removed] == [("filler", "Uh")]


@pytest.mark.asyncio
async def test_auto_without_a_language_removes_cues_only(rig) -> None:
    rig.behaviors["radient"]["text"] = "[lip smack] Uh, hello."

    outcome = await rig.run()

    assert outcome.text == "Uh, hello."
    assert [span.kind for span in outcome.removed] == ["cue"]


@pytest.mark.asyncio
async def test_a_caller_language_hint_is_normalised_for_radient_and_the_rules(rig) -> None:
    rig.behaviors["radient"]["text"] = "Uh, hello."

    outcome = await rig.run(language="en-US")

    assert rig.client("radient").calls[0]["language"] == "en"
    assert outcome.text == "Hello."
    assert outcome.cleanup == "client.rules.v2"


@pytest.mark.asyncio
async def test_a_detected_language_below_threshold_does_not_clean_fillers(rig) -> None:
    rig.behaviors["radient"]["result"] = _RadientResult("Uh, hello.", "eng", 0.4)

    outcome = await rig.run()

    assert outcome.text == "Uh, hello."
    assert outcome.removed == ()


@pytest.mark.asyncio
async def test_a_confident_detected_language_cleans_fillers(rig) -> None:
    rig.behaviors["radient"]["result"] = _RadientResult("Uh, hello.", "eng", 0.9)

    outcome = await rig.run()

    assert outcome.text == "Hello."
    assert outcome.cleanup == "client.rules.v2"


@pytest.mark.asyncio
async def test_provider_mode_leaves_radient_verbatim(rig) -> None:
    rig.behaviors["radient"]["text"] = "Uh, hello."

    outcome = await rig.run(cleanup="provider")

    assert outcome.text == "Uh, hello."
    assert outcome.cleanup == "none"
    assert outcome.removed == ()


@pytest.mark.asyncio
async def test_client_mode_cleans_elevenlabs_without_the_provider_switch(rig) -> None:
    rig.behaviors["radient"]["error"] = APIError("up", status_code=500)
    rig.behaviors["elevenlabs"]["text"] = "Uh, so I think."

    outcome = await rig.run({"elevenlabs": "el-key"}, cleanup="client")

    call = rig.client("elevenlabs").calls[0]
    assert call["no_verbatim"] is False
    assert call["tag_audio_events"] is False
    assert outcome.text == "So I think."
    assert outcome.raw_text == "Uh, so I think."
    assert outcome.cleanup == "client.rules.v2"


@pytest.mark.asyncio
async def test_auto_on_elevenlabs_does_not_double_clean(rig) -> None:
    """The provider removes; our rules must not run on the already-clean text."""
    rig.behaviors["radient"]["error"] = APIError("up", status_code=500)
    rig.behaviors["elevenlabs"]["text"] = "Um, so I think."

    outcome = await rig.run({"elevenlabs": "el-key"})

    assert outcome.text == "Um, so I think."
    assert outcome.cleanup == "elevenlabs.no_verbatim"


@pytest.mark.asyncio
async def test_auto_on_openai_uses_client_rules(rig) -> None:
    rig.behaviors["radient"]["error"] = APIError("up", status_code=500)
    rig.behaviors["elevenlabs"]["error"] = APIError("up", status_code=401)
    rig.behaviors["openai"]["text"] = "Uh, hello."

    outcome = await rig.run({"openai-key": "oai-key"}, language="en")

    assert outcome.text == "Hello."
    assert outcome.raw_text == "Uh, hello."
    assert outcome.cleanup == "client.rules.v2"


@pytest.mark.asyncio
async def test_run_radient_rung_reuses_keep_alive_socket_with_fresh_auth_and_closes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_run_radient_rung`` pools ONE HTTP/1.1 keep-alive TCP socket across
    consecutive calls via ``RadientSttTransport`` while sending fresh per-call
    ``Authorization`` headers, and ``close_radient_stt_transport()`` tears down
    the pooled socket cleanly."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    audio_path = tmp_path / "clip.wav"
    audio_path.write_bytes(_WAV_BYTES)

    auth_headers: list[str | None] = []
    call_counter = 0

    class _KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802
            nonlocal call_counter
            content_length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(content_length)
            auth_headers.append(self.headers.get("Authorization"))
            call_counter += 1
            payload = json.dumps(
                {
                    "msg": "ok",
                    "result": {
                        "text": f"utterance {call_counter}",
                        "provider": "radient",
                        "status": "completed",
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    class _CountingServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

        def __init__(self, addr: tuple[str, int]) -> None:
            self.accepted_connections = 0
            super().__init__(addr, _KeepAliveHandler)

        def get_request(self):
            conn, addr = super().get_request()
            self.accepted_connections += 1
            return conn, addr

    server = _CountingServer(("127.0.0.1", 0))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.daemon = True
    thread.start()

    tokens = iter(["token-alpha", "token-beta", "token-gamma"])

    async def rotating_credential(_config_dir: Any, _base_url: str, *, store: Any = None):
        return SecretStr(next(tokens))

    monkeypatch.setattr(cascade, "resolve_radient_credential", rotating_credential)
    store = cast("AuthStore", FakeStore({}))
    base_url = f"http://127.0.0.1:{port}/v1"

    cascade.close_radient_stt_transport()
    try:
        first = await cascade._run_radient_rung(
            audio_path,
            config_dir=tmp_path,
            base_url=base_url,
            store=store,
            language=None,
            prompt=None,
            cleanup="off",
        )
        second = await cascade._run_radient_rung(
            audio_path,
            config_dir=tmp_path,
            base_url=base_url,
            store=store,
            language=None,
            prompt=None,
            cleanup="off",
        )

        assert first.text == "utterance 1"
        assert second.text == "utterance 2"
        assert server.accepted_connections == 1
        assert auth_headers == ["Bearer token-alpha", "Bearer token-beta"]

        # Closing the shared transport tears down the idle socket and resets
        # the singleton so subsequent calls open a fresh TCP connection.
        cascade.close_radient_stt_transport()
        assert cascade._RADIENT_STT_TRANSPORT is None

        third = await cascade._run_radient_rung(
            audio_path,
            config_dir=tmp_path,
            base_url=base_url,
            store=store,
            language=None,
            prompt=None,
            cleanup="off",
        )
        assert third.text == "utterance 3"
        assert server.accepted_connections == 2
        assert auth_headers == ["Bearer token-alpha", "Bearer token-beta", "Bearer token-gamma"]
    finally:
        cascade.close_radient_stt_transport()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Voice Lock attended best-effort fallback & S-3 no-reupload invariants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_voiceprint_attended_best_effort_fallback_uses_mode_off_never_org_key_with_voiceprint(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attended best-effort falls back on zero-prior-spend failures with ``mode='off'``."""
    from local_operator.stt import VoiceLockConfig

    async def no_oauth(*args: Any, **kwargs: Any) -> Any:
        return None

    monkeypatch.setattr(cascade, "resolve_radient_oauth_access", no_oauth)
    rig.behaviors["radient"]["text"] = "org key plain transcript"

    vl_best_effort = VoiceLockConfig(
        mode="voiceprint",
        profile_id="vp_user_1",
        sensitivity="strict",
        fail_mode="degraded_passthrough",
    )

    # 1. Missing personal OAuth -> zero-prior-spend personal_auth_required -> falls back to
    #    standard cascade using org Radient key WITHOUT speaker_isolation="voiceprint".
    outcome = await rig.run(voice_lock=vl_best_effort, attended_composer=True)
    assert outcome.text == "org key plain transcript"
    assert outcome.path == AudioPath.PROVIDER_STT_RADIENT
    assert outcome.speaker_isolation is not None
    assert outcome.speaker_isolation.applied is False
    assert outcome.speaker_isolation.mode == "voiceprint"
    assert outcome.speaker_isolation.outcome == "degraded_passthrough"
    assert outcome.speaker_isolation.degraded is True
    assert outcome.speaker_isolation.degraded_reason == "personal_auth_required"
    assert outcome.speaker_isolation.profile_id == "vp_user_1"
    assert outcome.speaker_isolation.sensitivity == "strict"
    assert [a.outcome for a in outcome.attempts] == ["failed", "ok"]
    # The org key Radient call MUST NOT carry speaker_isolation="voiceprint".
    rad_client = rig.client("radient")
    assert len(rad_client.calls) == 1
    assert "speaker_isolation" not in rad_client.calls[0]

    # 2. Pinned BYOK rung (only=ELEVENLABS) under attended best-effort falls back with
    #    degraded_reason="unsupported_provider" and mode="off" (no first_speaker/voiceprint).
    rig.clients.clear()
    byok_outcome = await rig.run(
        {"elevenlabs": "el-key"},
        only=AudioPath.PROVIDER_STT_ELEVENLABS,
        voice_lock=vl_best_effort,
        attended_composer=True,
    )
    assert byok_outcome.text == "elevenlabs text"
    assert byok_outcome.path == AudioPath.PROVIDER_STT_ELEVENLABS
    assert byok_outcome.speaker_isolation is not None
    assert byok_outcome.speaker_isolation.degraded is True
    assert byok_outcome.speaker_isolation.outcome == "degraded_passthrough"
    assert byok_outcome.speaker_isolation.degraded_reason == "unsupported_provider"

    # 3. Same pinned BYOK rung fails closed when attended_composer=False or fail_mode="closed".
    with pytest.raises(cascade.SttUnavailable) as caught_unattended:
        await rig.run(
            {"elevenlabs": "el-key"},
            only=AudioPath.PROVIDER_STT_ELEVENLABS,
            voice_lock=vl_best_effort,
            attended_composer=False,
        )
    assert caught_unattended.value.status_code == 400
    assert caught_unattended.value.code == "speaker_isolation_unsupported_provider"

    with pytest.raises(cascade.SttUnavailable) as caught_closed:
        await rig.run(
            {"elevenlabs": "el-key"},
            only=AudioPath.PROVIDER_STT_ELEVENLABS,
            voice_lock=VoiceLockConfig(mode="voiceprint", fail_mode="closed"),
            attended_composer=True,
        )
    assert caught_closed.value.status_code == 400
    assert caught_closed.value.code == "speaker_isolation_unsupported_provider"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "error_code", "expected_reason"),
    [
        (404, "voice_profile_not_found", "profile_not_found"),
        (409, "voice_profile_recalibration_required", "profile_recalibration_required"),
        (403, "consent_required", "consent_required"),
        (503, "isolation_unavailable", "verifier_unavailable"),
        (400, "audio_duration_exceeded", "audio_duration_exceeded"),
    ],
)
async def test_voiceprint_attended_fallback_maps_zero_prior_spend_api_errors(
    rig: Rig,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    error_code: str,
    expected_reason: str,
) -> None:
    """Zero-prior-spend APIErrors fall back to standard cascade under attended best-effort."""
    import json

    from local_operator.providers.auth_store import OAuthAccess
    from local_operator.stt import VoiceLockConfig

    async def fake_oauth(*args: Any, **kwargs: Any) -> OAuthAccess:
        return OAuthAccess(
            access_token="oauth-tok",
            credential_id=1,
            kind="oauth",
            account_id="acct_1",
            credential_invalid=False,
        )

    monkeypatch.setattr(cascade, "resolve_radient_oauth_access", fake_oauth)
    rig.behaviors["radient"]["error"] = APIError(
        f"upstream {error_code}",
        status_code=status_code,
        body=json.dumps({"error": error_code, "error_code": error_code}),
    )

    outcome = await rig.run(
        {"elevenlabs": "el-key"},
        voice_lock=VoiceLockConfig(mode="voiceprint", fail_mode="degraded_passthrough"),
        attended_composer=True,
    )
    assert outcome.text == "elevenlabs text"
    assert outcome.path == AudioPath.PROVIDER_STT_ELEVENLABS
    assert outcome.speaker_isolation is not None
    assert outcome.speaker_isolation.degraded is True
    assert outcome.speaker_isolation.outcome == "degraded_passthrough"
    assert outcome.speaker_isolation.degraded_reason == expected_reason

    # Unattended caller MUST NOT fall back on the exact same error.
    with pytest.raises(cascade.SttUnavailable) as caught:
        await rig.run(
            {"elevenlabs": "el-key"},
            voice_lock=VoiceLockConfig(mode="voiceprint", fail_mode="degraded_passthrough"),
            attended_composer=False,
        )
    assert caught.value.status_code == status_code
    assert caught.value.code == error_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure_kind", "expected_status", "expected_code"),
    [
        ("timeout", 503, "isolation_unavailable"),
        ("transport", 503, "isolation_unavailable"),
        ("unacknowledged", 502, "isolation_unacknowledged"),
        ("quota_402", 402, "stt_quota"),
        ("payload_413", 413, "payload_too_large"),
        ("generic_502", 503, "isolation_unavailable"),
        ("bare_html_503", 503, "isolation_unavailable"),
        ("bodyless_401", 401, "personal_auth_required"),
        ("bodyless_403", 403, "personal_auth_required"),
        ("bodyless_404", 404, "voice_profile_not_found"),
        ("bodyless_409", 409, "voice_profile_recalibration_required"),
        ("vendor_401_quota", 401, "personal_auth_required"),
        ("redirect_307", 502, "isolation_unavailable"),
        ("bad_request_400", 400, "bad_request"),
    ],
)
async def test_voiceprint_s3_never_reuploads_even_under_attended_best_effort(
    rig: Rig,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
    expected_status: int,
    expected_code: str,
) -> None:
    """S-2/S-3: timeout, transport, bare 503/4xx, vendor quota, 3xx, unack 200 never fall back."""
    import json

    from local_operator.providers.auth_store import OAuthAccess
    from local_operator.stt import VoiceLockConfig

    async def fake_oauth(*args: Any, **kwargs: Any) -> OAuthAccess:
        return OAuthAccess(
            access_token="oauth-tok",
            credential_id=1,
            kind="oauth",
            account_id="acct_1",
            credential_invalid=False,
        )

    monkeypatch.setattr(cascade, "resolve_radient_oauth_access", fake_oauth)

    if failure_kind == "timeout":

        async def hang(*args: Any, **kwargs: Any) -> Any:
            raise asyncio.TimeoutError

        monkeypatch.setattr(cascade, "_run_radient_rung", hang)
    elif failure_kind == "transport":
        rig.behaviors["radient"]["error"] = APIError("connection reset", status_code=None)
    elif failure_kind == "unacknowledged":
        rig.behaviors["radient"]["result"] = RadientTranscriptionResponseData(
            text="unfiltered legacy text",
            provider="elevenlabs",
            status="completed",
            speaker_isolation=None,
        )
    elif failure_kind == "quota_402":
        rig.behaviors["radient"]["error"] = APIError(
            "out of credits",
            status_code=402,
            body=json.dumps({"error": "out of credits", "error_code": "stt_quota"}),
        )
    elif failure_kind == "payload_413":
        rig.behaviors["radient"]["error"] = APIError(
            "too large",
            status_code=413,
            body=json.dumps({"error": "too large", "error_code": "payload_too_large"}),
        )
    elif failure_kind == "generic_502":
        rig.behaviors["radient"]["error"] = APIError("bad gateway", status_code=502)
    elif failure_kind == "bare_html_503":
        rig.behaviors["radient"]["error"] = APIError(
            "Service Unavailable",
            status_code=503,
            body="<html><body>503 Service Unavailable</body></html>",
        )
    elif failure_kind == "bodyless_401":
        rig.behaviors["radient"]["error"] = APIError("Unauthorized", status_code=401, body="")
    elif failure_kind == "bodyless_403":
        rig.behaviors["radient"]["error"] = APIError("Forbidden", status_code=403, body="")
    elif failure_kind == "bodyless_404":
        rig.behaviors["radient"]["error"] = APIError("Not Found", status_code=404, body="")
    elif failure_kind == "bodyless_409":
        rig.behaviors["radient"]["error"] = APIError("Conflict", status_code=409, body="")
    elif failure_kind == "vendor_401_quota":
        rig.behaviors["radient"]["error"] = APIError(
            "quota exceeded",
            status_code=401,
            body='{"detail":{"status":"quota_exceeded","message":"Insufficient quota"}}',
        )
    elif failure_kind == "redirect_307":
        rig.behaviors["radient"]["error"] = APIError(
            "Temporary Redirect",
            status_code=307,
            body='{"error_code":"isolation_unavailable"}',
        )
    elif failure_kind == "bad_request_400":
        rig.behaviors["radient"]["error"] = APIError(
            "bad request",
            status_code=400,
            body=json.dumps({"error": "bad request", "error_code": "bad_request"}),
        )

    with pytest.raises(cascade.SttUnavailable) as caught:
        await rig.run(
            {"elevenlabs": "el-key", "openai-key": "oai-key"},
            voice_lock=VoiceLockConfig(mode="voiceprint", fail_mode="degraded_passthrough"),
            attended_composer=True,
        )

    assert caught.value.status_code == expected_status
    assert caught.value.code == expected_code
    # ZERO BYOK clients constructed -> zero re-uploads.
    assert [c for c in rig.clients if getattr(c, "kind", "radient") != "radient"] == []


@pytest.mark.asyncio
async def test_voiceprint_s5_empty_fallback_candidates_preserves_attempts_and_code(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-5: empty fallback candidates keeps ``voiceprint_attempts`` and original Voice Lock code."""
    from local_operator.stt import VoiceLockConfig

    async def no_oauth(*args: Any, **kwargs: Any) -> Any:
        return None

    monkeypatch.setattr(cascade, "resolve_radient_oauth_access", no_oauth)
    rig.radient_credential["value"] = SecretStr("")
    vl = VoiceLockConfig(mode="voiceprint", fail_mode="degraded_passthrough")

    # 1. Missing personal OAuth with zero fallback keys configured.
    with pytest.raises(cascade.SttUnavailable) as caught:
        await rig.run({}, voice_lock=vl, attended_composer=True)
    assert caught.value.status_code == 403
    assert caught.value.code == "personal_auth_required"
    assert len(caught.value.attempts) == 1
    assert caught.value.attempts[0].path == AudioPath.PROVIDER_STT_RADIENT
    assert caught.value.attempts[0].outcome == "failed"

    # 2. Pinned non-Radient BYOK rung with no key for that rung.
    with pytest.raises(cascade.SttUnavailable) as caught_pinned:
        await rig.run(
            {},
            only=AudioPath.PROVIDER_STT_ELEVENLABS,
            voice_lock=vl,
            attended_composer=True,
        )
    assert caught_pinned.value.status_code == 400
    assert caught_pinned.value.code == "speaker_isolation_unsupported_provider"
    assert len(caught_pinned.value.attempts) == 1
