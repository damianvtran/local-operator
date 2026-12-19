"""``POST /api/transcribe``: the gate, the bounds, the dispatch, the copy.

The route's contract in one place: auth + cross-origin first (the shared
``gate()``), then the upload bounds (413 for size, 422 for shape), then the
dispatch — 200 with the token that ACTUALLY ran, 503 when nothing can, and the
mirrored upstream sentences for 402/502. ``capabilities`` on the list payload
is asserted here too, because the web's mic visibility reads it off the LIST
THE SAME BYTES it reads sessions from.
"""

from __future__ import annotations

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from typing import Any

import pytest
from starlette.datastructures import FormData, Headers, UploadFile
from starlette.requests import Request
from starlette.testclient import TestClient

from local_operator.clients._http import APIError
from local_operator.clients.stt import SttBackendUnavailable, SttOutcome
from local_operator.mobile import daemon as daemon_mod
from local_operator.mobile import stt as mobile_stt
from local_operator.mobile.daemon import MobileDaemon, build_app
from tests.unit.mobile.test_relay_route_latency import DEADLOCK_GUARD_S


@pytest.fixture(autouse=True)
def _fresh_availability_cache() -> Any:
    mobile_stt._reset_availability_cache()
    yield
    mobile_stt._reset_availability_cache()


def _client(password: str = "pw123") -> TestClient:
    return TestClient(build_app(MobileDaemon(port=0, password=password)), follow_redirects=False)


def _logged_in() -> TestClient:
    client = _client()
    client.post("/login", data={"password": "pw123"})
    return client


def _audio(blob: bytes = b"not-really-audio", mime: str = "audio/wav") -> dict[str, Any]:
    return {"files": {"audio": ("clip.wav", blob, mime)}}


def test_radient_reuses_only_the_connection_between_takes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Count actual HTTP/1.1 connections, not milliseconds or calls to a mock."""
    from pydantic import SecretStr

    from local_operator.providers import radient_credentials

    takes = count()
    overlap = threading.Barrier(2, timeout=DEADLOCK_GUARD_S)
    seen: list[tuple[Upstream, Message, bytes]] = []

    class Upstream(BaseHTTPRequestHandler):
        # One handler per accepted socket, not per request.
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            self.closed = threading.Event()

        def finish(self) -> None:
            super().finish()
            self.closed.set()

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append((self, self.headers, body))
            if b"drop-clip" in body:
                self.close_connection = True  # lost reply after accepting the entire POST
                return
            if b"overlap-clip" in body:
                overlap.wait()
            result = {"text": "Uh, hello.", "provider": "elevenlabs", "status": "ok"}
            payload = json.dumps({"result": result}).encode()
            if b"redirect-clip" in body and self.path != "/replay":
                self.send_response(307)
                self.send_header("Location", "/replay")
            else:
                self.send_response(402 if b"quota-clip" in body else 200)
            self.send_header("Set-Cookie", "take=previous; Path=/")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    async def available() -> dict[str, Any]:
        return {"available": True, "path": "provider_stt_radient", "reason": ""}

    async def credential(*args: Any, **kwargs: Any) -> SecretStr:
        return SecretStr(f"fixture-{next(takes)}")

    monkeypatch.setattr(mobile_stt, "stt_availability", available)
    monkeypatch.setattr(radient_credentials, "resolve_radient_credential", credential)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as server:
        monkeypatch.setenv("RADIENT_API_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            with _client() as client:
                client.post("/login", data={"password": "pw123"})

                def submit(blob: bytes) -> int:
                    response = client.post(
                        "/api/transcribe", data={"language": "en-US"}, **_audio(blob)
                    )
                    if response.status_code == 200:
                        assert response.json()["text"] == "Hello."
                        assert response.json()["provider"] == "elevenlabs"
                    return response.status_code

                assert submit(b"first-clip") == submit(b"next-clip") == 200
                assert seen[0][0] is seen[1][0]
                assert b"first-clip" in seen[0][2] and b"next-clip" in seen[1][2]
                assert b'filename="audio.wav"' in seen[1][2]
                assert submit(b"quota-clip") == 402
                assert submit(b"redirect-clip") == 502
                assert submit(b"drop-clip") == 502
                assert [h["Authorization"] for _, h, _ in seen] == [
                    f"Bearer fixture-{i}" for i in range(5)
                ]  # no credential reuse, no replay

                with ThreadPoolExecutor(max_workers=2) as pool:
                    statuses = list(pool.map(submit, (b"overlap-clip-A", b"overlap-clip-B")))
                assert statuses == [200, 200]
                assert len(seen) == 7 and seen[5][0] is not seen[6][0]
                assert {h["Authorization"] for _, h, _ in seen[5:]} == {
                    "Bearer fixture-5",
                    "Bearer fixture-6",
                }
                assert all("Cookie" not in headers for _, headers, _ in seen)
            # Lifespan shutdown must release the winning idle socket too.
            assert all(handler.closed.wait(DEADLOCK_GUARD_S) for handler, _, _ in seen)
        finally:
            server.shutdown()
            worker.join()


def test_transcribe_requires_auth_and_refuses_cross_origin() -> None:
    client = _client()
    unauthorized = client.post("/api/transcribe", **_audio())
    assert unauthorized.status_code == 401

    client.post("/login", data={"password": "pw123"})
    cross_origin = client.post(
        "/api/transcribe",
        headers={"origin": "https://evil.example"},
        **_audio(),
    )
    assert cross_origin.status_code == 403


def test_a_missing_or_empty_part_is_422() -> None:
    client = _logged_in()
    missing = client.post("/api/transcribe", data={"language": "en"})
    assert missing.status_code == 422
    assert missing.json() == {"error": "audio file is required"}

    empty = client.post("/api/transcribe", files={"audio": ("clip.wav", b"", "audio/wav")})
    assert empty.status_code == 422
    assert empty.json() == {"error": "audio file is empty"}


def test_an_unsupported_media_type_is_422() -> None:
    client = _logged_in()
    denied = client.post(
        "/api/transcribe",
        files={"audio": ("clip.bin", b"some-bytes", "application/octet-stream")},
    )
    assert denied.status_code == 422
    assert "Unsupported audio format" in denied.json()["error"]


def test_codec_parameters_on_the_recorder_mime_are_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chrome posts ``blob.type`` verbatim: ``audio/webm;codecs=opus``."""
    client = _logged_in()
    seen: dict[str, Any] = {}

    async def fake_transcribe(audio: bytes, mime: str, **kwargs: Any) -> SttOutcome:
        seen.update(mime=mime)
        return SttOutcome(text="ok", provider="radient", path="provider_stt_radient")

    async def fake_availability(**kwargs: Any) -> dict[str, Any]:
        return {"available": True, "path": "provider_stt_radient", "reason": ""}

    # The route imports these from ``local_operator.mobile.stt`` INSIDE the
    # request, so patching the module attribute is the seam (and monkeypatch
    # undoes it, unlike a reload).
    monkeypatch.setattr(mobile_stt, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(mobile_stt, "stt_availability", fake_availability)
    response = client.post(
        "/api/transcribe",
        files={"audio": ("clip.webm", b"webm-bytes", "audio/webm;codecs=opus")},
    )

    assert response.status_code == 200
    assert seen["mime"] == "audio/webm"


def test_oversize_upload_is_413_by_the_byte_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon_mod, "STT_MAX_UPLOAD_BYTES", 32)
    client = _logged_in()
    response = client.post("/api/transcribe", **_audio(blob=b"x" * 64))
    assert response.status_code == 413
    assert "too large" in response.json()["error"]


def test_content_length_refuses_oversize_before_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The declared header is a fast refuse: an oversized body never parses.

    The body below is deliberately INVALID multipart — if the parse ran, this
    would be a 422; a 413 proves the header check fired first.
    """
    monkeypatch.setattr(daemon_mod, "STT_MAX_UPLOAD_BYTES", 32)
    client = _logged_in()
    body = b"x" * (32 + (1 << 20) + 16)
    response = client.post(
        "/api/transcribe",
        content=body,
        headers={"content-type": "multipart/form-data; boundary=never-closed"},
    )
    assert response.status_code == 413


def test_no_executable_path_is_503_with_the_stable_code() -> None:
    client = _logged_in()
    response = client.post("/api/transcribe", **_audio())
    # The isolated fixture has no stored credentials and no resolver module, so
    # availability is honestly unavailable and the dispatch refuses.
    assert response.status_code == 503
    assert response.json() == {
        "error": "Voice input isn't available on this machine.",
        "code": "stt_unavailable",
    }


def _stub_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcome: Any | None = None,
    error: Exception | None = None,
) -> list[dict[str, Any]]:
    """Patch the dispatch seam (and availability) for one route call."""
    calls: list[dict[str, Any]] = []

    async def fake_availability(**kwargs: Any) -> dict[str, Any]:
        return {"available": True, "path": "provider_stt_radient", "reason": ""}

    async def fake_transcribe(audio: bytes, mime: str, **kwargs: Any) -> Any:
        calls.append({"audio": audio, "mime": mime, **kwargs})
        if error is not None:
            raise error
        return outcome

    monkeypatch.setattr(mobile_stt, "stt_availability", fake_availability)
    monkeypatch.setattr(mobile_stt, "transcribe_audio", fake_transcribe)
    return calls


def test_success_answers_with_the_path_that_actually_ran(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_dispatch(
        monkeypatch,
        outcome=SttOutcome(
            text="hello world",
            provider="openai",
            model="gpt-transcribe",
            path="provider_stt_radient",
        ),
    )
    client = _logged_in()
    response = client.post("/api/transcribe", **_audio())
    assert response.status_code == 200
    assert response.json() == {
        "text": "hello world",
        "provider": "openai",
        "model": "gpt-transcribe",
        # The token that RAN — never re-derived from the availability answer.
        "path": "provider_stt_radient",
        "cleanup": "none",
        "raw_text": None,
        "raw_unavailable": "",
        "language": None,
        "removed": [],
    }
    assert calls[0]["audio"] == b"not-really-audio"


def test_cleanup_is_forwarded_and_provenance_is_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_dispatch(
        monkeypatch,
        outcome=SttOutcome(
            text="So I think we should ship.",
            provider="elevenlabs",
            path="provider_stt_elevenlabs",
            raw_text=None,
            raw_unavailable="provider_no_verbatim",
            language="eng",
            cleanup="elevenlabs.no_verbatim",
        ),
    )
    client = _logged_in()
    response = client.post("/api/transcribe", data={"cleanup": "auto"}, **_audio())

    assert response.status_code == 200
    assert calls[0]["cleanup"] == "auto"
    body = response.json()
    assert body["cleanup"] == "elevenlabs.no_verbatim"
    assert body["raw_text"] is None
    assert body["raw_unavailable"] == "provider_no_verbatim"
    assert body["language"] == "eng"
    assert body["removed"] == []


def test_a_refused_cleanup_mode_is_422(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_dispatch(monkeypatch, error=ValueError("Unknown transcription cleanup mode 'bogus'."))
    client = _logged_in()
    response = client.post("/api/transcribe", data={"cleanup": "bogus"}, **_audio())

    assert response.status_code == 422
    assert "Unknown transcription cleanup mode" in response.json()["error"]


def test_a_backend_refusal_is_503(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_dispatch(monkeypatch, error=SttBackendUnavailable("gone", path="provider_stt_radient"))
    client = _logged_in()
    response = client.post("/api/transcribe", **_audio())
    assert response.status_code == 503
    assert response.json()["code"] == "stt_unavailable"


def test_a_quota_refusal_is_402_and_an_upstream_failure_is_502(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_dispatch(
        monkeypatch,
        error=APIError("boom", status_code=402, body='{"detail":"insufficient credits"}'),
    )
    client = _logged_in()
    response = client.post("/api/transcribe", **_audio())
    assert response.status_code == 402
    assert response.json()["code"] == "stt_quota"
    assert "credit balance" in response.json()["error"]

    _stub_dispatch(monkeypatch, error=APIError("Connection refused", status_code=None))
    response = client.post("/api/transcribe", **_audio())
    assert response.status_code == 502
    assert response.json() == {"error": "Connection refused", "code": "stt_upstream"}


def test_a_plain_runtime_error_is_500(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_dispatch(monkeypatch, error=RuntimeError("RADIENT_API_KEY is not configured."))
    client = _logged_in()
    response = client.post("/api/transcribe", **_audio())
    assert response.status_code == 500
    assert response.json()["error"] == "RADIENT_API_KEY is not configured."


def test_the_list_payload_carries_the_capabilities_block() -> None:
    client = _logged_in()
    payload = client.get("/api/sessions").json()
    capabilities = payload.get("capabilities")
    assert isinstance(capabilities, dict)
    # features is cf9f's reader; on a pre-carriage tree it is an empty dict —
    # never a mobile-side literal (QA compares against the symbol, not a number).
    assert isinstance(capabilities.get("features"), dict)
    stt = capabilities.get("stt")
    assert isinstance(stt, dict)
    assert stt.get("available") is False, "the isolated fixture stores no credentials"
    assert isinstance(stt.get("reason"), str)


# ---------------------------------------------------------------------------
# The relay strip-gate (the daemon's half of the carriage)
# ---------------------------------------------------------------------------


class _CapabilityRecord:
    def __init__(self, capabilities: list[str] | None = None) -> None:
        self.capabilities = list(capabilities or [])


def test_the_relay_strips_the_annotation_from_an_uncapable_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fields ride only to an owner that advertised input-mode-v1."""
    token = daemon_mod.INPUT_MODE_CAPABILITY or "input-mode-v1"
    monkeypatch.setattr(daemon_mod, "INPUT_MODE_CAPABILITY", token)

    frame = {
        "op": "prompt",
        "text": "hi",
        "input_mode": "dictated",
        "input_path": "provider_stt_radient",
    }
    daemon_mod._strip_unsupported_annotation(_CapabilityRecord(), frame)
    assert "input_mode" not in frame
    assert "input_path" not in frame

    capable = _CapabilityRecord([token])
    frame = {
        "op": "prompt",
        "text": "hi",
        "input_mode": "dictated",
        "input_path": "provider_stt_radient",
    }
    daemon_mod._strip_unsupported_annotation(capable, frame)
    assert frame["input_mode"] == "dictated"
    assert frame["input_path"] == "provider_stt_radient"


def test_the_strip_gate_fails_closed_without_the_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tree that predates the capability cannot honour the annotation."""
    monkeypatch.setattr(daemon_mod, "INPUT_MODE_CAPABILITY", "")
    frame = {"op": "steer", "text": "hi", "input_mode": "mixed"}
    daemon_mod._strip_unsupported_annotation(_CapabilityRecord(["input-mode-v1"]), frame)
    assert "input_mode" not in frame


def test_the_phone_forwards_the_locale_hint_to_the_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The web client sends navigator.language; the daemon passes it through.

    Normalisation and the Radient wire value are covered at the adapter seam;
    this pins the route half so a form-field rename cannot silently drop it.
    """
    calls = _stub_dispatch(
        monkeypatch,
        outcome=SttOutcome(text="hello", provider="radient", path="provider_stt_radient"),
    )
    client = _logged_in()
    response = client.post("/api/transcribe", data={"language": "en-US"}, **_audio())

    assert response.status_code == 200
    assert calls[0]["language"] == "en-US"


def test_the_phone_omits_the_language_field_when_not_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_dispatch(
        monkeypatch,
        outcome=SttOutcome(text="hello", provider="radient", path="provider_stt_radient"),
    )
    client = _logged_in()
    response = client.post("/api/transcribe", **_audio())

    assert response.status_code == 200
    assert calls[0]["language"] is None


def test_the_settings_mode_supplies_the_cleanup_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir

    manager = ConfigManager(config_dir())
    settings_io.write_setting(manager, settings_io.BY_KEY["speech.transcription.cleanup"], "off")
    calls = _stub_dispatch(
        monkeypatch,
        outcome=SttOutcome(text="hello", provider="radient", path="provider_stt_radient"),
    )
    client = _logged_in()
    response = client.post("/api/transcribe", **_audio())

    assert response.status_code == 200
    assert calls[0]["cleanup"] == "off"


def test_the_request_cleanup_field_wins_over_the_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir

    manager = ConfigManager(config_dir())
    settings_io.write_setting(manager, settings_io.BY_KEY["speech.transcription.cleanup"], "off")
    calls = _stub_dispatch(
        monkeypatch,
        outcome=SttOutcome(text="hello", provider="radient", path="provider_stt_radient"),
    )
    client = _logged_in()
    response = client.post("/api/transcribe", data={"cleanup": "client"}, **_audio())

    assert response.status_code == 200
    assert calls[0]["cleanup"] == "client"


def test_a_request_cleanup_does_not_read_the_settings_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The per-call field wins, so the YAML read is skipped entirely (review r1 m1)."""
    from local_operator.stt import cleanup as cleanup_policy

    def _must_not_read(source: Any) -> str:
        raise AssertionError(f"configured_cleanup called for {source!r}")

    monkeypatch.setattr(cleanup_policy, "configured_cleanup", _must_not_read)
    calls = _stub_dispatch(
        monkeypatch,
        outcome=SttOutcome(text="hello", provider="radient", path="provider_stt_radient"),
    )
    client = _logged_in()
    response = client.post("/api/transcribe", data={"cleanup": "client"}, **_audio())

    assert response.status_code == 200
    assert calls[0]["cleanup"] == "client"


# --- the refusal line ---------------------------------------------------------
#
# A phone report says "transcription failed", and before this the daemon answered
# with a status and nothing else: the hop (ours, Radient's, the provider's), the
# client and the size could not be named afterwards. These pin the ONE warning
# line each refusal arm now writes, the reason code it hands the request log, and
# the thing it must never write: the upstream body.


def _refusal_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The route's own warning records, as rendered messages."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "local_operator.mobile.daemon" and record.levelname == "WARNING"
    ]


def _post_with_fields(client: TestClient, data: dict[str, str] | None = None) -> Any:
    return client.post("/api/transcribe", data=data or {}, **_audio())


def test_a_refusal_logs_one_support_line_without_the_upstream_body(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Composed, so no credential scanner mistakes the fixture for a real one.
    marker = "private" + "-body-token-" + str(42)
    _stub_dispatch(
        monkeypatch,
        error=APIError("upstream refused", status_code=502, body=f"token {marker} rejected"),
    )
    client = _logged_in()
    with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
        response = _post_with_fields(client, {"client": "web", "session_id": "abcdef123456"})

    assert response.status_code == 502
    lines = _refusal_lines(caplog)
    assert len(lines) == 1
    line = lines[0]
    assert "status=502" in line
    assert "code=stt_upstream" in line
    assert f"provider={mobile_stt.path_provider_label('provider_stt_radient')}" in line
    assert "upstream=502" in line
    assert "client=web" in line
    assert "session=abcdef123456" in line
    assert "bytes=16" in line  # len(b"not-really-audio")
    assert "media=audio/wav" in line
    # The upstream body is the one thing that can carry a credential: it is read
    # by the classifier and never written out.
    assert marker not in line
    assert marker not in caplog.text


def test_a_transport_failure_is_named_by_class_and_its_own_sentence(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _stub_dispatch(monkeypatch, error=APIError("Connection refused", status_code=None))
    client = _logged_in()
    with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
        response = _post_with_fields(client)

    assert response.status_code == 502
    line = _refusal_lines(caplog)[0]
    assert "upstream=APIError" in line
    assert "detail=Connection refused" in line


def _injected_multipart(media_type: str) -> bytes:
    """A multipart body whose audio part declares ``media_type`` verbatim.

    httpx refuses to build a header with a bare LF in it, so the body is written
    by hand: python-multipart < 0.0.37 accepted bare LF inside a part-header
    VALUE (exposing it via ``UploadFile.content_type``), whereas >= 0.0.37
    rejects bare LF during multipart parsing.
    """
    boundary = "probe-not-closed"
    return (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="audio"; filename="a.wav"\r\n'
        f"Content-Type: {media_type}\r\n"
        "\r\n"
        "not-really-audio\r\n"
        f"--{boundary}--\r\n"
    ).encode()


def test_a_forged_media_type_cannot_split_the_refusal_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The part's Content-Type is caller text and used to reach the log raw.

    Logged before the allowlist check, ``audio/x\\nFAKE status=200 code=ok``
    rendered as TWO lines in ``mobile.log`` — the second reading as a successful
    call to any ``grep``, which is the triage this line exists to support. Only
    an allowlisted media type is echoed now; anything else is ``other``.

    ``python-multipart >= 0.0.37`` rejects bare LF inside part headers at parse
    time (logging ``code=stt_invalid_multipart`` and ``media=-``) before the
    route reaches its media-type allowlist. To keep full coverage across both
    ``< 0.0.37`` and ``>= 0.0.37``, this test verifies:
      1. The wire-level bare-LF multipart body (parser rejection or allowlist).
      2. A wire-level non-allowlisted ``Content-Type`` without bare LF.
      3. Direct route-level allowlist sanitization when
         ``UploadFile.content_type`` contains a bare LF, independent of parser
         version.
    """
    client = _logged_in()

    def _assert_no_log_injection(line: str) -> None:
        # Neither the forged record's break nor the tokens that made it read as
        # a successful call.
        assert "\n" not in line
        assert "\r" not in line
        assert "status=200" not in line
        assert "code=ok" not in line

    # 1. Wire-level bare-LF multipart body: rejected at parse time on
    # python-multipart >= 0.0.37 (stt_invalid_multipart, media=-) or at the
    # route media-type allowlist on < 0.0.37 (stt_unsupported_media, media=other).
    with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
        bare_lf_response = client.post(
            "/api/transcribe",
            content=_injected_multipart("audio/x\nFAKE status=200 code=ok"),
            headers={"content-type": "multipart/form-data; boundary=probe-not-closed"},
        )

    assert bare_lf_response.status_code == 422
    bare_lf_lines = _refusal_lines(caplog)
    assert len(bare_lf_lines) == 1
    bare_lf_line = bare_lf_lines[0]
    if "code=stt_invalid_multipart" in bare_lf_line:
        assert "media=-" in bare_lf_line
    else:
        assert "code=stt_unsupported_media" in bare_lf_line
        assert "media=other" in bare_lf_line
    _assert_no_log_injection(bare_lf_line)

    # 2. Wire-level non-allowlisted Content-Type without bare LF (no semicolon,
    # so the forged tokens survive parameter stripping into the allowlist check
    # on every python-multipart version).
    caplog.clear()
    with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
        wire_forged_response = client.post(
            "/api/transcribe",
            content=_injected_multipart("audio/x FAKE status=200 code=ok"),
            headers={"content-type": "multipart/form-data; boundary=probe-not-closed"},
        )

    assert wire_forged_response.status_code == 422
    wire_forged_lines = _refusal_lines(caplog)
    assert len(wire_forged_lines) == 1
    wire_forged_line = wire_forged_lines[0]
    assert "code=stt_unsupported_media" in wire_forged_line
    assert "media=other" in wire_forged_line
    _assert_no_log_injection(wire_forged_line)

    # 3. Route-level allowlist sanitization with a bare LF in
    # UploadFile.content_type, guaranteed to execute daemon.py's media-type
    # allowlist even when python-multipart >= 0.0.37 rejects bare LF at parse
    # time.
    async def _forged_form(self: Request, **kwargs: Any) -> FormData:
        del self, kwargs
        upload = UploadFile(
            file=io.BytesIO(b"not-really-audio"),
            filename="a.wav",
            headers=Headers({"content-type": "audio/x\nFAKE status=200 code=ok"}),
        )
        return FormData([("audio", upload)])

    caplog.clear()
    with monkeypatch.context() as mp:
        mp.setattr(Request, "form", _forged_form)
        with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
            route_forged_response = client.post("/api/transcribe")

    assert route_forged_response.status_code == 422
    route_forged_lines = _refusal_lines(caplog)
    assert len(route_forged_lines) == 1
    route_forged_line = route_forged_lines[0]
    assert "code=stt_unsupported_media" in route_forged_line
    assert "media=other" in route_forged_line
    _assert_no_log_injection(route_forged_line)


def test_control_characters_in_a_transport_detail_cannot_split_the_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A transport failure's sentence is free text: it stays ONE record too."""
    _stub_dispatch(
        monkeypatch,
        error=APIError("connection\r\nrefused\x00 by the far end", status_code=None),
    )
    client = _logged_in()
    with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
        response = _post_with_fields(client)

    assert response.status_code == 502
    line = _refusal_lines(caplog)[0]
    assert "\n" not in line
    assert "\r" not in line
    assert "\x00" not in line
    assert "detail=connection" in line


def test_a_quota_refusal_logs_the_quota_code(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _stub_dispatch(monkeypatch, error=APIError("balance", status_code=402))
    client = _logged_in()
    with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
        response = _post_with_fields(client)

    assert response.status_code == 402
    line = _refusal_lines(caplog)[0]
    assert "status=402" in line
    assert "code=stt_quota" in line


def test_the_client_word_is_allowlisted_and_a_bad_session_id_is_dropped(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _stub_dispatch(monkeypatch, error=APIError("upstream refused", status_code=502))
    client = _logged_in()
    with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
        _post_with_fields(client, {"client": "curl", "session_id": "not-a-session"})

    line = _refusal_lines(caplog)[0]
    # The client word is caller-controlled: only the allowlist is echoed, and
    # httpx's own User-Agent is not a browser or the app, so the class is honest.
    assert "client=unknown" in line
    assert "session=-" in line


def test_the_header_refusal_logs_the_declared_size(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(daemon_mod, "STT_MAX_UPLOAD_BYTES", 32)
    client = _logged_in()
    body = b"x" * (32 + (1 << 20) + 16)
    with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
        response = client.post(
            "/api/transcribe",
            content=body,
            headers={"content-type": "multipart/form-data; boundary=never-closed"},
        )

    assert response.status_code == 413
    line = _refusal_lines(caplog)[0]
    assert "status=413" in line
    assert "code=stt_too_large" in line
    # The parse never ran, so the only size there is to name is the declared one.
    assert f"bytes={len(body)}" in line


def test_a_shape_refusal_sets_the_request_logs_reason(tmp_path: Any) -> None:
    """`reason` in mobile-requests.log is no longer blank for a transcribe refusal."""
    from local_operator.tunnels.request_log import RequestLog

    path = tmp_path / "requests.log"
    app = RequestLog(path).middleware(build_app(MobileDaemon(port=0, password="pw123")))
    client = TestClient(app, follow_redirects=False)
    client.post("/login", data={"password": "pw123"})

    refused = client.post("/api/transcribe", data={"language": "en"})

    assert refused.status_code == 422
    entries = [json.loads(row) for row in path.read_text().splitlines() if row.strip()]
    transcribes = [entry for entry in entries if entry["path"] == "/api/transcribe"]
    assert transcribes, entries
    assert transcribes[-1]["status"] == 422
    assert transcribes[-1]["reason"] == "stt_audio_missing"


def test_mobile_route_fallback_leg_api_errors_use_fallback_provider_not_voiceprint(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """MAJOR-3: fallback APIErrors classify against the fallback provider (voiceprint=False)."""
    from local_operator.stt.voice_lock import (
        CODE_PERSONAL_AUTH_REQUIRED,
        CODE_VOICE_PROFILE_NOT_FOUND,
        VoiceLockRejection,
    )

    async def avail_el(**kwargs: Any) -> dict[str, Any]:
        return {"available": True, "path": "provider_stt_elevenlabs", "reason": ""}

    monkeypatch.setattr(mobile_stt, "stt_availability", avail_el)
    client = _logged_in()

    cases = [
        (
            APIError(
                "quota exceeded",
                status_code=400,
                body=(
                    '{"detail":{"status":"quota_exceeded",'
                    '"message":"You have exceeded your quota"}}'
                ),
            ),
            402,
            "stt_quota",
        ),
        (
            APIError(
                "not found",
                status_code=404,
                body='{"detail":{"status":"not_found","message":"Endpoint not found"}}',
            ),
            502,
            "stt_upstream",
        ),
        (
            APIError(
                "invalid key",
                status_code=401,
                body='{"detail":{"status":"invalid_api_key","message":"Invalid API key"}}',
            ),
            502,
            "stt_upstream",
        ),
    ]

    for fallback_exc, expected_status, expected_code in cases:

        async def fake_dispatch(path: str, audio: bytes, mime: str, **kwargs: Any) -> SttOutcome:
            vl = kwargs.get("voice_lock")
            if vl is not None and vl.mode == "voiceprint":
                raise VoiceLockRejection(
                    CODE_PERSONAL_AUTH_REQUIRED,
                    status_code=403,
                    detail="personal OAuth required",
                )
            assert path == "provider_stt_elevenlabs"
            assert vl is not None and vl.mode == "off"
            raise fallback_exc

        monkeypatch.setattr(mobile_stt, "transcribe_with_backend", fake_dispatch)
        caplog.clear()
        with caplog.at_level("WARNING", logger="local_operator.mobile.daemon"):
            resp = client.post(
                "/api/transcribe",
                data={"speaker_isolation": "voiceprint"},
                **_audio(),
            )
        assert resp.status_code == expected_status, resp.text
        body = resp.json()
        assert body["code"] == expected_code
        assert body["code"] not in (CODE_PERSONAL_AUTH_REQUIRED, CODE_VOICE_PROFILE_NOT_FOUND)
        assert "ElevenLabs" in body["error"]
        assert "Radient" not in body["error"]
        lines = _refusal_lines(caplog)
        assert len(lines) == 1
        assert "provider=ElevenLabs" in lines[0]


def test_mobile_route_serializes_degraded_reason_and_honors_closed_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``/api/transcribe`` echoes ``speaker_isolation.degraded_reason`` and passes fail_mode."""
    from local_operator.stt import SpeakerIsolationResult
    from local_operator.stt.voice_lock import (
        CODE_ISOLATION_UNAVAILABLE,
        VoiceLockRejection,
    )

    calls = _stub_dispatch(
        monkeypatch,
        outcome=SttOutcome(
            text="Fallback phone transcript.",
            provider="elevenlabs",
            path="provider_stt_elevenlabs",
            speaker_isolation=SpeakerIsolationResult(
                applied=False,
                mode="voiceprint",
                outcome="degraded_passthrough",
                degraded=True,
                profile_id="default",
                sensitivity="standard",
                degraded_reason="verifier_unavailable",
            ),
        ),
    )
    client = _logged_in()
    resp = client.post(
        "/api/transcribe",
        data={"speaker_isolation": "voiceprint"},
        **_audio(),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["text"] == "Fallback phone transcript."
    assert body["speaker_isolation"]["degraded"] is True
    assert body["speaker_isolation"]["outcome"] == "degraded_passthrough"
    assert body["speaker_isolation"]["degraded_reason"] == "verifier_unavailable"
    assert calls[0]["attended_composer"] is True
    assert calls[0]["voice_lock"].mode == "voiceprint"
    assert calls[0]["voice_lock"].fail_mode == "degraded_passthrough"

    # Strict opt-in isolation_fail_mode="closed" passes fail_mode="closed" and surfaces 503.
    closed_calls = _stub_dispatch(
        monkeypatch,
        error=VoiceLockRejection(
            CODE_ISOLATION_UNAVAILABLE, status_code=503, detail="Verifier down."
        ),
    )
    resp_closed = client.post(
        "/api/transcribe",
        data={"speaker_isolation": "voiceprint", "isolation_fail_mode": "closed"},
        **_audio(),
    )
    assert resp_closed.status_code == 503
    assert resp_closed.json()["code"] == CODE_ISOLATION_UNAVAILABLE
    assert closed_calls[0]["voice_lock"].fail_mode == "closed"
