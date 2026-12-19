"""Mobile Relay proxy tests for ``/api/transcribe/sessions*`` and ``capabilities.stt_sessions``."""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import pytest
from starlette.testclient import TestClient

from local_operator.mobile import daemon as daemon_mod
from local_operator.mobile import stt as mobile_stt
from local_operator.mobile.daemon import MobileDaemon, build_app


class _FakeRadientUpstream:
    def __init__(self, handler: Callable[[dict[str, Any]], tuple[int, Any]]) -> None:
        self.requests: list[dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                rec = {
                    "method": method,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": raw,
                }
                parent.requests.append(rec)
                status, payload = handler(rec)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:  # noqa: N802
                self._dispatch("POST")

            def do_GET(self) -> None:  # noqa: N802
                self._dispatch("GET")

            def do_DELETE(self) -> None:  # noqa: N802
                self._dispatch("DELETE")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _client(password: str = "pw123") -> TestClient:
    return TestClient(build_app(MobileDaemon(port=0, password=password)), follow_redirects=False)


def test_mobile_capabilities_advertise_stt_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    async def available() -> dict[str, Any]:
        return {"available": True, "path": "provider_stt_radient", "reason": ""}

    monkeypatch.setattr(mobile_stt, "stt_availability", available)
    with _client() as client:
        client.post("/login", data={"password": "pw123"})
        r = client.get("/api/sessions")
        assert r.status_code == 200
        assert r.json()["capabilities"]["stt_sessions"] == {
            "available": True,
            "max_chunk_bytes": daemon_mod.STT_MAX_UPLOAD_BYTES,
            "chunk_rotation_s": 30,
        }


def test_mobile_session_routes_require_auth_gate() -> None:
    with _client() as client:
        assert client.post("/api/transcribe/sessions", json={}).status_code == 401
        assert (
            client.post(
                "/api/transcribe/sessions/tsess_0123/chunks",
                data={"chunk_index": "0", "idempotency_key": "k0"},
                files={"audio": ("c.webm", b"abc", "audio/webm")},
            ).status_code
            == 401
        )
        assert client.post("/api/transcribe/sessions/tsess_0123/complete").status_code == 401
        assert client.get("/api/transcribe/sessions/tsess_0123").status_code == 401
        assert client.delete("/api/transcribe/sessions/tsess_0123").status_code == 401


def test_mobile_session_routes_full_lifecycle_accepts_audio_and_file(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    secret = "-".join(("sk", "mobile", "radient", "secret", "777"))
    audio_marker = b"SUPER-PRIVATE-AUDIO-BYTES-001"

    def respond(rec: dict[str, Any]) -> tuple[int, Any]:
        m, p = rec["method"], rec["path"]
        if m == "POST" and p == "/v1/tools/transcriptions/sessions":
            if rec["headers"].get("idempotency-key") == "mob-replay":
                return 200, {
                    "result": {
                        "session_id": "tsess_beef-0001",
                        "state": "open",
                        "idempotent": True,
                    }
                }
            return 201, {"result": {"session_id": "tsess_beef-0001", "state": "open"}}
        if m == "POST" and p == "/v1/tools/transcriptions/sessions/tsess_beef-0001/chunks":
            return 200, {
                "result": {
                    "session_id": "tsess_beef-0001",
                    "chunk_index": 0,
                    "text": "Segment transcribed.",
                    "silence_skipped_secs": 8.0,
                }
            }
        if m == "POST" and p == "/v1/tools/transcriptions/sessions/tsess_beef-0001/complete":
            return (
                200,
                {"result": {"session_id": "tsess_beef-0001", "status": "completed", "text": ""}},
            )
        if m == "GET" and p == "/v1/tools/transcriptions/sessions/tsess_beef-0001":
            return 200, {"result": {"session_id": "tsess_beef-0001", "status": "completed"}}
        if m == "DELETE" and p == "/v1/tools/transcriptions/sessions/tsess_beef-0001":
            return 200, {"result": {"session_id": "tsess_beef-0001", "status": "cancelled"}}
        return 404, {"error": "Not found", "code": "session_not_found"}

    upstream = _FakeRadientUpstream(respond)
    monkeypatch.setenv("RADIENT_API_BASE_URL", upstream.base_url)
    monkeypatch.setenv("RADIENT_API_KEY", secret)
    try:
        with caplog.at_level(logging.DEBUG), _client() as client:
            client.post("/login", data={"password": "pw123"})

            r_create = client.post(
                "/api/transcribe/sessions",
                json={"language": "en-US", "idempotency_key": "mob-1"},
            )
            assert r_create.status_code == 201
            assert r_create.headers.get("cache-control") == "no-store"
            assert r_create.json()["session_id"] == "tsess_beef-0001"

            r_replay = client.post(
                "/api/transcribe/sessions",
                headers={"Idempotency-Key": "mob-replay"},
                json={},
            )
            assert r_replay.status_code == 200
            assert r_replay.json()["idempotent"] is True

            # Mobile Web sends field name "audio"
            r_audio = client.post(
                "/api/transcribe/sessions/tsess_beef-0001/chunks",
                data={"chunk_index": "0", "idempotency_key": "mob-1-0"},
                files={"audio": ("seg0.webm", audio_marker, "audio/webm;codecs=opus")},
            )
            assert r_audio.status_code == 200
            assert r_audio.headers.get("cache-control") == "no-store"
            assert r_audio.json()["text"] == "Segment transcribed."

            # Native Mobile sends field name "file"
            r_file = client.post(
                "/api/transcribe/sessions/tsess_beef-0001/chunks",
                data={"chunk_index": "1", "idempotency_key": "mob-1-1"},
                files={"file": ("seg1.m4a", b"M4A-BYTES", "audio/mp4")},
            )
            assert r_file.status_code == 200

            r_complete = client.post("/api/transcribe/sessions/tsess_beef-0001/complete")
            assert r_complete.status_code == 200
            assert r_complete.headers.get("cache-control") == "no-store"

            r_get = client.get("/api/transcribe/sessions/tsess_beef-0001")
            assert r_get.status_code == 200
            assert r_get.json()["status"] == "completed"

            r_del = client.delete("/api/transcribe/sessions/tsess_beef-0001")
            assert r_del.status_code == 200
            assert r_del.json()["status"] == "cancelled"

        # Credentials and audio bytes never land in logs.
        log_blob = "\n".join(rec.getMessage() for rec in caplog.records)
        assert secret not in log_blob
        assert audio_marker.decode() not in log_blob
    finally:
        upstream.close()


def test_mobile_session_routes_501_413_and_invalid_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    def respond(rec: dict[str, Any]) -> tuple[int, Any]:
        if rec["path"].endswith("/tsess_dead-4100/complete"):
            return 410, {"error": "Transcription session expired.", "code": "session_expired"}
        return (
            501,
            {"error": "Transcription sessions disabled", "code": "transcription_sessions_disabled"},
        )

    upstream = _FakeRadientUpstream(respond)
    monkeypatch.setenv("RADIENT_API_BASE_URL", upstream.base_url)
    monkeypatch.setenv("RADIENT_API_KEY", "sk-mobile-test")
    monkeypatch.setattr(daemon_mod, "STT_MAX_UPLOAD_BYTES", 64)
    try:
        with _client() as client:
            client.post("/login", data={"password": "pw123"})

            r_501 = client.post("/api/transcribe/sessions", json={})
            assert r_501.status_code == 501
            assert r_501.json()["code"] == "transcription_sessions_disabled"
            assert r_501.headers.get("cache-control") == "no-store"

            # 410 Gone passes through verbatim.
            r_410 = client.post("/api/transcribe/sessions/tsess_dead-4100/complete")
            assert r_410.status_code == 410
            assert r_410.json()["code"] == "session_expired"

            # Create JSON body > 16 KiB is rejected with 413 payload_too_large.
            r_big_json = client.post(
                "/api/transcribe/sessions",
                content=json.dumps({"language": "en", "padding": "x" * (17 * 1024)}).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert r_big_json.status_code == 413
            assert r_big_json.json()["code"] == "payload_too_large"

            r_bad = client.delete("/api/transcribe/sessions/bad-id-123")
            assert r_bad.status_code == 400
            assert r_bad.json()["code"] == "invalid_session_id"

            r_413 = client.post(
                "/api/transcribe/sessions/tsess_beef-0001/chunks",
                data={"chunk_index": "0", "idempotency_key": "k0"},
                files={"audio": ("big.webm", b"a" * 128, "audio/webm")},
            )
            assert r_413.status_code == 413
            assert r_413.json()["code"] == "payload_too_large"
    finally:
        upstream.close()
