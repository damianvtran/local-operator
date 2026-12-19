"""Unit tests for RadientClient transcription session methods and local_operator.stt.sessions."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest
from pydantic import SecretStr

from local_operator.clients._http import APIError
from local_operator.clients.radient import RadientClient
from local_operator.providers.auth_store import OAuthAccess
from local_operator.stt import sessions as stt_sessions


class _SessionUpstream:
    """Real local HTTP server recording method, path, headers, and raw body."""

    def __init__(self, handler_fn: Callable[[dict[str, Any]], tuple[int, Any, dict[str, str]]]):
        self.requests: list[dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _handle(self, method: str) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                rec = {
                    "method": method,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": raw,
                }
                parent.requests.append(rec)
                status, payload, extra_headers = handler_fn(rec)
                data = (
                    payload
                    if isinstance(payload, bytes)
                    else json.dumps(payload).encode("utf-8")
                )
                self.send_response(status)
                if "Content-Type" not in extra_headers:
                    self.send_header("Content-Type", "application/json")
                for key, val in extra_headers.items():
                    self.send_header(key, val)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:  # noqa: N802
                self._handle("POST")

            def do_GET(self) -> None:  # noqa: N802
                self._handle("GET")

            def do_DELETE(self) -> None:  # noqa: N802
                self._handle("DELETE")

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


def test_radient_client_session_lifecycle_happy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    def respond(rec: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        method, path = rec["method"], rec["path"]
        if method == "POST" and path == "/v1/tools/transcriptions/sessions":
            return 200, {"result": {"session_id": "tsess_0123-abcd", "status": "open"}}, {}
        if method == "POST" and path == "/v1/tools/transcriptions/sessions/tsess_0123-abcd/chunks":
            return (
                200,
                {
                    "result": {
                        "session_id": "tsess_0123-abcd",
                        "chunk_index": 0,
                        "text": "Hello world.",
                        "billed_secs": 12.5,
                        "cost_usd": 0.002,
                    }
                },
                {},
            )
        if (
            method == "POST"
            and path == "/v1/tools/transcriptions/sessions/tsess_0123-abcd/complete"
        ):
            return (
                200,
                {
                    "result": {
                        "session_id": "tsess_0123-abcd",
                        "status": "completed",
                        "text": "Done.",
                    }
                },
                {},
            )
        if method == "GET" and path == "/v1/tools/transcriptions/sessions/tsess_0123-abcd":
            return 200, {"result": {"session_id": "tsess_0123-abcd", "status": "completed"}}, {}
        if method == "DELETE" and path == "/v1/tools/transcriptions/sessions/tsess_0123-abcd":
            return 200, {"result": {"session_id": "tsess_0123-abcd", "status": "cancelled"}}, {}
        return 404, {"error": "not found", "code": "session_not_found"}, {}

    upstream = _SessionUpstream(respond)
    try:
        client = RadientClient(
            api_key=SecretStr("fixture-radient-token"), base_url=upstream.base_url
        )

        created = client.create_transcription_session(
            provider="elevenlabs",
            model="scribe_v2",
            language="en",
            vad_mode="silero",
            remove_disfluencies=True,
            include_audio_events=False,
            idempotency_key="idem-create-1",
            session_id="chat-sess-1",
            client_request_id="req-1",
        )
        assert created["session_id"] == "tsess_0123-abcd"
        create_req = upstream.requests[0]
        assert create_req["headers"]["authorization"] == "Bearer fixture-radient-token"
        assert create_req["headers"]["idempotency-key"] == "idem-create-1"
        assert create_req["headers"]["x-radient-client-session-id"] == "chat-sess-1"
        assert create_req["headers"]["x-radient-client-request-id"] == "req-1"
        create_json = json.loads(create_req["body"])
        assert create_json == {
            "provider": "elevenlabs",
            "model": "scribe_v2",
            "language": "en",
            "vad_mode": "silero",
            "remove_disfluencies": True,
            "include_audio_events": False,
            "idempotency_key": "idem-create-1",
        }

        chunk_res = client.append_transcription_session_chunk(
            "tsess_0123-abcd",
            file_path="segment-0.webm",
            audio_bytes=b"WEBM-FAKE-CONTAINER-BYTES",
            chunk_index=0,
            idempotency_key="idem-chunk-0",
            content_type="audio/webm",
            session_id="chat-sess-1",
        )
        assert chunk_res["text"] == "Hello world."
        chunk_req = upstream.requests[1]
        assert chunk_req["headers"]["idempotency-key"] == "idem-chunk-0"
        assert "multipart/form-data" in chunk_req["headers"]["content-type"]
        assert b'name="chunk_index"' in chunk_req["body"]
        assert b'name="idempotency_key"' in chunk_req["body"]
        assert b'name="file"' in chunk_req["body"]
        assert b"WEBM-FAKE-CONTAINER-BYTES" in chunk_req["body"]

        completed = client.complete_transcription_session(
            "tsess_0123-abcd", session_id="chat-sess-1"
        )
        assert completed["status"] == "completed"
        assert upstream.requests[2]["body"] == b""

        fetched = client.get_transcription_session("tsess_0123-abcd")
        assert fetched["session_id"] == "tsess_0123-abcd"

        cancelled = client.cancel_transcription_session("tsess_0123-abcd")
        assert cancelled["status"] == "cancelled"
    finally:
        upstream.close()


def test_radient_client_preserves_501_409_refuses_redirects_and_scrubs_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    secret = "-".join(("sk", "radient", "live", "secret", "999999"))

    def respond(rec: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        path = rec["path"]
        if path == "/v1/tools/transcriptions/sessions":
            return (
                501,
                {
                    "error": f"Sessions disabled (echo {secret})",
                    "error_code": "transcription_sessions_disabled",
                },
                {},
            )
        if path.endswith("/chunks"):
            return 409, {"error": "Session already completed", "code": "session_conflict"}, {}
        if path.endswith("/complete"):
            return 307, {"error": "redirect"}, {"Location": "https://evil.example/steal"}
        return 200, {"result": {}}, {}

    upstream = _SessionUpstream(respond)
    try:
        client = RadientClient(api_key=SecretStr(secret), base_url=upstream.base_url)

        with pytest.raises(APIError) as exc_501:
            client.create_transcription_session()
        assert exc_501.value.status_code == 501
        assert exc_501.value.code == "transcription_sessions_disabled"
        assert secret not in str(exc_501.value)

        with pytest.raises(APIError) as exc_409:
            client.append_transcription_session_chunk(
                "tsess_abcd-1234",
                file_path="c.webm",
                audio_bytes=b"bytes",
                chunk_index=0,
                idempotency_key="k0",
            )
        assert exc_409.value.status_code == 409
        assert exc_409.value.code == "session_conflict"

        with pytest.raises(APIError) as exc_redir:
            client.complete_transcription_session("tsess_abcd-1234")
        assert exc_redir.value.code == "unexpected_redirect"
        assert exc_redir.value.status_code == 307

        # Non-tsess_ and path-traversal identifiers are rejected before any HTTP call.
        for bad_id in (
            "../voice-profiles",
            "sess_0123",
            "tsess_",
            "tsess_zzzz",
            "tsess_0123\n",
            "tsess_0123/chunks",
        ):
            with pytest.raises(ValueError):
                client.get_transcription_session(bad_id)
    finally:
        upstream.close()


def test_validate_transcription_session_id() -> None:
    assert stt_sessions.validate_transcription_session_id("tsess_0123abcd-4567-89ef") == (
        "tsess_0123abcd-4567-89ef"
    )
    for bad in (
        "",
        "tsess_",
        "sess_0123",
        "../tsess_0123",
        "tsess_0123/chunks",
        "tsess_0123\n",
        "tsess_zzzz",
        "tsess_0123?foo=1",
    ):
        with pytest.raises(ValueError):
            stt_sessions.validate_transcription_session_id(bad)


@pytest.mark.asyncio
async def test_resolve_radient_session_client_auth_hierarchy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Personal OAuth wins first when available.
    async def oauth_hit(_cfg: Any, _base: str, *, store: Any = None) -> OAuthAccess:
        return OAuthAccess(access_token="oauth-jwt-token", credential_id=1, account_id="acct-1")

    async def api_key_hit(_cfg: Any, _base: str, *, store: Any = None) -> SecretStr:
        return SecretStr("api-key-fallback")

    monkeypatch.setattr(stt_sessions, "resolve_radient_oauth_access", oauth_hit)
    monkeypatch.setattr(stt_sessions, "resolve_radient_credential", api_key_hit)
    client = await stt_sessions.resolve_radient_session_client(tmp_path)
    assert client.api_key is not None
    assert client.api_key.get_secret_value() == "oauth-jwt-token"

    # 2. Falls back to RADIENT_API_KEY when personal OAuth is absent.
    async def oauth_none(_cfg: Any, _base: str, *, store: Any = None) -> None:
        return None

    monkeypatch.setattr(stt_sessions, "resolve_radient_oauth_access", oauth_none)
    client2 = await stt_sessions.resolve_radient_session_client(tmp_path)
    assert client2.api_key is not None
    assert client2.api_key.get_secret_value() == "api-key-fallback"

    # 3. Unconfigured on canonical URL raises 503 stt_unavailable.
    async def api_key_empty(_cfg: Any, _base: str, *, store: Any = None) -> SecretStr:
        return SecretStr("")

    monkeypatch.setattr(stt_sessions, "resolve_radient_credential", api_key_empty)
    with pytest.raises(stt_sessions.TranscriptionSessionUnavailableError) as exc_unauth:
        await stt_sessions.resolve_radient_session_client(tmp_path)
    assert exc_unauth.value.status_code == 503
    assert exc_unauth.value.code == "stt_unavailable"

    # 4. Non-canonical destination refused when no API key is configured.
    monkeypatch.delenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", raising=False)
    with pytest.raises(stt_sessions.TranscriptionSessionUnavailableError) as exc_dest:
        await stt_sessions.resolve_radient_session_client(
            tmp_path, base_url="https://untrusted.example.invalid/v1"
        )
    assert exc_dest.value.status_code == 400
    assert exc_dest.value.code == "radient_destination_refused"


def test_map_session_api_error_statuses_and_sanitization() -> None:
    assert stt_sessions.map_session_api_error(
        APIError(
            "Disabled",
            status_code=501,
            code="transcription_sessions_disabled",
        )
    ) == (501, "transcription_sessions_disabled", "Disabled")

    # 410 Gone passes through verbatim with session_expired fallback code.
    assert stt_sessions.map_session_api_error(
        APIError("Transcription session expired.", status_code=410)
    ) == (410, "session_expired", "Transcription session expired.")
    assert stt_sessions.map_session_api_error(
        APIError("Session TTL elapsed.", status_code=410, code="session_expired")
    ) == (410, "session_expired", "Session TTL elapsed.")

    status, code, msg = stt_sessions.map_session_api_error(
        APIError("<!DOCTYPE html><html><body>502 Bad Gateway</body></html>", status_code=504)
    )
    assert status == 502
    assert code == "transcription_session_upstream"
    assert "<html" not in msg.lower()

    status_none, code_none, _ = stt_sessions.map_session_api_error(
        APIError("Connection reset", status_code=None)
    )
    assert status_none == 502
    assert code_none == "transcription_session_upstream"


@pytest.mark.asyncio
async def test_create_session_normalizes_language_and_cleanup() -> None:
    captured: dict[str, Any] = {}

    class StubClient:
        def create_transcription_session(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"session_id": "tsess_1111"}

    res = await stt_sessions.create_session(
        StubClient(),  # type: ignore[arg-type]
        language="en-US",
        cleanup="auto",
        idempotency_key="idem-1",
    )
    assert res["session_id"] == "tsess_1111"
    assert captured["language"] == "en"
    assert captured["remove_disfluencies"] is True
    assert captured["include_audio_events"] is False

    captured.clear()
    await stt_sessions.create_session(
        StubClient(),  # type: ignore[arg-type]
        language="fil-PH",
        provider="openai",
        cleanup="auto",
    )
    assert captured["language"] is None
    assert captured["remove_disfluencies"] is None
    assert captured["include_audio_events"] is None
