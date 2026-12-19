"""FastAPI proxy tests for ``/v1/stt/sessions*`` and managed-mode gate coverage."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import pytest

from local_operator.env import EnvConfig
from local_operator.server import dependencies as deps
from local_operator.server.app import _legacy_desktop_gated, app
from local_operator.server.routes import stt as stt_routes
from local_operator.stt import sessions as stt_sessions


class _FakeAuthStore:
    def __init__(self, key: str = "sk-test-radient-key") -> None:
        self.key = key

    async def get_api_key(
        self,
        provider: str,
        session_id: Any = None,
        *,
        read_only: bool = False,
        **kwargs: Any,
    ) -> str | None:
        return self.key if provider == "radient" else None

    async def get_oauth_access(
        self,
        provider: str,
        session_id: Any = None,
        *,
        read_only: bool = False,
    ) -> None:
        return None


class _FakeRadientServer:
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


@pytest.fixture
def _override_store():
    store = _FakeAuthStore()

    async def _dep(request: Any = None) -> _FakeAuthStore:
        return store

    app.dependency_overrides[deps.get_provider_auth_store] = _dep
    yield store
    app.dependency_overrides.pop(deps.get_provider_auth_store, None)


def test_stt_sessions_routes_covered_by_managed_gate() -> None:
    assert _legacy_desktop_gated("/v1/stt/sessions", "POST")
    assert _legacy_desktop_gated("/v1/stt/sessions/tsess_0123-abcd/chunks", "POST")
    assert _legacy_desktop_gated("/v1/stt/sessions/tsess_0123-abcd/complete", "POST")
    assert _legacy_desktop_gated("/v1/stt/sessions/tsess_0123-abcd", "GET")
    assert _legacy_desktop_gated("/v1/stt/sessions/tsess_0123-abcd", "DELETE")


@pytest.mark.asyncio
async def test_stt_sessions_proxy_full_lifecycle_and_spend(
    test_app_client: Any,
    monkeypatch: pytest.MonkeyPatch,
    _override_store: _FakeAuthStore,
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    spend_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(stt_routes, "emit_voice_spend", lambda **kw: spend_calls.append(kw))

    def respond(rec: dict[str, Any]) -> tuple[int, Any]:
        m, p = rec["method"], rec["path"]
        if m == "POST" and p == "/v1/tools/transcriptions/sessions":
            if rec["headers"].get("idempotency-key") == "take-replay":
                return 200, {
                    "result": {
                        "session_id": "tsess_aaaa-1111",
                        "state": "open",
                        "idempotent": True,
                    }
                }
            return 201, {"result": {"session_id": "tsess_aaaa-1111", "state": "open"}}
        if m == "POST" and p == "/v1/tools/transcriptions/sessions/tsess_aaaa-1111/chunks":
            if b"silent-chunk" in rec["body"]:
                return 200, {
                    "result": {
                        "session_id": "tsess_aaaa-1111",
                        "chunk_index": 1,
                        "text": "",
                        "skipped_silence": True,
                        "billed_secs": 0.0,
                        "cost_usd": 0.0,
                    }
                }
            if b"replay-chunk" in rec["body"]:
                return 200, {
                    "result": {
                        "session_id": "tsess_aaaa-1111",
                        "chunk_index": 0,
                        "idempotent": True,
                        "text": "First thirty seconds.",
                        "billed_secs": 28.0,
                        "cost_usd": 0.00155,
                        "cost": {
                            "v": 1,
                            "amount_usd": 0.00155,
                            "basis": "billed",
                            "units": 28.0,
                            "unit": "second",
                            "tool_type": "transcription",
                            "provider": "elevenlabs",
                            "model": "scribe_v2",
                            "usage_record_id": "urec_chunk_0",
                        },
                    }
                }
            return 200, {
                "result": {
                    "session_id": "tsess_aaaa-1111",
                    "chunk_index": 0,
                    "text": "First thirty seconds.",
                    "billed_secs": 28.0,
                    "cost_usd": 0.00155,
                    "cost": {
                        "v": 1,
                        "amount_usd": 0.00155,
                        "basis": "billed",
                        "units": 28.0,
                        "unit": "second",
                        "tool_type": "transcription",
                        "provider": "elevenlabs",
                        "model": "scribe_v2",
                        "usage_record_id": "urec_chunk_0",
                    },
                }
            }
        if m == "POST" and p == "/v1/tools/transcriptions/sessions/tsess_aaaa-1111/complete":
            return 200, {
                "result": {
                    "session_id": "tsess_aaaa-1111",
                    "state": "completed",
                    "text": "First thirty seconds. Trailing flush.",
                    "billed_secs_total": 32.2,
                    "cost_usd_total": 0.00178,
                    "silence_skipped_secs_total": 2.0,
                    "chunks": [
                        {
                            "chunk_index": 0,
                            "is_flush": False,
                            "text": "First thirty seconds.",
                            "billed_secs": 28.0,
                            "cost_usd": 0.00155,
                            "cost": {
                                "v": 1,
                                "amount_usd": 0.00155,
                                "basis": "billed",
                                "units": 28.0,
                                "unit": "second",
                                "tool_type": "transcription",
                                "provider": "elevenlabs",
                                "model": "scribe_v2",
                                "usage_record_id": "urec_chunk_0",
                            },
                        },
                        {
                            "chunk_index": 2,
                            "is_flush": True,
                            "text": "Trailing flush.",
                            "billed_secs": 4.2,
                            "cost_usd": 0.00023,
                            "usage_record_id": "urec_flush_2",
                            "cost": {
                                "v": 1,
                                "amount_usd": 0.00023,
                                "basis": "billed",
                                "units": 4.2,
                                "unit": "second",
                                "tool_type": "transcription",
                                "provider": "elevenlabs",
                                "model": "scribe_v2",
                                "usage_record_id": "urec_flush_2",
                            },
                        },
                    ],
                }
            }
        if m == "POST" and p == "/v1/tools/transcriptions/sessions/tsess_bbbb-2222/complete":
            return 200, {
                "result": {
                    "session_id": "tsess_bbbb-2222",
                    "state": "completed",
                    "text": "No flush trailing audio.",
                    "billed_secs_total": 28.0,
                    "cost_usd_total": 0.00155,
                    "chunks": [
                        {
                            "chunk_index": 0,
                            "is_flush": False,
                            "text": "No flush trailing audio.",
                            "billed_secs": 28.0,
                            "cost_usd": 0.00155,
                        }
                    ],
                }
            }
        if m == "POST" and p == "/v1/tools/transcriptions/sessions/tsess_cccc-3333/complete":
            return 200, {
                "result": {
                    "session_id": "tsess_cccc-3333",
                    "state": "completed",
                    "idempotent": True,
                    "text": "Already completed replay.",
                    "billed_secs_total": 32.2,
                    "chunks": [
                        {
                            "chunk_index": 1,
                            "is_flush": True,
                            "text": "Flush.",
                            "billed_secs": 4.2,
                            "cost_usd": 0.00023,
                        }
                    ],
                }
            }
        if m == "GET" and p == "/v1/tools/transcriptions/sessions/tsess_aaaa-1111":
            return 200, {"result": {"session_id": "tsess_aaaa-1111", "state": "completed"}}
        if m == "DELETE" and p == "/v1/tools/transcriptions/sessions/tsess_aaaa-1111":
            return 200, {"result": {"session_id": "tsess_aaaa-1111", "state": "cancelled"}}
        return 404, {"error": "Not found", "code": "session_not_found"}

    upstream = _FakeRadientServer(respond)
    monkeypatch.setenv("RADIENT_API_BASE_URL", upstream.base_url)
    monkeypatch.setenv("RADIENT_API_KEY", "sk-test-radient-key")
    app.state.env_config = EnvConfig(radient_api_base_url=upstream.base_url)
    try:
        # Fresh create returns 201 and honors Idempotency-Key header.
        r_create = await test_app_client.post(
            "/v1/stt/sessions",
            headers={"Idempotency-Key": "take-hdr-1"},
            json={"language": "en-US", "vad_mode": "silero"},
        )
        assert r_create.status_code == 201, r_create.text
        assert r_create.json()["status"] == 201
        assert r_create.json()["result"]["session_id"] == "tsess_aaaa-1111"
        assert upstream.requests[0]["headers"]["idempotency-key"] == "take-hdr-1"

        # Idempotent create replay returns 200.
        r_create_replay = await test_app_client.post(
            "/v1/stt/sessions",
            headers={"Idempotency-Key": "take-replay"},
            json={},
        )
        assert r_create_replay.status_code == 200, r_create_replay.text
        assert r_create_replay.json()["status"] == 200

        # Chunk accepts Idempotency-Key header + session_id form field;
        # extracts provider/model from cost.
        r_chunk0 = await test_app_client.post(
            "/v1/stt/sessions/tsess_aaaa-1111/chunks",
            headers={"Idempotency-Key": "take-1-0"},
            data={"chunk_index": "0", "session_id": "chat-1"},
            files={"file": ("chunk0.webm", b"voiced-chunk-bytes", "audio/webm")},
        )
        assert r_chunk0.status_code == 200, r_chunk0.text
        assert r_chunk0.json()["result"]["text"] == "First thirty seconds."
        assert len(spend_calls) == 1
        assert spend_calls[0]["units"] == 28.0
        assert spend_calls[0]["provider"] == "elevenlabs"
        assert spend_calls[0]["model"] == "scribe_v2"
        assert spend_calls[0]["session_id"] == "chat-1"

        # Idempotent chunk replay emits ZERO spend.
        r_chunk_replay = await test_app_client.post(
            "/v1/stt/sessions/tsess_aaaa-1111/chunks",
            data={"chunk_index": "0", "idempotency_key": "take-1-0", "chat_session_id": "chat-1"},
            files={"file": ("chunk0.webm", b"replay-chunk", "audio/webm")},
        )
        assert r_chunk_replay.status_code == 200
        assert len(spend_calls) == 1

        # Pure silence chunk incurs zero spend -> emit_voice_spend not called.
        r_chunk1 = await test_app_client.post(
            "/v1/stt/sessions/tsess_aaaa-1111/chunks",
            data={"chunk_index": "1", "idempotency_key": "take-1-1"},
            files={"file": ("chunk1.webm", b"silent-chunk", "audio/webm")},
        )
        assert r_chunk1.status_code == 200
        assert len(spend_calls) == 1

        # /complete with PR #782 TranscriptionSessionDetailResponse bills ONLY is_flush=True chunk.
        r_complete = await test_app_client.post(
            "/v1/stt/sessions/tsess_aaaa-1111/complete",
            params={"chat_session_id": "chat-1"},
        )
        assert r_complete.status_code == 200
        assert r_complete.json()["result"]["text"] == "First thirty seconds. Trailing flush."
        assert len(spend_calls) == 2
        assert spend_calls[1]["units"] == 4.2
        assert spend_calls[1]["provider"] == "elevenlabs"
        assert spend_calls[1]["model"] == "scribe_v2"
        assert spend_calls[1]["cost"].usage_record_id == "urec_flush_2"

        # /complete with NO is_flush chunk emits ZERO spend (never bills billed_secs_total).
        r_complete_no_flush = await test_app_client.post(
            "/v1/stt/sessions/tsess_bbbb-2222/complete",
            params={"chat_session_id": "chat-1"},
        )
        assert r_complete_no_flush.status_code == 200
        assert len(spend_calls) == 2

        # /complete with idempotent=True replay emits ZERO spend even if flush chunk present.
        r_complete_replay = await test_app_client.post(
            "/v1/stt/sessions/tsess_cccc-3333/complete",
            params={"chat_session_id": "chat-1"},
        )
        assert r_complete_replay.status_code == 200
        assert len(spend_calls) == 2

        r_get = await test_app_client.get("/v1/stt/sessions/tsess_aaaa-1111")
        assert r_get.status_code == 200
        assert r_get.json()["result"]["state"] == "completed"

        r_del = await test_app_client.delete("/v1/stt/sessions/tsess_aaaa-1111")
        assert r_del.status_code == 200
        assert r_del.json()["result"]["state"] == "cancelled"
    finally:
        upstream.close()


@pytest.mark.asyncio
async def test_stt_sessions_preserves_501_enforces_413_and_rejects_bad_ids(
    test_app_client: Any,
    monkeypatch: pytest.MonkeyPatch,
    _override_store: _FakeAuthStore,
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    def respond(rec: dict[str, Any]) -> tuple[int, Any]:
        if rec["path"].endswith("/tsess_dead-4100/complete"):
            return 410, {"error": "Transcription session expired.", "code": "session_expired"}
        return (
            501,
            {
                "error": "Transcription sessions disabled",
                "code": "transcription_sessions_disabled",
            },
        )

    upstream = _FakeRadientServer(respond)
    monkeypatch.setenv("RADIENT_API_BASE_URL", upstream.base_url)
    monkeypatch.setenv("RADIENT_API_KEY", "sk-test-radient-key")
    app.state.env_config = EnvConfig(radient_api_base_url=upstream.base_url)
    monkeypatch.setattr(stt_sessions, "MAX_SESSION_CHUNK_BYTES", 64)
    try:
        r_501 = await test_app_client.post("/v1/stt/sessions", json={})
        assert r_501.status_code == 501, r_501.text
        assert r_501.json()["detail"]["code"] == "transcription_sessions_disabled"

        # 410 Gone (session_expired) passes through verbatim.
        r_410 = await test_app_client.post("/v1/stt/sessions/tsess_dead-4100/complete")
        assert r_410.status_code == 410, r_410.text
        assert r_410.json()["detail"]["code"] == "session_expired"

        # Invalid session id rejected with 400 before hitting Radient.
        r_bad_id = await test_app_client.get("/v1/stt/sessions/not_a_valid_id")
        assert r_bad_id.status_code == 400
        assert r_bad_id.json()["detail"]["code"] == "invalid_session_id"

        # Oversize chunk rejected with 413 cleanly and formats sub-MiB limit without "0 MiB".
        r_413 = await test_app_client.post(
            "/v1/stt/sessions/tsess_aaaa-1111/chunks",
            data={"chunk_index": "0", "idempotency_key": "k0"},
            files={"file": ("big.webm", b"x" * 128, "audio/webm")},
        )
        assert r_413.status_code == 413
        assert r_413.json()["detail"]["code"] == "payload_too_large"
        assert "64 bytes" in r_413.json()["detail"]["text"]
        assert "0 MiB" not in r_413.json()["detail"]["text"]
        assert stt_routes._format_byte_limit(4096) == "4 KiB"
        assert stt_routes._format_byte_limit(25 * 1024 * 1024) == "25 MiB"
    finally:
        upstream.close()
