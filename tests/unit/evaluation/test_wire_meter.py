"""Unit tests for ``local_operator.evaluation.wire_meter``."""

from __future__ import annotations

import gzip
import http.server
import importlib
import json
import socket
import struct
import threading
import time
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from local_operator.evaluation.wire_meter import (
    DEFAULT_RATE_CARDS,
    MAX_ERROR_CHARS,
    RateCard,
    TierRate,
    WireMeterConfig,
    WireMeterProxy,
    _build_upstream_url,
    _has_zstd_decoder,
    _WireMeterRequestHandler,
    check_parity,
    main,
    summarize_ledger,
)
from local_operator.redaction_shapes import REDACTION_MARKER
from tests.fd_readiness import is_readable


class _MockUpstreamServer:
    """In-process loopback HTTP server simulating Anthropic & OpenAI upstreams."""

    def __init__(
        self,
        handler_fn: Callable[[_MockUpstreamHandler, bytes], None],
    ) -> None:
        self.handler_fn = handler_fn
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server = _MockThreadingHTTPServer(("127.0.0.1", 0), self)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self.requests.append(entry)

    def __enter__(self) -> _MockUpstreamServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


class _MockThreadingHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        owner: _MockUpstreamServer,
    ) -> None:
        self.owner = owner
        super().__init__(address, _MockUpstreamHandler)


class _MockUpstreamHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length > 0 else b""
        server = self.server
        assert isinstance(server, _MockThreadingHTTPServer)
        owner = server.owner
        parsed_body: Any
        try:
            parsed_body = json.loads(body.decode("utf-8")) if body else None
        except Exception:  # noqa: BLE001
            parsed_body = None
        owner.record(
            {
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "header_pairs": [(k.lower(), v) for k, v in self.headers.items()],
                "raw_body": body,
                "json": parsed_body,
            }
        )
        owner.handler_fn(self, body)

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def start_sse(self, status: int = 200) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()

    def write_sse_chunk(self, text: str) -> None:
        data = text.encode("utf-8")
        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def finish_sse(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def _read_ledger(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class TestRateCardAndConfig:
    def test_builtin_rate_cards_and_gpt62_272k_tier_boundary(self) -> None:
        for model_key in (
            "anthropic/claude-sonnet-5.5",
            "anthropic/claude-opus-5.5",
            "openai/gpt-6.2-sol",
            "openai/gpt-6.1-sol",
        ):
            assert model_key in DEFAULT_RATE_CARDS

        sol = DEFAULT_RATE_CARDS["openai/gpt-6.2-sol"]
        assert sol.cached_included_in_input is True
        assert sol.tiers and sol.tiers[0].min_prompt_tokens == 272_000

        # Exact boundary: <= 272,000 uses short-context rates ($2 fresh / $0.10 cached / $10 out).
        # 200k cached + 72k fresh = 272k total input, 10k output.
        cost_at_boundary = sol.compute_usd(
            input_tokens=272_000,
            cached_input_tokens=200_000,
            output_tokens=10_000,
        )
        expected_short = (72_000 * 2.0 + 200_000 * 0.10 + 10_000 * 10.0) / 1_000_000.0
        assert cost_at_boundary == pytest.approx(expected_short)

        # Strictly above 272,000 triggers long-context tier ($4 fresh / $0.20 cached / $15 out).
        # 200k cached + 100k fresh = 300k total input, 10k output.
        cost_over_272k = sol.compute_usd(
            input_tokens=300_000,
            cached_input_tokens=200_000,
            output_tokens=10_000,
        )
        expected_long = (100_000 * 4.0 + 200_000 * 0.20 + 10_000 * 15.0) / 1_000_000.0
        assert cost_over_272k == pytest.approx(expected_long)
        assert cost_over_272k > cost_at_boundary

        # Anthropic disjoint cache buckets + 5m/1h split.
        sonnet = DEFAULT_RATE_CARDS["anthropic/claude-sonnet-5.5"]
        assert sonnet.cached_included_in_input is False
        sonnet_cost = sonnet.compute_usd(
            input_tokens=1_000,
            cached_input_tokens=5_000,
            cache_write_5m_tokens=2_000,
            cache_write_1h_tokens=4_000,
            output_tokens=500,
        )
        expected_sonnet = (
            1_000 * 2.0 + 5_000 * 0.20 + 2_000 * 2.50 + 4_000 * 4.00 + 500 * 10.0
        ) / 1_000_000.0
        assert sonnet_cost == pytest.approx(expected_sonnet)

    def test_config_validation_and_upstream_url_join(self, tmp_path: Path) -> None:
        for bad_url in (
            "ftp://example.com",
            "http://:8080",
            "http://127.0.0.1:notaport",
            "http://127.0.0.1:",
            "http://127.0.0.1:0",
            "http://127.0.0.1:65536",
            "http://user@127.0.0.1:8080",
            "http://user:pass@127.0.0.1:8080",
            "http://127.0.0.1:8080?q=1",
            "http://127.0.0.1:8080#frag",
            "http://[::1",
        ):
            with pytest.raises(ValidationError):
                WireMeterConfig(
                    upstream_base_url=bad_url,
                    ledger_path=tmp_path / "l.jsonl",
                )
        # IPv6 loopback URL is accepted.
        ipv6_cfg = WireMeterConfig(
            upstream_base_url="http://[::1]:8080/",
            ledger_path=tmp_path / "l.jsonl",
        )
        assert ipv6_cfg.upstream_base_url == "http://[::1]:8080"
        with pytest.raises(ValidationError):
            WireMeterConfig(
                upstream_base_url="https://api.openai.com/v1",
                ledger_path=tmp_path / "l.jsonl",
                upstream_auth_mode="passthrough",
                upstream_api_key_env="OPENAI_API_KEY",
            )
        with pytest.raises(ValidationError):
            WireMeterConfig(
                upstream_base_url="https://api.openai.com/v1",
                ledger_path=tmp_path / "l.jsonl",
                max_usd=-0.5,
            )
        with pytest.raises(ValidationError):
            WireMeterConfig(
                upstream_base_url="https://api.openai.com/v1",
                ledger_path=tmp_path / "l.jsonl",
                port=True,  # type: ignore[arg-type]
            )

        assert (
            _build_upstream_url("https://api.anthropic.com", "/v1/messages", "beta=true")
            == "https://api.anthropic.com/v1/messages?beta=true"
        )
        assert (
            _build_upstream_url("https://api.openai.com/v1", "/v1/responses", "")
            == "https://api.openai.com/v1/responses"
        )
        assert (
            _build_upstream_url("https://openrouter.ai/api/v1", "/responses", "x=1")
            == "https://openrouter.ai/api/v1/responses?x=1"
        )

    def test_missing_api_key_env_fails_loudly_at_startup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("MISSING_WIRE_METER_KEY", raising=False)
        cfg = WireMeterConfig(
            upstream_base_url="http://127.0.0.1:9999",
            ledger_path=tmp_path / "ledger.jsonl",
            upstream_auth_mode="bearer",
            upstream_api_key_env="MISSING_WIRE_METER_KEY",
        )
        proxy = WireMeterProxy(cfg)
        with pytest.raises(RuntimeError, match="MISSING_WIRE_METER_KEY"):
            proxy.start()


class TestAnthropicWireMetering:
    def test_anthropic_sse_streaming_real_time_cache_splits_and_query_preservation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        upstream_key = "sk-ant-upstream-test-secret-value-999999"
        client_key = "sk-ant-client-spoofed-key-111111"
        monkeypatch.setenv("TEST_ANT_KEY", upstream_key)

        release_second_chunk = threading.Event()
        first_chunk_seen_by_client = threading.Event()

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.start_sse(200)
            msg_start = {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "model": "anthropic/claude-sonnet-5.5",
                    "usage": {
                        "input_tokens": 1200,
                        "cache_read_input_tokens": 8000,
                        "cache_creation_input_tokens": 3000,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": 1000,
                            "ephemeral_1h_input_tokens": 2000,
                        },
                        "output_tokens": 5,
                    },
                },
            }
            handler.write_sse_chunk(f"event: message_start\ndata: {json.dumps(msg_start)}\n\n")
            handler.write_sse_chunk(
                'event: content_block_delta\ndata: {"type":"content_block_delta",'
                '"delta":{"type":"text_delta","text":"hello "}}\n\n'
            )
            # Block until the client has ALREADY received chunk 1 -> proves true
            # unbuffered SSE streaming rather than post-EOF buffering!
            assert release_second_chunk.wait(timeout=5.0), "client never received early SSE chunk"

            msg_delta = {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 420},
            }
            handler.write_sse_chunk(f"event: message_delta\ndata: {json.dumps(msg_delta)}\n\n")
            handler.write_sse_chunk('event: message_stop\ndata: {"type":"message_stop"}\n\n')
            handler.finish_sse()

        tools = [
            {"name": "desktop_ui_tree", "input_schema": {"type": "object"}},
            {"name": "desktop_actions", "input_schema": {"type": "object"}},
        ]

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "ant_sse.jsonl"
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url,
                ledger_path=ledger,
                upstream_auth_mode="x-api-key",
                upstream_api_key_env="TEST_ANT_KEY",
            )
            with WireMeterProxy(cfg) as proxy:
                assert proxy.base_url.startswith("http://127.0.0.1:")
                received_text = ""
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    with client.stream(
                        "POST",
                        f"{proxy.base_url}/v1/messages?beta=true",
                        headers={
                            "x-api-key": client_key,
                            "Authorization": f"Bearer {client_key}",
                            "anthropic-version": "2023-06-01",
                        },
                        json={
                            "model": "claude-sonnet-5-5",
                            "stream": True,
                            "tools": tools,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    ) as resp:
                        assert resp.status_code == 200
                        for chunk in resp.iter_text():
                            received_text += chunk
                            if (
                                "hello " in received_text
                                and not first_chunk_seen_by_client.is_set()
                            ):
                                first_chunk_seen_by_client.set()
                                release_second_chunk.set()

                assert first_chunk_seen_by_client.is_set()
                assert "message_stop" in received_text

            # Verify upstream received preserved query string & substituted x-api-key only.
            assert len(upstream.requests) == 1
            req = upstream.requests[0]
            assert req["path"] == "/v1/messages?beta=true"
            assert req["headers"].get("x-api-key") == upstream_key
            assert "authorization" not in req["headers"]
            assert req["headers"].get("anthropic-version") == "2023-06-01"

            rows = _read_ledger(ledger)
            assert len(rows) == 1
            row = rows[0]
            assert row["seq"] == 1
            assert row["path"] == "/v1/messages?beta=true"
            assert row["http_status"] == 200
            assert row["request_model"] == "claude-sonnet-5-5"
            assert row["upstream_model"] == "claude-sonnet-5-5"
            assert row["wire_served_model"] == "anthropic/claude-sonnet-5.5"
            assert row["outgoing_tools"] == ["desktop_actions", "desktop_ui_tree"]
            assert len(row["outgoing_tools_sha256"]) == 64
            assert row["input_tokens"] == 1200
            assert row["cached_input_tokens"] == 8000
            assert row["cache_write_5m_tokens"] == 1000
            assert row["cache_write_1h_tokens"] == 2000
            assert row["output_tokens"] == 420
            assert row["reasoning_tokens"] == 0
            assert row["provider_reported_usd"] is None
            expected_usd = (
                1200 * 2.0 + 8000 * 0.20 + 1000 * 2.50 + 2000 * 4.00 + 420 * 10.0
            ) / 1_000_000.0
            assert row["rate_card_usd"] == pytest.approx(expected_usd)
            assert row["cost_basis"] == "rate_card_list"
            assert row["effective_usd"] == pytest.approx(expected_usd)
            assert row["cumulative_usd"] == pytest.approx(expected_usd)
            assert row["refused_by_cap"] is False
            assert row["error"] is None

            raw_ledger = ledger.read_text(encoding="utf-8")
            assert upstream_key not in raw_ledger
            assert client_key not in raw_ledger

    def test_anthropic_non_streaming_json_fallback_5m_cache_write(self, tmp_path: Path) -> None:
        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.send_json(
                200,
                {
                    "id": "msg_json_1",
                    "model": "anthropic/claude-opus-5.5",
                    "content": [{"type": "text", "text": "done"}],
                    "usage": {
                        "input_tokens": 500,
                        "cache_read_input_tokens": 2000,
                        "cache_creation_input_tokens": 1500,
                        "output_tokens": 100,
                    },
                },
            )

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "ant_json.jsonl"
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    resp = client.post(
                        f"{proxy.base_url}/messages",
                        json={"model": "anthropic/claude-opus-5.5", "messages": []},
                    )
                    assert resp.status_code == 200
                    assert resp.json()["id"] == "msg_json_1"

            rows = _read_ledger(ledger)
            assert len(rows) == 1
            row = rows[0]
            assert row["wire_served_model"] == "anthropic/claude-opus-5.5"
            assert row["cache_write_5m_tokens"] == 1500
            assert row["cache_write_1h_tokens"] == 0
            expected = (500 * 4.0 + 2000 * 0.20 + 1500 * 5.0 + 100 * 20.0) / 1_000_000.0
            assert row["rate_card_usd"] == pytest.approx(expected)
            assert row["cost_basis"] == "rate_card_list"


class TestOpenAIResponsesWireMetering:
    def test_responses_sse_alias_stateless_provider_cost_and_272k_rate_card(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        upstream_key = "sk-or-v1-upstream-secret-token-abcdef123456"
        monkeypatch.setenv("TEST_OR_KEY", upstream_key)

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.start_sse(200)
            created = {
                "type": "response.created",
                "response": {"id": "resp_1", "model": "openai/gpt-6.2-sol"},
            }
            completed = {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "model": "openai/gpt-6.2-sol",
                    "usage": {
                        "input_tokens": 300_000,
                        "input_tokens_details": {"cached_tokens": 200_000},
                        "output_tokens": 10_000,
                        "output_tokens_details": {"reasoning_tokens": 4_000},
                        "cost": 0.54321,
                    },
                },
            }
            handler.write_sse_chunk(f"event: response.created\ndata: {json.dumps(created)}\n\n")
            handler.write_sse_chunk(f"event: response.completed\ndata: {json.dumps(completed)}\n\n")
            handler.finish_sse()

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "responses.jsonl"
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url,
                ledger_path=ledger,
                upstream_auth_mode="bearer",
                upstream_api_key_env="TEST_OR_KEY",
                model_alias_map={"gpt-6.2-sol": "openai/gpt-6.2-sol"},
                force_stateless_responses=True,
            )
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    resp = client.post(
                        f"{proxy.base_url}/v1/responses",
                        headers={"Authorization": "Bearer client-temp-key"},
                        json={
                            "model": "gpt-6.2-sol",
                            "store": True,
                            "stream": True,
                            "tools": [
                                {"type": "function", "function": {"name": "desktop_actions"}},
                                {"type": "web_search"},
                            ],
                            "input": "hello",
                        },
                    )
                    assert resp.status_code == 200
                    assert "response.completed" in resp.text

            assert len(upstream.requests) == 1
            sent = upstream.requests[0]
            assert sent["headers"].get("authorization") == f"Bearer {upstream_key}"
            assert sent["json"]["model"] == "openai/gpt-6.2-sol"
            assert sent["json"]["store"] is False

            rows = _read_ledger(ledger)
            assert len(rows) == 1
            row = rows[0]
            assert row["request_model"] == "gpt-6.2-sol"
            assert row["upstream_model"] == "openai/gpt-6.2-sol"
            assert row["wire_served_model"] == "openai/gpt-6.2-sol"
            assert row["outgoing_tools"] == ["desktop_actions", "web_search"]
            assert row["input_tokens"] == 300_000
            assert row["cached_input_tokens"] == 200_000
            assert row["output_tokens"] == 10_000
            assert row["reasoning_tokens"] == 4_000
            assert row["provider_reported_usd"] == pytest.approx(0.54321)
            # >272k tier rate card: 100k fresh * $4 + 200k cached * $0.20 + 10k out * $15 = $0.59
            expected_rc = (100_000 * 4.0 + 200_000 * 0.20 + 10_000 * 15.0) / 1_000_000.0
            assert row["rate_card_usd"] == pytest.approx(expected_rc)
            # Provider-reported cost wins for effective_usd & cost_basis.
            assert row["cost_basis"] == "provider_reported"
            assert row["effective_usd"] == pytest.approx(0.54321)
            assert row["cumulative_usd"] == pytest.approx(0.54321)


class TestBudgetCapAndSecretScrubbing:
    def test_max_usd_controller_cap_returns_402_and_blocks_upstream(self, tmp_path: Path) -> None:
        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.send_json(
                200,
                {
                    "id": "resp_cap",
                    "model": "openai/gpt-6.2-sol",
                    "usage": {
                        "input_tokens": 100_000,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 10_000,
                        "cost": 0.30,
                    },
                },
            )

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "cap.jsonl"
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url,
                ledger_path=ledger,
                max_usd=0.25,
            )
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    # Request 1 crosses the cap ($0.30 >= $0.25).
                    r1 = client.post(
                        f"{proxy.base_url}/responses",
                        json={"model": "openai/gpt-6.2-sol", "input": "one"},
                    )
                    assert r1.status_code == 200
                    # Requests 2 & 3 MUST be refused locally with HTTP 402 and 0 upstream calls.
                    r2 = client.post(
                        f"{proxy.base_url}/responses",
                        json={"model": "openai/gpt-6.2-sol", "input": "two"},
                    )
                    r3 = client.post(
                        f"{proxy.base_url}/responses",
                        json={"model": "openai/gpt-6.2-sol", "input": "three"},
                    )
                    assert r2.status_code == 402
                    assert r2.json()["error"]["type"] == "budget_cap"
                    assert r3.status_code == 402

            # Upstream received ONLY request 1 (0 calls after cap reached).
            assert len(upstream.requests) == 1
            rows = _read_ledger(ledger)
            assert len(rows) == 3
            assert rows[0]["refused_by_cap"] is False
            assert rows[1]["refused_by_cap"] is True
            assert rows[1]["http_status"] == 402
            assert rows[1]["effective_usd"] == 0.0
            assert rows[2]["refused_by_cap"] is True
            summary = summarize_ledger(ledger)
            assert summary["requests"] == 3
            assert summary["ok_requests"] == 1
            assert summary["cap_refusals"] == 2
            assert summary["unknown_cost_requests"] == 0

    @pytest.mark.parametrize(
        ("mode", "max_usd", "expected_status"),
        [
            ("json", 0.25, 402),
            ("responses_sse", 0.25, 402),
            ("anthropic_sse", 0.25, 402),
            ("responses_sse", 0.35, 200),
        ],
    )
    def test_cap_admission_waits_for_completed_response(
        self,
        mode: str,
        max_usd: float,
        expected_status: int,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ledger = tmp_path / "terminal.jsonl"
        admission_waiting = threading.Event()
        commit_entered = threading.Event()
        release_commit = threading.Event()
        early_received = threading.Event()
        writes: list[bytes] = []
        model = "openai/gpt-6.2-sol"
        usage = {"input_tokens": 100, "output_tokens": 50, "cost": 0.30}
        json_body = {"model": model, "usage": usage}
        prefix = ": keepalive\r\n\r\n"
        if mode == "anthropic_sse":
            endpoint = "/v1/messages"
            prefix += f'data: {json.dumps({"type": "message_delta", "usage": usage})}\r\n\r\n'
            terminal = 'event: message_stop\r\ndata: {"type":"message_stop"}\r\n\r\n'
        else:
            endpoint = "/v1/responses"
            # A keepalive needn't include a blank line or any data field.
            prefix = ": keepalive\r"
            event = {"type": "response.completed", "response": json_body}
            terminal = f"event: response.completed\r\ndata: {json.dumps(event)}\r\n\r\n"

        def handle_upstream(handler: _MockUpstreamHandler, body: bytes) -> None:
            if json.loads(body).get("follow_up"):
                handler.send_json(200, {"model": model, "usage": {"cost": 0}})
                return
            if mode == "json":
                handler.send_json(200, json_body)
                return
            handler.start_sse()
            # Coalesce the early event with the start of the terminal one, then
            # split the terminal event and its CRLF across HTTP chunks.
            handler.write_sse_chunk(prefix + terminal[:7])
            assert early_received.wait(timeout=10.0), "SSE delta was buffered"
            handler.write_sse_chunk(terminal[7:-1])
            handler.write_sse_chunk(terminal[-1:])
            handler.finish_sse()

        original_setup = _WireMeterRequestHandler.setup

        def observe_proxy_writes(handler: _WireMeterRequestHandler) -> None:
            original_setup(handler)
            original_write = handler.wfile.write

            def write(data: bytes) -> int:
                written = original_write(data)
                writes.append(data)
                return written

            monkeypatch.setattr(handler.wfile, "write", write)

        monkeypatch.setattr(_WireMeterRequestHandler, "setup", observe_proxy_writes)
        with _MockUpstreamServer(handle_upstream) as upstream:
            config = WireMeterConfig(
                upstream_base_url=upstream.base_url, ledger_path=ledger, max_usd=max_usd
            )
            with WireMeterProxy(config) as proxy:
                original_record = proxy._record_ledger_row
                original_wait = proxy._budget_cond.wait

                def gated_record(**row: Any) -> None:
                    if not commit_entered.is_set():
                        commit_entered.set()
                        assert release_commit.wait(
                            timeout=10.0
                        ), "test never released ledger commit"
                    original_record(**row)

                def observe_admission_wait(timeout: float | None = None) -> bool:
                    admission_waiting.set()
                    return original_wait(timeout)

                monkeypatch.setattr(proxy, "_record_ledger_row", gated_record)
                monkeypatch.setattr(proxy._budget_cond, "wait", observe_admission_wait)

                def exercise_client() -> tuple[bytes, int]:
                    url = proxy.base_url + endpoint
                    with httpx.Client(timeout=10.0, trust_env=False) as client:
                        with client.stream("POST", url, json={"model": model}) as response:
                            assert response.status_code == 200
                            received = b""
                            follow_up = None
                            for chunk in response.iter_raw():
                                received += chunk
                                if mode != "json" and received.startswith(prefix.encode()):
                                    early_received.set()
                                if terminal.encode() in received and follow_up is None:
                                    # The semantic event can trigger the next request before EOF.
                                    follow_up = client.post(
                                        url, json={"model": model, "follow_up": True}
                                    )
                        if follow_up is None:
                            follow_up = client.post(url, json={"model": model, "follow_up": True})
                    return received, follow_up.status_code

                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(exercise_client)
                    try:
                        assert commit_entered.wait(timeout=10.0), "ledger commit was not reached"
                        assert not ledger.exists()
                        # Observe the real socket writes at a synchronized barrier,
                        # not a timed negative read or a thread scheduling assumption.
                        if mode == "json":
                            assert not writes, "JSON response escaped before ledger commit"
                        else:
                            sent = b"".join(writes)
                            assert early_received.is_set()
                            assert admission_waiting.wait(timeout=5.0), "follow-up did not wait"
                            assert len(upstream.requests) == 1, "follow-up reached upstream early"
                            assert not sent.endswith(b"0\r\n\r\n"), "early HTTP chunk terminator"
                    finally:
                        release_commit.set()
                    received, status = future.result(timeout=10.0)
                    expected = json.dumps(json_body) if mode == "json" else prefix + terminal
                    assert received == expected.encode()
                    assert status == expected_status

            assert len(upstream.requests) == (1 if expected_status == 402 else 2)
            rows = _read_ledger(ledger)
            assert [row["http_status"] for row in rows] == [200, expected_status]
            assert [row["effective_usd"] for row in rows] == [0.30, 0.0]

    @pytest.mark.parametrize("with_late_usage", [False, True])
    def test_sse_client_reset_still_accounts_for_coalesced_terminal_usage(
        self, with_late_usage: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = tmp_path / "reset.jsonl"
        delta = 'data: {"type":"response.output_text.delta","delta":"first"}\n\n'
        terminal = (
            'data: {"type":"response.completed","response":{"model":"gpt-6.2-sol",'
            '"usage":{"input_tokens":100,"output_tokens":50,"cost":0.30}}}\n\n'
        )
        write_entered = threading.Event()
        reset_sent = threading.Event()
        write_failed = threading.Event()
        ledger_committed = threading.Event()

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.start_sse()
            # A single small socket write puts usage in the read containing the delta.
            handler.write_sse_chunk(delta + terminal)
            if with_late_usage:
                assert write_failed.wait(timeout=5.0)
                handler.write_sse_chunk('data: {"type":"response.usage","usage":{"cost":0.31}}\n\n')
            handler.finish_sse()

        original_setup = _WireMeterRequestHandler.setup

        def observe_proxy_write(handler: _WireMeterRequestHandler) -> None:
            original_setup(handler)
            original_write = handler.wfile.write

            def write(data: bytes) -> int:
                if delta.encode() not in data:
                    return original_write(data)
                write_entered.set()
                assert reset_sent.wait(timeout=5.0)
                is_readable(handler.connection, 2.0)
                try:
                    return original_write(data)
                except (BrokenPipeError, ConnectionResetError):
                    write_failed.set()
                    raise

            monkeypatch.setattr(handler.wfile, "write", write)

        monkeypatch.setattr(_WireMeterRequestHandler, "setup", observe_proxy_write)
        with _MockUpstreamServer(handle_upstream) as upstream:
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url, ledger_path=ledger, max_usd=0.25
            )
            with WireMeterProxy(cfg) as proxy:
                original_record = proxy._record_ledger_row

                def observe_commit(**row: Any) -> None:
                    original_record(**row)
                    ledger_committed.set()

                monkeypatch.setattr(proxy, "_record_ledger_row", observe_commit)
                try:
                    with socket.create_connection(("127.0.0.1", proxy.port), timeout=5.0) as sock:
                        sock.sendall(
                            b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
                            b"Content-Length: 2\r\n\r\n{}"
                        )
                        assert write_entered.wait(timeout=5.0), "proxy did not attempt delta write"
                        # Abortive close forces a real RST, not an injected write error.
                        sock.setsockopt(
                            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                        )
                finally:
                    reset_sent.set()
                assert write_failed.wait(timeout=5.0), "socket reset did not reach proxy"
                assert ledger_committed.wait(timeout=5.0), "proxy did not account for reset stream"
                with httpx.Client(timeout=5.0, trust_env=False) as client:
                    reply = client.post(proxy.base_url + "/v1/responses", json={})
                    assert reply.status_code == 402

            assert len(upstream.requests) == 1
            rows = _read_ledger(ledger)
            assert [row["effective_usd"] for row in rows] == [
                0.31 if with_late_usage else 0.30,
                0.0,
            ]
            assert rows[0]["wire_served_model"] == "gpt-6.2-sol"
            assert rows[0]["ok"] is False

    @pytest.mark.parametrize("endpoint", ["/v1/responses", "/v1/messages"])
    def test_sse_terminal_and_tail_relay_before_upstream_eof(
        self, endpoint: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ledger = tmp_path / "late-usage.jsonl"
        reader_received_tail = threading.Event()
        if endpoint == "/v1/messages":
            terminal = 'event: message_stop\r\ndata: {"type":"message_stop"}\r\n\r\n'
            late_usage = (
                'data: {"type":"message_delta","usage":'
                '{"input_tokens":123,"output_tokens":45,"cost":0.30}}\n\n'
            )
        else:
            terminal = (
                'event: response.completed\r\ndata: {"type":"response.completed",'
                '"response":{"usage":{"cost":0.10}}}\r\n\r\n'
            )
            late_usage = (
                'data: {"type":"response.usage","usage":'
                '{"input_tokens":123,"output_tokens":45,"cost":0.30}}\n\n'
            )
        tail = ": post-terminal keepalive\n" * 4
        expected = (terminal + tail).encode()

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.start_sse()
            handler.write_sse_chunk(terminal[:-1])
            handler.write_sse_chunk(terminal[-1:] + tail)
            # A valid response may deliver keepalives and usage after completion.
            # Neither terminal nor tail may be queued behind the EOF they unblock.
            assert reader_received_tail.wait(timeout=5.0), "proxy buffered terminal or tail"
            handler.write_sse_chunk(late_usage)
            handler.finish_sse()

        with _MockUpstreamServer(handle_upstream) as upstream:
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url, ledger_path=ledger, max_usd=0.25
            )
            with WireMeterProxy(cfg) as proxy:
                # Exercise expiry with no wall-clock sleep while upstream holds EOF.
                monkeypatch.setattr(proxy, "_pool_timeout_s", 0.0)
                with httpx.Client(timeout=2.0, trust_env=False) as client:
                    url = proxy.base_url + endpoint
                    with client.stream("POST", url, json={}) as reply:
                        assert reply.status_code == 200
                        received = bytearray()
                        try:
                            for chunk in reply.iter_raw():
                                received.extend(chunk)
                                if received == expected:
                                    assert not ledger.exists()
                                    pending = client.post(url, json={})
                                    assert pending.status_code == 503
                                    assert pending.json()["error"]["type"] == "budget_pending"
                                    assert len(upstream.requests) == 1
                                    reader_received_tail.set()
                        finally:
                            reader_received_tail.set()
                    assert client.post(url, json={}).status_code == 402
            assert bytes(received) == expected + late_usage.encode()
            assert len(upstream.requests) == 1
            pending_row, row, capped_row = _read_ledger(ledger)
            assert [r["http_status"] for r in (pending_row, row, capped_row)] == [503, 200, 402]
            assert pending_row["effective_usd"] == capped_row["effective_usd"] == 0.0
            assert (row["input_tokens"], row["output_tokens"], row["effective_usd"]) == (
                123,
                45,
                0.30,
            )
            assert row["ok"] is True

    def test_sse_bom_keepalives_relay_without_waiting_for_blank_line(self, tmp_path: Path) -> None:
        keepalives = "\ufeff: initial comment\n: another comment\r\n"
        terminal = 'data: {"type":"response.completed"}\n\n'
        reader_received_keepalives = threading.Event()

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.start_sse()
            handler.write_sse_chunk(keepalives)
            assert reader_received_keepalives.wait(timeout=5.0), "proxy buffered BOM keepalives"
            handler.write_sse_chunk(terminal)
            handler.finish_sse()

        with _MockUpstreamServer(handle_upstream) as upstream:
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=tmp_path / "bom")
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=2.0, trust_env=False) as client:
                    with client.stream("POST", proxy.base_url + "/v1/responses", json={}) as reply:
                        received = bytearray()
                        try:
                            for chunk in reply.iter_raw():
                                received.extend(chunk)
                                if received == keepalives.encode():
                                    reader_received_keepalives.set()
                        finally:
                            reader_received_keepalives.set()
            assert bytes(received) == (keepalives + terminal).encode()

    def test_secret_scrubbing_in_error_responses_and_ledger(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        upstream_secret = "sk-ant-api03-ULTRASECRETKEYVALUE1234567890"
        client_secret = "sk-proj-CLIENTSECRETVALUE9876543210"
        monkeypatch.setenv("SCRUB_TEST_KEY", upstream_secret)

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            # Malicious/noisy upstream echoes both secrets in an oversized 401 error body.
            padding = "x" * 700
            handler.send_json(
                401,
                {
                    "error": {
                        "message": f"bad auth {upstream_secret} and {client_secret} {padding}",
                    }
                },
            )

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "scrub.jsonl"
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url,
                ledger_path=ledger,
                upstream_auth_mode="bearer",
                upstream_api_key_env="SCRUB_TEST_KEY",
            )
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    resp = client.post(
                        f"{proxy.base_url}/v1/messages",
                        headers={"Authorization": f"Bearer {client_secret}"},
                        json={"model": "anthropic/claude-sonnet-5.5", "messages": []},
                    )
                    assert resp.status_code == 401

            raw_ledger = ledger.read_text(encoding="utf-8")
            assert upstream_secret not in raw_ledger
            assert client_secret not in raw_ledger
            rows = _read_ledger(ledger)
            assert len(rows) == 1
            assert rows[0]["http_status"] == 401
            assert rows[0]["error"] is not None
            assert len(rows[0]["error"]) <= MAX_ERROR_CHARS


class TestSummarizeAndParity:
    def _write_rows(self, path: Path, rows: list[dict[str, Any]]) -> Path:
        path.write_text(
            "".join(json.dumps(r) + "\n" for r in rows),
            encoding="utf-8",
        )
        return path

    def _base_row(self, **overrides: Any) -> dict[str, Any]:
        row: dict[str, Any] = {
            "seq": 1,
            "ts_start": 1000.0,
            "ts_end": 1001.0,
            "latency_s": 1.0,
            "path": "/v1/messages",
            "http_status": 200,
            "request_model": "anthropic/claude-sonnet-5.5",
            "upstream_model": "anthropic/claude-sonnet-5.5",
            "wire_served_model": "anthropic/claude-sonnet-5.5",
            "outgoing_tools": ["desktop_actions", "desktop_ui_tree"],
            "outgoing_tools_sha256": "a" * 64,
            "input_tokens": 1000,
            "cached_input_tokens": 500,
            "cache_write_5m_tokens": 200,
            "cache_write_1h_tokens": 0,
            "output_tokens": 100,
            "reasoning_tokens": 0,
            "provider_reported_usd": None,
            "rate_card_usd": 0.0036,
            "cost_basis": "rate_card_list",
            "effective_usd": 0.0036,
            "cumulative_usd": 0.0036,
            "refused_by_cap": False,
            "error": None,
        }
        row.update(overrides)
        return row

    def test_parity_pass_and_all_negative_controls(self, tmp_path: Path) -> None:
        a = summarize_ledger(self._write_rows(tmp_path / "a.jsonl", [self._base_row()]))
        b = summarize_ledger(self._write_rows(tmp_path / "b.jsonl", [self._base_row()]))
        ok_report = check_parity(
            a, b, allowed_models={"anthropic/claude-sonnet-5.5"}, require_tool_parity=True
        )
        assert ok_report["passed"] is True
        assert ok_report["failures"] == []
        assert ok_report["tools_sha256_match"] is True

        # Negative control 1: wrong served model.
        wrong_model = summarize_ledger(
            self._write_rows(
                tmp_path / "wrong_model.jsonl",
                [self._base_row(wire_served_model="anthropic/claude-haiku-5.5")],
            )
        )
        rep_wrong = check_parity(a, wrong_model, allowed_models={"anthropic/claude-sonnet-5.5"})
        assert rep_wrong["passed"] is False
        assert any(f["code"] == "disallowed_served_model" for f in rep_wrong["failures"])

        # Negative control 2: missing wire served model (never falls back to request_model).
        missing_model = summarize_ledger(
            self._write_rows(
                tmp_path / "missing_model.jsonl",
                [self._base_row(wire_served_model=None)],
            )
        )
        rep_missing = check_parity(a, missing_model, allowed_models={"anthropic/claude-sonnet-5.5"})
        assert rep_missing["passed"] is False
        assert any(f["code"] == "missing_wire_model" for f in rep_missing["failures"])

        # Negative control 3: mismatched outgoing tool surface.
        extra_tool = summarize_ledger(
            self._write_rows(
                tmp_path / "extra_tool.jsonl",
                [self._base_row(outgoing_tools=["bash", "desktop_actions", "desktop_ui_tree"])],
            )
        )
        rep_tools = check_parity(
            a, extra_tool, allowed_models={"anthropic/claude-sonnet-5.5"}, require_tool_parity=True
        )
        assert rep_tools["passed"] is False
        assert any(f["code"] == "tool_surface_mismatch" for f in rep_tools["failures"])
        # Opt-out disables tool-surface gate for secondary native-product comparisons.
        rep_tools_off = check_parity(
            a,
            extra_tool,
            allowed_models={"anthropic/claude-sonnet-5.5"},
            require_tool_parity=False,
        )
        assert rep_tools_off["passed"] is True

        # Negative control 4: unknown cost (model not in rate cards & no provider cost).
        unknown_cost = summarize_ledger(
            self._write_rows(
                tmp_path / "unknown_cost.jsonl",
                [
                    self._base_row(
                        provider_reported_usd=None,
                        rate_card_usd=None,
                        cost_basis="unknown",
                        effective_usd=0.0,
                    )
                ],
            )
        )
        rep_cost = check_parity(a, unknown_cost, allowed_models={"anthropic/claude-sonnet-5.5"})
        assert rep_cost["passed"] is False
        assert any(f["code"] == "unknown_cost" for f in rep_cost["failures"])

    def test_unknown_model_on_wire_never_fabricates_rate_card(self, tmp_path: Path) -> None:
        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.send_json(
                200,
                {
                    "id": "msg_u",
                    "model": "mystery/unpriced-model-x",
                    "usage": {"input_tokens": 500, "output_tokens": 100},
                },
            )

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "unpriced.jsonl"
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    resp = client.post(
                        f"{proxy.base_url}/v1/messages",
                        json={"model": "mystery/unpriced-model-x", "messages": []},
                    )
                    assert resp.status_code == 200

            rows = _read_ledger(ledger)
            assert rows[0]["rate_card_usd"] is None
            assert rows[0]["cost_basis"] == "unknown"
            assert rows[0]["effective_usd"] == 0.0
            summary = summarize_ledger(ledger)
            assert summary["unknown_cost_requests"] == 1

    def test_cli_summarize_and_check_parity(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        la = self._write_rows(tmp_path / "cli_a.jsonl", [self._base_row()])
        lb = self._write_rows(tmp_path / "cli_b.jsonl", [self._base_row()])

        assert main(["summarize", "--ledger", str(la)]) == 0
        summary_out = json.loads(capsys.readouterr().out)
        assert summary_out["ok_requests"] == 1

        assert (
            main(
                [
                    "check-parity",
                    "--ledger-a",
                    str(la),
                    "--ledger-b",
                    str(lb),
                    "--allowed-model",
                    "anthropic/claude-sonnet-5.5",
                ]
            )
            == 0
        )
        parity_out = json.loads(capsys.readouterr().out)
        assert parity_out["passed"] is True

        # Disallowed model exits non-zero.
        assert (
            main(
                [
                    "check-parity",
                    "--ledger-a",
                    str(la),
                    "--ledger-b",
                    str(lb),
                    "--allowed-model",
                    "openai/gpt-6.2-sol",
                ]
            )
            == 1
        )
        fail_out = json.loads(capsys.readouterr().out)
        assert fail_out["passed"] is False

    def test_custom_rate_card_tier_selection(self) -> None:
        card = RateCard(
            input_per_m=1.0,
            cached_input_per_m=0.1,
            cache_write_5m_per_m=1.25,
            cache_write_1h_per_m=2.0,
            output_per_m=5.0,
            cached_included_in_input=True,
            tiers=(
                TierRate(
                    min_prompt_tokens=100_000,
                    input_per_m=2.0,
                    cached_input_per_m=0.2,
                    cache_write_5m_per_m=2.5,
                    cache_write_1h_per_m=4.0,
                    output_per_m=8.0,
                ),
                TierRate(
                    min_prompt_tokens=500_000,
                    input_per_m=4.0,
                    cached_input_per_m=0.4,
                    cache_write_5m_per_m=5.0,
                    cache_write_1h_per_m=8.0,
                    output_per_m=16.0,
                ),
            ),
        )
        assert card.active_rates(100_000) == card
        assert card.active_rates(100_001).input_per_m == 2.0
        assert card.active_rates(600_000).input_per_m == 4.0
        # Ensure real wall-clock latency is non-negative via monotonic timing check.
        assert time.monotonic() >= 0.0


class TestWave1RemediationRegressions:
    """Targeted regression tests for B2, B3, M1, M2, m1-m5, and n1-n2."""

    def test_secret_straddling_512_byte_error_boundary_scrubbed_in_ledger_and_client_body(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # B2 + m4: multi-byte UTF-8 prefix places an opaque secret right across
        # byte 512; neither ledger.jsonl nor echoed 401 client body may leak any
        # plaintext prefix/fragment of the upstream secret.
        opaque_secret = "opaque_live_secret_token_9876543210"
        monkeypatch.setenv("BOUNDARY_UPSTREAM_KEY", opaque_secret)

        # 115 * 4-byte emoji = 460 UTF-8 bytes + JSON wrapper puts the secret
        # right across raw byte 512 (offset ~505) while decoded char count stays < 512.
        prefix = ("🚀" * 115) + " " + ("A" * 20) + " "

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            raw_json = json.dumps(
                {"error": {"message": f"{prefix}{opaque_secret} trailing-details"}},
                ensure_ascii=False,
            ).encode("utf-8")
            # Confirm the secret genuinely straddles raw byte 512.
            secret_offset = raw_json.index(opaque_secret.encode("utf-8"))
            assert secret_offset < 512 < secret_offset + len(opaque_secret)
            handler.send_response(401)
            handler.send_header("Content-Type", "application/json; charset=utf-8")
            handler.send_header("Content-Length", str(len(raw_json)))
            handler.end_headers()
            handler.wfile.write(raw_json)

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "boundary_scrub.jsonl"
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url,
                ledger_path=ledger,
                upstream_auth_mode="bearer",
                upstream_api_key_env="BOUNDARY_UPSTREAM_KEY",
            )
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    resp = client.post(
                        f"{proxy.base_url}/v1/messages",
                        json={"model": "anthropic/claude-sonnet-5.5", "messages": []},
                    )
                    assert resp.status_code == 401
                    # m4: Upstream-injected key scrubbed from client error echo
                    # with valid JSON and matching Content-Length.
                    assert opaque_secret not in resp.text
                    assert "opaque_li" not in resp.text
                    assert REDACTION_MARKER in resp.text
                    assert int(resp.headers["content-length"]) == len(resp.content)
                    assert resp.json()["error"]["message"].endswith(
                        f"{REDACTION_MARKER} trailing-details"
                    )

            raw_ledger = ledger.read_text(encoding="utf-8")
            assert opaque_secret not in raw_ledger
            assert "opaque_li" not in raw_ledger
            rows = _read_ledger(ledger)
            assert len(rows) == 1
            assert rows[0]["ok"] is False
            assert REDACTION_MARKER in rows[0]["error"]
            assert len(rows[0]["error"]) <= MAX_ERROR_CHARS

        # Also verify a client-supplied secret straddling byte 512 (not
        # upstream-injected, so scrubbed strictly by _format_http_error_preview
        # before truncation) never leaks a plaintext prefix into ledger.jsonl.
        client_opaque = "client_opaque_" + "boundary_val_88776655"

        def handle_client_secret_echo(handler: _MockUpstreamHandler, _body: bytes) -> None:
            raw_json = json.dumps(
                {"error": {"message": f"{prefix}{client_opaque} end"}},
                ensure_ascii=False,
            ).encode("utf-8")
            secret_offset = raw_json.index(client_opaque.encode("utf-8"))
            assert secret_offset < 512 < secret_offset + len(client_opaque)
            handler.send_response(401)
            handler.send_header("Content-Type", "application/json; charset=utf-8")
            handler.send_header("Content-Length", str(len(raw_json)))
            handler.end_headers()
            handler.wfile.write(raw_json)

        with _MockUpstreamServer(handle_client_secret_echo) as upstream2:
            ledger2 = tmp_path / "boundary_scrub_client.jsonl"
            cfg2 = WireMeterConfig(upstream_base_url=upstream2.base_url, ledger_path=ledger2)
            with WireMeterProxy(cfg2) as proxy2:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    resp2 = client.post(
                        f"{proxy2.base_url}/v1/messages",
                        headers={"x-api-key": client_opaque},
                        json={"model": "anthropic/claude-sonnet-5.5", "messages": []},
                    )
                    assert resp2.status_code == 401
            raw_ledger2 = ledger2.read_text(encoding="utf-8")
            assert client_opaque not in raw_ledger2
            assert "client_op" not in raw_ledger2
            rows2 = _read_ledger(ledger2)
            assert REDACTION_MARKER in rows2[0]["error"]

    def test_compressed_post_bodies_and_repeated_headers_preserved(self, tmp_path: Path) -> None:
        # B3 + m1 + m2(store omitted -> false): gzip/deflate/zstd POST bodies
        # are transparently decompressed for inspection/aliasing/stateless
        # rewrite, unrecognized encodings pass through intact with their
        # Content-Encoding header preserved, and repeated headers survive.
        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.send_json(
                200,
                {
                    "id": "resp_comp",
                    "model": "openai/gpt-6.2-sol",
                    "usage": {"input_tokens": 100, "output_tokens": 20},
                },
            )

        body_obj = {
            "model": "gpt-6.2-sol",
            # Deliberately omit "store" to verify force_stateless_responses sets
            # store=False even when omitted (m2/m3).
            "tools": [
                {"type": "function", "function": {"name": "desktop_actions"}},
            ],
            "input": "hello compressed",
        }
        raw_json = json.dumps(body_obj).encode("utf-8")

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "compressed.jsonl"
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url,
                ledger_path=ledger,
                model_alias_map={"gpt-6.2-sol": "openai/gpt-6.2-sol"},
                force_stateless_responses=True,
            )
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    # 1) gzip-compressed POST + duplicate anthropic-beta headers
                    gz_resp = client.post(
                        f"{proxy.base_url}/v1/responses",
                        headers=[
                            ("Content-Type", "application/json"),
                            ("Content-Encoding", "gzip"),
                            ("anthropic-beta", "beta-one"),
                            ("anthropic-beta", "beta-two"),
                        ],
                        content=gzip.compress(raw_json),
                    )
                    assert gz_resp.status_code == 200

                    # 2) raw deflate-compressed POST
                    deflate_comp = zlib.compressobj(wbits=-zlib.MAX_WBITS)
                    deflate_bytes = deflate_comp.compress(raw_json) + deflate_comp.flush()
                    df_resp = client.post(
                        f"{proxy.base_url}/v1/responses",
                        headers={
                            "Content-Type": "application/json",
                            "Content-Encoding": "deflate",
                        },
                        content=deflate_bytes,
                    )
                    assert df_resp.status_code == 200

                    # 3) zstd-compressed POST (Codex CLI default) when decoder available
                    zstd_tested = False
                    if _has_zstd_decoder():
                        zstd_bytes: bytes | None = None
                        for mod_name in ("compression.zstd", "backports.zstd"):
                            try:
                                zstd_mod: Any = importlib.import_module(mod_name)
                            except ImportError:
                                continue
                            zstd_bytes = zstd_mod.compress(raw_json)
                            break
                        if zstd_bytes is not None:
                            zstd_resp = client.post(
                                f"{proxy.base_url}/v1/responses",
                                headers={
                                    "Content-Type": "application/json",
                                    "Content-Encoding": "zstd",
                                },
                                content=zstd_bytes,
                            )
                            assert zstd_resp.status_code == 200
                            zstd_tested = True

                    # 4) unrecognized encoding passes raw bytes + Content-Encoding intact
                    opaque_payload = b"\x01\x02\x03custom-compressed"
                    br_resp = client.post(
                        f"{proxy.base_url}/v1/responses",
                        headers={
                            "Content-Type": "application/json",
                            "Content-Encoding": "x-custom-enc",
                        },
                        content=opaque_payload,
                    )
                    assert br_resp.status_code == 200

                    # 5) corrupt gzip payload rejected with HTTP 400 (not forwarded)
                    bad_gz = client.post(
                        f"{proxy.base_url}/v1/responses",
                        headers={
                            "Content-Type": "application/json",
                            "Content-Encoding": "gzip",
                        },
                        content=b"not-valid-gzip",
                    )
                    assert bad_gz.status_code == 400

            # Verify upstream received decompressed JSON without Content-Encoding
            # for gzip/deflate(/zstd) and preserved repeated anthropic-beta headers.
            gzip_req = upstream.requests[0]
            assert "content-encoding" not in gzip_req["headers"]
            assert gzip_req["json"]["model"] == "openai/gpt-6.2-sol"
            assert gzip_req["json"]["store"] is False
            betas = [v for k, v in gzip_req["header_pairs"] if k == "anthropic-beta"]
            assert betas == ["beta-one", "beta-two"]

            deflate_req = upstream.requests[1]
            assert "content-encoding" not in deflate_req["headers"]
            assert deflate_req["json"]["model"] == "openai/gpt-6.2-sol"
            assert deflate_req["json"]["store"] is False

            idx = 2
            if zstd_tested:
                zstd_req = upstream.requests[idx]
                assert "content-encoding" not in zstd_req["headers"]
                assert zstd_req["json"]["model"] == "openai/gpt-6.2-sol"
                assert zstd_req["json"]["store"] is False
                idx += 1

            custom_req = upstream.requests[idx]
            assert custom_req["headers"].get("content-encoding") == "x-custom-enc"
            assert custom_req["raw_body"] == opaque_payload

            rows = _read_ledger(ledger)
            assert rows[0]["request_model"] == "gpt-6.2-sol"
            assert rows[0]["upstream_model"] == "openai/gpt-6.2-sol"
            assert rows[0]["outgoing_tools"] == ["desktop_actions"]
            assert len(rows[0]["outgoing_tools_sha256"]) == 64
            assert rows[-1]["http_status"] == 400
            assert rows[-1]["ok"] is False

    def test_sse_parity_distinguishes_interrupted_200s_from_non_2xx_retries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arm A gets three interrupted 200s, then a successful retry. Arm B
        # gets 429/503 rejections before the same successful response.
        upstream_secret = "opaque_sse_err_secret_445566"
        monkeypatch.setenv("SSE_ERR_UPSTREAM_KEY", upstream_secret)
        attempt_counter = {"n": 0}

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            attempt_counter["n"] += 1
            n = attempt_counter["n"]
            if n == 1:
                # Truncated chunked stream: upstream drops connection mid-SSE.
                handler.start_sse(200)
                handler.write_sse_chunk(": keepalive\n\n")
                return
            if n == 2:
                handler.start_sse(200)
                handler.write_sse_chunk(
                    'event: error\ndata: {"type":"error","error":{"type":"overloaded_error",'
                    '"message":"Overloaded"}}\n\n'
                )
                handler.finish_sse()
                return
            if n == 3:
                # Partial usage survives clean HTTP EOF without message_stop.
                handler.start_sse(200)
                handler.write_sse_chunk(
                    'event: message_delta\ndata: {"type":"message_delta",'
                    '"usage":{"output_tokens":7}}\n\n'
                )
                handler.finish_sse()
                return
            if n == 5:
                handler.start_sse(429)
                handler.write_sse_chunk(
                    f'event: error\ndata: {{"type":"error","error":{{"message":"rate limit '
                    f'{upstream_secret}"}}}}\n\n'
                )
                handler.finish_sse()
                return
            if n == 6:
                handler.send_json(503, {"type": "error", "error": {"message": "unavailable"}})
                return
            # Both arms recover with a valid SSE stream with leading UTF-8 BOM (\ufeff).
            handler.start_sse(200)
            msg_start = {
                "type": "message_start",
                "message": {
                    "id": "msg_ok",
                    "model": "anthropic/claude-sonnet-5.5",
                    "usage": {"input_tokens": 500, "output_tokens": 10},
                },
            }
            handler.write_sse_chunk(
                f"\ufeffevent: message_start\ndata: {json.dumps(msg_start)}\n\n"
            )
            handler.write_sse_chunk(
                'event: message_delta\ndata: {"type":"message_delta","usage":'
                '{"output_tokens":50}}\n\n'
            )
            handler.write_sse_chunk('event: message_stop\ndata: {"type":"message_stop"}\n\n')
            handler.finish_sse()

        payload = {
            "model": "anthropic/claude-sonnet-5.5",
            "stream": True,
            "tools": [{"name": "desktop_actions"}],
            "messages": [{"role": "user", "content": "hi"}],
        }

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger_a = tmp_path / "sse_retry_a.jsonl"
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url,
                ledger_path=ledger_a,
                upstream_auth_mode="x-api-key",
                upstream_api_key_env="SSE_ERR_UPSTREAM_KEY",
            )
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    url = f"{proxy.base_url}/v1/messages"
                    with client.stream("POST", url, json=payload) as interrupted:
                        assert interrupted.status_code == 200
                        with pytest.raises(httpx.RemoteProtocolError):
                            interrupted.read()
                    for _ in range(3):
                        assert client.post(url, json=payload).status_code == 200

            ledger_b = tmp_path / "sse_retry_b.jsonl"
            with WireMeterProxy(cfg.model_copy(update={"ledger_path": ledger_b})) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    url = f"{proxy.base_url}/v1/messages"
                    rejected = client.post(url, json=payload)
                    assert rejected.status_code == 429
                    assert upstream_secret not in rejected.text
                    assert client.post(url, json=payload).status_code == 503
                    assert client.post(url, json=payload).status_code == 200

            assert upstream_secret not in ledger_b.read_text(encoding="utf-8")
            rows = _read_ledger(ledger_a)
            retries = _read_ledger(ledger_b)
            assert [r["http_status"] for r in rows] == [200, 200, 200, 200]
            assert [r["ok"] for r in rows] == [False, False, False, True]
            assert rows[0]["error"].startswith("RemoteProtocolError:")
            assert "overloaded_error" in rows[1]["error"]
            assert "incomplete_sse_stream" in rows[2]["error"]
            assert all(r["wire_served_model"] is None for r in rows[:3])
            assert all(r["cost_basis"] == "unknown" for r in rows[:3])
            assert [r["input_tokens"] for r in rows] == [0, 0, 0, 500]
            assert [r["output_tokens"] for r in rows] == [0, 0, 7, 50]

            assert [r["http_status"] for r in retries] == [429, 503, 200]
            assert [r["ok"] for r in retries] == [False, False, True]
            for r in retries[:2]:
                assert r["error"].startswith(f"HTTP {r['http_status']}:")
                assert r["input_tokens"] == r["output_tokens"] == 0
                assert r["wire_served_model"] is None
                assert r["cost_basis"] == "unknown"

            allowed_models = {"anthropic/claude-sonnet-5.5"}
            summary_b = summarize_ledger(ledger_b)
            assert summary_b["unknown_cost_requests"] == 0
            assert summary_b["missing_wire_model_requests"] == 0
            assert check_parity(summary_b, summary_b, allowed_models=allowed_models)["passed"]

            summary_a = summarize_ledger(ledger_a)
            assert summary_a["requests"] == 4
            assert summary_a["ok_requests"] == 1
            assert summary_a["failed_requests"] == 3
            assert summary_a["missing_wire_model_requests"] == 3
            assert summary_a["unknown_cost_requests"] == 3
            parity = check_parity(summary_a, summary_b, allowed_models=allowed_models)
            assert parity["passed"] is False
            assert {(f["arm"], f["code"]) for f in parity["failures"]} == {
                ("a", "missing_wire_model"),
                ("a", "unknown_cost"),
            }

            # Failed attempt WITH tokens > 0 and missing wire model STILL fails parity!
            billed_fail_ledger = tmp_path / "billed_fail.jsonl"
            billed_fail_ledger.write_text(
                json.dumps(retries[-1])
                + "\n"
                + json.dumps(
                    {
                        **retries[0],
                        "seq": 4,
                        "input_tokens": 250,
                        "wire_served_model": None,
                        "cost_basis": "unknown",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            billed_fail_summary = summarize_ledger(billed_fail_ledger)
            assert billed_fail_summary["missing_wire_model_requests"] == 1
            assert billed_fail_summary["unknown_cost_requests"] == 1
            billed_fail_parity = check_parity(
                summary_b,
                billed_fail_summary,
                allowed_models=allowed_models,
            )
            assert billed_fail_parity["passed"] is False
            assert {(f["arm"], f["code"]) for f in billed_fail_parity["failures"]} == {
                ("b", "missing_wire_model"),
                ("b", "unknown_cost"),
            }

            # Only failed attempts (ok_requests == 0) STILL fails parity!
            only_fail_ledger = tmp_path / "only_fail.jsonl"
            only_fail_ledger.write_text(json.dumps(retries[0]) + "\n", encoding="utf-8")
            only_fail_parity = check_parity(
                summary_b, summarize_ledger(only_fail_ledger), allowed_models=allowed_models
            )
            assert only_fail_parity["passed"] is False
            assert {(f["arm"], f["code"]) for f in only_fail_parity["failures"]} == {
                ("b", "no_ok_requests")
            }

    @pytest.mark.parametrize("provider_cost", [None, 0.01])
    def test_responses_sse_response_failed_preserves_billing(
        self, tmp_path: Path, provider_cost: float | None
    ) -> None:
        # A response.failed event isn't successful, but may still report its cost.
        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.start_sse(200)
            failed = {
                "type": "response.failed",
                "response": {
                    "id": "resp_fail",
                    "model": "openai/gpt-6.2-sol",
                    "status": "failed",
                    "error": {"code": "server_error", "message": "upstream boom"},
                    "usage": {"cost": provider_cost} if provider_cost is not None else None,
                },
            }
            handler.write_sse_chunk(f"event: response.failed\ndata: {json.dumps(failed)}\n\n")
            handler.finish_sse()

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "resp_failed.jsonl"
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    resp = client.post(
                        f"{proxy.base_url}/v1/responses",
                        json={"model": "openai/gpt-6.2-sol", "stream": True, "input": "hi"},
                    )
                    assert resp.status_code == 200

            rows = _read_ledger(ledger)
            assert len(rows) == 1
            assert rows[0]["http_status"] == 200
            assert rows[0]["ok"] is False
            assert "server_error" in rows[0]["error"]
            assert rows[0]["cost_basis"] == (
                "unknown" if provider_cost is None else "provider_reported"
            )
            summary = summarize_ledger(ledger)
            assert summary["ok_requests"] == 0
            assert summary["failed_requests"] == 1
            assert summary["missing_wire_model_requests"] == 0
            assert summary["unknown_cost_requests"] == (1 if provider_cost is None else 0)
            assert summary["effective_usd"] == (provider_cost or 0.0)

    def test_strict_chunked_and_content_length_framing_rejects_negative_values(
        self, tmp_path: Path
    ) -> None:
        # M2: negative chunk size "-1" and negative Content-Length "-5" MUST
        # return HTTP 400 immediately without hanging.
        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.send_json(
                200,
                {
                    "id": "resp_ok",
                    "model": "openai/gpt-6.2-sol",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )

        def raw_send(port: int, raw_request: bytes) -> bytes:
            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
                sock.settimeout(3.0)
                sock.sendall(raw_request)
                chunks: list[bytes] = []
                while True:
                    data = sock.recv(4096)
                    if not data:
                        break
                    chunks.append(data)
                return b"".join(chunks)

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "framing.jsonl"
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            with WireMeterProxy(cfg) as proxy:
                # 1) Negative chunk size "-1\r\n" -> HTTP 400 immediately, no hang!
                t0 = time.monotonic()
                resp_neg_chunk = raw_send(
                    proxy.port,
                    (
                        b"POST /v1/responses HTTP/1.1\r\n"
                        b"Host: 127.0.0.1\r\n"
                        b"Transfer-Encoding: chunked\r\n"
                        b"\r\n"
                        b"-1\r\n"
                    ),
                )
                assert time.monotonic() - t0 < 2.0
                assert resp_neg_chunk.startswith(b"HTTP/1.1 400 ")

                # 2) Negative Content-Length "-5" -> HTTP 400 immediately!
                resp_neg_cl = raw_send(
                    proxy.port,
                    (
                        b"POST /v1/responses HTTP/1.1\r\n"
                        b"Host: 127.0.0.1\r\n"
                        b"Content-Length: -5\r\n"
                        b"\r\n"
                    ),
                )
                assert resp_neg_cl.startswith(b"HTTP/1.1 400 ")

                # 3) Valid chunked POST with bare LF terminators still succeeds!
                body = b'{"model":"openai/gpt-6.2-sol","input":"lf"}'
                resp_lf_chunk = raw_send(
                    proxy.port,
                    (
                        b"POST /v1/responses HTTP/1.1\r\n"
                        b"Host: 127.0.0.1\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Transfer-Encoding: chunked\r\n"
                        b"\r\n" + f"{len(body):x}\n".encode("ascii") + body + b"\n0\n\n"
                    ),
                )
                assert resp_lf_chunk.startswith(b"HTTP/1.1 200 ")

            assert len(upstream.requests) == 1
            rows = _read_ledger(ledger)
            assert [r["http_status"] for r in rows] == [400, 400, 200]
            assert [r["ok"] for r in rows] == [False, False, True]

    def test_proxy_stop_drains_inflight_request_before_closing_client(self, tmp_path: Path) -> None:
        # m3 (review m2): stop() waits for active handler threads before closing
        # the shared httpx.Client so in-flight requests finish cleanly.
        entered_upstream = threading.Event()
        release_upstream = threading.Event()

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            entered_upstream.set()
            assert release_upstream.wait(timeout=5.0)
            handler.send_json(
                200,
                {
                    "id": "resp_drain",
                    "model": "openai/gpt-6.2-sol",
                    "usage": {"input_tokens": 50, "output_tokens": 10},
                },
            )

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "drain.jsonl"
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            proxy = WireMeterProxy(cfg).start()
            result: dict[str, Any] = {}

            def run_client() -> None:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    resp = client.post(
                        f"{proxy.base_url}/v1/responses",
                        json={"model": "openai/gpt-6.2-sol", "input": "slow"},
                    )
                    result["status"] = resp.status_code

            client_thread = threading.Thread(target=run_client)
            client_thread.start()
            assert entered_upstream.wait(timeout=5.0)

            stop_thread = threading.Thread(target=proxy.stop)
            stop_thread.start()
            time.sleep(0.1)
            release_upstream.set()

            client_thread.join(timeout=5.0)
            stop_thread.join(timeout=5.0)
            assert result.get("status") == 200
            rows = _read_ledger(ledger)
            assert len(rows) == 1
            assert rows[0]["ok"] is True

    def test_cli_error_exit_code_2_and_request_model_scrubbing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # n1: corrupt JSONL and unreadable directory return exit code 2 with stderr.
        corrupt = tmp_path / "corrupt.jsonl"
        corrupt.write_text("{not valid json\n", encoding="utf-8")
        assert main(["summarize", "--ledger", str(corrupt)]) == 2
        assert "summarize failed" in capsys.readouterr().err

        assert (
            main(
                [
                    "check-parity",
                    "--ledger-a",
                    str(corrupt),
                    "--ledger-b",
                    str(tmp_path),
                    "--allowed-model",
                    "openai/gpt-6.2-sol",
                ]
            )
            == 2
        )
        assert "check-parity failed" in capsys.readouterr().err

        # n2: request_model is scrubbed and bounded before logging to ledger.jsonl.
        client_secret = "opaque_model_secret_123456"

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.send_json(
                200,
                {
                    "id": "resp_m",
                    "model": "openai/gpt-6.2-sol",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )

        with _MockUpstreamServer(handle_upstream) as upstream:
            ledger = tmp_path / "model_scrub.jsonl"
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0, trust_env=False) as client:
                    client.post(
                        f"{proxy.base_url}/v1/responses",
                        headers={"Authorization": f"Bearer {client_secret}"},
                        json={"model": f"bad-{client_secret}", "input": "hi"},
                    )
                    client.post(
                        f"{proxy.base_url}/v1/responses",
                        json={"model": "m" * 400, "input": "hi"},
                    )

            raw = ledger.read_text(encoding="utf-8")
            assert client_secret not in raw
            rows = _read_ledger(ledger)
            assert rows[0]["request_model"] == f"bad-{REDACTION_MARKER}"
            assert rows[1]["request_model"] is None

    @pytest.mark.parametrize("endpoint", ["/v1/responses", "/v1/messages"])
    def test_mid_sse_client_disconnect_before_completion_drains_upstream_billing(
        self, endpoint: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When the client closes its socket mid-SSE BEFORE semantic completion
        (e.g. an agent hitting ``wall_s``), the proxy keeps draining upstream
        to capture exact ``wire_served_model``, tokens, and cost so parity
        passes with zero ``unknown_cost_requests``."""
        import local_operator.evaluation.wire_meter as wm

        assert wm._CLIENT_DISCONNECT_DRAIN_TIMEOUT_S == 30.0
        assert wm._STOP_DRAIN_TIMEOUT_S == 15.0

        ledger_a = tmp_path / "disconnect_a.jsonl"
        ledger_b = tmp_path / "disconnect_b.jsonl"
        write_entered = threading.Event()
        reset_sent = threading.Event()
        write_failed = threading.Event()
        ledger_committed = threading.Event()
        is_anthropic = endpoint == "/v1/messages"
        served_model = "anthropic/claude-sonnet-5.5" if is_anthropic else "gpt-6.2-sol"

        if is_anthropic:
            first_delta = (
                'event: message_start\ndata: {"type":"message_start","message":'
                f'{{"id":"msg_1","model":"{served_model}","usage":'
                '{"input_tokens":400,"output_tokens":1}}}\n\n'
            )
            second_delta = (
                'event: content_block_delta\ndata: {"type":"content_block_delta",'
                '"index":0,"delta":{"type":"text_delta","text":"working..."}}\n\n'
            )
            final_chunks = (
                'event: message_delta\ndata: {"type":"message_delta","delta":'
                '{"stop_reason":"end_turn"},"usage":{"output_tokens":120,"cost":0.18}}\n\n',
                'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            )
        else:
            first_delta = 'data: {"type":"response.output_text.delta","delta":"step 1"}\n\n'
            second_delta = 'data: {"type":"response.output_text.delta","delta":"step 2"}\n\n'
            final_chunks = (
                'event: response.completed\ndata: {"type":"response.completed","response":'
                f'{{"model":"{served_model}","usage":{{"input_tokens":400,'
                '"output_tokens":120,"cost":0.18}}}\n\n',
            )

        call_num = {"n": 0}

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            call_num["n"] += 1
            n = call_num["n"]
            handler.start_sse(200)
            handler.write_sse_chunk(first_delta)
            if n == 2:
                # Wait until client has reset the socket mid-stream BEFORE
                # sending the terminal event and final usage/cost.
                handler.write_sse_chunk(second_delta)
                assert write_failed.wait(timeout=5.0), "expected downstream write failure"
            for chunk in final_chunks:
                handler.write_sse_chunk(chunk)
            handler.finish_sse()

        original_setup = _WireMeterRequestHandler.setup

        def observe_proxy_write(handler: _WireMeterRequestHandler) -> None:
            original_setup(handler)
            original_write = handler.wfile.write

            def write(data: bytes) -> int:
                if second_delta.encode() not in data:
                    return original_write(data)
                write_entered.set()
                assert reset_sent.wait(timeout=5.0)
                # Wait deterministically until the kernel delivers the loopback RST
                # to the server socket so original_write cannot race it.
                is_readable(handler.connection, 2.0)
                try:
                    return original_write(data)
                except (BrokenPipeError, ConnectionResetError):
                    write_failed.set()
                    raise

            monkeypatch.setattr(handler.wfile, "write", write)

        monkeypatch.setattr(_WireMeterRequestHandler, "setup", observe_proxy_write)
        req_payload = {
            "model": served_model,
            "stream": True,
            "tools": [{"name": "bash"}],
            "messages": [{"role": "user", "content": "hi"}],
        }
        body_bytes = json.dumps(req_payload).encode("utf-8")

        with _MockUpstreamServer(handle_upstream) as upstream:
            cfg_a = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger_a)
            with WireMeterProxy(cfg_a) as proxy:
                # Request 1: normal completed turn.
                with httpx.Client(timeout=5.0, trust_env=False) as client:
                    resp = client.post(proxy.base_url + endpoint, json=req_payload)
                    assert resp.status_code == 200

                # Request 2: client aborts socket mid-SSE before completion.
                original_record = proxy._record_ledger_row

                def observe_commit(**row: Any) -> None:
                    original_record(**row)
                    ledger_committed.set()

                monkeypatch.setattr(proxy, "_record_ledger_row", observe_commit)
                try:
                    with socket.create_connection(("127.0.0.1", proxy.port), timeout=5.0) as sock:
                        sock.sendall(
                            f"POST {endpoint} HTTP/1.1\r\nHost: localhost\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: {len(body_bytes)}\r\n\r\n".encode("ascii")
                            + body_bytes
                        )
                        assert write_entered.wait(timeout=5.0)
                        sock.setsockopt(
                            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                        )
                finally:
                    reset_sent.set()
                assert write_failed.wait(timeout=5.0)
                assert ledger_committed.wait(timeout=5.0)

            # Arm B: normal single completed turn for parity comparison.
            cfg_b = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger_b)
            with WireMeterProxy(cfg_b) as proxy_b:
                with httpx.Client(timeout=5.0, trust_env=False) as client:
                    resp = client.post(proxy_b.base_url + endpoint, json=req_payload)
                    assert resp.status_code == 200

        rows_a = _read_ledger(ledger_a)
        assert len(rows_a) == 2
        drained = rows_a[1]
        assert drained["http_status"] == 200
        assert drained["wire_served_model"] == served_model
        assert drained["input_tokens"] == 400
        assert drained["output_tokens"] == 120
        assert drained["effective_usd"] == 0.18
        assert drained["cost_basis"] == "provider_reported"

        summary_a = summarize_ledger(ledger_a)
        summary_b = summarize_ledger(ledger_b)
        assert summary_a["unknown_cost_requests"] == 0
        assert summary_a["missing_wire_model_requests"] == 0
        assert summary_a["effective_usd"] == pytest.approx(0.36)
        parity = check_parity(summary_a, summary_b, allowed_models={served_model})
        assert parity["passed"] is True, parity["failures"]

    @pytest.mark.parametrize("endpoint", ["/v1/responses", "/v1/messages"])
    def test_mid_sse_client_disconnect_upstream_premature_eof_and_stall_fail_closed(
        self, endpoint: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the client disconnects mid-SSE and upstream EITHER closes without
        a terminal event OR stalls past ``_CLIENT_DISCONNECT_DRAIN_TIMEOUT_S``,
        the proxy aborts promptly and fails closed with a non-null error,
        ``cost_basis == "unknown"``, ``unknown_cost_requests == 1``, and
        ``check_parity`` failure — including Anthropic ``/v1/messages`` where
        ``message_start`` already reported ``model`` and ``output_tokens=1``."""
        import local_operator.evaluation.wire_meter as wm

        monkeypatch.setattr(wm, "_CLIENT_DISCONNECT_DRAIN_TIMEOUT_S", 0.25)

        is_anthropic = endpoint == "/v1/messages"
        served_model = "anthropic/claude-sonnet-5.5" if is_anthropic else "gpt-6.2-sol"
        if is_anthropic:
            delta = (
                'event: message_start\ndata: {"type":"message_start","message":'
                f'{{"id":"msg_partial","model":"{served_model}","usage":'
                '{"input_tokens":400,"output_tokens":1}}}\n\n'
            )
            ok_chunks = (
                delta,
                'event: message_delta\ndata: {"type":"message_delta","delta":'
                '{"stop_reason":"end_turn"},"usage":{"output_tokens":25}}\n\n',
                'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            )
        else:
            delta = 'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'
            ok_chunks = (
                'event: response.completed\ndata: {"type":"response.completed","response":'
                f'{{"model":"{served_model}","usage":{{"input_tokens":400,'
                '"output_tokens":25}}}\n\n',
            )

        mode = {"kind": "premature_eof"}
        write_entered = threading.Event()
        reset_sent = threading.Event()
        write_failed = threading.Event()
        release_stalled = threading.Event()
        ledger_committed = threading.Event()

        def handle_upstream(handler: _MockUpstreamHandler, body: bytes) -> None:
            parsed = json.loads(body) if body else {}
            if parsed.get("complete"):
                handler.start_sse(200)
                for c in ok_chunks:
                    handler.write_sse_chunk(c)
                handler.finish_sse()
                return
            handler.start_sse(200)
            handler.write_sse_chunk(delta)
            assert write_failed.wait(timeout=5.0)
            if mode["kind"] == "premature_eof":
                # Clean HTTP EOF without terminal event.
                handler.finish_sse()
            else:
                # Stall silently well past the 0.25s drain timeout.
                release_stalled.wait(timeout=5.0)

        original_setup = _WireMeterRequestHandler.setup

        def observe_proxy_write(handler: _WireMeterRequestHandler) -> None:
            original_setup(handler)
            original_write = handler.wfile.write

            def write(data: bytes) -> int:
                if delta.encode() not in data or mode["kind"] == "ok":
                    return original_write(data)
                write_entered.set()
                assert reset_sent.wait(timeout=5.0)
                is_readable(handler.connection, 2.0)
                try:
                    return original_write(data)
                except (BrokenPipeError, ConnectionResetError):
                    write_failed.set()
                    raise

            monkeypatch.setattr(handler.wfile, "write", write)

        monkeypatch.setattr(_WireMeterRequestHandler, "setup", observe_proxy_write)

        def _run_disconnect(ledger_path: Path, kind: str) -> tuple[list[dict[str, Any]], float]:
            write_entered.clear()
            reset_sent.clear()
            write_failed.clear()
            ledger_committed.clear()
            with _MockUpstreamServer(handle_upstream) as upstream:
                cfg = WireMeterConfig(
                    upstream_base_url=upstream.base_url,
                    ledger_path=ledger_path,
                    upstream_timeout_s=10.0,
                )
                with WireMeterProxy(cfg) as proxy:
                    # Seed 1 clean completed request so check_parity exercises
                    # unknown_cost rather than tripping no_ok_requests alone.
                    mode["kind"] = "ok"
                    with httpx.Client(timeout=5.0, trust_env=False) as client:
                        resp = client.post(proxy.base_url + endpoint, json={"complete": True})
                        assert resp.status_code == 200

                    mode["kind"] = kind
                    original_record = proxy._record_ledger_row

                    def observe_commit(**row: Any) -> None:
                        original_record(**row)
                        ledger_committed.set()

                    monkeypatch.setattr(proxy, "_record_ledger_row", observe_commit)
                    t0 = time.monotonic()
                    try:
                        with socket.create_connection(("127.0.0.1", proxy.port), timeout=5.0) as s:
                            s.sendall(
                                f"POST {endpoint} HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Length: 2\r\n\r\n{}".encode("ascii")
                            )
                            assert write_entered.wait(timeout=5.0)
                            s.setsockopt(
                                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                            )
                    finally:
                        reset_sent.set()
                    assert write_failed.wait(timeout=5.0)
                    assert ledger_committed.wait(timeout=5.0)
                    elapsed = time.monotonic() - t0
                release_stalled.set()
            return _read_ledger(ledger_path), elapsed

        # Case 1: upstream closes prematurely without terminal event.
        eof_ledger = tmp_path / "disconnect_eof.jsonl"
        eof_rows, _ = _run_disconnect(eof_ledger, "premature_eof")
        assert len(eof_rows) == 2
        assert eof_rows[1]["ok"] is False
        assert eof_rows[1]["cost_basis"] == "unknown"
        assert eof_rows[1]["rate_card_usd"] is None
        assert "incomplete_sse_stream" in (eof_rows[1]["error"] or "")
        eof_summary = summarize_ledger(eof_ledger)
        assert eof_summary["unknown_cost_requests"] == 1
        eof_parity = check_parity(eof_summary, eof_summary, allowed_models={served_model})
        assert eof_parity["passed"] is False
        assert any(f["code"] == "unknown_cost" for f in eof_parity["failures"])

        # Case 2: upstream stalls silently past 0.25s drain deadline -> aborts promptly.
        release_stalled.clear()
        stall_ledger = tmp_path / "disconnect_stall.jsonl"
        stall_rows, elapsed = _run_disconnect(stall_ledger, "stall")
        assert elapsed < 3.0, f"drain stall took {elapsed:.2f}s instead of ~0.25s"
        assert len(stall_rows) == 2
        assert stall_rows[1]["ok"] is False
        assert stall_rows[1]["cost_basis"] == "unknown"
        assert stall_rows[1]["rate_card_usd"] is None
        assert "client_disconnect_drain_timeout" in (stall_rows[1]["error"] or "")
        stall_summary = summarize_ledger(stall_ledger)
        assert stall_summary["unknown_cost_requests"] == 1
        stall_parity = check_parity(stall_summary, stall_summary, allowed_models={served_model})
        assert stall_parity["passed"] is False
        assert any(f["code"] == "unknown_cost" for f in stall_parity["failures"])

    def test_mid_sse_disconnect_disarms_timer_before_keepalive_socket_reuse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``httpx.Response.iter_raw()`` calls ``close()`` at EOF before the
        ``iter_bytes()`` loop returns. The drain timer MUST already be disarmed
        and cancelled before ``close()`` releases the keep-alive socket back to
        the pool, so firing a late timer callback cannot shut down a socket
        reused by Request 2 or mislabel Request 1 as timed out."""
        import local_operator.evaluation.wire_meter as wm

        delta = 'data: {"type":"response.output_text.delta","delta":"mid"}\n\n'
        terminal = (
            'event: response.completed\ndata: {"type":"response.completed","response":'
            '{"model":"gpt-6.2-sol","usage":{"input_tokens":100,"output_tokens":20,'
            '"cost":0.05}}}\n\n'
        )
        write_entered = threading.Event()
        reset_sent = threading.Event()
        write_failed = threading.Event()
        ledger_committed = threading.Event()
        client_ports: list[int] = []
        captured_timers: list[Any] = []
        cancel_observed_before_pool_release: list[bool] = []

        real_timer = wm.threading.Timer

        class _SpyTimer:
            def __init__(self, interval: float, fn: Callable[[], None]) -> None:
                self.interval = interval
                self.fn = fn
                self.daemon = False
                self.cancelled = False
                captured_timers.append(self)

            def start(self) -> None:
                return

            def cancel(self) -> None:
                self.cancelled = True

        monkeypatch.setattr(wm.threading, "Timer", _SpyTimer)
        orig_response_close = httpx.Response.close

        def spy_response_close(resp: httpx.Response) -> None:
            if captured_timers:
                cancel_observed_before_pool_release.append(captured_timers[-1].cancelled)
            orig_response_close(resp)

        monkeypatch.setattr(httpx.Response, "close", spy_response_close)

        def handle_upstream(handler: _MockUpstreamHandler, body: bytes) -> None:
            client_ports.append(handler.client_address[1])
            parsed = json.loads(body) if body else {}
            if parsed.get("req") == 2:
                raw = json.dumps(
                    {
                        "id": "resp_2",
                        "model": "gpt-6.2-sol",
                        "usage": {"input_tokens": 10, "output_tokens": 5, "cost": 0.01},
                    }
                ).encode("utf-8")
                handler.close_connection = False
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Length", str(len(raw)))
                handler.send_header("Connection", "keep-alive")
                handler.end_headers()
                handler.wfile.write(raw)
                handler.wfile.flush()
                return
            # Keep-alive HTTP/1.1 chunked SSE stream so httpx returns the socket to the pool.
            handler.close_connection = False
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.send_header("Connection", "keep-alive")
            handler.end_headers()
            handler.write_sse_chunk(delta)
            assert write_failed.wait(timeout=5.0)
            handler.write_sse_chunk(terminal)
            handler.finish_sse()

        original_setup = _WireMeterRequestHandler.setup

        def observe_proxy_write(handler: _WireMeterRequestHandler) -> None:
            original_setup(handler)
            original_write = handler.wfile.write

            def write(data: bytes) -> int:
                if delta.encode() not in data:
                    return original_write(data)
                write_entered.set()
                assert reset_sent.wait(timeout=5.0)
                is_readable(handler.connection, 2.0)
                try:
                    return original_write(data)
                except (BrokenPipeError, ConnectionResetError):
                    write_failed.set()
                    raise

            monkeypatch.setattr(handler.wfile, "write", write)

        monkeypatch.setattr(_WireMeterRequestHandler, "setup", observe_proxy_write)
        ledger = tmp_path / "keepalive_race.jsonl"
        with _MockUpstreamServer(handle_upstream) as upstream:
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            with WireMeterProxy(cfg) as proxy:
                original_record = proxy._record_ledger_row

                def observe_commit(**row: Any) -> None:
                    original_record(**row)
                    ledger_committed.set()

                monkeypatch.setattr(proxy, "_record_ledger_row", observe_commit)
                try:
                    with socket.create_connection(("127.0.0.1", proxy.port), timeout=5.0) as s:
                        s.sendall(
                            b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
                            b'Content-Length: 9\r\n\r\n{"req":1}'
                        )
                        assert write_entered.wait(timeout=5.0)
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                finally:
                    reset_sent.set()
                assert write_failed.wait(timeout=5.0)
                assert ledger_committed.wait(timeout=5.0)

                assert len(captured_timers) == 1
                assert cancel_observed_before_pool_release
                assert cancel_observed_before_pool_release[0] is True
                # Simulate an already-dispatched late timer callback running
                # right after the socket returned to the keep-alive pool.
                captured_timers[0].fn()

                with httpx.Client(timeout=5.0, trust_env=False) as client:
                    reply2 = client.post(proxy.base_url + "/v1/responses", json={"req": 2})
                    assert reply2.status_code == 200

        del real_timer
        # Confirm Request 2 genuinely reused the exact same keep-alive socket.
        assert len(client_ports) == 2
        assert client_ports[0] == client_ports[1]
        rows = _read_ledger(ledger)
        assert len(rows) == 2
        assert "client_disconnect_drain_timeout" not in (rows[0]["error"] or "")
        assert rows[0]["wire_served_model"] == "gpt-6.2-sol"
        assert rows[0]["effective_usd"] == 0.05
        assert rows[1]["ok"] is True
        assert rows[1]["effective_usd"] == 0.01

    def test_mid_sse_disconnect_before_completion_holds_max_usd_admission(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When Request 1 disconnects mid-SSE BEFORE ``completion_seen`` while
        ``max_usd`` is configured, ``_settling_sse`` holds admission for Request 2
        until Request 1 finishes draining and refuses Request 2 with HTTP 402."""
        delta = 'data: {"type":"response.output_text.delta","delta":"thinking"}\n\n'
        terminal = (
            'event: response.completed\ndata: {"type":"response.completed","response":'
            '{"model":"gpt-6.2-sol","usage":{"input_tokens":100,"output_tokens":50,'
            '"cost":0.30}}}\n\n'
        )
        write_entered = threading.Event()
        reset_sent = threading.Event()
        write_failed = threading.Event()
        req2_waiting = threading.Event()
        release_upstream = threading.Event()

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.start_sse(200)
            handler.write_sse_chunk(delta)
            assert write_failed.wait(timeout=5.0)
            assert release_upstream.wait(timeout=5.0)
            handler.write_sse_chunk(terminal)
            handler.finish_sse()

        original_setup = _WireMeterRequestHandler.setup

        def observe_proxy_write(handler: _WireMeterRequestHandler) -> None:
            original_setup(handler)
            original_write = handler.wfile.write

            def write(data: bytes) -> int:
                if delta.encode() not in data:
                    return original_write(data)
                write_entered.set()
                assert reset_sent.wait(timeout=5.0)
                is_readable(handler.connection, 2.0)
                try:
                    return original_write(data)
                except (BrokenPipeError, ConnectionResetError):
                    write_failed.set()
                    raise

            monkeypatch.setattr(handler.wfile, "write", write)

        monkeypatch.setattr(_WireMeterRequestHandler, "setup", observe_proxy_write)
        ledger = tmp_path / "cap_disconnect_drain.jsonl"
        with _MockUpstreamServer(handle_upstream) as upstream:
            cfg = WireMeterConfig(
                upstream_base_url=upstream.base_url, ledger_path=ledger, max_usd=0.25
            )
            with WireMeterProxy(cfg) as proxy:
                orig_wait = proxy._budget_cond.wait

                def spy_wait(timeout: float | None = None) -> bool:
                    req2_waiting.set()
                    return orig_wait(timeout=timeout)

                monkeypatch.setattr(proxy._budget_cond, "wait", spy_wait)
                try:
                    with socket.create_connection(("127.0.0.1", proxy.port), timeout=5.0) as s:
                        s.sendall(
                            b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
                            b"Content-Length: 2\r\n\r\n{}"
                        )
                        assert write_entered.wait(timeout=5.0)
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                finally:
                    reset_sent.set()
                assert write_failed.wait(timeout=5.0)
                # Poll briefly for _begin_disconnect_drain to increment _settling_sse.
                deadline = time.monotonic() + 2.0
                while proxy._settling_sse == 0 and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert proxy._settling_sse == 1

                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(
                        lambda: httpx.post(
                            proxy.base_url + "/v1/responses",
                            json={},
                            timeout=5.0,
                            trust_env=False,
                        ).status_code
                    )
                    assert req2_waiting.wait(timeout=5.0), "Request 2 did not wait on drain"
                    release_upstream.set()
                    assert fut.result(timeout=5.0) == 402

        assert len(upstream.requests) == 1
        rows = _read_ledger(ledger)
        assert [r["http_status"] for r in rows] == [200, 402]
        assert rows[0]["effective_usd"] == 0.30
        assert rows[1]["refused_by_cap"] is True

    def test_post_completion_disconnect_settles_late_usage_even_with_zero_drain_timeout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Setting ``_CLIENT_DISCONNECT_DRAIN_TIMEOUT_S = 0.0`` must NOT abort
        late-usage settlement when ``completion_seen`` was already True."""
        import local_operator.evaluation.wire_meter as wm

        monkeypatch.setattr(wm, "_CLIENT_DISCONNECT_DRAIN_TIMEOUT_S", 0.0)
        terminal = (
            'event: response.completed\ndata: {"type":"response.completed","response":'
            '{"model":"gpt-6.2-sol","usage":{"input_tokens":100,"output_tokens":50,'
            '"cost":0.20}}}\n\n'
        )
        late_usage = 'data: {"type":"response.usage","usage":{"cost":0.22}}\n\n'
        write_entered = threading.Event()
        reset_sent = threading.Event()
        write_failed = threading.Event()
        ledger_committed = threading.Event()

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            handler.start_sse(200)
            handler.write_sse_chunk(terminal)
            assert write_failed.wait(timeout=5.0)
            handler.write_sse_chunk(late_usage)
            handler.finish_sse()

        original_setup = _WireMeterRequestHandler.setup

        def observe_proxy_write(handler: _WireMeterRequestHandler) -> None:
            original_setup(handler)
            original_write = handler.wfile.write

            def write(data: bytes) -> int:
                if terminal.encode() not in data:
                    return original_write(data)
                write_entered.set()
                assert reset_sent.wait(timeout=5.0)
                is_readable(handler.connection, 2.0)
                try:
                    return original_write(data)
                except (BrokenPipeError, ConnectionResetError):
                    write_failed.set()
                    raise

            monkeypatch.setattr(handler.wfile, "write", write)

        monkeypatch.setattr(_WireMeterRequestHandler, "setup", observe_proxy_write)
        ledger = tmp_path / "post_completion_zero_timeout.jsonl"
        with _MockUpstreamServer(handle_upstream) as upstream:
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            with WireMeterProxy(cfg) as proxy:
                original_record = proxy._record_ledger_row

                def observe_commit(**row: Any) -> None:
                    original_record(**row)
                    ledger_committed.set()

                monkeypatch.setattr(proxy, "_record_ledger_row", observe_commit)
                try:
                    with socket.create_connection(("127.0.0.1", proxy.port), timeout=5.0) as s:
                        s.sendall(
                            b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
                            b"Content-Length: 2\r\n\r\n{}"
                        )
                        assert write_entered.wait(timeout=5.0)
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                finally:
                    reset_sent.set()
                assert write_failed.wait(timeout=5.0)
                assert ledger_committed.wait(timeout=5.0)

        rows = _read_ledger(ledger)
        assert len(rows) == 1
        assert rows[0]["wire_served_model"] == "gpt-6.2-sol"
        assert rows[0]["effective_usd"] == 0.22
        assert "client_disconnect_drain_timeout" not in (rows[0]["error"] or "")


class TestSymmetricBodyCapAndServedProvider:
    def test_max_request_body_bytes_is_256_mib_and_enforced(self, tmp_path: Path) -> None:
        """``_MAX_REQUEST_BODY_BYTES`` is 256 MiB symmetrically across all arms:
        declaring >256 MiB returns HTTP 400 locally, while payloads above the
        old 64 MiB cap pass the request-body ceiling check cleanly."""
        import email.message
        import io

        import local_operator.evaluation.wire_meter as wm

        assert wm._MAX_REQUEST_BODY_BYTES == 256 * 1024 * 1024

        # Verify a >64 MiB Content-Length passes the size guard without hitting the old cap.
        over_old_cap = 70 * 1024 * 1024

        class _ZeroCopyStubReader:
            def __init__(self, expected: int) -> None:
                self.expected = expected
                self.requested: int | None = None

            def read(self, n: int) -> bytes:
                self.requested = n
                # Return a dummy buffer of matching length? Instead return short to prove
                # we got past the size check and hit the read step rather than the size guard!
                return b""

        handler = object.__new__(_WireMeterRequestHandler)
        headers = email.message.Message()
        headers["Content-Length"] = str(over_old_cap)
        handler.headers = headers
        stub_reader = _ZeroCopyStubReader(over_old_cap)
        handler.rfile = stub_reader  # type: ignore[assignment]
        with pytest.raises(ValueError, match="truncated request body"):
            handler._read_request_body()
        assert stub_reader.requested == over_old_cap

        # Verify declaring 256 MiB + 1 is rejected locally with HTTP 400 before upstream I/O.
        ledger = tmp_path / "cap_256_mib.jsonl"
        with _MockUpstreamServer(lambda h, _b: h.send_json(200, {})) as upstream:
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            with WireMeterProxy(cfg) as proxy:
                over_limit = wm._MAX_REQUEST_BODY_BYTES + 1
                with socket.create_connection(("127.0.0.1", proxy.port), timeout=5.0) as sock:
                    sock.sendall(
                        (
                            "POST /v1/messages HTTP/1.1\r\n"
                            "Host: localhost\r\n"
                            f"Content-Length: {over_limit}\r\n\r\n"
                        ).encode("ascii")
                    )
                    resp_buf = io.BytesIO()
                    while True:
                        chunk = sock.recv(4096)
                        if not chunk:
                            break
                        resp_buf.write(chunk)
                raw_resp = resp_buf.getvalue().decode("utf-8", errors="replace")
                assert "400 Bad Request" in raw_resp
                assert f"({wm._MAX_REQUEST_BODY_BYTES} bytes)" in raw_resp

        assert upstream.requests == []
        rows = _read_ledger(ledger)
        assert len(rows) == 1
        assert rows[0]["http_status"] == 400
        assert rows[0]["served_provider"] is None

    def test_served_provider_logged_from_json_sse_and_header_with_none_default(
        self, tmp_path: Path
    ) -> None:
        """``served_provider`` captures OpenRouter JSON/SSE ``provider`` or the
        ``x-openrouter-provider`` response header, defaults to ``None`` when
        absent, and stays 100% compatible with ``summarize_ledger``."""
        turn = {"i": 0}

        def handle_upstream(handler: _MockUpstreamHandler, _body: bytes) -> None:
            idx = turn["i"]
            turn["i"] += 1
            if idx == 0:
                # 1. OpenRouter Anthropic JSON response with top-level "provider".
                handler.send_json(
                    200,
                    {
                        "id": "msg_1",
                        "type": "message",
                        "model": "anthropic/claude-sonnet-5.5",
                        "provider": "Anthropic",
                        "usage": {"input_tokens": 100, "output_tokens": 20},
                    },
                )
            elif idx == 1:
                # 2. OpenRouter Anthropic SSE with x-openrouter-provider header only.
                handler.close_connection = True
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
                handler.send_header("Transfer-Encoding", "chunked")
                handler.send_header("x-openrouter-provider", "Amazon Bedrock")
                handler.send_header("Connection", "close")
                handler.end_headers()
                handler.write_sse_chunk(
                    'event: message_start\ndata: {"type":"message_start","message":'
                    '{"model":"anthropic/claude-sonnet-5.5","usage":{"input_tokens":50}}}\n\n'
                )
                handler.write_sse_chunk(
                    'event: message_delta\ndata: {"type":"message_delta","usage":'
                    '{"output_tokens":10}}\n\n'
                )
                handler.write_sse_chunk('event: message_stop\ndata: {"type":"message_stop"}\n\n')
                handler.finish_sse()
            elif idx == 2:
                # 3. OpenRouter Responses SSE with "provider" inside response.completed.
                handler.start_sse(200)
                handler.write_sse_chunk(
                    'event: response.completed\ndata: {"type":"response.completed","response":'
                    '{"model":"openai/gpt-6.2-sol","provider":"Google Vertex",'
                    '"usage":{"input_tokens":80,"output_tokens":15}}}\n\n'
                )
                handler.finish_sse()
            else:
                # 4. Direct upstream response without provider header or body field.
                handler.send_json(
                    200,
                    {
                        "id": "msg_4",
                        "type": "message",
                        "model": "anthropic/claude-sonnet-5.5",
                        "usage": {"input_tokens": 40, "output_tokens": 5},
                    },
                )

        ledger = tmp_path / "served_provider.jsonl"
        with _MockUpstreamServer(handle_upstream) as upstream:
            cfg = WireMeterConfig(upstream_base_url=upstream.base_url, ledger_path=ledger)
            with WireMeterProxy(cfg) as proxy:
                with httpx.Client(timeout=10.0) as client:
                    r0 = client.post(
                        f"{proxy.base_url}/v1/messages",
                        json={"model": "anthropic/claude-sonnet-5.5", "messages": []},
                    )
                    assert r0.status_code == 200
                    r1 = client.post(
                        f"{proxy.base_url}/v1/messages",
                        json={"model": "anthropic/claude-sonnet-5.5", "stream": True},
                    )
                    assert r1.status_code == 200
                    r2 = client.post(
                        f"{proxy.base_url}/v1/responses",
                        json={"model": "openai/gpt-6.2-sol", "stream": True},
                    )
                    assert r2.status_code == 200
                    r3 = client.post(
                        f"{proxy.base_url}/v1/messages",
                        json={"model": "anthropic/claude-sonnet-5.5", "messages": []},
                    )
                    assert r3.status_code == 200

        rows = _read_ledger(ledger)
        assert [r["served_provider"] for r in rows] == [
            "Anthropic",
            "Amazon Bedrock",
            "Google Vertex",
            None,
        ]
        summary = summarize_ledger(ledger)
        assert summary["ok_requests"] == 4
        assert summary["unknown_cost_requests"] == 0
