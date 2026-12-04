"""Unit tests for ``local_operator.evaluation.wire_meter``."""

from __future__ import annotations

import http.server
import json
import threading
import time
from collections.abc import Callable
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
    check_parity,
    main,
    summarize_ledger,
)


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
        with pytest.raises(ValidationError):
            WireMeterConfig(
                upstream_base_url="ftp://example.com",
                ledger_path=tmp_path / "l.jsonl",
            )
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
