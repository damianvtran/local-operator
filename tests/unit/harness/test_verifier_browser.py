"""Unit & real-loopback HTTP+WebSocket tests for ``local_operator.harness.verifier_browser``."""

from __future__ import annotations

import base64
import io
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
from PIL import Image
from websockets.asyncio.server import serve as ws_serve

from local_operator.harness.verifier_browser import (
    _READ_ONLY_DOM_SNAPSHOT_JS,
    _extract_cdp_ports_from_command_lines,
    inspect_local_browser,
    is_loopback_url,
    validate_loopback_cdp_ws_url,
)


def _sample_png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (320, 180), (40, 110, 210)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_http_json_list_server(targets: list[dict[str, Any]]) -> tuple[HTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/json/list":
                self.send_response(404)
                self.end_headers()
                return
            payload = json.dumps(targets).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def test_loopback_url_validation_and_cmdline_port_extraction() -> None:
    assert is_loopback_url("ws://127.0.0.1:9222/devtools/page/1", allowed_schemes=frozenset({"ws"}))
    assert is_loopback_url("ws://localhost:9222/devtools/page/1", allowed_schemes=frozenset({"ws"}))
    assert is_loopback_url("ws://[::1]:9222/devtools/page/1", allowed_schemes=frozenset({"ws"}))
    assert (
        validate_loopback_cdp_ws_url("ws://127.0.0.1:9222/devtools/page/1")
        == "ws://127.0.0.1:9222/devtools/page/1"
    )

    for forbidden in (
        "ws://10.0.0.5:9222/devtools/page/1",
        "ws://192.168.1.10:9222/devtools/page/1",
        "ws://evil.example.com:9222/devtools/page/1",
        "wss://127.0.0.1:9222/devtools/page/1",
        "http://127.0.0.1:9222/devtools/page/1",
        "ws://user:pass@127.0.0.1:9222/devtools/page/1",
        "",
    ):
        with pytest.raises(ValueError, match="Refused non-loopback"):
            validate_loopback_cdp_ws_url(forbidden)

    ports = _extract_cdp_ports_from_command_lines(
        [
            "/usr/bin/chromium --remote-debugging-port=9225 --no-sandbox",
            "/usr/bin/chrome --remote-debugging-address=10.0.0.5 --remote-debugging-port=9226",
            "/usr/bin/python3 server.py --remote-debugging-port=9227",
            (
                "/Applications/Brave Browser --remote-debugging-address=127.0.0.1 "
                "--remote-debugging-port 9228"
            ),
        ]
    )
    assert ports == [9225, 9228]


def test_read_only_dom_snapshot_js_has_no_mutations_or_secret_storage_reads() -> None:
    for forbidden in (
        "document.cookie",
        "localStorage",
        "sessionStorage",
        "indexedDB",
        ".click(",
        ".submit(",
        ".dispatchEvent(",
        "fetch(",
        "XMLHttpRequest",
    ):
        assert forbidden not in _READ_ONLY_DOM_SNAPSHOT_JS
    assert "[REDACTED]" in _READ_ONLY_DOM_SNAPSHOT_JS
    assert 'type === "password"' in _READ_ONLY_DOM_SNAPSHOT_JS


@pytest.mark.asyncio
async def test_inspect_local_browser_real_loopback_list_dom_screenshot_and_redaction() -> None:
    png_b64 = _sample_png_b64()
    cdp_methods_seen: list[str] = []
    cdp_eval_expressions: list[str] = []

    async def cdp_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            method = msg["method"]
            cdp_methods_seen.append(method)
            if method == "Runtime.evaluate":
                cdp_eval_expressions.append(msg["params"]["expression"])
                # Return realistic snapshot with redacted password and scrubbed token.
                await ws.send(
                    json.dumps(
                        {
                            "id": msg["id"],
                            "result": {
                                "result": {
                                    "type": "object",
                                    "value": {
                                        "title": "Booking Confirmation",
                                        "url": (
                                            "https://tickets.local/confirm"
                                            "?token=supersecret&seat=402"
                                        ),
                                        "headings": [{"level": "h1", "text": "Confirmed Seat 402"}],
                                        "forms": [
                                            {
                                                "tag": "input",
                                                "type": "text",
                                                "name": "seat",
                                                "label": "Selected Seat",
                                                "value": "Balcony 402",
                                                "checked": None,
                                                "disabled": False,
                                            },
                                            {
                                                "tag": "input",
                                                "type": "password",
                                                "name": "passcode",
                                                "label": "Account Password",
                                                "value": "[REDACTED]",
                                                "checked": None,
                                                "disabled": False,
                                            },
                                        ],
                                        "tables": [[["Seat", "Price"], ["Balcony 402", "$85"]]],
                                        "text": (
                                            "Order complete for Balcony 402. "
                                            "Secret=my-live-secret-999"
                                        ),
                                    },
                                }
                            },
                        }
                    )
                )
            elif method == "Page.captureScreenshot":
                await ws.send(json.dumps({"id": msg["id"], "result": {"data": png_b64}}))

    async with ws_serve(cdp_handler, "127.0.0.1", 0) as ws_server:
        ws_port = int(ws_server.sockets[0].getsockname()[1])
        http_server, http_port = _start_http_json_list_server(
            [
                {
                    "type": "background_page",
                    "title": "Extension BG",
                    "url": "chrome-extension://abc/bg.html",
                },
                {
                    "type": "page",
                    "title": "Booking Confirmation",
                    "url": "https://tickets.local/confirm?token=supersecret&seat=402",
                    "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/tab0",
                },
                {
                    "type": "page",
                    "title": "Settings",
                    "url": "https://user:pass123@app.local/settings?api_key=sk-live-secret",
                    "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/tab1",
                },
            ]
        )
        try:
            # 1) "list" lists page tabs with scrubbed URLs (ignores background_page).
            listed = await inspect_local_browser(
                "list",
                ports=(http_port,),
                secrets=("my-live-secret-999",),
            )
            assert listed.ok is True, listed.error
            assert listed.images == []
            assert "[0] Booking Confirmation" in listed.summary
            assert "[1] Settings" in listed.summary
            assert "Extension BG" not in listed.summary
            assert "supersecret" not in listed.summary
            assert "pass123" not in listed.summary
            assert "sk-live-secret" not in listed.summary
            assert "seat=402" in listed.summary

            # 2) Inspect by substring match ("booking") runs ONLY fixed read-only CDP calls.
            inspected = await inspect_local_browser(
                "booking",
                ports=(http_port,),
                secrets=("my-live-secret-999",),
            )
            assert inspected.ok is True, inspected.error
            assert cdp_methods_seen == ["Runtime.evaluate", "Page.captureScreenshot"]
            assert cdp_eval_expressions == [_READ_ONLY_DOM_SNAPSHOT_JS]
            assert len(inspected.images) == 1
            assert "Confirmed Seat 402" in inspected.summary
            assert "Balcony 402" in inspected.summary
            assert "[REDACTED]" in inspected.summary
            assert "my-live-secret-999" not in inspected.summary
            assert "supersecret" not in inspected.summary

            # 3) Missing tab selector returns not_dispatched=True with available tab listing.
            miss = await inspect_local_browser("nonexistent-tab", ports=(http_port,))
            assert miss.ok is False and miss.not_dispatched is True
            assert "[0] Booking Confirmation" in (miss.error or "")
        finally:
            http_server.shutdown()
            http_server.server_close()


@pytest.mark.asyncio
async def test_inspect_local_browser_refuses_non_loopback_ws_and_handles_no_cdp_port() -> None:
    # 1) Closed loopback port -> graceful not_dispatched=True.
    dead_port = _unused_loopback_port()
    none_open = await inspect_local_browser("list", ports=(dead_port,), discovery_timeout_s=0.5)
    assert none_open.ok is False and none_open.not_dispatched is True
    assert "No local loopback CDP browser" in (none_open.error or "")

    # 2) Remote webSocketDebuggerUrl returned by /json/list is REFUSED!
    http_server, http_port = _start_http_json_list_server(
        [
            {
                "type": "page",
                "title": "Remote Target",
                "url": "https://example.com",
                "webSocketDebuggerUrl": "ws://10.20.30.40:9222/devtools/page/remote",
            }
        ]
    )
    try:
        refused = await inspect_local_browser("0", ports=(http_port,))
        assert refused.ok is False and refused.not_dispatched is True
        assert "Refused non-loopback" in (refused.error or "")
    finally:
        http_server.shutdown()
        http_server.server_close()
