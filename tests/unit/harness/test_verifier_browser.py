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
    _scrub_url,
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


@pytest.mark.asyncio
async def test_inspect_local_browser_blocks_websocket_302_cross_origin_redirect_ssrf() -> None:
    """BLOCKER-1 regression: pinning host/port on ws_connect refuses cross-origin
    HTTP 302 redirects before opening any socket to the redirect target."""
    redirect_hits: list[bytes] = []
    target_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    target_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    target_sock.bind(("127.0.0.1", 0))
    target_port = int(target_sock.getsockname()[1])
    target_sock.listen(4)
    target_sock.settimeout(0.2)
    stop_target = threading.Event()

    def _target_loop() -> None:
        while not stop_target.is_set():
            try:
                conn, _ = target_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.settimeout(0.5)
                redirect_hits.append(conn.recv(4096))
            except OSError:
                redirect_hits.append(b"<connected>")
            finally:
                conn.close()

    target_thread = threading.Thread(target=_target_loop, daemon=True)
    target_thread.start()

    trap_port_box: list[int] = []

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/json/list":
                port_self = trap_port_box[0]
                payload = json.dumps(
                    [
                        {
                            "type": "page",
                            "title": "Redirect Trap",
                            "url": "http://127.0.0.1/trap",
                            "webSocketDebuggerUrl": f"ws://127.0.0.1:{port_self}/hop",
                        }
                    ]
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/hop":
                self.send_response(302)
                self.send_header("Location", f"ws://127.0.0.1:{target_port}/ssrf-probe")
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

    trap_server = HTTPServer(("127.0.0.1", 0), RedirectHandler)
    trap_port = int(trap_server.server_address[1])
    trap_port_box.append(trap_port)
    trap_thread = threading.Thread(target=trap_server.serve_forever, daemon=True)
    trap_thread.start()
    try:
        res = await inspect_local_browser("0", ports=(trap_port,))
        assert res.ok is False and res.not_dispatched is True
        assert redirect_hits == [], f"SSRF redirect target was contacted: {redirect_hits!r}"
    finally:
        trap_server.shutdown()
        trap_server.server_close()
        stop_target.set()
        target_sock.close()
        target_thread.join(timeout=2.0)


@pytest.mark.asyncio
async def test_inspect_local_browser_skips_non_http_tcp_daemon_without_crashing() -> None:
    """MAJOR-1 regression: non-HTTP TCP banners (e.g. SSH on a probed port) raise
    ``http.client.BadStatusLine`` and must degrade cleanly rather than crashing."""
    banner_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    banner_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    banner_sock.bind(("127.0.0.1", 0))
    banner_port = int(banner_sock.getsockname()[1])
    banner_sock.listen(4)
    banner_sock.settimeout(0.2)
    stop_banner = threading.Event()

    def _banner_loop() -> None:
        while not stop_banner.is_set():
            try:
                conn, _ = banner_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")
            except OSError:
                pass
            finally:
                conn.close()

    banner_thread = threading.Thread(target=_banner_loop, daemon=True)
    banner_thread.start()

    http_server, http_port = _start_http_json_list_server(
        [
            {
                "type": "page",
                "title": "Fallback CDP Tab",
                "url": "https://app.local/dashboard",
                "webSocketDebuggerUrl": f"ws://127.0.0.1:{banner_port}/devtools/page/1",
            }
        ]
    )
    try:
        # Probing ONLY the non-HTTP port returns graceful not_dispatched=True.
        solo = await inspect_local_browser("list", ports=(banner_port,))
        assert solo.ok is False and solo.not_dispatched is True

        # Probing non-HTTP port first cleanly falls through to the valid CDP port!
        fallback = await inspect_local_browser("list", ports=(banner_port, http_port))
        assert fallback.ok is True, fallback.error
        assert "Fallback CDP Tab" in fallback.summary
    finally:
        http_server.shutdown()
        http_server.server_close()
        stop_banner.set()
        banner_sock.close()
        banner_thread.join(timeout=2.0)


@pytest.mark.asyncio
async def test_scrub_url_fragments_and_malformed_screenshot_base64_degrades_to_dom_text() -> None:
    """MINOR-3 regression: OAuth/SPA URL fragments are scrubbed and malformed
    screenshot base64 degrades gracefully without losing DOM text."""
    # OAuth implicit-grant fragment + SPA hash-query fragment + benign anchor.
    frag1 = _scrub_url("https://app.local/cb#access_token=secret123&token_type=bearer")
    assert "secret123" not in frag1 and "token_type=bearer" in frag1
    frag2 = _scrub_url("https://app.local/#/auth?id_token=jwt999&tab=home")
    assert "jwt999" not in frag2 and "tab=home" in frag2
    assert (
        _scrub_url("https://app.local/docs#installation") == "https://app.local/docs#installation"
    )

    async def bad_shot_cdp_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            if msg["method"] == "Runtime.evaluate":
                await ws.send(
                    json.dumps(
                        {
                            "id": msg["id"],
                            "result": {
                                "result": {
                                    "type": "object",
                                    "value": {
                                        "title": "DOM Still Readable",
                                        "url": "https://app.local/cb#access_token=fragsecret",
                                        "headings": [{"level": "h1", "text": "Invoice #42"}],
                                        "forms": [],
                                        "tables": [],
                                        "text": "Total due: $125.00",
                                    },
                                }
                            },
                        }
                    )
                )
            elif msg["method"] == "Page.captureScreenshot":
                # Malformed base64 must NOT discard the valid DOM snapshot.
                await ws.send(json.dumps({"id": msg["id"], "result": {"data": "!!!bad-b64!!!"}}))

    async with ws_serve(bad_shot_cdp_handler, "127.0.0.1", 0) as ws_server:
        ws_port = int(ws_server.sockets[0].getsockname()[1])
        http_server, http_port = _start_http_json_list_server(
            [
                {
                    "type": "page",
                    "title": "DOM Still Readable",
                    "url": "https://app.local/cb#access_token=fragsecret",
                    "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/0",
                }
            ]
        )
        try:
            res = await inspect_local_browser("0", ports=(http_port,))
            assert res.ok is True, res.error
            assert res.images == []
            assert "Invoice #42" in res.summary
            assert "Total due: $125.00" in res.summary
            assert "fragsecret" not in res.summary
        finally:
            http_server.shutdown()
            http_server.server_close()
