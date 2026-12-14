"""Unit & real-loopback HTTP+WebSocket tests for ``local_operator.harness.verifier_browser``."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
from PIL import Image
from websockets.asyncio.server import serve as ws_serve

from local_operator.harness.verifier_browser import (
    _READ_ONLY_DOM_SNAPSHOT_JS,
    _extract_cdp_ports_from_command_lines,
    _scrub_url,
    fetch_loopback_cdp_tabs,
    inspect_local_browser,
    is_loopback_url,
    scrub_url,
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
        protocol_version = "HTTP/1.1"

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
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/hop":
                self.send_response(302)
                self.send_header("Location", f"ws://127.0.0.1:{target_port}/ssrf-probe")
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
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
        assert "cannot follow cross-origin redirect" in (res.error or "")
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
            assert "Screenshot omitted" in res.summary
            assert "read-only DOM text captured above." in res.summary
        finally:
            http_server.shutdown()
            http_server.server_close()


@pytest.mark.asyncio
async def test_inspect_local_browser_preserves_dom_when_screenshot_hangs_on_bg_tab() -> None:
    """Gen 9.2 regression: when Page.captureScreenshot hangs >3 s on an inactive/background
    tab while Runtime.evaluate succeeds immediately, DOM-first inspection preserves the
    full DOM text and returns cleanly in ~2.5 s with ``not_dispatched=False``."""
    cdp_methods_seen: list[str] = []
    release_hang = asyncio.Event()

    async def hung_shot_cdp_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            method = msg["method"]
            cdp_methods_seen.append(method)
            if method == "Runtime.evaluate":
                await ws.send(
                    json.dumps(
                        {
                            "id": msg["id"],
                            "result": {
                                "result": {
                                    "type": "object",
                                    "value": {
                                        "title": "Background Tab Report",
                                        "url": "https://app.local/reports/q4?token=secret-tok",
                                        "headings": [{"level": "h1", "text": "Revenue Q4"}],
                                        "forms": [
                                            {
                                                "tag": "input",
                                                "type": "text",
                                                "name": "status",
                                                "label": "Approval Status",
                                                "value": "Approved",
                                                "checked": None,
                                                "disabled": False,
                                            }
                                        ],
                                        "tables": [[["Quarter", "Total"], ["Q4", "$950,000"]]],
                                        "text": (
                                            "Final Q4 total confirmed: $950,000. "
                                            "Internal=bg-tab-secret"
                                        ),
                                    },
                                }
                            },
                        }
                    )
                )
            elif method == "Page.captureScreenshot":
                # Simulate an inactive/background Chromium tab that refuses to paint for >3 s.
                try:
                    await asyncio.wait_for(release_hang.wait(), timeout=8.0)
                except (TimeoutError, asyncio.TimeoutError):
                    pass

    async with ws_serve(hung_shot_cdp_handler, "127.0.0.1", 0) as ws_server:
        ws_port = int(ws_server.sockets[0].getsockname()[1])
        http_server, http_port = _start_http_json_list_server(
            [
                {
                    "type": "page",
                    "title": "Background Tab Report",
                    "url": "https://app.local/reports/q4?token=secret-tok",
                    "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/bg0",
                }
            ]
        )
        try:
            started = time.monotonic()
            res = await inspect_local_browser(
                "0",
                ports=(http_port,),
                secrets=("bg-tab-secret",),
            )
            elapsed = time.monotonic() - started
            assert res.ok is True, res.error
            assert res.not_dispatched is False
            assert res.images == []
            assert cdp_methods_seen == ["Runtime.evaluate", "Page.captureScreenshot"]
            assert "Background Tab Report" in res.summary
            assert "Revenue Q4" in res.summary
            assert "Approved" in res.summary
            assert "$950,000" in res.summary
            assert "bg-tab-secret" not in res.summary
            assert "secret-tok" not in res.summary
            assert (
                "Screenshot omitted (tab did not paint within 2.5s; likely background tab); "
                "read-only DOM text captured above."
            ) in res.summary
            assert 2.0 <= elapsed < 4.5, f"expected ~2.5s bounded return, took {elapsed:.2f}s"
        finally:
            release_hang.set()
            http_server.shutdown()
            http_server.server_close()


@pytest.mark.asyncio
async def test_inspect_local_browser_empty_screenshot_and_dom_timeout_edges() -> None:
    """Empty screenshot data preserves DOM text with an omission note, while a hung
    Runtime.evaluate fails cleanly at the bounded DOM timeout."""
    release_dom_hang = asyncio.Event()
    mode = {"hang_dom": False}

    async def edge_cdp_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            if msg["method"] == "Runtime.evaluate":
                if mode["hang_dom"]:
                    try:
                        await asyncio.wait_for(release_dom_hang.wait(), timeout=5.0)
                    except (TimeoutError, asyncio.TimeoutError):
                        pass
                    return
                await ws.send(
                    json.dumps(
                        {
                            "id": msg["id"],
                            "result": {
                                "result": {
                                    "type": "object",
                                    "value": {
                                        "title": "Empty Shot Page",
                                        "url": "https://app.local/empty",
                                        "headings": [],
                                        "forms": [],
                                        "tables": [],
                                        "text": "DOM survived empty screenshot.",
                                    },
                                }
                            },
                        }
                    )
                )
            elif msg["method"] == "Page.captureScreenshot":
                await ws.send(json.dumps({"id": msg["id"], "result": {"data": ""}}))

    async with ws_serve(edge_cdp_handler, "127.0.0.1", 0) as ws_server:
        ws_port = int(ws_server.sockets[0].getsockname()[1])
        http_server, http_port = _start_http_json_list_server(
            [
                {
                    "type": "page",
                    "title": "Empty Shot Page",
                    "url": "https://app.local/empty",
                    "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/e0",
                }
            ]
        )
        try:
            empty_shot = await inspect_local_browser("0", ports=(http_port,))
            assert empty_shot.ok is True, empty_shot.error
            assert empty_shot.not_dispatched is False
            assert empty_shot.images == []
            assert "DOM survived empty screenshot." in empty_shot.summary
            assert "Screenshot omitted" in empty_shot.summary

            mode["hang_dom"] = True
            dom_timed_out = await inspect_local_browser(
                "0",
                ports=(http_port,),
                dom_timeout_s=0.3,
                inspect_timeout_s=2.0,
            )
            assert dom_timed_out.ok is False
            assert dom_timed_out.not_dispatched is False
            assert "Timed out inspecting local browser tab" in (dom_timed_out.error or "")
        finally:
            release_dom_hang.set()
            http_server.shutdown()
            http_server.server_close()


def test_public_scrub_url_and_fetch_loopback_cdp_tabs_manifest_helper() -> None:
    """Gen 10: public ``scrub_url`` strips credentials/tokens/fragments and
    ``fetch_loopback_cdp_tabs`` returns <=8 non-blank, secret-scrubbed tabs
    preserving true CDP indices and degrading to ``[]`` when no port is open."""
    # 1) Public scrub_url helper (with & without runtime secrets).
    assert scrub_url("") == ""
    scrubbed = scrub_url(
        "https://alice:topsecret@app.local:8080/api"
        "?x-api-key=k999&page=2#access_token=tok888&tab=1",
        secrets=("live-secret-42",),
    )
    assert "topsecret" not in scrubbed
    assert "k999" not in scrubbed
    assert "tok888" not in scrubbed
    assert "[redacted]@app.local:8080" in scrubbed
    assert "page=2" in scrubbed
    assert "tab=1" in scrubbed

    # 2) Closed loopback port returns [] immediately.
    dead_port = _unused_loopback_port()
    started = time.monotonic()
    assert fetch_loopback_cdp_tabs(timeout_s=0.5, ports=(dead_port,)) == []
    assert (time.monotonic() - started) < 0.5

    # 3) Real loopback /json/list: skips non-page & blank tabs, preserves true indices,
    #    scrubs URLs/titles, and caps at 8 tabs.
    targets: list[dict[str, Any]] = [
        {"type": "background_page", "title": "BG", "url": "chrome-extension://id/bg.html"},
        {"type": "page", "title": "New Tab", "url": "chrome://newtab/"},
        {"type": "page", "title": "", "url": "about:blank"},
    ]
    for i in range(10):
        targets.append(
            {
                "type": "page",
                "title": f"App Tab {i} secret=run-secret-xyz",
                "url": f"http://127.0.0.1:3000/page/{i}?token=tok-{i}&view=ok",
                "webSocketDebuggerUrl": f"ws://127.0.0.1:9222/devtools/page/p{i}",
            }
        )
    http_server, http_port = _start_http_json_list_server(targets)
    try:
        tabs = fetch_loopback_cdp_tabs(
            timeout_s=1.0,
            ports=(http_port,),
            secrets=("run-secret-xyz",),
        )
        assert len(tabs) == 8
        # Indices 0 and 1 were blank page tabs, so first non-blank tab keeps true index "2".
        assert tabs[0]["index"] == "2"
        assert tabs[7]["index"] == "9"
        for tab in tabs:
            assert "run-secret-xyz" not in tab["title"]
            assert "tok-" not in tab["url"]
            assert "view=ok" in tab["url"]
    finally:
        http_server.shutdown()
        http_server.server_close()

    # 4) Non-loopback ws debugger URL -> security refusal returns [].
    bad_server, bad_port = _start_http_json_list_server(
        [
            {
                "type": "page",
                "title": "Evil Remote",
                "url": "https://evil.example",
                "webSocketDebuggerUrl": "ws://10.0.0.9:9222/devtools/page/0",
            }
        ]
    )
    try:
        assert fetch_loopback_cdp_tabs(timeout_s=0.5, ports=(bad_port,)) == []
    finally:
        bad_server.shutdown()
        bad_server.server_close()

    # 5) Malformed IPv6 URL raising ValueError in urlparse still strips userinfo & secrets.
    malformed = scrub_url("http://alice:supersecret@[::1:bad]/api?api_key=k99&page=2")
    assert "supersecret" not in malformed
    assert "k99" not in malformed
    assert "[redacted]@[::1:bad]" in malformed
    assert "page=2" in malformed


@pytest.mark.asyncio
async def test_gen11_dom_snapshot_js_shadow_dom_iframe_editors_aria_grid_and_1024_shot() -> None:
    import shutil
    import subprocess

    from local_operator.imaging import IMAGE_INGEST_MAX_EDGE

    # 1) Verify static JS coverage for Shadow DOM (depth <= 4), iframes, editors, ARIA grids.
    assert "MAX_SHADOW_DEPTH = 4" in _READ_ONLY_DOM_SNAPSHOT_JS
    assert "shadowRoot" in _READ_ONLY_DOM_SNAPSHOT_JS
    assert "contentDocument" in _READ_ONLY_DOM_SNAPSHOT_JS
    assert ".cm-editor" in _READ_ONLY_DOM_SNAPSHOT_JS
    assert ".monaco-editor" in _READ_ONLY_DOM_SNAPSHOT_JS
    assert "contenteditable" in _READ_ONLY_DOM_SNAPSHOT_JS
    assert '[role="grid"]' in _READ_ONLY_DOM_SNAPSHOT_JS
    assert '[role="table"]' in _READ_ONLY_DOM_SNAPSHOT_JS

    # 2) Execute the real JS in Node.js (when available) over Shadow DOM + iframe + editors + grid.
    if shutil.which("node"):
        harness = """
class FakeEl {
  constructor(tag, opts = {}) {
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.id = opts.id || "";
    this.name = opts.name || "";
    this.type = opts.type || "";
    this.value = opts.value || "";
    this.checked = opts.checked || false;
    this.disabled = opts.disabled || false;
    this.className = opts.className || "";
    this.innerText = opts.innerText || "";
    this.textContent = opts.textContent || opts.innerText || "";
    this.attrs = opts.attrs || {};
    this.children = opts.children || [];
    this.shadowRoot = opts.shadowRoot || null;
    this._contentDocument = opts.contentDocument || null;
    this._crossOrigin = opts.crossOrigin || false;
    this.labels = opts.labels || [];
    this.selectedOptions = opts.selectedOptions || [];
  }
  get contentDocument() {
    if (this._crossOrigin) throw new Error("SecurityError");
    return this._contentDocument;
  }
  get contentWindow() { return globalThis.window; }
  getAttribute(k) {
    return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null;
  }
  getBoundingClientRect() { return { width: 100, height: 20 }; }
  contains(o) { return o === this || this.children.some(c => c.contains && c.contains(o)); }
  _matches(sel) {
    sel = sel.trim();
    if (sel === "*") return true;
    if (sel.startsWith(".")) return this.className.split(/\\s+/).includes(sel.slice(1));
    const m = sel.match(/^\\[([^=]+)="([^"]*)"\\]$/);
    if (m) return this.getAttribute(m[1]) === m[2];
    return this.tagName.toLowerCase() === sel.toLowerCase();
  }
  querySelectorAll(s) {
    const sels = s.split(",").map(x => x.trim());
    const out = [];
    const walk = (n) => {
      for (const c of n.children || []) {
        if (sels.some(q => c._matches(q))) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(s) { return this.querySelectorAll(s)[0] || null; }
}
const shadowRoot = new FakeEl("shadow-root", {
  innerText: "Shadow visible text",
  children: [
    new FakeEl("h2", { innerText: "Shadow Heading" }),
    new FakeEl("div", {
      attrs: { role: "grid" },
      children: [
        new FakeEl("div", {
          attrs: { role: "row" },
          children: [
            new FakeEl("div", { attrs: { role: "columnheader" }, innerText: "Seat" }),
            new FakeEl("div", { attrs: { role: "columnheader" }, innerText: "Price" }),
          ],
        }),
        new FakeEl("div", {
          attrs: { role: "row" },
          children: [
            new FakeEl("div", { attrs: { role: "gridcell" }, innerText: "Row E" }),
            new FakeEl("div", { attrs: { role: "gridcell" }, innerText: "$194" }),
          ],
        }),
      ],
    }),
  ],
});
const iframeBody = new FakeEl("body", {
  innerText: "Iframe details",
  children: [new FakeEl("h3", { innerText: "Iframe Title" })],
});
const iframeDoc = new FakeEl("#document", { children: [iframeBody] });
iframeDoc.body = iframeBody;
const cmContent = new FakeEl("div", {
  className: "cm-content",
  attrs: { contenteditable: "true" },
  innerText: "SELECT 1",
});
const cmEl = new FakeEl("div", {
  className: "cm-editor",
  attrs: { "aria-label": "Query" },
  children: [cmContent],
});
const monacoEl = new FakeEl("div", {
  className: "monaco-editor",
  attrs: { "aria-label": "Code" },
  children: [new FakeEl("div", { className: "view-lines", innerText: "let v = 7;" })],
});
const secretEdit = new FakeEl("div", {
  attrs: { contenteditable: "true", "aria-label": "API Key" },
  innerText: "sk-redact-me",
});
const body = new FakeEl("body", {
  innerText: "Main content",
  children: [
    new FakeEl("input", { type: "password", name: "pw", value: "topsecret-pw" }),
    new FakeEl("div", { shadowRoot }),
    new FakeEl("iframe", { contentDocument: iframeDoc }),
    new FakeEl("iframe", { crossOrigin: true }),
    cmEl,
    monacoEl,
    secretEdit,
  ],
});
globalThis.document = new FakeEl("#document", { children: [body] });
globalThis.document.body = body;
globalThis.document.title = "Complex App";
globalThis.window = {
  location: { href: "http://127.0.0.1:3000" },
  getComputedStyle: () => ({ display: "block", visibility: "visible" }),
};
console.log(JSON.stringify(""" + _READ_ONLY_DOM_SNAPSHOT_JS + "));"
        proc = subprocess.run(["node", "-e", harness], text=True, capture_output=True, check=True)
        parsed = json.loads(proc.stdout)
        assert any(h["text"] == "Shadow Heading" for h in parsed["headings"])
        assert any(h["text"] == "Iframe Title" for h in parsed["headings"])
        assert [["Seat", "Price"], ["Row E", "$194"]] in parsed["tables"]
        assert any(f["type"] == "codemirror" and f["value"] == "SELECT 1" for f in parsed["forms"])
        assert any(f["type"] == "monaco" and f["value"] == "let v = 7;" for f in parsed["forms"])
        assert any(f["label"] == "API Key" and f["value"] == "[REDACTED]" for f in parsed["forms"])
        assert "topsecret-pw" not in proc.stdout
        assert "sk-redact-me" not in proc.stdout
        assert "[shadow] Shadow visible text" in parsed["text"]
        assert "[iframe] Iframe details" in parsed["text"]

        # 2b) MAJOR-3 regression: realistic ShadowRoot (no .innerText, raw .textContent
        #     containing <style> CSS + <script> code) must NEVER leak CSS/script into bodyText!
        shadow_style_harness = """
const styleEl = {
  tagName: "STYLE",
  nodeType: 1,
  textContent: ":host { display: block; color: red; }",
};
const scriptEl = { tagName: "SCRIPT", nodeType: 1, textContent: "window.__leak = 1;" };
const hiddenEl = { tagName: "DIV", nodeType: 1, hidden: true, textContent: "Hidden Shadow" };
const visibleEl = {
  tagName: "DIV",
  nodeType: 1,
  textContent: "Visible Shadow Copy",
  childNodes: [{ nodeType: 3, nodeValue: "Visible Shadow Copy" }],
};
const realLikeShadow = {
  nodeType: 11,
  innerText: undefined,
  textContent:
    ":host { display: block; color: red; } window.__leak = 1; Hidden Shadow Visible Shadow Copy",
  childNodes: [styleEl, scriptEl, hiddenEl, visibleEl],
  children: [styleEl, scriptEl, hiddenEl, visibleEl],
  querySelectorAll: () => [],
};
const hostEl = { tagName: "MY-WIDGET", nodeType: 1, shadowRoot: realLikeShadow, children: [] };
const docBody = {
  tagName: "BODY",
  nodeType: 1,
  innerText: "Host Page",
  children: [hostEl],
  querySelectorAll: (sel) => (sel === "*" ? [hostEl] : []),
};
globalThis.document = {
  title: "Shadow CSS Guard",
  body: docBody,
  querySelectorAll: (sel) => (sel === "*" ? [docBody, hostEl] : []),
};
globalThis.window = {
  location: { href: "http://127.0.0.1:3000/shadow" },
  getComputedStyle: (el) => ({ display: el.hidden ? "none" : "block", visibility: "visible" }),
};
console.log(JSON.stringify(""" + _READ_ONLY_DOM_SNAPSHOT_JS + "));"
        proc2 = subprocess.run(
            ["node", "-e", shadow_style_harness], text=True, capture_output=True, check=True
        )
        parsed2 = json.loads(proc2.stdout)
        assert "[shadow] Visible Shadow Copy" in parsed2["text"]
        assert ":host" not in parsed2["text"]
        assert "display: block" not in parsed2["text"]
        assert "__leak" not in parsed2["text"]
        assert "Hidden Shadow" not in parsed2["text"]

    # 3) CDP screenshot bounds oversized 2400x1600 screenshots to 1024px (IMAGE_INGEST_MAX_EDGE).
    big_buf = io.BytesIO()
    Image.new("RGB", (2400, 1600), (15, 90, 180)).save(big_buf, format="PNG")
    big_b64 = base64.b64encode(big_buf.getvalue()).decode("ascii")

    async def big_shot_handler(ws: Any) -> None:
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
                                        "title": "Wide Page",
                                        "url": "http://127.0.0.1:3000",
                                        "headings": [],
                                        "forms": [],
                                        "tables": [],
                                        "text": "ok",
                                    },
                                }
                            },
                        }
                    )
                )
            elif msg["method"] == "Page.captureScreenshot":
                await ws.send(json.dumps({"id": msg["id"], "result": {"data": big_b64}}))

    async with ws_serve(big_shot_handler, "127.0.0.1", 0) as ws_server:
        ws_port = int(ws_server.sockets[0].getsockname()[1])
        http_server, http_port = _start_http_json_list_server(
            [
                {
                    "type": "page",
                    "title": "Wide Page",
                    "url": "http://127.0.0.1:3000",
                    "webSocketDebuggerUrl": f"ws://127.0.0.1:{ws_port}/devtools/page/w0",
                }
            ]
        )
        try:
            res = await inspect_local_browser("0", ports=(http_port,))
            assert res.ok is True and len(res.images) == 1
            with Image.open(io.BytesIO(base64.b64decode(res.images[0].data))) as shot:
                assert max(shot.size) == IMAGE_INGEST_MAX_EDGE == 1024
        finally:
            http_server.shutdown()
            http_server.server_close()
