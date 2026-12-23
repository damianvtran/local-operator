"""What the fake forges share: a real HTTP server that records every request it receives.

Point the product at one with ``transport()``: the product still builds its own
``https://host/…`` address and this only changes where the bytes go.

``assert_only_allowed_writes`` is the reason these exist: whatever a test did, no merge,
approval, pipeline start or rerun may have reached the forge.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

Answer = tuple[int, dict[str, str], bytes]


@dataclass(frozen=True)
class Seen:
    method: str
    #: As sent, still percent-encoded.
    path: str
    query: dict[str, str]
    headers: dict[str, str]
    body: Any


class FakeForge:
    hosts: frozenset[str] = frozenset()
    #: Every write the product may ever make, with the only fields it may carry.
    allowed_writes: tuple[tuple[str, str, frozenset[str]], ...] = ()

    def __init__(self) -> None:
        self.requests: list[Seen] = []
        #: Make this many writes and then hang up instead of answering.
        self.drop_after_write = 0
        #: ``(status, headers, body)`` answers used up before normal ones.
        self.canned: list[Answer] = []
        self._next_id = 1000
        self._lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None: ...

            def _serve(self) -> None:
                size = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(size)
                with fake._lock:
                    answer = fake._answer(self.command, self.path, dict(self.headers.items()), raw)
                if answer is None:
                    self.close_connection = True
                    return
                status, headers, body = answer
                self.send_response(status)
                for name, value in {**headers, "Content-Length": str(len(body))}.items():
                    self.send_header(name, value)
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass  # the product stops reading at its size cap

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _serve

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    # -- looking at it ---------------------------------------------------------------

    @property
    def writes(self) -> list[Seen]:
        return [seen for seen in self.requests if seen.method != "GET"]

    def assert_only_allowed_writes(self) -> None:
        for seen in self.writes:
            assert not seen.query, f"a write carried a query: {seen}"
            assert any(
                seen.method == method
                and re.fullmatch(path, seen.path)
                and set(seen.body or ()) <= allowed
                for method, path, allowed in self.allowed_writes
            ), f"not an allowed write: {seen.method} {seen.path} {seen.body}"
        for seen in self.requests:
            assert not re.search(
                r"/(merge|approve|approvals|unapprove|rebase"
                r"|retry|play|cancel\w*|trigger|erase|merges"
                r"|update-branch|requested_reviewers|dispatches|rerun[a-z-]*|approve|events)$",
                seen.path,
            ), f"a forbidden call was made: {seen.method} {seen.path}"

    def transport(self) -> httpx.BaseTransport:
        port, hosts = self.port, self.hosts

        class ToFake(httpx.BaseTransport):
            def __init__(self) -> None:
                self._inner = httpx.HTTPTransport()

            def handle_request(self, request: httpx.Request) -> httpx.Response:
                assert request.url.scheme == "https" and request.url.port is None
                assert request.url.host in hosts, request.url.host
                # Which of its hosts was meant; the product never sends this header.
                request.headers["x-fake-host"] = request.url.host
                request.url = request.url.copy_with(scheme="http", host="127.0.0.1", port=port)
                return self._inner.handle_request(request)

        return ToFake()

    # -- answering -------------------------------------------------------------------

    def _answer(self, method: str, target: str, headers: dict[str, str], raw: bytes) -> Any:
        """Record the request; the answer, or ``None`` to hang up."""
        raise NotImplementedError

    @staticmethod
    def _json(
        status: int, value: Any, extra: dict[str, str] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        headers = {"Content-Type": "application/json", **(extra or {})}
        return status, headers, json.dumps(value).encode()
