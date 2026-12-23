"""Short-lived HTTP clients must not redo process-wide work on the event loop."""

from __future__ import annotations

import asyncio
import importlib.machinery
import sys

import httpx
import pytest

from local_operator import async_http
from local_operator.code_requests.adapters import github
from local_operator.code_requests.refs import Ref


async def _answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while (await reader.readline()).strip():
        pass
    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
    await writer.drain()
    writer.close()


@pytest.mark.asyncio
async def test_a_request_does_not_search_the_path_for_a_missing_sniffio(monkeypatch):
    real = importlib.machinery.PathFinder.find_spec
    searched: list[str] = []

    def find_spec(name, path=None, target=None):
        if name == "sniffio":  # not installed, whatever this environment has
            searched.append(name)
            return None
        return real(name, path, target)

    monkeypatch.setattr(importlib.machinery.PathFinder, "find_spec", find_spec)
    monkeypatch.delitem(sys.modules, "sniffio", raising=False)
    server = await asyncio.start_server(_answer, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            await client.get(url)
        assert searched, "httpcore no longer asks: remember_missing_sniffio can go"

        async_http.remember_missing_sniffio()
        searched.clear()
        async with httpx.AsyncClient(trust_env=False) as client:
            assert (await client.get(url)).text == "ok"
        assert searched == []
    finally:
        server.close()
        sys.modules.pop("sniffio", None)


def test_an_installed_sniffio_is_left_alone(monkeypatch):
    monkeypatch.setitem(sys.modules, "sniffio", sys)
    async_http.remember_missing_sniffio()
    assert sys.modules["sniffio"] is sys


@pytest.mark.asyncio
async def test_code_request_fetches_parse_the_ca_bundle_once(monkeypatch):
    """The desktop refreshes one card per call; each call used to parse it again."""
    real = httpx.create_ssl_context
    parsed: list[object] = []

    def create(*args, **kwargs):
        # httpx also passes a ready context through this function: not a parse.
        if kwargs.get("verify", True) is True:
            parsed.append(1)
        return real(*args, **kwargs)

    async def respond(self, request):
        return httpx.Response(404, request=request)

    monkeypatch.setattr(httpx, "create_ssl_context", create)
    monkeypatch.setattr("httpx._transports.default.create_ssl_context", create)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    url = "https://github.com/owner/repo/pull/1"
    ref = Ref("github", "github.com", "owner/repo", 1, url, full=True)
    async_http.bundled_ssl_context.cache_clear()
    for _ in range(3):
        await github.GitHubAdapter().probe_pull(ref, "token")
    assert len(parsed) == 1


def test_an_explicit_ca_is_still_read_by_httpx(monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/nowhere/ca.pem")
    assert async_http.tls_options() == {}
