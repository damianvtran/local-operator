"""Synthetic regression coverage for MCP authorization URL launch/publication.

Browser and listener side effects are faked, and observer writes stay in
memory, so these tests never open a real browser, bind a callback port, or use
provider credentials.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from local_operator import logger as logger_mod
from local_operator.mcp import auth
from local_operator.mcp.desktop import observe_authorization

_DEFUSED_CREDENTIAL = "synthetic-" + "credential"


_NUMERIC_QUERY = "state=synthetic&x=1"
_NUMERIC_URLS = {
    # Allowed HTTPS spellings. Exact URL equality in the tests below pins the
    # query bytes through redirect, launcher, and observer publication.
    "https-numeric-decimal": ("https", "2130706433"),
    "https-numeric-decimal-max": ("https", "4294967295"),
    "https-numeric-shortened": ("https", "127.1"),
    "https-numeric-three-part": ("https", "127.0.1"),
    "https-numeric-dotted": ("https", "127.0.0.1"),
    "https-numeric-hex": ("https", "0x7f000001"),
    "https-numeric-hex-shortened": ("https", "0x7f.1"),
    "https-numeric-uppercase-hex": ("https", "0X7F000001"),
    "https-numeric-octal": ("https", "0177.0.0.1"),
    "https-numeric-octal-shortened": ("https", "0177.1"),
    "https-numeric-leading-zero": ("https", "000177.0.0.1"),
    # Malformed numeric HTTPS authorities.
    "https-numeric-decimal-overflow": ("https", "4294967296"),
    "https-numeric-out-of-range-last": ("https", "1.2.3.999"),
    "https-numeric-shortened-out-of-range": ("https", "1.16777216"),
    "https-numeric-invalid-hex": ("https", "0xGG"),
    "https-numeric-empty-hex": ("https", "0x"),
    "https-numeric-invalid-octal": ("https", "09"),
    "https-numeric-too-many": ("https", "1.2.3.4.5"),
    "https-numeric-empty-label": ("https", "127..0.1"),
    "https-numeric-trailing-dot": ("https", "127.0.0.1."),
    # Alternate numeric HTTP forms must never be canonicalized into the
    # literal LOOPBACK_HOSTS allowlist, including alternate loopback spellings.
    "http-numeric-decimal": ("http", "2130706433"),
    "http-numeric-shortened": ("http", "127.1"),
    "http-numeric-hex": ("http", "0x7f000001"),
    "http-numeric-octal": ("http", "0177.0.0.1"),
    "http-numeric-alternate-loopback": ("http", "127.0.1"),
    "http-numeric-hex-loopback": ("http", "0x7f.1"),
    "http-numeric-octal-loopback": ("http", "0177.1"),
    "http-numeric-expanded-ipv6": ("http", "[0:0:0:0:0:0:0:1]"),
}
_NUMERIC_HTTPS_ALLOWED = [
    "https-numeric-decimal",
    "https-numeric-decimal-max",
    "https-numeric-shortened",
    "https-numeric-three-part",
    "https-numeric-dotted",
    "https-numeric-hex",
    "https-numeric-hex-shortened",
    "https-numeric-uppercase-hex",
    "https-numeric-octal",
    "https-numeric-octal-shortened",
    "https-numeric-leading-zero",
]
_NUMERIC_REFUSED = [kind for kind in _NUMERIC_URLS if kind not in _NUMERIC_HTTPS_ALLOWED]


def _url(kind: str) -> str:
    """Build labelled synthetic inputs without putting secrets in test IDs."""
    if kind in _NUMERIC_URLS:
        scheme, host = _NUMERIC_URLS[kind]
        return f"{scheme}://{host}/authorize?{_NUMERIC_QUERY}"
    if kind == "https":
        return (
            "https://provider.invalid/authorize?client_id=synthetic"
            "&redirect_uri=https%3A%2F%2Fcallback.invalid%2Fcb&state=synthetic"
        )
    if kind == "http-ipv4":
        return "http://127.0.0.1:33441/authorize?state=synthetic"
    if kind == "http-localhost":
        return "http://localhost:33441/authorize?state=synthetic"
    if kind == "http-ipv6":
        return "http://[::1]:33441/authorize?state=synthetic"
    if kind == "custom-scheme":
        return "notion://authorize?state=synthetic"
    if kind == "public-http":
        return "http://provider.invalid/authorize?state=synthetic"
    if kind == "userinfo":
        return (
            "https://synthetic-user:"
            + _DEFUSED_CREDENTIAL
            + "@provider.invalid/authorize?state=synthetic"
        )
    if kind == "empty-userinfo":
        return "https://@provider.invalid/authorize?state=synthetic"
    if kind == "malformed-port":
        return "https://provider.invalid:not-a-port/authorize?state=synthetic"
    if kind == "malformed-ipv6":
        return "https://[not::valid::ip]/authorize?state=synthetic"
    if kind == "malformed-ipv4":
        return "https://999.999.999.999/authorize?state=synthetic"
    if kind == "missing-host":
        return "https:///authorize?state=synthetic"
    if kind == "port-zero":
        return "https://provider.invalid:0/authorize?state=synthetic"
    if kind == "control-character":
        return "https://provider.invalid/authorize?state=synthetic\x9b31m"
    if kind == "http-deceptive-host":
        return "http://127.0.0.1.provider.invalid/authorize?state=synthetic"
    raise AssertionError(f"unknown synthetic URL kind: {kind}")


_REFUSED = [
    "custom-scheme",
    "public-http",
    "userinfo",
    "empty-userinfo",
    "malformed-port",
    "malformed-ipv6",
    "malformed-ipv4",
    "missing-host",
    "port-zero",
    "control-character",
    "http-deceptive-host",
] + _NUMERIC_REFUSED
_ALLOWED = ["https", "http-ipv4", "http-localhost", "http-ipv6"] + _NUMERIC_HTTPS_ALLOWED


async def _drive_redirect(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> tuple[Exception | None, list[str], dict[str, Any]]:
    """Exercise the real redirect handler with only its side effects faked."""
    launches: list[str] = []

    async def fake_open(value: str) -> bool:
        launches.append(value)
        return True

    monkeypatch.setattr(auth, "open_browser_quietly", fake_open)
    flow = auth.LoopbackAuthFlow("https://callback.invalid/cb", interactive=True)

    async def no_listener() -> None:
        return None

    monkeypatch.setattr(flow, "_start_server", no_listener)
    monkeypatch.setattr(flow, "_notify", lambda *lines: None)
    op: dict[str, Any] = {}
    token = auth.AUTHORIZATION_OBSERVER.set(observe_authorization(op))
    error: Exception | None = None
    try:
        try:
            await flow.redirect_handler(url)
        except Exception as exc:  # noqa: BLE001 — the assertion judges the refusal
            error = exc
    finally:
        auth.AUTHORIZATION_OBSERVER.reset(token)
    return error, launches, op


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _REFUSED)
async def test_redirect_refuses_before_launch_and_publication(
    kind: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    url = _url(kind)
    with caplog.at_level(logging.DEBUG):
        error, launches, op = await _drive_redirect(monkeypatch, url)

    assert isinstance(error, ValueError), "unsafe authorization URL was not refused"
    assert "refused" in str(error).lower(), "refusal had no sanitized explanation"
    assert len(launches) == 0, "browser launcher was reached"
    assert op == {}, "observer published operation state"
    assert url not in str(error)
    assert _DEFUSED_CREDENTIAL not in str(error)
    assert url not in caplog.text
    assert _DEFUSED_CREDENTIAL not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _ALLOWED)
async def test_redirect_preserves_https_and_literal_loopback_http(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = _url(kind)
    error, launches, op = await _drive_redirect(monkeypatch, url)

    assert error is None
    assert launches == [url]
    assert op == {"browser_opened": True, "authorization_url": url}


async def _drive_in_process_launcher(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> tuple[bool, list[str]]:
    calls: list[str] = []
    monkeypatch.setattr(logger_mod, "console_is_silenced", lambda: False)
    monkeypatch.setattr("webbrowser.open", lambda value: calls.append(value) or True)
    result = await auth.open_browser_quietly(url)
    return result, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _REFUSED)
async def test_in_process_launcher_refuses_without_calling_webbrowser(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, calls = await _drive_in_process_launcher(monkeypatch, _url(kind))

    assert result is False
    assert len(calls) == 0, "webbrowser.open was reached"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _ALLOWED)
async def test_in_process_launcher_preserves_allowed_urls(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = _url(kind)
    result, calls = await _drive_in_process_launcher(monkeypatch, url)

    assert result is True
    assert calls == [url]


@pytest.mark.asyncio
async def test_quiet_launcher_refuses_before_spawning(monkeypatch: pytest.MonkeyPatch) -> None:
    """The subprocess arm must not receive a refused URL either."""
    spawn_count = 0
    monkeypatch.setattr(logger_mod, "console_is_silenced", lambda: True)
    monkeypatch.setattr(
        "local_operator.procname.spawn_identity", lambda label: ("synthetic", "synthetic")
    )

    async def forbidden_spawn(*args: Any, **kwargs: Any) -> Any:
        nonlocal spawn_count
        spawn_count += 1
        raise RuntimeError("synthetic spawn must not run")

    monkeypatch.setattr(auth.asyncio, "create_subprocess_exec", forbidden_spawn)

    assert await auth.open_browser_quietly(_url("custom-scheme"), force_quiet=True) is False
    assert spawn_count == 0


def test_observer_also_refuses_before_writing_operation_state() -> None:
    """A direct observer caller gets a sanitized failure, not a URL or raise."""
    op: dict[str, Any] = {}
    observer = observe_authorization(op)

    observer(_url("userinfo"), False)

    assert op["status"] == "failed"
    assert "refused" in op["message"].lower()
    assert "authorization_url" not in op
    assert "browser_opened" not in op
    assert _DEFUSED_CREDENTIAL not in op["message"]
