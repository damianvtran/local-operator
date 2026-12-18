"""Synthetic regression coverage for MCP authorization URL launch/publication.

Browser and listener side effects are faked, and observer writes stay in
memory, so these tests never open a real browser, bind a callback port, or use
provider credentials.

Two launchers are under test and the split between them is the point. The URL
policy belongs to ``open_authorization_url_quietly``, the one entry point MCP
authorization launches use. ``open_browser_quietly`` is the generic helper the
TUI link opener and the native-plugin launcher share, and it applies NO policy:
those callers hand it arbitrary http(s) links and service-supplied URLs that are
not MCP authorization requests.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from local_operator import logger as logger_mod
from local_operator.mcp import auth
from local_operator.mcp.desktop import observe_authorization
from tests.unit.mcp.browser_launch_recorder import LaunchRecorder, record_launches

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
    """Launch ``url`` through the MCP authorization entry point, in-process arm."""
    calls: list[str] = []
    monkeypatch.setattr(logger_mod, "console_is_silenced", lambda: False)
    monkeypatch.setattr("webbrowser.open", lambda value: calls.append(value) or True)
    result = await auth.open_authorization_url_quietly(url)
    return result, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _REFUSED)
async def test_in_process_launcher_refuses_without_calling_webbrowser(
    kind: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    url = _url(kind)
    with caplog.at_level(logging.DEBUG):
        result, calls = await _drive_in_process_launcher(monkeypatch, url)

    assert result is False
    assert len(calls) == 0, "webbrowser.open was reached"
    # The refusal is observable but never echoes the discovered URL.
    assert "Browser launch refused by URL safety policy" in caplog.text
    assert url not in caplog.text
    assert _DEFUSED_CREDENTIAL not in caplog.text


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

    assert (
        await auth.open_authorization_url_quietly(_url("custom-scheme"), force_quiet=True) is False
    )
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


# --- scope: the URL policy belongs to MCP authorization launches only --------
#
# The first cut of this fix put ``validate_authorization_url`` at the top of the
# SHARED helper ``open_browser_quietly``. Its other callers do not launch MCP
# authorization URLs: the TUI link opener (``is_openable`` deliberately admits any
# http(s) host) and the native-plugin launcher (a service-supplied ``/launch``
# URL). Clicking a plain ``http://example.com`` link in the TUI was therefore
# refused and misreported as "no browser available". Every existing TUI link test
# replaced ``open_browser_quietly`` with a spy, so none could see a refusal living
# INSIDE it. The tests below leave the helper real and fake only the two operating
# system side effects (see ``browser_launch_recorder``).

#: Links a user can legitimately click that the MCP authorization policy refuses.
_GENERIC_LINKS = {
    "public-http": "http://example.com/x",
    "public-http-port-query": "http://docs.example.com:8080/guide?page=2#top",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("url", list(_GENERIC_LINKS.values()), ids=list(_GENERIC_LINKS))
async def test_generic_launcher_applies_no_url_policy_in_process(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = record_launches(monkeypatch, silenced=False)

    assert await auth.open_browser_quietly(url) is True
    assert recorder.in_process == [url]
    assert recorder.spawned == []


@pytest.mark.asyncio
@pytest.mark.parametrize("url", list(_GENERIC_LINKS.values()), ids=list(_GENERIC_LINKS))
@pytest.mark.parametrize(
    ("silenced", "force_quiet"),
    [(True, False), (False, True)],
    ids=["silenced-console", "force-quiet"],
)
async def test_generic_launcher_applies_no_url_policy_in_quiet_child(
    url: str, silenced: bool, force_quiet: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = record_launches(monkeypatch, silenced=silenced)

    assert await auth.open_browser_quietly(url, force_quiet=force_quiet) is True
    assert recorder.spawned == [url]
    assert recorder.in_process == []


@pytest.mark.asyncio
async def test_authorization_entry_point_honours_force_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The validated twin keeps the generic launcher's quiet arm, and refuses first."""
    recorder = record_launches(monkeypatch, silenced=False)
    allowed, refused = _url("https"), _url("public-http")

    assert await auth.open_authorization_url_quietly(allowed, force_quiet=True) is True
    assert await auth.open_authorization_url_quietly(refused, force_quiet=True) is False

    assert recorder.spawned == [allowed]
    assert recorder.in_process == []


@dataclass
class _Redirect:
    """What one run of the real redirect handler did, layer by layer."""

    error: Exception | None
    recorder: LaunchRecorder
    listeners: list[str]
    notices: list[tuple[str, ...]]
    op: dict[str, Any]


async def _drive_real_redirect(monkeypatch: pytest.MonkeyPatch, url: str) -> _Redirect:
    """Run the real handler AND the real launcher; fake only the OS side effects.

    ``_drive_redirect`` above replaces ``open_browser_quietly`` outright. That
    proves the handler's own validation but would keep passing if the handler
    stopped using the validated entry point, and it records neither the
    listener nor the notices. Here nothing between the handler and
    ``webbrowser.open`` / the launcher child is replaced.
    """
    recorder = record_launches(monkeypatch, silenced=False)
    flow = auth.LoopbackAuthFlow("https://callback.invalid/cb", interactive=True)
    listeners: list[str] = []
    notices: list[tuple[str, ...]] = []

    async def start_listener() -> None:
        listeners.append("started")

    monkeypatch.setattr(flow, "_start_server", start_listener)
    monkeypatch.setattr(flow, "_notify", lambda *lines: notices.append(lines))
    op: dict[str, Any] = {}
    token = auth.AUTHORIZATION_OBSERVER.set(observe_authorization(op))
    error: Exception | None = None
    try:
        try:
            await flow.redirect_handler(url)
        except Exception as exc:  # noqa: BLE001 — the assertions judge the refusal
            error = exc
    finally:
        auth.AUTHORIZATION_OBSERVER.reset(token)
    return _Redirect(error, recorder, listeners, notices, op)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", _REFUSED)
async def test_refused_redirect_has_no_effect_at_any_layer(
    kind: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    url = _url(kind)
    with caplog.at_level(logging.DEBUG):
        outcome = await _drive_real_redirect(monkeypatch, url)

    assert isinstance(outcome.error, ValueError), "unsafe authorization URL was not refused"
    assert outcome.recorder.launches == [], "a browser launch was attempted"
    assert outcome.listeners == [], "the callback listener was started"
    assert outcome.notices == [], "the URL was shown to the user"
    assert outcome.op == {}, "observer published operation state"
    assert url not in str(outcome.error)
    assert url not in caplog.text
    assert _DEFUSED_CREDENTIAL not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["https", "http-ipv4", "http-localhost", "http-ipv6"])
async def test_allowed_redirect_launches_once_through_the_real_launcher(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = _url(kind)
    outcome = await _drive_real_redirect(monkeypatch, url)

    assert outcome.error is None
    assert outcome.recorder.launches == [url]
    assert outcome.listeners == ["started"]
    assert outcome.op == {"browser_opened": True, "authorization_url": url}
    assert len(outcome.notices) == 1
    assert outcome.notices[0][-1] == "(opened in your default browser)"


#: The only places under ``local_operator/mcp`` allowed to reach a browser: the
#: validated entry point is the one caller of the generic helper, and the generic
#: helper is the one place that talks to ``webbrowser``.
_LAUNCH_SITES = {
    ("auth.py", "open_authorization_url_quietly"),
    ("auth.py", "open_browser_quietly"),
}


def _mcp_launch_sites() -> set[tuple[str, str]]:
    """``(file, enclosing function)`` of every way ``local_operator/mcp`` can launch.

    REFERENCES to ``open_browser_quietly`` count, not only calls: passing the
    helper to something as a callback is a launch path too, and is exactly the
    spelling a later edit would use to route around the validated entry point.
    """
    root = Path(auth.__file__).parent
    sites: set[tuple[str, str]] = set()

    class Finder(ast.NodeVisitor):
        def __init__(self, rel: str) -> None:
            self.rel = rel
            self.scope: list[str] = []

        def _enter(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._enter(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._enter(node)

        def _hit(self) -> None:
            sites.add((self.rel, self.scope[-1] if self.scope else "<module>"))

        def visit_Name(self, node: ast.Name) -> None:
            if node.id == "open_browser_quietly":
                self._hit()

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if node.attr == "open_browser_quietly" or (
                isinstance(node.value, ast.Name)
                and node.value.id == "webbrowser"
                and node.attr.startswith("open")
            ):
                self._hit()
            self.generic_visit(node)

    for path in sorted(root.rglob("*.py")):
        Finder(path.relative_to(root).as_posix()).visit(ast.parse(path.read_text(encoding="utf-8")))
    return sites


def test_mcp_package_reaches_a_browser_only_through_the_validated_entry_point() -> None:
    """The seam cannot be routed around: the redirect handler must not name the helper."""
    sites = _mcp_launch_sites()

    assert sites == _LAUNCH_SITES, (
        f"unvalidated launch paths: {sorted(sites - _LAUNCH_SITES)}; "
        f"missing expected sites: {sorted(_LAUNCH_SITES - sites)}"
    )
