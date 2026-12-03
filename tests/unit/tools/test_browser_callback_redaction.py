"""OAuth/OIDC/SAML callback values never leave the browser tool in the clear.

A browser action that lands on a sign-in callback reports the page URL, the
page title (for an untitled page, the URL itself) and a ``title — url`` line.
These tests drive synthetic callback URLs — query AND fragment — through the
real result path (cmux end to end; the desktop host's renderer through the
``execute_browser`` funnel) and then through the loop's own persistence pass,
and pin that ordinary pages keep every byte.

Every value here is synthetic. URLs are assembled from ``(name, value)`` pairs
so no file in this change spells a ``name=value`` credential literally.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable
from typing import Any

import pytest

from local_operator.browser_bridge.backend import HostCapabilities
from local_operator.callback_url_redaction import (
    mask_callback_urls,
    redact_callback_payload,
)
from local_operator.harness.loop import AgentLoop
from local_operator.harness.types import (
    BrowserSurface,
    TextContent,
    ToolContext,
    ToolResult,
)
from local_operator.redaction_shapes import REDACTION_MARKER as MASK
from local_operator.tools import builtin
from local_operator.variables import VariableStore
from tests.unit.tools.test_browser_tool import FakeCmux, _install

S = "SYNTH"
CODE = S + "code0AQABAAIAAAD-synthetic-0123456789abcdef"
TOKEN = S + "tok.eyJzeW50aGV0aWMiOnRydWV9.synthetic"
STATE = S + "state7f3a9c2e"
SESSION = S + "sess-1111-2222-3333"
SAML = S + "PHNhbWxwOlJlc3BvbnNlIHN5bnRoZXRpYz4%3D"


def url(base: str, sep: str, *pairs: tuple[str, str]) -> str:
    return base + sep + "&".join(name + "=" + value for name, value in pairs)


FRAGMENT_CALLBACK = url(
    "https://app.example.com/auth/callback",
    "#",
    ("code", CODE),
    ("id_token", TOKEN),
    ("state", STATE),
    ("session_state", SESSION),
    ("scope", "openid"),
)
QUERY_CALLBACK = url(
    "https://app.example.com/oauth2/callback",
    "?",
    ("code", CODE),
    ("state", STATE),
    ("prompt", "consent"),
)
SECRETS = (CODE, TOKEN, STATE, SESSION)

ORDINARY = (
    "https://example.com/docs?page=2#section-3",
    "https://github.com/org/repo/pull/1#issuecomment-123",
    "https://www.google.com/search?q=token+code",
    "https://shop.example.com/address?code=US&state=CA",
    "https://github.com/org/repo/pulls?state=closed",
    "https://example.com/#/settings?tab=profile",
    "https://login.example.com/authorize?client_id=abc"
    "&redirect_uri=https%3A%2F%2Fapp.example.com%2Fcb"
    "&response_type=code&scope=openid&state=" + "x" * 4,
    "Plain prose: what? a=b and #hash=tag",
)


# --- the masker -------------------------------------------------------------


@pytest.mark.parametrize("text", ORDINARY, ids=range(len(ORDINARY)))
def test_ordinary_pages_are_byte_identical(text: str) -> None:
    masked, values = mask_callback_urls(text)
    assert masked is text
    assert values == []


def test_fragment_callback_masks_values_and_keeps_names_origin_and_scope() -> None:
    masked, values = mask_callback_urls(FRAGMENT_CALLBACK)
    assert masked == url(
        "https://app.example.com/auth/callback",
        "#",
        ("code", MASK),
        ("id_token", MASK),
        ("state", MASK),
        ("session_state", MASK),
        ("scope", "openid"),
    )
    assert set(values) == set(SECRETS)


def test_query_callback_masks_code_and_state_and_keeps_prompt() -> None:
    masked, _ = mask_callback_urls(QUERY_CALLBACK)
    assert masked == url(
        "https://app.example.com/oauth2/callback",
        "?",
        ("code", MASK),
        ("state", MASK),
        ("prompt", "consent"),
    )


def test_code_alone_under_a_signin_path_is_a_callback() -> None:
    masked, _ = mask_callback_urls(url("https://app.example.com/login/cb", "?", ("code", CODE)))
    assert CODE not in masked and masked.startswith("https://app.example.com/login/cb?code=")


def test_a_short_code_next_to_state_is_not_a_callback() -> None:
    text = url("https://app.example.com/auth/callback", "?", ("code", "US"), ("state", "CA"))
    assert mask_callback_urls(text)[0] is text


@pytest.mark.parametrize(
    "name",
    ["SAMLResponse", "assertion", "client_assertion", "code_verifier", "sig", "refresh_token"],
)
@pytest.mark.parametrize("sep", ["?", "#"])
def test_always_sensitive_names_mask_in_query_and_fragment(name: str, sep: str) -> None:
    text = url("https://sp.example.com/acs", sep, (name, SAML), ("RelayState", "home"))
    masked, _ = mask_callback_urls(text)
    assert SAML not in masked
    assert masked == url("https://sp.example.com/acs", sep, (name, MASK), ("RelayState", "home"))


def test_scheme_less_title_trailing_period_and_markdown_link() -> None:
    title = FRAGMENT_CALLBACK.split("://", 1)[1]
    prose = f"Landed on [{title}]({QUERY_CALLBACK}). Done."
    masked, _ = mask_callback_urls(prose)
    assert not any(value in masked for value in SECRETS)
    assert masked.endswith("&prompt=consent). Done.")


def test_echoes_in_other_fields_are_scrubbed_including_percent_decoded() -> None:
    texts = ["Signed in: " + STATE + " / " + SAML.replace("%3D", "=")]
    details = {
        "url": url("https://sp.example.com/acs", "?", ("SAMLResponse", SAML), ("state", STATE))
    }
    new_texts, new_details, _ = redact_callback_payload(texts, details)
    assert new_texts == [f"Signed in: {MASK} / {MASK}"]
    assert SAML not in json.dumps(new_details)


def test_a_short_value_is_not_scrubbed_elsewhere() -> None:
    """A 4-character state is masked in its URL but never as a bare word."""
    details = {
        "url": url("https://app.example.com/auth/callback", "?", ("code", CODE), ("state", "open"))
    }
    new_texts, _details, _ = redact_callback_payload(["the door is open"], details)
    assert new_texts == ["the door is open"]


def test_an_already_masked_value_is_left_alone() -> None:
    text = url("https://app.example.com/cb", "#", ("access_token", MASK), ("scope", "openid"))
    assert mask_callback_urls(text)[0] is text


# --- the real result path -----------------------------------------------------


def _await(awaitable: Awaitable[ToolResult]) -> ToolResult:
    async def wait() -> ToolResult:
        return await awaitable

    return asyncio.run(wait())


def _assert_clean(result: Any) -> None:
    rendered = result.text + json.dumps(result.details)
    assert not any(value in rendered for value in SECRETS), rendered


async def _persisted(result: Any) -> str:
    """What the loop writes to the transcript: its own content/details pass."""
    redact = VariableStore().redact
    content = await AgentLoop._redact_content(list(result.content), redact, "browser", {}, ".")
    details = await AgentLoop._redact_details(result.details, redact, "browser", {}, ".")
    return "".join(b.text for b in content if isinstance(b, TextContent)) + json.dumps(details)


@pytest.mark.parametrize("callback", [FRAGMENT_CALLBACK, QUERY_CALLBACK], ids=["fragment", "query"])
def test_cmux_goto_to_a_callback_masks_text_details_and_transcript(
    monkeypatch, callback: str
) -> None:
    # An untitled page: the browser falls back to the URL as its title.
    _install(monkeypatch, FakeCmux(title=callback.split("://", 1)[1]))
    ctx = ToolContext(cwd="/tmp")
    ctx.browser = BrowserSurface()
    ctx.browser.surface_id = "surface:3"
    tool = builtin.build_browser_tool(ctx)
    assert tool is not None

    async def goto() -> ToolResult:
        return await tool.execute("t1", {"action": "goto", "url": callback}, None, None, ctx)

    result = asyncio.run(goto())
    assert not result.is_error, result.text
    _assert_clean(result)
    details = result.details or {}
    assert "https://app.example.com/" in details["url"]
    assert "code=" + MASK in details["url"]
    persisted = asyncio.run(_persisted(result))
    assert not any(value in persisted for value in SECRETS)


class _DesktopHost:
    """A desktop-app host answering a navigating click on an untitled callback page."""

    host = "ui"

    def __init__(self, page: str) -> None:
        self.page = page

    def capabilities(self) -> HostCapabilities:
        return HostCapabilities(methods=("click",), version="0.0.0", capabilities_known=True)

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        return {"url": self.page, "title": self.page.split("://", 1)[1], "navigated": True}


@pytest.mark.parametrize("callback", [FRAGMENT_CALLBACK, QUERY_CALLBACK], ids=["fragment", "query"])
def test_desktop_host_click_is_masked_at_the_tool_funnel(monkeypatch, callback: str) -> None:
    store = VariableStore()
    ctx = ToolContext(cwd="/tmp", variables=store)
    state = BrowserSurface()
    state.surface_id = "ui:7:synthetic"

    async def desktop_click(
        tool_call_id: str,
        args: dict[str, Any],
        signal: Any = None,
        on_update: Any = None,
        context: Any = None,
    ) -> ToolResult:
        params = builtin.BrowserParams(action="click", selector="#continue")
        return await builtin._bridge_action(
            tool_call_id, state, "click", params, context, client=_DesktopHost(callback)
        )

    # Unpatched, the host's own renderer leaks the value three times.
    raw = asyncio.run(desktop_click("t1", {}))
    raw_details = raw.details or {}
    assert CODE in raw.text and CODE in raw_details["url"] and CODE in raw_details["title"]

    monkeypatch.setattr(builtin, "_execute_browser_command", desktop_click)
    result = _await(
        builtin.execute_browser("t1", {"action": "click", "selector": "#continue"}, None, None, ctx)
    )
    _assert_clean(result)
    assert result.text.startswith("Clicked #continue. Page: app.example.com/")
    assert not any(value in asyncio.run(_persisted(result)) for value in SECRETS)
    # Registered with the session sink: a later page read echoing the code is masked.
    assert CODE not in store.redact(f"Your code is {CODE}")


@pytest.mark.parametrize("page", ORDINARY[:5], ids=range(5))
def test_desktop_host_ordinary_page_result_is_unchanged(monkeypatch, page: str) -> None:
    state = BrowserSurface()
    state.surface_id = "ui:7:synthetic"

    async def desktop_click(
        tool_call_id: str,
        args: dict[str, Any],
        signal: Any = None,
        on_update: Any = None,
        context: Any = None,
    ) -> ToolResult:
        params = builtin.BrowserParams(action="click", selector="#next")
        return await builtin._bridge_action(
            tool_call_id, state, "click", params, context, client=_DesktopHost(page)
        )

    raw = asyncio.run(desktop_click("t1", {}))
    monkeypatch.setattr(builtin, "_execute_browser_command", desktop_click)
    result = _await(
        builtin.execute_browser("t1", {"action": "click", "selector": "#next"}, None, None, None)
    )
    assert result.text == raw.text
    assert result.details == raw.details
