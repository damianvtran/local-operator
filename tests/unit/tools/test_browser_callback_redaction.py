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


def test_bearer_echoes_in_other_fields_are_scrubbed_including_percent_decoded() -> None:
    texts = ["Signed in: " + SAML + " / " + SAML.replace("%3D", "=")]
    details = {
        "url": url("https://sp.example.com/acs", "?", ("SAMLResponse", SAML), ("state", STATE))
    }
    new_texts, new_details, values = redact_callback_payload(texts, details)
    assert new_texts == [f"Signed in: {MASK} / {MASK}"]
    assert SAML not in json.dumps(new_details)
    # `state` is masked in its URL but is a CSRF binding, not a bearer value.
    assert values == [SAML]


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


# --- review round 1 regressions ------------------------------------------------


def test_long_unbroken_run_is_linear() -> None:
    """MAJOR-1: a 200 KB ``data:`` URL and a 200 KB query run cost one scan each.

    Unanchored, ``_URL_TOKEN`` (and ``_PAIR``) retried at every offset of the
    run: 32 KB took 8.7 s on the event loop. The bound has two orders of
    magnitude of CI headroom over the measured linear cost (~10 ms).
    """
    import time

    run = "A" * 200_000
    text = (
        "Clicked #go. Page: data:text/html;charset=utf-8;base64,"
        + run
        + " then https://example.com/?"
        + run
        + "&page=2 then "
        + QUERY_CALLBACK
    )
    started = time.perf_counter()
    new_texts, _details, values = redact_callback_payload([text], {"url": "data:," + run})
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5, elapsed
    assert CODE not in new_texts[0] and STATE not in new_texts[0]
    assert values == [CODE]
    assert new_texts[0].count(run) == 2


@pytest.mark.parametrize(
    "state",
    ["administrators", "billing-overview-page", "app.example.com", "%2Fdashboard%2Fsettings"],
)
def test_callback_state_is_never_contained(state: str) -> None:
    """MAJOR-2 / MINOR-1: a ``state`` value is masked in its URL and nowhere else.

    Registering it masked later results AND tool arguments (``git checkout -b
    <masked>``, an origin) \u2014 the #3943 over-redaction class; echo-scrubbing it
    rewrote another link on the same page to ``https://app.example.com<masked>``.
    """
    callback = url("https://app.example.com/auth/callback", "?", ("code", CODE), ("state", state))
    store = VariableStore()
    ctx = ToolContext(cwd="/tmp", variables=store)
    link = "https://app.example.com/dashboard/settings"
    result = ToolResult(
        tool_call_id="t1",
        content=[TextContent(text=f"Page: {callback}\nLink: {link} ({state})")],
        details={"url": callback, "title": "app.example.com/billing-overview-page"},
    )
    redacted = builtin._redact_browser_callbacks(result, ctx)
    assert f"code={MASK}&state={MASK}" in redacted.text
    assert f"Link: {link} ({state})" in redacted.text
    assert (redacted.details or {})["title"] == "app.example.com/billing-overview-page"
    # Later results and later tool arguments keep the value.
    later = f"Add the user to {state}: gh api orgs/acme/teams/{state}; open https://{state}/x"
    assert store.redact(later) == later
    assert store.redact_arguments(f"git checkout -b {state}") == f"git checkout -b {state}"
    # The bearer value IS contained.
    assert CODE not in store.redact(f"Your code is {CODE}")


@pytest.mark.parametrize("name", ["access_token", "token", "SAMLResponse"])
@pytest.mark.parametrize("value", ["administrators", "app.example.com", "/dashboard/settings"])
def test_a_word_or_location_under_a_bearer_name_is_masked_only_in_place(
    name: str, value: str
) -> None:
    """The promotion gate also guards bearer names: ``?token=administrators``."""
    page = url("https://app.example.com/cb", "#", (name, value))
    store = VariableStore()
    ctx = ToolContext(cwd="/tmp", variables=store)
    result = ToolResult(
        tool_call_id="t1", content=[TextContent(text=f"{page} {value}")], details={"url": page}
    )
    redacted = builtin._redact_browser_callbacks(result, ctx)
    assert (redacted.details or {})["url"] == url("https://app.example.com/cb", "#", (name, MASK))
    assert redacted.text.endswith(f" {value}")
    assert store.redact(f"see {value}") == f"see {value}"


def test_opaque_access_token_is_contained_for_later_reads() -> None:
    """Positive control: a bearer value still reaches the session sink."""
    store = VariableStore()
    ctx = ToolContext(cwd="/tmp", variables=store)
    page = url("https://app.example.com/cb", "#", ("access_token", TOKEN), ("scope", "openid"))
    result = ToolResult(
        tool_call_id="t1", content=[TextContent(text=f"Page: {page}")], details={"url": page}
    )
    redacted = builtin._redact_browser_callbacks(result, ctx)
    assert TOKEN not in redacted.text + json.dumps(redacted.details)
    assert "scope=openid" in redacted.text
    assert TOKEN not in store.redact(f"later read: {TOKEN}")


def test_promo_code_next_to_a_word_state_is_not_a_callback() -> None:
    """MINOR-2: ``state=CA`` is a form field; a real callback state is opaque."""
    promo = url(
        "https://shop.example.com/checkout", "?", ("code", "SUMMERSALE2026PROMO"), ("state", "CA")
    )
    assert mask_callback_urls(promo)[0] is promo
    real = url("https://app.example.com/", "?", ("code", CODE), ("state", STATE))
    masked, values = mask_callback_urls(real)
    assert masked == url("https://app.example.com/", "?", ("code", MASK), ("state", MASK))
    assert values == [CODE, STATE]


def test_a_value_containing_a_question_mark_is_one_pair() -> None:
    """The anchored pair walk keeps ``?`` inside a value (as ``finditer`` did)."""
    text = url("https://app.example.com/cb", "#", ("access_token", "ab?cd=ef12"), ("x", "1"))
    masked, values = mask_callback_urls(text)
    assert masked == url("https://app.example.com/cb", "#", ("access_token", MASK), ("x", "1"))
    assert values == ["ab?cd=ef12"]


# --- provider callback shapes outside the original contract ------------------
#
# Each shape is a real provider's documented callback (public docs only; every
# value below is fake):
# * Okta IDX interaction-code flow — ``interaction_code`` is a one-time grant
#   redeemed with PKCE; a non-word name, so always sensitive.
#   https://developer.okta.com/docs/concepts/interaction-code/
# * GitHub App install-time user authorization — a ``code`` with NO ``state``
#   beside ``installation_id`` and ``setup_action``.
#   https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/generating-a-user-access-token-for-a-github-app#generating-a-user-access-token-when-a-user-installs-your-app
# * RFC 8252 §7.3 loopback redirect for native apps (Google's installed-app
#   flow returns ``code`` + ``scope`` to ``http://127.0.0.1:<port>/``).
#   https://www.rfc-editor.org/rfc/rfc8252#section-7.3

OKTA_CODE = "FAKEfakeFAKEfake0123456789"
OKTA_STATE = "Zm9vYmFyYmF6MTIz"
GITHUB_CODE = "0123456789abcdef0123"
LOOPBACK_CODE = "4/0AfakeFAKEfakeFAKEfake"

OKTA_CALLBACK = url(
    "https://app.example.com/login/callback",
    "?",
    ("interaction_code", OKTA_CODE),
    ("state", OKTA_STATE),
)
GITHUB_INSTALL = url(
    "https://app.example.com/github/setup",
    "?",
    ("code", GITHUB_CODE),
    ("installation_id", "12345678"),
    ("setup_action", "install"),
)
LOOPBACK_CALLBACKS = {
    "ipv4": url("http://127.0.0.1:53682/", "?", ("code", LOOPBACK_CODE), ("scope", "email")),
    "ipv6": url("http://[::1]:8080/", "?", ("code", LOOPBACK_CODE), ("scope", "email")),
    "localhost": url("http://localhost:3000/", "?", ("code", LOOPBACK_CODE), ("scope", "email")),
}

#: ``(page, its fake bearer value(s), the masked page)``.
PROVIDER_CALLBACKS = {
    "okta-interaction-code": (
        OKTA_CALLBACK,
        (OKTA_CODE, OKTA_STATE),
        url(
            "https://app.example.com/login/callback",
            "?",
            ("interaction_code", MASK),
            ("state", MASK),
        ),
    ),
    "github-app-install": (
        GITHUB_INSTALL,
        (GITHUB_CODE,),
        url(
            "https://app.example.com/github/setup",
            "?",
            ("code", MASK),
            ("installation_id", "12345678"),
            ("setup_action", "install"),
        ),
    ),
    **{
        "loopback-"
        + key: (
            page,
            (LOOPBACK_CODE,),
            page.replace(LOOPBACK_CODE, MASK),
        )
        for key, page in LOOPBACK_CALLBACKS.items()
    },
}

#: Ordinary links next to these shapes that must keep every byte.
PROVIDER_CONTROLS = (
    url("https://shop.example.com/checkout", "?", ("code", "SUMMERSALE2026PROMO"), ("state", "CA")),
    url("https://shop.example.com/address", "?", ("code", "US")),
    url("https://shop.example.com/", "?", ("code", "SUMMERSALE2026PROMO")),
    "http://localhost:3000/products?page=2#reviews",
    url("https://app.example.com/github/setup", "?", ("installation_id", "123")),
    "https://github.com/org/repo/issues/1#issuecomment-123",
    url("https://app.example.com/github/setup", "?", ("setup_action", "install")),
    # A loopback-LOOKING name that is not a loopback host.
    url("https://localhost.example.com/", "?", ("code", "SUMMERSALE2026PROMO")),
    url("https://example.com/127.0.0.1/", "?", ("code", "SUMMERSALE2026PROMO")),
)


@pytest.mark.parametrize("case", PROVIDER_CALLBACKS, ids=list(PROVIDER_CALLBACKS))
def test_provider_callback_shapes_are_masked_in_place(case: str) -> None:
    page, values, expected = PROVIDER_CALLBACKS[case]
    masked, found = mask_callback_urls(page)
    assert masked == expected
    assert set(found) == set(values)


@pytest.mark.parametrize("case", PROVIDER_CALLBACKS, ids=list(PROVIDER_CALLBACKS))
def test_provider_callback_shapes_are_masked_at_the_tool_funnel(monkeypatch, case: str) -> None:
    """Model text, ``details.url`` and the untitled ``details.title`` via ``execute_browser``."""
    page, values, expected = PROVIDER_CALLBACKS[case]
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
            tool_call_id, state, "click", params, context, client=_DesktopHost(page)
        )

    raw = asyncio.run(desktop_click("t1", {}))
    assert all(value in raw.text for value in values)

    monkeypatch.setattr(builtin, "_execute_browser_command", desktop_click)
    result = _await(
        builtin.execute_browser("t1", {"action": "click", "selector": "#continue"}, None, None, ctx)
    )
    details = result.details or {}
    rendered = result.text + json.dumps(details)
    assert not any(value in rendered for value in values), rendered
    assert details["url"] == expected
    assert details["title"] == expected.split("://", 1)[1]
    # Names, origin, path and ordinary companions stay readable in model text.
    assert expected.split("://", 1)[1] in result.text
    assert not any(value in asyncio.run(_persisted(result)) for value in values)
    # The bearer value is contained: a later read echoing it is masked.
    bearer = values[0]
    assert bearer not in store.redact(f"later read: {bearer}")


@pytest.mark.parametrize("text", PROVIDER_CONTROLS, ids=range(len(PROVIDER_CONTROLS)))
def test_provider_shape_controls_are_byte_identical(text: str) -> None:
    masked, values = mask_callback_urls(text)
    assert masked is text
    assert values == []


@pytest.mark.parametrize(
    "page, word",
    [
        (
            url(
                "https://app.example.com/login/callback",
                "?",
                ("interaction_code", "administrators"),
            ),
            "administrators",
        ),
        (
            url(
                "https://app.example.com/github/setup",
                "?",
                ("code", "responsibilities"),
                ("setup_action", "install"),
            ),
            "responsibilities",
        ),
        (url("http://127.0.0.1:53682/", "?", ("code", "responsibilities")), "responsibilities"),
    ],
    ids=["okta", "github", "loopback"],
)
def test_an_ordinary_word_under_a_new_callback_shape_never_registers(page: str, word: str) -> None:
    """The #3943 class: masked in its URL, never a session-wide mask."""
    store = VariableStore()
    ctx = ToolContext(cwd="/tmp", variables=store)
    result = ToolResult(
        tool_call_id="t1", content=[TextContent(text=f"{page} {word}")], details={"url": page}
    )
    redacted = builtin._redact_browser_callbacks(result, ctx)
    assert word not in (redacted.details or {})["url"]
    assert redacted.text.endswith(f" {word}")
    assert store.redact(f"see {word}") == f"see {word}"
    assert store.redact_arguments(f"git checkout -b {word}") == f"git checkout -b {word}"
