"""Behaviour tests for rich-text `type`, `press` on extension, and `paste` in `builtin.py`.

Exercises the public `execute_browser` entry point and `_bridge_action` with
synthetic owned surfaces and fake `HostClient` capabilities, asserting wire
payloads, slice cursor advancement, budget/zero-progress stops, secret
redaction and paste receipts — never source-grepping.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable

import pytest

from local_operator.browser_bridge.backend import BridgeError, HostCapabilities
from local_operator.browser_bridge.protocol import (
    CAPABILITY_GATED_METHODS,
    CAPABILITY_MIN_EXTENSION_VERSION,
    COMMAND_TIMEOUTS,
    DESKTOP_ONLY_METHODS,
    EXPECTED_EXTENSION_VERSION,
    METHODS,
    RICH_TEXT_INPUT_CAPABILITY,
    ErrorCode,
)
from local_operator.harness.types import BrowserSurface, ToolContext
from local_operator.tools import builtin


class FakeHost:
    def __init__(
        self,
        methods: tuple[str, ...] = ("type", "press", "paste", "rich_text_input", "press_chord"),
        version: str = "0.1.30",
        host: str = "extension",
        responder: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.methods = methods
        self.version = version
        self.host = host
        self.responder = responder
        self.sent: list[tuple[str, dict[str, Any]]] = []

    def capabilities(self) -> HostCapabilities:
        return HostCapabilities(
            methods=self.methods,
            version=self.version,
            capabilities_known=True,
            switches_known=True,
        )

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.sent.append((method, dict(params)))
        if self.responder is not None:
            return self.responder(method, params)
        if method == "type":
            return {
                "value": params.get("text", ""),
                "via": "value_setter",
                "url": "https://example.test/",
                "title": "T",
            }
        if method == "press":
            return {"key": params.get("key"), "navigated": False, "url": "https://example.test/", "title": "T"}
        return {
            "via": "paste_event",
            "trusted": False,
            "handled": True,
            "value": "tail",
            "url": "https://example.test/",
            "title": "T",
        }


def _surface(handle: str = "bridge:7:synthetic") -> BrowserSurface:
    state = BrowserSurface()
    state.surface_id = handle
    return state


@pytest.fixture
def bridge_host(monkeypatch: pytest.MonkeyPatch):
    """Pin discovery/liveness so public `execute_browser` dispatches straight to
    our FakeHost on the `bridge:` surface without touching any real daemon."""
    holder: dict[str, FakeHost] = {}

    def use(host: FakeHost) -> FakeHost:
        holder["host"] = host
        return host

    async def bridge_reachable(classified=None) -> bool:
        return True

    async def ui_reachable(classified=None) -> bool:
        return False

    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: False)
    monkeypatch.setattr(builtin, "bridge_browser_reachable", bridge_reachable)
    monkeypatch.setattr(builtin, "ui_browser_reachable", ui_reachable)
    monkeypatch.setattr(builtin, "_bridge_liveness", lambda: (None, None))
    monkeypatch.setattr(builtin, "_ui_liveness", lambda: (None, None))
    monkeypatch.setattr(builtin, "_client_for", lambda h: holder["host"])
    return use


# ---------------------------------------------------------------------------
# Protocol invariants
# ---------------------------------------------------------------------------


def test_protocol_paste_and_rich_text_capability_contract() -> None:
    assert METHODS[-1] == "paste"
    assert "paste" in CAPABILITY_GATED_METHODS
    assert "press" in CAPABILITY_GATED_METHODS
    assert "paste" not in DESKTOP_ONLY_METHODS
    assert "press" not in DESKTOP_ONLY_METHODS
    for still_desktop in ("hover", "setvalue", "copy", "network_start", "record_start"):
        assert still_desktop in DESKTOP_ONLY_METHODS
    assert COMMAND_TIMEOUTS["paste"] == 25.0
    assert COMMAND_TIMEOUTS["type"] == 25.0
    assert COMMAND_TIMEOUTS["press"] == 25.0
    assert CAPABILITY_MIN_EXTENSION_VERSION["paste"] == "0.1.30"
    assert CAPABILITY_MIN_EXTENSION_VERSION["press"] == "0.1.30"
    assert EXPECTED_EXTENSION_VERSION == "0.1.30"
    assert RICH_TEXT_INPUT_CAPABILITY == "rich_text_input"
    assert RICH_TEXT_INPUT_CAPABILITY not in METHODS
    assert RICH_TEXT_INPUT_CAPABILITY not in CAPABILITY_GATED_METHODS
    assert "paste" in builtin.BROWSER_ACTIONS
    assert "paste" in builtin.CMUX_UNSUPPORTED_BROWSER_ACTIONS


# ---------------------------------------------------------------------------
# Argument validation (local, before any wire call)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args,needle",
    [
        ({"action": "type", "selector": "#e", "text": "x", "mode": "Insert"}, "unknown 'mode'"),
        ({"action": "type", "selector": "#e", "text": "x", "mode": "append"}, "unknown 'mode'"),
        ({"action": "click", "selector": "#e", "mode": "insert"}, "'mode' is only valid for 'type'"),
        ({"action": "paste", "selector": "#e", "text": "x", "mode": "insert"}, "'mode' is only valid for 'type'"),
        (
            {"action": "type", "selector": "#pw", "secret_ref": "SUDO_PASSWORD", "mode": "insert"},
            "cannot be combined with 'mode'",
        ),
        ({"action": "type", "selector": "#e", "text": "x", "html": "<b>x</b>"}, "'html' is only valid for 'paste'"),
        ({"action": "paste", "selector": "#e", "text": "x", "secret_ref": "SUDO_PASSWORD"}, "'secret_ref' is only valid"),
        ({"action": "paste", "selector": "#e"}, "'paste' needs 'text' or 'html'"),
        ({"action": "paste", "text": "x"}, "selector"),
    ],
)
async def test_invalid_mode_html_paste_secret_args_never_reach_wire(
    bridge_host, args: dict[str, Any], needle: str
) -> None:
    host = bridge_host(FakeHost())
    result = await builtin.execute_browser("t", args, None, None, ToolContext(browser=_surface()))
    assert result.is_error, result.text
    assert needle in result.text
    assert host.sent == []


# ---------------------------------------------------------------------------
# rich_text_input capability gate and legacy compatibility
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("host_kind,advertised", [("extension", ("click", "type")), ("ui", ("click", "type", "press"))])
async def test_explicit_mode_refused_locally_on_host_without_rich_text_input(
    bridge_host, host_kind: str, advertised: tuple[str, ...]
) -> None:
    handle = "bridge:7:synthetic" if host_kind == "extension" else "ui:7:synthetic"
    prefix = "bridge:" if host_kind == "extension" else "ui:"
    monkey_host = FakeHost(methods=advertised, version="0.1.29", host=prefix.rstrip(":"))
    bridge_host(monkey_host)
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "hello", "mode": "insert"},
        None,
        None,
        ToolContext(browser=_surface(handle)),
    )
    assert result.is_error
    assert (result.details or {}).get("error_code") == "capability_unsupported"
    assert "rich_text_input" in result.text or "rich-text" in result.text
    assert monkey_host.sent == [], "zero wire calls when explicit mode lacks capability"


@pytest.mark.asyncio
async def test_plain_type_on_old_host_sends_no_mode_or_budget_and_keeps_legacy_check(bridge_host) -> None:
    old = FakeHost(methods=("click", "type"), version="0.1.29")
    bridge_host(old)
    ok = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#in", "text": "hello"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not ok.is_error
    assert "Typed into #in" in ok.text
    assert len(old.sent) == 1
    _, wire = old.sent[0]
    assert wire["text"] == "hello"
    assert "mode" not in wire and "budget_s" not in wire

    # Legacy read-back mismatch message preserved byte-for-byte when via != keys.
    mismatch = FakeHost(
        methods=("click", "type"),
        responder=lambda m, p: {"value": "WRONG", "url": "https://example.test/", "title": "T"},
    )
    bridge_host(mismatch)
    bad = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#in", "text": "expected"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert bad.is_error
    assert "fill of #in did not take: the field holds 'WRONG', not 'expected'." in bad.text


# ---------------------------------------------------------------------------
# Client multi-slice loop on rich_text_input hosts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_slice_advances_by_chars_typed_and_never_resends_prefix(bridge_host) -> None:
    received_texts: list[str] = []

    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        text = wire["text"]
        # Simulate a host that stops after 3,000 code points of each slice.
        n = min(len(text), 3000)
        received_texts.append(text)
        return {
            "via": "keys",
            "chars_typed": n,
            "complete": n == len(text),
            "value": "PREFIX_KEPT_" + text[:n][-500:],
            "url": "https://example.test/",
            "title": "Rich",
        }

    host = bridge_host(FakeHost(responder=responder))
    work = ("Para one é🙂\n\n" * 1200)  # > 8,000 code points with CRLF-free content
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": work},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not result.is_error, result.text
    # Concatenating wire slices at their exact typed offsets reconstructs `work`
    # only if cursor advanced by chars_typed with no prefix replay.
    assembled = ""
    for chunk in received_texts:
        assembled += chunk[:3000] if len(chunk) > 3000 else chunk
    # Reconstruct using the invariant slices partition work in order without overlap:
    # verify each call's wire text starts with the expected suffix of `work`.
    expected_wire_texts = []
    cursor = 0
    while cursor < len(work):
        n = min(8000, len(work) - cursor)
        expected_wire_texts.append(work[cursor : cursor + n])
        # Host types min(len(sent), 3000)
        cursor += min(n, 3000)
    # Simulate exact remaining-tail slicing a host performs when returning chars_typed:
    assert received_texts[0] == work[0:8000]
    assert received_texts[1] == work[3000:11000]
    assert received_texts[2] == work[6000:14000]
    assert result.details["complete"] is True
    assert result.details["chars_typed"] == len(work)
    assert result.details["chars_total"] == len(work)
    assert result.details["via"] == "keys"
    assert len(received_texts) < 10
    assert "PREFIX_KEPT_" not in result.text, "never dumps full read-back value"
    for _, wire in host.sent:
        assert "budget_s" in wire and 1.0 <= wire["budget_s"] <= 20.0
        assert "mode" not in wire


@pytest.mark.asyncio
async def test_replace_mode_sent_only_on_first_slice(bridge_host) -> None:
    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        text = wire["text"]
        n = min(len(text), 5000)
        return {"via": "keys", "chars_typed": n, "complete": n == len(text), "value": text[:n][-500:]}

    host = bridge_host(FakeHost(responder=responder))
    work = "y" * 12000
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": work, "mode": "replace"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not result.is_error, result.text
    assert host.sent[0][1].get("mode") == "replace"
    for _, wire in host.sent[1:]:
        assert wire.get("mode") in (None, "insert")
    assert result.details["complete"] is True


@pytest.mark.asyncio
async def test_crlf_and_cr_normalized_once_before_counting_and_slicing(bridge_host) -> None:
    typed: list[str] = []

    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        text = wire["text"]
        typed.append(text)
        return {"via": "keys", "chars_typed": len(text), "complete": True, "value": text[-10:]}

    bridge_host(FakeHost(responder=responder))
    raw = "a\r\nb\rc\nd🙂"
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": raw},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    assert not result.is_error
    assert "".join(typed) == normalized
    assert result.details["chars_typed"] == len(normalized)


@pytest.mark.asyncio
async def test_partial_budget_exhaustion_reports_non_error_with_continuation_guidance(bridge_host, monkeypatch) -> None:
    # Deterministic fake clock: each slice consumes 35 s of the default 90 s budget.
    clock = itertools.count(1000.0, 35.0)
    monkeypatch.setattr(builtin.time, "monotonic", lambda: next(clock))

    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        text = wire["text"]
        n = min(len(text), 2000)
        return {"via": "keys", "chars_typed": n, "complete": n == len(text), "value": text[:n]}

    host = bridge_host(FakeHost(responder=responder))
    work = "z" * 20000
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": work},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not result.is_error, result.text
    assert result.details["complete"] is False
    typed_total = result.details["chars_typed"]
    assert 0 < typed_total < len(work)
    assert result.details["remaining_chars"] == len(work) - typed_total
    assert "ONLY the remaining text" in result.text
    assert "partial" in result.text.lower()


@pytest.mark.asyncio
async def test_zero_progress_stops_immediately_without_spinning(bridge_host) -> None:
    host = bridge_host(
        FakeHost(responder=lambda m, p: {"via": "keys", "chars_typed": 0, "complete": False, "value": "unchanged"})
    )
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "abc"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert result.is_error
    assert len(host.sent) == 1, "zero progress must never spin"
    assert result.details["chars_typed"] == 0
    assert result.details["complete"] is False


@pytest.mark.asyncio
async def test_bridge_error_on_first_slice_returns_error_but_after_progress_returns_partial(bridge_host) -> None:
    def fail_first(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        raise BridgeError(ErrorCode.INTERNAL, "simulated renderer crash", {})

    bridge_host(FakeHost(responder=fail_first))
    r0 = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "hello world"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert r0.is_error

    calls = {"n": 0}

    def fail_second(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            n = min(len(wire["text"]), 3000)
            return {"via": "keys", "chars_typed": n, "complete": False, "value": "x"}
        raise BridgeError(ErrorCode.INTERNAL, "tab renderer busy", {})

    host = bridge_host(FakeHost(responder=fail_second))
    r1 = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "Q" * 12000},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not r1.is_error, r1.text
    assert r1.details["chars_typed"] == 3000
    assert r1.details["complete"] is False
    assert host.sent[1][1]["text"] == "Q" * 8000  # remaining starts right after cursor=3000


@pytest.mark.asyncio
async def test_input_fill_on_rich_host_still_uses_legacy_equality_when_via_not_keys(bridge_host) -> None:
    host = bridge_host(FakeHost())
    ok = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#input", "text": "abc"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not ok.is_error
    assert "Typed into #input" in ok.text
    _, wire = host.sent[0]
    assert "mode" not in wire

    # A non-keys result on a rich host must still run legacy exact-value equality.
    bridge_host(FakeHost(responder=lambda m, w: {"value": "other", "via": "value_setter"}))
    bad = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#input", "text": "abc"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert bad.is_error and "did not take" in bad.text


@pytest.mark.asyncio
async def test_secret_ref_never_uses_keys_path_or_leaks_value(bridge_host) -> None:
    from local_operator.secrets import access
    from local_operator.variables import VariableStore

    secret_value = "synthetic-super-secret-value-98765"
    store = VariableStore(cwd=".")
    store.store_credential("SUDO_PASSWORD", secret_value, "ask")
    from local_operator.secrets import access as secret_access

    orig_retrieve = secret_access.retrieve_secret
    del access

    def no_disk(name: str, base=None) -> bytes:
        raise KeyError(name)

    secret_access.retrieve_secret = no_disk
    try:
        host = bridge_host(
            FakeHost(responder=lambda m, wire: {"value": wire["text"], "via": "value_setter", "url": "https://x.test", "title": "T"})
        )
        ctx = ToolContext(cwd="/tmp", variables=store, browser=_surface())
        result = await builtin.execute_browser(
            "t",
            {"action": "type", "selector": "input[type=password]", "secret_ref": "SUDO_PASSWORD"},
            None,
            None,
            ctx,
        )
        assert not result.is_error, result.text
        assert "Typed the secret stored as 'SUDO_PASSWORD'" in result.text
        assert secret_value not in result.text
        assert secret_value not in repr(result.details)
        assert len(host.sent) == 1
        _, wire = host.sent[0]
        assert wire["text"] == secret_value
        assert "mode" not in wire and "budget_s" not in wire
        assert secret_value in store.redaction_values()
    finally:
        secret_access.retrieve_secret = orig_retrieve


# ---------------------------------------------------------------------------
# paste and press admission / receipts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_paste_capability_gate_on_old_host_never_dials(bridge_host) -> None:
    old = FakeHost(methods=("click", "type"), version="0.1.29")
    bridge_host(old)
    result = await builtin.execute_browser(
        "t",
        {"action": "paste", "selector": "#ed", "text": "hi"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert result.is_error
    assert (result.details or {}).get("error_code") == "capability_unsupported"
    assert "0.1.30" in result.text
    assert old.sent == []


@pytest.mark.asyncio
async def test_paste_handled_and_unhandled_receipts_are_honest_and_bounded(bridge_host) -> None:
    ok_host = bridge_host(
        FakeHost(
            responder=lambda m, wire: {
                "via": "paste_event",
                "trusted": False,
                "handled": True,
                "value": "T" * 500,
                "url": "https://example.test/",
                "title": "Doc",
            }
        )
    )
    long_text = "p" * 5000
    ok = await builtin.execute_browser(
        "t",
        {"action": "paste", "selector": "#ed", "text": long_text, "html": "<p>x</p>"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not ok.is_error
    assert f"Pasted {len(long_text)} characters into #ed (via=paste_event, trusted=false)." in ok.text
    assert "T" * 100 not in ok.text
    assert "value" not in ok.details
    assert ok.details["via"] == "paste_event" and ok.details["trusted"] is False and ok.details["handled"] is True
    assert ok_host.sent[0][1]["html"] == "<p>x</p>"

    no_host = bridge_host(
        FakeHost(
            responder=lambda m, wire: {
                "via": "paste_event",
                "trusted": False,
                "handled": False,
                "value": "",
                "url": "https://example.test/",
                "title": "Doc",
            }
        )
    )
    refused = await builtin.execute_browser(
        "t",
        {"action": "paste", "selector": "#ed", "text": "hi"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert refused.is_error, "unhandled paste must be a tool error so the agent falls back to type"
    assert "'type'" in refused.text and "type" in refused.text.lower()
    assert refused.details["handled"] is False
    assert refused.details["trusted"] is False
    assert no_host.sent[0][0] == "paste"


@pytest.mark.asyncio
async def test_press_on_cmux_refused_and_paste_on_cmux_refused(monkeypatch) -> None:
    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: True)
    monkeypatch.setattr(builtin, "bridge_browser_reachable", lambda **k: _False())
    monkeypatch.setattr(builtin, "ui_browser_reachable", lambda **k: _False())

    async def _false():
        return False

    monkeypatch.setattr(builtin, "bridge_browser_reachable", lambda **k: _false())
    monkeypatch.setattr(builtin, "ui_browser_reachable", lambda **k: _false())
    monkeypatch.setattr(builtin, "_bridge_liveness", lambda: (None, None))
    monkeypatch.setattr(builtin, "_ui_liveness", lambda: (None, None))
    ctx = ToolContext(browser=_surface("surface:9"))
    pr = await builtin.execute_browser("t", {"action": "press", "key": "Enter"}, None, None, ctx)
    assert pr.is_error and "cmux" in pr.text
    pa = await builtin.execute_browser(
        "t", {"action": "paste", "selector": "#e", "text": "x"}, None, None, ctx
    )
    assert pa.is_error and "cmux" in pa.text
