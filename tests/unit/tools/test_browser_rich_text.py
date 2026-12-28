"""Behaviour tests for rich-text `type`, `press`, and `paste` in `builtin.py`.

Exercises public `execute_browser` with synthetic owned surfaces and fake host
clients, asserting wire payloads, slice cursor advancement, budget and focus
stop rules, secret redaction and paste receipts — never source-grepping.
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
            return {
                "key": params.get("key"),
                "navigated": False,
                "url": "https://example.test/",
                "title": "T",
            }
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
def bridge_host(monkeypatch: pytest.MonkeyPatch) -> Callable[[FakeHost], FakeHost]:
    """Pin discovery/liveness so public `execute_browser` uses our FakeHost."""
    holder: dict[str, FakeHost] = {}

    def use(host: FakeHost) -> FakeHost:
        holder["host"] = host
        return host

    async def bridge_reachable(classified: Any = None) -> bool:
        return True

    async def ui_reachable(classified: Any = None) -> bool:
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
        (
            {"action": "click", "selector": "#e", "mode": "insert"},
            "'mode' is only valid for 'type'",
        ),
        (
            {"action": "paste", "selector": "#e", "text": "x", "mode": "insert"},
            "'mode' is only valid for 'type'",
        ),
        (
            {"action": "type", "selector": "#pw", "secret_ref": "SUDO_PASSWORD", "mode": "insert"},
            "cannot be combined with 'mode'",
        ),
        (
            {"action": "type", "selector": "#e", "text": "x", "html": "<b>x</b>"},
            "'html' is only valid for 'paste'",
        ),
        (
            {"action": "paste", "selector": "#e", "text": "x", "secret_ref": "SUDO_PASSWORD"},
            "'secret_ref' is only valid",
        ),
        ({"action": "paste", "selector": "#e"}, "'paste' needs 'text' or 'html'"),
        ({"action": "paste", "text": "x"}, "selector"),
    ],
)
async def test_invalid_mode_html_paste_secret_args_never_reach_wire(
    bridge_host: Callable[[FakeHost], FakeHost], args: dict[str, Any], needle: str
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
@pytest.mark.parametrize(
    "host_kind,advertised", [("extension", ("click", "type")), ("ui", ("click", "type", "press"))]
)
async def test_explicit_mode_refused_locally_on_host_without_rich_text_input(
    bridge_host: Callable[[FakeHost], FakeHost],
    host_kind: str,
    advertised: tuple[str, ...],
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
    details = result.details or {}
    assert details.get("error_code") == "capability_unsupported"
    assert "rich_text_input" in result.text or "rich-text" in result.text
    assert monkey_host.sent == [], "zero wire calls when explicit mode lacks capability"


@pytest.mark.asyncio
async def test_plain_type_on_old_host_sends_no_mode_or_budget_and_keeps_legacy_check(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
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
# F1: full text on wire for setter fills, bounded mismatch quotes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("selector", ["#ta", "#in"])
async def test_f1_22k_textarea_and_input_fill_full_text_in_one_wire_call(
    bridge_host: Callable[[FakeHost], FakeHost], selector: str
) -> None:
    text = ("0123456789abcdef" * 1375)[:22000]
    assert len(text) == 22000

    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        # Mirrors extension input.ts native setter path: value = params.text.
        return {"value": wire["text"], "url": "https://example.test/", "title": "T"}

    host = bridge_host(FakeHost(responder=responder))
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": selector, "text": text},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not result.is_error, result.text[:200]
    assert len(host.sent) == 1, "non-keys setter fill goes in ONE wire call"
    _, wire = host.sent[0]
    assert len(wire["text"]) == 22000, "client never slices setter fill text to 8,000"
    assert wire["text"] == text
    assert "budget_s" not in wire or wire["budget_s"] > 0
    assert "mode" not in wire
    assert len(result.text) < 1000, "success receipt stays concise, never dumps 22k field value"


@pytest.mark.asyncio
async def test_f1_mismatch_error_quotes_bounded_under_1kb(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    text = "A" * 22000
    host = bridge_host(
        FakeHost(responder=lambda m, w: {"value": "B" * 22000, "via": "value_setter"})
    )
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ta", "text": text},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert result.is_error
    assert len(host.sent) == 1
    assert host.sent[0][1]["text"] == text
    assert len(result.text) < 1000, f"mismatch text too long: {len(result.text)}"
    assert "A" * 200 not in result.text and "B" * 200 not in result.text


@pytest.mark.asyncio
async def test_f1_over_100k_non_keys_fill_reraises_one_unsliced_call_not_slices(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    text = "Q" * 105000
    calls: list[str] = []

    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        sent = wire["text"]
        calls.append(sent)
        # Host setter stores exactly what wire carried; slice 1 carries cap only.
        return {"value": sent, "via": "value_setter"}

    bridge_host(FakeHost(responder=responder))
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ta", "text": text},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    # Slice 1 capped at 100k, then ONE unsliced full-text call; never a second
    # 5k-slice setter fill (which would truncate instead of completing).
    assert len(calls) == 2, f"expected capped call + 1 unsliced retry, got {len(calls)}"
    assert len(calls[0]) == 100000 and calls[1] == text
    assert not result.is_error, result.text[:200]


# ---------------------------------------------------------------------------
# Client multi-slice keys loop on rich_text_input hosts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_slice_advances_by_chars_typed_and_never_resends_prefix(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    received_texts: list[str] = []

    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        text = wire["text"]
        # Simulate a host budget loop stopping cleanly after 3,000 code points.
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
    work = "Para one é🙂\n\n" * 1200
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": work},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not result.is_error, result.text
    # F1: each wire slice sends the FULL remaining text (never an 8k client cut).
    expected_wire_texts = [work[c:] for c in range(0, len(work), 3000)]
    assert received_texts == expected_wire_texts
    details = result.details
    assert details is not None
    assert details["complete"] is True
    assert details["chars_typed"] == len(work)
    assert details["chars_total"] == len(work)
    assert details["via"] == "keys"
    assert len(received_texts) < 10
    assert "PREFIX_KEPT_" not in result.text
    for _, wire in host.sent:
        assert "budget_s" in wire and 1.0 <= wire["budget_s"] <= 8.0
        assert "mode" not in wire


@pytest.mark.asyncio
async def test_replace_mode_sent_only_on_first_slice(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        text = wire["text"]
        n = min(len(text), 5000)
        return {
            "via": "keys",
            "chars_typed": n,
            "complete": n == len(text),
            "value": text[:n][-500:],
        }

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
    details = result.details
    assert details is not None and details["complete"] is True


@pytest.mark.asyncio
async def test_crlf_and_cr_normalized_once_before_counting_and_slicing(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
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
    details = result.details
    assert details is not None and details["chars_typed"] == len(normalized)


@pytest.mark.asyncio
async def test_partial_budget_exhaustion_reports_non_error_with_continuation_guidance(
    bridge_host: Callable[[FakeHost], FakeHost], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deterministic fake clock: each slice consumes 35 s of the default 90 s budget.
    clock = itertools.count(1000.0, 35.0)
    monkeypatch.setattr(builtin.time, "monotonic", lambda: next(clock))

    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        text = wire["text"]
        n = min(len(text), 2000)
        return {"via": "keys", "chars_typed": n, "complete": n == len(text), "value": text[:n]}

    bridge_host(FakeHost(responder=responder))
    work = "z" * 20000
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": work},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not result.is_error, result.text
    details = result.details
    assert details is not None
    assert details["complete"] is False
    typed_total = details["chars_typed"]
    assert 0 < typed_total < len(work)
    assert details["remaining_chars"] == len(work) - typed_total
    assert "ONLY the remaining text" in result.text
    assert "partial" in result.text.lower()


@pytest.mark.asyncio
async def test_zero_progress_stops_immediately_without_spinning(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    host = bridge_host(
        FakeHost(
            responder=lambda m, p: {
                "via": "keys",
                "chars_typed": 0,
                "complete": False,
                "value": "unchanged",
            }
        )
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
    details = result.details
    assert details is not None
    assert details["chars_typed"] == 0
    assert details["complete"] is False


# ---------------------------------------------------------------------------
# F2: interrupted batch/slice never loses confirmed progress or emits bare Retry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [{"timeout_s": 25.0}, {"stalled": "Input.dispatchKeyEvent"}])
async def test_f2_slice1_timeout_or_stall_returns_read_first_interrupted_not_retry(
    bridge_host: Callable[[FakeHost], FakeHost], data: dict[str, Any]
) -> None:
    def fail_first(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        raise BridgeError(ErrorCode.INTERNAL, "type timed out", dict(data))

    host = bridge_host(FakeHost(responder=fail_first))
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "hello world"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert len(host.sent) == 1, "never blind-retry a stalled/timeout slice"
    assert "Retry once" not in result.text and "did not answer within" not in result.text
    assert "Retry;" not in result.text
    details = result.details
    assert details is not None
    assert details["slice_interrupted"] is True
    assert details["complete"] is False
    assert details["chars_typed"] == 0
    assert details["chars_total"] == len("hello world")
    assert "read" in result.text.lower() and "snapshot" in result.text.lower()


@pytest.mark.asyncio
async def test_f2_host_interrupted_result_keeps_confirmed_chars_and_stops(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        return {
            "via": "keys",
            "chars_typed": 50,
            "complete": False,
            "interrupted": True,
            "stopped_reason": "batch_error",
            "value": "batch1tail",
            "url": "https://example.test/",
            "title": "Rich",
        }

    host = bridge_host(FakeHost(responder=responder))
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "Z" * 5000},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert len(host.sent) == 1, "interrupted slice must NOT auto-continue into remaining text"
    details = result.details
    assert details is not None
    assert details["chars_typed"] == 50
    assert details["remaining_chars"] == 4950
    assert details["complete"] is False
    assert details["slice_interrupted"] is True
    assert "50 of 5000" in result.text and "read" in result.text.lower()
    assert "Retry once" not in result.text


@pytest.mark.asyncio
async def test_f2_bridge_error_details_carry_partial_chars_typed_never_value(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    # Option B cross-host: desktop host throws mid-loop error carrying
    # exc.data.chars_typed = 50 (and a hostile value key that must NEVER leak).
    calls = {"n": 0}

    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise BridgeError(
                ErrorCode.INTERNAL,
                "auth prompt interrupted batch",
                {"chars_typed": 50, "value": "SENSITIVE_PARTIAL_FRAGMENT_9988"},
            )
        raise AssertionError("loop must not send slice 2 after interrupted slice")

    host = bridge_host(FakeHost(responder=responder))
    r0 = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "R" * 900},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert len(host.sent) == 1
    assert "Retry once" not in r0.text and "SENSITIVE_PARTIAL_FRAGMENT_9988" not in r0.text
    d0 = r0.details or {}
    assert d0.get("chars_typed") == 50 and d0.get("slice_interrupted") is True
    assert "50 of 900" in r0.text and "value" not in d0
    assert "SENSITIVE_PARTIAL_FRAGMENT_9988" not in repr(d0)

    # Slice 2 failing with chars_typed=50 after clean slice 1 (typed 3,000):
    # cumulative chars_typed must be 3,050 (not undercounted as 3,000) and stop.
    seq = {"n": 0}

    def two_slice(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        seq["n"] += 1
        if seq["n"] == 1:
            return {"via": "keys", "chars_typed": 3000, "complete": False, "value": "x"}
        raise BridgeError(ErrorCode.INTERNAL, "slice 2 auth prompt", {"chars_typed": 50})

    host2 = bridge_host(FakeHost(responder=two_slice))
    r1 = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "Q" * 12000},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert len(host2.sent) == 2, "stopped on slice 2 failure, never a third call"
    assert host2.sent[0][1]["text"] == "Q" * 12000
    assert host2.sent[1][1]["text"] == "Q" * 9000  # remaining after 3,000
    d1 = r1.details or {}
    assert d1.get("chars_typed") == 3050, d1
    assert d1.get("remaining_chars") == 12000 - 3050
    assert d1.get("complete") is False and d1.get("slice_interrupted") is True
    assert "Retry once" not in r1.text and "read" in r1.text.lower()


@pytest.mark.asyncio
async def test_f2_pretyping_typed_refusals_preserve_exact_error(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    def refuse(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        raise BridgeError(ErrorCode.ELEMENT_NOT_FOUND, "#ed is not an editable host", {})

    bridge_host(FakeHost(responder=refuse))
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "hello"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert result.is_error
    details = result.details or {}
    assert details.get("error_code") == "element_not_found"
    assert "slice_interrupted" not in details


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "err_data, needle",
    [
        (
            {
                "reason": "auth_request_pending",
                "action": "key",
                "requestId": None,
            },
            "inline password-manager autofill menu",
        ),
        (
            {
                "reason": "auth_request_pending",
                "action": "input",
                "requestId": "req-123",
            },
            "password manager's prompt",
        ),
        ({}, "browser scope ended"),
    ],
)
async def test_cpr1_owner_refused_pretyping_preserves_exact_typed_refusal(
    bridge_host: Callable[[FakeHost], FakeHost],
    err_data: dict[str, Any],
    needle: str,
) -> None:
    """Desktop pre-key `owner_refused` (auth prompt / ownership) is a 0-key typed refusal.

    Runs public `execute_browser` against `FakeHost` raising a real `BridgeError`
    through the real `_bridge_call` `except BridgeError` mapper (not a hand-built
    problem dict)."""
    msg = f"{needle}, so nothing was dispatched; no keys were sent"

    def refuse(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        raise BridgeError(ErrorCode.OWNER_REFUSED, msg, dict(err_data))

    host = bridge_host(FakeHost(host="ui", responder=refuse))
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "R" * 300},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert result.is_error is True
    assert len(host.sent) == 1
    details = result.details or {}
    assert details.get("error_code") == "owner_refused"
    if "reason" in err_data:
        assert details.get("reason") == err_data["reason"]
    assert needle in result.text
    assert "may still be arriving" not in result.text
    assert "interrupted after confirming" not in result.text
    assert "slice_interrupted" not in details
    assert "chars_typed" not in details


@pytest.mark.asyncio
async def test_cpr1_owner_refused_with_progress_takes_partial_not_typed_refusal(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    # 1) Error path carrying chars_typed=50 -> never the 0-key pre-typing branch,
    #    never blind-resends, never bare retry copy.
    def refuse_after_50(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        raise BridgeError(
            ErrorCode.OWNER_REFUSED,
            "auth prompt interrupted batch after keys",
            {"chars_typed": 50, "reason": "auth_request_pending"},
        )

    host = bridge_host(FakeHost(host="ui", responder=refuse_after_50))
    r_err = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "R" * 300},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert len(host.sent) == 1
    d_err = r_err.details or {}
    assert d_err.get("complete") is False
    assert d_err.get("chars_typed") == 50
    assert d_err.get("slice_interrupted") is True
    assert "Retry once" not in r_err.text

    # 2) Desktop's real mid-loop shape (charsTyped > 0 returns a normal keys
    #    partial with `interrupted: "auth_prompt"`): also stops without resend.
    def desktop_midloop_partial(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        return {
            "via": "keys",
            "chars_typed": 50,
            "complete": False,
            "interrupted": "auth_prompt",
            "value": "R" * 50,
            "url": "https://example.test/",
            "title": "T",
        }

    host2 = bridge_host(FakeHost(host="ui", responder=desktop_midloop_partial))
    r_part = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "R" * 300},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert len(host2.sent) == 1
    assert r_part.is_error is False
    d_part = r_part.details or {}
    assert d_part.get("complete") is False
    assert d_part.get("chars_typed") == 50
    assert d_part.get("remaining_chars") == 250
    assert d_part.get("slice_interrupted") is True
    assert "Retry once" not in r_part.text


# ---------------------------------------------------------------------------
# F4: focus loss stops client loop immediately, never refocuses editor
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f4_focus_loss_stops_after_one_slice_without_refocus(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        return {
            "via": "keys",
            "chars_typed": 50,
            "complete": False,
            "focus_lost": True,
            "stopped_reason": "focus_lost",
            "value": "partial",
        }

    host = bridge_host(FakeHost(responder=responder))
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "W" * 3500},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert len(host.sent) == 1, "focus loss must stop slice loop after first slice"
    details = result.details
    assert details is not None
    assert details["focus_lost"] is True
    assert details["complete"] is False
    assert details["chars_typed"] == 50
    assert details["remaining_chars"] == 3450
    assert "Focus moved away" in result.text
    assert "NOT refocused" in result.text


# ---------------------------------------------------------------------------
# F3: secret_ref never leaks field read-back fragments on any branch
# ---------------------------------------------------------------------------


def _store_with_secret(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> Any:
    from local_operator.secrets import access as secret_access
    from local_operator.variables import VariableStore

    store = VariableStore(cwd=".")
    store.store_credential(name, value, "ask")

    def no_disk(key: str, base: Any = None) -> bytes:
        raise KeyError(key)

    monkeypatch.setattr(secret_access, "retrieve_secret", no_disk)
    return store


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode_case",
    [
        "tail_keys",
        "prefix_keys",
        "setter_mismatch",
        "prefix_no_via",
        "interrupted_keys",
        "bridge_err",
    ],
)
async def test_f3_secret_ref_never_leaks_fragments_after_real_store_redact(
    bridge_host: Callable[[FakeHost], FakeHost],
    monkeypatch: pytest.MonkeyPatch,
    mode_case: str,
) -> None:
    # 600-char passphrase with no API-key prefix shape: VariableStore.redact only
    # masks the exact full value, so any substring in our text would survive.
    secret_value = "Passphrase-" + "".join(chr(97 + (i % 23)) for i in range(580)) + "-EndPhraseXYZ"
    assert len(secret_value) > 550
    store = _store_with_secret(monkeypatch, "LOGIN_SECRET", secret_value)

    def responder(method: str, wire: dict[str, Any]) -> dict[str, Any]:
        if mode_case == "tail_keys":
            return {
                "via": "keys",
                "chars_typed": len(wire["text"]),
                "complete": True,
                "value": secret_value[-500:],
            }
        if mode_case == "prefix_keys":
            return {
                "via": "keys",
                "chars_typed": 100,
                "complete": False,
                "value": secret_value[:100],
            }
        if mode_case == "setter_mismatch":
            return {"via": "value_setter", "value": "wrong-" + secret_value[-200:]}
        if mode_case == "prefix_no_via":
            return {"value": secret_value[:100]}
        if mode_case == "interrupted_keys":
            return {
                "via": "keys",
                "chars_typed": 120,
                "complete": False,
                "interrupted": True,
                "value": secret_value[:120],
            }
        raise BridgeError(ErrorCode.INTERNAL, "renderer failed", {})

    host = bridge_host(FakeHost(responder=responder))
    ctx = ToolContext(cwd="/tmp", variables=store, browser=_surface())
    result = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "secret_ref": "LOGIN_SECRET"},
        None,
        None,
        ctx,
    )
    assert result.is_error, f"{mode_case} must not report clean success: {result.text[:100]}"
    details = result.details or {}
    assert "value" not in details and "tail" not in details and "got" not in details

    # Neither raw result surfaces nor the real store's redaction transform carry
    # any 50/60/100/500-char fragment of the secret.
    red_text = store.redact(result.text)
    red_details = store.redact(str(details))
    windows = [secret_value[i : i + 16] for i in range(0, len(secret_value) - 15)]
    for win in windows:
        assert win not in result.text, f"{mode_case} raw text leaked window {win!r}"
        assert win not in str(details), f"{mode_case} details leaked window"
        assert win not in red_text, f"{mode_case} store.redact(text) leaked window"
        assert win not in red_details, f"{mode_case} store.redact(details) leaked window"
    if mode_case == "bridge_err":
        assert "Field contents are withheld" in result.text, (
            "bridge error must take clean secret-withheld branch, not an "
            f"internal assertion error: {result.text}"
        )

    # Wire never carries mode/budget_s on secret_ref; keys result explicitly refused.
    assert len(host.sent) == 1
    _, wire = host.sent[0]
    assert wire["text"] == secret_value
    assert "mode" not in wire and "budget_s" not in wire
    assert secret_value in store.redaction_values()


@pytest.mark.asyncio
async def test_secret_ref_password_input_succeeds_and_never_echoes_value(
    bridge_host: Callable[[FakeHost], FakeHost], monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_value = "synthetic-super-secret-value-98765"
    store = _store_with_secret(monkeypatch, "SUDO_PASSWORD", secret_value)
    host = bridge_host(
        FakeHost(
            responder=lambda m, wire: {
                "value": wire["text"],
                "via": "value_setter",
                "url": "https://x.test",
                "title": "T",
            }
        )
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
    assert secret_value not in result.text and secret_value not in repr(result.details)
    details = result.details or {}
    assert "value" not in details and "tail" not in details
    assert len(host.sent) == 1
    _, wire = host.sent[0]
    assert wire["text"] == secret_value
    assert "mode" not in wire and "budget_s" not in wire
    assert secret_value in store.redaction_values()


# ---------------------------------------------------------------------------
# input fill legacy equality & F5 paste locator selectors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_input_fill_on_rich_host_still_uses_legacy_equality_when_via_not_keys(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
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
@pytest.mark.parametrize("selector", ['role=textbox[name="Body"]', "label=Body", "text=Body"])
async def test_f5_paste_accepts_accessibility_locator_selectors(
    bridge_host: Callable[[FakeHost], FakeHost], selector: str
) -> None:
    host = bridge_host(FakeHost())
    result = await builtin.execute_browser(
        "t",
        {"action": "paste", "selector": selector, "text": "hello"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not result.is_error, result.text
    assert len(host.sent) == 1
    method, wire = host.sent[0]
    assert method == "paste" and wire["selector"] == selector


@pytest.mark.asyncio
async def test_empty_replace_sends_one_replace_wire_call_and_default_empty_is_non_destructive(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
    # Explicit mode="replace" with text="" clears via host trusted keys and
    # reports complete with chars_typed=0 in exactly one wire call.
    host = bridge_host(
        FakeHost(
            responder=lambda m, wire: {
                "via": "keys",
                "chars_typed": 0,
                "complete": True,
                "value": "",
                "url": "https://example.test/",
                "title": "T",
            }
        )
    )
    r_rep = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": "", "mode": "replace"},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not r_rep.is_error, r_rep.text
    details = r_rep.details or {}
    assert details["complete"] is True and details["chars_typed"] == 0
    assert len(host.sent) == 1
    assert host.sent[0][1]["mode"] == "replace" and host.sent[0][1]["text"] == ""

    # Default mode="" with text="" stays non-destructive (no mode on wire).
    host2 = bridge_host(
        FakeHost(
            responder=lambda m, wire: {
                "via": "keys",
                "chars_typed": 0,
                "complete": True,
                "value": "existing content preserved",
            }
        )
    )
    r_keep = await builtin.execute_browser(
        "t",
        {"action": "type", "selector": "#ed", "text": ""},
        None,
        None,
        ToolContext(browser=_surface()),
    )
    assert not r_keep.is_error, r_keep.text
    assert (r_keep.details or {})["complete"] is True
    assert len(host2.sent) == 1
    assert "mode" not in host2.sent[0][1] and host2.sent[0][1]["text"] == ""


# ---------------------------------------------------------------------------
# paste and press admission / receipts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_paste_capability_gate_on_old_host_never_dials(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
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
    details = result.details or {}
    assert details.get("error_code") == "capability_unsupported"
    assert "0.1.30" in result.text
    assert old.sent == []


@pytest.mark.asyncio
async def test_paste_handled_and_unhandled_receipts_are_honest_and_bounded(
    bridge_host: Callable[[FakeHost], FakeHost],
) -> None:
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
    assert (
        f"Pasted {len(long_text)} characters into #ed (via=paste_event, trusted=false)." in ok.text
    )
    assert "T" * 100 not in ok.text
    ok_details = ok.details or {}
    assert "value" not in ok_details
    assert ok_details["via"] == "paste_event"
    assert ok_details["trusted"] is False and ok_details["handled"] is True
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
    assert refused.is_error, "unhandled paste must be a tool error so agent falls back to type"
    assert "'type'" in refused.text and "type" in refused.text.lower()
    ref_details = refused.details or {}
    assert ref_details["handled"] is False and ref_details["trusted"] is False
    assert no_host.sent[0][0] == "paste"


@pytest.mark.asyncio
async def test_press_on_cmux_refused_and_paste_on_cmux_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _unreachable(classified: Any = None) -> bool:
        return False

    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: True)
    monkeypatch.setattr(builtin, "bridge_browser_reachable", _unreachable)
    monkeypatch.setattr(builtin, "ui_browser_reachable", _unreachable)
    monkeypatch.setattr(builtin, "_bridge_liveness", lambda: (None, None))
    monkeypatch.setattr(builtin, "_ui_liveness", lambda: (None, None))
    ctx = ToolContext(browser=_surface("surface:9"))
    pr = await builtin.execute_browser("t", {"action": "press", "key": "Enter"}, None, None, ctx)
    assert pr.is_error and "cmux" in pr.text
    pa = await builtin.execute_browser(
        "t", {"action": "paste", "selector": "#e", "text": "x"}, None, None, ctx
    )
    assert pa.is_error and "cmux" in pa.text
