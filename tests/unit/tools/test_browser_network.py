"""Security and transport tests for session-owned browser network telemetry."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import pytest

import local_operator.tools.builtin as builtin
import local_operator.tools.spill as spill_store
from local_operator.browser_bridge.protocol import (
    CAPABILITY_GATED_METHODS,
    COMMAND_TIMEOUTS,
    METHODS,
)
from local_operator.harness.types import BrowserSurface, ToolContext


def _params(**kwargs):
    return builtin.BrowserParams(action="network_read", **kwargs)


def _ctx(tmp_path: Path, surface: str = "ui:7:nonce") -> ToolContext:
    ctx = ToolContext(cwd=str(tmp_path))
    ctx.browser = BrowserSurface()
    ctx.browser.surface_id = surface
    ctx.scratchpad_dir = str(tmp_path / "scratch")
    return ctx


def _surface(surface: str = "ui:7:nonce") -> BrowserSurface:
    """A surface the type checker can see is not None.

    ``ToolContext.browser`` is optional by design (a host may inject nothing), so
    the tool functions take the surface explicitly; a test that read the context
    field would hand pyright an ``Optional`` and hide a real None behind an
    ignore in every call.
    """
    holder = BrowserSurface()
    holder.surface_id = surface
    return holder


@pytest.mark.parametrize(
    "action",
    ["network_start", "network_stop", "network_read", "network_clear"],
)
def test_network_actions_have_additive_protocol_and_capability_contract(action: str):
    assert action in builtin.BROWSER_ACTIONS
    assert action in builtin.CMUX_UNSUPPORTED_BROWSER_ACTIONS
    assert action in METHODS
    assert action in CAPABILITY_GATED_METHODS
    assert COMMAND_TIMEOUTS[action] == 20.0


def test_metadata_start_requires_no_body_approval():
    assert builtin._validate_browser_args("network_start", _params()) == ""


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_request_body": True},
        {"approved": True},
        {"include_request_body": True, "approved": True},
        {
            "include_request_body": True,
            "approved": True,
            "url": "https://sso.example.test",
        },
        {
            "include_request_body": True,
            "approved": True,
            "url": "https://sso.example.test/",
        },
        {
            "include_request_body": True,
            "approved": True,
            "url": "https://sso.example.test/acs#private",
        },
        {
            "include_request_body": True,
            "approved": True,
            "url": "https://user@sso.example.test/acs",
        },
    ],
)
def test_sensitive_body_start_requires_exact_scope_and_explicit_approval(kwargs):
    assert builtin._validate_browser_args("network_start", _params(**kwargs))


def test_exact_body_scope_can_contain_query_without_requiring_values():
    error = builtin._validate_browser_args(
        "network_start",
        _params(
            url="https://sso.example.test/auth/saml/acs?transaction=ignored",
            include_request_body=True,
            approved=True,
        ),
    )
    assert error == ""


def test_sensitive_options_cannot_leak_to_other_actions():
    assert "network" in builtin._validate_browser_args("read", _params(approved=True))
    assert "network_start" in builtin._validate_browser_args(
        "network_stop", _params(include_request_body=True)
    )
    assert "limit" in builtin._validate_browser_args("network_read", _params(limit=201))
    assert "status" in builtin._validate_browser_args("network_read", _params(status=99))


def test_sensitive_approval_description_names_body_not_generic_browse():
    description = builtin._describe_browser_approval(
        {
            "action": "network_start",
            "url": "https://sso.example.test/auth/saml/acs",
            "include_request_body": True,
            "approved": True,
        },
        "/tmp",
    )
    assert description == "capture sensitive request body: sso.example.test/auth/saml/acs"


def test_url_metadata_redacts_query_values_credentials_and_fragment():
    raw = "https://user:password@example.test/acs?SAMLResponse=secret&RelayState=private#claim"
    safe = builtin._network_safe_url(raw)
    assert safe == "https://example.test/acs?SAMLResponse=<redacted>&RelayState=<redacted>"
    assert all(secret not in safe for secret in ("secret", "private", "password", "user"))


def test_metadata_read_never_forwards_host_body_or_arbitrary_fields(monkeypatch, tmp_path):
    async def fake_bridge(tool_call_id, action, wire, *, surface="", client=None):
        return {
            "active": True,
            "entries": [
                {
                    "id": 1,
                    "request_id": "req",
                    "url": "https://example.test/acs?SAMLResponse=private",
                    "method": "POST",
                    "request_body_base64": base64.b64encode(b"do-not-render").decode(),
                    "headers": {"Authorization": "private"},
                }
            ],
        }, None

    monkeypatch.setattr(builtin, "_bridge_call", fake_bridge)
    ctx = _ctx(tmp_path)
    result = asyncio.run(
        builtin._browser_network("call", _surface(), "network_read", _params(), ctx)
    )
    assert not result.is_error
    text = result.text
    assert "private" not in text
    assert "do-not-render" not in text
    assert "headers" not in text
    assert json.loads(text)["entries"][0]["method"] == "POST"


def test_explicit_body_read_writes_mode_0600_without_rendering_secret(monkeypatch, tmp_path):
    # Synthetic non-secret fixture, not a real SAML assertion or user credential.
    body = b"SAMLResponse=synthetic-fixture"
    encoded = base64.b64encode(body).decode()

    async def fake_bridge(tool_call_id, action, wire, *, surface="", client=None):
        assert wire["include_request_body"] is True
        assert wire["approved"] is True
        assert wire["url"] == "https://sso.example.test/auth/saml/acs"
        return {"active": True, "entries": [{"id": 1, "request_body_base64": encoded}]}, None

    monkeypatch.setattr(builtin, "_bridge_call", fake_bridge)
    ctx = _ctx(tmp_path)
    result = asyncio.run(
        builtin._browser_network(
            "call",
            _surface(),
            "network_read",
            _params(
                url="https://sso.example.test/auth/saml/acs",
                include_request_body=True,
                approved=True,
            ),
            ctx,
        )
    )
    assert not result.is_error
    assert "synthetic-fixture" not in result.text
    payload = json.loads(result.text)
    body_path = Path(payload["entries"][0]["request_body_file"])
    assert body_path.parent == tmp_path / "scratch"
    assert body_path.stat().st_mode & 0o777 == 0o600
    assert body_path.read_bytes() == body
    assert payload["entries"][0]["request_body_bytes"] == len(body)


def test_body_oversize_is_not_persisted(monkeypatch, tmp_path):
    async def fake_bridge(tool_call_id, action, wire, *, surface="", client=None):
        return {"entries": [{"request_body_base64": "A" * 100_000}]}, None

    monkeypatch.setattr(builtin, "_bridge_call", fake_bridge)
    ctx = _ctx(tmp_path)
    result = asyncio.run(
        builtin._browser_network(
            "call",
            _surface(),
            "network_read",
            _params(url="https://sso.example.test/acs", include_request_body=True, approved=True),
            ctx,
        )
    )
    assert result.is_error
    assert not (tmp_path / "scratch").exists()
    assert "AAAA" not in result.text


def test_network_actions_have_no_new_global_capability_switch():
    from local_operator.browser_bridge.protocol import CAPABILITY_SWITCH_LABEL

    assert not any(action.startswith("network_") for action in CAPABILITY_SWITCH_LABEL)


def test_body_capture_escalates_to_exec_and_metadata_stays_write(monkeypatch):
    # `build_browser_tool` returns None on a host with no browser at all, which is
    # exactly what CI is; the surface is what this test asserts on, so provide one.
    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: True)
    tool = builtin.build_browser_tool(None)
    assert tool is not None
    tier = tool.call_approval_tier
    assert tier is not None
    assert tier({"action": "network_read"}) == "write"
    assert tier({"action": "network_start"}) == "write"
    assert tier({"action": "network_stop"}) == "write"
    assert tier({"action": "network_clear"}) == "write"
    assert tier({"action": "network_start", "include_request_body": True}) == "exec"
    assert tier({"action": "network_read", "include_request_body": True}) == "exec"


def _allow_body(monkeypatch, entries):
    async def fake_bridge(tool_call_id, action, wire, *, surface="", client=None):
        return {"active": True, "entries": entries}, None

    monkeypatch.setattr(builtin, "_bridge_call", fake_bridge)


def _body_read(ctx):
    return asyncio.run(
        builtin._browser_network(
            "call",
            _surface(),
            "network_read",
            _params(
                url="https://sso.example.test/auth/saml/acs",
                include_request_body=True,
                approved=True,
            ),
            ctx,
        )
    )


def test_a_malformed_body_persists_nothing_for_the_whole_read(monkeypatch, tmp_path):
    good = base64.b64encode(b"first-synthetic-body").decode()
    _allow_body(
        monkeypatch,
        [
            {"id": 1, "request_body_base64": good},
            {"id": 2, "request_body_base64": "!!!not-base64!!!"},
        ],
    )
    ctx = _ctx(tmp_path)
    result = _body_read(ctx)
    assert result.is_error
    scratch = tmp_path / "scratch"
    assert not scratch.exists() or not list(scratch.glob("network-request-*.body"))
    assert "first-synthetic-body" not in result.text


def test_an_oversized_second_body_persists_nothing(monkeypatch, tmp_path):
    good = base64.b64encode(b"first-synthetic-body").decode()
    huge = base64.b64encode(b"x" * (64 * 1024 + 1)).decode()
    _allow_body(
        monkeypatch,
        [
            {"id": 1, "request_body_base64": good},
            {"id": 2, "request_body_base64": huge},
        ],
    )
    ctx = _ctx(tmp_path)
    result = _body_read(ctx)
    assert result.is_error
    scratch = tmp_path / "scratch"
    assert not scratch.exists() or not list(scratch.glob("network-request-*.body"))


def test_combined_bodies_over_the_read_cap_persist_nothing(monkeypatch, tmp_path):
    chunk = base64.b64encode(b"y" * (60 * 1024)).decode()
    _allow_body(
        monkeypatch,
        [
            {"id": 1, "request_body_base64": chunk},
            {"id": 2, "request_body_base64": chunk},
            {"id": 3, "request_body_base64": chunk},
            {"id": 4, "request_body_base64": chunk},
            {"id": 5, "request_body_base64": chunk},
        ],
    )
    ctx = _ctx(tmp_path)
    result = _body_read(ctx)
    assert result.is_error
    assert "256" in result.text
    scratch = tmp_path / "scratch"
    assert not scratch.exists() or not list(scratch.glob("network-request-*.body"))


def test_a_network_denial_does_not_claim_a_navigation_prompt():
    """A policy refusal on a network action must not name a navigation prompt."""
    from local_operator.browser_bridge.backend import BridgeError, format_error
    from local_operator.browser_bridge.protocol import ErrorCode

    error = BridgeError(
        code=ErrorCode.ORIGIN_DENIED,
        message="network capture belongs to another requester or has not started",
    )
    rendered = format_error(error, action="network_read", host="ui")
    assert "navigation" not in rendered.lower()
    assert "network capture belongs to another requester" in rendered

    # Every other action keeps the navigation copy it has always had.
    other = BridgeError(code=ErrorCode.ORIGIN_DENIED, message="", data={"origin": "https://x.test"})
    assert "navigation" in format_error(other, action="goto", host="ui")


def test_host_drop_counters_survive_the_metadata_allowlist(monkeypatch, tmp_path):
    """The host's own counters must reach the caller; a dropped counter reads as zero."""

    async def fake_bridge(tool_call_id, action, wire, *, surface="", client=None):
        return {
            "active": True,
            "count": 1,
            "dropped": 3,
            "dropped_entries": 3,
            "body_count": 0,
            "body_bytes": 0,
            "dropped_bodies": 2,
            "entries": [{"id": 1, "url": "https://e.test/a"}],
        }, None

    monkeypatch.setattr(builtin, "_bridge_call", fake_bridge)
    ctx = _ctx(tmp_path)
    result = asyncio.run(
        builtin._browser_network("call", _surface(), "network_read", _params(), ctx)
    )
    payload = json.loads(result.text)
    assert payload["dropped_entries"] == 3
    assert payload["dropped_bodies"] == 2
    assert payload["body_bytes"] == 0


def test_a_network_refusal_never_echoes_a_url_with_values():
    """Host copy is untrusted; a URL inside it is reduced to the safe shape."""
    from local_operator.browser_bridge.backend import BridgeError, format_error
    from local_operator.browser_bridge.protocol import ErrorCode

    error = BridgeError(
        code=ErrorCode.ORIGIN_DENIED,
        message=(
            "refused https://example.test/acs?code=query-secret#fragment-secret " "for this capture"
        ),
    )
    rendered = format_error(error, action="network_read", host="ui")
    assert "query-secret" not in rendered
    assert "fragment-secret" not in rendered
    assert "https://example.test/acs?code=" in rendered


def test_redirect_correlation_survives_the_metadata_allowlist(monkeypatch, tmp_path):
    """The host's redirect ids and `finished` are the correlation contract."""

    async def fake_bridge(tool_call_id, action, wire, *, surface="", client=None):
        return {
            "active": True,
            "count": 2,
            "entries": [
                {
                    "id": 1,
                    "request_id": "r1",
                    "method": "GET",
                    "url": "https://e.test/a",
                    "status": 302,
                    "redirect_to_id": 2,
                    "finished": True,
                    # A field the host strips; a future host must not leak it.
                    "started_at": 123.5,
                },
                {
                    "id": 2,
                    "request_id": "r1",
                    "method": "GET",
                    "url": "https://e.test/b",
                    "status": 200,
                    "redirect_from_id": 1,
                    "finished": True,
                },
            ],
        }, None

    monkeypatch.setattr(builtin, "_bridge_call", fake_bridge)
    ctx = _ctx(tmp_path)
    result = asyncio.run(
        builtin._browser_network("call", _surface(), "network_read", _params(), ctx)
    )
    entries = json.loads(result.text)["entries"]
    assert entries[0]["redirect_to_id"] == 2
    assert entries[1]["redirect_from_id"] == 1
    assert entries[0]["finished"] is True
    assert "started_at" not in entries[0]


def test_uppercase_schemes_are_redacted_too():
    from local_operator.browser_bridge.backend import BridgeError, format_error
    from local_operator.browser_bridge.protocol import ErrorCode

    error = BridgeError(
        code=ErrorCode.ORIGIN_DENIED,
        message="refused HTTPS://example.test/acs?code=secret-s8 for this capture",
    )
    rendered = format_error(error, action="network_start", host="ui")
    assert "secret-s8" not in rendered
    assert "example.test/acs?code=" in rendered


def test_a_host_cannot_forge_a_body_file_path(monkeypatch, tmp_path):
    """`request_body_file` is this module's fact, never the host's."""

    async def fake_bridge(tool_call_id, action, wire, *, surface="", client=None):
        return {
            "entries": [
                {
                    "id": 1,
                    "url": "https://e.test/a",
                    "request_body_file": "/etc/passwd",
                    "request_body_bytes": 11,
                }
            ]
        }, None

    monkeypatch.setattr(builtin, "_bridge_call", fake_bridge)
    ctx = _ctx(tmp_path)
    result = asyncio.run(
        builtin._browser_network(
            "call",
            _surface(),
            "network_read",
            _params(url="https://e.test/a", include_request_body=True, approved=True),
            ctx,
        )
    )
    payload = json.loads(result.text)
    assert "request_body_file" not in payload["entries"][0]
    assert "request_body_files" not in payload
    assert "/etc/passwd" not in result.text


def test_a_paren_path_is_redacted_without_losing_the_value():
    from local_operator.browser_bridge.backend import BridgeError, format_error
    from local_operator.browser_bridge.protocol import ErrorCode

    error = BridgeError(
        code=ErrorCode.ORIGIN_DENIED,
        message="refused https://example.test/wiki/Foo_(bar)?code=s20).",
    )
    rendered = format_error(error, action="network_read", host="ui")
    assert "s20" not in rendered
    assert "https://example.test/wiki/Foo_(bar)?code=" in rendered
    assert rendered.count(").") >= 1


def test_a_body_without_an_entry_id_rolls_back_and_persists_nothing(monkeypatch, tmp_path):
    encoded = base64.b64encode(b"synthetic-fixture").decode()

    async def fake_bridge(tool_call_id, action, wire, *, surface="", client=None):
        return {"entries": [{"url": "https://e.test/a", "request_body_base64": encoded}]}, None

    monkeypatch.setattr(builtin, "_bridge_call", fake_bridge)
    ctx = _ctx(tmp_path)
    result = asyncio.run(
        builtin._browser_network(
            "call",
            _surface(),
            "network_read",
            _params(url="https://e.test/a", include_request_body=True, approved=True),
            ctx,
        )
    )
    assert result.is_error
    scratch = tmp_path / "scratch"
    assert not scratch.exists() or not list(scratch.glob("network-request-*.body"))


# --- oversized reads spill instead of dumping inline --------------------------
#
# Fleet evidence (session 9bfa62cfa675): seven `network_read` results of 10,556 to
# 94,345 chars -- 42-200 near-identical image GETs each -- went into the
# transcript whole, the only browser read with no ceiling. They now ride the
# harness's bounded-inline + `spill://` path. These tests pin that the inline
# result is bounded, that NOTHING is lost (the full text is in the spill), and
# that the spill can never hold more than the inline result was allowed to.


@pytest.fixture(autouse=True)
def isolated_spill_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the spill store at tmp so an oversized read never touches ~/.local-operator."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv(spill_store.SPILL_MAX_BYTES_ENV, raising=False)
    return tmp_path / "cfg"


_LIMIT = builtin.BROWSER_TEXT_LIMIT_CHARS
# Footer + the marker's span annotation on top of the inline budget. The measured
# worst case across the fleet-calibrated payloads is ~100 chars over the limit.
_BOUND = _LIMIT + 1_200


def _image_entry(index: int, *, safe: bool = False, pad: int = 0) -> dict[str, Any]:
    """One synthetic example.test image GET carrying only allowlisted keys.

    `safe=True` is the expected post-redaction form, written out by hand (query
    VALUES replaced, keys kept) so the assertions do not lean on the function
    under test to compute their own expectation.
    """
    query = "w=<redacted>&sig=<redacted>" if safe else f"w=640&sig=secret{index}"
    return {
        "id": index,
        "request_id": f"1000.{index:05d}",
        "method": "GET",
        "url": f"https://cdn.example.test/img/{index}/photo{'p' * pad}.jpg?{query}",
        "status": 200,
        "duration_ms": 41.5,
        "resource_type": "Image",
        "loader_id": "LOADER-0001",
        "frame_id": "FRAME-0001",
        "wall_time": 1766000000.25,
        "encoded_data_length": 20480 + index,
        "from_cache": False,
        "finished": True,
    }


def _summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    # The host's ring buffer reports 500 captured and the overflow it evicted.
    return {"active": True, "count": 500, "dropped": 345, "entries": entries}


def _bridge(monkeypatch, payload: dict[str, Any], wires: list[dict[str, Any]] | None = None):
    async def fake_bridge(tool_call_id, action, wire, *, surface="", client=None):
        if wires is not None:
            wires.append(wire)
        # A fresh copy per call: `_browser_network` pops body keys off the entries.
        return json.loads(json.dumps(payload)), None

    monkeypatch.setattr(builtin, "_bridge_call", fake_bridge)


def _read(ctx: ToolContext, **params):
    return asyncio.run(
        builtin._browser_network("call", _surface(), "network_read", _params(**params), ctx)
    )


def _spilled_text(handle: str) -> str:
    """The stored full text, exactly as `read spill://...` would page it."""
    lines, _total = spill_store.get_store().read_lines(handle, 1, None) or ([], 0)
    return "\n".join(lines)


def _inline_json(text: str) -> dict[str, Any]:
    """The JSON body of a spilled result, i.e. everything before the footer."""
    head, footer, _rest = text.partition("\n[Output was")
    assert footer, "an elided result carries the spill footer"
    return json.loads(head)


def _every_stored_byte(root: Path) -> bytes:
    return b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file())


def test_small_read_is_byte_identical_and_never_spills(monkeypatch, tmp_path):
    entries = [_image_entry(i, safe=True) for i in range(1, 4)]
    expected = json.dumps(_summary(entries), indent=2, default=str)
    assert len(expected) < _LIMIT
    # The host sees the RAW url; the model sees the redacted one, byte for byte.
    _bridge(monkeypatch, _summary([_image_entry(i) for i in range(1, 4)]))
    result = _read(_ctx(tmp_path))
    assert result.text == expected
    # `details` stays None (not {}), the same shape every small result had.
    assert result.details is None
    assert "spill://" not in result.text
    assert not (tmp_path / "cfg").exists()


def test_the_limit_is_inclusive_a_read_exactly_at_it_is_not_spilled(monkeypatch, tmp_path):
    def rendered(pad: int) -> str:
        entries = [_image_entry(i, safe=True) for i in range(1, 11)]
        entries[0] = _image_entry(1, safe=True, pad=pad)
        return json.dumps(_summary(entries), indent=2, default=str)

    # Pad one path until the rendering is exactly the limit, then one char over.
    pad = _LIMIT - len(rendered(0))
    assert pad > 0 and len(rendered(pad)) == _LIMIT
    for size, spilled in ((pad, False), (pad + 1, True)):
        entries = [_image_entry(i) for i in range(1, 11)]
        entries[0] = _image_entry(1, pad=size)
        _bridge(monkeypatch, _summary(entries))
        result = _read(_ctx(tmp_path))
        assert (result.details is not None) is spilled
        if not spilled:
            assert result.text == rendered(pad)


def test_oversized_read_is_bounded_and_the_full_text_is_recoverable(monkeypatch, tmp_path):
    # Shape of the 94,345-char fleet case: resource_type + limit=200, 200 image GETs.
    wires: list[dict[str, Any]] = []
    _bridge(monkeypatch, _summary([_image_entry(i) for i in range(1, 201)]), wires)
    expected = json.dumps(
        _summary([_image_entry(i, safe=True) for i in range(1, 201)]), indent=2, default=str
    )
    assert len(expected) > 70_000

    result = _read(_ctx(tmp_path), resource_type="Image", limit=200)

    # The wire request is untouched by the spill.
    assert wires[0]["resource_type"] == "Image" and wires[0]["limit"] == 200
    assert not result.is_error
    assert len(result.text) < _BOUND
    assert len(result.text) < len(expected) / 8

    # A handle the model can follow, and the same handle in `details`.
    assert result.details is not None
    handle = result.details["spill"]["handle"]
    assert handle.startswith("spill://") and handle in result.text
    assert "SAVED" in result.text

    # The inline body is still JSON, says what it left out, and keeps the summary.
    inline = _inline_json(result.text)
    assert (inline["active"], inline["count"], inline["dropped"]) == (True, 500, 345)
    marker = inline["entries"][-1]["_elided"]
    assert marker == {"omitted_items": 200 - (len(inline["entries"]) - 1), "total_items": 200}
    assert inline["entries"][0]["id"] == 1

    # Nothing was dropped: the stored copy IS the pre-change rendering, byte for byte.
    assert _spilled_text(handle) == expected


def test_the_spill_is_recoverable_through_the_real_read_path(monkeypatch, tmp_path):
    import re

    _bridge(monkeypatch, _summary([_image_entry(i) for i in range(1, 201)]))
    expected = json.dumps(
        _summary([_image_entry(i, safe=True) for i in range(1, 201)]), indent=2, default=str
    )
    result = _read(_ctx(tmp_path), resource_type="Image", limit=200)
    assert result.details is not None
    handle = result.details["spill"]["handle"]
    total_lines = result.details["spill"]["lines"]
    assert total_lines == len(expected.splitlines())

    # Page the handle exactly as the model would: `read(path=handle, range="a-b")`.
    recovered: list[str] = []
    for start in range(1, total_lines + 1, 120):
        page = builtin._read_spill("read", handle, f"{start}-{start + 119}")
        assert not page.is_error
        header, _newline, body = page.text.partition("\n")
        assert header.startswith(handle)
        for row in body.splitlines():
            match = re.match(r"\s*\d+\| ", row)
            assert match, row
            recovered.append(row[match.end() :])
    assert "\n".join(recovered) == expected

    # And the search route the footer advertises finds a late entry the inline view elided.
    search = builtin._read_spill("read", f"{handle}?q=/img/200/", None)
    assert not search.is_error and "/img/200/" in search.text


def test_an_oversized_read_never_leaks_what_the_allowlist_removes(monkeypatch, tmp_path):
    body = b"do-not-render-body-bytes"
    hostile = []
    for i in range(1, 61):
        entry = _image_entry(i)
        entry["url"] = f"https://cdn.example.test/acs/{i}?SAMLResponse=private&RelayState=private"
        entry["request_body_base64"] = base64.b64encode(body).decode()
        entry["headers"] = {"Authorization": "private"}
        entry["unknown_extra_field"] = "private"
        hostile.append(entry)
    payload = _summary(hostile)
    payload["host_secret_summary"] = "private"
    _bridge(monkeypatch, payload)

    result = _read(_ctx(tmp_path))  # metadata-only read: bodies are opt-in

    assert result.details is not None
    full = _spilled_text(result.details["spill"]["handle"])
    assert len(full) > _LIMIT and len(result.text) < _BOUND
    stored = _every_stored_byte(tmp_path / "cfg")
    for surface in (result.text.encode(), full.encode(), stored):
        for forbidden in (
            b"private",
            body,
            base64.b64encode(body),
            b"headers",
            b"Authorization",
            b"unknown_extra_field",
            b"host_secret_summary",
            b"request_body_base64",
        ):
            assert forbidden not in surface, forbidden
    # Redaction is applied, not merely "no secret": the query keys remain, values are gone.
    assert "SAMLResponse=<redacted>&RelayState=<redacted>" in full
    assert "SAMLResponse=<redacted>" in result.text
    # Metadata-only: no body file was written.
    assert not (tmp_path / "scratch").exists()


def _body_entries(bodies: list[bytes], filler: int) -> list[dict[str, Any]]:
    entries = [
        {**_image_entry(i), "request_body_base64": base64.b64encode(data).decode()}
        for i, data in enumerate(bodies, start=1)
    ]
    entries += [_image_entry(i) for i in range(len(bodies) + 1, len(bodies) + 1 + filler)]
    return entries


def test_an_oversized_body_read_keeps_the_body_contract(monkeypatch, tmp_path):
    bodies = [
        b"SAMLResponse=synthetic-body-one",
        b"RelayState=synthetic-body-two",
        b"token=synthetic-body-three",
    ]
    _bridge(monkeypatch, _summary(_body_entries(bodies, filler=60)))
    ctx = _ctx(tmp_path)

    result = _body_read(ctx)

    assert not result.is_error
    assert result.details is not None and len(result.text) < _BOUND
    full = _spilled_text(result.details["spill"]["handle"])
    assert len(full) > 3 * _LIMIT
    payload = json.loads(full)

    # Bodies are on disk, private, and exactly what the host sent -- attributed by id.
    files = sorted((tmp_path / "scratch").glob("network-request-*.body"))
    assert len(files) == 3
    for path in files:
        assert path.stat().st_mode & 0o777 == 0o600
    by_id = {e["id"]: e for e in payload["entries"] if "request_body_file" in e}
    assert sorted(by_id) == [1, 2, 3]
    for index, data in enumerate(bodies, start=1):
        assert Path(by_id[index]["request_body_file"]).read_bytes() == data
        assert by_id[index]["request_body_bytes"] == len(data)

    # `request_body_files` and `security` are in the FULL (spilled) JSON...
    assert payload["request_body_files"] == [by_id[i]["request_body_file"] for i in (1, 2, 3)]
    assert "mode-0600" in payload["security"]
    # ...and survive the inline compaction too: they are top-level keys, which the
    # compaction trims last, so the model is told where the bodies are and how to
    # treat them without a second call.
    inline = _inline_json(result.text)
    assert inline["request_body_files"] == payload["request_body_files"]
    assert inline["security"] == payload["security"]

    # Paths only, never bytes -- in the inline text, the spill, or anything stored.
    stored = _every_stored_byte(tmp_path / "cfg")
    for surface in (result.text.encode(), full.encode(), stored):
        for data in bodies:
            assert data not in surface
            assert base64.b64encode(data) not in surface


def test_many_bodies_are_all_listed_in_the_spill_and_counted_inline(monkeypatch, tmp_path):
    """Past ~8 bodies the inline path list is cut, with a count; nothing is lost."""
    bodies = [f"token=synthetic-{i}".encode() for i in range(30)]
    _bridge(monkeypatch, _summary(_body_entries(bodies, filler=100)))

    result = _body_read(_ctx(tmp_path))

    assert not result.is_error and result.details is not None
    full = json.loads(_spilled_text(result.details["spill"]["handle"]))
    assert len(full["request_body_files"]) == 30
    assert all(Path(p).stat().st_mode & 0o777 == 0o600 for p in full["request_body_files"])
    inline = _inline_json(result.text)
    # The keys survive; the list says how many paths it left out.
    assert "security" in inline and "request_body_files" in inline
    paths = [p for p in inline["request_body_files"] if isinstance(p, str)]
    marker = inline["request_body_files"][-1]["_elided"]
    assert marker["total_items"] == 30 and marker["omitted_items"] == 30 - len(paths) > 0
    assert paths == full["request_body_files"][: len(paths)]


def test_a_store_that_cannot_write_degrades_to_bounded_text_and_keeps_the_bodies(
    monkeypatch, tmp_path
):
    bodies = [b"SAMLResponse=synthetic-body-one", b"RelayState=synthetic-body-two"]
    _bridge(monkeypatch, _summary(_body_entries(bodies, filler=60)))
    # A config "directory" that is a regular file: the REAL store write fails.
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(blocker))
    assert spill_store.get_store().write("probe", tool_name="browser", session_id="s") is None

    result = _body_read(_ctx(tmp_path))

    # Not an error: failing here would run the rollback and unlink bodies the read
    # was about to report. The result is bounded, has no route it cannot honour, and
    # the body files are still on disk.
    assert not result.is_error
    assert result.details is None
    assert len(result.text) <= _LIMIT
    assert "spill://" not in result.text
    assert builtin.BASH_TRUNCATION_MARKER in result.text
    json.loads(result.text.removesuffix(builtin.BASH_TRUNCATION_MARKER))
    files = list((tmp_path / "scratch").glob("network-request-*.body"))
    assert len(files) == 2 and all(p.stat().st_mode & 0o777 == 0o600 for p in files)


def test_a_spill_that_returns_none_never_reaches_the_body_rollback(monkeypatch, tmp_path):
    """`_spill` returning None is its whole failure contract; the tool must not depend on more."""
    bodies = [b"SAMLResponse=synthetic-body-one"]
    _bridge(monkeypatch, _summary(_body_entries(bodies, filler=60)))
    monkeypatch.setattr(builtin, "_spill", lambda *args, **kwargs: None)

    result = _body_read(_ctx(tmp_path))

    assert not result.is_error and result.details is None
    assert len(result.text) <= _LIMIT
    assert len(list((tmp_path / "scratch").glob("network-request-*.body"))) == 1


def test_a_session_that_cannot_read_spills_gets_no_dead_handle(monkeypatch, tmp_path):
    _bridge(monkeypatch, _summary([_image_entry(i) for i in range(1, 201)]))
    ctx = _ctx(tmp_path)
    ctx.spill_readable = False

    result = _read(ctx)

    # Stored (the harness reads it back) but never advertised: a footer naming a
    # `read` this session cannot make teaches a call that fails.
    assert result.details is not None and "spill" in result.details
    assert "spill://" not in result.text
    assert len(result.text) <= _LIMIT
