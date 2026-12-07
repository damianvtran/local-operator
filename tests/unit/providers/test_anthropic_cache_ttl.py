"""The subscription-aware Anthropic prompt-cache TTL policy.

Every branch of ``providers/anthropic_cache_ttl.decide_cache_ttl`` and its two
producers: the wire client (credential kind, overage headers, body markers) and
``SessionStreamFn`` (role stamping). Measured rationale lives in the
policy module's docstring; these tests pin the decisions, not the numbers.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any, cast

import httpx
import pytest

from local_operator.harness.types import ChatRequest, Message, ModelSpec, Usage
from local_operator.providers import anthropic_cache_ttl as policy
from local_operator.providers.anthropic_cache_ttl import (
    cache_role,
    decide_cache_ttl,
    observe_unified_headers,
    overage_active,
)
from local_operator.providers.auth_store import OAuthAccess
from local_operator.providers.clients import AnthropicClient


@pytest.fixture(autouse=True)
def _clean_overage() -> Iterator[None]:
    policy.reset_overage_state()
    yield
    policy.reset_overage_state()


def _decide(**overrides: Any) -> str | None:
    args: dict[str, Any] = {
        "role": "main",
        "subscription": True,
        "overage": False,
        "main_min_context_tokens": 150_000,
        "subagent_min_context_tokens": 0,
        "context_size": lambda: 1_000,
    }
    args.update(overrides)
    return decide_cache_ttl(**args)


# -- roles -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("purpose", "delegated", "expected"),
    [
        ("turn", False, "main"),
        ("turn", True, "subagent"),
        ("cache_keepalive", False, "main"),
        ("cache_keepalive", True, "subagent"),
        ("compaction", False, "auxiliary"),
        ("naming", True, "auxiliary"),
        ("aside", False, "auxiliary"),
        ("clearance", False, "auxiliary"),
        ("supplement_render", False, "auxiliary"),
        ("isolated", False, "auxiliary"),
    ],
)
def test_cache_role(purpose: str, delegated: bool, expected: str) -> None:
    assert cache_role(purpose, delegated) == expected


# -- the decision table --------------------------------------------------------


def test_subscription_main_is_1h_at_any_size() -> None:
    """Claude Code parity: no size gate for the subscription main thread."""
    assert _decide(context_size=lambda: 10) == "1h"
    assert _decide(context_size=lambda: 900_000) == "1h"


def test_subscription_main_does_not_even_size_the_request() -> None:
    def explode() -> int:
        raise AssertionError("size must not be computed for a size-free decision")

    assert _decide(context_size=explode) == "1h"


def test_main_threshold_zero_is_still_the_global_off_switch() -> None:
    """Backwards compatibility: ``cache_ttl_1h_min_context_tokens: 0`` always
    meant "no 1h TTL"; an operator who set it must not start paying 2x writes."""
    assert _decide(main_min_context_tokens=0) is None


@pytest.mark.parametrize("role", ["subagent", "auxiliary"])
def test_subscription_non_main_defaults_to_5m(role: str) -> None:
    assert _decide(role=role, context_size=lambda: 900_000) is None


def test_subagent_threshold_opts_children_in_by_size() -> None:
    opted_in = {"role": "subagent", "subagent_min_context_tokens": 200_000}
    assert _decide(**opted_in, context_size=lambda: 199_999) is None
    assert _decide(**opted_in, context_size=lambda: 200_000) == "1h"


def test_auxiliary_ignores_every_threshold() -> None:
    assert (
        _decide(
            role="auxiliary",
            subscription=False,
            main_min_context_tokens=1,
            subagent_min_context_tokens=1,
            context_size=lambda: 900_000,
        )
        is None
    )


def test_api_key_main_keeps_the_size_threshold() -> None:
    assert _decide(subscription=False, context_size=lambda: 149_999) is None
    assert _decide(subscription=False, context_size=lambda: 150_000) == "1h"


def test_api_key_subagent_defaults_to_never() -> None:
    assert _decide(role="subagent", subscription=False, context_size=lambda: 900_000) is None


def test_overage_drops_the_subscription_main_to_the_api_key_policy() -> None:
    assert _decide(overage=True, context_size=lambda: 10_000) is None
    assert _decide(overage=True, context_size=lambda: 150_000) == "1h"


def test_size_gate_is_stateless_in_both_directions() -> None:
    """No hysteresis: a TTL change never re-writes the cached prefix (measured
    live in review round 1), so a shrink below the threshold simply returns
    the cheaper rate for new writes, and leaving overage restores 1h."""
    assert _decide(subscription=False, context_size=lambda: 160_000) == "1h"
    assert _decide(subscription=False, context_size=lambda: 140_000) is None
    assert _decide(overage=True, context_size=lambda: 100_000) is None
    assert _decide(context_size=lambda: 100_000) == "1h"


# -- overage detection ---------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "overage", "expected"),
    [
        ("allowed", None, False),
        ("allowed_warning", "allowed", False),
        ("rejected", "allowed", True),
        ("rejected", "allowed_warning", True),
        ("rejected", "rejected", False),
        ("rejected", None, False),
    ],
)
def test_overage_detection_matches_claude_code(
    status: str, overage: str | None, expected: bool
) -> None:
    """``isUsingOverage = status == "rejected" && overage-status in {allowed,
    allowed_warning}``, decoded from Claude Code v2.1.274."""
    headers = {policy.UNIFIED_STATUS_HEADER: status}
    if overage is not None:
        headers[policy.UNIFIED_OVERAGE_STATUS_HEADER] = overage
    observe_unified_headers("account:a", headers)
    assert overage_active("account:a") is expected


def test_overage_state_is_per_account_and_self_corrects() -> None:
    observe_unified_headers(
        "account:a",
        {policy.UNIFIED_STATUS_HEADER: "rejected", policy.UNIFIED_OVERAGE_STATUS_HEADER: "allowed"},
    )
    assert overage_active("account:a")
    assert not overage_active("account:b")
    # A response WITHOUT the header (proxy, API key) says nothing.
    observe_unified_headers("account:a", {})
    assert overage_active("account:a")
    # The window reset: the next subscription response re-states the truth.
    observe_unified_headers("account:a", {policy.UNIFIED_STATUS_HEADER: "allowed"})
    assert not overage_active("account:a")
    assert not overage_active("")


# -- the wire client -----------------------------------------------------------


def _request(**update: Any) -> ChatRequest:
    request = ChatRequest(
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5", context_window=1_000_000),
        system_blocks=["instructions", "inventory", "skills", "env"],
        messages=[Message.user("first"), Message.assistant("mid"), Message.user("second")],
        context_tokens_hint=2_000,
    )
    return request.model_copy(update=update)


def _markers(body: dict[str, Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "cache_control" in node:
                found.append(node["cache_control"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(body)
    return found


def _ttls(body: dict[str, Any]) -> set[str | None]:
    markers = _markers(body)
    assert markers, "the breakpoint policy itself must be untouched"
    return {m.get("ttl") for m in markers}


def test_client_subscription_main_small_context_is_1h_on_every_marker() -> None:
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    body = client._build_body(_request(cache_role="main"), oauth=True)
    # ONE TTL per request: Anthropic rejects a 1h marker after a 5m one.
    assert _ttls(body) == {"1h"}


def test_client_role_defaults_from_purpose_when_unstamped() -> None:
    """A request built outside a session stream: a turn is main, an errand is
    auxiliary — the previous behaviour for scripts and one-shots."""
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    assert _ttls(client._build_body(_request(), oauth=True)) == {"1h"}
    assert _ttls(client._build_body(_request(purpose="compaction"), oauth=True)) == {None}


def test_client_subscription_subagent_is_5m_body_byte_identical_to_api_default() -> None:
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    body = client._build_body(
        _request(cache_role="subagent", context_tokens_hint=900_000), oauth=True
    )
    assert _ttls(body) == {None}
    assert "ttl" not in json.dumps(body)


def test_client_subagent_keepalive_stays_5m_while_main_keepalive_follows_main_ttl() -> None:
    """Subagent in-turn keepalive pings must stay on 5m TTL (never 1h) under
    production defaults (150k main / 0 subagent), while main-thread keepalive
    pings continue respecting the main-session TTL policy."""
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)

    subagent_role = cache_role("cache_keepalive", delegated=True)
    main_role = cache_role("cache_keepalive", delegated=False)
    assert subagent_role == "subagent"
    assert main_role == "main"

    # Delegated subagent keepalive: OAuth (60k) and API-key (189k) stay on 5m.
    sub_oauth_ping = client._build_body(
        _request(
            purpose="cache_keepalive",
            cache_role=subagent_role,
            context_tokens_hint=60_000,
        ),
        oauth=True,
    )
    assert _ttls(sub_oauth_ping) == {None}
    assert "ttl" not in json.dumps(sub_oauth_ping)

    sub_key_ping = client._build_body(
        _request(
            purpose="cache_keepalive",
            cache_role=subagent_role,
            context_tokens_hint=189_000,
        ),
        oauth=False,
    )
    assert _ttls(sub_key_ping) == {None}
    assert "ttl" not in json.dumps(sub_key_ping)

    # Main-session keepalive: OAuth (60k) and API-key (>= 150k) keep 1h;
    # API-key below the 150k threshold stays 5m.
    main_oauth_ping = client._build_body(
        _request(
            purpose="cache_keepalive",
            cache_role=main_role,
            context_tokens_hint=60_000,
        ),
        oauth=True,
    )
    assert _ttls(main_oauth_ping) == {"1h"}

    main_key_large_ping = client._build_body(
        _request(
            purpose="cache_keepalive",
            cache_role=main_role,
            context_tokens_hint=189_000,
        ),
        oauth=False,
    )
    assert _ttls(main_key_large_ping) == {"1h"}

    main_key_small_ping = client._build_body(
        _request(
            purpose="cache_keepalive",
            cache_role=main_role,
            context_tokens_hint=60_000,
        ),
        oauth=False,
    )
    assert _ttls(main_key_small_ping) == {None}


def test_client_api_key_main_below_threshold_is_5m() -> None:
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    assert _ttls(client._build_body(_request(cache_role="main"), oauth=False)) == {None}


def test_client_overage_account_reverts_main_to_threshold() -> None:
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    observe_unified_headers(
        "account:acct-1",
        {policy.UNIFIED_STATUS_HEADER: "rejected", policy.UNIFIED_OVERAGE_STATUS_HEADER: "allowed"},
    )
    request = _request(cache_role="main")
    assert _ttls(client._build_body(request, oauth=True, account="account:acct-1")) == {None}
    # A different subscription is not in overage.
    assert _ttls(client._build_body(request, oauth=True, account="account:acct-2")) == {"1h"}


def test_client_subagent_threshold_reaches_the_wire() -> None:
    client = AnthropicClient(
        cache_ttl_1h_min_context_tokens=150_000, subagent_cache_ttl_1h_min_context_tokens=100_000
    )
    big = _request(cache_role="subagent", context_tokens_hint=120_000)
    assert _ttls(client._build_body(big, oauth=True)) == {"1h"}


def test_client_for_spec_threads_the_subagent_threshold() -> None:
    from local_operator.providers.clients import client_for_spec

    client = client_for_spec(
        ModelSpec(provider="anthropic", model_id="claude-opus-5"),
        anthropic_subagent_cache_ttl_1h_min_context_tokens=77_000,
    )
    assert isinstance(client, AnthropicClient)
    assert client._subagent_cache_ttl_1h_min_context_tokens == 77_000


def _oauth(account_id: str | None = "acct-9") -> OAuthAccess:
    return OAuthAccess(access_token="tok", credential_id=7, account_id=account_id, kind="oauth")


def _sse(*events: dict[str, Any]) -> bytes:
    return b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in events)


async def _drive(client: AnthropicClient, request: ChatRequest, oauth: OAuthAccess) -> None:
    async for _ in client.stream(request, None, oauth):
        pass


@pytest.mark.asyncio
async def test_stream_records_overage_from_response_headers_and_next_request_obeys() -> None:
    """The real wire path: a response carrying ``rejected`` + overage
    ``allowed`` flips the NEXT request's main-thread markers to 5m."""
    sent: list[dict[str, Any]] = []
    overage_headers = {
        "content-type": "text/event-stream",
        policy.UNIFIED_STATUS_HEADER: "rejected",
        policy.UNIFIED_OVERAGE_STATUS_HEADER: "allowed",
    }

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content))
        return httpx.Response(
            200,
            headers=overage_headers,
            content=_sse(
                {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
                {"type": "message_stop"},
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AnthropicClient(http_client=http, cache_ttl_1h_min_context_tokens=150_000)
        request = _request(cache_role="main")
        await _drive(client, request, _oauth())
        await _drive(client, request, _oauth())
    assert _ttls(sent[0]) == {"1h"}
    assert overage_active("account:acct-9")
    assert _ttls(sent[1]) == {None}


@pytest.mark.asyncio
async def test_stream_records_overage_on_an_error_response_too() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={
                policy.UNIFIED_STATUS_HEADER: "rejected",
                policy.UNIFIED_OVERAGE_STATUS_HEADER: "allowed_warning",
            },
            json={"type": "error", "error": {"type": "rate_limit_error", "message": "x"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AnthropicClient(http_client=http, cache_ttl_1h_min_context_tokens=150_000)
        with pytest.raises(Exception):
            await _drive(client, _request(cache_role="main"), _oauth(account_id=None))
    # No account id: keyed by credential row instead.
    assert overage_active("credential:7")


# -- SessionStreamFn stamping --------------------------------------------------


def _session_stream(session_id: str = "s-main") -> Any:
    from local_operator.model.configure import SessionStreamFn

    # No auth store: the stamping under test runs before any credential read.
    return SessionStreamFn(cast(Any, None), {}, session_id)


async def _stamped(stream: Any, request: ChatRequest) -> ChatRequest:
    """Run the stream's request preparation and capture what reaches failover."""
    captured: list[ChatRequest] = []

    async def fake_failover(req: ChatRequest, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        captured.append(req)
        if False:  # pragma: no cover - make this an async generator
            yield None

    import local_operator.providers.failover as failover

    original = failover.stream_with_failover
    failover.stream_with_failover = fake_failover  # type: ignore[assignment]
    try:
        async for _ in stream(request, None):
            pass
    except Exception:  # noqa: BLE001 - only the captured request matters
        pass
    finally:
        failover.stream_with_failover = original  # type: ignore[assignment]
    assert captured, "the request never reached the failover driver"
    return captured[0]


@pytest.mark.asyncio
async def test_session_stream_stamps_main_role() -> None:
    stream = _session_stream()
    try:
        stamped = await _stamped(stream, _request())
        assert stamped.cache_role == "main"
    finally:
        await stream.close()


@pytest.mark.asyncio
async def test_session_stream_fork_stamps_subagent() -> None:
    parent = _session_stream()
    child = parent.fork("s-child")
    try:
        stamped = await _stamped(child, _request())
        assert stamped.cache_role == "subagent"
    finally:
        await child.close()
        await parent.close()


@pytest.mark.asyncio
async def test_session_stream_errands_are_auxiliary() -> None:
    stream = _session_stream()
    try:
        for update in ({"purpose": "compaction"}, {"purpose": "naming", "isolated": True}):
            stamped = await _stamped(stream, _request(**update))
            assert stamped.cache_role == "auxiliary"
    finally:
        await stream.close()


# -- after a long-streaming call (subagents) -------------------------------------


def test_subagent_after_long_call_is_1h_on_a_subscription() -> None:
    assert _decide(role="subagent", after_long_call=True) == "1h"
    # Before any long call: the 5m default, exactly as before.
    assert _decide(role="subagent", after_long_call=False) is None


def test_after_long_call_leaves_main_and_auxiliary_alone() -> None:
    # The main thread's own rules decide, with or without the flag.
    assert _decide(after_long_call=True) == "1h"
    assert _decide(subscription=False, after_long_call=True) is None
    assert _decide(overage=True, after_long_call=True) is None
    assert _decide(role="auxiliary", after_long_call=True) is None


def test_overage_still_forces_the_api_key_rules_after_a_long_call() -> None:
    """Overage is billed like the API, where the 1h premium is not worth it
    for a subagent: below the (opt-in) size threshold it stays 5m."""
    assert _decide(role="subagent", overage=True, after_long_call=True) is None
    assert (
        _decide(
            role="subagent",
            overage=True,
            after_long_call=True,
            subagent_min_context_tokens=150_000,
            context_size=lambda: 100_000,
        )
        is None
    )
    # ...and an explicit size opt-in still applies above it.
    assert (
        _decide(
            role="subagent",
            overage=True,
            after_long_call=True,
            subagent_min_context_tokens=150_000,
            context_size=lambda: 200_000,
        )
        == "1h"
    )
    # API-key traffic is not on a subscription at all: unchanged.
    assert _decide(role="subagent", subscription=False, after_long_call=True) is None


def test_main_threshold_zero_still_turns_the_long_call_rule_off() -> None:
    assert _decide(role="subagent", after_long_call=True, main_min_context_tokens=0) is None


class _Clock:
    """``configure.time`` with a monotonic clock a fake stream can advance."""

    def __init__(self) -> None:
        import time as real

        self._real = real
        self.offset = 0.0

    def monotonic(self) -> float:
        return self._real.monotonic() + self.offset

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


async def _run_calls(
    stream: Any,
    request: ChatRequest,
    durations: list[float],
    monkeypatch: Any,
    endings: list[str] | None = None,
) -> list[ChatRequest]:
    """Drive one call per duration and capture what reached failover.

    ``endings`` picks how each call ends: ``"stop"`` (completed, the default),
    ``"error"`` (a terminal ``stop_reason="error"`` frame) or ``"raise"`` (the
    provider stream raises after the time has passed).

    Each fake call advances the stream's clock by its duration while it is
    streaming, so ``_record_stream`` measures exactly that request-start to
    stream-end span, the same clock the analytics ledger records.
    """
    from local_operator.harness.types import StreamEndEvent
    from local_operator.model import configure

    clock = _Clock()
    monkeypatch.setattr(configure, "time", clock)
    captured: list[ChatRequest] = []
    pending = list(durations)
    ends = list(endings or ["stop"] * len(durations))

    async def fake_failover(req: ChatRequest, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        captured.append(req)
        clock.offset += pending.pop(0)
        ending = ends.pop(0)
        if ending == "raise":
            raise RuntimeError("synthetic provider failure")
        yield StreamEndEvent(stop_reason=ending)

    import local_operator.providers.failover as failover

    monkeypatch.setattr(failover, "stream_with_failover", fake_failover)
    for _ in durations:
        try:
            async for _ in stream(request, None):
                pass
        except RuntimeError:
            pass
    return captured


def _wire_ttls(request: ChatRequest, *, oauth: bool = True) -> set[str | None]:
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    return _ttls(client._build_body(request, oauth=oauth))


@pytest.mark.asyncio
async def test_subagent_turn_after_a_300s_call_goes_out_with_1h_markers(monkeypatch) -> None:
    parent = _session_stream()
    child = parent.fork("s-child")
    try:
        first, second, third = await _run_calls(child, _request(), [300.0, 5.0, 5.0], monkeypatch)
    finally:
        await child.close()
        await parent.close()
    # Before any long call: the 5m default, body unchanged.
    assert first.cache_role == "subagent" and not first.cache_after_long_call
    assert _wire_ttls(first) == {None}
    # The 300 s call armed the rule for every later turn, short ones included.
    assert second.cache_after_long_call and third.cache_after_long_call
    assert _wire_ttls(second) == {"1h"}
    assert _wire_ttls(third) == {"1h"}


@pytest.mark.asyncio
async def test_subagent_below_the_threshold_stays_5m(monkeypatch) -> None:
    parent = _session_stream()
    child = parent.fork("s-child")
    try:
        calls = await _run_calls(child, _request(), [239.0, 239.0], monkeypatch)
    finally:
        await child.close()
        await parent.close()
    assert [c.cache_after_long_call for c in calls] == [False, False]
    assert all(_wire_ttls(c) == {None} for c in calls)


@pytest.mark.asyncio
async def test_long_errand_does_not_arm_and_a_fork_starts_clean(monkeypatch) -> None:
    """Only conversation turns count, and the fact is per conversation: a long
    compaction never arms it, and a child forked after the parent's long turn
    starts unarmed."""
    parent = _session_stream()
    try:
        errands = await _run_calls(
            parent, _request(purpose="compaction"), [400.0, 5.0], monkeypatch
        )
        assert not errands[1].cache_after_long_call
        await _run_calls(parent, _request(), [400.0], monkeypatch)
        child = parent.fork("s-child")
        try:
            (child_first,) = await _run_calls(child, _request(), [5.0], monkeypatch)
        finally:
            await child.close()
        assert not child_first.cache_after_long_call
    finally:
        await parent.close()


@pytest.mark.asyncio
async def test_main_thread_after_a_long_call_is_unchanged(monkeypatch) -> None:
    stream = _session_stream()
    try:
        _, after = await _run_calls(stream, _request(), [300.0, 5.0], monkeypatch)
    finally:
        await stream.close()
    assert after.cache_role == "main"
    # Subscription main: 1h with or without the fact; API key below the size
    # threshold: still 5m — the flag does not move the main thread.
    assert _wire_ttls(after) == {"1h"}
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    assert _ttls(client._build_body(after, oauth=False)) == {None}
    assert _ttls(client._build_body(after, oauth=False)) == _ttls(
        client._build_body(after.model_copy(update={"cache_after_long_call": False}), oauth=False)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["error", "raise"])
async def test_a_failed_300s_subagent_call_does_not_arm(monkeypatch, ending: str) -> None:
    """Only a COMPLETED turn arms the rule: a 300 s stream that ends in an
    error frame or raises says nothing reliable about a later turn's length,
    and its failed attempt is not the prefix a next request would re-read."""
    parent = _session_stream()
    child = parent.fork("s-child")
    try:
        _, after = await _run_calls(
            child, _request(), [300.0, 5.0], monkeypatch, endings=[ending, "stop"]
        )
    finally:
        await child.close()
        await parent.close()
    assert not after.cache_after_long_call
    assert _wire_ttls(after) == {None}


@pytest.mark.asyncio
async def test_a_long_isolated_turn_does_not_arm(monkeypatch) -> None:
    """Isolated decoration (a title, a supplement) shares ``purpose="turn"``
    with the conversation but is a one-shot beside it; its duration must not
    arm the conversation's TTL rule."""
    parent = _session_stream()
    child = parent.fork("s-child")
    try:
        await _run_calls(child, _request(isolated=True), [300.0], monkeypatch)
        (after,) = await _run_calls(child, _request(), [5.0], monkeypatch)
    finally:
        await child.close()
        await parent.close()
    assert not after.cache_after_long_call
    assert _wire_ttls(after) == {None}


# -- automation main thread (exec / SDK) ---------------------------------------


def test_automation_main_is_5m_on_every_credential_until_a_long_gap() -> None:
    """An exec/SDK main thread has no idle gap inside the run, so the 1h
    premium buys nothing: 5m on a subscription AND above the API-key size
    threshold, until a long start-to-start gap returns it to the main rules."""
    big = lambda: 200_000  # noqa: E731
    assert _decide(automation=True) is None
    assert _decide(automation=True, subscription=False, context_size=big) is None
    assert _decide(automation=True, after_long_gap=True) == "1h"
    assert (
        _decide(automation=True, after_long_gap=True, subscription=False, context_size=big) == "1h"
    )
    # Without the automation mark the gap flag changes nothing (interactive).
    assert _decide(after_long_gap=False) == "1h"
    assert _decide(subscription=False, context_size=big) == "1h"


def test_automation_flags_leave_subagents_and_auxiliary_alone() -> None:
    assert _decide(role="subagent", automation=True, after_long_call=True) == "1h"
    assert _decide(role="subagent", automation=True) is None
    assert _decide(role="auxiliary", automation=True, after_long_gap=True) is None


def test_automation_after_long_gap_still_honours_the_global_off_switch() -> None:
    assert _decide(automation=True, after_long_gap=True, main_min_context_tokens=0) is None


async def _run_spaced_calls(
    stream: Any,
    request: ChatRequest | list[ChatRequest],
    gaps: list[float],
    monkeypatch: Any,
    *,
    usages: list[Usage | None] | None = None,
    endings: list[str | None] | None = None,
    durations: list[float] | None = None,
) -> list[ChatRequest]:
    """One call per entry; ``gaps[i]`` seconds pass BETWEEN call i-1 and i
    (outside the stream, as a tool run or a ``wait`` would), ``gaps[0]`` before
    the first. ``durations[i]`` advances the clock INSIDE call i (default 0.0).
    ``endings[i]`` picks the terminal frame (``"stop"``, ``"length"``,
    ``"error"``, ``"aborted"``, ``"incomplete"``, ``"raise"``, or ``None`` for
    a stream that ends without a ``StreamEndEvent``). ``request`` may be a
    list, one per gap, so mixed sequences share ONE clock (a fresh clock per
    helper call would reset the offset and hide the gap)."""
    from local_operator.harness.types import StreamEndEvent, StreamUsageEvent
    from local_operator.model import configure

    clock = _Clock()
    monkeypatch.setattr(configure, "time", clock)
    captured: list[ChatRequest] = []
    requests = request if isinstance(request, list) else [request] * len(gaps)
    pending_usages: list[Usage | None] = list(usages) if usages is not None else [None] * len(gaps)
    pending_endings: list[str | None] = (
        list(endings) if endings is not None else ["stop"] * len(gaps)
    )
    pending_durations: list[float] = list(durations) if durations is not None else [0.0] * len(gaps)

    async def fake_failover(req: ChatRequest, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        captured.append(req)
        usage = pending_usages.pop(0)
        ending = pending_endings.pop(0)
        clock.offset += pending_durations.pop(0)
        if usage is not None:
            yield StreamUsageEvent(usage=usage)
        if ending == "raise":
            raise RuntimeError("synthetic provider failure")
        if ending is None:
            return
        yield StreamEndEvent(stop_reason=ending, usage=usage)

    import local_operator.providers.failover as failover

    monkeypatch.setattr(failover, "stream_with_failover", fake_failover)
    for gap, each in zip(gaps, requests, strict=True):
        clock.offset += gap
        try:
            async for _ in stream(each, None):
                pass
        except RuntimeError:
            pass
    return captured


@pytest.mark.asyncio
async def test_exec_main_thread_goes_out_5m_then_1h_after_a_long_tool_gap(monkeypatch) -> None:
    """The real stamping path: a marked stream's back-to-back calls carry 5m
    markers on every breakpoint; once 300 s pass between two calls (a long
    tool, a subagent wait), that call and every later one carry 1h."""
    from local_operator.providers.anthropic_cache_ttl import mark_automation_session

    stream = _session_stream()
    mark_automation_session(type("S", (), {"_stream_fn": stream})())
    try:
        calls = await _run_spaced_calls(
            stream, _request(), [0.0, 3.0, 28.0, 300.0, 2.0], monkeypatch
        )
    finally:
        await stream.close()
    assert all(c.cache_automation for c in calls)
    assert [c.cache_after_long_gap for c in calls] == [False, False, False, True, True]
    assert [_wire_ttls(c) for c in calls] == [{None}, {None}, {None}, {"1h"}, {"1h"}]


@pytest.mark.asyncio
async def test_unmarked_main_thread_is_unchanged_and_errands_do_not_reset_the_gap(
    monkeypatch,
) -> None:
    plain_stream = _session_stream("s-plain")
    try:
        (plain,) = await _run_spaced_calls(plain_stream, _request(), [0.0], monkeypatch)
    finally:
        await plain_stream.close()
    assert not plain.cache_automation and _wire_ttls(plain) == {"1h"}

    stream = _session_stream()
    stream.mark_automation()
    try:
        # An isolated errand 290 s after the first turn must not count as a
        # turn start: the next turn is 300 s after the last TURN, so the gap
        # rule fires. Had the errand reset the clock, the gap would read 10 s.
        first, _errand, after = await _run_spaced_calls(
            stream,
            [_request(), _request(isolated=True), _request()],
            [0.0, 290.0, 10.0],
            monkeypatch,
        )
    finally:
        await stream.close()
    assert _wire_ttls(first) == {None}
    assert after.cache_after_long_gap and _wire_ttls(after) == {"1h"}


def test_mark_automation_session_tolerates_sessions_without_a_stream() -> None:
    from local_operator.providers.anthropic_cache_ttl import mark_automation_session

    mark_automation_session(object())
    mark_automation_session(type("S", (), {"_stream_fn": object()})())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workstream", "team", "marked"),
    [
        (False, None, True),
        (True, None, False),
        (False, "team", False),
        (True, "team", False),
        # ``exec --resume <id>`` with no ``--team`` (the ``sessions`` tool's
        # resume): the argument is None but the constructor's restore already
        # attached the stored team, or recorded it as pending (agent review
        # round 2, MAJOR-1). A resumed solo session is the first row.
        (False, "restored", False),
        (False, "unresolved", False),
    ],
)
async def test_exec_run_session_marks_automation_except_for_workstreams_and_teams(
    monkeypatch, workstream: bool, team: Any, marked: bool
) -> None:
    """``lop exec`` marks a solo session; a ``--workstream`` run (long-lived,
    engaged later) and a team-led run (its manager idles while subagents work;
    agent review round 1, MAJOR-1) keep the ordinary policy. Startup is made
    to fail right after the mark so nothing else of the run executes."""
    import types

    from local_operator import exec_session

    stream = _session_stream()

    class _Stop(Exception):
        pass

    def stop(*_args: Any, **_kwargs: Any) -> None:
        raise _Stop

    monkeypatch.setattr(exec_session, "apply_startup", stop)

    class _Session:
        _stream_fn = stream
        active_team = object() if team == "restored" else None
        _unresolved_team = "lopdev" if team == "unresolved" else ""

        async def dispose(self) -> None:
            return None

    try:
        with pytest.raises(_Stop):
            await exec_session.run_session(
                _Session(),
                "p",
                types.SimpleNamespace(workstream=workstream),
                object() if team == "team" else None,
            )
        assert stream._automation is marked
    finally:
        await stream.close()


# -- keep-alive refreshes automation gap anchor --------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("ping_stop_reason", ["stop", "length"])
async def test_cache_hitting_keepalive_advances_automation_gap_anchor_single_and_chained(
    monkeypatch, ping_stop_reason: str
) -> None:
    """Single and chained non-isolated ``cache_keepalive`` pings that report
    ``cache_read_tokens > 0`` refresh ``_last_turn_started``: a 500 s tool wait
    protected by pings at t=230 s and t=460 s keeps ``cache_after_long_gap``
    False, and a subsequent turn above 150 k stays on 5m on both OAuth and API
    key credentials."""
    warm_hit = Usage(input_tokens=10, cache_read_tokens=86_161, output_tokens=4)

    # Single ping protecting a 300 s tool call (t=0 -> ping@230 -> turn2@300).
    single = _session_stream("s-single")
    single.mark_automation()
    try:
        t1, _ping, t2, t3 = await _run_spaced_calls(
            single,
            [
                _request(),
                _request(purpose="cache_keepalive"),
                _request(),
                _request(context_tokens_hint=160_000),
            ],
            [0.0, 230.0, 70.0, 5.0],
            monkeypatch,
            usages=[None, warm_hit, None, None],
            endings=["stop", ping_stop_reason, "stop", "stop"],
        )
    finally:
        await single.close()
    assert not t1.cache_after_long_gap
    assert not t2.cache_after_long_gap
    assert not t3.cache_after_long_gap
    assert t3.context_tokens_hint == 160_000
    assert _wire_ttls(t2, oauth=True) == {None}
    assert _wire_ttls(t3, oauth=True) == {None}
    assert _wire_ttls(t3, oauth=False) == {None}

    # Chained pings across a 500 s tool call (t=0 -> ping@230 -> ping@460 -> turn2@500).
    chained = _session_stream("s-chained")
    chained.mark_automation()
    try:
        t1, _p1, _p2, t2, t3 = await _run_spaced_calls(
            chained,
            [
                _request(),
                _request(purpose="cache_keepalive"),
                _request(purpose="cache_keepalive"),
                _request(),
                _request(context_tokens_hint=160_000),
            ],
            [0.0, 230.0, 230.0, 40.0, 5.0],
            monkeypatch,
            usages=[None, warm_hit, warm_hit, None, None],
            endings=["stop", ping_stop_reason, ping_stop_reason, "stop", "stop"],
        )
    finally:
        await chained.close()
    assert not t1.cache_after_long_gap
    assert not t2.cache_after_long_gap
    assert not t3.cache_after_long_gap
    assert t3.context_tokens_hint == 160_000
    assert _wire_ttls(t2, oauth=True) == {None}
    assert _wire_ttls(t3, oauth=True) == {None}
    assert _wire_ttls(t3, oauth=False) == {None}


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["error", "aborted", "incomplete", "raise", None])
async def test_failed_or_incomplete_keepalive_does_not_advance_automation_gap_anchor(
    monkeypatch, ending: str | None
) -> None:
    """A ping that errors, aborts, raises, or ends incomplete must NOT advance
    ``_last_turn_started`` — even if a provisional usage event carried
    ``cache_read_tokens > 0``."""
    stream = _session_stream()
    stream.mark_automation()
    provisional_hit = Usage(input_tokens=10, cache_read_tokens=86_161, output_tokens=1)
    try:
        t1, _ping, t2 = await _run_spaced_calls(
            stream,
            [
                _request(),
                _request(purpose="cache_keepalive"),
                _request(context_tokens_hint=160_000),
            ],
            [0.0, 230.0, 70.0],
            monkeypatch,
            usages=[None, provisional_hit, None],
            endings=["stop", ending, "stop"],
        )
    finally:
        await stream.close()
    assert not t1.cache_after_long_gap
    assert t2.cache_after_long_gap
    assert _wire_ttls(t2, oauth=True) == {"1h"}
    assert _wire_ttls(t2, oauth=False) == {"1h"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cold_usage",
    [
        Usage(input_tokens=86_161, cache_read_tokens=0, cache_write_tokens=86_161, output_tokens=4),
        None,
    ],
)
async def test_cold_miss_keepalive_does_not_advance_automation_gap_anchor(
    monkeypatch, cold_usage: Usage | None
) -> None:
    """A completed ping with ``cache_read_tokens == 0`` (or no usage) means the
    cached prefix was already cold: do not advance ``_last_turn_started``."""
    stream = _session_stream()
    stream.mark_automation()
    try:
        t1, _ping, t2 = await _run_spaced_calls(
            stream,
            [
                _request(),
                _request(purpose="cache_keepalive"),
                _request(context_tokens_hint=160_000),
            ],
            [0.0, 230.0, 70.0],
            monkeypatch,
            usages=[None, cold_usage, None],
        )
    finally:
        await stream.close()
    assert not t1.cache_after_long_gap
    assert t2.cache_after_long_gap
    assert _wire_ttls(t2, oauth=True) == {"1h"}
    assert _wire_ttls(t2, oauth=False) == {"1h"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other_kwargs",
    [
        {"purpose": "cache_keepalive", "isolated": True},
        {"purpose": "turn", "isolated": True},
        {"purpose": "aside"},
        {"purpose": "compaction"},
    ],
)
async def test_isolated_or_non_keepalive_auxiliary_does_not_advance_automation_gap_anchor(
    monkeypatch, other_kwargs: dict[str, Any]
) -> None:
    """Isolated calls (even with ``purpose="cache_keepalive"``) and other
    auxiliary purposes (``aside``, ``compaction``) never advance the anchor,
    even when they report ``cache_read_tokens > 0``."""
    stream = _session_stream()
    stream.mark_automation()
    warm_hit = Usage(input_tokens=10, cache_read_tokens=86_161, output_tokens=4)
    try:
        t1, _other, t2 = await _run_spaced_calls(
            stream,
            [
                _request(),
                _request(**other_kwargs),
                _request(context_tokens_hint=160_000),
            ],
            [0.0, 230.0, 70.0],
            monkeypatch,
            usages=[None, warm_hit, None],
        )
    finally:
        await stream.close()
    assert not t1.cache_after_long_gap
    assert t2.cache_after_long_gap
    assert _wire_ttls(t2, oauth=True) == {"1h"}
    assert _wire_ttls(t2, oauth=False) == {"1h"}


@pytest.mark.asyncio
async def test_keepalive_anchors_at_request_start_so_later_long_gap_still_trips(
    monkeypatch,
) -> None:
    """Anthropic refreshes the 5m TTL when the ping STARTS (``started_at``),
    not when its stream finishes: a ping starting at t=230 s that streams for
    50 s (finishing at t=280 s) followed by Turn 2 at t=480 s has a 250 s gap
    since ``started_at`` (>= 240 s), so ``cache_after_long_gap`` must flip."""
    stream = _session_stream()
    stream.mark_automation()
    warm_hit = Usage(input_tokens=10, cache_read_tokens=86_161, output_tokens=4)
    try:
        t1, _ping, t2 = await _run_spaced_calls(
            stream,
            [
                _request(),
                _request(purpose="cache_keepalive"),
                _request(context_tokens_hint=160_000),
            ],
            # t=0: Turn 1 (0 s). t=230: ping starts, streams 50 s -> ends t=280.
            # +200 s wait -> Turn 2 starts at t=480 (250 s after ping start,
            # only 200 s after ping end).
            [0.0, 230.0, 200.0],
            monkeypatch,
            usages=[None, warm_hit, None],
            durations=[0.0, 50.0, 0.0],
        )
    finally:
        await stream.close()
    assert not t1.cache_after_long_gap
    assert t2.cache_after_long_gap
    assert _wire_ttls(t2, oauth=True) == {"1h"}
    assert _wire_ttls(t2, oauth=False) == {"1h"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ping_usage", "provider", "expected_long_gap"),
    [
        # Partial cross-session stable_head hit (7.9% read, 92% rewrite):
        # must NOT mask 5m conversation expiry.
        (
            Usage(
                input_tokens=10,
                cache_read_tokens=15_000,
                cache_write_tokens=174_000,
                output_tokens=4,
            ),
            "anthropic",
            True,
        ),
        (
            Usage(
                input_tokens=10,
                cache_read_tokens=15_000,
                cache_write_tokens=174_000,
                context_tokens=189_010,
                output_tokens=4,
            ),
            "anthropic",
            True,
        ),
        # Just below the 50% bar (49,999 / 100,000): must NOT advance.
        (
            Usage(
                input_tokens=0,
                cache_read_tokens=49_999,
                cache_write_tokens=50_001,
                output_tokens=4,
            ),
            "anthropic",
            True,
        ),
        # Exact 50% boundary (read * 2 == total): DOES advance.
        (
            Usage(
                input_tokens=0,
                cache_read_tokens=50_000,
                cache_write_tokens=50_000,
                output_tokens=4,
            ),
            "anthropic",
            False,
        ),
        # Inclusive-input provider (Gemini/OpenAI convention, context_tokens=0):
        # 15k / 189k (< 50%) rejects; 94.5k / 189k (== 50%) advances.
        (
            Usage(input_tokens=189_000, cache_read_tokens=15_000, output_tokens=4),
            "google-vertex",
            True,
        ),
        (
            Usage(input_tokens=189_000, cache_read_tokens=94_500, output_tokens=4),
            "google-vertex",
            False,
        ),
    ],
)
async def test_partial_head_keepalive_hit_enforces_50_percent_warm_read_bar(
    monkeypatch, ping_usage: Usage, provider: str, expected_long_gap: bool
) -> None:
    """Keep-alive pings must read >= 50% of prompt context from cache
    (matching the keep-alive loops' circuit breaker). A partial cross-session
    ``stable_head`` hit after the conversation's own 5m history expired must
    not advance ``_last_turn_started``."""
    stream = _session_stream()
    stream.mark_automation()
    ping_spec = ModelSpec(provider=provider, model_id="claude-opus-5", context_window=1_000_000)
    try:
        t1, _ping, t2 = await _run_spaced_calls(
            stream,
            [
                _request(),
                _request(purpose="cache_keepalive", model=ping_spec),
                _request(context_tokens_hint=160_000),
            ],
            [0.0, 230.0, 70.0],
            monkeypatch,
            usages=[None, ping_usage, None],
        )
    finally:
        await stream.close()
    assert not t1.cache_after_long_gap
    assert t2.cache_after_long_gap is expected_long_gap
    expected_ttl = {"1h"} if expected_long_gap else {None}
    assert _wire_ttls(t2, oauth=True) == expected_ttl
    assert _wire_ttls(t2, oauth=False) == expected_ttl


@pytest.mark.asyncio
async def test_consumer_cut_keepalive_does_not_advance_automation_gap_anchor(
    monkeypatch,
) -> None:
    """A consumer-cut ping (``usage_estimated=True``) never advances
    ``_last_turn_started``, even if a provisional usage frame carried a warm
    ``cache_read_tokens`` count."""
    stream = _session_stream()
    stream.mark_automation()
    ping_req = _request(purpose="cache_keepalive")
    ping_req.arm_consumer_cut().mark(100)
    warm_hit = Usage(input_tokens=10, cache_read_tokens=86_161, output_tokens=4)
    try:
        t1, _ping, t2 = await _run_spaced_calls(
            stream,
            [_request(), ping_req, _request(context_tokens_hint=160_000)],
            [0.0, 230.0, 70.0],
            monkeypatch,
            usages=[None, warm_hit, None],
        )
    finally:
        await stream.close()
    assert not t1.cache_after_long_gap
    assert t2.cache_after_long_gap
    assert _wire_ttls(t2, oauth=True) == {"1h"}
    assert _wire_ttls(t2, oauth=False) == {"1h"}


@pytest.mark.asyncio
async def test_abandoned_keepalive_generator_does_not_advance_automation_gap_anchor(
    monkeypatch,
) -> None:
    """Closing a keep-alive stream right after ``StreamUsageEvent`` (before
    ``StreamEndEvent``) abandons the stream with ``GeneratorExit``;
    ``_last_turn_started`` must stay untouched."""
    import local_operator.providers.failover as failover
    from local_operator.harness.types import StreamEndEvent, StreamUsageEvent
    from local_operator.model import configure

    clock = _Clock()
    monkeypatch.setattr(configure, "time", clock)
    warm_hit = Usage(input_tokens=10, cache_read_tokens=86_161, output_tokens=4)
    captured: list[ChatRequest] = []

    async def fake_failover(req: ChatRequest, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        captured.append(req)
        if req.purpose == "cache_keepalive":
            yield StreamUsageEvent(usage=warm_hit)
            yield StreamEndEvent(stop_reason="stop", usage=warm_hit)
            return
        yield StreamEndEvent(stop_reason="stop")

    monkeypatch.setattr(failover, "stream_with_failover", fake_failover)
    stream = _session_stream("s-abandoned")
    stream.mark_automation()
    try:
        # Turn 1 at t=0.
        async for _ in stream(_request(), None):
            pass
        # Keep-alive at t=230: read StreamUsageEvent, then close early.
        clock.offset += 230.0
        ping_gen = stream(_request(purpose="cache_keepalive"), None)
        try:
            first_event = await anext(ping_gen)
            assert isinstance(first_event, StreamUsageEvent)
        finally:
            await ping_gen.aclose()
        # Turn 2 at t=300: anchor remained at t=0, so gap >= 240 s trips.
        clock.offset += 70.0
        async for _ in stream(_request(context_tokens_hint=160_000), None):
            pass
    finally:
        await stream.close()
    assert not captured[0].cache_after_long_gap
    assert captured[2].cache_after_long_gap
    assert _wire_ttls(captured[2], oauth=True) == {"1h"}
    assert _wire_ttls(captured[2], oauth=False) == {"1h"}


@pytest.mark.asyncio
async def test_slow_warm_keepalive_in_240_to_300s_window_advances_anchor(
    monkeypatch,
) -> None:
    """A warm keep-alive starting in ``[240s, 300s)`` (e.g., 20 s Turn 1 stream
    + 230 s tool wait = t=250 s, still inside Anthropic's 300 s 5m TTL) proves
    the cache survived and advances ``_last_turn_started`` to 250 s so Turn 2
    at t=310 s and Turn 3 at 160 k stay on 5m."""
    stream = _session_stream("s-slow-warm")
    stream.mark_automation()
    warm_hit = Usage(input_tokens=10, cache_read_tokens=86_161, output_tokens=4)
    try:
        t1, _ping, t2, t3 = await _run_spaced_calls(
            stream,
            [
                _request(),
                _request(purpose="cache_keepalive"),
                _request(),
                _request(context_tokens_hint=160_000),
            ],
            [0.0, 250.0, 60.0, 5.0],
            monkeypatch,
            usages=[None, warm_hit, None, None],
        )
    finally:
        await stream.close()
    assert not t1.cache_after_long_gap
    assert not t2.cache_after_long_gap
    assert not t3.cache_after_long_gap
    assert _wire_ttls(t2, oauth=True) == {None}
    assert _wire_ttls(t3, oauth=True) == {None}
    assert _wire_ttls(t3, oauth=False) == {None}


@pytest.mark.asyncio
async def test_keepalive_end_to_end_through_real_anthropic_client_sse_wire(
    monkeypatch, tmp_path
) -> None:
    """Real end-to-end wire path: ``SessionStreamFn`` drives the real
    ``stream_with_failover`` and ``AnthropicClient`` over ``httpx.MockTransport``
    returning real Anthropic SSE usage frames across a growing shared message
    list (stable ``Message.id``s, so ``ContextTokenTracker.reconcile`` stamps
    ``context_tokens_hint >= 150_000`` on Turn 3).

    Pairs the keep-alive-protected run against an un-pinged control over the
    exact same message sequence and SSE usages: the control flips Turn 3 to
    ``{"1h"}`` on the actual posted JSON body, while the pinged run keeps
    every request — including Turn 3 past 150 k — on 5m (``{None}``)."""
    from contextlib import closing

    from local_operator.model import configure
    from local_operator.model.configure import SessionStreamFn
    from local_operator.providers.auth_store import AuthStore

    def _turn_sse(
        msg_id: str,
        *,
        inp: int,
        write: int,
        read: int,
        stop: str,
        out: int,
    ) -> bytes:
        return _sse(
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "usage": {
                        "input_tokens": inp,
                        "cache_creation_input_tokens": write,
                        "cache_read_input_tokens": read,
                    },
                },
            },
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop},
                "usage": {"output_tokens": out},
            },
            {"type": "message_stop"},
        )

    def _shared_history() -> tuple[list[Message], list[Message], list[Message]]:
        base = [Message.user("first"), Message.assistant("mid"), Message.user("second")]
        turn2 = [*base, Message.assistant("tool call"), Message.user("tool result")]
        turn3 = [*turn2, Message.assistant("next step"), Message.user("continue")]
        return base, turn2, turn3

    original_cache_ttl_for = AnthropicClient._cache_ttl_for

    async def _run_wire_scenario(
        *,
        session_id: str,
        with_pings: bool,
    ) -> tuple[bool, list[dict[str, Any]], list[tuple[str, int | None, bool, str | None]]]:
        clock = _Clock()
        monkeypatch.setattr(configure, "time", clock)

        ttl_observations: list[tuple[str, int | None, bool, str | None]] = []

        def spy_cache_ttl_for(
            self: AnthropicClient,
            request: ChatRequest,
            body: dict[str, Any],
            *,
            oauth: bool,
            account: str,
        ) -> str | None:
            ttl = original_cache_ttl_for(self, request, body, oauth=oauth, account=account)
            ttl_observations.append(
                (request.purpose, request.context_tokens_hint, request.cache_after_long_gap, ttl)
            )
            return ttl

        monkeypatch.setattr(AnthropicClient, "_cache_ttl_for", spy_cache_ttl_for)

        m_turn1, m_turn2, m_turn3 = _shared_history()
        ping_messages = [*m_turn1, Message.user("Reply OK.")]
        if with_pings:
            sequence = [
                (0.0, _request(messages=list(m_turn1))),
                (230.0, _request(purpose="cache_keepalive", messages=list(ping_messages))),
                (230.0, _request(purpose="cache_keepalive", messages=list(ping_messages))),
                (40.0, _request(messages=list(m_turn2))),
                (5.0, _request(messages=list(m_turn3))),
            ]
            sse_responses = [
                _turn_sse("msg_t1", inp=100, write=86_161, read=0, stop="tool_use", out=20),
                _turn_sse("msg_p1", inp=10, write=50, read=86_161, stop="end_turn", out=2),
                _turn_sse("msg_p2", inp=10, write=50, read=86_161, stop="end_turn", out=2),
                _turn_sse("msg_t2", inp=74_000, write=0, read=86_161, stop="tool_use", out=20),
                _turn_sse("msg_t3", inp=100, write=0, read=160_161, stop="end_turn", out=10),
            ]
        else:
            sequence = [
                (0.0, _request(messages=list(m_turn1))),
                (500.0, _request(messages=list(m_turn2))),
                (5.0, _request(messages=list(m_turn3))),
            ]
            sse_responses = [
                _turn_sse("msg_c1", inp=100, write=86_161, read=0, stop="tool_use", out=20),
                _turn_sse("msg_c2", inp=74_000, write=86_161, read=0, stop="tool_use", out=20),
                _turn_sse("msg_c3", inp=100, write=0, read=160_161, stop="end_turn", out=10),
            ]

        posted_bodies: list[dict[str, Any]] = []

        def handler(http_req: httpx.Request) -> httpx.Response:
            posted_bodies.append(json.loads(http_req.content))
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_responses.pop(0),
            )

        settings = {"providers": {"anthropic": {"cache_ttl_1h_min_context_tokens": 150_000}}}
        with closing(AuthStore(tmp_path / f"{session_id}.db", config_dir=tmp_path)) as store:
            store.set_runtime_api_key("anthropic", "sk-ant-test")
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                stream = SessionStreamFn(store, settings, session_id, http_client=http)
                stream.mark_automation()
                try:
                    for gap, req in sequence:
                        clock.offset += gap
                        async for _ in stream(req, None):
                            pass
                    return stream._had_long_gap, posted_bodies, ttl_observations
                finally:
                    await stream.close()

    # Control (no pings): 500 s gap trips _had_long_gap, and Turn 3 reconciles
    # >150 k context_tokens_hint and genuinely promotes to 1h on the wire.
    ctrl_gap, ctrl_bodies, ctrl_obs = await _run_wire_scenario(
        session_id="s-wire-control", with_pings=False
    )
    assert ctrl_gap is True
    assert len(ctrl_bodies) == 3
    assert (ctrl_obs[2][1] or 0) >= 150_000
    assert ctrl_obs[2][2] is True
    assert [_ttls(body) for body in ctrl_bodies] == [{None}, {None}, {"1h"}]

    # Protected by two warm pings at t=230 s and t=460 s: Turn 3 STILL
    # reconciles >= 150 k context_tokens_hint, yet stays on 5m on the wire.
    ping_gap, ping_bodies, ping_obs = await _run_wire_scenario(
        session_id="s-wire-pinged", with_pings=True
    )
    assert ping_gap is False
    assert len(ping_bodies) == 5
    assert (ping_obs[4][1] or 0) >= 150_000
    assert all(not obs[2] for obs in ping_obs)
    assert [_ttls(body) for body in ping_bodies] == [{None}] * 5
    assert all("ttl" not in json.dumps(body) for body in ping_bodies)


# -- automation _had_long_gap self-correction & warm-hit recovery --------------


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Long gap (not previously latched) with real >= 150k cold miss -> latch stays True.
        (
            {
                "had_long_gap": True,
                "previously_latched": False,
                "gap_was_long": True,
                "warm_5m_streak": 0,
                "prompt_tokens": 160_000,
                "cache_read_tokens": 0,
                "warm_cache_hit": False,
            },
            (True, 0),
        ),
        # Long gap (not previously latched) with partial stable_head hit (< 50%) at >= 150k -> True.
        (
            {
                "had_long_gap": True,
                "previously_latched": False,
                "gap_was_long": True,
                "warm_5m_streak": 0,
                "prompt_tokens": 180_000,
                "cache_read_tokens": 15_000,
                "warm_cache_hit": False,
            },
            (True, 0),
        ),
        # Early small-context (< 150k) long gap miss -> unlatches False!
        (
            {
                "had_long_gap": True,
                "previously_latched": False,
                "gap_was_long": True,
                "warm_5m_streak": 0,
                "prompt_tokens": 35_000,
                "cache_read_tokens": 0,
                "warm_cache_hit": False,
            },
            (False, 0),
        ),
        # Non-expiring 245s gap at >= 150k (5m cache survived with warm hit) -> unlatches False!
        (
            {
                "had_long_gap": True,
                "previously_latched": False,
                "gap_was_long": True,
                "warm_5m_streak": 0,
                "prompt_tokens": 180_000,
                "cache_read_tokens": 175_000,
                "warm_cache_hit": True,
            },
            (False, 0),
        ),
        # Already latched + another long gap with warm 1h hit -> stays True (1h doing its job).
        (
            {
                "had_long_gap": True,
                "previously_latched": True,
                "gap_was_long": True,
                "warm_5m_streak": 1,
                "prompt_tokens": 180_000,
                "cache_read_tokens": 175_000,
                "warm_cache_hit": True,
            },
            (True, 0),
        ),
        # Continuous (< 240s) warm hit #1 while latched -> streak increments to 1, still True.
        (
            {
                "had_long_gap": True,
                "previously_latched": True,
                "gap_was_long": False,
                "warm_5m_streak": 0,
                "prompt_tokens": 160_000,
                "cache_read_tokens": 158_000,
                "warm_cache_hit": True,
            },
            (True, 1),
        ),
        # Continuous (< 240s) warm hit #2 while latched -> clears latch to False!
        (
            {
                "had_long_gap": True,
                "previously_latched": True,
                "gap_was_long": False,
                "warm_5m_streak": 1,
                "prompt_tokens": 160_000,
                "cache_read_tokens": 158_000,
                "warm_cache_hit": True,
            },
            (False, 0),
        ),
        # Continuous turn with cold miss resets streak and stays latched.
        (
            {
                "had_long_gap": True,
                "previously_latched": True,
                "gap_was_long": False,
                "warm_5m_streak": 1,
                "prompt_tokens": 160_000,
                "cache_read_tokens": 0,
                "warm_cache_hit": False,
            },
            (True, 0),
        ),
        # Continuous turn with partial <50% read resets streak and stays latched.
        (
            {
                "had_long_gap": True,
                "previously_latched": True,
                "gap_was_long": False,
                "warm_5m_streak": 1,
                "prompt_tokens": 160_000,
                "cache_read_tokens": 15_000,
                "warm_cache_hit": False,
            },
            (True, 0),
        ),
    ],
)
def test_update_automation_long_gap_table(
    kwargs: dict[str, Any], expected: tuple[bool, int]
) -> None:
    assert policy.update_automation_long_gap(**kwargs) == expected


@pytest.mark.asyncio
async def test_early_small_context_long_gap_does_not_permanently_latch_1h_ttl(
    monkeypatch,
) -> None:
    """An early ``>= 240 s`` gap below 150k tokens (e.g. 30k where 5m keep-alive
    was skipped) must NOT permanently latch ``_had_long_gap = True`` and force
    later ``>= 150k`` turns onto 1h writes."""
    stream = _session_stream("s-early-small-gap")
    stream.mark_automation()
    try:
        calls = await _run_spaced_calls(
            stream,
            [
                _request(context_tokens_hint=30_000),
                _request(context_tokens_hint=30_000),
                _request(context_tokens_hint=160_000),
                _request(context_tokens_hint=165_000),
            ],
            [0.0, 310.0, 10.0, 10.0],
            monkeypatch,
            usages=[
                Usage(input_tokens=100, cache_write_tokens=30_000, cache_read_tokens=0),
                Usage(input_tokens=100, cache_write_tokens=30_000, cache_read_tokens=0),
                Usage(input_tokens=100, cache_read_tokens=158_000, cache_write_tokens=2_000),
                Usage(input_tokens=100, cache_read_tokens=163_000, cache_write_tokens=2_000),
            ],
        )
        assert stream._had_long_gap is False
    finally:
        await stream.close()
    # Turn 2 saw the 310 s gap at dispatch, stayed 5m on API key (<150k), and
    # unlatched on completion because prompt_tokens (30,100) < 150,000.
    assert [c.cache_after_long_gap for c in calls] == [False, True, False, False]
    assert [_wire_ttls(c, oauth=False) for c in calls] == [{None}, {None}, {None}, {None}]
    # Even OAuth returns to 5m on Turns 3-4 once the small-context gap unlatches.
    assert _wire_ttls(calls[2], oauth=True) == {None}
    assert _wire_ttls(calls[3], oauth=True) == {None}


@pytest.mark.asyncio
async def test_non_expiring_245s_gap_with_warm_cache_hit_unlatches_immediately(
    monkeypatch,
) -> None:
    """A 245 s gap (inside Anthropic's 300 s 5m TTL) that still observes a warm
    cache hit proves the 5m cache never expired; ``_had_long_gap`` must unlatch
    so Turn 3+ return to 5m."""
    stream = _session_stream("s-245s-warm")
    stream.mark_automation()
    try:
        calls = await _run_spaced_calls(
            stream,
            [
                _request(context_tokens_hint=160_000),
                _request(context_tokens_hint=160_000),
                _request(context_tokens_hint=162_000),
            ],
            [0.0, 245.0, 10.0],
            monkeypatch,
            usages=[
                Usage(input_tokens=100, cache_read_tokens=158_000, cache_write_tokens=2_000),
                Usage(
                    input_tokens=100,
                    cache_read_tokens=160_000,
                    cache_write_tokens=1_500,
                    cache_write_1h_tokens=1_500,
                ),
                Usage(input_tokens=100, cache_read_tokens=161_500, cache_write_tokens=500),
            ],
        )
        assert stream._had_long_gap is False
    finally:
        await stream.close()
    assert [c.cache_after_long_gap for c in calls] == [False, True, False]
    assert _wire_ttls(calls[2], oauth=False) == {None}
    assert _wire_ttls(calls[2], oauth=True) == {None}


@pytest.mark.asyncio
async def test_latched_long_gap_recovers_after_continuous_warm_5m_hits_and_guards_negatives(
    monkeypatch,
) -> None:
    """After a genuine >= 150k cache miss latches ``_had_long_gap``, another long
    gap or partial/cold miss resets the recovery streak and keeps it latched,
    whereas two consecutive continuous (< 240 s) warm-hit turns clear the latch
    back to 5m even when incremental tail writes were billed at 1h while latched."""
    stream = _session_stream("s-warm-recovery")
    stream.mark_automation()
    try:
        calls = await _run_spaced_calls(
            stream,
            [
                _request(context_tokens_hint=160_000),  # 0: initial warm 5m
                _request(context_tokens_hint=160_000),  # 1: 350s gap -> real >=150k miss (latches)
                _request(context_tokens_hint=162_000),  # 2: 10s gap, warm hit #1 (streak=1)
                _request(context_tokens_hint=164_000),  # 3: 350s gap -> resets streak, stays True
                _request(context_tokens_hint=166_000),  # 4: 10s gap, warm hit #1 (streak=1)
                _request(context_tokens_hint=168_000),  # 5: 10s gap, partial <50% -> resets streak
                _request(context_tokens_hint=170_000),  # 6: 10s gap, warm 1h-tail hit #1 (streak=1)
                _request(context_tokens_hint=172_000),  # 7: 10s gap, warm 1h-tail hit #2 -> clears!
                _request(context_tokens_hint=174_000),  # 8: >= 150k -> back on 5m!
            ],
            [0.0, 350.0, 10.0, 350.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            monkeypatch,
            usages=[
                Usage(input_tokens=100, cache_read_tokens=158_000, cache_write_tokens=2_000),
                Usage(input_tokens=100, cache_read_tokens=0, cache_write_tokens=160_000),
                Usage(
                    input_tokens=100,
                    cache_read_tokens=160_000,
                    cache_write_tokens=2_000,
                    cache_write_1h_tokens=2_000,
                ),
                Usage(
                    input_tokens=100,
                    cache_read_tokens=162_000,
                    cache_write_tokens=2_000,
                    cache_write_1h_tokens=2_000,
                ),
                Usage(
                    input_tokens=100,
                    cache_read_tokens=164_000,
                    cache_write_tokens=2_000,
                    cache_write_1h_tokens=2_000,
                ),
                Usage(input_tokens=100, cache_read_tokens=15_000, cache_write_tokens=153_000),
                Usage(
                    input_tokens=100,
                    cache_read_tokens=168_000,
                    cache_write_tokens=2_000,
                    cache_write_1h_tokens=2_000,
                ),
                Usage(
                    input_tokens=100,
                    cache_read_tokens=170_000,
                    cache_write_tokens=2_000,
                    cache_write_1h_tokens=2_000,
                ),
                Usage(input_tokens=100, cache_read_tokens=172_000, cache_write_tokens=2_000),
            ],
        )
        assert stream._had_long_gap is False
    finally:
        await stream.close()
    assert [c.cache_after_long_gap for c in calls] == [
        False,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert _wire_ttls(calls[2], oauth=False) == {"1h"}
    assert _wire_ttls(calls[8], oauth=False) == {None}
    assert _wire_ttls(calls[8], oauth=True) == {None}


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["error", "aborted", "incomplete", "raise"])
async def test_failed_or_zero_token_turn_does_not_falsely_unlatch_long_gap(
    monkeypatch, ending: str
) -> None:
    """An errored, aborted, incomplete, or zero-usage turn must never falsely
    clear ``_had_long_gap``."""
    stream = _session_stream(f"s-fail-{ending}")
    stream.mark_automation()
    try:
        calls = await _run_spaced_calls(
            stream,
            [
                _request(context_tokens_hint=160_000),
                _request(context_tokens_hint=160_000),
                _request(context_tokens_hint=160_000),
            ],
            [0.0, 350.0, 10.0],
            monkeypatch,
            usages=[
                Usage(input_tokens=100, cache_read_tokens=158_000, cache_write_tokens=2_000),
                Usage(input_tokens=100, cache_read_tokens=160_000, cache_write_tokens=500),
                Usage(),
            ],
            endings=["stop", ending, "stop"],
        )
        assert stream._had_long_gap is True
    finally:
        await stream.close()
    assert calls[1].cache_after_long_gap is True
    assert calls[2].cache_after_long_gap is True


@pytest.mark.asyncio
async def test_early_small_context_gap_stays_5m_on_real_anthropic_http_wire(
    monkeypatch, tmp_path
) -> None:
    """Real HTTP wire proof: an early ``>= 240 s`` gap at 30k tokens unlatches
    on completion so once the conversation grows past 150k tokens, the actual
    posted Anthropic JSON body still carries 5m markers (no ``ttl`` field)."""
    from contextlib import closing

    from local_operator.model import configure
    from local_operator.model.configure import SessionStreamFn
    from local_operator.providers.auth_store import AuthStore

    clock = _Clock()
    monkeypatch.setattr(configure, "time", clock)

    def _turn_sse(msg_id: str, *, inp: int, write: int, read: int) -> bytes:
        return _sse(
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "usage": {
                        "input_tokens": inp,
                        "cache_creation_input_tokens": write,
                        "cache_read_input_tokens": read,
                    },
                },
            },
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 10},
            },
            {"type": "message_stop"},
        )

    m1 = [Message.user("step 1")]
    m2 = [*m1, Message.assistant("a1"), Message.user("step 2")]
    m3 = [*m2, Message.assistant("a2"), Message.user("step 3")]
    m4 = [*m3, Message.assistant("a3"), Message.user("step 4")]

    sse_responses = [
        _turn_sse("msg_e1", inp=100, write=30_000, read=0),
        _turn_sse("msg_e2", inp=100, write=30_000, read=0),
        _turn_sse("msg_e3", inp=130_000, write=0, read=30_000),
        _turn_sse("msg_e4", inp=100, write=1_000, read=160_000),
    ]
    posted_bodies: list[dict[str, Any]] = []

    def handler(http_req: httpx.Request) -> httpx.Response:
        posted_bodies.append(json.loads(http_req.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_responses.pop(0),
        )

    settings = {"providers": {"anthropic": {"cache_ttl_1h_min_context_tokens": 150_000}}}
    with closing(AuthStore(tmp_path / "early-wire.db", config_dir=tmp_path)) as store:
        store.set_runtime_api_key("anthropic", "sk-ant-test")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            stream = SessionStreamFn(store, settings, "s-early-wire", http_client=http)
            stream.mark_automation()
            try:
                for gap, msgs in [(0.0, m1), (310.0, m2), (10.0, m3), (10.0, m4)]:
                    clock.offset += gap
                    async for _ in stream(_request(messages=list(msgs)), None):
                        pass
                assert stream._had_long_gap is False
            finally:
                await stream.close()

    assert len(posted_bodies) == 4
    assert [_ttls(body) for body in posted_bodies] == [{None}] * 4
    assert all("ttl" not in json.dumps(body) for body in posted_bodies)


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_kind", ["api_key", "oauth_compacted"])
async def test_real_loopback_http_recovers_from_latched_1h_ttl_despite_1h_tail_writes(
    auth_kind: str, monkeypatch, tmp_path
) -> None:
    """Wave 1 MAJOR-1 regression on real loopback HTTP: once latched on a genuine
    ``>= 150k`` cold miss, Anthropic bills incremental tail writes under
    ``cache_creation.ephemeral_1h_input_tokens`` whenever the request carries
    ``"ttl": "1h"``. Both API-key (``>= 150k``) and OAuth (even compacted to 80k)
    automation sessions must clear ``_had_long_gap -> False`` and revert to 5m on
    the wire after ``AUTOMATION_LONG_GAP_RECOVERY_TURNS`` consecutive fast warm
    hits instead of deadlocking permanently on 1h."""
    import threading
    import time
    from contextlib import closing
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from local_operator.model import configure
    from local_operator.model.configure import SessionStreamFn
    from local_operator.providers.auth_store import AuthStore

    clock = _Clock()
    monkeypatch.setattr(configure, "time", clock)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "empty-cfg"))
    for env_key in ("ANTHROPIC_API_KEY", "ANTHROPIC_OAUTH_TOKEN"):
        monkeypatch.delenv(env_key, raising=False)

    # Server mirrors real Anthropic billing: any incoming request whose markers
    # carry "ttl": "1h" bills cache_creation under ephemeral_1h_input_tokens.
    if auth_kind == "api_key":
        turn_plan = [
            # (gap_s, hint, inp, write, read)
            (0.0, 160_000, 100, 160_000, 0),  # T0: 5m initial write (160k)
            (350.0, 160_000, 100, 160_000, 0),  # T1: 350s gap -> cold miss at 160k (latches!)
            (10.0, 162_000, 100, 2_000, 160_000),  # T2: 1h wire, 1h tail write, warm hit #1
            (
                10.0,
                164_000,
                100,
                2_000,
                162_000,
            ),  # T3: 1h wire, 1h tail write, warm hit #2 -> unlatch
            (10.0, 166_000, 100, 2_000, 164_000),  # T4: reverted to 5m on wire!
        ]
    else:
        # OAuth sends 1h at ANY size while latched, including after compaction to 80k.
        turn_plan = [
            (0.0, 160_000, 100, 160_000, 0),  # T0: 5m initial write (160k)
            (350.0, 160_000, 100, 160_000, 0),  # T1: 350s gap -> cold miss at 160k (latches!)
            (10.0, 80_000, 100, 1_500, 80_000),  # T2: compacted 80k, OAuth 1h wire, warm hit #1
            (10.0, 81_500, 100, 1_500, 81_500),  # T3: OAuth 1h wire, warm hit #2 -> unlatch
            (10.0, 83_000, 100, 1_500, 83_000),  # T4: reverted to 5m on wire!
        ]

    posted_bodies: list[dict[str, Any]] = []
    observed_1h_writes: list[int] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            idx = len(posted_bodies)
            posted_bodies.append(body)
            _gap, _hint, inp, write, read = turn_plan[idx]
            has_1h = "1h" in _ttls(body)
            creation = (
                {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": write}
                if has_1h
                else {"ephemeral_5m_input_tokens": write, "ephemeral_1h_input_tokens": 0}
            )
            observed_1h_writes.append(creation["ephemeral_1h_input_tokens"])
            sse_bytes = _sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": f"msg_{auth_kind}_{idx}",
                        "usage": {
                            "input_tokens": inp,
                            "cache_creation_input_tokens": write,
                            "cache_read_input_tokens": read,
                            "cache_creation": creation,
                        },
                    },
                },
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 8},
                },
                {"type": "message_stop"},
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse_bytes)))
            self.end_headers()
            self.wfile.write(sse_bytes)

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        spec = ModelSpec(
            provider="anthropic",
            model_id="claude-opus-5",
            base_url=base_url,
            context_window=1_000_000,
        )
        settings = {"providers": {"anthropic": {"cache_ttl_1h_min_context_tokens": 150_000}}}
        with closing(AuthStore(tmp_path / f"{auth_kind}.db", config_dir=tmp_path)) as store:
            if auth_kind == "api_key":
                store.set_runtime_api_key("anthropic", "sk-ant-loopback-test")
            else:
                store.upsert_credential(
                    "anthropic",
                    {
                        "type": "oauth",
                        "access": "oauth-loopback-tok",
                        "refresh": "oauth-refresh-tok",
                        "expires": int(time.time() * 1000) + 3_600_000,
                        "account_id": f"acct-{auth_kind}",
                    },
                )
            async with httpx.AsyncClient(trust_env=False) as http:
                stream = SessionStreamFn(store, settings, f"s-loop-{auth_kind}", http_client=http)
                stream.mark_automation()
                try:
                    msgs = [Message.user("start")]
                    for step_idx, (gap, hint, _inp, _write, _read) in enumerate(turn_plan):
                        clock.offset += gap
                        if step_idx > 0:
                            msgs = [
                                *msgs,
                                Message.assistant(f"a{step_idx}"),
                                Message.user(f"u{step_idx}"),
                            ]
                        req = _request(
                            model=spec,
                            messages=list(msgs),
                            context_tokens_hint=hint,
                        )
                        async for _ in stream(req, None):
                            pass
                    assert stream._had_long_gap is False
                finally:
                    await stream.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert len(posted_bodies) == 5
    # T0: 5m -> T1 (350s miss): 1h -> T2 & T3 (latched, billed as 1h tail writes): 1h -> T4: 5m!
    assert [_ttls(b) for b in posted_bodies] == [{None}, {"1h"}, {"1h"}, {"1h"}, {None}]
    # Confirm T2 & T3 actually billed positive ephemeral_1h_input_tokens yet still recovered.
    assert observed_1h_writes[2] > 0 and observed_1h_writes[3] > 0
    assert observed_1h_writes[4] == 0
    assert "ttl" not in json.dumps(posted_bodies[4])
