"""Failover tests: a/b/c rotation, fallback chains, backoff, end-to-end
streaming with fake clients/auth."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import random
import re
import ssl
import time
from collections.abc import AsyncIterator
from http import HTTPStatus
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest

from local_operator.harness.types import (
    DEFAULT_TURN_OUTPUT_TOKENS,
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamReasoningDelta,
    StreamStartEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    Usage,
)
from local_operator.model.configure import build_model_spec, create_stream_fn
from local_operator.network.credentials.store import MeshAwareAuthStore
from local_operator.network.credentials.types import BrokerError
from local_operator.providers import failover as failover_module
from local_operator.providers.auth_store import AuthStore, OAuthAccess
from local_operator.providers.clients import (
    AnthropicClient,
    OpenAICompatClient,
    WireClient,
)
from local_operator.providers.failover import (
    AUTH_RETRY_MAX_ATTEMPTS,
    BACKOFF_CAP_MS,
    CHAIN_EFFORT_LADDER,
    CONNECTIVITY_BACKOFF_CAP_MS,
    CONNECTIVITY_MAX_RETRIES,
    SUPPORTED_EFFORTS,
    AuthRetryKeyState,
    FailoverRouteState,
    FallbackTarget,
    ProviderError,
    RetrySettings,
    _request_has_rotated,
    backoff_delay_ms,
    classify_provider_error,
    connectivity_backoff_delay_ms,
    expand_fallback_candidates,
    expand_fallback_targets,
    is_aggregator_upstream_stream_failure,
    is_auth_error,
    is_connectivity_loss,
    is_context_overflow,
    is_direct_credential_rotation_error,
    is_fast_mode_refusal,
    is_fast_mode_refusal_for,
    is_image_rejection,
    is_request_too_large,
    is_rotation_eligible,
    is_transient_error,
    is_usage_limit_error,
    resolve_chain,
    resolve_chain_key,
    resolve_next_key,
    spec_for_selector,
    spec_for_target,
    stream_with_failover,
    wrap_transport_error,
)

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Tier 1 — a/b/c rotation
# ---------------------------------------------------------------------------


async def test_initial_resolve_returns_first_key() -> None:
    state = AuthRetryKeyState()

    async def resolver(ctx: Any) -> str:
        assert ctx.error is None
        return "key-a"

    assert await resolve_next_key(state, resolver) == "key-a"
    assert state.last_key == "key-a"


async def test_refresh_step_then_sibling_rotation() -> None:
    """401 path: one force-refresh of the same account, then rotate."""
    state = AuthRetryKeyState()
    state.attempted_keys = {"key-a"}
    state.last_key = "key-a"
    sequence: list[str] = ["key-a-refreshed", "key-b"]
    contexts: list[Any] = []

    async def resolver(ctx: Any) -> str | None:
        contexts.append(ctx)
        if not ctx.last_chance:
            return sequence[0] if sequence[0] not in state.attempted_keys else None
        return sequence[1]

    error = ProviderError(401, "unauthorized", auth_error=True)
    first = await resolve_next_key(state, resolver, error)
    assert first == "key-a-refreshed"  # (b) refresh same account
    assert contexts[0].last_chance is False and contexts[0].error is error

    second = await resolve_next_key(state, resolver, error)
    assert second == "key-b"  # (c) sibling
    assert any(ctx.last_chance for ctx in contexts)


def test_the_rotation_class_is_the_one_predicate_both_callers_share() -> None:
    """The failure classes credential rotation may act on, and nothing else.

    ONE definition serves two callers — the ordinary turn's rotation and the
    isolated errand's single extra attempt — precisely so an errand cannot
    recover somewhere its turn would not (or fail where the turn recovers). A
    request the provider READ and refused is the boundary: the same bytes fail
    identically on every account, so there is nothing to rotate to.
    """
    assert is_rotation_eligible(ProviderError(429, "quota", retryable=True))
    assert is_rotation_eligible(ProviderError(500, "overloaded", retryable=True))
    assert is_rotation_eligible(ProviderError(408, "timeout", retryable=True))
    assert is_rotation_eligible(ProviderError(401, "invalid api key", auth_error=True))
    assert is_rotation_eligible(ProviderError(403, "permission denied"))
    # A refusal of the request itself, and the two ends that are not provider
    # failures at all.
    assert not is_rotation_eligible(ProviderError(400, "unsupported field"))
    assert not is_rotation_eligible(ProviderError(404, "no such model"))
    assert not is_rotation_eligible(RuntimeError("not a provider error"))


async def test_usage_limit_skips_refresh_step() -> None:
    """429/usage-limit and 403 are valid-but-denied: skip (b), go to (c)."""
    for error in (
        ProviderError(429, "rate limit", retryable=True),
        ProviderError(403, "quota exhausted"),
        ProviderError(None, "Usage limit reached"),
    ):
        assert is_direct_credential_rotation_error(error)
        state = AuthRetryKeyState()
        state.attempted_keys = {"key-a"}
        state.last_key = "key-a"

        async def resolver(ctx: Any) -> str | None:
            assert ctx.last_chance, f"refresh step must be skipped for {error}"
            return "key-b"

        assert await resolve_next_key(state, resolver, error) == "key-b"


async def test_attempted_key_dedupe_and_cap() -> None:
    state = AuthRetryKeyState()
    calls = {"n": 0}

    async def resolver(ctx: Any) -> str:
        calls["n"] += 1
        return "key-loop"  # same key forever: dedupe must stop it

    first = await resolve_next_key(state, resolver)
    assert first == "key-loop"
    # b and c steps re-query the resolver, but the attempted-keys set
    # rejects the duplicate, so rotation still terminates.
    assert await resolve_next_key(state, resolver, ProviderError(401, "x")) is None
    assert calls["n"] == 3

    # Hard cap at 64 attempts.
    capped = AuthRetryKeyState()
    capped.attempts = AUTH_RETRY_MAX_ATTEMPTS
    assert await resolve_next_key(capped, resolver) is None


async def test_abort_signal_stops_rotation() -> None:
    from local_operator.harness.types import AbortSignal

    state = AuthRetryKeyState()
    signal = AbortSignal()
    signal.abort("user cancelled")

    async def resolver(ctx: Any) -> str:
        return "key-a"

    assert await resolve_next_key(state, resolver, ProviderError(401, "x"), signal=signal) is None


# ---------------------------------------------------------------------------
# Tier 2 — fallback chains
# ---------------------------------------------------------------------------


CHAINS: dict[str, list[str]] = {
    "default": ["openai/gpt-4o-mini"],
    "google/*": ["openrouter/google/*", "anthropic/claude-3-5-sonnet-latest"],
    "openrouter/anthropic/claude-opus": ["anthropic/claude-3-5-sonnet-latest"],
}


def test_resolve_chain_exact_beats_wildcard() -> None:
    chain = resolve_chain("openrouter/anthropic/claude-opus", CHAINS)
    assert chain == ["anthropic/claude-3-5-sonnet-latest"]


def test_resolve_chain_wildcard_specificity() -> None:
    chain = resolve_chain("google/gemini-2.5-pro", CHAINS)
    assert chain == CHAINS["google/*"]
    # Unmatched selectors fall through to the default chain.
    assert resolve_chain("mistral/mistral-large", CHAINS) == CHAINS["default"]


def test_resolve_chain_none_without_default() -> None:
    assert resolve_chain("mistral/x", {"google/*": ["a/b"]}) is None
    assert resolve_chain("mistral/x", {}) is None


def test_resolve_chain_key_reports_which_key_won() -> None:
    """The KEY, by the same specificity that picks the entries.

    `/failovers` shows the user which of several plausible keys is in force, and
    it must be this function's answer rather than a second matching loop that
    can disagree with routing.
    """
    assert resolve_chain_key("openrouter/anthropic/claude-opus", CHAINS) == (
        "openrouter/anthropic/claude-opus"
    )
    assert resolve_chain_key("google/gemini-2.5-pro", CHAINS) == "google/*"
    # No specific key matches, so the default chain is what actually serves.
    assert resolve_chain_key("mistral/mistral-large", CHAINS) == "default"


def test_resolve_chain_key_longest_wildcard_wins() -> None:
    chains = {"a/*": ["x/y"], "a/b/*": ["z/w"]}
    assert resolve_chain_key("a/b/c", chains) == "a/b/*"


def test_resolve_chain_key_none_without_default() -> None:
    # Same "nothing applies" verdict resolve_chain returns, so the two cannot
    # disagree about whether a cascade exists at all.
    assert resolve_chain_key("mistral/x", {"google/*": ["a/b"]}) is None
    assert resolve_chain_key("mistral/x", {}) is None


def test_expand_candidates_provider_wildcard_keeps_model_id() -> None:
    candidates = expand_fallback_candidates(
        "google/gemini-2.5-pro", ["openrouter/google/*", "fixed/model"]
    )
    assert candidates == ["openrouter/google/gemini-2.5-pro", "fixed/model"]


def test_expand_candidates_id_prefixed_wildcard_reprefixes_bare_id() -> None:
    """``provider/sub/*`` entries re-prefix the bare id after the provider."""
    candidates = expand_fallback_candidates(
        "openrouter/google/gemini-x", ["google-antigravity/google/*"]
    )
    # Bare id is everything after the FIRST slash of the current selector.
    assert candidates == ["google-antigravity/google/google/gemini-x"]


def test_expand_candidates_never_emits_current_selector() -> None:
    candidates = expand_fallback_candidates("openai/gpt-4o", ["openai/gpt-4o", "anthropic/claude"])
    assert candidates == ["anthropic/claude"]


def test_structured_fallback_entry_carries_effort() -> None:
    targets = expand_fallback_targets(
        "anthropic/claude-opus-5",
        [{"provider": "openai", "model": "gpt-5.3-codex", "effort": "high"}],
    )
    assert targets == [FallbackTarget("openai/gpt-5.3-codex", "high")]
    spec = spec_for_target(
        ModelSpec(
            provider="anthropic",
            model_id="claude-opus-5",
            base_url="https://api.anthropic.com",
        ),
        targets[0],
    )
    assert spec.provider == "openai"
    assert spec.base_url == "https://api.openai.com/v1"
    assert spec.reasoning_effort == "high"


def test_failover_hop_does_not_reimpose_the_primarys_sampling_on_the_target() -> None:
    """Trap: ``spec_for_target`` carried ``base.temperature``/``top_p`` onto the
    target unconditionally, so a hop from a 0.2-configured primary re-imposed
    on the target exactly the value its own vendor documents against — a live
    wire bug on any target that still sends the pair.

    A sampling value belongs to the MODEL, so the target's own policy wins; the
    session's value rides only into a knob the target leaves open.
    """
    base = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-4-5",
        temperature=0.2,
        top_p=0.9,
    )

    # A target that documents its own values keeps them across the hop.
    two_x = spec_for_target(base, FallbackTarget("google/gemini-2.5-pro", None))
    assert two_x.temperature == 1.0
    assert two_x.top_p == 0.95

    # A target whose policy is to omit is not handed the primary's 0.2.
    three_x = spec_for_target(base, FallbackTarget("google/gemini-3.8-flash", None))
    assert three_x.temperature is None
    assert three_x.top_p is None

    # Per-knob, not per-pair: Qwen seeds both, but a family that seeded only one
    # must not have the other clobbered.
    qwen = spec_for_target(base, FallbackTarget("alibaba/qwen3-coder-plus", None))
    assert qwen.temperature == 0.7
    assert qwen.top_p == 0.8


def test_invalid_structured_effort_is_not_silently_dropped(caplog) -> None:
    """The name is the assertion: dropped, and NOT silently.

    The entry really is discarded - an effort outside the vocabulary is not a
    routing decision this can honour. But a typo deleting a whole fallback hop
    with nothing in the log is how an operator ends up with no failover during
    an outage and no way to trace it to their YAML (review round 29). This
    previously asserted only the `== []`, which the silence also satisfied.
    """
    chain = [{"provider": "openai", "model": "gpt-5", "effort": "turbo"}]
    with caplog.at_level("WARNING"):
        settings = RetrySettings.from_settings(
            {"retry": {"fallbackChains": {"anthropic/claude": chain}}}
        )

    # Expand what NORMALIZATION produced, not the raw config: production always
    # walks the normalized chain, and `_fallback_target` honours a raw mapping
    # on its own, so expanding `chain` here would bypass the function under test.
    assert (
        expand_fallback_targets("anthropic/claude", settings.fallback_chains["anthropic/claude"])
        == []
    )
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "turbo" in messages and "openai/gpt-5" in messages
    # The message has to be actionable: name the vocabulary, not just the typo,
    # and name it as the LADDER it is - `sorted()` puts `max` between `low` and
    # `medium`, which reads as noise to anyone who knows the scale from
    # `/effort` (design round 28).
    # Anchored on the prefix, not a bare substring: a SUPERSET satisfies
    # `"minimal, low, ..." in messages`, so re-admitting `none` to the
    # advertised list would pass while making the sentence contradict itself
    # (`'none' is not accepted ...; expected one of none, ...`) - review round 32
    # built exactly that mutant and it survived.
    assert "expected one of minimal, low, medium, high, xhigh, max" in messages
    # And the claim must be true: `none` IS an effort - `/effort` offers it -
    # it is just not accepted in a chain hop. Copy that overreaches sends the
    # reader to check the wrong thing.
    assert "is not an effort" not in messages
    assert "is not accepted in a fallback chain hop" in messages
    # The chain itself survives: one bad hop is not a reason to lose the rest.
    assert settings.fallback_chains["anthropic/claude"]


def test_the_advertised_fixed_ladder_is_exactly_the_supported_depths() -> None:
    """Keep fixed depth order separate from chain-only reset sentinels.

    `auto` is accepted in a chain but has no ordinal depth. The warning appends
    it to this fixed ladder; `test_fallback_auto` pins that advertised union
    against the chain vocabulary so a new accepted value cannot disappear from
    the diagnostic (the drift pinned in review round 32).
    """
    assert set(CHAIN_EFFORT_LADDER) == SUPPORTED_EFFORTS
    # And it is a ladder, stated LITERALLY. Re-deriving it as
    # `[e for e in EFFORT_ORDER if e in SUPPORTED_EFFORTS]` re-runs the
    # implementation's own comprehension against the same source, so reversing
    # `EFFORT_ORDER` reversed the ladder and the assertion still passed - it
    # could only ever restate the code (review round 33). Written out, it is a
    # decision about what the user reads, and a reordering upstream has to come
    # here and be agreed to.
    assert list(CHAIN_EFFORT_LADDER) == ["minimal", "low", "medium", "high", "xhigh", "max"]


def test_effort_survives_an_unknown_sibling_key(caplog) -> None:
    """`effort` is honoured, so an unrelated `note:` must not cost the user
    their routing - and the warning must not list `effort` among the keys it
    is ignoring while claiming in the same breath that effort is supported.

    Both halves are asserted. The routing is the damage; the self-contradicting
    sentence is what would send the reader looking in the wrong place for it.
    """
    chain = [{"provider": "openai", "model": "gpt-5", "effort": "low", "note": "cheap hop"}]
    with caplog.at_level("WARNING"):
        settings = RetrySettings.from_settings(
            {"retry": {"fallbackChains": {"anthropic/claude": chain}}}
        )

    # The NORMALIZED chain, for the reason above: asserting against `chain`
    # passes even when `_normalize_chain_entry` flattens the effort away, which
    # is the exact bug this test is named for (review round 30).
    normalized = settings.fallback_chains["anthropic/claude"]
    assert [
        (t.selector, t.effort) for t in expand_fallback_targets("anthropic/claude", normalized)
    ] == [("openai/gpt-5", "low")]

    ignored = [
        r.getMessage() for r in caplog.records if "ignoring unsupported key" in r.getMessage()
    ]
    assert len(ignored) == 1 and "note" in ignored[0]
    # The sentence claims effort is honoured; it must not also list it as ignored.
    key_list = ignored[0].split("key(s) ", 1)[1].split(" on entry", 1)[0]
    assert "effort" not in key_list


def test_retry_settings_from_config() -> None:
    settings = RetrySettings.from_settings(
        {
            "retry": {
                "enabled": True,
                "maxRetries": 3,
                "baseDelayMs": 250,
                "modelFallback": False,
                "fallbackChains": {"default": ["a/b"]},
            }
        }
    )
    assert settings.max_retries == 3
    assert settings.base_delay_ms == 250
    assert settings.model_fallback is False
    assert settings.fallback_chains == {"default": ["a/b"]}
    assert settings.usage_aware_fallback is False
    assert settings.usage_reserve_percent == 10
    empty = RetrySettings.from_settings(None)
    assert empty.enabled and empty.max_retries == 10 and empty.base_delay_ms == 500


# ---------------------------------------------------------------------------
# Backoff
# ---------------------------------------------------------------------------


def test_backoff_growth_and_cap() -> None:
    rng = random.Random(42)
    for attempt, expected_base in [(1, 500), (2, 1000), (3, 2000), (4, 4000), (5, 8000), (9, 8000)]:
        delay = backoff_delay_ms(500, attempt, rng=random.Random(0))
        # 25% downward jitter: delay ∈ [0.75*base, base].
        assert int(expected_base * 0.75) <= delay <= expected_base
    _ = rng


# ---------------------------------------------------------------------------
# stream_with_failover
# ---------------------------------------------------------------------------


class FakeAuth:
    """AuthStore stand-in: rotates through a fixed key list per provider."""

    def __init__(self, keys: dict[str, list[str]]) -> None:
        self.keys = {provider: list(keys) for provider, keys in keys.items()}
        self.rotations: list[tuple[str, Any]] = []

    async def get_api_key(
        self, provider: str, session_id: str | None = None, **kwargs: Any
    ) -> str | None:
        pool = self.keys.get(provider, [])
        return pool[0] if pool else None

    def rotate_sibling(
        self,
        provider: str,
        session_id: str | None,
        error: Any,
        api_key: str | None = None,
        *,
        model_id: str = "",
    ) -> bool:
        self.rotations.append((provider, api_key))
        pool = self.keys.get(provider, [])
        if api_key in pool:
            pool.remove(api_key)
        return len(pool) > 0


class ScriptedClient:
    """Yields scripted events or raises on construction/iteration."""

    def __init__(self, events: list[Any] | Exception) -> None:
        self._events = events
        self.calls = 0

    async def stream(
        self, request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        self.calls += 1
        if isinstance(self._events, Exception):
            raise self._events
        for event in self._events:
            yield event


def _request(provider: str = "openai", model_id: str = "gpt-4o") -> ChatRequest:
    return ChatRequest(model=ModelSpec(provider=provider, model_id=model_id))


@pytest.mark.parametrize(
    ("hint", "pinned", "exhausted", "vertex_attempts", "expected_sleeps"),
    [
        pytest.param(None, False, False, 3, None, id="unhinted-recovery"),
        pytest.param("4s", True, False, 3, [4000, 4000], id="hinted-recovery"),
        pytest.param("45s", False, False, 1, [], id="above-interactive-cap"),
        pytest.param("45s", True, False, 2, [45000], id="pinned-probation"),
        pytest.param("120s", True, False, 1, [], id="above-pinned-cap"),
        pytest.param("4s", True, True, 3, [4000, 4000], id="all-routes-exhausted"),
    ],
)
async def test_vertex_http_429_waits_or_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    hint: str | None,
    pinned: bool,
    exhausted: bool,
    vertex_attempts: int,
    expected_sleeps: list[int] | None,
) -> None:
    """Exercise the real Vertex HTTP error parser and streaming retry driver."""
    from local_operator.providers.clients import client_for_spec

    attempts: list[str] = []
    sleeps: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append("vertex")
        if exhausted or len(attempts) <= 2:
            error: dict[str, Any] = {
                "message": "Resource exhausted, please try again later.",
                "status": "RESOURCE_EXHAUSTED",
            }
            if hint is not None:
                error["details"] = [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": hint}
                ]
            return httpx.Response(429, json={"error": error})
        return httpx.Response(
            200,
            text='data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},'
            '"finishReason":"STOP"}]}\n\n',
            headers={"content-type": "text/event-stream"},
        )

    async def record_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    async def fallback(
        request: ChatRequest, api_key: str | None, oauth_access: Any
    ) -> AsyncIterator[Any]:
        attempts.append("fallback")
        if exhausted:
            raise ProviderError(401, "fallback credential rejected")
        yield StreamTextDelta(delta="fallback result")
        async for event in _clean_stream():
            yield event

    monkeypatch.setattr(failover_module, "_abortable_sleep", record_sleep)
    request = _request("google-vertex", "gemini-3.8-flash")
    state = FailoverRouteState()
    if pinned:
        state.launch_pin = "google-vertex/gemini-3.8-flash"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:

        async def client_for(spec: ModelSpec) -> Any:
            if spec.provider == "google-vertex":
                return client_for_spec(spec, http_client=http)
            return _FnClient(fallback)

        events = stream_with_failover(
            request,
            FakeAuth({"google-vertex": ["vertex-key"], "openai": ["fallback-key"]}),
            {"retry": {"fallbackChains": {"default": ["openai/gpt-5.4"]}}},
            client_for,
            route_state=state,
        )
        if exhausted:
            with pytest.raises(ProviderError):
                await _collect(events)
        else:
            result = await _collect(events)
            assert [e.delta for e in result if isinstance(e, StreamTextDelta)] == [
                "ok" if vertex_attempts == 3 else "fallback result"
            ]

    assert attempts == ["vertex"] * vertex_attempts + (
        ["fallback"] if exhausted or vertex_attempts < 3 else []
    )
    if expected_sleeps is None:
        assert len(sleeps) == 2
        assert 750 <= sleeps[0] <= 1000
        assert 1500 <= sleeps[1] <= 2000
    else:
        assert sleeps == expected_sleeps


async def test_vertex_429_after_visible_output_never_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def late_throttle(
        request: ChatRequest, api_key: str | None, oauth_access: Any
    ) -> AsyncIterator[Any]:
        yield StreamTextDelta(delta="partial")
        raise ProviderError(429, "late throttle", retry_after_ms=4000)

    async def unexpected_sleep(delay_ms: int, signal: Any) -> None:
        pytest.fail(f"replay after visible output: attempted sleep of {delay_ms} ms")

    async def client_for(spec: ModelSpec) -> Any:
        requested.append(spec.provider)
        return _FnClient(late_throttle)

    monkeypatch.setattr(failover_module, "_abortable_sleep", unexpected_sleep)
    auth = FakeAuth({"google-vertex": ["vertex-key", "sibling"], "openai": ["fallback-key"]})
    requested: list[str] = []
    forwarded: list[str] = []
    with pytest.raises(ProviderError) as error:
        async for event in stream_with_failover(
            _request("google-vertex", "gemini-3.8-flash"),
            auth,
            {"retry": {"fallbackChains": {"default": ["openai/gpt-5.4"]}}},
            client_for,
        ):
            if isinstance(event, StreamTextDelta):
                forwarded.append(event.delta)
    assert error.value.status == 429
    assert forwarded == ["partial"]
    assert requested == ["google-vertex"]
    assert auth.rotations == []


async def test_local_output_envelope_never_retries_rotates_or_hops() -> None:
    from local_operator.providers.clients import StreamOutputEnvelopeExceeded

    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        payload = {"choices": [{"delta": {"content": " " * 129}}]}
        return httpx.Response(
            200,
            content=("data: " + json.dumps(payload) + "\n\n").encode(),
            headers={"content-type": "text/event-stream"},
        )

    auth = FakeAuth({"openai": ["first", "second"], "anthropic": ["fallback"]})
    settings = {
        "retry": {
            "fallbackChains": {"default": [{"provider": "anthropic", "model": "claude-test"}]}
        }
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient("https://test.invalid/v1", http_client=http)

        async def client_for(spec: ModelSpec) -> Any:
            return client

        with pytest.raises(StreamOutputEnvelopeExceeded):
            _ = [
                event
                async for event in stream_with_failover(
                    ChatRequest(model=_request().model, max_tokens=1), auth, settings, client_for
                )
            ]
    assert len(requests) == 1
    assert auth.rotations == []
    assert auth.keys == {"openai": ["first", "second"], "anthropic": ["fallback"]}


async def test_stream_success_passes_events_through() -> None:
    events: list[Any] = [StreamTextDelta(delta="hi"), StreamEndEvent(stop_reason="stop")]
    client = ScriptedClient(events)

    async def client_for(spec: ModelSpec) -> Any:
        return client

    got = [
        event
        async for event in stream_with_failover(
            _request(), FakeAuth({"openai": ["k"]}), None, client_for
        )
    ]
    assert got == events


async def test_stream_auth_error_rotates_credential() -> None:
    """First key 401s; rotation yields a second key and the retry succeeds."""
    failing = ScriptedClient(ProviderError(401, "invalid api key", auth_error=True))
    succeeding = ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])
    used_keys: list[str | None] = []

    async def client_for(spec: ModelSpec) -> Any:
        def wrapper(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            used_keys.append(api_key)
            return (failing if api_key == "bad-key" else succeeding).stream(request, api_key)

        return _FnClient(wrapper)

    auth = FakeAuth({"openai": ["bad-key", "good-key"]})
    got = [
        event
        async for event in stream_with_failover(
            _request(), auth, {"retry": {"baseDelayMs": 1}}, client_for
        )
    ]
    assert used_keys == ["bad-key", "good-key"]
    assert [e for e in got if isinstance(e, StreamTextDelta)]
    assert auth.rotations and auth.rotations[0][1] == "bad-key"


class _FnClient:
    def __init__(self, fn: Any) -> None:
        self._fn = fn

    async def stream(
        self, request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        async for event in self._fn(request, api_key, oauth_access):
            yield event


async def test_stream_fallback_chain_walks_to_next_model() -> None:
    """Primary 500s (non-auth); the fallback selector takes over."""
    specs_seen: list[ModelSpec] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(spec)
        if spec.model_id == "gpt-4o":
            return ScriptedClient(ProviderError(500, "boom", retryable=True))
        return ScriptedClient(
            [StreamTextDelta(delta="fallback"), StreamEndEvent(stop_reason="stop")]
        )

    settings = {"retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}}
    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
    got = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]
    assert [s.model_id for s in specs_seen] == ["gpt-4o", "claude-x"]
    assert any(isinstance(e, StreamTextDelta) and e.delta == "fallback" for e in got)


async def test_google_boundary_after_primary_exhaustion_is_rendered_for_target() -> None:
    """A fallback must normalize its own family, not reuse the primary wire."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if body["model"] == "gpt-4o":
            return httpx.Response(429, json={"error": {"message": "quota exhausted"}})
        assert body["messages"][-1]["role"] == "user"
        content = body["messages"][-1]["content"]
        text = content if isinstance(content, str) else "".join(p.get("text", "") for p in content)
        # The selector itself may visit Google with an ordinary user prompt;
        # the continued conversation is the request that needs this boundary.
        if any(m["role"] == "assistant" for m in body["messages"]):
            assert "harness continuation" in text
        return httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )

    original = ChatRequest(
        model=ModelSpec(provider="openai", model_id="gpt-4o"),
        messages=[Message.user("Say OK."), Message.assistant("OK.")],
    )
    auth = FakeAuth({"openai": ["synthetic-primary"], "openrouter": ["synthetic-fallback"]})
    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 0,
            "fallbackChains": {"default": ["openrouter/google/gemini-4-argon"]},
        }
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:

        async def client_for(spec: ModelSpec) -> Any:
            return OpenAICompatClient("https://synthetic.invalid/v1", http_client=http)

        events = [e async for e in stream_with_failover(original, auth, settings, client_for)]
    assert bodies[0]["messages"][-1]["role"] == "assistant"
    assert bodies[-1]["model"] == "google/gemini-4-argon"
    assert any(isinstance(e, StreamTextDelta) and e.delta == "OK" for e in events)
    assert original.messages[-1].role == "assistant"


async def test_a_failover_hop_re_derives_the_generation_bound_for_the_target() -> None:
    """The bound follows the model swap instead of riding the primary's ask.

    The hop used to be ``model_copy(update={"model": spec})``, and ``model_copy``
    cannot re-run the validator -- so the primary's fill went onto a fallback that
    publishes a smaller ceiling (34 shipped rows publish under 20,000; here
    4,096), which is an ask above the target's own published maximum and a
    provider-dependent 400 where main re-read the spec (review M1 / QA Q5). The
    reverse direction is the same defect: a small model's ask stayed on a large
    fallback where a fresh request carries the contract's own. The small-to-big
    half is pinned at the contract (``tests/unit/harness/test_types.py``); this
    drives the direction a real chain walk takes.
    """
    seen: list[tuple[str, int | None]] = []

    async def client_for(spec: ModelSpec) -> Any:
        def wrapper(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            seen.append((request.model.model_id, request.max_tokens))
            if spec.model_id == "gpt-4o":
                return ScriptedClient(ProviderError(500, "boom", retryable=True)).stream(
                    request, api_key
                )
            return ScriptedClient(
                [StreamTextDelta(delta="fallback"), StreamEndEvent(stop_reason="stop")]
            ).stream(request, api_key)

        return _FnClient(wrapper)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "fallbackChains": {"default": ["anthropic/claude-3-haiku-20240307"]},
        }
    }
    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
    # The primary names no ask of its own and advertises a capability-shaped
    # ceiling, so the contract bounds it at the policy; the fallback's own
    # published 4,096 is the smaller limit and must be what goes out, not the
    # primary's 131,072.
    primary = ChatRequest(
        model=ModelSpec(
            provider="openai",
            model_id="gpt-4o",
            context_window=1_047_576,
            max_output_tokens=1_047_576,
        )
    )
    got = [event async for event in stream_with_failover(primary, auth, settings, client_for)]

    assert any(isinstance(e, StreamTextDelta) and e.delta == "fallback" for e in got)
    # The primary is retried on its own credential before the chain moves, so the
    # two routes are grouped rather than indexed.
    assert {ask for model_id, ask in seen if model_id == "gpt-4o"} == {DEFAULT_TURN_OUTPUT_TOKENS}
    assert [ask for model_id, ask in seen if model_id == "claude-3-haiku-20240307"] == [4_096]


class _FailsAfter:
    """Emits scripted events, then dies mid-stream (a pre-content death)."""

    def __init__(self, events: list[Any]) -> None:
        self._events = events

    async def stream(
        self, request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        for event in self._events:
            yield event
        raise ProviderError(500, "boom", retryable=True)


@pytest.mark.parametrize(
    ("leading", "walks_chain"),
    [
        ([], True),
        ([StreamStartEvent(response_id="r1")], True),
        ([StreamReasoningDelta(delta="weighing the options")], True),
        (
            [StreamStartEvent(response_id="r1"), StreamReasoningDelta(delta="weighing")],
            True,
        ),
        # Usage is accounting, not content: it renders nothing, joins no
        # transcript, and its consumers are documented as firing once per
        # provider call -- so a lone usage event cannot be a reason not to
        # retry. It is the shape an OpenAI-compatible aggregator produces when
        # it reports accounting before any content, and the write that used to
        # make a trivially retryable pre-content 5xx look like a mid-stream cut.
        ([StreamUsageEvent(usage=Usage(input_tokens=10, output_tokens=0))], True),
        (
            [
                StreamStartEvent(response_id="r1"),
                StreamUsageEvent(usage=Usage(input_tokens=10, output_tokens=0)),
            ],
            True,
        ),
        # The control: a VISIBLE delta is output the caller can see, so the
        # attempt must not be replayed. Without this row, a carve-out that
        # swallowed every event would pass every row above.
        ([StreamTextDelta(delta="half an answer")], False),
    ],
    ids=[
        "nothing",
        "start",
        "reasoning",
        "start-and-reasoning",
        "usage",
        "start-and-usage",
        "visible-text",
    ],
)
async def test_a_pre_content_failure_after_a_non_content_event_still_walks_the_chain(
    leading: list[Any], walks_chain: bool
) -> None:
    """What gates a retry is output the caller has SEEN, and these events are not.

    ``forwarded_any`` means exactly that: the caller has seen output that cannot
    be un-shown, so replaying the attempt would stream it twice. Only the events
    in ``_RETRY_SAFE_STREAM_EVENTS`` fail that test — a boundary marker, the
    model's private reasoning, and the provider's token accounting — and each
    one is exempt for its own reason, spelled out there.

    What this test protects is the CLASS of mistake rather than one instance of
    it: each carve-out was added after the same bug was found in the wild, one
    event type at a time, so the rows below are the members that exist plus the
    control that must never move. A new member needs its own row here; deleting
    the member from the tuple must fail the matching row and only that row.

    The last row is the boundary that must not move: a visible delta still
    blocks the retry, so this cannot degrade into "retry everything".
    """

    specs_seen: list[ModelSpec] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(spec)
        if spec.model_id == "gpt-4o":
            return _FailsAfter(leading)
        return ScriptedClient(
            [StreamTextDelta(delta="fallback"), StreamEndEvent(stop_reason="stop")]
        )

    settings = {"retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}}
    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})

    if not walks_chain:
        with pytest.raises(ProviderError):
            async for _ in stream_with_failover(_request(), auth, settings, client_for):
                pass
        assert [spec.model_id for spec in specs_seen] == ["gpt-4o"]
        return

    got = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]

    assert specs_seen[-1].model_id == "claude-x"
    assert any(isinstance(e, StreamTextDelta) and e.delta == "fallback" for e in got)
    # What this attempt produced is still FORWARDED -- carving a member out of
    # the retry gate must not swallow it. Asserted as a set rather than a count:
    # a pre-content failure is retried on the same target before the chain is
    # walked, and each of those attempts legitimately re-emits the channel. How
    # many attempts the ladder burns is the ladder's business.
    forwarded = {e.delta for e in got if isinstance(e, StreamReasoningDelta)}
    assert forwarded == {
        event.delta for event in leading if isinstance(event, StreamReasoningDelta)
    }
    # Same rule for the accounting channel. Compared field-by-field rather than
    # by identity because ``_stamp_serving_spec`` re-stamps a forwarded usage
    # event with the serving spec, which is what makes a failover's cost land on
    # the provider that actually served it.
    forwarded_usage = [e.usage for e in got if isinstance(e, StreamUsageEvent)]
    for usage in (event.usage for event in leading if isinstance(event, StreamUsageEvent)):
        assert any(
            served.input_tokens == usage.input_tokens
            and served.output_tokens == usage.output_tokens
            for served in forwarded_usage
        ), "a forwarded usage event must survive the retry gate it was carved out of"


async def test_a_lone_usage_event_rotates_the_credential_and_walks_the_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The usage carve-out must reach BOTH retry mechanisms, not just the chain.

    ``forwarded_any`` is checked once, but it gates two behaviours: the tier-1
    sibling rotation inside the provider and the tier-2 walk to the next target.
    The parametrised test above proves the chain; a lone usage event that still
    froze rotation would look identical there, because the walk happens anyway
    once rotation returns "nothing left". So this test keeps a SECOND openai key
    in the pool and asserts the second key is actually asked -- the observable
    that distinguishes "rotated, then walked" from "never rotated".
    """
    sleeps: list[int] = []

    async def capture_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", capture_sleep)

    used_keys: list[str | None] = []
    specs_seen: list[ModelSpec] = []
    accounting = Usage(input_tokens=7, output_tokens=0)

    def primary(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        used_keys.append(api_key)

        async def generate() -> AsyncIterator[Any]:
            # Exactly the real shape: the provider accounts for the call, then
            # the attempt dies before ANY content is forwarded.
            yield StreamUsageEvent(usage=accounting)
            raise ProviderError(500, "boom", retryable=True)

        return generate()

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(spec)
        if spec.model_id == "gpt-4o":
            return _FnClient(primary)
        return ScriptedClient(
            [StreamTextDelta(delta="fallback"), StreamEndEvent(stop_reason="stop")]
        )

    settings = {"retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}}
    auth = FakeAuth({"openai": ["k1", "k2"], "anthropic": ["k3"]})

    got = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]

    # Rotated to the sibling account...
    assert "k2" in used_keys, (
        "a lone usage event must not stop tier-1 rotation; asked keys were "
        f"{used_keys} with rotations {auth.rotations}"
    )
    assert auth.rotations[0] == ("openai", "k1")
    # ...on the FAST transient budget, not the patient connectivity one: nothing
    # about this failure resembles the machine being offline.
    assert sleeps and max(sleeps) <= BACKOFF_CAP_MS
    # ...and only then walked to the next provider.
    assert specs_seen[-1].model_id == "claude-x"
    assert any(isinstance(e, StreamTextDelta) and e.delta == "fallback" for e in got)
    # The accounting the failed attempt reported still reached the caller: it is
    # metadata about a call that really happened, not content to be discarded.
    assert any(
        isinstance(e, StreamUsageEvent) and e.usage.input_tokens == accounting.input_tokens
        for e in got
    )


async def test_a_usage_only_transport_cut_is_not_reported_as_mid_stream() -> None:
    """The SAME flag feeds the mid-stream inference, so the carve-out must hold
    on the transport arm too -- and this is the arm where the old behaviour did
    real harm.

    ``is_mid_stream_connectivity_loss`` reads ``forwarded_any`` through this
    driver: bytes already forwarded means an interrupted answer, which the loop
    CONTINUES (patient wait, then re-ask) instead of surfacing. A lone usage
    event is not an answer, so a socket that dies after one is an ordinary
    pre-content transport failure: the loop must be told to surface it, not to
    continue a turn whose text never started.

    The positive control lives next door, in
    ``test_the_driver_marks_a_cut_that_already_forwarded_bytes``: the same kind
    of cut after a VISIBLE delta must still be marked continuable.
    """

    async def client_for(spec: ModelSpec) -> Any:
        async def generate(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            yield StreamUsageEvent(usage=Usage(input_tokens=7, output_tokens=0))
            # No client in clients.py catches httpx, so a socket that dies
            # mid-body reaches the driver raw -- see the driver's own comment.
            raise httpx.ReadError("")

        return _FnClient(generate)

    forwarded: list[Any] = []
    with pytest.raises(ProviderError) as excinfo:
        async for event in stream_with_failover(
            _request(),
            FakeAuth({"openai": ["k1"]}),
            # Budgets floored so a shape that IS retryable still terminates fast.
            {
                "retry": {
                    "baseDelayMs": 1,
                    "maxRetries": 1,
                    "connectivityMaxRetries": 0,
                    "fallbackChains": {},
                }
            },
            client_for,
        ):
            forwarded.append(event)

    assert forwarded, "the usage event must reach the caller, not be swallowed"
    assert not excinfo.value.connectivity_loss, (
        "a cut that only ever forwarded accounting was marked as an interrupted "
        "answer, so the loop will continue a turn whose text never started"
    )


async def test_failover_stamps_serving_spec_on_usage() -> None:
    """After a primary→xai walk the usage event names xai, not the primary.

    The analytics recorder reads serving identity off Usage. Without this stamp
    it would keep attributing the successful Grok call to anthropic — the
    missing-provider bug. A primary success is covered by the same helper
    (it stamps whatever ``current_request.model`` is) so this cannot
    mis-attribute a call that never left the primary.
    """
    usage = Usage(input_tokens=10, output_tokens=4)

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "anthropic":
            return ScriptedClient(ProviderError(500, "boom", retryable=True))
        return ScriptedClient(
            [
                StreamTextDelta(delta="ok"),
                StreamUsageEvent(usage=usage),
                StreamEndEvent(stop_reason="stop", usage=usage),
            ]
        )

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "fallbackChains": {"default": ["xai/grok-4.6"]},
        }
    }
    auth = FakeAuth({"anthropic": ["k1"], "xai": ["k2"]})
    got = [
        event
        async for event in stream_with_failover(
            _request("anthropic", "claude-opus-4-8"), auth, settings, client_for
        )
    ]
    usage_events = [e for e in got if isinstance(e, StreamUsageEvent)]
    end_events = [e for e in got if isinstance(e, StreamEndEvent)]
    assert usage_events and usage_events[0].usage.provider == "xai"
    assert usage_events[0].usage.model_id == "grok-4.6"
    assert end_events and end_events[0].usage is not None
    assert end_events[0].usage.provider == "xai"
    assert end_events[0].usage.model_id == "grok-4.6"


async def test_primary_success_stamps_primary_spec() -> None:
    """A call that never failed over must still name the session primary."""
    usage = Usage(input_tokens=3, output_tokens=1)

    async def client_for(spec: ModelSpec) -> Any:
        return ScriptedClient(
            [StreamUsageEvent(usage=usage), StreamEndEvent(stop_reason="stop", usage=usage)]
        )

    got = [
        event
        async for event in stream_with_failover(
            _request("anthropic", "claude-opus-4-8"),
            FakeAuth({"anthropic": ["k"]}),
            None,
            client_for,
        )
    ]
    stamped = next(e for e in got if isinstance(e, StreamUsageEvent)).usage
    assert stamped.provider == "anthropic"
    assert stamped.model_id == "claude-opus-4-8"


async def test_fallback_chain_deduplicates_current_model_and_effort() -> None:
    specs_seen: list[str] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}/{spec.reasoning_effort}")
        if spec.provider == "openai":
            # A generic "primary is down, walk to the fallback" trigger. Uses an
            # UNKNOWN-kind failure (status=None) rather than a request-shape 400:
            # a primary kind=="request" 400 now ABORTS the turn (the storm guard),
            # so a 400 here would no longer walk. status=None takes the identical
            # non-retryable break->walk path without being classified "request",
            # which keeps this test about fallback dedup, not the abort policy.
            return ScriptedClient(ProviderError(None, "unavailable"))
        return ScriptedClient([StreamEndEvent(stop_reason="stop")])

    request = _request()
    request = request.model_copy(
        update={"model": request.model.model_copy(update={"reasoning_effort": "low"})}
    )
    settings = {
        "retry": {
            "fallbackChains": {
                "default": [
                    {"provider": "openai", "model": "gpt-4o", "effort": "low"},
                    {"provider": "anthropic", "model": "claude-x", "effort": "high"},
                ]
            }
        }
    }

    _ = [
        event
        async for event in stream_with_failover(
            request,
            FakeAuth({"openai": ["k1"], "anthropic": ["k2"]}),
            settings,
            client_for,
        )
    ]
    assert specs_seen == ["openai/gpt-4o/low", "anthropic/claude-x/high"]


async def test_successful_fallback_stays_pinned_for_same_message() -> None:
    """A tool loop must not probe the exhausted primary before every model call."""
    specs_seen: list[str] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        if spec.provider == "openai":
            # Unknown-kind (status=None) "primary down" trigger, not a 400: a
            # primary request-shape 400 now aborts the turn rather than walking.
            # See test_primary_request_400_aborts_without_walking_chain.
            return ScriptedClient(ProviderError(None, "model unavailable"))
        return ScriptedClient([StreamEndEvent(stop_reason="stop")])

    settings = {
        "retry": {
            "fallbackChains": {
                "default": [{"provider": "anthropic", "model": "claude-opus-5", "effort": "high"}]
            }
        }
    }
    state = FailoverRouteState()
    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})

    for _ in range(2):
        _ = [
            event
            async for event in stream_with_failover(
                _request(), auth, settings, client_for, route_state=state
            )
        ]

    assert specs_seen == [
        "openai/gpt-4o",
        "anthropic/claude-opus-5",
        "anthropic/claude-opus-5",
    ]
    assert state.active == FallbackTarget("anthropic/claude-opus-5", "high")


@pytest.mark.asyncio
async def test_the_primary_cooldown_is_a_deadline_not_a_sliding_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-entering the SAME fallback route must not push the retry deadline out.

    ``stream_with_failover`` calls ``activate`` on every request that lands on
    the sticky fallback, so arming the cooldown before the "already on this
    route" early return made it slide forward on each use. A user sending
    messages more often than the cooldown never reached ``primary_retry_due``
    and stayed pinned to the fallback for the whole session, even after the
    primary recovered — the opposite of the fixed post-failure probe the class
    docstring promises.

    The clock MUST advance between calls or this test cannot discriminate:
    the arming is ``max(existing, now + cooldown)``, so six re-entries inside
    one millisecond compute the same deadline whether the bug is present or
    not. Verified by mutation — with a frozen clock the buggy order passes.
    """
    now_ms = 1_000_000

    def fake_time() -> float:
        return now_ms / 1000

    # Failover reads both wall time and monotonic attempt time, so the patch
    # goes on the module's own `time` binding — swapping a stand-in rather
    # than mutating the real `time` module, which every other test shares.
    monkeypatch.setattr(
        failover_module, "time", SimpleNamespace(time=fake_time, monotonic=fake_time), raising=True
    )

    target = FallbackTarget("anthropic/claude-opus-5", "high")
    state = FailoverRouteState()

    await state.activate(target, "quota", cooldown_ms=60_000)
    armed = state.primary_retry_at_ms
    assert armed == now_ms + 60_000, "the route CHANGED, so the cooldown must arm"

    # Five more requests on the route that is already active, ten seconds
    # apart — the real shape of a user who keeps typing.
    for _ in range(5):
        now_ms += 10_000
        await state.activate(target, "quota", cooldown_ms=60_000)

    assert state.primary_retry_at_ms == armed, "re-entry re-armed the cooldown"
    # 50s of use later the deadline has arrived, so the primary gets probed.
    assert state.primary_retry_due(now_ms=now_ms + 10_001)


async def test_exhausted_fallback_is_benched_for_the_next_walk(monkeypatch) -> None:
    """Message 2 must not re-pay message 1's failed fallback.

    The reported annoyance: with the chain's head providers down, every user
    message replayed the whole waterfall — one "provider failure" notice and
    one serial timeout per dead target — before landing back on the one
    provider that had been serving all along. A fallback that exhausted its
    provider is benched for ``FALLBACK_FAILURE_COOLDOWN_MS``, so the next
    walk goes straight from the failed primary to the working tail.
    """
    now_ms = 1_000_000
    monkeypatch.setattr(
        failover_module,
        "time",
        SimpleNamespace(time=lambda: now_ms / 1000, monotonic=lambda: now_ms / 1000),
        raising=True,
    )
    specs_seen: list[str] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        if spec.provider in ("openai", "anthropic"):
            # Unknown-kind (status=None) "target down" trigger, not a 400: a
            # primary request-shape 400 now aborts instead of walking. status=None
            # keeps the identical break->walk path for this bench-mechanics test.
            return ScriptedClient(ProviderError(None, "model unavailable"))
        return ScriptedClient([StreamEndEvent(stop_reason="stop")])

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "fallbackChains": {"default": ["anthropic/claude-x", "unlisted/llama-x"]},
        }
    }
    state = FailoverRouteState()
    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"], "unlisted": ["k3"]})

    async def run() -> None:
        _ = [
            event
            async for event in stream_with_failover(
                _request(), auth, settings, client_for, route_state=state
            )
        ]

    await run()
    assert specs_seen == ["openai/gpt-4o", "anthropic/claude-x", "unlisted/llama-x"]
    # The dead fallback is benched; the one that served is not.
    assert not state.target_retry_due(FallbackTarget("anthropic/claude-x"), now_ms=now_ms)
    assert state.target_retry_due(FallbackTarget("unlisted/llama-x"), now_ms=now_ms)

    # A preflight that believed the primary recovered clears the pin — which
    # must NOT clear the bench, or the next walk replays the waterfall.
    state.clear()
    specs_seen.clear()
    now_ms += 30_000  # well inside the cooldown
    await run()
    assert specs_seen == [
        "openai/gpt-4o",
        "unlisted/llama-x",
    ], "the benched fallback was re-walked inside its cooldown"

    # Past the cooldown the bench expires on its own and the target is asked
    # again — the bench is a delay, not a removal.
    state.clear()
    specs_seen.clear()
    now_ms += failover_module.FALLBACK_FAILURE_COOLDOWN_MS
    await run()
    assert specs_seen == ["openai/gpt-4o", "anthropic/claude-x", "unlisted/llama-x"]


async def test_bench_never_strands_a_turn_when_every_fallback_is_benched(monkeypatch) -> None:
    """An all-benched chain must still serve via the loop-back sweep.

    The bench is advisory: it shapes the first pass, and the loop-back sweep
    re-walks whatever the first pass never asked. A turn may be slower here,
    but it must never die reporting exhaustion while a benched target would
    have served.
    """
    now_ms = 1_000_000
    monkeypatch.setattr(
        failover_module,
        "time",
        SimpleNamespace(time=lambda: now_ms / 1000, monotonic=lambda: now_ms / 1000),
        raising=True,
    )
    specs_seen: list[str] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        if spec.provider == "openai":
            # Unknown-kind (status=None) "primary down" trigger, not a 400: a
            # primary request-shape 400 now aborts instead of walking. status=None
            # keeps the identical break->walk path for this all-benched test.
            return ScriptedClient(ProviderError(None, "model unavailable"))
        return ScriptedClient([StreamEndEvent(stop_reason="stop")])

    settings = {"retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["unlisted/llama-x"]}}}
    state = FailoverRouteState()
    state.mark_target_failed(
        FallbackTarget("unlisted/llama-x"),
        cooldown_ms=failover_module.FALLBACK_FAILURE_COOLDOWN_MS,
        now_ms=now_ms,
    )
    got = [
        event
        async for event in stream_with_failover(
            _request(),
            FakeAuth({"openai": ["k1"], "unlisted": ["k3"]}),
            settings,
            client_for,
            route_state=state,
        )
    ]
    assert specs_seen == ["openai/gpt-4o", "unlisted/llama-x"]
    assert any(isinstance(e, StreamEndEvent) for e in got)
    # Serving cleared the bench mark.
    assert state.target_retry_due(FallbackTarget("unlisted/llama-x"), now_ms=now_ms)


async def test_pinned_route_is_exempt_from_its_own_bench(monkeypatch) -> None:
    """The route the session is running on is never skipped by the bench.

    A pinned fallback that hiccups gets benched like any other; the pin
    exemption keeps the session's own route in the walk so the trim that
    starts the walk from the pin cannot produce an empty first pass.
    """
    now_ms = 1_000_000
    monkeypatch.setattr(
        failover_module,
        "time",
        SimpleNamespace(time=lambda: now_ms / 1000, monotonic=lambda: now_ms / 1000),
        raising=True,
    )
    specs_seen: list[str] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        return ScriptedClient([StreamEndEvent(stop_reason="stop")])

    settings = {"retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["unlisted/llama-x"]}}}
    state = FailoverRouteState()
    target = FallbackTarget("unlisted/llama-x")
    await state.activate(target, "provider failure", cooldown_ms=60_000)
    state.mark_target_failed(
        target,
        cooldown_ms=failover_module.FALLBACK_FAILURE_COOLDOWN_MS,
        now_ms=now_ms,
    )
    _ = [
        event
        async for event in stream_with_failover(
            _request(),
            FakeAuth({"openai": ["k1"], "unlisted": ["k3"]}),
            settings,
            client_for,
            route_state=state,
        )
    ]
    # The pin trim starts the walk at unlisted, and the bench must not skip it.
    assert specs_seen == ["unlisted/llama-x"]


async def test_bench_deadline_extends_but_never_shrinks(monkeypatch) -> None:
    """A fresh short failure cannot shorten a longer advertised reset."""
    state = FailoverRouteState()
    target = FallbackTarget("unlisted/llama-x")
    state.mark_target_failed(target, cooldown_ms=600_000, now_ms=1_000_000)
    state.mark_target_failed(target, cooldown_ms=60_000, now_ms=1_000_000)
    assert not state.target_retry_due(target, now_ms=1_000_000 + 599_999)
    assert state.target_retry_due(target, now_ms=1_000_000 + 600_000)


async def test_stream_exhaustion_raises_last_error() -> None:
    async def client_for(spec: ModelSpec) -> Any:
        return ScriptedClient(ProviderError(500, "still down", retryable=True))

    settings = {"retry": {"baseDelayMs": 1, "maxRetries": 1, "fallbackChains": {}}}
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(
            _request(), FakeAuth({"openai": ["k1"]}), settings, client_for
        ):
            pass
    assert excinfo.value.status == 500


async def test_primary_request_400_aborts_without_walking_chain() -> None:
    """A PRIMARY request-shape 400 aborts the turn instead of walking the chain.

    ``kind=="request"`` is a 4xx the provider READ and refused: the same bytes
    fail identically on every other provider, so walking the fallback chain is
    a storm — one malformed Anthropic 400 marched through z.ai/kimi/etc, each
    400ing on the same messages. When the PRIMARY (the user's own model)
    refuses, the turn now raises its 400 immediately and never touches the
    fallback. (Was: this test asserted the anthropic fallback served "b" — the
    behaviour the storm-stopper corrects.)"""
    calls = {"n": 0}
    anthropic = ScriptedClient([StreamTextDelta(delta="b"), StreamEndEvent(stop_reason="stop")])

    def fail(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        calls["n"] += 1
        raise ProviderError(400, "bad request", retryable=False)

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "anthropic":
            return anthropic
        return _FnClient(fail)

    settings = {"retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}}
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(
            _request(), FakeAuth({"openai": ["k"], "anthropic": ["k2"]}), settings, client_for
        ):
            pass
    # The primary's own 400 surfaces, not a fallback's error.
    assert excinfo.value.status == 400
    assert excinfo.value.kind == "request"
    assert calls["n"] == 1  # 400 is not retried on the same provider
    assert anthropic.calls == 0  # the fallback chain was never walked


async def test_model_routing_flap_is_reasked_in_place(monkeypatch) -> None:
    """A 400 that SAYS the gateway does not know the model is a routing flap,
    not a request defect: it is re-asked on the same credential after a flat
    delay, and the turn is served when the catalogue comes back.

    Observed live: OpenRouter answered ``qwen/qwen3.8-max is not a valid
    model ID`` on the 97th request of a session it had served 96 times on
    that id, and served it again seconds later; by status alone the driver
    aborted a 75-minute sentinel pass. The fallback must NOT be walked (the
    catalogue is per gateway, not per bearer) and the flap must not occupy
    the reported-error slot."""
    import local_operator.providers.failover as fo

    monkeypatch.setattr(fo, "MODEL_FLAP_RETRY_DELAY_MS", 1)
    # The id has served before in this process: that is what makes the
    # refusal a flap rather than a bad id.
    monkeypatch.setattr(fo, "_SERVED_SELECTORS", {"openai/gpt-4o"})
    calls = {"n": 0}
    anthropic = ScriptedClient([StreamTextDelta(delta="b"), StreamEndEvent(stop_reason="stop")])

    def flap_then_serve(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise ProviderError(400, "qwen/qwen3.8-max is not a valid model ID", retryable=False)

        async def gen():
            yield StreamTextDelta(delta="served")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "anthropic":
            return anthropic
        return _FnClient(flap_then_serve)

    settings = {"retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}}
    got = [
        e
        async for e in stream_with_failover(
            _request(), FakeAuth({"openai": ["k"]}), settings, client_for
        )
    ]
    assert any(isinstance(e, StreamTextDelta) and e.delta == "served" for e in got)
    assert calls["n"] == 3  # two flaps re-asked in place, third served
    assert anthropic.calls == 0  # never walked the chain


async def test_model_routing_flap_budget_then_request_defect(monkeypatch) -> None:
    """A flap that never clears spends its small budget and then takes the
    ordinary request-defect path: the primary's own 400 surfaces, with the
    provider's words, and the chain is still not walked."""
    import local_operator.providers.failover as fo

    monkeypatch.setattr(fo, "MODEL_FLAP_RETRY_DELAY_MS", 1)
    monkeypatch.setattr(fo, "_SERVED_SELECTORS", {"openai/gpt-4o"})
    calls = {"n": 0}
    anthropic = ScriptedClient([StreamTextDelta(delta="b"), StreamEndEvent(stop_reason="stop")])

    def always_flap(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        calls["n"] += 1
        raise ProviderError(404, "model not found", retryable=False)

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "anthropic":
            return anthropic
        return _FnClient(always_flap)

    settings = {"retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}}
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(
            _request(), FakeAuth({"openai": ["k"], "anthropic": ["k2"]}), settings, client_for
        ):
            pass
    assert "model not found" in str(excinfo.value)
    assert calls["n"] == 1 + fo.MAX_MODEL_FLAP_RETRIES
    assert anthropic.calls == 0


def test_model_routing_flap_predicate_is_narrow(monkeypatch) -> None:
    """A flap needs BOTH the unknown-model wording on a 400/404 AND a selector
    this process has seen serve. A never-served id with the same body is the
    actionable refusal it reads as (``test_flat_unknown_model_404_still_aborts
    _immediately`` pins that end to end); a 400 about a parameter, and a 5xx
    or 429 with the same words, are never flaps."""
    import local_operator.providers.failover as fo
    from local_operator.providers.failover import is_model_routing_flap

    served = ModelSpec(provider="openrouter", model_id="qwen/qwen3.8-max", context_window=1)
    fresh = ModelSpec(provider="openrouter", model_id="openai/nope-9.9", context_window=1)
    monkeypatch.setattr(fo, "_SERVED_SELECTORS", set())
    fo.note_selector_served(served)

    assert is_model_routing_flap(
        ProviderError(400, "qwen/qwen3.8-max is not a valid model ID"), served
    )
    assert is_model_routing_flap(ProviderError(404, "Model not found"), served)
    # Same words, never served: not a flap.
    assert not is_model_routing_flap(
        ProviderError(400, "openai/nope-9.9 is not a valid model ID"), fresh
    )
    assert not is_model_routing_flap(ProviderError(400, "invalid value for 'temperature'"), served)
    assert not is_model_routing_flap(ProviderError(400, "bad request"), served)
    assert not is_model_routing_flap(ProviderError(502, "model not found"), served)
    assert not is_model_routing_flap(ProviderError(429, "model not found"), served)
    # OpenRouter's per-request routing 404s describe OUR request (review R3).
    assert not is_model_routing_flap(
        ProviderError(404, "No endpoints found that support tool use"), served
    )
    assert is_model_routing_flap(ProviderError(404, "No endpoints found for qwen/x"), served)
    # Deterministic OpenRouter routing exhaustion, request-too-large, and image
    # rejections must NEVER trigger flap retries on served selectors (MAJOR-3).
    assert not is_model_routing_flap(
        ProviderError(
            404,
            "No endpoints found for qwen/qwen3.8-max. Every candidate endpoint was "
            "removed during routing: Filter by Image Support removed 1 endpoint; "
            "Filter by Context Length removed 3 endpoints",
        ),
        served,
    )
    assert not is_model_routing_flap(
        ProviderError(
            404,
            "No endpoints found for qwen/qwen3.8-max. Every candidate endpoint was "
            "removed during routing: Filter by Context Length removed all",
        ),
        served,
    )
    assert not is_model_routing_flap(
        ProviderError(400, "No endpoints found for qwen/qwen3.8-max: request too large"),
        served,
    )
    assert not is_model_routing_flap(
        ProviderError(400, "No endpoints found for qwen/qwen3.8-max: could not process image"),
        served,
    )


async def test_openrouter_routing_size_404_fails_fast_without_flap_retries(monkeypatch) -> None:
    """A served OpenRouter selector returning a 404 routing-size refusal must
    fail fast on attempt 1 rather than burning MAX_MODEL_FLAP_RETRIES identical
    oversized uploads before Session._recover_if_request_too_large runs."""
    import local_operator.providers.failover as fo

    served = ModelSpec(
        provider="openrouter", model_id="anthropic/claude-sonnet-4-6", context_window=200_000
    )
    monkeypatch.setattr(fo, "MODEL_FLAP_RETRY_DELAY_MS", 1)
    monkeypatch.setattr(fo, "_SERVED_SELECTORS", set())
    fo.note_selector_served(served)

    calls = {"n": 0}
    routing_msg = (
        "No endpoints found for anthropic/claude-sonnet-4-6. Every candidate endpoint was "
        "removed during routing: Filter by Image Support removed 1 endpoint; "
        "Filter by Context Length removed 3 endpoints"
    )

    def routed_404(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        calls["n"] += 1
        raise ProviderError(404, routing_msg)

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(routed_404)

    req = ChatRequest(model=served, messages=[])
    settings = {"retry": {"baseDelayMs": 1, "maxRetries": 2, "fallbackChains": {}}}
    with pytest.raises(ProviderError) as exc_info:
        async for _ in stream_with_failover(
            req, FakeAuth({"openrouter": ["k"]}), settings, client_for
        ):
            pass

    assert exc_info.value.status == 404
    assert is_request_too_large(exc_info.value)
    assert calls["n"] == 1


async def test_relayed_transient_404_does_not_also_spend_the_flap_budget(monkeypatch) -> None:
    """A 404 already classified ``transient`` (clients.py's relayed-upstream
    reclassification) owns the transport retry ladder; the flap arm must not
    add its own three re-asks in front of it (review R2). The body is chosen
    to MATCH a flap marker on a served id, so the only thing keeping the arm
    off is the ``kind == "request"`` gate. The ladder gets ``maxRetries: 1``
    (two attempts); the arm firing would add up to three more."""
    import local_operator.providers.failover as fo

    monkeypatch.setattr(fo, "MODEL_FLAP_RETRY_DELAY_MS", 1)
    monkeypatch.setattr(fo, "_SERVED_SELECTORS", {"openai/gpt-4o"})
    calls = {"n": 0}

    def relayed(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        calls["n"] += 1
        raise ProviderError(404, "model not found", retryable=True, kind="transient")

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(relayed)

    settings = {"retry": {"baseDelayMs": 1, "maxRetries": 1, "fallbackChains": {}}}
    with pytest.raises(ProviderError):
        async for _ in stream_with_failover(
            _request(), FakeAuth({"openai": ["k"]}), settings, client_for
        ):
            pass
    assert calls["n"] == 2, "transient ladder only: one attempt plus one retry, no flap re-asks"


async def test_model_routing_flap_reask_keeps_codex_affinity_headers(monkeypatch) -> None:
    """Every flap re-ask carries the SAME ``session-id``/``thread-id`` pair on
    the wire as the attempt it repeats (PR #647 round-2 F1).

    The header pair is a UUIDv5 of ``prompt_cache_key`` alone, so the property
    holds today because nothing on the flap path rewrites that key — but the
    loop does hand the client a fresh ``model_copy`` on every OAuth attempt
    (``context_spec_for_access`` rebinding, QA round-2 Q2), so a future rewrite
    that dropped the key on the copy would silently break cache affinity with
    no test noticing at the header-derivation layer. Pinned end to end: the
    real ``OpenAICompatClient`` over a mock transport, a ChatGPT OAuth grant,
    the real ``stream_with_failover`` flap arm. The account catalogue lookup
    that the rebinding performs is stubbed so no listing fetch is attempted.
    Asserted on the wire, never on request-object identity."""
    import local_operator.providers.failover as fo
    from local_operator.model import discovery
    from local_operator.providers.auth_store import OAuthAccess
    from local_operator.providers.clients import CODEX_RESPONSES_URL

    monkeypatch.setattr(fo, "MODEL_FLAP_RETRY_DELAY_MS", 1)
    monkeypatch.setattr(fo, "_SERVED_SELECTORS", {"openai/gpt-6-astra"})
    monkeypatch.setattr(discovery, "available_models", lambda *a, **kw: ([], "ok"))

    class OAuthAuth(FakeAuth):
        """One ChatGPT subscription grant: the only route that ships the pair."""

        access = OAuthAccess("synthetic", 1, org_id="account")

        async def get_oauth_access(self, provider: str, session_id: Any = None, **kw: Any):
            return self.access

    wire: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        wire.append(request)
        if len(wire) <= 2:
            return httpx.Response(
                400, json={"error": {"message": "gpt-6-astra is not a valid model ID"}}
            )
        return httpx.Response(
            200,
            content='data: {"type":"response.completed","response":{"output":[],'
            '"usage":{"input_tokens":1,"output_tokens":1}}}\n\n',
        )

    request = ChatRequest(
        model=ModelSpec(provider="openai", model_id="gpt-6-astra", supports_responses_api=True),
        messages=[],
        prompt_cache_key="lineage",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)

        async def client_for(spec: ModelSpec) -> Any:
            return client

        got = [
            e
            async for e in stream_with_failover(
                request,
                OAuthAuth({"openai": ["synthetic"]}),
                {"retry": {"baseDelayMs": 1}},
                client_for,
            )
        ]
    assert any(isinstance(e, StreamEndEvent) for e in got)
    assert len(wire) == 3  # two flaps re-asked in place, third served
    pairs = [(w.headers["session-id"], w.headers["thread-id"]) for w in wire]
    assert all(str(w.url) == CODEX_RESPONSES_URL for w in wire)
    assert pairs[0][0] == pairs[0][1]
    assert len(set(pairs)) == 1, pairs


async def test_fallback_request_400_still_walks() -> None:
    """A request-shape 400 on a FALLBACK target still walks to the next target.

    The abort is gated on ``is_primary``: a ``kind=="request"`` failure on a
    fallback can mean that one fallback rejected a field the primary accepted
    (an effort rung its ladder lacks) — a per-target defect the walk should
    route around, NOT a request-shape defect. So a fallback 400 keeps walking
    to a later target that can serve."""
    served = ScriptedClient([StreamTextDelta(delta="c"), StreamEndEvent(stop_reason="stop")])

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "openai":  # the primary — hand off with a provider fault
            return ScriptedClient(ProviderError(500, "boom", retryable=True))
        if spec.provider == "anthropic":  # first fallback — request-shape 400
            return ScriptedClient(ProviderError(400, "bad request", retryable=False))
        return served  # zai — the later target that serves

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 1,
            "fallbackChains": {"default": ["anthropic/claude-x", "zai/glm-x"]},
        }
    }
    auth = FakeAuth({"openai": ["k"], "anthropic": ["k2"], "zai": ["k3"]})
    got = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]
    # The walk continued PAST the fallback 400 to the later target.
    assert any(isinstance(e, StreamTextDelta) and e.delta == "c" for e in got)
    assert served.calls == 1


async def test_primary_image_rejection_400_aborts_turn() -> None:
    """A PRIMARY image-rejection 400 aborts too, and keeps its image marker.

    Image rejections are ``kind=="request"`` (a plain 400 on the provider's own
    wording). Their recovery is the session's ``_degrade_if_image_rejected``,
    fired from the turn end event INDEPENDENT of this walk, plus a resend — not
    the fallback chain (a poisoned image 400s everywhere too). So aborting the
    walk costs the image path nothing, and the raised error must still satisfy
    ``is_image_rejection`` so the session's degrade fires."""
    anthropic = ScriptedClient([StreamTextDelta(delta="b"), StreamEndEvent(stop_reason="stop")])

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "anthropic":
            return anthropic
        return ScriptedClient(ProviderError(400, "could not process image", retryable=False))

    settings = {"retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}}
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(
            _request(), FakeAuth({"openai": ["k"], "anthropic": ["k2"]}), settings, client_for
        ):
            pass
    assert excinfo.value.status == 400
    # The error object still carries the image marker, so the session degrade fires.
    assert is_image_rejection(excinfo.value)
    assert anthropic.calls == 0  # aborted, not walked


async def test_primary_unknown_400_style_not_aborted_if_not_request_kind() -> None:
    """An ``unknown``-kind failure still walks — the abort is request-only.

    An empty-bodied gateway failure classifies as ``unknown`` (not ``request``)
    and may be a transient edge a fallback survives, so the guard is gated
    strictly on ``kind=="request"``. This pins that a primary ``unknown``
    failure does NOT abort but walks to a serving fallback (guards against
    over-broad aborting)."""
    served = ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "anthropic":
            return served
        # status=None, non-retryable, no auth/timeout markers -> kind "unknown".
        return ScriptedClient(ProviderError(None, "gateway boom", retryable=False))

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 1,
            "fallbackChains": {"default": ["anthropic/claude-x"]},
        }
    }
    auth = FakeAuth({"openai": ["k"], "anthropic": ["k2"]})
    got = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]
    assert any(isinstance(e, StreamTextDelta) and e.delta == "ok" for e in got)
    assert served.calls == 1


async def test_opaque_aggregator_400_fails_over_instead_of_aborting() -> None:
    """The session e13d092c093c failure, end to end: an aggregator answers the
    PRIMARY with HTTP 400 / "Provider returned error" / ``metadata.raw``
    "ERROR" — no actionable diagnostics. Classified ``request`` it aborted the
    turn before rotation or fallback could serve; classified transient it must
    consume a same-credential attempt, rotate to the sibling key, and only then
    walk the chain — all under the driver's existing server-fault budget."""
    from local_operator.providers.clients import raise_for_status

    def _opaque_400() -> ProviderError:
        # Built through the real wire mapper so the test exercises the exact
        # body OpenRouter sent, not a hand-stamped classification.
        try:
            raise_for_status(
                httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "Provider returned error",
                            "code": 400,
                            "metadata": {"raw": "ERROR", "provider_name": "Stealth"},
                        }
                    },
                )
            )
        except ProviderError as exc:
            return exc
        raise AssertionError("raise_for_status must raise")

    attempts: list[str | None] = []
    served = ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    def fail_like_the_session(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts.append(api_key)
        raise _opaque_400()

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "anthropic":
            return served
        return _FnClient(fail_like_the_session)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 2,
            "fallbackChains": {"default": ["anthropic/claude-x"]},
        }
    }
    auth = FakeAuth({"openai": ["k1", "k2"], "anthropic": ["k3"]})
    got = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]
    assert any(isinstance(e, StreamTextDelta) and e.delta == "ok" for e in got)
    assert served.calls == 1
    # The opaque 400 was retried on the SAME credential first (transient
    # semantics), then rotated to the sibling before the chain took over.
    assert len(attempts) >= 2
    assert attempts[0] == "k1"
    assert any(k == "k2" for k in attempts[1:])
    assert auth.rotations, "the sibling rotation must actually have run"


async def test_opaque_aggregator_400_in_band_fails_over_instead_of_aborting() -> None:
    """The same failure on the aggregator's OTHER relay channel.

    When the gateway has already committed HTTP 200 it relays the identical
    opaque body as an in-band error chunk instead of a status line. That path is
    mapped by ``_compat_stream_error``, which classified from ``code`` alone and
    so still aborted the turn with zero fallback calls after the pre-stream path
    was fixed. Driven end to end through a REAL ``OpenAICompatClient`` over a
    mock transport, so the chunk travels the actual SSE parser rather than a
    hand-stamped ProviderError: the cascade must rotate the sibling key and let
    the chain serve the turn."""
    body = json.dumps(
        {
            "id": "gen-1",
            "error": {
                "code": 400,
                "message": "Provider returned error",
                "metadata": {"raw": "ERROR", "provider_name": "Stealth"},
            },
            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
        }
    )
    primary_requests: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        primary_requests.append(request)
        # The error is the FIRST chunk, so nothing has been forwarded yet and
        # failover is genuinely still possible at that point.
        return httpx.Response(
            200,
            content=f"data: {body}\n\ndata: [DONE]\n\n".encode(),
            headers={"content-type": "text/event-stream"},
        )

    primary = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    served = ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    async def client_for(spec: ModelSpec) -> Any:
        return served if spec.provider == "anthropic" else primary

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 2,
            "fallbackChains": {"default": ["anthropic/claude-x"]},
        }
    }
    auth = FakeAuth({"openai": ["k1", "k2"], "anthropic": ["k3"]})
    got = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]
    assert any(isinstance(e, StreamTextDelta) and e.delta == "ok" for e in got)
    assert served.calls == 1, "the fallback chain must have served the turn"
    assert auth.rotations, "the sibling rotation must actually have run"
    # Bounded, not unbounded: the driver's server-fault budget still caps the
    # in-band path, so the primary is not retried forever before the chain runs.
    assert len(primary_requests) <= 12


async def test_relayed_upstream_404_recovers_instead_of_killing_the_turn() -> None:
    """The session 2be018a98088 failure, end to end.

    An aggregator answered the PRIMARY with HTTP 404 and the RELAYED upstream
    words "The requested model was not found." for a model id that worked six
    times in the surrounding 75 seconds. Classified ``request`` on the strength
    of that wording, the turn was aborted instantly with no retry and no
    failover; classified as the relayed upstream blip it is, the same transient
    machinery that serves an opaque sentinel must serve it and the turn must
    still produce an answer.

    Built through the real wire mapper so the test pins the behaviour against
    the exact bytes OpenRouter sent, not a hand-stamped classification."""
    from local_operator.providers.clients import raise_for_status

    def _relayed_404() -> ProviderError:
        try:
            raise_for_status(
                httpx.Response(
                    404,
                    json={
                        "error": {
                            "message": "Provider returned error",
                            "code": 404,
                            "metadata": {
                                "raw": json.dumps(
                                    {
                                        "error": {
                                            "message": "The requested model was not found.",
                                            "type": "invalid_request_error",
                                        }
                                    }
                                ),
                                "provider_name": "Meta",
                                "is_byok": False,
                            },
                        }
                    },
                )
            )
        except ProviderError as exc:
            return exc
        raise AssertionError("raise_for_status must raise")

    # Precondition: the frame the user reads names the upstream host rather
    # than the ambiguous generic "Provider".
    assert "Meta returned error" in str(_relayed_404())

    attempts: list[str | None] = []
    served = ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    def fail_like_the_session(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts.append(api_key)
        raise _relayed_404()

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "anthropic":
            return served
        return _FnClient(fail_like_the_session)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 2,
            "fallbackChains": {"default": ["anthropic/claude-x"]},
        }
    }
    auth = FakeAuth({"openai": ["k1", "k2"], "anthropic": ["k3"]})
    got = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]
    assert any(isinstance(e, StreamTextDelta) and e.delta == "ok" for e in got)
    assert served.calls == 1, "the turn must be served instead of dying on the 404"
    assert len(attempts) >= 2, "the 404 must be retried, not aborted on first sight"
    assert auth.rotations, "the sibling rotation must actually have run"


async def test_flat_unknown_model_404_still_aborts_immediately() -> None:
    """The other side of the line, end to end.

    A model id the AGGREGATOR itself rejects is flat (no ``metadata.raw``) and
    actionable, so it must still abort the turn at once. Without this the
    widening would trade a dead turn for minutes of pointless backoff on a
    request no retry can fix."""
    from local_operator.providers.clients import raise_for_status

    attempts: list[str | None] = []

    def refuse(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts.append(api_key)
        raise_for_status(
            httpx.Response(
                400,
                json={"error": {"message": "openai/nope-9.9 is not a valid model ID", "code": 400}},
            )
        )
        raise AssertionError("unreachable")

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(refuse)

    auth = FakeAuth({"openai": ["k1", "k2"]})
    settings = {"retry": {"baseDelayMs": 1, "maxRetries": 2, "fallbackChains": {}}}
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(_request(), auth, settings, client_for):
            pass
    assert excinfo.value.kind == "request"
    assert "is not a valid model ID" in str(excinfo.value)
    assert len(attempts) == 1, "a bad model id must surface at once, not after a cascade"


def _openrouter_no_route_404() -> ProviderError:
    """The exact body the sealed 2026-09-26 bundles carried, via the wire mapper.

    Built through :func:`raise_for_status` so the tests classify the bytes
    OpenRouter actually sent rather than a hand-stamped error.
    """
    from local_operator.providers.clients import raise_for_status

    try:
        raise_for_status(
            httpx.Response(
                404,
                json={
                    "error": {
                        "message": "All providers have been ignored. To change your default "
                        "ignored providers, visit: https://openrouter.ai/settings/privacy",
                        "code": 404,
                    }
                },
            )
        )
    except ProviderError as exc:
        return exc
    raise AssertionError("raise_for_status must raise")


def test_openrouter_no_route_404_is_retryable_but_other_404s_are_not() -> None:
    """The gateway's "no eligible route" 404 must retry; a real 404 must not.

    Measured 2026-09-26: this exact body arrived twice in ~600 model calls of a
    paid run, on a model id that had served hundreds of calls and kept serving
    afterwards, and each occurrence ENDED the episode because a flat 404
    classifies as a request defect. The match is message-based, so the
    counterexamples below — a per-request routing constraint, an unknown model,
    a bad parameter — must all stay request defects."""
    from local_operator.providers.clients import raise_for_status

    sealed = _openrouter_no_route_404()
    assert sealed.status == 404
    assert sealed.retryable is True
    assert sealed.kind == "transient", "the flap arm must not also spend its budget"

    def built(status: int, message: str) -> ProviderError:
        try:
            raise_for_status(
                httpx.Response(status, json={"error": {"message": message, "code": status}})
            )
        except ProviderError as exc:
            return exc
        raise AssertionError("raise_for_status must raise")

    # A per-request routing 404 describes OUR request (review R3's line).
    assert built(404, "No endpoints found that support tool use").retryable is False
    # A flat unknown-model refusal is deterministic and actionable.
    assert built(404, "Model not found").retryable is False
    assert built(400, "qwen/x is not a valid model ID").retryable is False
    # A parameter defect is a request defect at any status.
    assert built(400, "invalid value for 'temperature'").retryable is False


async def test_openrouter_no_route_404_recovers_on_the_next_attempt() -> None:
    """One re-ask saves the episode: the first occurrence must not end the run.

    The two sealed failures each died on first sight; a single re-ask was all
    the repaired window needed."""
    attempts: list[str | None] = []

    async def fail_once(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts.append(api_key)
        if len(attempts) == 1:
            raise _openrouter_no_route_404()
        yield StreamTextDelta(delta="ok")
        yield StreamEndEvent(stop_reason="stop")

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(fail_once)

    auth = FakeAuth({"openai": ["k"]})
    settings = {"retry": {"baseDelayMs": 1, "maxRetries": 3, "fallbackChains": {}}}
    got = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]
    assert any(isinstance(e, StreamTextDelta) and e.delta == "ok" for e in got)
    assert len(attempts) == 2, "the second attempt must be the one that serves"


async def test_openrouter_no_route_404_gets_the_transient_ladder_only() -> None:
    """Always failing: exactly one attempt plus ``maxRetries``, then surface.

    The failure must ride the configured transient budget and nothing else —
    the routing-flap arm owns a separate three-re-ask budget, and the
    ``kind == "transient"`` gate is what keeps this error out of it (the same
    exclusion ``test_relayed_transient_404_does_not_also_spend_the_flap_budget``
    pins)."""
    attempts: list[str | None] = []

    async def always_fail(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts.append(api_key)
        raise _openrouter_no_route_404()
        yield  # pragma: no cover - makes this an async generator

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(always_fail)

    auth = FakeAuth({"openai": ["k"]})
    settings = {"retry": {"baseDelayMs": 1, "maxRetries": 2, "fallbackChains": {}}}
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(_request(), auth, settings, client_for):
            pass
    assert excinfo.value.retryable is True
    assert len(attempts) == 3, "one attempt plus the configured two retries, no flap re-asks"


async def test_transport_retries_honor_budget_same_key_first() -> None:
    """PR-06: retryable 5xx consumes retry.maxRetries on the SAME key with
    backoff BEFORE any credential rotation."""
    attempts: list[str | None] = []

    def flaky(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts.append(api_key)
        raise ProviderError(503, "flaky", retryable=True)

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(flaky)

    auth = FakeAuth({"openai": ["k1", "k2"]})
    settings = {"retry": {"baseDelayMs": 1, "maxRetries": 2, "fallbackChains": {}}}
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(_request(), auth, settings, client_for):
            pass
    assert excinfo.value.status == 503
    # Two same-key retries before rotation, then the sibling gets the same --
    # the sequence this test has always asserted, and the one `main` produces.
    # The restore-once path hands back the REMAINDER of the configured budget
    # rather than a fresh one, so it adds nothing here.
    assert attempts == ["k1", "k1", "k1", "k2", "k2", "k2"]
    # Every credential in the pool is asked before the turn is declared dead: a
    # 5xx is a PROVIDER fault, so the next ACCOUNT is the thing most likely to
    # succeed. Capping rotation at one switch is what stranded two healthy
    # Anthropic accounts during a 529 storm.
    assert [key for _provider, key in auth.rotations] == ["k1", "k2"]


async def test_long_rate_limit_retry_after_rotates_without_sleep(monkeypatch) -> None:
    """A quota-reset header must not freeze an interactive session for minutes."""
    attempts: list[str | None] = []
    sleeps: list[int] = []

    def rate_limited(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts.append(api_key)
        raise ProviderError(429, "quota reset pending", retryable=True, retry_after_ms=600_000)

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(rate_limited)

    auth = FakeAuth({"openai": ["k1", "k2"]})
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(
            _request(),
            auth,
            {"retry": {"baseDelayMs": 1, "maxRetries": 10, "fallbackChains": {}}},
            client_for,
        ):
            pass

    assert excinfo.value.status == 429
    assert attempts == ["k1", "k2"]
    assert sleeps == []
    assert [key for _provider, key in auth.rotations] == ["k1", "k2"]


async def test_short_rate_limit_retries_twice_per_credential(monkeypatch) -> None:
    """Brief throttles get two chances, not the generic ten-retry budget.

    Two because the throttles that advertise a short delay are burst and
    concurrency limits, which clear in seconds: the first retry often lands
    inside the same collision that produced the 429, and giving up after it
    turned a recoverable blip into a credential rotation plus a provider
    fallback — the early "provider failure" churn a live session reads as
    flakiness. Still not the full budget: each attempt sleeps the ADVERTISED
    delay, so the cap bounds how long one credential can hold the screen.
    """
    attempts: list[str | None] = []
    sleeps: list[int] = []

    def rate_limited(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts.append(api_key)
        raise ProviderError(429, "brief throttle", retryable=True, retry_after_ms=5)

    async def record_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", record_sleep)

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(rate_limited)

    auth = FakeAuth({"openai": ["k1", "k2"]})
    with pytest.raises(ProviderError):
        async for _ in stream_with_failover(
            _request(),
            auth,
            {"retry": {"baseDelayMs": 1, "maxRetries": 10, "fallbackChains": {}}},
            client_for,
        ):
            pass

    assert attempts == ["k1", "k1", "k1", "k2", "k2", "k2"]
    # Four in-place retry sleeps, plus ONE loop-back pause: a short throttle
    # arms the end-of-cascade sweep, which sleeps the advertised delay and
    # re-resolves — finding nothing (both keys rotated out), hence no seventh
    # attempt. The attempts list above is the budget contract; the fifth sleep
    # is the sweep's, not a fifth retry.
    assert len(sleeps) == 5
    assert sleeps[-1] == 5


async def test_403_rotates_once_per_credential_no_double_rotation() -> None:
    """PR-04/26: a 403 must go through resolve_next_key ONLY — one
    rotate_sibling per failed credential, never the old direct double rotate."""
    used: list[str | None] = []

    def denied(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        used.append(api_key)
        raise ProviderError(403, "forbidden", auth_error=True)

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(denied)

    auth = FakeAuth({"openai": ["k1", "k2"]})
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(
            _request(), auth, {"retry": {"baseDelayMs": 1, "fallbackChains": {}}}, client_for
        ):
            pass
    assert excinfo.value.status == 403
    assert used == ["k1", "k2"]
    # Exactly one rotation per credential (old code rotated twice per 403).
    assert [key for _provider, key in auth.rotations] == ["k1", "k2"]


async def test_ordinary_401_single_refresh_plus_single_switch() -> None:
    """PR-07: an ordinary 401 gets exactly one refresh + one sibling switch
    (legacyAuthSwitchUsed), even when more siblings exist."""
    used: list[str | None] = []

    def unauthorized(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        used.append(api_key)
        raise ProviderError(401, "unauthorized", auth_error=True)

    class SwitchOnceAuth(FakeAuth):
        async def get_api_key(
            self, provider: str, session_id: str | None = None, **kwargs: Any
        ) -> str | None:
            # Force-refresh returns the SAME (failed) bearer; only the
            # last_chance leg yields the next sibling.
            if kwargs.get("force_refresh"):
                return self.keys[provider][0]
            return await super().get_api_key(provider, session_id, **kwargs)

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(unauthorized)

    auth = SwitchOnceAuth({"openai": ["k1", "k2", "k3"]})
    with pytest.raises(ProviderError):
        async for _ in stream_with_failover(
            _request(), auth, {"retry": {"baseDelayMs": 1, "fallbackChains": {}}}, client_for
        ):
            pass
    assert used == ["k1", "k2"]  # k3 never touched: switch spent


async def test_abort_during_selection_without_route_state_still_enters_adapter() -> None:
    from local_operator.harness.types import AbortSignal

    signal = AbortSignal()
    at_dispatch: list[tuple[str | None, bool]] = []
    terminal = StreamEndEvent(stop_reason="stop")

    class AbortingAuth(FakeAuth):
        async def get_api_key(
            self, provider: str, session_id: str | None = None, **kwargs: Any
        ) -> str | None:
            key = await super().get_api_key(provider, session_id, **kwargs)
            signal.abort("fixture caller aborted during credential selection")
            return key

    async def record_dispatch(
        request: ChatRequest, api_key: str | None, oauth_access: object = None
    ) -> AsyncIterator[StreamEndEvent]:
        at_dispatch.append((api_key, signal.aborted))
        yield terminal

    # Published 9b3e5e4aa357: without route state there is no notice hook;
    # aborting inside selection neither skips adapter entry nor replaces its terminal.
    events = [
        event
        async for event in stream_with_failover(
            _request("anthropic", "claude-fixture"),
            AbortingAuth({"anthropic": ["fixture-key"]}),
            None,
            lambda _spec: _FnClient(record_dispatch),
            route_state=None,
            signal=signal,
        )
    ]
    assert at_dispatch == [("fixture-key", True)]
    assert events == [terminal]


async def test_abort_interrupts_backoff_sleep() -> None:
    """PR-19: the backoff sleep races the abort signal and loses."""
    from local_operator.harness.types import AbortSignal

    def flaky(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        raise ProviderError(503, "flaky", retryable=True)

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(flaky)

    signal = AbortSignal()
    settings = {"retry": {"baseDelayMs": 60_000, "fallbackChains": {}}}

    async def abort_soon() -> None:
        await asyncio.sleep(0.05)
        signal.abort("user cancelled")

    task = asyncio.create_task(abort_soon())
    with pytest.raises(ProviderError):
        async for _ in stream_with_failover(
            _request(), FakeAuth({"openai": ["k"]}), settings, client_for, signal=signal
        ):
            pass
    await task


class TestChainsAreNormalizedAtTheBoundary:
    """A config that is wrong in a way YAML cannot catch must not kill turns.

    ``fallbackChains`` declares ``Sequence[str]``, and the parser used to check
    only that the outer value was a mapping. A config written with structured
    entries therefore parsed, resolved, and died in
    ``expand_fallback_candidates`` with ``'dict' object has no attribute
    'endswith'`` — on EVERY turn, because the selector list is built eagerly at
    the top of ``stream_with_failover`` before any provider is called.
    """

    def test_the_mapping_form_is_accepted_not_merely_survived(self) -> None:
        """The exact config that reproduced the crash, from a real machine."""
        settings = RetrySettings.from_settings(
            {
                "retry": {
                    "fallbackChains": {
                        "anthropic/claude-opus-5": [
                            {"effort": "low", "model": "claude-opus-5", "provider": "anthropic"},
                            {"effort": "high", "model": "gpt-5.4", "provider": "openai"},
                        ]
                    }
                }
            }
        )
        # The structured form is PRESERVED, not flattened: the `effort` key is
        # what makes the entry mean something, so collapsing it to a selector
        # would silently answer a different question. Main's per-attempt effort
        # (quota-aware failover) is what this test predates and now pins.
        assert settings.fallback_chains == {
            "anthropic/claude-opus-5": [
                {"effort": "low", "model": "claude-opus-5", "provider": "anthropic"},
                {"effort": "high", "model": "gpt-5.4", "provider": "openai"},
            ]
        }
        # And it reaches the wire as the user plainly intended, effort and all.
        chain = resolve_chain("anthropic/claude-opus-5", settings.fallback_chains)
        assert chain is not None
        # The first entry IS the current model at a LOWER effort, so it is a
        # real fallback route (retry cheaper) rather than a self-reference, and
        # the expansion keeps it. The second is the provider hop.
        targets = expand_fallback_targets("anthropic/claude-opus-5", chain)
        assert [(t.selector, t.effort) for t in targets] == [
            ("anthropic/claude-opus-5", "low"),
            ("openai/gpt-5.4", "high"),
        ]

    def test_an_unsupported_key_is_reported_rather_than_swallowed(self, caplog) -> None:
        """``effort`` is now honoured on a chain entry - quota-aware failover
        made the chain's shape (selector, effort) real, which retired the
        reason this key used to be dropped. What must still be named is a key
        that ISN'T understood: a chain that quietly drops half of what the
        user wrote is the next bug report."""
        with caplog.at_level("WARNING"):
            RetrySettings.from_settings(
                {
                    "retry": {
                        "fallbackChains": {
                            "a/b": [{"provider": "x", "model": "y", "urgency": "low"}]
                        }
                    }
                }
            )
        assert any("urgency" in record.getMessage() for record in caplog.records)

    def test_a_string_chain_is_untouched(self) -> None:
        """The declared form keeps working, byte for byte."""
        settings = RetrySettings.from_settings(
            {"retry": {"fallbackChains": {"default": ["a/b", "c/*"]}}}
        )
        assert settings.fallback_chains == {"default": ["a/b", "c/*"]}

    def test_junk_degrades_instead_of_raising(self) -> None:
        """A preference about what to do when a model fails must not be more
        disruptive than the failure it was written to handle."""
        settings = RetrySettings.from_settings(
            {
                "retry": {
                    "fallbackChains": {
                        "a/b": [None, 42, {"provider": "x"}, {"model": "y"}, "", "  "],
                        "c/d": "not-a-list",
                        "e/f": ["ok/one"],
                    }
                }
            }
        )
        # Every unreadable entry dropped, the readable chain kept, nothing raised.
        assert settings.fallback_chains == {"e/f": ["ok/one"]}

    def test_a_wholly_bad_chain_cannot_reach_the_wire(self) -> None:
        """The regression that mattered: whatever the config says, the selectors
        handed to ``expand_fallback_candidates`` are strings."""
        settings = RetrySettings.from_settings(
            {"retry": {"fallbackChains": {"a/b": [{"nonsense": True}]}}}
        )
        chain = resolve_chain("a/b", settings.fallback_chains)
        assert chain is None  # dropped entirely rather than half-formed
        for entries in settings.fallback_chains.values():
            assert all(isinstance(entry, str) for entry in entries)


class TestEffortDoesNotOutliveItsModelAcrossAHop:
    """A fallback swaps the model; the level chosen for the old one may not fit.

    ``spec_for_selector`` carries every other knob over unchanged, which is
    right for context windows and cache flags and wrong for exactly this one:
    the valid values are a property of the MODEL, so a carried-over level is
    either rejected outright or discarded while the band goes on claiming it.
    """

    def test_a_level_both_models_accept_survives_the_hop(self) -> None:
        """A user who dropped to `low` for cost still gets cheap thinking on
        whichever model answers."""
        base = build_model_spec("anthropic", "claude-opus-5").model_copy(
            update={"reasoning_effort": "low"}
        )
        swapped = spec_for_selector(base, "openai/gpt-5.4")
        assert swapped.reasoning_effort == "low"
        assert swapped.reasoning_efforts == ("none", "low", "medium", "high", "xhigh")

    def test_a_level_the_fallback_lacks_becomes_that_models_default(self) -> None:
        """`xhigh` reaching a 4.5-generation model is a 400 on the request that
        was supposed to rescue the turn."""
        base = build_model_spec("anthropic", "claude-opus-5").model_copy(
            update={"reasoning_effort": "xhigh"}
        )
        swapped = spec_for_selector(base, "anthropic/claude-opus-4-5-20251101")
        assert swapped.reasoning_effort == "high"

    def test_falling_back_to_a_model_without_the_knob_drops_it(self) -> None:
        base = build_model_spec("anthropic", "claude-opus-5").model_copy(
            update={"reasoning_effort": "max"}
        )
        swapped = spec_for_selector(base, "openai/gpt-4.1")
        assert swapped.reasoning_effort is None
        assert swapped.reasoning_efforts == ()


# ---------------------------------------------------------------------------
# Error kinds, and who owns the reported-error slot
# ---------------------------------------------------------------------------


class TestProviderErrorKinds:
    """The reported defect: a quota exhaustion surfaced as ``✕ HTTP 404:``.

    A status is not a diagnosis and an empty message is not an error, so both
    the classification and the rendered line are pinned here. Retryability is
    asserted alongside the kind on purpose — the two decisions are the same
    decision, and a kind that reads "transient" while ``is_transient_error``
    says otherwise would send the driver and the user different stories.
    """

    @pytest.mark.parametrize(
        ("error", "kind", "transient"),
        [
            # quota: the reported case, plus the shapes providers actually use.
            (ProviderError(429, "Too many requests", retryable=True), "quota", False),
            (ProviderError(402, "Insufficient credits"), "quota", False),
            (ProviderError(403, "Quota exceeded for model"), "quota", False),
            (ProviderError(None, "Usage limit reached"), "quota", False),
            # auth: a 401 is always the bearer, even when its body says
            # "insufficient permissions" — which the quota matcher would claim.
            (ProviderError(401, "insufficient permissions", auth_error=True), "auth", False),
            (ProviderError(403, "Forbidden"), "auth", False),
            # timeout ahead of transient: both retry, one names the cause.
            (ProviderError(408, "Request Timeout", retryable=True), "timeout", True),
            (ProviderError(504, "Gateway Timeout", retryable=True), "timeout", True),
            (ProviderError(None, "ReadTimeout: stream stalled", retryable=True), "timeout", True),
            # transient
            (ProviderError(500, "Internal Server Error", retryable=True), "transient", True),
            (ProviderError(529, "Overloaded", retryable=True), "transient", True),
            (
                ProviderError(None, "ConnectError: connection reset", retryable=True),
                "transient",
                True,
            ),
            # a request the provider READ and refused
            (ProviderError(400, "`temperature` is deprecated"), "request", False),
            (ProviderError(404, "model not found"), "request", False),
            (ProviderError(422, "input too long"), "request", False),
        ],
    )
    def test_each_kind_is_named_and_its_retryability_agrees(
        self, error: ProviderError, kind: str, transient: bool
    ) -> None:
        assert error.kind == kind
        assert classify_provider_error(error) == kind
        assert is_transient_error(error) is transient

    def test_the_three_kinds_that_must_never_be_retried(self) -> None:
        """Retrying these burns quota and delays the honest answer: a quota
        reset needs a wait, no retry mints a valid bearer, and the same bytes
        get the same 400."""
        for error in (
            ProviderError(429, "rate limited", retryable=True),
            ProviderError(401, "invalid api key", auth_error=True),
            ProviderError(400, "bad request"),
        ):
            assert is_transient_error(error) is False

    def test_a_bare_exception_gets_the_same_vocabulary(self) -> None:
        """Not every path wraps: the embedding backend and the TUI hold raw
        exceptions and need the same answer."""
        assert classify_provider_error(TimeoutError()) == "timeout"
        assert classify_provider_error(ValueError("malformed payload")) == "unknown"
        assert is_transient_error(ValueError("malformed payload")) is False

    def test_an_unwrapped_exception_never_reads_as_the_users_quota(self) -> None:
        """The harness must not diagnose its OWN bugs as an exhausted account.

        ``wrap_transport_error`` was taught to state its kind outright for this,
        but ``classify_provider_error`` is the entry point every caller holding
        an unwrapped exception uses, and it still ran the exception's text
        through the quota markers: a client's ``KeyError('usage')`` came back
        ``quota``, which renders as ``rate limit or quota exceeded`` and sends
        the user to check a billing page over a defect in this repo.

        A class name is legitimate evidence of a timeout, so that stays.
        """
        for exc in (
            KeyError("usage"),
            ValueError("insufficient data in chunk"),
            RuntimeError("quota bookkeeping failed"),
            AttributeError("'NoneType' object has no attribute 'rate limit'"),
        ):
            assert classify_provider_error(exc) == "unknown", exc
            assert is_transient_error(exc) is False
        # The class name still carries the one thing it honestly knows.
        assert classify_provider_error(httpx.ReadTimeout("")) == "timeout"
        # And a real ProviderError keeps the kind it was classified with.
        assert classify_provider_error(ProviderError(429, "rate limited")) == "quota"

    def test_no_5xx_is_ever_read_as_a_quota_exhaustion(self) -> None:
        """Found by enumerating every ``HTTPStatus`` phrase against the quota
        markers: an empty-bodied 507 was classified ``quota``, because the
        empty-message floor fills the text from the status phrase and
        "Insufficient Storage" contains ``insufficient`` — the harness's own
        words classifying the harness's own error, and a retryable server fault
        turned into "your quota is gone".

        The general rule this pins: a 5xx is the server failing, so a 5xx that
        MENTIONS a limit is still the server failing and still worth retrying.
        """
        for status in HTTPStatus:
            if int(status) < 500:
                continue
            error = ProviderError(int(status), "", retryable=True)
            assert error.kind in ("transient", "timeout"), (int(status), status.phrase, error.kind)
        assert ProviderError(507, "").kind == "transient"
        assert ProviderError(503, "rate limit on the upstream pool", retryable=True).kind == (
            "transient"
        )
        # And the bound does not cost the real quota shapes, which are all 4xx
        # or carry no status at all.
        assert ProviderError(403, "Quota exceeded for model").kind == "quota"
        assert ProviderError(None, "Usage limit reached").kind == "quota"

    @pytest.mark.parametrize("status", [400, 404, 409, 413, 422])
    @pytest.mark.parametrize(
        "message",
        [
            "Invalid JSON schema: enum ['supported', 'insufficient_evidence']: "
            "None is not of type 'array'",
            "Unknown parameter: quota",
            "tool 'rate_limit_probe' is invalid",
            "tools[0].name 'usage' is reserved",
            "Rate limit reached for resource_exhausted_handler",
        ],
    )
    def test_words_in_a_4xx_body_never_make_it_a_usage_limit(
        self, status: int, message: str
    ) -> None:
        """Minerva benchmark on v0.118.43: a Meta 400 whose body ECHOED a tool enum
        ``insufficient_evidence`` classified as quota and rendered as a rate limit.

        A 4xx (other than 401/403) is the provider describing OUR request, and its
        body routinely echoes that request, so no word in it is quota evidence:
        the kind comes from the status, it is never retried, and it is not a
        usage limit to ``rotate_sibling`` either (which would block the key)."""
        for error in (
            ProviderError(status, message),
            ProviderError(status, message, error_code="invalid_request_error"),
        ):
            assert error.kind == "request", (status, message)
            assert is_usage_limit_error(error) is False
            assert is_transient_error(error) is False
            assert "quota" not in str(error).split(":", 1)[0]

    def test_the_structured_code_decides_before_the_text(self) -> None:
        """The provider's typed ``error.code``/``error.type`` outranks its words,
        in both directions, and real quota shapes keep their kind."""
        # A typed request defect never reads as quota, even with no status
        # (an in-band error frame).
        assert (
            ProviderError(None, "enum insufficient_quota_bucket", error_code="invalid_value").kind
            != "quota"
        )
        # ...but 401/402/403 describe the caller's standing, so the code does
        # not veto them and their text keeps its old role (review M-1(b)).
        assert (
            ProviderError(403, "Quota exceeded", error_code="invalid_request_error").kind == "quota"
        )
        # A typed usage verdict is quota whatever the prose says.
        assert ProviderError(400, "Too many tokens", error_code="rate_limit_exceeded").kind == (
            "quota"
        )
        assert ProviderError(None, "slow down", error_code="insufficient_quota").kind == "quota"
        # Unchanged real quota shapes: status 429/402, a 403 that says so, and a
        # status-less body that says so.
        assert ProviderError(429, "invalid_request_error: bad schema", retryable=True).kind == (
            "quota"
        )
        assert ProviderError(402, "Insufficient credits").kind == "quota"
        assert ProviderError(403, "Quota exceeded for model").kind == "quota"
        assert ProviderError(None, "Usage limit reached").kind == "quota"

    def test_caller_standing_statuses_keep_their_usage_verdict(self) -> None:
        """PR #5053 review M-1(b): the request-code veto is not for 401/402/403.

        DeepSeek reports a spent balance as a 402 whose body ``code`` is
        ``invalid_request_error``; it must stay the same usage limit (and the
        same mesh ``quota`` verdict) as OpenRouter's code-less 402, as on base.
        """
        from local_operator.network.credentials.store import report_kind_for
        from local_operator.providers.clients import raise_for_status

        def raised(status: int, body: dict[str, Any], provider: str) -> ProviderError:
            response = httpx.Response(
                status,
                json=body,
                request=httpx.Request("POST", "https://example.invalid/v1/chat/completions"),
            )
            with pytest.raises(ProviderError) as caught:
                raise_for_status(response, provider=provider)
            return caught.value

        deepseek = raised(
            402,
            {
                "error": {
                    "message": "Insufficient Balance",
                    "type": "unknown_error",
                    "param": None,
                    "code": "invalid_request_error",
                }
            },
            "deepseek",
        )
        openrouter = raised(
            402, {"error": {"message": "Insufficient credits", "code": 402}}, "openrouter"
        )
        for error in (deepseek, openrouter):
            assert error.kind == "quota"
            assert is_usage_limit_error(error) is True
            assert report_kind_for(error) == "quota"

    def test_a_413_too_large_for_the_token_budget_is_a_request(self) -> None:
        """m-3: Groq's TPM 413 carries ``code: rate_limit_exceeded``, but a body
        too large for a per-minute budget never fits until it shrinks: the 413
        outranks the structured code."""
        from local_operator.providers.clients import raise_for_status

        response = httpx.Response(
            413,
            json={
                "error": {
                    "message": "Request too large for model `llama-3.3-70b-versatile` on "
                    "tokens per minute (TPM): Limit 6000, Requested 9000, please reduce "
                    "your message size and try again.",
                    "type": "tokens",
                    "code": "rate_limit_exceeded",
                }
            },
            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        )
        with pytest.raises(ProviderError) as caught:
            raise_for_status(response, provider="groq")
        error = caught.value
        assert error.kind == "request"
        assert is_usage_limit_error(error) is False
        assert is_transient_error(error) is False
        assert str(error).startswith("invalid request (HTTP 413)")

    def test_a_typed_kind_decides_the_usage_verdict(self) -> None:
        """``is_usage_limit_error`` agrees with a kind the raiser stated outright."""
        # Bedrock types ServiceQuotaExceeded on an HTTP 400 (M-1(a)).
        from local_operator.providers.bedrock.errors import provider_error_for

        quota = provider_error_for("ServiceQuotaExceededException", "Too many tokens", 400)
        assert (quota.status, quota.kind, quota.error_code) == (
            400,
            "quota",
            "servicequotaexceededexception",
        )
        assert is_usage_limit_error(quota) is True
        assert is_direct_credential_rotation_error(quota) is True
        # Typed quota counts even without a structured code; a typed 402 stays
        # out for the sticky-credential reason, as an untyped 402 does.
        assert is_usage_limit_error(ProviderError(400, "x", kind="quota")) is True
        assert is_usage_limit_error(ProviderError(402, "spent", kind="quota")) is False
        # A typed non-quota kind is never a usage limit, whatever its text says.
        assert is_usage_limit_error(ProviderError(None, "usage quota", kind="transient")) is False
        assert is_usage_limit_error(wrap_transport_error(ValueError("insufficient data"))) is False
        # Untyped errors are unchanged: read from status, code and text.
        assert is_usage_limit_error(ProviderError(None, "Usage limit reached")) is True
        assert is_usage_limit_error(ProviderError(429, "slow down", retryable=True)) is True

    def test_a_403_about_permissions_is_auth_not_quota(self) -> None:
        """Google's real 403 PERMISSION_DENIED text is "Request had insufficient
        authentication scopes." — which the combined marker set read as a quota
        exhaustion and rendered `rate limit or quota exceeded (HTTP 403)`, sending
        the user to wait out a problem only a re-login or scope grant clears.
        This commit's own failure mode, inverted, so it is pinned both ways."""
        for message in (
            "Request had insufficient authentication scopes.",
            "insufficient permissions for this model",
            "The caller does not have permission; usage of this API is restricted",
        ):
            error = ProviderError(403, message)
            assert error.kind == "auth", message
            assert "quota" not in str(error)
        # A 403 that really IS exhaustion still says so — google and openrouter
        # both report quota this way, which is why the branch exists at all.
        for message in ("Quota exceeded for model", "RESOURCE_EXHAUSTED", "rate limit reached"):
            assert ProviderError(403, message).kind == "quota", message
        # Rotation is unchanged either way: a denied 403 must still rotate.
        assert is_auth_error(ProviderError(403, "insufficient authentication scopes"))
        assert is_direct_credential_rotation_error(ProviderError(403, "whatever"))

    def test_the_harness_never_diagnoses_its_own_bug_as_a_quota_problem(self) -> None:
        """`wrap_transport_error` used to hand its own synthesized text to the
        text classifier, so a `KeyError('usage')` raised while a client parsed a
        usage block rendered as `rate limit or quota exceeded`. Nothing in an
        exception's text is evidence about the user's quota."""
        for exc in (
            KeyError("usage"),
            ValueError("insufficient data in chunk"),
            RuntimeError("rate limit bookkeeping failed"),
        ):
            wrapped = wrap_transport_error(exc)
            assert wrapped.kind == "transient", (exc, wrapped.kind)
            assert wrapped.retryable is True
        # The exception CLASS is still legitimate evidence of a timeout.
        assert wrap_transport_error(httpx.ConnectTimeout("")).kind == "timeout"
        assert wrap_transport_error(TimeoutError()).kind == "timeout"

    def test_402_is_named_as_quota_without_claiming_its_credential_is_worth_keeping(
        self,
    ) -> None:
        """A spent balance IS a quota problem to the user and a refresh cannot fix
        it, so it reads as quota and skips the refresh step. But it must not be a
        ``usage_limit`` to ``AuthStore.rotate_sibling``, which PRESERVES the
        sticky credential on the reasoning that the window reopens — a balance of
        zero does not reopen in sixty seconds."""
        error = ProviderError(402, "Your credit balance is too low")
        assert error.kind == "quota"
        assert is_direct_credential_rotation_error(error) is True
        assert is_usage_limit_error(error) is False
        assert is_transient_error(error) is False

    def test_402_renders_as_out_of_credits_while_keeping_every_rotation_semantic(
        self,
    ) -> None:
        """Regression for the rate-limit mislabel: the WORDS change, the kind does not.

        ``kind="quota"`` is what rotation, the direct-credential refresh skip and
        the sticky-credential rule dispatch on, so this pins every one of those
        outputs against the pre-change values alongside the new label. A 429 keeps
        the rate-limit wording.
        """
        # Values measured on main BEFORE the label split, per wording. The
        # ``is_usage_limit_error`` difference between the two is pre-existing and
        # deliberately left alone: "insufficient" is a weak usage marker that
        # matches the Radient body but not Anthropic's "credit balance" body.
        for message, usage_limit in (
            ("insufficient credits", True),
            ("Your credit balance is too low", False),
        ):
            error = ProviderError(402, message)
            assert str(error) == f"out of credits (HTTP 402): {message}"
            assert error.kind == "quota"
            assert error.retryable is False
            assert is_direct_credential_rotation_error(error) is True
            assert is_usage_limit_error(error) is usage_limit
            assert is_transient_error(error) is False
            assert is_auth_error(error) is False
            assert classify_provider_error(error) == "quota"
        # ---- the 429 neighbour keeps its wording and its semantics ----
        throttled = ProviderError(429, "slow down", retryable=True)
        assert str(throttled) == "rate limit or quota exceeded (HTTP 429): slow down"
        assert throttled.kind == "quota"
        assert is_usage_limit_error(throttled) is True

    def test_only_a_402_earns_the_out_of_credits_label(self) -> None:
        """A quota-kind error on another status, or a stated kind, is untouched."""
        assert str(ProviderError(403, "quota exceeded for project")).startswith(
            "rate limit or quota exceeded (HTTP 403)"
        )
        assert str(ProviderError(402, "x", kind="request")).startswith("invalid request")

    @pytest.mark.parametrize(
        ("error", "rendered"),
        [
            (
                ProviderError(
                    429, "Limit: 200000 tokens/min.", retryable=True, retry_after_ms=41600
                ),
                "rate limit or quota exceeded (HTTP 429, retry in 42s): Limit: 200000 tokens/min.",
            ),
            (
                ProviderError(503, "upstream reset", retryable=True),
                "transient provider error (HTTP 503): upstream reset",
            ),
            (
                ProviderError(408, "request timed out", retryable=True),
                "provider timeout (HTTP 408): request timed out",
            ),
            (
                ProviderError(401, "invalid x-api-key", auth_error=True),
                "authentication failed (HTTP 401): invalid x-api-key",
            ),
            (
                ProviderError(400, "`temperature` is deprecated"),
                "invalid request (HTTP 400): `temperature` is deprecated",
            ),
            (
                ProviderError(None, "ConnectError: refused", retryable=True),
                "transient provider error: ConnectError: refused",
            ),
        ],
    )
    def test_the_rendered_line_leads_with_the_kind(
        self, error: ProviderError, rendered: str
    ) -> None:
        """This string IS the error frame — ``RenderedStreamError`` tells the
        loop that ``str()`` is the whole diagnosis, and the TUI prints it
        verbatim into a ``NoticeBlock``. The wait rides in the parenthetical so
        it survives a long provider message being wrapped."""
        assert str(error) == rendered

    def test_an_abort_is_not_dressed_up_as_a_diagnosis(self) -> None:
        """The user pressed the key; prefixing their own reason with a label
        states the obvious twice."""
        assert str(ProviderError(None, "user cancelled", kind="aborted")) == "user cancelled"

    @pytest.mark.parametrize("status", [None, 404, 429, 599])
    def test_no_provider_error_can_print_nothing(self, status: int | None) -> None:
        """The other half of the reported frame. ``__str__`` would happily render
        ``HTTP 404:`` forever, and no downstream care can recover text that was
        never captured — so the floor is set at construction."""
        for blank in ("", "   ", "\n"):
            error = ProviderError(status, blank)
            assert error.message.strip()
            assert str(error).rstrip().endswith(error.message)
            assert not str(error).rstrip().endswith(":")

    def test_the_provider_own_words_are_never_editorialised(self) -> None:
        """``message`` stays the provider's text: the classifiers read it, and
        it is the half that says WHICH limit and WHEN it clears. Composition
        happens only in ``__str__``."""
        error = ProviderError(429, "  Quota exceeded. Retry after 41.6s.  ", retryable=True)
        assert error.message == "Quota exceeded. Retry after 41.6s."


class TestTheReportedErrorIsTheMostDiagnosticOne:
    """The reported ``✕ HTTP 404:`` frame was a real 429 on the requested model,
    overwritten by a bare 404 from a fallback selector the account cannot serve.

    ``last_error`` was last-wins, so a longer failover walk reported the LEAST
    informative failure of the set. The primary selector owns the slot: the user
    asked for that model, so its failure is the news of the turn.
    """

    def _settings(self, chain: list[str]) -> dict[str, Any]:
        return {"retry": {"baseDelayMs": 1, "maxRetries": 1, "fallbackChains": {"default": chain}}}

    async def _run(self, errors: dict[str, ProviderError]) -> ProviderError:
        async def client_for(spec: ModelSpec) -> Any:
            return ScriptedClient(errors[spec.model_id])

        auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(
                _request(), auth, self._settings(["anthropic/claude-x"]), client_for
            ):
                pass
        return excinfo.value

    async def test_a_fallbacks_bare_404_cannot_mask_the_primarys_quota_error(self) -> None:
        """The reproduction, at the driver level."""
        error = await self._run(
            {
                "gpt-4o": ProviderError(
                    429, "You exceeded your current quota.", retryable=True, retry_after_ms=42_000
                ),
                "claude-x": ProviderError(404, ""),
            }
        )
        assert error.status == 429
        assert str(error) == (
            "rate limit or quota exceeded (HTTP 429, retry in 42s): "
            "You exceeded your current quota."
        )

    async def test_the_primary_wins_even_when_it_is_the_duller_failure(self) -> None:
        """Not "highest rank overall": the requested model's 500 is the answer to
        "why did my turn fail", and the fallback's 401 is a broken chain entry."""
        error = await self._run(
            {
                "gpt-4o": ProviderError(500, "boom", retryable=True),
                "claude-x": ProviderError(401, "no key for anthropic", auth_error=True),
            }
        )
        assert error.status == 500

    async def test_a_fallback_failure_is_logged_rather_than_lost(self, caplog) -> None:
        """It can no longer reach the frame, so a chain entry the account cannot
        serve would otherwise fail invisibly forever."""
        with caplog.at_level("WARNING", logger="local_operator.providers.failover"):
            await self._run(
                {
                    "gpt-4o": ProviderError(429, "quota", retryable=True),
                    "claude-x": ProviderError(404, ""),
                }
            )
        assert any(
            "fallback selector failed" in record.getMessage() and "404" in record.getMessage()
            for record in caplog.records
        )

    async def test_the_primary_owns_the_slot_even_when_it_never_reached_a_client(self) -> None:
        """Named for what it actually pins, which is not what it first claimed.

        A provider with no key configured breaks BEFORE calling anyone, and that
        "No API key configured" still records against the primary — so it beats
        the fallback's 500, and the frame names the missing key rather than a
        model the user did not ask for. That is right: the missing key is the
        thing to fix.

        It also means the primary records on every path it can take, which makes
        "a fallback wins the slot" unreachable in practice and the terminal
        ``Failover exhausted`` line defensive rather than live. Recorded here so
        the next reader does not go looking for a test of either.
        """

        async def client_for(spec: ModelSpec) -> Any:
            return ScriptedClient(ProviderError(500, "fallback is down", retryable=True))

        auth = FakeAuth({"anthropic": ["k2"]})
        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(
                _request(), auth, self._settings(["anthropic/claude-x"]), client_for
            ):
                pass
        assert "No API key configured" in excinfo.value.message
        assert "fallback is down" not in excinfo.value.message
        # And it renders without a `provider error:` stutter in front of a
        # sentence that already names itself.
        assert str(excinfo.value) == "No API key configured for provider 'openai'"


class TestTransientFailuresAreRetriedOnEveryCallPath:
    """ "Transient errors are automatically retried on any invocation."

    A turn, a subagent, an aside and the one-shot errands all reach the provider
    through ``stream_with_failover``, so the first test covers the shared floor.
    The one-shot path had a REAL gap: it collects the whole stream before
    returning a string, but the driver forwarded events as they arrived, so a
    stall part-way through was permanent — and the compaction summary is one of
    those calls, which means the context it was meant to shrink kept growing.
    """

    async def _drive(
        self, script: list[Any], *, replayable: bool = False, max_retries: int = 3
    ) -> tuple[list[Any], int]:
        """Run one request whose client raises ``script`` in order, then
        succeeds. Returns the events seen and the number of attempts made."""
        attempts = {"n": 0}

        def flaky(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            index = attempts["n"]
            attempts["n"] += 1

            async def gen() -> AsyncIterator[Any]:
                if index < len(script):
                    step = script[index]
                    if isinstance(step, tuple):
                        # (partial events, then the failure) — a mid-stream death.
                        for event in step[0]:
                            yield event
                        raise step[1]
                    raise step
                yield StreamTextDelta(delta="done")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(flaky)

        request = _request().model_copy(update={"replayable": replayable})
        settings = {"retry": {"baseDelayMs": 1, "maxRetries": max_retries, "fallbackChains": {}}}
        events = [
            event
            async for event in stream_with_failover(
                request, FakeAuth({"openai": ["k"]}), settings, client_for
            )
        ]
        return events, attempts["n"]

    async def test_a_turn_retries_a_transient_failure_before_it_streams(self) -> None:
        events, attempts = await self._drive(
            [ProviderError(503, "overloaded", retryable=True), httpx.ConnectError("refused")]
        )
        assert attempts == 3
        assert [e.delta for e in events if isinstance(e, StreamTextDelta)] == ["done"]

    async def test_a_one_shot_errand_retries_a_stall_MID_stream(self) -> None:
        """The gap this closes. ``replayable`` buffers instead of forwarding, so
        a half-finished attempt can be discarded whole; the caller sees exactly
        one clean stream and no duplicated text."""
        events, attempts = await self._drive(
            [
                ([StreamTextDelta(delta="half a summ")], httpx.ReadTimeout("stream stalled")),
                ([StreamTextDelta(delta="half a summ")], httpx.ReadTimeout("stream stalled")),
            ],
            replayable=True,
        )
        assert attempts == 3
        assert [e.delta for e in events if isinstance(e, StreamTextDelta)] == ["done"]

    async def test_a_turn_does_NOT_replay_output_the_user_already_read(self) -> None:
        """The default, and it must stay the default: those deltas are already in
        the transcript, and re-streaming them would write the answer twice. It
        arrives NAMED all the same — re-raised raw, a mid-stream
        ``httpx.ReadTimeout("")`` painted an empty frame and a traceback."""
        with pytest.raises(ProviderError) as excinfo:
            await self._drive(
                [([StreamTextDelta(delta="partial")], httpx.ReadTimeout(""))],
                replayable=False,
            )
        assert excinfo.value.kind == "timeout"
        assert str(excinfo.value) == "provider timeout: ReadTimeout"

    async def test_an_openrouter_error_chunk_after_partial_output_arrives_named(self) -> None:
        """The reported incident, end to end: visible deltas, then an in-band
        error chunk on an HTTP 200 stream.

        The real OpenAI-compatible client raises the named ``ProviderError``
        from the error chunk; ``stream_with_failover`` has already forwarded
        output, so it must re-raise it NAMED — no retry (which would duplicate
        the visible deltas) and no silent wordless end. This is the exact
        combination the client-level and driver-level tests each cover only
        half of.
        """

        def handler(request: httpx.Request) -> httpx.Response:
            lines = [
                "data: " + json.dumps({"choices": [{"delta": {"content": "Gate"}, "index": 0}]}),
                "data: "
                + json.dumps(
                    {
                        "id": "gen-9",
                        "error": {
                            "code": 429,
                            "message": "Rate limit exceeded",
                            "metadata": {"error_type": "rate_limit_exceeded"},
                        },
                        "choices": [
                            {"index": 0, "delta": {"content": ""}, "finish_reason": "error"}
                        ],
                    }
                ),
                "data: [DONE]",
            ]
            return httpx.Response(
                200,
                content="\n\n".join(lines).encode() + b"\n\n",
                headers={"content-type": "text/event-stream"},
            )

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))

        async def client_for(spec: ModelSpec) -> Any:
            return OpenAICompatClient("https://api.test.example/v1", http_client=http)

        seen: list[Any] = []
        # Closed in ``finally`` — the shape every other client-owning test in
        # this file already uses. With the close after the assertions, a
        # failing assertion left the client open and the reader chasing an
        # "unclosed client" warning attached to whichever later test happened
        # to trip the collector, instead of the assertion that actually failed.
        try:
            with pytest.raises(ProviderError) as excinfo:
                async for event in stream_with_failover(
                    _request(),
                    FakeAuth({"openai": ["k"]}),
                    {"retry": {"baseDelayMs": 1}},
                    client_for,
                ):
                    seen.append(event)
            error = excinfo.value
            assert error.status == 429
            assert error.kind == "quota"
            assert "Rate limit exceeded" in str(error)
            # The visible delta was forwarded exactly once; nothing was replayed.
            assert [e for e in seen if isinstance(e, StreamTextDelta)] == [
                StreamTextDelta(delta="Gate")
            ]
        finally:
            await http.aclose()

    async def test_the_one_shot_call_the_session_makes_is_marked_replayable(self) -> None:
        """Wiring, not policy: ``_one_shot_complete`` is the compaction summary
        and the auto-naming call, and the flag is what buys them the retry
        above. Asserted on the request the session actually builds so the two
        cannot drift apart."""
        from local_operator.session.session import Session

        seen: list[ChatRequest] = []

        async def stream_fn(request: ChatRequest, signal: Any) -> AsyncIterator[Any]:
            seen.append(request)
            yield StreamTextDelta(delta="summary")

        # `__new__` plus the two attributes `_one_shot_complete` reads. Brittle by
        # nature — it is coupled to the private attrs that method happens to touch
        # — but the alternative is standing a whole Session up to assert one flag.
        session = Session.__new__(Session)
        spec = ModelSpec(provider="openai", model_id="gpt-4o")
        session._model = spec  # type: ignore[attr-defined]
        session._stream_fn = stream_fn  # type: ignore[attr-defined]
        assert await session._one_shot_complete("sys", "prompt") == "summary"
        assert seen[0].replayable is True

    @pytest.mark.parametrize(
        "error",
        [
            ProviderError(400, "`temperature` is deprecated"),
            ProviderError(404, "no such model"),
        ],
    )
    async def test_a_refused_request_is_never_retried(self, error: ProviderError) -> None:
        """One call, one answer. The same bytes get the same refusal, so a retry
        only delays it."""
        attempts = {"n": 0}

        def refuse(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            attempts["n"] += 1
            raise error

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(refuse)

        with pytest.raises(ProviderError):
            async for _ in stream_with_failover(
                _request(),
                FakeAuth({"openai": ["k1", "k2"]}),
                {"retry": {"baseDelayMs": 1, "maxRetries": 5, "fallbackChains": {}}},
                client_for,
            ):
                pass
        assert attempts["n"] == 1, "a refused request must not be re-sent, nor rotated onto"

    async def test_an_auth_failure_rotates_but_never_re_sends_the_same_key(self) -> None:
        """Auth is the one failure a retry cannot fix and a DIFFERENT credential
        can, so the budget must not be spent on the rejected one."""
        used: list[str | None] = []

        def denied(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            used.append(api_key)
            raise ProviderError(401, "invalid api key", auth_error=True)

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(denied)

        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(
                _request(),
                FakeAuth({"openai": ["k1", "k2"]}),
                {"retry": {"baseDelayMs": 1, "maxRetries": 5, "fallbackChains": {}}},
                client_for,
            ):
                pass
        assert excinfo.value.kind == "auth"
        # Each key tried once. Five same-key retries would have been five
        # guaranteed 401s before the sibling that might have worked.
        #
        # ``api_key`` is optional on the wire (an OAuth provider sends none), so
        # the real keys are separated out first: a ``None`` reaching the client
        # under a keyed provider would be its own bug, and it would otherwise
        # crash ``sorted`` here instead of naming itself.
        keys = [key for key in used if key is not None]
        assert keys == used, "every rotation must carry a real credential"
        assert sorted(set(keys)) == keys == ["k1", "k2"]

    async def test_a_long_quota_reset_surfaces_instead_of_sleeping_through_it(self) -> None:
        """A quota exhaustion with a long reset is not transient. The user gets
        the named error and the wait, immediately, instead of a frozen UI."""
        attempts = {"n": 0}

        def limited(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            attempts["n"] += 1
            raise ProviderError(429, "quota exhausted", retryable=True, retry_after_ms=3_600_000)

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(limited)

        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(
                _request(),
                FakeAuth({"openai": ["k1"]}),
                {"retry": {"baseDelayMs": 1, "maxRetries": 10, "fallbackChains": {}}},
                client_for,
            ):
                pass
        assert attempts["n"] == 1
        assert "retry in 1h" in str(excinfo.value)


class TestTransportErrorsKeepTheirIdentity:
    """``ProviderError(None, str(exc))`` printed NOTHING for the whole httpx
    family that raises with no arguments, which is most of it."""

    @pytest.mark.parametrize(
        ("exc", "kind"),
        [
            (httpx.ConnectTimeout(""), "timeout"),
            (httpx.ReadTimeout(""), "timeout"),
            (httpx.RemoteProtocolError(""), "transient"),
            (httpx.ConnectError("[Errno 61] Connection refused"), "transient"),
        ],
    )
    async def test_an_argumentless_transport_error_still_says_what_it_was(
        self, exc: Exception, kind: str
    ) -> None:
        def boom(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            raise exc

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(boom)

        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(
                _request(),
                FakeAuth({"openai": ["k"]}),
                {"retry": {"baseDelayMs": 1, "maxRetries": 1, "fallbackChains": {}}},
                client_for,
            ):
                pass
        assert type(exc).__name__ in excinfo.value.message
        assert excinfo.value.kind == kind
        assert excinfo.value.retryable is True


def test_an_image_rejection_is_recognised_in_both_the_raised_and_rendered_forms() -> None:
    """The predicate has two callers holding two different things.

    The client layer catches a ``ProviderError``; ``AgentEndEvent.error``
    carries the already-rendered string the UI shows. Both must agree, because
    what they drive is a STICKY degrade — a session that stops sending images
    for the rest of its life.
    """
    raised = ProviderError(400, "Could not process image")
    assert is_image_rejection(raised)
    # The rendered form is what the session actually receives.
    assert str(raised) == "invalid request (HTTP 400): Could not process image"
    assert is_image_rejection(str(raised))


@pytest.mark.parametrize(
    "message",
    [
        "Could not process image",
        "Image could not be processed",
        "messages.31.content.4.image.source.base64.data: Image does not match "
        "the provided media type image/jpeg",
        "Unsupported image format",
        # The DIMENSION refusals. Both were missed by the original marker list,
        # and the many-image one is the wording that wedged a real session on
        # 2026-08-18: the composer had attached a 2206x266 screenshot verbatim,
        # and the request crossed twenty images a hundred turns later.
        "messages.0.content.2.image.source.base64.data: At least one of the image "
        "dimensions exceed max allowed size for many-image requests: 2000 pixels",
        "messages.5.content.1.image.source.base64.data: At least one of the image "
        "dimensions exceed max allowed size: 8000 pixels",
        # The per-request image COUNT refusal, measured live on
        # claude-haiku-4-5 with 101 images (PR #3004 QA round 1, C2c).
        "Too much media: 0 document pages + 101 images > 100",
    ],
)
def test_the_wordings_providers_actually_use_are_all_recognised(message: str) -> None:
    """Sampled from the reports this degrade exists for, not invented:
    anthropics/claude-code#12009, #13594, #31142, #50708, #12351, #39185."""
    assert is_image_rejection(ProviderError(400, message))


@pytest.mark.parametrize(
    "status, message",
    [
        # OpenRouter, when no endpoint behind the id takes images.
        (404, "No endpoints found that support image input"),
        # DeepSeek direct: the wire schema has no image part at all.
        (
            422,
            "Failed to deserialize the JSON body into the target type: messages[0]: "
            "unknown variant `image_url`, expected `text` at line 1 column 120",
        ),
        (
            400,
            "Failed to deserialize the JSON body into the target type: messages[0]: "
            "unknown variant `image_url`, expected `text`",
        ),
        # OpenAI-compatible gateways.
        (400, "Invalid content type. image_url is only supported by certain models."),
        (400, "image_url is not supported"),
    ],
)
def test_a_text_only_model_refusing_images_is_an_image_rejection(status, message) -> None:
    """The MODALITY refusals (PR #3071 M1/Q1): an undescribed model is sent
    images, so a text-only endpoint behind one must be recognised in BOTH
    forms, or the session re-sends the image and fails every turn."""
    from local_operator.providers.failover import is_image_modality_rejection

    raised = ProviderError(status, message)
    assert is_image_rejection(raised)
    assert is_image_rejection(str(raised))
    assert is_image_modality_rejection(raised)
    assert is_image_modality_rejection(str(raised))


def test_a_block_refusal_is_not_a_modality_refusal_and_5xx_is_neither() -> None:
    from local_operator.providers.failover import is_image_modality_rejection

    assert not is_image_modality_rejection(ProviderError(400, "Could not process image"))
    assert not is_image_modality_rejection(
        ProviderError(503, "No endpoints found that support image input")
    )
    assert not is_image_rejection(ProviderError(503, "No endpoints found that support image input"))


def test_only_the_count_refusal_is_provider_scoped() -> None:
    """The count refusal names a per-request limit, not a bad block, so it is
    the one image rejection the session may lift on a provider switch."""
    from local_operator.providers.failover import is_image_count_rejection

    count = "Too much media: 0 document pages + 101 images > 100"
    assert is_image_count_rejection(ProviderError(400, count))
    assert not is_image_count_rejection(ProviderError(400, "Could not process image"))
    assert not is_image_count_rejection(ProviderError(500, count))


def test_the_many_image_refusal_degrades_in_the_rendered_form_too() -> None:
    """The form the session actually receives, for the case that wedged a
    session.

    ``AgentEndEvent.error`` carries the rendered string, and that is the value
    ``_degrade_if_image_rejected`` is handed. A marker that matched only the
    raised form would leave the session bricked exactly as before, so this pins
    the path rather than the predicate's convenient half.

    The many-image limit is worth its own test because of how it ARRIVES: no
    image changed and no request was malformed, the conversation simply grew
    past twenty images and a block that had been accepted for a hundred turns
    started being refused forever.
    """
    refusal = ProviderError(
        400,
        "messages.0.content.2.image.source.base64.data: At least one of the image "
        "dimensions exceed max allowed size for many-image requests: 2000 pixels",
    )
    assert str(refusal).startswith("invalid request (HTTP 400)")
    assert is_image_rejection(str(refusal))


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (503, "Could not process image"),  # weather, not a bad block
        (500, "Could not process image"),
        (400, "max_tokens: must be less than the model's context window"),
        (400, "credit balance is too low"),
        (429, "rate limit exceeded"),
    ],
)
def test_only_a_client_side_image_refusal_degrades_the_session(status: int, message: str) -> None:
    """The cost of a false positive is silent and permanent — every image
    stripped from the rest of the session — so a 5xx that merely mentions an
    image must not trip it, and neither may any other 4xx."""
    assert not is_image_rejection(ProviderError(status, message))


def test_the_rendered_form_is_gated_on_the_kind_not_on_a_guessed_status() -> None:
    """The string carries no parseable status, so the gate is the kind's own
    label. A transient error whose body mentions an image renders as
    ``transient provider error (...)`` and must not match."""
    transient = ProviderError(503, "Could not process image")
    assert str(transient).startswith("transient provider error")
    assert not is_image_rejection(str(transient))


@pytest.mark.parametrize(
    "message",
    [
        "No endpoints found for anthropic/claude-sonnet-4-6. Every candidate endpoint was "
        "removed during routing: Filter by Image Support removed 1 endpoint; "
        "Filter by Context Length removed 3 endpoints",
        "No endpoints found for google/gemini-2.5-pro. Every candidate endpoint was "
        "removed during routing: Filter by Image Support removed 1 endpoint; "
        "Filter by Max Prompt Tokens removed 2 endpoints",
        "No endpoints found for anthropic/claude-sonnet-4-6. Every candidate endpoint was "
        "removed during routing: Filter by Image Support removed 1 endpoint; "
        "Filter by Max Context removed 2 endpoints",
        "No endpoints found for anthropic/claude-sonnet-4-6. Every candidate endpoint was "
        "removed during routing: Filter by Image Support removed 1 endpoint; "
        "Filter by Max Tokens removed 2 endpoints",
        "No endpoints found for openai/gpt-5. Every candidate endpoint was "
        "removed during routing: Filter by Max Images removed all candidates",
        "No endpoints found for openai/gpt-5. Every candidate endpoint was "
        "removed during routing: Filter by Request Size removed all candidates",
        "No endpoints found for qwen/qwen3. Every candidate endpoint was "
        "removed during routing: Filter by Payload Size removed all candidates",
    ],
)
def test_openrouter_routing_size_exhaustion_matches_is_request_too_large(message: str) -> None:
    """OpenRouter HTTP 404 routing exhaustion for multimodal/payload size limits
    must drive graduated wire-budget recovery in both exception and rendered forms."""
    err = ProviderError(404, message)
    assert err.kind == "request"
    assert is_request_too_large(err)
    rendered = str(err)
    assert rendered.startswith("invalid request (HTTP 404):")
    assert is_request_too_large(rendered)


def test_rendered_http_413_matches_is_request_too_large() -> None:
    """HTTP 413 must match ``is_request_too_large`` in both exception and rendered forms."""
    err = ProviderError(413, "too big")
    assert is_request_too_large(err)
    assert is_request_too_large(str(err))
    assert not is_request_too_large("rate limit or quota exceeded (HTTP 429): used 413000 tokens")


def test_openrouter_routing_negative_controls_do_not_match_is_request_too_large() -> None:
    """Pure modality refusals, pure text context-length routing 404s, non-size
    filters (e.g. Max Price), and non-request statuses (429/5xx) must NOT match."""
    for message in (
        "No endpoints found for text/only-model. Every candidate endpoint was "
        "removed during routing: Filter by Image Support removed all",
        # Pure text+document context-length routing 404 (no Filter by Image) must
        # fall through to Session._degrade_largest_document_for_context (MINOR-2).
        "No endpoints found for m. Every candidate endpoint was removed during routing: "
        "Filter by Context Length removed all",
        # Price filters must never match request-too-large (MINOR-3).
        "No endpoints found for m. Every candidate endpoint was removed during routing: "
        "Filter by Max Price removed all",
        "No endpoints found for m. Every candidate endpoint was removed during routing: "
        "Filter by Image Support removed 1 endpoint; Filter by Max Price removed all",
    ):
        err = ProviderError(404, message)
        assert not is_request_too_large(err), message
        assert not is_request_too_large(str(err)), message

    size_routing_msg = (
        "No endpoints found for m. Every candidate endpoint was removed during routing: "
        "Filter by Image Support removed 1 endpoint; Filter by Context Length removed all"
    )
    for status in (429, 500, 503):
        err = ProviderError(status, size_routing_msg)
        assert not is_request_too_large(err)
        assert not is_request_too_large(str(err))


def test_is_context_overflow_matches_request_context_errors_and_excludes_auth_billing() -> None:
    """``is_context_overflow`` matches request-kind context limits (including pure
    text OpenRouter Context Length routing 404s) while rejecting auth/billing/5xx."""
    for err in (
        ProviderError(400, "maximum context length is 128000; requested 150000"),
        ProviderError(400, "prompt is too long: 210000 tokens > 200000 maximum"),
        ProviderError(
            404,
            "No endpoints found for m. Every candidate endpoint was removed during routing: "
            "Filter by Context Length removed all",
        ),
        ProviderError(
            404,
            "No endpoints found for m. Every candidate endpoint was removed during routing: "
            "Filter by Max Prompt Tokens removed all",
        ),
    ):
        assert is_context_overflow(err), str(err)
        assert is_context_overflow(str(err)), str(err)

    for err in (
        ProviderError(401, "Invalid API key; context length unavailable"),
        ProviderError(402, "Insufficient credits for context length"),
        ProviderError(403, "Key limit exceeded for context length"),
        ProviderError(429, "Rate limit exceeded on context window"),
        ProviderError(500, "Internal server error checking context length"),
        ProviderError(
            404,
            "No endpoints found for m. Every candidate endpoint was removed during routing: "
            "Filter by Max Price removed all",
        ),
        ProviderError(
            404,
            "No endpoints found for m. Every candidate endpoint was removed during routing: "
            "Filter by Image Support removed all",
        ),
    ):
        assert not is_context_overflow(err), str(err)
        assert not is_context_overflow(str(err)), str(err)


class TestAnIsolatedRequestCannotDegradeTheTurnBesideIt:
    """``ChatRequest.isolated``: decoration runs concurrently with a user turn.

    Auto-naming stopped waiting for the turn to settle, so a title call is now a
    SECOND in-flight request on the same session. Each test here pins one route
    by which that call's failure used to be able to reach the turn, and each
    fails if its denial is removed, because every one of these behaviours is on
    by default for an ordinary request: the first five come from
    ``stream_with_failover``'s ``isolated`` branch, the sixth from the read-only
    credential resolve it asks for.

    The branch's one sanctioned second attempt — a bearer rejected outright
    (401/403) followed by a READ-ONLY re-resolve that hides the rejected
    bearer — is exercised below, and every test around it re-asserts that the
    widening bought the errand a title WITHOUT buying it any routing decision:
    no rotation, no block, no demotion, no sticky write, no route state, no
    sleep, and at most two wire attempts ever.
    """

    @staticmethod
    def _isolated(provider: str = "openai", model_id: str = "gpt-4o") -> ChatRequest:
        return ChatRequest(model=ModelSpec(provider=provider, model_id=model_id), isolated=True)

    async def test_it_never_walks_the_model_fallback_chain(self) -> None:
        """A fallback hop would put the title on a model the turn is not using —
        and, with a route state, would drag the turn there too."""
        specs_seen: list[str] = []

        async def client_for(spec: ModelSpec) -> Any:
            specs_seen.append(spec.model_id)
            return ScriptedClient(ProviderError(500, "boom", retryable=True))

        settings = {
            "retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}
        }
        auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
        with pytest.raises(ProviderError):
            _ = [
                event
                async for event in stream_with_failover(
                    self._isolated(), auth, settings, client_for
                )
            ]
        assert specs_seen == ["gpt-4o"], "an isolated call walked onto a fallback model"

    class _SiblingResolvingAuth(FakeAuth):
        """A store whose read-only re-resolve can see past a rejected bearer.

        ``exclude_keys`` hides a row from ONE resolve alone — the real
        ``AuthStore``'s parameter for the errand's sibling leg. ``FakeAuth``
        itself ignores it, which is exactly the "same bearer again" case the
        one-attempt rule must keep covering for stores without the support.
        """

        async def get_api_key(
            self, provider: str, session_id: str | None = None, **kwargs: Any
        ) -> str | None:
            pool = self.keys.get(provider, [])
            excluded = set(kwargs.get("exclude_keys") or ())
            for key in pool:
                if key not in excluded:
                    return key
            return pool[0] if pool else None

    async def test_an_auth_rejection_serves_itself_from_a_sibling_without_rotating(
        self,
    ) -> None:
        """The rewrite of the old ``never_rotates`` test under the auth-retry
        rule. The wire now sees both bearers — that is the point of the fix —
        but the ROUTING denial is absolute: ``rotate_sibling`` moves the
        session's STICKY credential, so the errand must still never call it,
        and it must leave the pinned route alone while it is at it."""
        auth = self._SiblingResolvingAuth({"openai": ["bad-key", "good-key"]})
        used_keys: list[str | None] = []

        async def client_for(spec: ModelSpec) -> Any:
            def wrapper(
                request: ChatRequest, api_key: str | None, oauth_access: Any = None
            ) -> AsyncIterator[Any]:
                used_keys.append(api_key)
                if api_key == "bad-key":
                    return ScriptedClient(
                        ProviderError(401, "invalid api key", auth_error=True)
                    ).stream(request, api_key)
                return ScriptedClient(
                    [StreamTextDelta(delta="<title>x</title>"), StreamEndEvent(stop_reason="stop")]
                ).stream(request, api_key)

            return _FnClient(wrapper)

        pinned = FallbackTarget("anthropic/claude-opus-5", "high")
        state = FailoverRouteState()
        await state.activate(pinned, "an earlier turn failed over")
        got = [
            event
            async for event in stream_with_failover(
                self._isolated(), auth, {"retry": {"baseDelayMs": 1}}, client_for
            )
        ]
        assert used_keys == [
            "bad-key",
            "good-key",
        ], "the errand did not spend its one auth retry on the sibling"
        assert [e for e in got if isinstance(e, StreamTextDelta)], "no title came back"
        assert auth.rotations == [], "an isolated call rotated the session's credential"
        assert state.active == pinned, "the auth retry moved the turn's sticky route"

    async def test_a_dead_pool_ends_the_errand_after_exactly_two_attempts(self) -> None:
        """The retry is a latch, not a walk. A pool where EVERY key is rejected
        gets two wire attempts — the rejected bearer plus the one sibling the
        read-only re-resolve produced — and then the errand dies, even though a
        third sibling was available. A decorative call must not spend a pool
        auditing itself for a title nobody asked to see."""
        auth = self._SiblingResolvingAuth({"openai": ["bad-key", "bad-key-2", "bad-key-3"]})
        used_keys: list[str | None] = []

        async def client_for(spec: ModelSpec) -> Any:
            def wrapper(
                request: ChatRequest, api_key: str | None, oauth_access: Any = None
            ) -> AsyncIterator[Any]:
                used_keys.append(api_key)
                return ScriptedClient(
                    ProviderError(401, "invalid api key", auth_error=True)
                ).stream(request, api_key)

            return _FnClient(wrapper)

        with pytest.raises(ProviderError):
            _ = [
                event
                async for event in stream_with_failover(
                    self._isolated(), auth, {"retry": {"baseDelayMs": 1}}, client_for
                )
            ]
        assert used_keys == ["bad-key", "bad-key-2"], "the errand walked past its single auth retry"
        assert auth.rotations == []

    async def test_a_re_resolve_that_yields_the_same_bearer_makes_exactly_one_attempt(
        self,
    ) -> None:
        """The retry is CONDITIONAL on a different bearer: a store that cannot
        hide the rejected row (no ``exclude_keys`` support — every store predating
        it, and any pool of one) hands the same bearer back, and re-sending it
        would be a guaranteed second 401 spent on nothing. That store keeps
        today's one-attempt behaviour."""
        auth = FakeAuth({"openai": ["bad-key", "good-key"]})
        used_keys: list[str | None] = []

        async def client_for(spec: ModelSpec) -> Any:
            def wrapper(
                request: ChatRequest, api_key: str | None, oauth_access: Any = None
            ) -> AsyncIterator[Any]:
                used_keys.append(api_key)
                return ScriptedClient(
                    ProviderError(401, "invalid api key", auth_error=True)
                ).stream(request, api_key)

            return _FnClient(wrapper)

        with pytest.raises(ProviderError):
            _ = [
                event
                async for event in stream_with_failover(
                    self._isolated(), auth, {"retry": {"baseDelayMs": 1}}, client_for
                )
            ]
        assert used_keys == ["bad-key"], "re-sent the rejected bearer"
        assert auth.rotations == []

    async def test_an_oauth_row_whose_refresh_would_succeed_still_yields_to_the_sibling(
        self,
    ) -> None:
        """The refresh-same-account leg is SKIPPED for an isolated re-resolve.

        ``resolve_next_key`` ordinarily force-refreshes the current account
        before rotating, and ``_accept`` takes any bearer string it has not
        tried — so a refresh that SUCCEEDS returns a new string for the same
        rejected row and consumes the errand's one extra attempt on the
        credential least likely to work, leaving the healthy sibling unasked.
        That is not a hypothetical: it is the shape of an OAuth pool (the
        anthropic rows), where the provisional opener therefore stuck forever
        even with this fix in place.

        Asserted two ways, because either alone would pass for the wrong
        reason: the second WIRE bearer is the sibling's, and no refresh was
        requested for this errand at all.
        """
        refreshes: list[bool] = []
        used_keys: list[str | None] = []

        class OAuthStore:
            """Row 1 rejects at the wire but refreshes happily; row 2 is healthy."""

            def __init__(self) -> None:
                self.row_one = "oauth-bad"

            async def get_oauth_access(
                self,
                provider: str,
                session_id: str | None = None,
                *,
                force_refresh: bool = False,
                read_only: bool = False,
                model_id: str = "",
                exclude_keys: Any = None,
                exclude_credential_ids: Any = None,
            ) -> Any:
                from local_operator.providers.auth_store import OAuthAccess

                refreshes.append(force_refresh)
                excluded_ids = set(exclude_credential_ids or ())
                excluded_keys = set(exclude_keys or ())
                if force_refresh:
                    # The token rotates, which is exactly why a bearer-only
                    # exclusion cannot identify this row.
                    self.row_one = "oauth-bad-refreshed"
                if 1 not in excluded_ids and self.row_one not in excluded_keys:
                    return OAuthAccess(self.row_one, 1, kind="oauth")
                if 2 not in excluded_ids:
                    return OAuthAccess("oauth-good", 2, kind="oauth")
                return None

            async def get_api_key(
                self, provider: str, session_id: str | None = None, **kwargs: Any
            ) -> str | None:
                record = await self.get_oauth_access(provider, session_id, **kwargs)
                return record.access_token if record is not None else None

            def rotate_sibling(self, *args: Any, **kwargs: Any) -> bool:
                raise AssertionError("an isolated errand must never rotate")

        async def client_for(spec: ModelSpec) -> Any:
            def wrapper(
                request: ChatRequest, api_key: str | None, oauth_access: Any = None
            ) -> AsyncIterator[Any]:
                used_keys.append(api_key)
                if api_key == "oauth-good":
                    return ScriptedClient(
                        [
                            StreamTextDelta(delta="<title>x</title>"),
                            StreamEndEvent(stop_reason="stop"),
                        ]
                    ).stream(request, api_key)
                return ScriptedClient(
                    ProviderError(401, "invalid credentials", auth_error=True)
                ).stream(request, api_key)

            return _FnClient(wrapper)

        got = [
            event
            async for event in stream_with_failover(
                self._isolated(), OAuthStore(), {"retry": {"baseDelayMs": 1}}, client_for
            )
        ]
        assert used_keys == ["oauth-bad", "oauth-good"], (
            "the errand spent its one retry re-presenting the rejected account "
            "instead of asking the healthy sibling"
        )
        assert [e for e in got if isinstance(e, StreamTextDelta)], "no title came back"
        assert not any(refreshes), "an isolated errand forced a token refresh"

    async def test_a_store_on_the_protocols_exact_signature_keeps_one_attempt(self) -> None:
        """A store implementing ``FailoverAuthStore`` as declared, and nothing
        more, must DEGRADE rather than break.

        The Protocol now names the exclusion kwargs as optional, but a host or
        a test double written against an older copy does not accept them: the
        call raises ``TypeError`` inside the resolver, which the existing
        ``except Exception`` reports as "no sibling". The errand then keeps its
        single attempt. Asserted because the graceful-degradation claim in the
        resolver's comment is otherwise only an assertion about code nobody
        runs."""
        used_keys: list[str | None] = []

        class StrictStore:
            """Exactly the pre-exclusion signature — extra kwargs raise."""

            async def get_api_key(
                self,
                provider: str,
                session_id: str | None = None,
                *,
                force_refresh: bool = False,
                read_only: bool = False,
                model_id: str = "",
            ) -> str | None:
                return "only-key"

            def rotate_sibling(
                self,
                provider: str,
                session_id: str | None,
                error: Any,
                api_key: str | None = None,
                *,
                model_id: str = "",
            ) -> bool:
                raise AssertionError("an isolated errand must never rotate")

        async def client_for(spec: ModelSpec) -> Any:
            def wrapper(
                request: ChatRequest, api_key: str | None, oauth_access: Any = None
            ) -> AsyncIterator[Any]:
                used_keys.append(api_key)
                return ScriptedClient(
                    ProviderError(401, "invalid api key", auth_error=True)
                ).stream(request, api_key)

            return _FnClient(wrapper)

        with pytest.raises(ProviderError):
            _ = [
                event
                async for event in stream_with_failover(
                    self._isolated(),
                    # `type: ignore` is the POINT of this test, not a wart:
                    # `StrictStore` deliberately does NOT satisfy the widened
                    # Protocol, which is precisely the shape whose runtime
                    # degradation is under test. A store that type-checks here
                    # would be exercising the supported path instead.
                    StrictStore(),  # type: ignore[arg-type]
                    {"retry": {"baseDelayMs": 1}},
                    client_for,
                )
            ]
        assert used_keys == ["only-key"], "a strict-signature store did not degrade to one attempt"

    @pytest.mark.parametrize("status", [429, 500])
    async def test_a_store_that_cannot_offer_a_sibling_keeps_one_attempt_and_never_sleeps(
        self, status: int
    ) -> None:
        """The ceiling when the store cannot produce a DIFFERENT bearer, for the
        whole non-auth class.

        ``FakeAuth`` ignores the exclusion kwargs, so the errand's sibling ask
        hands back the very key it was just refused on and the retry latch
        refuses it. Pinned here: that one-attempt ceiling, plus the no-SLEEP rule
        for every non-auth failure (a rate limit says wait, and an errand must
        not). Deliberately NOT pinned here: the older claim that a 429/5xx leaves
        the errand with a single wire attempt outright — against a real store the
        sibling ask DOES reach a healthy sibling on that class, which is the
        shipped contract and is covered by
        ``test_a_provider_side_fault_lets_the_errand_reach_a_sibling``. A store
        on the Protocol's exact signature degrades the same way, covered by
        ``test_a_store_on_the_protocols_exact_signature_keeps_one_attempt``."""
        client = ScriptedClient(ProviderError(status, "boom", retryable=True))
        slept: list[float] = []

        async def spy_sleep(delay_ms: float, signal: Any = None) -> None:
            slept.append(delay_ms)

        async def client_for(spec: ModelSpec) -> Any:
            return client

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = spy_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(ProviderError):
                _ = [
                    event
                    async for event in stream_with_failover(
                        self._isolated(),
                        FakeAuth({"openai": ["bad-key", "good-key"]}),
                        {"retry": {"baseDelayMs": 1}},
                        client_for,
                    )
                ]
        finally:
            failover_module._abortable_sleep = original
        assert client.calls == 1, "the errand re-sent the bearer it was refused on"
        assert slept == [], "an isolated call slept on a backoff"

    async def test_it_neither_pins_nor_clears_the_sticky_route(self) -> None:
        """The route state is session-wide: a title pinning a fallback would move
        the TURN's model, and a title CLEARING a pin would send the turn back to
        a primary the turn already knows is down."""
        pinned = FallbackTarget("anthropic/claude-opus-5", "high")
        state = FailoverRouteState()
        await state.activate(pinned, "an earlier turn failed over")

        async def client_for(spec: ModelSpec) -> Any:
            return ScriptedClient([StreamEndEvent(stop_reason="stop")])

        auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
        _ = [
            event
            async for event in stream_with_failover(
                self._isolated(), auth, None, client_for, route_state=state
            )
        ]
        assert state.active == pinned, "an isolated call cleared the turn's sticky route"

    async def test_it_never_sleeps_on_a_backoff(self) -> None:
        """A retry budget would hold the naming worker (and the 15-second
        ceiling ``TITLE_TIMEOUT_S`` puts on it) open across sleeps for a result
        nobody is waiting on."""
        slept: list[float] = []

        async def spy_sleep(delay_ms: float, signal: Any = None) -> None:
            slept.append(delay_ms)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = spy_sleep  # type: ignore[assignment]
        try:

            async def client_for(spec: ModelSpec) -> Any:
                return ScriptedClient(ProviderError(500, "boom", retryable=True))

            auth = FakeAuth({"openai": ["k1"]})
            with pytest.raises(ProviderError):
                _ = [
                    event
                    async for event in stream_with_failover(
                        self._isolated(),
                        auth,
                        {"retry": {"baseDelayMs": 50, "maxRetries": 3}},
                        client_for,
                    )
                ]
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]
        assert slept == [], "an isolated call spent a backoff sleep"

    async def test_one_attempt_is_all_it_gets(self) -> None:
        """The sum of the four above: exactly one call reaches the wire."""
        client = ScriptedClient(ProviderError(429, "rate limited", retryable=True))

        async def client_for(spec: ModelSpec) -> Any:
            return client

        auth = FakeAuth({"openai": ["k1", "k2"]})
        settings = {
            "retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}
        }
        with pytest.raises(ProviderError):
            _ = [
                event
                async for event in stream_with_failover(
                    self._isolated(), auth, settings, client_for
                )
            ]
        assert client.calls == 1

    async def test_its_credential_read_neither_blocks_nor_repoints_the_turn(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The sixth route, and the only one the two switches above do not reach:
        the cascade takes routing decisions on what looks like a READ.

        ``AuthStore._resolve`` passes an OAuth row whose refresh RAISED to
        ``block_credential`` — which hides it from ``_usable_key_rows`` on every
        later resolve, and the turn re-resolves on each tool-loop request — and
        writes session stickiness to whichever row wins instead. So a transient
        token-endpoint failure inside a decorative title call could take the
        credential the turn is transacting on out of service and move the turn
        onto a sibling account mid-conversation. Both switches are downstream of
        this: it happens inside the resolver, before any error reaches the retry
        or route logic.

        A real ``AuthStore`` on a temp DB, because the mutation being denied is
        the real cascade's, not a fake's.
        """
        store = AuthStore(db_path=tmp_path / "auth.db")
        session_id = "session-with-a-live-turn"
        # Row A is the account the turn is on and its refresh is due; row B is a
        # healthy sibling, so the cascade has somewhere to move to.
        turn_row = store.upsert_credential(
            "openai",
            {"refresh": "r-a", "access": "stale-a", "expires": 0, "account_id": "acct-a"},
        )
        sibling_row = store.upsert_credential(
            "openai",
            {
                "refresh": "r-b",
                "access": "good-b",
                "expires": int(time.time() * 1000) + 3_600_000,
                "account_id": "acct-b",
            },
        )

        async def refresh_always_fails(creds: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("token endpoint 503")

        monkeypatch.setattr(store, "_refresh_fn", lambda provider: refresh_always_fails)

        async def client_for(spec: ModelSpec) -> Any:
            return ScriptedClient([StreamEndEvent(stop_reason="stop")])

        def the_turn_is_on_row_a() -> Any:
            # The control needs an ACTIVE preflight pick, not an indefinite
            # warm-account claim from writing a tentative pointer alone.
            boundary = store.begin_account_request(session_id, _request())
            store.pin_session_credential("openai", session_id, turn_row.id)
            return boundary

        boundary = None
        try:
            boundary = the_turn_is_on_row_a()
            _ = [
                event
                async for event in stream_with_failover(
                    self._isolated(), store, None, client_for, session_id=session_id
                )
            ]
            assert not store.is_blocked(
                turn_row.id, "openai"
            ), "an isolated call blocked the credential the turn is transacting on"
            assert (
                store._sticky[("openai", session_id)] == turn_row.id
            ), "an isolated call repointed the session's sticky credential"

            # CONTROL, on the same store and the same failing refresh: an
            # ordinary request DOES both, so neither assertion above can be
            # passing because this fixture never reaches the path.
            store.end_account_request(session_id, boundary)
            boundary = the_turn_is_on_row_a()
            _ = [
                event
                async for event in stream_with_failover(
                    _request(), store, None, client_for, session_id=session_id
                )
            ]
            assert store.is_blocked(turn_row.id, "openai"), "the refresh failure blocked nothing"
            assert (
                store._sticky[("openai", session_id)] == sibling_row.id
            ), "stickiness did not move on an ordinary request"
        finally:
            store.end_account_request(session_id, boundary)
            store.close()

    async def test_the_auth_retry_leaves_the_sticky_pointer_and_block_list_byte_identical(
        self, tmp_path: Any
    ) -> None:
        """The sticky row is where the bug actually lived: the observed failures
        were sessions whose TURN had pinned the DEAD row (or nothing at all,
        with the hash pick landing on it), so every naming errand for them
        resolved the stale key while the turn rotated past it. The fix lets the
        errand retry on the sibling — and this pins that it does so by HIDING
        the rejected row from one resolve, not by blocking it or moving the
        pointer: a real ``AuthStore`` on a temp DB, byte-identical before and
        after. The ordinary-request control proves the fixture could have
        mutated both, so the assertions above cannot be vacuous.
        """
        store = AuthStore(db_path=tmp_path / "auth.db")
        session_id = "session-with-a-stale-row-first"
        dead = store.upsert_credential(
            "openai", {"key": "stale-key", "source": "login", "type": "api_key"}
        )
        good = store.upsert_credential(
            "openai", {"key": "live-key", "source": "login", "type": "api_key"}
        )
        # The turn is sticky on the stale row, exactly as the live sessions
        # were: the hash pick landed there and the turn's own rotation had not
        # fired from this errand's point of view.
        store._sticky[("openai", session_id)] = dead.id

        async def client_for(spec: ModelSpec) -> Any:
            def wrapper(
                request: ChatRequest, api_key: str | None, oauth_access: Any = None
            ) -> AsyncIterator[Any]:
                if api_key == "stale-key":
                    rejected = ProviderError(
                        401, "Authentication Fails, Your api key is invalid", auth_error=True
                    )
                    return ScriptedClient(rejected).stream(request, api_key)
                return ScriptedClient(
                    [StreamTextDelta(delta="<title>x</title>"), StreamEndEvent(stop_reason="stop")]
                ).stream(request, api_key)

            return _FnClient(wrapper)

        try:
            got = [
                event
                async for event in stream_with_failover(
                    self._isolated(), store, None, client_for, session_id=session_id
                )
            ]
            assert [e for e in got if isinstance(e, StreamTextDelta)], "no title came back"
            assert store._sticky == {
                ("openai", session_id): dead.id
            }, "the auth retry moved the session's sticky credential"
            assert not store.is_blocked(
                dead.id, "openai"
            ), "the auth retry blocked the rejected row"
            assert (
                store._active_demotions("openai") == set()
            ), "the auth retry demoted the rejected row"

            # CONTROL, same store and same 401: an ordinary request DOES block
            # the stale row and move stickiness to the sibling — which is why
            # the turn beside a failing errand stayed healthy all along.
            _ = [
                event
                async for event in stream_with_failover(
                    _request(), store, None, client_for, session_id=session_id
                )
            ]
            assert store.is_blocked(dead.id, "openai"), "the ordinary rotation blocked nothing"
            assert store._sticky[("openai", session_id)] == good.id
        finally:
            store.close()

    async def test_the_same_failure_on_an_ORDINARY_request_does_all_four(self) -> None:
        """The control. Without this, every assertion above could be passing
        because the fake never triggers those paths at all."""
        client = ScriptedClient(ProviderError(500, "boom", retryable=True))
        specs_seen: list[str] = []
        slept: list[float] = []

        async def spy_sleep(delay_ms: float, signal: Any = None) -> None:
            slept.append(delay_ms)

        async def client_for(spec: ModelSpec) -> Any:
            specs_seen.append(spec.model_id)
            return client

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = spy_sleep  # type: ignore[assignment]
        try:
            auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
            settings = {
                "retry": {"baseDelayMs": 1, "fallbackChains": {"default": ["anthropic/claude-x"]}}
            }
            state = FailoverRouteState()
            with pytest.raises(ProviderError):
                _ = [
                    event
                    async for event in stream_with_failover(
                        _request(), auth, settings, client_for, route_state=state
                    )
                ]
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]
        assert specs_seen == ["gpt-4o", "claude-x"], "the chain was not walked"
        assert slept, "no backoff was spent"
        assert client.calls > 1, "only one attempt was made"
        assert state.active is not None, "no route was pinned"


def _revoked() -> ProviderError:
    """The refusal a revoked-but-still-stored OAuth bearer earns."""
    return ProviderError(401, "invalid api key", auth_error=True)


class TestAnIsolatedErrandRepairsItsOwnAccountTheWayTheTurnDoes:
    """The residual PR #1032 left behind: its one auth re-resolve can only ask
    the store for a SIBLING, and a pool of one has no sibling to ask.

    A stored OAuth bearer can be fresh by the store's own reckoning and still be
    refused by the wire — the token was revoked or rotated out of band, so the
    row's ``expires`` says nothing about it. The TURN repairs that with its first
    rotation leg (``resolve_next_key``'s step (b): force-refresh the account it
    was on) and the conversation stays healthy; the errand could not, because
    its one sanctioned re-resolve only ever hid the rejected row and looked for
    someone else. On a single-account pool that made ``/title --refresh`` fail
    deterministically with "could not reach the model" on a session whose turns
    ran fine — the reported symptom.

    Every test here runs the REAL ``AuthStore`` cascade, because the leg under
    test is the store's own (the exclusion machinery and the refresh lease), and
    a fake's answer would say nothing about it.
    """

    #: Far enough out that no resolve would refresh the row on its own: the
    #: stored bearer is current by the store's reckoning, and only the WIRE can
    #: discover it was revoked.
    _FUTURE = int(time.time() * 1000) + 3_600_000

    @staticmethod
    def _isolated(provider: str = "openai", model_id: str = "gpt-4o") -> ChatRequest:
        return ChatRequest(model=ModelSpec(provider=provider, model_id=model_id), isolated=True)

    def _oauth_row(self, store: AuthStore, provider: str, access: str, label: str):
        return store.upsert_credential(
            provider,
            {
                "refresh": f"r-{label}",
                "access": access,
                "expires": self._FUTURE,
                "account_id": f"acct-{label}",
            },
        )

    def _refreshing_client(
        self, store: AuthStore, rejects: dict[str, ProviderError], wire: list[str | None]
    ) -> tuple[Any, list[str]]:
        """A client that answers ``rejects`` for named bearers and a title otherwise.

        The patched refresh function mints a NEW bearer for whatever row it is
        asked about, which is what a real token endpoint does — and what makes
        the repair visible on the wire rather than only in the store.
        """
        issued: list[str] = []

        async def refresh(creds: dict[str, Any]) -> dict[str, Any]:
            issued.append(str(creds.get("account_id")))
            return {
                **creds,
                "access": f"{creds.get('access')}-retokened",
                "expires": self._FUTURE,
            }

        store._refresh_fn = lambda provider: refresh  # type: ignore[method-assign]
        client_for = self._client(rejects, wire)
        return client_for, issued

    @staticmethod
    def _client(rejects: dict[str, ProviderError], wire: list[str | None]) -> Any:
        async def client_for(spec: ModelSpec) -> Any:
            def wrapper(
                request: ChatRequest, api_key: str | None, oauth_access: Any = None
            ) -> AsyncIterator[Any]:
                wire.append(api_key)
                if api_key in rejects:
                    return ScriptedClient(rejects[api_key]).stream(request, api_key)
                return ScriptedClient(
                    [StreamTextDelta(delta="<title>x</title>"), StreamEndEvent(stop_reason="stop")]
                ).stream(request, api_key)

            return _FnClient(wrapper)

        return client_for

    async def test_a_lone_row_the_wire_rejects_still_gets_its_title(self, tmp_path) -> None:
        store = AuthStore(db_path=tmp_path / "auth.db")
        session_id = "session-on-a-revoked-token"
        row = self._oauth_row(store, "openai", "revoked-a", "a")
        wire: list[str | None] = []
        client_for, issued = self._refreshing_client(store, {"revoked-a": _revoked()}, wire)

        try:
            # CONTROL FIRST: this is the turn the reporter says runs fine. It
            # spends the SAME two wire steps the errand is about to be asked
            # for — the stored bearer is presented and refused, the account is
            # force-refreshed, the new bearer is presented and answers. Run
            # before the errand because the repair persists the rotated token.
            _ = [
                event
                async for event in stream_with_failover(
                    _request(), store, None, client_for, session_id=session_id
                )
            ]
            assert wire == ["revoked-a", "revoked-a-retokened"], (
                "the turn did not repair its own revoked bearer, so this test "
                "proves nothing about a healthy session"
            )
            assert store._sticky[("openai", session_id)] == row.id, (
                "the turn's resolve writes stickiness — the state the errand's "
                "own call must leave exactly as it found it"
            )

            # Put the store back on the revoked bearer so the ERRAND meets the
            # situation the turn just repaired: the row is still fresh to the
            # store, and only the wire knows the token is dead. The sticky
            # pointer is dropped for the same reason — a pool of ONE has only
            # one pick, so clearing it lets the errand's own write (if it made
            # one) show up instead of being shadowed by the value the turn had
            # already put there.
            again = self._oauth_row(store, "openai", "revoked-a", "a")
            assert again.id == row.id, "the reset created a second row"
            store._sticky.clear()
            wire.clear()
            issued.clear()

            got = [
                event
                async for event in stream_with_failover(
                    self._isolated(), store, None, client_for, session_id=session_id
                )
            ]
            assert [e for e in got if isinstance(e, StreamTextDelta)], "no title came back"
            assert wire == ["revoked-a", "revoked-a-retokened"], (
                "the errand did not spend its one extra attempt on the same repair "
                "the turn makes: a forced refresh of the account it was on"
            )
            assert issued == ["acct-a"], "the repair did not come from a refresh"
            # The repair is the ACCOUNT's own bookkeeping (the rotated token is
            # persisted); nothing else moved. That is what makes the extra
            # attempt safe next to a live turn.
            repaired = store.get_credential(row.id)
            assert repaired is not None, "the row vanished under the repair"
            assert repaired.data["access"] == "revoked-a-retokened"
            assert store._sticky == {}, "the errand repointed the session's sticky credential"
            assert not store.is_blocked(row.id, "openai"), "the errand blocked the row"
            assert store._active_demotions("openai") == set(), "the errand demoted the row"
        finally:
            store.close()

    @pytest.mark.parametrize(
        ("status", "message"),
        [(429, "usage limit reached for this window"), (500, "overloaded")],
    )
    async def test_a_lone_throttled_account_is_never_force_refreshed(
        self, tmp_path, status: int, message: str
    ) -> None:
        """The skip that keeps a lone throttled/faulted account off the refresh leg.

        ``is_direct_credential_rotation_error`` is the rule the ordinary rotation
        applies too: a spent window or a provider-side fault is not the
        CREDENTIAL's problem, so a fresh bearer cannot fix it and the turn does
        not refresh there either. The errand's answer on that class is the
        sibling ask — and a pool of ONE has none to offer, so without the skip
        the errand would spend a token POST plus a second wire attempt on the
        very account the provider is refusing, with the whole suite staying
        green. That mutation is why this test exists: the refresh function here
        WOULD mint a working bearer, so removing the skip changes the wire.
        """
        store = AuthStore(db_path=tmp_path / "auth.db")
        row = self._oauth_row(store, "openai", "throttled-a", "a")
        wire: list[str | None] = []
        client_for, issued = self._refreshing_client(
            store, {"throttled-a": ProviderError(status, message, retryable=True)}, wire
        )
        slept: list[float] = []

        async def spy_sleep(delay_ms: float, signal: Any = None) -> None:
            slept.append(delay_ms)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = spy_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(ProviderError):
                _ = [
                    event
                    async for event in stream_with_failover(
                        self._isolated(), store, None, client_for, session_id="lone-account"
                    )
                ]
            assert wire == [
                "throttled-a"
            ], "a lone throttled account bought the errand a second wire attempt"
            assert (
                issued == []
            ), "the errand spent a token POST on the account the provider is refusing"
            assert slept == [], "an isolated errand took a backoff sleep"
            assert not store.is_blocked(row.id, "openai"), "the errand blocked the row"
        finally:
            failover_module._abortable_sleep = original
            store.close()

    async def test_a_refused_request_keeps_the_exactly_one_attempt_rule(self, tmp_path) -> None:
        """A 4xx the provider READ and refused is DETERMINISTIC in its bytes: the
        same request fails identically on every other account, so there is
        nothing to rotate to and nothing for an errand to ask. This is the test
        that fails if the recovery is ever widened past the class the turn
        itself rotates on."""
        store = AuthStore(db_path=tmp_path / "auth.db")
        session_id = "session-on-a-bad-request"
        row = self._oauth_row(store, "openai", "bad-request-a", "a")
        self._oauth_row(store, "openai", "healthy-b", "b")
        wire: list[str | None] = []
        client_for, issued = self._refreshing_client(
            store, {"bad-request-a": ProviderError(400, "unsupported field")}, wire
        )

        try:
            # The session is stuck on the account whose request is refused, so
            # the sibling is genuinely available and would serve a rotated
            # request — which is what makes the one-attempt assertion below
            # mean "the errand declined to rotate" rather than "there was
            # nothing to rotate to".
            store._sticky[("openai", session_id)] = row.id
            with pytest.raises(ProviderError):
                _ = [
                    event
                    async for event in stream_with_failover(
                        self._isolated(), store, None, client_for, session_id=session_id
                    )
                ]
            assert wire == [
                "bad-request-a"
            ], "a deterministic request defect bought the errand a second attempt"
            assert issued == [], "a request defect spent a token refresh"
            assert not store.is_blocked(row.id, "openai")
        finally:
            store.close()

    @pytest.mark.parametrize(
        ("status", "message"),
        [(429, "usage limit reached for this window"), (500, "overloaded")],
    )
    async def test_a_provider_side_fault_lets_the_errand_reach_a_sibling(
        self, tmp_path, status: int, message: str
    ) -> None:
        """The other half of issue #1814's class, and the reason the recovery is
        keyed on the TURN's rotation predicate rather than on auth alone.

        A session sticky to an account the provider is currently refusing — a
        spent weekly window (429) or a server-side fault (500) — keeps working:
        the turn rotates to a sibling and is served. The errand used to raise
        after ONE attempt, forever, because its gate admitted auth-shaped
        failures only. The account is not at fault, so the errand must reach the
        sibling without blocking it, without demoting it and without moving the
        session's sticky pointer — all three are routing decisions belonging to
        the turn, which is exactly what the ordinary control below does.
        """
        store = AuthStore(db_path=tmp_path / "auth.db")
        session_id = "session-on-a-throttled-account"
        throttled = self._oauth_row(store, "openai", "throttled-a", "a")
        self._oauth_row(store, "openai", "healthy-b", "b")
        wire: list[str | None] = []
        client_for, _issued = self._refreshing_client(
            store, {"throttled-a": ProviderError(status, message, retryable=True)}, wire
        )

        boundary = None
        try:
            store._sticky[("openai", session_id)] = throttled.id
            got = [
                event
                async for event in stream_with_failover(
                    self._isolated(), store, None, client_for, session_id=session_id
                )
            ]
            assert [e for e in got if isinstance(e, StreamTextDelta)], "no title came back"
            assert wire == ["throttled-a", "healthy-b"], "the errand did not reach the sibling"
            assert store._sticky == {
                ("openai", session_id): throttled.id
            }, "the errand moved the session's sticky credential"
            assert (
                store._active_demotions("openai") == set()
            ), "the errand demoted the throttled row"
            assert not store.is_blocked(
                throttled.id, "openai"
            ), "the errand blocked the row the turn is transacting on"

            # CONTROL: the turn beside it walks the same two bearers and DOES
            # take the routing decision — which is what keeps the session
            # healthy while the errand previously failed.
            wire.clear()
            # Force THIS turn's explicit pick; the old pointer alone is not
            # evidence of a successful cache lease.
            boundary = store.begin_account_request(session_id, _request())
            store.pin_session_credential("openai", session_id, throttled.id)
            _ = [
                event
                async for event in stream_with_failover(
                    _request(), store, None, client_for, session_id=session_id
                )
            ]
            assert wire[0] == "throttled-a" and "healthy-b" in wire, "the turn did not rotate"
            assert store._active_demotions("openai") or store._sticky != {
                ("openai", session_id): throttled.id
            }, "the turn took no routing decision, so the contrast proves nothing"
        finally:
            store.end_account_request(session_id, boundary)
            store.close()

    async def test_a_sibling_is_still_preferred_over_refreshing_the_rejected_row(
        self, tmp_path
    ) -> None:
        """The widening must not invert the order the errand's sibling leg exists
        for: a refreshed token on the row the provider just rejected is the
        candidate LEAST likely to work while a healthy sibling is sitting right
        there. On the real store the sibling answers and no refresh is spent."""
        store = AuthStore(db_path=tmp_path / "auth.db")
        session_id = "session-with-a-sibling"
        dead = self._oauth_row(store, "openai", "dead-a", "a")
        self._oauth_row(store, "openai", "good-b", "b")
        wire: list[str | None] = []
        client_for, issued = self._refreshing_client(store, {"dead-a": _revoked()}, wire)

        try:
            store._sticky[("openai", session_id)] = dead.id
            got = [
                event
                async for event in stream_with_failover(
                    self._isolated(), store, None, client_for, session_id=session_id
                )
            ]
            assert [e for e in got if isinstance(e, StreamTextDelta)], "no title came back"
            assert wire == ["dead-a", "good-b"], "the errand did not ask the healthy sibling"
            assert issued == [], "the errand refreshed the rejected row with a sibling available"
            assert not store.is_blocked(
                dead.id, "openai"
            ), "the errand blocked the row the turn is transacting on"
            assert store._sticky == {
                ("openai", session_id): dead.id
            }, "the errand moved the session's sticky credential"
        finally:
            store.close()


class TestProviderOutageWalksTheWholePool:
    """A provider-side fault must ask every account, and blame none of them.

    The reported incident: four Anthropic OAuth accounts, a 529
    ``overloaded_error`` storm, and a turn that died reporting the 529 after
    trying TWO of them. Two accounts with quota were never asked.
    """

    async def test_a_529_storm_tries_every_credential_in_the_pool(self) -> None:
        """The regression: rotation stopped at the ordinary-401 switch cap."""
        tried: list[str | None] = []

        def overloaded(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            tried.append(api_key)
            raise ProviderError(529, "overloaded_error: Overloaded", retryable=True)

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(overloaded)

        auth = FakeAuth({"openai": ["acct-a", "acct-b", "acct-c", "acct-d"]})
        settings = {"retry": {"baseDelayMs": 0, "maxRetries": 0, "fallbackChains": {}}}
        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(_request(), auth, settings, client_for):
                pass

        assert excinfo.value.status == 529
        assert set(tried) == {"acct-a", "acct-b", "acct-c", "acct-d"}, tried

    async def test_an_ordinary_401_still_stops_after_one_switch(self) -> None:
        """The cap is kept where it belongs: a rejected bearer is not a pool problem.

        Cycling every sibling on a 401 only delays the login prompt the user has
        to answer anyway, so widening rotation must not have widened this.
        """
        tried: list[str | None] = []

        def unauthorized(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            tried.append(api_key)
            raise ProviderError(401, "invalid bearer", retryable=False, auth_error=True)

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(unauthorized)

        auth = FakeAuth({"openai": ["acct-a", "acct-b", "acct-c", "acct-d"]})
        settings = {"retry": {"baseDelayMs": 0, "maxRetries": 0, "fallbackChains": {}}}
        with pytest.raises(ProviderError):
            async for _ in stream_with_failover(_request(), auth, settings, client_for):
                pass

        assert len(tried) < 4, f"a 401 walked the whole pool: {tried}"


class TestCredentialErrorSaysWhichProblemItIs:
    """ "No API key configured" must not be said to a user who is signed in."""

    async def test_a_rate_limited_oauth_account_is_not_reported_as_unconfigured(
        self, tmp_path: Any
    ) -> None:
        """The reported frame: `No API key configured for provider 'openai'`
        shown while an OAuth sign-in existed and was merely blocked."""
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")
        row = store.upsert_credential(
            "openai",
            {"type": "oauth", "access": "tok", "refresh": "r", "expires": None},
        )
        store.block_credential(row.id, "openai", block_ms=600_000)

        def unreachable(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            raise AssertionError("no request should be sent without a bearer")

        async def client_for(spec: ModelSpec) -> Any:
            # Built before the credential is resolved, so the guard belongs on
            # the STREAM rather than on construction.
            return _FnClient(unreachable)

        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(
                _request(), store, {"retry": {"enabled": True}}, client_for
            ):
                pass

        message = str(excinfo.value)
        assert "No API key configured" not in message, message
        assert "not usable right now" in message
        # A LIVE BLOCK is proven (the selector dropped the row on it), so the
        # message names a temporary block with its remaining time instead of the
        # three-way hedge: an unreadable row (R21) has no block to show, and that
        # hedge stays covered by the stale/unreadable cases of
        # ``TestEmptyPickNamesThePoolCauseTheSelectorProves``. The block's origin
        # (a rate limit or a failed refresh) is not recorded, so both are named.
        assert "temporarily blocked" in message
        assert "rate limit" in message
        assert "token refresh" in message
        assert "retry in ~9 min" in message or "retry in ~10 min" in message
        assert "OAuth sign-in" in message

    async def test_a_provider_with_no_credential_still_says_so(self, tmp_path: Any) -> None:
        """The original wording is correct when it is actually true."""
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")

        def unreachable(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            raise AssertionError("no request should be sent without a bearer")

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(unreachable)

        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(
                _request(), store, {"retry": {"enabled": True}}, client_for
            ):
                pass

        assert "No API key configured for provider 'openai'" in str(excinfo.value)


class TestEmptyPickNamesThePoolCauseTheSelectorProves:
    """The empty-selection sentence says WHY, from the selector's own verdicts.

    2026-11-23: all six Anthropic accounts had spent their weekly quota and the
    error still read "rate limited, a token refresh failed, or the stored
    credential could not be read", which sent the diagnosis toward a routing
    defect. ``AuthStore.quota_eligibility`` is built from the same gates the
    pick applies, so the message may only claim what it proves: exhaustion when
    EVERY row is out on quota (and then a reopening only when proven), a plain
    temporary block when none is spent, and an honest hedge when any row's
    evidence is missing or stale. These tests drive a REAL ``AuthStore`` over a
    temp auth DB and a temp usage cache, never a stub of the verdicts.
    """

    PROVIDER = "anthropic"
    MODEL = "claude-opus-5"

    def _pool(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch, emails: list[str]
    ) -> tuple[AuthStore, list[Any], Any]:
        """A store with one OAuth row per email, reading a temp usage cache."""
        from local_operator.providers.usage_cache import UsageCacheStore

        cache_path = tmp_path / "usage.db"
        store = AuthStore(db_path=tmp_path / "auth.db", usage_cache=UsageCacheStore(cache_path))
        rows = [
            store.upsert_credential(
                self.PROVIDER,
                {
                    "type": "oauth",
                    "access": f"synthetic-access-{i}",
                    "refresh": f"synthetic-refresh-{i}",
                    "expires": None,
                    "email": email,
                },
            )
            for i, email in enumerate(emails)
        ]
        return store, rows, cache_path

    def _report(
        self,
        store: AuthStore,
        cache_path: Any,
        row: Any,
        *,
        used: float,
        resets_in_ms: int | None,
        age_ms: int = 1_000,
    ) -> None:
        """Seed one row's usage the way the message-boundary preflight does."""
        from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
        from local_operator.providers.usage_cache import (
            UsageCacheStore,
            account_preflight_key,
        )

        now = store._now_ms()
        report = UsageReport(
            provider=self.PROVIDER,
            fetched_at=now - age_ms,
            identity=row.data["email"],
            limits=[
                UsageLimit(
                    id="synthetic:weekly",
                    label="Weekly",
                    window="7 day",
                    shared=True,
                    amount=UsageAmount(used_fraction=used),
                    resets_at_ms=None if resets_in_ms is None else now + resets_in_ms,
                )
            ],
        )
        cache = UsageCacheStore(cache_path)
        try:
            cache.set(
                account_preflight_key(store._storage_id(self.PROVIDER), row.data["email"]),
                self.PROVIDER,
                [report],
                expires_at_ms=now + 60_000,
            )
        finally:
            cache.close()

    def _message(self, store: Any, *, model_id: str | None = MODEL) -> tuple[ProviderError, str]:
        error = failover_module._no_credential_error(store, self.PROVIDER, model_id=model_id)
        return error, str(error)

    def _assert_unchanged_contract(self, error: ProviderError) -> None:
        """Message text only: the error's behaviour is the same in every shape."""
        assert error.kind == "quota"
        assert error.retryable is True
        assert error.request_sent is False
        assert error.retry_after_ms is None  # reset timing is prose, never a backoff
        assert getattr(error, failover_module.PREWIRE_REFUSAL_ATTR, False) is True

    def _assert_no_identity(self, message: str, rows: list[Any]) -> None:
        for row in rows:
            assert row.data["email"] not in message
            assert row.data["access"] not in message
            assert row.data["refresh"] not in message
        assert "@" not in message

    async def test_mixed_states_name_the_counts_and_the_soonest_proven_reopening(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """2 depleted + 1 blocked + 0 unknown: quota is spent on two, one is blocked."""
        store, rows, cache_path = self._pool(
            tmp_path,
            monkeypatch,
            ["a@example.test", "b@example.test", "c@example.test"],
        )
        self._report(store, cache_path, rows[0], used=1.0, resets_in_ms=48 * 60_000)
        self._report(store, cache_path, rows[1], used=1.0, resets_in_ms=3 * 3_600_000)
        store.block_credential(rows[2].id, self.PROVIDER, block_ms=30 * 60_000)

        error, message = self._message(store)

        assert "All 3 OAuth sign-in credentials" in message, message
        assert "usage quota is exhausted on 2 of 3" in message, message
        assert "the other 1 are temporarily blocked" in message, message
        # The soonest of the three proven reopenings (the 30 minute block).
        assert re.search(r"earliest reopening in ~(29|30) min\.", message), message
        # Not the hedge: nothing here is uncertain.
        assert "token refresh failed" not in message
        assert "could not be read" not in message
        self._assert_unchanged_contract(error)
        self._assert_no_identity(message, rows)

    async def test_an_unproven_reopening_is_not_given_a_time(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Spent usage with no stated reset: exhaustion is proven, a timestamp is not."""
        store, rows, cache_path = self._pool(
            tmp_path, monkeypatch, ["a@example.test", "b@example.test", "c@example.test"]
        )
        self._report(store, cache_path, rows[0], used=1.0, resets_in_ms=None)
        self._report(store, cache_path, rows[1], used=1.0, resets_in_ms=None)
        store.block_credential(rows[2].id, self.PROVIDER, block_ms=30 * 60_000)

        error, message = self._message(store)

        assert "usage quota is exhausted on 2 of 3" in message, message
        assert "when the quota reopens is not known" in message, message
        assert "earliest reopening" not in message
        assert not re.search(r"~\d+ min|\d+h", message), message
        self._assert_unchanged_contract(error)

    async def test_an_all_depleted_pool_says_the_pool_is_exhausted(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, rows, cache_path = self._pool(
            tmp_path, monkeypatch, ["a@example.test", "b@example.test"]
        )
        for row in rows:
            self._report(store, cache_path, row, used=1.0, resets_in_ms=48 * 60_000)

        error, message = self._message(store)

        assert "All 2 OAuth sign-in credentials" in message
        assert "their usage quota is exhausted" in message, message
        assert re.search(r"earliest reopening in ~(47|48) min\.", message), message
        self._assert_unchanged_contract(error)
        self._assert_no_identity(message, rows)

    async def test_a_pool_blocked_without_spent_usage_is_not_called_exhausted(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A live block alone (a rate limit OR a failed refresh) makes no quota claim."""
        store, rows, _cache = self._pool(
            tmp_path, monkeypatch, ["a@example.test", "b@example.test"]
        )
        for row in rows:
            store.block_credential(row.id, self.PROVIDER, block_ms=3_600_000)

        error, message = self._message(store)

        assert "temporarily blocked after a rate limit or a failed token refresh" in message
        assert re.search(r"retry in ~(59|60) min\)", message), message
        assert "exhaust" not in message
        self._assert_unchanged_contract(error)

    @pytest.mark.parametrize(
        "age_ms, resets_in_ms",
        [
            # Stale: older than the pick's freshness bound and with no stated reset,
            # which the selector reads as UNKNOWN, never as a limit.
            (45 * 60_000, None),
            # No report at all for this row.
            (None, None),
        ],
    )
    async def test_stale_or_missing_usage_data_is_never_called_exhaustion(
        self,
        tmp_path: Any,
        monkeypatch: pytest.MonkeyPatch,
        age_ms: int | None,
        resets_in_ms: int | None,
    ) -> None:
        """One spent row plus one whose evidence is unusable: the pick's empty
        answer may be a failed refresh, so the message hedges and counts."""
        store, rows, cache_path = self._pool(
            tmp_path, monkeypatch, ["a@example.test", "b@example.test"]
        )
        self._report(store, cache_path, rows[0], used=1.0, resets_in_ms=48 * 60_000)
        if age_ms is not None:
            self._report(
                store, cache_path, rows[1], used=1.0, resets_in_ms=resets_in_ms, age_ms=age_ms
            )
        assert store.quota_eligibility(self.PROVIDER, self.MODEL).all_quota_limited is False

        error, message = self._message(store)

        # The original hedge survives verbatim, and says it cannot name a cause.
        assert "not usable right now (rate limited, a token refresh failed" in message
        assert "could not be read" in message
        assert "Spent quota is not established" in message, message
        assert "1 of 2 are out of quota or temporarily blocked" in message, message
        assert "exhausted" not in message
        assert "earliest reopening" not in message
        self._assert_unchanged_contract(error)
        self._assert_no_identity(message, rows)

    async def test_a_store_that_cannot_answer_keeps_the_original_hedge(self, tmp_path: Any) -> None:
        """No ``quota_eligibility``, a raising one, or one answering with anything
        at all: no cause is claimed and the sentence is the pre-existing one."""
        real = AuthStore(db_path=tmp_path / "auth.db")
        row = real.upsert_credential(
            self.PROVIDER, {"type": "oauth", "access": "t", "refresh": "r", "expires": None}
        )

        class _Lister:
            def list_credentials(self, provider: str) -> list[Any]:
                return [row]

        class _Raises(_Lister):
            def quota_eligibility(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("cache unreadable")

        class _AnswersAnything(_Lister):
            def quota_eligibility(self, *args: Any, **kwargs: Any) -> Any:
                return SimpleNamespace(all_quota_limited=True, rows=[], retry_after_ms=60_000)

        for store in (_Lister(), _Raises(), _AnswersAnything()):
            error, message = self._message(store)
            assert message.endswith("sign in again to replace them."), message
            assert "exhaust" not in message
            self._assert_unchanged_contract(error)

        # No model named (an older caller): the eligibility read is skipped.
        error, message = self._message(real, model_id=None)
        assert message.endswith("sign in again to replace them."), message

    async def test_recovery_returns_the_pick_and_the_message_to_the_ordinary_path(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every row spent with a reopening seconds away, then the verdict clears."""
        store, rows, cache_path = self._pool(
            tmp_path, monkeypatch, ["a@example.test", "b@example.test"]
        )
        for row in rows:
            self._report(store, cache_path, row, used=1.0, resets_in_ms=30_000)

        assert await store.get_oauth_access(self.PROVIDER, "s0", model_id=self.MODEL) is None
        error, message = self._message(store)
        assert "their usage quota is exhausted" in message, message
        assert "earliest reopening in under a minute" in message, message
        self._assert_unchanged_contract(error)

        # The window rolls over: fresh evidence says there is room again.
        for row in rows:
            self._report(store, cache_path, row, used=0.1, resets_in_ms=7 * 24 * 3_600_000)

        assert store.quota_eligibility(self.PROVIDER, self.MODEL).all_quota_limited is False
        recovered = await store.get_oauth_access(self.PROVIDER, "s0", model_id=self.MODEL)
        assert recovered is not None, "the pick must serve again once the verdict clears"
        # And the exhaustion sentence is no longer reachable from this state.
        _, after = self._message(store)
        assert "exhausted" not in after, after

    async def test_the_real_request_path_names_spent_quota(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Through ``stream_with_failover``: the raised error carries the cause."""
        store, rows, cache_path = self._pool(
            tmp_path, monkeypatch, ["a@example.test", "b@example.test"]
        )
        for row in rows:
            self._report(store, cache_path, row, used=1.0, resets_in_ms=48 * 60_000)

        def never_reached(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            raise AssertionError("no bearer should resolve for a spent pool")

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(never_reached)

        monkeypatch.setattr(failover_module, "_abortable_sleep", no_sleep)
        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(
                _request(self.PROVIDER, self.MODEL),
                store,
                {"retry": {"enabled": True, "baseDelayMs": 1}},
                client_for,
                session_id="s0",
            ):
                pass

        error = excinfo.value
        message = error.message
        assert "their usage quota is exhausted" in message, message
        assert re.search(r"earliest reopening in ~(47|48) min\.", message), message
        assert error.kind == "quota"
        assert error.retryable is True
        assert error.request_sent is False
        self._assert_no_identity(message, rows)
        self._assert_no_identity(str(error), rows)

    async def test_no_credential_at_all_is_still_not_configured(self, tmp_path: Any) -> None:
        """The eligibility read is never consulted for a provider with no rows."""
        store = AuthStore(db_path=tmp_path / "auth.db")

        error, message = self._message(store)

        assert message == f"No API key configured for provider '{self.PROVIDER}'"
        assert error.retryable is False
        assert "exhaust" not in message


async def _clean_stream() -> AsyncIterator[Any]:
    """A stream that completes without events: the attempt SUCCEEDED."""
    return
    yield


class TestAnOverloadedProviderIsNotFloodedWhileRotating:
    """Widening rotation must not multiply the load aimed at the outage.

    Round 1 review (R2): the same-credential transport budget is spent once per
    ACCOUNT, so the default `maxRetries: 10` became 10 x pool size requests sent
    to a provider that had just answered "overloaded" -- measured at 44 requests
    over ~190s for a four-account pool, against 22/~100s before the widening.
    """

    async def test_a_529_storm_is_bounded_per_account(self, tmp_path: Any) -> None:
        sent: list[str | None] = []
        slept: list[int] = []

        def overloaded(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            sent.append(api_key)
            raise ProviderError(529, "overloaded_error: Overloaded", retryable=True)

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            slept.append(delay_ms)

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(overloaded)

        # A REAL store: the cap only applies when the pool is enumerable and has
        # more than one member, which is the condition it is justified by.
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")
        for i in range(1, 5):
            store.upsert_credential(
                "openai",
                {
                    "type": "oauth",
                    "access": f"k{i}",
                    "refresh": "r",
                    "expires": None,
                    "email": f"a{i}@example.com",
                },
            )

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            # The DEFAULT budget, which is the configuration that misbehaved.
            with pytest.raises(ProviderError):
                async for _ in stream_with_failover(
                    _request(), store, {"retry": {"enabled": True}}, client_for
                ):
                    pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        # Every account is still tried -- the pool walk is the point.
        assert set(sent) == {"k1", "k2", "k3", "k4"}, sent
        # Each is asked a bounded number of times, not `maxRetries` times, and
        # the TURN total is bounded too -- that is the quantity the provider
        # actually receives.
        for key in ("k1", "k2", "k3", "k4"):
            assert sent.count(key) <= 4, (key, sent)
        assert len(sent) <= 12, sent

    async def test_a_timeout_storm_is_bounded_too(self, tmp_path: Any) -> None:
        """R10: the cap was installed only on the `except ProviderError` arm.

        Raw transport failures take the `except Exception` arm -- no client in
        `clients.py` catches httpx, and `_guarded_chunks` deliberately raises
        `ReadTimeout` on a stall -- which kept its own uncapped budget. That is
        the failure kind a provider degradation most often produces, so the
        bound was missing exactly where it was needed: 44 requests/~196s
        measured, twice the pre-change behaviour.
        """
        import httpx

        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")
        for i in range(4):
            store.upsert_credential(
                "openai",
                {
                    "type": "oauth",
                    "access": f"k{i}",
                    "refresh": "r",
                    "expires": None,
                    "email": f"a{i}@example.com",
                },
            )
        sent: list[str | None] = []

        def stalled(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            sent.append(api_key)
            raise httpx.ReadTimeout("stream stalled")

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(stalled)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(ProviderError):
                async for _ in stream_with_failover(
                    _request(), store, {"retry": {"enabled": True}}, client_for
                ):
                    pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert len(sent) <= 12, f"a timeout storm sent {len(sent)} requests"

    async def test_a_lone_credential_keeps_the_budget_the_user_configured(
        self, tmp_path: Any
    ) -> None:
        """R11: the cap is justified by pool MULTIPLICATION, so it must not bite
        where there is no pool. With one credential the earlier form failed a
        500 blip that cleared on attempt 4 -- a regression against `main` for
        the users least able to absorb one.
        """
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")
        store.upsert_credential(
            "openai",
            {"type": "oauth", "access": "only", "refresh": "r", "expires": None},
        )
        attempts = [0]

        def blip_then_recover(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            attempts[0] += 1
            if attempts[0] < 4:
                raise ProviderError(500, "blip", retryable=True)
            return _clean_stream()

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(blip_then_recover)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request(), store, {"retry": {"enabled": True}}, client_for
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        # The 4th attempt has to be REACHED; a cap of 2 would have stopped at 3.
        assert attempts[0] == 4, attempts[0]


class TestTheRetryCapAsksWhatRotationWouldAnswer:
    """R16: the cap is justified by a sibling the turn can ACTUALLY rotate onto.

    Counting raw credential rows claimed a pool in two configurations where
    rotation reaches nothing, and the cap then removed retries with nowhere to
    spend them -- R11's symptom through a different door.
    """

    @staticmethod
    def _blip_client(attempts: list[int]) -> Any:
        def blip_then_recover(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            attempts[0] += 1
            if attempts[0] < 4:
                raise ProviderError(500, "blip", retryable=True)
            return _clean_stream()

        return blip_then_recover

    async def _recovers(self, store: Any) -> int:
        attempts = [0]
        client = self._blip_client(attempts)

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(client)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request(), store, {"retry": {"enabled": True}}, client_for, session_id="s"
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]
        return attempts[0]

    async def test_a_blocked_sibling_is_not_a_pool(self, tmp_path: Any) -> None:
        """This PR's own headline shape: several accounts spent during a
        degradation, one healthy. The survivor must keep its full budget."""
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")
        rows = [
            store.upsert_credential(
                "openai",
                {
                    "type": "oauth",
                    "access": f"k{i}",
                    "refresh": "r",
                    "expires": None,
                    "email": f"a{i}@example.com",
                },
            )
            for i in range(4)
        ]
        for row in rows[1:]:
            store.block_credential(row.id, "openai", block_ms=600_000)

        assert await self._recovers(store) == 4

    async def test_a_different_credential_type_is_not_a_sibling(self, tmp_path: Any) -> None:
        """`rotate_sibling` only walks rows of the SAME credential_type, so an
        OAuth sign-in beside a pasted API key is two rows and zero rotation."""
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")
        store.upsert_credential(
            "openai", {"type": "oauth", "access": "o1", "refresh": "r", "expires": None}
        )
        store.upsert_credential("openai", {"type": "api_key", "key": "sk-1", "source": "login"})

        assert await self._recovers(store) == 4


class TestTheCapEngagesOnObservedRotation:
    """Direct coverage for `_request_has_rotated`.

    Five rounds of review each found the previous PREDICTION of "is there a
    sibling?" drifting from what the cascade actually does -- rows, then
    unblocked rows, then same-type rows, then rows behind an override, then
    rows split across cascade tiers. Each drift cost a real user retries.

    The question is now answered by observation: `attempted_keys` is the set of
    distinct bearers `resolve_next_key` has already returned, so the cap
    engages exactly when a second one exists and cannot be wrong about a
    configuration it never enumerates. These tests pin that contract.
    """

    def test_no_bearer_yet_is_not_a_pool(self) -> None:
        assert not _request_has_rotated(AuthRetryKeyState())

    def test_one_bearer_is_not_a_pool(self) -> None:
        """A lone credential, an override bearer, or a pool whose siblings are
        all spent: whatever the table says, ONE bearer cannot multiply."""
        state = AuthRetryKeyState(attempted_keys={"only"})
        assert not _request_has_rotated(state)

    def test_a_second_distinct_bearer_is_a_pool(self) -> None:
        state = AuthRetryKeyState(attempted_keys={"k1", "k2"})
        assert _request_has_rotated(state)


class TestAnOverrideBearerKeepsItsBudget:
    """End to end through the cascade tier no failover test previously used.

    R20 was invisible because every failover test resolves through the stored
    credential tiers. A user who pasted API keys and then pointed at a gateway
    (`--api-key`) or exported `ANTHROPIC_API_KEY` got 3 requests where `main`
    gave 11 -- the cap firing on a bearer with nothing to rotate to.
    """

    async def test_a_runtime_override_is_not_capped_by_the_rows_beside_it(
        self, tmp_path: Any
    ) -> None:
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")
        for i in range(2):
            store.upsert_credential(
                "openai", {"type": "api_key", "key": f"sk-{i}", "source": "login"}
            )
        store.set_runtime_api_key("openai", "gateway-key")

        sent: list[str | None] = []

        def overloaded(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            sent.append(api_key)
            raise ProviderError(529, "overloaded_error: Overloaded", retryable=True)

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(overloaded)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(ProviderError):
                async for _ in stream_with_failover(
                    _request(),
                    store,
                    {"retry": {"enabled": True, "maxRetries": 10, "baseDelayMs": 0}},
                    client_for,
                ):
                    pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        # The override served every attempt: there is no sibling to rotate to,
        # so it is never starved by a pool that does not exist. It gets the
        # pre-rotation allowance and then, once rotation reports exhaustion, the
        # configured budget again -- well beyond the 3 requests the earlier
        # table-counting versions allowed it.
        assert set(sent) == {"gateway-key"}, sent
        assert len(sent) >= 8, len(sent)


class TestTheTurnWideCeiling:
    """The per-credential cap bounds each account; this bounds their PRODUCT.

    Widening rotation to walk the whole pool multiplied the load by the pool
    size at exactly the moment the provider was asking for less. The quantity
    that reaches the provider is the total, so that is what is bounded.
    """

    async def test_a_storm_never_exceeds_the_turn_ceiling(self, tmp_path: Any) -> None:
        from local_operator.providers.auth_store import AuthStore
        from local_operator.providers.failover import MAX_SERVER_FAULT_REQUESTS_PER_TURN

        store = AuthStore(db_path=tmp_path / "auth.db")
        for i in range(6):  # a pool larger than the ceiling would allow per-account
            store.upsert_credential(
                "openai",
                {
                    "type": "oauth",
                    "access": f"k{i}",
                    "refresh": "r",
                    "expires": None,
                    "email": f"a{i}@example.com",
                },
            )
        sent: list[str | None] = []

        def overloaded(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            sent.append(api_key)
            raise ProviderError(529, "overloaded_error: Overloaded", retryable=True)

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(overloaded)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(ProviderError):
                async for _ in stream_with_failover(
                    _request(), store, {"retry": {"enabled": True, "maxRetries": 10}}, client_for
                ):
                    pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert len(sent) <= MAX_SERVER_FAULT_REQUESTS_PER_TURN + 1, len(sent)
        # And it still rotated rather than hammering one account.
        assert len(set(sent)) > 1, sent

    async def test_api_key_rows_split_across_cascade_tiers_keep_their_budget(
        self, tmp_path: Any
    ) -> None:
        """R22: `api_key` rows live in cascade tier 4 (`source == "login"`) and
        tier 6, and a tier-4 row always wins -- so two rows of the same type can
        still yield exactly one reachable bearer. Predicting this from the table
        is what the observation model removes the need to do."""
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")
        store.upsert_credential(
            "openai", {"type": "api_key", "key": "login-key", "source": "login"}
        )
        store.upsert_credential("openai", {"type": "api_key", "key": "migrated-key"})

        attempts = [0]

        def blip_then_recover(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            attempts[0] += 1
            if attempts[0] < 6:
                raise ProviderError(500, "blip", retryable=True)
            return _clean_stream()

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(blip_then_recover)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request(),
                store,
                {"retry": {"enabled": True, "maxRetries": 10}},
                client_for,
                session_id="s",
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        # Reached attempt 6 rather than being capped at 3.
        assert attempts[0] == 6, attempts[0]


class TestTheCeilingIsPerProviderNotPerTurn:
    """R23: a chain stops being a chain if the primary spends its allowance.

    The server-fault ceiling was counted across the whole turn, so a primary
    outage consumed all of it and every fallback target got ONE attempt with no
    retries -- a fallback that would have succeeded on its second try never got
    one. Each target is a different service having a different day.
    """

    async def test_a_fallback_gets_a_real_budget_after_a_primary_storm(self, tmp_path: Any) -> None:
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / "auth.db")
        for i in range(4):  # enough accounts to exhaust the primary's ceiling
            store.upsert_credential(
                "openai",
                {
                    "type": "oauth",
                    "access": f"k{i}",
                    "refresh": "r",
                    "expires": None,
                    "email": f"a{i}@example.com",
                },
            )
        store.upsert_credential(
            "anthropic",
            {"type": "oauth", "access": "fallback", "refresh": "r", "expires": None},
        )

        per_provider: dict[str, int] = {}

        def overloaded_then_fallback_recovers(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            provider = request.model.provider
            per_provider[provider] = per_provider.get(provider, 0) + 1
            # The fallback succeeds on its SECOND attempt -- it must be given one.
            if provider == "anthropic" and per_provider[provider] >= 2:
                return _clean_stream()
            raise ProviderError(529, "overloaded_error: Overloaded", retryable=True)

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(overloaded_then_fallback_recovers)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request(),
                store,
                {
                    "retry": {
                        "enabled": True,
                        "fallbackChains": {"default": ["anthropic/claude-opus-5"]},
                    }
                },
                client_for,
                session_id="s",
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert per_provider.get("anthropic", 0) >= 2, per_provider


class TestARestoredBudgetIsTheConfiguredOne:
    """R24: the restore-once path must express the budget the user asked for.

    Zeroing the counter but re-entering the predicate as "not yet rotated"
    re-capped the restored pass at the first-bearer allowance: a lone credential
    got the same 8 requests whatever `maxRetries` said -- short of a configured
    10, and double a configured 2. Wrong in both directions, which is the tell
    that the mechanism was not saying what it meant.
    """

    @staticmethod
    async def _requests_for(store: Any, max_retries: int) -> int:
        attempts = [0]

        def always_500(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            attempts[0] += 1
            raise ProviderError(500, "blip", retryable=True)

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(always_500)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(ProviderError):
                async for _ in stream_with_failover(
                    _request(),
                    store,
                    {"retry": {"enabled": True, "maxRetries": max_retries}},
                    client_for,
                    session_id="s",
                ):
                    pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]
        return attempts[0]

    @pytest.mark.parametrize("max_retries", list(range(0, 12)))
    async def test_a_lone_credential_spends_exactly_its_configured_budget(
        self, tmp_path: Any, max_retries: int
    ) -> None:
        """`max_retries + 1` requests -- the same total as before this change.

        The restore-once path hands back the REMAINDER of the user's budget; it
        neither zeroes the counter nor reopens the budget. An earlier form let
        the token-change reset zero it first, so a lone credential spent
        `2 x (max_retries + 1)` requests -- twice what was asked for, inside a
        change whose whole purpose is to stop hammering a provider that is
        already failing.

        Swept across EVERY value rather than a sample. The first version of
        this test checked 0/1/3/5/10 and stepped straight over the only setting
        that was wrong: at `maxRetries: 4` the pre-rotation allowance lands
        exactly ON the budget, and an exclusive `<` comparison skipped the
        restore and cost the user their last request. A sampled sweep is how a
        boundary bug survives a test written to catch boundary bugs.
        """
        from local_operator.providers.auth_store import AuthStore

        store = AuthStore(db_path=tmp_path / f"auth-{max_retries}.db")
        store.upsert_credential(
            "openai",
            {"type": "oauth", "access": "only", "refresh": "r", "expires": None},
        )

        assert await self._requests_for(store, max_retries) == max_retries + 1


class TestRotationPermutations:
    """The credential shapes users actually hold, each driven END TO END
    through ``stream_with_failover`` on a real ``AuthStore``.

    Rotation policy and cascade tiers each had unit coverage, but the
    incident that motivated this class was a composition failure: every
    session died reporting four credentials unusable while three still held
    quota. So each permutation here asserts the thing a user cares about —
    after the failure, SOMEBODY serves — not the mechanism that got there.
    """

    @staticmethod
    def _no_sleep():
        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        return no_sleep

    async def test_oauth_429_rotates_to_the_sibling_account(self, tmp_path: Any) -> None:
        """OAuth → OAuth inside one provider: the first account's 429 blocks it
        for the advertised reset and the sibling serves the SAME request."""
        store = AuthStore(db_path=tmp_path / "auth.db")
        store.upsert_credential(
            "anthropic",
            # Distinct emails: OAuth rows without an identity field dedupe to
            # one per-provider row (see `_identity_key_for`), silently turning
            # a two-account pool into a single account.
            {
                "type": "oauth",
                "access": "acct-a",
                "refresh": "r",
                "expires": None,
                "email": "a@example.com",
            },
        )
        store.upsert_credential(
            "anthropic",
            {
                "type": "oauth",
                "access": "acct-b",
                "refresh": "r",
                "expires": None,
                "email": "b@example.com",
            },
        )
        served: list[str | None] = []

        def first_account_exhausted(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            if api_key == "acct-a":
                raise ProviderError(
                    429, "quota reset pending", retryable=True, retry_after_ms=3 * 3_600_000
                )
            served.append(api_key)
            return _clean_stream()

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(first_account_exhausted)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = self._no_sleep()  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request("anthropic", "claude-opus-5"),
                store,
                {"retry": {"enabled": True}},
                client_for,
                session_id="s0",
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert served == ["acct-b"]
        rows = {r.data["access"]: r for r in store.list_credentials("anthropic")}
        # usageAwareFallback is OFF here: no preflight probe exists to upgrade
        # a family block to an account-wide one on this path, so rotation keeps
        # the pre-existing account-wide semantics.
        assert store.is_blocked(rows["acct-a"].id, "anthropic")
        assert not store.is_blocked(rows["acct-b"].id, "anthropic")

    async def test_usage_aware_rotation_scopes_the_429_block_to_the_family(
        self, tmp_path: Any
    ) -> None:
        """With usage-aware routing on, a usage-limit 429 blocks the family.

        The opt-in counterpart of the previous test: the preflight's usage
        probe can upgrade a family block to an account-wide one the moment a
        shared window is the binding limit, so rotation may scope the block
        to the family the request ran on — the account stays in rotation for
        every other family."""
        store = AuthStore(db_path=tmp_path / "auth.db")
        store.upsert_credential(
            "anthropic",
            {
                "type": "oauth",
                "access": "acct-a",
                "refresh": "r",
                "expires": None,
                "email": "a@example.com",
            },
        )
        store.upsert_credential(
            "anthropic",
            {
                "type": "oauth",
                "access": "acct-b",
                "refresh": "r",
                "expires": None,
                "email": "b@example.com",
            },
        )
        served: list[str | None] = []

        def first_account_exhausted(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            if api_key == "acct-a":
                raise ProviderError(
                    429, "quota reset pending", retryable=True, retry_after_ms=3 * 3_600_000
                )
            served.append(api_key)
            return _clean_stream()

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(first_account_exhausted)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = self._no_sleep()  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request("anthropic", "claude-opus-5"),
                store,
                {"retry": {"enabled": True, "usageAwareFallback": True}},
                client_for,
                session_id="s0",
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert served == ["acct-b"]
        rows = {r.data["access"]: r for r in store.list_credentials("anthropic")}
        # Scoped to the family the request ran on: opus is blocked, fable
        # still resolves the row, and no account-wide block was written.
        assert store.is_blocked_for_model(rows["acct-a"].id, "anthropic", "claude-opus-5")
        assert not store.is_blocked_for_model(rows["acct-a"].id, "anthropic", "claude-fable-5")
        assert not store.is_blocked(rows["acct-a"].id, "anthropic")

    async def test_a_429d_oauth_row_falls_through_to_an_api_key_row(self, tmp_path: Any) -> None:
        """OAuth → API key inside one provider. ``rotate_sibling`` only counts
        same-type siblings, so the cross-type hop happens in the cascade: the
        blocked OAuth tier empties and tier 6 hands over the stored key. This
        is the whole request surviving that hop, not the tier unit test."""
        store = AuthStore(db_path=tmp_path / "auth.db")
        store.upsert_credential(
            "anthropic",
            {"type": "oauth", "access": "oauth-token", "refresh": "r", "expires": None},
        )
        store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-stored"})
        served: list[str | None] = []

        def oauth_exhausted(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            if api_key == "oauth-token":
                raise ProviderError(
                    429, "quota reset pending", retryable=True, retry_after_ms=3 * 3_600_000
                )
            served.append(api_key)
            return _clean_stream()

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(oauth_exhausted)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = self._no_sleep()  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request("anthropic", "claude-opus-5"),
                store,
                {"retry": {"enabled": True}},
                client_for,
                session_id="s0",
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert served == ["sk-stored"]

    async def test_a_multi_key_pool_walks_every_key_until_one_serves(self, tmp_path: Any) -> None:
        """API key → API key → API key: the token-plan shape (several pasted
        keys under one provider). Two keys 429; the third serves."""
        store = AuthStore(db_path=tmp_path / "auth.db")
        for i in range(3):
            store.upsert_credential(
                "alibaba-token-plan", {"type": "api_key", "key": f"plan-key-{i}"}
            )
        served: list[str | None] = []
        rejected: list[str | None] = []

        def two_exhausted(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            # Order-independent on purpose: which key the walk meets first is a
            # session-hash accident, so the first two DISTINCT keys are the
            # exhausted ones and whichever remains serves.
            if len(rejected) < 2:
                rejected.append(api_key)
                raise ProviderError(
                    429, "quota reset pending", retryable=True, retry_after_ms=3 * 3_600_000
                )
            served.append(api_key)
            return _clean_stream()

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(two_exhausted)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = self._no_sleep()  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request("alibaba-token-plan", "qwen3-max"),
                store,
                {"retry": {"enabled": True}},
                client_for,
                session_id="s0",
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert len(rejected) == 2 and len(set(rejected)) == 2
        assert len(served) == 1
        assert {*rejected, *served} == {"plan-key-0", "plan-key-1", "plan-key-2"}

    async def test_cross_provider_fallback_resolves_an_api_key_provider(
        self, tmp_path: Any
    ) -> None:
        """OAuth primary exhausted → chain hops providers → the fallback's
        LOGIN API key resolves through the real cascade and serves."""
        store = AuthStore(db_path=tmp_path / "auth.db")
        store.upsert_credential(
            "anthropic",
            {"type": "oauth", "access": "acct-a", "refresh": "r", "expires": None},
        )
        store.upsert_credential(
            "openai", {"type": "api_key", "key": "sk-openai", "source": "login"}
        )
        served: list[tuple[str, str | None]] = []

        def primary_exhausted(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            if request.model.provider == "anthropic":
                raise ProviderError(
                    429, "quota reset pending", retryable=True, retry_after_ms=3 * 3_600_000
                )
            served.append((request.model.provider, api_key))
            return _clean_stream()

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(primary_exhausted)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = self._no_sleep()  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request("anthropic", "claude-opus-5"),
                store,
                {
                    "retry": {
                        "enabled": True,
                        "fallbackChains": {"default": ["openai/gpt-5.4"]},
                    }
                },
                client_for,
                session_id="s0",
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert served == [("openai", "sk-openai")]


class TestTheLoopBackSweep:
    """An exhausted walk gets ONE more look at the waterfall before the verdict.

    "Every target failed once" is stale evidence by the time the walk ends:
    blocks written by other processes expire, short throttles clear, and
    targets the route-state pin trimmed off were never asked at all. The sweep
    is bounded (one revisit per call) and discriminating (never-walked targets,
    short-throttle quota failures, and blocked-not-absent credential pools —
    never server faults, whose budgets were already spent in place).
    """

    async def test_the_sweep_revisits_targets_the_route_pin_excluded(self) -> None:
        """The 'sample upwards' case: pinned to the last fallback, which dies —
        the sweep walks back up and the recovered primary serves the turn."""
        served: list[str] = []
        sleeps: list[int] = []

        def fallback_dead_primary_alive(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            if request.model.provider == "openai":
                raise ProviderError(400, "schema rejected", retryable=False, kind="request")
            served.append(request.model.provider)
            return _clean_stream()

        async def record_sleep(delay_ms: int, signal: Any) -> None:
            sleeps.append(delay_ms)

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(fallback_dead_primary_alive)

        route_state = FailoverRouteState()
        fallback = FallbackTarget("openai/gpt-5.4")
        await route_state.activate(fallback, "provider failure", cooldown_ms=600_000)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = record_sleep  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request("anthropic", "claude-opus-5"),
                FakeAuth({"anthropic": ["acct"], "openai": ["sk"]}),
                {
                    "retry": {
                        "enabled": True,
                        "baseDelayMs": 1,
                        "fallbackChains": {"default": ["openai/gpt-5.4"]},
                    }
                },
                client_for,
                session_id="s0",
                route_state=route_state,
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        # The pinned walk asked only openai; the sweep asked the primary.
        assert served == ["anthropic"]

    async def test_a_short_throttle_is_swept_once_and_can_serve(self) -> None:
        """A bearer with no store row (env-var shaped) 429s through its budget;
        the sweep waits the advertised delay and the SAME bearer serves."""
        attempts: list[str | None] = []
        sleeps: list[int] = []

        class EnvAuth:
            """get_api_key-only store: one bearer, nothing to block."""

            async def get_api_key(
                self, provider: str, session_id: str | None = None, **kwargs: Any
            ) -> str | None:
                return "env-key"

            def rotate_sibling(
                self,
                provider: str,
                session_id: str | None,
                error: Any,
                api_key: str | None = None,
                *,
                model_id: str = "",
            ) -> bool:
                return False

        def throttled_then_clear(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            attempts.append(api_key)
            if len(attempts) < 4:
                raise ProviderError(429, "brief throttle", retryable=True, retry_after_ms=5)
            return _clean_stream()

        async def record_sleep(delay_ms: int, signal: Any) -> None:
            sleeps.append(delay_ms)

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(throttled_then_clear)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = record_sleep  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request(),
                EnvAuth(),
                {"retry": {"enabled": True, "baseDelayMs": 1, "fallbackChains": {}}},
                client_for,
                session_id="s0",
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        # Three in-place attempts (initial + the short-throttle pair), then the
        # sweep's fourth after sleeping the advertised 5 ms.
        assert attempts == ["env-key"] * 4
        assert sleeps[-1] == 5

    async def test_the_sweep_runs_at_most_once(self) -> None:
        """A throttle that never clears gets exactly one revisit — the sweep
        must not turn the walk into a spin."""
        attempts: list[str | None] = []

        class EnvAuth:
            async def get_api_key(
                self, provider: str, session_id: str | None = None, **kwargs: Any
            ) -> str | None:
                return "env-key"

            def rotate_sibling(
                self,
                provider: str,
                session_id: str | None,
                error: Any,
                api_key: str | None = None,
                *,
                model_id: str = "",
            ) -> bool:
                return False

        def always_throttled(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            attempts.append(api_key)
            raise ProviderError(429, "brief throttle", retryable=True, retry_after_ms=5)

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(always_throttled)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(ProviderError) as excinfo:
                async for _ in stream_with_failover(
                    _request(),
                    EnvAuth(),
                    {"retry": {"enabled": True, "baseDelayMs": 1, "fallbackChains": {}}},
                    client_for,
                    session_id="s0",
                ):
                    pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert excinfo.value.status == 429
        # Three attempts per walk, exactly two walks.
        assert attempts == ["env-key"] * 6

    async def test_a_block_expiring_mid_walk_is_caught_by_the_sweep(
        self, tmp_path: Any, monkeypatch: Any
    ) -> None:
        """The incident, inverted: every credential blocked at resolve time is
        a RETRYABLE verdict, so the sweep re-resolves — and a block that
        expired while the walk was busy failing puts the account back in
        service instead of the turn dying on stale evidence."""
        clock = {"now": 1_000_000}
        monkeypatch.setattr(AuthStore, "_now_ms", staticmethod(lambda: clock["now"]))
        store = AuthStore(db_path=tmp_path / "auth.db")
        row = store.upsert_credential(
            "anthropic",
            {"type": "oauth", "access": "acct-a", "refresh": "r", "expires": None},
        )
        store.block_credential(row.id, "anthropic", block_ms=2_000)
        served: list[str | None] = []

        def serves(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            served.append(api_key)
            return _clean_stream()

        async def sleep_advances_clock(delay_ms: int, signal: Any) -> None:
            clock["now"] += 5_000

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(serves)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = sleep_advances_clock  # type: ignore[assignment]
        try:
            async for _ in stream_with_failover(
                _request("anthropic", "claude-opus-5"),
                store,
                {"retry": {"enabled": True, "baseDelayMs": 1}},
                client_for,
                session_id="s0",
            ):
                pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert served == ["acct-a"]

    async def test_a_still_blocked_pool_keeps_the_quota_verdict(self, tmp_path: Any) -> None:
        """When the sweep finds the pool still blocked, the verdict is the
        retryable quota error naming the blocked credentials — never the
        'No API key configured' misdiagnosis."""
        store = AuthStore(db_path=tmp_path / "auth.db")
        for access, email in (("acct-a", "a@example.com"), ("acct-b", "b@example.com")):
            row = store.upsert_credential(
                "anthropic",
                {
                    "type": "oauth",
                    "access": access,
                    "refresh": "r",
                    "expires": None,
                    "email": email,
                },
            )
            store.block_credential(row.id, "anthropic", block_ms=3_600_000)

        def never_reached(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            raise AssertionError("no bearer should resolve")

        async def no_sleep(delay_ms: int, signal: Any) -> None:
            return None

        async def client_for(spec: ModelSpec) -> Any:
            return _FnClient(never_reached)

        original = failover_module._abortable_sleep
        failover_module._abortable_sleep = no_sleep  # type: ignore[assignment]
        try:
            with pytest.raises(ProviderError) as excinfo:
                async for _ in stream_with_failover(
                    _request("anthropic", "claude-opus-5"),
                    store,
                    {"retry": {"enabled": True, "baseDelayMs": 1}},
                    client_for,
                    session_id="s0",
                ):
                    pass
        finally:
            failover_module._abortable_sleep = original  # type: ignore[assignment]

        assert excinfo.value.kind == "quota"
        assert excinfo.value.retryable
        assert "not usable right now" in excinfo.value.message


@pytest.mark.asyncio
async def test_route_edges_reach_the_settle_handler_in_both_directions() -> None:
    """The settle hook hears the fallback pin AND the recovery.

    The recovery direction is the one a display cannot live without: the
    driver's success path used to `clear()` silently, so a band that learned
    "now serving from the fallback" had no edge to learn "back on the
    primary" from — the same stale frame in the opposite direction.
    """
    primary_healthy = False

    async def client_for(spec: ModelSpec) -> Any:
        if spec.provider == "openai" and not primary_healthy:
            # Unknown-kind (status=None) "primary down" trigger, not a 400: a
            # primary request-shape 400 now aborts instead of walking, so it
            # would never reach the settle-handler pin this test asserts.
            return ScriptedClient(ProviderError(None, "model unavailable"))
        return ScriptedClient([StreamEndEvent(stop_reason="stop")])

    settings = {"retry": {"fallbackChains": {"default": ["anthropic/claude-opus-5"]}}}
    edges: list[Any] = []
    state = FailoverRouteState(on_settle=lambda target, reason: edges.append(target))
    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})

    _ = [
        event
        async for event in stream_with_failover(
            _request(), auth, settings, client_for, route_state=state
        )
    ]
    assert edges == [FallbackTarget("anthropic/claude-opus-5")]

    # The primary recovers; a probe reaching it must settle the route back.
    primary_healthy = True
    state.primary_retry_at_ms = 0  # the cooldown has elapsed
    state.active = None  # preflight's probe path re-opens the primary
    _ = [
        event
        async for event in stream_with_failover(
            _request(), auth, settings, client_for, route_state=state
        )
    ]
    # No new edge: nothing was pinned when the primary served, so the clear
    # is a no-op rather than a spurious "back on" for a route never left.
    assert edges == [FallbackTarget("anthropic/claude-opus-5")]


@pytest.mark.asyncio
async def test_primary_success_with_a_pinned_route_settles_the_recovery() -> None:
    """`clear_settled` fires exactly on the pinned→primary transition."""
    edges: list[Any] = []
    state = FailoverRouteState(on_settle=lambda target, reason: edges.append(target))
    state.active = FallbackTarget("anthropic/claude-opus-5")

    async def client_for(spec: ModelSpec) -> Any:
        return ScriptedClient([StreamEndEvent(stop_reason="stop")])

    # The pinned target is not in this request's chain (no chains configured),
    # so the walk starts at the primary — the "primary probe succeeds" shape.
    _ = [
        event
        async for event in stream_with_failover(
            _request(), FakeAuth({"openai": ["k1"]}), None, client_for, route_state=state
        )
    ]
    assert edges == [None]
    assert state.active is None


# --- Auth recovery hints (item 9) -------------------------------------------


def test_append_auth_recovery_adds_hint_to_auth_error() -> None:
    from local_operator.providers.failover import append_auth_recovery

    rendered = "authentication failed (HTTP 401): invalid x-api-key"
    out = append_auth_recovery(rendered, "openai")
    assert rendered in out
    assert "/login openai" in out
    assert "credential update <OPENAI_API_KEY>" in out


def test_append_auth_recovery_ignores_non_auth_errors() -> None:
    from local_operator.providers.failover import append_auth_recovery

    rendered = "rate limit or quota exceeded (HTTP 429): slow down"
    # A quota error is left alone — a login cannot fix it.
    assert append_auth_recovery(rendered, "openai") == rendered


def test_append_auth_recovery_generic_without_provider() -> None:
    from local_operator.providers.failover import append_auth_recovery

    rendered = "authentication failed (HTTP 401): bad key"
    out = append_auth_recovery(rendered, None)
    assert "/login <provider>" in out


def test_is_rendered_out_of_credits_error_reads_the_402_label_and_its_legacy_form() -> None:
    from local_operator.providers.failover import is_rendered_out_of_credits_error

    assert is_rendered_out_of_credits_error("out of credits (HTTP 402): insufficient credits")
    # A runtime older than the label split rendered the same failure as quota.
    assert is_rendered_out_of_credits_error(
        "rate limit or quota exceeded (HTTP 402): insufficient credits"
    )
    # A 429 is a rate limit, not a balance problem.
    assert not is_rendered_out_of_credits_error(
        "rate limit or quota exceeded (HTTP 429, retry in 42s): slow down"
    )
    assert not is_rendered_out_of_credits_error("authentication failed (HTTP 401): bad key")
    assert not is_rendered_out_of_credits_error("")


def test_a_quota_error_never_receives_the_auth_hint() -> None:
    """The disjointness the display sites rely on: one kind, one remedy.

    A Radient quota error is exactly the case the two remedies could collide
    on: the usage-limit recovery and the auth recovery can sit at the same
    display site, so the auth gate must keep leaving quota errors alone — a
    login cannot fix an unclaimed grant, and stacking both sentences under one
    failure is the double-fire the contract forbids.
    """
    from local_operator.providers.failover import append_auth_recovery

    rendered = "rate limit or quota exceeded (HTTP 402): insufficient credits"
    assert append_auth_recovery(rendered, "radient") == rendered


# ---------------------------------------------------------------------------
# Connectivity loss — patient backoff for an OFFLINE machine
# ---------------------------------------------------------------------------
#
# These cover the close-laptop / change-location / reconnect-wifi cycle: the
# machine is briefly fully offline (DNS/route/socket-connect fails before any
# HTTP), which takes minutes, so the ordinary ~80s transport budget gave up
# while the network was still down. The patient path must ride that out WITHOUT
# slowing an ordinary reachable-provider 5xx, and must stay abortable.


@pytest.mark.parametrize(
    "detail",
    [
        # The exact string the reported ConnectError carried on reconnect.
        "[Errno 8] nodename nor servname provided, or not known",
        "[Errno 51] Network is unreachable",
        "[Errno 65] No route to host",
        "Temporary failure in name resolution",
        "Name or service not known",
        "getaddrinfo failed",
    ],
)
def test_connectivity_markers_classify_as_connectivity_loss(detail: str) -> None:
    """Every offline-reconnect wording classifies, wrapped and raw, and keeps
    the user-facing "transient" frame rather than inventing a new kind."""
    raw = httpx.ConnectError(detail)
    wrapped = wrap_transport_error(raw)
    assert is_connectivity_loss(raw)
    assert is_connectivity_loss(wrapped)
    # Frame label is unchanged: connectivity loss stays a transient error.
    assert wrapped.kind == "transient"


def test_ordinary_transient_5xx_is_not_connectivity_loss() -> None:
    """A reachable provider returning 5xx must NOT take the patient path — it
    carries an HTTP status, which proves a provider was reached."""
    assert not is_connectivity_loss(ProviderError(503, "service unavailable", retryable=True))
    assert not is_connectivity_loss(ProviderError(500, "boom", retryable=True))
    # A bare timeout is transient/timeout but not a connectivity loss either.
    assert not is_connectivity_loss(wrap_transport_error(httpx.ReadTimeout("timed out")))
    # ECONNREFUSED is a TCP RST from the destination, so the host WAS reachable
    # — the opposite of an offline machine. It must classify as an ordinary
    # transient (fast retry + fallback walk), never connectivity loss, so a
    # down local provider (ollama/LM Studio) is routed around rather than given
    # the 8-minute patient wait. See the exclusion note on the marker tuple.
    refused = wrap_transport_error(httpx.ConnectError("[Errno 61] Connection refused"))
    assert not is_connectivity_loss(refused)
    assert refused.kind == "transient"


def _dial_failure(cause: BaseException) -> httpx.ConnectError:
    """The exception chain a REAL failed dial leaves behind, reproduced.

    Measured on this machine (httpx 0.28.1) rather than invented — the layers
    wrap an anyio connect failure like this::

        httpx.ConnectError("All connection attempts failed")      # ours, on top
          __cause__  -> httpcore.ConnectError                     # (same class
            __context__ -> OSError("All connection attempts failed")  #  name)
              __cause__ -> the OS-level OSError, errno intact

    BOTH links are load-bearing and they are different links: anyio raises its
    aggregate with ``from`` (``__cause__``) while httpcore reaches the same
    ``OSError`` through ``__context__``. The inner hop is a plain
    ``httpx.ConnectError`` here only because httpcore is not a direct
    dependency of this package; the walk keys on the class NAME and the
    ``OSError``/group beneath, so the shape under test is the real one.
    """
    aggregate = OSError("All connection attempts failed")
    aggregate.__cause__ = cause
    inner = httpx.ConnectError("All connection attempts failed")
    inner.__context__ = aggregate
    outer = httpx.ConnectError("All connection attempts failed")
    outer.__cause__ = inner
    return outer


@pytest.mark.parametrize(
    "cause",
    [
        # macOS words EADDRNOTAVAIL "can't", Linux "Cannot"; the box in the
        # 2026-09-15 incident hit the macOS one.
        OSError(errno.EADDRNOTAVAIL, "Can't assign requested address"),
        # A multi-address connect reports one failure per address family, so a
        # genuinely offline machine arrives as a GROUP rather than one OSError.
        ExceptionGroup(
            "multiple connection attempts failed",
            [OSError(errno.ENETUNREACH, "Network is unreachable")],
        ),
        # anyio's aggregate with nothing readable under it. Silence is the
        # offline case — see THE HONEST RULE FOR A SILENT CHAIN on the
        # classifier — because the ONLY other thing this point in the dial can
        # report, a refusal, leaves evidence the walk would have found.
        OSError("All connection attempts failed"),
    ],
    ids=["eaddrnotavail", "unreachable-group", "silent"],
)
def test_an_offline_dial_is_classified_from_its_cause_chain(cause: BaseException) -> None:
    """The chain carries the evidence the top-level sentence does not.

    ``ConnectError: All connection attempts failed`` is byte-identical for an
    offline laptop and a refused connection — it is anyio's own summary of a
    dial that never completed, with the errno left one hop down. Reading only
    the top level is what gave the incident's turn the FAST budget
    (``maxRetries=3``, ~3.5s) and ended it in seconds instead of riding out the
    flap. Wrapped as well as raw, because this is the form the driver holds.
    """
    raw = _dial_failure(cause)
    wrapped = wrap_transport_error(raw)

    assert is_connectivity_loss(raw)
    assert is_connectivity_loss(wrapped)
    # The flag the harness loop reads to decide whether an interrupted turn can
    # be continued, not just the predicate: they must agree.
    assert wrapped.connectivity_loss
    # Frame label unchanged: a connectivity loss is still a transient error.
    assert wrapped.kind == "transient"


def test_the_offline_verdict_survives_the_transport_wrapper() -> None:
    """The two failures that had to be told apart reach us IDENTICAL as text.

    ``wrap_transport_error`` flattens to ``"<ClassName>: <detail>"``, so both
    arrive as exactly the incident's ``ConnectError: All connection attempts
    failed``. The chain is the only difference left, which is why it has to
    survive the wrap: if it did not, no rewrite of the classifier could
    separate them.
    """
    offline = wrap_transport_error(
        _dial_failure(OSError(errno.EADDRNOTAVAIL, "Can't assign requested address"))
    )
    refused = wrap_transport_error(
        _dial_failure(OSError(errno.ECONNREFUSED, "Connect call failed ('127.0.0.1', 9)"))
    )

    # The incident's rendered text, verbatim, in BOTH cases.
    assert offline.message == "ConnectError: All connection attempts failed"
    assert refused.message == offline.message

    assert is_connectivity_loss(offline)
    assert offline.connectivity_loss
    assert not is_connectivity_loss(refused)
    assert not refused.connectivity_loss


def test_a_group_of_refusals_is_not_a_connectivity_loss() -> None:
    """A refusal is a TCP RST from the destination, so the host WAS reachable.

    Every address of a multi-address dial being REFUSED still means this
    machine has a working network — the excluded cluster is one
    ``ExceptionGroup`` of refusals, not one bare errno, and it must not be
    swallowed now that the classifier reads inside groups.
    """
    refusals = ExceptionGroup(
        "multiple connection attempts failed",
        [
            OSError(errno.ECONNREFUSED, "Connect call failed ('127.0.0.1', 9)"),
            OSError(errno.ECONNREFUSED, "Connect call failed ('::1', 9)"),
        ],
    )
    assert not is_connectivity_loss(_dial_failure(refusals))
    assert not is_connectivity_loss(wrap_transport_error(_dial_failure(refusals)))


def test_a_tls_failure_is_not_a_connectivity_loss() -> None:
    """httpcore maps ``ssl.SSLError`` to ``ConnectError``, so a certificate
    failure arrives looking exactly like the offline case.

    It is not one: the TCP connection was ESTABLISHED before the handshake
    began, so the host was reached and the problem is a certificate or a
    protocol. This is the exclusion that keeps a broken-certificate session on
    its fast retry instead of parking it for the patient budget — the silent
    regression a classifier rewrite is most likely to leave behind.
    """
    tls = _dial_failure(
        ssl.SSLError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    )
    assert not is_connectivity_loss(tls)
    assert not is_connectivity_loss(wrap_transport_error(tls))


def test_a_real_http_status_still_outranks_a_connect_chain() -> None:
    """``status is not None`` means a provider WAS reached, whatever the chain
    below it claims — the guard the incident must not cost us."""
    error = ProviderError(
        503,
        "service unavailable",
        retryable=True,
        transport=True,
        transport_cause=_dial_failure(
            OSError(errno.EADDRNOTAVAIL, "Can't assign requested address")
        ),
    )
    assert not is_connectivity_loss(error)


#: What asyncio actually builds for a failed connect: the errno is stated and the
#: message is its OWN wording, so the text carries no route phrase at all.
#: Measured live for `http://[2606:4700::1111]/` on this box, which raises
#: ``ConnectError("All connection attempts failed")`` over
#: ``OSError(65, "Connect call failed ('2606:4700::1111', 80)")`` — the shape
#: agent review R1-3 was measured on.
def _route_error(errno_value: int, address: str) -> OSError:
    return OSError(errno_value, f"Connect call failed ({address!r}, 80)")


@pytest.mark.parametrize("errno_value", [errno.ENETUNREACH, errno.EHOSTUNREACH])
def test_a_lone_route_error_reached_by_unwinding_stays_on_the_fast_path(
    errno_value: int,
) -> None:
    """A route error on a chain hop is PER-DESTINATION evidence, not machine evidence.

    "No route to host" means either "this machine has no default route" or "this
    one address is not routable from here", and unwinding the chain destroyed the
    only thing that told them apart: this is a single-address dial, so every other
    target may still be reachable and the remedy is the fallback walk. Parking it
    for ``CONNECTIVITY_MAX_RETRIES`` instead was measured as a regression by agent
    review R1-3, so a lone route error keeps the fast path it had before this
    change. `test_a_multi_address_route_failure_is_a_connectivity_loss` and
    `test_route_wording_in_the_failures_own_sentence_keeps_its_meaning` pin the two
    corroborated cases that DO count.
    """
    assert not is_connectivity_loss(_dial_failure(_route_error(errno_value, "2606:4700::1111")))
    assert not is_connectivity_loss(
        wrap_transport_error(_dial_failure(_route_error(errno_value, "2606:4700::1111")))
    )


def test_a_multi_address_route_failure_is_a_connectivity_loss() -> None:
    """anyio groups a dial that tried MORE THAN ONE address (`oserrors[0]` only
    when there is exactly one), so a group of route failures is the machine
    saying every address of the name was unroutable — the waking-laptop case.
    This is also the shape the original report listed as a wrong answer."""
    group = ExceptionGroup(
        "multiple connection attempts failed",
        [
            OSError(errno.ENETUNREACH, "Connect call failed ('2606:4700::1111', 80)"),
            OSError(errno.EHOSTUNREACH, "Connect call failed ('104.16.0.1', 80)"),
        ],
    )
    assert is_connectivity_loss(_dial_failure(group))
    assert is_connectivity_loss(wrap_transport_error(_dial_failure(group)))


def test_route_wording_in_the_failures_own_sentence_keeps_its_meaning() -> None:
    """The failure's OWN account is read exactly as this module always read it.

    A caller handed ``ConnectError("[Errno 65] No route to host")`` has been
    told the route by the failure itself, which is the documented waking-laptop
    case the patient budget exists for; the stricter treatment above applies to
    the same errno only where it was found by unwinding.
    """
    for detail in ("[Errno 65] No route to host", "[Errno 51] Network is unreachable"):
        assert is_connectivity_loss(httpx.ConnectError(detail)), detail
        assert is_connectivity_loss(wrap_transport_error(httpx.ConnectError(detail))), detail


def test_connectivity_backoff_is_patient_not_the_8s_cap() -> None:
    """The patient delays grow past the 8s fast cap toward the ~60s ceiling,
    which is what lets the total budget span minutes."""
    delays = [
        connectivity_backoff_delay_ms(500, attempt, rng=random.Random(0))
        for attempt in range(1, 12)
    ]
    # Early attempts match the fast schedule; later ones blow past 8s (the fast
    # cap) up to the connectivity ceiling — the whole point of the patient path.
    assert delays[0] <= 500
    assert max(delays) > BACKOFF_CAP_MS
    assert max(delays) <= CONNECTIVITY_BACKOFF_CAP_MS


async def test_connectivity_loss_recovers_within_patient_budget(monkeypatch) -> None:
    """Fail offline K times, then the network returns and the stream completes —
    where the old ~80s (8s-cap x maxRetries) budget would have given up.

    The sleeps are captured, not slept, so the "minutes" pass instantly. The
    delay SEQUENCE is asserted to prove the patient cap (not the 8s one) is in
    force, and the attempt count proves it retried far past `maxRetries`.
    """
    sleeps: list[int] = []
    attempts = {"n": 0}
    # More offline failures than an ordinary maxRetries=10 budget would tolerate,
    # to prove the patient budget is the one in force.
    offline_failures = 12

    async def capture_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", capture_sleep)

    def flaky(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts["n"] += 1
        if attempts["n"] <= offline_failures:
            raise httpx.ConnectError("[Errno 8] nodename nor servname provided, or not known")

        async def ok() -> AsyncIterator[Any]:
            yield StreamEndEvent(stop_reason="stop")

        return ok()

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(flaky)

    auth = FakeAuth({"openai": ["k1"]})
    settings = {"retry": {"maxRetries": 10, "baseDelayMs": 500, "fallbackChains": {}}}
    events = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]

    # The stream completed rather than dying: the reconnect was ridden out.
    assert any(isinstance(e, StreamEndEvent) for e in events)
    # It retried MORE than maxRetries in place — the patient budget, not the fast
    # one — and never rotated the credential (offline is nobody's fault).
    assert attempts["n"] == offline_failures + 1
    assert len(sleeps) == offline_failures
    assert auth.rotations == []
    # The delays climbed past the 8s fast cap toward the patient 60s ceiling.
    assert max(sleeps) > BACKOFF_CAP_MS
    assert max(sleeps) <= CONNECTIVITY_BACKOFF_CAP_MS


async def test_the_incident_shape_rides_out_a_flap_instead_of_dying(monkeypatch) -> None:
    """The 2026-09-15 failure, end to end: the turn SURVIVES the flap.

    The client raises the chain a real offline dial produces — a bare
    ``ConnectError: All connection attempts failed`` over an ``EADDRNOTAVAIL``
    — which is byte-identical by text to a refused connection and was therefore
    classified as an ordinary transient. Under the FAST budget (this test's
    ``maxRetries=3``, 500ms base) that is ~3.5s against the same target, which
    is how the reported turn ended in about 3s while the network was still
    coming back. Eight failures in a row — past what the fast budget could ever
    allow — must still end in a completed stream, on the same credential and
    without touching the fallback chain (an offline machine makes every target
    equally unreachable, so walking it only multiplies the failure).
    """
    sleeps: list[int] = []
    attempts = {"n": 0}
    flap_failures = 8

    async def capture_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", capture_sleep)

    def flapping(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts["n"] += 1
        if attempts["n"] <= flap_failures:
            raise _dial_failure(OSError(errno.EADDRNOTAVAIL, "Can't assign requested address"))

        async def ok() -> AsyncIterator[Any]:
            yield StreamEndEvent(stop_reason="stop")

        return ok()

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(flapping)

    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
    settings = {"retry": {"maxRetries": 3, "baseDelayMs": 500, "fallbackChains": {}}}
    events = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]

    assert any(isinstance(e, StreamEndEvent) for e in events)
    assert attempts["n"] == flap_failures + 1
    # More in-place retries than the fast budget allows, and no credential
    # rotated: the machine being offline is nobody's fault.
    assert len(sleeps) == flap_failures
    assert auth.rotations == []


async def test_connectivity_loss_does_not_walk_fallback_chain(monkeypatch) -> None:
    """The patient path retries the PRIMARY in place and never walks the chain.

    When the machine is offline every fallback provider is equally unreachable,
    so walking the chain just multiplies the same failure across providers. This
    asserts the invariant directly: with a configured second target, an Errno 8
    connectivity error on the primary must never cause the fallback's client to
    be constructed. (The recovery test above uses a single-provider store, which
    proves no credential rotation but not this cross-provider invariant.)
    """
    sleeps: list[int] = []
    specs_seen: list[str] = []
    attempts = {"n": 0}
    offline_failures = 4

    async def capture_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", capture_sleep)

    def offline_then_ok(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        attempts["n"] += 1
        if attempts["n"] <= offline_failures:
            raise httpx.ConnectError("[Errno 8] nodename nor servname provided, or not known")

        async def ok() -> AsyncIterator[Any]:
            yield StreamEndEvent(stop_reason="stop")

        return ok()

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        return _FnClient(offline_then_ok)

    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
    settings = {
        "retry": {
            "maxRetries": 10,
            "baseDelayMs": 500,
            "fallbackChains": {
                "default": [{"provider": "anthropic", "model": "claude-opus-5", "effort": "high"}]
            },
        }
    }
    events = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]

    assert any(isinstance(e, StreamEndEvent) for e in events)
    # The ONLY client ever built is the primary's: the fallback target's client
    # was never constructed, so the chain was not walked.
    assert set(specs_seen) == {"openai/gpt-4o"}
    # It rode out the offline window in place — no rotation to the sibling either.
    assert attempts["n"] == offline_failures + 1
    assert auth.rotations == []


async def test_a_lone_route_error_walks_the_cascade_instead_of_parking(monkeypatch) -> None:
    """The driver-level half of R1-3: a per-destination route error must reach the chain.

    `test_a_lone_route_error_reached_by_unwinding_stays_on_the_fast_path` pins the
    predicate; this pins what the verdict is FOR. A single unreachable address is
    a condition another target can serve, so the failure has to charge the ordinary
    budget and reach the configured fallback — the opposite of the connectivity
    path, which retries the SAME target in place for minutes. Measured before the
    fix: the patient path was taken here, the fallback's client was never built,
    and the turn sat on one unreachable address instead of routing around it.
    """
    sleeps: list[int] = []
    specs_seen: list[str] = []

    async def capture_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", capture_sleep)

    def route_failure(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        # Raised synchronously, exactly as the driver sees a raw transport error.
        raise _dial_failure(_route_error(errno.EHOSTUNREACH, "2606:4700::1111"))

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        if spec.model_id == "gpt-4o":
            return _FnClient(route_failure)
        return ScriptedClient(
            [StreamTextDelta(delta="fallback"), StreamEndEvent(stop_reason="stop")]
        )

    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
    settings = {
        "retry": {
            "maxRetries": 1,
            "baseDelayMs": 1,
            "fallbackChains": {"default": ["anthropic/claude-x"]},
        }
    }
    events = [event async for event in stream_with_failover(_request(), auth, settings, client_for)]

    assert any(isinstance(e, StreamEndEvent) for e in events)
    assert "anthropic/claude-x" in specs_seen, "the fallback must be reached, not parked"


async def test_ordinary_transient_5xx_still_uses_fast_budget(monkeypatch) -> None:
    """Regression guard: a reachable provider's 5xx must stay on the 8s cap and
    the small server-fault budget, NOT the patient path."""
    sleeps: list[int] = []

    async def capture_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", capture_sleep)

    def always_500(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        raise ProviderError(503, "service unavailable", retryable=True)

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(always_500)

    auth = FakeAuth({"openai": ["k1"]})
    settings = {"retry": {"maxRetries": 10, "baseDelayMs": 500, "fallbackChains": {}}}
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(_request(), auth, settings, client_for):
            pass

    assert excinfo.value.status == 503
    # Every sleep respected the FAST 8s cap; none reached the patient ceiling.
    assert sleeps  # it did retry
    assert max(sleeps) <= BACKOFF_CAP_MS


async def test_connectivity_loss_backoff_is_abortable() -> None:
    """Ctrl-C during a patient connectivity-loss wait breaks out immediately —
    the abort must not be swallowed by the minutes-long sleep."""
    from local_operator.harness.types import AbortSignal

    def offline(
        request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        raise httpx.ConnectError("[Errno 8] nodename nor servname provided, or not known")

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(offline)

    signal = AbortSignal()
    # A very long base so the FIRST patient sleep would hang the test if the
    # abort did not win the race.
    settings = {"retry": {"baseDelayMs": 60_000, "fallbackChains": {}}}

    async def abort_soon() -> None:
        await asyncio.sleep(0.05)
        signal.abort("user cancelled")

    task = asyncio.create_task(abort_soon())
    with pytest.raises(ProviderError) as excinfo:
        async for _ in stream_with_failover(
            _request(), FakeAuth({"openai": ["k"]}), settings, client_for, signal=signal
        ):
            pass
    assert excinfo.value.kind == "aborted"
    await task


class _CutAfterDeltas:
    """A wire client that forwards deltas and THEN dies, like a real severed
    socket — the only shape that reaches the driver's ``forwarded_any`` arms."""

    def __init__(self, exc: BaseException, deltas: int) -> None:
        self._exc = exc
        self._deltas = deltas
        self.forwarded = 0

    async def stream(
        self, request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        for index in range(self._deltas):
            self.forwarded += 1
            yield StreamTextDelta(delta=f"delta-{index} ")
        raise self._exc


async def _drive_until_error(
    exc_factory: Any, *, deltas: int, request: ChatRequest | None = None
) -> tuple[list[Any], ProviderError | None]:
    """Run the REAL ``stream_with_failover`` against a client that cuts out.

    Deliberately goes through the driver rather than calling the classifier: the
    property under test is the WIRING, so anything that hands the marking to the
    test instead of making the driver perform it would defeat the purpose.

    ``request`` selects the target, which matters for the AGGREGATOR cases: the
    provider identity is a fact the driver parses out of the selector and is
    half of the "is this resumable" decision, so a test that could not choose
    the provider could not exercise it.
    """

    async def client_for(spec: ModelSpec) -> Any:
        return _CutAfterDeltas(exc_factory(), deltas)

    # Budgets floored so a shape that is NOT continuable still terminates fast
    # rather than sitting in the patient wait this test is not about.
    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 1,
            "connectivityMaxRetries": 0,
            "fallbackChains": {},
        }
    }
    request = request if request is not None else _request()
    forwarded: list[Any] = []
    try:
        async for event in stream_with_failover(
            request, FakeAuth({request.model.provider: ["k"]}), settings, client_for
        ):
            forwarded.append(event)
    except ProviderError as error:
        return forwarded, error
    return forwarded, None


@pytest.mark.parametrize(
    ("arm", "exc_factory"),
    [
        # The arm a REAL mid-stream cut lands on: no client in clients.py catches
        # httpx, so a socket that dies mid-body arrives here raw (failover.py's
        # own comment says so). QA's narrower mutation deletes only this one.
        ("raw-httpx", lambda: httpx.ReadError("")),
        # The sibling arm, for a client that wrapped the transport failure into a
        # ProviderError itself before it reached the driver.
        ("pre-wrapped", lambda: wrap_transport_error(httpx.ReadError(""))),
    ],
)
async def test_the_driver_marks_a_cut_that_already_forwarded_bytes(
    arm: str, exc_factory: Any
) -> None:
    """THE Q1 WIRING GUARD — the driver must do the marking, not the fixture.

    ``is_mid_stream_connectivity_loss`` is only ever reachable because
    ``stream_with_failover`` calls ``_mark_mid_stream_connectivity`` at its two
    ``forwarded_any`` raise sites. Every other test in the tree marks the error
    ITSELF and so asserts the predicate while leaving the call sites untested:
    both were deleted during review with the whole suite staying green, while
    the mutant reproduced the original bug against a real severed socket.

    This test therefore asserts the flag on an error that escaped the REAL
    driver, having never touched the marker helper in test code. Delete either
    call site and the matching parametrisation fails.
    """
    forwarded, error = await _drive_until_error(exc_factory, deltas=2)

    # Bytes really did reach the caller — the premise of the whole inference.
    assert len(forwarded) == 2, "the cut must land AFTER deltas or it tests nothing"
    assert error is not None
    assert error.connectivity_loss, (
        f"the {arm} forwarded_any arm did not mark the escaping error continuable — "
        "the loop cannot continue a turn it is never told was interrupted"
    )


@pytest.mark.parametrize(
    ("arm", "exc_factory"),
    [
        ("raw-httpx", lambda: httpx.ReadError("")),
        ("pre-wrapped", lambda: wrap_transport_error(httpx.ReadError(""))),
    ],
)
async def test_the_driver_does_NOT_mark_a_cut_that_forwarded_nothing(
    arm: str, exc_factory: Any
) -> None:
    """The control that keeps the mark inside the ``forwarded_any`` gate.

    The SAME exception raised before any delta must stay an ordinary transient:
    it keeps the fast retry and the fallback walk, and must never inherit the
    patient minutes-long wait. Without this, "fixing" the guard above by marking
    unconditionally — in ``wrap_transport_error`` or ``ProviderError.__init__``
    — would pass while handing a genuinely broken provider a stalled session.
    """
    forwarded, error = await _drive_until_error(exc_factory, deltas=0)

    assert forwarded == []
    assert error is not None
    assert not error.connectivity_loss, (
        f"the {arm} pre-connect path must not be marked continuable — nothing was "
        "forwarded, so there is no answer to continue and no offline inference to draw"
    )


#: The exact in-band error OpenRouter served the sentinel pass when one of its
#: upstream hosts died mid-body: HTTP 200 already committed, so the failure rode
#: inside the stream as an error chunk whose ``code`` is the 502 and whose
#: message names the upstream host and the transport that died.
_AGGREGATOR_UPSTREAM_CUT = (
    "provider_unavailable: Upstream error from Together: Stream error: "
    "h2 protocol error: error reading a body from connection"
)

#: Every marker the classifier accepts, each on its own, as the gateway's own
#: wording varies with which host died and how. Kept beside the tuple itself
#: only as the population the predicate must accept — an empty one would pass
#: every "does it stay terminal" control below while the fix did nothing.
_AGGREGATOR_UPSTREAM_CUT_SHAPES = (
    _AGGREGATOR_UPSTREAM_CUT,
    "provider_unavailable",
    "Upstream error from Azure: Stream error",
    "upstream error from Google AI Studio",
    "stream error: h2 protocol error",
    "Network connection lost",
    "JSON error injected into SSE stream",
    # The gateway's idle timer killing a stalled upstream host — the F2 arm's
    # recorded 504 wording, same class as the shapes above.
    "Upstream idle timeout exceeded",
)


@pytest.mark.parametrize("message", _AGGREGATOR_UPSTREAM_CUT_SHAPES)
async def test_aggregator_in_band_upstream_5xx_is_continuable(message: str) -> None:
    """THE REPORTED INCIDENT: a gateway's upstream host dies mid-body.

    Driven through the REAL driver, so what is asserted is the wiring and not the
    classifier in isolation: the selector's provider has to reach the marking
    helper, which is the half of the decision an error object cannot carry.

    Before this fix the driver raised this shape unmarked and the LOOP ended the
    turn on it — no retry, no failover, no continuation — which is how a
    scheduled sentinel pass lost 13 minutes of triage and a half-composed ``write``
    call to a failure OpenRouter would have routed around on the very next
    request.
    """
    forwarded, error = await _drive_until_error(
        lambda: ProviderError(502, message, retryable=True),
        deltas=2,
        request=_request("openrouter", "deepseek/deepseek-v4.1-flash"),
    )

    assert len(forwarded) == 2, "the partial answer really was forwarded first"
    assert error is not None
    assert error.connectivity_loss, (
        "an aggregator's in-band upstream failure must be RESUMABLE, or the turn "
        f"dies holding output the user already read: {message}"
    )


@pytest.mark.parametrize("provider", ["openai", "anthropic", "deepseek"])
async def test_first_party_5xx_mid_stream_stays_terminal(provider: str) -> None:
    """The gate that keeps the fix narrow: a DIRECT provider has no sibling host.

    Same status, same words, a provider that is not a gateway. Re-issuing the
    turn there would re-bill a call we already hold the beginning of while the
    provider's own service is what failed, so the pre-existing terminal rule is
    the correct one and must survive this change untouched.
    """
    forwarded, error = await _drive_until_error(
        lambda: ProviderError(502, _AGGREGATOR_UPSTREAM_CUT, retryable=True),
        deltas=2,
        request=_request(provider, "some-model"),
    )

    assert len(forwarded) == 2
    assert error is not None
    assert not error.connectivity_loss, (
        f"{provider} is not an aggregator: an upstream host dying is not a thing "
        "it can report, so this shape must keep its terminal behaviour"
    )


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (400, "invalid_request_error: messages: field required"),
        (429, "rate limit exceeded: please retry later"),
        (401, "invalid api key"),
        (403, "moderation: your request was flagged"),
        # The DeepSeek thinking-mode echo refusal. The LOOP answers this one by
        # retrying with thinking off, so reclassifying it here would spend the
        # continuation budget on a retry that cannot express that fix.
        (400, "reasoning_content must be passed back in the request"),
        # A 5xx whose body names NOTHING about routing or transport: "the gateway
        # 500ed" with no evidence about what failed is not replayable.
        (500, "internal server error"),
        # A 5xx on the aggregator that is a REFUSAL in disguise, with no
        # upstream/stream wording for the shape gate to believe.
        (503, "no available model for this request"),
    ],
)
async def test_aggregator_in_band_refusals_stay_terminal(status: int, message: str) -> None:
    """A REFUSAL about the request must stay terminal even from an aggregator.

    Deterministic in its bytes: the same request earns the same answer on the
    next attempt, so continuing only spends the turn's budget and hides the
    refusal the operator has to act on (a bad model id, a spent quota, a
    moderation block).
    """
    forwarded, error = await _drive_until_error(
        lambda: ProviderError(status, message, retryable=status >= 500 or status == 429),
        deltas=2,
        request=_request("openrouter", "deepseek/deepseek-v4.1-flash"),
    )

    assert len(forwarded) == 2
    assert error is not None
    assert not error.connectivity_loss, f"HTTP {status} from the gateway is not a routing failure"


def test_the_recorded_openrouter_error_chunk_classifies_as_resumable() -> None:
    """The classifier must match the message the CLIENT composes, not a paraphrase.

    Built by pushing the recorded wire chunk through the real
    ``_compat_stream_error``, so the string under test is whatever the shipped
    code produces from ``metadata.error_type``, the relay sentence and the
    upstream's JSON-encoded ``raw`` — the trap an earlier round of these fixtures
    fell into was asserting a hand-typed shape the client never emits.
    """
    from local_operator.providers.clients import _compat_stream_error

    error = _compat_stream_error(
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
            "error": {
                "code": 502,
                "message": "Provider returned error",
                "metadata": {
                    "error_type": "provider_unavailable",
                    "provider_name": "Together",
                    "raw": json.dumps(
                        {
                            "error": {
                                "message": (
                                    "Upstream error from Together: Stream error: "
                                    "h2 protocol error: error reading a body from connection"
                                )
                            }
                        }
                    ),
                },
            },
        }
    )

    assert error.status == 502
    assert is_aggregator_upstream_stream_failure(error, "openrouter")
    # The gate, on the same composed message: radient is an aggregator too, and a
    # first-party provider is not.
    assert is_aggregator_upstream_stream_failure(error, "radient")
    assert not is_aggregator_upstream_stream_failure(error, "openai")


def test_a_relayed_5xx_with_an_OPAQUE_upstream_body_is_resumable() -> None:
    """Round-1 m1: the envelope is PROVENANCE, so an opaque body cannot hide it.

    Every fixture above starts from the marker-bearing body, which made the
    classifier depend on the upstream HOST's wording. This is the same recorded
    chunk with a body that says nothing at all — the reviewer's exact shape —
    pushed through the real ``_compat_stream_error``, which renders it
    ``Provider returned error: "ERROR"``: no marker matches, while the envelope
    says plainly that the gateway is relaying an upstream death.

    The status gate, not the wording, is what keeps refusals terminal, so
    admitting the envelope stays bounded: 4xx never reaches the classifier, and
    a non-aggregator never reaches it at all.
    """
    from local_operator.providers.clients import _compat_stream_error

    opaque = {"code": 502, "message": "Provider returned error", "metadata": {"raw": '"ERROR"'}}
    error = _compat_stream_error({"error": opaque})

    assert error.status == 502
    assert error.message == 'Provider returned error: "ERROR"'
    assert is_aggregator_upstream_stream_failure(error, "openrouter")
    assert is_aggregator_upstream_stream_failure(error, "radient")
    assert not is_aggregator_upstream_stream_failure(
        error, "openai"
    ), "a direct provider has no sibling host to re-route to"

    # The attributed variant is the same envelope: the composer swaps the
    # gateway's generic subject for the upstream host's name when the envelope
    # carries one, so a recogniser keyed on the full generic sentence would miss
    # half the envelopes on the wire.
    attributed = _compat_stream_error(
        {
            "error": {
                "code": 502,
                "message": "Provider returned error",
                "metadata": {"provider_name": "Together", "raw": '"ERROR"'},
            }
        }
    )
    assert attributed.message == 'Together returned error: "ERROR"'
    assert is_aggregator_upstream_stream_failure(attributed, "openrouter")

    # The STATUS gate is what keeps a refusal terminal, not the envelope's
    # absence: the identical body under a 400 stays a request defect.
    refusal = _compat_stream_error({"error": {**opaque, "code": 400}})
    assert not is_aggregator_upstream_stream_failure(refusal, "openrouter")


def test_the_recorded_idle_timeout_chunk_is_resumable() -> None:
    """The F2 arm's wording, same class as the sentinel pass's 502.

    OpenRouter answers an in-band 504 ``Upstream idle timeout exceeded`` when a
    chosen upstream host stalls mid-generation — the control-repeat episode of
    the F2 arm (``runs/a1796-c1-task_010-20260930-034755``) died holding a
    partial answer because the walk had no marker for the words. The record
    kept the RENDERED message ("provider timeout (HTTP 504): Upstream idle
    timeout exceeded"), not the raw chunk, so this fixture reconstructs the
    chunk the client composes for it and asserts through the real
    ``_compat_stream_error``/predicate pair rather than on a hand-typed string.
    """
    from local_operator.providers.clients import _compat_stream_error

    error = _compat_stream_error(
        {"error": {"code": 504, "message": "Upstream idle timeout exceeded"}}
    )

    assert error.status == 504
    assert error.kind == "timeout"
    assert error.message == "Upstream idle timeout exceeded"
    assert is_aggregator_upstream_stream_failure(error, "openrouter")
    # The gates, on the same composed message: a direct provider has no
    # sibling host to re-route to, and a 4xx is not a routing failure.
    assert not is_aggregator_upstream_stream_failure(error, "openai")
    refusal = _compat_stream_error(
        {"error": {"code": 400, "message": "Upstream idle timeout exceeded"}}
    )
    assert not is_aggregator_upstream_stream_failure(refusal, "openrouter")


async def test_an_idle_timeout_cut_continues_through_the_driver() -> None:
    """The driver must MARK the recorded 504, not only classify it.

    Same property ``test_an_opaquely_worded_relay_5xx_continues_through_the_driver``
    pins for the envelope arm: the classification is inert unless the
    forwarded-any raise marks the error, and only the driver can do that.
    """
    forwarded, error = await _drive_until_error(
        lambda: ProviderError(504, "Upstream idle timeout exceeded", retryable=True),
        deltas=2,
        request=_request("openrouter", "qwen/qwen3.8-max-0902"),
    )

    assert len(forwarded) == 2, "the partial answer really was forwarded first"
    assert error is not None
    assert error.connectivity_loss, (
        "the gateway's own words say its upstream host stalled mid-answer; the "
        "loop must be allowed to continue the turn instead of ending the episode"
    )


async def test_an_opaquely_worded_relay_5xx_continues_through_the_driver() -> None:
    """The classifier's new arm has to be reached by the DRIVER's marking helper.

    The classification is inert unless ``_mark_mid_stream_connectivity`` runs on
    the forwarded-any raise, which is the half an error object cannot carry.
    """
    forwarded, error = await _drive_until_error(
        lambda: ProviderError(502, 'Provider returned error: "ERROR"', retryable=True),
        deltas=2,
        request=_request("openrouter", "deepseek/deepseek-v4.1-flash"),
    )

    assert len(forwarded) == 2, "the partial answer really was forwarded first"
    assert error is not None
    assert error.connectivity_loss, (
        "the gateway's relay envelope says an upstream host died, however opaque "
        "that host's own body was"
    )


def test_connectivity_config_keys_parse_camel_and_snake() -> None:
    """Both key spellings parse; defaults survive a reconnect out of the box."""
    camel = RetrySettings.from_settings(
        {"retry": {"connectivityMaxRetries": 7, "connectivityBackoffCapMs": 30_000}}
    )
    assert camel.connectivity_max_retries == 7
    assert camel.connectivity_backoff_cap_ms == 30_000
    snake = RetrySettings.from_settings(
        {"retry": {"connectivity_max_retries": 9, "connectivity_backoff_cap_ms": 45_000}}
    )
    assert snake.connectivity_max_retries == 9
    assert snake.connectivity_backoff_cap_ms == 45_000
    # No config → the shipped defaults, which give a ~9-minute offline window.
    default = RetrySettings.from_settings(None)
    assert default.connectivity_max_retries == CONNECTIVITY_MAX_RETRIES
    assert default.connectivity_backoff_cap_ms == CONNECTIVITY_BACKOFF_CAP_MS


def test_connectivity_config_bad_value_falls_back_to_default() -> None:
    """A non-numeric budget must degrade to the default, not crash from_settings
    (which re-parses on every model call). Mirrors usageReservePercent."""
    bad = RetrySettings.from_settings(
        {"retry": {"connectivityMaxRetries": "lots", "connectivityBackoffCapMs": None}}
    )
    assert bad.connectivity_max_retries == CONNECTIVITY_MAX_RETRIES
    assert bad.connectivity_backoff_cap_ms == CONNECTIVITY_BACKOFF_CAP_MS


def test_a_hop_clamps_against_the_targets_own_ladder_not_the_table(monkeypatch) -> None:
    """The split brain this fix closes.

    `spec_for_target` builds the target spec — whose ladder a provider listing
    may have supplied — and then had to clamp with a table-keyed helper that
    knew nothing about that listing. Where the two disagree the table could hand
    back a rung the route rejects, which the wire client then drops on its own
    membership check: a silent loss of depth beneath a status band still naming
    the level. Worse than a 400, because nothing reports it.
    """
    # Patched at its SOURCE module: `spec_for_target` imports it inside the
    # function body (a deliberate import cycle break), so the name never exists
    # as a module attribute on `failover` to patch.
    from local_operator.model import configure as configure_mod

    # The target's REAL ladder, as a listing narrowed it: no `none`, no `low`.
    narrowed = ModelSpec(
        provider="openrouter",
        model_id="openai/gpt-5.4-pro",
        reasoning_efforts=("medium", "high", "xhigh"),
        reasoning_effort="medium",
        reasoning_default_effort="medium",
    )
    monkeypatch.setattr(
        configure_mod, "build_model_spec", lambda provider, model_id: narrowed  # noqa: ARG005
    )

    # The table for this id still offers none/low/medium/high/xhigh, so a
    # table-keyed clamp would have KEPT `low`.
    from local_operator.model.effort import supported_efforts

    assert "low" in supported_efforts("openai/gpt-5.4-pro"), "fixture drifted"

    spec = spec_for_target(
        ModelSpec(provider="anthropic", model_id="claude-opus-5", reasoning_effort="low"),
        FallbackTarget("openrouter/openai/gpt-5.4-pro"),
    )

    assert spec.reasoning_effort == "medium"
    assert spec.reasoning_effort in spec.reasoning_efforts


def _hop_wire_effort(base: ModelSpec, selector: str) -> str | None:
    """What the REAL wire builder would put on a request after hopping to ``selector``.

    Goes through `clients._reasoning_effort` rather than reading
    `spec.reasoning_effort` directly, because that function re-checks the level
    against the target's ladder and is the last thing standing between a spec
    and the request body — which is exactly where the seed used to survive.
    """
    from local_operator.providers.clients import _reasoning_effort

    hopped = spec_for_target(base, FallbackTarget(selector))
    return _reasoning_effort(ChatRequest(model=hopped, messages=[]))


def test_a_seeded_effort_never_rides_a_hop_onto_an_aggregator() -> None:
    """The no-seed rule holds on the FAILOVER path, not just at `build_model_spec`.

    A direct Anthropic spec carries an automatic `high` that the user never
    asked for (`reasoning_effort == reasoning_default_effort`). Carrying it onto
    an aggregator target switched reasoning ON for a user who never touched the
    dial — measured at 18 live `openrouter/anthropic/*` rows, and reachable only
    because this branch gave those ids a ladder for the value to survive against.
    """
    seeded = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5",
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        reasoning_effort="high",
        reasoning_default_effort="high",
    )
    assert _hop_wire_effort(seeded, "openrouter/anthropic/claude-opus-5") is None


def test_an_explicit_choice_still_rides_a_hop_onto_an_aggregator() -> None:
    """Dropping the SEED must not cost the user a level they actually picked."""
    chosen = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5",
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        # The dial was MOVED: effort diverges from the build-time default, which
        # is the documented signal that a user chose this.
        reasoning_effort="low",
        reasoning_default_effort="high",
    )
    assert _hop_wire_effort(chosen, "openrouter/anthropic/claude-opus-5") == "low"


def test_a_hop_between_direct_routes_still_carries_the_seed() -> None:
    """The rule is scoped to AGGREGATOR targets; direct-to-direct is untouched.

    Deliberate: an Anthropic seed reaching a direct OpenAI target is arguable on
    its own merits, but it predates this branch and changing it is a separate
    wire change on routes this one does not otherwise touch.
    """
    seeded = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5",
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        reasoning_effort="high",
        reasoning_default_effort="high",
    )
    assert _hop_wire_effort(seeded, "anthropic/claude-opus-4-5") == "high"


def test_a_model_answers_the_same_way_however_it_is_reached() -> None:
    """The sharpest form of the defect: one model, one route, two behaviours.

    With the dial untouched, `openrouter/anthropic/claude-opus-5` sent nothing
    when selected directly and `high` when reached via failover. Whichever way
    the wire goes, the two must AGREE — that is the invariant, not the value.
    """
    from local_operator.providers.clients import _reasoning_effort

    selector = "openrouter/anthropic/claude-opus-5"
    direct = build_model_spec("openrouter", "anthropic/claude-opus-5")
    direct_wire = _reasoning_effort(ChatRequest(model=direct, messages=[]))

    seeded_base = build_model_spec("anthropic", "claude-opus-5")
    assert seeded_base.reasoning_effort == seeded_base.reasoning_default_effort, "fixture drifted"

    assert _hop_wire_effort(seeded_base, selector) == direct_wire


class _StartThenFail:
    """Announces the acceptance boundary, then dies BEFORE any content.

    The exact shape of a real Anthropic 529 or an in-band error chunk on an
    HTTP-200 stream: the provider accepted the request and said so, then failed
    with nothing rendered.
    """

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc
        self.calls = 0

    async def stream(
        self, request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        self.calls += 1
        yield StreamStartEvent(response_id=f"resp-{self.calls}")
        raise self._exc


async def test_a_content_free_start_event_does_not_block_the_retry() -> None:
    """A boundary event must not count as "output the user has already seen".

    ``forwarded_any`` exists to stop a retry replaying deltas someone has read.
    ``StreamStartEvent`` renders nothing, so a failure landing after acceptance
    but before the first token has to stay retryable — otherwise every
    pre-content provider failure silently bypasses credential rotation and the
    whole fallback chain.
    """
    failing = _StartThenFail(ProviderError(401, "invalid api key", auth_error=True))
    succeeding = ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    async def client_for(spec: ModelSpec) -> Any:
        def wrapper(
            request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            return (failing if api_key == "bad-key" else succeeding).stream(request, api_key)

        return _FnClient(wrapper)

    got = [
        event
        async for event in stream_with_failover(
            _request(), FakeAuth({"openai": ["bad-key", "good-key"]}), None, client_for
        )
    ]

    # The retry happened: the good key served the turn.
    assert any(isinstance(event, StreamTextDelta) for event in got), (
        "a pre-content failure must still rotate the credential and retry; "
        "a content-free boundary event must not gate it"
    )
    # The failing key was actually tried (the retry is real, not vacuous).
    assert failing.calls >= 1


# ---------------------------------------------------------------------------
# Fast mode refusals — a 429 that does NOT mean "you ran out"
# ---------------------------------------------------------------------------


def test_a_fast_mode_entitlement_refusal_is_not_classified_as_quota() -> None:
    """The measured hazard this guard exists for.

    Anthropic answers an unentitled fast-mode request with HTTP 429
    ``{'type': 'rate_limit_error', 'message': 'Usage credits are required for
    fast mode.'}`` — observed 2026-09-04 on a live subscription that serves the
    SAME model at standard speed without complaint. Every signal a 429 normally
    carries is wrong here: the account has quota, waiting will not help, and the
    next account is no more entitled.

    Left classified as quota, one `/fast` would walk the whole cascade marking
    healthy credentials blocked and cooling down routes that were never
    exhausted — spending the user's real capacity to discover a permission
    answer.
    """
    error = ProviderError(429, "Usage credits are required for fast mode.")
    assert error.kind != "quota"


def test_a_rejected_service_tier_is_a_refusal_the_driver_recovers_from() -> None:
    """The OpenAI-shaped half of the same hazard (HTTP 400, measured).

    A 400 was never `quota` on base, so the classifier assertion alone is
    vacuous (review F4); what matters is that the driver's wider test treats
    it as a refusal when — and only when — the request asked for fast mode.
    """
    error = ProviderError(400, "Unsupported service_tier: fast")
    assert is_fast_mode_refusal_for(error, fast_requested=True) is True
    assert is_fast_mode_refusal_for(error, fast_requested=False) is False


def test_a_quota_body_that_merely_names_the_field_stays_quota() -> None:
    """The bare `service_tier` marker was dropped (review F2): a priority-tier
    rate limit that names the field is still a rate limit."""
    error = ProviderError(429, "Rate limit exceeded for service_tier priority on gpt-5.4")
    assert error.kind == "quota"
    assert is_fast_mode_refusal(429, str(error)) is False


def test_a_bare_429_on_a_fast_request_is_answered_at_standard_speed_first() -> None:
    """Anthropic's documented fast-tier rate limit is a plain 429 with no text
    marker (review F5). With the dial on, the driver drops it before spending
    the quota path; with the dial off the same 429 is the quota it looks like."""
    error = ProviderError(429, "rate limit exceeded", retryable=True, retry_after_ms=5000)
    assert error.kind == "quota"
    assert is_fast_mode_refusal_for(error, fast_requested=True) is True
    assert is_fast_mode_refusal_for(error, fast_requested=False) is False


def test_a_genuine_credit_exhaustion_is_still_quota() -> None:
    """The guard is NARROW: "fast mode" must appear.

    A real exhaustion that merely mentions credits must keep its quota
    classification, or this fix would trade one misclassification for another.
    """
    assert ProviderError(429, "You have run out of credits").kind == "quota"
    assert ProviderError(429, "rate limit exceeded").kind == "quota"


def test_a_5xx_mentioning_fast_mode_is_still_a_server_failure() -> None:
    """A server fault is a server fault whatever its body says — the same bound
    `_is_usage_limit` documents for the markers it reads."""
    assert is_fast_mode_refusal(503, "fast mode is not available") is False


def test_fast_mode_is_clamped_by_what_the_fallback_target_can_serve() -> None:
    """A hop carries the user's dial only where the target sells the tier.

    The same shape as the effort clamp beside it: "serve this fast" is a wish
    about latency that stays true across a hop, so dropping it would silently
    cost the user the dial they set — but a route that sells no fast tier
    rejects the key with a 400 on the request meant to RESCUE the turn.
    """
    from local_operator.model.configure import build_model_spec

    base = build_model_spec("anthropic", "claude-opus-5").model_copy(update={"fast_mode": True})
    assert base.supports_fast_mode is True

    # Onto a target that CAN serve it, the preference rides.
    carried = spec_for_target(base, FallbackTarget(selector="openai/gpt-5.4"))
    assert carried.fast_mode is True

    # Onto one that cannot, it is dropped rather than sent into a 400.
    clamped = spec_for_target(base, FallbackTarget(selector="google/gemini-3-pro"))
    assert clamped.supports_fast_mode is False
    assert clamped.fast_mode is False


def test_a_hop_never_switches_fast_mode_on_for_a_user_who_left_it_off() -> None:
    """The premium dial must not arrive on by inference — off stays off."""
    from local_operator.model.configure import build_model_spec

    base = build_model_spec("anthropic", "claude-opus-5")
    assert base.fast_mode is False

    hopped = spec_for_target(base, FallbackTarget(selector="openai/gpt-5.4"))
    assert hopped.fast_mode is False


class _FastThenStandard:
    """Refuses while the request carries `fast_mode`, serves once it does not."""

    def __init__(self, refusal: ProviderError) -> None:
        self.refusal = refusal
        self.attempts: list[tuple[bool, str | None]] = []

    async def stream(
        self, request: ChatRequest, api_key: str | None, oauth_access: Any = None
    ) -> AsyncIterator[Any]:
        fast = bool(request.model.fast_mode)
        self.attempts.append((fast, api_key))
        if fast:
            raise self.refusal
        yield StreamTextDelta(delta="ok")
        yield StreamEndEvent(stop_reason="stop")


def _fast_request(provider: str = "anthropic", model_id: str = "claude-opus-5") -> ChatRequest:
    return ChatRequest(
        model=ModelSpec(
            provider=provider,
            model_id=model_id,
            supports_fast_mode=True,
            fast_mode=True,
        )
    )


async def test_the_driver_serves_a_refused_fast_request_at_standard_on_the_same_key() -> None:
    """The feature's headline safety property, driven through the real loop (F4).

    The measured Anthropic answer: HTTP 429 "Usage credits are required for
    fast mode." on an account that serves the model fine at standard speed.
    The turn must be served, on the SAME credential, with no rotation, no
    block, and the caller's own request untouched.
    """
    client = _FastThenStandard(ProviderError(429, "Usage credits are required for fast mode."))
    auth = FakeAuth({"anthropic": ["k1", "k2"]})
    request = _fast_request()
    route_state = FailoverRouteState()
    refusals: list[tuple[str, str]] = []

    async def on_refused(selector: str, message: str) -> None:
        refusals.append((selector, message))

    route_state.on_fast_refused = on_refused

    async def client_for(spec: ModelSpec) -> Any:
        return client

    got = [
        event
        async for event in stream_with_failover(
            request,
            auth,
            {"retry": {"enabled": True, "maxRetries": 3}},
            client_for,
            route_state=route_state,
        )
    ]
    assert [type(e).__name__ for e in got] == ["StreamTextDelta", "StreamEndEvent"]
    assert client.attempts == [(True, "k1"), (False, "k1")], "same key, exactly one retry"
    assert auth.rotations == [], "a refusal is not a credential problem"
    assert request.model.fast_mode is True, "the caller's own request is untouched"
    # The refusal is latched on the route state and announced exactly once.
    assert route_state.fast_refused_for("anthropic/claude-opus-5")
    assert refusals == [("anthropic/claude-opus-5", "Usage credits are required for fast mode.")]


async def test_a_latched_refusal_stops_the_driver_re_paying_it() -> None:
    """After one refusal the next request on that selector asks at standard
    speed from the start (F1): no doomed fast attempt at every call boundary."""
    client = _FastThenStandard(ProviderError(429, "Usage credits are required for fast mode."))
    auth = FakeAuth({"anthropic": ["k1"]})
    route_state = FailoverRouteState()

    async def client_for(spec: ModelSpec) -> Any:
        return client

    for _ in range(2):
        async for _event in stream_with_failover(
            _fast_request(),
            auth,
            {"retry": {"enabled": True, "maxRetries": 3}},
            client_for,
            route_state=route_state,
        ):
            pass
    assert client.attempts == [(True, "k1"), (False, "k1"), (False, "k1")]

    # `/fast on` again clears the latch, so the driver re-asks.
    route_state.forget_fast_refusal()
    async for _event in stream_with_failover(
        _fast_request(),
        auth,
        {"retry": {"enabled": True, "maxRetries": 3}},
        client_for,
        route_state=route_state,
    ):
        pass
    assert client.attempts[-2:] == [(True, "k1"), (False, "k1")]


async def test_an_isolated_errand_recovers_silently_without_latching() -> None:
    """Naming/compaction must not move session state (the cascade's own rule),
    so an errand that hits the refusal retries at standard and records nothing."""
    client = _FastThenStandard(ProviderError(429, "Usage credits are required for fast mode."))
    auth = FakeAuth({"anthropic": ["k1"]})
    route_state = FailoverRouteState()
    refusals: list[Any] = []
    route_state.on_fast_refused = lambda s, m: refusals.append((s, m))

    async def client_for(spec: ModelSpec) -> Any:
        return client

    request = _fast_request().model_copy(update={"isolated": True})
    got = [
        e
        async for e in stream_with_failover(
            request, auth, {"retry": {"enabled": True}}, client_for, route_state=route_state
        )
    ]
    assert len(got) == 2
    assert client.attempts == [(True, "k1"), (False, "k1")]
    assert not route_state.fast_refused and refusals == []


async def test_a_refusal_does_not_occupy_the_reported_error_slot() -> None:
    """A refusal being recovered from must not be what the user is shown when
    the standard-speed retry then dies of something else (review nit)."""
    refusal = ProviderError(429, "Usage credits are required for fast mode.")
    real = ProviderError(400, "max_tokens must be positive")

    class _Client:
        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, request: ChatRequest, api_key: Any, oauth_access: Any = None):
            self.calls += 1
            raise refusal if request.model.fast_mode else real
            yield  # pragma: no cover - makes this an async generator

    client = _Client()

    async def client_for(spec: ModelSpec) -> Any:
        return client

    with pytest.raises(ProviderError) as info:
        async for _e in stream_with_failover(
            _fast_request(),
            FakeAuth({"anthropic": ["k1"]}),
            {"retry": {"enabled": True}},
            client_for,
        ):
            pass
    assert "max_tokens" in str(info.value)
    assert "fast mode" not in str(info.value)


async def test_the_openai_context_rebind_keeps_the_standard_speed_clamp() -> None:
    """Round-5 F15: the per-attempt OpenAI context rebind (#631) must not
    restore `fast_mode` onto the retry.

    The rebind rewrote `current_request.model` from the unclamped route
    `spec`, so a refused fast request re-asked for fast on its "standard"
    retry, was refused again, and spun with no attempt counter and no sleep
    (15,592 attempts in 8 s on the reproduction). Anthropic never takes the
    rebind, which is why the anthropic-only driver tests above stayed green.
    """
    client = _FastThenStandard(ProviderError(400, "Unsupported service_tier: priority"))
    auth = FakeAuth({"openai": ["k1"]})
    route_state = FailoverRouteState()

    async def client_for(spec: ModelSpec) -> Any:
        return client

    got = await asyncio.wait_for(
        _collect(
            stream_with_failover(
                _fast_request("openai", "gpt-5.4"),
                auth,
                {"retry": {"enabled": True, "maxRetries": 3}},
                client_for,
                route_state=route_state,
            )
        ),
        timeout=10,
    )
    assert [type(e).__name__ for e in got if not type(e).__name__.startswith("StreamModel")] == [
        "StreamTextDelta",
        "StreamEndEvent",
    ]
    assert client.attempts == [(True, "k1"), (False, "k1")], "one refusal, one standard retry"
    assert route_state.fast_refused_for("openai/gpt-5.4")

    # And the latch survives the rebind on the NEXT request too.
    async for _e in stream_with_failover(
        _fast_request("openai", "gpt-5.4"),
        auth,
        {"retry": {"enabled": True, "maxRetries": 3}},
        client_for,
        route_state=route_state,
    ):
        pass
    assert client.attempts[-1] == (False, "k1")
    assert len(client.attempts) == 3


async def _collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [event async for event in stream]


# ---------------------------------------------------------------------------
# Pinned-child fallback integrity
# ---------------------------------------------------------------------------
#
# A child launched on a resolved model is PINNED to it: failover must hold the
# pin (one capped probation re-ask per credential, same-family descent order,
# and a visible failure instead of a silent cross-vendor substitution) — and
# must do NONE of that for an unpinned route. The policy semantics are written
# down in docs/design/pinned-subagent-fallback.md.

_PIN = "anthropic/claude-sonnet-5-5"


class _OrderTrackingAuth(FakeAuth):
    """FakeAuth that logs rotations into the scenario's shared event list.

    The ordering assertions (probation BEFORE rotation, rotation BEFORE any
    other provider's selector) need both mechanisms on ONE timeline, and the
    client factory cannot see rotations.
    """

    def __init__(self, keys: dict[str, list[str]], events: list[str]) -> None:
        super().__init__(keys)
        self._events = events

    def rotate_sibling(
        self,
        provider: str,
        session_id: str | None,
        error: Any,
        api_key: str | None = None,
        *,
        model_id: str = "",
    ) -> bool:
        self._events.append(f"rotate:{api_key}")
        return super().rotate_sibling(provider, session_id, error, api_key, model_id=model_id)


def _pinned_state(selector: str = _PIN) -> FailoverRouteState:
    state = FailoverRouteState()
    state.launch_pin = selector
    return state


async def test_pinned_usage_refusal_earns_a_capped_probation_re_ask_per_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1/P1: ONE refused call must not descend the waterfall on a pinned route.

    The spike this reproduces: with a 45s advertised reset the attempt
    sequence was ``['anthropic/claude-sonnet-5-5', 'deepseek/deepseek-flash']``
    — one attempt, zero retries, and the walk pinned the child to another
    vendor's model for its whole run. On a PINNED route the same refusal now
    earns one bounded same-credential re-ask PER CREDENTIAL (wait = the
    advertised 45s, capped at 60s, floored by the existing backoff) BEFORE
    rotation, and the walk that follows descends in same-family order.

    The settings below pin the STRICT ``retry.pinnedFallback: same-family``
    opt-in EXPLICITLY — this test was written for the strict default and
    keeps covering the strict policy; the shipped default descends the
    cross-vendor hop last and is covered by its own tests.
    """
    events: list[str] = []
    sleeps: list[int] = []

    def pinned_call(request: ChatRequest, api_key: str | None, oauth_access: Any = None):
        events.append(f"call:{api_key}")
        raise ProviderError(429, "quota reset pending", retryable=True, retry_after_ms=45_000)

    async def client_for(spec: ModelSpec) -> Any:
        events.append(f"ask:{spec.provider}/{spec.model_id}")
        if spec.model_id == "claude-sonnet-5-5":
            return _FnClient(pinned_call)
        return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    async def record_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", record_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "pinnedFallback": "same-family",
            # Cross-vendor FIRST in config, same-vendor second: the descent
            # must reorder to the same-vendor target, and the strict policy
            # must keep the cross-vendor one out entirely.
            "fallbackChains": {
                "default": ["deepseek/deepseek-flash", "openrouter/anthropic/claude-opus-5"]
            },
        }
    }
    auth = _OrderTrackingAuth(
        {"anthropic": ["ka1", "ka2"], "deepseek": ["kd1"], "openrouter": ["ko1"]}, events
    )

    got = await _collect(
        stream_with_failover(
            _request("anthropic", "claude-sonnet-5-5"),
            auth,
            settings,
            client_for,
            route_state=_pinned_state(),
        )
    )

    # Probation BEFORE rotation: the first credential is re-asked once with
    # the advertised (capped) wait before any rotation is attempted.
    assert events[:3] == [f"ask:{_PIN}", "call:ka1", "call:ka1"], events
    # …and each credential gets exactly one such re-ask (two calls), then
    # rotates.
    assert events.count("call:ka1") == 2 and events.count("call:ka2") == 2
    assert events.index("rotate:ka1") < events.index("call:ka2")
    # Rotation was attempted BEFORE any other provider's selector was asked.
    first_other_selector = next(
        i for i, entry in enumerate(events) if entry.startswith("ask:") and _PIN not in entry
    )
    assert events.index("rotate:ka1") < first_other_selector
    assert events.index("rotate:ka2") < first_other_selector
    # No cross-vendor selector was ever asked; the same-vendor target served.
    assert "deepseek/deepseek-flash" not in " ".join(events)
    assert events[first_other_selector] == "ask:openrouter/anthropic/claude-opus-5"
    # The waits are the advertised 45s (not the raw multi-hour mis-size, not
    # zero), one per credential.
    assert sleeps == [45_000, 45_000]
    assert any(isinstance(e, StreamTextDelta) and e.delta == "ok" for e in got)


async def test_pinned_probation_caps_a_multi_hour_reset_then_treats_it_as_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 3h advertised reset cannot clear while the child runs: ONE capped
    re-ask (60s), then the refusal is spent — per credential — and the walk
    descends same-family instead of crossing vendors."""
    events: list[str] = []
    sleeps: list[int] = []

    def pinned_call(request: ChatRequest, api_key: str | None, oauth_access: Any = None):
        events.append(f"call:{api_key}")
        raise ProviderError(
            429, "quota reset in 3 hours", retryable=True, retry_after_ms=3 * 3_600_000
        )

    async def client_for(spec: ModelSpec) -> Any:
        events.append(f"ask:{spec.provider}/{spec.model_id}")
        if spec.model_id == "claude-sonnet-5-5":
            return _FnClient(pinned_call)
        return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    async def record_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", record_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "fallbackChains": {"default": ["openrouter/anthropic/claude-opus-5"]},
        }
    }
    auth = _OrderTrackingAuth({"anthropic": ["ka1"], "openrouter": ["ko1"]}, events)

    await _collect(
        stream_with_failover(
            _request("anthropic", "claude-sonnet-5-5"),
            auth,
            settings,
            client_for,
            route_state=_pinned_state(),
        )
    )

    assert events == [
        f"ask:{_PIN}",
        "call:ka1",
        "call:ka1",  # the one capped probation re-ask
        "rotate:ka1",
        "ask:openrouter/anthropic/claude-opus-5",
    ], events
    assert sleeps == [60_000], "the wait is CAPPED at the pin cap, never the raw reset"


async def test_pinned_descent_orders_pin_preserving_then_same_vendor_then_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T2/P2 (STRICT opt-in, pinned explicitly below): the descent order is
    pin-preserving → same-vendor → (refused) cross-vendor. The pin-preserving
    route is asked first even though the cross-vendor target is FIRST in
    config, then the same-vendor sibling; the cross-vendor target is never
    asked at all. The default's cross-vendor-last descent is covered by the
    ``default_*`` tests beside this one."""
    specs_seen: list[str] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        if spec.model_id == "claude-sonnet-5-5":
            # The pin fails everywhere it is served (direct and aggregator),
            # so the descent must reach the same-vendor sibling.
            return ScriptedClient(ProviderError(None, "model unavailable"))
        if spec.provider == "openrouter":
            return ScriptedClient(ProviderError(None, "upstream down"))
        return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "pinnedFallback": "same-family",
            "fallbackChains": {
                "default": [
                    "deepseek/deepseek-flash",
                    "anthropic/claude-opus-5",
                    "openrouter/anthropic/claude-sonnet-5-5",
                ]
            },
        }
    }
    auth = FakeAuth({"anthropic": ["ka1"], "deepseek": ["kd1"], "openrouter": ["ko1"]})

    await _collect(
        stream_with_failover(
            _request("anthropic", "claude-sonnet-5-5"),
            auth,
            settings,
            client_for,
            route_state=_pinned_state(),
        )
    )

    assert specs_seen == [
        _PIN,
        "openrouter/anthropic/claude-sonnet-5-5",  # pin-preserving: same MODEL, other route
        "anthropic/claude-opus-5",  # same-vendor sibling
    ], specs_seen
    assert "deepseek/deepseek-flash" not in specs_seen


async def test_pinned_route_fails_visibly_rather_than_crossing_vendors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T3/P3 (STRICT opt-in, pinned explicitly below): with no same-family
    target that can serve, the strict policy FAILS the child with a legible
    error — the pin, the cause and BOTH remedies — and never asks the
    cross-vendor target."""
    specs_seen: list[str] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        return ScriptedClient(ProviderError(None, "model unavailable"))

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "pinnedFallback": "same-family",
            "fallbackChains": {"default": ["deepseek/deepseek-flash"]},
        }
    }
    auth = FakeAuth({"anthropic": ["ka1"], "deepseek": ["kd1"]})

    with pytest.raises(ProviderError) as caught:
        await _collect(
            stream_with_failover(
                _request("anthropic", "claude-sonnet-5-5"),
                auth,
                settings,
                client_for,
                route_state=_pinned_state(),
            )
        )

    assert "deepseek/deepseek-flash" not in specs_seen, "the pin policy must hold"
    message = str(caught.value)
    assert f"Pin {_PIN} failed" in message
    assert "model unavailable" in message, "the cause is named, not swallowed"
    assert "deepseek/deepseek-flash" in message, "the refused candidate is named by name"
    assert "retry.fallbackChains" in message, "remedy 1"
    assert "set retry.pinnedFallback to allow cross-vendor" in message, "remedy 2"
    # The lead and the vocabulary are LAYOUT constraints, not prose taste
    # (design rounds 1-2, D4/D5): the failed child's dock row paints only its
    # leading cells — a `77 - len(label) - len(role)` span, ~48-58 for typical
    # labels — so remedy 1 must land inside the best case this pins; and the
    # wording speaks the /settings page's words — "hop", never "target"; the
    # choice label "allow cross-vendor", never the raw stored value.
    assert message.index("allow cross-vendor") + len("allow cross-vendor") <= 58
    assert "same-family hop" in message
    assert "target" not in message
    assert "cross-family" not in message


async def test_pinned_route_with_no_chain_still_fails_legibly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F3 (STRICT opt-in, pinned explicitly below): strictness is a property
    of the (pin, policy) pair, not of a chain happening to expand. With NO
    fallbackChains configured, a strictly-pinned child fails with the legible
    refusal — pin, cause, both remedies, and the nothing-configured note —
    where it used to surface the raw provider error with no pin named and no
    way out."""

    def pinned_call(request: ChatRequest, api_key: str | None, oauth_access: Any = None):
        raise ProviderError(429, "quota reset pending", retryable=True, retry_after_ms=45_000)

    async def client_for(spec: ModelSpec) -> Any:
        return _FnClient(pinned_call)

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {"retry": {"baseDelayMs": 1, "pinnedFallback": "same-family"}}
    # ^ no fallbackChains at all
    auth = FakeAuth({"anthropic": ["ka1"]})

    with pytest.raises(ProviderError) as caught:
        await _collect(
            stream_with_failover(
                _request("anthropic", "claude-sonnet-5-5"),
                auth,
                settings,
                client_for,
                route_state=_pinned_state(),
            )
        )

    message = str(caught.value)
    assert f"Pin {_PIN} failed" in message
    assert "quota reset pending" in message, "the cause is named, not swallowed"
    assert "No same-family hop is configured." in message
    assert "retry.fallbackChains" in message and "allow cross-vendor" in message


def test_pinned_family_rank_matrix_round_trips_across_aggregator_routes() -> None:
    """F1: the pin-preserving rank is SYMMETRIC — the same model ranks 0
    whichever side of the comparison the aggregator sits on, so a pin resolved
    THROUGH an aggregator (a ``subagents.models`` tier may name one) can take
    its own model on the direct route instead of being filtered as
    "cross-vendor" and failing. The sibling edges are pinned too: same-vendor
    siblings rank 1 in both directions, and two routes of ONE aggregator whose
    underlying vendors differ rank cross-vendor — the old "same provider"
    read had let that descend silently."""
    from local_operator.providers.failover import (
        PIN_FAMILY_CROSS_VENDOR,
        PIN_FAMILY_SAME_MODEL,
        PIN_FAMILY_SAME_VENDOR,
        pinned_family_rank,
    )

    direct = "anthropic/claude-sonnet-5-5"
    via_openrouter = "openrouter/anthropic/claude-sonnet-5-5"
    via_radient = "radient/anthropic/claude-sonnet-5-5"

    # The round-trip this matrix exists for: same model, rank 0 both ways.
    assert pinned_family_rank(direct, direct) == PIN_FAMILY_SAME_MODEL
    assert pinned_family_rank(direct, via_openrouter) == PIN_FAMILY_SAME_MODEL
    assert pinned_family_rank(via_openrouter, direct) == PIN_FAMILY_SAME_MODEL
    assert pinned_family_rank(via_openrouter, via_radient) == PIN_FAMILY_SAME_MODEL
    # A bare-model aggregator id still counts as the same model both ways
    # (``openrouter/deepseek-chat`` vs ``deepseek/deepseek-chat``).
    assert (
        pinned_family_rank("deepseek/deepseek-chat", "openrouter/deepseek-chat")
        == PIN_FAMILY_SAME_MODEL
    )
    assert (
        pinned_family_rank("openrouter/deepseek-chat", "deepseek/deepseek-chat")
        == PIN_FAMILY_SAME_MODEL
    )
    # Same-vendor siblings, both directions, direct and through an aggregator.
    assert pinned_family_rank(direct, "anthropic/claude-opus-5") == PIN_FAMILY_SAME_VENDOR
    assert (
        pinned_family_rank(direct, "openrouter/anthropic/claude-opus-5") == PIN_FAMILY_SAME_VENDOR
    )
    assert pinned_family_rank(via_openrouter, "anthropic/claude-opus-5") == PIN_FAMILY_SAME_VENDOR
    # Cross-vendor, both directions — including two routes of ONE aggregator
    # whose underlying vendors differ.
    assert pinned_family_rank(direct, "deepseek/deepseek-flash") == PIN_FAMILY_CROSS_VENDOR
    assert pinned_family_rank(via_openrouter, "deepseek/deepseek-flash") == PIN_FAMILY_CROSS_VENDOR
    assert (
        pinned_family_rank(via_openrouter, "openrouter/deepseek/deepseek-chat")
        == PIN_FAMILY_CROSS_VENDOR
    )
    assert (
        pinned_family_rank("openrouter/deepseek/deepseek-chat", via_openrouter)
        == PIN_FAMILY_CROSS_VENDOR
    )


async def test_pinned_aggregator_route_takes_its_own_model_on_the_direct_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1 round-trip, end to end: a child resolved onto an aggregator route
    (``openrouter/anthropic/claude-sonnet-5-5``) whose chain offers the same
    model DIRECTLY must descend onto that route and serve. Before the fix the
    rank only unwrapped the TARGET side, so this pin ranked its own model
    "cross-vendor", the strict filter dropped it, and the child failed with a
    message miscalling the pin's own model a cross-vendor fallback."""
    events: list[str] = []
    sleeps: list[int] = []

    def pinned_call(request: ChatRequest, api_key: str | None, oauth_access: Any = None):
        events.append(f"call:{api_key}")
        raise ProviderError(429, "quota reset pending", retryable=True, retry_after_ms=45_000)

    async def client_for(spec: ModelSpec) -> Any:
        events.append(f"ask:{spec.provider}/{spec.model_id}")
        if spec.provider == "openrouter":
            return _FnClient(pinned_call)
        return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    async def record_sleep(delay_ms: int, signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", record_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "fallbackChains": {"default": ["anthropic/claude-sonnet-5-5"]},
        }
    }
    auth = FakeAuth({"openrouter": ["ko1"], "anthropic": ["ka1"]})

    got = await _collect(
        stream_with_failover(
            _request("openrouter", "anthropic/claude-sonnet-5-5"),
            auth,
            settings,
            client_for,
            route_state=_pinned_state("openrouter/anthropic/claude-sonnet-5-5"),
        )
    )

    # One probation re-ask on the pin, then the SAME model's direct route is
    # asked and serves — no refusal, no cross-vendor hop.
    assert events[:3] == [
        "ask:openrouter/anthropic/claude-sonnet-5-5",
        "call:ko1",
        "call:ko1",
    ], events
    assert events[3] == "ask:anthropic/claude-sonnet-5-5", events
    assert sleeps == [45_000]
    assert any(isinstance(e, StreamTextDelta) and e.delta == "ok" for e in got)


async def test_settle_reason_names_the_failure_kind_and_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T4a/OBSERVABILITY: a fallback activation's settle reason is no longer
    the bare "provider failure" — it names the kind and status, so the
    persisted ``active_model_route`` row can say WHY the route moved."""
    settles: list[tuple[Any, str]] = []

    async def client_for(spec: ModelSpec) -> Any:
        if spec.model_id == "gpt-4o":
            return ScriptedClient(ProviderError(500, "boom", retryable=True))
        return ScriptedClient([StreamEndEvent(stop_reason="stop")])

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 0,
            "fallbackChains": {"default": ["anthropic/claude-x"]},
        }
    }
    auth = FakeAuth({"openai": ["k1"], "anthropic": ["k2"]})
    state = FailoverRouteState()
    state.on_settle = lambda target, reason: settles.append((target, reason))

    await _collect(stream_with_failover(_request(), auth, settings, client_for, route_state=state))

    assert settles == [
        (FallbackTarget("anthropic/claude-x", None), "provider failure: transient HTTP 500")
    ], settles


_OWNER_PIN = "anthropic/claude-fixture"
_OWNER_SIBLING = "openrouter/anthropic/claude-sibling"
_OWNER_FALLBACK = "zai/glm-5.3"


class _OwnerBroker:
    """The typed broker edge only: no link traffic or provider credentials."""

    self_device = "fixture-holder"
    grants = placement = None

    def __init__(self) -> None:
        self.code = "owner_offline"
        self.lapsed = False
        self.owner = "fixture-owner"
        self.seen: dict[str, float] = {}
        self.asks: list[str] = []
        self.eligible = True
        self.fenced = False
        self.state = SimpleNamespace(held_policy_refusal=lambda _key, _owner: self.fenced)

    def should_borrow(self, key: str) -> bool:
        return self.eligible and key == "anthropic"

    def self_membership_active(self) -> bool:
        return True

    def owner_of(self, key: str) -> str:
        return self.owner if key == "anthropic" else ""

    def owner_label(self, key: str) -> str:
        return self.owner_of(key)

    def owner_seen_at(self, owner: str) -> float | None:
        return self.seen.get(owner)

    async def grant_async(self, key: str, *, model_id: str = "", **_: Any) -> BrokerError:
        self.asks.append(model_id)
        # The broker's prose is deliberately indistinguishable across causes.
        # The held slot can lapse only on the first (OAuth) lookup.
        refusal = BrokerError(self.code, "fixture broker sentence", key, self.owner)
        if self.code == "quota_blocked":
            refusal.retry_after_ms = 180_000
        if self.lapsed and len(self.asks) == 1:
            setattr(refusal, "held_lapse", "hold")
        return refusal


@pytest.fixture
def owner_route_auth(tmp_path) -> Any:
    broker = _OwnerBroker()
    local = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        local.upsert_credential("zai", {"key": "fixture", "source": "login"})
        yield broker, local, MeshAwareAuthStore(local, mesh=cast(Any, broker), config_dir=tmp_path)
    finally:
        local.close()


@pytest.mark.parametrize("decision", ["lapsed", "absent", "denied"])
async def test_client_marks_only_the_admitted_lapsed_slot(tmp_path, decision: str) -> None:
    from local_operator.network.credentials.client import MeshCredentialClient

    # Exercise the actual held selector, without any Grant, token, link or
    # live policy store. The doubles supply only the slot clock and verdict.
    broker = _OwnerBroker()
    key = "anthropic"
    held = SimpleNamespace(
        hold_end_ms=lambda _cap, _clock: 0,
        credential_ref=SimpleNamespace(owner_device=broker.owner),
    )
    drops: list[tuple[str, ...]] = []
    policy = SimpleNamespace(
        transaction=lambda: contextlib.nullcontext({}), code=lambda *_: "", deny=lambda *_: None
    )
    client: Any = SimpleNamespace(
        root=tmp_path,
        grants=SimpleNamespace(
            invalidate_policy=lambda *_, **_kw: False,
            peek=lambda *_: None if decision == "absent" else held,
            drop=lambda *slot: drops.append(slot),
        ),
        owner_of=broker.owner_of,
        _self_membership_active=lambda: True,
        _policy=lambda: policy,
        _hold_admission=lambda *_: ("consent_withdrawn" if decision == "denied" else "", None),
        _bridge_ancestor_hold=lambda *_: "",
        _revoke_dropped_github=lambda _: None,
        _retire_held=lambda *_: None,
        _held_receipts={},
        _policy_error=lambda k, code: BrokerError(code, key=k),
        _lapse_bound=lambda *_: "cap",
        _note_held_lapsed=lambda *_, **_kw: None,
    )
    refusal = BrokerError("owner_offline", key=key, owner_device=broker.owner)
    out = MeshCredentialClient._held_or(client, refusal, key, "fixture-slot", force_refresh=False)
    assert isinstance(out, BrokerError)
    assert out.code == ("consent_withdrawn" if decision == "denied" else refusal.code)
    assert getattr(out, "held_lapse", "") == ("cap" if decision == "lapsed" else "")
    assert "held_lapse" not in out.to_detail()
    assert drops == {"lapsed": [(key, "fixture-slot")], "absent": [], "denied": [(key,)]}[decision]


@pytest.mark.parametrize(
    ("code", "lapsed", "expected"),
    [
        pytest.param("owner_offline", True, "hold has ended", id="lapsed"),
        pytest.param("owner_unreachable", False, "no usable held credential", id="no-hold"),
        pytest.param("quota_blocked", False, "provider failure: quota", id="quota"),
        pytest.param("not_a_holder", False, "provider failure: unknown", id="deny"),
        pytest.param("local_missing", False, "no credential configured", id="local-missing"),
    ],
)
async def test_pinned_no_dispatch_reason_comes_from_current_typed_resolve(
    owner_route_auth,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    lapsed: bool,
    expected: str,
) -> None:
    broker, _local, auth = owner_route_auth
    broker.code, broker.lapsed = code, lapsed
    broker.eligible = code != "local_missing"
    if code == "owner_unreachable":
        from local_operator.network.credentials import effective

        # Provider rejection writes this same timestamp. It proves neither a
        # lapsed hold nor that this resolve's session was ever served by one.
        monkeypatch.setitem(
            effective._receipts,
            (str(tmp_path), "anthropic"),
            effective.EffectiveAccess("held_offline", owner=broker.owner),
        )
        effective.note_held_dropped(tmp_path, "anthropic")
    state = _pinned_state(_OWNER_PIN)
    settled: list[str] = []
    state.on_settle = lambda _target, reason: settled.append(reason)
    primary = ScriptedClient(AssertionError("no credential must not dispatch"))
    fallback = ScriptedClient([StreamEndEvent(stop_reason="stop")])
    result = await _collect(
        stream_with_failover(
            _request("anthropic", "claude-fixture"),
            auth,
            {"retry": {"fallbackChains": {"default": [_OWNER_FALLBACK]}}},
            lambda spec: primary if spec.provider == "anthropic" else fallback,
            session_id="fixture-child",
            route_state=state,
        )
    )
    assert primary.calls == 0 and fallback.calls == 1
    assert isinstance(result[-1], StreamEndEvent)
    [reason] = settled
    assert expected in reason
    assert "fixture-owner" not in reason and "fixture broker sentence" not in reason
    if code in {"owner_offline", "owner_unreachable"}:
        assert "owner is unreachable" in reason
        assert state.quota_pinned is False
    else:
        assert "unreachable" not in reason and "hold has ended" not in reason
        assert state.quota_pinned is (code == "quota_blocked")


@pytest.mark.parametrize("inventory", ["empty", "missing-handle", "unreadable"])
async def test_fresh_child_does_not_inherit_shared_broker_reason(
    owner_route_auth, monkeypatch: pytest.MonkeyPatch, inventory: str
) -> None:
    broker, local, auth = owner_route_auth
    client = ScriptedClient([StreamEndEvent(stop_reason="stop")])
    settings = {"retry": {"fallbackChains": {"default": [_OWNER_FALLBACK]}}}

    async def settle(session_id: str) -> str:
        state = _pinned_state(_OWNER_PIN)
        await _collect(
            stream_with_failover(
                _request("anthropic", "claude-fixture"),
                auth,
                settings,
                lambda _spec: client,
                session_id=session_id,
                route_state=state,
            )
        )
        return state.active_reason

    assert "owner is unreachable" in await settle("old-sibling")
    assert auth.no_credential_reason("anthropic") == "fixture broker sentence"
    asks = list(broker.asks)
    broker.eligible = False
    if inventory != "empty":

        def unavailable(provider: str, *, include_disabled: bool = False) -> None:
            assert provider == "anthropic" and include_disabled
            if inventory == "unreadable":
                raise OSError("fixture inventory unavailable")

        monkeypatch.setattr(local, "current_credential_ids", unavailable)
    reason = await settle("fresh-sibling")
    if inventory == "empty":
        assert "no credential configured" in reason
    else:
        assert reason.startswith("provider failure: unknown")
    assert "fixture broker sentence" not in reason and "owner is unreachable" not in reason
    assert list(broker.asks) == asks
    assert auth.no_credential_reason("anthropic") == "fixture broker sentence"


async def test_opt_in_cross_vendor_descent_is_recorded_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P4 loudness: under ``retry.pinnedFallback: cross-family`` a pinned child
    MAY cross vendors, and the settle reason says so."""
    settles: list[tuple[Any, str]] = []

    async def client_for(spec: ModelSpec) -> Any:
        if spec.model_id == "claude-sonnet-5-5":
            return ScriptedClient(ProviderError(None, "model unavailable"))
        return ScriptedClient([StreamEndEvent(stop_reason="stop")])

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 0,
            "pinnedFallback": "cross-family",
            "fallbackChains": {"default": ["deepseek/deepseek-flash"]},
        }
    }
    auth = FakeAuth({"anthropic": ["ka1"], "deepseek": ["kd1"]})
    state = _pinned_state()
    state.on_settle = lambda target, reason: settles.append((target, reason))

    await _collect(
        stream_with_failover(
            _request("anthropic", "claude-sonnet-5-5"),
            auth,
            settings,
            client_for,
            route_state=state,
        )
    )

    assert settles and settles[0][0] == FallbackTarget("deepseek/deepseek-flash", None)
    assert "cross-vendor descent for pinned anthropic/claude-sonnet-5-5" in settles[0][1]


async def test_default_pinned_child_descends_cross_vendor_last_and_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SHIPPED default (no ``retry.pinnedFallback`` key) walks the chain:
    family-first, cross-vendor last, and the descent is recorded.

    The 2026-09-30 incident shape: the pin's credential is unusable, the
    chain holds a same-vendor sibling that also cannot serve and a
    cross-vendor hop that can. Under the strict default this child died
    instantly beside a working hop; under the default it walks — same-vendor
    sibling BEFORE the cross-vendor hop even though the chain lists the
    cross-vendor one first — and the settle reason must carry the descent
    clause, which is the disclosure the default is traded on."""
    specs_seen: list[str] = []
    settles: list[tuple[Any, str]] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        if spec.model_id in ("claude-sonnet-5-5", "claude-opus-5"):
            return ScriptedClient(ProviderError(None, "model unavailable"))
        return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 0,
            # NO ``pinnedFallback`` key: the shipped default is under test.
            # Cross-vendor FIRST in config; ordering must still hold the
            # same-vendor sibling in front of it.
            "fallbackChains": {"default": ["deepseek/deepseek-flash", "anthropic/claude-opus-5"]},
        }
    }
    auth = FakeAuth({"anthropic": ["ka1"], "deepseek": ["kd1"]})
    state = _pinned_state()
    state.on_settle = lambda target, reason: settles.append((target, reason))

    got = await _collect(
        stream_with_failover(
            _request("anthropic", "claude-sonnet-5-5"),
            auth,
            settings,
            client_for,
            route_state=state,
        )
    )

    assert specs_seen == [
        _PIN,
        "anthropic/claude-opus-5",
        "deepseek/deepseek-flash",
    ], specs_seen
    assert any(isinstance(event, StreamTextDelta) and event.delta == "ok" for event in got)
    # The LAST settle is the cross-vendor descent itself: the same-vendor hop
    # settled first (the pin→sibling edge), then the sibling→cross-vendor edge
    # carries the clause this default is traded on.
    assert settles[-1][0] == FallbackTarget("deepseek/deepseek-flash", None)
    assert "cross-vendor descent for pinned anthropic/claude-sonnet-5-5" in settles[-1][1]
    # ... and the same-vendor edge before it did NOT claim a cross-vendor
    # descent.
    assert "cross-vendor" not in settles[0][1], settles


async def test_default_pinned_exhaustion_fails_legibly_with_hops_tried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SHIPPED default's exhausted walk names the hops it tried.

    Every configured hop fails; the child must fail with the NEW legible copy
    — pin, cause, the hops by name, and the remedy — never the strict refusal
    it used to print (which blamed a policy that no longer filtered
    anything) and never a bare provider error. The hop list is asserted
    against the selectors the walk actually ATTEMPTED, because the copy's
    claim is "Every configured hop was tried"."""
    specs_seen: list[str] = []

    async def client_for(spec: ModelSpec) -> Any:
        specs_seen.append(f"{spec.provider}/{spec.model_id}")
        return ScriptedClient(ProviderError(None, "model unavailable"))

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "fallbackChains": {"default": ["anthropic/claude-opus-5", "deepseek/deepseek-flash"]},
        }
    }
    auth = FakeAuth({"anthropic": ["ka1"], "deepseek": ["kd1"]})

    with pytest.raises(ProviderError) as caught:
        await _collect(
            stream_with_failover(
                _request("anthropic", "claude-sonnet-5-5"),
                auth,
                settings,
                client_for,
                route_state=_pinned_state(),
            )
        )

    message = str(caught.value)
    assert f"Pin {_PIN} failed; add another hop or fix credentials." in message
    assert "Last failure: unknown: model unavailable." in message
    attempted_hops = specs_seen[1:]
    assert attempted_hops == ["anthropic/claude-opus-5", "deepseek/deepseek-flash"], specs_seen
    hops_list = ", ".join(attempted_hops)
    assert f"Every configured hop was tried and could not serve it: {hops_list}." in message
    assert "retry.fallbackChains" in message, "the remedy names the config key"
    assert "refused by retry.pinnedFallback" not in message, "no stale strict blame"
    assert "allow cross-vendor" not in message, "the strict copy's remedy is not this one"
    # Layout: the remedy's leading phrase must land in the dock row's span.
    assert message.index("add another hop") + len("add another hop") <= 58


async def test_default_pinned_no_chain_fails_legibly_new_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SHIPPED default with no chain: legible, and pointing at the key.

    A pinned child with no ``fallbackChains`` under the default cannot
    descend anywhere, and the failure must say that — not print the strict
    copy about same-family hops (no policy refusal happened here) and never
    a bare provider error."""

    async def client_for(spec: ModelSpec) -> Any:
        return ScriptedClient(ProviderError(None, "model unavailable"))

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {"retry": {"baseDelayMs": 1}}  # no fallbackChains at all

    with pytest.raises(ProviderError) as caught:
        await _collect(
            stream_with_failover(
                _request("anthropic", "claude-sonnet-5-5"),
                FakeAuth({"anthropic": ["ka1"]}),
                settings,
                client_for,
                route_state=_pinned_state(),
            )
        )

    message = str(caught.value)
    assert f"Pin {_PIN} failed; add a hop to retry.fallbackChains." in message
    assert "Last failure: unknown: model unavailable." in message
    assert "No fallback hop is configured." in message
    assert "Fix:" not in message, "the lead already carries the remedy (design review D6)"
    assert "same-family" not in message, "no strict-policy copy under the default"
    assert message.index("add a hop") + len("add a hop") <= 58


async def test_pinned_fallback_disabled_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``retry.modelFallback: false``: the walk stays on the pin, and an
    exhausted pinned child names the switch by its /settings row LABEL
    (**Model fallback**) with the remedy inside the dock row's leading cells
    — not a bare provider error (the shape it used to get), and not the raw
    stored key (design review round 1, D2)."""

    async def client_for(spec: ModelSpec) -> Any:
        return ScriptedClient(ProviderError(None, "model unavailable"))

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "modelFallback": False,
            "fallbackChains": {"default": ["deepseek/deepseek-flash"]},
        }
    }
    auth = FakeAuth({"anthropic": ["ka1"], "deepseek": ["kd1"]})

    with pytest.raises(ProviderError) as caught:
        await _collect(
            stream_with_failover(
                _request("anthropic", "claude-sonnet-5-5"),
                auth,
                settings,
                client_for,
                route_state=_pinned_state(),
            )
        )

    message = str(caught.value)
    assert (
        f"Pin {_PIN} failed; turn fallback on in /settings (Model fallback),"
        " or fix the pinned model." in message
    )
    assert "Last failure: unknown: model unavailable." in message
    assert "retry.modelFallback" not in message, "the row label, not the raw key"
    # Design review round 1, D2: the remedy must land in the dock row's span.
    assert message.index("turn fallback on") + len("turn fallback on") <= 58


async def test_pinned_child_with_retry_disabled_fails_legibly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``retry.enabled: false`` + a pin: the retry-disabled fast path raises
    the same legible failure shape as the walk tail, naming the /settings row
    by label — never the bare provider error a pinned child used to get.

    Agent review round 1, F1 / QA round 1, Q-1: with the whole cascade off
    the walk's tail is unreachable (the fast path raises first), so the
    pinned-child contract is honoured AT the fast path."""

    async def client_for(spec: ModelSpec) -> Any:
        return ScriptedClient(ProviderError(None, "model unavailable"))

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "enabled": False,
            "fallbackChains": {"default": ["deepseek/deepseek-flash"]},
        }
    }

    with pytest.raises(ProviderError) as caught:
        await _collect(
            stream_with_failover(
                _request("anthropic", "claude-sonnet-5-5"),
                FakeAuth({"anthropic": ["ka1"]}),
                settings,
                client_for,
                route_state=_pinned_state(),
            )
        )

    message = str(caught.value)
    assert message.startswith(f"Pin {_PIN} failed; turn fallback on")
    assert "(Retry failed calls)" in message, "the switch's /settings label, not its key"
    assert "retry.enabled" not in message
    assert "Last failure: unknown: model unavailable." in message
    assert caught.value.__cause__ is not None, "the original failure stays chained"
    assert message.index("turn fallback on") + len("turn fallback on") <= 58


async def test_pinned_retry_disabled_transport_failure_is_legible_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The transport-error fast path wraps too: a timeout-shaped failure on a
    pinned route with ``retry.enabled: false`` raises the same legible copy
    (agent review round 1, F1), quoting the wrapped diagnosis."""

    async def client_for(spec: ModelSpec) -> Any:
        return ScriptedClient(TimeoutError("read stalled"))

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {"retry": {"baseDelayMs": 1, "enabled": False}}

    with pytest.raises(ProviderError) as caught:
        await _collect(
            stream_with_failover(
                _request("anthropic", "claude-sonnet-5-5"),
                FakeAuth({"anthropic": ["ka1"]}),
                settings,
                client_for,
                route_state=_pinned_state(),
            )
        )

    message = str(caught.value)
    assert message.startswith(f"Pin {_PIN} failed; turn fallback on")
    assert "(Retry failed calls)" in message
    assert "Last failure: timeout: TimeoutError: read stalled." in message


@pytest.mark.parametrize(
    "error, expected",
    [
        (ProviderError(None, "model unavailable"), "model unavailable"),
        (
            ProviderError(
                429, "quota reset pending", retryable=True, kind="quota", retry_after_ms=45_000
            ),
            "rate limit or quota exceeded (HTTP 429, retry in 45s): quota reset pending",
        ),
    ],
)
async def test_unpinned_retry_disabled_raises_the_bare_error_unchanged(
    monkeypatch: pytest.MonkeyPatch, error: ProviderError, expected: str
) -> None:
    """NEGATIVE CONTROL for the fast-path wrap: with no pin marker the
    retry-disabled raises stay exactly what they were — the bare provider
    error, no pin, no /settings copy."""

    async def client_for(spec: ModelSpec) -> Any:
        return ScriptedClient(error)

    async def no_sleep(delay_ms: int, signal: Any) -> None:
        return None

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", no_sleep)

    settings = {"retry": {"baseDelayMs": 1, "enabled": False}}

    with pytest.raises(ProviderError) as caught:
        await _collect(
            stream_with_failover(
                _request("anthropic", "claude-sonnet-5-5"),
                FakeAuth({"anthropic": ["ka1"]}),
                settings,
                client_for,
                route_state=FailoverRouteState(),  # UNPINNED
            )
        )

    assert str(caught.value) == expected
    assert not str(caught.value).startswith("Pin")


async def test_unpinned_route_sequences_are_byte_for_byte_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T5/NEGATIVE CONTROL: the pin policies are gated on the MARKER, not on
    a route state existing. The suite's own pinned sequences —
    ``['k1', 'k1', 'k1', 'k2', 'k2', 'k2']`` with five sleeps for a short
    throttle, ``['k1', 'k2']`` with no sleep for a long one — must be
    identical when a route state is present and UNPINNED."""
    short_attempts: list[str | None] = []
    short_sleeps: list[int] = []

    def short_call(request: ChatRequest, api_key: str | None, oauth_access: Any = None):
        short_attempts.append(api_key)
        raise ProviderError(429, "brief throttle", retryable=True, retry_after_ms=5)

    async def record_short(delay_ms: int, signal: Any) -> None:
        short_sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", record_short)

    async def short_client(spec: ModelSpec) -> Any:
        return _FnClient(short_call)

    auth = FakeAuth({"openai": ["k1", "k2"]})
    with pytest.raises(ProviderError):
        await _collect(
            stream_with_failover(
                _request(),
                auth,
                {"retry": {"baseDelayMs": 1, "maxRetries": 10, "fallbackChains": {}}},
                short_client,
                route_state=FailoverRouteState(),  # routed, NOT pinned
            )
        )
    assert short_attempts == ["k1", "k1", "k1", "k2", "k2", "k2"]
    # Four in-place retry sleeps plus ONE loop-back pause — the same contract
    # ``test_short_rate_limit_retries_twice_per_credential`` pins.
    assert len(short_sleeps) == 5 and short_sleeps[-1] == 5

    long_attempts: list[str | None] = []
    long_sleeps: list[int] = []

    def long_call(request: ChatRequest, api_key: str | None, oauth_access: Any = None):
        long_attempts.append(api_key)
        raise ProviderError(429, "quota reset pending", retryable=True, retry_after_ms=600_000)

    async def record_long(delay_ms: int, signal: Any) -> None:
        long_sleeps.append(delay_ms)

    monkeypatch.setattr("local_operator.providers.failover._abortable_sleep", record_long)

    async def long_client(spec: ModelSpec) -> Any:
        return _FnClient(long_call)

    auth2 = FakeAuth({"openai": ["k1", "k2"]})
    with pytest.raises(ProviderError) as excinfo:
        await _collect(
            stream_with_failover(
                _request(),
                auth2,
                {"retry": {"baseDelayMs": 1, "maxRetries": 10, "fallbackChains": {}}},
                long_client,
                route_state=FailoverRouteState(),
            )
        )
    assert excinfo.value.status == 429
    assert long_attempts == ["k1", "k2"], "no probation may leak onto an unpinned route"
    assert long_sleeps == []


@pytest.mark.asyncio
@pytest.mark.parametrize("available,expected", [(True, True), (False, False)])
async def test_quota_blocked_recovers_with_paid_only(
    tmp_path, monkeypatch, available, expected
) -> None:
    from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport

    store = AuthStore(tmp_path / "auth.db")
    row = store.upsert_credential(
        "openai",
        {
            "access": "synthetic",
            "refresh": "synthetic-refresh",
            "expires": int(time.time() * 1000) + 3600000,
            "account_id": "synthetic-account",
            "email": "synthetic@example.test",
        },
    )
    store.block_credential(row.id, "openai", block_ms=60000)

    async def fetch(*args, **kwargs):
        return UsageReport(
            provider="openai",
            limits=[
                UsageLimit(
                    "openai:credits",
                    "Credits",
                    UsageAmount(remaining=10, unit="credits"),
                    paid_fallback=True,
                    available=available,
                ),
            ],
        )

    monkeypatch.setattr("local_operator.providers.usage.fetch_usage", fetch)
    try:
        recovered = await failover_module._recover_quota_blocked(store, "openai", "gpt-codex")
        assert (recovered is not None) is expected
        assert store.is_blocked_for_model(row.id, "openai", "gpt-codex") is not expected
    finally:
        store.close()


class TestAFailureIsAttributedToTheTargetThatProducedIt:
    """The operator's screenshot, at the level where the string is assembled.

    A turn that STARTED on ``anthropic/claude-opus-5-5`` was served by OpenAI
    after Anthropic's quota ran out; OpenAI refused with a ``cyber_policy``
    content filter, and the incident was rendered against Anthropic. Nothing in
    the error carried the target that produced it, so every reporting surface
    fell back to the session's selected model.
    """

    REFUSAL = (
        "cyber_policy: This content was flagged for possible cybersecurity risk. "
        "If this seems wrong, try rephrasing your request. If you're doing authorized "
        "security work that requires more cyber permissive safeguards, apply for "
        "Daybreak access via https://platform.openai.com/settings/organization/"
        "status-and-access before retrying."
    )

    async def _run(self, request: ChatRequest, error: ProviderError) -> ProviderError:
        async def client_for(spec: ModelSpec) -> Any:
            return ScriptedClient(error)

        auth = FakeAuth({request.model.provider: ["k1"]})
        settings = {"retry": {"baseDelayMs": 1, "maxRetries": 0, "fallbackChains": {"default": []}}}
        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(request, auth, settings, client_for):
                pass
        return excinfo.value

    async def test_the_error_carries_the_provider_that_returned_it(self) -> None:
        error = await self._run(
            _request("openai", "gpt-5"), ProviderError(None, self.REFUSAL, retryable=True)
        )
        assert error.selector == "openai/gpt-5"
        assert error.provider == "openai"
        assert error.model == "gpt-5"
        # The walk never left its own entry selector here (the session had
        # already routed onto the fallback), so there is no hop for IT to
        # narrate; the session supplies the selection it moved off.
        assert error.failover_from == ""

    async def test_the_failure_class_survives_the_attribution(self) -> None:
        """``content-filter`` and ``cyber_policy`` are the diagnosable part.

        A reader needs to know a retry on this model fails identically, so the
        attribution is a PREFIX in ``describe()`` and ``str()`` is untouched.
        """
        error = await self._run(
            _request("openai", "gpt-5"), ProviderError(None, self.REFUSAL, retryable=True)
        )
        assert str(error) == f"transient provider error: {self.REFUSAL}"
        assert error.describe() == f"failed on openai/gpt-5: {str(error)}"

    async def test_a_hop_is_named_as_a_hop(self) -> None:
        """A fallback target's error says what it failed over FROM."""
        error = failover_module._attribute_failure(
            ProviderError(None, self.REFUSAL, retryable=True),
            FallbackTarget("openai/gpt-5", None),
            "anthropic/claude-opus-5-5",
        )
        assert error.failover_from == "anthropic/claude-opus-5-5"
        assert error.provenance == (
            "failed on openai/gpt-5 after failing over from anthropic/claude-opus-5-5"
        )

    async def test_a_primary_failure_states_no_hop(self) -> None:
        error = failover_module._attribute_failure(
            ProviderError(None, self.REFUSAL, retryable=True),
            FallbackTarget("anthropic/claude-opus-5-5", None),
            "anthropic/claude-opus-5-5",
        )
        assert error.failover_from == ""
        assert error.provenance == "failed on anthropic/claude-opus-5-5"

    async def test_an_unattributed_error_degrades_to_its_old_text(self) -> None:
        """Nothing constructed outside the walk gains a sentence."""
        error = ProviderError(429, "quota exceeded", retryable=True)
        assert error.selector == ""
        assert error.provenance == ""
        assert error.describe() == str(error)

    async def test_a_mid_stream_failure_from_a_fallback_is_attributed(self) -> None:
        """The arm that raised BEFORE the reported slot was ever offered.

        A fallback that forwarded bytes cannot be retried, so the walk
        re-raises the provider's error directly. That exit skipped `record()`
        entirely and left the error unattributed — the same misattribution,
        one arm further along (agent review round 1, MAJOR 1).
        """

        class _DeltaThenRaise:
            def __init__(self, error: ProviderError) -> None:
                self._error = error

            async def stream(
                self, request: ChatRequest, api_key: str | None, oauth_access: Any = None
            ):
                # A TEXT delta, not a start event: ``_RETRY_SAFE_STREAM_EVENTS``
                # lets the walk replay a stream whose only output is acceptance,
                # and this arm is specifically the one the caller has SEEN.
                yield StreamTextDelta(delta="The answer so far")
                raise self._error

        refusal = ProviderError(None, self.REFUSAL, retryable=True)

        def client_for(spec: ModelSpec) -> Any:
            if spec.model_id == "gpt-5":
                return _DeltaThenRaise(refusal)
            return ScriptedClient(ProviderError(429, "quota exceeded", retryable=True))

        auth = FakeAuth({"anthropic": ["k1"], "openai": ["k2"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {"default": ["openai/gpt-5"]},
            }
        }
        with pytest.raises(ProviderError) as excinfo:
            async for _ in stream_with_failover(
                _request("anthropic", "claude-opus-5-5"), auth, settings, client_for
            ):
                pass

        error = excinfo.value
        assert error.selector == "openai/gpt-5"
        assert error.failover_from == "anthropic/claude-opus-5-5"
        assert "cyber_policy" in str(error)


def _anthropic_final_answer_sse() -> bytes:
    """The owner probe's positive control must end a turn, not request a tool."""
    return (
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_fixture"}}\n\n'
        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
        b'"content_block":{"type":"text","text":""}}\n\n'
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"fixture"}}\n\n'
        b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
        b'event: message_delta\ndata: {"type":"message_delta",'
        b'"delta":{"stop_reason":"end_turn"}}\n\n'
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )


def _owner_probe_responses_sse(outcome: str) -> bytes:
    frames: list[dict[str, Any]] = [
        {"type": "response.created", "response": {"id": "resp_fixture"}}
    ]
    if outcome != "empty-completion":
        text = " \t " if outcome == "whitespace" else "fixture"
        frames.append({"type": "response.output_text.delta", "delta": text})
    if outcome == "refused":
        frames.append({"type": "response.refusal.delta", "delta": "fixture refusal"})
    response: dict[str, Any] = {"id": "resp_fixture", "model": "gpt-4o-fixture"}
    if outcome == "incomplete":
        response["incomplete_details"] = {"reason": "max_output_tokens"}
        frames.append({"type": "response.incomplete", "response": response})
    elif outcome == "retry-empty":
        response["error"] = {"code": "server_error", "message": "fixture interruption"}
        frames.append({"type": "response.failed", "response": response})
    elif outcome != "missing-completion":
        frames.append({"type": "response.completed", "response": response})
    return "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames).encode()


@pytest.mark.parametrize(
    ("provider", "outcome"),
    [
        ("openrouter", "empty"),
        ("openrouter", "blank-chunk"),
        ("openrouter", "opener-eof"),
        ("openrouter", "partial-eof"),
        ("openrouter", "partial-done"),
        ("openrouter", "finish-eof"),
        ("openrouter", "empty-completion"),
        ("openrouter", "whitespace"),
        ("openrouter", "reasoning-only"),
        ("openrouter", "text-cutoff"),
        ("openrouter", "tool-cutoff"),
        ("openrouter", "tool-only"),
        ("openrouter", "text-with-tool-stop"),
        ("openrouter", "failed-terminal"),
        ("openrouter", "served"),
        ("anthropic", "empty"),
        ("anthropic", "partial-eof"),
        ("anthropic", "tool-round"),
        ("anthropic", "served"),
        ("openai", "served"),
        ("openai", "incomplete"),
        ("openai", "refused"),
        ("openai", "missing-completion"),
        ("openai", "whitespace"),
        ("openai", "retry-empty"),
    ],
)
async def test_owner_probe_requires_affirmative_production_stream(
    provider: str, outcome: str
) -> None:
    from tests.unit.providers.test_clients import _anthropic_sse

    retry_empty = outcome == "retry-empty"
    request = ChatRequest(
        model=ModelSpec(
            provider=provider,
            model_id={
                "anthropic": "claude-fixture",
                "openai": "gpt-4o",
                "openrouter": "anthropic/claude-fixture",
            }[provider],
            supports_responses_api=provider == "openai",
        ),
        replayable=retry_empty,
    )
    pin = f"{provider}/{request.model.model_id}"
    route = _pinned_state(pin)
    fallback = FallbackTarget(_OWNER_FALLBACK)
    await route.activate(fallback, "fixture owner unavailable", cooldown_ms=60_000)
    timeline: list[str] = []
    route.on_settle = lambda target, _: timeline.append("back" if target is None else "fallback")

    async def announce() -> None:
        timeline.append("probe")

    assert route.schedule_primary_probe("fixture owner returned", on_start=announce)
    if outcome == "empty":
        body = b""
    elif outcome == "blank-chunk":
        body = b"data: {}\n\ndata: [DONE]\n\n"
    elif provider == "anthropic":
        body = _anthropic_final_answer_sse() if outcome == "served" else _anthropic_sse()
        if outcome == "partial-eof":
            body = body.split(b"event: message_stop\n", 1)[0]
    elif provider == "openai":
        body = _owner_probe_responses_sse(outcome)
    else:
        delta: dict[str, Any] = {"content": "fixture"}
        if outcome in ("opener-eof", "empty-completion"):
            delta = {"role": "assistant"}
        elif outcome == "whitespace":
            delta = {"content": " \t "}
        elif outcome == "reasoning-only":
            delta = {"reasoning_content": "fixture reasoning"}
        elif outcome in ("tool-cutoff", "tool-only"):
            delta = {}
        if outcome in ("tool-cutoff", "tool-only", "text-with-tool-stop"):
            delta["tool_calls"] = [
                {
                    "index": 0,
                    "id": "call_fixture",
                    "type": "function",
                    "function": {
                        "name": "fixture_tool",
                        "arguments": "{" if outcome == "tool-cutoff" else "{}",
                    },
                }
            ]
        chunk = {
            "id": "fixture-response",
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": {
                        "failed-terminal": "error",
                        "finish-eof": "stop",
                        "empty-completion": "stop",
                        "whitespace": "stop",
                        "reasoning-only": "stop",
                        "text-cutoff": "length",
                        "tool-cutoff": "length",
                        "tool-only": "tool_calls",
                        "text-with-tool-stop": "stop",
                        "served": "stop",
                    }.get(outcome),
                }
            ],
        }
        body = f"data: {json.dumps(chunk)}\n\n".encode()
        if not outcome.endswith("-eof"):
            body += b"data: [DONE]\n\n"

    endpoint = {
        "anthropic": "/messages",
        "openai": "/responses",
        "openrouter": "/chat/completions",
    }[provider]

    def http_response(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and req.url.path.endswith(endpoint)
        assert json.loads(req.content)["model"] == request.model.model_id
        assert route.active == fallback
        timeline.append("POST")
        # The first attempt emits buffered text then fails. A new explicit
        # completion, on the same walk, must not inherit that discarded text.
        content = body
        if retry_empty and timeline.count("POST") == 2:
            content = _owner_probe_responses_sse("empty-completion")
        return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})

    async def run(wire: WireClient) -> AsyncIterator[StreamEvent]:
        async for event in stream_with_failover(
            request,
            FakeAuth({provider: ["fixture"]}),
            {
                "retry": {
                    "baseDelayMs": 1,
                    "maxRetries": int(retry_empty),
                    "fallbackChains": {"default": [_OWNER_FALLBACK]},
                }
            },
            lambda _spec: wire,
            route_state=route,
        ):
            if isinstance(event, StreamEndEvent) and not retry_empty:
                assert route.active == fallback
            yield event

    async with httpx.AsyncClient(transport=httpx.MockTransport(http_response)) as http:
        wire: WireClient
        if provider == "anthropic":
            wire = AnthropicClient(http_client=http)
        elif provider == "openai":
            wire = OpenAICompatClient(
                "https://fixture.invalid/v1",
                openai_api="responses",
                provider=provider,
                http_client=http,
            )
        else:
            wire = OpenAICompatClient(
                "https://openrouter.ai/api/v1", provider=provider, http_client=http
            )
        if outcome == "missing-completion":
            partial: list[StreamEvent] = []
            with pytest.raises(ProviderError, match="ended without a terminal event"):
                async for event in run(wire):
                    partial.append(event)
            assert [e.delta for e in partial if isinstance(e, StreamTextDelta)] == ["fixture"]
            assert not any(isinstance(e, StreamEndEvent) for e in partial)
            assert timeline == ["probe", "POST"] and route.active == fallback
            assert not route.primary_probe_pending
            return

        events = await _collect(run(wire))
        terminal = events[-1]
        assert isinstance(terminal, StreamEndEvent)
        if outcome == "served":
            assert terminal.stop_reason == "stop" and not terminal.error
            assert [e.delta for e in events if isinstance(e, StreamTextDelta)] == ["fixture"]
            assert timeline == ["probe", "POST", "back"] and route.active is None
            if provider == "openai":
                assert terminal.served_model == "gpt-4o-fixture"
                return
            await route.activate(fallback, "fixture owner unavailable again", cooldown_ms=60_000)
            assert route.schedule_primary_probe("fixture owner returned again", on_start=announce)
            # Reuse the decoder: text but no native marker on its next attempt
            # must not inherit the just-settled attempt's receipt.
            body = body.split(b"event: message_stop\n", 1)[0].removesuffix(b"data: [DONE]\n\n")
            retry = await _collect(run(wire))
            assert isinstance(retry[-1], StreamEndEvent)
            assert retry[-1].stop_reason == "stop" and not retry[-1].error
            assert [e.delta for e in retry if isinstance(e, StreamTextDelta)] == ["fixture"]
            assert timeline == ["probe", "POST", "back", "fallback", "probe", "POST"]
            assert route.active == fallback and not route.primary_probe_pending
            return

    assert timeline == (["probe", "POST", "POST"] if retry_empty else ["probe", "POST"])
    assert route.active == fallback and not route.primary_probe_pending
    # The normal adapter outcome did not change. Only the route proof has.
    assert terminal.stop_reason == (
        "toolUse"
        if provider == "anthropic" and body
        else {
            "failed-terminal": "error",
            "incomplete": "length",
            "refused": "refusal",
            "text-cutoff": "length",
            "tool-cutoff": "length",
            "tool-only": "toolUse",
        }.get(outcome, "stop")
    )
    assert bool(terminal.error) == (outcome in ("failed-terminal", "refused"))
    text = [e.delta for e in events if isinstance(e, StreamTextDelta)]
    if outcome == "whitespace":
        assert not "".join(text).strip()
        if provider == "openai":
            assert text == [" \t "]
    else:
        expected_text = outcome in (
            "partial-eof",
            "partial-done",
            "finish-eof",
            "failed-terminal",
            "text-cutoff",
            "text-with-tool-stop",
            "tool-round",
            "incomplete",
            "refused",
        )
        assert bool(text) == expected_text
    if outcome == "reasoning-only":
        reasoning = [e.delta for e in events if isinstance(e, StreamReasoningDelta)]
        assert reasoning == ["fixture reasoning"]
    if outcome in ("tool-cutoff", "tool-only", "text-with-tool-stop", "tool-round"):
        assert any(isinstance(e, StreamToolCallDelta) and e.name for e in events)
    if outcome in ("empty", "blank-chunk", "opener-eof", "empty-completion"):
        starts = [event for event in events if isinstance(event, StreamStartEvent)]
        assert len(starts) == (0 if outcome == "empty" else 1)
        assert any(event.response_id for event in starts) == (
            outcome in ("opener-eof", "empty-completion")
        )


class TestPrimaryProbeBeforeSettle:
    """Probe-before-settle semantics on ``FailoverRouteState`` and ``stream_with_failover``."""

    @pytest.mark.parametrize("episode", ["normal-turn", "empty-probe", "helper-first"])
    async def test_matching_owner_signal_probes_once_at_the_next_message(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch, episode: str
    ) -> None:
        from local_operator.network import store
        from local_operator.network.types import PeerRecord
        from local_operator.session.credential_binding import pinned_binding_snapshot
        from local_operator.session.transcript import Transcript
        from tests.unit.network.test_borrower_grant_reuse import _client, _observe

        mesh = _client(tmp_path, "anthropic")
        _observe(tmp_path, key="anthropic")
        network = store.load(mesh.network_id, tmp_path)
        owner = mesh.owner_of("anthropic")
        relay = PeerRecord(pid=1, device_id=mesh.self_device, instance_id="fixture-relay")
        links: list[dict[str, Any]] = []
        controls: list[str] = []
        observed: list[tuple[str, str]] = []

        def control(_record: PeerRecord, op: str, **fields: Any) -> dict[str, Any]:
            controls.append(op)
            if op == "net_status":
                assert fields == {"refresh": False}
                return {
                    "detail": {
                        "device_id": relay.device_id,
                        "instance_id": relay.instance_id,
                        "links": list(links),
                    }
                }
            assert op == "credential_grant" and fields["session_id"] == "fixture-child"
            refusal = BrokerError("owner_offline", key="anthropic", owner_device=owner)
            return {"detail": refusal.to_detail()}

        monkeypatch.setattr("local_operator.network.store.find_own_relay", lambda root: relay)
        monkeypatch.setattr("local_operator.network.relay.control_request", control)
        monkeypatch.setattr("local_operator.analytics.record_call", lambda *args, **kwargs: None)
        transcript = Transcript(tmp_path / "fixture-child")
        local = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
        local.upsert_credential("zai", {"key": "fixture", "source": "login"})
        auth = MeshAwareAuthStore(local, mesh=mesh, config_dir=tmp_path)
        # The legacy shared reader's unrelated parent receipt is neither proof
        # nor veto for the child's strict, independently attached projection.
        auth.set_binding_reader(lambda _key: SimpleNamespace(owner_device="fixture-parent"))
        parent_stream = create_stream_fn(
            # The production auth factory supplies this facade as an AuthStore.
            cast(AuthStore, auth),
            {
                "retry": {
                    "maxRetries": 0,
                    "usageAwareFallback": False,
                    "fallbackChains": {"default": [_OWNER_FALLBACK]},
                }
            },
            session_id="fixture-parent",
            use_auto_effort=False,
        )
        stream = parent_stream.fork(transcript.directory.name)
        stream.mark_launch_pin(_OWNER_PIN)
        stream.set_pinned_binding_reader(
            lambda sid, key: pinned_binding_snapshot(transcript, sid, key)
        )
        stream.set_notice_handler(lambda text, _kind: observed.append(("notice", text)))
        stream.set_route_handler(
            lambda target, reason: observed.append((target.selector if target else "back", reason))
        )

        def messages_response(req: httpx.Request) -> httpx.Response:
            assert req.method == "POST" and req.url.path.endswith("/messages")
            return httpx.Response(
                200,
                content=b"" if episode == "empty-probe" else _anthropic_final_answer_sse(),
                headers={"content-type": "text/event-stream"},
            )

        http = httpx.AsyncClient(transport=httpx.MockTransport(messages_response))
        primary = AnthropicClient(http_client=http)

        class Client:
            async def stream(
                self,
                request: ChatRequest,
                api_key: str | None,
                oauth_access: OAuthAccess | None = None,
            ) -> AsyncIterator[StreamEvent]:
                selector = f"{request.model.provider}/{request.model.model_id}"
                observed.append(("dispatch", selector))
                assert api_key is not None
                assert stream._route_state.active == FallbackTarget(_OWNER_FALLBACK)
                if selector == _OWNER_PIN:
                    async for event in primary.stream(request, api_key, oauth_access=oauth_access):
                        yield event
                else:
                    yield StreamStartEvent(response_id="fixture-response")
                    yield StreamEndEvent(stop_reason="stop")

        monkeypatch.setattr(stream, "_client_for", lambda _spec: Client())
        request = _request("anthropic", "claude-fixture")

        async def run(purpose: str = "turn") -> None:
            req = request if purpose == "turn" else request.model_copy(update={"purpose": purpose})
            await _collect(stream(req, None))

        def link(**fields: Any) -> dict[str, Any]:
            return {
                "link_id": "fixture-link",
                "network_id": network.network_id,
                "device_id": owner,
                "epoch": network.epoch,
                "phase": "member",
                "alive": True,
                "closing": False,
                "admitted_monotonic_ns": time.monotonic_ns(),
                **fields,
            }

        try:
            stale = link()
            stream.begin_message()
            await run("aside" if episode == "helper-first" else "turn")
            assert ("dispatch", _OWNER_PIN) not in observed and controls
            assert stream._route_state.active == FallbackTarget(_OWNER_FALLBACK)
            asks = controls.count("credential_grant")
            assert asks > 0
            if episode == "helper-first":
                assert stream._route_state.pinned_owner_unavailable is None
                links[:] = [link()]
                stream.begin_message()
                await run()
                assert "net_status" not in controls
                # First ordinary turn establishes its own primary selector and
                # can resolve normally. Only that actual refusal may earn proof.
                assert controls.count("credential_grant") > asks
                assert ("dispatch", _OWNER_PIN) not in observed
                refusal = stream._route_state.pinned_owner_unavailable
                assert refusal is not None and refusal.return_witness is not None
                return

            refusal = stream._route_state.pinned_owner_unavailable
            assert refusal is not None and refusal.return_witness is not None
            row = network.member(owner)
            assert row is not None
            row.last_seen_at = time.time() + 30  # a relayed write isn't link evidence
            store.save(network, tmp_path)
            for invalid in (
                [],
                [stale],
                [dict(stale, closing=True)],
                [link(closing=True)],
                [link(alive=False)],
                [link(network_id="wrong-network")],
                [link(device_id="another-owner")],
                [link(epoch=network.epoch - 1)],
                [link(phase="reconcile")],
                [link(admitted_monotonic_ns=None)],
            ):
                links[:] = invalid
                n = controls.count("net_status")
                stream.begin_message()
                await run()
                assert controls.count("net_status") == n + 1
                assert controls.count("credential_grant") == asks
                assert ("dispatch", _OWNER_PIN) not in observed

            links[:] = [link()]
            n = controls.count("net_status")
            await run()  # another stream from the same user message
            await run("aside")
            assert controls.count("net_status") == n
            local.upsert_credential("anthropic", {"key": "fixture", "source": "login"})
            stream.begin_message()
            await run()
            assert controls.count("net_status") == n + 1
            assert controls.count("credential_grant") == asks
            retry = [
                i
                for i, (kind, text) in enumerate(observed)
                if kind == "notice" and "Retrying" in text
            ]
            assert len(retry) == 1
            primary_dispatch_index = observed.index(("dispatch", _OWNER_PIN))
            assert retry[0] < primary_dispatch_index
            if episode == "empty-probe":
                assert stream._route_state.active == FallbackTarget(_OWNER_FALLBACK)
                assert stream._route_state.owner_return_probe_used
                n = len(controls)
                observed.clear()
                links[:] = [link()]
                stream.begin_message()
                await run()
                assert len(controls) == n and observed == [("dispatch", _OWNER_FALLBACK)]
            else:
                assert primary_dispatch_index < next(
                    i for i, (kind, _) in enumerate(observed) if kind == "back"
                )
                assert stream._route_state.active is None
                assert stream._route_state.pinned_owner_unavailable is None
        finally:
            await stream.close()
            await parent_stream.close()
            await http.aclose()
            local.close()
            transcript.close()

    async def test_route_state_probe_lifecycle_and_rearm(self) -> None:
        state = FailoverRouteState()
        changes: list[tuple[FallbackTarget, str]] = []
        settles: list[tuple[FallbackTarget | None, str]] = []
        state.on_change = lambda target, reason: changes.append((target, reason))
        state.on_settle = lambda target, reason: settles.append((target, reason))

        assert state.schedule_primary_probe("primary model recovered") is False
        assert state.consume_primary_probe() is None

        fallback = FallbackTarget("openai/gpt-6.2-sol")
        await state.activate(fallback, "quota exhausted", cooldown_ms=120_000, quota=False)
        initial_deadline = state.primary_retry_at_ms
        changes.clear()
        settles.clear()

        assert state.schedule_primary_probe("recovered account has quota") is True
        assert state.active == fallback
        assert settles == []

        # Re-confirming the active fallback cancels a stale probe without firing
        # callbacks or sliding primary_retry_at_ms.
        await state.activate(fallback, "still pinned", cooldown_ms=999_999, quota=False)
        assert state.primary_probe_pending is False
        assert state.primary_retry_at_ms == initial_deadline
        assert changes == []
        assert settles == []

        # rearm_primary_cooldown extends via max() and never shrinks a longer wait,
        # while replacing quota_pinned with the probe failure's actual origin.
        now_ms = initial_deadline + 1_000
        state.rearm_primary_cooldown(300_000, quota=True, now_ms=now_ms)
        assert state.primary_retry_at_ms == now_ms + 300_000
        assert state.quota_pinned is True
        state.rearm_primary_cooldown(60_000, quota=False, now_ms=now_ms)
        assert state.primary_retry_at_ms == now_ms + 300_000
        assert state.quota_pinned is False

    async def test_failed_primary_probe_resumes_active_fallback_without_churn(self) -> None:
        """A failing primary probe jumps straight back to ``route_state.active``
        (skipping intermediate hops above the pin), re-arms ``primary_retry_at_ms``,
        and emits zero ``on_change`` / ``on_settle`` events."""
        route_state = FailoverRouteState()
        active_fallback = FallbackTarget("openai/gpt-6.2-sol")
        route_state.active = active_fallback
        route_state.primary_retry_at_ms = 0
        route_state.quota_pinned = False
        assert route_state.schedule_primary_probe("primary model recovered") is True

        changes: list[tuple[FallbackTarget, str]] = []
        settles: list[tuple[FallbackTarget | None, str]] = []
        route_state.on_change = lambda target, reason: changes.append((target, reason))
        route_state.on_settle = lambda target, reason: settles.append((target, reason))

        attempted: list[str] = []

        def client_for(spec: ModelSpec) -> Any:
            selector = f"{spec.provider}/{spec.model_id}"
            attempted.append(selector)
            if spec.provider == "anthropic":
                return ScriptedClient(
                    ProviderError(
                        429,
                        "quota exceeded",
                        retryable=True,
                        kind="quota",
                        retry_after_ms=180_000,
                    )
                )
            return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

        auth = FakeAuth({"anthropic": ["k-ant"], "google": ["k-gem"], "openai": ["k-oai"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {
                    "default": ["google/gemini-3-pro", "openai/gpt-6.2-sol"],
                },
            }
        }
        before_ms = int(time.time() * 1000)
        events = [
            ev
            async for ev in stream_with_failover(
                _request("anthropic", "claude-fable-5-2"),
                auth,
                settings,
                client_for,
                route_state=route_state,
            )
        ]
        assert any(isinstance(ev, StreamTextDelta) and ev.delta == "ok" for ev in events)
        assert attempted == ["anthropic/claude-fable-5-2", "openai/gpt-6.2-sol"]
        assert changes == []
        assert settles == []
        assert route_state.active == active_fallback
        assert route_state.primary_probe_pending is False
        assert route_state.primary_retry_at_ms >= before_ms + 180_000
        assert route_state.quota_pinned is True

    async def test_failed_primary_probe_503_rearms_60s_floor_without_quota_flag(self) -> None:
        route_state = FailoverRouteState()
        active_fallback = FallbackTarget("openai/gpt-6.2-sol")
        route_state.active = active_fallback
        route_state.primary_retry_at_ms = 0
        route_state.quota_pinned = False
        route_state.schedule_primary_probe("primary model recovered")

        def client_for(spec: ModelSpec) -> Any:
            if spec.provider == "anthropic":
                return ScriptedClient(ProviderError(503, "overloaded", retryable=True))
            return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

        auth = FakeAuth({"anthropic": ["k-ant"], "openai": ["k-oai"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
            }
        }
        before_ms = int(time.time() * 1000)
        async for _ in stream_with_failover(
            _request("anthropic", "claude-fable-5-2"),
            auth,
            settings,
            client_for,
            route_state=route_state,
        ):
            pass
        assert route_state.active == active_fallback
        assert route_state.primary_retry_at_ms >= before_ms + 60_000
        assert route_state.quota_pinned is False

    @pytest.mark.parametrize(
        "reason",
        [
            "primary model recovered",
            "recovered account has quota",
            "primary model still has quota",
        ],
    )
    async def test_successful_primary_probe_settles_once_with_preserved_reason(
        self, reason: str
    ) -> None:
        route_state = FailoverRouteState()
        route_state.active = FallbackTarget("openai/gpt-6.2-sol")
        route_state.schedule_primary_probe(reason)

        settles: list[tuple[FallbackTarget | None, str]] = []
        route_state.on_settle = lambda target, r: settles.append((target, r))

        def client_for(_spec: ModelSpec) -> Any:
            return ScriptedClient([StreamTextDelta(delta="hi"), StreamEndEvent(stop_reason="stop")])

        auth = FakeAuth({"anthropic": ["k-ant"], "openai": ["k-oai"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
            }
        }
        async for _ in stream_with_failover(
            _request("anthropic", "claude-fable-5-2"),
            auth,
            settings,
            client_for,
            route_state=route_state,
        ):
            pass

        assert settles == [(None, reason)]
        assert route_state.active is None
        assert route_state.primary_probe_pending is False

    async def test_primary_probe_error_terminal_does_not_clear_pin(self) -> None:
        route_state = FailoverRouteState()
        active_fallback = FallbackTarget("openai/gpt-6.2-sol")
        route_state.active = active_fallback
        route_state.primary_retry_at_ms = 0
        route_state.quota_pinned = True
        route_state.schedule_primary_probe("primary model recovered")

        settles: list[tuple[FallbackTarget | None, str]] = []
        route_state.on_settle = lambda target, r: settles.append((target, r))

        def client_for(_spec: ModelSpec) -> Any:
            return ScriptedClient([StreamEndEvent(stop_reason="error", error="overloaded")])

        auth = FakeAuth({"anthropic": ["k-ant"], "openai": ["k-oai"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
            }
        }
        before_ms = int(time.time() * 1000)
        async for _ in stream_with_failover(
            _request("anthropic", "claude-fable-5-2"),
            auth,
            settings,
            client_for,
            route_state=route_state,
        ):
            pass

        assert settles == []
        assert route_state.active == active_fallback
        assert route_state.primary_probe_pending is False
        assert route_state.primary_retry_at_ms >= before_ms + 60_000
        assert route_state.quota_pinned is False

    async def test_primary_probe_aborted_terminal_does_not_rearm_cooldown(self) -> None:
        route_state = FailoverRouteState()
        active_fallback = FallbackTarget("openai/gpt-6.2-sol")
        route_state.active = active_fallback
        route_state.primary_retry_at_ms = 0
        route_state.quota_pinned = True
        route_state.schedule_primary_probe("primary model recovered")

        def client_for(_spec: ModelSpec) -> Any:
            return ScriptedClient([StreamEndEvent(stop_reason="aborted")])

        auth = FakeAuth({"anthropic": ["k-ant"], "openai": ["k-oai"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
            }
        }
        async for _ in stream_with_failover(
            _request("anthropic", "claude-fable-5-2"),
            auth,
            settings,
            client_for,
            route_state=route_state,
        ):
            pass

        assert route_state.active == active_fallback
        assert route_state.primary_retry_at_ms == 0
        assert route_state.quota_pinned is True

    async def test_quota_pinned_probe_503_clears_quota_flag_while_429_keeps_it(self) -> None:
        route_state = FailoverRouteState()
        active_fallback = FallbackTarget("openai/gpt-6.2-sol")
        route_state.active = active_fallback
        route_state.primary_retry_at_ms = 0
        route_state.quota_pinned = True
        route_state.schedule_primary_probe("primary model recovered")

        auth = FakeAuth({"anthropic": ["k-ant"], "openai": ["k-oai"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
            }
        }

        def client_503(spec: ModelSpec) -> Any:
            if spec.provider == "anthropic":
                return ScriptedClient(
                    ProviderError(503, "overloaded", retryable=True, kind="transient")
                )
            return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

        before_ms = int(time.time() * 1000)
        async for _ in stream_with_failover(
            _request("anthropic", "claude-fable-5-2"),
            auth,
            settings,
            client_503,
            route_state=route_state,
        ):
            pass
        assert route_state.active == active_fallback
        assert route_state.primary_retry_at_ms >= before_ms + 60_000
        assert route_state.quota_pinned is False

        # Re-probe hitting 429 restores quota_pinned=True (fresh FakeAuth since
        # rotate_sibling removed k-ant after the prior 503 exhaustion).
        route_state.primary_retry_at_ms = 0
        route_state.schedule_primary_probe("primary model recovered")
        auth_429 = FakeAuth({"anthropic": ["k-ant"], "openai": ["k-oai"]})

        def client_429(spec: ModelSpec) -> Any:
            if spec.provider == "anthropic":
                return ScriptedClient(
                    ProviderError(
                        429, "quota exceeded", retryable=True, kind="quota", retry_after_ms=90_000
                    )
                )
            return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

        async for _ in stream_with_failover(
            _request("anthropic", "claude-fable-5-2"),
            auth_429,
            settings,
            client_429,
            route_state=route_state,
        ):
            pass
        assert route_state.quota_pinned is True

    @pytest.mark.parametrize("purpose", ["project_sync", "compaction"])
    async def test_non_turn_helper_preserves_pending_primary_probe(self, purpose: str) -> None:
        route_state = FailoverRouteState()
        active_fallback = FallbackTarget("openai/gpt-6.2-sol")
        route_state.active = active_fallback
        route_state.schedule_primary_probe("recovered account has quota")

        settles: list[tuple[FallbackTarget | None, str]] = []
        route_state.on_settle = lambda target, r: settles.append((target, r))
        attempted: list[str] = []

        def client_for(spec: ModelSpec) -> Any:
            attempted.append(f"{spec.provider}/{spec.model_id}")
            return ScriptedClient([StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")])

        auth = FakeAuth({"anthropic": ["k-ant"], "openai": ["k-oai"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
            }
        }
        helper_req = _request("anthropic", "claude-fable-5-2").model_copy(
            update={"purpose": purpose, "isolated": False}
        )
        async for _ in stream_with_failover(
            helper_req, auth, settings, client_for, route_state=route_state
        ):
            pass

        assert attempted == ["openai/gpt-6.2-sol"]
        assert route_state.active == active_fallback
        assert route_state.primary_probe_pending is True
        assert route_state.primary_probe_reason == "recovered account has quota"
        assert settles == []

        # The subsequent real user turn consumes the probe and settles once.
        attempted.clear()
        async for _ in stream_with_failover(
            _request("anthropic", "claude-fable-5-2"),
            auth,
            settings,
            client_for,
            route_state=route_state,
        ):
            pass
        assert attempted == ["anthropic/claude-fable-5-2"]
        assert route_state.active is None
        assert route_state.primary_probe_pending is False
        assert settles == [(None, "recovered account has quota")]

    async def test_primary_probe_escaping_billing_error_rearms_cooldown(self) -> None:
        route_state = FailoverRouteState()
        active_fallback = FallbackTarget("openai/gpt-6.2-sol")
        route_state.active = active_fallback
        route_state.primary_retry_at_ms = 0
        route_state.quota_pinned = True
        route_state.schedule_primary_probe("primary model recovered")

        def client_for(_spec: ModelSpec) -> Any:
            return ScriptedClient(
                ProviderError(402, "billing required", retryable=False, kind="billing")
            )

        auth = FakeAuth({"anthropic": ["k-ant"], "openai": ["k-oai"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
            }
        }
        before_ms = int(time.time() * 1000)
        with pytest.raises(ProviderError, match="billing required"):
            async for _ in stream_with_failover(
                _request("anthropic", "claude-fable-5-2"),
                auth,
                settings,
                client_for,
                route_state=route_state,
            ):
                pass

        assert route_state.active == active_fallback
        assert route_state.primary_retry_at_ms >= before_ms + 60_000
        assert route_state.quota_pinned is False

    @pytest.mark.parametrize(
        "exc_factory",
        [
            lambda: asyncio.CancelledError(),
            lambda: ProviderError(None, "aborted", retryable=False, kind="aborted"),
        ],
    )
    async def test_primary_probe_abort_and_cancel_do_not_rearm_cooldown(
        self, exc_factory: Any
    ) -> None:
        route_state = FailoverRouteState()
        active_fallback = FallbackTarget("openai/gpt-6.2-sol")
        route_state.active = active_fallback
        route_state.primary_retry_at_ms = 0
        route_state.quota_pinned = True
        route_state.schedule_primary_probe("primary model recovered")

        class _RaiseClient:
            async def stream(self, _req: ChatRequest, _key: str | None, **_kw: Any):
                raise exc_factory()
                yield  # pragma: no cover

        def client_for(_spec: ModelSpec) -> Any:
            return _RaiseClient()

        auth = FakeAuth({"anthropic": ["k-ant"], "openai": ["k-oai"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
            }
        }
        with pytest.raises((asyncio.CancelledError, ProviderError)):
            async for _ in stream_with_failover(
                _request("anthropic", "claude-fable-5-2"),
                auth,
                settings,
                client_for,
                route_state=route_state,
            ):
                pass

        assert route_state.active == active_fallback
        assert route_state.primary_retry_at_ms == 0
        assert route_state.quota_pinned is True

    async def test_primary_probe_loopback_uses_primary_target_error_origin(self) -> None:
        """On a loop-back sweep, a same-model lower-effort fallback's quota 429
        must not taint primary's 503 probe failure with ``quota_pinned=True``."""
        route_state = FailoverRouteState()
        lower_effort = FallbackTarget("anthropic/claude-fable-5-2", "low")
        route_state.active = lower_effort
        route_state.primary_retry_at_ms = 0
        route_state.quota_pinned = True
        route_state.schedule_primary_probe("primary model recovered")

        low_calls = 0
        high_calls = 0

        class _LowClient:
            async def stream(self, _req: ChatRequest, _key: str | None, **_kw: Any):
                nonlocal low_calls
                low_calls += 1
                if low_calls == 1:
                    raise ProviderError(
                        429,
                        "low-effort quota",
                        retryable=True,
                        kind="quota",
                        retry_after_ms=10,
                    )
                yield StreamTextDelta(delta="served")
                yield StreamEndEvent(stop_reason="stop")

        class _HighClient:
            async def stream(self, _req: ChatRequest, _key: str | None, **_kw: Any):
                nonlocal high_calls
                high_calls += 1
                if high_calls == 1:
                    # Short throttle puts primary in ``recoverable`` for loop-back.
                    raise ProviderError(
                        429,
                        "brief primary throttle",
                        retryable=True,
                        kind="quota",
                        retry_after_ms=10,
                    )
                # On loop-back, primary fails with non-quota 503 while ``reported``
                # still holds low-effort's 429 quota verdict.
                raise ProviderError(503, "primary down", retryable=True, kind="transient")
                yield  # pragma: no cover

        def client_for(spec: ModelSpec) -> Any:
            return _LowClient() if spec.reasoning_effort == "low" else _HighClient()

        class _ReusableAuth(FakeAuth):
            def rotate_sibling(
                self,
                provider: str,
                session_id: str | None,
                error: BaseException,
                api_key: str | None = None,
                *,
                model_id: str = "",
            ) -> bool:
                return False

        auth = _ReusableAuth({"anthropic": ["k-ant"]})
        settings = {
            "retry": {
                "baseDelayMs": 1,
                "maxRetries": 0,
                "fallbackChains": {
                    "anthropic/claude-fable-5-2": [
                        {"provider": "anthropic", "model": "claude-fable-5-2", "effort": "low"}
                    ]
                },
            }
        }
        high_req = ChatRequest(
            model=ModelSpec(
                provider="anthropic",
                model_id="claude-fable-5-2",
                reasoning_effort="high",
            ),
            messages=[],
        )
        events = [
            ev
            async for ev in stream_with_failover(
                high_req, auth, settings, client_for, route_state=route_state
            )
        ]
        assert any(isinstance(ev, StreamTextDelta) and ev.delta == "served" for ev in events)
        assert high_calls == 2 and low_calls == 2
        assert route_state.active == lower_effort
        assert route_state.quota_pinned is False


def test_a_failover_off_a_default_born_auto_base_carries_the_standing_level(
    monkeypatch, tmp_path
) -> None:
    """PR #5048 review round 2, MAJOR-2: a default-born Radient ``auto`` base holds
    the router's ``auto`` seed; a hop onto a model without ``auto`` runs the
    standing ``model_effort`` rather than the target's seed, while a hop onto
    another router keeps ``auto`` and an explicit pick still rides."""
    from local_operator.config import ConfigManager
    from local_operator.model.configure import build_model_spec

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    ConfigManager(tmp_path).update_config({"model_effort": "xhigh"})
    born = build_model_spec("radient", "auto")
    assert born.reasoning_effort == "auto"

    assert (
        spec_for_target(born, FallbackTarget("anthropic/claude-opus-5", None)).reasoning_effort
        == "xhigh"
    )
    assert (
        spec_for_target(born, FallbackTarget("radient-key/auto", None)).reasoning_effort == "auto"
    )
    picked = born.model_copy(update={"reasoning_effort": "low"})
    assert (
        spec_for_target(picked, FallbackTarget("anthropic/claude-opus-5", None)).reasoning_effort
        == "low"
    )


async def test_bedrock_service_quota_on_a_400_walks_the_pool_at_the_usage_cap() -> None:
    """PR #5053 review M-1(a): Bedrock's typed 400 ``ServiceQuotaExceededException``.

    It is a usage limit, so each key gets the usage cap (one request plus two
    same-credential retries) and the pool walk moves on -- not the generic
    ``maxRetries`` ladder, which sent 11 requests per key into an exhausted
    account quota -- and the mesh verdict a lender blocks on is ``quota``.
    """
    from local_operator.network.credentials.store import report_kind_for
    from local_operator.providers.bedrock.errors import provider_error_for

    auth = FakeAuth({"bedrock": ["k1", "k2"]})
    keys: list[str | None] = []

    class _QuotaExceeded:
        async def stream(
            self, request: ChatRequest, api_key: str | None, oauth_access: Any = None
        ) -> AsyncIterator[Any]:
            keys.append(api_key)
            raise provider_error_for(
                "ServiceQuotaExceededException",
                "Too many tokens, please wait before trying again.",
                400,
                model="amazon.nova-2-lite-v1:0",
                region="us-east-1",
            )
            yield  # pragma: no cover - an async generator that never yields

    async def client_for(_model: ModelSpec) -> _QuotaExceeded:
        return _QuotaExceeded()

    with pytest.raises(ProviderError) as caught:
        async for _event in stream_with_failover(
            _request("bedrock", "amazon.nova-2-lite-v1:0"),
            auth,
            {"retry": {"baseDelayMs": 1, "maxRetries": 10}},
            client_for,
        ):
            pass
    assert (keys.count("k1"), keys.count("k2")) == (3, 3), keys
    assert caught.value.kind == "quota"
    assert is_usage_limit_error(caught.value) is True
    assert report_kind_for(caught.value) == "quota"
