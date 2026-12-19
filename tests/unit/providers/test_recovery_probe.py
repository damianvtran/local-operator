"""Tests for Slices A, B (metadata), and C: explicit failover policy,
structured failure metadata, and periodic async transient-recovery probe.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from local_operator.harness.types import (
    ChatRequest,
    Message,
    ModelSpec,
    ProviderFailure,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
)
from local_operator.model.configure import create_stream_fn
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.failover import (
    RECOVERY_PROBE_INITIAL_DELAY_MS_DEFAULT,
    RECOVERY_PROBE_INTERVAL_MS_DEFAULT,
    RECOVERY_PROBE_MIN_DELAY_MS,
    FailoverRouteState,
    FallbackTarget,
    ProviderError,
    RetrySettings,
    expand_fallback_targets,
    is_recovery_probe_eligible,
    stream_with_failover,
)
from local_operator.providers.failure_evidence import (
    incident_provider_failure_payload,
    provider_failure_record,
)
from local_operator.providers.recovery_probe import (
    RECOVERY_PROBE_MAX_TOKENS,
    RECOVERY_PROBE_TIMEOUT_S,
    RecoveryProbeController,
    build_recovery_probe_request,
    probe_primary_deduped,
    reset_recovery_probe_cache,
    run_recovery_probe,
)


@pytest.fixture(autouse=True)
def _clean_probe_cache() -> Any:
    reset_recovery_probe_cache()
    yield
    reset_recovery_probe_cache()


def _spec(
    provider: str = "anthropic",
    model_id: str = "claude-opus-4-6",
    *,
    reasoning_effort: str | None = "high",
    fast_mode: bool = True,
    base_url: str | None = None,
) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model_id=model_id,
        reasoning_effort=reasoning_effort,
        fast_mode=fast_mode,
        base_url=base_url,
    )


def _req(spec: ModelSpec | None = None) -> ChatRequest:
    return ChatRequest(
        model=spec or _spec(),
        messages=[Message.user("hello")],
    )


class _FakeClient:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def stream(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: Any = None,
    ) -> AsyncIterator[StreamEvent]:
        del oauth_access

        async def _gen() -> AsyncIterator[StreamEvent]:
            async for event in self._handler(request, api_key):
                yield event

        return _gen()


async def _ok_stream(text: str = "ok", stop_reason: str = "stop") -> AsyncIterator[StreamEvent]:
    if text:
        yield StreamTextDelta(delta=text)
    yield StreamEndEvent(stop_reason=stop_reason)


# ===========================================================================
# Slice A: Explicit failover policy — never wildcard-expand to Radient Auto
# ===========================================================================


class TestExplicitFailoverPolicy:
    def test_wildcard_never_expands_to_radient_auto(self) -> None:
        """`radient/*` and `radient-key/*` must drop bare model id `auto`."""
        chain = [
            "radient/*",
            "radient-key/*",
            "openai/gpt-5.4",
        ]
        targets = expand_fallback_targets("openrouter/auto", chain)
        selectors = [t.selector for t in targets]
        assert "radient/auto" not in selectors
        assert "radient-key/auto" not in selectors
        assert selectors == ["openai/gpt-5.4"]

    def test_wildcard_case_insensitive_auto_guard_and_cross_flavour(self) -> None:
        chain = ["radient/*", "radient-key/*"]
        # Case-insensitive AUTO on another provider must never expand into radient/auto.
        assert expand_fallback_targets("openrouter/AUTO", chain) == []
        # Cross-flavour radient/auto -> radient-key/* must also not wildcard-expand.
        assert expand_fallback_targets("radient/auto", chain) == []

    def test_wildcard_still_expands_non_auto_radient_models(self) -> None:
        targets = expand_fallback_targets("anthropic/claude-opus-4-6", ["radient/*"])
        assert [t.selector for t in targets] == ["radient/claude-opus-4-6"]

    def test_explicit_radient_auto_remains_allowed(self) -> None:
        """Explicit literal `radient/auto` or `radient-key/auto` is honoured."""
        chain: list[Any] = [
            {"provider": "radient", "model": "auto", "effort": "auto"},
            "radient-key/auto",
        ]
        targets = expand_fallback_targets("anthropic/claude-opus-4-6", chain)
        assert [(t.selector, t.effort) for t in targets] == [
            ("radient/auto", "auto"),
            ("radient-key/auto", None),
        ]

    @pytest.mark.asyncio
    async def test_empty_fallback_chains_fails_cleanly_on_primary(self, tmp_path: Path) -> None:
        """No configured failovers -> zero fallback targets, primary fails cleanly."""
        store = AuthStore(tmp_path / "auth.db")
        try:
            store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})
            store.upsert_credential("radient", {"type": "api_key", "key": "sk-rad"})
            seen_models: list[str] = []

            async def _fail(req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                seen_models.append(f"{req.model.provider}/{req.model.model_id}")
                raise ProviderError(429, "quota exhausted", retryable=False, kind="quota")
                yield  # pragma: no cover

            settings = {
                "retry": {
                    "enabled": True,
                    "maxRetries": 0,
                    "modelFallback": True,
                    "fallbackChains": {},
                }
            }
            with pytest.raises(ProviderError) as exc_info:
                async for _ in stream_with_failover(
                    _req(_spec("anthropic", "claude-opus-4-6")),
                    store,
                    settings,
                    lambda _m: _FakeClient(_fail),
                ):
                    pass

            assert seen_models and set(seen_models) == {"anthropic/claude-opus-4-6"}
            assert exc_info.value.failover_state == "none_configured"
        finally:
            store.close()


# ===========================================================================
# Slice B: Structured failure metadata + session_incident journaling
# ===========================================================================


class TestFailureMetadataAndIncidentJournaling:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "retry_cfg,expected_state",
        [
            (
                {
                    "enabled": True,
                    "maxRetries": 0,
                    "modelFallback": True,
                    "fallbackChains": {},
                },
                "none_configured",
            ),
            (
                {
                    "enabled": False,
                    "maxRetries": 0,
                    "modelFallback": True,
                    "fallbackChains": {"default": ["openai/gpt-5.4"]},
                },
                "disabled",
            ),
            (
                {
                    "enabled": True,
                    "maxRetries": 0,
                    "modelFallback": False,
                    "fallbackChains": {"default": ["openai/gpt-5.4"]},
                },
                "disabled",
            ),
            (
                {
                    "enabled": True,
                    "maxRetries": 0,
                    "modelFallback": True,
                    "fallbackChains": {"default": ["openai/gpt-5.4"]},
                },
                "exhausted",
            ),
        ],
    )
    async def test_provider_error_failover_state_stamping(
        self, tmp_path: Path, retry_cfg: dict[str, Any], expected_state: str
    ) -> None:
        store = AuthStore(tmp_path / "auth.db")
        try:
            store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})
            store.upsert_credential("openai", {"type": "api_key", "key": "sk-oai"})

            async def _fail(req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                raise ProviderError(503, "service unavailable", retryable=False, kind="transient")
                yield  # pragma: no cover

            with pytest.raises(ProviderError) as exc_info:
                async for _ in stream_with_failover(
                    _req(_spec("anthropic", "claude-opus-4-6")),
                    store,
                    {"retry": retry_cfg},
                    lambda _m: _FakeClient(_fail),
                ):
                    pass

            assert exc_info.value.failover_state == expected_state
            record = provider_failure_record(exc_info.value)
            assert record is not None
            assert record.failover_state == expected_state
            dumped = record.model_dump()
            assert dumped["failover_state"] == expected_state
        finally:
            store.close()

    def test_provider_failure_omits_empty_failover_state(self) -> None:
        pf = ProviderFailure(provider="anthropic", model_id="claude-opus-4-6", kind="quota")
        dumped = pf.model_dump()
        assert "failover_state" not in dumped

    def test_incident_provider_failure_payload_switchable_matrix(self) -> None:
        for kind in ("quota", "auth", "transient", "timeout", "billing"):
            payload = incident_provider_failure_payload(
                ProviderFailure(
                    provider="anthropic",
                    model_id="claude-opus-4-6",
                    kind=kind,  # type: ignore[arg-type]
                    failover_state="none_configured",
                )
            )
            assert payload is not None
            assert payload["version"] == 1
            assert payload["provider"] == "anthropic"
            assert payload["model_id"] == "claude-opus-4-6"
            assert payload["failover_state"] == "none_configured"
            assert payload["switch_model_suggested"] is True

        # Unknown with failover_state + provider -> switchable
        unk_with_state = incident_provider_failure_payload(
            ProviderFailure(
                provider="anthropic",
                model_id="claude-opus-4-6",
                kind="unknown",
                failover_state="exhausted",
            )
        )
        assert unk_with_state is not None
        assert unk_with_state["switch_model_suggested"] is True

        # Unknown without failover_state -> NOT switchable
        unk_plain = incident_provider_failure_payload(
            ProviderFailure(provider="anthropic", model_id="claude-opus-4-6", kind="unknown")
        )
        assert unk_plain is not None
        assert unk_plain["switch_model_suggested"] is False

        # Request / aborted -> NOT switchable
        for non_switch in ("request", "aborted"):
            payload = incident_provider_failure_payload(
                ProviderFailure(
                    provider="anthropic",
                    model_id="claude-opus-4-6",
                    kind=non_switch,  # type: ignore[arg-type]
                    failover_state="none_configured",
                )
            )
            assert payload is not None
            assert payload["switch_model_suggested"] is False

        # Context-length or content-filter raw text overrides even quota/transient kind.
        ctx_payload = incident_provider_failure_payload(
            ProviderFailure(
                provider="anthropic",
                model_id="claude-opus-4-6",
                kind="request",
                failover_state="none_configured",
            ),
            raw="context length exceeded: 200000 tokens",
        )
        assert ctx_payload is not None
        assert ctx_payload["switch_model_suggested"] is False

    @pytest.mark.asyncio
    async def test_journal_incident_writes_additive_provider_failure_preserving_text_and_raw(
        self, tmp_path: Path
    ) -> None:
        from local_operator.session.session import Session

        appended: list[Any] = []

        class _FakeTranscript:
            async def append_message(self, msg: Any, **_kw: Any) -> None:
                appended.append(msg)

        session = Session.__new__(Session)
        session._disposed = False
        session._model = _spec("anthropic", "claude-opus-4-6")
        session._journal_lock = asyncio.Lock()
        session._transcript = _FakeTranscript()  # type: ignore[assignment]
        session._append_or_park_journal = MagicMock()  # type: ignore[method-assign]

        raw = "rate limit or quota exceeded (HTTP 429): limit reached"
        pf = ProviderFailure(
            provider="anthropic",
            model_id="claude-opus-4-6",
            status=429,
            kind="quota",
            failover_state="none_configured",
        )
        ok = await session.journal_incident(raw, provider_failure=pf)
        assert ok is True
        assert len(appended) == 1
        details = appended[0].details
        assert details["raw"] == raw
        assert details["provider_failure"] == {
            "version": 1,
            "provider": "anthropic",
            "model_id": "claude-opus-4-6",
            "status": 429,
            "kind": "quota",
            "failover_state": "none_configured",
            "switch_model_suggested": True,
        }
        assert "provider_limit" not in details

    def test_incident_provider_failure_payload_includes_valid_status_and_omits_invalid(
        self,
    ) -> None:
        """Wave 1 Major #3: carry validated HTTP status (100..599) for Desktop UI."""
        for code in (429, 402, 503):
            payload = incident_provider_failure_payload(
                ProviderFailure(
                    provider="anthropic",
                    model_id="claude-opus-4-6",
                    status=code,
                    kind="quota",
                    failover_state="none_configured",
                )
            )
            assert payload is not None
            assert payload["status"] == code

            from_map = incident_provider_failure_payload(
                {
                    "provider": "anthropic",
                    "model_id": "claude-opus-4-6",
                    "status": code,
                    "kind": "quota",
                }
            )
            assert from_map is not None
            assert from_map["status"] == code

        for bad_status in (None, True, False, 99, 600, "429"):
            from_map = incident_provider_failure_payload(
                {
                    "provider": "anthropic",
                    "model_id": "claude-opus-4-6",
                    "status": bad_status,
                    "kind": "quota",
                }
            )
            assert from_map is not None
            assert "status" not in from_map


# ===========================================================================
# Slice C: Periodic lightweight async transient-recovery probe
# ===========================================================================


class TestRecoveryProbeSettingsAndEligibility:
    def test_retry_settings_defaults_aliases_and_clamping(self) -> None:
        default = RetrySettings.from_settings({})
        assert default.recovery_probe_enabled is True
        assert default.recovery_probe_initial_delay_ms == RECOVERY_PROBE_INITIAL_DELAY_MS_DEFAULT
        assert default.recovery_probe_interval_ms == RECOVERY_PROBE_INTERVAL_MS_DEFAULT

        # camelCase + clamping
        camel = RetrySettings.from_settings(
            {
                "retry": {
                    "recoveryProbeEnabled": False,
                    "recoveryProbeInitialDelayMs": 1000,  # below 60_000 floor
                    "recoveryProbeIntervalMs": 999_999_999,  # above 86_400_000 cap
                }
            }
        )
        assert camel.recovery_probe_enabled is False
        assert camel.recovery_probe_initial_delay_ms == RECOVERY_PROBE_MIN_DELAY_MS
        assert camel.recovery_probe_interval_ms == 86_400_000

        # snake_case aliases + junk fallback
        snake = RetrySettings.from_settings(
            {
                "retry": {
                    "recovery_probe_enabled": True,
                    "recovery_probe_initial_delay_ms": 120_000,
                    "recovery_probe_interval_ms": "not-an-int",
                }
            }
        )
        assert snake.recovery_probe_enabled is True
        assert snake.recovery_probe_initial_delay_ms == 120_000
        assert snake.recovery_probe_interval_ms == RECOVERY_PROBE_INTERVAL_MS_DEFAULT

    @pytest.mark.parametrize(
        "kind,status,usage_aware,probe_enabled,provider,expected",
        [
            ("transient", 503, False, True, "anthropic", True),
            ("transient", 529, True, True, "anthropic", True),
            ("timeout", None, False, True, "openai", True),
            ("timeout", None, True, True, "openai", True),
            ("quota", 429, False, True, "anthropic", True),
            ("quota", 429, True, True, "anthropic", False),  # usage oracle owns it
            ("quota", 402, False, True, "radient", False),  # HTTP 402 is billing
            ("billing", 402, False, True, "radient", False),
            ("auth", 401, False, True, "anthropic", False),
            ("request", 400, False, True, "anthropic", False),
            ("aborted", None, False, True, "anthropic", False),
            ("unknown", None, False, True, "anthropic", False),
            ("transient", 503, False, True, "google-ai-ultra", False),
            ("transient", 503, False, False, "anthropic", False),
        ],
    )
    def test_eligibility_matrix(
        self,
        kind: str,
        status: int | None,
        usage_aware: bool,
        probe_enabled: bool,
        provider: str,
        expected: bool,
    ) -> None:
        retry = RetrySettings(
            usage_aware_fallback=usage_aware,
            recovery_probe_enabled=probe_enabled,
        )
        err = ProviderError(status, "boom", kind=kind)  # type: ignore[arg-type]
        assert is_recovery_probe_eligible(err, primary_provider=provider, retry=retry) is expected

    @pytest.mark.asyncio
    async def test_route_state_cadence_and_transitions(self) -> None:
        state = FailoverRouteState()
        fb = FallbackTarget("openai/gpt-5.4")

        # Activate with probe_eligible=True sets next_probe_at_ms & primary_retry_at_ms
        await state.activate(
            fb,
            "transient 503",
            cooldown_ms=60_000,
            probe_eligible=True,
            probe_initial_delay_ms=900_000,
            probe_interval_ms=1_800_000,
        )
        assert state.probe_eligible is True
        assert state.probe_interval_ms == 1_800_000
        assert state.next_probe_at_ms > 0
        assert state.primary_retry_at_ms >= state.next_probe_at_ms

        # record_probe_failure advances both by probe_interval_ms
        state.record_probe_failure(now_ms=10_000_000)
        assert state.next_probe_at_ms == 11_800_000
        assert state.primary_retry_at_ms >= 11_800_000

        # schedule_primary_probe pauses background probing (next_probe_at_ms=0)
        assert state.schedule_primary_probe("primary model recovered") is True
        assert state.primary_probe_pending is True
        assert state.next_probe_at_ms == 0

        # Re-confirming the SAME sticky fallback keeps primary_probe_pending intact
        await state.activate(fb, "still pinned", cooldown_ms=999_999)
        assert state.primary_probe_pending is True

        # If the real turn's primary attempt fails, rearm_primary_cooldown resumes cadence
        state.consume_primary_probe()
        state.rearm_primary_cooldown(cooldown_ms=60_000, now_ms=20_000_000)
        assert state.next_probe_at_ms == 21_800_000
        assert state.primary_retry_at_ms >= 21_800_000

        # stop_probing disables probing without clearing active fallback
        state.stop_probing()
        assert state.probe_eligible is False
        assert state.next_probe_at_ms == 0
        assert state.active == fb

        # clear resets all probe fields
        state.clear()
        assert state.active is None
        assert state.probe_eligible is False
        assert state.next_probe_at_ms == 0
        assert state.probe_interval_ms == 0

    @pytest.mark.asyncio
    async def test_multi_hop_failover_uses_primary_error_for_eligibility(
        self, tmp_path: Path
    ) -> None:
        """Primary fails 503 (eligible), hop 1 fails 401 (auth), hop 2 serves -> probe_eligible."""
        store = AuthStore(tmp_path / "auth.db")
        try:
            store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})
            store.upsert_credential("openai", {"type": "api_key", "key": "sk-oai"})
            store.upsert_credential("google", {"type": "api_key", "key": "sk-goo"})

            async def _handler(req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                if req.model.provider == "anthropic":
                    raise ProviderError(503, "overloaded", retryable=False, kind="transient")
                if req.model.provider == "openai":
                    raise ProviderError(401, "bad key", retryable=False, kind="auth")
                async for ev in _ok_stream("from google"):
                    yield ev

            route_state = FailoverRouteState()
            settings = {
                "retry": {
                    "enabled": True,
                    "maxRetries": 0,
                    "modelFallback": True,
                    "fallbackChains": {"default": ["openai/gpt-5.4", "google/gemini-3-pro"]},
                    "recoveryProbeEnabled": True,
                    "recoveryProbeInitialDelayMs": 900_000,
                    "recoveryProbeIntervalMs": 1_800_000,
                }
            }
            events = [
                ev
                async for ev in stream_with_failover(
                    _req(_spec("anthropic", "claude-opus-4-6")),
                    store,
                    settings,
                    lambda _m: _FakeClient(_handler),
                    route_state=route_state,
                )
            ]
            assert any(
                isinstance(ev, StreamTextDelta) and ev.delta == "from google" for ev in events
            )
            assert route_state.active == FallbackTarget("google/gemini-3-pro")
            assert route_state.probe_eligible is True
            assert route_state.next_probe_at_ms > 0
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_quota_probe_respects_retry_after_ms_floor(self, tmp_path: Path) -> None:
        store = AuthStore(tmp_path / "auth.db")
        try:
            store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})
            store.upsert_credential("openai", {"type": "api_key", "key": "sk-oai"})

            async def _handler(req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                if req.model.provider == "anthropic":
                    raise ProviderError(
                        429,
                        "rate limited",
                        retryable=False,
                        kind="quota",
                        retry_after_ms=3_600_000,  # 60 min > 15 min initial delay
                    )
                async for ev in _ok_stream("fallback"):
                    yield ev

            route_state = FailoverRouteState()
            settings = {
                "retry": {
                    "enabled": True,
                    "maxRetries": 0,
                    "modelFallback": True,
                    "usageAwareFallback": False,
                    "fallbackChains": {"default": ["openai/gpt-5.4"]},
                    "recoveryProbeEnabled": True,
                    "recoveryProbeInitialDelayMs": 900_000,
                    "recoveryProbeIntervalMs": 1_800_000,
                }
            }
            before_ms = int(time.time() * 1000)
            _ = [
                ev
                async for ev in stream_with_failover(
                    _req(_spec("anthropic", "claude-opus-4-6")),
                    store,
                    settings,
                    lambda _m: _FakeClient(_handler),
                    route_state=route_state,
                )
            ]
            assert route_state.probe_eligible is True
            assert route_state.next_probe_at_ms >= before_ms + 3_599_000
        finally:
            store.close()


class TestRecoveryProbeExecutionAndDeduplication:
    def test_build_recovery_probe_request_shape(self) -> None:
        primary = _spec("anthropic", "claude-opus-4-6", reasoning_effort="max", fast_mode=True)
        req = build_recovery_probe_request(primary)
        assert req.model.provider == "anthropic"
        assert req.model.model_id == "claude-opus-4-6"
        assert req.model.reasoning_effort is None
        assert req.model.fast_mode is False
        assert req.system_blocks == []
        assert req.tools == []
        assert req.tool_choice == "none"
        assert req.max_tokens == RECOVERY_PROBE_MAX_TOKENS
        assert req.cache_markers == "none"
        assert req.isolated is True
        assert req.purpose == "recovery_probe"
        assert len(req.messages) == 1
        assert req.messages[0].role == "user"
        assert req.messages[0].text == "ping"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "outcome_kind,expected",
        [
            ("ok_text", "healthy"),
            ("ok_empty_length", "healthy"),
            ("aborted_terminal", "transient_failure"),
            ("error_503", "transient_failure"),
            ("error_429", "transient_failure"),
            ("error_401", "stop_probing"),
            ("error_402", "stop_probing"),
            ("error_400", "stop_probing"),
            ("timeout", "transient_failure"),
        ],
    )
    async def test_run_recovery_probe_classification_and_aclose(
        self, tmp_path: Path, outcome_kind: str, expected: str
    ) -> None:
        store = AuthStore(tmp_path / "auth.db")
        closed = False
        try:
            store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})

            async def _handler(_req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                nonlocal closed
                try:
                    if outcome_kind == "ok_text":
                        yield StreamTextDelta(delta="pong")
                        yield StreamEndEvent(stop_reason="stop")
                    elif outcome_kind == "ok_empty_length":
                        yield StreamEndEvent(stop_reason="length")
                    elif outcome_kind == "aborted_terminal":
                        yield StreamEndEvent(stop_reason="aborted")
                    elif outcome_kind == "error_503":
                        raise ProviderError(503, "down", retryable=False, kind="transient")
                    elif outcome_kind == "error_429":
                        raise ProviderError(429, "limit", retryable=False, kind="quota")
                    elif outcome_kind == "error_401":
                        raise ProviderError(401, "unauthorized", retryable=False, kind="auth")
                    elif outcome_kind == "error_402":
                        raise ProviderError(402, "billing", retryable=False, kind="billing")
                    elif outcome_kind == "error_400":
                        raise ProviderError(400, "bad req", retryable=False, kind="request")
                    elif outcome_kind == "timeout":
                        await asyncio.sleep(5)
                finally:
                    closed = True

            result = await run_recovery_probe(
                _spec("anthropic", "claude-opus-4-6"),
                store,
                {"retry": {"enabled": True, "maxRetries": 0}},
                lambda _m: _FakeClient(_handler),
                timeout_s=0.05 if outcome_kind == "timeout" else RECOVERY_PROBE_TIMEOUT_S,
            )
            assert result == expected
            assert closed is True
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_single_flight_dedup_ttl_and_no_failure_caching(self, tmp_path: Path) -> None:
        store = AuthStore(tmp_path / "auth.db")
        try:
            store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})
            calls = 0
            gate = asyncio.Event()
            fail_mode = False

            async def _handler(_req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                nonlocal calls
                calls += 1
                await gate.wait()
                if fail_mode:
                    raise ProviderError(503, "still down", retryable=False, kind="transient")
                yield StreamEndEvent(stop_reason="stop")

            primary = _spec("anthropic", "claude-opus-4-6")

            def _client_for(_m: ModelSpec) -> _FakeClient:
                return _FakeClient(_handler)

            settings = {"retry": {"enabled": True, "maxRetries": 0}}

            # 1. Three concurrent callers collapse to ONE wire probe; cancelling one
            #    waiter must NOT cancel the shared probe for the other two.
            t1 = asyncio.create_task(probe_primary_deduped(primary, store, settings, _client_for))
            t2 = asyncio.create_task(probe_primary_deduped(primary, store, settings, _client_for))
            t3 = asyncio.create_task(probe_primary_deduped(primary, store, settings, _client_for))
            await asyncio.sleep(0.02)
            t1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t1
            gate.set()
            assert await t2 == "healthy"
            assert await t3 == "healthy"
            assert calls == 1

            # 2. Immediate follow-up hits the 60s success TTL with zero new calls.
            assert await probe_primary_deduped(primary, store, settings, _client_for) == "healthy"
            assert calls == 1

            # 3. Failures are NOT cached past the shared in-flight batch.
            reset_recovery_probe_cache()
            fail_mode = True
            assert (
                await probe_primary_deduped(primary, store, settings, _client_for)
                == "transient_failure"
            )
            assert (
                await probe_primary_deduped(primary, store, settings, _client_for)
                == "transient_failure"
            )
            assert calls == 3
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_run_recovery_probe_unconfigured_vs_blocked_credentials(
        self, tmp_path: Path
    ) -> None:
        """Wave 1 Minor #4: permanently unconfigured credentials stop probing,
        while configured-but-temporarily-blocked credentials stay transient.
        """
        empty_store = AuthStore(tmp_path / "empty.db")
        blocked_store = AuthStore(tmp_path / "blocked.db")
        try:

            async def _unused(_req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                raise AssertionError("client should not be called without a bearer")
                yield  # pragma: no cover

            # Unconfigured store -> _no_credential_error(retryable=False, prewire) -> stop_probing
            unconfigured_outcome = await run_recovery_probe(
                _spec("anthropic", "claude-opus-4-6"),
                empty_store,
                {"retry": {"enabled": True, "maxRetries": 0}},
                lambda _m: _FakeClient(_unused),
            )
            assert unconfigured_outcome == "stop_probing"

            # Configured credential temporarily blocked -> retryable=True -> transient_failure
            row = blocked_store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})
            blocked_store.block_credential(row.id, "anthropic", block_ms=60_000)
            blocked_outcome = await run_recovery_probe(
                _spec("anthropic", "claude-opus-4-6"),
                blocked_store,
                {"retry": {"enabled": True, "maxRetries": 0}},
                lambda _m: _FakeClient(_unused),
            )
            assert blocked_outcome == "transient_failure"
        finally:
            empty_store.close()
            blocked_store.close()


class TestRecoveryProbeControllerAndStreamLifecycle:
    @pytest.mark.asyncio
    async def test_end_to_end_transient_failover_probe_recovers_primary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Real-path proof: transient 503 fails over -> async probe detects recovery ->
        next real turn restores primary, clears pin, and stops background controller.
        """
        store = AuthStore(tmp_path / "auth.db")
        try:
            store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})
            store.upsert_credential("openai", {"type": "api_key", "key": "sk-oai"})

            primary_healthy = False
            probe_seen: list[ChatRequest] = []
            turn_providers: list[str] = []

            async def _handler(req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                if req.purpose == "recovery_probe":
                    probe_seen.append(req)
                    if not primary_healthy:
                        raise ProviderError(503, "still down", retryable=False, kind="transient")
                    yield StreamEndEvent(stop_reason="stop")
                    return
                turn_providers.append(f"{req.model.provider}/{req.model.model_id}")
                if req.model.provider == "anthropic" and not primary_healthy:
                    raise ProviderError(503, "blip", retryable=False, kind="transient")
                async for ev in _ok_stream(f"served by {req.model.provider}"):
                    yield ev

            stream = create_stream_fn(
                store,
                {
                    "retry": {
                        "enabled": True,
                        "maxRetries": 0,
                        "modelFallback": True,
                        "fallbackChains": {"default": ["openai/gpt-5.4"]},
                        "recoveryProbeEnabled": True,
                        "recoveryProbeInitialDelayMs": 60_000,
                        "recoveryProbeIntervalMs": 60_000,
                    }
                },
                session_id="s-e2e-probe",
            )
            monkeypatch.setattr(stream, "_client_for", lambda _m: _FakeClient(_handler))
            route_edges: list[tuple[Any, str]] = []
            stream.set_route_handler(lambda target, reason: route_edges.append((target, reason)))

            try:
                # Turn 1: primary fails 503, fails over to openai/gpt-5.4, controller starts.
                ev1 = [ev async for ev in stream(_req(_spec("anthropic", "claude-opus-4-6")), None)]
                assert any(isinstance(ev, StreamTextDelta) and "openai" in ev.delta for ev in ev1)
                assert stream._route_state.active == FallbackTarget("openai/gpt-5.4")
                assert stream._route_state.probe_eligible is True
                assert stream._recovery_probe is not None and stream._recovery_probe.is_running

                # Fast-forward probe timer to trigger probe #1 while primary is STILL down.
                stream._route_state.probe_interval_ms = 50
                stream._route_state.next_probe_at_ms = 1
                stream._route_state.notify_probe_wake()
                for _ in range(40):
                    if len(probe_seen) >= 1:
                        break
                    await asyncio.sleep(0.01)
                assert len(probe_seen) >= 1
                assert probe_seen[0].isolated is True
                assert probe_seen[0].max_tokens == RECOVERY_PROBE_MAX_TOKENS
                assert stream._route_state.primary_probe_pending is False

                # Now primary recovers; wake the controller and wait for it to arm the probe.
                primary_healthy = True
                stream._route_state.next_probe_at_ms = 1
                stream._route_state.notify_probe_wake()
                for _ in range(50):
                    if stream._route_state.primary_probe_pending:
                        break
                    await asyncio.sleep(0.01)
                assert stream._route_state.primary_probe_pending is True
                assert stream._route_state.next_probe_at_ms == 0

                # Turn 2: real turn probes primary, succeeds, settles back to primary!
                ev2 = [ev async for ev in stream(_req(_spec("anthropic", "claude-opus-4-6")), None)]
                assert any(
                    isinstance(ev, StreamTextDelta) and "anthropic" in ev.delta for ev in ev2
                )
                assert stream._route_state.active is None
                assert any(target is None for target, _ in route_edges)
                # Controller exits cleanly once route clears.
                await asyncio.sleep(0.02)
                assert not stream._recovery_probe.is_running
            finally:
                await stream.close()
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_controller_stops_probing_on_auth_error(self, tmp_path: Path) -> None:
        store = AuthStore(tmp_path / "auth.db")
        try:
            store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})
            state = FailoverRouteState()
            await state.activate(
                FallbackTarget("openai/gpt-5.4"),
                "transient 503",
                probe_eligible=True,
                probe_initial_delay_ms=1,
                probe_interval_ms=50,
            )
            state.next_probe_at_ms = 1

            async def _auth_fail(_req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                raise ProviderError(401, "revoked", retryable=False, kind="auth")
                yield  # pragma: no cover

            ctrl = RecoveryProbeController(
                route_state=state,
                auth_store=store,
                get_settings=lambda: {"retry": {"recoveryProbeEnabled": True}},
                get_primary_spec=lambda: _spec("anthropic", "claude-opus-4-6"),
                client_for=lambda _m: _FakeClient(_auth_fail),
            )
            ctrl.ensure_started()
            for _ in range(50):
                if not state.probe_eligible and not ctrl.is_running:
                    break
                await asyncio.sleep(0.01)
            assert state.probe_eligible is False
            assert state.next_probe_at_ms == 0
            assert not ctrl.is_running
            await ctrl.aclose()
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_close_cancels_probe_before_closing_http_transport(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = AuthStore(tmp_path / "auth.db")
        try:
            store.upsert_credential("anthropic", {"type": "api_key", "key": "sk-ant"})
            stream = create_stream_fn(
                store,
                {"retry": {"recoveryProbeEnabled": True}},
                session_id="s-close-order",
            )
            order: list[str] = []
            probe_started = asyncio.Event()

            async def _slow_probe(_req: ChatRequest, _tok: str) -> AsyncIterator[StreamEvent]:
                probe_started.set()
                try:
                    await asyncio.sleep(10)
                    yield StreamEndEvent(stop_reason="stop")
                except asyncio.CancelledError:
                    order.append("probe_cancelled")
                    raise

            orig_aclose = stream._http.aclose

            async def _tracked_http_aclose() -> None:
                order.append("http_closed")
                await orig_aclose()

            monkeypatch.setattr(stream._http, "aclose", _tracked_http_aclose)
            monkeypatch.setattr(stream, "_client_for", lambda _m: _FakeClient(_slow_probe))

            stream._primary_selector = "anthropic/claude-opus-4-6"
            stream._primary_spec = _spec("anthropic", "claude-opus-4-6")
            await stream._route_state.activate(
                FallbackTarget("openai/gpt-5.4"),
                "transient 503",
                probe_eligible=True,
                probe_initial_delay_ms=1,
                probe_interval_ms=60_000,
            )
            stream._route_state.next_probe_at_ms = 1
            stream._ensure_recovery_probe()
            await asyncio.wait_for(probe_started.wait(), timeout=2.0)

            await stream.close()
            assert order == ["probe_cancelled", "http_closed"]
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_withdraw_fallback_apply_settings_restore_and_fork(self, tmp_path: Path) -> None:
        store = AuthStore(tmp_path / "auth.db")
        try:
            stream = create_stream_fn(
                store,
                {
                    "retry": {
                        "recoveryProbeEnabled": True,
                        "recoveryProbeInitialDelayMs": 900_000,
                        "recoveryProbeIntervalMs": 1_800_000,
                    }
                },
                session_id="s-lifecycle",
            )
            try:
                # restore_fallback seeds probe state synchronously without spawning a task.
                stream.restore_fallback(
                    "openai/gpt-5.4",
                    None,
                    "anthropic/claude-opus-4-6",
                )
                assert stream._route_state.probe_eligible is True
                assert stream._route_state.next_probe_at_ms > 0
                assert stream._recovery_probe is None

                # First async entry starts the controller.
                stream._primary_spec = _spec("anthropic", "claude-opus-4-6")
                stream._ensure_recovery_probe()
                assert stream._recovery_probe is not None and stream._recovery_probe.is_running

                # Disabling via apply_settings stops the controller.
                stream.apply_settings({"retry": {"recoveryProbeEnabled": False}})
                await asyncio.sleep(0.02)
                assert stream._recovery_probe is None or not stream._recovery_probe.is_running

                # Re-enable, start, then withdraw_fallback (set_model) cancels & clears.
                stream.apply_settings({"retry": {"recoveryProbeEnabled": True}})
                stream._ensure_recovery_probe()
                assert stream._recovery_probe is not None and stream._recovery_probe.is_running
                stream.withdraw_fallback()
                await asyncio.sleep(0.02)
                assert stream._recovery_probe is None or not stream._recovery_probe.is_running
                assert stream._route_state.active is None

                # fork() produces an independent stream with its own probe controller slot.
                child = stream.fork("s-child")
                assert child is not stream
                assert child._route_state is not stream._route_state
                assert child._recovery_probe is None
                await child.close()
            finally:
                await stream.close()
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_preflight_usage_healthy_preserves_background_probe_reason(
        self, tmp_path: Path
    ) -> None:
        """Wave 1 Minor #2: healthy usageAwareFallback preflight must not
        overwrite an already-armed background recovery probe reason.
        """
        from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport

        store = AuthStore(tmp_path / "auth.db")
        try:
            store.upsert_credential(
                "anthropic",
                {
                    "type": "oauth",
                    "access": "tok-healthy",
                    "refresh": "ref-healthy",
                    "expires": 9_999_999_999_999,
                    "email": "user@example.com",
                },
            )
            stream = create_stream_fn(
                store,
                {
                    "retry": {
                        "enabled": True,
                        "modelFallback": True,
                        "usageAwareFallback": True,
                        "fallbackChains": {"default": ["openai/gpt-5.4"]},
                    }
                },
                session_id="s-preflight-preserve",
            )
            healthy_report = UsageReport(
                provider="anthropic",
                limits=[
                    UsageLimit(
                        id="anthropic:5h",
                        label="5 hour",
                        amount=UsageAmount(used=10.0, limit=100.0, unit="percent"),
                        window="5h",
                        shared=True,
                        resets_at_ms=10**15,
                    )
                ],
            )
            try:
                primary = _spec("anthropic", "claude-opus-4-6")
                stream._primary_selector = "anthropic/claude-opus-4-6"
                stream._primary_spec = primary
                await stream._route_state.activate(
                    FallbackTarget("openai/gpt-5.4"),
                    "primary quota",
                    quota=True,
                    probe_eligible=True,
                    probe_initial_delay_ms=60_000,
                    probe_interval_ms=60_000,
                )
                stream._route_state.schedule_primary_probe(
                    "primary model recovered (background probe)"
                )
                usage_calls = 0

                def _fake_fetch_usage(*_a: Any, **_k: Any) -> UsageReport:
                    nonlocal usage_calls
                    usage_calls += 1
                    return healthy_report

                async def _no_refresh(_self: AuthStore, row: Any, **_kwargs: Any) -> dict[str, Any]:
                    return dict(row.data)

                with (
                    patch(
                        "local_operator.providers.usage.fetch_usage",
                        side_effect=_fake_fetch_usage,
                    ),
                    patch.object(AuthStore, "_ensure_oauth_fresh", _no_refresh),
                ):
                    await stream.preflight_usage(primary)

                assert usage_calls == 1
                assert stream._route_state.primary_probe_pending is True
                assert (
                    stream._route_state.primary_probe_reason
                    == "primary model recovered (background probe)"
                )
            finally:
                await stream.close()
        finally:
            store.close()
