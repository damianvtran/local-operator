"""Stage B regression tests: quota/failover robustness, sticky cache locality,
<300ms hot paths, active-worker voice steering, stream preemption, and terminal
session_deleted SSE."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from local_operator.computer_use.system1 import (
    System1RouteBench,
)
from local_operator.computer_use.worker import (
    ComputerUseWorkerController,
    ComputerUseWorkerRecord,
    find_active_workers_for_session,
    register_live_controller,
    unregister_live_controller,
)
from local_operator.harness.loop import AgentLoop, LoopContext
from local_operator.harness.types import (
    AbortSignal,
    AgentTool,
    ChatRequest,
    LoopConfig,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
)
from local_operator.model.configure import create_stream_fn
from local_operator.providers.account_affinity import request_compatibility
from local_operator.providers.auth_store import AuthStore, failure_block_window
from local_operator.providers.failover import (
    FailoverRouteState,
    FallbackTarget,
    ProviderError,
    is_usage_limit_error,
    stream_with_failover,
)
from local_operator.providers.usage import (
    UsageAmount,
    UsageLimit,
    UsageReport,
    shared_tier_saturation,
    usage_health,
)
from local_operator.server.utils.desktop_sessions import DesktopSessions
from local_operator.voice import slot as voice_slot


def _oauth(token: str, account_id: str) -> dict[str, Any]:
    return {
        "type": "oauth",
        "access": token,
        "refresh": f"refresh-{token}",
        "expires": int(time.time() * 1000) + 3_600_000,
        "account_id": account_id,
    }


def _report_with(
    *,
    used: float,
    resets_at_ms: int | None = None,
    shared: bool = True,
    tier: str | None = None,
) -> UsageReport:
    return UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used=used, limit=100.0, unit="percent"),
                window="5h",
                shared=shared,
                tier=tier,
                resets_at_ms=resets_at_ms,
            )
        ],
    )


# ---------------------------------------------------------------------------
# HIGH-1: Expired windows & non-finite fractions in usage.py
# ---------------------------------------------------------------------------


def test_high1_expired_included_window_is_skipped_and_nan_guarded() -> None:
    now_ms = 1_800_000_000_000.0
    expired = UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used=100.0, limit=100.0, unit="percent"),
                window="5h",
                shared=True,
                resets_at_ms=int(now_ms - 1_000),
            ),
            UsageLimit(
                id="anthropic:7d",
                label="7 day",
                amount=UsageAmount(used=20.0, limit=100.0, unit="percent"),
                window="7d",
                shared=True,
                resets_at_ms=int(now_ms + 3_600_000),
            ),
            UsageLimit(
                id="anthropic:nan",
                label="NaN window",
                amount=UsageAmount(used=float("nan"), limit=100.0, unit="percent"),
                window="5h",
                shared=True,
                resets_at_ms=int(now_ms + 3_600_000),
            ),
        ],
    )
    health = usage_health(expired, "claude-opus-5", reserve_percent=10.0, now_ms=now_ms)
    assert health.state == "healthy"
    assert health.remaining_fraction == pytest.approx(0.8)

    shared_rem, tier_binding = shared_tier_saturation(expired, reserve_percent=10.0, now_ms=now_ms)
    assert shared_rem == pytest.approx(0.8)
    assert tier_binding is False


# ---------------------------------------------------------------------------
# HIGH-2: Indeterminate primary reprobe under usageAwareFallback: true
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_high2_indeterminate_usage_arms_probe_only_after_cooldown_due(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("openai", {"key": "fixture-key-openai-1", "type": "api_key"})
    store.upsert_credential("anthropic", _oauth("oauth-a", "acct-a"))
    store.upsert_credential("zai", {"key": "fixture-key-zai", "type": "api_key"})

    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {"default": ["zai/glm-5.3"]},
            }
        },
        session_id="sess-high2",
    )
    try:
        # 1) API-key primary with expired cooldown -> schedules probe.
        openai_spec = ModelSpec(provider="openai", model_id="gpt-5.4")
        stream._primary_selector = "openai/gpt-5.4"
        stream._route_state.active = FallbackTarget("zai/glm-5.3", None)
        stream._route_state.quota_pinned = True
        stream._route_state.primary_retry_at_ms = int(time.time() * 1000) - 5_000
        stream.begin_message()
        await stream.preflight_usage(openai_spec)
        assert stream._route_state.primary_probe_pending is True

        # 2) OAuth primary with report=None BEFORE cooldown -> does NOT probe.
        anth_spec = ModelSpec(provider="anthropic", model_id="claude-opus-5")
        stream._primary_selector = "anthropic/claude-opus-5"
        stream._route_state.active = FallbackTarget("zai/glm-5.3", None)
        stream._route_state.quota_pinned = True
        stream._route_state.primary_probe_pending = False
        stream._route_state.primary_retry_at_ms = int(time.time() * 1000) + 60_000
        stream.begin_message()
        with patch("local_operator.providers.usage.fetch_usage", return_value=None):
            await stream.preflight_usage(anth_spec)
        assert stream._route_state.primary_probe_pending is False

        # 3) Same report=None AFTER cooldown -> schedules probe.
        stream._route_state.primary_retry_at_ms = int(time.time() * 1000) - 5_000
        stream._usage_checked_at = 0.0
        stream.begin_message()
        with patch("local_operator.providers.usage.fetch_usage", return_value=None):
            await stream.preflight_usage(anth_spec)
        assert stream._route_state.primary_probe_pending is True
    finally:
        await stream.close()
        store.close()


# ---------------------------------------------------------------------------
# HIGH-3: Stable request_compatibility & in-process warm session stickiness
# ---------------------------------------------------------------------------


def test_high3_request_compatibility_ignores_effort_tail_blocks_and_deferred_tools() -> None:
    spec_med = ModelSpec(provider="anthropic", model_id="claude-opus-5", reasoning_effort="medium")
    spec_hi = ModelSpec(provider="anthropic", model_id="claude-opus-5", reasoning_effort="high")

    async def _noop_exec(*_a: Any, **_k: Any) -> Any:
        return None

    base = ChatRequest(
        model=spec_med,
        system_blocks=["stable head 1", "stable head 2", "volatile tail v1"],
        messages=[Message.user("hello")],
        tools=[
            AgentTool(
                name="read",
                description="read",
                parameters={"type": "object"},
                execute=_noop_exec,
            )
        ],
    )
    varied = ChatRequest(
        model=spec_hi,
        system_blocks=["stable head 1", "stable head 2", "volatile tail v2"],
        messages=[Message.user("hello"), Message.user("follow-up")],
        tools=[
            AgentTool(
                name="read",
                description="read",
                parameters={"type": "object"},
                execute=_noop_exec,
            ),
            AgentTool(
                name="bash",
                description="bash",
                parameters={"type": "object"},
                execute=_noop_exec,
            ),
        ],
    )
    assert request_compatibility(base) == request_compatibility(varied)

    # Changing the stable head (e.g. language) STILL changes compatibility.
    diff_head = base.model_copy(
        update={"system_blocks": ["preferred language is French (fr)", "stable head 2", "tail"]}
    )
    assert request_compatibility(base) != request_compatibility(diff_head)


@pytest.mark.asyncio
async def test_high3_warm_session_sticky_preserved_for_non_lifetime_provider(
    tmp_path: Path,
) -> None:
    store = AuthStore(tmp_path / "auth.db")
    try:
        row1 = store.upsert_credential(
            "deepseek", {"key": "fixture-key-ds-1", "type": "api_key", "source": "login"}
        )
        row2 = store.upsert_credential(
            "deepseek", {"key": "fixture-key-ds-2", "type": "api_key", "source": "login"}
        )
        assert row1.id != row2.id
        store.pin_session_credential("deepseek", "sess-warm", row2.id)
        store.record_warm_sticky_success("deepseek", "sess-warm", row2.id)

        key = await store.get_api_key("deepseek", session_id="sess-warm")
        assert key == "fixture-key-ds-2"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# HIGH-4: Primary provider API key fallback before leaving provider
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_high4_depleted_oauth_checks_primary_api_key_before_outer_fallback(
    tmp_path: Path,
) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-spent", "acct-spent"))
    store.upsert_credential("anthropic", {"key": "fixture-key-ant-api-healthy", "type": "api_key"})
    store.upsert_credential("zai", {"key": "fixture-key-zai", "type": "api_key"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["zai/glm-5.3"]},
            }
        },
        session_id="sess-high4",
    )
    try:
        model = ModelSpec(provider="anthropic", model_id="claude-opus-5")
        stream.begin_message()
        with patch(
            "local_operator.providers.usage.fetch_usage",
            return_value=_report_with(used=100.0, resets_at_ms=int(time.time() * 1000) + 3_600_000),
        ):
            await stream.preflight_usage(model)
        # Stayed on anthropic (via lower-tier api_key) instead of jumping to zai.
        assert stream._route_state.active is None
    finally:
        await stream.close()
        store.close()


# ---------------------------------------------------------------------------
# MEDIUM-1: Snapshot-copy fork route inheritance & guarded child->parent mirror
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_medium1_fork_snapshot_inherits_route_and_mirrors_recovery(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    parent = create_stream_fn(
        store,
        {"retry": {"fallbackChains": {"default": ["openai/gpt-5.4"]}}},
        session_id="parent-m1",
    )
    child = None
    pinned_child = None
    try:
        parent._primary_selector = "anthropic/claude-opus-5"
        await parent._route_state.activate(
            FallbackTarget("openai/gpt-5.4", None),
            "anthropic depleted",
            cooldown_ms=120_000,
            quota=True,
        )

        # Inherit-model child gets snapshot copy, NOT shared object reference.
        child = parent.fork("child-m1", inherit_route_state=True)
        assert child._route_state is not parent._route_state
        assert child._route_state.active == FallbackTarget("openai/gpt-5.4", None)
        assert child._route_state.quota_pinned is True
        assert child._primary_selector == "anthropic/claude-opus-5"

        # Pinned-model child does NOT inherit parent failover route.
        pinned_child = parent.fork("pinned-m1", inherit_route_state=False)
        assert pinned_child._route_state.active is None

        # When inherit child recovers on same primary selector, parent clears sticky pin.
        await child._route_state.clear_settled("primary recovered")
        assert parent._route_state.active is None
    finally:
        if pinned_child is not None:
            await pinned_child.close()
        if child is not None:
            await child.close()
        await parent.close()
        store.close()


# ---------------------------------------------------------------------------
# MEDIUM-2 & MEDIUM-3: Short 429 burst window & tightened weak usage markers
# ---------------------------------------------------------------------------


def test_medium2_short_burst_429_bounded_window() -> None:
    scope, window_ms = failure_block_window(2_000, usage_limited=True, model_id="claude-opus-5")
    assert scope == "model:opus"
    assert window_ms == 5_000

    # Long/unknown 429 still honors 60s floor.
    _, long_ms = failure_block_window(None, usage_limited=True, model_id="claude-opus-5")
    assert long_ms == 60_000


def test_medium3_weak_usage_markers_exclude_non_quota_prose_and_input_refusals() -> None:
    assert (
        is_usage_limit_error(ProviderError(None, "Invalid parameter usage in tool schema")) is False
    )
    assert (
        is_usage_limit_error(
            ProviderError(None, "Output blocked due to content policy safety usage")
        )
        is False
    )
    assert is_usage_limit_error(ProviderError(None, "Insufficient quota for this billing cycle"))


# ---------------------------------------------------------------------------
# MEDIUM-4: Anti-flap minimum cooldown + recovery hysteresis
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_medium4_preflight_quota_pin_sets_min_cooldown_and_recovery_hysteresis(
    tmp_path: Path,
) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-1", "acct-1"))
    store.upsert_credential("anthropic", _oauth("oauth-2", "acct-2"))
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["anthropic/claude-sonnet-5"]},
            }
        },
        session_id="sess-m4",
    )
    try:
        model = ModelSpec(provider="anthropic", model_id="claude-opus-5")
        stream._primary_selector = "anthropic/claude-opus-5"
        await stream._route_state.activate(
            FallbackTarget("anthropic/claude-sonnet-5", None),
            "reserve hop",
            cooldown_ms=60_000,
            quota=True,
        )
        # 12% remaining is above 10% reserve, but BELOW 10% + 5% hysteresis -> no probe!
        stream.begin_message()
        with patch(
            "local_operator.providers.usage.fetch_usage",
            return_value=_report_with(used=88.0, resets_at_ms=int(time.time() * 1000) + 3_600_000),
        ):
            await stream.preflight_usage(model)
        assert stream._route_state.primary_probe_pending is False

        # 20% remaining clears 15% hysteresis -> arms recovery probe!
        stream._usage_checked_at = 0.0
        stream.begin_message()
        with patch(
            "local_operator.providers.usage.fetch_usage",
            return_value=_report_with(used=80.0, resets_at_ms=int(time.time() * 1000) + 3_600_000),
        ):
            await stream.preflight_usage(model)
        assert stream._route_state.primary_probe_pending is True
    finally:
        await stream.close()
        store.close()


# ---------------------------------------------------------------------------
# LOW-2 & LOW-3: System1RouteBench strict benching & deferred fast refusal
# ---------------------------------------------------------------------------


def test_low2_system1_route_bench_strict_rules_and_single_probe_recovery() -> None:
    now = [1000.0]
    bench = System1RouteBench(clock=lambda: now[0])

    # Single 5xx blip or 400 NEVER benches.
    bench.record_failure("radient", status=503)
    bench.record_failure("radient", status=503)
    assert bench.is_benched("radient") is False
    bench.record_failure("radient", status=400)
    assert bench.is_benched("radient") is False

    # 3rd consecutive 5xx benches for >=60s.
    bench.record_failure("radient", status=503)
    assert bench.is_benched("radient") is True

    # 402 benches immediately for 300s.
    bench.record_failure("typesafe", status=402)
    assert bench.is_benched("typesafe") is True

    # Preferred healthy leg floats to the front.
    bench.record_success("openrouter")
    ordered = bench.order_legs(["radient", "typesafe", "openrouter"], key=lambda x: x)
    assert ordered == ["openrouter"]

    # After 65s, radient cooldown expires -> eligible for single-probe recovery.
    now[0] += 65.0
    ordered_after = bench.order_legs(["radient", "typesafe", "openrouter"], key=lambda x: x)
    assert "radient" in ordered_after
    assert "typesafe" not in ordered_after


@pytest.mark.asyncio
async def test_low3_fast_refusal_deferred_until_standard_retry_succeeds(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", {"key": "fixture-key-ant-1", "type": "api_key"})
    route = FailoverRouteState()

    class _BothFailClient:
        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, req: ChatRequest, api_key: str, signal: Any = None):
            self.calls += 1
            if self.calls == 1:
                raise ProviderError(429, "rate limit", retryable=True)
            raise ProviderError(500, "backend down", retryable=False)
            yield  # pragma: no cover

    client = _BothFailClient()
    req = ChatRequest(
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5", fast_mode=True),
        messages=[Message.user("hi")],
    )
    with pytest.raises(ProviderError):
        async for _ in stream_with_failover(
            req,
            store,
            {},
            lambda _p: client,
            route_state=route,
        ):
            pass
    # Standard-speed retry failed too, so bare 429 did NOT permanently disable fast mode.
    assert "anthropic/claude-opus-5" not in route.fast_refused
    store.close()


# ---------------------------------------------------------------------------
# Voice/Typed Steering, Stream Preemption, and Terminal session_deleted SSE
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_turn_preserving_stream_preemption_zero_failover_penalty() -> None:
    """interrupt_stream_for_steer cuts an obsolete non-tool LLM stream cleanly
    and immediately drains steering messages with zero error or failover penalty."""
    preempt_holder: list[AbortSignal | None] = []
    steered_queue: list[Message] = []
    stream_calls: list[list[str]] = []
    first_chunk_sent = asyncio.Event()

    async def fake_stream(request: ChatRequest, signal: AbortSignal | None):
        user_texts = [m.text for m in request.messages if m.role == "user"]
        stream_calls.append(user_texts)
        if len(stream_calls) == 1:
            yield StreamTextDelta(delta="stale ")
            first_chunk_sent.set()
            # Park forever unless preempted!
            await asyncio.sleep(30.0)
            yield StreamEndEvent(stop_reason="stop")
        else:
            yield StreamTextDelta(delta="steered answer")
            yield StreamEndEvent(stop_reason="stop")

    async def drain_steering():
        items = list(steered_queue)
        steered_queue.clear()
        return items

    config = LoopConfig(
        model=ModelSpec(provider="openai", model_id="gpt-5.4"),
        convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        stream_fn=fake_stream,
        get_steering_messages=drain_steering,
        register_stream_preempt=lambda sig: preempt_holder.append(sig),
    )
    context = LoopContext(messages=[])
    loop = AgentLoop()

    events: list[Any] = []

    async def run_driver() -> None:
        async for ev in loop.run([Message.user("original request")], context, config):
            events.append(ev)

    task = asyncio.create_task(run_driver())
    await asyncio.wait_for(first_chunk_sent.wait(), timeout=2.0)

    active_preempt = preempt_holder[-1]
    assert active_preempt is not None
    steered_queue.append(Message.user("actually do X instead"))
    t0 = time.monotonic()
    active_preempt.abort("voice_steer_superseded")
    await asyncio.wait_for(task, timeout=2.0)
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert elapsed_ms < 500.0
    assert len(stream_calls) == 2
    assert "actually do X instead" in stream_calls[1]
    agent_end = events[-1]
    assert agent_end.aborted is False
    assert agent_end.error is None


@pytest.mark.asyncio
async def test_active_worker_direct_steer_and_session_deleted_sse(tmp_path: Path) -> None:
    """mode='steer' forwards synchronously to an active ComputerUseWorker
    (advancing generation + publishing computer_worker_steered SSE), and
    DesktopSessions.delete emits terminal session_deleted SSE."""
    from local_operator.computer_use.trajectory import TrajectoryStore
    from local_operator.server.utils.desktop_sessions import DesktopSessionBridge

    root = tmp_path / "cfg"
    (root / "sessions" / "a1b2c3d4e5f6").mkdir(parents=True)
    (root / "sessions" / "a1b2c3d4e5f6" / "meta.json").write_text(
        json.dumps({"id": "a1b2c3d4e5f6", "name": "Computer", "cwd": str(tmp_path)}),
        encoding="utf-8",
    )

    pool = DesktopSessions(root)
    bridge = DesktopSessionBridge(
        root,
        "a1b2c3d4e5f6",
        cwd=str(tmp_path),
    )
    pool.bridges["a1b2c3d4e5f6"] = bridge
    sub = bridge.subscribe()

    # Register a live non-terminal ComputerUseWorker owned by a1b2c3d4e5f6.
    controller = ComputerUseWorkerController(
        config_dir=root,
        session_id="a1b2c3d4e5f6",
    )
    traj = TrajectoryStore(root / "sessions" / "a1b2c3d4e5f6", "worker-1", "a1b2c3d4e5f6")
    rec = ComputerUseWorkerRecord(
        worker_id="worker-1",
        session_id="a1b2c3d4e5f6",
        goal="fill form",
        trajectory=traj,
        state="running",
        generation=1,
    )
    controller._workers["worker-1"] = rec
    register_live_controller(controller)
    try:
        matches = find_active_workers_for_session("a1b2c3d4e5f6")
        assert len(matches) == 1

        # Steer worker directly and publish SSE frame.
        steered = await controller.steer(
            "worker-1", command="instruct", instruction="stop and save"
        )
        assert steered["generation"] == 2
        assert rec.generation == 2
        assert rec.latest_instruction == "stop and save"

        ok = await pool.announce_computer_worker_steered(
            "a1b2c3d4e5f6",
            worker_id="worker-1",
            generation=rec.generation,
            request_id="req-steer-1",
        )
        assert ok is True
        frame, _ = sub.queue.get_nowait()
        assert frame["type"] == "computer_worker_steered"
        assert frame["payload"]["worker_id"] == "worker-1"
        assert frame["payload"]["generation"] == 2
        assert frame["payload"]["request_id"] == "req-steer-1"

        # Now close via forget with terminal session_deleted frame (same path as delete()).
        await pool.forget(
            "a1b2c3d4e5f6",
            terminal_frame=(
                "session_deleted",
                {"type": "session_deleted", "session_id": "a1b2c3d4e5f6"},
            ),
        )
        term_item = sub.queue.get_nowait()
        assert term_item is not None
        term_frame, _ = term_item
        assert term_frame["type"] == "session_deleted"
        assert term_frame["payload"]["session_id"] == "a1b2c3d4e5f6"
        assert sub.queue.get_nowait() is None
    finally:
        unregister_live_controller(controller)
        await pool.close()


def test_voice_slot_cache_invalidation(tmp_path: Path) -> None:
    assert voice_slot.read_slot(tmp_path) is None
    voice_slot.enable(tmp_path, "sess-1", now_ms=1_700_000_000_000)
    first = voice_slot.read_slot(tmp_path)
    assert first is not None and first.session_id == "sess-1"
    # Second read hits (mtime_ns, size) cache.
    second = voice_slot.read_slot(tmp_path)
    assert second == first
    # Disable unlinks slot -> cache invalidates cleanly.
    voice_slot.disable(tmp_path, "sess-1")
    assert voice_slot.read_slot(tmp_path) is None
