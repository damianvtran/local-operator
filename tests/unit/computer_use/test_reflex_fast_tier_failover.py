"""Real-path wiring: the reflex lane walks the resolver's fast-tier cascade.

Builds a ``ComputerSession`` whose resolved tiers carry a provider-relative
``fast`` tier plus a cross-provider fallback, fails the primary candidate and
asserts the next candidate serves the same request and is recorded on the
reflex receipt (design §4.12).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.analytics import recorder
from local_operator.analytics.store import AnalyticsStore
from local_operator.computer_use.dual_process import (
    DesktopContextCache,
    FrontmostContextSnapshot,
    ReflexActionReceipt,
    TurnActionLedger,
    invoke_reflex_model,
    order_reflex_routes,
)
from local_operator.computer_use.session import ComputerSession
from local_operator.harness.types import (
    AbortSignal,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
)
from local_operator.model.configure import SessionStreamFn, build_model_spec
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.model_tiers import ResolvedModelTiers, TierTarget
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")) or name.endswith("_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    return root


@pytest.fixture(autouse=True)
def _cheap_tier_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fictional tier ids must not hit the metadata resolver (network) per call.

    ``TierTarget.to_model_spec`` resolves model metadata, and ``claude-fast`` /
    ``gpt-fast`` are test-only ids the registry cannot describe: every call
    went out to the provider listing and price catalogues. The reflex lane now
    awaits that resolution in a worker thread instead of blocking the loop
    (``invoke_reflex_model``), so the 5 s turn budget these tests allow was
    spent on metadata fetches and the lane never reached its candidate. The
    failover ordering under test needs no metadata.
    """
    from local_operator.harness.types import ModelSpec

    def _spec(self: TierTarget) -> ModelSpec:
        return ModelSpec(
            provider=self.provider,
            model_id=self.model_id,
            reasoning_effort=self.reasoning_effort,
        )

    monkeypatch.setattr(TierTarget, "to_model_spec", _spec)


class _ScriptedDesktopCache:
    def __init__(self, snap: FrontmostContextSnapshot) -> None:
        self.snap = snap

    def peek(self, **_kw: Any) -> FrontmostContextSnapshot | None:
        return self.snap

    async def snapshot(self, **_kw: Any) -> FrontmostContextSnapshot:
        return self.snap

    def start_prewarm(self, **_kw: Any) -> None:
        return None

    async def aclose(self) -> None:
        return None


def _snap() -> FrontmostContextSnapshot:
    return FrontmostContextSnapshot(
        captured_at_ms=int(time.time() * 1000),
        focus_epoch=1,
        app_id="com.google.Chrome",
        app_name="Google Chrome",
        window_title=None,
        secure_input=False,
        running_apps=(("com.google.Chrome", "Google Chrome"), ("com.apple.finder", "Finder")),
        active_worker_id=None,
        active_worker_goal=None,
        aida_name=None,
        companion_available=True,
        apps_age_ms=120,
    )


_TIERS = ResolvedModelTiers(
    large=TierTarget("anthropic", "claude-opus-5-5", source="session_default"),
    mid=TierTarget("anthropic", "claude-sonnet-5-5", source="same_provider"),
    mini=None,
    fast=TierTarget("anthropic", "claude-fast", source="same_provider"),
    fast_fallbacks=(TierTarget("openai", "gpt-fast", source="cross_provider_fallback"),),
)


def _install_cache(cs: ComputerSession, cache: Any) -> None:
    cs._desktop_context_cache = cache


_REFLEX_ANSWER = {
    "intent_class": "instant_answer",
    "action_kind": "hud_answer",
    "confidence": 0.95,
    "needs_system2": False,
    "hud_step": "Answered",
    "hud_text": "Google Chrome is frontmost.",
}


def _seed_routes(
    root: Path,
    *,
    outcome: str = "ProviderError",
    repeats: int = 2,
    age_days: int = 1,
    purpose: str = "computer_reflex",
) -> None:
    ts = time.time_ns() // 1_000_000 - age_days * 86_400_000
    with contextlib.closing(AnalyticsStore(root / "analytics.db")) as store:
        conn = store._connect()
        assert conn is not None
        conn.executemany(
            "INSERT INTO calls (session_id, ts_ms, purpose,"
            " provider, model_id, outcome, duration_ms)"
            " VALUES ('resumed', ?, ?, ?, ?, ?, ?)",
            [
                (ts, purpose, "anthropic", "claude-fast", outcome, 410),
                (ts, purpose, "openai", "gpt-fast", "stop", 825),
            ]
            * repeats,
        )
        conn.commit()


@pytest.mark.parametrize(
    "options",
    [
        {"repeats": 1},
        {"age_days": 8},
        {"purpose": "turn"},
        {"outcome": "CancelledError"},  # user Stop before the timeout
        {"outcome": "stop"},
    ],
)
def test_weak_or_unrelated_evidence_preserves_routing(
    isolated_env: Path, options: dict[str, Any]
) -> None:
    _seed_routes(isolated_env, **options)
    assert _TIERS.fast is not None
    routes = (_TIERS.fast, *_TIERS.fast_fallbacks)
    assert order_reflex_routes(routes, config_dir=isolated_env, session_id="resumed") == routes


def test_only_eligible_unpinned_routes_can_move(isolated_env: Path) -> None:
    assert _TIERS.fast is not None
    first, second = _TIERS.fast, _TIERS.fast_fallbacks[0]

    def rank(*routes: TierTarget, session: str = "resumed") -> tuple[TierTarget, ...]:
        return order_reflex_routes(routes, config_dir=isolated_env, session_id=session)

    assert rank(first, second) == (first, second)
    assert not (isolated_env / "analytics.db").exists()
    _seed_routes(isolated_env)
    assert rank(first, second) == (second, first)
    assert rank(first, second, session="new") == (first, second)
    override = replace(first, source="effort_tier_override")
    assert rank(override, second) == (override, second)
    changed = replace(second, provider="different")
    assert rank(first, changed) == (first, changed)
    # A busy session ages old failures out of the bounded lookup even within
    # the time window. No unbounded scans of chat or planner activity.
    _seed_routes(isolated_env, purpose="turn", repeats=32)
    assert rank(first, second) == (first, second)


@pytest.mark.asyncio()
@pytest.mark.parametrize("owned", [False, True])
async def test_reflex_prewarm_is_single_flight_session_work_until_teardown(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch, owned: bool
) -> None:
    """An attach probe can outlast a turn without being a queued steer."""
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    cancelling = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    final_hook: list[bool] = []

    def resolve(_: ComputerSession) -> ResolvedModelTiers:
        loop.call_soon_threadsafe(started.set)
        if release.wait(30):
            finished.set()
        return _TIERS

    async def observe_shutdown() -> None:
        # A sibling cancellation signals the actual disposal checkpoint. No
        # sleeps or assumptions about how quickly the local resolver runs.
        try:
            await asyncio.Event().wait()
        finally:
            cancelling.set()

    monkeypatch.setattr(ComputerSession, "resolve_model_tiers", resolve)
    monkeypatch.setattr(DesktopContextCache, "start_prewarm", lambda *a, **kw: None)
    directory = isolated_env / "sessions" / "prewarm"
    directory.mkdir(parents=True)
    session = ComputerSession(
        transcript=Transcript(directory),
        model=_TIERS.large.to_model_spec(),
        stream_fn=lambda *_: pytest.fail("unexpected model call"),
        tools=[],
        system_blocks_provider=lambda *_: [],
        cwd=str(isolated_env),
    )
    session.add_dispose_hook(lambda: final_hook.append(finished.is_set()), last=True)
    session._spawn_background(observe_shutdown())
    try:
        async with asyncio.timeout(20):
            await started.wait()
            assert not session._bg_tasks
            warm = session._reflex_prewarm
            assert warm is not None and warm in session._background_tasks
            session.trigger_context_prewarm()
            assert session._reflex_prewarm is warm and not warm.done()

            shutdown = asyncio.create_task(
                session.shutdown_owned_work("test") if owned else session.dispose()
            )
            await cancelling.wait()
            assert warm.cancelling() and not warm.done()
            assert not session.trigger_context_prewarm()
            release.set()
            result = await shutdown
            if owned:
                assert result is not None and result.complete
            assert warm.cancelled() and warm not in session._background_tasks
            assert final_hook == [True]
    finally:
        release.set()
        await session.dispose()


@pytest.mark.asyncio()
async def test_mini_promotion_preserves_lazy_classification_and_distinct_fallbacks(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_routes(isolated_env)
    first, working = _TIERS.fast, _TIERS.fast_fallbacks[0]
    assert first is not None
    untried = TierTarget("test", "untried")
    classified = TierTarget("test", "classified")
    tiers = replace(
        _TIERS,
        fast_fallbacks=(),
        mini=replace(first, reasoning_effort="low"),
        mini_fallbacks=(working, untried),
    )
    forks: list[ResolvedModelTiers] = []

    async def classify(resolved: ResolvedModelTiers) -> tuple[TierTarget, ...]:
        forks.append(resolved)
        return first, classified, working, untried

    directory = isolated_env / "sessions" / "resumed"
    directory.mkdir(parents=True)
    session = ComputerSession(
        transcript=Transcript(directory),
        model=_TIERS.large.to_model_spec(),
        stream_fn=lambda *_: pytest.fail("unexpected model call"),
        tools=[],
        system_blocks_provider=lambda *_: [],
        cwd=str(isolated_env),
    )
    monkeypatch.setattr(session._tier_resolver, "resolve_reflex_candidates", classify)
    try:
        routes = session._ordered_reflex_candidates(tiers)
        assert await anext(routes) == working
        assert await anext(routes) == first
        assert not forks
        assert [t async for t in routes] == [classified, untried]
        assert forks == [tiers]

        monkeypatch.setattr(
            "local_operator.computer_use.session.order_reflex_routes",
            lambda *a, **kw: pytest.fail("consulted history before explicit selection"),
        )
        pinned = replace(first, source="effort_tier_override")
        async with contextlib.aclosing(
            session._ordered_reflex_candidates(replace(tiers, fast=pinned))
        ) as routes:
            assert await anext(routes) == pinned
        assert forks == [tiers]
    finally:
        await session.dispose()


@pytest.mark.asyncio()
async def test_slow_catalogue_miss_cannot_launch_a_late_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.harness.types import ModelSpec

    release = threading.Event()
    finished = threading.Event()
    calls: list[str] = []

    def resolve(tier: TierTarget) -> ModelSpec:
        release.wait(2)
        finished.set()
        return ModelSpec(provider=tier.provider, model_id=tier.model_id)

    def stream(*args: Any) -> None:
        calls.append("sent")

    monkeypatch.setattr(
        "local_operator.model.configure.cached_model_info_stale_ok", lambda *_: None
    )
    monkeypatch.setattr(TierTarget, "to_model_spec", resolve)
    assert _TIERS.fast is not None
    try:
        with pytest.raises(asyncio.TimeoutError):
            await invoke_reflex_model(
                stream,
                tier=_TIERS.fast,
                utterance="Switch windows",
                snapshot=_snap(),
                abort=AbortSignal(),
                timeout_s=0.15,
            )
    finally:
        release.set()
    assert await asyncio.to_thread(finished.wait, 2)
    assert calls == []


def test_reflex_cache_hit_keeps_effort_without_live_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.model.registry import get_model_info

    target = TierTarget("anthropic", "claude-haiku-5-5", reasoning_effort="low")
    info = get_model_info(target.provider, target.model_id)
    monkeypatch.setattr(
        "local_operator.model.configure.cached_model_info_stale_ok", lambda *_: info
    )
    monkeypatch.setattr(TierTarget, "to_model_spec", lambda _: pytest.fail("live discovery"))
    assert target.to_reflex_model_spec().reasoning_effort == "low"
    assert replace(target, reasoning_effort=None).to_reflex_model_spec().reasoning_effort is None


async def _run_reflex_session(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str,
    tiers: ResolvedModelTiers,
    failing_models: set[str],
) -> tuple[dict[str, Any], list[ReflexActionReceipt]]:
    """Drive one real reflex turn; return seen models and captured receipts."""
    sdir = isolated_env / "sessions" / name
    sdir.mkdir(parents=True)
    seen: dict[str, Any] = {"reflex_models": [], "s2_calls": 0}

    async def _stream_fn(request: Any, signal: Any = None):
        if getattr(request, "purpose", "") == "computer_reflex":
            model_id = request.model.model_id
            seen["reflex_models"].append(model_id)
            if model_id in failing_models:
                raise RuntimeError(f"{model_id} unavailable")
            yield StreamStartEvent()
            yield StreamTextDelta(delta=json.dumps(_REFLEX_ANSWER))
            yield StreamEndEvent(stop_reason="stop")
            return
        seen["s2_calls"] += 1
        await asyncio.sleep(0.01)
        yield StreamStartEvent()
        yield StreamTextDelta(delta="Google Chrome is frontmost.")
        yield StreamEndEvent(stop_reason="stop")

    captured: list[ReflexActionReceipt] = []
    original_record = TurnActionLedger.record

    def _record(self: TurnActionLedger, receipt: ReflexActionReceipt) -> ReflexActionReceipt:
        stored = original_record(self, receipt)
        captured.append(stored)
        return stored

    monkeypatch.setattr(TurnActionLedger, "record", _record)

    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=build_model_spec("anthropic", "claude-opus-5-5"),
        stream_fn=_stream_fn,
        tools=[],
        system_blocks_provider=lambda _m=None: ["Head0", "Head1", "Tail"],
        cwd=str(isolated_env),
    )
    cs._tier_resolver.resolve = lambda *a, **kw: tiers  # type: ignore[method-assign]
    real_cache = cs._desktop_context_cache
    _install_cache(cs, _ScriptedDesktopCache(_snap()))
    try:
        await asyncio.wait_for(cs.prompt("What app is currently open?"), timeout=5.0)
    finally:
        await cs.dispose()
        if real_cache is not None:
            await real_cache.aclose()
    return seen, captured


@pytest.mark.asyncio()
async def test_resumed_route_still_asks_for_intent_on_an_information_request(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_routes(isolated_env)
    seen, captured = await _run_reflex_session(
        isolated_env, monkeypatch, name="resumed", tiers=_TIERS, failing_models={"claude-fast"}
    )
    assert seen["reflex_models"] == ["gpt-fast"]
    assert [receipt.action_kind for receipt in captured] == ["hud_answer"]


@pytest.mark.asyncio()
async def test_reflex_fails_over_to_next_fast_candidate_on_same_request(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen, captured = await _run_reflex_session(
        isolated_env,
        monkeypatch,
        name="fast_failover",
        tiers=_TIERS,
        failing_models={"claude-fast"},
    )
    # The primary fast candidate failed; the same request went to the fallback.
    assert seen["reflex_models"] == ["claude-fast", "gpt-fast"]
    assert captured, "reflex lane recorded no receipt"
    assert captured[0].served_by == "openai/gpt-fast"


@pytest.mark.asyncio()
async def test_reflex_falls_back_to_legacy_mini_when_every_fast_candidate_fails(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiers = ResolvedModelTiers(
        large=TierTarget("anthropic", "claude-opus-5-5", source="session_default"),
        mid=TierTarget("anthropic", "claude-sonnet-5-5", source="same_provider"),
        mini=TierTarget("anthropic", "claude-mini", source="same_provider"),
        fast=TierTarget("anthropic", "claude-fast", source="same_provider"),
        fast_fallbacks=(TierTarget("openai", "gpt-fast", source="cross_provider_fallback"),),
    )
    seen, captured = await _run_reflex_session(
        isolated_env,
        monkeypatch,
        name="fast_all_bad",
        tiers=tiers,
        failing_models={"claude-fast", "gpt-fast"},
    )
    # An all-bad fast tier never leaves the lane empty: legacy mini serves it.
    assert seen["reflex_models"] == ["claude-fast", "gpt-fast", "claude-mini"]
    assert captured, "reflex lane recorded no receipt"
    assert captured[0].served_by == "anthropic/claude-mini"


@pytest.mark.asyncio()
async def test_reflex_forks_large_model_for_unplaceable_candidate_and_uses_it(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session wiring: the real resolver forks the large model once, then orders it."""
    from local_operator.providers import model_fast_tier as fast_tier_mod
    from local_operator.providers.model_fast_tier import ModelMetadata

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    metadata = {
        "anthropic": (
            ModelMetadata(
                provider="anthropic",
                model_id="claude-chat",
                supports_vision=True,
                supports_tools=True,
                input_price=0.2,
                output_price=1.0,
            ),
            ModelMetadata(
                provider="anthropic",
                model_id="claude-new",
                supports_vision=None,
                supports_tools=True,
                input_price=0.05,
                output_price=0.1,
            ),
        )
    }
    monkeypatch.setattr(
        fast_tier_mod,
        "provider_model_metadata",
        lambda provider, **kw: metadata.get(provider, ()),
    )

    sdir = isolated_env / "sessions" / "fast_classified"
    sdir.mkdir(parents=True)
    seen: dict[str, Any] = {"fork_models": [], "reflex_models": [], "s2_calls": 0}

    async def _stream_fn(request: Any, signal: Any = None):
        purpose = getattr(request, "purpose", "")
        if purpose == "tier_classification":
            seen["fork_models"].append(request.model.model_id)
            yield StreamStartEvent()
            yield StreamTextDelta(delta=json.dumps({"claude-new": "fast"}))
            yield StreamEndEvent(stop_reason="stop")
            return
        if purpose == "computer_reflex":
            model_id = request.model.model_id
            seen["reflex_models"].append(model_id)
            if model_id != "claude-new":
                raise RuntimeError(f"{model_id} unavailable")
            yield StreamStartEvent()
            yield StreamTextDelta(delta=json.dumps(_REFLEX_ANSWER))
            yield StreamEndEvent(stop_reason="stop")
            return
        seen["s2_calls"] += 1
        await asyncio.sleep(0.01)
        yield StreamStartEvent()
        yield StreamTextDelta(delta="Google Chrome is frontmost.")
        yield StreamEndEvent(stop_reason="stop")

    captured: list[ReflexActionReceipt] = []
    original_record = TurnActionLedger.record

    def _record(self: TurnActionLedger, receipt: ReflexActionReceipt) -> ReflexActionReceipt:
        stored = original_record(self, receipt)
        captured.append(stored)
        return stored

    monkeypatch.setattr(TurnActionLedger, "record", _record)

    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=build_model_spec("anthropic", "claude-opus-5-5"),
        stream_fn=_stream_fn,
        tools=[],
        system_blocks_provider=lambda _m=None: ["Head0", "Head1", "Tail"],
        cwd=str(isolated_env),
    )
    real_cache = cs._desktop_context_cache
    _install_cache(cs, _ScriptedDesktopCache(_snap()))
    try:
        await asyncio.wait_for(cs.prompt("What app is currently open?"), timeout=5.0)
        # Second turn: the verdict is cached, so the fork never runs again.
        await asyncio.wait_for(cs.prompt("Still there?"), timeout=5.0)
    finally:
        if real_cache is not None:
            await real_cache.aclose()

    assert seen["fork_models"] == ["claude-opus-5-5"]
    # claude-chat (metadata-ranked) failed; the classified model served the lane.
    assert seen["reflex_models"][:2] == ["claude-chat", "claude-new"]
    assert captured, "reflex lane recorded no receipt"
    assert captured[0].served_by == "anthropic/claude-new"


@pytest.mark.asyncio()
@pytest.mark.parametrize("stop", [False, True])
async def test_reflex_dispatch_precedes_synchronous_session_open(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch, stop: bool
) -> None:
    """A task queued before the slow loop may still wait behind its synchronous setup."""
    calls: list[str] = []
    opened = asyncio.Event()
    race = threading.Event()
    directory = isolated_env / "sessions" / "resumed"
    directory.mkdir(parents=True)
    fast = TierTarget("openrouter", "anthropic/claude-haiku-5.5")
    tiers = replace(_TIERS, fast_fallbacks=(fast,))

    async def transport(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["model"])
        await opened.wait()  # Waiting for the model answer at launch would deadlock.
        packet = {"delta": {"content": json.dumps(_REFLEX_ANSWER)}, "finish_reason": "stop"}
        data = json.dumps({"id": "synthetic", "choices": [{"index": 0, **packet}]})
        return httpx.Response(
            200,
            text=f"data: {data}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    silent = recorder.AnalyticsRecorder()
    silent.close()
    monkeypatch.setattr(recorder, "_recorder", silent)
    store = AuthStore(db_path=isolated_env / "auth.db")
    store.upsert_credential("openrouter", {"key": "test-only", "type": "api_key"})
    http = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    stream = SessionStreamFn(store, {}, "resumed", http_client=http)
    session = ComputerSession(
        transcript=Transcript(directory),
        model=TierTarget("test", "mock").to_model_spec(),
        stream_fn=stream,
        tools=[],
        system_blocks_provider=lambda *_: [],
        cwd=str(isolated_env),
    )
    monkeypatch.setattr(session, "resolve_model_tiers", lambda: tiers)
    # The assertion is causal ordering, not a wall-clock bet on CI import speed.
    monkeypatch.setattr("local_operator.computer_use.session.HEAD_START_CAP_S", 10.0)
    cache = session._desktop_context_cache
    assert cache is not None
    cache.seed(_snap())
    opening = session._run_turn_pipeline
    base_opening = Session._run_turn_pipeline

    def load_spec(target: TierTarget) -> Any:
        # Make cold local metadata ready at the same time as the backend
        # opener. No sleeps or assumptions about worker scheduling.
        assert race.wait(timeout=10)
        if target != fast:
            raise RuntimeError("unavailable primary")
        return target.to_model_spec()

    async def ready(*args: Any, **kwargs: Any) -> None:
        if stop:
            session.abort("interrupted")
        race.set()
        await opening(*args, **kwargs)

    async def cold_open(*args: Any, **kwargs: Any) -> None:
        # Record the very first statement, before any I/O could let the
        # foreground task run. This prefix can block the only event loop.
        calls.append("open")
        opened.set()
        await base_opening(*args, **kwargs)

    monkeypatch.setattr(TierTarget, "to_reflex_model_spec", load_spec)
    monkeypatch.setattr(session, "_run_turn_pipeline", ready)
    monkeypatch.setattr(Session, "_run_turn_pipeline", cold_open)
    try:
        async with asyncio.timeout(15):
            await session.prompt("Which window is active?", input_mode="dictated")
            assert calls == (["open"] if stop else [fast.model_id, "open"])
            assert session._reflex_dispatch is None
    finally:
        race.set()
        await session.dispose()
        await stream.close()
        await http.aclose()
        store.close()


@pytest.mark.asyncio()
async def test_prompt_resolves_tiers_off_the_event_loop(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blocking cold tier resolve must not stall the event loop.

    The proof is deterministic rather than a wall-clock ceiling: a ticker
    coroutine must record at least one tick *during* the 0.4 s the resolver
    blocks its worker thread. If the resolve ran on the loop the loop could not
    schedule the ticker inside that window at all, while cold-start imports
    elsewhere in ``prompt`` (which can take seconds on a loaded host) fall
    outside the window and cannot fail the test.
    """
    sdir = isolated_env / "sessions" / "off_loop_tiers"
    sdir.mkdir(parents=True)

    async def _stream_fn(request: Any, signal: Any = None):
        if getattr(request, "purpose", "") == "computer_reflex":
            yield StreamStartEvent()
            yield StreamTextDelta(delta=json.dumps(_REFLEX_ANSWER))
            yield StreamEndEvent(stop_reason="stop")
            return
        await asyncio.sleep(0)
        yield StreamStartEvent()
        yield StreamTextDelta(delta="Google Chrome is frontmost.")
        yield StreamEndEvent(stop_reason="stop")

    cs = ComputerSession(
        transcript=Transcript(sdir),
        model=build_model_spec("anthropic", "claude-opus-5-5"),
        stream_fn=_stream_fn,
        tools=[],
        system_blocks_provider=lambda _m=None: ["Head0", "Head1", "Tail"],
        cwd=str(isolated_env),
    )
    real_cache = cs._desktop_context_cache
    _install_cache(cs, _ScriptedDesktopCache(_snap()))

    resolve_window: list[float] = []

    def _blocking_resolve() -> ResolvedModelTiers:
        resolve_window.append(time.monotonic())
        time.sleep(0.4)  # a cold sqlite/secret probe on the calling thread
        resolve_window.append(time.monotonic())
        return _TIERS

    async def _candidates(tiers: ResolvedModelTiers) -> tuple[TierTarget, ...]:
        if tiers.fast is None:
            return ()
        return (tiers.fast, *tiers.fast_fallbacks)

    monkeypatch.setattr(cs, "resolve_model_tiers", _blocking_resolve)
    monkeypatch.setattr(cs._tier_resolver, "resolve_reflex_candidates", _candidates)

    ticks: list[float] = []
    stop = asyncio.Event()

    async def _ticker() -> None:
        while not stop.is_set():
            ticks.append(time.monotonic())
            await asyncio.sleep(0.01)

    ticker = asyncio.create_task(_ticker())
    try:
        # Generous bound: a cold prompt imports modules on first call, which can
        # take seconds under shared-host load; the tick assertion below is what
        # proves the resolve itself stayed off the loop.
        await asyncio.wait_for(cs.prompt("What app is currently open?"), timeout=120.0)
    finally:
        stop.set()
        await ticker
        if real_cache is not None:
            await real_cache.aclose()

    assert len(resolve_window) == 2, "tier resolution never ran"
    started, finished = resolve_window
    assert any(
        started < tick < finished for tick in ticks
    ), "event loop did not tick while tier resolution blocked its worker thread"
