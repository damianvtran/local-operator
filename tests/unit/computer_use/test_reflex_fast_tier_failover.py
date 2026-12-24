"""Real-path wiring: the reflex lane walks the resolver's fast-tier cascade.

Builds a ``ComputerSession`` whose resolved tiers carry a provider-relative
``fast`` tier plus a cross-provider fallback, fails the primary candidate and
asserts the next candidate serves the same request and is recorded on the
reflex receipt (design §4.12).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use.dual_process import (
    FrontmostContextSnapshot,
    ReflexActionReceipt,
    TurnActionLedger,
)
from local_operator.computer_use.session import ComputerSession
from local_operator.harness.types import (
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
)
from local_operator.model.configure import build_model_spec
from local_operator.providers.model_tiers import ResolvedModelTiers, TierTarget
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


@pytest.mark.asyncio()
async def test_reflex_fails_over_to_next_fast_candidate_on_same_request(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = isolated_env / "sessions" / "fast_failover"
    sdir.mkdir(parents=True)
    seen: dict[str, Any] = {"reflex_models": [], "s2_calls": 0}

    async def _stream_fn(request: Any, signal: Any = None):
        if getattr(request, "purpose", "") == "computer_reflex":
            model_id = request.model.model_id
            seen["reflex_models"].append(model_id)
            if model_id == "claude-fast":
                raise RuntimeError("primary fast candidate unavailable")
            yield StreamStartEvent()
            yield StreamTextDelta(
                delta=json.dumps(
                    {
                        "intent_class": "instant_answer",
                        "action_kind": "hud_answer",
                        "confidence": 0.95,
                        "needs_system2": False,
                        "hud_step": "Answered",
                        "hud_text": "Google Chrome is frontmost.",
                    }
                )
            )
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
    cs._tier_resolver.resolve = lambda *a, **kw: _TIERS  # type: ignore[method-assign]
    real_cache = cs._desktop_context_cache
    _install_cache(cs, _ScriptedDesktopCache(_snap()))
    try:
        await asyncio.wait_for(cs.prompt("What app is currently open?"), timeout=5.0)
    finally:
        if real_cache is not None:
            await real_cache.aclose()

    # The primary fast candidate failed; the same request went to the fallback.
    assert seen["reflex_models"] == ["claude-fast", "gpt-fast"]
    assert captured, "reflex lane recorded no receipt"
    assert captured[0].served_by == "openai/gpt-fast"
