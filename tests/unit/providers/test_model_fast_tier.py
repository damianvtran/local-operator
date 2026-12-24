"""Unit tests for the provider-relative ``fast`` tier and its failover cascade (§4.12)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use.dual_process import ReflexActionReceipt, TurnActionLedger
from local_operator.harness.types import ModelSpec
from local_operator.providers import model_fast_tier
from local_operator.providers.model_fast_tier import (
    FastTierClassificationCache,
    FastTierClassificationRequest,
    FastTierResolver,
    ModelMetadata,
    catalogue_version,
    clear_metadata_cache,
    derive_model_family,
    fast_tier_candidates,
    rank_fast_tier_candidates,
)
from local_operator.providers.model_tiers import (
    FAST_VISION_MODEL_DEFAULTS,
    ProviderModelTierResolver,
    ResolvedModelTiers,
    TierTarget,
    _canonical_provider,
    reflex_candidates,
)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "config"
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")) or name.endswith("_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    clear_metadata_cache()
    yield root
    clear_metadata_cache()


def _meta(provider: str, model_id: str, **overrides: Any) -> ModelMetadata:
    fields: dict[str, Any] = {
        "provider": provider,
        "model_id": model_id,
        "supports_vision": True,
        "supports_tools": True,
        "context_window": 128_000,
        "input_price": 1.0,
        "output_price": 2.0,
    }
    fields.update(overrides)
    return ModelMetadata(**fields)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def test_rank_orders_cheapest_first_within_provider() -> None:
    models = [
        _meta("acme", "acme-large", input_price=5.0, output_price=20.0),
        _meta("acme", "acme-small", input_price=0.1, output_price=0.4),
        _meta("acme", "acme-mid", input_price=1.0, output_price=4.0),
    ]
    ranking = rank_fast_tier_candidates("acme", models)
    assert [c.model_id for c in ranking.candidates] == [
        "acme-small",
        "acme-mid",
        "acme-large",
    ]
    assert all(c.source == "metadata" for c in ranking.candidates)
    assert ranking.fallback_default is False


def test_published_tier_and_speed_outrank_price() -> None:
    cheap_slow = _meta("acme", "acme-cheap", input_price=0.05, output_price=0.1)
    pricey_fast = _meta("acme", "acme-fast", input_price=2.0, output_price=4.0, speed_tps=250.0)
    low_ttft = _meta("acme", "acme-instant", input_price=3.0, output_price=6.0, ttft_ms=120.0)
    published_tier = _meta("acme", "acme-lite", input_price=0.5, output_price=1.0, tier_hint="fast")
    ranking = rank_fast_tier_candidates("acme", [cheap_slow, pricey_fast, low_ttft, published_tier])
    assert [c.model_id for c in ranking.candidates] == [
        "acme-lite",  # explicit published tier
        "acme-fast",  # published tokens/s
        "acme-instant",  # published time-to-first-token
        "acme-cheap",  # cheapest by price
    ]


def test_filters_models_without_vision_or_tools() -> None:
    models = [
        _meta("acme", "acme-ok", input_price=1.0),
        _meta("acme", "acme-text", supports_vision=False, input_price=0.01),
        _meta("acme", "acme-notools", supports_tools=False, input_price=0.01),
        _meta("acme", "acme-route", routed=True, input_price=0.01),
        _meta("acme", "acme-unknown", supports_vision=None, input_price=0.01),
    ]
    ranking = rank_fast_tier_candidates("acme", models)
    assert [c.model_id for c in ranking.candidates] == ["acme-ok"]
    assert [m.model_id for m in ranking.unclassified] == ["acme-unknown"]


def test_fast_reasoning_effort_picks_lowest_ladder_rung() -> None:
    with_none = _meta("acme", "acme-a", reasoning_efforts=("low", "none", "high"))
    with_low = _meta("acme", "acme-b", reasoning_efforts=("medium", "low"), input_price=2.0)
    denied = _meta("acme", "acme-c", reasoning_efforts=(), input_price=3.0)
    ranking = rank_fast_tier_candidates("acme", [with_none, with_low, denied])
    by_id = {c.model_id: c for c in ranking.candidates}
    assert by_id["acme-a"].reasoning_effort == "none"
    assert by_id["acme-b"].reasoning_effort == "low"
    assert by_id["acme-c"].reasoning_effort is None


@pytest.mark.parametrize("provider", ["ollama", "lmstudio", "vllm", "llamacpp"])
def test_local_single_tier_providers_return_local_models_only(provider: str) -> None:
    models = [
        _meta(provider, "qwen3:32b", supports_vision=False, input_price=0.0, output_price=0.0),
        _meta(provider, "llava:13b", input_price=0.0, output_price=0.0),
    ]
    ranking = rank_fast_tier_candidates(provider, models)
    assert [c.model_id for c in ranking.candidates] == ["qwen3:32b", "llava:13b"]
    assert all(c.source == "local" for c in ranking.candidates)
    assert ranking.unclassified == ()


def test_empty_metadata_falls_back_to_default_only_when_provider_has_one() -> None:
    ranking = rank_fast_tier_candidates("anthropic", [])
    assert ranking.fallback_default is True
    assert [c.model_id for c in ranking.candidates] == [FAST_VISION_MODEL_DEFAULTS["anthropic"]]
    assert ranking.candidates[0].source == "fallback_default"

    # Usable metadata that names no vision+tools model never invents a default.
    text_only = rank_fast_tier_candidates(
        "anthropic", [_meta("anthropic", "claude-text", supports_vision=False)]
    )
    assert text_only.candidates == ()
    assert text_only.fallback_default is False

    assert rank_fast_tier_candidates("acme", []).candidates == ()


def test_family_naming_convention_breaks_unpriced_ties() -> None:
    models = [
        _meta("acme", "acme-mini-1", input_price=0.1, output_price=0.1),
        _meta("acme", "acme-mini-2", input_price=0.0, output_price=0.0),
        _meta("acme", "acme-pro-1", input_price=9.0, output_price=9.0),
        _meta("acme", "acme-pro-2", input_price=0.0, output_price=0.0),
    ]
    ranking = rank_fast_tier_candidates("acme", models)
    ids = [c.model_id for c in ranking.candidates]
    assert ids.index("acme-mini-2") < ids.index("acme-pro-2")
    assert derive_model_family(models[1]) == "acme-mini"
    assert derive_model_family(_meta("x", "openai/gpt-4.1-mini")) == "gpt-mini"
    assert derive_model_family(_meta("x", "claude-haiku-4-5-20251001")) == "claude-haiku"
    assert derive_model_family(_meta("x", "m", family="Custom-Family")) == "custom-family"


def test_catalogue_version_changes_with_listing() -> None:
    base = [_meta("acme", "acme-a")]
    assert catalogue_version(base) == catalogue_version([_meta("acme", "acme-a")])
    assert catalogue_version(base) != catalogue_version([*base, _meta("acme", "acme-b")])


# ---------------------------------------------------------------------------
# One-time classification fork hook (cached per catalogue version)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio()
async def test_unclassified_model_classified_once_and_cached(tmp_path: Path) -> None:
    models = [
        _meta("acme", "acme-known", input_price=0.5, output_price=1.0),
        _meta("acme", "acme-new", supports_vision=None, input_price=0.05, output_price=0.1),
    ]
    calls: list[FastTierClassificationRequest] = []

    async def classify(request: FastTierClassificationRequest) -> Mapping[str, str]:
        calls.append(request)
        return {"acme-new": "fast", "acme-never": "large"}

    cache_path = tmp_path / "fast_tier_classifications.json"
    cache = FastTierClassificationCache(cache_path)
    first = await fast_tier_candidates("acme", models, classify=classify, cache=cache)
    second = await fast_tier_candidates("acme", models, classify=classify, cache=cache)

    assert len(calls) == 1
    assert [m.model_id for m in calls[0].models] == ["acme-new"]
    assert [c.model_id for c in first] == ["acme-known", "acme-new"]
    assert [c.model_id for c in second] == ["acme-known", "acme-new"]
    assert first[1].source == "classification"

    # The cache is durable: a fresh instance over the same file never re-asks.
    reloaded_cache = FastTierClassificationCache(cache_path)
    reloaded = await fast_tier_candidates("acme", models, classify=classify, cache=reloaded_cache)
    assert len(calls) == 1
    assert [c.model_id for c in reloaded] == ["acme-known", "acme-new"]

    # A refreshed catalogue (new listing) is a new version → the hook runs again.
    changed = [*models, _meta("acme", "acme-newer", supports_vision=None, input_price=0.02)]
    third = await fast_tier_candidates("acme", changed, classify=classify, cache=reloaded_cache)
    assert len(calls) == 2
    assert [c.model_id for c in third] == ["acme-known", "acme-new"]


@pytest.mark.asyncio()
async def test_classification_hook_failure_degrades_to_fallback_default() -> None:
    models = [_meta("anthropic", "claude-unplaced", supports_vision=None)]

    async def classify(request: FastTierClassificationRequest) -> Mapping[str, str]:
        raise RuntimeError("fork unavailable")

    out = await fast_tier_candidates("anthropic", models, classify=classify)
    assert [c.model_id for c in out] == [FAST_VISION_MODEL_DEFAULTS["anthropic"]]
    assert out[0].source == "fallback_default"


# ---------------------------------------------------------------------------
# Failover cascade
# ---------------------------------------------------------------------------


def _cascade_metadata() -> dict[str, tuple[ModelMetadata, ...]]:
    return {
        "anthropic": (
            _meta("anthropic", "claude-fast", input_price=0.2, output_price=0.4),
            _meta("anthropic", "claude-mid", input_price=2.0, output_price=8.0),
        ),
        "openai": (_meta("openai", "gpt-fast", input_price=0.3, output_price=1.2),),
        "xai": (_meta("xai", "grok-fast", input_price=0.5, output_price=1.5),),
    }


def _patch_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    table = _cascade_metadata()

    def _fake(provider: str, **_kw: Any) -> tuple[ModelMetadata, ...]:
        return table.get(_canonical_provider(provider), ())

    monkeypatch.setattr(model_fast_tier, "provider_model_metadata", _fake)


@pytest.mark.asyncio()
async def test_cascade_primary_then_fallback_chain_then_credentialed(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    _patch_metadata(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("XAI_API_KEY", "test-xai-key")
    resolver = FastTierResolver(
        config_dir=isolated_env,
        settings_getter=lambda: {"fallback_models": [{"model": "openai/gpt-fast"}]},
    )

    assert resolver.provider_order("anthropic") == ["anthropic", "openai", "xai"]

    cascade = await resolver.cascade("anthropic")
    assert [(c.provider, c.model_id) for c in cascade] == [
        ("anthropic", "claude-fast"),
        ("anthropic", "claude-mid"),
        ("openai", "gpt-fast"),
        ("xai", "grok-fast"),
    ]

    # A failed candidate is benched (existing cooldown) and the next is used.
    resolver.bench("anthropic", "claude-fast")
    after_one = await resolver.cascade("anthropic")
    assert (after_one[0].provider, after_one[0].model_id) == ("anthropic", "claude-mid")
    resolver.bench("anthropic", "claude-mid")
    after_all = await resolver.cascade("anthropic")
    assert (after_all[0].provider, after_all[0].model_id) == ("openai", "gpt-fast")


@pytest.mark.asyncio()
async def test_cascade_skips_providers_without_credentials(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    _patch_metadata(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    resolver = FastTierResolver(config_dir=isolated_env)
    assert resolver.provider_order("anthropic") == ["anthropic"]
    cascade = await resolver.cascade("anthropic")
    assert {c.provider for c in cascade} == {"anthropic"}


def test_sync_resolver_exposes_fast_tier_across_cascade(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    _patch_metadata(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    resolver = ProviderModelTierResolver(
        config_dir=isolated_env,
        settings_getter=lambda: {"fallback_models": [{"model": "openai/gpt-4.1-mini"}]},
    )
    tiers = resolver.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    assert tiers.fast is not None
    assert (tiers.fast.provider, tiers.fast.model_id) == ("anthropic", "claude-fast")
    assert tiers.fast.source == "same_provider"
    assert any(t.provider == "openai" and t.model_id == "gpt-fast" for t in tiers.fast_fallbacks)
    assert all(
        t.source == "cross_provider_fallback"
        for t in tiers.fast_fallbacks
        if t.provider != "anthropic"
    )
    assert tiers.loop_routes()["fast"] == "anthropic/claude-fast"
    assert reflex_candidates(tiers)[0] == tiers.fast

    # Primary provider's fast candidates benched → the fallback provider's fast model wins.
    for target in (tiers.fast, *tiers.fast_fallbacks):
        if target.provider == "anthropic":
            resolver.bench_target(target.provider, target.model_id, cooldown_s=60.0)
    failed_over = resolver.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    assert failed_over.fast is not None
    assert (failed_over.fast.provider, failed_over.fast.model_id) == ("openai", "gpt-fast")
    assert failed_over.loop_routes()["fast"] == "openai/gpt-fast"


# ---------------------------------------------------------------------------
# Reflex loop wiring (dual_process ledger + candidate selection)
# ---------------------------------------------------------------------------


def test_reflex_candidates_prefers_fast_tier_and_falls_back_to_mini() -> None:
    large = TierTarget("anthropic", "claude-opus-5-5", source="session_default")
    legacy = ResolvedModelTiers(
        large=large,
        mid=None,
        mini=TierTarget("anthropic", "claude-haiku-4-5-20251001", source="same_provider"),
        mini_fallbacks=(TierTarget("openai", "gpt-4.1-mini", source="cross_provider_fallback"),),
    )
    assert [t.model_id for t in reflex_candidates(legacy)] == [
        "claude-haiku-4-5-20251001",
        "gpt-4.1-mini",
    ]
    assert reflex_candidates(ResolvedModelTiers(large=large, mid=None, mini=None)) == ()

    with_fast = ResolvedModelTiers(
        large=large,
        mid=None,
        mini=TierTarget("anthropic", "claude-haiku-4-5-20251001", source="same_provider"),
        fast=TierTarget("anthropic", "claude-fast", source="same_provider"),
        fast_fallbacks=(TierTarget("openai", "gpt-fast", source="cross_provider_fallback"),),
    )
    assert [t.model_id for t in reflex_candidates(with_fast)] == ["claude-fast", "gpt-fast"]
    assert with_fast.loop_routes() == {
        "large": "anthropic/claude-opus-5-5",
        "mid": None,
        "fast": "anthropic/claude-fast",
        "fast_fallbacks": ["openai/gpt-fast"],
        "fast_source": "metadata",
    }


def test_reflex_receipt_surfaces_served_provider_model() -> None:
    ledger = TurnActionLedger(turn_id="turn-1", generation=1, utterance="what's on my screen?")
    ledger.reflex_route = "anthropic/claude-fast"
    receipt = ledger.record(
        ReflexActionReceipt(
            receipt_id="r1",
            turn_id="turn-1",
            generation=1,
            ts_ms=1,
            intent_class="instant_answer",
            status="succeeded",
            action_kind="hud_answer",
            hud_text="It's a terminal.",
        )
    )
    assert receipt.served_by == "anthropic/claude-fast"
    note = ledger.render_context_note()
    assert note is not None
    assert "reflex=anthropic/claude-fast" in note

    # An explicitly recorded route is never overwritten by the ledger default.
    explicit = ledger.record(
        ReflexActionReceipt(
            receipt_id="r2",
            turn_id="turn-1",
            generation=1,
            ts_ms=2,
            intent_class="instant_answer",
            status="succeeded",
            action_kind="hud_answer",
            served_by="openai/gpt-fast",
        )
    )
    assert explicit.served_by == "openai/gpt-fast"
