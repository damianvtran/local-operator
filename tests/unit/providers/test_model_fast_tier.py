"""Unit tests for the provider-relative ``fast`` tier and its failover cascade (§4.12)."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from local_operator.computer_use.dual_process import (
    ReflexActionReceipt,
    TurnActionLedger,
)
from local_operator.harness.types import ModelSpec
from local_operator.providers import model_fast_tier
from local_operator.providers.model_fast_tier import (
    FastTierClassificationCache,
    FastTierClassificationRequest,
    FastTierResolver,
    LargeTierForkClassifier,
    ModelMetadata,
    catalogue_version,
    clear_metadata_cache,
    derive_model_family,
    fast_tier_candidates,
    metadata_from_row,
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


def test_generation_models_never_rank_as_fast_chat_tier() -> None:
    """xai-shaped catalogue: image generators are cheap but are not chat models."""
    models = [
        _meta("xai", "grok-4.5", input_price=2.0, output_price=6.0),
        _meta("xai", "grok-4.3", input_price=1.25, output_price=2.5),
        # Per-image pricing: input leg stated, output leg zero, not free.
        _meta("xai", "grok-2-image", input_price=0.07, output_price=0.0),
        _meta("xai", "grok-2-image-1212", input_price=0.07, output_price=0.0),
        _meta("xai", "grok-2-image-latest", input_price=0.07, output_price=0.0),
        # Declared non-text output modality, even with zero token price.
        _meta(
            "xai",
            "grok-video-1",
            input_price=0.0,
            output_price=0.0,
            free=True,
            output_modalities=("video",),
        ),
    ]
    ranking = rank_fast_tier_candidates("xai", models)
    assert [c.model_id for c in ranking.candidates] == ["grok-4.3", "grok-4.5"]
    assert ranking.unclassified == ()

    # Output modalities round-trip from a listing row (architecture.output_modalities).
    audio = metadata_from_row(
        "xai",
        {
            "id": "lyria-3-pro-preview",
            "input_price": 0.08,
            "output_price": 0.08,
            "modalities": {"input": ["text"], "output": ["audio"]},
            "supports_images": True,
        },
    )
    assert audio is not None and audio.output_modalities == ("audio",)
    assert rank_fast_tier_candidates("xai", [audio]).candidates == ()

    text_out = metadata_from_row(
        "xai",
        {
            "id": "grok-chat",
            "input_price": 1.0,
            "output_price": 2.0,
            "modalities": {"output": ["text"]},
            "supports_images": True,
        },
    )
    assert text_out is not None and text_out.output_modalities == ("text",)
    assert [c.model_id for c in rank_fast_tier_candidates("xai", [text_out]).candidates] == [
        "grok-chat"
    ]


def test_free_router_and_variant_rows_never_lead_the_fast_tier() -> None:
    models = [
        _meta("openrouter", "openrouter/free", free=True, input_price=0.0, output_price=0.0),
        _meta(
            "openrouter",
            "google/gemma-4-31b-it:free",
            free=True,
            input_price=0.0,
            output_price=0.0,
        ),
        _meta("openrouter", "z-ai/glm-5.3-flash:batch", input_price=0.023, output_price=0.068),
        _meta("openrouter", "~deepseek/deepseek-flash-latest", input_price=0.02, output_price=0.1),
        _meta("openrouter", "deepseek/deepseek-v4.1-flash", input_price=0.02, output_price=0.1),
        _meta("openrouter", "anthropic/claude-haiku-5.5", input_price=0.1, output_price=0.5),
    ]
    ids = [c.model_id for c in rank_fast_tier_candidates("openrouter", models).candidates]
    # The verified fast/mini roster model leads; canonical priced models follow;
    # tagged variants (:batch, ~alias) and free routes are demoted behind them.
    assert ids[0] == "anthropic/claude-haiku-5.5"
    assert ids[1] == "deepseek/deepseek-v4.1-flash"
    assert ids.index("openrouter/free") > ids.index("z-ai/glm-5.3-flash:batch")
    assert ids.index("google/gemma-4-31b-it:free") > ids.index("z-ai/glm-5.3-flash:batch")
    assert ids.index("~deepseek/deepseek-flash-latest") > ids.index("deepseek/deepseek-v4.1-flash")


def test_version_suffixed_model_ids_are_not_demoted_as_route_variants() -> None:
    """Bedrock's ``-v1:0`` is a version suffix, not a ``:batch``-style route tag."""
    roster_id = "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    models = [
        _meta("bedrock", roster_id, input_price=1.0, output_price=5.0),
        _meta("bedrock", "acme-basic-chat", input_price=9.0, output_price=9.0),
        _meta("bedrock", "acme-flash-v1:0", input_price=0.5, output_price=1.5),
        _meta("bedrock", "acme-flash:batch", input_price=0.01, output_price=0.02),
    ]
    ids = [c.model_id for c in rank_fast_tier_candidates("bedrock", models).candidates]
    # The roster entry keeps its roster rank instead of sinking to the variant
    # bucket, and a canonical ``-v1:0`` model still outranks a ``:batch`` one.
    assert ids[0] == roster_id
    assert ids.index("acme-basic-chat") < ids.index("acme-flash:batch")
    assert ids.index("acme-flash-v1:0") < ids.index("acme-flash:batch")


@pytest.mark.asyncio()
async def test_openrouter_real_config_first_reflex_candidate_is_a_real_mini(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    """Session model ``openrouter/moonshotai/kimi-k3.2-flash`` with Radiant logged in."""
    openrouter_rows = (
        _meta("openrouter", "openrouter/free", free=True, input_price=0.0, output_price=0.0),
        _meta(
            "openrouter",
            "google/gemma-4-26b-a4b-it:free",
            free=True,
            input_price=0.0,
            output_price=0.0,
        ),
        _meta(
            "openrouter",
            "google/gemma-4-31b-it:free",
            free=True,
            input_price=0.0,
            output_price=0.0,
        ),
        _meta("openrouter", "z-ai/glm-5.3-flash:batch", input_price=0.023, output_price=0.068),
        _meta("openrouter", "anthropic/claude-haiku-5.5", input_price=0.1, output_price=0.5),
        _meta("openrouter", "openai/gpt-4.1-mini", input_price=0.4, output_price=1.6),
        _meta(
            "openrouter",
            "deepseek/deepseek-v4-flash",
            supports_vision=False,
            input_price=0.09,
            output_price=0.18,
        ),
        _meta(
            "openrouter",
            "deepseek/deepseek-v4.1-flash-1214",
            input_price=0.02,
            output_price=0.1,
        ),
        _meta(
            "openrouter",
            "moonshotai/kimi-k3.2-flash",
            input_price=0.3,
            output_price=1.2,
        ),
    )
    radient_rows = (
        _meta("radient", "auto", routed=True, input_price=0.0, output_price=0.0),
        _meta("radient", "openrouter/free", free=True, input_price=0.0, output_price=0.0),
        _meta("radient", "openai/gpt-4.1-mini", input_price=0.4, output_price=1.6),
        _meta(
            "radient",
            "deepseek/deepseek-v4.1-flash-1214",
            input_price=0.02,
            output_price=0.1,
        ),
    )
    table = {"openrouter": openrouter_rows, "radient": radient_rows}
    monkeypatch.setattr(
        model_fast_tier,
        "provider_model_metadata",
        lambda provider, **kw: table.get(_canonical_provider(provider), ()),
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("RADIENT_API_KEY", "test-radient-key")

    resolver = ProviderModelTierResolver(config_dir=isolated_env)
    tiers = resolver.resolve(
        ModelSpec(provider="openrouter", model_id="moonshotai/kimi-k3.2-flash")
    )
    candidates = reflex_candidates(tiers)
    assert candidates, "reflex lane has no candidate"

    # First reflex candidate is a real fast/mini model, never a free route,
    # router pseudo-model or tagged variant.
    first = candidates[0]
    assert (first.provider, first.model_id) == ("openrouter", "anthropic/claude-haiku-5.5")

    for target in candidates[:3]:
        assert not _is_free_route_name(target.model_id)
        assert ":" not in target.model_id and not target.model_id.startswith("~")

    # Radiant's logged-in fast tier is part of the cascade.
    assert ("radient", "openai/gpt-4.1-mini") in [
        (target.provider, target.model_id) for target in candidates
    ]


def _is_free_route_name(model_id: str) -> bool:
    lowered = model_id.lower()
    return lowered.endswith(":free") or lowered.rsplit("/", 1)[-1] == "free"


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
    assert [t.model_id for t in reflex_candidates(with_fast)] == [
        "claude-fast",
        "gpt-fast",
        # Legacy mini cascade stays behind the fast tier as a deduped backstop.
        "claude-haiku-4-5-20251001",
    ]
    assert with_fast.loop_routes() == {
        "large": "anthropic/claude-opus-5-5",
        "mid": None,
        "fast": "anthropic/claude-fast",
        "fast_fallbacks": ["openai/gpt-fast"],
        "fast_source": "metadata",
    }

    # A legacy mini target that is already a fast candidate is never duplicated.
    overlapping = ResolvedModelTiers(
        large=large,
        mid=None,
        mini=TierTarget("openai", "gpt-fast", source="cross_provider_fallback"),
        fast=TierTarget("anthropic", "claude-fast", source="same_provider"),
        fast_fallbacks=(TierTarget("openai", "gpt-fast", source="cross_provider_fallback"),),
    )
    assert [t.model_id for t in reflex_candidates(overlapping)] == ["claude-fast", "gpt-fast"]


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


# ---------------------------------------------------------------------------
# Classification fork wiring (product candidate builder)
# ---------------------------------------------------------------------------


async def _fake_fork_stream(raw_reply: str) -> Any:
    """A stream_fn that answers one isolated fork call with ``raw_reply``."""

    async def _stream_fn(request: Any, signal: Any = None) -> Any:
        from local_operator.harness.types import (
            StreamEndEvent,
            StreamStartEvent,
            StreamTextDelta,
        )

        yield StreamStartEvent()
        yield StreamTextDelta(delta=raw_reply)
        yield StreamEndEvent(stop_reason="stop")

    return _stream_fn


@pytest.mark.asyncio()
async def test_large_tier_fork_classifier_labels_from_model_reply() -> None:
    stream_fn = await _fake_fork_stream('```json\n{"claude-new": "fast", "claude-x": "large"}\n```')
    fork = LargeTierForkClassifier(
        stream_fn, ModelSpec(provider="anthropic", model_id="claude-opus-5-5")
    )
    request = FastTierClassificationRequest(
        provider="anthropic",
        catalogue_version="v1",
        models=(_meta("anthropic", "claude-new", supports_vision=None),),
    )
    labels = await fork(request)
    assert labels == {"claude-new": "fast", "claude-x": "large"}

    # A failed fork answers None so nothing is cached and the next turn retries.
    async def _failing(request: Any, signal: Any = None) -> Any:
        raise RuntimeError("large model unavailable")
        yield  # pragma: no cover

    failing = LargeTierForkClassifier(
        _failing, ModelSpec(provider="anthropic", model_id="claude-opus-5-5")
    )
    assert await failing(request) is None


@pytest.mark.asyncio()
async def test_unplaceable_model_classified_by_fork_and_ordered_before_legacy_mini(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    metadata = {
        "anthropic": (
            _meta("anthropic", "claude-chat", input_price=0.2, output_price=1.0),
            _meta(
                "anthropic",
                "claude-new",
                supports_vision=None,
                input_price=0.05,
                output_price=0.1,
            ),
        ),
    }
    monkeypatch.setattr(
        model_fast_tier,
        "provider_model_metadata",
        lambda provider, **kw: metadata.get(_canonical_provider(provider), ()),
    )
    calls: list[FastTierClassificationRequest] = []

    async def fork(request: FastTierClassificationRequest) -> Mapping[str, str]:
        calls.append(request)
        return {"claude-new": "fast"}

    resolver = ProviderModelTierResolver(config_dir=isolated_env, fast_tier_classifier=fork)
    tiers = resolver.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    assert tiers.fast is not None and tiers.fast.model_id == "claude-chat"
    # The sync resolution cannot await the fork: the unplaceable model is dropped.
    assert all(t.model_id != "claude-new" for t in (tiers.fast, *tiers.fast_fallbacks))

    candidates = await resolver.resolve_reflex_candidates(tiers)
    ids = [(t.provider, t.model_id) for t in candidates]
    assert ("anthropic", "claude-chat") in ids
    assert ("anthropic", "claude-new") in ids
    # Metadata-ranked fast, then the classified model, then the legacy mini backstop.
    assert ids.index(("anthropic", "claude-chat")) < ids.index(("anthropic", "claude-new"))
    legacy_mini = tiers.mini.model_id if tiers.mini is not None else None
    assert legacy_mini is not None
    assert ids.index(("anthropic", "claude-new")) < ids.index(("anthropic", legacy_mini))
    assert len(calls) == 1
    assert [m.model_id for m in calls[0].models] == ["claude-new"]

    # Cached per catalogue version: repeated turns never re-fork.
    await resolver.resolve_reflex_candidates(tiers)
    assert len(calls) == 1

    # Disk cache: a fresh resolver over the same config dir reuses the verdict.
    second_calls: list[FastTierClassificationRequest] = []

    async def fork_again(request: FastTierClassificationRequest) -> Mapping[str, str]:
        second_calls.append(request)
        return {"claude-new": "fast"}

    fresh = ProviderModelTierResolver(config_dir=isolated_env, fast_tier_classifier=fork_again)
    fresh_tiers = fresh.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    fresh_ids = [t.model_id for t in await fresh.resolve_reflex_candidates(fresh_tiers)]
    assert "claude-new" in fresh_ids
    assert second_calls == []

    # A listing change (new catalogue version) asks the fork again.
    changed = {
        "anthropic": (
            *metadata["anthropic"],
            _meta(
                "anthropic",
                "claude-newer",
                supports_vision=None,
                input_price=0.02,
                output_price=0.04,
            ),
        )
    }
    monkeypatch.setattr(
        model_fast_tier,
        "provider_model_metadata",
        lambda provider, **kw: changed.get(_canonical_provider(provider), ()),
    )
    tiers_changed = fresh.resolve(ModelSpec(provider="anthropic", model_id="claude-opus-5-5"))
    await fresh.resolve_reflex_candidates(tiers_changed)
    assert len(second_calls) == 1
