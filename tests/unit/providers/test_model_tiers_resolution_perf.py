"""Latency regression tests for tier resolution.

A cold ``ProviderModelTierResolver.resolve()`` used to re-read the secret store
and sqlite usage/auth state once per ranked candidate (~750 secret-store round
trips, 30 s+ under load). These tests pin the memoized, lazy, stamped-cache
behaviour: one probe per provider per pass, a handful of health probes per
listing, sub-100 ms warm resolve, and invalidation on credential/config change.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import ModelSpec
from local_operator.providers import model_fast_tier
from local_operator.providers.model_fast_tier import ModelMetadata
from local_operator.providers.model_tiers import (
    ProviderModelTierResolver,
    _canonical_provider,
)

_MODEL = ModelSpec(provider="openrouter", model_id="moonshotai/kimi-k3.2-flash")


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
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    return root


def _meta(provider: str, model_id: str, **overrides: Any) -> ModelMetadata:
    fields: dict[str, Any] = {
        "provider": provider,
        "model_id": model_id,
        "supports_vision": True,
        "supports_tools": True,
        "context_window": 128_000,
        "input_price": 0.5,
        "output_price": 1.5,
    }
    fields.update(overrides)
    return ModelMetadata(**fields)


def _listing(provider: str, count: int = 120) -> tuple[ModelMetadata, ...]:
    """OpenRouter/Radient-shaped listing: free routes, variants, roster, long tail."""
    rows = [
        _meta(provider, "openrouter/free", free=True, input_price=0.0, output_price=0.0),
        _meta(
            provider,
            "google/gemma-4-31b-it:free",
            free=True,
            input_price=0.0,
            output_price=0.0,
        ),
        _meta(provider, "anthropic/claude-haiku-5.5", input_price=0.1, output_price=0.5),
        _meta(provider, "openai/gpt-4.1-mini", input_price=0.4, output_price=1.6),
        _meta(provider, "z-ai/glm-5.3-flash:batch", input_price=0.023, output_price=0.068),
    ]
    rows.extend(
        _meta(provider, f"vendor/model-{index:03d}", input_price=0.5 + index / 1000)
        for index in range(count)
    )
    return tuple(rows)


def _patch_listing(monkeypatch: pytest.MonkeyPatch, table: dict[str, tuple[Any, ...]]) -> None:
    monkeypatch.setattr(
        model_fast_tier,
        "provider_model_metadata",
        lambda provider, **kw: table.get(_canonical_provider(provider), ()),
    )


def _count_secret_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from local_operator.providers import registry as provider_registry

    reads: list[str] = []

    def _counting_secret(name: str, *, base: Path | None = None) -> str | None:
        reads.append(name)
        return None

    monkeypatch.setattr(provider_registry, "provider_secret_value", _counting_secret)
    return reads


def test_cold_resolve_memoises_probes_and_warm_resolve_is_instant(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    _patch_listing(monkeypatch, {"openrouter": _listing("openrouter")})
    secret_reads = _count_secret_reads(monkeypatch)
    resolver = ProviderModelTierResolver(config_dir=isolated_env)

    probed: list[tuple[str, str]] = []
    original_probe = resolver._probe_candidate_health

    def _counting_probe(canonical: str, model_id: str, memo: Any = None) -> tuple[bool, int]:
        probed.append((canonical, model_id))
        return original_probe(canonical, model_id, memo)

    monkeypatch.setattr(resolver, "_probe_candidate_health", _counting_probe)

    tiers = resolver.resolve(_MODEL)
    assert tiers.fast is not None
    assert (tiers.fast.provider, tiers.fast.model_id) == (
        "openrouter",
        "anthropic/claude-haiku-5.5",
    )

    # 125 ranked models: health is probed lazily (a handful of candidates, not
    # the whole listing) and the secret store is read per provider pass, not
    # once per candidate.
    openrouter_probes = [m for prov, m in probed if prov == "openrouter"]
    assert len(openrouter_probes) <= 15
    # Only the cheapest canonical long-tail model is probed, and only to fill
    # the third fast-tier slot; the remaining 119 are never touched.
    assert sum(1 for m in openrouter_probes if m.startswith("vendor/model-")) <= 1
    assert len(secret_reads) <= 40  # ~12 provider env names, bounded per pass
    assert len(probed) < 125

    secret_reads.clear()
    probed.clear()
    started = time.monotonic()
    warm = resolver.resolve(_MODEL)
    elapsed = time.monotonic() - started
    assert warm is tiers
    assert secret_reads == []
    assert probed == []
    assert elapsed < 0.1


def _fast_targets(tiers: Any) -> list[Any]:
    """Every fast-tier target (primary + fallbacks), without an empty primary slot."""
    return [target for target in (tiers.fast, *tiers.fast_fallbacks) if target is not None]


def test_cached_tiers_revalidate_when_credentials_or_provider_config_change(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    table = {"openrouter": _listing("openrouter"), "radient": _listing("radient")}
    _patch_listing(monkeypatch, table)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    resolver = ProviderModelTierResolver(config_dir=isolated_env)

    first = resolver.resolve(_MODEL)
    assert all(t.provider != "radient" for t in _fast_targets(first))
    assert resolver.resolve(_MODEL) is first

    # Logging in to Radiant (provider env key appears) invalidates cached tiers.
    monkeypatch.setenv("RADIENT_API_KEY", "test-radient-key")
    second = resolver.resolve(_MODEL)
    assert second is not first
    assert any(t.provider == "radient" for t in _fast_targets(second))
    assert resolver.resolve(_MODEL) is second

    # A provider-config edit changes the state stamp as well.
    (isolated_env / "config.yml").write_text("providers: {}\n", encoding="utf-8")
    third = resolver.resolve(_MODEL)
    assert third is not second
    assert resolver.resolve(_MODEL) is third


def test_secret_store_provider_key_write_invalidates_cached_tiers(
    monkeypatch: pytest.MonkeyPatch, isolated_env: Path
) -> None:
    """A credential stored in the WAL-mode secret store re-resolves cached tiers."""
    from local_operator.providers.registry import store_provider_key

    table = {"openrouter": _listing("openrouter"), "radient": _listing("radient")}
    _patch_listing(monkeypatch, table)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    resolver = ProviderModelTierResolver(config_dir=isolated_env)

    first = resolver.resolve(_MODEL)
    assert all(t.provider != "radient" for t in _fast_targets(first))
    before_store = resolver._state_stamp()
    assert resolver.resolve(_MODEL) is first

    # Storing a provider key commits to the secrets store (journal_mode=WAL,
    # where the database header change counter never moves on commit).
    store_provider_key("RADIENT_API_KEY", "test-radient-store-key", base=isolated_env)
    assert resolver._state_stamp() != before_store

    second = resolver.resolve(_MODEL)
    assert second is not first
    assert any(t.provider == "radient" for t in _fast_targets(second))
    # The resolve above read the stored key, committing the store's own
    # last_used_at/audit read-touch: that must not invalidate the fresh cache.
    assert resolver.resolve(_MODEL) is second
