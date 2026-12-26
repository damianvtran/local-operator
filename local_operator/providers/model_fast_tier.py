"""Provider-relative ``fast`` model tier and failover cascade (design §4.12).

The reflex loop (transcript -> answer/action/handoff), response vetting,
classification and judging all run on the ``fast`` tier: a model that supports
vision and tool calling with a low time-to-first-token.

This module derives that tier from the provider's own model metadata instead of
a release-time table of truth. The registry (:mod:`local_operator.model.registry`)
and the live listing cache (:mod:`local_operator.model.discovery`) already
ingest what a provider publishes about each model: capabilities, context window,
price, reasoning-effort ladder, and any explicit tier/speed field. From that a
provider's chat-capable models are ranked *provider-relatively*:

1. an explicit published tier field, when the provider states one;
2. a canonical priced route: free promo routes (``:free`` / bare ``free``
   router ids) and tagged listing variants (``:batch``, ``:tee``, ``~alias``)
   are never the fast reflex lane's first choice;
3. the provider's verified fast/mini roster (:data:`MINI_TIER_ROSTER`), so
   known-fast models (Haiku, gpt-4.1-mini, ...) lead when the listing has them;
4. published speed (tokens/s, else time-to-first-token);
5. price (input + output per million tokens), cheapest first;
6. the model family inferred from the provider's own naming convention, ranked
   by the family's median price across that provider's catalogue;
7. model id, for a stable order.

Models the heuristics cannot place (no stated vision capability, or a listing
with no comparable metadata at all) are labelled once per catalogue version by
an optional async classifier the caller supplies (the fork hook); its verdict
is cached until the listing changes. Only when a provider exposes no usable
metadata at all does :data:`FAST_VISION_MODEL_DEFAULTS
<local_operator.providers.model_tiers.FAST_VISION_MODEL_DEFAULTS>` serve as the
final fallback.

Local single-tier providers (``ollama``, ``lmstudio``, ``vllm``, ``llamacpp``)
have no cloud catalogue to rank: whatever they list is returned unchanged as
the only candidates.

Failover: :class:`FastTierResolver` walks the same provider order the session
already fails over through -- primary provider, then the user's configured
fallback chain, then any other provider with stored credentials -- and each
provider contributes its own fast-tier candidates. A failed candidate is
benched through the existing :meth:`ProviderModelTierResolver.bench_target`
cooldown so the next candidate is tried with the same request.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import statistics
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from local_operator.providers.model_tiers import (
    FAST_PROVIDER_ORDER,
    FAST_VISION_MODEL_DEFAULTS,
    LOCAL_SINGLE_TIER_PROVIDERS,
    MINI_TIER_ROSTER,
    ProviderModelTierResolver,
    TierSource,
    TierTarget,
    _canonical_provider,
    _is_chat_provider,
)

logger = logging.getLogger(__name__)

#: Where a fast-tier candidate came from, in the order the ranking trusts it.
FastTierSource = Literal["local", "metadata", "classification", "fallback_default"]

#: Candidates a provider contributes to a failover cascade. The tier is the
#: cheap/low-TTFT end of a catalogue; trying every large model a provider lists
#: as a reflex fallback would defeat the tier, so only the ranked head is kept.
FAST_TIER_CANDIDATES_PER_PROVIDER: int = 3

#: Labels the classification fork hook may return for an unplaced model.
_FAST_TIER_LABELS: frozenset[str] = frozenset({"fast", "mid", "large"})

#: Naming-convention words a provider publishes in an explicit ``tier`` field.
_FAST_TIER_WORDS: frozenset[str] = frozenset(
    {
        "fast",
        "fastest",
        "lite",
        "light",
        "mini",
        "nano",
        "flash",
        "turbo",
        "small",
        "air",
        "instant",
        "haiku",
        "spark",
        "swift",
    }
)
_MID_TIER_WORDS: frozenset[str] = frozenset(
    {"mid", "medium", "balanced", "standard", "plus", "chat", "sonnet", "classic"}
)
_LARGE_TIER_WORDS: frozenset[str] = frozenset(
    {
        "large",
        "pro",
        "max",
        "ultra",
        "heavy",
        "opus",
        "reasoning",
        "thinking",
        "flagship",
        "premium",
        "deep",
    }
)

#: Release-channel / packaging words dropped from a derived model family name.
_FAMILY_CHANNEL_TOKENS: frozenset[str] = frozenset(
    {"v", "latest", "preview", "beta", "alpha", "exp", "experimental", "stable", "instruct"}
)

#: How long a provider's normalized metadata is reused before re-reading disk.
DEFAULT_METADATA_TTL_S: float = 60.0

_METADATA_CACHE: dict[tuple[str, str, str], tuple[float, tuple["ModelMetadata", ...]]] = {}


@dataclass(frozen=True)
class ModelMetadata:
    """Normalized view of what a provider publishes about one model."""

    provider: str
    model_id: str
    name: str = ""
    family: str | None = None
    supports_vision: bool | None = None
    supports_tools: bool | None = None
    context_window: int = 0
    input_price: float = 0.0
    output_price: float = 0.0
    free: bool = False
    routed: bool = False
    reasoning: bool | None = None
    reasoning_efforts: tuple[str, ...] | None = None
    reasoning_default_effort: str | None = None
    speed_tps: float | None = None
    ttft_ms: float | None = None
    tier_hint: str | None = None
    #: Declared output modalities (``architecture.output_modalities`` / the
    #: payload ``modalities.output``); ``None`` means the provider stated none.
    output_modalities: tuple[str, ...] | None = None

    @property
    def cost(self) -> float | None:
        """Blended price per million tokens (input + output), ``None`` if unknown."""
        if self.free:
            return 0.0
        inp = self.input_price if self.input_price > 0 else 0.0
        out = self.output_price if self.output_price > 0 else 0.0
        if inp <= 0.0 and out <= 0.0:
            return None
        return inp + out


@dataclass(frozen=True)
class FastTierCandidate:
    """One ordered candidate for the ``fast`` tier."""

    provider: str
    model_id: str
    reasoning_effort: str | None = None
    source: FastTierSource = "metadata"
    reason: str = ""

    def to_tier_target(self, *, source: TierSource = "same_provider") -> TierTarget:
        return TierTarget(
            provider=self.provider,
            model_id=self.model_id,
            reasoning_effort=self.reasoning_effort,
            source=source,
        )


@dataclass(frozen=True)
class FastTierRanking:
    """Synchronous ranking for one provider plus the models it could not place."""

    provider: str
    candidates: tuple[FastTierCandidate, ...]
    unclassified: tuple[ModelMetadata, ...]
    catalogue_version: str
    fallback_default: bool = False


@dataclass(frozen=True)
class FastTierClassificationRequest:
    """The models one provider's heuristics could not place, at one listing version."""

    provider: str
    catalogue_version: str
    models: tuple[ModelMetadata, ...]


#: Async fork hook returning ``{model_id: "fast" | "mid" | "large"}``, or
#: ``None`` when the fork could not answer (nothing is cached, so it retries).
FastTierClassifier = Callable[[FastTierClassificationRequest], Awaitable[Mapping[str, str] | None]]


# ---------------------------------------------------------------------------
# Metadata normalization
# ---------------------------------------------------------------------------


def _field(row: Any, *names: str) -> Any:
    for name in names:
        if isinstance(row, Mapping):
            value = row.get(name)
        else:
            value = getattr(row, name, None)
        if value is not None:
            return value
    return None


def _opt_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "yes", "1", "y"):
            return True
        if norm in ("false", "no", "0", "n"):
            return False
    return None


def _opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number if number >= 0.0 else None


def _opt_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def metadata_from_row(provider: str, row: Any) -> ModelMetadata | None:
    """Normalize a registry ``ModelInfo``, a ``DiscoveredModel`` or a mapping."""
    canonical = _canonical_provider(provider) or provider.strip().lower()
    model_id = _opt_str(_field(row, "id", "model_id", "model"))
    if model_id is None or not canonical:
        return None

    efforts: tuple[str, ...] | None = None
    raw_efforts = _field(row, "reasoning_efforts")
    if isinstance(raw_efforts, Sequence) and not isinstance(raw_efforts, (str, bytes)):
        items = tuple(
            word for word in (str(item).strip().lower() for item in raw_efforts if item) if word
        )
        efforts = items or None

    return ModelMetadata(
        provider=canonical,
        model_id=model_id,
        name=_opt_str(_field(row, "name")) or "",
        family=_opt_str(_field(row, "family")),
        supports_vision=_opt_bool(
            _field(row, "supports_images", "supports_vision", "vision", "image_input")
        ),
        supports_tools=_opt_bool(_field(row, "supports_tools", "tools", "tool_calling")),
        context_window=int(
            _opt_float(_field(row, "context_window", "context_length", "max_context_window")) or 0
        ),
        input_price=_opt_float(_field(row, "input_price", "input_cost", "prompt_price")) or 0.0,
        output_price=(
            _opt_float(_field(row, "output_price", "output_cost", "completion_price")) or 0.0
        ),
        free=bool(_field(row, "free") or False),
        routed=bool(_field(row, "routed") or False),
        reasoning=_opt_bool(_field(row, "reasoning")),
        reasoning_efforts=efforts,
        reasoning_default_effort=_opt_str(_field(row, "reasoning_default_effort")),
        speed_tps=_opt_float(_field(row, "speed_tps", "tokens_per_second", "speed")),
        ttft_ms=_opt_float(_field(row, "ttft_ms", "latency_ms")),
        tier_hint=_opt_str(_field(row, "tier_hint", "tier", "model_tier", "service_tier")),
        output_modalities=_output_modalities(row),
    )


def _output_modalities(row: Any) -> tuple[str, ...] | None:
    """Declared output modalities from a listing row, or ``None`` when unstated."""
    raw = _field(row, "modalities", "output_modalities")
    if isinstance(raw, Mapping):
        raw = raw.get("output")
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None
    items = tuple(
        str(item).strip().lower() for item in raw if isinstance(item, str) and item.strip()
    )
    return items or None


def _is_chat_capable(model: ModelMetadata) -> bool:
    """Whether this row is a text-output chat model rather than a generator.

    Two metadata signals, both already ingested by :mod:`local_operator.model.discovery`:

    * declared output modalities (``architecture.output_modalities``): when
      stated and they exclude ``text``, the model produces images/audio/video,
      not turns;
    * per-artifact pricing: a stated input price beside a zero output price on
      a non-free model is a per-image / per-artifact rate (``grok-2-image``),
      not a token bill — the non-token-billed class
      :func:`local_operator.model.discovery._bills_in_tokens` guards against.
    """
    if model.output_modalities is not None and "text" not in model.output_modalities:
        return False
    if not model.free and model.input_price > 0 and model.output_price <= 0:
        return False
    return True


def normalize_model_metadata(provider: str, rows: Sequence[Any]) -> tuple[ModelMetadata, ...]:
    """Normalize a provider's model listing, keeping the first row per model id."""
    out: list[ModelMetadata] = []
    seen: set[str] = set()
    for row in rows:
        meta = metadata_from_row(provider, row)
        if meta is None or meta.model_id in seen:
            continue
        seen.add(meta.model_id)
        out.append(meta)
    return tuple(out)


def clear_metadata_cache() -> None:
    """Drop the process-wide provider metadata cache (tests, catalogue refresh)."""
    _METADATA_CACHE.clear()


def provider_model_metadata(
    provider: str,
    *,
    config_dir: Path | None = None,
    cache_dir: Path | None = None,
    ttl_s: float = DEFAULT_METADATA_TTL_S,
) -> tuple[ModelMetadata, ...]:
    """Known/live model metadata for ``provider`` with zero network I/O.

    Reads the discovery module's disk cache (live listings merged with the
    registry) and falls back to the registry's static rows when that fails.
    """
    canonical = _canonical_provider(provider) or provider.strip().lower()
    if not canonical:
        return ()
    key = (
        canonical,
        str(config_dir) if config_dir is not None else "",
        str(cache_dir) if cache_dir is not None else "",
    )
    now = time.monotonic()
    cached = _METADATA_CACHE.get(key)
    if cached is not None and (now - cached[0]) < max(0.0, float(ttl_s)):
        return cached[1]

    rows: tuple[ModelMetadata, ...] = ()
    try:
        from local_operator.model import discovery

        discovered, _status = discovery.cached_available_models(
            canonical, config_dir=config_dir, cache_dir=cache_dir
        )
        rows = normalize_model_metadata(canonical, discovered)
    except Exception:  # noqa: BLE001 — an unreadable listing is not an answer
        logger.debug("fast tier metadata read failed for %s", canonical, exc_info=True)
        rows = ()
    if not rows:
        try:
            from local_operator.model import registry

            static = registry.static_models(canonical)
            rows = normalize_model_metadata(canonical, list(dict(static).values()))
        except Exception:  # noqa: BLE001
            rows = ()
    _METADATA_CACHE[key] = (now, rows)
    return rows


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def _derived_family_token(token: str) -> str:
    stripped = re.sub(r"\d+$", "", token.strip().lower())
    if not stripped or stripped in _FAMILY_CHANNEL_TOKENS or not stripped.isalpha():
        return ""
    return stripped


def derive_model_family(model: ModelMetadata) -> str:
    """Model family from the provider's own naming convention (its metadata)."""
    if model.family and model.family.strip():
        return model.family.strip().lower()
    raw = model.model_id.strip().lower()
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1]
    tokens = [token for token in re.split(r"[-_.\s:/]+", raw) if token]
    family = "-".join(token for token in (_derived_family_token(t) for t in tokens) if token)
    return family or raw


def _tier_hint_rank(hint: str | None) -> int:
    """0 fast, 1 mid, 2 unstated, 3 large — only an explicit published tier."""
    if not hint:
        return 2
    word = hint.strip().lower()
    tokens = {token for token in re.split(r"[^a-z]+", word) if token} | {word}
    if tokens & _FAST_TIER_WORDS:
        return 0
    if tokens & _MID_TIER_WORDS:
        return 1
    if tokens & _LARGE_TIER_WORDS:
        return 3
    return 2


def _speed_key(model: ModelMetadata) -> tuple[int, float]:
    """Lower is faster: published tokens/s first, then TTFT, then unknown."""
    if model.speed_tps is not None and model.speed_tps > 0:
        return (0, -float(model.speed_tps))
    if model.ttft_ms is not None and model.ttft_ms > 0:
        return (1, float(model.ttft_ms))
    return (2, 0.0)


def _is_free_route(model: ModelMetadata) -> bool:
    """Whether the row is a free/promo route rather than a priced fast model.

    Discovery already flags stated-zero pricing as ``free``; the listing's
    ``:free`` suffix and the aggregator's bare ``free`` router id spell the
    same route without a price row, so they read as free too.
    """
    if model.free:
        return True
    model_id = model.model_id.strip().lower()
    return model_id.endswith(":free") or model_id.rsplit("/", 1)[-1] == "free"


def _is_route_variant(model_id: str) -> bool:
    """A tagged variant of another model row (``:batch``, ``:tee``, ``~alias``).

    Variants carry a pricing or routing modifier of the canonical model (batch
    queues, TEE execution, an alias), never a faster real-time route. A
    trailing numeric part after the colon is a version suffix, not a tag:
    Bedrock's ``…-v1:0`` ids are the model itself (roster entries).
    """
    if model_id.startswith("~"):
        return True
    if ":" not in model_id:
        return False
    head, _, suffix = model_id.rpartition(":")
    return not (head and suffix.isdigit())


def _roster_ids(provider: str) -> frozenset[str]:
    """The provider's verified fast/mini roster ids (canonical provider key)."""
    return frozenset(model_id for model_id, _effort in MINI_TIER_ROSTER.get(provider, ()))


def _fast_reasoning_effort(model: ModelMetadata) -> str | None:
    """Lowest ladder rung so adaptive thinking never slows a fast-tier call."""
    if model.reasoning is False:
        return None
    ladder = model.reasoning_efforts
    if not ladder:
        return None
    if "none" in ladder:
        return "none"
    try:
        from local_operator.model.effort import EFFORT_ORDER

        known = [rung for rung in ladder if rung in EFFORT_ORDER]
        if known:
            return min(known, key=EFFORT_ORDER.index)
    except Exception:  # noqa: BLE001 — ladder[0] is still the listed lowest rung
        pass
    return ladder[0]


def _family_price_ranks(
    models: Sequence[ModelMetadata],
) -> tuple[dict[str, int], int]:
    """Rank families by median price across the provider; cheaper family first."""
    prices: dict[str, list[float]] = {}
    for model in models:
        cost = model.cost
        if cost is None:
            continue
        prices.setdefault(derive_model_family(model), []).append(cost)
    medians = {family: statistics.median(values) for family, values in prices.items()}
    order = sorted(medians, key=lambda family: (medians[family], family))
    return {family: index for index, family in enumerate(order)}, len(order)


def catalogue_version(models: Sequence[ModelMetadata]) -> str:
    """Stable digest of a provider's listing, so classification caches expire on change."""
    digest = hashlib.sha1()
    for model in sorted(models, key=lambda item: item.model_id):
        parts = (
            model.model_id,
            f"{model.input_price:.6f}",
            f"{model.output_price:.6f}",
            str(model.supports_vision),
            str(model.supports_tools),
            str(model.context_window),
            str(model.speed_tps),
            str(model.ttft_ms),
            str(model.tier_hint),
            model.family or "",
            ",".join(model.output_modalities or ()),
        )
        digest.update("|".join(parts).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()[:12]


def _fallback_candidate(provider: str, reason: str) -> FastTierCandidate | None:
    default = FAST_VISION_MODEL_DEFAULTS.get(provider)
    if not default:
        return None
    return FastTierCandidate(
        provider=provider,
        model_id=default,
        reasoning_effort=None,
        source="fallback_default",
        reason=reason,
    )


def rank_fast_tier_candidates(provider: str, models: Sequence[ModelMetadata]) -> FastTierRanking:
    """Rank a provider's vision + tool-calling chat models for the ``fast`` tier.

    Pure and synchronous: ``unclassified`` carries the models the heuristics
    could not place; :func:`fast_tier_candidates` hands those to the optional
    async classifier.
    """
    canonical = _canonical_provider(provider) or provider.strip().lower()
    metas = [model for model in models if model.model_id]
    if not metas:
        fallback = _fallback_candidate(canonical, "provider exposes no model metadata")
        return FastTierRanking(
            provider=canonical,
            candidates=(fallback,) if fallback is not None else (),
            unclassified=(),
            catalogue_version="",
            fallback_default=fallback is not None,
        )
    version = catalogue_version(metas)

    if canonical in LOCAL_SINGLE_TIER_PROVIDERS:
        local = tuple(
            FastTierCandidate(
                provider=canonical,
                model_id=model.model_id,
                reasoning_effort=None,
                source="local",
                reason="local single-tier provider",
            )
            for model in metas
        )
        return FastTierRanking(
            provider=canonical, candidates=local, unclassified=(), catalogue_version=version
        )

    eligible: list[ModelMetadata] = []
    unclassified: list[ModelMetadata] = []
    explicitly_excluded = False
    for model in metas:
        if model.routed:
            continue
        if not _is_chat_capable(model):
            # Image/video/audio generators are never chat-tier candidates, and
            # the metadata said so explicitly: do not fall back over it.
            explicitly_excluded = True
            continue
        if model.supports_vision is False or model.supports_tools is False:
            # A stated denial is metadata too: never fall back over it.
            explicitly_excluded = True
            continue
        if model.supports_vision is not True:
            # Silence is not a denial: the classifier decides, once per version.
            unclassified.append(model)
            continue
        eligible.append(model)

    if not eligible:
        if not unclassified:
            fallback = None
            if not explicitly_excluded:
                fallback = _fallback_candidate(
                    canonical, "listing has no usable capability metadata"
                )
            return FastTierRanking(
                provider=canonical,
                candidates=(fallback,) if fallback is not None else (),
                unclassified=(),
                catalogue_version=version,
                fallback_default=fallback is not None,
            )
        return FastTierRanking(
            provider=canonical,
            candidates=(),
            unclassified=tuple(unclassified),
            catalogue_version=version,
        )

    family_ranks, unknown_family_rank = _family_price_ranks(eligible)
    roster = _roster_ids(canonical)

    def _key(model: ModelMetadata) -> tuple[Any, ...]:
        cost = model.cost
        family = derive_model_family(model)
        speed_class, speed_value = _speed_key(model)
        # Free/promo routes ($0 aggregator pseudo-models) sort behind any priced
        # roster model so the reflex lane tries a real fast model first.
        return (
            _tier_hint_rank(model.tier_hint),
            1 if _is_free_route(model) else 0,
            1 if _is_route_variant(model.model_id) else 0,
            0 if model.model_id in roster else 1,
            speed_class,
            speed_value,
            0 if cost is not None else 1,
            cost if cost is not None else 0.0,
            family_ranks.get(family, unknown_family_rank),
            family,
            model.model_id,
        )

    ordered = sorted(eligible, key=_key)
    candidates = tuple(
        FastTierCandidate(
            provider=canonical,
            model_id=model.model_id,
            reasoning_effort=_fast_reasoning_effort(model),
            source="metadata",
            reason=_rank_reason(model, family_ranks.get(derive_model_family(model))),
        )
        for model in ordered
    )
    return FastTierRanking(
        provider=canonical,
        candidates=candidates,
        unclassified=tuple(unclassified),
        catalogue_version=version,
    )


def _rank_reason(model: ModelMetadata, family_rank: int | None) -> str:
    bits = [f"vision+tools chat model ({model.provider})"]
    if model.tier_hint:
        bits.append(f"tier={model.tier_hint}")
    if model.speed_tps is not None:
        bits.append(f"speed={model.speed_tps:g}tps")
    elif model.ttft_ms is not None:
        bits.append(f"ttft={model.ttft_ms:g}ms")
    cost = model.cost
    if cost is not None:
        bits.append(f"price={cost:g}/Mtok")
    if family_rank is not None:
        bits.append(f"family_rank={family_rank}")
    return ", ".join(bits)


# ---------------------------------------------------------------------------
# Classification fork hook (cached per catalogue version)
# ---------------------------------------------------------------------------


class FastTierClassificationCache:
    """Labels the heuristics could not place, cached per provider + catalogue version."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._entries: dict[str, dict[str, str]] | None = None

    @staticmethod
    def _key(provider: str, version: str) -> str:
        return f"{provider}|{version}"

    def _load(self) -> dict[str, dict[str, str]]:
        if self._entries is not None:
            return self._entries
        entries: dict[str, dict[str, str]] = {}
        if self._path is not None:
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                data = raw.get("entries") if isinstance(raw, Mapping) else None
                if isinstance(data, Mapping):
                    for key, labels in data.items():
                        if not isinstance(key, str) or not isinstance(labels, Mapping):
                            continue
                        entries[key] = {
                            str(model_id): str(label).strip().lower()
                            for model_id, label in labels.items()
                            if isinstance(model_id, str) and isinstance(label, str)
                        }
            except FileNotFoundError:
                pass
            except Exception:  # noqa: BLE001 — a corrupt cache is a cache miss
                logger.debug("fast tier classification cache unreadable", exc_info=True)
        self._entries = entries
        return entries

    def get(self, provider: str, version: str) -> dict[str, str] | None:
        labels = self._load().get(self._key(provider, version))
        return dict(labels) if labels is not None else None

    def put(self, provider: str, version: str, labels: Mapping[str, str]) -> None:
        entries = self._load()
        entries[self._key(provider, version)] = dict(labels)
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": 1, "entries": entries}
            # Shared temp-then-replace writer (atomic_files owns the guarded call).
            from local_operator.atomic_files import atomic_write_text

            atomic_write_text(self._path, json.dumps(payload, sort_keys=True))
        except Exception:  # noqa: BLE001 — persistence is best-effort
            logger.debug("fast tier classification cache write failed", exc_info=True)


def _clean_labels(raw: Any) -> dict[str, str] | None:
    if not isinstance(raw, Mapping):
        return None
    labels: dict[str, str] = {}
    for model_id, label in raw.items():
        if not isinstance(model_id, str) or not isinstance(label, str):
            continue
        word = label.strip().lower()
        if word in _FAST_TIER_LABELS:
            labels[model_id.strip()] = word
    return labels


def _order_unclassified(models: Sequence[ModelMetadata]) -> list[ModelMetadata]:
    def _key(model: ModelMetadata) -> tuple[Any, ...]:
        cost = model.cost
        return (0 if cost is not None else 1, cost if cost is not None else 0.0, model.model_id)

    return sorted(models, key=_key)


#: System prompt for the default classification fork (one small isolated call).
_CLASSIFICATION_SYSTEM_PROMPT = (
    "You label models from one LLM provider's catalogue for a latency-sensitive, "
    "vision-capable assistant loop. Return ONLY one JSON object mapping every model id "
    'you were given to exactly one label: "fast" (cheap, low time-to-first-token chat '
    'model that suits short vision + tool calls), "mid", or "large" (most capable / '
    "heavy reasoning). No prose, no code fences."
)

#: Upper bound on the classification fork so a slow large model cannot stall a loop.
DEFAULT_CLASSIFICATION_TIMEOUT_S: float = 8.0


def _classification_prompt(request: FastTierClassificationRequest) -> str:
    lines = [f"Provider: {request.provider}", "Models:"]
    for model in request.models:
        bits = [model.model_id]
        if model.name:
            bits.append(f"name={model.name!r}")
        if model.family:
            bits.append(f"family={model.family}")
        if model.context_window:
            bits.append(f"context={model.context_window}")
        cost = model.cost
        if cost is not None:
            bits.append(f"price_per_mtok_in_plus_out={cost:g}")
        if model.reasoning_efforts:
            bits.append(f"efforts={'/'.join(model.reasoning_efforts)}")
        lines.append("- " + " ".join(bits))
    return "\n".join(lines)


def _parse_json_object(raw: str) -> Mapping[str, str] | None:
    """Extract the first JSON object from a model reply, tolerating fences/prose."""
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except Exception:  # noqa: BLE001 — a malformed reply is "no answer"
        return None
    return parsed if isinstance(parsed, Mapping) else None


class LargeTierForkClassifier:
    """Default fast-tier classification fork: one isolated call on the large model.

    Labels models the metadata heuristics cannot place (no stated vision
    capability). :func:`fast_tier_candidates` caches the verdict per catalogue
    version (memory + disk), so the fork runs once when a provider's listing
    changes and never again until it does. Any failure returns ``None`` so
    nothing is cached and the next caller retries.
    """

    def __init__(
        self,
        stream_fn: Any,
        model: Any = None,
        *,
        timeout_s: float = DEFAULT_CLASSIFICATION_TIMEOUT_S,
    ) -> None:
        self._stream_fn = stream_fn
        self._model = model
        self._timeout_s = max(0.5, float(timeout_s))

    def _resolve_model(self) -> Any:
        candidate = self._model() if callable(self._model) else self._model
        return candidate

    async def __call__(self, request: FastTierClassificationRequest) -> Mapping[str, str] | None:
        import asyncio
        import inspect

        from local_operator.harness.types import AbortSignal, ChatRequest, Message

        model = self._resolve_model()
        if model is None or not request.models:
            return None
        chat = ChatRequest(
            model=model,
            system_blocks=[_CLASSIFICATION_SYSTEM_PROMPT],
            messages=[Message.user(_classification_prompt(request))],
            tools=[],
            max_tokens=512,
            temperature=None,
            tool_choice="none",
            isolated=True,
            purpose="tier_classification",
        )
        abort = AbortSignal()

        async def _collect() -> str:
            stream = self._stream_fn(chat, abort)
            if inspect.isawaitable(stream):
                stream = await stream
            chunks: list[str] = []
            async for event in stream:
                if abort.aborted:
                    break
                if getattr(event, "type", None) == "error":
                    return ""
                delta = getattr(event, "delta", None)
                if isinstance(delta, str):
                    chunks.append(delta)
            return "".join(chunks)

        try:
            raw = await asyncio.wait_for(_collect(), timeout=self._timeout_s)
        except Exception:  # noqa: BLE001 — a failed fork degrades to metadata-only
            logger.debug("large-tier tier classification fork failed", exc_info=True)
            return None
        return _parse_json_object(raw)


async def fast_tier_candidates(
    provider: str,
    models: Sequence[ModelMetadata],
    *,
    ranking: FastTierRanking | None = None,
    classify: FastTierClassifier | None = None,
    cache: FastTierClassificationCache | None = None,
) -> tuple[FastTierCandidate, ...]:
    """Ordered fast-tier candidates for ``provider``, with the classification hook.

    Metadata-ranked candidates come first; models the heuristics could not place
    are labelled once per catalogue version by ``classify`` and any labelled
    ``fast`` are appended (in cheap-first order) as ``source="classification"``.
    A caller that already ranked ``models`` passes its ``ranking`` so the
    listing is not ranked twice.
    """
    if ranking is None:
        ranking = rank_fast_tier_candidates(provider, models)
    candidates = list(ranking.candidates)

    if ranking.unclassified and classify is not None:
        store = cache if cache is not None else FastTierClassificationCache()
        labels = store.get(ranking.provider, ranking.catalogue_version)
        if labels is None:
            request = FastTierClassificationRequest(
                provider=ranking.provider,
                catalogue_version=ranking.catalogue_version,
                models=ranking.unclassified,
            )
            try:
                raw = await classify(request)
            except Exception:  # noqa: BLE001 — a failed fork degrades to the fallback
                logger.debug(
                    "fast tier classification hook failed for %s", ranking.provider, exc_info=True
                )
                raw = None
            cleaned = _clean_labels(raw)
            if cleaned is not None:
                store.put(ranking.provider, ranking.catalogue_version, cleaned)
                labels = cleaned
            else:
                labels = {}
        classified_fast = [m for m in ranking.unclassified if labels.get(m.model_id) == "fast"]
        for model in _order_unclassified(classified_fast):
            candidates.append(
                FastTierCandidate(
                    provider=ranking.provider,
                    model_id=model.model_id,
                    reasoning_effort=_fast_reasoning_effort(model),
                    source="classification",
                    reason=f"classified fast at catalogue {ranking.catalogue_version}",
                )
            )

    if not candidates:
        fallback = _fallback_candidate(ranking.provider, "no metadata-ranked fast candidate")
        if fallback is not None:
            candidates.append(fallback)
    return tuple(candidates)


# ---------------------------------------------------------------------------
# Failover cascade
# ---------------------------------------------------------------------------


class FastTierResolver:
    """Shared fast-tier resolver over the session's failover cascade.

    Both the reflex loop and any other fast-tier caller (vetting,
    classification, judging) resolve through this one object so they walk the
    same providers in the same order and share the bench cooldown.
    """

    def __init__(
        self,
        *,
        config_dir: Path | None = None,
        auth_store: Any = None,
        settings_getter: Callable[[], Mapping[str, Any]] | None = None,
        classify: FastTierClassifier | None = None,
        cache: FastTierClassificationCache | None = None,
        tiers: ProviderModelTierResolver | None = None,
    ) -> None:
        self._config_dir = config_dir
        self._tiers = tiers or ProviderModelTierResolver(
            config_dir=config_dir,
            auth_store=auth_store,
            settings_getter=settings_getter,
        )
        self._classify = classify
        if cache is not None:
            self._cache = cache
        elif config_dir is not None:
            self._cache = FastTierClassificationCache(
                Path(config_dir) / "fast_tier_classifications.json"
            )
        else:
            self._cache = FastTierClassificationCache()

    @property
    def tiers(self) -> ProviderModelTierResolver:
        return self._tiers

    def bench(self, provider: str, model_id: str, *, cooldown_s: float = 60.0) -> None:
        """Bench a failed fast-tier candidate for ``cooldown_s`` (existing cooldown)."""
        self._tiers.bench_target(provider, model_id, cooldown_s=cooldown_s)

    def is_benched(self, provider: str, model_id: str) -> bool:
        return self._tiers.is_benched(provider, model_id)

    def provider_order(self, primary_provider: str) -> list[str]:
        """The session failover cascade: primary -> configured chain -> credentialed."""
        primary = _canonical_provider(primary_provider) or primary_provider.strip().lower()
        if not primary:
            return []
        if primary in LOCAL_SINGLE_TIER_PROVIDERS:
            return [primary]
        order: list[str] = []

        def _add(provider: str) -> None:
            canonical = _canonical_provider(provider)
            if not canonical or canonical in order or canonical in LOCAL_SINGLE_TIER_PROVIDERS:
                return
            if not _is_chat_provider(canonical):
                return
            order.append(canonical)

        _add(primary)
        for provider in self._tiers.fallback_chain_providers():
            _add(provider)
        for provider in self._credentialed_providers():
            _add(provider)
        return order

    def _credentialed_providers(self) -> list[str]:
        try:
            from local_operator.providers.registry import known_provider_ids

            known = list(known_provider_ids())
        except Exception:  # noqa: BLE001
            known = []
        ordered = [p for p in FAST_PROVIDER_ORDER if p in known]
        ordered.extend(p for p in known if p not in ordered)
        return [p for p in ordered if self._tiers.has_credentials(p)]

    def candidates_for_provider(self, provider: str) -> tuple[FastTierCandidate, ...]:
        """Synchronous metadata-only fast candidates for one provider."""
        models = provider_model_metadata(provider, config_dir=self._config_dir)
        return rank_fast_tier_candidates(provider, models).candidates

    async def cascade(self, primary_provider: str) -> tuple[FastTierCandidate, ...]:
        """Ordered fast-tier candidates across the whole failover cascade.

        Each provider contributes its own ranked candidates; candidates whose
        provider has no usable credentials or is benched are skipped, so a tier
        call never fails because one provider's model is gone.
        """
        out: list[FastTierCandidate] = []
        seen: set[tuple[str, str]] = set()
        for provider in self.provider_order(primary_provider):
            models = provider_model_metadata(provider, config_dir=self._config_dir)
            if provider in LOCAL_SINGLE_TIER_PROVIDERS:
                ranked = rank_fast_tier_candidates(provider, models).candidates
            else:
                ranked = await fast_tier_candidates(
                    provider, models, classify=self._classify, cache=self._cache
                )
            for candidate in ranked[:FAST_TIER_CANDIDATES_PER_PROVIDER]:
                if provider not in LOCAL_SINGLE_TIER_PROVIDERS and not (
                    self._tiers.candidate_usable(provider, candidate.model_id)
                ):
                    continue
                key = (candidate.provider, candidate.model_id)
                if key in seen:
                    continue
                seen.add(key)
                out.append(candidate)
        return tuple(out)


__all__ = [
    "DEFAULT_CLASSIFICATION_TIMEOUT_S",
    "DEFAULT_METADATA_TTL_S",
    "FAST_TIER_CANDIDATES_PER_PROVIDER",
    "FastTierCandidate",
    "FastTierClassificationCache",
    "FastTierClassificationRequest",
    "FastTierClassifier",
    "FastTierRanking",
    "FastTierResolver",
    "FastTierSource",
    "LargeTierForkClassifier",
    "ModelMetadata",
    "catalogue_version",
    "clear_metadata_cache",
    "derive_model_family",
    "fast_tier_candidates",
    "metadata_from_row",
    "normalize_model_metadata",
    "provider_model_metadata",
    "rank_fast_tier_candidates",
]
