"""Provider-aware Mini / Mid / Large model tier roster and zero-I/O resolver.

Provides one canonical source of truth for tiered model routing across
:class:`ComputerSession` (System-1 fast reflex ``mini``, ``ComputerUseWorker``
``mid``, and System-2 primary ``large``) and :class:`System1VisualAdapter`
fast vision fallbacks.

All model identifiers are verified against :mod:`local_operator.model.registry`
and :mod:`local_operator.model.defaults`. Hot resolution performs **zero**
network I/O and never triggers OAuth token refreshes or mesh borrows.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from local_operator.harness.types import ModelSpec

logger = logging.getLogger(__name__)

TierSource = Literal[
    "session_default",
    "effort_tier_override",
    "same_provider",
    "cross_provider_fallback",
]

#: Default cache TTL for hot tier resolution (<0.2 ms cache hit).
DEFAULT_TIER_CACHE_TTL_S: float = 30.0

#: Local single-tier providers where cloud cross-provider reflex calls must NOT
#: be injected silently; degrade cleanly to deterministic 0 ms HUD ack.
LOCAL_SINGLE_TIER_PROVIDERS: frozenset[str] = frozenset({"ollama", "lmstudio", "vllm", "llamacpp"})

#: Heavy reasoning models that must never be invoked as a redundant slow
#: System-1 reflex call when ``mini`` collapses to the same model as ``large``.
_HEAVY_MODEL_PREFIXES: tuple[str, ...] = (
    "claude-opus-",
    "global.anthropic.claude-opus-",
    "anthropic/claude-opus-",
    "gpt-6.3-astra",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "grok-4.7",
    "deepseek-v4-pro",
    "deepseek-reasoner",
    "k3.1-pro",
    "kimi-k3.1-pro",
    "qwen4-max",
    "mistral-large-4",
    "muse-wonder-",
    "glm-5.4",
)

#: Preferred cross-provider cascade order for fast-tier latency.
FAST_PROVIDER_ORDER: tuple[str, ...] = (
    "google",
    "google-vertex",
    "anthropic",
    "openai",
    "xai",
    "deepseek",
    "meta",
    "meta-muse",
    "bedrock",
    "google-ai-ultra",
    "openrouter",
    "radient",
    "zai",
    "alibaba",
    "alibaba-token-plan",
    "mistral",
    "together",
)

#: Verified ``(model_id, reasoning_effort)`` candidates per hosting provider.
#: Every ID is grounded in ``local_operator/model/registry.py`` and
#: ``local_operator/model/defaults.py``.
MINI_TIER_ROSTER: Mapping[str, tuple[tuple[str, str | None], ...]] = {
    "anthropic": (
        # Non-thinking Haiku 4.5 leads (~250 ms TTFT); Haiku 5.5 stays second
        # with reasoning_effort=None so adaptive thinking is never enabled.
        ("claude-haiku-4-5-20251001", None),
        ("claude-haiku-5-5", None),
    ),
    "bedrock": (
        ("global.anthropic.claude-haiku-5-5", None),
        ("global.anthropic.claude-haiku-4-5-20251001-v1:0", None),
    ),
    "openai": (
        ("gpt-4.1-mini", None),
        ("gpt-4.1-nano", None),
        ("gpt-4o-mini", None),
    ),
    "google": (
        ("gemini-2.5-flash", "none"),
        ("gemini-2.0-flash-001", None),
    ),
    # gemini-2.5-flash 404s on Vertex locations/global; gemini-3.8-flash works
    # on global and regional endpoints alike.
    "google-vertex": (("gemini-3.8-flash", "low"),),
    "google-ai-ultra": (
        ("gemini-3.5-flash-lite", None),
        ("gemini-flash-lite-latest", None),
    ),
    "xai": (
        ("grok-3-mini-fast", None),
        ("grok-3-mini", None),
    ),
    "deepseek": (
        # Never select deepseek-v4-flash-0731 (broken tool calls per registry.py).
        ("deepseek-flash", None),
        ("deepseek-chat", None),
    ),
    "openrouter": (
        # OpenRouter accepts reasoning_effort="none" on Haiku 5.5 to suppress
        # thinking (~409 ms TTFT vs ~2.3 s with thinking).
        ("anthropic/claude-haiku-5.5", "none"),
        ("openai/gpt-4.1-mini", None),
        ("deepseek/deepseek-v4-flash", None),
    ),
    "radient": (
        ("openai/gpt-4.1-mini", None),
        ("auto", None),
    ),
    "zai": (("glm-4.5-air", None),),
    "alibaba": (("qwen-turbo", None),),
    "alibaba-token-plan": (("qwen3.8-flash", None),),
    "meta": (("muse-ember-1.1", None),),
    "meta-muse": (("muse-spark-1.3", None),),
    "mistral": (("mistral-small-2501", None),),
    "together": (("deepseek-ai/DeepSeek-V4.1-Flash-1214", None),),
    "kimi": (),
}

MID_TIER_ROSTER: Mapping[str, tuple[tuple[str, str | None], ...]] = {
    "anthropic": (
        ("claude-sonnet-5-5", None),
        ("claude-sonnet-4-6", None),
    ),
    "bedrock": (
        ("global.anthropic.claude-sonnet-5-5", None),
        ("global.anthropic.claude-sonnet-4-6", None),
    ),
    "openai": (
        ("gpt-6.2-sol", "low"),
        ("gpt-4.1", None),
    ),
    "google": (
        ("gemini-3.8-flash", "low"),
        ("gemini-2.5-flash", None),
    ),
    "google-vertex": (
        ("gemini-3.8-flash", "low"),
        ("gemini-2.5-flash", None),
    ),
    "google-ai-ultra": (
        ("gemini-4-carbon", None),
        ("gemini-4-neon", None),
    ),
    "xai": (
        ("grok-4.3", None),
        ("grok-4.5", None),
    ),
    "deepseek": (("deepseek-flash", None),),
    "openrouter": (
        ("anthropic/claude-sonnet-5.5", None),
        ("openai/gpt-4.1", None),
        ("anthropic/claude-sonnet-4", None),
    ),
    "radient": (
        ("anthropic/claude-sonnet-4", None),
        ("openai/gpt-4.1", None),
        ("auto", None),
    ),
    "zai": (("glm-5-turbo", None),),
    "alibaba": (("qwen-plus", None),),
    "alibaba-token-plan": (("qwen3.7-plus", None),),
    "meta": (("muse-spark-1.3", None),),
    "meta-muse": (("muse-spark-1.3", None),),
    "mistral": (("mistral-medium-latest", None),),
    "together": (("deepseek-ai/DeepSeek-V4.1-Flash-1214", None),),
    "kimi": (),
}

#: Fast vision model defaults aligned with the 2026 catalog for System 1 fallback.
FAST_VISION_MODEL_DEFAULTS: Mapping[str, str] = {
    "openai": "gpt-4.1-mini",
    "google-vertex": "gemini-3.8-flash",
    "anthropic": "claude-haiku-4-5-20251001",
    "radient": "openai/gpt-4.1-mini",
}


@dataclass(frozen=True)
class TierTarget:
    """Resolved model target for one capability tier."""

    provider: str
    model_id: str
    reasoning_effort: str | None = None
    source: TierSource = "same_provider"

    def to_model_spec(self) -> ModelSpec:
        """Build a fully populated ``ModelSpec`` via ``build_model_spec``.

        Populates ``supports_sampling_params``, ``supports_prompt_cache``,
        ``reasoning_efforts``, context window, and capabilities from the model
        catalog, then unconditionally applies ``self.reasoning_effort`` (forcing
        ``None`` whenever it is absent from ``spec.reasoning_efforts``) so a
        catalog default like Haiku 5.5's ``medium`` never leaks adaptive
        thinking into a fast reflex or worker request.
        """
        from local_operator.model.configure import build_model_spec

        spec = build_model_spec(self.provider, self.model_id)
        effort = self.reasoning_effort
        if effort not in spec.reasoning_efforts:
            effort = None
        return spec.model_copy(update={"reasoning_effort": effort})


@dataclass(frozen=True)
class ResolvedModelTiers:
    """Resolved ``fast`` / ``mini`` / ``mid`` / ``large`` roster for one session turn.

    ``fast`` / ``fast_fallbacks`` are the provider-relative fast tier derived
    from each provider's published model metadata (see
    :mod:`local_operator.providers.model_fast_tier`); ``mini`` /
    ``mini_fallbacks`` remain the legacy roster-resolved tier and are only the
    reflex loop's candidate list when no metadata produced a ``fast`` tier.
    """

    large: TierTarget
    mid: TierTarget | None
    mini: TierTarget | None
    mini_fallbacks: tuple[TierTarget, ...] = ()
    mid_fallbacks: tuple[TierTarget, ...] = ()
    fast: TierTarget | None = None
    fast_fallbacks: tuple[TierTarget, ...] = ()

    def loop_routes(self) -> dict[str, Any]:
        """Provider/model per loop for status and debug receipts (never secrets)."""

        def _label(target: TierTarget | None) -> str | None:
            return f"{target.provider}/{target.model_id}" if target is not None else None

        fast = self.fast if self.fast is not None else self.mini
        fast_fallbacks = self.fast_fallbacks if self.fast is not None else self.mini_fallbacks
        return {
            "large": _label(self.large),
            "mid": _label(self.mid),
            "fast": _label(fast),
            "fast_fallbacks": [_label(target) for target in fast_fallbacks],
            "fast_source": (
                "metadata"
                if self.fast is not None
                else ("mini_roster" if self.mini is not None else None)
            ),
        }


def reflex_candidates(tiers: ResolvedModelTiers) -> tuple[TierTarget, ...]:
    """Ordered reflex-loop candidates for one turn's resolved tiers.

    The provider-relative ``fast`` tier and its fallbacks come first, then the
    legacy ``mini`` tier and its fallbacks as a deduped backstop — so a fast
    tier whose every candidate is benched or failing can never leave the reflex
    lane with nothing left to try. When no provider metadata produced a fast
    tier, the legacy cascade alone is returned (and an empty tuple when neither
    exists, which the reflex lane renders as a deterministic HUD ack).
    """
    ordered: list[TierTarget] = []
    seen: set[tuple[str, str]] = set()

    def _add(targets: Sequence[TierTarget]) -> None:
        for target in targets:
            key = (target.provider, target.model_id)
            if key in seen:
                continue
            seen.add(key)
            ordered.append(target)

    if tiers.fast is not None:
        _add((tiers.fast, *tiers.fast_fallbacks))
    if tiers.mini is not None:
        _add((tiers.mini, *tiers.mini_fallbacks))
    return tuple(ordered)


def _is_heavy_model(provider: str, model_id: str) -> bool:
    norm_prov = provider.strip().lower()
    if norm_prov in LOCAL_SINGLE_TIER_PROVIDERS or norm_prov == "kimi":
        return True
    lowered = model_id.strip().lower()
    return any(lowered.startswith(prefix) for prefix in _HEAVY_MODEL_PREFIXES)


def _canonical_provider(provider: str) -> str:
    raw = provider.strip().lower()
    if not raw:
        return ""
    try:
        from local_operator.providers.registry import credential_provider_id

        mapped = credential_provider_id(raw)
        if isinstance(mapped, str) and mapped:
            return mapped
    except Exception:  # noqa: BLE001
        pass
    return raw


def _is_chat_provider(provider: str) -> bool:
    try:
        from local_operator.providers.registry import (
            is_decision_only,
            is_media_only,
            is_speech_only,
        )

        if is_decision_only(provider) or is_speech_only(provider) or is_media_only(provider):
            return False
    except Exception:  # noqa: BLE001
        pass
    return True


def _provider_env_vars(provider: str) -> tuple[str, ...]:
    """Return all canonical environment variable names for ``provider``.

    Reads :func:`local_operator.providers.registry.env_key_names` and
    :attr:`ProviderDefinition.env_keys` (handling ``str``, ``tuple[str, ...]``,
    and callable resolvers such as ``_anthropic_env_key`` / ``_bedrock_env_key``).
    """
    names: list[str] = []
    try:
        from local_operator.providers.registry import (
            credential_file_names,
            env_key_names,
            get_provider_definition,
        )

        for key_name in (*env_key_names(provider), *credential_file_names(provider)):
            if isinstance(key_name, str) and key_name.strip() and key_name.strip() not in names:
                names.append(key_name.strip())
        definition = get_provider_definition(provider)
        if definition is not None and definition.env_keys is not None:
            raw_keys = definition.env_keys
            if isinstance(raw_keys, str) and raw_keys.strip():
                if raw_keys.strip() not in names:
                    names.append(raw_keys.strip())
            elif isinstance(raw_keys, tuple):
                for item in raw_keys:
                    if isinstance(item, str) and item.strip() and item.strip() not in names:
                        names.append(item.strip())
    except Exception:  # noqa: BLE001
        pass
    if names:
        return tuple(names)
    fallback_map: dict[str, tuple[str, ...]] = {
        "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_OAUTH_TOKEN"),
        "openai": ("OPENAI_API_KEY",),
        "google": ("GOOGLE_AI_STUDIO_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "google-vertex": ("GOOGLE_VERTEX_API_KEY", "VERTEX_API_KEY"),
        "xai": ("XAI_API_KEY",),
        "deepseek": ("DEEPSEEK_API_KEY",),
        "openrouter": ("OPENROUTER_API_KEY",),
        "radient": ("RADIENT_API_KEY",),
        "zai": ("ZAI_API_KEY",),
        "alibaba": ("ALIBABA_CLOUD_API_KEY", "ALIBABA_TOKEN_PLAN_API_KEY", "DASHSCOPE_API_KEY"),
        "mistral": ("MISTRAL_API_KEY",),
        "meta": ("META_API_KEY", "MODEL_API_KEY"),
        "together": ("TOGETHER_API_KEY",),
    }
    return fallback_map.get(provider, ())


def _parse_selector(raw: Any) -> tuple[str, str] | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if "/" not in text:
        return None
    provider, model_id = text.split("/", 1)
    provider = provider.strip().lower()
    model_id = model_id.strip()
    if not provider or not model_id:
        return None
    return provider, model_id


def fast_vision_candidates(
    *,
    config_dir: Path | None = None,
    auth_store: Any = None,
    session_id: str | None = None,
) -> dict[str, str]:
    """Return catalog-aligned fast vision model defaults per provider.

    Reuses :data:`FAST_VISION_MODEL_DEFAULTS` (``claude-haiku-5-5``,
    ``gemini-2.5-flash``, ``gpt-4.1-mini``) while optionally incorporating
    healthy authenticated overrides when available locally.
    """
    out = dict(FAST_VISION_MODEL_DEFAULTS)
    if config_dir is None and auth_store is None:
        return out
    resolver = ProviderModelTierResolver(
        config_dir=config_dir,
        auth_store=auth_store,
        session_id=session_id,
    )
    for provider in ("openai", "google-vertex", "anthropic", "radient"):
        candidate = resolver._pick_provider_tier(provider, tier="mini", source="same_provider")
        if candidate is not None and candidate.model_id != "auto":
            out[provider] = candidate.model_id
    return out


class ProviderModelTierResolver:
    """Zero-network-I/O resolver for ``mini``, ``mid``, and ``large`` model tiers."""

    def __init__(
        self,
        *,
        config_dir: Path | None = None,
        auth_store: Any = None,
        settings_getter: Callable[[], Mapping[str, Any]] | None = None,
        session_id: str | None = None,
        cache_ttl_s: float = DEFAULT_TIER_CACHE_TTL_S,
        fast_tier_classifier: Any = None,
    ) -> None:
        self._config_dir = config_dir
        self._auth_store = auth_store
        self._settings_getter = settings_getter
        self._session_id = session_id
        self._cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._cache: dict[
            tuple[str, str, str | None, str | None], tuple[float, ResolvedModelTiers]
        ] = {}
        self._local_bench: dict[tuple[str, str], float] = {}
        #: Async fork hook for fast-tier models the metadata heuristics cannot
        #: place; default is the large-tier model (wired by ``Session``).
        self._fast_tier_classifier = fast_tier_classifier
        self._fast_classification_cache: Any = None

    def invalidate(self) -> None:
        """Clear cached tier resolutions so the next call re-probes local state."""
        self._cache.clear()

    def bench_target(self, provider: str, model_id: str, *, cooldown_s: float = 60.0) -> None:
        """Locally bench a failing ``mini``/``mid`` candidate without mutating System 2."""
        key = (_canonical_provider(provider), model_id.strip())
        self._local_bench[key] = time.monotonic() + max(1.0, float(cooldown_s))
        self._cache.clear()

    def is_benched(self, provider: str, model_id: str) -> bool:
        key = (_canonical_provider(provider), model_id.strip())
        until = self._local_bench.get(key)
        if until is None:
            return False
        if time.monotonic() >= until:
            self._local_bench.pop(key, None)
            return False
        return True

    def candidate_usable(self, provider: str, model_id: str) -> bool:
        """Public zero-I/O health probe: usable credentials, not benched, not depleted."""
        usable, _rank = self._candidate_health(provider, model_id)
        return usable

    def fallback_chain_providers(self) -> list[str]:
        """Providers from the user's configured fallback order, canonicalized."""
        return self._fallback_chain_providers()

    def has_credentials(self, provider: str) -> bool:
        """Whether ``provider`` has a stored credential or configured env key."""
        canonical = _canonical_provider(provider)
        if not canonical:
            return False
        return bool(self._provider_credentials(canonical)) or self._has_env_or_secret(canonical)

    def resolve(
        self,
        session_model: ModelSpec,
        *,
        session_id: str | None = None,
    ) -> ResolvedModelTiers:
        """Resolve ``large``, ``mid``, and ``mini`` tiers locally (<0.2 ms cached)."""
        effective_sid = session_id if session_id is not None else self._session_id
        cache_key = (
            session_model.provider,
            session_model.model_id,
            session_model.reasoning_effort,
            effective_sid,
        )
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached is not None and (now - cached[0]) < self._cache_ttl_s:
            return cached[1]

        resolved = self._resolve_uncached(session_model, session_id=effective_sid)
        self._cache[cache_key] = (now, resolved)
        return resolved

    def _get_auth_store(self) -> Any:
        if self._auth_store is not None:
            return self._auth_store
        try:
            from local_operator.providers.auth_store import (
                default_db_path,
                shared_auth_store,
            )

            db = self._config_dir / "auth.db" if self._config_dir is not None else default_db_path()
            if not db.is_file():
                return None
            return shared_auth_store(db, config_dir=self._config_dir)
        except Exception:  # noqa: BLE001
            return None

    def _has_env_or_secret(self, provider: str) -> bool:
        try:
            from local_operator.providers.registry import (
                env_key_value_accepted,
                provider_env_key,
                provider_secret_value,
            )

            resolved = provider_env_key(provider, base=self._config_dir)
            if isinstance(resolved, str) and resolved.strip():
                return True
            env_names = _provider_env_vars(provider)
            for env_name in env_names:
                val = os.environ.get(env_name)
                if val and val.strip() and env_key_value_accepted(provider, env_name, val.strip()):
                    return True
            for env_name in env_names:
                val = provider_secret_value(env_name, base=self._config_dir)
                if val and str(val).strip():
                    return True
        except Exception:  # noqa: BLE001
            for env_name in _provider_env_vars(provider):
                val = os.environ.get(env_name)
                if val and val.strip():
                    return True
        # Also honor explicit api_key entries in config.json (zero network I/O).
        if self._config_dir is not None:
            try:
                from local_operator.config import read_config_values

                values = read_config_values(self._config_dir)
                if isinstance(values, Mapping):
                    api_keys = values.get("api_keys")
                    if isinstance(api_keys, Mapping):
                        cfg_val = api_keys.get(provider)
                        if isinstance(cfg_val, str) and cfg_val.strip():
                            return True
                    providers_cfg = values.get("providers")
                    if isinstance(providers_cfg, Mapping):
                        entry = providers_cfg.get(provider)
                        if isinstance(entry, Mapping):
                            cfg_key = entry.get("api_key")
                            if isinstance(cfg_key, str) and cfg_key.strip():
                                return True
            except Exception:  # noqa: BLE001
                pass
        return False

    def _storage_provider(self, provider: str) -> str:
        canonical = _canonical_provider(provider)
        try:
            from local_operator.classification.vendors import storage_provider_id

            mapped = storage_provider_id(canonical)
            if isinstance(mapped, str) and mapped:
                return mapped
        except Exception:  # noqa: BLE001
            pass
        return canonical

    def _provider_credentials(self, provider: str) -> list[Any]:
        store = self._get_auth_store()
        if store is None:
            return []
        list_creds = getattr(store, "list_credentials", None)
        if not callable(list_creds):
            return []
        storage = self._storage_provider(provider)
        try:
            rows = list_creds(storage)
        except Exception:  # noqa: BLE001
            return []
        if not isinstance(rows, Sequence):
            return []
        from local_operator.providers.auth_store import credential_has_secret

        enabled: list[Any] = []
        for row in rows:
            if getattr(row, "disabled_cause", None) is not None:
                continue
            data = getattr(row, "data", None)
            if credential_has_secret(data):
                enabled.append(row)
        return enabled

    def _is_codex_oauth_only(self, provider: str, creds: Sequence[Any]) -> bool:
        if provider != "openai":
            return False
        if self._has_env_or_secret("openai"):
            return False
        if not creds:
            return False
        has_oauth = any(getattr(c, "credential_type", None) == "oauth" for c in creds)
        has_key = any(getattr(c, "credential_type", None) != "oauth" for c in creds)
        return has_oauth and not has_key

    def _cached_catalogue_models(self, provider: str) -> set[str] | None:
        if provider not in ("openai", "openrouter"):
            return None
        try:
            from local_operator.providers import shared_catalogue

            blob = shared_catalogue.cached(self._config_dir)
            if not isinstance(blob, Mapping):
                return None

            raw_models: Any = None
            # Real shared_catalogue.cached() shape: top-level validated document
            # ``{"provider": "openai", "models": [...], ...}``.
            if isinstance(blob.get("models"), Sequence) and not isinstance(
                blob.get("models"), (str, bytes)
            ):
                doc_provider = str(blob.get("provider") or "").strip().lower()
                if not doc_provider or _canonical_provider(doc_provider) == provider:
                    raw_models = blob.get("models")
            # Also accept nested multi-provider map shape ``{"providers": {p: {"models": [...]}}}``.
            if raw_models is None:
                providers_map = (
                    blob.get("providers") if isinstance(blob.get("providers"), Mapping) else blob
                )
                entry = providers_map.get(provider) if isinstance(providers_map, Mapping) else None
                if isinstance(entry, Mapping):
                    raw_models = entry.get("models")

            if not isinstance(raw_models, Sequence) or isinstance(raw_models, (str, bytes)):
                return None
            ids: set[str] = set()
            for item in raw_models:
                if isinstance(item, str) and item.strip():
                    ids.add(item.strip())
                elif isinstance(item, Mapping):
                    mid = item.get("id") or item.get("model_id")
                    if isinstance(mid, str) and mid.strip():
                        ids.add(mid.strip())
            return ids or None
        except Exception:  # noqa: BLE001
            return None

    def _usage_health_rank(self, provider: str, model_id: str) -> int:
        """Return 0 (healthy), 1 (unknown/no report), 2 (reserve), 3 (depleted)."""
        if self._config_dir is None:
            return 1
        db_path = self._config_dir / "usage_cache.db"
        if not db_path.is_file():
            return 1
        try:
            from local_operator.providers.usage import usage_health
            from local_operator.providers.usage_cache import (
                UsageCacheStore,
                credential_ref_for_row,
            )

            cache = UsageCacheStore(db_path, read_only=True, wal_aware=True)
            try:
                storage = self._storage_provider(provider)
                reports: list[Any] = []

                # 1. Check account-scoped reports matching live AuthStore identities.
                identities: set[str] = set()
                for cred in self._provider_credentials(provider):
                    ref = credential_ref_for_row(cred)
                    if ref:
                        identities.add(ref)
                    cid = getattr(cred, "id", None)
                    if cid is not None:
                        identities.add(f"cred:{cid}")
                    data = getattr(cred, "data", None)
                    if isinstance(data, Mapping):
                        for field_name in ("email", "account_id", "identity"):
                            val = data.get(field_name)
                            if isinstance(val, str) and val.strip():
                                identities.add(val.strip())
                if identities:
                    acct_report = cache.latest_account_report(storage, identities)
                    if acct_report is not None:
                        reports.append(acct_report)

                # 2. Also read every stored usage_reports row for this provider via
                #    the committed-WAL read-only connection + read_reports_read_only.
                conn = cache._connect()
                if conn is not None:
                    prefix = f"{storage}:"
                    rows = conn.execute(
                        "SELECT key FROM usage_reports WHERE provider = ? "
                        "OR substr(key, 1, ?) = ?",
                        (storage, len(prefix), prefix),
                    ).fetchall()
                    for (key,) in rows:
                        readable, row_reports = cache.read_reports_read_only(
                            str(key), include_expired=True
                        )
                        if readable and row_reports:
                            reports.extend(row_reports)

                if not reports:
                    return 1

                best = 3
                for report in reports:
                    health = usage_health(report, model_id)
                    state = str(getattr(health, "state", "unknown") or "unknown").lower()
                    if state == "healthy":
                        return 0
                    if state == "unknown":
                        best = min(best, 1)
                    elif state == "reserve":
                        best = min(best, 2)
                    elif state in ("depleted", "exhausted"):
                        best = min(best, 3)
                return best
            finally:
                cache.close()
        except Exception:  # noqa: BLE001
            return 1

    def _candidate_health(self, provider: str, model_id: str) -> tuple[bool, int]:
        """Return ``(usable, priority_rank)`` using strictly local auth & health state."""
        canonical = _canonical_provider(provider)
        if not canonical or not _is_chat_provider(canonical):
            return False, 99
        if self.is_benched(canonical, model_id):
            return False, 99

        creds = self._provider_credentials(canonical)
        has_env = self._has_env_or_secret(canonical)
        if not creds and not has_env:
            return False, 99

        store = self._get_auth_store()
        storage = self._storage_provider(canonical)
        if creds and store is not None:
            is_blocked = getattr(store, "is_blocked_for_model", None)
            all_blocked = True
            if callable(is_blocked):
                for row in creds:
                    row_id = getattr(row, "id", None)
                    if row_id is None:
                        all_blocked = False
                        break
                    try:
                        if not is_blocked(row_id, storage, model_id):
                            all_blocked = False
                            break
                    except Exception:  # noqa: BLE001
                        all_blocked = False
                        break
            else:
                all_blocked = False

            if all_blocked and not has_env:
                return False, 99

            quota_fn = getattr(store, "quota_eligibility", None)
            if callable(quota_fn):
                try:
                    eligibility = quota_fn(storage, model_id)
                    if bool(getattr(eligibility, "all_quota_limited", False)) and not has_env:
                        return False, 99
                except Exception:  # noqa: BLE001
                    pass

        usage_rank = self._usage_health_rank(canonical, model_id)
        if usage_rank >= 3 and not has_env:
            return False, 99
        return True, usage_rank

    def _candidates_for_provider(
        self, provider: str, tier: Literal["mini", "mid"]
    ) -> list[tuple[str, str | None]]:
        canonical = _canonical_provider(provider)
        roster = MINI_TIER_ROSTER if tier == "mini" else MID_TIER_ROSTER
        base = list(roster.get(canonical, ()))
        if not base:
            return []

        if canonical == "google-vertex":
            from local_operator.model.defaults import vertex_location

            stored_loc = ""
            for row in self._provider_credentials("google-vertex"):
                data = getattr(row, "data", None)
                if isinstance(data, Mapping):
                    raw_loc = data.get("location")
                    if isinstance(raw_loc, str) and raw_loc.strip():
                        stored_loc = raw_loc.strip()
                        break
            if vertex_location(stored_loc) == "global":
                # gemini-2.5-flash returns HTTP 404 on Vertex locations/global;
                # filter it from both mini and mid rosters when global is active.
                base = [item for item in base if item[0] != "gemini-2.5-flash"]

        if canonical == "openai" and tier == "mini":
            creds = self._provider_credentials("openai")
            if self._is_codex_oauth_only("openai", creds):
                catalogue = self._cached_catalogue_models("openai")
                if catalogue is not None and "gpt-4.1-mini" in catalogue:
                    return [("gpt-4.1-mini", None), ("gpt-6.2-sol", "low")]
                return [("gpt-6.2-sol", "low")]

        if canonical == "openrouter":
            catalogue = self._cached_catalogue_models("openrouter")
            if catalogue is not None:
                filtered = [item for item in base if item[0] in catalogue]
                if filtered:
                    return filtered

        return base

    def _pick_provider_tier(
        self,
        provider: str,
        *,
        tier: Literal["mini", "mid"],
        source: TierSource,
    ) -> TierTarget | None:
        candidates = self._candidates_for_provider(provider, tier)
        if not candidates:
            return None
        ranked: list[tuple[int, int, TierTarget]] = []
        canonical = _canonical_provider(provider)
        for idx, (model_id, effort) in enumerate(candidates):
            usable, rank = self._candidate_health(canonical, model_id)
            if usable:
                ranked.append(
                    (
                        rank,
                        idx,
                        TierTarget(
                            provider=canonical,
                            model_id=model_id,
                            reasoning_effort=effort,
                            source=source,
                        ),
                    )
                )
        if not ranked:
            return None
        ranked.sort(key=lambda item: (item[0], item[1]))
        return ranked[0][2]

    def _fast_targets_for_provider(self, provider: str, *, source: TierSource) -> list[TierTarget]:
        """Provider-relative ``fast`` candidates from published model metadata.

        Never reads the network: the model listing comes from the discovery
        cache (:func:`model_fast_tier.provider_model_metadata`). Providers with
        no usable metadata fall back to ``FAST_VISION_MODEL_DEFAULTS`` inside the
        ranking; a provider with no credentials contributes nothing.
        """
        from local_operator.providers.model_fast_tier import (
            FAST_TIER_CANDIDATES_PER_PROVIDER,
            provider_model_metadata,
            rank_fast_tier_candidates,
        )

        canonical = _canonical_provider(provider)
        if not canonical or canonical in LOCAL_SINGLE_TIER_PROVIDERS:
            return []
        if not (self._provider_credentials(canonical) or self._has_env_or_secret(canonical)):
            return []
        try:
            models = provider_model_metadata(canonical, config_dir=self._config_dir)
            ranking = rank_fast_tier_candidates(canonical, models)
        except Exception:  # noqa: BLE001 — missing metadata never breaks tier resolution
            return []
        ranked: list[tuple[int, int, TierTarget]] = []
        for idx, candidate in enumerate(ranking.candidates):
            usable, rank = self._candidate_health(canonical, candidate.model_id)
            if not usable:
                continue
            ranked.append(
                (
                    rank,
                    idx,
                    TierTarget(
                        provider=canonical,
                        model_id=candidate.model_id,
                        reasoning_effort=candidate.reasoning_effort,
                        source=source,
                    ),
                )
            )
        ranked.sort(key=lambda item: (item[0], item[1]))
        return [target for _rank, _idx, target in ranked[:FAST_TIER_CANDIDATES_PER_PROVIDER]]

    def _read_effort_override(self, tier_key: Literal["lo", "med"]) -> TierTarget | None:
        try:
            from local_operator.harness.subagent import read_effort_tier_targets

            targets = read_effort_tier_targets(self._config_dir)
        except Exception:  # noqa: BLE001
            return None
        pair = targets.get(tier_key)
        if pair is None:
            return None
        parsed = _parse_selector(pair[0])
        if parsed is None:
            return None
        provider, model_id = parsed
        usable, _ = self._candidate_health(provider, model_id)
        if not usable:
            return None
        return TierTarget(
            provider=_canonical_provider(provider),
            model_id=model_id,
            reasoning_effort=pair[1],
            source="effort_tier_override",
        )

    def _fallback_chain_providers(self) -> list[str]:
        providers: list[str] = []
        if callable(self._settings_getter):
            try:
                settings = self._settings_getter() or {}
            except Exception:  # noqa: BLE001
                settings = {}
            chain = settings.get("fallback_models") or settings.get("fallback_chain") or ()
            if isinstance(chain, Sequence) and not isinstance(chain, (str, bytes)):
                for item in chain:
                    raw = item.get("model") if isinstance(item, Mapping) else item
                    parsed = _parse_selector(raw)
                    if parsed is not None:
                        prov = _canonical_provider(parsed[0])
                        if prov and prov not in providers:
                            providers.append(prov)
        return providers

    def _ordered_fast_providers(self, primary_provider: str) -> list[str]:
        """Deduplicated provider evaluation order for the fast / mini tiers.

        1. Primary session provider (warm TLS pool + sticky OAuth account)
        2. User fallback chain providers
        3. Remaining fast-tier providers in latency preference order
        """
        ordered: list[str] = []
        for prov in (primary_provider, *self._fallback_chain_providers(), *FAST_PROVIDER_ORDER):
            canonical = _canonical_provider(prov)
            if (
                canonical
                and canonical not in ordered
                and canonical not in LOCAL_SINGLE_TIER_PROVIDERS
            ):
                ordered.append(canonical)
        return ordered

    def _fast_classification_cache_store(self) -> Any:
        if self._fast_classification_cache is None:
            from local_operator.providers.model_fast_tier import (
                FastTierClassificationCache,
            )

            path = (
                self._config_dir / "fast_tier_classifications.json"
                if self._config_dir is not None
                else None
            )
            self._fast_classification_cache = FastTierClassificationCache(path)
        return self._fast_classification_cache

    async def resolve_reflex_candidates(self, tiers: ResolvedModelTiers) -> tuple[TierTarget, ...]:
        """Reflex-loop candidate list: fast tier → classified → legacy mini backstop.

        ``resolve()`` is synchronous and cannot await the classification fork, so
        the reflex lane builds its candidate list through this async entry point:
        models the metadata heuristics cannot place (no stated vision capability)
        are labelled once per catalogue version by the configured classifier —
        in production the large-tier model's fork — health-filtered, and placed
        after the metadata-ranked fast tier but before the legacy mini cascade.
        A fast tier whose every candidate is benched therefore still fails over to
        the legacy roster rather than leaving the lane with nothing to try.
        """
        base = reflex_candidates(tiers)
        if self._fast_tier_classifier is None:
            return base
        classified = await self._classified_fast_targets(tiers)
        if not classified:
            return base
        ordered: list[TierTarget] = []
        seen: set[tuple[str, str]] = set()

        def _add(target: TierTarget) -> None:
            key = (target.provider, target.model_id)
            if key in seen:
                return
            seen.add(key)
            ordered.append(target)

        if tiers.fast is not None:
            _add(tiers.fast)
            for target in tiers.fast_fallbacks:
                _add(target)
        for target in classified:
            _add(target)
        for target in (tiers.mini, *tiers.mini_fallbacks) if tiers.mini is not None else ():
            _add(target)
        return tuple(ordered)

    async def _classified_fast_targets(self, tiers: ResolvedModelTiers) -> list[TierTarget]:
        """Health-filtered candidates from the one-time classification fork."""
        from local_operator.providers.model_fast_tier import (
            FAST_TIER_CANDIDATES_PER_PROVIDER,
            fast_tier_candidates,
            provider_model_metadata,
            rank_fast_tier_candidates,
        )

        primary = _canonical_provider(tiers.large.provider) or tiers.large.provider
        out: list[TierTarget] = []
        for provider in self._ordered_fast_providers(primary):
            if not (self._provider_credentials(provider) or self._has_env_or_secret(provider)):
                continue
            models = provider_model_metadata(provider, config_dir=self._config_dir)
            if not rank_fast_tier_candidates(provider, models).unclassified:
                continue
            try:
                candidates = await fast_tier_candidates(
                    provider,
                    models,
                    classify=self._fast_tier_classifier,
                    cache=self._fast_classification_cache_store(),
                )
            except Exception:  # noqa: BLE001 — classification never breaks the reflex lane
                logger.debug("fast tier classification failed for %s", provider, exc_info=True)
                continue
            source: TierSource = (
                "same_provider" if provider == primary else "cross_provider_fallback"
            )
            added = 0
            for candidate in candidates:
                if candidate.source != "classification":
                    continue
                usable, _rank = self._candidate_health(provider, candidate.model_id)
                if not usable:
                    continue
                out.append(
                    TierTarget(
                        provider=provider,
                        model_id=candidate.model_id,
                        reasoning_effort=candidate.reasoning_effort,
                        source=source,
                    )
                )
                added += 1
                if added >= FAST_TIER_CANDIDATES_PER_PROVIDER:
                    break
        return out

    def _resolve_uncached(
        self,
        session_model: ModelSpec,
        *,
        session_id: str | None = None,
    ) -> ResolvedModelTiers:
        del session_id
        primary_provider = _canonical_provider(session_model.provider) or session_model.provider
        large = TierTarget(
            provider=primary_provider,
            model_id=session_model.model_id,
            reasoning_effort=session_model.reasoning_effort,
            source="session_default",
        )

        # Local single-tier setups never leak reflex prompts to external cloud APIs.
        if primary_provider in LOCAL_SINGLE_TIER_PROVIDERS:
            return ResolvedModelTiers(large=large, mid=None, mini=None)

        mini_override = self._read_effort_override("lo")
        mid_override = self._read_effort_override("med")

        # Build deduplicated provider evaluation order:
        # 1. Primary session provider (warm TLS pool + sticky OAuth account)
        # 2. User fallback chain providers
        # 3. Remaining fast-tier providers in latency preference order
        ordered_providers = self._ordered_fast_providers(primary_provider)

        mini_candidates: list[TierTarget] = []
        mid_candidates: list[TierTarget] = []
        fast_candidates: list[TierTarget] = []

        if mini_override is not None:
            mini_candidates.append(mini_override)
            # The user's ``lo`` selection is also the first fast-tier candidate.
            fast_candidates.append(mini_override)
        if mid_override is not None:
            mid_candidates.append(mid_override)

        for prov in ordered_providers:
            src: TierSource = (
                "same_provider" if prov == primary_provider else "cross_provider_fallback"
            )
            mini_pick = self._pick_provider_tier(prov, tier="mini", source=src)
            if mini_pick is not None and not any(
                c.provider == mini_pick.provider and c.model_id == mini_pick.model_id
                for c in mini_candidates
            ):
                mini_candidates.append(mini_pick)

            mid_pick = self._pick_provider_tier(prov, tier="mid", source=src)
            if mid_pick is not None and not any(
                c.provider == mid_pick.provider and c.model_id == mid_pick.model_id
                for c in mid_candidates
            ):
                mid_candidates.append(mid_pick)

            # Each provider contributes its own provider-relative fast-tier
            # candidates, in the same primary -> fallback -> credentialed order.
            for fast_pick in self._fast_targets_for_provider(prov, source=src):
                if not any(
                    c.provider == fast_pick.provider and c.model_id == fast_pick.model_id
                    for c in fast_candidates
                ):
                    fast_candidates.append(fast_pick)

        # Filter out mini candidates that collapse onto the exact same heavy large model.
        filtered_mini: list[TierTarget] = []
        for cand in mini_candidates:
            if (
                cand.provider == large.provider
                and cand.model_id == large.model_id
                and _is_heavy_model(large.provider, large.model_id)
            ):
                continue
            filtered_mini.append(cand)

        mini: TierTarget | None = filtered_mini[0] if filtered_mini else None
        mini_fallbacks: tuple[TierTarget, ...] = (
            tuple(filtered_mini[1:]) if len(filtered_mini) > 1 else ()
        )

        filtered_fast: list[TierTarget] = []
        for cand in fast_candidates:
            if (
                cand.provider == large.provider
                and cand.model_id == large.model_id
                and _is_heavy_model(large.provider, large.model_id)
            ):
                continue
            filtered_fast.append(cand)

        fast: TierTarget | None = filtered_fast[0] if filtered_fast else None
        fast_fallbacks: tuple[TierTarget, ...] = (
            tuple(filtered_fast[1:]) if len(filtered_fast) > 1 else ()
        )

        mid: TierTarget | None = mid_candidates[0] if mid_candidates else None
        mid_fallbacks: tuple[TierTarget, ...] = (
            tuple(mid_candidates[1:]) if len(mid_candidates) > 1 else ()
        )

        return ResolvedModelTiers(
            large=large,
            mid=mid,
            mini=mini,
            mini_fallbacks=mini_fallbacks,
            mid_fallbacks=mid_fallbacks,
            fast=fast,
            fast_fallbacks=fast_fallbacks,
        )


__all__ = [
    "DEFAULT_TIER_CACHE_TTL_S",
    "FAST_PROVIDER_ORDER",
    "FAST_VISION_MODEL_DEFAULTS",
    "LOCAL_SINGLE_TIER_PROVIDERS",
    "MID_TIER_ROSTER",
    "MINI_TIER_ROSTER",
    "ProviderModelTierResolver",
    "ResolvedModelTiers",
    "TierSource",
    "TierTarget",
    "fast_vision_candidates",
    "reflex_candidates",
]
