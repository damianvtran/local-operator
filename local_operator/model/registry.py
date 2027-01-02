import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from local_operator.model.tariff import DEEPSEEK_TOU
from local_operator.providers.local import LOCAL_PRESETS, LOCAL_PROVIDER_IDS


class ProviderDetail(BaseModel):
    """Model for provider details.

    Attributes:
        id: Unique identifier for the provider
        name: Display name for the provider
        description: Description of the provider
        url: URL to the provider's platform
        requiredCredentials: List of required credential keys
    """

    id: str = Field(..., description="Unique identifier for the provider")
    name: str = Field(..., description="Display name for the provider")
    description: str = Field(..., description="Description of the provider")
    url: str = Field(..., description="URL to the provider's platform")
    requiredCredentials: List[str] = Field(..., description="List of required credential keys")
    # `default=` must be spelled as a keyword: a positional default in
    # `Field()` is honoured at runtime but is not recognised as a default by
    # static analysis, which then treats the field as required and flags every
    # construction site that omits it.
    recommended: bool = Field(
        default=False,
        description="Whether the provider is recommended for use in Local Operator",
    )
    # Filled per request by `GET /v1/models/providers` from `model.defaults`, never
    # authored here: the suggestion table is the one source, and a second copy on
    # these rows would drift from it. camelCase to match `requiredCredentials`.
    suggestedModel: Optional[Dict[str, str]] = Field(
        default=None,
        description=(
            "The model a first sign-in to this provider sets as the default, as "
            "{id, name}; null when the provider has no suggestion"
        ),
    )


SupportedHostingProviders = [
    ProviderDetail(
        id="radient",
        name="Radient",
        description=(
            "Your Radient Pass provides you unified access to a variety of high end AI "
            "models and tools.  Radient makes using agentic AI simple and easy with "
            "transparent pricing, and helps you pick the best model for your use case."
        ),
        url="https://radienthq.com/",
        requiredCredentials=["RADIENT_API_KEY"],
        recommended=True,
    ),
    ProviderDetail(
        id="openai",
        name="OpenAI",
        description="OpenAI's API provides access to GPT-4o and other models",
        url="https://platform.openai.com/",
        requiredCredentials=["OPENAI_API_KEY"],
        recommended=True,
    ),
    ProviderDetail(
        id="anthropic",
        name="Anthropic",
        description="Anthropic's Claude models for AI assistants",
        url="https://www.anthropic.com/",
        requiredCredentials=["ANTHROPIC_API_KEY"],
        recommended=True,
    ),
    # Amazon Bedrock's only NAMED secret is the Bedrock API key env var; the
    # other auth methods (profiles, access keys, IAM roles) are connection
    # descriptors / the AWS default chain, never an env-named key. Listing it
    # here makes the legacy credential rung and the strict shell-env scrub
    # (``tools/shell_env.provider_credential_names``) both cover it.
    ProviderDetail(
        id="bedrock",
        name="Amazon Bedrock",
        description="Anthropic's Claude models on your AWS account",
        url="https://aws.amazon.com/bedrock/",
        requiredCredentials=["AWS_BEARER_TOKEN_BEDROCK"],
        recommended=False,
    ),
    ProviderDetail(
        id="google",
        name="Google",
        description="Google's Gemini models for multimodal AI capabilities",
        url="https://ai.google.dev/",
        requiredCredentials=["GOOGLE_AI_STUDIO_API_KEY"],
        recommended=True,
    ),
    ProviderDetail(
        id="google-ai-ultra",
        name="Google AI Ultra",
        description="",
        url="https://ai.dev/connect",
        requiredCredentials=[],
    ),
    ProviderDetail(
        id="google-vertex",
        name="Google Vertex AI",
        description="Google Cloud Vertex AI for Gemini models via SSO, API key, or service account",
        url="https://cloud.google.com/vertex-ai",
        requiredCredentials=["GOOGLE_VERTEX_API_KEY"],
        recommended=False,
    ),
    ProviderDetail(
        id="mistral",
        name="Mistral AI",
        description="Mistral AI's open and proprietary language models",
        url="https://mistral.ai/",
        requiredCredentials=["MISTRAL_API_KEY"],
        recommended=True,
    ),
    *[
        ProviderDetail(
            id=provider,
            name=name,
            description="Connect a user-operated OpenAI-compatible model server",
            url=url,
            requiredCredentials=[],
        )
        for provider, (name, _endpoint, url) in LOCAL_PRESETS.items()
    ],
    ProviderDetail(
        id="openrouter",
        name="OpenRouter",
        description="Access to multiple AI models through a unified API",
        url="https://openrouter.ai/",
        requiredCredentials=["OPENROUTER_API_KEY"],
        recommended=True,
    ),
    ProviderDetail(
        id="deepseek",
        name="DeepSeek",
        description="DeepSeek's language models for various AI applications",
        url="https://deepseek.ai/",
        requiredCredentials=["DEEPSEEK_API_KEY"],
        recommended=True,
    ),
    ProviderDetail(
        id="together",
        name="Together AI",
        description="Together AI's hosted open-weight models including DeepSeek V4.1 Flash",
        url="https://www.together.ai/",
        requiredCredentials=["TOGETHER_API_KEY"],
        recommended=False,
    ),
    # The official pay-as-you-go Meta Model API. Its subscription sibling
    # ``meta-muse`` is deliberately NOT listed here: it has no env key at all.
    ProviderDetail(
        id="meta",
        name="Meta Model API",
        description="Meta's Muse models (Ember, Spark, Wonder), billed pay-as-you-go",
        url="https://dev.meta.ai/",
        requiredCredentials=["META_API_KEY"],
        recommended=False,
    ),
    ProviderDetail(
        id="kimi",
        name="Kimi",
        description="Moonshot AI's Kimi models for Chinese and English language tasks",
        url="https://moonshot.cn/",
        requiredCredentials=["KIMI_API_KEY"],
        recommended=False,
    ),
    ProviderDetail(
        id="alibaba",
        name="Alibaba Cloud",
        description="Alibaba's Qwen models for natural language processing",
        url="https://www.alibabacloud.com/",
        requiredCredentials=["ALIBABA_CLOUD_API_KEY"],
        recommended=False,
    ),
    ProviderDetail(
        id="xai",
        name="xAI",
        description="xAI's Grok models for natural language processing",
        url="https://x.ai/",
        requiredCredentials=["XAI_API_KEY"],
        recommended=True,
    ),
    ProviderDetail(
        id="zai",
        name="Z.AI (GLM)",
        description=(
            "Z.AI's GLM models for coding and reasoning, with large context windows "
            "and a subscription coding plan that reports live quota"
        ),
        url="https://z.ai/",
        requiredCredentials=["ZAI_API_KEY"],
        recommended=True,
    ),
]
"""List of supported model hosting providers.

This list contains the names of all supported AI model hosting providers that can be used
with the Local Operator API. Each provider has its own set of available models and pricing.

The supported providers are:
- radient: Radient Pass model hosting with automatic model selection and unified tool access
- anthropic: Anthropic's Claude models
- ollama: Local model hosting with Ollama
- deepseek: DeepSeek's language models
- google: Google's Gemini models
- openai: OpenAI's GPT models
- openrouter: OpenRouter model aggregator
- alibaba: Alibaba's Qwen models
- kimi: Kimi AI's models
- mistral: Mistral AI's models
"""

RecommendedOpenRouterModelIds = [
    "anthropic/claude-sonnet-4",
    "anthropic/claude-3.7-sonnet",
    "openai/gpt-4.1",
    "mistralai/mistral-large-2411",
    "mistralai/mistral-large-2407",
    "mistralai/mistral-large",
    "x-ai/grok-3-beta",
    "google/gemini-2.5-pro-preview",
    # `deepseek/deepseek-v4-flash-0731` is deliberately ABSENT despite still
    # shipping a catalogue row below. Measured 0/5 on the harness's most basic
    # agentic task ("create a file called test.txt"): instead of emitting tool
    # calls it returns literal `<|DSML|>tool_calls>` markup as assistant TEXT,
    # so no tool ever executes and the agent narrates work it never performed.
    # In a tool-calling harness that reads as the product being broken, which
    # is worse than recommending nothing. The undated `deepseek-v4-flash` alias
    # stays because the failure is a regression in that pinned snapshot; do not
    # re-add the dated id without re-measuring it.
    "deepseek/deepseek-v4-flash",
    "deepseek/deepseek-v4-pro",
    "deepseek/deepseek-chat-v3.1",
]
"""List of recommended model IDs from OpenRouter.

This list contains the model IDs of recommended models available through the OpenRouter
provider. These models are selected based on performance, reliability, and community
feedback. The IDs follow the format 'provider/model-name' as used by OpenRouter's API.

The list includes models from various providers:
- Google's Gemini models
- Anthropic's Claude models
- OpenAI's GPT models
- Qwen models
- Mistral AI models
"""

RecommendedRadientModelIds = RecommendedOpenRouterModelIds + ["auto"]
"""List of recommended model IDs from Radient.

This list contains the model IDs of recommended models available through the Radient
provider. These models are selected based on performance, reliability, and community
feedback. The IDs follow the format 'provider/model-name' as used by OpenRouter's API.

The list includes models from various providers:
- Google's Gemini models
- Anthropic's Claude models
- OpenAI's GPT models
- Qwen models
- Mistral AI models
"""


class ModelInfo(BaseModel):
    """
    Represents the pricing information for a given model.

    Attributes:
        input_price (float): Cost per million input tokens.
        output_price (float): Cost per million output tokens.
        max_tokens (Optional[int]): Maximum number of tokens supported by the model.
        context_window (Optional[int]): Context window size of the model.
        supports_images (Optional[bool]): Whether the model supports images.
        supports_audio_input (Optional[bool]): Whether the model accepts audio input;
            ``None`` means no source has stated it (silence is not a denial).
        supports_prompt_cache (bool): Whether the model supports prompt caching.
        supports_responses_api (bool): Whether the model supports OpenAI's
            Responses API.
        cache_writes_price (Optional[float]): Cost per million tokens for cache writes.
        cache_reads_price (Optional[float]): Cost per million tokens for cache reads.
        time_of_use (Optional[str]): Name of the time-of-use tariff schedule whose
            peak/off-peak ratio this row's prices are quoted at; the price fields
            hold the PEAK rates and the schedule supplies the off-peak scale. None
            means the row does not vary by time of day.
        description (Optional[str]): Description of the model.
        limits_from_listing (bool): The window and max_tokens on this row were
        transcribed from the provider's own live listing on a date, so a live
        listing supersedes them.
        recommended (Optional[bool]): Whether the model is recommended for use in Local
        Operator.  This is determined based on community usage and feedback.
    """

    input_price: float = 0.0
    output_price: float = 0.0
    max_tokens: Optional[int] = None
    context_window: Optional[int] = None
    supports_images: Optional[bool] = None
    # Three-state like ``supports_images`` above, and for the same reason:
    # ``None`` means no source has stated anything, ``False`` is a statement
    # that the model takes no audio. The asymmetry is deliberate — a wrong
    # ``True`` sends audio to a model that refuses it mid-turn, while a wrong
    # ``False`` degrades to the STT chain, the safe direction — so nothing may
    # promote silence to either value.
    supports_audio_input: Optional[bool] = None
    # Unknown differs from a provider's explicit denial; the spec builder must
    # not manufacture tool/reasoning support after a live listing denies it.
    supports_tools: Optional[bool] = None
    bedrock_metadata: dict[str, Any] | None = None
    reasoning: Optional[bool] = None
    reasoning_default_effort: Optional[str] = None
    supports_prompt_cache: bool = False
    supports_responses_api: bool = False
    cache_writes_price: Optional[float] = None
    cache_reads_price: Optional[float] = None
    # Tiered long-context pricing (e.g. Google/Vertex >200k prompt-token tier,
    # where the entire request bills at higher rates once total input exceeds
    # ``long_context_threshold``). ``None`` means flat pricing across the window.
    long_context_threshold: Optional[int] = None
    long_context_input_price: Optional[float] = None
    long_context_output_price: Optional[float] = None
    long_context_cache_reads_price: Optional[float] = None
    long_context_cache_writes_price: Optional[float] = None
    time_of_use: str | None = Field(
        default=None,
        description=(
            "Name of the time-of-use tariff schedule (see model/tariff.py) whose "
            "peak/off-peak ratio this row's prices are quoted at. None means the "
            "row's prices do not vary by time of day. Peak rates are stored in the "
            "price fields; the schedule supplies the off-peak scale."
        ),
    )
    description: str = Field(..., description="Description of the model")
    id: str = Field(..., description="Unique identifier for the model")
    name: str = Field(..., description="Display name for the model")
    # Route-local provenance, never filled from a different provider's limits.
    # Existing context_window remains the active budget for legacy consumers.
    default_context_window: int | None = None
    max_context_window: int | None = None
    limits_from_listing: bool = Field(
        default=False,
        description=(
            "This row's context_window/max_tokens were TRANSCRIBED from the provider's "
            "own live listing on a date, rather than being independent knowledge. A live "
            "listing therefore supersedes them and resolution should go and ask."
        ),
    )
    recommended: bool = Field(
        default=False,
        description=(
            "Whether the model is recommended for use in Local Operator. "
            "This is determined based on community usage and feedback."
        ),
    )

    @field_validator("input_price", "output_price")
    def price_must_be_non_negative(cls, value: float) -> float:
        """Validates that the price is non-negative."""
        if value < 0:
            raise ValueError("Price must be non-negative.")
        return value


def _hosting_qualified_bare_id(hosting: str, model: str) -> Optional[str]:
    """``model`` with a single leading ``<hosting>/`` removed, or ``None``.

    ONLY the hosting the caller NAMED is stripped, and that is the whole safety
    argument. Under ``hosting="openrouter"`` an id like
    ``deepseek/deepseek-v4.1-flash`` IS the API's own model id — an aggregator
    namespaces what it routes — so its prefix does not match the hosting and
    nothing is rewritten. A rule that stripped any ``vendor/`` prefix would
    answer for a DIFFERENT provider's model, silently enough to look like a
    working resolve: ``deepseek/deepseek-flash`` under ``openrouter`` would come
    back wearing DeepSeek's direct-route window and prices.

    Local runtimes are excluded outright. Their ids are the SERVER'S own names
    rather than a namespace — Ollama and LM Studio both serve owner-prefixed
    HuggingFace names — so a leading segment there is part of the model and
    stripping it would send a different model name to the endpoint.

    Aggregators are excluded for the same reason, and they are the case that
    proves the prefix rule cannot be trusted on its own: OpenRouter PUBLISHES
    real ids that begin with its own name — ``openrouter/auto``,
    ``openrouter/auto-beta``, ``openrouter/fusion``, ``openrouter/pareto-code``,
    ``openrouter/free``, ``openrouter/bodybuilder`` (its public catalogue; there
    is no bare ``auto``/``free``) — so for an aggregator the leading segment is a
    namespace the ROUTE owns, not a provider prefix. Stripping it rewrote
    ``openrouter/auto`` to ``auto`` and put a name no provider serves into the
    request body, turning a working model into a first-turn failure.

    The trailing id must be non-empty: a bare ``"deepseek/"`` is a malformed id,
    not a qualified one, and it must fall through to the unknown sentinel rather
    than resolving to something by accident.
    """
    # Function-local, like every other `providers.registry` import in this layer:
    # that module reaches back into this one for `SupportedHostingProviders`, and
    # a module-level import here would become a cycle the moment it stops being
    # lazy.
    from local_operator.providers.registry import AGGREGATOR_PROVIDERS

    if hosting in LOCAL_PROVIDER_IDS or hosting in AGGREGATOR_PROVIDERS:
        return None
    prefix = f"{hosting}/"
    if model.startswith(prefix) and len(model) > len(prefix):
        return model[len(prefix) :]
    return None


def get_model_info(hosting: str, model: str) -> ModelInfo:
    """
    Retrieves the model information based on the hosting provider and model name.

    This function checks a series of known hosting providers and their associated
    models to return a `ModelInfo` object containing relevant details such as
    pricing, context window, and image support. If the hosting provider is not
    supported, a ValueError is raised. If the model is not found for a supported
    hosting provider, a default `unknown_model_info` is returned.

    A provider-QUALIFIED id (``deepseek/deepseek-flash`` under
    ``hosting="deepseek"``) resolves to the SAME row as its bare id, because one
    string is the ``provider/model`` spelling of a model NAME and the routes that
    carry it — a user-supplied ``model_name``, ``--model``, a fallback-chain hop,
    a session's own saved selection — hand it straight to this lookup. Before the
    retry below it missed exactly, fell to :data:`unknown_model_info`, and was
    normalised by ``configure.build_model_spec`` into the 128k unknown default: a
    1M-context model resuming as 128k, which is not a cosmetic mis-report but a
    compaction threshold eight times too small (and ``max_output_tokens`` dropping
    393216 to 8192). See :func:`_hosting_qualified_bare_id` for why the retry is
    keyed on the caller's OWN hosting, which is what keeps an aggregator's real
    vendor-namespaced ids untouched.

    Order: the exact spelling first, then ONE retry with a leading ``<hosting>/``
    removed, then the exact spelling's own answer. The retry is gated on the
    DISPATCH CHAIN'S OWN ANSWER — it runs only where the exact spelling returned
    the unknown sentinel (or, on the ``openai`` branch, raised its ``KeyError``)
    — deliberately rather than on a second table of hostings. A table is a second
    source of truth that can omit a spelling the chain answers for: it already
    did, for ``alibaba-token-plan-oauth``, whose rows live under the canonical
    ``alibaba-token-plan`` id and which both the chain and ``static_models``
    answer for under either spelling. Gating on the answer keeps the two in step
    by construction, and it preserves every resolution that succeeds today for
    free: the aggregators and local runtimes never return the sentinel (they
    answer every id with a placeholder by design), so their answers are returned
    unchanged.

    Args:
        hosting (str): The hosting provider name (e.g., "openai", "google").
        model (str): The model name (e.g., "gpt-3.5-turbo", "gemini-1.0-pro").

    Returns:
        ModelInfo: The model information for the specified hosting and model.
                   Returns `unknown_model_info` if the model is not found for a
                   supported hosting provider.

    Raises:
        ValueError: If the hosting provider is unsupported.
    """
    bare_id = _hosting_qualified_bare_id(hosting, model)
    info = _dispatch_or_none(hosting, model)
    if info is None or info is unknown_model_info:
        # No row for this spelling — the two shapes a miss arrives in. Retry
        # ONCE with the leading `<hosting>/` removed when there is one, and only
        # a RETRY THAT ANSWERS replaces the result: a retry that also comes back
        # unknown leaves the exact spelling's own answer standing, so the honest
        # sentinel is never traded for a different unknown.
        if bare_id is not None:
            retried = _dispatch_or_none(hosting, bare_id)
            if retried is not None:
                return retried
    if info is not None:
        return info
    # The `openai` branch indexes its map directly, so an unshipped id arrives as
    # a KeyError; `configure._registry_fallback` catches it today. Re-raised
    # rather than converted into an answer, so a bare unshipped openai id keeps
    # failing exactly as it did.
    raise KeyError(model)


def _dispatch_or_none(hosting: str, model: str) -> Optional[ModelInfo]:
    """The dispatch chain's answer, with the ``openai`` branch's miss as ``None``.

    One place that knows a miss can arrive in two shapes, so the retry above and
    the re-raise below cannot disagree about which one they are looking at.
    """
    try:
        return _dispatch_model_info(hosting, model)
    except KeyError:
        return None


def _dispatch_model_info(hosting: str, model: str) -> ModelInfo:
    """The per-provider lookup chain behind :func:`get_model_info`.

    Split out so the qualified-id retry can ask the same question twice without
    a second copy of the chain; it answers for one exact spelling only, and every
    branch behaves exactly as it did when it was :func:`get_model_info`'s whole
    body. ``openai`` is the one branch that indexes its map directly, so an
    unshipped id still arrives as a ``KeyError`` — ``configure._registry_fallback``
    catches that today, and :func:`get_model_info` re-raises it rather than
    turning it into an answer.
    """
    model_info = unknown_model_info

    if hosting == "radient":
        # The router is a KNOWN endpoint and gets its own row; every other id
        # an aggregator serves is genuinely undescribed and keeps the template's
        # unknown sentinels. See `aggregator_router_model_info` for why the two
        # cannot share one row.
        if model in AGGREGATOR_ROUTER_MODEL_IDS:
            return aggregator_router_model_info
        return radient_default_model_info
    elif hosting == "anthropic":
        if model in anthropic_models:
            model_info = anthropic_models[model]
    elif hosting == "bedrock":
        if model in bedrock_models:
            model_info = bedrock_models[model]
    elif hosting in LOCAL_PROVIDER_IDS:
        return ollama_default_model_info.model_copy(
            update={"id": hosting, "name": LOCAL_PRESETS[hosting][0]}
        )
    elif hosting == "meta-muse":
        if model in meta_muse_models:
            return meta_muse_models[model]
    elif hosting == "meta":
        if model in meta_model_api_models:
            return meta_model_api_models[model]
    elif hosting == "deepseek":
        if model in deepseek_models:
            return deepseek_models[model]
    elif hosting == "together":
        if model in together_models:
            return together_models[model]
        lowered_model = model.casefold()
        for candidate_id, candidate_info in together_models.items():
            if candidate_id.casefold() == lowered_model:
                return candidate_info
    elif hosting == "google-ai-ultra":
        return google_ai_ultra_models.get(model, unknown_model_info)
    elif hosting == "google":
        if model in google_models:
            return google_models[model]
    elif hosting == "google-vertex":
        vertex_models = _STATIC_MODEL_MAPS["google-vertex"]
        if model in vertex_models:
            return vertex_models[model]
    elif hosting == "openai":
        return openai_models[model]
    elif hosting == "openrouter":
        if model in AGGREGATOR_ROUTER_MODEL_IDS:
            return aggregator_router_model_info
        return openrouter_default_model_info
    elif hosting == "alibaba":
        if model in qwen_models:
            return qwen_models[model]
    elif hosting in ("alibaba-token-plan", "alibaba-token-plan-oauth"):
        # Both login flavours serve the same catalogue; `store_credentials_as`
        # already aliases the oauth id to `alibaba-token-plan` on the discovery
        # path, but this chain is reachable directly (build_model_spec on a
        # session config), so it must answer for both spellings itself.
        if model in qwencloud_token_plan_models:
            return qwencloud_token_plan_models[model]
    elif hosting == "kimi":
        if model in kimi_models:
            return kimi_models[model]
    elif hosting == "mistral":
        if model in mistral_models:
            return mistral_models[model]
    elif hosting == "xai":
        if model in xai_models:
            return xai_models[model]
    elif hosting == "zai":
        if model in glm_models:
            return glm_models[model]
    else:
        raise ValueError(f"Unsupported hosting provider: {hosting}")

    return model_info


def static_models(hosting: str) -> Dict[str, "ModelInfo"]:
    """Every model this module knows for ``hosting``, keyed by model id.

    :func:`get_model_info` answers "describe THIS model" and cannot answer "what
    models exist", because its dispatch is a chain of `if hosting ==` branches
    with the maps closed inside it. Live discovery needs the second question: it
    merges a provider's API listing over what we shipped, and the shipped side has
    to be enumerable for that merge to have a left-hand side.

    Returns a COPY, so a caller that annotates rows in place — which a merge does
    by construction — cannot mutate the process-wide catalogue.

    Aggregators (openrouter, radient) and local runtimes (ollama) return ``{}``
    rather than their one placeholder entry. Their placeholder describes the
    ROUTER, not a model: offering `openrouter/openrouter` as a choice would be
    offering a model that does not exist, and for exactly those providers the live
    listing is authoritative anyway.
    """
    return dict(_STATIC_MODEL_MAPS.get(hosting, {}))


unknown_model_info: ModelInfo = ModelInfo(
    id="unknown",
    name="Unknown",
    max_tokens=-1,
    context_window=-1,
    # ``None``, NOT ``False``: this row answers "nothing has described this model",
    # and in the registry's three-state scheme (``ModelInfo.supports_images``)
    # ``False`` is a POSITIVE DENIAL that ``build_model_spec`` must honour, so a
    # template that says it turns every undescribed id into a text-only model.
    # Measured: an OSWorld session on ``openrouter/deepseek/deepseek-v4.1-flash-1017``
    # (a vision model) started before the OpenRouter listing was cached; every
    # leg was silent, resolution fell to this template, and the session stripped
    # every screenshot and announced ``tui.notices.image_unsupported``. Only a
    # source that SPEAKS may deny (a listing whose modalities omit ``image``,
    # a shipped row); silence leaves ``build_model_spec``'s default standing.
    supports_images=None,
    supports_prompt_cache=False,
    input_price=0.0,
    output_price=0.0,
    description="Unknown model with default settings",
    recommended=False,
)
"""
Default ModelInfo when model is unknown.

This ModelInfo is returned by `get_model_info` when a specific model
is not found within a supported hosting provider's catalog. It provides
a fallback with negative max_tokens and context_window to indicate
the absence of specific model details.
"""

anthropic_models: Dict[str, ModelInfo] = {
    # Numbers below are the provider's OWN, read from
    # `GET https://api.anthropic.com/v1/models?limit=50` on 2026-08-07: every entry
    # carries `max_input_tokens`, `max_tokens` and a `capabilities` object. They are
    # transcribed rather than inferred, because the whole point of these rows is to
    # be right when the listing cannot be reached — the shipped 200k family floor is
    # what made a 1M-context Opus 5 session compact at 160k and report `1.8%/200k`.
    #
    # Prices are Anthropic's OWN, transcribed from the "Model pricing" table at
    # https://platform.claude.com/docs/en/about-claude/pricing read 2026-08-10, in
    # this registry's unit of dollars per MILLION tokens. `/v1/models` quotes no
    # prices at all, which is why they arrived here as 0.0 placeholders and stayed
    # that way: 0.0 is this registry's "unknown", so the status band rendered
    # "cost unavailable" for the entire current generation while the older
    # OpenRouter-priced rows costed fine. Add a price here only from that page.
    #
    # `cache_writes_price` is the FIVE-MINUTE write (1.25x base input), not the
    # 1h write (2x): the Anthropic client sends `cache_control: {"type":
    # "ephemeral"}` with no `ttl` (clients.py:426/755), which is the 5m cache.
    # `cache_reads_price` is the cache hit at 0.1x base input.
    #
    # `supports_prompt_cache=True` is a family property (every Claude from 3 on
    # accepts `cache_control`) rather than a listing field; `supports_images` IS a
    # listing field (`capabilities.image_input.supported`) and is True for all ten.
    #
    # Claude Opus 5.5 -- the suggested default for Anthropic (`model.defaults`).
    # Id, 1M window and 128k output from the models overview table at
    # https://platform.claude.com/docs/en/about-claude/models/overview (read
    # 2026-09-24; also served by the live `/v1/models` listing under a Claude
    # Pro/Max OAuth grant the same day). Prices from the pricing page above, read
    # the same day: $4 in / $5 5m write / $0.20 cache hit / $20 out. The cache hit
    # is 0.05x base input, NOT the family's usual 0.1x (the page's footnote 2),
    # so it is transcribed rather than derived.
    "claude-opus-5-5": ModelInfo(
        id="claude-opus-5-5",
        name="Claude Opus 5.5",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=4.0,  # $4 / MTok
        output_price=20.0,  # $20 / MTok
        cache_writes_price=5.0,  # $5 / MTok (5m write)
        cache_reads_price=0.20,  # $0.20 / MTok (0.05x input)
        description=(
            "Anthropic's Claude Opus 5.5: the recommended starting model, with a "
            "1M-token context window and 128k of output."
        ),
        recommended=True,
    ),
    # Claude Sonnet 5.5 -- the balanced tier of the 5 generation, superseding
    # Sonnet 5 as that tier (Sonnet 5 remains served and stays listed below).
    # Id, name, 1M window and 128k output from the models overview table at
    # https://platform.claude.com/docs/en/about-claude/models/overview (read
    # 2026-09-29; also served by the live `/v1/models` listing under a Claude
    # Pro/Max OAuth grant the same day). Prices from the pricing page above,
    # read the same day: $2 in / $2.50 5m write / $0.20 cache hit / $10 out.
    # The cache hit is the standard 0.1x base input; the 0.025x/0.05x footnotes
    # belong to Fable 5.1/Mythos 5.1 and Opus 5.5, not here.
    "claude-sonnet-5-5": ModelInfo(
        id="claude-sonnet-5-5",
        name="Claude Sonnet 5.5",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=2.0,  # $2 / MTok
        output_price=10.0,  # $10 / MTok
        cache_writes_price=2.50,  # $2.50 / MTok (5m write)
        cache_reads_price=0.20,  # $0.20 / MTok
        description=(
            "Claude Sonnet 5.5: the balanced tier of the 5.5 generation and "
            "Anthropic's best combination of speed and intelligence, with a "
            "1M-token context window and 128k of output."
        ),
        recommended=False,
    ),
    # Claude Haiku 5.5 -- the fast tier of the 5.5 generation. Added so its
    # Bedrock rows (derived from this one through BEDROCK_ANTHROPIC_MODEL_IDS)
    # carry a price: without a first-party twin `ca./global.anthropic.
    # claude-haiku-5-5` resolved through the family fallback, which zeroes the
    # price of a newer generation, and every turn reported a null cost.
    #
    # Id, 1M window and 128k output from the models overview table at
    # https://platform.claude.com/docs/en/about-claude/models/overview (read
    # 2026-11-20). Prices from the "Model pricing" table at
    # https://platform.claude.com/docs/en/about-claude/pricing read the same
    # day. Unlike every other current Claude, Haiku 5.5 is TIERED by prompt
    # length: a request whose prompt (input + cache reads + cache writes) is
    # over 100,000 tokens bills the whole request at the higher row --
    #   <=100k: $0.10 in / $0.125 5m write / $0.20 1h write / $0.01 hit / $0.50 out
    #   >100k:  $0.50 in / $0.625 5m write / $1.00 1h write / $0.05 hit / $2.50 out
    # which is exactly the `long_context_*` contract (`_cost_for_usage` compares
    # the full prompt for Anthropic's disjoint cache buckets). The cache hit is
    # the standard 0.1x and both 1h writes are 2x input, so the cost path's 1h
    # surcharge (2x the tier's input) needs no per-model price.
    # Cross-checked against the AWS Price List bulk offer
    # https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/us-east-1/index.json
    # (publicationDate 2026-11-19T13:30:17Z, read 2026-11-20): Global SKUs equal
    # every figure above; regional SKUs are 1.10x (0.11/0.1375/0.22/0.011/0.55,
    # long-context 0.55/0.6875/1.10/0.055/2.75) -- BEDROCK_REGIONAL_PRICE_MULTIPLIER.
    "claude-haiku-5-5": ModelInfo(
        id="claude-haiku-5-5",
        name="Claude Haiku 5.5",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=0.10,  # $0.10 / MTok (prompts <= 100k)
        output_price=0.50,  # $0.50 / MTok
        cache_writes_price=0.125,  # $0.125 / MTok (5m write)
        cache_reads_price=0.01,  # $0.01 / MTok (0.1x input)
        long_context_threshold=100_000,
        long_context_input_price=0.50,  # $0.50 / MTok (prompts > 100k)
        long_context_output_price=2.50,  # $2.50 / MTok
        long_context_cache_writes_price=0.625,  # $0.625 / MTok (5m write)
        long_context_cache_reads_price=0.05,  # $0.05 / MTok
        description=(
            "Claude Haiku 5.5: the fastest tier of the 5.5 generation, for "
            "high-volume, latency-sensitive work, with a 1M-token context window "
            "and 128k of output."
        ),
        recommended=False,
    ),
    "claude-opus-5": ModelInfo(
        id="claude-opus-5",
        name="Claude Opus 5",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=5.0,  # $5 / MTok
        output_price=25.0,  # $25 / MTok
        cache_writes_price=6.25,  # $6.25 / MTok (5m write)
        cache_reads_price=0.50,  # $0.50 / MTok
        description=(
            "Anthropic's Claude Opus 5 flagship: 1M-token context window and 128k "
            "of output, with adaptive thinking and effort tiers up to max."
        ),
        recommended=False,
    ),
    "claude-sonnet-5": ModelInfo(
        id="claude-sonnet-5",
        name="Claude Sonnet 5",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        # These are Sonnet 5's STANDARD rates, not a promotion, and they are not
        # dated. The history matters because it is the opposite of what an older
        # comment here claimed: the model launched 2026-06-30 at $2/$10 billed as
        # introductory pricing through 2026-08-31, with a rise to $3/$15/$3.75/$0.30
        # scheduled for 2026-09-01. On 2026-08-10 Anthropic cancelled that rise and
        # made these numbers permanent (launch-post changelog edit of 2026-08-10 on
        # https://www.anthropic.com/news/claude-sonnet-5, and the
        # `claude-sonnet-5-introductory-pricing` note on
        # https://platform.claude.com/docs/en/about-claude/pricing: "The previously
        # scheduled increase to $3/$15 ... will not occur").
        #
        # So do NOT "restore" $3/$15 here on the strength of a stale third-party
        # pricing table — several still carry the cancelled increase. Anything other
        # than these four values over-reports every Sonnet 5 call in the status band
        # and the analytics ledger, which is what `test_sonnet_5_carries_the_standard_price`
        # pins against.
        input_price=2.0,  # $2 / MTok
        output_price=10.0,  # $10 / MTok
        cache_writes_price=2.50,  # $2.50 / MTok (5m write)
        cache_reads_price=0.20,  # $0.20 / MTok
        description=(
            "Claude Sonnet 5: the balanced tier of the 5 generation, with the same "
            "1M-token context window and 128k output as Opus 5."
        ),
        recommended=False,
    ),
    "claude-fable-5": ModelInfo(
        id="claude-fable-5",
        name="Claude Fable 5",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=10.0,  # $10 / MTok
        output_price=50.0,  # $50 / MTok
        cache_writes_price=12.50,  # $12.50 / MTok (5m write)
        cache_reads_price=1.0,  # $1 / MTok
        description="Claude Fable 5: 1M-token context window and 128k of output.",
        recommended=False,
    ),
    "claude-opus-4-8": ModelInfo(
        id="claude-opus-4-8",
        name="Claude Opus 4.8",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=5.0,  # $5 / MTok
        output_price=25.0,  # $25 / MTok
        cache_writes_price=6.25,  # $6.25 / MTok (5m write)
        cache_reads_price=0.50,  # $0.50 / MTok
        description="Claude Opus 4.8: 1M-token context window and 128k of output.",
        recommended=False,
    ),
    "claude-opus-4-7": ModelInfo(
        id="claude-opus-4-7",
        name="Claude Opus 4.7",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=5.0,  # $5 / MTok
        output_price=25.0,  # $25 / MTok
        cache_writes_price=6.25,  # $6.25 / MTok (5m write)
        cache_reads_price=0.50,  # $0.50 / MTok
        description="Claude Opus 4.7: 1M-token context window and 128k of output.",
        recommended=False,
    ),
    "claude-opus-4-6": ModelInfo(
        id="claude-opus-4-6",
        name="Claude Opus 4.6",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=5.0,  # $5 / MTok
        output_price=25.0,  # $25 / MTok
        cache_writes_price=6.25,  # $6.25 / MTok (5m write)
        cache_reads_price=0.50,  # $0.50 / MTok
        description="Claude Opus 4.6: 1M-token context window and 128k of output.",
        recommended=False,
    ),
    "claude-sonnet-4-6": ModelInfo(
        id="claude-sonnet-4-6",
        name="Claude Sonnet 4.6",
        max_tokens=128_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=3.0,  # $3 / MTok
        output_price=15.0,  # $15 / MTok
        cache_writes_price=3.75,  # $3.75 / MTok (5m write)
        cache_reads_price=0.30,  # $0.30 / MTok
        description="Claude Sonnet 4.6: 1M-token context window and 128k of output.",
        recommended=False,
    ),
    # The 4.5 snapshots are the generation where the tiers stopped agreeing on a
    # window: Sonnet 4.5 serves 1M while Opus 4.5 and Haiku 4.5 serve 200k. Nothing
    # may infer one from the other — that inference is the bug this block fixes.
    "claude-opus-4-5-20251101": ModelInfo(
        id="claude-opus-4-5-20251101",
        name="Claude Opus 4.5 (2025-11-01)",
        max_tokens=64_000,
        context_window=200_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=5.0,  # $5 / MTok
        output_price=25.0,  # $25 / MTok
        cache_writes_price=6.25,  # $6.25 / MTok (5m write)
        cache_reads_price=0.50,  # $0.50 / MTok
        description="Claude Opus 4.5: 200k-token context window and 64k of output.",
        recommended=False,
    ),
    "claude-sonnet-4-5-20250929": ModelInfo(
        id="claude-sonnet-4-5-20250929",
        name="Claude Sonnet 4.5 (2025-09-29)",
        max_tokens=64_000,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=3.0,  # $3 / MTok
        output_price=15.0,  # $15 / MTok
        cache_writes_price=3.75,  # $3.75 / MTok (5m write)
        cache_reads_price=0.30,  # $0.30 / MTok
        description="Claude Sonnet 4.5: 1M-token context window and 64k of output.",
        recommended=False,
    ),
    "claude-haiku-4-5-20251001": ModelInfo(
        id="claude-haiku-4-5-20251001",
        name="Claude Haiku 4.5 (2025-10-01)",
        max_tokens=64_000,
        context_window=200_000,
        supports_images=True,
        supports_prompt_cache=True,
        limits_from_listing=True,
        input_price=1.0,  # $1 / MTok
        output_price=5.0,  # $5 / MTok
        cache_writes_price=1.25,  # $1.25 / MTok (5m write)
        cache_reads_price=0.10,  # $0.10 / MTok
        description="Claude Haiku 4.5: 200k-token context window and 64k of output.",
        recommended=False,
    ),
    "claude-opus-4-20250514": ModelInfo(
        id="claude-opus-4-20250514",
        name="Claude Opus 4 (2025-05-14)",
        max_tokens=32_000,
        context_window=200_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=15.0,  # $15 / MTok
        output_price=18.75,  # $18.75 / MTok
        cache_writes_price=30.0,  # $30 / MTok
        cache_reads_price=1.50,  # $1.50 / MTok
        description=(
            "Anthropic's most capable and intelligent model yet. Claude Opus 4 sets new "
            "standards in complex reasoning and advanced coding."
        ),
        recommended=False,
    ),
    "claude-sonnet-4-20250514": ModelInfo(
        id="claude-sonnet-4-20250514",
        name="Claude Sonnet 4 (2025-05-14)",
        max_tokens=64_000,
        context_window=200_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=3.0,
        output_price=15.0,
        cache_writes_price=3.75,
        cache_reads_price=0.30,
        description=(
            "Anthropic's high-performance model with exceptional reasoning and efficiency."
        ),
        recommended=True,
    ),
    "claude-3-7-sonnet-latest": ModelInfo(
        id="claude-3-7-sonnet-latest",
        name="Claude 3.7 Sonnet (Latest)",
        max_tokens=8192,
        context_window=200_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=3.0,
        output_price=15.0,
        cache_writes_price=3.75,
        cache_reads_price=0.30,  # $0.30 / MTok (0.1x base)
        description=(
            "Anthropic's latest and most powerful model for coding and agentic "
            "tasks.  Latest version."
        ),
        recommended=True,
    ),
    "claude-3-7-sonnet-20250219": ModelInfo(
        id="claude-3-7-sonnet-20250219",
        name="Claude 3.7 Sonnet (2025-02-19)",
        max_tokens=8192,
        context_window=200_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=3.0,
        output_price=15.0,
        cache_writes_price=3.75,
        cache_reads_price=0.30,  # $0.30 / MTok (0.1x base)
        description=(
            "Anthropic's latest and most powerful model for coding and agentic "
            "tasks.  Snapshot from February 2025."
        ),
        recommended=True,
    ),
    "claude-3-5-sonnet-20241022": ModelInfo(
        id="claude-3-5-sonnet-20241022",
        name="Claude 3.5 Sonnet",
        max_tokens=8192,
        context_window=200_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=3.0,
        output_price=15.0,
        cache_writes_price=3.75,
        cache_reads_price=0.30,  # $0.30 / MTok (0.1x base)
        description="Anthropic's latest balanced model with excellent performance",
        recommended=True,
    ),
    "claude-3-5-haiku-20241022": ModelInfo(
        id="claude-3-5-haiku-20241022",
        name="Claude 3.5 Haiku (2024-10-22)",
        max_tokens=8192,
        context_window=200_000,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=0.8,
        output_price=4.0,
        cache_writes_price=1.0,
        cache_reads_price=0.08,  # $0.08 / MTok, published per-model
        description="Fast and efficient model for simpler tasks",
        recommended=False,
    ),
    "claude-3-opus-20240229": ModelInfo(
        id="claude-3-opus-20240229",
        name="Claude 3 Opus (2024-02-29)",
        max_tokens=4096,
        context_window=200_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=15.0,
        output_price=75.0,
        cache_writes_price=18.75,
        cache_reads_price=1.5,
        description="Anthropic's most powerful model for complex tasks",
        recommended=False,
    ),
    "claude-3-haiku-20240307": ModelInfo(
        id="claude-3-haiku-20240307",
        name="Claude 3 Haiku (2024-03-07)",
        max_tokens=4096,
        context_window=200_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=0.25,
        output_price=1.25,
        cache_writes_price=0.3,
        cache_reads_price=0.025,  # $0.025 / MTok (0.1x base)
        description="Fast and efficient model for simpler tasks",
        recommended=False,
    ),
}

# TODO: Add fetch for token, context window, image support
ollama_default_model_info: ModelInfo = ModelInfo(
    max_tokens=-1,
    context_window=-1,
    supports_images=False,
    supports_prompt_cache=False,
    input_price=0.0,
    output_price=0.0,
    description="Local model hosting with Ollama",
    id="ollama",
    name="Ollama",
    recommended=False,
)

openrouter_default_model_info: ModelInfo = ModelInfo(
    max_tokens=-1,
    context_window=-1,
    # ``None`` for the same reason as ``unknown_model_info``: an undescribed id
    # is not a text-only one.
    supports_images=None,
    supports_prompt_cache=False,
    input_price=0.0,
    output_price=0.0,
    cache_writes_price=0.0,
    cache_reads_price=0.0,
    description="Access to various AI models from different providers through a single API",
    id="openrouter",
    name="OpenRouter",
    recommended=False,
)

radient_default_model_info: ModelInfo = ModelInfo(
    max_tokens=-1,
    context_window=-1,
    # ``None`` for the same reason as ``unknown_model_info``: an undescribed id
    # is not a text-only one.
    supports_images=None,
    supports_prompt_cache=False,
    input_price=0.0,
    output_price=0.0,
    cache_writes_price=0.0,
    cache_reads_price=0.0,
    description="Access to Radient AI models through their API",
    id="radient",
    name="Radient",
    recommended=False,
)

#: The ROUTER endpoint of an aggregator — `radient/auto`, `openrouter/auto` —
#: as distinct from a model reached THROUGH that aggregator.
#:
#: Deliberately separate from the two templates above, and the distinction is
#: the whole point. Those describe "a model this aggregator serves that we know
#: nothing else about", so their ``-1`` is honest: an arbitrary unlisted model
#: could have any window, and claiming a large one would suppress compaction
#: for a small model — the failure the ``-1`` sentinel exists to prevent. The
#: router is the opposite case. It is ONE known endpoint whose product is
#: dispatching to a frontier model, so these are properties of the ROUTE:
#:
#: * ``context_window``: ``-1`` is normalised by ``configure.build_model_spec``
#:   to ``UNKNOWN_CONTEXT_WINDOW`` (128k), and that number is not inert — the
#:   session derives its compaction threshold from it, so a router that will
#:   happily accept 1M compacted at an eighth of its room, and the picker
#:   advertised ``128k`` for it. 1,048,576 is a window every model these
#:   routers select today actually carries, so it is a conservative floor
#:   rather than an optimistic claim, and a live listing that states its own
#:   number still wins (``discovery._merge_one``).
#: * ``supports_images``: ``False`` is a POSITIVE STATEMENT OF INCAPACITY in
#:   the three-state scheme ``DiscoveredModel.supports_images`` documents, not
#:   an "unknown" — and it was a false one. It made the session strip images
#:   and announce "the current model does not accept images" on a router that
#:   accepts them, which is the user-visible half of this bug.
#:
#: ``max_tokens`` deliberately stays ``-1``. Unlike the window it has no honest
#: router-wide floor: the output cap is the SELECTED model's, it varies by an
#: order of magnitude across the routes, and ``build_model_spec``'s 8,192
#: fallback merely truncates a long answer where a wrong window silently
#: mis-compacts an entire conversation. Stating a number nobody can stand
#: behind is the error these templates exist to avoid.
aggregator_router_model_info: ModelInfo = ModelInfo(
    max_tokens=-1,
    context_window=1_048_576,
    supports_images=True,
    # True, and the asymmetry is the whole argument. The router is a ROUTE, so
    # whether caching applies depends on the model it selects; today every route
    # caches (DeepSeek and Gemini both cache implicitly, and the aggregator
    # keeps the conversation on one host once it has affinity), and a router
    # that resolves to a non-caching model tomorrow pays almost nothing for this
    # in `prompt_cache_key` is a routing hint the provider ignores if it does not
    # cache, and a `cache_control` marker is inert on a provider that does not honour
    # it (see ``clients._message_cache_markers``).
    #
    # A wrong False is not symmetric — it is what made this a defect. Both
    # emissions are gated on this flag, so False sent NO routing key and NO cache
    # marker on the router route, and a long agentic session paid full input
    # price on every turn after the first: the largest avoidable cost in the
    # largest conversations. It also disabled OpenRouter's provider sticky
    # routing for exactly the route least able to predict where it lands, since
    # the fallback (hashing the opening messages) only starts pinning after a hit
    # it may never get.
    #
    # The catalogue cannot supply the answer, and for this provider it does not even
    # get a chance to try: `discovery._merge_one` ORs a listing row against a static
    # registry row, and `discovery._static_rows("radient")` is empty, so the merge for
    # this provider runs with no registry input at all and its rows stay False
    # whatever this flag says. What reads this flag is
    # ``configure.resolve_model_info`` (static registry first) and then
    # ``build_model_spec``, which is the one path the request builder calls — so this
    # row is the only input that can turn caching on for the router route, and a
    # ``False`` here is what withheld the key and the marker.
    supports_prompt_cache=True,
    input_price=0.0,
    output_price=0.0,
    cache_writes_price=0.0,
    cache_reads_price=0.0,
    description="Automatic model selection across the aggregator's catalogue",
    id="auto",
    name="Automatic",
    recommended=False,
)

#: Model ids that ARE the router rather than a model, by aggregator spelling.
#: Mirrors ``discovery._META_ROUTE_IDS``; kept here as well because this module
#: must not import the discovery layer (it is the leaf the registry is built
#: from), and the set is two literals that change only when an aggregator adds
#: a router.
AGGREGATOR_ROUTER_MODEL_IDS = frozenset({"auto", "openrouter/auto"})

anthropic_default_model_info: ModelInfo = ModelInfo(
    max_tokens=64_000,
    context_window=200_000,
    supports_images=True,
    supports_prompt_cache=True,
    # NOT a guess at the model's real numbers: 0 is this registry's "unknown"
    # for a price, and a wrong price is worse than an absent one because the
    # session band renders it as fact. Anthropic's models listing carries no
    # prices at all, so an unshipped id keeps zeros until someone adds a row.
    input_price=0.0,
    output_price=0.0,
    cache_writes_price=0.0,
    cache_reads_price=0.0,
    description="Anthropic Claude model not described by the shipped registry",
    id="anthropic",
    name="Anthropic Claude",
    recommended=False,
)
"""LAST-RESORT floor for a Claude id nothing else can describe.

Reached only after :func:`anthropic_family_model_info` declines, i.e. for an id
whose tier and version cannot be parsed at all (``claude-opus-latest``) or whose
tier has no shipped row. A live ``/v1/models`` answer beats this outright — it
carries ``max_input_tokens`` and ``max_tokens`` per model — so this is the
offline-and-unparseable corner.

Falling through to :data:`unknown_model_info` instead hands the session
128k/8192/no-cache, which is wrong for every Claude generation ever shipped:
prompt caching and images are universal from Claude 3 on, and 200k is the
smallest window any current Claude serves. The direction matters because the two
errors are not symmetric. Under-report and the loss is silent — an under-reported
window throws away room and compacts early, an under-reported ``max_tokens``
TRUNCATES a long answer with no error at all, and ``supports_prompt_cache=False``
drops ``cache_control`` on the most expensive models in the catalogue.
Over-report and the provider answers 400 naming the real limit, which at least
says what happened. 200k is therefore deliberately the floor rather than the 1M
the 5 generation serves: a wrong 1M window puts the compaction threshold
(``min(0.8 * window, 400k)``) at 400k, so a genuinely-200k model would 400 on
every turn past 200k instead of merely compacting sooner than it had to.

``max_tokens`` is the floor among the CURRENT generations (64k) rather than the
all-time floor (Claude 3 Haiku is 4k), because this template is only ever reached
for an id the registry does not have — and every older, smaller-output model is
already in :data:`anthropic_models`, so an unknown id is by construction a newer
one.
"""

#: Alphabetic id segments that are not a model TIER. ``claude`` is the vendor
#: prefix and ``latest`` is an alias suffix (``claude-3-7-sonnet-latest``);
#: reading either as a tier would file an alias under a family of its own and
#: lose the inheritance this parser exists to provide.
_ANTHROPIC_NON_TIER_SEGMENTS = frozenset({"claude", "latest"})

#: A snapshot date is exactly 8 digits (``20251101``). It has to be told apart
#: from a version component or ``claude-opus-4-5-20251101`` parses as version
#: (4, 5, 20251101), which sorts above every real generation and would make each
#: dated snapshot its own family — the opposite of inheriting one.
_ANTHROPIC_DATE_DIGITS = 8


def _anthropic_family(model_id: str) -> Optional[tuple[str, tuple[int, ...]]]:
    """``(tier, version)`` parsed out of a Claude id, or ``None``.

    Anthropic has used two id shapes and both are still served, so the parser
    reads segments by KIND rather than by position: ``claude-opus-4-5-20251101``
    puts the tier before the version and ``claude-3-5-sonnet-20241022`` puts it
    after. Both yield ``("opus", (4, 5))`` and ``("sonnet", (3, 5))``.

    The tier is not matched against a fixed set of names. ``claude-fable-5`` is a
    live tier that no such list would have contained, and a list is wrong in the
    one direction that matters: an unrecognised tier gets no family and falls back
    to the 200k floor, which is exactly the under-reporting being fixed.

    ``None`` means "not a Claude id shaped like a family member" — no tier, or no
    version at all — and the caller must then use the flat template rather than
    guess.
    """
    tier = ""
    version: list[int] = []
    for segment in model_id.strip().casefold().split("-"):
        if segment.isdigit():
            if len(segment) != _ANTHROPIC_DATE_DIGITS:
                version.append(int(segment))
            continue
        if segment and not tier and segment not in _ANTHROPIC_NON_TIER_SEGMENTS:
            tier = segment
    if not tier or not version:
        return None
    return tier, tuple(version)


def model_family(model_id: str) -> str:
    """The vendor's model FAMILY a model-scoped quota cap would name.

    Anthropic scopes some weekly caps to a family (``7 day (Fable)``), and
    the Anthropic usage fetcher keys those caps on a slug of the family's
    display name — for Anthropic ids the slug of this function's return
    value is exactly that key (``fable``), so a quota verdict can say WHICH
    family it bound on and a credential block can be scoped to that family
    instead of taking the whole account out of rotation for a model that
    never draws on the spent window. Other providers' tier rows key on
    vendor display names that need not parse out of the model id (xAI's
    ``Grok 4``), which is why block READS match by "slug in model id" (the
    usage layer's own gating rule) rather than through this function.

    Empty means "no family parseable from the id" — the caller then has no
    family dimension to scope anything by, and account-wide treatment is the
    honest default. ``_anthropic_family`` already reads tiers by KIND rather
    than by a fixed list, so a new family (as ``fable`` once was) parses
    without touching this function.
    """
    parsed = _anthropic_family(model_id)
    return parsed[0] if parsed is not None else ""


def anthropic_family_model_info(model_id: str) -> Optional[ModelInfo]:
    """The best shipped description for an Anthropic id :data:`anthropic_models` lacks.

    Exists because the flat template is a FAMILY-BLIND answer, and Anthropic's
    families no longer share a window: Opus 5 and Sonnet 5 serve 1M while Opus 4.5
    serves 200k. A user on ``claude-opus-5-20260112`` — a dated snapshot of a model
    whose undated id is right here in the registry — was handed the 200k floor and
    a compaction threshold of 160k on a model with 1M of room, which is the report
    this function answers.

    Two ways to match, in order:

    1. **Same tier and same version** — the same model under another spelling
       (``claude-opus-5`` vs a dated snapshot of it, or an undated alias of a
       snapshot we ship). Everything transfers, prices included, because it is not
       a different model. The newest id wins when several snapshots share a
       version; ids are date-suffixed, so lexical order is chronological.
    2. **Same tier, NEWER version than anything shipped** — a generation released
       after this registry was last edited. Limits and capabilities are inherited
       from the newest shipped row of that tier because context windows have only
       ever grown within a tier, but prices are dropped to the "unknown" zero:
       a new generation is exactly where a price changes, and the status band
       renders a price as fact.

    An OLDER unshipped version returns ``None`` rather than inheriting downward.
    Monotonicity is the only reason the newer case is safe, and it does not run
    backwards: a 200k-era id must not be handed a 1M window, because that puts the
    compaction threshold beyond the model's real limit and 400s every turn.

    Returns a deep copy, so a caller that writes to the result (sessions do) cannot
    rewrite the process-wide registry.
    """
    wanted = _anthropic_family(model_id)
    if wanted is None:
        return None
    tier, version = wanted

    family: list[tuple[tuple[int, ...], str, ModelInfo]] = []
    for row_id, row in anthropic_models.items():
        parsed = _anthropic_family(row_id)
        if parsed is not None and parsed[0] == tier:
            family.append((parsed[1], row_id, row))
    if not family:
        return None

    same_version = [entry for entry in family if entry[0] == version]
    if same_version:
        row = max(same_version, key=lambda entry: entry[1])[2]
        return row.model_copy(deep=True, update={"id": model_id})

    newest_version, _, newest = max(family, key=lambda entry: (entry[0], entry[1]))
    if version < newest_version:
        return None
    return newest.model_copy(
        deep=True,
        update={
            "id": model_id,
            # NOT the older row's name: this is a different model, and labelling a
            # `claude-opus-6` session "Claude Opus 5" in the status band would be a
            # lie about which model is answering.
            "name": model_id,
            "input_price": 0.0,
            "output_price": 0.0,
            "cache_writes_price": None,
            "cache_reads_price": None,
            "description": (
                "Claude model not described by the shipped registry; limits "
                f"inherited from {newest.id}"
            ),
            "recommended": False,
        },
    )


# ---------------------------------------------------------------------------
# Amazon Bedrock (Claude via InvokeModelWithResponseStream)
# ---------------------------------------------------------------------------
#
# Bedrock serves the SAME Claude models as the first-party API under its own
# ids, so its rows are DERIVED from `anthropic_models` (windows, max output,
# images, cache support) through this explicit, transcribed map rather than by
# string surgery — Bedrock's suffixes (`-v1`, `-20251001-v1:0`) are irregular.
# Ids transcribed from the "Supported models" table of
# https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
# (read 2026-11-18, design §2.4).
BEDROCK_ANTHROPIC_MODEL_IDS: Dict[str, str] = {
    "claude-opus-5-5": "anthropic.claude-opus-5-5",
    "claude-sonnet-5-5": "anthropic.claude-sonnet-5-5",
    # Same table, same read ("5 minutes, 1 hour" TTL); moved here from
    # BEDROCK_1H_CACHE_EXTRA_ANTHROPIC_IDS once it gained a first-party row.
    "claude-haiku-5-5": "anthropic.claude-haiku-5-5",
    "claude-opus-5": "anthropic.claude-opus-5",
    "claude-sonnet-5": "anthropic.claude-sonnet-5",
    "claude-fable-5": "anthropic.claude-fable-5",
    "claude-opus-4-8": "anthropic.claude-opus-4-8",
    "claude-opus-4-7": "anthropic.claude-opus-4-7",
    "claude-opus-4-6": "anthropic.claude-opus-4-6-v1",
    "claude-sonnet-4-6": "anthropic.claude-sonnet-4-6",
    "claude-opus-4-5-20251101": "anthropic.claude-opus-4-5-20251101-v1:0",
    "claude-haiku-4-5-20251001": "anthropic.claude-haiku-4-5-20251001-v1:0",
}

#: Cross-Region inference profile prefixes a row is emitted for, plus the bare
#: in-Region id (""). Which of these a given account can call depends on its
#: SOURCE Region; discovery (``ListInferenceProfiles``) is the authority, these
#: static rows only describe limits and prices once an id is chosen.
BEDROCK_PROFILE_PREFIXES: tuple[str, ...] = ("global", "us", "eu", "apac", "jp", "au", "")

#: Price multiplier by prefix. Global cross-Region inference is billed at the
#: first-party Anthropic rate; geographic profiles and in-Region ids at 1.10x.
#: Verified against the AWS Price List API
#: (`offers/v1.0/aws/AmazonBedrockFoundationModels/current/us-east-1/index.json`,
#: publicationDate 2026-11-09, read 2026-11-18) for the three demo models, per
#: MTok, global vs regional: Opus 5.5 in 4.00/4.40 out 20/22 5m-write 5.00/5.50
#: read 0.20/0.22; Sonnet 5.5 in 2.00/2.20 out 10/11 write 2.50/2.75 read
#: 0.10/0.11; Haiku 4.5 in 1.00/1.10 out 5.00/5.50 write 1.25/1.375 read
#: 0.10/0.11. The 1h write is 2x base input on both tiers, same as first party.
BEDROCK_GLOBAL_PRICE_MULTIPLIER = 1.0
BEDROCK_REGIONAL_PRICE_MULTIPLIER = 1.10

#: Per-model GLOBAL-tier overrides where Bedrock's price differs from the
#: first-party row. Sonnet 5.5's cache read on Bedrock is 0.10/MTok (AWS cut it
#: 50% on 2026-10-07; same Price List read as above), not the 0.20 the
#: first-party row carries. Transcribed, never derived.
_BEDROCK_GLOBAL_PRICE_OVERRIDES: Dict[str, Dict[str, float]] = {
    "claude-sonnet-5-5": {"cache_reads_price": 0.10},
}

#: Per-model OpenRouter price overrides where OpenRouter's live tariff differs
#: from the first-party vendor row inherited by ``_registry_fallback``. Live
#: OpenRouter wire receipts confirm ``anthropic/claude-sonnet-5.5`` bills cache
#: reads at $0.10/MTok (25x write/read, ratio 0.04, matching Bedrock global),
#: while first-party Anthropic keeps $0.20/MTok in ``anthropic_models``.
_OPENROUTER_PRICE_OVERRIDES: Dict[str, Dict[str, float]] = {
    "anthropic/claude-sonnet-5.5": {"cache_reads_price": 0.10},
    "anthropic/claude-sonnet-5-5": {"cache_reads_price": 0.10},
}

_BEDROCK_PREFIX_RE = re.compile(r"^(?:(?:global|us|eu|apac|jp|au|us-gov|ca)\.)?anthropic\.")
_BEDROCK_VERSION_SUFFIX_RE = re.compile(r"-v\d+(?::\d+)?$")


def _bedrock_route_id(model_id: str) -> str:
    # Only syntactically recognised Bedrock resources may project to a route;
    # an ARN containing a Claude substring elsewhere is not a Claude selector.
    if model_id.startswith("arn:"):
        parts = model_id.split(":", 5)
        if len(parts) == 6 and parts[2] == "bedrock":
            kind, _, resource = parts[5].partition("/")
            if kind in {"foundation-model", "inference-profile"}:
                return resource
    return model_id


def _bedrock_price_multiplier(model_id: str) -> float:
    model_id = _bedrock_route_id(model_id)
    return (
        BEDROCK_GLOBAL_PRICE_MULTIPLIER
        if model_id.startswith("global.")
        else BEDROCK_REGIONAL_PRICE_MULTIPLIER
    )


#: Route label each profile prefix appends to the first-party name, following
#: the registry's existing convention for a model served by more than one route
#: (``Qwen3.8 Max (Model Studio)``, ``GLM-5.2 (Token Plan)``): the base name
#: plus a parenthesised route qualifier.
#:
#: WHY a distinct name per row: ``model/naming.py`` builds its honesty index
#: from every shipped row and refuses any name two selectors answer to. Copying
#: the first-party ``Claude Opus 5`` onto seven Bedrock rows made that name
#: ambiguous, so ``anthropic/claude-opus-5`` fell back to its raw selector on the
#: status band, the pinned-fallback notice and the model picker (which also
#: showed indistinguishable duplicate rows). The prefix is part of the label
#: because price (global 1.0x vs regional 1.10x) and data residency differ per
#: profile, so two Bedrock rows must not read alike either. Global is the
#: suggested default (``model.defaults``), hence the plain ``(Bedrock)``.
_BEDROCK_ROUTE_LABELS: Dict[str, str] = {
    "global": "Bedrock",
    "us": "Bedrock US",
    "eu": "Bedrock EU",
    "apac": "Bedrock APAC",
    "jp": "Bedrock JP",
    "au": "Bedrock AU",
    "us-gov": "Bedrock US GovCloud",
    "ca": "Bedrock CA",
}


def _bedrock_display_name(name: str, model_id: str) -> str:
    """``Claude Opus 5`` + ``eu.anthropic.claude-opus-5`` -> ``Claude Opus 5 (Bedrock EU)``.

    A bare in-Region id (no profile prefix) is labelled ``Bedrock in-Region``.
    """
    prefix, _, rest = _bedrock_route_id(model_id).partition(".")
    label = _BEDROCK_ROUTE_LABELS.get(prefix) if rest.startswith("anthropic.") else None
    return f"{name} ({label or 'Bedrock in-Region'})"


def _bedrock_priced(row: ModelInfo, model_id: str, overrides: Dict[str, float]) -> ModelInfo:
    factor = _bedrock_price_multiplier(model_id)

    def scaled(value: Optional[float]) -> Optional[float]:
        # 0.0 / None mean "unknown" in this registry and must stay unknown.
        if not value:
            return value
        return round(value * factor, 6)

    base = row.model_copy(update=overrides) if overrides else row
    return base.model_copy(
        deep=True,
        update={
            "id": model_id,
            "name": _bedrock_display_name(base.name, model_id),
            "input_price": scaled(base.input_price) or 0.0,
            "output_price": scaled(base.output_price) or 0.0,
            "cache_writes_price": scaled(base.cache_writes_price),
            "cache_reads_price": scaled(base.cache_reads_price),
            # The tiered rows scale too: AWS bills a regional long-context
            # request at 1.10x its global long-context price (Haiku 5.5's
            # SKUs, see its first-party row), so copying them unscaled would
            # under-bill every >100k regional request.
            "long_context_input_price": scaled(base.long_context_input_price),
            "long_context_output_price": scaled(base.long_context_output_price),
            "long_context_cache_writes_price": scaled(base.long_context_cache_writes_price),
            "long_context_cache_reads_price": scaled(base.long_context_cache_reads_price),
        },
    )


def _build_bedrock_models() -> Dict[str, ModelInfo]:
    rows: Dict[str, ModelInfo] = {}
    for anthropic_id, base_id in BEDROCK_ANTHROPIC_MODEL_IDS.items():
        row = anthropic_models[anthropic_id]
        overrides = _BEDROCK_GLOBAL_PRICE_OVERRIDES.get(anthropic_id, {})
        for prefix in BEDROCK_PROFILE_PREFIXES:
            model_id = f"{prefix}.{base_id}" if prefix else base_id
            rows[model_id] = _bedrock_priced(row, model_id, overrides)
    # AWS model cards, 2026-11-19; sources and capability constraints live in
    # bedrock.models. Static fallback is not proof of account/region access.
    # No verified exact regional tariff: the registry's zero sentinel is
    # UNKNOWN (the picker must not mark it free). Negative rates would be truthy.
    from local_operator.providers.bedrock.models import CAPABILITIES

    for model_id, caps in CAPABILITIES.items():
        rows[model_id] = ModelInfo(
            id=model_id,
            name=model_id,
            description="Amazon Bedrock Converse",
            input_price=0.0,
            output_price=0.0,
            context_window=caps.context_window,
            max_tokens=caps.max_output,
            supports_images=caps.images,
            supports_tools=caps.tools,
            supports_prompt_cache=bool(caps.cache_locations),
            reasoning=(caps.reasoning_config is not None or model_id == "deepseek.r1-v1:0"),
            recommended=False,
        )
    return rows


bedrock_models: Dict[str, ModelInfo] = _build_bedrock_models()


def bedrock_anthropic_id(model_id: str) -> Optional[str]:
    """The first-party Anthropic id a Bedrock id names (``None`` if not Claude).

    ``us.anthropic.claude-haiku-4-5-20251001-v1:0`` -> ``claude-haiku-4-5-20251001``.
    """
    route_id = _bedrock_route_id(model_id)
    stripped = _BEDROCK_PREFIX_RE.sub("", route_id, count=1)
    if stripped == route_id or not stripped.startswith("claude-"):
        return None
    return _BEDROCK_VERSION_SUFFIX_RE.sub("", stripped)


#: Bedrock Claude bases the AWS prompt-caching "Supported models" table lists
#: with "5 minutes, 1 hour" TTL but which have NO first-party row in
#: ``anthropic_models`` — so they cannot join ``BEDROCK_ANTHROPIC_MODEL_IDS``
#: (every entry there derives a priced static row from its first-party twin).
#: Without this set a discovered ``us.anthropic.claude-fable-5-2`` fell back to
#: the 5m cache: a long agent session whose turns are >5 min apart re-wrote its
#: whole prefix instead of reading it. Transcribed from
#: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
#: (read 2026-11-19); ONLY ids that table lists with the 1h TTL, because a
#: ``ttl`` on a 5m-only model is a ``ValidationException`` (design risk 10).
BEDROCK_1H_CACHE_EXTRA_ANTHROPIC_IDS: frozenset[str] = frozenset(
    {
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-mythos-5-2",
        "claude-mythos-5-1",
        "claude-mythos-5",
    }
)


def bedrock_supports_1h_cache(model_id: str) -> bool:
    """Whether a ``ttl: "1h"`` cache marker is safe to send for ``model_id``.

    True for ids whose base is in the static catalogue (each has a 1h
    cache-write SKU in the AWS Price List, 2026-11-18) or in
    :data:`BEDROCK_1H_CACHE_EXTRA_ANTHROPIC_IDS` (AWS-documented 1h, no static
    row). Unknown ids stay on the 5m cache because Bedrock answers
    ``ValidationException`` to a ``ttl`` on a 5m-only model (design risk 10).
    """
    anthropic_id = bedrock_anthropic_id(model_id)
    return anthropic_id is not None and (
        anthropic_id in BEDROCK_ANTHROPIC_MODEL_IDS
        or anthropic_id in BEDROCK_1H_CACHE_EXTRA_ANTHROPIC_IDS
    )


def bedrock_family_model_info(model_id: str) -> Optional[ModelInfo]:
    """Describe a discovered Bedrock Claude id the static rows lack.

    Strips the profile prefix and version suffix, asks
    :func:`anthropic_family_model_info`, and re-prices for the prefix (a newer
    unshipped generation keeps its "unknown" zero price there already).
    """
    from local_operator.providers.bedrock.models import (
        capabilities_for,
        foundation_identity,
    )

    identity = foundation_identity(model_id)
    known = bedrock_models.get(identity or "")
    if known is not None and capabilities_for(model_id).protocol != "anthropic":
        return known.model_copy(deep=True, update={"id": model_id})
    anthropic_id = bedrock_anthropic_id(model_id)
    if anthropic_id is None:
        return None
    if anthropic_id in anthropic_models:
        row: Optional[ModelInfo] = anthropic_models[anthropic_id]
    else:
        row = anthropic_family_model_info(anthropic_id)
    if row is None:
        return None
    return _bedrock_priced(
        row, model_id, _BEDROCK_GLOBAL_PRICE_OVERRIDES.get(anthropic_id, {})
    ).model_copy(update={"recommended": False})


openai_models: Dict[str, ModelInfo] = {
    # GPT-6.2 Sol is the API-key default. Carry the short-context
    # rate, as for the other OpenAI long-context models; the pricing layer
    # applies the documented >272k tier separately.
    # https://developers.openai.com/api/docs/models/gpt-6.2-sol
    "gpt-6.2-sol": ModelInfo(
        id="gpt-6.2-sol",
        name="GPT-6.2 Sol",
        input_price=2.0,
        output_price=10.0,
        cache_writes_price=2.5,
        cache_reads_price=0.1,
        max_tokens=128_000,
        context_window=1_050_000,
        supports_images=True,
        supports_prompt_cache=True,
        supports_responses_api=True,
        description="OpenAI's go-to model for coding and agents at scale.",
        recommended=True,
    ),
    # Codex subscription recommendation. Standard rates and limits from
    # https://developers.openai.com/api/docs/models/gpt-6.3-astra (2026-12-12).
    # Account-specific Codex context limits still take precedence at dispatch.
    "gpt-6.3-astra": ModelInfo(
        id="gpt-6.3-astra",
        name="GPT-6.3 Astra",
        input_price=8.0,
        output_price=40.0,
        cache_writes_price=10.0,
        cache_reads_price=0.4,
        max_tokens=128_000,
        context_window=1_050_000,
        supports_images=True,
        supports_prompt_cache=True,
        supports_responses_api=True,
        description="OpenAI's flagship model for complex coding and professional work.",
        recommended=True,
    ),
    # GPT-6 Astra remains available for explicit selection.
    # https://developers.openai.com/api/docs/models/gpt-6-astra (read
    # 2026-09-24): $10 / $1 cached / $12.50 cache write / $50 per million,
    # 1,050,000 context, 128k max output. Prompts over 272k input are billed at
    # 2x input / 1.5x output; as for gpt-5.6-sol below, the <272k rate is
    # carried rather than an invented blend.
    "gpt-6-astra": ModelInfo(
        id="gpt-6-astra",
        name="GPT-6 Astra",
        input_price=10.0,
        output_price=50.0,
        cache_writes_price=12.5,  # 1.25x uncached input, per the same page
        cache_reads_price=1.0,
        max_tokens=128_000,
        context_window=1_050_000,
        supports_images=True,
        supports_prompt_cache=True,
        supports_responses_api=True,
        description="OpenAI GPT-6 Astra: OpenAI's most capable model for end-to-end work.",
        recommended=True,
    ),
    # GPT-5.6 Sol. Official list from
    # https://developers.openai.com/api/docs/models/gpt-5.6-sol (read
    # 2026-08-23): $4 / $0.40 cached / $20 per million, 1,050,000 context,
    # 128k max output. Promotional rate through at least 2026-11-21; the
    # page also notes a 2x/1.5x long-context surcharge above 272k input,
    # which we do not invent a blended rate for (same convention as grok-4.6).
    "gpt-5.6-sol": ModelInfo(
        id="gpt-5.6-sol",
        name="GPT-5.6 Sol",
        input_price=4.0,
        output_price=20.0,
        cache_writes_price=5.0,  # 1.25x uncached input, per the same page
        cache_reads_price=0.40,
        max_tokens=128_000,
        context_window=1_050_000,
        supports_images=True,
        supports_prompt_cache=True,
        supports_responses_api=True,
        description="OpenAI GPT-5.6 Sol: frontier model for complex professional work.",
        recommended=True,
    ),
    # GPT-Audio family — the models whose product is audio in / audio out over
    # Chat Completions. These rows are LOAD-BEARING for a direct-OpenAI
    # install: OpenAI's own /v1/models is an ids-only listing (no modality to
    # read) and models.dev flags almost none of this family (checked
    # 2026-09-28: one audio row, ``gpt-realtime-2.1``, for the whole OpenAI
    # catalogue), so no other machine source can answer the audio question for
    # them. Numbers from https://developers.openai.com/api/docs/models/<id>
    # (read 2026-09-28): 128,000 context / 16,384 max output; input modalities
    # are text + audio, hence ``supports_images=False`` rather than absent.
    # The price fields carry the TEXT-token rates; audio tokens bill far higher
    # on gpt-audio/gpt-audio-1.5 ($32 in / $64 out per million on the same
    # pages) and no field here can express a second rate, so a pure-audio turn
    # is under-costed rather than blended from two rates.
    "gpt-audio-1.5": ModelInfo(
        id="gpt-audio-1.5",
        name="GPT-Audio 1.5",
        input_price=2.5,
        output_price=10.0,
        max_tokens=16_384,
        context_window=128_000,
        supports_images=False,
        supports_audio_input=True,
        supports_prompt_cache=False,
        description="OpenAI's best voice model for audio in, audio out (Chat Completions).",
        recommended=False,
    ),
    "gpt-audio": ModelInfo(  # default snapshot: gpt-audio-2025-08-28
        id="gpt-audio",
        name="GPT-Audio",
        input_price=2.5,
        output_price=10.0,
        max_tokens=16_384,
        context_window=128_000,
        supports_images=False,
        supports_audio_input=True,
        supports_prompt_cache=False,
        description="OpenAI's first generally available audio model (audio in, audio out).",
        recommended=False,
    ),
    "gpt-audio-mini": ModelInfo(  # snapshots: 2025-10-06, 2025-12-15
        id="gpt-audio-mini",
        name="GPT-Audio Mini",
        input_price=0.6,
        output_price=2.4,
        max_tokens=16_384,
        context_window=128_000,
        supports_images=False,
        supports_audio_input=True,
        supports_prompt_cache=True,
        description="A cost-efficient version of GPT Audio.",
        recommended=False,
    ),
    "gpt-4o": ModelInfo(
        id="gpt-4o",
        name="GPT-4o",
        input_price=2.5,
        output_price=10.0,
        max_tokens=128_000,
        context_window=128_000,
        supports_images=True,
        supports_prompt_cache=False,
        description=(
            "OpenAI's latest flagship model with multimodal capabilities, optimized for "
            "speed and intelligence."
        ),
        recommended=False,
    ),
    "gpt-4o-mini": ModelInfo(
        id="gpt-4o-mini",
        name="GPT-4o mini",
        input_price=0.60,
        output_price=2.40,
        max_tokens=128_000,
        context_window=128_000,
        supports_images=True,
        supports_prompt_cache=False,
        description="Smaller, faster, and more cost-efficient version of GPT-4o.",
        recommended=False,
    ),
    "gpt-4.1": ModelInfo(
        id="gpt-4.1",
        name="GPT-4.1",
        input_price=2.0,
        output_price=8.0,
        max_tokens=1_047_576,
        context_window=1_047_576,
        supports_images=False,
        supports_prompt_cache=True,
        description="Smartest model for complex tasks.",
        recommended=True,
    ),
    "gpt-4.1-mini": ModelInfo(
        id="gpt-4.1-mini",
        name="GPT-4.1 mini",
        input_price=0.4,
        output_price=1.6,
        max_tokens=1_047_576,
        context_window=1_047_576,
        supports_images=False,
        supports_prompt_cache=True,
        description="Affordable model balancing speed and intelligence.",
        recommended=False,
    ),
    "gpt-4.1-nano": ModelInfo(
        id="gpt-4.1-nano",
        name="GPT-4.1 nano",
        input_price=0.1,
        output_price=0.4,
        max_tokens=1_047_576,
        context_window=1_047_576,
        supports_images=False,
        supports_prompt_cache=True,
        description="Fastest, most cost-effective model for low-latency tasks.",
        recommended=False,
    ),
    "o3": ModelInfo(
        id="o3",
        name="OpenAI o3",
        input_price=10.0,
        output_price=40.0,
        max_tokens=128_000,
        context_window=128_000,
        supports_images=True,
        supports_prompt_cache=False,
        description=(
            "Our most powerful reasoning model with leading performance on coding, "
            "math, science, and vision."
        ),
        recommended=False,
    ),
    "o4-mini": ModelInfo(  # Note: official page shows o4-mini, not o3-mini
        id="o4-mini",
        name="OpenAI o4 mini",
        input_price=1.1,
        output_price=4.4,
        max_tokens=128_000,
        context_window=128_000,
        supports_images=True,
        supports_prompt_cache=False,
        description=(
            "Our faster, cost-efficient reasoning model delivering strong performance "
            "on math, coding and vision."
        ),
        recommended=False,
    ),
    "gpt-4.5-preview": ModelInfo(  # Renamed from gpt-4.5 to align with "Preview" status
        id="gpt-4.5-preview",
        name="GPT-4.5 Preview",
        input_price=75.0,
        output_price=150.0,
        max_tokens=128_000,
        context_window=128_000,
        supports_images=True,
        supports_prompt_cache=False,
        description="Most advanced preview model from OpenAI, offering cutting-edge capabilities.",
        recommended=False,
    ),
    "gpt-4": ModelInfo(
        id="gpt-4",
        name="GPT-4",
        input_price=30.0,
        output_price=60.0,
        max_tokens=8192,
        context_window=8192,
        supports_images=False,
        supports_prompt_cache=False,
        description="More capable than any GPT-3.5 model, able to do more complex tasks. (Legacy)",
        recommended=False,
    ),
    "gpt-3.5-turbo": ModelInfo(
        id="gpt-3.5-turbo",
        name="GPT-3.5 Turbo",
        input_price=0.5,
        output_price=1.5,
        max_tokens=16385,
        context_window=16385,
        supports_images=False,
        supports_prompt_cache=False,
        description=(
            "Most capable GPT-3.5 model, optimized for chat at 1/10th the cost of "
            "GPT-4. (Legacy)"
        ),
        recommended=False,
    ),
    "gpt-3.5-turbo-16k": ModelInfo(
        id="gpt-3.5-turbo-16k",
        name="GPT-3.5 Turbo 16K",
        input_price=1.0,  # Was 1.0 in old, Holori shows 0.5/1.5 for generic 3.5 turbo.
        output_price=2.0,  # Was 2.0 in old.
        max_tokens=16385,
        context_window=16385,
        supports_images=False,
        supports_prompt_cache=False,
        description=(
            "Same capabilities as standard GPT-3.5 Turbo but with longer context. " "(Legacy)"
        ),
        recommended=False,
    ),
}


google_models: Dict[str, ModelInfo] = {
    # The GenerateContent stream consumes one foreground segment, not Neon's
    # continuation-token long decode. Use the 65,536 segment limit, not 1M.
    # AI Studio's model page and the Vertex model card document the same limits.
    "gemini-4-neon": ModelInfo(
        id="gemini-4-neon",
        name="Gemini 4 Neon",
        max_tokens=65_536,
        context_window=1_048_576,
        supports_images=True,
        supports_audio_input=True,
        supports_prompt_cache=True,
        input_price=3.0,
        output_price=15.0,
        cache_reads_price=0.15,
        description="Google's frontier Gemini model for long-horizon agent work.",
        recommended=True,
    ),
    # Express Mode documents the stable ID, not the old dated preview rows.
    "gemini-2.5-flash": ModelInfo(
        id="gemini-2.5-flash",
        name="Gemini 2.5 Flash",
        max_tokens=65_536,
        context_window=1_048_576,
        supports_images=True,
        supports_audio_input=True,
        supports_prompt_cache=True,
        input_price=0.30,
        output_price=2.50,
        cache_reads_price=0.03,
        description="Stable Gemini Flash supported by Vertex Express Mode.",
    ),
    # ``supports_audio_input`` on the current-generation rows below (3.x and
    # 2.5): Google's audio guide (read 2026-09-28,
    # https://ai.google.dev/gemini-api/docs/audio) documents audio
    # understanding on the current text models, and this registry is where a
    # direct-Google install gets that answer — Google's own listing carries
    # token limits and no modality field (``discovery._fetch_gemini``). The
    # 2.0/1.5 rows stay silent on purpose: silence defers downstream, while a
    # wrong ``True`` is the one direction that costs a refused turn.
    # Gemini 3.8 Flash -- the suggested default for Google (`model.defaults`).
    # Prices from https://ai.google.dev/gemini-api/docs/pricing (read 2026-09-24):
    # $0.75 in / $3.75 out / $0.075 context-cache read per million, PROMOTIONAL
    # through 2026-12-31 and doubling to $1.50 / $7.50 / $0.15 on 2027-01-01.
    # The current rate is carried because it is what a call costs today; update
    # this row when the promotion ends rather than pre-empting it. Window and
    # output cap (1,048,576 / 65,536) from the models.dev catalogue this app
    # already reads for price fallback, matching Google's Flash family.
    "gemini-3.8-flash": ModelInfo(
        id="gemini-3.8-flash",
        name="Gemini 3.8 Flash",
        max_tokens=65_536,
        context_window=1_048_576,
        supports_images=True,
        supports_audio_input=True,
        supports_prompt_cache=True,
        input_price=0.75,
        output_price=3.75,
        cache_reads_price=0.075,
        description="Google's most capable Flash model, built for agents and long-horizon coding.",
        recommended=True,
    ),
    "gemini-2.5-flash-preview-05-20": ModelInfo(
        id="gemini-2.5-flash-preview-05-20",
        name="Gemini 2.5 Flash Preview",
        max_tokens=65535,
        context_window=1048576,
        supports_images=True,
        supports_audio_input=True,
        supports_prompt_cache=False,
        input_price=0.15,
        output_price=0.60,
        description=(
            "Google's latest general purpose model, which is fast and more cost effective "
            "for complex reasoning, coding, and scientific tasks"
        ),
        recommended=True,
    ),
    "gemini-2.5-pro-preview-05-06": ModelInfo(
        id="gemini-2.5-pro-preview-05-06",
        name="Gemini 2.5 Pro Preview",
        max_tokens=65535,
        context_window=1048576,
        supports_images=True,
        supports_audio_input=True,
        supports_prompt_cache=False,
        input_price=1.25,
        output_price=10.0,
        # Google's published >200k prompt-token tier for Gemini 2.5 Pro. A fully
        # described static row never enters models.dev enrichment (see
        # ``_needs_enrichment``), so the tier must live on the row itself or
        # long prompts on google / google-vertex silently bill at base rates.
        long_context_threshold=200_000,
        long_context_input_price=2.5,
        long_context_output_price=15.0,
        description=(
            "Google's state-of-the-art multipurpose model, which excels at coding and "
            "complex reasoning tasks"
        ),
        recommended=True,
    ),
    "gemini-2.0-flash-001": ModelInfo(
        max_tokens=8192,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0.1,
        output_price=0.4,
        description="Google's latest multimodal model with excellent performance",
        id="gemini-2.0-flash-001",
        name="Gemini 2.0 Flash",
        recommended=False,
    ),
    "gemini-2.0-flash-lite-preview-02-05": ModelInfo(
        id="gemini-2.0-flash-lite-preview-02-05",
        name="Gemini 2.0 Flash Lite Preview",
        max_tokens=8192,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0,
        output_price=0,
        description="Lighter version of Gemini 2.0 Flash",
        recommended=False,
    ),
    "gemini-2.0-pro-exp-02-05": ModelInfo(
        id="gemini-2.0-pro-exp-02-05",
        name="Gemini 2.0 Pro Exp",
        max_tokens=8192,
        context_window=2_097_152,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0,
        output_price=0,
        description="Google's most powerful Gemini model",
        recommended=False,
    ),
    "gemini-2.0-flash-thinking-exp-01-21": ModelInfo(
        id="gemini-2.0-flash-thinking-exp-01-21",
        # The release token, in the same parenthesised shape every other dated
        # row here uses. It is not decoration: this row and
        # `gemini-2.0-flash-thinking-exp-1219` below shipped the IDENTICAL name,
        # so any surface that renders the name rather than the id — the status
        # band, the model picker's label column — could not say which of the two
        # was answering, and they differ by an 8x output limit (65,536 against
        # 8,192). `model/naming.py` refuses a shared name and falls back to the
        # 42-cell selector, so the duplicate cost the band its whole left group
        # at narrow widths as well.
        name="Gemini 2.0 Flash Thinking Exp (01-21)",
        max_tokens=65_536,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0,
        output_price=0,
        description="Experimental Gemini model with thinking capabilities",
        recommended=False,
    ),
    "gemini-2.0-flash-thinking-exp-1219": ModelInfo(
        id="gemini-2.0-flash-thinking-exp-1219",
        name="Gemini 2.0 Flash Thinking Exp (1219)",
        max_tokens=8192,
        context_window=32_767,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0,
        output_price=0,
        description="Experimental Gemini model with thinking capabilities",
        recommended=False,
    ),
    "gemini-2.0-flash-exp": ModelInfo(
        id="gemini-2.0-flash-exp",
        name="Gemini 2.0 Flash Exp",
        max_tokens=8192,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0,
        output_price=0,
        description="Experimental version of Gemini 2.0 Flash",
        recommended=False,
    ),
    "gemini-1.5-flash-002": ModelInfo(
        id="gemini-1.5-flash-002",
        name="Gemini 1.5 Flash 002",
        max_tokens=8192,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0,
        output_price=0,
        description="Fast and efficient multimodal model",
        recommended=False,
    ),
    "gemini-1.5-flash-exp-0827": ModelInfo(
        id="gemini-1.5-flash-exp-0827",
        name="Gemini 1.5 Flash Exp 0827",
        max_tokens=8192,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0,
        output_price=0,
        description="Experimental version of Gemini 1.5 Flash",
        recommended=False,
    ),
}

deepseek_models: Dict[str, ModelInfo] = {
    # /models is authoritative for inventory but currently returns ONLY ids,
    # object and owner. These omitted-field fallbacks come from DeepSeek's
    # pricing and create-chat-completion docs (2026-09-12), not an aggregator:
    # https://api-docs.deepseek.com/quick_start/pricing
    # https://api-docs.deepseek.com/api/create-chat-completion
    # 384K is 393216 OUTPUT tokens, not a default request budget. The prices below
    # are DeepSeek's PEAK list rates; `time_of_use` names the schedule
    # (model/tariff.py) that supplies the off-peak half, and only the ids the live
    # pricing page still prices carry it. The legacy ids below deliberately do not.
    "deepseek-flash": ModelInfo(
        id="deepseek-flash",
        name="DeepSeek V4.1 Flash",
        max_tokens=393_216,
        context_window=1_000_000,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        supports_prompt_cache=True,
        input_price=0.30,
        output_price=1.20,
        cache_writes_price=0.30,
        cache_reads_price=0.006,
        # Peak list price plus the published off-peak half. Every surface that
        # prices this row -- the status band, subagent rows, the analytics ledger
        # -- reads it through `calculate_cost`, which applies the schedule at the
        # call's own moment.
        time_of_use=DEEPSEEK_TOU,
        description="DeepSeek V4.1 Flash with vision; peak price estimate (off-peak half)",
        recommended=True,
    ),
    "deepseek-v4-flash-0731": ModelInfo(
        id="deepseek-v4-flash-0731",
        name="DeepSeek V4 Flash (2026-07-31)",
        max_tokens=32_768,
        context_window=1_048_576,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=0.09,
        output_price=0.18,
        cache_writes_price=0.09,
        cache_reads_price=0.009,
        description="Pinned July 2026 V4 Flash snapshot",
        # No `time_of_use`: the current pricing page no longer lists this id, so
        # neither its price nor a window ratio for it is published, and the stored
        # price stays a conservative PEAK estimate. Attaching today's uniform
        # half-off schedule to a row from an earlier pricing era would pair today's
        # windows with an era whose discount (and window) we cannot verify, i.e.
        # invent a number -- see the registry guard in
        # tests/unit/model/test_pricing.py, which forces this decision to be
        # explicit for every priced deepseek row.
        # The ROW stays so a user who already pinned this model keeps correct
        # pricing and a 1M context window (dropping it would resolve them to the
        # 128k unknown default and silently mis-set compaction). Only the
        # recommendation is withdrawn — see RecommendedOpenRouterModelIds above
        # for the 0/5 tool-calling measurement behind it.
        recommended=False,
    ),
    "deepseek-v4-pro": ModelInfo(
        id="deepseek-v4-pro",
        name="DeepSeek V4 Pro",
        max_tokens=393_216,
        context_window=1_000_000,
        supports_images=False,
        supports_tools=True,
        reasoning=True,
        supports_prompt_cache=True,
        input_price=1.32,
        output_price=3.96,
        cache_writes_price=1.32,
        cache_reads_price=0.044,
        time_of_use=DEEPSEEK_TOU,
        description="DeepSeek V4 Pro (0813); peak price estimate (off-peak half)",
        recommended=False,
    ),
    "deepseek-chat": ModelInfo(
        id="deepseek-chat",
        name="Deepseek Chat",
        max_tokens=8_192,
        context_window=64_000,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=0.27,
        output_price=1.1,
        cache_writes_price=0.14,
        cache_reads_price=0.014,
        description="General purpose chat model",
        # No `time_of_use`: not on the current pricing page, so no window ratio is
        # published for it. Third-party write-ups of its era describe a DIFFERENT
        # window (16:30-00:30 UTC) and a non-uniform discount, which is exactly why
        # today's schedule must not be attached to it. Stored price stays a
        # conservative PEAK estimate. See the registry guard in
        # tests/unit/model/test_pricing.py.
        recommended=True,
    ),
    "deepseek-reasoner": ModelInfo(
        id="deepseek-reasoner",
        name="Deepseek Reasoner",
        max_tokens=8_000,
        context_window=64_000,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=0.55,
        output_price=2.19,
        cache_writes_price=0.55,
        cache_reads_price=0.14,
        description="Specialized for complex reasoning tasks",
        # No `time_of_use`, for the same reason as `deepseek-chat` above and
        # `deepseek-v4-flash-0731`: unpublished on the current page, and its era's
        # advertised discount was neither uniform nor aligned to today's window.
        # See the registry guard in tests/unit/model/test_pricing.py.
        recommended=False,
    ),
}

# Officially documented floating aliases now serve V4.1 Flash. Keep manual
# selectors working offline, but a successful /models listing hides aliases.
# Do NOT copy current vision/pricing onto the old pinned 0731 snapshot.
for _deepseek_alias, _deepseek_label in (
    ("deepseek-v4-flash", "DeepSeek V4 Flash"),
    ("deepseek-v4-flash-vision-exp", "DeepSeek V4 Flash Vision (legacy alias)"),
):
    deepseek_models[_deepseek_alias] = deepseek_models["deepseek-flash"].model_copy(
        update={"id": _deepseek_alias, "name": _deepseek_label, "recommended": False}
    )

# Together AI hosted DeepSeek V4.1 Flash checkpoints. Exact rates verified live
# from https://api.together.xyz/v1/models on 2026-12-17. Together caches prompt
# prefixes automatically on KV cache (no cache_writes surcharge — uncached input
# rate applies, same convention as deepseek_models and meta_model_api_models).
together_models: Dict[str, ModelInfo] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": ModelInfo(
        id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        name="DeepSeek V4.1 Flash 1214",
        max_tokens=384_000,
        context_window=1_048_576,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        reasoning_default_effort="high",
        supports_prompt_cache=True,
        input_price=0.24,
        output_price=0.96,
        cache_writes_price=0.24,
        cache_reads_price=0.0048,
        description="DeepSeek V4.1 Flash (1214 checkpoint) hosted on Together AI",
        recommended=True,
    ),
    "deepseek-ai/DeepSeek-V4.1-Flash-1214-spot": ModelInfo(
        id="deepseek-ai/DeepSeek-V4.1-Flash-1214-spot",
        name="DeepSeek V4.1 Flash 1214 (Spot)",
        max_tokens=384_000,
        context_window=1_048_576,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        reasoning_default_effort="high",
        supports_prompt_cache=True,
        input_price=0.06,
        output_price=0.24,
        cache_writes_price=0.06,
        cache_reads_price=0.0012,
        description="DeepSeek V4.1 Flash (1214 spot checkpoint) hosted on Together AI",
        recommended=False,
    ),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": ModelInfo(
        id="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        name="DeepSeek V4.1 Flash 1017",
        max_tokens=384_000,
        context_window=1_048_576,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        reasoning_default_effort="high",
        supports_prompt_cache=True,
        input_price=0.30,
        output_price=1.20,
        cache_writes_price=0.30,
        cache_reads_price=0.006,
        description="DeepSeek V4.1 Flash (1017 checkpoint) hosted on Together AI",
        recommended=False,
    ),
    "deepseek-ai/DeepSeek-V4.1-Flash": ModelInfo(
        id="deepseek-ai/DeepSeek-V4.1-Flash",
        name="DeepSeek V4.1 Flash (Together)",
        max_tokens=384_000,
        context_window=1_048_576,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        reasoning_default_effort="high",
        supports_prompt_cache=True,
        input_price=0.30,
        output_price=1.20,
        cache_writes_price=0.30,
        cache_reads_price=0.006,
        description="DeepSeek V4.1 Flash hosted on Together AI",
        recommended=False,
    ),
}

qwen_models: Dict[str, ModelInfo] = {
    # Alibaba qwen4-max docs, International scope. Don't copy these USD rates
    # into Token Plan: its separate row is a subscription billed in credits.
    # Use the documented cap common to thinking and non-thinking.
    "qwen4-max": ModelInfo(
        id="qwen4-max",
        name="Qwen4 Max (Model Studio)",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=1.5,
        output_price=4.5,
        cache_reads_price=0.075,
        cache_writes_price=1.875,
        description="Alibaba's flagship Qwen model on Model Studio.",
        recommended=True,
    ),
    # Qwen3.8 Max on Model Studio (pay-as-you-go). The Token Plan row of the same id
    # further down is a SUBSCRIPTION and is priced in credits; this is the
    # metered route. https://www.alibabacloud.com/help/en/model-studio/qwen3-8-max
    # (International scope, read 2026-09-24): $2 in / $6 out / $0.25 implicit-
    # cache read per million, 1,000,000 context. Output cap as the Token Plan row
    # (131,072), which models.dev reports for this id too.
    #
    # Named with a route suffix for the reason `GLM-5.2 (Token Plan)` is: the Token
    # Plan row already answers to the bare "Qwen3.8 Max", and shipped names must
    # be globally unique (test_no_two_shipped_rows_share_a_curated_name).
    "qwen3.8-max": ModelInfo(
        id="qwen3.8-max",
        name="Qwen3.8 Max (Model Studio)",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=2.0,
        output_price=6.0,
        cache_reads_price=0.25,
        description="Alibaba's flagship Qwen3.8 model on Model Studio",
        recommended=True,
    ),
    # No row here carries a cache price, and their absence is a correction rather
    # than an omission. All 14 priced rows used to set
    # `cache_writes_price = input_price` and `cache_reads_price = output_price` —
    # the four price fields filled in the order (input, output, input, output),
    # which is a transcription slip, not a rate. It made a cached read cost 2-4x a
    # fresh input token, the exact inverse of what caching is; `qwen-max` billed
    # $9.60/MTok to re-read a token it charges $2.40 to read the first time.
    #
    # It was inert until `cost_for_usage` began pricing cache buckets, so nothing
    # had ever charged it. `None` is this registry's "unknown", which is the honest
    # value: Alibaba publishes no cache rate for these, and every row here is
    # `supports_prompt_cache=False`, so no cache token should ever reach the
    # arithmetic in the first place. If one does, `calculate_cost` falls back to
    # the input rate — wrong by the unknown discount rather than by 4x the wrong way.
    "qwen2.5-coder-32b-instruct": ModelInfo(
        id="qwen2.5-coder-32b-instruct",
        name="Qwen 2.5 Coder 32B Instruct",
        max_tokens=8_192,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=2.0,
        output_price=6.0,
        description="Specialized for code generation and understanding",
        recommended=False,
    ),
    "qwen2.5-coder-14b-instruct": ModelInfo(
        id="qwen2.5-coder-14b-instruct",
        name="Qwen 2.5 Coder 14B Instruct",
        max_tokens=8_192,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=2.0,
        output_price=6.0,
        description="Medium-sized code-specialized model",
        recommended=False,
    ),
    "qwen2.5-coder-7b-instruct": ModelInfo(
        id="qwen2.5-coder-7b-instruct",
        name="Qwen 2.5 Coder 7B Instruct",
        max_tokens=8_192,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.5,
        output_price=1.0,
        description="Efficient code-specialized model",
        recommended=False,
    ),
    "qwen2.5-coder-3b-instruct": ModelInfo(
        id="qwen2.5-coder-3b-instruct",
        name="Qwen 2.5 Coder 3B Instruct",
        max_tokens=8_192,
        context_window=32_768,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.5,
        output_price=1.0,
        description="Compact code-specialized model",
        recommended=False,
    ),
    "qwen2.5-coder-1.5b-instruct": ModelInfo(
        id="qwen2.5-coder-1.5b-instruct",
        name="Qwen 2.5 Coder 1.5B Instruct",
        max_tokens=8_192,
        context_window=32_768,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.0,
        output_price=0.0,
        description="Very compact code-specialized model",
        recommended=False,
    ),
    "qwen2.5-coder-0.5b-instruct": ModelInfo(
        id="qwen2.5-coder-0.5b-instruct",
        name="Qwen 2.5 Coder 0.5B Instruct",
        max_tokens=8_192,
        context_window=32_768,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.0,
        output_price=0.0,
        description="Smallest code-specialized model",
        recommended=False,
    ),
    "qwen-coder-plus-latest": ModelInfo(
        id="qwen-coder-plus-latest",
        name="Qwen Coder Plus Latest",
        max_tokens=129_024,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=3.5,
        output_price=7,
        description="Advanced code generation model",
        recommended=False,
    ),
    "qwen-plus-latest": ModelInfo(
        id="qwen-plus-latest",
        name="Qwen Plus Latest",
        max_tokens=129_024,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.8,
        output_price=2,
        description="Balanced performance Qwen model",
        recommended=True,
    ),
    "qwen-turbo-latest": ModelInfo(
        id="qwen-turbo-latest",
        name="Qwen Turbo Latest",
        max_tokens=1_000_000,
        context_window=1_000_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.8,
        output_price=2,
        description="Fast and efficient Qwen model",
        recommended=False,
    ),
    "qwen-max-latest": ModelInfo(
        id="qwen-max-latest",
        name="Qwen Max Latest",
        max_tokens=30_720,
        context_window=32_768,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=2.4,
        output_price=9.6,
        description="Alibaba's most powerful Qwen model",
        recommended=False,
    ),
    "qwen-coder-plus": ModelInfo(
        id="qwen-coder-plus",
        name="Qwen Coder Plus",
        max_tokens=129_024,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=3.5,
        output_price=7,
        description="Advanced code generation model",
        recommended=False,
    ),
    "qwen-plus": ModelInfo(
        id="qwen-plus",
        name="Qwen Plus",
        max_tokens=129_024,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.8,
        output_price=2,
        description="Balanced performance Qwen model",
        recommended=True,
    ),
    "qwen-turbo": ModelInfo(
        id="qwen-turbo",
        name="Qwen Turbo",
        max_tokens=1_000_000,
        context_window=1_000_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.3,
        output_price=0.6,
        description="Fast and efficient Qwen model",
        recommended=False,
    ),
    "qwen-max": ModelInfo(
        id="qwen-max",
        name="Qwen Max",
        max_tokens=30_720,
        context_window=32_768,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=2.4,
        output_price=9.6,
        description="Alibaba's most powerful Qwen model",
        recommended=True,
    ),
    "qwen-vl-max": ModelInfo(
        id="qwen-vl-max",
        name="Qwen VL Max",
        max_tokens=30_720,
        context_window=32_768,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=3,
        output_price=9,
        description="Multimodal Qwen model with vision capabilities",
        recommended=False,
    ),
    "qwen-vl-max-latest": ModelInfo(
        id="qwen-vl-max-latest",
        name="Qwen VL Max Latest",
        max_tokens=129_024,
        context_window=131_072,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=3,
        output_price=9,
        description="Multimodal Qwen model with vision capabilities",
        recommended=False,
    ),
    "qwen-vl-plus": ModelInfo(
        id="qwen-vl-plus",
        name="Qwen VL Plus",
        max_tokens=6_000,
        context_window=8_000,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=1.5,
        output_price=4.5,
        description="Balanced multimodal Qwen model",
        recommended=False,
    ),
    "qwen-vl-plus-latest": ModelInfo(
        id="qwen-vl-plus-latest",
        name="Qwen VL Plus Latest",
        max_tokens=129_024,
        context_window=131_072,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=1.5,
        output_price=4.5,
        description="Balanced multimodal Qwen model",
        recommended=False,
    ),
}

qwencloud_token_plan_models: Dict[str, ModelInfo] = {
    # QwenCloud Token Plan (provider id `alibaba-token-plan`): the subscription
    # gateway at token-plan.ap-southeast-1.maas.aliyuncs.com. Its `/models`
    # listing was checked directly (2026-08-18) and returns ONLY ids — no
    # context_window, no max_tokens, no pricing — so live discovery cannot
    # correct these rows and this map is the sole source of the numbers the
    # session runs on. Compaction thresholds derive from context_window, which
    # is why these entries exist at all: without them the spec fell back to the
    # 128k unknown default and a 1M-window model compacted (or 400'd) at 128k.
    #
    # OUTPUT CAPS come from the endpoint itself, which is the one first-party
    # source available here. It validates `max_tokens` and names the range in
    # the rejection, so the number can be asked for rather than transcribed:
    #
    #   $ POST /chat/completions {"model": "qwen3.8-max", "max_tokens": 9999999}
    #   {"error": {"message": "Range of max_tokens should be [1, 131072]"}}
    #
    # Run that against a SKU to re-derive its cap. Two rows (deepseek-v4-pro,
    # deepseek-v4-flash-0731) accept any value without validating, so their caps
    # are OpenRouter's figure for the same upstream model — the endpoint
    # declines to state one and nothing is gained by inventing a smaller number.
    #
    # CONTEXT WINDOWS cannot be probed the same way: a prompt large enough to
    # test the boundary is refused by a body-size limit (`RequestTooLarge`)
    # before any window check runs. They are transcribed from Alibaba's
    # published specs at 1,000,000, which OpenRouter corroborates for the qwen
    # rows. It reports 1,048,576 for glm-5.2 and deepseek-v4-pro; those keep
    # 1,000,000 because OpenRouter quotes the largest window across its whole
    # routing pool (glm-5.2 spans 96,890-1,048,576 over 31 routes) rather than
    # this gateway's, and understating a window only compacts early where
    # overstating one overflows mid-turn.
    #
    # Prices are deliberately 0.0: the Token Plan bills subscription CREDITS,
    # not per-token dollars, so any USD rate written here would be an invention.
    # 0.0 renders as "cost unavailable" rather than "free", per the registry's
    # zero-means-unknown convention for keyed providers. The same reasoning
    # leaves `cache_writes_price`/`cache_reads_price` unset: the cache discount
    # is real, but it is a CREDIT multiplier rather than a USD rate.
    #
    # PROMPT CACHING. Every row below ships `supports_prompt_cache=True`, but
    # the evidence behind that differs per row, so it is recorded per row
    # rather than as one blanket claim. Alibaba documents two modes, mutually
    # exclusive per request
    # (https://www.alibabacloud.com/help/en/model-studio/context-cache):
    # IMPLICIT applies automatically to every supported model and CANNOT be
    # disabled; EXPLICIT is what a `cache_control` marker selects, with a
    # 5-minute TTL renewed on each hit. `supports_prompt_cache` is what gates
    # `_message_cache_markers` in `providers/clients.py`, so the flag chooses
    # between those two modes — it is never the difference between caching and
    # no caching, because the gateway caches either way.
    #
    # WHAT WAS ACTUALLY MEASURED. An identical ~6.5k-token system prefix was
    # sent twice over this gateway's OpenAI-compatible wire carrying
    # `cache_control: {"type": "ephemeral"}`, reading back
    # `prompt_tokens_details` on each response (`creation` below is
    # `cache_creation_input_tokens`, `cached` is `cached_tokens`):
    #
    #   qwen3.8-max             req 1 creation=6547   req 2 cached=6547
    #   qwen3.8-flash           req 1 creation=6547   req 2 cached=6547
    #   qwen3.7-plus            req 1 not captured    req 2 cached=6509
    #   qwen3.6-flash           req 1 not captured    req 2 cached=6509
    #   glm-5.2                 req 1 not captured    req 2 cached=6016
    #   deepseek-v4-pro         req 1 not captured    req 2 cached=5120
    #   qwen3.7-max             not driven
    #   deepseek-v4-flash-0731  not driven
    #
    # `cached_tokens` ALONE DOES NOT DISCRIMINATE the two modes: the implicit
    # cache reports the same field and cannot be switched off, so a hit on the
    # second call is the expected result whether or not the marker did
    # anything. `cache_creation_input_tokens` is the only explicit-only signal,
    # and it was captured for the top two rows only. The four middle rows
    # therefore show something weaker but still worth having: markers were sent
    # and the request neither errored nor lost its hit. The bottom two rows
    # were never driven at all — nothing here is measured for them.
    #
    # WHICH ROWS THE VENDOR LISTS FOR EXPLICIT CACHE. This gateway is
    # ap-southeast-1 (Singapore, International deployment scope), and that
    # region's explicit-cache model list covers the five qwen rows here but NOT
    # `glm-5.2`, `deepseek-v4-pro` or `deepseek-v4-flash-0731`, which appear
    # under implicit cache only. For those three the True flag is INFERRED, not
    # measured: an unrecognised `cache_control` marker is ignored and the
    # implicit cache still applies, which is consistent with the glm-5.2 and
    # deepseek-v4-pro probes above. It is left True because it is inert where
    # explicit cache is not offered and correct where it is. A future
    # maintainer who measures `cache_creation_input_tokens` on those rows and
    # finds nothing has confirmed implicit-only, not contradicted this note.
    #
    # BILLING, and why the flag is still worth setting. Explicit hits bill at
    # 10% of standard input against implicit's 20% — but the exceptions land on
    # exactly the rows that matter most here. The explicit hit price for
    # `qwen3.8-max` and `qwen3.8-flash` is documented as NOT 10% (console-
    # quoted), the implicit rate for `glm-5.2` is 25% rather than 20%, and
    # `deepseek-v4-pro`'s implicit rate is likewise console-quoted, so the flat
    # "20 to 10" improvement does not hold row by row. Explicit also bills
    # CREATION at 125% of standard input where implicit bills 100%, so it wins
    # only when a prefix is re-hit often enough to repay that premium. Agent
    # traffic is that case: a growing transcript resent every turn, measured
    # over a week of real subagent sessions on this machine at 1.5B input
    # tokens and a 97% cache-read share. None of these percentages is a USD
    # rate on this plan anyway (credits, see above) — they are the ratio
    # between the two paths.
    # Same documented generation limits; unlike Model Studio, Token Plan
    # charges plan credits, not the direct model's metered USD prices.
    # Model Studio documents explicit markers; do not assume the Token Plan
    # gateway accepts those same markers. Implicit caching remains provider-side.
    "qwen4-max": ModelInfo(
        id="qwen4-max",
        name="Qwen4 Max",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=True,
        description="Alibaba's flagship Qwen model on Token Plan.",
        recommended=True,
    ),
    "qwen3.8-max": ModelInfo(
        id="qwen3.8-max",
        name="Qwen3.8 Max",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        description="Alibaba's flagship Qwen3.8 model via the Token Plan subscription",
        # The only row marked recommended: it is the plan's flagship, the model
        # the subscription is bought for, and the one both available sources
        # describe identically.
        recommended=True,
    ),
    "qwen3.7-max": ModelInfo(
        id="qwen3.7-max",
        name="Qwen3.7 Max",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=False,
        supports_prompt_cache=True,
        description="Previous-generation flagship Qwen model on the Token Plan",
        recommended=False,
    ),
    "qwen3.7-plus": ModelInfo(
        id="qwen3.7-plus",
        name="Qwen3.7 Plus",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        description="Balanced Qwen model on the Token Plan",
        recommended=False,
    ),
    "qwen3.6-flash": ModelInfo(
        id="qwen3.6-flash",
        name="Qwen3.6 Flash",
        max_tokens=65_536,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        description="Fast, lightweight Qwen model on the Token Plan",
        recommended=False,
    ),
    "qwen3.8-flash": ModelInfo(
        id="qwen3.8-flash",
        name="Qwen3.8 Flash",
        # On the plan's published allowlist
        # (https://docs.qwencloud.com/token-plan/personal/token-plan-personal-overview)
        # and missing here, so it resolved to `unknown_model_info` — a -1
        # context window, which the spec reads as the 128k default. That is the
        # exact defect the surrounding rows exist to prevent, and it is worse
        # for this SKU than for most: it is the current-generation Flash, so a
        # 1M-window model compacted at 128k.
        #
        # Both numbers below are first-party. The cap is what the endpoint
        # itself reports for an over-large request ("Range of max_tokens should
        # be [1, 131072]") — twice qwen3.6-flash's 65,536, which is the
        # substantive reason to prefer this row over that one. Vision was
        # confirmed against a real 64x64 PNG rather than assumed from the
        # allowlist's "visual understanding" column: a 1x1 image is rejected on
        # dimensions by every row here, which is itself evidence the endpoint
        # decodes the image instead of ignoring the block.
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        description="Current-generation fast Qwen model on the Token Plan",
        recommended=False,
    ),
    "glm-5.2": ModelInfo(
        id="glm-5.2",
        # Suffixed because `zai/glm-5.2` already answers to the bare name and
        # shipped names must be globally unique (see
        # test_no_two_shipped_rows_share_a_curated_name) — without the suffix
        # BOTH rows lose their name as ambiguous and neither band can say which
        # endpoint is serving. This fixes the FULL label only: `_drop_qualifier`
        # strips the suffix for the compact form, `_names_one` then rejects the
        # stripped name against the ambiguous `glm-5.2` bucket, and the compact
        # rung falls back to the bare id. Under width pressure the two rows
        # still read `GLM-5.2` and `glm-5.2`, which is a naming-module limit,
        # not something a registry name can repair.
        name="GLM-5.2 (Token Plan)",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=False,
        supports_prompt_cache=True,
        description="Zhipu's GLM-5.2 served through the Token Plan",
        recommended=False,
    ),
    "deepseek-v4-flash-0731": ModelInfo(
        id="deepseek-v4-flash-0731",
        # In the gateway's listing and a working reasoning chat model — verified
        # with a live completion that came back stamped with this id and
        # `reasoning_tokens` in its usage. It was missed on the first pass
        # because the id sits among the image/audio entries, and without a row
        # it resolved to the 128k default: the exact defect this map fixes, one
        # line away from a sibling that got it right.
        #
        # Deliberately NOT suffixed "(Token Plan)" like the two rows below, even
        # though `deepseek/deepseek-v4-flash-0731` also ships. The suffix exists
        # only to break a collision between two IDENTICAL curated names, and
        # there is none here — the direct row is "DeepSeek V4 Flash (2026-07-31)"
        # — so adding one would be ceremony rather than a fix. It would not be
        # harmful either: verified against `naming.py`, a suffixed spelling
        # strips to "DeepSeek V4 Flash 0731" where the direct row strips to
        # "DeepSeek V4 Flash", so the two stay distinct in both label forms.
        name="DeepSeek V4 Flash 0731",
        max_tokens=393_216,
        context_window=1_000_000,
        supports_images=False,
        supports_prompt_cache=True,
        description="DeepSeek V4 Flash (0731) served through the Token Plan",
        recommended=False,
    ),
    "deepseek-v4-pro": ModelInfo(
        id="deepseek-v4-pro",
        # Suffixed for the same reason as `glm-5.2` above, with the same
        # full-label-only caveat: `deepseek/deepseek-v4-pro` already answers to
        # the bare name, and shipped names must be globally unique (see
        # test_no_two_shipped_rows_share_a_curated_name).
        name="DeepSeek V4 Pro (Token Plan)",
        max_tokens=384_000,
        context_window=1_000_000,
        supports_images=False,
        supports_prompt_cache=True,
        description="DeepSeek V4 Pro served through the Token Plan",
        recommended=False,
    ),
}

mistral_models: Dict[str, ModelInfo] = {
    # Mistral's launch names the stable API id and direct prices; the direct
    # models.dev listing supplies the generation cap.
    "mistral-large-4": ModelInfo(
        id="mistral-large-4",
        name="Mistral Large 4",
        max_tokens=262_144,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=0.70,
        output_price=2.10,
        cache_reads_price=0.07,
        description="Mistral's flagship multimodal model for agentic coding.",
        recommended=True,
    ),
    # Mistral Medium 3.5 (`mistral-medium-2604`), addressed by its floating alias
    # -- the suggested default for Mistral (`model.defaults`). Mistral's models
    # overview calls it "our frontier-class multimodal model optimized for agentic
    # and coding use cases", and it is the named successor of Magistral Medium and
    # Mistral Medium 3 in the deprecation table, so it -- not Large 3, an
    # open-weight general model -- is the frontier pick. Page
    # https://docs.mistral.ai/models/mistral-medium-3-5-26-04 (read 2026-09-24):
    # $1.50 in / $7.50 out per million, 256k context. No cache rate is published,
    # so none is claimed.
    "mistral-medium-latest": ModelInfo(
        id="mistral-medium-latest",
        name="Mistral Medium 3.5",
        max_tokens=262_144,
        context_window=262_144,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=1.5,
        output_price=7.5,
        description="Mistral's frontier-class multimodal model for agentic and coding work.",
        recommended=True,
    ),
    "mistral-large-latest": ModelInfo(
        id="mistral-large-latest",
        name="Mistral Large Latest",
        max_tokens=131_000,
        context_window=131_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=2.0,
        output_price=6.0,
        description="Mistral's most powerful model.  Latest version.",
        recommended=False,
    ),
    "mistral-large-2411": ModelInfo(
        id="mistral-large-2411",
        name="Mistral Large 2411",
        max_tokens=131_000,
        context_window=131_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=2.0,
        output_price=6.0,
        description="Mistral's most powerful model.  Snapshot from November 2024.",
        recommended=False,
    ),
    "pixtral-large-2411": ModelInfo(
        id="pixtral-large-2411",
        name="Pixtral Large 2411",
        max_tokens=131_000,
        context_window=131_000,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=2.0,
        output_price=6.0,
        description="Mistral's multimodal model with image capabilities",
        recommended=False,
    ),
    "ministral-3b-2410": ModelInfo(
        id="ministral-3b-2410",
        name="Ministral 3B 2410",
        max_tokens=131_000,
        context_window=131_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.04,
        output_price=0.04,
        description="Compact 3B parameter model for efficient inference",
        recommended=False,
    ),
    "ministral-8b-2410": ModelInfo(
        id="ministral-8b-2410",
        name="Ministral 8B 2410",
        max_tokens=131_000,
        context_window=131_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.1,
        output_price=0.1,
        description="Medium-sized 8B parameter model balancing performance and efficiency",
        recommended=False,
    ),
    "mistral-small-2501": ModelInfo(
        id="mistral-small-2501",
        name="Mistral Small 2501",
        max_tokens=32_000,
        context_window=32_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.1,
        output_price=0.3,
        description="Fast and efficient model for simpler tasks",
        recommended=False,
    ),
    "pixtral-12b-2409": ModelInfo(
        id="pixtral-12b-2409",
        name="Pixtral 12B 2409",
        max_tokens=131_000,
        context_window=131_000,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0.15,
        output_price=0.15,
        description="12B parameter multimodal model with vision capabilities",
        recommended=False,
    ),
    "open-mistral-nemo-2407": ModelInfo(
        id="open-mistral-nemo-2407",
        name="Open Mistral Nemo 2407",
        max_tokens=131_000,
        context_window=131_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.15,
        output_price=0.15,
        description="Open-source version of Mistral optimized with NVIDIA NeMo",
        recommended=False,
    ),
    "open-codestral-mamba": ModelInfo(
        id="open-codestral-mamba",
        name="Open Codestral Mamba",
        max_tokens=256_000,
        context_window=256_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.15,
        output_price=0.15,
        description="Open-source code-specialized model using Mamba architecture",
        recommended=False,
    ),
    "codestral-2501": ModelInfo(
        id="codestral-2501",
        name="Codestral 2501",
        max_tokens=256_000,
        context_window=256_000,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.3,
        output_price=0.9,
        description="Specialized for code generation and understanding",
        recommended=False,
    ),
}


YUAN_TO_USD = 0.14

kimi_models: Dict[str, ModelInfo] = {
    # Kimi K3.1 Pro, the Kimi Code OAuth flagship. Official published list
    # prices from https://www.kimi.ai/resources/kimi-k3-1-pro-pricing (read
    # 2027-01-02; rates checked 2026-10-24) and models.dev
    # ``moonshotai/kimi-k3.1-pro``: $2.00 input / $10.00 output / $0.20 cache
    # hit per million tokens; cache writes are $2.00 (5m TTL, default) or $4.00
    # (1h TTL) — cost_for_usage has no Kimi 1h-write split, so the default 5m
    # write rate is carried here. They price ``turn_cost`` on the Kimi Code
    # coding-plan route (``k3.1-pro`` on ``api.kimi.com/coding/v1``) the same
    # way ``k3``'s and ``k3.2-flash``'s rows do: a list-rate estimate even
    # though the OAuth plan itself bills membership credits and
    # ``/coding/v1/models`` quotes no ``pricing`` block. On this OpenAI-shaped
    # wire ``cache_read_tokens``/``cache_write_tokens`` sit inside
    # ``input_tokens`` and ``cost_for_usage`` subtracts them before applying
    # ``input_price`` (configure.py ``_cache_tokens_are_inside_input``).
    # The API host uses a different id (``kimi-k3.1-pro``, same list rates) and
    # metered pricing. Kimi Code lists a 1M context on eligible tiers but its
    # catalogue gives no output limit; retain the previous K3 subscription's
    # conservative output budget.
    "k3.1-pro": ModelInfo(
        id="k3.1-pro",
        name="Kimi K3.1 Pro",
        max_tokens=131_072,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=2.0,
        output_price=10.0,
        cache_writes_price=2.0,
        cache_reads_price=0.2,
        description="Kimi Code's K3.1 Pro flagship.",
        recommended=True,
    ),
    "kimi-k3.1-pro": ModelInfo(
        id="kimi-k3.1-pro",
        name="Kimi K3.1 Pro (Moonshot API)",
        max_tokens=131_072,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=2.0,
        output_price=10.0,
        cache_writes_price=2.0,
        cache_reads_price=0.2,
        description="Moonshot API's K3.1 Pro flagship.",
        recommended=True,
    ),
    "moonshot-v1-8k": ModelInfo(
        id="moonshot-v1-8k",
        name="Moonshot V1 8K",
        max_tokens=8192,
        context_window=8192,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=12.00 * YUAN_TO_USD,
        output_price=12.00 * YUAN_TO_USD,
        cache_writes_price=24.00 * YUAN_TO_USD,
        cache_reads_price=0.02 * YUAN_TO_USD,
        description="General purpose language model with 8K context",
        recommended=False,
    ),
    "moonshot-v1-32k": ModelInfo(
        id="moonshot-v1-32k",
        name="Moonshot V1 32K",
        max_tokens=8192,
        context_window=32_768,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=24.00 * YUAN_TO_USD,
        output_price=24.00 * YUAN_TO_USD,
        cache_writes_price=24.00 * YUAN_TO_USD,
        cache_reads_price=0.02 * YUAN_TO_USD,
        description="General purpose language model with 32K context",
        recommended=False,
    ),
    "moonshot-v1-128k": ModelInfo(
        id="moonshot-v1-128k",
        name="Moonshot V1 128K",
        max_tokens=8192,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=60.00 * YUAN_TO_USD,
        output_price=60.00 * YUAN_TO_USD,
        cache_writes_price=24.00 * YUAN_TO_USD,
        cache_reads_price=0.02 * YUAN_TO_USD,
        description="General purpose language model with 128K context",
        recommended=False,
    ),
    "moonshot-v1-8k-vision-preview": ModelInfo(
        id="moonshot-v1-8k-vision-preview",
        name="Moonshot V1 8K Vision Preview",
        max_tokens=8192,
        context_window=8192,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=12.00 * YUAN_TO_USD,
        output_price=12.00 * YUAN_TO_USD,
        cache_writes_price=24.00 * YUAN_TO_USD,
        cache_reads_price=0.02 * YUAN_TO_USD,
        description="Multimodal model with 8K context",
        recommended=False,
    ),
    "moonshot-v1-32k-vision-preview": ModelInfo(
        id="moonshot-v1-32k-vision-preview",
        name="Moonshot V1 32K Vision Preview",
        max_tokens=8192,
        context_window=32_768,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=24.00 * YUAN_TO_USD,
        output_price=24.00 * YUAN_TO_USD,
        cache_writes_price=24.00 * YUAN_TO_USD,
        cache_reads_price=0.02 * YUAN_TO_USD,
        description="Multimodal model with 32K context",
        recommended=False,
    ),
    "moonshot-v1-128k-vision-preview": ModelInfo(
        id="moonshot-v1-128k-vision-preview",
        name="Moonshot V1 128K Vision Preview",
        max_tokens=8192,
        context_window=131_072,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=60.00 * YUAN_TO_USD,
        output_price=60.00 * YUAN_TO_USD,
        cache_writes_price=24.00 * YUAN_TO_USD,
        cache_reads_price=0.02 * YUAN_TO_USD,
        description="Multimodal model with 128K context",
        recommended=False,
    ),
    # Kimi K3. Official list price from
    # https://platform.kimi.ai/docs/pricing/chat-k3 (read 2026-08-23):
    # $3.00 cache-miss / $0.30 cache-hit / $15.00 output per million tokens,
    # 1,048,576 context, flat (no long-context surcharge). The coding-plan
    # host serves this as the bare id ``k3`` (and ``k3-256k``); the mainland
    # listing uses ``kimi-k3``. Both spellings must resolve or a failover
    # onto ``kimi/k3`` prices as unknown.
    "k3": ModelInfo(
        id="k3",
        name="Kimi K3",
        max_tokens=131_072,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=3.00,
        output_price=15.00,
        cache_writes_price=3.00,
        cache_reads_price=0.30,
        description="Moonshot Kimi K3 flagship: 1M context, flat per-token pricing.",
        recommended=True,
    ),
    # Kimi K3.2 Flash. Official published list prices from
    # https://www.kimi.ai/resources/kimi-k3-2-flash-pricing (read 2026-12-24):
    # $0.30 input / $1.20 output / $0.006 cache hit per million tokens; cache
    # writes are $0.30 (5m TTL, default) or $0.60 (1h TTL) — cost_for_usage has
    # no Kimi 1h-write split, so the default 5m write rate is carried here.
    # They price ``turn_cost`` on the Kimi Code coding-plan route (``k3.2-flash``
    # on ``api.kimi.com/coding/v1``) the same way ``k3``'s row does: a list-rate
    # estimate even though the OAuth plan itself bills membership credits and
    # ``/coding/v1/models`` quotes no ``pricing`` block. On this OpenAI-shaped
    # wire ``cache_read_tokens``/``cache_write_tokens`` sit inside
    # ``input_tokens`` and ``cost_for_usage`` subtracts them before applying
    # ``input_price`` (configure.py ``_cache_tokens_are_inside_input``).
    # Served on OAuth only so far — NOT ``kimi-k3.2-flash`` on api.moonshot.cn.
    "k3.2-flash": ModelInfo(
        id="k3.2-flash",
        name="Kimi K3.2 Flash",
        max_tokens=131_072,
        context_window=1_048_576,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=0.30,
        output_price=1.20,
        cache_writes_price=0.30,
        cache_reads_price=0.006,
        description="Kimi Code's fast K3.2 Flash model: 1M context, native multimodal input.",
        recommended=True,
    ),
}
# ``kimi-k3`` is the SAME model under the API-key host's spelling (see the
# comment on ``k3``): the coding-plan id ``k3`` does not exist on
# ``api.moonshot.cn``. Copied rather than restated so the two spellings cannot
# drift apart on price or window. Named for its host, as `GLM-5.2 (Token Plan)` is,
# because shipped names must be unique (test_no_two_shipped_rows_share_a_curated_name)
# and the two rows are one model on two platforms.
kimi_models["kimi-k3"] = kimi_models["k3"].model_copy(
    update={"id": "kimi-k3", "name": "Kimi K3 (Moonshot API)"}
)

# X.AI Grok models and pricing
xai_models: Dict[str, ModelInfo] = {
    # Current-generation Grok 4 family. Prices and windows transcribed from
    # https://docs.x.ai/developers/models (read 2026-08-23). The page quotes
    # two tiers per id: the <200k-prompt rate and a 2x long-context surcharge
    # once the prompt reaches 200k. We carry the <200k rate because that is
    # the list price of a typical agent turn; a 200k+ prompt is still billed
    # (and still appears in By provider) but the estimate understates it
    # rather than inventing a blended rate the table cannot express.
    # Grok 4.7 -- the suggested default for xAI (`model.defaults`), and the model
    # the page below says to use "for everything else, including code". Same
    # tiers as grok-4.6 on https://docs.x.ai/developers/models (read 2026-09-24):
    # $2 in / $0.50 cached / $6 out below a 200k prompt, 2x at or above it; 500k
    # context. Output cap carried from grok-4.6, the page quoting none.
    "grok-4.7": ModelInfo(
        id="grok-4.7",
        name="Grok 4.7",
        max_tokens=131_072,
        context_window=500_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=2.00,  # $2 / MTok (<200k prompt); $4 ≥200k
        output_price=6.00,  # $6 / MTok (<200k prompt); $12 ≥200k
        cache_writes_price=2.00,
        cache_reads_price=0.50,  # $0.50 / MTok (<200k); $1.00 ≥200k
        description="xAI Grok 4.7: xAI's most capable model, 500k context.",
        recommended=True,
    ),
    "grok-4.6": ModelInfo(
        id="grok-4.6",
        name="Grok 4.6",
        max_tokens=131_072,
        context_window=500_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=2.00,  # $2 / MTok (<200k prompt); $4 ≥200k
        output_price=6.00,  # $6 / MTok (<200k prompt); $12 ≥200k
        cache_writes_price=2.00,
        cache_reads_price=0.50,  # $0.50 / MTok (<200k); $1.00 ≥200k
        description="xAI Grok 4.6: frontier coding/agent model, 500k context.",
        recommended=True,
    ),
    "grok-4.5": ModelInfo(
        id="grok-4.5",
        name="Grok 4.5",
        max_tokens=131_072,
        context_window=500_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=2.00,
        output_price=6.00,
        cache_writes_price=2.00,
        cache_reads_price=0.30,
        description="xAI Grok 4.5: previous-generation frontier, 500k context.",
        recommended=False,
    ),
    "grok-4.3": ModelInfo(
        id="grok-4.3",
        name="Grok 4.3",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
        input_price=1.25,
        output_price=2.50,
        cache_writes_price=1.25,
        cache_reads_price=0.20,
        description="xAI Grok 4.3: 1M-context Grok 4 family model.",
        recommended=False,
    ),
    # grok-3-beta, grok-3, grok-3-latest
    "grok-3-beta": ModelInfo(
        id="grok-3-beta",
        name="Grok-3 Beta",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=3.00,
        output_price=15.00,
        description="X.AI Grok-3 Beta: Text input and completion, large context window.",
        recommended=True,
    ),
    "grok-3": ModelInfo(
        id="grok-3",
        name="Grok-3",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=3.00,
        output_price=15.00,
        description="X.AI Grok-3: Text input and completion, large context window.",
        recommended=True,
    ),
    "grok-3-latest": ModelInfo(
        id="grok-3-latest",
        name="Grok-3 Latest",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=3.00,
        output_price=15.00,
        description="X.AI Grok-3 Latest: Text input and completion, large context window.",
        recommended=True,
    ),
    # grok-3-fast-beta, grok-3-fast, grok-3-fast-latest
    "grok-3-fast-beta": ModelInfo(
        id="grok-3-fast-beta",
        name="Grok-3 Fast Beta",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=5.00,
        output_price=25.00,
        description="X.AI Grok-3 Fast Beta: Text input and completion, large context window.",
        recommended=False,
    ),
    "grok-3-fast": ModelInfo(
        id="grok-3-fast",
        name="Grok-3 Fast",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=5.00,
        output_price=25.00,
        description="X.AI Grok-3 Fast: Text input and completion, large context window.",
        recommended=False,
    ),
    "grok-3-fast-latest": ModelInfo(
        id="grok-3-fast-latest",
        name="Grok-3 Fast Latest",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=5.00,
        output_price=25.00,
        description="X.AI Grok-3 Fast Latest: Text input and completion, large context window.",
        recommended=False,
    ),
    # grok-3-mini-beta, grok-3-mini, grok-3-mini-latest
    "grok-3-mini-beta": ModelInfo(
        id="grok-3-mini-beta",
        name="Grok-3 Mini Beta",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.30,
        output_price=0.50,
        description="X.AI Grok-3 Mini Beta: Text input and completion, large context window.",
        recommended=False,
    ),
    "grok-3-mini": ModelInfo(
        id="grok-3-mini",
        name="Grok-3 Mini",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.30,
        output_price=0.50,
        description="X.AI Grok-3 Mini: Text input and completion, large context window.",
        recommended=False,
    ),
    "grok-3-mini-latest": ModelInfo(
        id="grok-3-mini-latest",
        name="Grok-3 Mini Latest",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.30,
        output_price=0.50,
        description="X.AI Grok-3 Mini Latest: Text input and completion, large context window.",
        recommended=False,
    ),
    # grok-3-mini-fast-beta, grok-3-mini-fast, grok-3-mini-fast-latest
    "grok-3-mini-fast-beta": ModelInfo(
        id="grok-3-mini-fast-beta",
        name="Grok-3 Mini Fast Beta",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.60,
        output_price=4.00,
        description="X.AI Grok-3 Mini Fast Beta: Text input and completion, large context window.",
        recommended=False,
    ),
    "grok-3-mini-fast": ModelInfo(
        id="grok-3-mini-fast",
        name="Grok-3 Mini Fast",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.60,
        output_price=4.00,
        description="X.AI Grok-3 Mini Fast: Text input and completion, large context window.",
        recommended=False,
    ),
    "grok-3-mini-fast-latest": ModelInfo(
        id="grok-3-mini-fast-latest",
        name="Grok-3 Mini Fast Latest",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=False,
        input_price=0.60,
        output_price=4.00,
        description=(
            "X.AI Grok-3 Mini Fast Latest: Text input and completion, large context window."
        ),
        recommended=False,
    ),
    # grok-2-vision-1212, grok-2-vision, grok-2-vision-latest
    "grok-2-vision-1212": ModelInfo(
        id="grok-2-vision-1212",
        name="Grok-2 Vision 1212",
        max_tokens=8192,
        context_window=8192,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=2.00,
        output_price=10.00,
        description="X.AI Grok-2 Vision 1212: Text and image input, text completion.",
        recommended=False,
    ),
    "grok-2-vision": ModelInfo(
        id="grok-2-vision",
        name="Grok-2 Vision",
        max_tokens=8192,
        context_window=8192,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=2.00,
        output_price=10.00,
        description="X.AI Grok-2 Vision: Text and image input, text completion.",
        recommended=False,
    ),
    "grok-2-vision-latest": ModelInfo(
        id="grok-2-vision-latest",
        name="Grok-2 Vision Latest",
        max_tokens=8192,
        context_window=8192,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=2.00,
        output_price=10.00,
        description="X.AI Grok-2 Vision Latest: Text and image input, text completion.",
        recommended=False,
    ),
    # grok-2-image-1212, grok-2-image, grok-2-image-latest
    "grok-2-image-1212": ModelInfo(
        id="grok-2-image-1212",
        name="Grok-2 Image 1212",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0.07,
        output_price=0.0,
        description="X.AI Grok-2 Image 1212: Each generated image.",
        recommended=False,
    ),
    "grok-2-image": ModelInfo(
        id="grok-2-image",
        name="Grok-2 Image",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0.07,
        output_price=0.0,
        description="X.AI Grok-2 Image: Each generated image.",
        recommended=False,
    ),
    "grok-2-image-latest": ModelInfo(
        id="grok-2-image-latest",
        name="Grok-2 Image Latest",
        max_tokens=131_072,
        context_window=131_072,
        supports_images=True,
        supports_prompt_cache=False,
        input_price=0.07,
        output_price=0.0,
        description="X.AI Grok-2 Image Latest: Each generated image.",
        recommended=False,
    ),
}

#: Z.AI's GLM family.
#:
#: Prices are USD per MILLION tokens and are Z.AI's own DIRECT list rates,
#: transcribed from the bundled catalogue omp ships for this provider.
#:
#: They deliberately do NOT match OpenRouter's `z-ai/*` listings, which quote
#: less for most GLM ids (e.g. `glm-5.2` at $0.462/$1.452 against Z.AI's
#: $1.40/$4.40). That is a real price difference, not a transcription error:
#: OpenRouter resells through its own discounted arrangements, and a user
#: billed by Z.AI directly is charged the direct rate. Quoting the aggregator's
#: number on the direct route would under-report every session's cost, so the
#: direct rate is the one carried here and the models.dev price-catalogue leg
#: (`configure._from_price_catalogue`) only ever fills a model this table does
#: not price at all.
#:
#: They are carried STATICALLY because Z.AI's `/models` endpoint
#: returns bare `{id, object, created, owned_by}` rows with no pricing, context
#: window, or capability data at all — discovery alone would report every GLM as
#: free and unpriced, so a live listing is merged OVER these rows rather than
#: replacing them.
#:
#: `cache_writes_price` equals `input_price` because Z.AI does not charge a
#: separate cache-write premium; cache READS are discounted (~19% of input),
#: which is the number that actually moves a long agent session's bill.
glm_models: Dict[str, ModelInfo] = {
    # Z.AI publishes GLM-5.4 for Coding Plan only; no metered price to quote.
    # Its Coding Plan models.dev row provides the offline context/output limits.
    "glm-5.4": ModelInfo(
        id="glm-5.4",
        name="GLM-5.4",
        max_tokens=131_072,
        context_window=1_000_000,
        # Coding Plan's model card explicitly lists image input; callers
        # requiring stated vision support must not wait for live metadata.
        supports_images=True,
        supports_prompt_cache=True,
        description="Z.AI's flagship GLM Coding Plan model.",
        recommended=True,
    ),
    "glm-5.3": ModelInfo(
        id="glm-5.3",
        name="GLM-5.3",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=1.4,
        output_price=4.4,
        cache_writes_price=1.4,
        cache_reads_price=0.26,
        description="Z.AI's flagship GLM-5.3 coding model with a 1M context window",
        recommended=True,
    ),
    "glm-5.2": ModelInfo(
        id="glm-5.2",
        name="GLM-5.2",
        max_tokens=131_072,
        context_window=1_000_000,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=1.4,
        output_price=4.4,
        cache_writes_price=1.4,
        cache_reads_price=0.26,
        description="GLM-5.2 reasoning and coding model with a 1M context window",
        recommended=True,
    ),
    "glm-5.1": ModelInfo(
        id="glm-5.1",
        name="GLM-5.1",
        max_tokens=131_072,
        context_window=200_000,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=1.4,
        output_price=4.4,
        cache_writes_price=1.4,
        cache_reads_price=0.26,
        description="GLM-5.1 reasoning and coding model",
        recommended=False,
    ),
    "glm-5-turbo": ModelInfo(
        id="glm-5-turbo",
        name="GLM-5 Turbo",
        max_tokens=131_072,
        context_window=200_000,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=1.2,
        output_price=4.0,
        cache_writes_price=1.2,
        cache_reads_price=0.24,
        description="Latency-optimised GLM-5 variant",
        recommended=False,
    ),
    "glm-5": ModelInfo(
        id="glm-5",
        name="GLM-5",
        max_tokens=131_072,
        context_window=204_800,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=1.0,
        output_price=3.2,
        cache_writes_price=1.0,
        cache_reads_price=0.2,
        description="GLM-5 general reasoning and coding model",
        recommended=False,
    ),
    "glm-4.7": ModelInfo(
        id="glm-4.7",
        name="GLM-4.7",
        max_tokens=131_072,
        context_window=204_800,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=0.6,
        output_price=2.2,
        cache_writes_price=0.6,
        cache_reads_price=0.11,
        description="GLM-4.7 coding model",
        recommended=False,
    ),
    "glm-4.6": ModelInfo(
        id="glm-4.6",
        name="GLM-4.6",
        max_tokens=131_072,
        context_window=204_800,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=0.6,
        output_price=2.2,
        cache_writes_price=0.6,
        cache_reads_price=0.11,
        description="GLM-4.6 coding model",
        recommended=False,
    ),
    "glm-4.5": ModelInfo(
        id="glm-4.5",
        name="GLM-4.5",
        max_tokens=98_304,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=0.6,
        output_price=2.2,
        cache_writes_price=0.6,
        cache_reads_price=0.11,
        description="GLM-4.5 general purpose model",
        recommended=False,
    ),
    "glm-4.5-air": ModelInfo(
        id="glm-4.5-air",
        name="GLM-4.5 Air",
        max_tokens=98_304,
        context_window=131_072,
        supports_images=False,
        supports_prompt_cache=True,
        input_price=0.2,
        output_price=1.1,
        cache_writes_price=0.2,
        cache_reads_price=0.03,
        description="Lightweight, cheaper GLM-4.5 variant",
        recommended=False,
    ),
}

#: Every hosting whose model rows this module SHIPS, keyed by hosting id.
#:
#: Hoisted out of :func:`static_models` because two questions need it and only
#: one of them names a hosting: a display-name index has to enumerate every
#: curated name at once to find out which ones are shared by two models (see
#: ``model/naming.py``), and rebuilding that from a hard-coded second list of
#: hostings would rot the moment a provider is added here and not there.
# Meta's official model docs and coding-agent recipe name Wonder 1.0 and
# Spark 1.3. Spark 1.2 is observed in OpenCodex's Muse catalogue. These are
# discoverability seeds, NOT account-entitlement or allowance-debit evidence.
# Authenticated /muse-code/models (2026-10-12) states 1,007,997 context and
# 128,000 output for these rows. Full is discovery-only: its real ID and
# visibility were observed there, not invented as a public API alias.
#
# PRICES are Meta's published pay-as-you-go Standard rates
# (https://dev.meta.ai/docs/pricing-rate-limits, read 2026-10-12): Wonder
# $4.00 input / $20.00 output / $0.20 cached input, Spark $1.25 / $4.25 /
# $0.15 for every Spark version. Muse Code through this provider is a flat
# subscription, so these figures are the API-EQUIVALENT value of a call —
# exactly how `session/spend.py` labels subscription-flavour rows
# (basis ``subscription``, source ``catalogue``) — never a claim that Meta
# debited this amount per token. Until these rows carried prices, every
# Muse call resolved 0/0 and the status band rendered ``$—``.
#
# CACHE SEMANTICS (https://dev.meta.ai/docs/prompt-caching): caching is
# automatic prefix caching with NO cache-write rate — Meta publishes only
# a cached-input (read) rate, and a first/unmatched prefix is billed as
# ordinary input. ``cached_tokens`` is a SUBSET of ``input_tokens``
# (Responses: ``input_tokens_details.cached_tokens``), which the OpenAI-wire
# handling in `cost_for_usage` already subtracts before pricing, so cached
# tokens are charged once at the read rate and never double-counted.
# ``cache_writes_price`` is therefore stated at the input rate: it is the
# rate an uncached (cache-writing) token actually bears, and Meta reports
# no separate write bucket today, so the field only matters if a future
# client starts reporting one.
meta_muse_models: Dict[str, ModelInfo] = {
    "muse-wonder-1.0": ModelInfo(
        id="muse-wonder-1.0",
        name="Muse Wonder 1.0",
        context_window=1_007_997,
        max_tokens=128_000,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        reasoning_default_effort="medium",
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=4.0,
        output_price=20.0,
        cache_reads_price=0.20,
        cache_writes_price=4.0,  # No Meta write premium: uncached input rate
        description="Muse Wonder via unofficial Muse Code sign-in; account availability varies.",
        recommended=True,
    ),
    "muse-spark-1.3": ModelInfo(
        id="muse-spark-1.3",
        name="Muse Spark 1.3",
        context_window=1_007_997,
        max_tokens=128_000,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        reasoning_default_effort="medium",
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=1.25,
        output_price=4.25,
        cache_reads_price=0.15,
        cache_writes_price=1.25,  # No Meta write premium: uncached input rate
        description="Muse Spark through unofficial Muse Code sign-in; account availability varies.",
    ),
    "muse-spark-1.2": ModelInfo(
        id="muse-spark-1.2",
        name="Muse Spark 1.2",
        context_window=1_007_997,
        max_tokens=128_000,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        reasoning_default_effort="medium",
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=1.25,
        output_price=4.25,
        cache_reads_price=0.15,
        cache_writes_price=1.25,  # No Meta write premium: uncached input rate
        description="Muse Spark 1.2 via unofficial Muse Code sign-in; account availability varies.",
    ),
    # Spark 1.1 is a Standard-mode Model API model on the same published
    # Spark price table; it was missing here, so a discovered 1.1 row fell
    # through to the unknown template at 0/0.
    "muse-spark-1.1": ModelInfo(
        id="muse-spark-1.1",
        name="Muse Spark 1.1",
        context_window=1_007_997,
        max_tokens=128_000,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        reasoning_default_effort="medium",
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=1.25,
        output_price=4.25,
        cache_reads_price=0.15,
        cache_writes_price=1.25,  # No Meta write premium: uncached input rate
        description="Muse Spark 1.1 via unofficial Muse Code sign-in; account availability varies.",
    ),
}


def meta_muse_family_model_info(model_id: str) -> Optional[ModelInfo]:
    """The best shipped description for a Muse id :data:`meta_muse_models` lacks.

    Same discipline as :func:`anthropic_family_model_info`, for the ids
    discovery can surface before this registry is taught them (a new Spark
    point release, ``muse-wonder-full-1.0``). LIMITS and capabilities are
    inherited from the tier's shipped row — every Muse text model observed
    so far shares the 1,007,997/128,000 envelope — but PRICES ARE DROPPED:
    a new generation is exactly where a price changes, and the ranked
    catalogue chain (`model/prices.py`, which now maps ``meta-muse`` to
    models.dev's ``meta`` key with OpenRouter's ``meta/`` namespace behind
    it) is the leg authorised to fill money for an unshipped id.

    ``muse-wonder-full-*`` deliberately stays price-less even after that
    chain runs: Meta has published no per-token price for Wonder Full
    (subscription-only; "pricing per token is not yet announced"), so the
    honest rendering is unpriced (``$—``), never Wonder 1.0's rate borrowed
    onto a different model. Contributor ids (``…-contributor``) resolve
    their published discounted table through the catalogue chain instead
    of inheriting Standard prices here, for the same reason.

    Returns a deep copy, so a caller that writes to the result cannot
    rewrite the process-wide registry.
    """
    wanted = model_id.strip().casefold().removeprefix("meta/")
    tier_row: ModelInfo | None = None
    # The separator is the boundary: a bare ``muse-wonder``/``muse-spark``
    # prefix would also seize unrelated ids that merely begin with those
    # letters (``muse-wonderful-…``, ``muse-sparkle-…``) and hand them this
    # tier's limits and capabilities. Requiring ``muse-wonder-`` /
    # ``muse-spark-`` keeps the match to ids in the tier's own namespace
    # (point releases, ``muse-wonder-full-*``, ``…-contributor``).
    if wanted.startswith("muse-wonder-"):
        tier_row = meta_muse_models["muse-wonder-1.0"]
    elif wanted.startswith("muse-spark-"):
        tier_row = meta_muse_models["muse-spark-1.3"]
    if tier_row is None:
        return None
    return tier_row.model_copy(
        deep=True,
        update={
            # The stripped spelling, not the caller's raw one: tier rows are
            # keyed bare (``muse-spark-1.3``), so a ``meta/``-qualified or
            # oddly-cased request must not leak that spelling into the row's
            # identity. Callers key on the id they asked for (and
            # ``configure`` re-stamps ``info.id`` from the model spec), so
            # normalising here changes no caller's lookup.
            "id": wanted,
            "name": wanted,
            "input_price": 0.0,
            "output_price": 0.0,
            "cache_reads_price": None,
            "cache_writes_price": None,
        },
    )


# The OFFICIAL pay-as-you-go Meta Model API (provider ``meta``). Separate rows
# from ``meta_muse_models`` above because they describe a different product:
# per-token LIST-price billing at Meta's published Standard-mode rates, and the
# public API's limits rather than the Muse Code listing's.
#
# SOURCES (all read 2026-12-09):
# * Prices -- https://dev.meta.ai/docs/pricing-rate-limits ("Model pricing",
#   Standard mode, per 1M tokens): Ember 1.1 $0.07 in / $0.35 out / $0.002
#   cached; Ember 1.0 $0.10 / $0.50 / $0.004 up to 200K input tokens and
#   $0.30 / $1.50 / $0.012 for the WHOLE request above 200K; every Spark
#   version $1.25 / $4.25 / $0.15; Wonder 1.0 $4.00 / $20.00 / $0.20.
#   Ember 1.1 is FREE on Model API from 2026-12-08 until 2026-12-15 23:59 PT;
#   the rows carry the LIST price on purpose -- a promotional $0 would outlive
#   the promotion in every cached build and under-report spend afterwards.
#   Web search grounding is a separate $2.50 per 1,000 queries (not modelled
#   here: lop sends no ``web_search`` tool on this route).
# * Limits -- https://dev.meta.ai/docs/muse-ember (context 1,048,576, max
#   output 524,288), https://dev.meta.ai/docs/models (every Muse text model
#   1,048,576), and https://dev.meta.ai/docs/quickstart (Spark output 131,072;
#   models.dev's ``meta`` key states 131,072 for Wonder too).
# * Inputs -- text, image, video, audio and PDF on every model; lop sends text
#   and images on this wire.
#
# Contributor-mode ids (``*-contributor``) are deliberately absent: they license
# the user's prompts and outputs for training Meta models, a term nobody should
# enroll in by picking a model id. Discovery drops them too (``discovery.py``).
#
# Cache semantics are the Muse rows' (see above): automatic prefix caching
# keyed by ``prompt_cache_key``, a cached-input read rate and NO write premium,
# so ``cache_writes_price`` states the uncached input rate.
#
# Names: a model id this route shares with the ``meta-muse`` subscription rows
# carries ``(Model API)``, as Alibaba's pay-as-you-go rows carry ``(Model
# Studio)`` beside Token Plan's: two shipped rows must never render the same
# label (``tests/unit/model/test_naming.py``), or nothing on screen says which
# product -- and which bill -- is answering. Ember exists only here.
_META_PAYG_CONTEXT = 1_048_576
meta_model_api_models: Dict[str, ModelInfo] = {
    "muse-ember-1.1": ModelInfo(
        id="muse-ember-1.1",
        name="Muse Ember 1.1",
        context_window=_META_PAYG_CONTEXT,
        max_tokens=524_288,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=0.07,
        output_price=0.35,
        cache_reads_price=0.002,
        cache_writes_price=0.07,  # No Meta write premium: uncached input rate
        description="Meta's efficient Muse model for high-volume agent subtasks (pay-as-you-go).",
        recommended=True,
    ),
    "muse-ember-1.0": ModelInfo(
        id="muse-ember-1.0",
        name="Muse Ember 1.0",
        context_window=_META_PAYG_CONTEXT,
        max_tokens=524_288,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=0.10,
        output_price=0.50,
        cache_reads_price=0.004,
        cache_writes_price=0.10,  # No Meta write premium: uncached input rate
        # Above 200K input tokens (cached included) the WHOLE request bills at
        # the long-context rates, which is the threshold rule this field means.
        long_context_threshold=200_000,
        long_context_input_price=0.30,
        long_context_output_price=1.50,
        long_context_cache_reads_price=0.012,
        long_context_cache_writes_price=0.30,
        description="The original Muse Ember (pay-as-you-go); long-context rates above 200K.",
    ),
    "muse-spark-1.3": ModelInfo(
        id="muse-spark-1.3",
        name="Muse Spark 1.3 (Model API)",
        context_window=_META_PAYG_CONTEXT,
        max_tokens=131_072,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=1.25,
        output_price=4.25,
        cache_reads_price=0.15,
        cache_writes_price=1.25,  # No Meta write premium: uncached input rate
        description="Meta's Muse model for agentic and coding work (pay-as-you-go).",
        recommended=True,
    ),
    "muse-spark-1.2": ModelInfo(
        id="muse-spark-1.2",
        name="Muse Spark 1.2 (Model API)",
        context_window=_META_PAYG_CONTEXT,
        max_tokens=131_072,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=1.25,
        output_price=4.25,
        cache_reads_price=0.15,
        cache_writes_price=1.25,  # No Meta write premium: uncached input rate
        description="The previous Muse Spark version (pay-as-you-go).",
    ),
    "muse-spark-1.1": ModelInfo(
        id="muse-spark-1.1",
        name="Muse Spark 1.1 (Model API)",
        context_window=_META_PAYG_CONTEXT,
        max_tokens=131_072,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=1.25,
        output_price=4.25,
        cache_reads_price=0.15,
        cache_writes_price=1.25,  # No Meta write premium: uncached input rate
        description="The original Muse Spark version (pay-as-you-go).",
    ),
    "muse-wonder-1.0": ModelInfo(
        id="muse-wonder-1.0",
        name="Muse Wonder 1.0 (Model API)",
        context_window=_META_PAYG_CONTEXT,
        max_tokens=131_072,
        supports_images=True,
        supports_tools=True,
        reasoning=True,
        supports_responses_api=True,
        supports_prompt_cache=True,
        input_price=4.0,
        output_price=20.0,
        cache_reads_price=0.20,
        cache_writes_price=4.0,  # No Meta write premium: uncached input rate
        description="Meta's most capable Muse model, in preview (pay-as-you-go).",
    ),
}


def meta_model_api_family_model_info(model_id: str) -> Optional[ModelInfo]:
    """Limits for a PAYG Muse id :data:`meta_model_api_models` lacks; never prices.

    Same discipline as :func:`meta_muse_family_model_info`: a new point release
    (``muse-ember-1.2``) that ``GET /v1/models`` lists before this registry is
    taught it inherits its TIER's window and capabilities, while prices are
    dropped so the ranked catalogue chain (models.dev's ``meta`` key, then
    OpenRouter's ``meta/`` namespace) prices it -- or it stays honestly
    unpriced. Contributor ids answer ``None``: they are never offered here.
    """
    wanted = model_id.strip().casefold().removeprefix("meta/")
    if wanted.endswith("-contributor"):
        return None
    tier_row: ModelInfo | None = None
    # Separator-bounded for the reason ``meta_muse_family_model_info`` gives.
    if wanted.startswith("muse-ember-"):
        tier_row = meta_model_api_models["muse-ember-1.1"]
    elif wanted.startswith("muse-spark-"):
        tier_row = meta_model_api_models["muse-spark-1.3"]
    elif wanted.startswith("muse-wonder-"):
        tier_row = meta_model_api_models["muse-wonder-1.0"]
    if tier_row is None:
        return None
    return tier_row.model_copy(
        deep=True,
        update={
            "id": wanted,
            "name": wanted,
            "input_price": 0.0,
            "output_price": 0.0,
            "cache_reads_price": None,
            "cache_writes_price": None,
            "recommended": False,
        },
    )


def _ultra_models() -> dict[str, ModelInfo]:
    from local_operator.model.google_ai_ultra import (
        CONTEXT_WINDOW,
        DEFAULT_MODEL,
        MAX_OUTPUT_TOKENS,
        MODELS,
    )

    # These capabilities describe what this wire supports, not what a Gemini
    # API key unlocks. Google reports automatic cached-input usage on this route.
    return {
        model_id: ModelInfo(
            id=model_id,
            name=row.name,
            description="",
            context_window=CONTEXT_WINDOW,
            max_tokens=MAX_OUTPUT_TOKENS,
            supports_images=False,
            supports_audio_input=False,
            supports_tools=True,
            reasoning=True,
            reasoning_default_effort=row.default_thinking,
            supports_prompt_cache=True,
            recommended=model_id == DEFAULT_MODEL,
        )
        for model_id, row in MODELS.items()
    }


google_ai_ultra_models = _ultra_models()

_STATIC_MODEL_MAPS: Dict[str, Dict[str, "ModelInfo"]] = {
    "meta-muse": meta_muse_models,
    "meta": meta_model_api_models,
    "anthropic": anthropic_models,
    "bedrock": bedrock_models,
    "openai": openai_models,
    "google": google_models,
    "google-ai-ultra": google_ai_ultra_models,
    # Vertex AI serves the same Gemini models as AI Studio, so prefix its
    # static rows with ``Vertex `` (rather than a trailing ``(Vertex)``
    # parenthesised qualifier, which ``model/naming._drop_qualifier`` strips for
    # compact labels and would collide with ``google/*``'s full label).
    "google-vertex": {
        model_id: info.model_copy(deep=True, update={"name": f"Vertex {info.name}"})
        for model_id, info in google_models.items()
    },
    "deepseek": deepseek_models,
    "together": together_models,
    "alibaba": qwen_models,
    # Token Plan models are keyed under the canonical storage id only, so a walk
    # of this map cannot count them twice. DISCOVERY reaches them under the
    # `alibaba-token-plan-oauth` spelling through `store_credentials_as`
    # (`discovery._static_rows`), the same way `xai-oauth` reaches `xai` — but
    # `naming._unambiguous_name` calls `static_models(provider)` WITHOUT that
    # resolution, so the oauth spelling renders as its bare selector rather than
    # the curated name. That is the pre-existing `xai-oauth` behaviour, not
    # something these rows introduce; the window itself is unaffected because
    # `get_model_info` answers for both spellings directly.
    "alibaba-token-plan": qwencloud_token_plan_models,
    "mistral": mistral_models,
    "kimi": kimi_models,
    "xai": xai_models,
    "zai": glm_models,
}

#: The hostings :func:`static_models` can answer for. Ordered as declared above
#: so anything built by walking it is reproducible run to run.
STATIC_MODEL_HOSTINGS: tuple[str, ...] = tuple(_STATIC_MODEL_MAPS)
