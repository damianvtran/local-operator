"""
Model endpoints for the Local Operator API.

This module contains the FastAPI route handlers for model-related endpoints.
"""

import asyncio
import logging
import os
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import SecretStr

from local_operator.clients.openrouter import OpenRouterClient
from local_operator.clients.radient import RadientClient
from local_operator.config import ConfigManager
from local_operator.env import EnvConfig
from local_operator.model.configure import (
    info_from_discovered_model,
    invalidate_model_info_cache,
)
from local_operator.model.discovery import _has_audio_input, available_models
from local_operator.model.registry import (
    ProviderDetail,
    RecommendedOpenRouterModelIds,
    RecommendedRadientModelIds,
    SupportedHostingProviders,
    anthropic_models,
    bedrock_models,
    deepseek_models,
    glm_models,
    kimi_models,
    mistral_models,
    openai_models,
    qwen_models,
    static_models,
    together_models,
    xai_models,
)
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.controller import (
    PICKER_TTL_S,
    PRICE_REFRESH_LISTING_STATUSES,
    ProviderController,
    _enrich_prices,
    _refresh_price_catalogue_for_rows,
)
from local_operator.providers.local import (
    LOCAL_PROVIDER_IDS,
    local_api_key,
    local_model_info,
    resolve_base_url,
)
from local_operator.providers.registry import get_provider_definition, resolve_env_key
from local_operator.server.dependencies import (
    get_config_manager,
    get_env_config,
    get_provider_auth_store,
)
from local_operator.server.models.schemas import (
    CRUDResponse,
    ModelEntry,
    ModelInfo,
    ModelListQueryParams,
    ModelListQuerySort,
    ModelListResponse,
    ProviderListResponse,
)
from local_operator.server.utils.executors import run_interactive

router = APIRouter(tags=["Models"])
logger = logging.getLogger("local_operator.server.routes.models")

#: Maximum number of provider model probes running concurrently on ``GET /v1/models``.
PROVIDER_PROBE_CONCURRENCY = 4

#: Per-provider deadline so one stalled upstream cannot wedge ``GET /v1/models``.
PROVIDER_PROBE_TIMEOUT_S = 15.0


def _static_provider_entries(provider_id: str) -> List[ModelEntry] | None:
    """Return static registry entries for I/O-free providers, or ``None``."""
    table: dict[str, ModelInfo] | None = {
        "kimi": kimi_models,
        "mistral": mistral_models,
        "alibaba": qwen_models,
        "together": together_models,
        "xai": xai_models,
        "zai": glm_models,
    }.get(provider_id)
    if table is None:
        return None
    return [
        ModelEntry(
            id=model_name,
            name=model_info.name,
            provider=provider_id,
            info=model_info,
        )
        for model_name, model_info in table.items()
    ]


async def _google_listing_credential(store: AuthStore) -> str | None:
    """API key for Google AI Studio's live model listing, or ``None``."""
    try:
        stored = await store.get_api_key("google", read_only=True)
    except Exception:  # noqa: BLE001 — a store read error just falls back to env/static
        stored = None
    return stored or resolve_env_key("google")


async def _vertex_listing_credential(
    store: AuthStore,
) -> tuple[str | None, bool, str | None]:
    """``(token, is_oauth, project_id)`` for Vertex AI's publisher listing.

    Mirrors ``ProviderController.listing_credential`` for ``google-vertex``
    without constructing a controller per request (which was never closed):
    the OAuth/service-account bearer plus the GCP project the listing bills
    via ``x-goog-user-project``, else the express-mode API key.
    """
    catalogue_access = getattr(store, "get_catalogue_access", None)
    access = (
        await catalogue_access("google-vertex")
        if catalogue_access is not None
        else await store.get_oauth_access("google-vertex", read_only=True)
    )
    if access is not None and access.kind == "oauth" and access.access_token:
        raw = access.raw if isinstance(access.raw, dict) else {}
        project_id = (
            str(raw.get("project_id") or "").strip()
            or (access.org_id or "").strip()
            or (os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
            or (os.environ.get("VERTEX_PROJECT") or "").strip()
            or None
        )
        return access.access_token, True, project_id
    if access is not None and access.access_token:
        return access.access_token, False, None
    try:
        stored = await store.get_api_key("google-vertex", read_only=True)
    except Exception:  # noqa: BLE001 — a refresh failure just means no listing
        stored = None
    return stored or resolve_env_key("google-vertex"), False, None


@router.get(
    "/v1/models/providers",
    response_model=CRUDResponse[ProviderListResponse],
    summary="List model providers",
    description="Returns a list of available model providers supported by the Local Operator API.",
    responses={
        200: {
            "description": "List of providers retrieved successfully",
            "content": {
                "application/json": {
                    "example": {
                        "status": 200,
                        "message": "Providers retrieved successfully",
                        "result": {
                            "providers": [
                                {
                                    "id": "openai",
                                    "name": "OpenAI",
                                    "description": "OpenAI's API provides access to GPT-4o",
                                    "url": "https://platform.openai.com/",
                                    "requiredCredentials": ["OPENAI_API_KEY"],
                                },
                                {
                                    "id": "anthropic",
                                    "name": "Anthropic",
                                    "description": "Anthropic's Claude models for AI assistants",
                                    "url": "https://www.anthropic.com/",
                                    "requiredCredentials": ["ANTHROPIC_API_KEY"],
                                },
                            ]
                        },
                    }
                }
            },
        },
        500: {
            "description": "Internal server error",
            "content": {"application/json": {"example": {"detail": "Internal Server Error"}}},
        },
    },
)
async def list_providers(
    request: Request,
    response: Response,
) -> CRUDResponse[ProviderListResponse]:
    """
    List all available model providers with their details.

    Returns:
        CRUDResponse: A response containing the list of provider objects with their details.
    """
    try:
        # Discovery belongs to the model request. Hiding stopped servers here
        # made them impossible to select in the desktop application's setup UI.
        from local_operator.model.defaults import (
            stored_route_suggestion,
            suggested_model_for,
        )
        from local_operator.server.desktop import require_desktop
        from local_operator.server.routes.auth import get_desktop_auth

        # This catalogue predates desktop pairing. Refusing desktop access
        # removes account evidence, not access to the public catalogue.
        provider_auth_store = None
        try:
            await require_desktop(request)
        except HTTPException:
            pass
        else:
            provider_auth_store = (
                await get_desktop_auth(request, await get_config_manager(request))
            ).store
        # The same URL can return a private, account-derived suggestion.
        response.headers["Cache-Control"] = "private, no-store"

        def with_suggestion(provider: ProviderDetail) -> ProviderDetail:
            suggested = (
                stored_route_suggestion(provider.id, provider_auth_store)
                if provider.id in ("google-vertex", "openai") and provider_auth_store is not None
                else suggested_model_for(provider.id)
            )
            if suggested is None:
                return provider
            return provider.model_copy(
                update={"suggestedModel": {"id": suggested.id, "name": suggested.name}}
            )

        provider_details = [with_suggestion(provider) for provider in SupportedHostingProviders]

        return CRUDResponse(
            status=200,
            message="Providers retrieved successfully",
            result=ProviderListResponse(providers=provider_details),
        )
    except Exception:
        logger.exception("Unexpected error while retrieving providers")
        raise HTTPException(status_code=500, detail="Internal Server Error")


@router.get(
    "/v1/models",
    response_model=CRUDResponse[ModelListResponse],
    summary="List all available models",
    description=(
        "Returns a list of all available models from all providers, including OpenRouter "
        "models if API key is configured. Optionally filter by provider and sort by field."
    ),
    responses={
        200: {
            "description": "List of models retrieved successfully",
            "content": {
                "application/json": {
                    "example": {
                        "status": 200,
                        "message": "Models retrieved successfully",
                        "result": {
                            "models": [
                                {
                                    "id": "claude-3-opus-20240229",
                                    "provider": "anthropic",
                                    "info": {
                                        "input_price": 15.0,
                                        "output_price": 75.0,
                                        "max_tokens": 200000,
                                        "context_window": 200000,
                                        "supports_images": True,
                                        "supports_prompt_cache": False,
                                        "description": "Most powerful Claude model for "
                                        "highly complex tasks",
                                        "recommended": False,
                                    },
                                },
                                {
                                    "id": "gpt-4o",
                                    "name": "GPT-4o",
                                    "provider": "openrouter",
                                    "info": {
                                        "input_price": 5.0,
                                        "output_price": 15.0,
                                        "max_tokens": None,
                                        "context_window": None,
                                        "supports_images": None,
                                        "supports_prompt_cache": False,
                                        "description": "OpenAI's most advanced multimodal model",
                                        "recommended": True,
                                    },
                                },
                            ]
                        },
                    }
                }
            },
        },
        404: {
            "description": "Provider not found",
            "content": {"application/json": {"example": {"detail": "Provider not found: invalid"}}},
        },
        500: {
            "description": "Internal server error",
            "content": {"application/json": {"example": {"detail": "Internal Server Error"}}},
        },
    },
)
async def list_models(
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
    provider_auth_store: AuthStore = Depends(get_provider_auth_store),
    query_params: ModelListQueryParams = Depends(),
    env_config: EnvConfig = Depends(get_env_config),
) -> CRUDResponse[ModelListResponse]:
    """
    List all available models from all providers.

    This endpoint returns models from the registry and also includes OpenRouter models
    if the API key is configured. Results can be filtered by provider and sorted by field.

    Args:
        request: Current FastAPI request (provides priority-isolated interactive pool)
        config_manager: Dependency for the config root the store readers resolve under
        query_params: Query parameters for filtering and sorting models

    Returns:
        CRUDResponse: A response containing the list of models.

    Raises:
        HTTPException: If provider is invalid or on server error
    """
    try:
        models: List[ModelEntry] = []
        providers_to_check: List[ProviderDetail] = []

        if query_params.provider:
            if query_params.provider not in [p.id for p in SupportedHostingProviders]:
                raise HTTPException(
                    status_code=404, detail=f"Provider not found: {query_params.provider}"
                )

            providers_to_check = [
                p for p in SupportedHostingProviders if p.id == query_params.provider
            ]
        else:
            providers_to_check = SupportedHostingProviders

        # Bound concurrent upstream/discovery probes so an all-provider request
        # overlaps independent providers instead of summing N sequential
        # timeouts, while preserving deterministic ``providers_to_check`` order.
        semaphore = asyncio.Semaphore(PROVIDER_PROBE_CONCURRENCY)

        async def _probe_provider_io(provider_id: str) -> List[ModelEntry]:
            entries: List[ModelEntry] = []
            if provider_id == "anthropic":
                # The registry's rows, layered under Anthropic's own listing:
                # a model released today appears without a catalogue edit, and
                # the shared discovery cache keeps repeated reads at disk speed
                # (stale-while-revalidate; one fetch per document per TTL at
                # most). The registry stays the offline fallback and the price
                # source -- this listing quotes no prices -- and every field
                # the listing omits falls through to it.
                api_key = await provider_auth_store.get_api_key("anthropic")
                rows, _ = await run_interactive(
                    request.app, available_models, "anthropic", api_key=api_key
                )
                for row in rows:
                    fallback = anthropic_models.get(row.id) or ModelInfo(
                        id=row.id, name=row.name or row.id, description="Unknown model"
                    )
                    info = info_from_discovered_model("anthropic", row.id, row, fallback)
                    entries.append(
                        ModelEntry(id=row.id, name=info.name, provider="anthropic", info=info)
                    )
            elif provider_id == "deepseek":
                # Share native discovery's authenticated inventory/cache with
                # the picker. Never resurrect retired static ids on this older
                # HTTP surface or resolve metadata under a second credential.
                api_key = await provider_auth_store.get_api_key("deepseek")
                rows, _ = await run_interactive(
                    request.app, available_models, "deepseek", api_key=api_key
                )
                for row in rows:
                    fallback = deepseek_models.get(row.id) or ModelInfo(
                        id=row.id, name=row.name or row.id, description="Unknown model"
                    )
                    info = info_from_discovered_model("deepseek", row.id, row, fallback)
                    entries.append(
                        ModelEntry(id=row.id, name=info.name, provider="deepseek", info=info)
                    )
            elif provider_id == "bedrock":
                # Without this branch the provider loop matched nothing and
                # Bedrock silently contributed zero rows, so Settings' default-
                # model picker (which reads this route) offered no Bedrock
                # model while the chat picker listed them (UI QA #1987 Q3).
                # The SAME discovery the chat picker uses: the stored connection
                # descriptor (or bearer env var) drives the live listing, and
                # with nothing configured the registry rows still list, like
                # every other first-party provider here. ``read_only`` so this
                # authoring read never moves a running session's stickiness.
                controller = ProviderController(provider_auth_store, config_manager.config_dir)
                try:
                    api_key, _, _ = await controller.listing_credential("bedrock", read_only=True)
                finally:
                    controller.close()
                rows, _ = await run_interactive(
                    request.app, available_models, "bedrock", api_key=api_key
                )
                for row in rows:
                    fallback = bedrock_models.get(row.id) or ModelInfo(
                        id=row.id, name=row.name or row.id, description="Unknown model"
                    )
                    info = info_from_discovered_model("bedrock", row.id, row, fallback)
                    entries.append(
                        ModelEntry(id=row.id, name=info.name, provider="bedrock", info=info)
                    )
            elif provider_id == "google-ai-ultra":
                from local_operator.model.registry import google_ai_ultra_models

                entries.extend(
                    ModelEntry(id=row.id, name=row.name, provider=provider_id, info=row)
                    for row in google_ai_ultra_models.values()
                )
            elif provider_id in ("google", "google-vertex"):
                # Share AI Studio and Vertex AI's live listings + models.dev
                # freshness & enrichment with the TUI/desktop picker so newly
                # released Gemini models appear on `/v1/models?provider=google`
                # and `/v1/models?provider=google-vertex` with real limits,
                # canonical names, and pricing rather than a static snapshot.
                # Read credentials straight from the store, like the
                # anthropic/deepseek branches above: a ProviderController here
                # was constructed per request and never closed.
                if provider_id == "google-vertex":
                    api_key, is_oauth, project_id = await _vertex_listing_credential(
                        provider_auth_store
                    )
                    rows, status = await run_interactive(
                        request.app,
                        available_models,
                        "google-vertex",
                        api_key=api_key,
                        is_oauth=is_oauth,
                        account_id=project_id,
                        ttl_s=PICKER_TTL_S,
                    )
                    default_desc = "Model listed by Google Vertex AI"
                else:
                    api_key = await _google_listing_credential(provider_auth_store)
                    rows, status = await run_interactive(
                        request.app,
                        available_models,
                        "google",
                        api_key=api_key,
                        ttl_s=PICKER_TTL_S,
                    )
                    default_desc = "Model listed by Google AI Studio"
                provider_def = get_provider_definition(provider_id)
                if provider_def is not None:
                    # Only refresh models.dev over HTTP when discovery returned
                    # real listing rows; static/unauthenticated/empty fallbacks
                    # must stay zero-network while disk-only enrichment still
                    # fills metadata from any cached projection.
                    refreshed = (
                        await run_interactive(
                            request.app,
                            _refresh_price_catalogue_for_rows,
                            [(provider_def, rows)],
                        )
                        if status in PRICE_REFRESH_LISTING_STATUSES
                        else False
                    )
                    if refreshed:
                        invalidate_model_info_cache()
                    enriched_map = await run_interactive(
                        request.app, _enrich_prices, [(provider_def, rows)]
                    )
                    rows = enriched_map.get(provider_id, rows)
                static_map = static_models(provider_id)
                for row in rows:
                    fallback = static_map.get(row.id) or ModelInfo(
                        id=row.id,
                        name=row.name or row.id,
                        description=default_desc,
                    )
                    info = info_from_discovered_model(provider_id, row.id, row, fallback)
                    entries.append(
                        ModelEntry(
                            id=row.id,
                            name=info.name,
                            provider=provider_id,
                            info=info,
                        )
                    )
            elif provider_id in LOCAL_PROVIDER_IDS:

                def local_entries(provider: str) -> list[ModelEntry]:
                    try:
                        endpoint = resolve_base_url(provider)
                    except ValueError:
                        logger.warning(
                            "Invalid endpoint configuration for local provider %s", provider
                        )
                        return []
                    if not endpoint:
                        return []
                    rows, _ = available_models(
                        provider,
                        api_key=local_api_key(provider, endpoint=endpoint),
                        base_url=endpoint,
                    )
                    result = []
                    for row in rows:
                        info = local_model_info(provider, row.id, base_url=endpoint).model_copy(
                            update={"name": row.name or row.id}
                        )
                        result.append(
                            ModelEntry(
                                id=row.id, name=row.name or row.id, provider=provider, info=info
                            )
                        )
                    return result

                # Native metadata reads share discovery's deadline and cache;
                # no synchronous HTTP may block the FastAPI event loop.
                entries.extend(await run_interactive(request.app, local_entries, provider_id))
            elif provider_id == "openai":
                # Settings' authoring list must see the same native inventory as
                # composer/TUI. A bare get_api_key loses OAuth kind and account
                # scope, sends subscription tokens to the public API, and lets
                # the API cache impersonate a different account's catalogue.
                controller = ProviderController(provider_auth_store, config_manager.config_dir)
                api_key: str | None = None
                is_oauth = False
                account_id: str | None = None
                rows = []
                status = ""
                try:
                    shared = await controller.shared_catalogue("openai")
                    if shared is not None:
                        rows, status = shared
                        is_oauth = True  # Native metadata semantics, NOT a local bearer.
                        if status not in {"ok", "cached"}:
                            if query_params.provider:
                                raise HTTPException(
                                    status_code=503,
                                    detail={
                                        "code": (
                                            "catalogue_unsupported"
                                            if status == "unsupported"
                                            else "owner_unavailable"
                                        ),
                                        "message": "catalogue metadata unavailable",
                                    },
                                )
                            # Match other failed per-provider sources: omit only its
                            # rows in an all-provider request, never fake readiness.
                            return []
                    else:
                        api_key, is_oauth, account_id = await controller.listing_credential(
                            "openai", read_only=True
                        )
                finally:
                    controller.close()
                if shared is None:
                    rows, status = await run_interactive(
                        request.app,
                        available_models,
                        "openai",
                        api_key=api_key,
                        is_oauth=is_oauth,
                        account_id=account_id,
                        ttl_s=PICKER_TTL_S,
                    )
                for row in rows:
                    # Discovery owns native/API cache isolation, stale fallback,
                    # and subscription pruning. Project its answer without a
                    # second lookup or invented day-zero capabilities/prices.
                    fallback = openai_models.get(row.id) or ModelInfo(
                        id=row.id, name=row.name or row.id, description="Model listed by OpenAI"
                    )
                    info = info_from_discovered_model("openai", row.id, row, fallback)
                    if is_oauth:
                        # Public API limits are not the subscription's limits.
                        # The native parser records each quoted context limit
                        # separately; silence, including an empty/offline static
                        # fallback, must not resurrect the registry's budget.
                        native_limits = status not in {"static", "unauthenticated"} and (
                            row.default_context_window or row.max_context_window
                        )
                        info = info.model_copy(
                            update={
                                "context_window": (
                                    (row.context_window or None) if native_limits else None
                                ),
                                "default_context_window": (
                                    row.default_context_window if native_limits else None
                                ),
                                "max_context_window": (
                                    row.max_context_window if native_limits else None
                                ),
                            }
                        )
                    entries.append(
                        ModelEntry(
                            id=row.id,
                            name=info.name,
                            provider=provider_id,
                            info=info,
                        )
                    )
            elif provider_id == "openrouter":
                # Then try to get OpenRouter models if API key is configured.
                # provider_env_key is store-first, so a LOP_PROVIDER_OPENROUTER_API_KEY
                # row saved by `lop credential update` wins over an ambient export.
                from local_operator.providers.registry import provider_env_key

                raw_key = await run_interactive(
                    request.app,
                    provider_env_key,
                    "openrouter",
                    base=config_manager.config_dir,
                )
                if raw_key:
                    try:
                        # Create the OpenRouter client. The client takes a
                        # SecretStr, so the resolved plaintext is wrapped here.
                        client = OpenRouterClient(api_key=SecretStr(raw_key))

                        # Get the list of models
                        # Off the event loop: list_models() is a blocking
                        # requests.get, and on the loop one unanswered upstream froze
                        # every route -- /health included -- so the desktop app showed
                        # "Server is offline" after sign-in. Same reason as the
                        # to_thread calls above.
                        openrouter_models = await run_interactive(request.app, client.list_models)

                        # Add OpenRouter models
                        for model in openrouter_models.data:
                            model_pricing_prompt = model.pricing.prompt
                            model_pricing_completion = model.pricing.completion
                            if model_pricing_prompt is None or model_pricing_prompt < 0.0:
                                model_pricing_prompt = 0.0
                            if model_pricing_completion is None or model_pricing_completion < 0.0:
                                model_pricing_completion = 0.0

                            # The gateway's own modality answer, where it sent
                            # one: the declared schema stops at ``pricing``, so
                            # ``architecture`` lives in the entry's extras.
                            # Absent -> ``None`` (unstated), the same deferral
                            # the registry rows use.
                            architecture = (model.model_extra or {}).get("architecture")

                            # Get model info
                            model_info = ModelInfo(
                                id=model.id,
                                name=model.name,
                                input_price=model_pricing_prompt * 1_000_000,
                                output_price=model_pricing_completion * 1_000_000,
                                max_tokens=None,
                                context_window=None,
                                supports_images=None,
                                supports_audio_input=_has_audio_input(
                                    architecture if isinstance(architecture, dict) else {}
                                ),
                                supports_prompt_cache=False,
                                cache_writes_price=None,
                                cache_reads_price=None,
                                recommended=model.id in RecommendedOpenRouterModelIds,
                                description=(
                                    model.description
                                    if model.description
                                    else f"OpenRouter model: {model.name}"
                                ),
                            )

                            entries.append(
                                ModelEntry(
                                    id=model.id,
                                    name=model.name,
                                    provider="openrouter",
                                    info=model_info,
                                )
                            )
                    except Exception as e:
                        # Continue without OpenRouter models
                        logger.exception(f"Error fetching OpenRouter models: {e}")
            elif provider_id == "radient":
                # Then try to get Radient models if API key is configured
                from local_operator.providers.radient_credentials import (
                    resolve_radient_credential,
                )

                radient_api_key = await resolve_radient_credential(
                    config_manager.config_dir,
                    env_config.radient_api_base_url,
                    store=provider_auth_store,
                )
                if radient_api_key:
                    try:
                        # Create the Radient client
                        client = RadientClient(
                            api_key=radient_api_key, base_url=env_config.radient_api_base_url
                        )

                        # Get the list of models
                        # Off the event loop, as for OpenRouter above.
                        radient_models = await run_interactive(request.app, client.list_models)

                        # Add Radient models
                        for model in radient_models.data:
                            model_pricing_prompt = model.pricing.prompt
                            model_pricing_completion = model.pricing.completion
                            if model_pricing_prompt is None or model_pricing_prompt < 0.0:
                                model_pricing_prompt = 0.0
                            if model_pricing_completion is None or model_pricing_completion < 0.0:
                                model_pricing_completion = 0.0

                            # Same read as the OpenRouter block above: the
                            # gateway's architecture is what answers the audio
                            # question, and it lives in the entry's extras.
                            architecture = (model.model_extra or {}).get("architecture")

                            # Get model info
                            model_info = ModelInfo(
                                id=model.id,
                                name=model.name,
                                input_price=model_pricing_prompt * 1_000_000,
                                output_price=model_pricing_completion * 1_000_000,
                                max_tokens=None,
                                context_window=None,
                                supports_images=None,
                                supports_audio_input=_has_audio_input(
                                    architecture if isinstance(architecture, dict) else {}
                                ),
                                supports_prompt_cache=False,
                                cache_writes_price=None,
                                cache_reads_price=None,
                                recommended=model.id in RecommendedRadientModelIds,
                                description=(
                                    model.description
                                    if model.description
                                    else f"Radient model: {model.name}"
                                ),
                            )

                            entries.append(
                                ModelEntry(
                                    id=model.id,
                                    name=model.name,
                                    provider="radient",
                                    info=model_info,
                                )
                            )
                    except Exception as e:
                        # Continue without Radient models
                        logger.exception(f"Error fetching Radient models: {e}")
            return entries

        async def _probe_provider(provider_detail: ProviderDetail) -> List[ModelEntry]:
            static = _static_provider_entries(provider_detail.id)
            if static is not None:
                return static
            async with semaphore:
                try:
                    return await asyncio.wait_for(
                        _probe_provider_io(provider_detail.id),
                        timeout=PROVIDER_PROBE_TIMEOUT_S,
                    )
                except TimeoutError:
                    logger.warning(
                        "Timed out fetching models for provider %s after %.1fs",
                        provider_detail.id,
                        PROVIDER_PROBE_TIMEOUT_S,
                    )
                    return []

        probe_results = await asyncio.gather(
            *(_probe_provider(provider_detail) for provider_detail in providers_to_check),
            return_exceptions=True,
        )
        for result in probe_results:
            if isinstance(result, BaseException):
                raise result
            models.extend(result)

        # Sort the models based on the sort parameter and direction
        if query_params.sort == ModelListQuerySort.ID:
            # Sort by id
            models.sort(
                key=lambda model: model.id, reverse=(query_params.direction == "descending")
            )
        elif query_params.sort == ModelListQuerySort.PROVIDER:
            # Sort by provider
            models.sort(
                key=lambda model: model.provider, reverse=(query_params.direction == "descending")
            )
        elif query_params.sort == ModelListQuerySort.NAME:
            # Sort by name, handling None values
            models.sort(
                key=lambda model: (model.name is None, model.name or ""),
                reverse=(query_params.direction == "descending"),
            )
        elif query_params.sort == ModelListQuerySort.RECOMMENDED:
            # Sort by recommended (primary) and id (secondary)
            models.sort(key=lambda model: model.id)  # First sort by id ascending
            models.sort(
                key=lambda model: model.info.recommended,
                reverse=(query_params.direction == "descending"),
            )

        return CRUDResponse(
            status=200,
            message="Models retrieved successfully",
            result=ModelListResponse(models=models),
        )
    except HTTPException:
        # Re-raise HTTP exceptions to preserve their status code and detail
        raise
    except Exception:
        logger.exception("Unexpected error while retrieving models")
        raise HTTPException(status_code=500, detail="Internal Server Error")
