"""Shared policy for user-operated OpenAI-compatible servers.

The endpoint belongs to the provider, not to a UI or transport. Keeping its
normalization and model overrides here prevents discovery from inspecting one
server while inference sends a conversation (and its bearer) to another.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

LOCAL_PRESETS = {
    "lmstudio": ("LM Studio", "http://localhost:1234/v1", "https://lmstudio.ai"),
    "ollama": ("Ollama", "http://localhost:11434/v1", "https://ollama.com"),
    "vllm": ("vLLM", "http://localhost:8000/v1", "https://vllm.ai"),
    "llamacpp": ("llama.cpp", "http://localhost:8080/v1", "https://github.com/ggml-org/llama.cpp"),
    "openai-compatible": (
        "OpenAI-compatible",
        "",
        "https://platform.openai.com/docs/api-reference",
    ),
}
LOCAL_PROVIDER_IDS = frozenset(LOCAL_PRESETS)
DEFAULT_MODEL_OVERRIDES = "{}"
DEFAULT_LOCAL_CONTEXT = 4096
DEFAULT_LOCAL_MAX_OUTPUT = 1024


def normalize_base_url(value: str) -> str:
    """Accept a server or API root, never credentials disguised as a URL.

    Proxy prefixes survive normalization. A URL copied from a request rather
    than a server root is rejected rather than silently retargeted.
    """
    value = value.strip()
    try:
        parsed = urlsplit(value)
        valid = parsed.scheme in {"http", "https"} and parsed.hostname and parsed.port != 0
    except ValueError:
        raise ValueError("Enter an HTTP or HTTPS server URL with a valid port.") from None
    if not valid or any(c.isspace() for c in value):
        raise ValueError("Enter an HTTP or HTTPS server URL, including its port if needed.")
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use a server URL without credentials, query parameters, or a fragment.")
    path = parsed.path.rstrip("/")
    if path.endswith(("/models", "/chat/completions", "/responses")):
        raise ValueError("Use the server API root, not a models or completions URL.")
    while path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urlunsplit((parsed.scheme, parsed.netloc, path + "/v1", "", ""))


def provider_settings(provider: str, values: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
    if values is None:
        values = config_values()
    providers = values.get("providers", {})
    entry = providers.get(provider, {}) if isinstance(providers, Mapping) else {}
    return entry if isinstance(entry, Mapping) else {}


def config_values() -> Mapping[str, Any]:
    """The config VALUES mapping ``provider_settings`` reads when none is handed in.

    Public because a caller that resolves SEVERAL local providers in one pass has
    to read the config ONCE: every read constructs a ``ConfigManager`` and parses
    config.yml, and the catalogue's first frame is painted on the keystroke that
    opens a picker and, on the desktop, on the keystroke that types a ``/model ``
    argument -- so one read per provider is one read per provider per keystroke.

    The size of that, MEASURED RATHER THAN ASSUMED, and re-derivable: on the
    fleet host on 2026-09-24, isolated ``HOME``/config, 25-call median after a
    warm-up, one read is 0.6-1.0 ms and the whole frame with one read is
    1.3-2.0 ms -- against ~8-13 ms with the five reads a frame left to itself
    pays. Agent review round 2 measured the same shape on its own rig (14.51 ms
    with five reads against 0.24 ms with none). The MAGNITUDE is rig-dependent;
    the read COUNT is not, which is why that is what the accompanying test pins.

    The frame hands its snapshot down instead, and a caller with no snapshot to
    hand over keeps the per-call read this function still performs.
    """
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir

    return ConfigManager(config_dir()).get_config().values


def configured_local_providers(values: Mapping[str, Any] | None = None) -> frozenset[str]:
    """The local server ids the user has POINTED somewhere — config alone.

    A ``local_setup`` provider ships with a preset port (``LOCAL_PRESETS``), so
    its *presence* in the registry says nothing about whether anyone is listening:
    ``ollama`` listing nothing means "no Ollama app is running on this machine",
    which is the normal state of every install that has never used it. The one
    key that records a deliberate choice is ``providers.<id>.base_url``, and
    ``ProviderController._configure_local`` writes exactly that key
    (``manager.update_config({"providers": providers, ...})``) after the user
    confirms an endpoint — so this is the app's own record of "the user opted
    in", not a second opinion about it.

    The generic ``openai-compatible`` gateway has NO preset (its registry
    ``base_url`` is empty), so it can only ever appear here by being configured —
    which is the same fact the caller wants, reached the same way.

    ``values`` is an optional config snapshot, in the same shape and for the same
    reason as :func:`config_values`: a caller resolving several local providers in
    one pass reads the config ONCE. Passing ``None`` keeps the per-call read.
    """
    if values is None:
        values = config_values()
    providers = values.get("providers", {})
    if not isinstance(providers, Mapping):
        return frozenset()
    configured: set[str] = set()
    for provider in LOCAL_PROVIDER_IDS:
        settings = providers.get(provider)
        if not isinstance(settings, Mapping):
            continue
        base_url = settings.get("base_url")
        # Whitespace-only is not an engagement: ``validate_endpoint_setting``
        # normalizes that to "" (reset to preset), so treating it as configured
        # would contradict the app's own write path.
        if isinstance(base_url, str) and base_url.strip():
            configured.add(provider)
    return frozenset(configured)


def resolve_base_url(
    provider: str, *, override: str | None = None, values: Mapping[str, Any] | None = None
) -> str:
    from local_operator.providers.registry import get_provider_definition

    definition = get_provider_definition(provider)
    if definition is None:
        raise ValueError(f"Unknown provider: {provider}")
    if provider not in LOCAL_PROVIDER_IDS:
        if override:
            return override
        if provider == "openrouter":
            from local_operator.env import resolve_openrouter_api_base

            return resolve_openrouter_api_base()
        return definition.base_url or ""
    configured = provider_settings(provider, values).get("base_url")
    value = (
        override
        or (configured if isinstance(configured, str) else None)
        or LOCAL_PRESETS[provider][1]
    )
    return normalize_base_url(value) if value else ""


def validate_endpoint_setting(value: str) -> str:
    # Empty means reset to a preset (or leave a generic gateway unconfigured).
    return normalize_base_url(value) if value.strip() else ""


def endpoint_cache_key(key: str, endpoint: str) -> str:
    # Include the proxy path as well as the origin: two models services may
    # share one gateway, and their arbitrary IDs are not interchangeable.
    digest = hashlib.sha256(endpoint.encode()).hexdigest()[:20]
    return f"{key.removesuffix('.listing')}.endpoint.{digest}.listing"


def model_overrides(value: object) -> dict[str, dict[str, Any]]:
    """Validate the settings editor's JSON text and hand-written YAML equally."""
    if isinstance(value, str):
        if len(value.encode("utf-8")) > 65_536:
            raise ValueError("Model overrides must fit within 64 KiB.")
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(
                "Enter a JSON object keyed by exact model ID, for example "
                '{"my-model":{"context_window":8192}}.'
            ) from None
    if not isinstance(value, dict):
        raise ValueError("Model overrides must be an object keyed by exact model ID.")
    if len(value) > 256:
        raise ValueError("Configure at most 256 model overrides per server.")
    allowed = {
        "context_window",
        "max_output_tokens",
        "supports_tools",
        "supports_images",
        "reasoning",
        "supports_sampling_params",
    }
    for model, fields in value.items():
        if (
            not isinstance(model, str)
            or not model.strip()
            or len(model) > 512
            or not isinstance(fields, dict)
        ):
            raise ValueError("Each model ID must name an object of overrides.")
        for key, item in fields.items():
            if key not in allowed:
                raise ValueError(f"Unsupported model override: {key}.")
            if key in {"context_window", "max_output_tokens"}:
                if type(item) is not int or item <= 0:
                    raise ValueError(f"{key} must be a positive whole number.")
            elif type(item) is not bool:
                raise ValueError(f"{key} must be true or false.")
    return value


def local_api_key(provider: str, *, endpoint: str | None = None) -> str | None:
    from local_operator.providers.auth_store import AuthStore

    store = AuthStore()
    try:
        endpoint = endpoint if endpoint is not None else resolve_base_url(provider)
        row = store.active_local_credential(provider, endpoint)
        return (str(row.data.get("key") or "") or None) if row is not None else None
    finally:
        store.close()


def local_model_spec(
    provider: str,
    model_id: str,
    *,
    api_key: str | None = None,
    cached_only: bool = False,
    base_url: str | None = None,
):
    """Resolve only server evidence and explicit overrides, never cloud-name heuristics.

    The fallback is a conservative working budget, not a claim about the model.
    An active server limit always caps overrides: changing a client budget does
    not resize the model loaded in the inference process.
    """
    import dataclasses

    from local_operator.harness.types import ModelSpec
    from local_operator.model.discovery import available_models, cached_available_models

    endpoint = resolve_base_url(provider, override=base_url)
    if not endpoint:
        raise ValueError(
            "Configure the server URL with /login openai-compatible before choosing a model."
        )
    if cached_only:
        rows, _ = cached_available_models(provider, base_url=endpoint)
    else:
        # Explicit activation is a capacity boundary: a loaded model may have
        # shrunk since the catalogue was cached. Normal picker reads retain
        # their cache; only activation spends this bounded foreground refresh.
        rows, status = available_models(
            provider,
            api_key=api_key or local_api_key(provider, endpoint=endpoint),
            base_url=endpoint,
            want_id=model_id,
            ttl_s=0,
            timeout=5.0,
        )
        if status != "ok":
            rows = [
                dataclasses.replace(
                    row,
                    active_context_window=None,
                    context_window=min(
                        DEFAULT_LOCAL_CONTEXT, row.max_context_window or DEFAULT_LOCAL_CONTEXT
                    ),
                )
                for row in rows
            ]
    row = next((r for r in rows if r.id == model_id), None)
    overrides = model_overrides(
        provider_settings(provider).get("models", DEFAULT_MODEL_OVERRIDES)
    ).get(model_id, {})
    context = overrides.get(
        "context_window",
        row.context_window if row and row.context_window else DEFAULT_LOCAL_CONTEXT,
    )
    active = row.active_context_window if row else None
    if active:
        context = min(context, active)
    output = min(
        overrides.get(
            "max_output_tokens",
            row.max_tokens if row and row.max_tokens else DEFAULT_LOCAL_MAX_OUTPUT,
        ),
        max(1, context // 2),
    )
    return ModelSpec(
        provider=provider,
        model_id=model_id,
        base_url=endpoint,
        context_window=context,
        max_output_tokens=output,
        context_metadata_resolved=True,
        max_context_window=(row.max_context_window if row else None) or active,
        default_context_window=row.context_window if row and row.context_window else None,
        supports_tools=overrides.get(
            "supports_tools", row.supports_tools is not False if row else True
        ),
        supports_images=overrides.get(
            "supports_images", row.supports_images is True if row else False
        ),
        reasoning=overrides.get("reasoning", row.reasoning is True if row else False),
        supports_sampling_params=overrides.get("supports_sampling_params", True),
        temperature=None,
        top_p=None,
    )


def local_model_info(provider: str, model_id: str, *, spec=None, base_url: str | None = None):
    from local_operator.model.discovery import cached_available_models
    from local_operator.model.registry import ModelInfo

    # The activation spec wins over a stale listing retained for model names
    # and prices when a live capacity refresh could not be completed.
    spec = spec or local_model_spec(provider, model_id, cached_only=True, base_url=base_url)
    rows, _ = cached_available_models(provider, base_url=spec.base_url)
    row = next((row for row in rows if row.id == model_id), None)
    free = provider != "openai-compatible" or bool(row and row.free)
    return ModelInfo(
        id=model_id,
        name=model_id,
        context_window=spec.context_window,
        max_tokens=spec.max_output_tokens,
        supports_images=spec.supports_images,
        supports_prompt_cache=False,
        # Legacy ModelInfo uses zero-valued slots for unpriced rows and rejects
        # negatives. The picker distinguishes free/unknown via the preset and
        # DiscoveredModel.free; the legacy cost fallback treats unpriced zero
        # slots as unknown rather than blindly displaying a free request.
        # Using the picker's -1 display sentinel here breaks the desktop schema.
        input_price=0.0 if free else row.input_price if row and row.input_price > 0 else 0.0,
        output_price=0.0 if free else row.output_price if row and row.output_price > 0 else 0.0,
        description="User-operated model; limits use server metadata or explicit overrides.",
    )
