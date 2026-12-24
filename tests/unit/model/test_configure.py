"""Tests for the rewritten model/configure.py.

The legacy langchain plumbing (ChatOpenAI/ChatAnthropic/...) is gone:
``configure_model`` now returns a ``ModelConfiguration`` whose ``.spec`` is
the harness ``ModelSpec`` consumed by wire clients, and ``validate_model``
hits the same endpoints as before through a descriptor table.
"""

import asyncio
import json
import time
import zlib
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
import requests
from pydantic import SecretStr

from local_operator.harness.types import (
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    Usage,
)
from local_operator.model.configure import (
    SessionStreamFn,
    build_model_spec,
    calculate_cost,
    configure_model,
    create_stream_fn,
    get_model_info_from_openrouter,
    validate_model,
)
from local_operator.model.registry import ModelInfo
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.failover import FallbackTarget, RetrySettings
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.session.inline_ui import INSTRUCTIONS


@pytest.fixture
def mock_credential_manager(tmp_path):
    """A config ROOT for the store-first key readers.

    Replaces the ``CredentialManager`` MagicMock this used to return: PR2b
    deleted that class and ``configure_model`` now takes ``config_dir``, the
    path its readers resolve a provider-class store row under. The tests here
    assert the resolved SPEC (base URL, sampling defaults), not the key, so an
    empty isolated root is the honest stand-in.
    """
    return tmp_path / "config"


@pytest.fixture
def mock_requests_get():
    # Patch target is ``requests.get``, NOT
    # ``local_operator.model.configure.requests.get``: configure.py imports
    # requests inside ``validate_model`` (it is on the per-session import path
    # and requests costs +2.9 MB / +127 modules there), so the module has no
    # ``requests`` attribute to reach through. Patching the real module works
    # for both binding styles — the function-local import resolves to the same
    # already-patched module object from sys.modules. Every ``@patch`` in this
    # file uses the same target for the same reason.
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"data": [{"id": "test-model"}]}
        yield mock_get


# ---------------------------------------------------------------------------
# configure_model
# ---------------------------------------------------------------------------


def test_configure_model_deepseek(mock_credential_manager, monkeypatch):
    # configure_model's static key now resolves through the shared store-first
    # reader (provider store row, then env, then the legacy file), so the key the
    # test expects is supplied as the ENV leg rather than on the manager.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test_key")
    config = configure_model("deepseek", "deepseek-chat", mock_credential_manager)
    assert config.name == "deepseek-chat"
    assert config.hosting == "deepseek"
    assert config.api_key is not None
    assert config.api_key.get_secret_value() == "test_key"
    assert config.info is not None
    assert config.instance is None  # new engine: streaming via stream_fn
    assert config.spec.provider == "deepseek"
    assert config.spec.model_id == "deepseek-chat"
    assert config.spec.base_url == "https://api.deepseek.com/v1"


def test_configure_model_openai(mock_credential_manager, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test_key")
    config = configure_model("openai", "gpt-4", mock_credential_manager)
    assert config.name == "gpt-4"
    assert config.spec.provider == "openai"
    assert config.spec.base_url == "https://api.openai.com/v1"
    assert config.api_key is not None


def test_configure_model_openai_unknown_model_uses_defaults(mock_credential_manager):
    """Unknown models get sensible ModelSpec defaults, not a KeyError.

    ``max_output_tokens`` is ``0``, and the assertion was ``> 0`` until the
    no-data-is-not-a-cap fix (see ``build_model_spec``): the old seed was
    ``UNKNOWN_MAX_OUTPUT`` (8192), a NUMBER in a field whose contract is "the
    ceiling the PROVIDER publishes". A spec built from that placeholder was
    indistinguishable from a model really stating an 8k cap, and
    ``turn_output_budget`` clamped every router route to it -- a reasoning-heavy
    turn spent all 8192 thinking and returned empty at ``stop_reason='length'``.
    ``0`` is the codebase's no-data value: the budget routes it to the 131072
    policy ceiling, and the picker renders it as "output unknown". The context
    window keeps a positive default, because a window is what compaction needs
    and 0 there would disable it.
    """
    config = configure_model("openai", "gpt-9-turbo-invented", mock_credential_manager)
    assert config.spec.context_window > 0
    assert config.spec.max_output_tokens == 0


def test_configure_model_ollama(mock_credential_manager):
    config = configure_model("ollama", "llama2", mock_credential_manager)
    assert config.spec.base_url == "http://localhost:11434/v1"
    assert config.spec.provider == "ollama"


def test_configure_model_ollama_missing_model(mock_credential_manager):
    with pytest.raises(ValueError) as exc_info:
        configure_model("ollama", "", mock_credential_manager)
    assert "Model is required for ollama hosting" in str(exc_info.value)


def test_configure_model_noop_maps_to_test(mock_credential_manager):
    """Legacy 'noop' hosting resolves to the mock wire (unchanged CLI UX)."""
    config = configure_model("noop", "noop", mock_credential_manager)
    assert config.spec.provider == "test"


def test_configure_model_invalid_hosting(mock_credential_manager):
    with pytest.raises(ValueError) as exc_info:
        configure_model("invalid", "model", mock_credential_manager)
    assert "Unsupported hosting platform: invalid" in str(exc_info.value)


def test_configure_model_missing_hosting(mock_credential_manager):
    with pytest.raises(ValueError) as exc_info:
        configure_model("", "model", mock_credential_manager)
    assert "Hosting is required" in str(exc_info.value)


@pytest.mark.parametrize(
    "hosting, default_model",
    [
        ("openai", "gpt-6.2-sol"),
        ("anthropic", "claude-opus-5-5"),
        ("deepseek", "deepseek-flash"),
        ("kimi", "kimi-k3.1-pro"),
        ("alibaba", "qwen4-max"),
        ("google", "gemini-4-neon"),
        ("mistral", "mistral-large-4"),
        ("openrouter", "anthropic/claude-opus-5.5"),
        ("radient", "auto"),
        ("xai", "grok-4.7"),
    ],
)
def test_configure_model_default_names(hosting: str, default_model: str):
    config = configure_model(hosting, "", None)
    assert config.name == default_model


def test_configure_model_anthropic_spec(mock_credential_manager):
    config = configure_model("anthropic", "claude-3-5-sonnet-latest", mock_credential_manager)
    assert config.spec.provider == "anthropic"
    assert config.spec.base_url == "https://api.anthropic.com"
    # No caller-supplied value, so the per-family sampling policy decides. This
    # model falls through to the OMIT fallback: the app no longer asserts its
    # own 0.2 over a vendor default it never established. DEFAULT_TEMPERATURE
    # remains exported for the explicit-override path.
    assert config.temperature is None


def test_configure_model_anthropic_and_openai_base_url_env_overrides(
    mock_credential_manager, monkeypatch
):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    for ant_provider in ("anthropic", "anthropic-key"):
        assert (
            configure_model(
                ant_provider, "claude-sonnet-5-5", mock_credential_manager
            ).spec.base_url
            == "https://api.anthropic.com"
        )
        assert (
            build_model_spec(ant_provider, "claude-sonnet-5-5").base_url
            == "https://api.anthropic.com"
        )
    for oai_provider in ("openai", "openai-api-key", "openai-device"):
        assert (
            configure_model(oai_provider, "gpt-6.2-sol", mock_credential_manager).spec.base_url
            == "https://api.openai.com/v1"
        )
        assert build_model_spec(oai_provider, "gpt-6.2-sol").base_url == "https://api.openai.com/v1"

    # Valid http/https overrides take effect with trailing slash stripped across
    # canonical providers and all login flavours (including build_model_spec).
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:41234/")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com/v1/")
    for ant_provider in ("anthropic", "anthropic-key"):
        assert (
            configure_model(
                ant_provider, "claude-sonnet-5-5", mock_credential_manager
            ).spec.base_url
            == "http://127.0.0.1:41234"
        )
        assert (
            build_model_spec(ant_provider, "claude-sonnet-5-5").base_url == "http://127.0.0.1:41234"
        )
    for oai_provider in ("openai", "openai-api-key", "openai-device"):
        assert (
            configure_model(oai_provider, "gpt-6.2-sol", mock_credential_manager).spec.base_url
            == "https://proxy.example.com/v1"
        )
        assert (
            build_model_spec(oai_provider, "gpt-6.2-sol").base_url == "https://proxy.example.com/v1"
        )

    # IPv6 loopback URLs remain valid.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://[::1]:8080/")
    assert (
        configure_model("anthropic-key", "claude-sonnet-5-5", mock_credential_manager).spec.base_url
        == "http://[::1]:8080"
    )

    # Non-http(s) or malformed strings are strictly ignored; defaults remain intact.
    for bad in (
        "file:///etc/passwd",
        "ftp://proxy.local",
        "not-a-url",
        "   ",
        "http://bad url",
        "http://:8080",
        "http://127.0.0.1:notaport",
        "http://127.0.0.1:",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://user@127.0.0.1:8080",
        "http://user:pass@127.0.0.1:8080",
        "http://@127.0.0.1:8080",
        "http://127.0.0.1:8080?q=1",
        "http://127.0.0.1:8080?",
        "http://127.0.0.1:8080#frag",
        "http://127.0.0.1:8080#",
        "http://[::1",
    ):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", bad)
        monkeypatch.setenv("OPENAI_BASE_URL", bad)
        assert (
            configure_model("anthropic", "claude-sonnet-5-5", mock_credential_manager).spec.base_url
            == "https://api.anthropic.com"
        )
        assert (
            configure_model(
                "anthropic-key", "claude-sonnet-5-5", mock_credential_manager
            ).spec.base_url
            == "https://api.anthropic.com"
        )
        assert (
            configure_model("openai", "gpt-6.2-sol", mock_credential_manager).spec.base_url
            == "https://api.openai.com/v1"
        )
        assert (
            configure_model("openai-api-key", "gpt-6.2-sol", mock_credential_manager).spec.base_url
            == "https://api.openai.com/v1"
        )


def test_configure_model_openrouter_base_url_env_override_and_api_mode(
    mock_credential_manager, monkeypatch
):
    from local_operator.model.configure import _openrouter_api_mode

    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    assert (
        configure_model("openrouter", "openai/gpt-6.2-sol", mock_credential_manager).spec.base_url
        == "https://openrouter.ai/api/v1"
    )
    assert (
        build_model_spec("openrouter", "openai/gpt-6.2-sol").base_url
        == "https://openrouter.ai/api/v1"
    )

    monkeypatch.setenv("OPENROUTER_BASE_URL", "http://127.0.0.1:41235/v1/")
    assert (
        configure_model("openrouter", "openai/gpt-6.2-sol", mock_credential_manager).spec.base_url
        == "http://127.0.0.1:41235/v1"
    )
    assert (
        build_model_spec("openrouter", "openai/gpt-6.2-sol").base_url == "http://127.0.0.1:41235/v1"
    )

    monkeypatch.setenv("OPENROUTER_BASE_URL", "http://[::1]:8080/v1/")
    assert build_model_spec("openrouter", "openai/gpt-6.2-sol").base_url == "http://[::1]:8080/v1"

    # Radient must not inherit OPENROUTER_BASE_URL.
    assert build_model_spec("radient", "openai/gpt-6.2-sol").base_url != "http://[::1]:8080/v1"

    # Malformed / non-http(s) values fail closed to the official OpenRouter base URL.
    for bad in (
        "file:///etc/passwd",
        "http://user:pw@127.0.0.1:8080/v1",
        "http://127.0.0.1:8080/v1?q=1",
        "http://127.0.0.1:8080/v1#frag",
        "http://127.0.0.1:0/v1",
    ):
        monkeypatch.setenv("OPENROUTER_BASE_URL", bad)
        assert (
            build_model_spec("openrouter", "openai/gpt-6.2-sol").base_url
            == "https://openrouter.ai/api/v1"
        )

    # _openrouter_api_mode defaults safely to chat_completions unless explicitly "responses".
    assert _openrouter_api_mode(None) == "chat_completions"
    assert _openrouter_api_mode({}) == "chat_completions"
    assert _openrouter_api_mode({"providers": {"openrouter": {}}}) == "chat_completions"
    assert (
        _openrouter_api_mode({"providers": {"openrouter": {"api": "chat_completions"}}})
        == "chat_completions"
    )
    assert (
        _openrouter_api_mode({"providers": {"openrouter": {"api": "unknown"}}})
        == "chat_completions"
    )
    assert _openrouter_api_mode({"providers": {"openrouter": {"api": "responses"}}}) == "responses"


def test_configure_model_kimi_base_url(mock_credential_manager):
    config = configure_model("kimi", "moonshot-v1-8k", mock_credential_manager)
    assert config.spec.base_url == "https://api.moonshot.cn/v1"
    assert config.spec.model_id == "moonshot-v1-8k"


def test_configure_model_alibaba_base_url(mock_credential_manager):
    config = configure_model("alibaba", "qwen-plus", mock_credential_manager)
    assert config.spec.base_url == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"


def test_configure_model_with_no_config_root_yields_no_key():
    """configure_model never prompts; missing keys resolve at stream time."""
    config = configure_model("deepseek", "deepseek-chat", None)
    assert config.api_key is None
    assert config.spec.model_id == "deepseek-chat"


def test_configure_model_known_model_pulls_registry_info():
    config = configure_model("google", "gemini-2.0-flash-001", None)
    assert config.info.id == "gemini-2.0-flash-001"
    assert config.spec.context_window == config.info.context_window
    assert config.spec.max_output_tokens == config.info.max_tokens


def test_calculate_cost() -> None:
    model_info = ModelInfo(
        id="test-model",
        name="test-model",
        description="Mock model",
        input_price=1,
        output_price=2,
        recommended=True,
    )
    input_tokens = 1000
    output_tokens = 2000
    expected_cost = (input_tokens / 1_000_000) * model_info.input_price + (
        output_tokens / 1_000_000
    ) * model_info.output_price
    assert calculate_cost(model_info, input_tokens, output_tokens) == pytest.approx(expected_cost)
    assert calculate_cost(model_info, 0, 0) == 0.0


@pytest.fixture
def mock_openrouter_client():
    client = MagicMock()
    mock_model_data = [
        MagicMock(
            id="openai/gpt-4o",
            name="GPT-4o",
            description="Mock description before",
            pricing=MagicMock(prompt=1.0 / 1_000_000, completion=2.0 / 1_000_000),
        ),
        MagicMock(
            id="google/gemini-2.0-flash-001",
            name="Gemini 2.0 Flash",
            description="Mock description",
            pricing=MagicMock(prompt=5.0 / 1_000_000, completion=10.0 / 1_000_000),
        ),
        MagicMock(
            id="anthropic/claude-3-5-sonnet-latest",
            name="Claude 3.5 Sonnet",
            description="Mock description after",
            pricing=MagicMock(prompt=15.0 / 1_000_000, completion=20.0 / 1_000_000),
        ),
    ]
    client.list_models.return_value = MagicMock(data=mock_model_data)
    return client


def test_get_model_info_from_openrouter(mock_openrouter_client):
    model_info = get_model_info_from_openrouter(
        mock_openrouter_client, "google/gemini-2.0-flash-001"
    )
    assert model_info.input_price == 5
    assert model_info.output_price == 10


def test_get_model_info_from_openrouter_no_match(mock_openrouter_client):
    with pytest.raises(
        ValueError, match="Model not found from openrouter models API: non-existent-model"
    ):
        get_model_info_from_openrouter(mock_openrouter_client, "non-existent-model")


def test_configure_model_openrouter_via_client(mock_openrouter_client):
    config = configure_model(
        "openrouter", "google/gemini-2.0-flash-001", None, model_info_client=mock_openrouter_client
    )
    assert config.info.input_price == 5
    assert config.spec.model_id == "google/gemini-2.0-flash-001"


def test_create_stream_fn_returns_callable():
    stream_fn = create_stream_fn(MagicMock(), None)
    assert callable(stream_fn)


@pytest.mark.parametrize(
    "model_id",
    ["gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-sol-2026-10-01", "gpt-6.1-terra", "gpt-6-luna"],
)
def test_discovered_gpt6_uses_responses_and_prompt_cache(model_id: str) -> None:
    spec = build_model_spec("openai", model_id)
    assert spec.supports_responses_api is True
    assert spec.supports_prompt_cache is True


@pytest.mark.parametrize("model_id", ["gpt-6.2-unknown", "gpt-6-unknown"])
def test_unknown_gpt6_variants_do_not_inherit_unverified_capabilities(model_id: str) -> None:
    spec = build_model_spec("openai", model_id)
    assert spec.supports_responses_api is False
    assert spec.supports_prompt_cache is False


@pytest.mark.asyncio
async def test_openai_chat_completions_override_routes_gpt5_to_legacy_endpoint() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            headers={"content-type": "text/event-stream"},
        )

    stream = create_stream_fn(
        MagicMock(),
        {"providers": {"openai": {"api": "chat_completions"}}},
        session_id="session-override",
    )
    await stream._http.aclose()
    stream._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    spec = build_model_spec("openai", "gpt-5.4")
    try:
        client = stream._client_for(spec)
        await _collect_stream(
            client.stream(ChatRequest(model=spec, messages=[Message.user("hi")]), "sk-test")
        )
    finally:
        await stream.close()

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", ["gpt-5.4", "gpt-6.1-sol"])
async def test_session_stream_supplies_stable_prompt_cache_key_to_public_responses(
    tmp_path,
    model_id: str,
) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = request.content
        return httpx.Response(
            200,
            content=(
                b'data: {"type":"response.completed","response":{"id":"resp_1",'
                b'"usage":{"input_tokens":1,"output_tokens":1}}}\n\ndata: [DONE]\n\n'
            ),
            headers={"content-type": "text/event-stream"},
        )

    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(store, {}, session_id="session-cache-key")
    await stream._http.aclose()
    stream._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    spec = build_model_spec("openai", model_id)
    try:
        await _collect_stream(stream(ChatRequest(model=spec, messages=[Message.user("hi")]), None))
    finally:
        await stream.close()
        store.close()

    assert captured["url"] == "https://api.openai.com/v1/responses"
    body = json.loads(captured["body"])
    assert body["prompt_cache_key"] == "session-cache-key"
    assert "prompt_cache_retention" not in body


async def _collect_stream(stream: Any) -> list[Any]:
    return [event async for event in stream]


def _oauth(access: str, account_id: str) -> dict[str, Any]:
    return {
        "access": access,
        "refresh": f"refresh-{access}",
        "expires": 10**15,
        "account_id": account_id,
    }


def _anthropic_usage(used_percent: float) -> UsageReport:
    return UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used=used_percent, limit=100.0, unit="percent"),
                window="5h",
                shared=True,
                resets_at_ms=10**15,
            )
        ],
    )


def _anthropic_tier_capped_usage(five_hour_used: float, fable_used: float) -> UsageReport:
    """Shared 5h headroom beside a fully-spent scoped tier cap.

    This is the shape behind the false "credentials temporarily unavailable":
    the Fable weekly is at 100% but the shared 5-hour window still serves,
    and the model being routed (``claude-opus-5``) never draws on Fable."""
    return UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used=five_hour_used, limit=100.0, unit="percent"),
                window="5h",
                shared=True,
                resets_at_ms=10**15,
            ),
            UsageLimit(
                id="anthropic:7d:fable",
                label="7 day (Fable)",
                amount=UsageAmount(used=fable_used, limit=100.0, unit="percent"),
                window="7d",
                shared=False,
                tier="fable",
                resets_at_ms=10**15,
            ),
        ],
    )


def _anthropic_tier_only_usage(fable_used: float) -> UsageReport:
    """A scoped tier cap with NO shared window reported beside it.

    The F8 shape: the only observation about the account is that its Fable
    weekly is spent. ``usage_health`` for a fable model therefore returns a
    ``scope="model"`` verdict binding the ``fable`` family alone, and nothing
    in the report speaks to what the account can still do for other models.
    """
    return UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:7d:fable",
                label="7 day (Fable)",
                amount=UsageAmount(used=fable_used, limit=100.0, unit="percent"),
                window="7d",
                shared=False,
                tier="fable",
                resets_at_ms=10**15,
            ),
        ],
    )


def _anthropic_tier_spent_shared_remains(extra_used: float, shared_used: float) -> UsageReport:
    """A spent per-tier cap that leaves the account under an ACCOUNT-scope
    verdict while shared quota still remains.

    ``usage_health`` reads the paid extra-usage window (non-shared, non-tier)
    as an ACCOUNT-scope binding, so a high ``extra_used`` drives the account to
    reserve/depleted; but ``shared_tier_saturation`` re-reads the report and
    still sees the shared 5-hour window with headroom. That is the exact
    combination that reaches the ``tier_binding and shared_above_reserve``
    branch inside ``_apply_account_health`` — the "continuing until shared
    windows are exhausted" notice this test exercises. The spent Fable tier
    row supplies ``tier_binding``."""
    return UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used=shared_used, limit=100.0, unit="percent"),
                window="5h",
                shared=True,
                resets_at_ms=10**15,
            ),
            UsageLimit(
                id="anthropic:5h:extra",
                label="5 hour (extra)",
                amount=UsageAmount(used=extra_used, limit=100.0, unit="percent"),
                window="5h",
                shared=False,
                resets_at_ms=10**15,
            ),
            UsageLimit(
                id="anthropic:7d:fable",
                label="7 day (Fable)",
                amount=UsageAmount(used=100.0, limit=100.0, unit="percent"),
                window="7d",
                shared=False,
                tier="fable",
                resets_at_ms=10**15,
            ),
        ],
    )


def _anthropic_model_tier_reserve() -> UsageReport:
    """A MODEL-scope reserve verdict: the tier cap that gates this exact model
    is in reserve while the shared pool is healthy.

    ``usage_health("claude-opus-5")`` keeps only the shared windows plus the
    tier windows whose name appears in the model id, so the Opus weekly (5%
    remaining, in reserve) is the binding limit and — being ``tier`` and not
    ``shared`` — makes ``scope == "model"``. The shared 5-hour window sits at
    10% used (healthy) so it never binds. Paired with
    ``_anthropic_tier_spent_shared_remains`` this yields TWO ``reserve`` verdicts
    on one selector that differ ONLY in scope (``model`` vs ``account``): the
    exact same-state/different-scope case the scoped-token widening exists to
    keep separate. A state-only latch token would collapse both to ``reserve``
    and suppress the second."""
    return UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used=10.0, limit=100.0, unit="percent"),
                window="5h",
                shared=True,
                resets_at_ms=10**15,
            ),
            UsageLimit(
                id="anthropic:7d:opus",
                label="7 day (Opus)",
                amount=UsageAmount(used=95.0, limit=100.0, unit="percent"),
                window="7d",
                shared=False,
                tier="opus",
                resets_at_ms=10**15,
            ),
        ],
    )


@pytest.mark.asyncio
async def test_usage_preflight_rotates_accounts_before_providers(tmp_path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    first = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    second = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(f"{kind}:{text}"))
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return _anthropic_usage(100.0 if access_token == "oauth-a" else 25.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert store.is_blocked(first.id, "anthropic")
        assert not store.is_blocked(second.id, "anthropic")
        selected = await store.get_oauth_access("anthropic", "session-a")
        assert selected is not None and selected.credential_id == second.id
        assert stream._route_state.active is None
        # Rotating to a sibling account is an internal detail and is now silent:
        # the user still gets served on anthropic, so no notice should fire.
        assert not any("trying another anthropic account" in notice for notice in notices)
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_tier_scoped_cap_with_shared_headroom_keeps_the_account_serving(tmp_path) -> None:
    """A spent tier cap is not an exhausted account when shared quota remains.

    The reported incident: every Anthropic account showed a full Fable weekly
    while the shared 5-hour window still had headroom, and preflight treated
    the tier cap as account exhaustion — rotating, then failing over to z.ai
    while usable Anthropic quota sat idle. A tier-scoped binding window that
    the routed model never draws on must leave the account in service until
    the SHARED windows are the ones that run out."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", {"key": "sk-zai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["zai/glm-5.3"]},
            }
        },
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_tier_capped_usage(89.0, 100.0),
        ):
            await stream.preflight_usage(model)

        # The account is neither blocked nor deprioritized, and no failover fires.
        assert not store.is_blocked(account.id, "anthropic")
        assert stream._route_state.active is None
        selected = await store.get_oauth_access("anthropic", "session-a")
        assert selected is not None and selected.credential_id == account.id
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_shared_window_exhaustion_still_rotates_even_with_a_tier_cap(tmp_path) -> None:
    """The tier guard must not mask a genuinely spent shared window.

    When the shared 5-hour window is itself at 100%, the account IS out for
    this model regardless of what the tier caps say, so the sibling rotation
    still happens."""
    store = AuthStore(tmp_path / "auth.db")
    first = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    second = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    session = _session_hashing_to_first_row(2)
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id=session,
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        # First account: shared window spent. Second: plenty of shared headroom.
        if access_token == "oauth-a":
            return _anthropic_tier_capped_usage(100.0, 100.0)
        return _anthropic_tier_capped_usage(20.0, 100.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert store.is_blocked(first.id, "anthropic")
        assert not store.is_blocked(second.id, "anthropic")
        selected = await store.get_oauth_access("anthropic", session)
        assert selected is not None and selected.credential_id == second.id
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_usage_preflight_exhausts_accounts_then_uses_provider_fallback(tmp_path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    first = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    second = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {
                    "default": [
                        {
                            "provider": "anthropic",
                            "model": "claude-opus-5",
                            "effort": "low",
                        },
                        {
                            "provider": "openai",
                            "model": "gpt-5.3-codex",
                            "effort": "high",
                        },
                    ]
                },
            }
        },
        session_id="session-a",
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_usage(100.0),
        ):
            await stream.preflight_usage(model)

        assert store.is_blocked(first.id, "anthropic")
        assert store.is_blocked(second.id, "anthropic")
        assert stream._route_state.active == FallbackTarget("openai/gpt-5.3-codex", "high")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_preflight_fallback_selection_skips_benched_targets(tmp_path) -> None:
    """Quota preflight must not re-pin a fallback the stream driver just
    watched fail.

    The reported annoyance: with the chain's head fallbacks down, every
    message boundary re-selected the FIRST configured fallback, re-pinned it,
    and the stream walk then replayed the whole waterfall — one "provider
    failure" notice and one serial timeout per dead target — before landing
    back on the provider that had been serving. A target benched by
    ``mark_target_failed`` is passed over until its cooldown expires.
    """
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", {"key": "sk-zai", "source": "login"})
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {"default": ["zai/glm-5.3", "openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    try:
        # The stream driver benched zai after it exhausted its provider.
        stream._route_state.mark_target_failed(FallbackTarget("zai/glm-5.3"), cooldown_ms=300_000)

        async def usage_for_access(_client, provider, **_kwargs):
            # Anthropic is the exhausted primary; fallbacks must look usable
            # so the quota-aware skip does not hide the bench preference.
            return _anthropic_usage(100.0 if provider == "anthropic" else 20.0)

        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        # Preflight pinned the SECOND fallback, not the benched head.
        assert stream._route_state.active == FallbackTarget("openai/gpt-5.3-codex")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_preflight_fallback_uses_a_benched_target_when_nothing_else_remains(
    tmp_path,
) -> None:
    """An all-benched chain is still a chain — never "no configured fallback".

    The bench is a preference between working candidates. When every authed
    candidate is benched, the first is returned anyway: reporting a dead end
    to a user who configured several fallbacks would turn a routing hint into
    an outage, and the stream walk owns discovering which bench has expired.
    """
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", {"key": "sk-zai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {"default": ["zai/glm-5.3"]},
            }
        },
        session_id="session-a",
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    try:
        stream._route_state.mark_target_failed(FallbackTarget("zai/glm-5.3"), cooldown_ms=300_000)
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda _client, provider, **_kwargs: _anthropic_usage(
                100.0 if provider == "anthropic" else 20.0
            ),
        ):
            await stream.preflight_usage(model)

        assert stream._route_state.active == FallbackTarget("zai/glm-5.3")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_usage_reserve_can_reduce_effort_without_blocking_account(tmp_path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {
                    "default": [
                        {
                            "provider": "anthropic",
                            "model": "claude-opus-5",
                            "effort": "low",
                        }
                    ]
                },
            }
        },
        session_id="session-a",
    )
    model = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5",
        reasoning=True,
        reasoning_effort="high",
    )

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_usage(95.0),
        ):
            await stream.preflight_usage(model)

        assert not store.is_blocked(account.id, "anthropic")
        assert stream._route_state.active == FallbackTarget("anthropic/claude-opus-5", "low")
    finally:
        await stream.close()
        store.close()


def _session_hashing_to_first_row(row_count: int) -> str:
    """A session id whose crc32 lands the selection order on row index 0.

    ``AuthStore._base_selection_order`` rotates the pool by
    ``crc32(session_id) % len(rows)`` when no sticky credential is set, so a
    fixed literal makes "which account does the walk meet first" an accident
    of the string. These tests need the FIRST-INSERTED account visited first
    for their scenario to exist at all, so the id is derived, not guessed.
    """
    candidates = (f"session-{i}" for i in range(64))
    return next(s for s in candidates if zlib.crc32(s.encode()) % row_count == 0)


@pytest.mark.asyncio
async def test_usage_preflight_demotes_rather_than_blocks_a_reserve_account(tmp_path) -> None:
    """An account in reserve still has quota, so it must never be written into
    the cross-process block table.

    The block preflight used to write lasted until the BINDING window's reset
    — for a seven-day window at 90 % that is a multi-day outage recorded in
    SQLite against an account that could still serve. Reserve is a routing
    preference, so it gets the in-process, self-expiring demotion instead."""
    store = AuthStore(tmp_path / "auth.db")
    first = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    second = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    session = _session_hashing_to_first_row(2)
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id=session,
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return _anthropic_usage(95.0 if access_token == "oauth-a" else 25.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert not store.is_blocked(first.id, "anthropic")
        assert not store.is_blocked(second.id, "anthropic")
        # The preference still holds: the healthy sibling serves next.
        selected = await store.get_oauth_access("anthropic", session)
        assert selected is not None and selected.credential_id == second.id
    finally:
        await stream.close()
        store.close()


def _quota_request(model: ModelSpec) -> ChatRequest:
    return ChatRequest(
        model=model,
        system_blocks=["Synthetic quota fixture prefix"],
        messages=[Message.user("Synthetic quota fixture")],
    )


async def _successful_cache_boundary(
    store: AuthStore, session_id: str, model: ModelSpec, row: Any
) -> Any:
    """A warm fixture needs completed wire success, not a handwritten pointer."""
    from local_operator.providers.clients import AnthropicClient
    from local_operator.providers.failover import stream_with_failover

    request = _quota_request(model)
    initial = store.begin_account_request(session_id, request)
    store.pin_session_credential("anthropic", session_id, row.id)
    events = [
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "synthetic"},
        },
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
    ]
    payload = "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode()
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda wire: httpx.Response(
                    200, content=payload, headers={"Content-Type": "text/event-stream"}
                )
            )
        ) as http:
            client = AnthropicClient(http_client=http)
            result = [
                event
                async for event in stream_with_failover(
                    request,
                    store,
                    {"retry": {"maxRetries": 0, "modelFallback": False}},
                    lambda spec: client,
                    session_id=session_id,
                )
            ]
            assert result[-1].type == "end"
    finally:
        store.end_account_request(session_id, initial)
    return store.begin_account_request(session_id, request)


@pytest.mark.asyncio
async def test_reserve_on_the_sticky_account_keeps_the_session_there(tmp_path) -> None:
    """A reserve verdict is a preference for NEW picks, never an eviction.

    The measured defect: a session sticky to account A (its whole conversation
    cached there) hit a boundary where A read 8% remaining and B was healthy.
    The preflight demoted A process-wide, the cascade dropped A from the tier,
    the session was re-pinned to B and its 150-500k-token prefix was rewritten
    on B at cache-write price — then, 120s later with B also low, back again.
    Now the session stays on A with one info line, and only a FRESH session
    prefers B."""
    store = AuthStore(tmp_path / "auth.db")
    warm = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    cold = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(f"{kind}:{text}"))
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")
    # The session has been transacting on A: that is where its cache is warm.
    account_boundary = None

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return _anthropic_usage(92.0 if access_token == "oauth-a" else 40.0)

    async def boundary() -> None:
        stream.begin_message()
        stream._usage_checked_at = 0.0

    try:
        account_boundary = await _successful_cache_boundary(store, "session-a", model, warm)
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await boundary()
            await stream.preflight_usage(model)

            selected = await store.get_oauth_access(
                "anthropic", "session-a", model_id=model.model_id
            )
            assert selected is not None and selected.credential_id == warm.id
            assert not store.is_blocked(warm.id, "anthropic")
            # Not demoted either: the mark is for a fresh pick the walk is
            # moving off, and this walk moved off nothing.
            assert store._active_demotions("anthropic") == set()
            assert stream._route_state.active is None
            assert notices == [
                "info:anthropic quota low (8% remaining) — staying on this account to keep "
                "the prompt cache warm"
            ]

            # Steady state is silent, and the session still does not move.
            await boundary()
            await stream.preflight_usage(model)
            selected = await store.get_oauth_access(
                "anthropic", "session-a", model_id=model.model_id
            )
            assert selected is not None and selected.credential_id == warm.id
            assert len(notices) == 1

        # A session with nothing cached anywhere still prefers the healthy
        # account: that is what the reserve threshold is FOR.
        fresh = create_stream_fn(
            store,
            {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
            session_id=_session_hashing_to_first_row(2),
        )
        try:
            with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
                await fresh.preflight_usage(model)
            picked = await store.get_oauth_access(
                "anthropic", fresh._session_id, model_id=model.model_id
            )
            assert picked is not None and picked.credential_id == cold.id
        finally:
            await fresh.close()
    finally:
        store.end_account_request("session-a", account_boundary)
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_depleted_on_the_sticky_account_still_moves_the_session(tmp_path) -> None:
    """The one verdict that may move a warm session: at 0% the rewrite is
    unavoidable, so the block is written and the session re-pins to a sibling."""
    store = AuthStore(tmp_path / "auth.db")
    warm = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    cold = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id="session-a",
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")
    store.pin_session_credential("anthropic", "session-a", warm.id)

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return _anthropic_usage(100.0 if access_token == "oauth-a" else 40.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert store.is_blocked(warm.id, "anthropic")
        selected = await store.get_oauth_access("anthropic", "session-a")
        assert selected is not None and selected.credential_id == cold.id
        assert store.session_credential_id("anthropic", "session-a") == cold.id
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_reserve_on_a_fresh_pick_moves_on_and_the_walk_terminates(tmp_path) -> None:
    """A row the walk only just landed on holds nothing cached, so reserve on it
    still steers the walk to a sibling — and the walk must END there.

    The trap: the store keeps a demoted STICKY row in service, and the walk's
    own resolve pinned the session to this fresh pick. Demoting without
    releasing the pin would re-resolve the same row, find it in
    ``attempted_ids``, and return with the session parked on the account it
    meant to leave. Three accounts, the first two in reserve, so the walk has
    to move twice; every probe is counted so a re-probe of the same account
    would show up as a fourth fetch."""
    store = AuthStore(tmp_path / "auth.db")
    first = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    second = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    third = store.upsert_credential("anthropic", _oauth("oauth-c", "account-c"))
    session = _session_hashing_to_first_row(3)
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id=session,
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(f"{kind}:{text}"))
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")
    probed: list[str] = []

    async def usage_for_access(_client, _provider, *, access_token="", **_kwargs):
        probed.append(access_token)
        return _anthropic_usage({"oauth-a": 95.0, "oauth-b": 93.0}.get(access_token, 20.0))

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert probed == ["oauth-a", "oauth-b", "oauth-c"]
        selected = await store.get_oauth_access("anthropic", session)
        assert selected is not None and selected.credential_id == third.id
        assert store._active_demotions("anthropic") == {first.id, second.id}
        assert not store.is_blocked(first.id, "anthropic")
        assert not store.is_blocked(second.id, "anthropic")
        # Silent: fresh-pick rotation is the internal detail it always was.
        assert notices == []
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_reserve_on_the_sticky_account_is_silent_after_the_walk_settles(
    tmp_path,
) -> None:
    """The stay decision is taken against the sticky captured BEFORE the walk,
    so a session whose warm account is reached only after the walk moves off a
    fresh reserve pick is still recognised as warm there — and not demoted.

    Shape: sticky on C (warm). The walk starts on C (sticky first), finds it
    in reserve, and must settle immediately, never touching A or B."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    warm = store.upsert_credential("anthropic", _oauth("oauth-c", "account-c"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id="session-a",
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")
    account_boundary = None
    probed: list[str] = []

    async def usage_for_access(_client, _provider, *, access_token="", **_kwargs):
        probed.append(access_token)
        return _anthropic_usage(94.0 if access_token == "oauth-c" else 20.0)

    try:
        account_boundary = await _successful_cache_boundary(store, "session-a", model, warm)
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert probed == ["oauth-c"]
        selected = await store.get_oauth_access("anthropic", "session-a", model_id=model.model_id)
        assert selected is not None and selected.credential_id == warm.id
        assert store._active_demotions("anthropic") == set()
    finally:
        store.end_account_request("session-a", account_boundary)
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_concurrent_walks_on_one_stream_fn_each_keep_their_own_boundary_sticky(
    tmp_path,
) -> None:
    """Review F2: the boundary sticky is walk-local, not stream-fn state.

    A child session runs on its PARENT's stream fn (``harness/subagent.py``),
    so two boundary walks can interleave on one instance. Shape: no sticky
    yet; the parent's walk hash-picks A (reserve) and its resolve pins the
    session to A, then suspends in the usage fetch. The child's walk enters
    meanwhile, reads the store sticky — now A, the parent's fresh pick — and
    judges A warm. Held on the instance, that reading leaked into the parent's
    walk when it resumed: A compared equal to "its" boundary sticky, so the
    parent settled on a reserve account it had every reason to leave. Kept
    per walk, the parent still sees ``None`` (nothing was warm when it began),
    demotes the fresh pick and moves to B."""
    store = AuthStore(tmp_path / "auth.db")
    low = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    healthy = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    session = _session_hashing_to_first_row(2)
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id=session,
    )
    parent_model = ModelSpec(provider="anthropic", model_id="claude-opus-5")
    child_model = ModelSpec(provider="anthropic", model_id="claude-sonnet-5")
    parent_suspended = asyncio.Event()
    child_done = asyncio.Event()
    probed: list[str] = []

    async def usage_for_access(_client, _provider, *, access_token="", **_kwargs):
        probed.append(access_token)
        if len(probed) == 1:
            # The parent's first probe: park it until the child's whole walk
            # has run, so the child's reading of the sticky is the one the
            # parent would have inherited from a shared attribute.
            parent_suspended.set()
            await child_done.wait()
        return _anthropic_usage(95.0 if access_token == "oauth-a" else 20.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            parent = asyncio.create_task(stream.preflight_usage(parent_model))
            await parent_suspended.wait()
            # The parent's resolve has pinned the session to its fresh pick.
            assert store.session_credential_id("anthropic", session) == low.id

            # The child opens its own boundary on the shared stream fn.
            stream.begin_message()
            await stream.preflight_usage(child_model)
            child_done.set()
            await parent

        # The parent judged A against ITS boundary reading (None): a fresh
        # pick in reserve, so it was demoted and the walk moved on to B.
        selected = await store.get_oauth_access("anthropic", session)
        assert selected is not None and selected.credential_id == healthy.id
        assert store._active_demotions("anthropic") == {low.id}
        assert not store.is_blocked(low.id, "anthropic")
        assert probed == ["oauth-a", "oauth-a", "oauth-b"]
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_a_warm_stay_keeps_the_current_effort(tmp_path) -> None:
    """Review F4: staying on the warm account must not take the same-provider
    lower-effort hop the chain offers. Anthropic drops the cached message
    prefix when the thinking parameters change, so the hop would rewrite the
    very conversation the stay exists to keep warm — the last-account branch
    still takes it (``test_usage_reserve_can_reduce_effort_without_blocking_account``),
    because there nothing else can serve and the per-request saving wins."""
    store = AuthStore(tmp_path / "auth.db")
    warm = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {
                    "default": [
                        {"provider": "anthropic", "model": "claude-opus-5", "effort": "low"}
                    ]
                },
            }
        },
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(f"{kind}:{text}"))
    model = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5",
        reasoning=True,
        reasoning_effort="high",
    )
    account_boundary = None

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return _anthropic_usage(95.0 if access_token == "oauth-a" else 20.0)

    try:
        account_boundary = await _successful_cache_boundary(store, "session-a", model, warm)
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        selected = await store.get_oauth_access("anthropic", "session-a", model_id=model.model_id)
        assert selected is not None and selected.credential_id == warm.id
        # No effort route activated: the request goes out at the effort the
        # conversation is cached under.
        assert stream._route_state.active is None
        assert notices == [
            "info:anthropic quota low (5% remaining) — staying on this account to keep "
            "the prompt cache warm"
        ]
    finally:
        store.end_account_request("session-a", account_boundary)
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_model_tier_reserve_on_the_sticky_account_keeps_the_session_there(
    tmp_path,
) -> None:
    """The model-tier branch (a scoped weekly cap in reserve) keeps the same
    promise as the account-scope one: warm account stays, fresh pick moves."""
    store = AuthStore(tmp_path / "auth.db")
    warm = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    cold = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(f"{kind}:{text}"))
    model = ModelSpec(provider="anthropic", model_id="claude-fable-5")
    account_boundary = None

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return _anthropic_fable_usage(95.0 if access_token == "oauth-a" else 20.0)

    try:
        account_boundary = await _successful_cache_boundary(store, "session-a", model, warm)
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        selected = await store.get_oauth_access("anthropic", "session-a", model_id=model.model_id)
        assert selected is not None and selected.credential_id == warm.id
        assert store._active_demotions("anthropic") == set()
        assert not store.is_blocked(warm.id, "anthropic")
        assert len(notices) == 1 and "staying on this account" in notices[0]
        assert "for claude-fable-5" in notices[0]

        # And a session that is NOT warm on A moves to B (silently).
        fresh = create_stream_fn(
            store,
            {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
            session_id=_session_hashing_to_first_row(2),
        )
        try:
            with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
                await fresh.preflight_usage(model)
            picked = await store.get_oauth_access(
                "anthropic", fresh._session_id, model_id=model.model_id
            )
            assert picked is not None and picked.credential_id == cold.id
        finally:
            await fresh.close()
    finally:
        store.end_account_request("session-a", account_boundary)
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_reserve_account_still_serves_after_the_healthy_sibling_depletes(tmp_path) -> None:
    """The incident this change fixes, replayed end to end.

    One account sits in reserve (95 % of a window used), the other is healthy.
    Preflight steers to the healthy account; later that account genuinely
    exhausts and the 429 path blocks it for its advertised reset. The reserve
    account is now the only thing left — and it MUST serve. When preflight
    recorded reserve as a SQLite block, this exact sequence left the provider
    with four configured credentials and zero usable ones, and every live
    session died with "all credentials not usable" while quota remained."""
    from local_operator.providers.failover import ProviderError

    store = AuthStore(tmp_path / "auth.db")
    reserve = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    healthy = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    session = _session_hashing_to_first_row(2)
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id=session,
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return _anthropic_usage(95.0 if access_token == "oauth-a" else 25.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)
        # The healthy account served and is sticky; now it runs out for real.
        store.rotate_sibling(
            "anthropic",
            session,
            ProviderError(429, "rate limited", retryable=True, retry_after_ms=3 * 3_600_000),
        )
        assert store.is_blocked(healthy.id, "anthropic")

        survivor = await store.get_oauth_access("anthropic", session)
        assert survivor is not None and survivor.credential_id == reserve.id
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_reserve_account_is_not_blocked_when_falling_back_cross_provider(tmp_path) -> None:
    """The no-siblings branch takes the same depleted/reserve split.

    A lone reserve account with a cross-provider fallback used to be blocked
    until its window reset before the session moved to the fallback. The block
    is cross-process, so it also stranded every OTHER session — including ones
    whose fallback chains could not rescue them.

    Crossing the reserve threshold is also no longer a reason to LEAVE the
    provider: the last account still holding spendable quota stays in
    service until it is genuinely at 0%. The fallback is configured so the
    old hop-at-10% behaviour would have pinned openai; staying on anthropic
    is the contract this test now pins."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_usage(95.0),
        ):
            await stream.preflight_usage(model)

        assert not store.is_blocked(account.id, "anthropic")
        assert stream._route_state.active is None
        # Another session (or process) with no fallback still reaches the account.
        access = await store.get_oauth_access("anthropic", "some-other-session")
        assert access is not None and access.credential_id == account.id
    finally:
        await stream.close()
        store.close()


def _anthropic_fable_usage(fable_used: float, five_hour_used: float = 0.0) -> UsageReport:
    """The shape of a Fable request: the scoped weekly is the binding window.

    Shared 5h/7d still apply (they always do), but a Fable model is also gated
    by ``7 day (Fable)``. That is ``scope="model"`` when the Fable window is
    the tightest — the path that used to hop providers without rotating
    siblings."""
    return UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used=five_hour_used, limit=100.0, unit="percent"),
                window="5h",
                shared=True,
                resets_at_ms=10**15,
            ),
            UsageLimit(
                id="anthropic:7d:fable",
                label="7 day (Fable)",
                amount=UsageAmount(used=fable_used, limit=100.0, unit="percent"),
                window="7d",
                shared=False,
                tier="fable",
                resets_at_ms=10**15,
            ),
        ],
    )


def _kimi_usage(used_percent: float) -> UsageReport:
    return UsageReport(
        provider="kimi",
        limits=[
            UsageLimit(
                id="kimi:total",
                label="Total quota",
                amount=UsageAmount(used=used_percent, limit=100.0, unit="percent"),
                shared=True,
                resets_at_ms=10**15,
            )
        ],
    )


@pytest.mark.asyncio
async def test_model_tier_cap_rotates_siblings_before_leaving_the_provider(tmp_path) -> None:
    """A spent Fable weekly is per account, not per provider.

    The reported cascade: primary on ``claude-fable-5``, first Anthropic
    login's Fable window at 100% while siblings still had Fable headroom
    (and every login still had 5h/7d), yet preflight hopped to Kimi because
    ``scope="model"`` skipped sibling rotation. The first account is taken
    out of rotation; the sibling with remaining Fable quota serves; no
    provider failover fires."""
    store = AuthStore(tmp_path / "auth.db")
    first = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    second = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    store.upsert_credential("kimi", _oauth("oauth-kimi", "kimi-a"))
    session = _session_hashing_to_first_row(2)
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["kimi/k3"]},
            }
        },
        session_id=session,
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))
    model = ModelSpec(provider="anthropic", model_id="claude-fable-5")

    async def usage_for_access(_client, provider, *, access_token=None, **_kwargs):
        if provider == "kimi":
            return _kimi_usage(90.0)
        return _anthropic_fable_usage(100.0 if access_token == "oauth-a" else 16.0)

    account_boundary = store.begin_account_request(session, _quota_request(model))
    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        # The spent Fable weekly takes the first account out of rotation FOR
        # FABLE — a family-scoped block, not an account-wide one: the shared
        # 5h/7d windows still serve other families, so an opus resolve must
        # still see the row (the defect this guards: "all credentials
        # unusable" on a pool whose only spent window was Fable's).
        assert store.is_blocked_for_model(first.id, "anthropic", "claude-fable-5")
        assert not store.is_blocked(first.id, "anthropic")
        assert not store.is_blocked_for_model(first.id, "anthropic", "claude-opus-4-8")
        assert not store.is_blocked(second.id, "anthropic")
        selected = await store.get_oauth_access("anthropic", session, model_id=model.model_id)
        assert selected is not None and selected.credential_id == second.id
        opus = await store.get_oauth_access("anthropic", session, model_id="claude-opus-4-8")
        assert opus is not None  # the family-blocked account still serves opus
        assert stream._route_state.active is None
        # Sibling rotation is silent now — an internal detail, not a transcript event.
        assert not any("trying another anthropic account" in notice for notice in notices)
    finally:
        store.end_account_request(session, account_boundary)
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_last_account_in_reserve_stays_on_the_provider(tmp_path) -> None:
    """Reserve is a preference between siblings, not a hop to the next provider.

    One Anthropic account at 5% remaining, chain next is Kimi at 10% remaining
    then a maxed Qwen then Grok. The old policy pinned Kimi the moment the
    last Anthropic account crossed the 10% threshold, then pinned past Kimi
    for the same reason. Spendable quota on the current provider must be
    emptied before the cascade moves."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("kimi", _oauth("oauth-kimi", "kimi-a"))
    store.upsert_credential("xai", _oauth("oauth-xai", "xai-a"))
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {
                    "default": ["kimi/k3", "alibaba-token-plan/qwen3.8-max", "xai/grok-4.6"]
                },
            }
        },
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(f"{kind}:{text}"))
    model = ModelSpec(provider="anthropic", model_id="claude-fable-5")

    async def usage_for_access(_client, provider, *, access_token=None, **_kwargs):
        if provider == "kimi":
            return _kimi_usage(90.0)
        if provider == "xai":
            return _kimi_usage(0.0)
        return _anthropic_fable_usage(95.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert not store.is_blocked(account.id, "anthropic")
        assert stream._route_state.active is None
        selected = await store.get_oauth_access("anthropic", "session-a")
        assert selected is not None and selected.credential_id == account.id
        assert any("continuing until anthropic quota is exhausted" in n for n in notices)
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_quota_notice_is_deduped_to_one_per_state_transition(tmp_path) -> None:
    """The user hears about a quota CHANGE, not the same line every message.

    Preflight runs on every user-message boundary, so a persistent low/exhausted
    verdict recurs on every message the user sends. Before the dedup latch that
    echoed the identical "quota low"/"quota exhausted" line forever. The
    contract now: announce once per state TRANSITION per provider/model —
    silent while a state holds, a fresh line when it changes, and a fresh line
    again after a recovery resets the latch. This is the real-execution evidence
    for that behaviour, driving successive boundaries through the account-scope
    ``_apply_account_health`` path (single account, no configured fallback)."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    # A knob the mocked usage endpoint reads, so each boundary can present a
    # different quota shape without re-patching.
    used_percent = {"value": 95.0}

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return _anthropic_usage(used_percent["value"])

    async def boundary() -> None:
        # Simulate a fresh user message far enough apart that the 60s TTL memo
        # (which only dedupes the several requests ONE message makes) does not
        # itself swallow the check — resetting the memo clock is what a real
        # inter-message gap does.
        stream.begin_message()
        stream._usage_checked_at = 0.0

    reserve_line = "continuing until anthropic quota is exhausted"
    depleted_line = "no configured fallback is available"
    recovered_line = "account quota recovered"

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            # 1) First slide to low (reserve, 5% remaining): one notice.
            used_percent["value"] = 95.0
            await boundary()
            await stream.preflight_usage(model)
            assert sum(reserve_line in n for n in notices) == 1

            # 2) Still low on the next boundary: silent — no duplicate line.
            await boundary()
            await stream.preflight_usage(model)
            assert sum(reserve_line in n for n in notices) == 1

            # 3) low -> exhausted is a real transition: a second, different line.
            used_percent["value"] = 100.0
            await boundary()
            await stream.preflight_usage(model)
            assert sum(depleted_line in n for n in notices) == 1
            assert store.is_blocked(account.id, "anthropic")

            # 4) Recovery (healthy) clears the latch via the blocked-account
            #    re-probe, so the exhausted verdict is no longer "already said".
            used_percent["value"] = 0.0
            await boundary()
            await stream.preflight_usage(model)
            assert sum(recovered_line in n for n in notices) == 1
            assert not store.is_blocked(account.id, "anthropic")

            # 5) Sliding back to low AFTER recovery is a genuine new transition:
            #    it re-announces rather than being deduped against step 1.
            used_percent["value"] = 95.0
            await boundary()
            await stream.preflight_usage(model)
            assert sum(reserve_line in n for n in notices) == 2
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_tier_spent_shared_remains_notice_is_deduped_across_boundaries(tmp_path) -> None:
    """The "continuing until shared windows are exhausted" line is announced
    once, then silent while the condition holds.

    ``_apply_account_health`` reaches this branch when a per-tier cap is spent
    (Fable at 100%) but the shared window still has headroom. Preflight runs on
    every message boundary, so before the dedup this notice recurred on every
    message — the per-boundary spam this PR eliminates. Two same-provider
    accounts skip the ``not siblings`` guards so the tier-spent branch is the
    one that fires. Real execution: repeated boundaries, one notice."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    async def boundary() -> None:
        stream.begin_message()
        stream._usage_checked_at = 0.0

    tier_spent_line = "continuing until shared windows are exhausted"
    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_a, **_k: _anthropic_tier_spent_shared_remains(95.0, 50.0),
        ):
            for _ in range(4):
                await boundary()
                await stream.preflight_usage(model)
        # One line on the first boundary, silent on the three that follow.
        assert sum(tier_spent_line in n for n in notices) == 1
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_distinct_quota_conditions_on_one_selector_do_not_alias(tmp_path) -> None:
    """Two quota conditions that share a STATE but differ in SCOPE each get their
    own single announcement rather than masking each other.

    This is the guard for the scoped-token widening specifically, so the two
    conditions are chosen to be indistinguishable to the PRE-fix state-only
    latch: BOTH read ``health.state == "reserve"``, and differ ONLY in scope.

    - Phase 1 (``tier-spent``): a spent extra-usage window drives an
      ACCOUNT-scope reserve verdict while the shared 5-hour window still has
      headroom → the ``tier-spent:reserve`` "continuing until shared windows are
      exhausted" line.
    - Phase 2 (``model-reserve``): the Opus weekly tier cap that gates this exact
      model is in reserve while the shared pool is healthy → a MODEL-scope reserve
      verdict and the ``model:reserve`` "for <model> — staying on this account to
      keep the prompt cache warm" line (the session is already sticky to this
      account from phase 1, so a reserve verdict keeps it there).

    Under the fix both are announced once (tokens ``tier-spent:reserve`` and
    ``model:reserve`` are distinct). Under the bug — a token that encoded only
    ``health.state`` — both would collapse to a single ``"reserve"`` entry and the
    SECOND would be wrongly suppressed. A regression guard whose two conditions
    differed in state (as an earlier version of this test did) stays green even
    against that bug, so it proved nothing; keeping the state fixed is the whole
    point. See ``test_state_only_quota_token_would_alias_distinct_scopes`` for the
    companion that pins the bug direction by forcing a state-only token.

    Two same-provider accounts are configured so a sibling exists (the shape
    under which phase 2 takes the model-tier stay-on-sticky branch rather than
    the lone-account one), and so the account-scope tier-spent branch is
    reachable."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    # A knob the mocked endpoint reads so each boundary presents a different
    # quota shape. Both shapes read ``reserve`` — only the SCOPE differs.
    phase = {"value": "tier-spent"}

    def report_for_phase(*_a, **_k):
        if phase["value"] == "tier-spent":
            # Extra window spent (account-scope reserve) while the shared 5-hour
            # window still holds headroom → the account-scope tier-spent branch.
            return _anthropic_tier_spent_shared_remains(95.0, 50.0)
        # Opus weekly cap in reserve, shared pool healthy → model-scope reserve.
        return _anthropic_model_tier_reserve()

    async def boundary() -> None:
        stream.begin_message()
        stream._usage_checked_at = 0.0

    tier_spent_line = "continuing until shared windows are exhausted"
    model_reserve_line = "for claude-opus-5 — staying on this account to keep the prompt cache warm"
    account_boundary = None
    try:
        account_boundary = await _successful_cache_boundary(
            store, "session-a", model, store.list_credentials("anthropic")[0]
        )
        with patch("local_operator.providers.usage.fetch_usage", side_effect=report_for_phase):
            # 1) The account-scope (tier-spent) reserve condition announces once
            #    and stays quiet across a second identical boundary.
            phase["value"] = "tier-spent"
            await boundary()
            await stream.preflight_usage(model)
            await boundary()
            await stream.preflight_usage(model)
            assert sum(tier_spent_line in n for n in notices) == 1

            # 2) A DIFFERENT-SCOPE reserve condition (model-tier) on the SAME
            #    selector and the SAME state is announced too — the scoped tokens
            #    keep the two conditions from aliasing where a state-only token
            #    (``reserve``) would have suppressed this second line.
            phase["value"] = "model-reserve"
            await boundary()
            await stream.preflight_usage(model)
            assert sum(model_reserve_line in n for n in notices) == 1
            # The earlier condition's single announcement is untouched.
            assert sum(tier_spent_line in n for n in notices) == 1
    finally:
        store.end_account_request("session-a", account_boundary)
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_state_only_quota_token_would_alias_distinct_scopes(tmp_path) -> None:
    """Pins the DIRECTION of the aliasing bug the scoped tokens fix.

    Same two same-state/different-scope reserve conditions as
    ``test_distinct_quota_conditions_on_one_selector_do_not_alias``, but the
    latch's per-condition ``token`` is monkeypatched back to a bare
    ``health.state`` — the PRE-fix behaviour. With that collapse the second
    condition (model-scope reserve) shares the first's ``"reserve"`` entry and is
    wrongly suppressed, so only ONE line is heard. This is the failure the
    strengthened guard above must be able to catch: if the production code ever
    regresses to a state-only token, the guard flips red instead of staying
    green. Together the two tests bracket the bug — one proves the fix announces
    both, this one proves the bug would silence the second."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    # Re-derive the state-only token from the announcement text so the shim needs
    # no access to ``health`` here: both conditions in this scenario are reserve,
    # so a state-only latch keys every one of them on the single token "reserve".
    original = stream._announce_quota_change

    async def state_only_token(selector, token, text, kind="warning"):
        # The bug: collapse the scoped token (``tier-spent:reserve`` /
        # ``model:reserve``) back to the state alone, so distinct conditions on
        # one selector alias onto a single latch entry.
        return await original(selector, "reserve", text, kind)

    stream._announce_quota_change = state_only_token  # type: ignore[method-assign]

    phase = {"value": "tier-spent"}

    def report_for_phase(*_a, **_k):
        if phase["value"] == "tier-spent":
            return _anthropic_tier_spent_shared_remains(95.0, 50.0)
        return _anthropic_model_tier_reserve()

    async def boundary() -> None:
        stream.begin_message()
        stream._usage_checked_at = 0.0

    tier_spent_line = "continuing until shared windows are exhausted"
    model_reserve_line = "for claude-opus-5 — staying on this account to keep the prompt cache warm"
    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=report_for_phase):
            phase["value"] = "tier-spent"
            await boundary()
            await stream.preflight_usage(model)
            assert sum(tier_spent_line in n for n in notices) == 1

            phase["value"] = "model-reserve"
            await boundary()
            await stream.preflight_usage(model)
            # The bug in action: same "reserve" token as phase 1, so the
            # model-scope line is swallowed. This assertion documents the wrong
            # behaviour the scoped tokens prevent.
            assert sum(model_reserve_line in n for n in notices) == 0
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_preflight_skips_a_depleted_fallback_provider(tmp_path) -> None:
    """A maxed fallback is not a place to land.

    Anthropic genuinely exhausted, Kimi at 10% remaining, Qwen at 100%. The
    cascade must pin Kimi (spendable reserve) rather than Qwen (already
    empty) or hopping past Kimi because 10% looks like a reason to leave."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("kimi", _oauth("oauth-kimi", "kimi-a"))
    store.upsert_credential("xai", _oauth("oauth-xai", "xai-a"))
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["kimi/k3", "xai/grok-4.6"]},
            }
        },
        session_id="session-a",
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    async def usage_for_access(_client, provider, **_kwargs):
        if provider == "anthropic":
            return _anthropic_usage(100.0)
        if provider == "kimi":
            return _kimi_usage(90.0)
        return _kimi_usage(100.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert stream._route_state.active == FallbackTarget("kimi/k3")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_preflight_skips_a_fully_spent_fallback_to_the_next_usable(tmp_path) -> None:
    """When the chain's head fallback is at 0%, land on the next that isn't."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("kimi", _oauth("oauth-kimi", "kimi-a"))
    store.upsert_credential("xai", _oauth("oauth-xai", "xai-a"))
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["kimi/k3", "xai/grok-4.6"]},
            }
        },
        session_id="session-a",
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    async def usage_for_access(_client, provider, **_kwargs):
        if provider == "anthropic":
            return _anthropic_usage(100.0)
        if provider == "kimi":
            return _kimi_usage(100.0)
        return _kimi_usage(20.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert stream._route_state.active == FallbackTarget("xai/grok-4.6")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_one_boundary_walk_probes_each_fallback_provider_once(tmp_path) -> None:
    """Review F7: the fallback quota memo belongs to the WALK, not the call.

    Three exhausted Anthropic accounts make preflight rotate three times, and
    each rotation consults the fallback chain. With the memo scoped per call,
    every rotation re-hit Kimi's and Z.AI's usage endpoints — six network
    probes to answer a question whose answer cannot change inside one
    boundary, against endpoints that rate-limit per source IP. One probe per
    provider+model now serves the whole walk, and the route it picks is
    unchanged.
    """
    store = AuthStore(tmp_path / "auth.db")
    for suffix in ("a", "b", "c"):
        store.upsert_credential("anthropic", _oauth(f"oauth-{suffix}", f"account-{suffix}"))
    store.upsert_credential("kimi", {"key": "sk-kimi", "source": "login"})
    store.upsert_credential("zai", {"key": "sk-zai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["kimi/k3", "zai/glm-5.3"]},
            }
        },
        session_id=_session_hashing_to_first_row(3),
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")
    probed: list[str] = []

    async def usage_for_access(_client, provider, **_kwargs):
        probed.append(provider)
        if provider == "anthropic":
            return _anthropic_usage(100.0)  # every account spent: rotate
        if provider == "kimi":
            return _kimi_usage(100.0)  # depleted: the walk continues past it
        return _kimi_usage(20.0)  # zai has headroom and takes the route

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        assert probed.count("kimi") == 1
        assert probed.count("zai") == 1
        # The saving must not have changed where the session lands.
        assert stream._route_state.active == FallbackTarget("zai/glm-5.3")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_a_tier_depletion_leaves_other_models_on_the_account(tmp_path) -> None:
    """Review F8: a spent model-tier window must not strand other models.

    Three accounts whose ONLY reported window is a ``7 day (Fable)`` cap at
    100%. Routing ``claude-fable-5`` is therefore a pure model-tier
    depletion: nothing observed says these accounts cannot serve
    ``claude-opus-5``. The verdict is recorded as a ``model:fable``-scoped
    block (see ``_write_quota_block``), so Fable stops and opus keeps every
    account. An account-wide block here is the regression this pins — it
    would take the pool out of service for every model until the Fable
    weekly reset, days away.
    """
    store = AuthStore(tmp_path / "auth.db")
    rows = [
        store.upsert_credential("anthropic", _oauth(f"oauth-{s}", f"account-{s}"))
        for s in ("a", "b", "c")
    ]
    store.upsert_credential("kimi", {"key": "sk-kimi", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["kimi/k3"]},
            }
        },
        session_id=_session_hashing_to_first_row(3),
    )

    async def usage_for_access(_client, provider, **_kwargs):
        if provider == "anthropic":
            return _anthropic_tier_only_usage(100.0)
        return _kimi_usage(20.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-fable-5"))

        for row in rows:
            # Never account-wide: that is what strands the other models.
            assert not store.is_blocked(row.id, "anthropic")
            assert not store.is_blocked_for_model(row.id, "anthropic", "claude-opus-5")
        # Opus still resolves on this provider rather than falling to Kimi.
        opus = await store.get_oauth_access("anthropic", "session-opus", model_id="claude-opus-5")
        assert opus is not None
        # The Fable cap itself is still honoured on the rotated accounts.
        assert any(
            store.is_blocked_for_model(row.id, "anthropic", "claude-fable-5") for row in rows
        )
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_fallback_quota_is_unknown_when_an_oauth_account_is_omitted(tmp_path) -> None:
    """One unread OAuth sibling prevents a provider-wide depleted verdict.

    ``list_oauth_accesses`` omits refresh failures. If the one access it does
    return is at 0%, the missing row is still UNKNOWN — not proof that every
    account is depleted (agent review F1)."""
    store = AuthStore(tmp_path / "auth.db")
    first = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    second = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    stream = create_stream_fn(store, {"retry": {"usageAwareFallback": True}})

    access = await store.get_oauth_access("anthropic", "session-a")
    assert access is not None
    survivor = first if access.credential_id == first.id else second

    try:
        with (
            patch.object(store, "list_oauth_accesses", return_value=[access]),
            patch(
                "local_operator.providers.usage.fetch_usage",
                side_effect=lambda *_args, **_kwargs: _anthropic_usage(100.0),
            ),
        ):
            verdict = await stream._provider_quota_availability(
                "anthropic", "claude-opus-5", reserve_percent=10, cache={}
            )

        assert survivor.id in {first.id, second.id}
        assert verdict == "unknown"
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_reserve_only_pool_settles_back_from_a_pinned_fallback(tmp_path) -> None:
    """After every sibling is checked, reserve quota wins over the old pin.

    Both Anthropic accounts have 5% Fable quota. The previous fallback must
    clear after the second probe; attempted accounts are not counted as fresh
    siblings that send the walk around once more (agent review F2)."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "usageReservePercent": 10}},
        session_id=_session_hashing_to_first_row(2),
    )
    model = ModelSpec(provider="anthropic", model_id="claude-fable-5")
    stream._primary_selector = "anthropic/claude-fable-5"
    await stream._route_state.activate(FallbackTarget("kimi/k3"), "previous failure", cooldown_ms=0)
    # Permit the boundary probe of the primary while retaining the active pin.
    stream._route_state.primary_retry_at_ms = 0

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_fable_usage(95.0),
        ):
            await stream.preflight_usage(model)

        # Preflight arms a one-shot probe instead of clearing ahead of wire proof.
        assert stream._route_state.active == FallbackTarget("kimi/k3")
        assert stream._route_state.primary_probe_pending is True
        assert stream._route_state.primary_probe_reason == "primary model still has quota"

        served: list[str] = []

        class _OkClient:
            async def stream(self, req: ChatRequest, _key: str | None, **_kwargs: Any):
                served.append(f"{req.model.provider}/{req.model.model_id}")
                yield StreamEndEvent(stop_reason="stop", usage=Usage())

        stream._client_for = lambda _spec: _OkClient()  # type: ignore[method-assign]
        async for _ in stream(ChatRequest(model=model, messages=[Message.user("hi")]), None):
            pass

        assert served == ["anthropic/claude-fable-5"]
        assert stream._route_state.active is None
        assert stream._route_state.primary_probe_pending is False
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_blocked_depleted_oauth_does_not_hide_healthy_api_key(tmp_path) -> None:
    """Availability follows the credential tier routing will actually use.

    A blocked OAuth row is still enumerated for usage and reports 0%, but the
    wire cascade falls through to the API key. Its healthy report prevents the
    provider from being skipped (agent review F4)."""
    store = AuthStore(tmp_path / "auth.db")
    oauth = store.upsert_credential("kimi", _oauth("oauth-kimi", "kimi-a"))
    store.block_credential(oauth.id, "kimi", block_ms=60_000)
    api = store.upsert_credential("kimi", {"key": "sk-kimi", "source": "login"})
    stream = create_stream_fn(store, {"retry": {"usageAwareFallback": True}})

    selected = await store.get_oauth_access("kimi", "session-a", read_only=True)
    assert selected is not None and selected.credential_id == api.id

    async def usage_for_access(_client, provider, *, access_token=None, api_key=None, **_kwargs):
        assert provider == "kimi"
        return _kimi_usage(100.0 if access_token else 20.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            verdict = await stream._provider_quota_availability(
                "kimi", "k3", reserve_percent=10, cache={}
            )

        assert verdict == "usable"
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_depleted_selected_api_key_does_not_hide_an_unprobed_sibling(tmp_path) -> None:
    """One empty key is not proof every key on the provider is empty.

    The credential store exposes only the selected secret. When another API
    key row exists, a depleted selected key therefore fails open so the stream
    rotation can reach the sibling instead of skipping the provider (review
    F5)."""
    store = AuthStore(tmp_path / "auth.db")
    first = store.upsert_credential("kimi", {"key": "sk-empty", "source": "login"})
    second = store.upsert_credential("kimi", {"key": "sk-funded", "source": "login"})
    session = _session_hashing_to_first_row(2)
    stream = create_stream_fn(store, {"retry": {"usageAwareFallback": True}}, session_id=session)

    selected = await store.get_oauth_access("kimi", session, read_only=True)
    assert selected is not None and selected.credential_id == first.id

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _kimi_usage(100.0),
        ):
            verdict = await stream._provider_quota_availability(
                "kimi", "k3", reserve_percent=10, cache={}
            )

        assert second.id != selected.credential_id
        assert verdict == "unknown"
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_transport_fallback_cooldown_skips_quota_probe(tmp_path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True}},
        session_id="session-a",
    )
    stream._primary_selector = "anthropic/claude-opus-5"
    await stream._route_state.activate(
        FallbackTarget("openai/gpt-5.3-codex"),
        "provider failure",
        cooldown_ms=60_000,
    )
    model = ModelSpec(provider="anthropic", model_id="claude-opus-5")

    try:
        with patch("local_operator.providers.usage.fetch_usage") as fetch:
            await stream.preflight_usage(model)
        fetch.assert_not_called()
        assert stream._route_state.active == FallbackTarget("openai/gpt-5.3-codex")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_withdraw_fallback_clears_the_route_and_reopens_the_quota_probe(
    tmp_path,
) -> None:
    """An explicit re-selection ends the rescue route, whatever the cooldown says.

    The selector-driven clear in ``preflight_usage`` never fires for a
    same-model re-selection, so the session tells the stream fn directly. Two
    things must move: the pinned route (including its cooldown — the user's
    choice outranks the backoff that pinned the fallback), and the quota memo,
    so the next boundary re-probes the primary instead of trusting the reading
    that caused the pin. Silent: the owning session already announced this
    withdrawal, so no settle edge fires here.
    """
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True}},
        session_id="session-a",
    )
    stream._primary_selector = "anthropic/claude-opus-5"
    await stream._route_state.activate(
        FallbackTarget("openai/gpt-5.3-codex"),
        "provider failure",
        cooldown_ms=3_600_000,  # an hour of cooldown must not survive the withdrawal
    )
    settles: list[Any] = []
    # Installed AFTER the pin: ``activate`` settles the pin itself, and the
    # assertion below is that the WITHDRAWAL adds nothing to this list.
    stream._route_state.on_settle = lambda target, reason: settles.append((target, reason))
    # A fresh quota reading just pinned the fallback; the withdrawal must not
    # inherit it.
    stream._usage_checked_selector = "anthropic/claude-opus-5"
    stream._usage_checked_at = time.monotonic()

    try:
        stream.withdraw_fallback()
        assert stream._route_state.active is None
        assert stream._route_state.primary_retry_due()  # cooldown gone with the pin
        assert stream._usage_checked_at == 0.0  # memo reset: next boundary re-probes
        assert settles == []  # silent — the session owns this announcement
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_startup_preflight_recovers_a_blocked_account_that_still_has_quota(
    tmp_path,
) -> None:
    """A block is a stale verdict, not ground truth — re-probe before failover.

    The all-blocked branch used to fail over to another provider without ever
    asking whether the blocked accounts had come back to life. A window reset
    (or a block written for a tier cap the current model does not draw on)
    leaves live quota stranded behind the backoff. The blocked account is
    re-probed, found healthy, unblocked, and kept in service — no failover."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.block_credential(account.id, "anthropic", block_ms=60_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_usage(25.0),
        ) as fetch:
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))
        fetch.assert_called()
        # The recovered account serves again; no provider failover.
        assert not store.is_blocked(account.id, "anthropic")
        assert stream._route_state.active is None
        assert any("recovered" in notice for notice in notices)
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_startup_preflight_fails_over_only_when_every_account_is_exhausted(
    tmp_path,
) -> None:
    """The re-probe confirms exhaustion before the provider fallback fires.

    With every account still genuinely at 100%, recovery finds no usable
    login, the block is stood back up, and only then does the session move to
    the configured cross-provider fallback."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.block_credential(account.id, "anthropic", block_ms=60_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_usage(100.0),
        ) as fetch:
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))
        fetch.assert_called()
        assert store.is_blocked(account.id, "anthropic")
        assert stream._route_state.active == FallbackTarget("openai/gpt-5.3-codex")
        assert notices == [
            "anthropic quota exhausted (0% remaining) — falling back to openai/gpt-5.3-codex"
        ]
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_blocked_recovery_probes_run_bounded_and_concurrently(tmp_path) -> None:
    """The recovery walk probes blocked rows in bounded waves, not serially.

    The serial walk was a network train on the time-to-usable path (a refresh
    plus a usage GET per row, one after another), and it is what generated the
    self-inflicted 429 burst whose backoff then poisoned the next boot. The
    bound matters as much as the concurrency: Anthropic/OpenAI rate-limit the
    usage endpoint per source IP regardless of account, so an unbounded gather
    would just make the burst faster. Asserting the PEAK is the regression
    guard against someone later "optimizing" the cap away."""
    store = AuthStore(tmp_path / "auth.db")
    rows = [
        store.upsert_credential("anthropic", _oauth(f"oauth-{i}", f"acct-{i}")) for i in range(6)
    ]
    for row in rows:
        store.block_credential(row.id, "anthropic", block_ms=60_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )

    inflight = 0
    peak = 0

    async def fetch(*_args: Any, **kwargs: Any) -> Any:
        nonlocal inflight, peak
        token = str(kwargs.get("access_token") or kwargs.get("api_key"))
        if not token.startswith("oauth-"):
            return _anthropic_usage(100.0)
        inflight += 1
        peak = max(peak, inflight)
        await asyncio.sleep(0)  # yield so siblings can overlap
        inflight -= 1
        return _anthropic_usage(100.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=fetch):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))
        assert peak > 1, "probes ran serially — the walk is still a network train"
        assert peak <= stream.USAGE_RECOVERY_PROBE_CONCURRENCY
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_blocked_recovery_verdict_follows_row_order_not_completion_order(
    tmp_path,
) -> None:
    """Concurrency must not turn "first definite verdict" into a race.

    ``asyncio.gather`` preserves result order, and the walk scans that ordered
    list — so the winner is the first row, not the fastest responder. Here the
    LAST row answers first; picking it would mis-attribute the recovery and
    pin the session to an account chosen by network timing."""
    store = AuthStore(tmp_path / "auth.db")
    rows = [
        store.upsert_credential("anthropic", _oauth(f"oauth-{i}", f"acct-{i}")) for i in range(3)
    ]
    for row in rows:
        store.block_credential(row.id, "anthropic", block_ms=60_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )

    async def fetch(*_args: Any, **kwargs: Any) -> Any:
        token = str(kwargs.get("access_token") or kwargs.get("api_key"))
        if not token.startswith("oauth-"):
            return _anthropic_usage(100.0)
        # Earlier rows are SLOWER, so completion order is the reverse of row
        # order and a completion-order bug would settle on oauth-2.
        index = int(token.rsplit("-", 1)[1])
        for _ in range((3 - index) * 4):
            await asyncio.sleep(0)
        return _anthropic_usage(25.0)  # every row is healthy

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=fetch):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))
        # The FIRST row recovered; its siblings keep their blocks.
        assert not store.is_blocked(rows[0].id, "anthropic")
        assert store.is_blocked(rows[1].id, "anthropic")
        assert store.is_blocked(rows[2].id, "anthropic")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_blocked_recovery_does_not_reserve_rows_it_never_probed(tmp_path) -> None:
    """Only rows in a LAUNCHED wave are recorded as judged.

    ``attempted_ids`` is the walk's termination guarantee, but reserving the
    unprobed tail up front would retire — for the whole boundary — credentials
    nobody ever looked at. With a verdict found in the first wave, the later
    rows must remain un-probed AND un-reserved."""
    store = AuthStore(tmp_path / "auth.db")
    rows = [
        store.upsert_credential("anthropic", _oauth(f"oauth-{i}", f"acct-{i}")) for i in range(6)
    ]
    for row in rows:
        store.block_credential(row.id, "anthropic", block_ms=60_000)
    stream = create_stream_fn(
        store, {"retry": {"usageAwareFallback": True}}, session_id="session-a"
    )

    probed: list[str] = []

    def fetch(*_args: Any, **kwargs: Any) -> Any:
        token = str(kwargs.get("access_token") or kwargs.get("api_key"))
        probed.append(token)
        return _anthropic_usage(25.0)  # healthy: the first wave settles it

    attempted: set[int] = set()
    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=fetch):
            recovered = await stream._recover_blocked_accounts(
                ModelSpec(provider="anthropic", model_id="claude-opus-5"),
                "anthropic",
                rows,
                RetrySettings.from_settings({"retry": {"usageAwareFallback": True}}),
                attempted,
            )
        assert recovered is not None
        bound = stream.USAGE_RECOVERY_PROBE_CONCURRENCY
        assert len(probed) <= bound, "probed beyond the first wave"
        # The tail was never probed, so it must still be a candidate later.
        assert attempted == {row.id for row in rows[:bound]}
        for row in rows[bound:]:
            assert row.id not in attempted
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_preflight_reads_each_account_usage_once_per_boundary(tmp_path) -> None:
    """One boundary asks one account's usage endpoint exactly once.

    Eight requests to one provider's usage endpoint in a single boot is the
    defect behind the self-inflicted 429s. The walk carries two memos already
    — ``attempted_ids`` (rows judged) and ``quota_cache`` (provider+model
    verdicts) — and NEITHER dedupes the underlying per-account report: a
    fallback chain that lists the walk's own provider re-enumerates accounts
    the primary probe already read. This is that regression guard."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "acct-a"))
    store.block_credential(account.id, "anthropic", block_ms=0)  # unblocked
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                # Lists anthropic itself, so the fallback scan re-enumerates
                # the very account the primary probe just read.
                "fallbackChains": {"default": ["anthropic/claude-fable-5"]},
            }
        },
        session_id="session-a",
    )

    calls: list[str] = []

    def fetch(*_args: Any, **kwargs: Any) -> Any:
        calls.append(str(kwargs.get("access_token") or kwargs.get("api_key")))
        return _anthropic_usage(92.0)  # reserve: drives the fallback scan

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=fetch):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))
        assert calls.count("oauth-a") == 1, f"account probed {calls.count('oauth-a')}x: {calls}"
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_recovery_wave_prefers_a_usable_sibling_over_an_earlier_depleted_one(
    tmp_path,
) -> None:
    """A depleted first row in a wave must not hide a later sibling with quota.

    The serial walk returned the first definite verdict of any kind, then the
    caller re-entered and walked the remaining blocked rows — so depleted
    never hid a later healthy sibling (review F2). The concurrent form
    reserves the whole wave in ``attempted_ids`` before the gather, which
    would make that re-entry skip the rest of the wave. Preferring a usable
    verdict already in hand is what keeps the observable identical: the
    depleted row stays blocked, the healthy sibling serves, no provider hop.
    """
    store = AuthStore(tmp_path / "auth.db")
    depleted = store.upsert_credential("anthropic", _oauth("oauth-a", "acct-a"))
    healthy = store.upsert_credential("anthropic", _oauth("oauth-b", "acct-b"))
    for row in (depleted, healthy):
        store.block_credential(row.id, "anthropic", block_ms=60_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )

    def fetch(*_args: Any, **kwargs: Any) -> Any:
        token = str(kwargs.get("access_token") or kwargs.get("api_key"))
        if token == "oauth-a":
            return _anthropic_usage(100.0)
        if token == "oauth-b":
            return _anthropic_usage(25.0)
        return _anthropic_usage(100.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=fetch):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))
        assert stream._route_state.active is None
        assert store.is_blocked(depleted.id, "anthropic")
        assert not store.is_blocked(healthy.id, "anthropic")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_recovery_probe_failure_leaves_the_block_standing(tmp_path) -> None:
    """A transient failure keeps the existing verdict; it never invents one.

    The concurrent form contains exceptions inside each probe rather than
    letting one escape into the gather, where it would cancel its siblings.
    A raising probe must read exactly as the serial walk's "unreachable
    endpoint" did: no verdict, block stands, siblings still evaluated."""
    store = AuthStore(tmp_path / "auth.db")
    first = store.upsert_credential("anthropic", _oauth("oauth-a", "acct-a"))
    second = store.upsert_credential("anthropic", _oauth("oauth-b", "acct-b"))
    for row in (first, second):
        store.block_credential(row.id, "anthropic", block_ms=60_000)
    stream = create_stream_fn(
        store, {"retry": {"usageAwareFallback": True}}, session_id="session-a"
    )

    def fetch(*_args: Any, **kwargs: Any) -> Any:
        token = str(kwargs.get("access_token") or kwargs.get("api_key"))
        if token == "oauth-a":
            raise RuntimeError("transient transport failure")
        return _anthropic_usage(25.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=fetch):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))
        # The failed probe's block stands; the healthy sibling still recovered,
        # so one bad account never suppresses the rest of the pool.
        assert store.is_blocked(first.id, "anthropic")
        assert not store.is_blocked(second.id, "anthropic")
    finally:
        await stream.close()
        store.close()


# ---------------------------------------------------------------------------
# validate_model — same endpoints/headers as the legacy chain
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hosting, model, status_code, response_json, expected_result, expected_url, expected_headers",
    [
        (
            "openai",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "https://api.openai.com/v1/models",
            {"Authorization": "Bearer test_key"},
        ),
        (
            "openai",
            "test_model",
            404,
            {},
            False,
            "https://api.openai.com/v1/models",
            {"Authorization": "Bearer test_key"},
        ),
        (
            "openai",
            "test_model",
            200,
            {"data": []},
            False,
            "https://api.openai.com/v1/models",
            {"Authorization": "Bearer test_key"},
        ),
        (
            "ollama",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "http://localhost:11434/v1/models",
            None,
        ),
        ("ollama", "test_model", 404, {}, False, "http://localhost:11434/v1/models", None),
        (
            "deepseek",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "https://api.deepseek.com/v1/models",
            {"Authorization": "Bearer test_key"},
        ),
        (
            "openrouter",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "https://openrouter.ai/api/v1/models",
            {
                "HTTP-Referer": "https://local-operator.com",
                "X-OpenRouter-Title": "Local Operator",
                "X-Title": "Local Operator",
                "X-OpenRouter-Categories": "cli-agent,personal-agent",
                "Authorization": "Bearer test_key",
            },
        ),
        (
            "anthropic",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "https://api.anthropic.com/v1/models",
            {"x-api-key": "test_key", "anthropic-version": "2023-06-01"},
        ),
        (
            "anthropic",
            "test-model-latest",
            200,
            {"data": [{"id": "test-model-1234"}]},
            True,
            "https://api.anthropic.com/v1/models",
            {"x-api-key": "test_key", "anthropic-version": "2023-06-01"},
        ),
        (
            "kimi",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "https://api.moonshot.cn/v1/models",
            {"Authorization": "Bearer test_key"},
        ),
        (
            "alibaba",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/models",
            {"Authorization": "Bearer test_key"},
        ),
        (
            "google",
            "test_model",
            200,
            {"models": [{"name": "test_model"}]},
            True,
            "https://generativelanguage.googleapis.com/v1/models",
            {"x-goog-api-key": "test_key"},
        ),
        (
            "mistral",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "https://api.mistral.ai/v1/models",
            {"Authorization": "Bearer test_key"},
        ),
        (
            "xai",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "https://api.x.ai/v1/models",
            {"Authorization": "Bearer test_key"},
        ),
        (
            "radient",
            "test_model",
            200,
            {"data": [{"id": "test_model"}]},
            True,
            "https://api.radienthq.com/v1/models",
            {"Authorization": "Bearer test_key"},
        ),
    ],
)
def test_validate_model(
    mock_requests_get: MagicMock,
    hosting: str,
    model: str,
    status_code: int,
    response_json: dict[str, Any],
    expected_result: bool,
    expected_url: str,
    expected_headers: dict[str, Any] | None,
) -> None:
    mock_response = MagicMock()
    mock_response.status_code = status_code
    mock_response.json.return_value = response_json
    mock_requests_get.return_value = mock_response

    api_key = SecretStr("test_key")
    result = validate_model(hosting, model, api_key)
    assert result == expected_result

    if hosting == "ollama":
        mock_requests_get.assert_called_once_with(
            expected_url,
            headers={"Authorization": "Bearer test_key"},
            timeout=10,
            allow_redirects=False,
        )
    elif expected_headers:
        mock_requests_get.assert_called_once_with(expected_url, headers=expected_headers)
    else:
        mock_requests_get.assert_called_once_with(expected_url)


def test_validate_model_unknown_hosting_returns_true():
    """Providers without a validation endpoint pass (legacy behaviour)."""
    assert validate_model("test", "anything", SecretStr("k")) is True


@patch("requests.get")
def test_validate_model_failure(mock_get):
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_get.return_value = mock_response
    assert validate_model("openai", "test_model", SecretStr("test_key")) is False


@patch("requests.get")
def test_validate_model_exception(mock_get):
    mock_get.side_effect = requests.exceptions.RequestException("API error")
    with pytest.raises(requests.exceptions.RequestException, match="API error"):
        validate_model("openai", "test_model", SecretStr("test_key"))


@patch("requests.get")
def test_validate_model_no_model_found(mock_get):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"data": []}
    mock_get.return_value = mock_response
    assert validate_model("openai", "test_model", SecretStr("test_key")) is False


@patch("requests.get")
def test_validate_model_ollama_success(mock_get):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"data": [{"id": "test_model"}]}
    mock_get.return_value = mock_response
    assert validate_model("ollama", "test_model", SecretStr("test_key")) is True


@patch("requests.get")
def test_validate_model_ollama_failure(mock_get):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"models": []}
    mock_get.return_value = mock_response
    assert validate_model("ollama", "test_model", SecretStr("test_key")) is False


class TestInfoFromListing:
    """Listing-backed model metadata (OpenRouter/Radient).

    The harness derives compaction thresholds from ``context_window`` and gates
    cache_control / snapcompact on the capability flags, so a listing that only
    yields price leaves compaction silently disabled — these pin the mapping.
    """

    @staticmethod
    def _listing(**overrides: object):
        from local_operator.clients.openrouter import (
            OpenRouterListModelsResponse,
            OpenRouterModelData,
            OpenRouterModelPricing,
        )

        payload = {
            "id": "vendor/model",
            "name": "Model",
            "description": "d",
            "pricing": {"prompt": "0.000003", "completion": "0.000015"},
            "context_length": 1_000_000,
            "top_provider": {"context_length": 200_000, "max_completion_tokens": 64_000},
            "architecture": {"input_modalities": ["image", "text"]},
        }
        payload.update(overrides)
        return (
            OpenRouterListModelsResponse(data=[OpenRouterModelData.model_validate(payload)]),
            OpenRouterModelPricing,
        )

    def test_window_takes_the_routed_provider_not_the_headline(self):
        from local_operator.model.configure import _info_from_listing
        from local_operator.model.registry import openrouter_default_model_info

        listing, _ = self._listing()
        info = _info_from_listing(listing, "vendor/model", openrouter_default_model_info, "or")
        # 1M is the best any provider offers; 200k is what the routed one serves.
        assert info.context_window == 200_000
        assert info.max_tokens == 64_000

    def test_single_window_source_is_used_when_top_provider_absent(self):
        from local_operator.model.configure import _info_from_listing
        from local_operator.model.registry import openrouter_default_model_info

        listing, _ = self._listing(top_provider={})
        info = _info_from_listing(listing, "vendor/model", openrouter_default_model_info, "or")
        assert info.context_window == 1_000_000

    def test_cache_read_price_implies_prompt_cache_support(self):
        from local_operator.model.configure import _info_from_listing
        from local_operator.model.registry import openrouter_default_model_info

        listing, _ = self._listing(
            pricing={
                "prompt": "0.00000009",
                "completion": "0.00000018",
                "input_cache_read": "0.000000018",
            }
        )
        info = _info_from_listing(listing, "vendor/model", openrouter_default_model_info, "or")
        assert info.supports_prompt_cache is True
        assert info.cache_reads_price == pytest.approx(0.018)
        # Implicit-cache providers quote no write price: fall back to input.
        assert info.cache_writes_price == pytest.approx(0.09)

    def test_no_cache_price_leaves_cache_unsupported(self):
        from local_operator.model.configure import _info_from_listing
        from local_operator.model.registry import openrouter_default_model_info

        listing, _ = self._listing()
        info = _info_from_listing(listing, "vendor/model", openrouter_default_model_info, "or")
        assert info.supports_prompt_cache is False

    def test_image_modality_maps_to_supports_images(self):
        from local_operator.model.configure import _info_from_listing
        from local_operator.model.registry import openrouter_default_model_info

        listing, _ = self._listing()
        assert (
            _info_from_listing(listing, "vendor/model", openrouter_default_model_info, "or")
        ).supports_images is True
        text_only, _ = self._listing(architecture={"input_modalities": ["text"]})
        assert (
            _info_from_listing(text_only, "vendor/model", openrouter_default_model_info, "or")
        ).supports_images is False

    def test_audio_modality_maps_to_supports_audio_input(self):
        from local_operator.model.configure import _info_from_listing
        from local_operator.model.registry import openrouter_default_model_info

        voice, _ = self._listing(architecture={"input_modalities": ["text", "audio"]})
        assert (
            _info_from_listing(voice, "vendor/model", openrouter_default_model_info, "or")
        ).supports_audio_input is True
        text_only, _ = self._listing(architecture={"input_modalities": ["text"]})
        assert (
            _info_from_listing(text_only, "vendor/model", openrouter_default_model_info, "or")
        ).supports_audio_input is False
        # A listing with no modality field is silence, not a denial: the
        # template's ``None`` must survive so the registry can answer for a
        # direct provider whose own listing is lean.
        unstated, _ = self._listing(architecture={})
        assert (
            _info_from_listing(unstated, "vendor/model", openrouter_default_model_info, "or")
        ).supports_audio_input is None

    def test_missing_model_raises(self):
        from local_operator.model.configure import _info_from_listing
        from local_operator.model.registry import openrouter_default_model_info

        listing, _ = self._listing()
        with pytest.raises(ValueError, match="Model not found"):
            _info_from_listing(listing, "vendor/other", openrouter_default_model_info, "or")


class TestAnIsolatedRequestTouchesNoneOfTheSessionsSharedState:
    """``SessionStreamFn`` skips three session-wide steps for decoration.

    Auto-naming runs CONCURRENTLY with the user's turn now, so a title call and
    the turn reach this object at the same moment. Each step below is consumed
    or mutated by whichever request arrives first, which is why a decorative
    call must not take part in any of them.
    """

    @staticmethod
    def _handler(captured: dict[str, Any]) -> Any:
        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                content=(
                    b'data: {"type":"response.completed","response":{"id":"resp_1",'
                    b'"usage":{"input_tokens":1,"output_tokens":1}}}\n\ndata: [DONE]\n\n'
                ),
                headers={"content-type": "text/event-stream"},
            )

        return handler

    @staticmethod
    def _stream(tmp_path: Any) -> tuple[Any, Any]:
        store = AuthStore(tmp_path / "auth.db")
        store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
        # Auto effort is off by default, and off it cannot consume the message
        # boundary — which would make "the isolated call did not consume it"
        # true of every request and prove nothing.
        stream = create_stream_fn(store, {"effort": {"auto": True}}, session_id="session-isolation")
        return stream, store

    async def _run(self, tmp_path: Any, *, isolated: bool) -> dict[str, Any]:
        captured: dict[str, Any] = {}
        stream, store = self._stream(tmp_path)
        await stream._http.aclose()
        stream._http = httpx.AsyncClient(transport=httpx.MockTransport(self._handler(captured)))
        preflights: list[Any] = []
        real_preflight = stream.preflight_usage

        # Wraps rather than replaces: `preflight_usage` is also what CONSUMES
        # the message boundary, so a stub would make the boundary assertion
        # below pass for the wrong reason on the ordinary-request control.
        async def spy_preflight(model: Any) -> None:
            preflights.append(model)
            await real_preflight(model)

        stream.preflight_usage = spy_preflight  # type: ignore[method-assign]
        notices: list[tuple[str, str]] = []
        stream.set_notice_handler(lambda text, kind: notices.append((text, kind)))
        spec = build_model_spec("openai", "gpt-5.4")
        try:
            await _collect_stream(
                stream(
                    ChatRequest(
                        model=spec,
                        messages=[
                            Message.user(
                                "refactor the compaction cut-point selector and prove it "
                                "with an end-to-end test against the real transcript store"
                            )
                        ],
                        isolated=isolated,
                    ),
                    None,
                )
            )
        finally:
            await stream.close()
            store.close()
        return {
            "body": captured["body"],
            "preflights": preflights,
            "notices": notices,
            "boundary_pending": stream._message_boundary_pending,
            "message_effort": stream._message_effort,
        }

    @pytest.mark.asyncio
    async def test_it_leaves_the_message_boundary_for_the_turn(self, tmp_path) -> None:
        """The boundary is CONSUMED by the first request through. A title call
        arriving first would classify effort from its own prompt, freeze it for
        the turn's whole tool loop, and emit an "auto effort" notice for a
        request the user never made."""
        result = await self._run(tmp_path, isolated=True)
        assert result["boundary_pending"] is True
        assert result["message_effort"] is None
        assert result["notices"] == []

    @pytest.mark.asyncio
    async def test_it_runs_no_quota_preflight(self, tmp_path) -> None:
        """The preflight can BLOCK a credential and activate a fallback route
        for the whole session — an outcome no title is worth."""
        result = await self._run(tmp_path, isolated=True)
        assert result["preflights"] == []

    @pytest.mark.asyncio
    async def test_it_does_not_ride_the_sessions_prompt_cache_key(self, tmp_path) -> None:
        """The key identifies a request PREFIX. A naming call's prefix is a
        different system block, so sharing the key buys no hit and writes a
        competing entry under the name the turn's prefix is cached as."""
        result = await self._run(tmp_path, isolated=True)
        assert "prompt_cache_key" not in result["body"]

    @pytest.mark.asyncio
    async def test_an_ordinary_request_does_all_three(self, tmp_path) -> None:
        """The control. Without it, each assertion above could be passing
        because this fixture never reaches those code paths at all."""
        result = await self._run(tmp_path, isolated=False)
        assert result["boundary_pending"] is False
        assert result["message_effort"] is not None
        assert result["preflights"], "no preflight ran on an ordinary request"
        assert result["body"]["prompt_cache_key"] == "session-isolation"


class TestRouteSettleBridge:
    """The stream fn's route bridge: what the session's model display hangs off.

    ``set_route_handler`` receives BOTH edges — the pinned target on a
    fallback, ``None`` on recovery — because a display that only ever hears
    "fell back" keeps naming the fallback after the primary recovered.
    """

    def _stream(self, store, settings=None):
        return create_stream_fn(
            store,
            settings
            or {
                "retry": {
                    "usageAwareFallback": True,
                    "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
                }
            },
            session_id="session-route",
        )

    @pytest.mark.asyncio
    async def test_fallback_activation_reaches_the_route_handler(self, tmp_path) -> None:
        store = AuthStore(tmp_path / "auth.db")
        stream = self._stream(store)
        edges: list[tuple[Any, str]] = []
        stream.set_route_handler(lambda target, reason: edges.append((target, reason)))
        try:
            await stream._route_state.activate(
                FallbackTarget("openai/gpt-5.3-codex"), "provider failure"
            )
            assert len(edges) == 1
            target, reason = edges[0]
            assert target == FallbackTarget("openai/gpt-5.3-codex")
            assert reason == "provider failure"
        finally:
            await stream.close()
            store.close()

    @pytest.mark.asyncio
    async def test_preflight_recovery_settles_and_narrates(self, tmp_path) -> None:
        """The auth-only preflight path clears a pinned route as a SETTLED
        edge (handler told, notice printed), not as silent bookkeeping —
        otherwise the display keeps naming a fallback that stopped serving."""
        store = AuthStore(tmp_path / "auth.db")
        store.upsert_credential("anthropic", {"key": "sk-ant", "source": "login"})
        stream = create_stream_fn(
            store,
            {"retry": {"usageAwareFallback": False}},
            session_id="session-route",
        )
        edges: list[Any] = []
        notices: list[str] = []
        stream.set_route_handler(lambda target, reason: edges.append(target))
        stream.set_notice_handler(lambda text, kind: notices.append(f"{kind}:{text}"))
        model = ModelSpec(provider="anthropic", model_id="claude-opus-5")
        stream._primary_selector = "anthropic/claude-opus-5"
        stream._route_state.active = FallbackTarget("openai/gpt-5.3-codex")
        try:
            await stream.preflight_usage(model)
            # Preflight only arms the probe; no premature settle edge or notice
            # is emitted until the primary actually completes a request.
            assert stream._route_state.active == FallbackTarget("openai/gpt-5.3-codex")
            assert stream._route_state.primary_probe_pending is True
            assert edges == []
            assert notices == []

            served: list[str] = []

            class _OkClient:
                async def stream(self, req: ChatRequest, _key: str | None, **_kwargs: Any):
                    served.append(f"{req.model.provider}/{req.model.model_id}")
                    yield StreamEndEvent(stop_reason="stop", usage=Usage())

            stream._client_for = lambda _spec: _OkClient()  # type: ignore[method-assign]
            async for _ in stream(ChatRequest(model=model, messages=[Message.user("hi")]), None):
                pass

            assert served == ["anthropic/claude-opus-5"]
            assert stream._route_state.active is None
            assert edges == [None]
            assert any("back to anthropic/claude-opus-5" in notice for notice in notices)
            assert any(notice.startswith("info:") for notice in notices)
        finally:
            await stream.close()
            store.close()

    @pytest.mark.asyncio
    async def test_restore_fallback_pins_without_announcing(self, tmp_path) -> None:
        """A resume's re-pin fires NEITHER handler — the transcript replay
        already narrates the original failure, and the restoring session set
        its own state from the same entry — but must seed the primary memo and
        a probe grace, or the next preflight clears the pin it was handed."""
        store = AuthStore(tmp_path / "auth.db")
        stream = self._stream(store)
        edges: list[Any] = []
        notices: list[str] = []
        stream.set_route_handler(lambda target, reason: edges.append(target))
        stream.set_notice_handler(lambda text, kind: notices.append(text))
        try:
            stream.restore_fallback("openai/gpt-5.3-codex", None, "anthropic/claude-opus-5")
            assert stream._route_state.active == FallbackTarget("openai/gpt-5.3-codex")
            assert stream._primary_selector == "anthropic/claude-opus-5"
            assert not stream._route_state.primary_retry_due()
            assert edges == []
            assert notices == []
        finally:
            await stream.close()
            store.close()

    @pytest.mark.asyncio
    async def test_restored_pin_survives_the_boot_preflight(self, tmp_path) -> None:
        """The TUI runs a quota preflight seconds after boot; a restored pin
        must survive it. The auth-only clear path would otherwise probe only
        "does the primary HAVE auth" — true throughout an outage — and unpin
        a fallback the provider is still failing behind."""
        store = AuthStore(tmp_path / "auth.db")
        store.upsert_credential("anthropic", {"key": "sk-ant", "source": "login"})
        stream = create_stream_fn(
            store,
            {"retry": {"usageAwareFallback": False}},
            session_id="session-route",
        )
        edges: list[Any] = []
        stream.set_route_handler(lambda target, reason: edges.append(target))
        try:
            stream.restore_fallback("openai/gpt-5.3-codex", None, "anthropic/claude-opus-5")
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))
            assert stream._route_state.active == FallbackTarget("openai/gpt-5.3-codex")
            assert edges == []
        finally:
            await stream.close()
            store.close()


# ---------------------------------------------------------------------------
# Blocked-sibling recovery: the stale-block trap (session f3c058d1, 2026-08-21)
# ---------------------------------------------------------------------------


def _fable_report(five_hour_used: float, seven_day_used: float, fable_used: float) -> Any:
    """The live incident shape: shared windows + a scoped Fable weekly."""
    return UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used=five_hour_used, limit=100.0, unit="percent"),
                window="5h",
                shared=True,
                resets_at_ms=10**15,
            ),
            UsageLimit(
                id="anthropic:7d",
                label="7 day",
                amount=UsageAmount(used=seven_day_used, limit=100.0, unit="percent"),
                window="7d",
                shared=True,
                resets_at_ms=10**15,
            ),
            UsageLimit(
                id="anthropic:7d:fable",
                label="7 day (Fable)",
                amount=UsageAmount(used=fable_used, limit=100.0, unit="percent"),
                window="7d",
                shared=False,
                tier="fable",
                resets_at_ms=10**15,
            ),
        ],
    )


@pytest.mark.asyncio
async def test_preflight_recovers_a_blocked_sibling_holding_model_quota(tmp_path) -> None:
    """The reported incident: the selected account is model-depleted (Fable at
    0%) while two accounts sit under stale blocks holding 8%/4% Fable. The
    unblocked pool has no sibling to rotate to, so preflight must probe the
    blocked rows and settle on the recovered one instead of hopping providers.

    The walk must attribute each verdict to the row it probed — a healthy
    unblocked sibling in the pool must not swallow the probes."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-live", "account-live"))
    blocked_a = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    blocked_b = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    for row in (blocked_a, blocked_b):
        store.block_credential(row.id, "anthropic", block_ms=3_600_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))

    reports = {
        "oauth-live": _fable_report(0.0, 58.0, 100.0),  # Fable depleted
        "oauth-a": _fable_report(0.0, 92.0, 16.0),  # 16% Fable left
        "oauth-b": _fable_report(0.0, 96.0, 6.0),  # 6% Fable left
    }

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        assert access_token is not None
        return reports[access_token]

    model = ModelSpec(provider="anthropic", model_id="claude-fable-5")
    account_boundary = store.begin_account_request("session-a", _quota_request(model))
    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        # No provider failover: a blocked account recovered with Fable quota.
        assert stream._route_state.active is None
        # The recovered account's block is lifted and the session is pinned to
        # it; the other blocked row keeps its block (its verdict was never read).
        assert not store.is_blocked(blocked_a.id, "anthropic")
        assert store.is_blocked(blocked_b.id, "anthropic")
        selected = await store.get_oauth_access("anthropic", "session-a", model_id=model.model_id)
        assert selected is not None and selected.credential_id == blocked_a.id
        assert any("recovered" in notice for notice in notices)
    finally:
        store.end_account_request("session-a", account_boundary)
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_preflight_falls_back_when_blocked_siblings_are_genuinely_depleted(
    tmp_path,
) -> None:
    """The honest-failover half: when every blocked account re-probes as
    depleted for the model, the provider fallback fires and the blocks stand."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-live", "account-live"))
    blocked = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.block_credential(blocked.id, "anthropic", block_ms=3_600_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        if access_token == "oauth-live":
            return _fable_report(0.0, 58.0, 100.0)
        return _fable_report(0.0, 100.0, 100.0)  # blocked account truly out

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-fable-5"))

        assert stream._route_state.active is not None
        assert stream._route_state.active.selector == "openai/gpt-5.3-codex"
        assert store.is_blocked(blocked.id, "anthropic")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_recovery_walks_past_a_depleted_blocked_row_to_one_with_quota(
    tmp_path,
) -> None:
    """Review F2: with several blocked rows, a first re-probe that says
    depleted must not end the walk — the row is re-blocked by the shared
    policy and the NEXT blocked row (holding quota) is probed and serves."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-live", "account-live"))
    blocked_a = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    blocked_b = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    for row in (blocked_a, blocked_b):
        store.block_credential(row.id, "anthropic", block_ms=3_600_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )

    reports = {
        "oauth-live": _fable_report(0.0, 58.0, 100.0),  # selected: Fable spent
        "oauth-a": _fable_report(0.0, 100.0, 100.0),  # blocked, truly out
        "oauth-b": _fable_report(0.0, 96.0, 6.0),  # blocked, 6% Fable left
    }

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        assert access_token is not None
        return reports[access_token]

    model = ModelSpec(provider="anthropic", model_id="claude-fable-5")
    account_boundary = store.begin_account_request("session-a", _quota_request(model))
    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        # No provider hop: the second blocked row held quota and serves.
        assert stream._route_state.active is None
        assert store.is_blocked(blocked_a.id, "anthropic")
        assert not store.is_blocked(blocked_b.id, "anthropic")
        selected = await store.get_oauth_access("anthropic", "session-a", model_id=model.model_id)
        assert selected is not None and selected.credential_id == blocked_b.id
    finally:
        store.end_account_request("session-a", account_boundary)
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_two_depleted_blocked_rows_do_not_ping_pong_the_recovery_walk(
    tmp_path,
) -> None:
    """Review F5: the walk terminates, and a healthy row enumerated AFTER two
    depleted ones is still reached.

    The recursion is the point. A depleted re-probe hands the verdict back to
    ``_apply_account_health``, which re-blocks that row and walks the blocked
    pool again — so without recording which rows this boundary has already
    judged, the row cleared in one frame is blocked again by the next and
    re-enumerated by the one after. Two depleted blocked accounts ping-pong
    A→B→A until ``RecursionError`` kills the turn, and it kills it inside
    ``preflight_usage``, which ``__call__`` awaits unguarded.

    This is the live shape of the reported incident, not a constructed one:
    four Anthropic logins, the selected account model-depleted, two blocked
    accounts genuinely out, and one blocked account still holding quota that
    the crash meant nobody ever probed.
    """
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-live", "account-live"))
    spent_a = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    spent_b = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
    healthy = store.upsert_credential("anthropic", _oauth("oauth-c", "account-c"))
    for row in (spent_a, spent_b, healthy):
        store.block_credential(row.id, "anthropic", block_ms=3_600_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )

    reports = {
        "oauth-live": _fable_report(0.0, 58.0, 100.0),  # selected: Fable spent
        "oauth-a": _fable_report(0.0, 100.0, 100.0),  # blocked, truly out
        "oauth-b": _fable_report(47.0, 100.0, 34.0),  # blocked, truly out
        "oauth-c": _fable_report(10.0, 30.0, 5.0),  # blocked, but HEALTHY
    }
    probed: list[str] = []

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        assert access_token is not None
        probed.append(access_token)
        return reports[access_token]

    model = ModelSpec(provider="anthropic", model_id="claude-fable-5")
    account_boundary = store.begin_account_request("session-a", _quota_request(model))
    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            await stream.preflight_usage(model)

        # Terminated, and on the right account: no provider hop while an
        # Anthropic login still holds quota for this model.
        assert stream._route_state.active is None
        selected = await store.get_oauth_access("anthropic", "session-a", model_id=model.model_id)
        assert selected is not None and selected.credential_id == healthy.id
        assert not store.is_blocked(healthy.id, "anthropic")
        assert store.is_blocked(spent_a.id, "anthropic")
        assert store.is_blocked(spent_b.id, "anthropic")

        # Each account is probed at most once per boundary. A count, not a
        # bare "it did not crash": unbounded re-probing would still terminate
        # by luck of ordering while spending a network round trip per frame.
        assert sorted(probed) == ["oauth-a", "oauth-b", "oauth-c", "oauth-live"]
    finally:
        store.end_account_request("session-a", account_boundary)
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_family_scoped_blocks_leave_other_families_serving(tmp_path) -> None:
    """A spent family cap blocks the family, never the account.

    The reported state: four Anthropic accounts, one of them (gominerva)
    holding shared headroom but a 100% Fable weekly. Preflight for
    ``claude-fable-5`` must take that account out of Fable rotation while
    leaving it resolvable for opus — the account-wide block the old code
    wrote is what later made an opus session report "all credentials
    unusable" on a pool whose only spent window was Fable's."""
    store = AuthStore(tmp_path / "auth.db")
    gominerva = store.upsert_credential("anthropic", _oauth("oauth-gominerva", "a1"))
    radienthq = store.upsert_credential("anthropic", _oauth("oauth-radienthq", "a2"))
    pergamon = store.upsert_credential("anthropic", _oauth("oauth-pergamon", "a3"))
    gmail = store.upsert_credential("anthropic", _oauth("oauth-gmail", "a4"))
    store.upsert_credential("zai", {"key": "sk-zai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["zai/glm-5.3"]},
            }
        },
        session_id="session-a",
    )
    reports = {
        "oauth-gominerva": _fable_report(2.0, 59.0, 100.0),  # fable spent, shared fine
        "oauth-radienthq": _fable_report(0.0, 100.0, 34.0),  # shared 7d spent
        "oauth-pergamon": _fable_report(0.0, 100.0, 100.0),  # everything spent
        "oauth-gmail": _fable_report(100.0, 41.0, 79.0),  # shared 5h spent
    }

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return reports[access_token] if access_token is not None else None

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            stream.begin_message()
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-fable-5"))

        # The fable verdict on gominerva is family-scoped; the shared-window
        # verdicts on the other three are account-wide.
        assert not store.is_blocked(gominerva.id, "anthropic")
        assert store.is_blocked_for_model(gominerva.id, "anthropic", "claude-fable-5")
        assert not store.is_blocked_for_model(gominerva.id, "anthropic", "claude-opus-4-8")
        assert store.is_blocked(radienthq.id, "anthropic")
        assert store.is_blocked(pergamon.id, "anthropic")
        assert store.is_blocked(gmail.id, "anthropic")

        # Switching to opus resolves gominerva directly — no recovery probe
        # needed, no failover — because the family block never hid the row
        # from an opus resolve.
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            opus_spec = ModelSpec(provider="anthropic", model_id="claude-opus-4-8")
            stream.on_model_changed(opus_spec)
            stream.begin_message()
            await stream.preflight_usage(opus_spec)
        selected = await store.get_oauth_access(
            "anthropic", "session-a", model_id="claude-opus-4-8"
        )
        assert selected is not None and selected.credential_id == gominerva.id
        assert stream._route_state.active is None
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_reactive_stream_recovers_stale_account_blocks(tmp_path) -> None:
    """A request that skips preflight must not die on stale quota blocks.

    The reported terminal error: "All 4 OAuth sign-in credentials ... not
    usable right now" on an opus request, because every account carried a
    block written by an earlier fable-scoped verdict. Isolated requests
    (errands, subagents) never run the preflight that would have re-scoped
    those blocks, so the stream driver probes the blocked rows itself: the
    account whose shared windows still hold headroom is unblocked and serves."""
    import httpx

    store = AuthStore(tmp_path / "auth.db")
    gominerva = store.upsert_credential("anthropic", _oauth("oauth-gominerva", "a1"))
    store.upsert_credential("anthropic", _oauth("oauth-radienthq", "a2"))
    store.upsert_credential("anthropic", _oauth("oauth-pergamon", "a3"))
    gmail = store.upsert_credential("anthropic", _oauth("oauth-gmail", "a4"))
    stream = create_stream_fn(
        store,
        {"retry": {"enabled": True, "usageAwareFallback": True, "usageReservePercent": 10}},
        session_id="session-a",
    )
    reports = {
        "oauth-gominerva": _fable_report(2.0, 59.0, 100.0),
        "oauth-radienthq": _fable_report(0.0, 100.0, 34.0),
        "oauth-pergamon": _fable_report(0.0, 100.0, 100.0),
        "oauth-gmail": _fable_report(100.0, 41.0, 79.0),
    }
    # Legacy state: every account under an ACCOUNT-WIDE block, as an older
    # build wrote for the same fable verdicts.
    for row in store.list_credentials("anthropic"):
        store.block_credential(row.id, "anthropic", block_ms=60 * 60 * 1000)

    anthropic_ok = (
        'data: {"type": "message_start", "message": {"usage": {"input_tokens": 10}}}\n\n'
        'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "ok"}}\n\n'
        'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"},'
        ' "usage": {"output_tokens": 1}}\n\n'
        'data: {"type": "message_stop"}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if "anthropic" in str(request.url):
            if "oauth-gominerva" in request.headers.get("authorization", ""):
                return httpx.Response(
                    200, text=anthropic_ok, headers={"content-type": "text/event-stream"}
                )
            return httpx.Response(
                429,
                json={"error": {"message": "This request would exceed your account's rate limit."}},
            )
        return httpx.Response(500, json={})

    await stream._http.aclose()
    stream._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return reports[access_token] if access_token is not None else None

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            events = [
                event
                async for event in stream(
                    ChatRequest(
                        model=ModelSpec(provider="anthropic", model_id="claude-opus-4-8"),
                        messages=[Message.user("hi")],
                        isolated=True,
                    ),
                    None,
                )
            ]
        assert events  # the turn completed on the recovered account
        assert not store.is_blocked(gominerva.id, "anthropic")
        # The genuinely spent accounts keep their blocks.
        assert store.is_blocked(gmail.id, "anthropic")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_quota_pinned_fallback_is_reprobed_at_the_next_boundary(tmp_path) -> None:
    """A quota pin never outlives the primary's recovery.

    The reported symptom: a session ran fine, tripped onto a fallback, then
    stayed glued to it — the pin's cooldown (sized to an advertised quota
    reset, hours long) suppressed the re-probe that would have shown the
    primary serving again. Quota pins are re-probed at every message
    boundary; a healthy primary withdraws the pin immediately."""
    from local_operator.providers.failover import FallbackTarget

    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", {"key": "sk-zai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["zai/glm-5.3"]},
            }
        },
        session_id="session-a",
    )
    state = {"report": _fable_report(100.0, 41.0, 79.0)}  # 5h spent: depleted

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return state["report"]

    try:
        opus_spec = ModelSpec(provider="anthropic", model_id="claude-opus-4-8")
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            stream.begin_message()
            await stream.preflight_usage(opus_spec)
        assert stream._route_state.active is not None

        # A long cooldown lands on the pin (a 24h advertised reset); the next
        # boundary must STILL re-probe because the pin is quota evidence.
        await stream._route_state.activate(
            FallbackTarget("zai/glm-5.3", None),
            "provider failure",
            cooldown_ms=24 * 60 * 60 * 1000,
            quota=True,
        )
        state["report"] = _fable_report(5.0, 41.0, 79.0)  # 5h window reset
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            stream.begin_message()
            await stream.preflight_usage(opus_spec)
        # Re-probe arms the primary probe while keeping the fallback pinned
        # until the primary actually serves a non-error stream.
        assert stream._route_state.active == FallbackTarget("zai/glm-5.3", None)
        assert stream._route_state.primary_probe_pending is True
        assert stream._route_state.primary_probe_reason == "primary model recovered"
        selected = await store.get_oauth_access("anthropic", "session-a")
        assert selected is not None and selected.credential_id == account.id

        served: list[str] = []

        class _OkClient:
            async def stream(self, req: ChatRequest, _key: str | None, **_kwargs: Any):
                served.append(f"{req.model.provider}/{req.model.model_id}")
                yield StreamEndEvent(stop_reason="stop", usage=Usage())

        stream._client_for = lambda _spec: _OkClient()  # type: ignore[method-assign]
        async for _ in stream(ChatRequest(model=opus_spec, messages=[Message.user("hi")]), None):
            pass
        assert served == ["anthropic/claude-opus-4-8"]
        assert stream._route_state.active is None
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_hub_reprobe_reclaims_a_quota_pinned_primary_mid_message(tmp_path) -> None:
    """A running subagent's task is ONE user message, so ``begin_message``
    never fires again and its quota pin was never re-probed (the 2026-11
    incident: children stayed on the fallback after quota returned).
    ``request_reprobe`` (``hub op='set_model'``/``steer``) is the boundary it
    gets instead. Negative control first: without it, a recovered primary is
    NOT reclaimed mid-message."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", {"key": "sk-zai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["zai/glm-5.3"]},
            }
        },
        session_id="session-a",
    )
    state = {"report": _fable_report(100.0, 41.0, 79.0)}  # 5h spent: depleted

    async def usage_for_access(_client, _provider, *, access_token=None, **_kwargs):
        return state["report"]

    try:
        opus_spec = ModelSpec(provider="anthropic", model_id="claude-opus-4-8")
        with patch("local_operator.providers.usage.fetch_usage", side_effect=usage_for_access):
            stream.begin_message()
            await stream.preflight_usage(opus_spec)
            assert stream._route_state.active is not None
            assert stream.route_quota_pinned

            state["report"] = _fable_report(5.0, 41.0, 79.0)  # quota is back
            # Same message, no hub nudge: the pin holds (the incident).
            await stream.preflight_usage(opus_spec)
            assert stream._route_state.active is not None
            assert stream._route_state.primary_probe_pending is False

            stream.request_reprobe()
            await stream.preflight_usage(opus_spec)
        assert stream._route_state.active == FallbackTarget("zai/glm-5.3", None)
        assert stream._route_state.primary_probe_pending is True
        # The nudge does not spend the effort-classification token.
        assert stream._message_boundary_pending is False

        served: list[str] = []

        class _OkClient:
            async def stream(self, req: ChatRequest, _key: str | None, **_kwargs: Any):
                served.append(f"{req.model.provider}/{req.model.model_id}")
                yield StreamEndEvent(stop_reason="stop", usage=Usage())

        stream._client_for = lambda _spec: _OkClient()  # type: ignore[method-assign]
        async for _ in stream(ChatRequest(model=opus_spec, messages=[Message.user("hi")]), None):
            pass
        assert served == ["anthropic/claude-opus-4-8"]
        assert stream._route_state.active is None
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_hub_reprobe_withdraw_clears_any_pin_and_the_launch_pin(tmp_path) -> None:
    """``withdraw=True`` (``set_model``) drops even a transport pin inside its
    cooldown; ``clear_launch_pin`` turns a pinned child into an inheriting one.
    Control: a plain re-probe (``steer``) leaves a transport pin's cooldown be."""
    from local_operator.providers.failover import FallbackTarget

    store = AuthStore(tmp_path / "auth.db")
    stream = create_stream_fn(store, {}, session_id="session-a")
    try:
        opus_spec = ModelSpec(provider="anthropic", model_id="claude-opus-4-8")
        stream._primary_selector = "anthropic/claude-opus-4-8"
        await stream._route_state.activate(
            FallbackTarget("zai/glm-5.3", None), "provider failure", cooldown_ms=3_600_000
        )
        stream.mark_launch_pin("anthropic/claude-opus-4-8")

        stream.request_reprobe()
        await stream.preflight_usage(opus_spec, consume_boundary=False)
        assert stream._route_state.active is not None  # cooldown honoured

        stream.request_reprobe(withdraw=True)
        assert stream._route_state.active is None
        stream.clear_launch_pin()
        assert stream._route_state.launch_pin is None
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_preflight_reuses_stale_row_when_a_peer_holds_the_lease(tmp_path) -> None:
    """Cross-process fan-out collapse, through the real configure→helper wiring.

    Two sessions share one HOME (hence one ``usage_cache.db``). Session A holds
    the account's preflight fetch lease, standing in for a peer mid-fetch. Session
    B's ``preflight_usage`` must reach a real verdict off A's last-good row WITHOUT
    the patched fetcher ever being invoked for that account — proving the ``:pf:``
    lease diverts the duplicate network hit that earned the endpoint its 429 storm
    (BUG 3). This exercises the whole path (``_cached_account_usage`` →
    ``account_preflight_key`` → ``leased_account_usage``), not the helper alone."""
    from local_operator.providers.usage_cache import account_preflight_key

    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("zai", {"key": "sk-zai", "source": "login"})
    settings = {
        "retry": {
            "usageAwareFallback": True,
            "usageReservePercent": 10,
            "fallbackChains": {"default": ["zai/glm-5.3"]},
        }
    }
    stream_a = create_stream_fn(store, settings, session_id="session-a")
    stream_b = create_stream_fn(store, settings, session_id="session-b")
    model = ModelSpec(provider="anthropic", model_id="claude-opus-4-8")
    # The reactive probe keys on ``access.account_id`` here (``_oauth`` sets no
    # email), so this is the exact row site 2150 will read for account-a.
    key = account_preflight_key("anthropic", "account-a")

    calls: list[dict[str, Any]] = []

    async def recorder(*_args, **kwargs):
        # If the lease-loser ever crossed the network this would fire (and, being
        # a depleted 99% report, would flip the verdict) — so an empty ``calls``
        # is a two-sided proof the network was NOT crossed.
        calls.append(kwargs)
        return _anthropic_usage(99.0)

    try:
        # A seeds a healthy last-good row and holds the lease (peer mid-fetch).
        cache_a = stream_a._usage_cache_store()
        assert cache_a is not None
        cache_a.set(key, "anthropic", [_anthropic_usage(20.0)], expires_at_ms=cache_a._now_ms() - 1)
        assert cache_a.try_lease(key) is True

        with patch("local_operator.providers.usage.fetch_usage", side_effect=recorder):
            stream_b.begin_message()
            await stream_b.preflight_usage(model)

        # Verdict reached off the stale healthy row: account stays in service, no
        # fallback pinned — and the patched fetcher was never called for account-a.
        assert calls == []
        assert stream_b._route_state.active is None
        assert not store.is_blocked(account.id, "anthropic")
    finally:
        await stream_a.close()
        await stream_b.close()
        store.close()


# ---------------------------------------------------------------------------
# Anthropic 1h prompt-cache TTL: settings → client, last usage → next request
# ---------------------------------------------------------------------------


def test_anthropic_cache_ttl_threshold_setting_reads_like_openai_api() -> None:
    """Same resolution rules as ``_openai_api_mode``: missing/malformed → the
    default, an explicit non-negative int (including the 0 off switch) wins."""
    from local_operator.model.configure import ANTHROPIC_CACHE_TTL_1H_MIN_CONTEXT_TOKENS
    from local_operator.model.configure import (
        _anthropic_cache_ttl_1h_min_context_tokens as read,
    )

    assert read(None) == ANTHROPIC_CACHE_TTL_1H_MIN_CONTEXT_TOKENS
    assert read({}) == ANTHROPIC_CACHE_TTL_1H_MIN_CONTEXT_TOKENS
    assert read({"providers": {"openai": {"api": "responses"}}}) == (
        ANTHROPIC_CACHE_TTL_1H_MIN_CONTEXT_TOKENS
    )
    assert read({"providers": {"anthropic": {"cache_ttl_1h_min_context_tokens": 0}}}) == 0
    assert read({"providers": {"anthropic": {"cache_ttl_1h_min_context_tokens": 42}}}) == 42
    for bad in ("150000", -1, True, None, 1.5):
        assert read({"providers": {"anthropic": {"cache_ttl_1h_min_context_tokens": bad}}}) == (
            ANTHROPIC_CACHE_TTL_1H_MIN_CONTEXT_TOKENS
        )


# ---------------------------------------------------------------------------
# OpenRouter `provider` routing object: settings → dict, unset → None
# ---------------------------------------------------------------------------


def test_openrouter_provider_preferences_defaults_emit_nothing() -> None:
    """THE cache-safety invariant: no configured preference → no dict at all.

    OpenRouter's sticky routing keeps a long conversation's prompt cache warm
    on one host; ANY explicit preference can route away from it. The shipped
    DEFAULT_CONFIG block (every field at its "no opinion" value) must therefore
    resolve to None so the request body carries no `provider` key.
    """
    from local_operator.config import DEFAULT_CONFIG
    from local_operator.model.configure import _openrouter_provider_preferences as read

    assert read(None) is None
    assert read({}) is None
    assert read({"providers": {"openai": {"api": "responses"}}}) is None
    assert read({"providers": {"openrouter": "not-a-mapping"}}) is None
    # The shipped defaults, exactly as DEFAULT_CONFIG seeds them.
    assert read({"providers": DEFAULT_CONFIG.values["providers"]}) is None
    assert (
        read(
            {
                "providers": {
                    "openrouter": {
                        "sort": "",
                        "order": [],
                        "only": [],
                        "ignore": [],
                        "allow_fallbacks": "",
                        "require_parameters": "",
                        "data_collection": "",
                        "zdr": "",
                        "enforce_distillable_text": "",
                        "quantizations": [],
                        "max_price": "",
                        "preferred_min_throughput": 0.0,
                        "preferred_max_latency": 0.0,
                    }
                }
            }
        )
        is None
    )
    # The BOOL-shaped block an earlier build of this feature wrote (and a
    # hand-edited YAML still produces) reads as the same all-clear: the
    # resolver tolerates both stored forms so no config ever breaks builds.
    assert (
        read(
            {
                "providers": {
                    "openrouter": {
                        "allow_fallbacks": True,
                        "require_parameters": False,
                        "zdr": False,
                        "enforce_distillable_text": False,
                    }
                }
            }
        )
        is None
    )


def test_openrouter_provider_preferences_sort_and_ignore() -> None:
    """The operator's two priority knobs resolve into the wire names verbatim."""
    from local_operator.model.configure import _openrouter_provider_preferences as read

    assert read({"providers": {"openrouter": {"sort": "throughput"}}}) == {"sort": "throughput"}
    prefs = read(
        {"providers": {"openrouter": {"sort": "price", "ignore": ["some-host", "other-host"]}}}
    )
    assert prefs == {"sort": "price", "ignore": ["some-host", "other-host"]}
    # Malformed values are ignored, not fatal (a hand-edited config must not
    # break client builds); the settings registry validates real writes.
    assert read({"providers": {"openrouter": {"sort": "bogus"}}}) is None
    assert read({"providers": {"openrouter": {"ignore": "some-host"}}}) is None


def test_openrouter_provider_preferences_full_surface() -> None:
    """Every supported field lands under its wire name; unset siblings drop out."""
    from local_operator.model.configure import _openrouter_provider_preferences as read

    prefs = read(
        {
            "providers": {
                "openrouter": {
                    "sort": "latency",
                    "order": ["deepseek", "google-ai-studio"],
                    "only": ["deepseek"],
                    "ignore": ["groq"],
                    "allow_fallbacks": "false",
                    "require_parameters": "true",
                    "data_collection": "deny",
                    "zdr": "true",
                    "enforce_distillable_text": "true",
                    "quantizations": ["fp8", "int8"],
                    "max_price": {"prompt": 1, "completion": 2},
                    "preferred_min_throughput": 40.0,
                    "preferred_max_latency": 3.5,
                }
            }
        }
    )
    assert prefs == {
        "sort": "latency",
        "order": ["deepseek", "google-ai-studio"],
        "only": ["deepseek"],
        "ignore": ["groq"],
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
        "zdr": True,
        "enforce_distillable_text": True,
        "quantizations": ["fp8", "int8"],
        "max_price": {"prompt": 1, "completion": 2},
        "preferred_min_throughput": 40.0,
        "preferred_max_latency": 3.5,
    }


def test_openrouter_provider_preferences_tri_state_switches() -> None:
    """The four switches are tri-state at the wire: "" (the registry's ENUM
    default) means "unset" and sends nothing; the explicit opt-in/out — a
    "true"/"false" string from the settings page, or the bool a hand-edited
    YAML parses to — is the only thing sent. `allow_fallbacks` inverts the
    sense: OpenRouter's own default is "fall through", so only OFF is sent."""
    from local_operator.model.configure import _openrouter_provider_preferences as read

    for unset in ("", None, False):
        assert read({"providers": {"openrouter": {"zdr": unset}}}) is None, unset
    assert read({"providers": {"openrouter": {"zdr": "true"}}}) == {"zdr": True}
    assert read({"providers": {"openrouter": {"zdr": True}}}) == {"zdr": True}
    # Neither "on" (a label the registry never stores) nor junk is sent.
    assert read({"providers": {"openrouter": {"zdr": "on"}}}) is None

    for unset in ("", None, True):
        assert read({"providers": {"openrouter": {"allow_fallbacks": unset}}}) is None, unset
    assert read({"providers": {"openrouter": {"allow_fallbacks": "false"}}}) == {
        "allow_fallbacks": False
    }
    assert read({"providers": {"openrouter": {"allow_fallbacks": False}}}) == {
        "allow_fallbacks": False
    }


def test_openrouter_provider_preferences_max_price_accepts_string_and_mapping() -> None:
    """The TUI editor types JSON text; PATCH/hand-written YAML store a mapping.
    Both forms resolve to the same dict; unparseable text is dropped."""
    from local_operator.model.configure import _openrouter_provider_preferences as read

    assert read({"providers": {"openrouter": {"max_price": '{"prompt": 1}'}}}) == {
        "max_price": {"prompt": 1}
    }
    assert read({"providers": {"openrouter": {"max_price": {"request": 0.5}}}}) == {
        "max_price": {"request": 0.5}
    }
    assert read({"providers": {"openrouter": {"max_price": "{not json"}}}) is None


def test_openrouter_preferences_reach_the_client_through_client_for() -> None:
    """The settings → SessionStreamFn → client hand-off, end to end."""
    from unittest.mock import MagicMock

    from local_operator.model.configure import SessionStreamFn
    from local_operator.providers.clients import OpenAICompatClient

    store = MagicMock()
    stream = SessionStreamFn(store, {"providers": {"openrouter": {"ignore": ["bad-host"]}}}, "s1")
    spec = MagicMock(provider="openrouter", base_url=None)
    client = stream._client_for(spec)
    assert isinstance(client, OpenAICompatClient)
    assert client._openrouter_provider_preferences == {"ignore": ["bad-host"]}
    # A spec NOT routed through OpenRouter never receives the preferences.
    other = stream._client_for(MagicMock(provider="kimi", base_url=None))
    assert isinstance(other, OpenAICompatClient)
    assert other._openrouter_provider_preferences is None


# ---------------------------------------------------------------------------
# OpenRouter cache affinity: the session-held pin
# ---------------------------------------------------------------------------


def _affinity_stream(settings: dict[str, Any] | None = None):
    """A SessionStreamFn over a mocked auth store, for gate/pin state only."""
    from unittest.mock import MagicMock

    from local_operator.model.configure import SessionStreamFn

    return SessionStreamFn(MagicMock(), settings if settings is not None else {}, "s-affinity")


def _affinity_request(**overrides: Any) -> ChatRequest:
    spec = ModelSpec(
        provider=overrides.pop("provider", "openrouter"),
        model_id=overrides.pop("model_id", "deepseek/deepseek-v4.1-flash"),
        supports_prompt_cache=overrides.pop("supports_prompt_cache", True),
    )
    return ChatRequest(model=spec, messages=[Message.user("hi")], **overrides)


@pytest.mark.parametrize(
    ("kwargs", "settings", "enabled", "why"),
    [
        ({}, {}, True, "the shipped default: openrouter + cacheable + shared"),
        ({"provider": "kimi"}, {}, False, "a direct provider has no host to pin"),
        (
            {"provider": "radient"},
            {},
            False,
            "radient aggregates too, but its routing was never measured here",
        ),
        (
            {"supports_prompt_cache": False},
            {},
            False,
            "no server-side cache means the pin buys nothing and costs hosts",
        ),
        ({"isolated": True}, {}, False, "an errand has no warm prefix of its own"),
        (
            {"model_id": "deepseek/deepseek-v4.1-flash:nitro"},
            {},
            False,
            ":nitro sorts by throughput by definition; a pin would defeat it",
        ),
        (
            {"model_id": "deepseek/deepseek-v4.1-flash:floor"},
            {},
            False,
            ":floor sorts by price by definition",
        ),
        (
            {},
            {"providers": {"openrouter": {"provider_affinity": False}}},
            False,
            "the user turned it off",
        ),
        (
            {},
            {"providers": {"openrouter": {"provider_affinity": True}}},
            True,
            "explicitly on reads the same as the default",
        ),
        (
            {},
            {"providers": {"openrouter": {"order": ["Novita"]}}},
            False,
            "a typed host order is the user's own routing opinion",
        ),
        ({}, {"providers": {"openrouter": {"only": ["Novita"]}}}, False, "same for only"),
        ({}, {"providers": {"openrouter": {"ignore": ["Novita"]}}}, False, "same for ignore"),
        ({}, {"providers": {"openrouter": {"sort": "price"}}}, False, "a sort policy outranks it"),
        (
            {},
            {"providers": {"openrouter": {"zdr": "true"}}},
            True,
            "a privacy preference is not a host opinion, so the pin survives",
        ),
    ],
)
def test_affinity_gate_matrix(
    kwargs: dict[str, Any], settings: dict[str, Any], enabled: bool, why: str
) -> None:
    """Every condition under which the harness may or may not pin a host."""
    assert _affinity_stream(settings)._affinity_enabled(_affinity_request(**kwargs)) is enabled, why


@pytest.mark.asyncio
async def test_a_pinned_host_decorates_the_next_request() -> None:
    """The read half: a recorded host rides out on `ChatRequest`, which is what
    failover clones for retries, so the pin follows a retry for free."""
    stream = _affinity_stream()
    stream._provider_affinity["deepseek/deepseek-v4.1-flash"] = "AtlasCloud"
    request = _affinity_request()

    pin = stream._provider_affinity.get(request.model.model_id)
    assert pin and stream._affinity_enabled(request)
    assert request.model_copy(update={"provider_affinity": pin}).provider_affinity == "AtlasCloud"


@pytest.mark.asyncio
async def test_the_setting_off_never_decorates_even_with_a_pin_held() -> None:
    """A pin acquired before the user turned the feature off must stop being
    applied immediately — the switch is LIVE, not next-session."""
    stream = _affinity_stream({"providers": {"openrouter": {"provider_affinity": False}}})
    stream._provider_affinity["deepseek/deepseek-v4.1-flash"] = "AtlasCloud"
    assert stream._affinity_enabled(_affinity_request()) is False


@pytest.mark.asyncio
async def test_nested_child_provider_streams_share_the_parent_activity_count() -> None:
    """Only forked model streams count, through nested/concurrent children.

    The runtime can sample this parent-owned integer from its watchdog thread;
    keep the test on the real ``SessionStreamFn.fork`` and stream recorder so
    a disconnected callback implementation cannot pass.
    """
    parent = _affinity_stream()
    child = parent.fork("child")
    grandchild = child.fork("grandchild")
    parent_started, child_started, grandchild_started = (asyncio.Event() for _ in range(3))
    parent_release, child_release, grandchild_release = (asyncio.Event() for _ in range(3))

    async def parked(started: asyncio.Event, release: asyncio.Event) -> AsyncIterator[StreamEvent]:
        started.set()
        await release.wait()
        yield StreamEndEvent(stop_reason="stop")

    async def consume(
        stream: SessionStreamFn, started: asyncio.Event, release: asyncio.Event
    ) -> None:
        await _collect_stream(stream._record_stream(_affinity_request(), parked(started, release)))

    parent_task = asyncio.create_task(consume(parent, parent_started, parent_release))
    child_task = asyncio.create_task(consume(child, child_started, child_release))
    grandchild_task = asyncio.create_task(
        consume(grandchild, grandchild_started, grandchild_release)
    )
    try:
        await asyncio.gather(parent_started.wait(), child_started.wait(), grandchild_started.wait())
        assert parent.child_model_requests_in_flight is True
        # The parent's own provider request does not set the child-only signal.
        # Finish one child while another nested request remains outstanding.
        child_release.set()
        await child_task
        await child.close()
        assert parent.child_model_requests_in_flight is True
        grandchild_release.set()
        await grandchild_task
        await grandchild.close()
        # The parent request is still parked, but it is not child activity.
        assert parent.child_model_requests_in_flight is False
        parent_release.set()
        await parent_task
        assert parent.child_model_requests_in_flight is False
    finally:
        for release in (parent_release, child_release, grandchild_release):
            release.set()
        for task in (parent_task, child_task, grandchild_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(parent_task, child_task, grandchild_task, return_exceptions=True)
        await grandchild.close()
        await child.close()
        await parent.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["error", "cancel"])
async def test_child_provider_request_count_balances_on_error_and_cancellation(
    terminal: str,
) -> None:
    parent = _affinity_stream()
    child = parent.fork("child")
    started = asyncio.Event()
    release = asyncio.Event()

    async def parked() -> AsyncIterator[StreamEvent]:
        started.set()
        await release.wait()
        if terminal == "error":
            raise RuntimeError("provider stream failed")
        yield StreamEndEvent(stop_reason="stop")

    task = asyncio.create_task(_collect_stream(child._record_stream(_affinity_request(), parked())))
    try:
        await started.wait()
        assert parent.child_model_requests_in_flight is True
        if terminal == "error":
            release.set()
            with pytest.raises(RuntimeError, match="provider stream failed"):
                await task
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert parent.child_model_requests_in_flight is False
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await child.close()
        await parent.close()


@pytest.mark.asyncio
async def test_a_successful_end_records_the_served_host() -> None:
    """The write half, through the real `_record_stream` wrapper."""
    stream = _affinity_stream()
    request = _affinity_request()

    async def served() -> AsyncIterator[StreamEvent]:
        yield StreamEndEvent(stop_reason="stop", served_provider="AtlasCloud")

    assert [event async for event in stream._record_stream(request, served())]
    assert stream._provider_affinity == {"deepseek/deepseek-v4.1-flash": "AtlasCloud"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["error", "aborted"])
async def test_a_failed_end_does_not_move_the_pin(stop_reason: str) -> None:
    """A host that errored or was aborted mid-stream did not necessarily ingest
    the prefix, so it is not evidence of a warm cache."""
    stream = _affinity_stream()
    stream._provider_affinity["deepseek/deepseek-v4.1-flash"] = "AtlasCloud"

    async def failed() -> AsyncIterator[StreamEvent]:
        yield StreamEndEvent(stop_reason=stop_reason, served_provider="Novita")

    assert [event async for event in stream._record_stream(_affinity_request(), failed())]
    assert stream._provider_affinity == {"deepseek/deepseek-v4.1-flash": "AtlasCloud"}


@pytest.mark.asyncio
async def test_being_served_elsewhere_repins_immediately() -> None:
    """No hysteresis, deliberately: the host that just served now holds this
    conversation's prefix, while the previous host's entry is already decaying
    (OpenRouter documents a ~10-minute sticky expiry). Keeping the older pin
    would aim the next turn at the colder of the two caches."""
    stream = _affinity_stream()
    stream._provider_affinity["deepseek/deepseek-v4.1-flash"] = "AtlasCloud"

    async def served_by_b() -> AsyncIterator[StreamEvent]:
        yield StreamEndEvent(stop_reason="stop", served_provider="Novita")

    assert [event async for event in stream._record_stream(_affinity_request(), served_by_b())]
    assert stream._provider_affinity["deepseek/deepseek-v4.1-flash"] == "Novita"


@pytest.mark.asyncio
async def test_the_pin_is_held_per_model() -> None:
    """A detour to another model must not hand its host to the first model:
    two models are two prefixes on two different hosts. (And the pin outlives
    that detour, which is why it is not folded into `_route_state` — that
    state is cleared on a model switch.)"""
    stream = _affinity_stream()

    async def served(name: str) -> AsyncIterator[StreamEvent]:
        yield StreamEndEvent(stop_reason="stop", served_provider=name)

    async for _ in stream._record_stream(_affinity_request(), served("AtlasCloud")):
        pass
    async for _ in stream._record_stream(
        _affinity_request(model_id="moonshotai/kimi-k2"), served("Novita")
    ):
        pass
    assert stream._provider_affinity == {
        "deepseek/deepseek-v4.1-flash": "AtlasCloud",
        "moonshotai/kimi-k2": "Novita",
    }


@pytest.mark.asyncio
async def test_an_isolated_request_neither_reads_nor_writes_the_pin() -> None:
    """Both directions, which is the point: an errand gains nothing from a pin
    it has no warm prefix for, and letting one MOVE the pin would drag the real
    conversation onto whatever host answered an unrelated question."""
    stream = _affinity_stream()
    stream._provider_affinity["deepseek/deepseek-v4.1-flash"] = "AtlasCloud"
    isolated = _affinity_request(isolated=True)

    # Does not read: the gate refuses, so `__call__` never decorates.
    assert stream._affinity_enabled(isolated) is False

    # Does not write: a successful isolated end leaves the pin where it was.
    async def served() -> AsyncIterator[StreamEvent]:
        yield StreamEndEvent(stop_reason="stop", served_provider="Novita")

    assert [event async for event in stream._record_stream(isolated, served())]
    assert stream._provider_affinity == {"deepseek/deepseek-v4.1-flash": "AtlasCloud"}


@pytest.mark.asyncio
async def test_a_wire_that_names_no_host_leaves_the_pin_untouched() -> None:
    """Direct providers send no `provider` field; None must not clear a pin."""
    stream = _affinity_stream()
    stream._provider_affinity["deepseek/deepseek-v4.1-flash"] = "AtlasCloud"

    async def silent() -> AsyncIterator[StreamEvent]:
        yield StreamEndEvent(stop_reason="stop")

    assert [event async for event in stream._record_stream(_affinity_request(), silent())]
    assert stream._provider_affinity == {"deepseek/deepseek-v4.1-flash": "AtlasCloud"}


def test_a_transcript_fork_inherits_the_pin_as_a_copy() -> None:
    """A true fork replays a byte-identical prefix, so the parent's host really
    is warm for it — the same reasoning that makes it inherit the cache lineage.
    A COPY, so the child's own re-pins cannot move the parent onto a host chosen
    for a conversation the parent is not having."""
    parent = _affinity_stream()
    parent._provider_affinity["deepseek/deepseek-v4.1-flash"] = "AtlasCloud"

    child = parent.fork("s-child", cache_lineage_id="s-affinity")
    try:
        assert child._provider_affinity == {"deepseek/deepseek-v4.1-flash": "AtlasCloud"}
        child._provider_affinity["deepseek/deepseek-v4.1-flash"] = "Novita"
        assert parent._provider_affinity == {"deepseek/deepseek-v4.1-flash": "AtlasCloud"}
    finally:
        child._transport.owners -= 1


def test_a_fresh_delegated_fork_does_not_inherit_the_pin() -> None:
    """No shared lineage means no shared prefix, so inheriting a pin would only
    narrow the child's host pool for a cache it cannot hit."""
    parent = _affinity_stream()
    parent._provider_affinity["deepseek/deepseek-v4.1-flash"] = "AtlasCloud"

    child = parent.fork("s-child")
    try:
        assert child._provider_affinity == {}
    finally:
        child._transport.owners -= 1


# ---------------------------------------------------------------------------
# OpenRouter cache affinity: retiring a host whose cache is dead
# ---------------------------------------------------------------------------


def _warm_usage(cached: int = 0, prompt: int = 30_000) -> Usage:
    """A prefix big enough for "no reuse" to carry information."""
    usage = Usage(input_tokens=prompt, cache_read_tokens=cached)
    usage._cache_read_reported = True
    return usage


async def _score(
    stream: Any,
    *,
    asked: str | None,
    served: str,
    usage: Usage,
    gap_s: float = 5.0,
    model_id: str = "deepseek/deepseek-v4.1-flash",
) -> None:
    """One scored turn: ``asked`` is the pin we SENT, ``served`` who answered."""
    request = _affinity_request(model_id=model_id)
    if asked:
        request = request.model_copy(update={"provider_affinity": asked})
    previous = stream._provider_last_turn_at.get(model_id)
    if previous is None:
        # Prime the clock: the FIRST turn on a model has no predecessor, so
        # the real code cannot know the gap and never strikes. Tests that want
        # to exercise striking must start from an established conversation.
        previous = 1000.0
        stream._provider_last_turn_at[model_id] = previous
    stream._score_cache_affinity(request, served, usage, now=previous + gap_s)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reports,retired",
    [
        ([None, None], False),
        ([0, 0], True),
        ([29000, 29000], False),
        ([0, None, 0], False),
        ([0, "no_usage", 0], False),
        ([0, "no_prompt", 0], False),
        ([0, "short_prompt", 0], False),
    ],
)
async def test_wire_cache_evidence_controls_affinity(
    reports: list[int | str | None], retired: bool
) -> None:
    """Exercise the real adapter and session wrapper, not just the score helper."""
    from local_operator.providers.clients import OpenAICompatClient

    model_id = "deepseek/deepseek-v4.1-flash"
    remaining = iter(reports)

    def reply(request: httpx.Request) -> httpx.Response:
        reported = next(remaining)
        usage: dict[str, Any] = {"completion_tokens": 10}
        if reported != "no_prompt":
            usage["prompt_tokens"] = 10 if reported == "short_prompt" else 30000
        if isinstance(reported, int):
            usage["prompt_tokens_details"] = {"cached_tokens": reported}
        chunks = [
            {"provider": "SiliconFlow", "choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        if reported != "no_usage":
            chunks.append({"choices": [], "usage": usage})
        payload = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=payload, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(reply)
    stream = _affinity_stream()
    stream._provider_affinity[model_id] = "SiliconFlow"
    stream._provider_last_turn_at[model_id] = time.monotonic()
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://openrouter.ai/api/v1", http_client=http)
        for _ in reports:
            request = stream._apply_cache_affinity(_affinity_request())
            await _collect_stream(
                stream._record_stream(request, client.stream(request, "synthetic-key"))
            )
    assert ("SiliconFlow" in stream._provider_retired.get(model_id, set())) is retired


@pytest.mark.asyncio
async def test_unknown_cache_read_does_not_retire_a_host() -> None:
    """A missing counter is not evidence that a warm prefix missed."""
    stream = _affinity_stream()
    model_id = "deepseek/deepseek-v4.1-flash"
    stream._provider_affinity[model_id] = "SiliconFlow"

    unknown = Usage(input_tokens=30_000)
    # Old serialized usages include the default numeric zero, so a round trip
    # must not promote that fabricated zero into evidence of a miss.
    unknown = Usage.model_validate(unknown.model_dump())
    for _ in range(2):
        await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=unknown)

    assert not stream._provider_retired.get(model_id)
    assert stream._provider_affinity[model_id] == "SiliconFlow"


@pytest.mark.asyncio
async def test_two_warm_turns_without_reuse_retire_the_host() -> None:
    """The guard's whole purpose: a pin is only worth holding if the host
    actually caches. One measured upstream served 38% of same-host turns from
    cache while its peers managed 99%, and its misses billed at FULL input
    price — holding a conversation there is worse than the churn the pin
    replaced."""
    stream = _affinity_stream()
    stream._provider_affinity["deepseek/deepseek-v4.1-flash"] = "SiliconFlow"

    await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())
    assert stream._provider_strikes["deepseek/deepseek-v4.1-flash"]["SiliconFlow"] == 1
    assert not stream._provider_retired.get("deepseek/deepseek-v4.1-flash")

    await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())
    assert stream._provider_retired["deepseek/deepseek-v4.1-flash"] == {"SiliconFlow"}
    # The pin it was holding goes with it, or the next turn asks for the host
    # we just retired.
    assert "deepseek/deepseek-v4.1-flash" not in stream._provider_affinity


@pytest.mark.asyncio
async def test_a_fallback_to_another_host_never_strikes() -> None:
    """A host we did NOT ask for was never given this prefix, so its cold turn
    is expected and says nothing about the host we wanted. Charging it would
    retire innocent hosts during exactly the load that caused the fallback."""
    stream = _affinity_stream()
    for _ in range(4):
        await _score(stream, asked="Wafer", served="SiliconFlow", usage=_warm_usage())
    assert not stream._provider_strikes.get("deepseek/deepseek-v4.1-flash")
    assert not stream._provider_retired.get("deepseek/deepseek-v4.1-flash")


@pytest.mark.asyncio
async def test_an_idle_gap_is_charged_to_the_clock_not_the_host() -> None:
    """Host-side entries expire on a ~10-minute timer, so a miss after a long
    pause is an expiry — not evidence that the host does not cache."""
    stream = _affinity_stream()
    for _ in range(4):
        await _score(
            stream,
            asked="SiliconFlow",
            served="SiliconFlow",
            usage=_warm_usage(),
            gap_s=SessionStreamFn.PROVIDER_STRIKE_MAX_GAP_S + 1,
        )
    assert not stream._provider_strikes.get("deepseek/deepseek-v4.1-flash")


@pytest.mark.asyncio
async def test_a_short_prompt_never_strikes() -> None:
    """Below the floor a prefix may simply sit under the host's minimum
    cacheable block, so "no reuse" carries no information."""
    stream = _affinity_stream()
    for _ in range(4):
        await _score(
            stream,
            asked="SiliconFlow",
            served="SiliconFlow",
            usage=_warm_usage(prompt=SessionStreamFn.PROVIDER_STRIKE_MIN_PROMPT_TOKENS - 1),
        )
    assert not stream._provider_strikes.get("deepseek/deepseek-v4.1-flash")


@pytest.mark.asyncio
async def test_real_reuse_clears_the_strike_counter() -> None:
    """Strikes must be CONSECUTIVE: a single miss is ordinary (an eviction
    under load), and letting isolated misses accumulate would eventually retire
    a host that caches perfectly well."""
    stream = _affinity_stream()
    await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())
    assert stream._provider_strikes["deepseek/deepseek-v4.1-flash"]["SiliconFlow"] == 1

    await _score(
        stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage(cached=29_000)
    )
    assert not stream._provider_strikes["deepseek/deepseek-v4.1-flash"].get("SiliconFlow")

    await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())
    assert stream._provider_strikes["deepseek/deepseek-v4.1-flash"]["SiliconFlow"] == 1
    assert not stream._provider_retired.get("deepseek/deepseek-v4.1-flash")


@pytest.mark.asyncio
async def test_reuse_just_over_the_floor_counts_as_a_hit() -> None:
    """The floor is max(1024, 2% of the prefix); at or above it is reuse."""
    stream = _affinity_stream()
    floor = int(30_000 * SessionStreamFn.PROVIDER_STRIKE_MIN_CACHED_FRACTION)
    await _score(
        stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage(cached=floor - 1)
    )
    assert stream._provider_strikes["deepseek/deepseek-v4.1-flash"]["SiliconFlow"] == 1
    await _score(
        stream,
        asked="SiliconFlow",
        served="SiliconFlow",
        usage=_warm_usage(cached=max(floor, SessionStreamFn.PROVIDER_STRIKE_MIN_CACHED_TOKENS)),
    )
    assert not stream._provider_strikes["deepseek/deepseek-v4.1-flash"].get("SiliconFlow")


@pytest.mark.asyncio
async def test_a_retired_host_is_never_pinned_again() -> None:
    """Retirement has to survive the host serving again — OpenRouter may still
    route there, and re-pinning on that would undo the retirement instantly."""
    stream = _affinity_stream()
    for _ in range(2):
        await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())
    assert stream._provider_retired["deepseek/deepseek-v4.1-flash"] == {"SiliconFlow"}

    async def served_by_retired() -> AsyncIterator[StreamEvent]:
        yield StreamEndEvent(
            stop_reason="stop", served_provider="SiliconFlow", usage=_warm_usage(cached=29_000)
        )

    request = _affinity_request()
    assert [event async for event in stream._record_stream(request, served_by_retired())]
    assert "deepseek/deepseek-v4.1-flash" not in stream._provider_affinity


@pytest.mark.asyncio
async def test_retirement_is_capped() -> None:
    """``ignore`` is a HARD filter, so an unbounded set walks a conversation
    toward "no eligible endpoints". A routing optimisation must never be able
    to make a model unreachable."""
    stream = _affinity_stream()
    hosts = ["HostA", "HostB", "HostC", "HostD", "HostE"]
    for host in hosts:
        for _ in range(2):
            await _score(stream, asked=host, served=host, usage=_warm_usage())
    retired = stream._provider_retired["deepseek/deepseek-v4.1-flash"]
    assert len(retired) == SessionStreamFn.MAX_RETIRED_PROVIDERS
    assert set(hosts[: SessionStreamFn.MAX_RETIRED_PROVIDERS]) == retired


@pytest.mark.asyncio
async def test_retirements_are_held_per_model_and_inherited_by_a_transcript_fork() -> None:
    """Cache deadness is observed per PREFIX, so it is scoped to the
    conversation and model that observed it — and a true fork replays that same
    prefix, so it inherits the finding rather than re-paying for it."""
    stream = _affinity_stream()
    for _ in range(2):
        await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())
    for _ in range(2):
        await _score(
            stream,
            asked="Novita",
            served="Novita",
            usage=_warm_usage(),
            model_id="moonshotai/kimi-k2",
        )
    assert stream._provider_retired == {
        "deepseek/deepseek-v4.1-flash": {"SiliconFlow"},
        "moonshotai/kimi-k2": {"Novita"},
    }

    child = stream.fork("s-child", cache_lineage_id="s-affinity")
    try:
        assert child._provider_retired["deepseek/deepseek-v4.1-flash"] == {"SiliconFlow"}
        # A deep copy: the child's later findings are its own.
        child._provider_retired["deepseek/deepseek-v4.1-flash"].add("Wafer")
        assert stream._provider_retired["deepseek/deepseek-v4.1-flash"] == {"SiliconFlow"}
    finally:
        child._transport.owners -= 1


# ---------------------------------------------------------------------------
# OpenRouter cache affinity: the guard must not retire a GOOD host
# (review round 1, blocker-2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", ["compaction", "compaction_advisor"])
async def test_a_non_turn_request_never_strikes_the_host(purpose: str) -> None:
    """Only a real turn's cache result says anything about the host's cache.

    A `compaction` request is a fresh write-once system+transcript prefix by
    construction — its own `context_tokens_hint=0` documents that — and a
    `compaction_advisor` call is an aside. Both MISS by design: the host was
    never given the prefix they send. Charging them a strike means the
    conversation's host is penalised for being cold on a prompt it could not
    have cached, which is the mechanism that retired a host measured at 99.6%
    cache share.
    """
    stream = _affinity_stream()
    stream._provider_affinity["deepseek/deepseek-v4.1-flash"] = "Wafer"
    request = _affinity_request(purpose=purpose).model_copy(update={"provider_affinity": "Wafer"})
    stream._provider_last_turn_at["deepseek/deepseek-v4.1-flash"] = 1000.0

    for step in range(4):
        stream._score_cache_affinity(request, "Wafer", _warm_usage(), now=1005.0 + step * 5)

    assert not stream._provider_strikes.get("deepseek/deepseek-v4.1-flash")
    assert not stream._provider_retired.get("deepseek/deepseek-v4.1-flash")
    assert stream._provider_affinity["deepseek/deepseek-v4.1-flash"] == "Wafer"


@pytest.mark.asyncio
async def test_a_compaction_beside_a_cold_turn_does_not_retire_the_host() -> None:
    """The reviewer's reproduction, as a test: `Wafer` cached 99.6% of its
    same-host turns in the live run, and the guard retired it anyway.

    Compaction fires exactly when the conversation is largest, so the cold
    compaction call and the first turn on the REBUILT prefix (also cold — the
    summary replaced the tokens the host had cached) landed seconds apart. Two
    strikes, cap of two, host retired for the rest of the conversation with no
    removal path, and every fork inheriting the bar. Both halves of the fix
    show up here: the compaction does not score, and it clears the slate the
    post-compaction cold turn would otherwise be the second strike on.
    """
    stream = _affinity_stream()
    model_id = "deepseek/deepseek-v4.1-flash"
    stream._provider_affinity[model_id] = "Wafer"

    # A genuine first miss on the pre-compaction prefix — ordinary, an eviction
    # under load. This is the strike the compaction must void.
    await _score(stream, asked="Wafer", served="Wafer", usage=_warm_usage())
    assert stream._provider_strikes[model_id]["Wafer"] == 1

    # The compaction request itself, through the real request-side path.
    compacting = _affinity_request(purpose="compaction", context_tokens_hint=0)
    stamped = stream._apply_cache_affinity(compacting)
    # It still rides on the pinned host: the summary is sent to the host
    # holding this conversation, which is the feature working as intended.
    assert stamped.provider_affinity == "Wafer"
    assert not stream._provider_strikes.get(model_id), "the old prefix's evidence is void"

    # The compaction's own (cold by design) result must not score either.
    stream._score_cache_affinity(stamped, "Wafer", _warm_usage(), now=1005.0)
    assert not stream._provider_strikes.get(model_id)

    # First turn on the rebuilt prefix, seconds later, and cold for the honest
    # reason that the prefix is new. One strike, not a retirement.
    await _score(stream, asked="Wafer", served="Wafer", usage=_warm_usage())
    assert stream._provider_strikes[model_id]["Wafer"] == 1
    assert not stream._provider_retired.get(model_id)
    assert stream._provider_affinity[model_id] == "Wafer"


@pytest.mark.asyncio
async def test_a_compaction_lifts_an_existing_retirement() -> None:
    """A retirement is a claim about one prefix: "this host was given these
    tokens and returned no reuse". Compaction replaces those tokens, so the
    host has never been asked about the new prefix and the bar has to lift —
    `provider.ignore` is a hard filter with no removal path of its own, so a
    retirement that outlives its evidence is permanent."""
    stream = _affinity_stream()
    model_id = "deepseek/deepseek-v4.1-flash"
    for _ in range(2):
        await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())
    assert stream._provider_retired[model_id] == {"SiliconFlow"}

    # It is on the wire as `ignore` before the boundary...
    stream._provider_affinity[model_id] = "Wafer"
    assert stream._apply_cache_affinity(_affinity_request()).provider_avoid == ["SiliconFlow"]

    stream._apply_cache_affinity(_affinity_request(purpose="compaction"))

    assert not stream._provider_retired.get(model_id)
    # ...and gone from it afterwards, which is the half a bare dict-clear would
    # miss if the request-side read were cached anywhere.
    assert stream._apply_cache_affinity(_affinity_request()).provider_avoid == []


@pytest.mark.asyncio
async def test_two_strikes_too_far_apart_never_pair() -> None:
    """Strike bookkeeping had no clock: a cold turn in the morning and another
    in the afternoon retired the host as though they were consecutive evidence
    about one warm prefix. Two isolated single misses are exactly what the
    "one miss is ordinary" reasoning behind the two-strike bar forgives."""
    stream = _affinity_stream()
    model_id = "deepseek/deepseek-v4.1-flash"

    await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())
    assert stream._provider_strikes[model_id]["SiliconFlow"] == 1

    # Hours later the conversation resumes and misses again. The per-turn gap
    # guard cannot catch this: the SECOND strike's own predecessor gap is
    # short (the conversation has been active again for a while), so only the
    # gap between the two STRIKES distinguishes it.
    stream._provider_last_turn_at[model_id] = 40_000.0
    await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())

    assert stream._provider_strikes[model_id]["SiliconFlow"] == 1, "a first strike, again"
    assert not stream._provider_retired.get(model_id)

    # And a genuinely adjacent third still retires: the age-out must not have
    # disarmed the guard.
    await _score(stream, asked="SiliconFlow", served="SiliconFlow", usage=_warm_usage())
    assert stream._provider_retired[model_id] == {"SiliconFlow"}


@pytest.mark.asyncio
async def test_the_retirement_cap_still_holds_after_a_compaction() -> None:
    """The cap is the invariant that keeps a routing optimisation from making a
    model unreachable (`ignore` is a hard filter). Clearing on compaction must
    reset the count rather than leave a stale one that lets the set grow past
    the cap on the next pass."""
    stream = _affinity_stream()
    model_id = "deepseek/deepseek-v4.1-flash"
    for host in ["HostA", "HostB", "HostC", "HostD", "HostE"]:
        for _ in range(2):
            await _score(stream, asked=host, served=host, usage=_warm_usage())
    assert len(stream._provider_retired[model_id]) == SessionStreamFn.MAX_RETIRED_PROVIDERS

    stream._apply_cache_affinity(_affinity_request(purpose="compaction"))
    assert not stream._provider_retired.get(model_id)

    for host in ["HostF", "HostG", "HostH", "HostI"]:
        for _ in range(2):
            await _score(stream, asked=host, served=host, usage=_warm_usage())
    assert len(stream._provider_retired[model_id]) == SessionStreamFn.MAX_RETIRED_PROVIDERS


@pytest.mark.asyncio
async def test_a_failover_stamped_usage_attributes_the_pin_to_the_served_model() -> None:
    """Review round 1, major-1.

    `stream_with_failover` rewrites the request to a fallback and stamps the
    spec that actually served onto `Usage.provider`/`Usage.model_id` — that
    field exists because an earlier bug priced every Grok call at Opus rates by
    reading `request.model` off the original request. The pin had the same bug
    in a different currency: filed under the PRIMARY, it later asked the
    primary for a host that never served it, while the fallback's own cache
    evidence was thrown away.
    """
    stream = _affinity_stream()

    async def served_by_fallback() -> AsyncIterator[StreamEvent]:
        yield StreamEndEvent(
            stop_reason="stop",
            served_provider="AtlasCloud",
            usage=Usage(
                input_tokens=30_000,
                cache_read_tokens=29_000,
                provider="openrouter",
                model_id="moonshotai/kimi-k2",
            ),
        )

    request = _affinity_request(model_id="deepseek/deepseek-v4.1-flash")
    assert [event async for event in stream._record_stream(request, served_by_fallback())]

    assert stream._provider_affinity == {"moonshotai/kimi-k2": "AtlasCloud"}
    assert "deepseek/deepseek-v4.1-flash" not in stream._provider_affinity


@pytest.mark.asyncio
async def test_strikes_follow_the_served_model_too() -> None:
    """The other half of major-1: bookkeeping keyed by the request while the
    pin is keyed by the served model would put the two in different buckets,
    so a host could never accumulate the second strike that retires it."""
    stream = _affinity_stream()
    served_id = "moonshotai/kimi-k2"

    async def cold_fallback() -> AsyncIterator[StreamEvent]:
        usage = Usage(
            input_tokens=30_000, cache_read_tokens=0, provider="openrouter", model_id=served_id
        )
        usage._cache_read_reported = True
        yield StreamEndEvent(stop_reason="stop", served_provider="SiliconFlow", usage=usage)

    # An established conversation on the SERVED model, pinned to the host that
    # is about to answer — the only shape that can strike.
    stream._provider_affinity[served_id] = "SiliconFlow"
    stream._provider_last_turn_at[served_id] = time.monotonic()
    request = _affinity_request().model_copy(update={"provider_affinity": "SiliconFlow"})

    assert [event async for event in stream._record_stream(request, cold_fallback())]
    assert stream._provider_strikes[served_id]["SiliconFlow"] == 1
    assert not stream._provider_strikes.get("deepseek/deepseek-v4.1-flash")


@pytest.mark.asyncio
async def test_an_unstamped_usage_still_attributes_to_the_request_model() -> None:
    """`Usage.model_id` is `None` for a primary success and for a direct
    non-failover call, and then the request is the honest answer. This is the
    fallback path major-1's fix must not break."""
    stream = _affinity_stream()

    async def served() -> AsyncIterator[StreamEvent]:
        yield StreamEndEvent(
            stop_reason="stop",
            served_provider="AtlasCloud",
            usage=Usage(input_tokens=30_000, cache_read_tokens=29_000),
        )

    assert [event async for event in stream._record_stream(_affinity_request(), served())]
    assert stream._provider_affinity == {"deepseek/deepseek-v4.1-flash": "AtlasCloud"}


def _anthropic_sse(context_tokens: int, *, tool_call: bool = False) -> bytes:
    """One mocked Anthropic stream whose usage adds up to ``context_tokens``
    (the client derives ``Usage.context_tokens`` as input + cache read +
    cache write). ``tool_call`` ends the message in a ``tool_use`` for the
    ``echo`` tool so the harness loop makes a second call in the SAME turn."""
    head = (
        b'data: {"type":"message_start","message":{"usage":{"input_tokens":5,'
        b'"cache_read_input_tokens":' + str(context_tokens - 5).encode() + b","
        b'"cache_creation_input_tokens":0}}}\n\n'
    )
    if tool_call:
        return (
            head + b'data: {"type":"content_block_start","index":0,"content_block":'
            b'{"type":"tool_use","id":"tu_1","name":"echo"}}\n\n'
            b'data: {"type":"content_block_delta","index":0,"delta":'
            b'{"type":"input_json_delta","partial_json":"{\\"text\\":\\"x\\"}"}}\n\n'
            b'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},'
            b'"usage":{"output_tokens":1}}\n\n'
        )
    return (
        head + b'data: {"type":"content_block_start","index":0,"content_block":'
        b'{"type":"text","text":""}}\n\n'
        b'data: {"type":"content_block_delta","index":0,"delta":'
        b'{"type":"text_delta","text":"ok"}}\n\n'
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":1}}\n\n'
    )


def _cache_markers(body: dict[str, Any]) -> list[dict[str, Any]]:
    found = [e["cache_control"] for e in body["system"] if "cache_control" in e]
    for message in body["messages"]:
        found.extend(b["cache_control"] for b in message["content"] if "cache_control" in b)
    return found


def _echo_tool():
    from local_operator.harness.types import AgentTool, TextContent, ToolResult

    async def execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="echo", content=[TextContent(text="ok")]
        )

    return AgentTool(
        name="echo",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        execute=execute,
    )


def _anthropic_session(tmp_path, name: str, stream, *, blocks: list[str]):
    """A real ``Session`` on the real stream fn — the integration under test
    is the harness loop stamping the hint per request, so nothing here may
    touch the hint by hand."""
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript

    return Session(
        model=build_model_spec("anthropic", "claude-opus-4-8"),
        stream_fn=stream,
        tools=[_echo_tool()],
        transcript=Transcript(tmp_path / name),
        system_blocks_provider=lambda: blocks,
    )


def _ttl_stream(tmp_path, handler):
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", {"key": "sk-ant", "source": "login"})
    settings = {"providers": {"anthropic": {"cache_ttl_1h_min_context_tokens": 150_000}}}
    stream = create_stream_fn(store, settings, session_id="session-ttl")
    stream._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    stream._transport.http = stream._http
    return store, stream


@pytest.mark.asyncio
async def test_session_stream_feeds_last_context_into_anthropic_ttl(tmp_path) -> None:
    """The provider's reported context on call N picks the TTL on call N+1 —
    INSIDE the same turn, not only at the turn boundary (review F9).

    A real ``Session`` drives a real stream fn; nothing sets the hint by
    hand. Turn 1, call 1 has no hint and a tiny body, so the byte estimate
    keeps it at 5m even though the threshold is low; the mock answers with
    a tool call and a 200k context. Call 2 — same turn, after the tool ran
    — goes out with ``ttl: 1h`` on every marker: a subagent is one turn for
    its whole life and a long tool loop crosses the threshold mid-run, so a
    hint advanced only at the turn edge would never reach either. An
    isolated errand (``complete_once``) between the turns neither reads nor
    moves the hint: its own body decides (5m) and its SMALL report (5k)
    does not enter the conversation, so turn 2's first call still goes 1h
    on the session's own 200k. Dropping the isolation guard would have to
    fail this test, not leave it green.
    """
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        # The errand is the one request without the turn's tool schema (it
        # carries no tools and no history). Deliberately DIFFERENT counts:
        # 200k for the turn, 5k for the errand — a mock that reports the same
        # figure for every call cannot prove the errand was excluded.
        errand = not body.get("tools")
        content = (
            _anthropic_sse(5_000) if errand else _anthropic_sse(200_000, tool_call=len(bodies) == 1)
        )
        return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})

    store, stream = _ttl_stream(tmp_path, handler)
    session = _anthropic_session(
        tmp_path, "sess", stream, blocks=["instructions", "inventory", "skills", "env"]
    )
    try:
        await session.prompt("first")
        await session.complete_once("name it", "title?")
        await session.prompt("second")
    finally:
        await session.dispose()
        await stream.close()
        store.close()

    assert len(bodies) == 4
    # Turn 1 / call 1: no hint yet, tiny body → 5m by the estimate.
    assert _cache_markers(bodies[0]) and all(
        m == {"type": "ephemeral"} for m in _cache_markers(bodies[0])
    )
    # Turn 1 / call 2 (after the tool ran): call 1 reported 200k → 1h NOW.
    # Discovery is placed after cache placement; it must not take the tool
    # result's breakpoint, which ends the reusable conversation prefix.
    # WHERE it rides follows the builder's rule: this model sends thinking
    # (default effort), so the hint is the latched HEAD row (signed thinking
    # blocks bind everything before them); without thinking it is the tail.
    messages = bodies[1]["messages"]
    discovery_row = {"role": "user", "content": [{"type": "text", "text": INSTRUCTIONS}]}
    from local_operator.providers.clients import inline_ui_hint_binds_head

    head = inline_ui_hint_binds_head(session.model)
    assert bodies[1].get("thinking") if head else not bodies[1].get("thinking")
    # Exact equality also proves the hint row carries no cache_control.
    assert messages[0 if head else -1] == discovery_row
    assert messages.count(discovery_row) == 1
    # The last message (head placement) or the one before the tail hint is
    # the tool result, and it keeps the conversation's final breakpoint.
    tool_result_row = messages[-1] if head else messages[-2]
    assert tool_result_row["role"] == "user"
    tool_result = tool_result_row["content"][0]
    assert tool_result["type"] == "tool_result"
    one_hour_marker = {"type": "ephemeral", "ttl": "1h"}
    assert tool_result.get("cache_control") == one_hour_marker
    assert _cache_markers(bodies[1]) and all(
        m == one_hour_marker for m in _cache_markers(bodies[1])
    )
    # Isolated errand: the session's hint says 200k, but its request carries
    # none and its small body stays 5m by the estimate.
    assert not bodies[2].get("tools")
    assert [b["text"] for m in bodies[2]["messages"] for b in m["content"]] == ["title?"]
    assert all(m == {"type": "ephemeral"} for m in _cache_markers(bodies[2]))
    # Turn 2 / call 1: the conversation's own 200k (the errand's 5k never
    # entered it) → 1h on every marker.
    assert _cache_markers(bodies[3]) and all(
        m == {"type": "ephemeral", "ttl": "1h"} for m in _cache_markers(bodies[3])
    )
    assert session._context_tokens_hint == 200_000


def _revoked_bearer_stream(tmp_path, handler):
    """A real stream fn over a real ``AuthStore`` holding ONE OAuth row whose
    stored bearer the wire refuses.

    ``expires`` is in the future, so the row is current by the store's own
    reckoning and no resolve would refresh it unprompted: the token was revoked
    out of band, and only the WIRE can find that out. The patched refresh
    function mints a new bearer, which is what a real token endpoint does.
    """
    store = AuthStore(tmp_path / "auth.db")
    _row = {
        "refresh": "r-1",
        "access": "stale-token",
        "expires": int(time.time() * 1000) + 3_600_000,
        "account_id": "acct-1",
    }
    store.upsert_credential("anthropic", dict(_row))

    async def refresh(creds: dict[str, Any]) -> dict[str, Any]:
        return {**creds, "access": "fresh-token", "expires": int(time.time() * 1000) + 3_600_000}

    store._refresh_fn = lambda provider: refresh  # type: ignore[method-assign]
    stream = create_stream_fn(store, {}, session_id="session-on-a-revoked-bearer")
    stream._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    stream._transport.http = stream._http

    def put_back_on_the_stale_bearer() -> None:
        """Meet the errand with the situation the turn just repaired, rather
        than with the repair itself (a successful refresh persists)."""
        store.upsert_credential("anthropic", dict(_row))

    return store, stream, put_back_on_the_stale_bearer


@pytest.mark.asyncio
async def test_the_title_errand_repairs_the_same_revoked_bearer_the_turn_does(
    tmp_path, monkeypatch
) -> None:
    """Issue #1814, one layer up from the failover driver and over real bytes.

    The reported session is healthy: its turn presents the stored bearer, the
    wire refuses it, and the turn's own rotation repairs it. The naming errand
    runs the same resolve through the same store and used to fail on the very
    same token — a frozen ``CALL_FAILED``, rendered to the user as "could not
    reach the model", on a session whose turns ran fine. Nothing here is a fake
    at the layer under test: a real ``Session`` drives a real stream fn, the
    real ``AuthStore`` holds one OAuth row, and the wire is a mocked transport.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    tokens: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        tokens.append(token)
        if token == "stale-token":
            return httpx.Response(
                401,
                json={
                    "type": "error",
                    "error": {"type": "authentication_error", "message": "invalid token"},
                },
            )
        return httpx.Response(
            200, content=_anthropic_sse(10_000), headers={"content-type": "text/event-stream"}
        )

    store, stream, put_back = _revoked_bearer_stream(tmp_path, handler)
    session = _anthropic_session(tmp_path, "sess", stream, blocks=["instructions", "env"])
    try:
        await session.prompt("hello")
        assert tokens == ["stale-token", "fresh-token"], "the turn beside the errand was not served"
        put_back()
        tokens.clear()
        text = await session.complete_once("name this conversation", "hello")
    finally:
        await session.dispose()
        await stream.close()
        store.close()

    assert tokens == ["stale-token", "fresh-token"], (
        "the errand did not repair its own bearer: it presented the revoked token, "
        "was refused, and never asked the account for a new one"
    )
    assert text == "ok"


@pytest.mark.asyncio
async def test_session_stream_hint_is_per_conversation_not_per_stream_fn(
    tmp_path,
) -> None:
    """Parent and child share a transport, with independent counted boundaries.

    A child's first call cannot inherit its parent's 300k calibration and its
    completion cannot overwrite that calibration. Real Session requests drive
    both owners, without manually supplying corrected hints.
    """
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        is_child = body["system"][0]["text"] == "child instructions"
        content = _anthropic_sse(10_000 if is_child else 300_000)
        return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})

    store, stream = _ttl_stream(tmp_path, handler)
    parent = _anthropic_session(
        tmp_path, "parent", stream, blocks=["instructions", "inventory", "skills", "env"]
    )
    child = None
    child_stream = None
    try:
        await parent.prompt("parent turn")
        child_stream = stream.fork("child")
        child = _anthropic_session(tmp_path, "child", child_stream, blocks=["child instructions"])
        await child.prompt("child errand")
        await parent.prompt("parent again")
    finally:
        if child is not None:
            await child.dispose()
            if child_stream is not None:
                await child_stream.close()
        await parent.dispose()
        await stream.close()
        store.close()

    assert len(bodies) == 3
    # Parent, first call: no hint, small body → 5m; the mock then reports 300k.
    assert _cache_markers(bodies[0]) and all(
        m == {"type": "ephemeral"} for m in _cache_markers(bodies[0])
    )
    assert parent._context_tokens_hint == 300_000
    # Child (same stream fn, NO hint of its own): its small body decides and
    # stays 5m — contamination (a), the parent's 300k on a fresh ~10k prefix.
    assert bodies[1]["system"][0]["text"] == "child instructions"
    assert all(m == {"type": "ephemeral"} for m in _cache_markers(bodies[1]))
    assert child is not None and child._context_tokens_hint == 10_000
    # Parent again after the child: 1h on its OWN 300k, proving the child's
    # construction and its 10k report changed nothing the parent reads —
    # contamination (b), the parent downgraded to 5m at the resume moment.
    assert bodies[2]["system"][0]["text"] == "instructions"
    assert _cache_markers(bodies[2]) and all(
        m == {"type": "ephemeral", "ttl": "1h"} for m in _cache_markers(bodies[2])
    )
    assert parent._context_tokens_hint == 300_000


# -- the muse-spark overflow, end to end ---------------------------------------


#: OpenRouter's listing entry for ``meta/muse-spark-1.3``, trimmed to the fields
#: the resolver reads. The two numbers are verbatim from the live catalogue on
#: 2026-09-02 and are the whole bug: ``max_completion_tokens`` is exactly 0.9 of
#: ``context_length``, and providers count prompt + max_tokens against the window
#: at admission, so the advertised cap alone consumes 90% of the model.
_MUSE_SPARK_LISTING_ENTRY = {
    "id": "meta/muse-spark-1.3",
    "name": "Meta: Muse Spark 1.3",
    "context_length": 1_048_576,
    "top_provider": {"context_length": 1_048_576, "max_completion_tokens": 943_718},
    "pricing": {"prompt": "0.00000125", "completion": "0.00000425"},
    "architecture": {"input_modalities": ["text"]},
}


def test_muse_spark_listing_no_longer_overflows_its_window(monkeypatch) -> None:
    """The reported incident, reproduced through the REAL resolver.

    A session on ``openrouter/meta/muse-spark-1.3`` died with HTTP 400::

        This endpoint's maximum context length is 1048576 tokens. However, you
        requested about 1057079 tokens (102961 of text input, 10400 of tool
        input, 943718 in the output).

    The 943718 was never generated text — it is the ``max_tokens`` the harness
    put on the wire, copied from the listing through ``DiscoveredModel`` and
    ``ModelSpec``. Compaction could not rescue it: the trigger is a fraction of
    the window (~838k at the default 0.8), far above where the 400 lands.

    This pins the whole chain — listing entry, spec, wire body — rather than any
    single link, because each one alone looked reasonable.
    """
    from local_operator.model.discovery import _row_from_openai_entry
    from local_operator.providers.clients import OpenAICompatClient

    row = _row_from_openai_entry(_MUSE_SPARK_LISTING_ENTRY)
    assert row is not None
    # The listing really does advertise this, and the parser really does read it.
    assert row.context_window == 1_048_576

    info = ModelInfo(
        id=row.id,
        name=row.name,
        description="live",
        context_window=row.context_window,
        max_tokens=row.max_tokens,
    )
    spec = build_model_spec("openrouter", "meta/muse-spark-1.3", info=info)

    # ~113k tokens of prompt: the size the real session failed at.
    request = ChatRequest(model=spec, messages=[Message.user("word " * 120_000)])
    body = OpenAICompatClient("https://openrouter.ai/api/v1")._build_body(request)

    prompt_tokens = len("word " * 120_000) // 4
    assert body["max_tokens"] + prompt_tokens < spec.context_window


@pytest.mark.asyncio
async def test_a_fast_mode_refusal_is_narrated_by_whoever_owns_the_dial() -> None:
    """The stream fn's half of review F1, in the two shapes it now has.

    With a SESSION bridged (the production shape) the stream forwards and stays
    quiet: the session is the side that can tell a first refusal from a latched
    one on an already-standard route, and it narrates with a catalogue code
    (``Session._on_fast_refused``). Without a bridge — a bare stream fn in a
    harness or a subagent — the stream speaks for itself, or the provider's own
    words would reach nobody. Either way one line per refusal, and
    `forget_fast_refusal` re-opens the latch for an explicit `/fast on`.
    """
    bridged = create_stream_fn(MagicMock(), None)
    bridged_notices: list[str] = []
    forwarded: list[tuple[str, str]] = []
    bridged.set_notice_handler(lambda text, kind: bridged_notices.append(f"{kind}:{text}"))
    bridged.set_fast_refused_handler(lambda sel, msg: forwarded.append((sel, msg)))

    bridged_state = bridged._route_state
    assert bridged_state.on_fast_refused is not None
    first = await bridged_state.record_fast_refusal(
        "anthropic/claude-opus-5", "Usage credits are required for fast mode."
    )
    second = await bridged_state.record_fast_refusal("anthropic/claude-opus-5", "again")

    assert (first, second) == (True, False), "latched: the second report is silent"
    assert bridged_notices == [], "the session narrates; a second line is a duplicate"
    assert forwarded == [("anthropic/claude-opus-5", "Usage credits are required for fast mode.")]
    assert bridged_state.fast_refused_for("anthropic/claude-opus-5")

    bridged.forget_fast_refusal()
    assert not bridged_state.fast_refused_for("anthropic/claude-opus-5")

    bare = create_stream_fn(MagicMock(), None)
    notices: list[str] = []
    bare.set_notice_handler(lambda text, kind: notices.append(f"{kind}:{text}"))

    bare_state = bare._route_state
    assert bare_state.on_fast_refused is not None
    assert await bare_state.record_fast_refusal(
        "anthropic/claude-opus-5", "Usage credits are required for fast mode."
    )
    assert notices == [
        "warning:fast mode: refused by anthropic/claude-opus-5 — Usage credits are "
        "required for fast mode; switched off, serving at standard speed"
    ]


class TestTheConfiguredEffortClamp:
    """``configure_model(reasoning_effort=…)`` — the config default, clamped.

    The clamp belongs on the spec builder because that is the one place a
    session spec is BORN: the status band, the wire client's membership
    re-check and the failover driver then all read a single value rather than
    re-deriving one. It clamps against the SPEC's own ladder rather than the
    effort table's, because an aggregator listing can narrow the ladder below
    the table's — the split brain ``resolve_effort_in``'s docstring documents.
    """

    def test_a_supported_level_is_applied(self, mock_credential_manager) -> None:
        config = configure_model(
            "anthropic", "claude-opus-5", mock_credential_manager, reasoning_effort="low"
        )
        assert config.spec.reasoning_effort == "low"

    def test_an_unsupported_level_lands_on_the_nearest_rung(self, mock_credential_manager) -> None:
        """`claude-opus-4-6` offers low/medium/high/max, so `xhigh` is one rung
        from `high` and one from `max`; a tie goes DOWN (``resolve_effort_in``).
        Reaching the wire unclamped would be a silent drop beneath a band that
        still named the level."""
        config = configure_model(
            "anthropic", "claude-opus-4-6", mock_credential_manager, reasoning_effort="xhigh"
        )
        assert config.spec.reasoning_effort == "high"

    def test_the_clamp_can_move_upward_too(self, mock_credential_manager) -> None:
        """`gpt-6-astra`'s ladder starts at `low`, so the vocabulary's `none`
        has only one rung to land on and it is ABOVE the request."""
        config = configure_model(
            "openai", "gpt-6-astra", mock_credential_manager, reasoning_effort="none"
        )
        assert config.spec.reasoning_effort == "low"

    def test_a_model_with_no_ladder_ignores_the_level(self, mock_credential_manager) -> None:
        """A non-reasoning model must not acquire a level it would silently
        drop — and no warning either, since a standing config value the model
        simply cannot express is not an error, only a level out of reach."""
        config = configure_model(
            "deepseek", "deepseek-chat", mock_credential_manager, reasoning_effort="high"
        )
        assert config.spec.reasoning_efforts == ()
        assert config.spec.reasoning_effort is None

    def test_the_models_own_default_is_never_overwritten(self, mock_credential_manager) -> None:
        """``/effort auto`` RESTORES ``reasoning_default_effort``, so it has to
        stay the MODEL's documented default and not the configured one (D4).
        Overwriting it would make "auto" mean the configured level, the exact
        opposite of the withdrawal the command performs."""
        config = configure_model(
            "anthropic", "claude-opus-5", mock_credential_manager, reasoning_effort="low"
        )
        assert config.spec.reasoning_default_effort == "high"

    def test_a_level_already_in_force_is_left_alone(self, mock_credential_manager) -> None:
        """Anthropic seeds `high` directly, so asking for `high` must resolve to
        what the spec already carries. The observable guard is the value; the
        point of the ``!=`` in the implementation is to skip the copy."""
        config = configure_model(
            "anthropic", "claude-opus-5", mock_credential_manager, reasoning_effort="high"
        )
        assert config.spec.reasoning_effort == "high"

    def test_no_argument_leaves_the_builders_seed(self, mock_credential_manager) -> None:
        """``None`` is "no opinion": an absent key must not disturb the spec
        builder's own seeding, which for a direct Anthropic route is `high`."""
        config = configure_model("anthropic", "claude-opus-5", mock_credential_manager)
        assert config.spec.reasoning_effort == "high"

    def test_a_listing_narrowed_ladder_is_the_clamp_target(self, mock_credential_manager) -> None:
        """The split-brain case made concrete: a listing can offer
        medium/high/xhigh while the table for the same id offers
        none/low/medium/high/xhigh. Clamping against the TABLE would keep a
        ``low`` the route rejects; the clamp must read the SPEC's ladder, which
        ``build_model_spec`` installed from the listing."""
        widened = build_model_spec("openai", "gpt-5.4")
        narrowed = widened.model_copy(
            update={
                "reasoning_efforts": ("medium", "high", "xhigh"),
                "reasoning_default_effort": "medium",
            }
        )
        with patch("local_operator.model.configure.build_model_spec", return_value=narrowed):
            config = configure_model(
                "openai", "gpt-5.4", mock_credential_manager, reasoning_effort="low"
            )
        assert config.spec.reasoning_effort == "medium"


# ---------------------------------------------------------------------------
# The DeepSeek thinking-mode reasoning echo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hosting", "model_name", "expected"),
    [
        # The direct route's thinking-mode family: every id that renders the V4
        # thinking template, INCLUDING the pinned snapshot that ships no effort
        # ladder, because the validator is a property of the template.
        ("deepseek", "deepseek-flash", True),
        ("deepseek", "deepseek-v4-flash", True),
        ("deepseek", "deepseek-v4-pro", True),
        ("deepseek", "deepseek-v4-flash-0731", True),
        # A DOTTED id, which the vendor ships beside the hyphenated ones: a
        # separator rule that only accepted "-" would silently send this one a
        # key-less request, which is the 400 the capability exists to prevent.
        ("deepseek", "deepseek-v4.1-flash", True),
        ("deepseek", "deepseek-v4-flash-vision-exp", True),
        # A future snapshot of the same family is covered by the family rule
        # rather than by a list someone has to remember to extend.
        ("deepseek", "deepseek-v4-flash-1130", True),
        # The legacy rows must NOT get it: the non-thinking chat model does not
        # demand the echo, and the R1-era reasoner REJECTED an input
        # ``reasoning_content`` outright, so a placeholder there would be the
        # very 400 this capability prevents.
        ("deepseek", "deepseek-chat", False),
        ("deepseek", "deepseek-v3.2-chat", False),
        ("deepseek", "deepseek-reasoner", False),
        # The SAME weights behind an aggregator keep it ON, on every route that
        # can serve them. The requirement belongs to the weights, not to the
        # hosting: an aggregator load-balances one model across many endpoints
        # and DeepSeek's own is among them, so a 200 from another endpoint is
        # evidence about THAT endpoint and not about the route. Measured
        # 2026-09-13: OpenRouter lists thirteen endpoints for
        # ``deepseek/deepseek-v4.1-flash`` including DeepSeek's, and the request
        # our own probe sent was served by ``Together``.
        ("openrouter", "deepseek/deepseek-v4-flash", True),
        ("openrouter", "deepseek/deepseek-v4-flash-0731", True),
        ("openrouter", "deepseek/deepseek-v4.1-flash", True),
        ("radient", "deepseek/deepseek-v4-flash", True),
        # ...including a HuggingFace-style owner prefix, which is the same
        # namespace shape under a different name.
        ("openrouter", "deepseek-ai/DeepSeek-V4-Flash", True),
        # An aggregator's route to a NON-thinking DeepSeek row still gets
        # nothing, and no other family gains a DeepSeek-only field.
        ("openrouter", "deepseek/deepseek-chat", False),
        ("openrouter", "deepseek/deepseek-reasoner", False),
        ("openrouter", "deepseek/deepseek-v3.2-chat", False),
        ("openai", "gpt-5.2", False),
        ("anthropic", "claude-opus-5", False),
    ],
)
def test_reasoning_echo_capability_is_derived_per_route(hosting, model_name, expected):
    assert build_model_spec(hosting, model_name).requires_reasoning_echo is expected


def test_reasoning_echo_capability_ignores_the_route_namespace_only():
    """The family rule reads the LAST path segment, and nothing else.

    Pinned separately from the table above because the failure it prevents is
    silent in both directions: an anchored rule matched against a namespaced id
    (``deepseek/deepseek-v4.1-flash``) drops the family entirely, and one that
    stripped every ``deepseek``-looking segment would match unrelated ids.
    """
    from local_operator.model.configure import _served_model_family

    assert _served_model_family("deepseek/deepseek-v4.1-flash") == "deepseek-v4.1-flash"
    assert _served_model_family("deepseek-flash") == "deepseek-flash"
    assert _served_model_family("vendor/deepseek/DeepSeek-V4-Flash") == "DeepSeek-V4-Flash"
    # The KNOWN limit, pinned so the docstring's claim is executable: only a
    # ``/`` namespace is stripped, so the harness's own normalised
    # ``provider_smodel`` spelling passes through untouched and matches no family
    # rule. No live caller passes one; this row is here to fail the day one does
    # (review round 1, NIT 2).
    assert _served_model_family("minimax_sminimax-m3") == "minimax_sminimax-m3"


@pytest.mark.parametrize("provider", ["ollama", "vllm", "llamacpp", "lmstudio"])
def test_a_local_server_serving_the_weights_is_left_alone(provider):
    """A user-operated server keeps today's body.

    The local route builds its spec through ``local_model_spec`` rather than
    this derivation, and a server the user runs themselves is not the vendor's
    endpoint: the echo belongs on the routes that reach it, and injecting a
    sentence into a local server's request on a hunch about its chat template
    is not a change this capability should make.
    """
    assert build_model_spec(provider, "deepseek-v4-flash").requires_reasoning_echo is False


def test_the_direct_route_contract_cannot_be_dropped_by_omission():
    """A spec built OUTSIDE ``build_model_spec`` behaves identically to one built by it.

    The echo capability used to be a local in ``build_model_spec``, so the same
    ``(provider, model_id)`` behaved differently depending on who built the spec:
    echo off is the HTTP 400 the capability exists to prevent. The field shows
    what that costs -- 76 sessions carry the refusal wording -- so the echo is now
    derived at ``ModelSpec`` construction and this pins it against the builder
    rather than against a literal.

    The EFFORT LADDER is deliberately NOT part of this hook, and this test pins
    that too: the ladder is what decides whether the status band paints an effort
    segment at all, and the cold viewer and draft preview render specs built by
    this path, so deriving it here moved a rendered surface for a backend fix.
    It keeps its one owner, ``build_model_spec``, which is also the only site that
    can see a provider listing.
    """
    for provider, model_id in (
        ("deepseek", "deepseek-flash"),
        # The ``<hosting>/``-qualified spelling of the same name, which is what
        # a session's own saved selection and a user-typed ``/model`` carry.
        ("deepseek", "deepseek/deepseek-flash"),
    ):
        derived = build_model_spec(provider, model_id)
        built = ModelSpec(provider=provider, model_id=model_id)
        assert built.requires_reasoning_echo is True
        assert built.requires_reasoning_echo is derived.requires_reasoning_echo
        assert derived.reasoning_efforts == ("none", "low", "high", "max")
        assert built.reasoning_efforts == (), "the hook leaves the ladder to the builder"


def test_the_construction_time_derivation_leaves_every_other_route_alone():
    """Only the DeepSeek thinking contract is derived, and only for the ids it applies to.

    Two halves, because both failure directions are silent. A rule that filled
    the echo everywhere would put a sentence into every unrelated provider's
    request; one that filled the ladder everywhere would offer ``/effort`` rungs
    a route rejects. And the legacy rows must keep NOTHING, for the reason the
    table above gives: ``deepseek-reasoner`` rejects an input
    ``reasoning_content`` outright, so deriving the echo there would be the very
    400 the capability exists to prevent.
    """
    for provider, model_id in (
        ("anthropic", "claude-opus-5"),
        ("openai", "gpt-5.2"),
        ("deepseek", "deepseek-chat"),
        ("deepseek", "deepseek-reasoner"),
        # A LOCAL server serving these very weights, which is NOT hypothetical:
        # ``build_model_spec`` returns ``local_model_spec`` for these providers
        # before any rule runs, so a family rule applied at construction would
        # have made a locally-served model carry a sentence per assistant turn
        # that the builder never sent. Caught by
        # ``test_a_local_server_serving_the_weights_is_left_alone``.
        ("ollama", "deepseek-v4-flash"),
        ("llamacpp", "deepseek-v4-flash"),
        ("", ""),
    ):
        built = ModelSpec(provider=provider, model_id=model_id)
        assert built.requires_reasoning_echo is False, (provider, model_id)
        assert built.reasoning_efforts == (), (provider, model_id)
    # ...and the hook does not touch the ladder for a route it DOES derive the
    # echo for, so the four documented direct ids come out with no ladder from a
    # direct construction -- whichever route, the ladder is the builder's.
    for model_id in ("deepseek-v4-pro", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"):
        built = ModelSpec(provider="deepseek", model_id=model_id)
        assert built.requires_reasoning_echo is True, model_id
        assert built.reasoning_efforts == (), model_id
    # ...while a caller's OWN ladder is still carried through untouched.
    kept = ModelSpec(
        provider="openrouter", model_id="deepseek/deepseek-v4.1-flash", reasoning_efforts=("low",)
    )
    assert kept.reasoning_efforts == ("low",)


def test_a_wire_model_spec_round_trip_keeps_the_derived_contract():
    """The viewer/attached facades carry specs as JSON; the contract survives it.

    ``FrontendModelSpec`` is what a cold viewer, the desktop draft preview and
    the runtime's own state snapshots exchange, and a deserialised spec that lost
    the capability would put the viewer's spec and the runtime's out of step --
    which is the divergence this whole derivation exists to remove.
    """
    from local_operator.session.frontend_state import FrontendModelSpec

    wire = FrontendModelSpec(
        provider="deepseek", model_id="deepseek-flash", reasoning_effort="high"
    )
    assert wire.requires_reasoning_echo is True
    restored = FrontendModelSpec.model_validate(wire.model_dump(mode="json"))
    assert restored.requires_reasoning_echo is True


def test_a_defaults_excluding_dump_survives_a_stated_false():
    """A stated "no echo" survives the dump shape that drops defaults (review MINOR-1).

    The hook's escape hatch is a STATED ``False``, and a plain ``bool`` default
    cannot tell that statement apart from an absent field once a persister dumps
    with ``exclude_defaults=True``: the ``False`` IS the default, so it is dropped
    and the re-validated spec derives the echo back on. The field's default is
    therefore ``None`` -- "nobody stated a value" -- which ``False`` is no longer
    equal to, so the statement survives the trip. No production caller dumps
    ``ModelSpec`` this way today (``session/transcript.py``'s
    ``exclude_defaults`` is for ``Message``), which is exactly why the guard is a
    test rather than a code path: the next persister would have landed on it.
    """
    from local_operator.session.frontend_state import FrontendModelSpec

    stated_off = ModelSpec(provider="deepseek", model_id="deepseek-flash").model_copy(
        update={"requires_reasoning_echo": False}
    )
    assert stated_off.requires_reasoning_echo is False
    dropped = stated_off.model_dump(mode="python", exclude_defaults=True)
    assert "requires_reasoning_echo" in dropped, "the statement must not look like a default"
    assert ModelSpec.model_validate(dropped).requires_reasoning_echo is False
    assert FrontendModelSpec.model_validate(dropped).requires_reasoning_echo is False
    # ...and the same dump shape still DERIVES for a spec that stated nothing.
    assert (
        ModelSpec.model_validate(
            ModelSpec(provider="deepseek", model_id="deepseek-flash").model_dump(
                mode="python", exclude_defaults=True
            )
        ).requires_reasoning_echo
        is True
    )
    # An explicit ``None`` is the other spelling of "unstated", and it resolves to
    # a real bool rather than leaking a third state to every reader.
    assert (
        ModelSpec(
            provider="deepseek", model_id="deepseek-flash", requires_reasoning_echo=None
        ).requires_reasoning_echo
        is True
    )


def test_the_legacy_escape_hatch_for_a_hand_built_spec_still_works():
    """A spec that STATES it does not carry the echo keeps saying so.

    The construction hook fills only what a caller left out, so a spec kept
    from the pre-fix shape can still be built -- which is not a convenience but
    the only way to measure anything here:
    ``scripts/deepseek_reasoning_echo_probe.py`` reproduces the refusal by
    building the OFF body from ``model_copy(update={"requires_reasoning_echo":
    False})``, and a hook that overwrote it would delete the measurement rather
    than fix the bug. Pinned through BOTH routes a spec instance travels -- a
    nested field of ``ChatRequest``/``LoopConfig``, and a dump/re-validate
    round trip -- because pydantic re-runs validators on nested instances and a
    later move to ``mode="after"`` would silently restore the fill here.
    """
    from local_operator.harness.types import ChatRequest, LoopConfig, Message

    derived = ModelSpec(provider="deepseek", model_id="deepseek-flash")
    assert derived.requires_reasoning_echo is True
    without = derived.model_copy(update={"requires_reasoning_echo": False})
    assert without.requires_reasoning_echo is False
    assert ChatRequest(model=without).model.requires_reasoning_echo is False
    config = LoopConfig(
        model=without,
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        stream_fn=lambda *args, **kwargs: None,
    )
    assert config.model.requires_reasoning_echo is False
    revalidated = ModelSpec.model_validate(without.model_dump(mode="python"))
    assert revalidated.requires_reasoning_echo is False
    # ...while omitting it is still filled, which is the half that matters.
    assert ModelSpec(provider="deepseek", model_id="deepseek-flash").requires_reasoning_echo is True


# ---------------------------------------------------------------------------
# decision_only: the live switch is the last door (review round 2, MAJOR 1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spelling", ["typesafe", "TypeSafe", "TYPESAFE", " typeSafe "])
def test_build_model_spec_refuses_a_decision_only_provider(spelling: str) -> None:
    """The chokepoint every LIVE switch builds through refuses Jev.

    WHY here rather than in each surface: ``/model`` (typed), the viewer's routed
    ``/model`` and the wire's ``set_model`` op all land in this one function and all
    send whatever it returns on the next request. Refusing once, at the boundary the
    value crosses, is the same argument the catalogue, the ranking, the resolver and
    the failover chain already follow — and unlike those, this door needs no poisoned
    journal: one typed command was enough (the reviewer reached it on a real session
    in five calls).

    The sentence is asserted, not just the raise: a refusal nobody can read is a
    session that looks broken.

    EVERY SPELLING is parametrised, which is the whole point of this test since round
    3: ``get_provider_definition`` is a dict keyed by lowercase ids, so a mixed-case
    ``TypeSafe`` used to sail past every decision-only check and put a live session on
    a provider that 400s every turn (reproduced on a real session). A lowercase-only
    test cannot see that class — and the wire's ``set_model`` op takes the frame's
    string verbatim, so the spelling is not the user's alone.
    """
    with pytest.raises(ValueError) as refused:
        build_model_spec(spelling, "jev-1.13")
    message = str(refused.value)
    assert "serves decision-model calls, not chat completions" in message
    # The id is NORMALISED in the message, so a user who typed "TypeSafe" is told
    # about the provider that exists rather than about their spelling of it.
    assert "'typesafe'" in message
    # …and it is NOT the local-spec shortcut answering: a chat provider still builds.
    assert build_model_spec("deepseek", "deepseek-flash").provider == "deepseek"


def test_the_provider_controller_refuses_it_where_both_tui_paths_call_it() -> None:
    """``ProviderController.resolve_model`` is the exact call the TUI makes.

    ``/model``'s gate checks ``self._providers.provider(provider) is None``, and that
    lookup is ``get_provider_definition`` — which DOES answer for ``typesafe`` (it is
    a shipped provider with a shipped login), so the gate cannot stand in for this
    refusal. This is the call underneath it.
    """
    from local_operator.providers.controller import ProviderController

    # ``__new__``: this method is ``build_model_spec`` and nothing else (the
    # controller's own state never participates), so booting an auth store to reach
    # it would test the construction rather than the refusal.
    controller = ProviderController.__new__(ProviderController)
    with pytest.raises(ValueError) as refused:
        controller.resolve_model("TypeSafe", "jev-1.13")
    assert "not chat completions" in str(refused.value)


def test_the_router_ladder_is_scoped_to_the_router_route_not_the_hosting() -> None:
    """The router's ladder and seed are keyed on the ROUTE AND the id, and this
    is the control that proves neither half alone is enough.

    Every OTHER aggregator id keeps the ordinary rules: no ladder from an
    id-keyed table (a vendor model the harness has not transcribed) and, on an
    aggregator hosting, no seeded default either. If the router exception had
    been implemented as "any aggregator hosting seeds its default" or "any id
    named `auto` gets the ladder", one of the arms below would have moved.
    """
    # A non-router id on an aggregator hosting: unchanged — no ladder, no seed.
    #
    # The canonical id is a bare vendor id the table does not transcribe, so
    # the ladder is empty and nothing is seeded (aggregator route).
    untranscribed = build_model_spec("radient", "some-vendor/untranscribed-1")
    assert untranscribed.reasoning_efforts == ()
    assert untranscribed.reasoning_effort is None

    # A router id on a NON-aggregator hosting: `auto` is a local model there.
    local_auto = build_model_spec("ollama", "auto")
    assert local_auto.reasoning_efforts == ()
    assert local_auto.reasoning_effort is None


@pytest.mark.parametrize("provider", ["radient", "radient-key"])
def test_the_radient_router_spec_supports_fast_mode_and_births_off(provider: str) -> None:
    """The SINGLE source reaches the spec the session and TUI read.

    Static support is deliberate: Radient decides per organization whether the
    router has a fast route, and only a request can ask. The 4xx refusal is the
    feedback path, so the dial must be offered before a request exists; a fresh
    spec still starts off because fast mode is a premium opt-in.
    """
    spec = build_model_spec(provider, "auto")
    assert spec.supports_fast_mode is True
    assert spec.fast_mode is False

    explicit = build_model_spec(provider, "deepseek/deepseek-v4.1-flash")
    assert explicit.supports_fast_mode is False


def test_a_no_data_route_publishes_no_output_cap() -> None:
    """The router routes are the measured case: no data is NOT an 8k cap.

    The registry's ``aggregator_router_model_info`` carries the legacy sentinel
    ``max_tokens = -1`` -- "the SELECTED model's cap is unknown" -- because a
    router dispatches per request and none of its routes is fixed. That fact has
    to survive into the spec, and it did not: the builder seeded
    ``UNKNOWN_MAX_OUTPUT`` (8192), so ``turn_output_budget``
    (``min(131072, advertised)``) put 8192 on the wire for EVERY router request.
    A reasoning-heavy turn spent the whole budget thinking, emitted no text and
    no calls, and returned ``stop_reason='length'`` -- measured across the fleet
    at 138 stops with ``output_tokens == reasoning_tokens == 8192``, 141 of those
    stops on ``radient/auto``, and 140 of the 149 silent ones inside child
    sessions. So this is
    not a rendering nit: the number decided whether a delegated child produced
    anything at all.

    ``0`` then means "no data" to the budget, which routes it to the 131072
    policy ceiling rather than to a stand-in.
    """
    from local_operator.model.registry import get_model_info

    # The sentinel itself, first: the spec assertion below is only meaningful if
    # the row really is a no-data row rather than one this test happens to know.
    assert get_model_info("radient", "auto").max_tokens == -1
    for hosting in ("radient", "radient-key", "openrouter"):
        spec = build_model_spec(hosting, "auto")
        assert spec.max_output_tokens == 0, (hosting, spec.max_output_tokens)

    # The CONTROL that makes the change a no-data rule and not a blanket zero: a
    # shipped row that STATES a cap keeps its number, so a real provider limit is
    # still honoured (and still lowers the ask -- that is the narrowing arm the
    # budget is built on).
    stated = build_model_spec("anthropic", "claude-opus-5-5")
    assert stated.max_output_tokens == 128_000


def test_a_no_data_route_is_not_clamped_by_the_policy_budget() -> None:
    """End to end, across the two modules: the no-data spec gets the POLICY.

    The unit pins in ``tests/unit/harness/test_types.py`` state the budget rule;
    this one states that the rule and the builder now agree, which is the actual
    defect -- either half alone passed before the fix.
    """
    from local_operator.harness.types import (
        DEFAULT_TURN_OUTPUT_TOKENS,
        turn_output_budget,
    )

    router = build_model_spec("radient", "auto")
    assert turn_output_budget(router) == DEFAULT_TURN_OUTPUT_TOKENS


@pytest.mark.parametrize("provider", ["radient", "radient-key"])
def test_a_listing_narrows_router_depths_but_keeps_the_auto_sentinel(monkeypatch, provider) -> None:
    """Operator report 2026-12-09: Radient ``auto`` at Auto effort did not run at
    the server's ``max``. Radient's listing publishes an ``auto`` row with the
    ROUTED model's depths (Muse Ember: none/low/high/xhigh/max) and no ``auto``
    member; letting it replace the ladder dropped the sentinel, unseeded the
    route and clamped an explicit ``auto`` to "send nothing"."""
    import local_operator.model.configure as configure_mod
    from local_operator.model.effort import resolve_effort_in

    published = ("none", "low", "high", "xhigh", "max")  # radient.listing.json, 2026-12-09
    monkeypatch.setattr(
        configure_mod,
        "_listing_effort",
        lambda p, m: published if (p, m) == (provider, "auto") else None,
    )

    spec = build_model_spec(provider, "auto")
    # The listing still governs the depth rungs; the sentinel leads them.
    assert spec.reasoning_efforts == ("auto", *published)
    # Born at default: the route's own seed, which the server resolves.
    assert spec.reasoning_effort == "auto"
    # An explicit Auto (the phone's rung, ``/effort auto``) is kept, not clamped away.
    assert resolve_effort_in(spec.reasoning_efforts, spec.reasoning_effort, "auto") == "auto"
    # A depth the listing narrowed away still clamps to its nearest listed rung.
    assert resolve_effort_in(spec.reasoning_efforts, spec.reasoning_effort, "medium") == "low"


def test_a_listing_never_adds_a_sentinel_to_openrouters_router(monkeypatch) -> None:
    """OpenRouter has no ``auto`` enum member (it 400s), so nothing is re-prefixed."""
    import local_operator.model.configure as configure_mod

    monkeypatch.setattr(
        configure_mod,
        "_listing_effort",
        lambda p, m: ("low", "high") if (p, m) == ("openrouter", "openrouter/auto") else None,
    )
    spec = build_model_spec("openrouter", "openrouter/auto")
    assert spec.reasoning_efforts == ("low", "high")
    assert "auto" not in spec.reasoning_efforts


def test_the_router_seed_is_the_routes_own_default_per_provider() -> None:
    """The SEED is asked of ``aggregator_router_effort_default`` rather than a
    shared constant, so it is keyed on the provider beside the ladder and the
    two cannot drift.

    This is the half the ladder-membership test cannot see: the Radient router
    seeds its ``auto`` sentinel (the server resolves it), while OpenRouter --
    with no ``auto`` enum member -- seeds ``high``. A shared default would leave
    one route wrong.
    """
    from local_operator.model.configure import aggregator_router_effort_default

    assert aggregator_router_effort_default("radient", "auto") == "auto"
    assert aggregator_router_effort_default("radient-key", "auto") == "auto"
    assert aggregator_router_effort_default("openrouter", "auto") == "high"

    # Non-router routes have NO seed: the sibling returns None, which is what
    # keeps the ``if router_levels`` branch the only place a seed is applied.
    assert aggregator_router_effort_default("ollama", "auto") is None
    assert aggregator_router_effort_default("radient", "some-vendor/other") is None


def test_build_model_spec_carries_a_stated_audio_capability_and_defaults_closed() -> None:
    """The discovery chain's LAST hop: ``ModelInfo`` -> ``ModelSpec``.

    ``test_configure``'s modality test pins the discovery hop
    (``_info_from_listing``), and ``test_types`` pins the field's default; this
    pins the junction between them: a STATED capability survives
    ``build_model_spec``, and everything unstated — an explicit ``None``, or a
    duck-typed stub without the attribute at all — keeps the safe ``False``.
    That is the wrong-True asymmetry the field documents, enforced at the one
    boundary every path builds a spec through.
    """
    from types import SimpleNamespace

    # The stub shape mirrors ``test_naming``'s stand-in: every NOT-dunder
    # attribute a real info carries EXCEPT the one under test, because that
    # absence is the case being pinned.
    base: dict[str, Any] = dict(
        id="muse-spark-1.3",
        name="Muse Spark",
        description="test",
        context_window=200_000,
        max_tokens=64_000,
        supports_images=True,
        supports_prompt_cache=True,
    )

    stated = build_model_spec(
        "openrouter", "meta/muse-spark-1.3", ModelInfo(**base, supports_audio_input=True)
    )
    assert stated.supports_audio_input is True

    unstated = build_model_spec("openrouter", "meta/muse-spark-1.3", ModelInfo(**base))
    assert unstated.supports_audio_input is False

    # Typed ``Any`` to say it deliberately: the point is a stand-in that is
    # NOT a ModelInfo, the shape ``test_naming`` pins for the same defensive read.
    stub: Any = SimpleNamespace(**base)
    assert build_model_spec("openrouter", "meta/muse-spark-1.3", stub).supports_audio_input is False


# ---------------------------------------------------------------------------
# Pinned-child fallback integrity at the quota boundary
# ---------------------------------------------------------------------------
#
# ``_first_available_fallback``'s ``different_provider`` preference is
# ADVISORY beneath the pin policy: a pinned route's candidates are ordered
# family-first, and under the explicit strict ``retry.pinnedFallback:
# same-family`` opt-in cross-vendor targets are refused outright — with a
# notice, because "no fallback" would otherwise read as "configure one"
# while one IS configured. Under the shipped default the cross-vendor target
# is entered as the announced last resort instead.


@pytest.mark.asyncio
async def test_a_pinned_preflight_activates_the_same_family_target_not_the_chain_first_cross_vendor(
    tmp_path,
) -> None:
    """T6/P2: the cross-vendor target is FIRST in the chain, and the pinned
    preflight must still activate the same-family one."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.block_credential(account.id, "anthropic", block_ms=60_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    store.upsert_credential("openrouter", {"key": "sk-or-test", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {
                    "default": [
                        "openai/gpt-5.3-codex",
                        "openrouter/anthropic/claude-sonnet-5-5",
                    ]
                },
            }
        },
        session_id="session-a",
    )
    stream._route_state.launch_pin = "anthropic/claude-opus-5"

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_usage(100.0),
        ):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))

        assert store.is_blocked(account.id, "anthropic")
        assert stream._route_state.active == FallbackTarget(
            "openrouter/anthropic/claude-sonnet-5-5"
        )
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_a_pinned_preflight_with_no_same_family_target_announces_instead_of_crossing(
    tmp_path,
) -> None:
    """T6/P3 (STRICT opt-in, pinned explicitly below): pinned + strict + no
    same-family target = announce, do not cross. The cross-vendor fallback
    from the same chain must remain un-activated, and the notice must name
    the pin and the remedy. The default's cross-vendor activation is pinned
    by the test beside this one."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.block_credential(account.id, "anthropic", block_ms=60_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "pinnedFallback": "same-family",
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )
    stream._route_state.launch_pin = "anthropic/claude-opus-5"
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_usage(100.0),
        ):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))

        assert store.is_blocked(account.id, "anthropic")
        assert stream._route_state.active is None
        assert any(
            "pinned model anthropic/claude-opus-5" in notice and "retry.pinnedFallback" in notice
            for notice in notices
        ), notices
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_a_pinned_preflight_under_the_default_activates_a_cross_vendor_target(
    tmp_path,
) -> None:
    """The SHIPPED default descends cross-vendor as the last resort — at the
    quota boundary too. With no same-family hop configured the preflight
    ACTIVATES the cross-vendor target (family-first ordering does not FILTER
    it), and the strict strand notice must NOT fire: under the default there
    is no refusal to explain, and "no configured fallback" would be false."""
    store = AuthStore(tmp_path / "auth.db")
    account = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.block_credential(account.id, "anthropic", block_ms=60_000)
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {"default": ["openai/gpt-5.3-codex"]},
            }
        },
        session_id="session-a",
    )
    stream._route_state.launch_pin = "anthropic/claude-opus-5"
    notices: list[str] = []
    stream.set_notice_handler(lambda text, kind: notices.append(text))

    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=lambda *_args, **_kwargs: _anthropic_usage(100.0),
        ):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus-5"))

        assert store.is_blocked(account.id, "anthropic")
        assert stream._route_state.active == FallbackTarget("openai/gpt-5.3-codex")
        assert not any("will not cross vendors" in notice for notice in notices), notices
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_a_pinned_preflight_round_trips_an_aggregator_pin_onto_its_own_model(
    tmp_path,
) -> None:
    """F1 at the OTHER descent point: with the pin resolved THROUGH an
    aggregator (``openrouter/anthropic/claude-sonnet-5-5``), the quota
    preflight must activate the SAME model's direct route
    (``anthropic/claude-sonnet-5-5``). Before the fix that route ranked
    cross-vendor, the strict filter dropped it, and the pinned preflight
    announced a strand instead of descending — the review's F1, whose coverage
    previously only used a direct pin."""
    store = AuthStore(tmp_path / "auth.db")
    blocked = store.upsert_credential("openrouter", {"key": "sk-or-test", "source": "login"})
    store.block_credential(blocked.id, "openrouter", block_ms=60_000)
    store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "fallbackChains": {
                    "default": [
                        "openai/gpt-5.3-codex",
                        "anthropic/claude-sonnet-5-5",
                    ]
                },
            }
        },
        session_id="session-a",
    )
    stream._route_state.launch_pin = "openrouter/anthropic/claude-sonnet-5-5"

    def _usage(_client, provider, **_kwargs):
        return _anthropic_usage(100.0 if provider == "openrouter" else 40.0)

    try:
        with patch("local_operator.providers.usage.fetch_usage", side_effect=_usage):
            await stream.preflight_usage(
                ModelSpec(provider="openrouter", model_id="anthropic/claude-sonnet-5-5")
            )

        assert stream._route_state.active == FallbackTarget("anthropic/claude-sonnet-5-5")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("plan_used,paid_balance", [(100, 10), (25, 0)])
async def test_usage_preflight_keeps_openai_with_plan_or_credits(
    tmp_path, plan_used, paid_balance
) -> None:
    from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport

    store = AuthStore(tmp_path / "auth.db")
    row = store.upsert_credential("openai", _oauth("synthetic-openai", "synthetic-account"))
    store.upsert_credential("zai", {"key": "synthetic-zai", "source": "login"})
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": True, "fallbackChains": {"default": ["zai/glm-5.3"]}}},
        session_id="synthetic-credit-session",
    )
    report = UsageReport(
        provider="openai",
        limits=[
            UsageLimit("plan", "Plan", UsageAmount(used_fraction=plan_used / 100), shared=True),
            UsageLimit(
                "openai:credits",
                "Credits",
                UsageAmount(remaining=paid_balance, unit="credits"),
                paid_fallback=True,
                available=True,
            ),
        ],
    )
    try:
        with patch("local_operator.providers.usage.fetch_usage", return_value=report):
            await stream.preflight_usage(ModelSpec(provider="openai", model_id="gpt-5.3-codex"))
        assert not store.is_blocked(row.id, "openai")
        assert stream._route_state.active is None
        with patch("local_operator.providers.usage.fetch_usage", return_value=report):
            assert (
                await stream._provider_quota_availability(
                    "openai", "gpt-5.3-codex", reserve_percent=10, cache={}
                )
                == "usable"
            )
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_paid_shared_bypass_blocks_only_exhausted_spark(tmp_path) -> None:
    from local_operator.providers.failover import _recover_quota_blocked
    from local_operator.providers.usage import (
        UsageAmount,
        UsageLimit,
        UsageReport,
        usage_health,
    )

    store = AuthStore(tmp_path / "auth.db")
    row = store.upsert_credential("openai", _oauth("synthetic-openai", "synthetic-account"))
    stream = create_stream_fn(
        store, {"retry": {"usageAwareFallback": True}}, session_id="synthetic-spark"
    )
    report = UsageReport(
        provider="openai",
        limits=[
            UsageLimit("plan", "Plan", UsageAmount(used_fraction=1), shared=True),
            UsageLimit("spark", "Spark", UsageAmount(used_fraction=1), tier="spark"),
            UsageLimit(
                "paid", "Paid", UsageAmount(remaining=10), paid_fallback=True, available=True
            ),
        ],
    )
    try:
        health = usage_health(report, "gpt-spark")
        assert health.state == "depleted" and health.scope == "model"
        assert health.binding_families == ("spark",) and health.binding_labels == ("Spark",)
        with patch("local_operator.providers.usage.fetch_usage", return_value=report):
            await stream.preflight_usage(ModelSpec(provider="openai", model_id="gpt-spark"))
        assert store.is_blocked_for_model(row.id, "openai", "gpt-spark")
        assert not store.is_blocked_for_model(row.id, "openai", "gpt-codex")
        report.limits[1].amount.used_fraction = 0.25
        with patch("local_operator.providers.usage.fetch_usage", return_value=report):
            assert await _recover_quota_blocked(store, "openai", "gpt-spark") is not None
        assert not store.is_blocked_for_model(row.id, "openai", "gpt-spark")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["oauth", "api_key"])
async def test_preflight_row_is_tagged_with_its_accounts_identity_and_ref(tmp_path, route) -> None:
    """The preflight's per-account cache row names the account it measured.

    Through the real configure wiring: the fetch backfills neither field, so an
    untagged row reached the desktop panel as a nameless report that no card
    could claim. The ref is the SAME spelling the controller stamps on its own
    reports (``ProviderController._credential_ref``), or a reset chip beside
    the preflight's numbers would name a different login than the panel's.

    The API-key route stays UNTAGGED: its row is keyed by a digest of the
    secret, which is not an account label a card could be named by.
    """
    from local_operator.providers.controller import ProviderController
    from local_operator.providers.usage_cache import (
        UsageCacheStore,
        account_preflight_key,
        fingerprint_secret,
    )

    store = AuthStore(tmp_path / "auth.db")
    if route == "oauth":
        row = store.upsert_credential(
            "anthropic", {**_oauth("oauth-b", "account-b"), "email": "b@example.com"}
        )
        label = "b@example.com"
        expected = ("b@example.com", ProviderController._credential_ref(row))
    else:
        store.upsert_credential("anthropic", {"key": "sk-ant-synthetic", "source": "login"})
        label = fingerprint_secret("sk-ant-synthetic")
        expected = (None, None)
    stream = create_stream_fn(
        store, {"retry": {"usageAwareFallback": True}}, session_id="synthetic-tag"
    )
    cache = UsageCacheStore(tmp_path / "usage.db")
    stream._usage_cache = cache
    try:
        with patch(
            "local_operator.providers.usage.fetch_usage", return_value=_anthropic_usage(20.0)
        ):
            if route == "oauth":
                await stream.preflight_usage(
                    ModelSpec(provider="anthropic", model_id="claude-opus")
                )
            else:
                # The boundary preflight returns early for an API-key access;
                # the key is probed on the fallback-availability route.
                await stream._provider_quota_availability(
                    "anthropic", "claude-opus", reserve_percent=10, cache={}
                )
        cached = cache.get(account_preflight_key("anthropic", label))
        assert cached is not None
        assert (cached[0].identity, cached[0].credential_ref) == expected
    finally:
        await stream.close()
        cache.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("plan,paid", [(1, 0.25), (0.25, 1)])
async def test_legacy_paid_cache_preflight_keeps_serviceable_account(tmp_path, plan, paid) -> None:
    from local_operator.providers.usage_cache import (
        UsageCacheStore,
        account_preflight_key,
        report_from_dict,
    )

    store = AuthStore(tmp_path / "auth.db")
    row = store.upsert_credential("anthropic", _oauth("synthetic", "legacy-account"))
    stream = create_stream_fn(
        store, {"retry": {"usageAwareFallback": True}}, session_id="synthetic-legacy"
    )
    cache = UsageCacheStore(tmp_path / "usage.db")
    stream._usage_cache = cache
    report = report_from_dict(
        {
            "provider": "anthropic",
            "fetched_at": store._now_ms(),
            "limits": [
                {
                    "id": "anthropic:7d",
                    "label": "Plan",
                    "amount": {"used_fraction": plan},
                    "shared": True,
                },
                {
                    "id": "anthropic:extra",
                    "label": "Extra",
                    "amount": {"used_fraction": paid, "unit": "usd"},
                },
            ],
        }
    )
    assert report is not None
    cache.set(
        account_preflight_key("anthropic", row.data.get("email") or row.data["account_id"]),
        "anthropic",
        [report],
        expires_at_ms=store._now_ms() + 60000,
    )
    # Routing reads cached reports only under peer lease contention, never
    # merely because TTL is fresh. Exercise that real cache-serving branch.
    peer = UsageCacheStore(tmp_path / "usage.db")
    assert peer.try_lease(
        account_preflight_key("anthropic", row.data.get("email") or row.data["account_id"])
    )
    try:
        with patch(
            "local_operator.providers.usage.fetch_usage",
            side_effect=AssertionError("peer cached report must not duplicate probe"),
        ):
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus"))
        assert not store.is_blocked_for_model(row.id, "anthropic", "claude-opus")
        assert stream._route_state.active is None
    finally:
        await stream.close()
        cache.close()
        peer.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("used,remaining", [(1250, -1150), (10000, -9900), (12.5, 87.5), (100, 0)])
@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("stale", [False, True])
async def test_genuine_historical_paid_wire_requires_trustworthy_refresh(
    tmp_path, monkeypatch, used, remaining, refresh, stale
) -> None:
    import json

    from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
    from local_operator.providers.usage_cache import (
        UsageCacheStore,
        account_preflight_key,
    )

    # Exact outputs derived by executing f49df9fcf's actual producer: legacy
    # used_credits1250/10000 and modern spend1250/10000 (cap10000, places2).
    # Old wire omits producer provenance; even apparently correct amounts cannot
    # safely establish whether the legacy parser's unscaled units were involved.
    store = AuthStore(tmp_path / "auth.db")
    row = store.upsert_credential("anthropic", _oauth("synthetic", "historical-account"))
    stream = create_stream_fn(
        store, {"retry": {"usageAwareFallback": True}}, session_id="fake-historical"
    )
    cache = UsageCacheStore(tmp_path / "usage.db")
    peer = UsageCacheStore(tmp_path / "usage.db")
    stream._usage_cache = cache
    monkeypatch.setattr(store, "_usage_cache_store", lambda: cache)
    key = account_preflight_key("anthropic", row.data.get("email") or row.data["account_id"])
    wire = {
        "provider": "anthropic",
        "fetched_at": store._now_ms() - (3600000 if stale else 0),
        "limits": [
            {"id": "anthropic:7d", "label": "Plan", "shared": True, "amount": {"used_fraction": 1}},
            {
                "id": "anthropic:extra",
                "label": "Extra",
                "amount": {
                    "used": used,
                    "limit": 100,
                    "remaining": remaining,
                    "used_fraction": None,
                    "unit": "usd",
                },
            },
        ],
    }
    conn = cache._connect()
    assert conn is not None
    conn.execute(
        "INSERT INTO usage_reports VALUES (?, ?, ?, ?, ?, ?)",
        (
            key,
            "anthropic",
            json.dumps([wire]),
            store._now_ms(),
            store._now_ms() + 60000,
            store._now_ms(),
        ),
    )
    conn.commit()
    assert peer.try_lease(key)
    trusted = UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit("anthropic:7d", "Plan", UsageAmount(used_fraction=1), shared=True),
            UsageLimit(
                "anthropic:extra",
                "Extra",
                UsageAmount(used=12.5, limit=100),
                paid_fallback=True,
                available=True,
                supersedes_tiers=True,
            ),
        ],
    )
    try:
        assert not cache.get(key, include_expired=True)
        assert store._cached_quota_health(row, "anthropic", "claude-opus", store._now_ms()) is None
        with patch(
            "local_operator.providers.usage.fetch_usage", return_value=trusted if refresh else None
        ) as fetch:
            await stream.preflight_usage(ModelSpec(provider="anthropic", model_id="claude-opus"))
        fetch.assert_awaited_once()
        assert not store.is_blocked_for_model(row.id, "anthropic", "claude-opus")
        assert stream._route_state.active is None
    finally:
        await stream.close()
        peer.close()
        store.close()


# ---------------------------------------------------------------------------
# Model listing: a provider login lent by a mesh owner
# ---------------------------------------------------------------------------

OWNER_DEVICE = "d_00000000000000000000000000000001"


@pytest.fixture
def holder_root(tmp_path, monkeypatch):
    """A config root where ANOTHER device owns ``radient`` and lends it here."""
    from local_operator.network.credentials import placement as placement_mod
    from local_operator.network.identity import mint

    root = tmp_path / "holder"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    identity = mint(root, name="node")
    document = placement_mod.PlacementDocument(
        "n_model_listing_borrow", root=root, written_by=OWNER_DEVICE
    )
    document.declare(
        "radient",
        owner_device=OWNER_DEVICE,
        owner_device_name="head",
        provider="radient",
        identity_label="damian@example.test",
        by=OWNER_DEVICE,
    )
    document.grant("radient", identity.device_id, by=OWNER_DEVICE)
    document.save()
    return root


def test_the_listing_borrows_a_provider_login_from_an_owner(holder_root, monkeypatch) -> None:
    """The model picker's path had the same gap as classification (design §7)."""
    from local_operator.model import configure as configure_mod
    from local_operator.network import credentials as credentials_pkg

    calls: list[tuple[str, object]] = []

    async def fake_borrow(provider: str, config_dir=None) -> str:
        calls.append((provider, config_dir))
        return "lent-listing-token"

    monkeypatch.setattr(credentials_pkg, "borrowed_provider_key", fake_borrow)

    assert configure_mod._oauth_listing_token("radient", base=holder_root) == (
        "lent-listing-token",
        False,
        None,
    )
    assert calls == [("radient", holder_root)]


def test_the_listing_does_not_construct_a_mesh_store_without_placement(
    tmp_path, monkeypatch
) -> None:
    from local_operator.model import configure as configure_mod
    from local_operator.network.credentials import store as mesh_store

    root = tmp_path / "bare"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))

    def explode(*args, **kwargs):
        raise AssertionError("a zero-peer device must not construct a mesh store")

    monkeypatch.setattr(mesh_store, "build_auth_store", explode)

    assert configure_mod._oauth_listing_token("radient", base=root) == ("", False, None)


@pytest.mark.asyncio
async def test_the_listing_bridge_does_not_wait_forever_in_a_running_loop(
    holder_root, monkeypatch
) -> None:
    """F5: the thread branch caps the caller's wait; the daemon finishes on its own."""
    from local_operator.model import configure as configure_mod
    from local_operator.network import credentials as credentials_pkg

    async def slow_borrow(provider: str, config_dir=None) -> str:
        await asyncio.sleep(5.0)
        return "late-token"

    monkeypatch.setattr(credentials_pkg, "borrowed_provider_key", slow_borrow)

    started = time.monotonic()
    assert configure_mod._oauth_listing_token("radient", base=holder_root) == ("", False, None)
    elapsed = time.monotonic() - started

    assert elapsed < 3.0, "the running-loop branch must not wait out the borrow"


@pytest.mark.asyncio
async def test_session_stream_fn_uses_300s_http_keepalive_without_http2(tmp_path) -> None:
    """SessionStreamFn's shared httpx pool holds idle sockets for 300 s without HTTP/2."""
    store = AuthStore(tmp_path / "auth.db")
    stream = create_stream_fn(store, {}, session_id="session-keepalive-pool")
    try:
        pool = stream._http._transport._pool  # type: ignore[attr-defined]
        assert pool._max_connections == 100
        assert pool._max_keepalive_connections == 20
        assert pool._keepalive_expiry == 300.0
        assert pool._http2 is False
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_aida_scoped_fable_depletion_does_not_sawtooth_and_recovers_on_reset(
    tmp_path, monkeypatch
) -> None:
    """Exact Aida repro: shared anthropic:7d is healthy while scoped
    anthropic:7d:fable is 100% depleted with usageAwareFallback=False.

    Boundaries must NOT arm a probe, emit settle edges, write 'back to'
    notices, or touch Anthropic while Fable remains depleted — even past the
    60s cooldown — while claude-sonnet-5-5 still reports auth available. Once
    anthropic:7d:fable's resets_at_ms passes, the next boundary past cooldown
    probes claude-fable-5-2 and settles back ONCE on a non-error stream."""
    from local_operator.providers.usage_cache import (
        UsageCacheStore,
        account_preflight_key,
    )

    store: AuthStore | None = None
    cache: UsageCacheStore | None = None
    stream: SessionStreamFn | None = None
    try:
        store = AuthStore(tmp_path / "auth.db")
        acc_a = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
        acc_b = store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
        store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})

        cache = UsageCacheStore(tmp_path / "usage_cache.db")
        monkeypatch.setattr(store, "_usage_cache_store", lambda: cache)

        def _seed_fable(resets_at_ms: int) -> None:
            assert cache is not None
            now_ms = int(time.time() * 1000)
            for row, seven_day in ((acc_a, 0.53), (acc_b, 0.81)):
                report = UsageReport(
                    provider="anthropic",
                    fetched_at=now_ms,
                    limits=[
                        UsageLimit(
                            id="anthropic:5h",
                            label="5 hour",
                            amount=UsageAmount(used_fraction=0.20, unit="percent"),
                            shared=True,
                            resets_at_ms=now_ms + 3 * 3600 * 1000,
                        ),
                        UsageLimit(
                            id="anthropic:7d",
                            label="7 day",
                            amount=UsageAmount(used_fraction=seven_day, unit="percent"),
                            shared=True,
                            resets_at_ms=now_ms + 48 * 3600 * 1000,
                        ),
                        UsageLimit(
                            id="anthropic:7d:fable",
                            label="7 day (Fable)",
                            amount=UsageAmount(used_fraction=1.0, unit="percent"),
                            tier="fable",
                            resets_at_ms=resets_at_ms,
                        ),
                    ],
                )
                identity = row.data.get("email") or row.data["account_id"]
                key = account_preflight_key("anthropic", identity)
                cache.set(key, "anthropic", [report], expires_at_ms=now_ms + 60_000)

        _seed_fable(int(time.time() * 1000) + 16 * 3600 * 1000)

        stream = create_stream_fn(
            store,
            {
                "retry": {
                    "usageAwareFallback": False,
                    "baseDelayMs": 1,
                    "maxRetries": 0,
                    "fallbackChains": {
                        "anthropic/claude-fable-5-2": [
                            {"provider": "openai", "model": "gpt-6.2-sol", "effort": "xhigh"}
                        ]
                    },
                }
            },
            session_id="session-aida-repro",
        )
        stream._usage_cache = cache

        edges: list[tuple[Any, str]] = []
        notices: list[str] = []
        called: list[str] = []
        stream.set_route_handler(lambda target, reason: edges.append((target, reason)))
        stream.set_notice_handler(lambda text, kind: notices.append(f"{kind}:{text}"))

        class _RecordingClient:
            async def stream(self, req: ChatRequest, _key: str | None, **_kwargs: Any):
                called.append(f"{req.model.provider}/{req.model.model_id}")
                yield StreamEndEvent(stop_reason="stop", usage=Usage())

        stream._client_for = lambda _spec: _RecordingClient()  # type: ignore[method-assign]
        fable = ModelSpec(provider="anthropic", model_id="claude-fable-5-2")
        # First turn fails over from depleted Fable to openai/gpt-6.2-sol (xhigh).
        stream.begin_message()
        async for _ in stream(ChatRequest(model=fable, messages=[Message.user("turn 0")]), None):
            pass
        assert stream._route_state.active == FallbackTarget("openai/gpt-6.2-sol", "xhigh")
        assert stream._route_state.quota_pinned is True
        assert called == ["openai/gpt-6.2-sol"]
        assert len(edges) == 1

        # Model-scoped check differentiates Fable (depleted) from Sonnet (healthy shared 7d).
        assert await stream._target_has_auth(FallbackTarget("anthropic/claude-fable-5-2")) is False
        assert await stream._target_has_auth(FallbackTarget("anthropic/claude-sonnet-5-5")) is True

        edges.clear()
        notices.clear()
        called.clear()

        # Multiple subsequent boundaries past both TTL and 60s cooldown produce zero churn.
        for idx in range(3):
            stream._usage_checked_at = 0.0
            stream._route_state.primary_retry_at_ms = 0
            stream.begin_message()
            await stream.preflight_usage(fable)
            assert stream._route_state.primary_probe_pending is False
            assert stream._route_state.active == FallbackTarget("openai/gpt-6.2-sol", "xhigh")
            async for _ in stream(
                ChatRequest(model=fable, messages=[Message.user(f"turn {idx + 1}")]), None
            ):
                pass

        assert called == ["openai/gpt-6.2-sol", "openai/gpt-6.2-sol", "openai/gpt-6.2-sol"]
        assert edges == []
        assert not any("back to" in notice for notice in notices)

        # Once anthropic:7d:fable resets_at_ms passes, the next boundary past
        # cooldown arms a probe and settles back ONCE after Fable serves.
        _seed_fable(int(time.time() * 1000) - 1_000)
        stream._usage_checked_at = 0.0
        stream._route_state.primary_retry_at_ms = 0
        called.clear()

        stream.begin_message()
        await stream.preflight_usage(fable)
        assert stream._route_state.primary_probe_pending is True
        assert stream._route_state.active == FallbackTarget("openai/gpt-6.2-sol", "xhigh")
        assert edges == []

        async for _ in stream(ChatRequest(model=fable, messages=[Message.user("recovered")]), None):
            pass

        assert called == ["anthropic/claude-fable-5-2"]
        assert stream._route_state.active is None
        assert stream._route_state.primary_probe_pending is False
        assert edges == [(None, "primary model recovered")]
        assert sum("back to anthropic/claude-fable-5-2" in notice for notice in notices) == 1
    finally:
        if stream is not None:
            await stream.close()
        if cache is not None:
            cache.close()
        if store is not None:
            store.close()


@pytest.mark.asyncio
async def test_target_has_auth_respects_model_scoped_block_and_is_read_only(tmp_path) -> None:
    """``_target_has_auth`` passes ``model_id`` and ``read_only=True`` so
    model-scoped SQL blocks exclude only that family without pinning stickiness."""
    store = AuthStore(tmp_path / "auth.db")
    row = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.block_credential(row.id, "anthropic", block_scope="model:fable", block_ms=600_000)
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": False}},
        session_id="session-model-block",
    )
    try:
        assert store.session_credential_id("anthropic", "session-model-block") is None
        assert await stream._target_has_auth(FallbackTarget("anthropic/claude-fable-5-2")) is False
        assert await stream._target_has_auth(FallbackTarget("anthropic/claude-sonnet-5-5")) is True
        assert store.session_credential_id("anthropic", "session-model-block") is None
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_target_has_auth_supports_narrow_auth_double() -> None:
    """Narrow test doubles declaring only ``(provider, session_id)`` stay compatible."""

    class _NarrowAuth:
        def __init__(self, value: str | None = "sk-narrow", *, fail: bool = False) -> None:
            self.calls: list[tuple[str, str | None]] = []
            self._value = value
            self._fail = fail

        async def get_api_key(self, provider: str, session_id: str | None = None) -> str | None:
            self.calls.append((provider, session_id))
            if self._fail:
                raise TypeError("internal bug inside double")
            return self._value

    narrow = _NarrowAuth("sk-narrow")
    stream = create_stream_fn(narrow, {}, session_id="session-narrow")  # type: ignore[arg-type]
    broken = _NarrowAuth(fail=True)
    broken_stream = create_stream_fn(
        broken, {}, session_id="session-broken"  # type: ignore[arg-type]
    )
    try:
        assert await stream._target_has_auth(FallbackTarget("anthropic/claude-fable-5-2")) is True
        assert narrow.calls == [("anthropic", "session-narrow")]
        assert (
            await broken_stream._target_has_auth(FallbackTarget("anthropic/claude-fable-5-2"))
            is False
        )
        assert broken.calls == [("anthropic", "session-broken")]
    finally:
        await stream.close()
        await broken_stream.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "active, usage_aware, quota_pinned, retry_at_ms, checked_at, expected",
    [
        (False, True, False, 0, 0.0, False),
        (True, True, True, 2_000_000, 99.0, False),
        (True, True, True, 2_000_000, 0.0, True),
        (True, True, True, 2_000_000, 40.0, True),
        (True, False, True, 1_000_001, 0.0, False),
        (True, False, True, 1_000_000, 0.0, True),
        (True, True, False, 1_000_001, 0.0, False),
        (True, True, False, 1_000_000, 0.0, True),
        (True, False, False, 0, 99.0, False),
    ],
)
async def test_route_reprobe_due_honors_memo_live_quota_and_cooldown_branches(
    active: bool,
    usage_aware: bool,
    quota_pinned: bool,
    retry_at_ms: int,
    checked_at: float,
    expected: bool,
) -> None:
    stream = create_stream_fn(
        MagicMock(),
        {"retry": {"usageAwareFallback": usage_aware}},
        session_id="route-due-branches",
    )
    try:
        if active:
            stream._route_state.active = FallbackTarget("b/fallback")
        stream._route_state.quota_pinned = quota_pinned
        stream._route_state.primary_retry_at_ms = retry_at_ms
        stream._usage_checked_at = checked_at

        assert stream.route_reprobe_due(now_ms=1_000_000, monotonic_s=100.0) is expected
    finally:
        await stream.close()


@pytest.mark.asyncio
async def test_quota_pinned_honors_ttl_and_cooldown_when_usage_aware_disabled(tmp_path) -> None:
    """With ``usageAwareFallback: false``, ``quota_pinned`` must NOT bypass
    ``USAGE_CHECK_TTL_S`` or ``primary_retry_at_ms`` (e.g. a 1h 429 Retry-After)."""
    store = AuthStore(tmp_path / "auth.db")
    store.upsert_credential("anthropic", {"key": "sk-ant", "source": "login"})
    stream = create_stream_fn(
        store,
        {"retry": {"usageAwareFallback": False}},
        session_id="session-quota-cooldown",
    )
    model = ModelSpec(provider="anthropic", model_id="claude-fable-5-2")
    stream._primary_selector = "anthropic/claude-fable-5-2"
    await stream._route_state.activate(
        FallbackTarget("openai/gpt-6.2-sol"),
        "rate limited",
        cooldown_ms=3_600_000,
        quota=True,
    )
    auth_checks = 0
    orig_primary_has_auth = stream._primary_has_auth

    async def _counting_primary_has_auth(spec: ModelSpec) -> bool:
        nonlocal auth_checks
        auth_checks += 1
        return await orig_primary_has_auth(spec)

    stream._primary_has_auth = _counting_primary_has_auth  # type: ignore[method-assign]
    try:
        # Seed active TTL memo: boundary within USAGE_CHECK_TTL_S is skipped.
        stream._usage_checked_selector = "anthropic/claude-fable-5-2"
        stream._usage_checked_at = time.monotonic()
        stream.begin_message()
        await stream.preflight_usage(model)
        assert auth_checks == 0
        assert stream._route_state.primary_probe_pending is False

        # Past TTL memo, still inside 1h Retry-After cooldown: still skipped.
        stream._usage_checked_at = 0.0
        stream.begin_message()
        await stream.preflight_usage(model)
        assert auth_checks == 0
        assert stream._route_state.primary_probe_pending is False
        assert stream._route_state.active == FallbackTarget("openai/gpt-6.2-sol")

        # Past both TTL memo and cooldown: checks auth and arms probe without clearing.
        stream._usage_checked_at = 0.0
        stream._route_state.primary_retry_at_ms = 0
        stream.begin_message()
        await stream.preflight_usage(model)
        assert auth_checks == 1
        assert stream._route_state.primary_probe_pending is True
        assert stream._route_state.active == FallbackTarget("openai/gpt-6.2-sol")
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_stale_primary_probe_cancelled_on_auth_loss_restore_and_no_fallback(
    tmp_path,
) -> None:
    """A pending primary probe is cleared when auth disappears, when a pin is
    restored, or when ``usageAwareFallback: true`` hits depletion with no fallback."""
    store: AuthStore | None = None
    stream_off: SessionStreamFn | None = None
    stream_on: SessionStreamFn | None = None
    try:
        store = AuthStore(tmp_path / "auth.db")
        row = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
        model = ModelSpec(provider="anthropic", model_id="claude-fable-5-2")

        # 1. usageAwareFallback=False: auth vanishes before the stream runs.
        stream_off = create_stream_fn(
            store,
            {"retry": {"usageAwareFallback": False}},
            session_id="session-cancel-off",
        )
        stream_off._primary_selector = "anthropic/claude-fable-5-2"
        stream_off._route_state.active = FallbackTarget("openai/gpt-6.2-sol")
        stream_off._route_state.quota_pinned = True
        assert stream_off._route_state.schedule_primary_probe("primary model recovered") is True

        # restore_fallback resets quota_pinned and drops any stale pending probe.
        stream_off.restore_fallback("openai/gpt-6.2-sol", None, "anthropic/claude-fable-5-2")
        assert stream_off._route_state.quota_pinned is False
        assert stream_off._route_state.primary_probe_pending is False

        # Re-arm probe, then block the model family and run preflight past cooldown.
        stream_off._route_state.primary_retry_at_ms = 0
        stream_off._usage_checked_at = 0.0
        stream_off._route_state.schedule_primary_probe("primary model recovered")
        store.block_credential(row.id, "anthropic", block_scope="model:fable", block_ms=600_000)
        stream_off.begin_message()
        await stream_off.preflight_usage(model)
        assert stream_off._route_state.primary_probe_pending is False

        # 2. usageAwareFallback=True: depleted with no configured fallback cancels stale probe.
        stream_on = create_stream_fn(
            store,
            {"retry": {"usageAwareFallback": True, "fallbackChains": {"default": []}}},
            session_id="session-cancel-on",
        )
        stream_on._primary_selector = "anthropic/claude-fable-5-2"
        stream_on._route_state.active = FallbackTarget("openai/gpt-6.2-sol")
        stream_on._route_state.quota_pinned = True
        stream_on._route_state.schedule_primary_probe("primary model recovered")

        async def _still_depleted(*_args: Any, **_kwargs: Any) -> UsageReport:
            return _fable_report(100.0, 100.0, 100.0)

        with patch("local_operator.providers.usage.fetch_usage", side_effect=_still_depleted):
            stream_on.begin_message()
            await stream_on.preflight_usage(model)
        assert stream_on._route_state.primary_probe_pending is False
    finally:
        if stream_off is not None:
            await stream_off.close()
        if stream_on is not None:
            await stream_on.close()
        if store is not None:
            store.close()


@pytest.mark.asyncio
async def test_recovered_account_and_tier_spent_branches_probe_then_settle(tmp_path) -> None:
    """The two branches that previously called silent ``clear()`` now schedule
    a primary probe and fire ``on_settle(None, reason)`` once the primary serves."""
    store = AuthStore(tmp_path / "auth.db")
    row = store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
    store.block_credential(row.id, "anthropic", block_ms=600_000)

    stream = create_stream_fn(
        store,
        {
            "retry": {
                "usageAwareFallback": True,
                "usageReservePercent": 10,
                "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
            }
        },
        session_id="session-recovered-settle",
    )
    edges: list[tuple[Any, str]] = []
    stream.set_route_handler(lambda target, reason: edges.append((target, reason)))
    opus = ModelSpec(provider="anthropic", model_id="claude-opus-5")
    stream._primary_selector = "anthropic/claude-opus-5"
    stream._route_state.active = FallbackTarget("openai/gpt-6.2-sol")
    stream._route_state.quota_pinned = True

    class _OkClient:
        async def stream(self, _req: ChatRequest, _key: str | None, **_kwargs: Any):
            yield StreamEndEvent(stop_reason="stop", usage=Usage())

    stream._client_for = lambda _spec: _OkClient()  # type: ignore[method-assign]
    try:
        # 1. _settle_recovered_account (healthy) schedules probe without premature clear.
        healthy = _fable_report(10.0, 20.0, 20.0)
        with patch("local_operator.providers.usage.fetch_usage", return_value=healthy):
            stream.begin_message()
            await stream.preflight_usage(opus)
        assert stream._route_state.active == FallbackTarget("openai/gpt-6.2-sol")
        assert stream._route_state.primary_probe_pending is True
        assert stream._route_state.primary_probe_reason == "primary model recovered"
        assert edges == []

        async for _ in stream(ChatRequest(model=opus, messages=[Message.user("hi")]), None):
            pass
        assert stream._route_state.active is None
        assert edges == [(None, "primary model recovered")]

        # 2. tier_binding and shared_above_reserve in _apply_account_health also probes+settles.
        edges.clear()
        stream._route_state.active = FallbackTarget("openai/gpt-6.2-sol")
        stream._route_state.quota_pinned = True
        from local_operator.providers.usage import QuotaHealth

        store.upsert_credential("anthropic", _oauth("oauth-b", "account-b"))
        access = await store.get_oauth_access("anthropic", "session-recovered-settle")
        assert access is not None
        store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
        retry = RetrySettings.from_settings(stream._settings)
        cont = await stream._apply_account_health(
            opus,
            access,
            "anthropic",
            QuotaHealth(
                state="reserve",
                scope="account",
                remaining_fraction=0.05,
                binding_labels=("7 day (Fable)",),
                binding_families=("fable",),
            ),
            0.60,
            True,
            retry,
            set(),
            {},
            {},
            access.credential_id,
        )
        assert cont is False
        assert stream._route_state.active == FallbackTarget("openai/gpt-6.2-sol")
        assert stream._route_state.primary_probe_pending is True
        assert stream._route_state.primary_probe_reason == "primary model still has quota"
        assert edges == []

        async for _ in stream(ChatRequest(model=opus, messages=[Message.user("hi 2")]), None):
            pass
        assert stream._route_state.active is None
        assert edges == [(None, "primary model still has quota")]
    finally:
        await stream.close()
        store.close()


@pytest.mark.asyncio
async def test_usage_aware_quota_pin_respects_cooldown_after_503_probe_failure(tmp_path) -> None:
    """Under ``usageAwareFallback: true``, a quota-pinned session whose primary
    probe fails with HTTP 503 transitions to ``quota_pinned=False`` so the next
    message boundary respects ``primary_retry_at_ms`` instead of hammering the
    primary on every turn."""
    from local_operator.providers.failover import ProviderError

    store: AuthStore | None = None
    stream: SessionStreamFn | None = None
    try:
        store = AuthStore(tmp_path / "auth.db")
        store.upsert_credential("anthropic", _oauth("oauth-a", "account-a"))
        store.upsert_credential("openai", {"key": "sk-openai", "source": "login"})
        stream = create_stream_fn(
            store,
            {
                "retry": {
                    "usageAwareFallback": True,
                    "baseDelayMs": 1,
                    "maxRetries": 0,
                    "fallbackChains": {"default": ["openai/gpt-6.2-sol"]},
                }
            },
            session_id="session-quota-to-503",
        )
        opus = ModelSpec(provider="anthropic", model_id="claude-opus-5")
        stream._primary_selector = "anthropic/claude-opus-5"
        stream._route_state.active = FallbackTarget("openai/gpt-6.2-sol")
        stream._route_state.quota_pinned = True
        stream._route_state.primary_retry_at_ms = 0

        usage_calls = 0
        wire_calls: list[str] = []

        async def _healthy_usage(*_args: Any, **_kwargs: Any) -> UsageReport:
            nonlocal usage_calls
            usage_calls += 1
            return _fable_report(10.0, 20.0, 20.0)

        class _Client:
            async def stream(self, req: ChatRequest, _key: str | None, **_kw: Any):
                wire_calls.append(f"{req.model.provider}/{req.model.model_id}")
                if req.model.provider == "anthropic":
                    raise ProviderError(503, "overloaded", retryable=True, kind="transient")
                yield StreamEndEvent(stop_reason="stop", usage=Usage())

        stream._client_for = lambda _spec: _Client()  # type: ignore[method-assign]
        with patch("local_operator.providers.usage.fetch_usage", side_effect=_healthy_usage):
            # Turn 1: healthy usage arms probe; wire 503 clears quota_pinned and re-arms cooldown.
            stream.begin_message()
            async for _ in stream(ChatRequest(model=opus, messages=[Message.user("t1")]), None):
                pass
            assert usage_calls == 1
            assert wire_calls == ["anthropic/claude-opus-5", "openai/gpt-6.2-sol"]
            assert stream._route_state.quota_pinned is False
            assert stream._route_state.primary_retry_due() is False

            # Turn 2: even past TTL memo, cooldown blocks both usage probe and primary call.
            stream._usage_checked_at = 0.0
            stream.begin_message()
            async for _ in stream(ChatRequest(model=opus, messages=[Message.user("t2")]), None):
                pass
            assert usage_calls == 1
            assert wire_calls == [
                "anthropic/claude-opus-5",
                "openai/gpt-6.2-sol",
                "openai/gpt-6.2-sol",
            ]
    finally:
        if stream is not None:
            await stream.close()
        if store is not None:
            store.close()


def test_with_router_sentinels_is_scoped_and_respects_a_stated_denial() -> None:
    """PR #5048 round 1: the ONE owner of the re-prefix (MAJOR-1) and its edges
    (MINOR-1: an empty listing ladder is a stated "no knob" and stays empty)."""
    from local_operator.model.configure import with_router_sentinels

    listed = ("minimal", "low", "medium", "high", "xhigh", "max")
    assert with_router_sentinels("radient", "auto", listed) == ("auto", *listed)
    assert with_router_sentinels("radient-key", "auto", listed) == ("auto", *listed)
    assert with_router_sentinels("radient", "auto", ("auto", "low")) == ("auto", "low")
    assert with_router_sentinels("radient", "auto", ()) == ()
    assert with_router_sentinels("openrouter", "openrouter/auto", ("low", "high")) == (
        "low",
        "high",
    )
    assert with_router_sentinels("radient", "anthropic/claude-opus-5", ("low", "high")) == (
        "low",
        "high",
    )
    assert with_router_sentinels("ollama", "auto", ("low",)) == ("low",)


@pytest.mark.parametrize(
    ("is_default", "expected"),
    [(True, "auto"), (False, "xhigh")],
)
def test_configure_model_routes_the_standing_level_through_the_sentinel_rule(
    tmp_path, is_default, expected
) -> None:
    """PR #5048: the child's birth clamp. The STANDING level yields to Radient
    ``auto``'s sentinel seed; a per-launch pick of the same word is honoured."""
    spec = configure_model(
        hosting="radient",
        model_name="auto",
        config_dir=tmp_path,
        reasoning_effort="xhigh",
        reasoning_effort_is_default=is_default,
    ).spec
    assert spec.reasoning_effort == expected
    opus = configure_model(
        hosting="anthropic",
        model_name="claude-opus-5-5",
        config_dir=tmp_path,
        reasoning_effort="xhigh",
        reasoning_effort_is_default=is_default,
    ).spec
    assert opus.reasoning_effort == "xhigh"
