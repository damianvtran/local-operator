"""Tests for first-class Together AI (``together``) provider support.

Covers registry & catalog integration, model specs & pricing for the DeepSeek
V4.1 Flash checkpoints, Radient ``together.go`` wire-body rules (effort mapping,
disabled-reasoning strip, OpenRouter-only field omission, streaming usage),
cached-token billing arithmetic, and SDK ``open_session`` boot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from local_operator.cli import build_cli_parser
from local_operator.harness.types import (
    ChatRequest,
    Message,
    ModelSpec,
    StreamReasoningDelta,
    StreamTextDelta,
    StreamUsageEvent,
    TextContent,
    Usage,
)
from local_operator.model.configure import (
    VALIDATION_ENDPOINTS,
    _check_model_exists_payload,
    build_model_spec,
    cost_for_usage,
)
from local_operator.model.costs import stamp_record_estimate, turn_cost
from local_operator.model.defaults import default_model_for, suggested_model_for
from local_operator.model.discovery import _fetch_openai_compat, _FetchContext
from local_operator.model.effort import default_effort, supported_efforts
from local_operator.model.prices import _PRICE_CATALOGUE_KEYS, project
from local_operator.model.registry import (
    SupportedHostingProviders,
    get_model_info,
    static_models,
)
from local_operator.providers import login_catalog
from local_operator.providers.billing_links import billing_link_for
from local_operator.providers.clients import (
    OpenAICompatClient,
    _together_map_effort,
    client_for_spec,
)
from local_operator.providers.failover import stream_with_failover
from local_operator.providers.registry import (
    API_ONLY_PROVIDER_IDS,
    SUBSCRIPTION_LOGIN_FLAVOURS,
    get_provider_definition,
    resolve_env_key,
)
from local_operator.providers.replay import native_payload

TOGETHER_FLASH_1214 = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
TOGETHER_FLASH_1214_SPOT = "deepseek-ai/DeepSeek-V4.1-Flash-1214-spot"
TOGETHER_FLASH_1017 = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
TOGETHER_FLASH = "deepseek-ai/DeepSeek-V4.1-Flash"


def _has_key_recursive(obj: Any, key: str) -> bool:
    if isinstance(obj, dict):
        if key in obj:
            return True
        return any(_has_key_recursive(value, key) for value in obj.values())
    if isinstance(obj, list):
        return any(_has_key_recursive(item, key) for item in obj)
    return False


# ---------------------------------------------------------------------------
# 1. Registry, CLI, Catalog, Billing, Discovery & Pricing Metadata
# ---------------------------------------------------------------------------


def test_together_provider_definition_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    definition = get_provider_definition("together")
    assert definition is not None
    assert definition.id == "together"
    assert definition.name == "Together AI"
    assert definition.search_aliases == ("togetherai", "together-ai")
    assert definition.env_keys == "TOGETHER_API_KEY"
    assert definition.base_url == "https://api.together.xyz/v1"
    assert definition.wire == "openai-compat"
    assert definition.login is not None
    assert definition.paste_prompt_required is True
    assert definition.paste_is_api_key is True
    assert definition.capabilities == frozenset({"chat"})
    assert "together" in API_ONLY_PROVIDER_IDS
    assert "together" not in SUBSCRIPTION_LOGIN_FLAVOURS

    monkeypatch.setenv("TOGETHER_API_KEY", "tgp_v1_test_key")
    assert resolve_env_key("together") == "tgp_v1_test_key"


def test_together_catalog_billing_defaults_cli_and_supported_providers() -> None:
    assert "together" in login_catalog.DESCRIPTIONS
    assert "together" in login_catalog.PICKER_DESCRIPTIONS
    assert "together" in login_catalog.PICKER_LABELS
    assert len(login_catalog.PICKER_LABELS["together"]) <= login_catalog.PICKER_LABEL_BUDGET
    assert (
        len(login_catalog.PICKER_DESCRIPTIONS["together"])
        <= login_catalog.PICKER_DESCRIPTION_BUDGET
    )

    billing = billing_link_for("together")
    assert billing is not None
    assert billing.kind == "balance"
    assert billing.url == "https://api.together.ai/settings/billing"
    assert billing.verified is True

    assert default_model_for("together") == TOGETHER_FLASH_1214
    suggestion = suggested_model_for("together")
    assert suggestion is not None and suggestion.id == TOGETHER_FLASH_1214

    provider_detail = next((p for p in SupportedHostingProviders if p.id == "together"), None)
    assert provider_detail is not None
    assert provider_detail.requiredCredentials == ["TOGETHER_API_KEY"]

    parser = build_cli_parser()
    parsed = parser.parse_args(["--hosting", "together", "--model", TOGETHER_FLASH_1214])
    assert parsed.hosting == "together"
    assert parsed.model == TOGETHER_FLASH_1214


def test_together_prices_catalogue_and_validation() -> None:
    assert _PRICE_CATALOGUE_KEYS["together"] == ("togetherai",)
    projected = project(
        {
            "togetherai": {
                "models": {
                    TOGETHER_FLASH_1214: {
                        "name": "DeepSeek V4.1 Flash 1214",
                        "cost": {"input": 0.24, "output": 0.96, "cache_read": 0.0048},
                        "limit": {"context": 1_048_576, "output": 384_000},
                    }
                }
            }
        },
        etag='"etag-1"',
    )
    assert TOGETHER_FLASH_1214 in projected["providers"]["togetherai"]

    assert VALIDATION_ENDPOINTS["together"].url == "https://api.together.xyz/v1/models"
    # Together's /v1/models returns a top-level JSON array rather than {"data": [...]}.
    assert _check_model_exists_payload(
        "together",
        TOGETHER_FLASH_1214,
        [{"id": TOGETHER_FLASH_1214, "type": "chat"}],
    )
    assert not _check_model_exists_payload(
        "together",
        "deepseek-ai/Not-A-Model",
        [{"id": TOGETHER_FLASH_1214, "type": "chat"}],
    )


def test_together_discovery_parses_array_chat_filter_and_per_million_pricing() -> None:
    payload = [
        {
            "id": TOGETHER_FLASH_1214,
            "type": "chat",
            "display_name": "DeepSeek V4.1 Flash 1214",
            "context_length": 1_048_576,
            "pricing": {
                "hourly": 0,
                "input": 0.24,
                "output": 0.96,
                "cached_input": "N/A",
                "cache_read": 0.0048,
                "base": 0,
                "finetune": 0,
            },
        },
        {
            "id": "togethercomputer/m2-bert-80M-32k-retrieval",
            "type": "embedding",
            "context_length": 32_768,
            "pricing": {"input": 0.008, "output": 0.0},
        },
        {
            "id": "black-forest-labs/FLUX.1-schnell",
            "type": "image",
            "pricing": {"input": 0.0, "output": 0.0},
        },
        {
            "id": "vendor/malformed-type-model",
            "type": 42,
            "pricing": {"input": 0.1, "output": 0.2},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.together.xyz/v1/models"
        assert request.headers["Authorization"] == "Bearer tgp_test"
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ctx = _FetchContext(
            provider_id="together",
            base_url="https://api.together.xyz/v1",
            api_key="tgp_test",
            is_oauth=False,
            account_id=None,
            client=client,
            timeout=5.0,
        )
        rows = _fetch_openai_compat(ctx)

    assert rows is not None
    assert [row.id for row in rows] == [TOGETHER_FLASH_1214]
    assert rows[0].context_window == 1_048_576
    # Together quotes per-1M pricing directly (must not be multiplied by 1_000_000),
    # and a non-numeric cached_input safely falls back to cache_read.
    assert rows[0].input_price == pytest.approx(0.24)
    assert rows[0].output_price == pytest.approx(0.96)
    assert rows[0].cache_read_price == pytest.approx(0.0048)


# ---------------------------------------------------------------------------
# 2. Model Spec, Effort Ladder & Static Pricing Table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "input_rate", "cached_rate", "output_rate"),
    [
        (TOGETHER_FLASH_1214, 0.24, 0.0048, 0.96),
        (TOGETHER_FLASH_1214_SPOT, 0.06, 0.0012, 0.24),
        (TOGETHER_FLASH_1017, 0.30, 0.006, 1.20),
        (TOGETHER_FLASH, 0.30, 0.006, 1.20),
    ],
)
def test_build_model_spec_and_registry_for_together_deepseek_models(
    model_id: str, input_rate: float, cached_rate: float, output_rate: float
) -> None:
    assert model_id in static_models("together")

    info = get_model_info("together", model_id)
    assert info.context_window == 1_048_576
    assert info.supports_prompt_cache is True
    assert info.input_price == pytest.approx(input_rate)
    assert info.cache_reads_price == pytest.approx(cached_rate)
    assert info.output_price == pytest.approx(output_rate)

    # Case-insensitive and hosting-qualified spellings resolve to the same pricing.
    assert get_model_info("together", model_id.lower()).input_price == pytest.approx(input_rate)
    assert get_model_info("together", f"together/{model_id}").input_price == pytest.approx(
        input_rate
    )

    spec = build_model_spec("together", model_id)
    assert spec.provider == "together"
    assert spec.model_id == model_id
    assert spec.base_url == "https://api.together.xyz/v1"
    assert spec.context_window == 1_048_576
    assert spec.max_output_tokens == 384_000
    assert spec.supports_prompt_cache is True
    assert spec.supports_images is True
    assert spec.reasoning is True
    assert spec.reasoning_efforts == ("none", "low", "high", "xhigh", "max")
    assert spec.reasoning_effort == "high"
    assert spec.requires_reasoning_echo is True

    # Hosting-qualified selector strips leading ``together/`` while keeping ``deepseek-ai/``.
    qualified = build_model_spec("together", f"together/{model_id}")
    assert qualified.model_id == model_id
    assert qualified.reasoning_efforts == ("none", "low", "high", "xhigh", "max")
    assert qualified.reasoning_effort == "high"


def test_together_effort_ladder_scoped_away_from_openrouter() -> None:
    assert supported_efforts(TOGETHER_FLASH_1214, "together") == (
        "none",
        "low",
        "high",
        "xhigh",
        "max",
    )
    assert default_effort(TOGETHER_FLASH_1214, "together") == "high"
    # Aggregator routes keep their own effort policy rather than inheriting Together's.
    assert supported_efforts("deepseek/deepseek-v4.1-flash", "openrouter") == ()
    assert default_effort("deepseek/deepseek-v4.1-flash", "openrouter") is None


# ---------------------------------------------------------------------------
# 3. Together Wire Adapter Rules (Ported from Radient together.go)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_effort", "expected_mapped"),
    [
        ("minimal", "low"),
        ("medium", "high"),
        ("auto", "max"),
        ("low", "low"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ],
)
def test_together_map_effort_table(raw_effort: str, expected_mapped: str) -> None:
    assert _together_map_effort(raw_effort) == expected_mapped


@pytest.mark.parametrize(
    ("requested_effort", "expected_effort"),
    [
        ("minimal", "low"),
        ("medium", "high"),
        ("low", "low"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
        ("auto", "max"),
    ],
)
def test_together_wire_body_maps_effort_levels(requested_effort: str, expected_effort: str) -> None:
    spec = build_model_spec("together", TOGETHER_FLASH_1214).model_copy(
        update={"reasoning_effort": requested_effort}
    )
    client = OpenAICompatClient(base_url="https://api.together.xyz/v1", provider="together")
    request = ChatRequest(
        model=spec,
        system_blocks=["You are a helpful assistant."],
        messages=[Message(role="user", content=[TextContent(text="hello")])],
    )
    body = client._build_body(request)

    assert body["model"] == TOGETHER_FLASH_1214
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["reasoning_effort"] == expected_effort
    assert "reasoning" not in body
    assert "thinking" not in body


def test_together_wire_body_none_disables_reasoning_and_strips_reasoning_content() -> None:
    endpoint = "https://api.together.xyz/v1/chat/completions"
    spec = build_model_spec("together", TOGETHER_FLASH_1214).model_copy(
        update={"reasoning_effort": "none"}
    )
    client = OpenAICompatClient(base_url="https://api.together.xyz/v1", provider="together")
    prior_assistant = Message(
        role="assistant",
        content=[TextContent(text="previous answer")],
        provider_payload=native_payload(
            model=spec,
            endpoint=endpoint,
            protocol="openai-chat",
            items=[{"reasoning_content": "secret chain of thought"}],
            text="previous answer",
            calls=[],
        ),
    )
    request = ChatRequest(
        model=spec,
        system_blocks=["System instructions."],
        messages=[
            Message(role="user", content=[TextContent(text="first question")]),
            prior_assistant,
            Message(role="user", content=[TextContent(text="second question")]),
        ],
    )
    body = client._build_body(request)

    assert body["reasoning"] == {"enabled": False}
    assert "reasoning_effort" not in body
    assert "thinking" not in body
    assistant_msgs = [m for m in body["messages"] if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert "reasoning_content" not in assistant_msgs[0]
    assert "reasoning" not in assistant_msgs[0]


def test_together_wire_body_high_preserves_replayed_reasoning_content() -> None:
    endpoint = "https://api.together.xyz/v1/chat/completions"
    spec = build_model_spec("together", TOGETHER_FLASH_1214)
    client = OpenAICompatClient(base_url="https://api.together.xyz/v1", provider="together")
    prior_assistant = Message(
        role="assistant",
        content=[TextContent(text="previous answer")],
        provider_payload=native_payload(
            model=spec,
            endpoint=endpoint,
            protocol="openai-chat",
            items=[{"reasoning_content": "step-by-step thought"}],
            text="previous answer",
            calls=[],
        ),
    )
    request = ChatRequest(
        model=spec,
        system_blocks=["System instructions."],
        messages=[
            Message(role="user", content=[TextContent(text="first question")]),
            prior_assistant,
            Message(role="user", content=[TextContent(text="second question")]),
        ],
    )
    body = client._build_body(request)

    assert body["reasoning_effort"] == "high"
    assert "reasoning" not in body
    assistant_msgs = [m for m in body["messages"] if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["reasoning_content"] == "step-by-step thought"


def test_together_wire_body_omits_effort_when_unset_or_non_reasoning() -> None:
    client = OpenAICompatClient(base_url="https://api.together.xyz/v1", provider="together")

    # Unset effort on a reasoning model omits both reasoning fields.
    unset_spec = build_model_spec("together", TOGETHER_FLASH_1214).model_copy(
        update={"reasoning_effort": None}
    )
    unset_body = client._build_body(
        ChatRequest(
            model=unset_spec,
            messages=[Message(role="user", content=[TextContent(text="hi")])],
        )
    )
    assert "reasoning_effort" not in unset_body
    assert "reasoning" not in unset_body

    # Non-reasoning model (empty ladder) never emits reasoning fields even if a
    # stale effort string is present.
    non_reasoning_spec = ModelSpec(
        provider="together",
        model_id="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        base_url="https://api.together.xyz/v1",
        reasoning=False,
        reasoning_efforts=(),
        reasoning_effort="medium",
    )
    non_reasoning_body = client._build_body(
        ChatRequest(
            model=non_reasoning_spec,
            messages=[Message(role="user", content=[TextContent(text="hi")])],
        )
    )
    assert "reasoning_effort" not in non_reasoning_body
    assert "reasoning" not in non_reasoning_body


def test_together_wire_body_omits_openrouter_and_openai_only_fields() -> None:
    spec = build_model_spec("together", TOGETHER_FLASH_1214)
    # Even if openrouter_provider_preferences is injected on the client instance,
    # Together requests must never forward `provider`, `prompt_cache_key`,
    # `session_id`, or `cache_control`.
    client = OpenAICompatClient(
        base_url="https://api.together.xyz/v1",
        provider="together",
        openrouter_provider_preferences={"order": ["Together"], "zdr": True},
    )
    request = ChatRequest(
        model=spec,
        system_blocks=[
            "Stable block 1",
            "Stable block 2",
            "Dynamic block 3",
            "Dynamic block 4",
        ],
        messages=[
            Message(role="user", content=[TextContent(text="turn 1")]),
            Message(role="assistant", content=[TextContent(text="reply 1")]),
            Message(role="user", content=[TextContent(text="turn 2")]),
        ],
        prompt_cache_key="session-cache-key-123",
        cache_markers="auto",
        provider_affinity="Together",
        provider_avoid=["DeepInfra"],
    )
    body = client._build_body(request)

    assert "prompt_cache_key" not in body
    assert "session_id" not in body
    assert "provider" not in body
    assert "include_reasoning" not in body
    assert "thinking" not in body
    assert not _has_key_recursive(body, "cache_control")
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}

    # Factory client also keeps headers free of OpenRouter attribution headers.
    factory_client = client_for_spec(
        spec,
        openrouter_provider_preferences={"order": ["Together"], "only": ["Together"]},
    )
    assert isinstance(factory_client, OpenAICompatClient)
    headers = factory_client._headers("tgp_secret")
    assert headers == {
        "Content-Type": "application/json",
        "Authorization": "Bearer tgp_secret",
    }


# ---------------------------------------------------------------------------
# 4. Streaming Cached-Token Extraction & Exact Billing Math
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_together_stream_extracts_cached_tokens_and_stamps_exact_cost(
    tmp_path: Path,
) -> None:
    from local_operator.providers.auth_store import AuthStore

    captured: dict[str, Any] = {}

    sse_lines = [
        {
            "id": "7ef4cf86-aws_ue2",
            "object": "chat.completion.chunk",
            "model": TOGETHER_FLASH_1214,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "reasoning_content": "thinking..."},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "7ef4cf86-aws_ue2",
            "object": "chat.completion.chunk",
            "model": TOGETHER_FLASH_1214,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "42"},
                    "finish_reason": "stop",
                }
            ],
        },
        {
            "id": "7ef4cf86-aws_ue2",
            "object": "chat.completion.chunk",
            "model": TOGETHER_FLASH_1214,
            "choices": [],
            "usage": {
                "prompt_tokens": 100_000,
                "completion_tokens": 2_000,
                "total_tokens": 102_000,
                "prompt_tokens_details": {"cached_tokens": 90_000},
                "completion_tokens_details": {"reasoning_tokens": 1_500},
            },
        },
    ]
    sse_body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in sse_lines) + "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    spec = build_model_spec("together", TOGETHER_FLASH_1214)
    request = ChatRequest(
        model=spec,
        system_blocks=["Be concise."],
        messages=[Message(role="user", content=[TextContent(text="What is 6 * 7?")])],
        prompt_cache_key="cache-key-must-not-be-sent",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        wire = client_for_spec(spec, http_client=http_client)
        events = [event async for event in wire.stream(request, api_key="tgp_live_key")]

    assert captured["url"] == "https://api.together.xyz/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer tgp_live_key"
    assert captured["body"]["stream"] is True
    assert captured["body"]["stream_options"] == {"include_usage": True}
    assert captured["body"]["reasoning_effort"] == "high"
    assert "prompt_cache_key" not in captured["body"]
    assert "session_id" not in captured["body"]
    assert "provider" not in captured["body"]
    assert not _has_key_recursive(captured["body"], "cache_control")

    reasoning = "".join(e.delta for e in events if isinstance(e, StreamReasoningDelta))
    text = "".join(e.delta for e in events if isinstance(e, StreamTextDelta))
    usage_events = [e for e in events if isinstance(e, StreamUsageEvent)]
    assert reasoning == "thinking..."
    assert text == "42"
    assert len(usage_events) == 1

    usage = usage_events[0].usage
    assert usage.input_tokens == 100_000
    assert usage.cache_read_tokens == 90_000
    assert usage.output_tokens == 2_000
    assert usage.reasoning_tokens == 1_500
    assert usage.usd_cost is None

    # Exact billing math: 10_000 uncached input @ $0.24/1M + 90_000 cached @ $0.0048/1M
    # + 2_000 output @ $0.96/1M = $0.0024 + $0.000432 + $0.00192 = $0.004752.
    expected_1214 = (10_000 * 0.24 + 90_000 * 0.0048 + 2_000 * 0.96) / 1_000_000.0
    assert turn_cost(f"together/{TOGETHER_FLASH_1214}", usage) == pytest.approx(expected_1214)

    stamped = stamp_record_estimate(usage, "together", TOGETHER_FLASH_1214)
    assert stamped.estimated_usd_cost is not None
    assert stamped.estimated_usd_cost == pytest.approx(expected_1214)

    # Also verify failover wrapper stamps estimated_usd_cost automatically on stream events.
    auth = AuthStore(tmp_path / "auth.db")
    try:
        auth.set_runtime_api_key("together", "tgp_live_key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            failover_wire = client_for_spec(spec, http_client=http_client)
            failover_events = [
                event
                async for event in stream_with_failover(
                    request,
                    auth,
                    {},
                    lambda _spec: failover_wire,
                )
            ]
    finally:
        auth.close()
    failover_usages = [e.usage for e in failover_events if isinstance(e, StreamUsageEvent)]
    assert len(failover_usages) == 1
    assert failover_usages[0].estimated_usd_cost == pytest.approx(expected_1214)


@pytest.mark.parametrize(
    ("model_id", "expected_usd"),
    [
        # 10k uncached + 90k cached + 2k output
        (TOGETHER_FLASH_1214, (10_000 * 0.24 + 90_000 * 0.0048 + 2_000 * 0.96) / 1_000_000.0),
        (
            TOGETHER_FLASH_1214_SPOT,
            (10_000 * 0.06 + 90_000 * 0.0012 + 2_000 * 0.24) / 1_000_000.0,
        ),
        (TOGETHER_FLASH_1017, (10_000 * 0.30 + 90_000 * 0.006 + 2_000 * 1.20) / 1_000_000.0),
        (TOGETHER_FLASH, (10_000 * 0.30 + 90_000 * 0.006 + 2_000 * 1.20) / 1_000_000.0),
    ],
)
def test_together_cached_token_billing_deducts_cached_from_uncached_input(
    model_id: str, expected_usd: float
) -> None:
    usage = Usage(
        input_tokens=100_000,
        cache_read_tokens=90_000,
        output_tokens=2_000,
    )
    info = get_model_info("together", model_id)
    assert cost_for_usage("together", info, usage) == pytest.approx(expected_usd)
    assert turn_cost(f"together/{model_id}", usage) == pytest.approx(expected_usd)
    stamped = stamp_record_estimate(usage, "together", model_id)
    assert stamped.estimated_usd_cost == pytest.approx(expected_usd)


# ---------------------------------------------------------------------------
# 5. Real SDK Session Open Proof
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sdk_open_session_together_deepseek_1214_high(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator.sdk import SessionRoots, SessionSpec, open_session

    monkeypatch.setenv("TOGETHER_API_KEY", "tgp_v1_sdk_test")
    work_dir = tmp_path / "work"
    config_dir = tmp_path / "config"
    agent_home = tmp_path / "agent_home"
    work_dir.mkdir()
    config_dir.mkdir()
    agent_home.mkdir()

    roots = SessionRoots(
        cwd=work_dir,
        config_dir=config_dir,
        agent_home=agent_home,
        allow_volatile=True,
    )
    spec = SessionSpec(
        hosting="together",
        model=TOGETHER_FLASH_1214,
        birth_effort="high",
    )
    async with open_session(spec, roots=roots) as handle:
        model_spec = cast(Any, handle).model
        assert model_spec.provider == "together"
        assert model_spec.model_id == TOGETHER_FLASH_1214
        assert model_spec.base_url == "https://api.together.xyz/v1"
        assert model_spec.context_window == 1_048_576
        assert model_spec.supports_prompt_cache is True
        assert model_spec.reasoning_efforts == ("none", "low", "high", "xhigh", "max")
        assert model_spec.reasoning_effort == "high"
