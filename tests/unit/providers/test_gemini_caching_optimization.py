"""Unified Gemini caching optimization suite tests (native, Vertex, OpenRouter, Radient, compat).

Exercises the real request builders, SSE parser, replay provenance checks, and
silent cache-miss classifier across all five coordinated optimizations:
1. Canonical Gemini family & generation recognition and consumer wiring.
2. Compatible-wire ``cache_control`` suppression for Gemini + OpenRouter
   first-request ``session_id`` sticky routing.
3. Structured ``reasoning_details`` (carrying Gemini ``thought_signature``)
   streaming accumulation, persistence, and guarded replay.
4. Gemini 4+ hard sampling omission + deterministic canonical tool schemas.
5. Native Google / Vertex cache-miss diagnostic fixes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from jsonschema import Draft202012Validator

from local_operator.compaction.pruning import (
    SESSION_KEEP_RECENT_FRAMES,
    STALE_FLUSH_MAX_FRAMES,
)
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamReasoningDelta,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
)
from local_operator.model import configure as configure_mod
from local_operator.providers import clients
from local_operator.providers.auth_store import OAuthAccess
from local_operator.providers.clients import (
    AnthropicClient,
    GoogleClient,
    OpenAICompatClient,
    StreamOutputEnvelopeExceeded,
    _accumulate_reasoning_details,
    _canonicalize_tool_schema,
    _effective_single_upstream,
    _google_cache_block_tail_tokens,
    _google_cache_diagnosis,
    _google_digest,
    _google_implicit_cache_min_tokens,
    _google_prefix_snapshot,
    _google_route_key,
    _is_gemini_3_or_later,
    _openrouter_session_id,
    _StreamOutputEnvelope,
    client_for_spec,
)
from local_operator.providers.replay import credential_scope
from local_operator.session.transcript import Transcript


@pytest.fixture(autouse=True)
def _isolated_google_state():
    clients._GOOGLE_PREFIX_SNAPSHOTS.clear()
    clients._REFUSED_THINKING_LEVELS.clear()
    yield
    clients._GOOGLE_PREFIX_SNAPSHOTS.clear()
    clients._REFUSED_THINKING_LEVELS.clear()


def _sse_compat(chunks: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _sse_google(
    prompt: int = 30_000,
    cached: int = 0,
    *,
    finish: str = "STOP",
    text: str = "ok",
) -> bytes:
    payload = {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}],
        "usageMetadata": {
            "promptTokenCount": prompt,
            "cachedContentTokenCount": cached,
            "candidatesTokenCount": 1,
        },
    }
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _compat_spec(
    provider: str,
    model_id: str,
    *,
    supports_prompt_cache: bool = True,
    supports_sampling_params: bool = True,
    temperature: float | None = None,
    top_p: float | None = None,
) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model_id=model_id,
        supports_prompt_cache=supports_prompt_cache,
        supports_sampling_params=supports_sampling_params,
        temperature=temperature,
        top_p=top_p,
    )


def _message_from_compat_stream(events: list[Any]) -> Message:
    text = "".join(e.delta for e in events if isinstance(e, StreamTextDelta))
    calls_by_index: dict[int, dict[str, str]] = {}
    for event in events:
        if isinstance(event, StreamToolCallDelta):
            entry = calls_by_index.setdefault(event.index, {"id": "", "name": "", "arguments": ""})
            if event.id:
                entry["id"] = event.id
            if event.name:
                entry["name"] += event.name
            if event.argument_delta:
                entry["arguments"] += event.argument_delta
    calls = [
        ToolCall(
            id=saved["id"],
            name=saved["name"],
            arguments=json.loads(saved["arguments"] or "{}"),
        )
        for saved in calls_by_index.values()
    ]
    end = next(e for e in reversed(events) if isinstance(e, StreamEndEvent))
    msg = Message.assistant(
        text,
        tool_calls=calls,
        stop_reason=end.stop_reason,
        provider_payload=end.provider_payload,
    )
    # Round-trip through JSON to verify durable transcript persistence.
    return Message.model_validate_json(msg.model_dump_json())


# ---------------------------------------------------------------------------
# Part 1: Canonical recognizer consumer wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("google/gemini-4-hydrogen:nitro", True),
        ("google/gemini-3.8-flash:floor", True),
        ("publishers/google/models/gemini-4@001", True),
        ("models/gemini-2.5-pro", False),
        ("google/gemma-3-27b-it", False),
        ("openrouter/auto", False),
    ],
)
def test_is_gemini_3_or_later_handles_router_and_vertex_suffixes(
    model_id: str, expected: bool
) -> None:
    assert _is_gemini_3_or_later(model_id) is expected


@pytest.mark.parametrize(
    ("provider", "model_id", "adds_boundary"),
    [
        ("openrouter", "google/gemini-4-neon", True),
        ("openrouter", "google/gemini-4-hydrogen:nitro", True),
        ("radient", "google/gemini-4-neon", True),
        ("custom-gw", "gemini-3.8-flash", True),
        # Non-Gemini Google family and opaque auto-routers stay untouched.
        ("openrouter", "google/gemma-3-27b-it", False),
        ("openrouter", "openrouter/auto", False),
        ("radient", "radient/auto", False),
    ],
)
def test_google_user_boundary_uses_canonical_gemini_recognizer(
    provider: str, model_id: str, adds_boundary: bool
) -> None:
    client = OpenAICompatClient("https://router.example/v1")
    body = client._build_body(
        ChatRequest(
            model=_compat_spec(provider, model_id),
            messages=[Message.user("Say OK."), Message.assistant("OK.")],
        )
    )
    if adds_boundary:
        assert body["messages"][-1]["role"] == "user"
        assert len(body["messages"]) == 3
    else:
        assert len(body["messages"]) == 2
        assert body["messages"][-1]["role"] == "assistant"
        assert len(body["messages"]) == 2


# ---------------------------------------------------------------------------
# Part 2: Compatible-wire cache_control suppression + OpenRouter session_id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "base_url", "model_id"),
    [
        ("openrouter", "https://openrouter.ai/api/v1", "google/gemini-4-neon"),
        ("openrouter", "https://openrouter.ai/api/v1", "google/gemini-4-hydrogen:nitro"),
        ("openrouter", "https://openrouter.ai/api/v1", "google/gemini-3.8-flash:floor"),
        ("openrouter", "https://openrouter.ai/api/v1", "google/gemini-2.5-pro"),
        ("radient", "https://api.radienthq.com/v1", "google/gemini-4-neon"),
        ("radient", "https://api.radienthq.com/v1", "google/gemini-3.1-pro-preview"),
        ("custom-gateway", "https://gw.example/v1", "gemini-4-neon"),
        ("custom-gateway", "https://gw.example/v1", "publishers/google/models/gemini-4@001"),
    ],
)
@pytest.mark.parametrize("cache_markers", ["auto", "system"])
def test_gemini_suppresses_explicit_cache_control_across_compat_wires(
    provider: str, base_url: str, model_id: str, cache_markers: str
) -> None:
    client = OpenAICompatClient(base_url)
    body = client._build_body(
        ChatRequest(
            model=_compat_spec(provider, model_id, supports_prompt_cache=True),
            system_blocks=["Stable block 1", "Stable block 2", "Dynamic block 3", "Tail block 4"],
            messages=[
                Message.user("turn 1"),
                Message.assistant("reply 1"),
                Message.user("turn 2"),
            ],
            cache_markers=cache_markers,  # type: ignore[arg-type]
            prompt_cache_key="lineage-gem-1",
            provider_affinity="Google AI Studio" if provider == "openrouter" else None,
        )
    )
    assert "cache_control" not in json.dumps(body)
    # Prompt cache key and OpenRouter sticky routing remain active!
    assert body["prompt_cache_key"] == "lineage-gem-1"
    if provider == "openrouter":
        assert body["session_id"] == "lineage-gem-1"
        assert body["provider"]["order"] == ["Google AI Studio"]
    else:
        assert "session_id" not in body


@pytest.mark.parametrize(
    ("provider", "base_url", "model_id"),
    [
        ("openrouter", "https://openrouter.ai/api/v1", "anthropic/claude-opus-4-6"),
        ("openrouter", "https://openrouter.ai/api/v1", "qwen/qwen3-coder"),
        ("openrouter", "https://openrouter.ai/api/v1", "openrouter/auto"),
        ("radient", "https://api.radienthq.com/v1", "radient/auto"),
        ("radient", "https://api.radienthq.com/v1", "anthropic/claude-sonnet-4.5"),
    ],
)
def test_non_gemini_and_auto_routers_keep_explicit_cache_control(
    provider: str, base_url: str, model_id: str
) -> None:
    client = OpenAICompatClient(base_url)
    body = client._build_body(
        ChatRequest(
            model=_compat_spec(provider, model_id, supports_prompt_cache=True),
            system_blocks=["Stable 1", "Stable 2", "Stable 3", "Tail"],
            messages=[Message.user("turn 1"), Message.assistant("reply 1"), Message.user("turn 2")],
            prompt_cache_key="lineage-keep",
        )
    )
    assert '"cache_control"' in json.dumps(body)


def test_openrouter_session_id_length_cap_and_collision_resistance() -> None:
    exact_256 = "k" * 256
    assert _openrouter_session_id(exact_256) == exact_256

    long_a = "x" * 260 + "A"
    long_b = "x" * 260 + "B"
    sid_a = _openrouter_session_id(long_a)
    sid_b = _openrouter_session_id(long_b)
    assert len(sid_a) == 256
    assert len(sid_b) == 256
    assert sid_a != sid_b
    expected_hash_a = hashlib.sha256(long_a.encode("utf-8")).hexdigest()[:32]
    assert sid_a == f"{long_a[:223]}:{expected_hash_a}"

    body = OpenAICompatClient("https://openrouter.ai/api/v1")._build_body(
        ChatRequest(
            model=_compat_spec("openrouter", "google/gemini-4-neon"),
            messages=[Message.user("hi")],
            prompt_cache_key=long_a,
        )
    )
    assert body["session_id"] == sid_a
    assert body["prompt_cache_key"] == long_a


@pytest.mark.parametrize(
    ("provider", "base_url", "model_id"),
    [
        ("radient", "https://api.radienthq.com/v1", "google/gemini-4-neon"),
        ("openai", "https://api.openai.com/v1", "gpt-5.4"),
        ("deepseek", "https://api.deepseek.com/v1", "deepseek-chat"),
        ("ollama", "http://127.0.0.1:11434/v1", "qwen3:32b"),
        ("custom-compat", "https://strict-server.example/v1", "gemini-4-neon"),
    ],
)
def test_session_id_never_sent_to_non_openrouter_providers(
    provider: str, base_url: str, model_id: str
) -> None:
    body = OpenAICompatClient(base_url)._build_body(
        ChatRequest(
            model=_compat_spec(provider, model_id, supports_prompt_cache=True),
            messages=[Message.user("hi")],
            prompt_cache_key="lineage-strict",
        )
    )
    assert "session_id" not in body


def test_openrouter_session_id_omitted_without_key_or_cache_support() -> None:
    client = OpenAICompatClient("https://openrouter.ai/api/v1")
    no_key = client._build_body(
        ChatRequest(
            model=_compat_spec("openrouter", "google/gemini-4-neon", supports_prompt_cache=True),
            messages=[Message.user("hi")],
        )
    )
    assert "session_id" not in no_key
    assert "prompt_cache_key" not in no_key

    no_cache = client._build_body(
        ChatRequest(
            model=_compat_spec("openrouter", "google/gemini-4-neon", supports_prompt_cache=False),
            messages=[Message.user("hi")],
            prompt_cache_key="lineage-123",
        )
    )
    assert "session_id" not in no_cache
    assert "prompt_cache_key" not in no_cache


@pytest.mark.asyncio
async def test_openrouter_session_id_gated_on_official_endpoint_and_provider() -> None:
    """R2: ``session_id`` must be sent ONLY when BOTH provider == 'openrouter'
    AND the resolved endpoint is official OpenRouter; a custom ``base_url``
    under ``provider='openrouter'`` keeps ``prompt_cache_key`` but omits
    ``session_id``."""
    custom_spec = ModelSpec(
        provider="openrouter",
        model_id="google/gemini-4-neon",
        base_url="http://127.0.0.1:9999/custom/v1",
        supports_prompt_cache=True,
    )
    captured_custom: list[dict[str, Any]] = []

    def custom_handler(req: httpx.Request) -> httpx.Response:
        captured_custom.append(json.loads(req.content))
        return httpx.Response(
            200,
            content=_sse_compat(
                [
                    {
                        "id": "gen-custom",
                        "choices": [
                            {"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}
                        ],
                    }
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(custom_handler)) as http:
        custom_client = client_for_spec(custom_spec, http_client=http)
        assert isinstance(custom_client, OpenAICompatClient)
        req = ChatRequest(
            model=custom_spec,
            messages=[Message.user("hi")],
            prompt_cache_key="lineage-custom-or",
        )
        # Verify both direct body builder and actual POSTed wire body.
        built_custom = custom_client._build_body(req)
        assert built_custom["prompt_cache_key"] == "lineage-custom-or"
        assert "session_id" not in built_custom

        _ = [e async for e in custom_client.stream(req, "sk-custom")]
        assert len(captured_custom) == 1
        assert captured_custom[0]["prompt_cache_key"] == "lineage-custom-or"
        assert "session_id" not in captured_custom[0]

    # Official OpenRouter endpoint sends BOTH prompt_cache_key and session_id.
    official_spec = ModelSpec(
        provider="openrouter",
        model_id="google/gemini-4-neon",
        supports_prompt_cache=True,
    )
    official_client = client_for_spec(official_spec)
    assert isinstance(official_client, OpenAICompatClient)
    official_body = official_client._build_body(
        ChatRequest(
            model=official_spec,
            messages=[Message.user("hi")],
            prompt_cache_key="lineage-official-or",
        )
    )
    assert official_body["prompt_cache_key"] == "lineage-official-or"
    assert official_body["session_id"] == "lineage-official-or"

    # Non-openrouter provider pointed at OpenRouter URL must NOT send session_id.
    non_or_body = OpenAICompatClient("https://openrouter.ai/api/v1")._build_body(
        ChatRequest(
            model=_compat_spec("custom-compat", "google/gemini-4-neon", supports_prompt_cache=True),
            messages=[Message.user("hi")],
            prompt_cache_key="lineage-non-or",
        )
    )
    assert non_or_body["prompt_cache_key"] == "lineage-non-or"
    assert "session_id" not in non_or_body


# ---------------------------------------------------------------------------
# Part 3: Structured reasoning_details streaming, persistence, and replay
# ---------------------------------------------------------------------------


def test_accumulate_reasoning_details_merging_rules_and_guards() -> None:
    env = _StreamOutputEnvelope(10_000)
    acc: list[dict[str, Any]] = []

    # Non-list / non-dict defensive ignores.
    assert _accumulate_reasoning_details(acc, "not-a-list", envelope=env) == []
    assert _accumulate_reasoning_details(acc, [None, 123, "bad"], envelope=env) == []
    assert acc == []

    # 1. reasoning.text: merges across chunks by (type, index, id), allows omitted id on
    #    continuation, backfills missing format/id, attaches signature, preserves extra keys.
    d1 = _accumulate_reasoning_details(
        acc,
        [{"type": "reasoning.text", "index": 0, "text": "Plan ", "custom_flag": True}],
        envelope=env,
    )
    d2 = _accumulate_reasoning_details(
        acc,
        [
            {
                "type": "reasoning.text",
                "index": 0,
                "id": "rs_0",
                "format": "google-gemini-v1",
                "text": "step 1",
                "signature": "sig-text-1",
            }
        ],
        envelope=env,
    )
    d3 = _accumulate_reasoning_details(
        acc,
        [
            {
                "type": "reasoning.text",
                "index": 0,
                "text": "!",
                "signature": "",  # must not clobber existing signature
            }
        ],
        envelope=env,
    )
    # Distinct id on same index creates a new block instead of merging.
    d4 = _accumulate_reasoning_details(
        acc,
        [{"type": "reasoning.text", "index": 0, "id": "rs_other", "text": "Second block"}],
        envelope=env,
    )
    assert d1 == ["Plan "]
    assert d2 == ["step 1"]
    assert d3 == ["!"]
    assert d4 == ["Second block"]
    assert acc[0] == {
        "type": "reasoning.text",
        "index": 0,
        "id": "rs_0",
        "format": "google-gemini-v1",
        "text": "Plan step 1!",
        "signature": "sig-text-1",
        "custom_flag": True,
    }
    assert acc[1] == {
        "type": "reasoning.text",
        "index": 0,
        "id": "rs_other",
        "text": "Second block",
    }

    # 2. reasoning.summary: merges similarly and returns readable deltas.
    s1 = _accumulate_reasoning_details(
        acc,
        [{"type": "reasoning.summary", "index": 1, "id": "sum_1", "summary": "Checking "}],
        envelope=env,
    )
    s2 = _accumulate_reasoning_details(
        acc,
        [{"type": "reasoning.summary", "index": 1, "summary": "files."}],
        envelope=env,
    )
    assert s1 == ["Checking "]
    assert s2 == ["files."]
    assert acc[2]["summary"] == "Checking files."

    # 3. reasoning.encrypted: NEVER concatenates ciphertext across distinct blocks;
    #    skips exact duplicates; fills empty placeholder with matching id/index.
    e1 = _accumulate_reasoning_details(
        acc,
        [{"type": "reasoning.encrypted", "index": 2, "id": "enc_0", "data": ""}],
        envelope=env,
    )
    e2 = _accumulate_reasoning_details(
        acc,
        [
            {
                "type": "reasoning.encrypted",
                "index": 2,
                "id": "enc_0",
                "format": "google-gemini-v1",
                "data": "SIG_A==",
            }
        ],
        envelope=env,
    )
    # Exact duplicate skipped.
    e3 = _accumulate_reasoning_details(
        acc,
        [
            {
                "type": "reasoning.encrypted",
                "index": 2,
                "id": "enc_0",
                "format": "google-gemini-v1",
                "data": "SIG_A==",
            }
        ],
        envelope=env,
    )
    # Distinct ciphertext (even same index/id) appended separately, NEVER concatenated!
    e4 = _accumulate_reasoning_details(
        acc,
        [
            {
                "type": "reasoning.encrypted",
                "index": 2,
                "id": "enc_0",
                "format": "google-gemini-v1",
                "data": "SIG_B==",
            }
        ],
        envelope=env,
    )
    # Unknown block type appended verbatim.
    u1 = _accumulate_reasoning_details(
        acc,
        [{"type": "reasoning.future", "payload": {"k": "v"}}],
        envelope=env,
    )
    assert e1 == e2 == e3 == e4 == u1 == []
    encrypted_blocks = [b for b in acc if b.get("type") == "reasoning.encrypted"]
    assert encrypted_blocks == [
        {
            "type": "reasoning.encrypted",
            "index": 2,
            "id": "enc_0",
            "format": "google-gemini-v1",
            "data": "SIG_A==",
        },
        {
            "type": "reasoning.encrypted",
            "index": 2,
            "id": "enc_0",
            "format": "google-gemini-v1",
            "data": "SIG_B==",
        },
    ]
    assert acc[-1] == {"type": "reasoning.future", "payload": {"k": "v"}}


def test_accumulate_reasoning_details_charges_stream_envelope() -> None:
    env = _StreamOutputEnvelope(1)  # 128 byte cap
    acc: list[dict[str, Any]] = []
    with pytest.raises(StreamOutputEnvelopeExceeded):
        _accumulate_reasoning_details(
            acc,
            [{"type": "reasoning.encrypted", "index": 0, "data": "A" * 512}],
            envelope=env,
        )
    assert acc == []
    assert env.bytes == 0


def test_accumulate_reasoning_details_charges_full_json_before_retaining() -> None:
    """R4: Full compact JSON representation (including id/metadata, nested and
    unknown keys, and per-block overhead) is charged BEFORE copying/retaining."""
    # 1. Oversized metadata ``id`` with tiny ``data`` must fail BEFORE mutating acc.
    env_id = _StreamOutputEnvelope(max_tokens=4)  # 512 byte cap
    acc_id: list[dict[str, Any]] = []
    with pytest.raises(StreamOutputEnvelopeExceeded):
        _accumulate_reasoning_details(
            acc_id,
            [{"type": "reasoning.encrypted", "index": 0, "id": "x" * 600, "data": "abcd"}],
            envelope=env_id,
        )
    assert acc_id == []
    assert env_id.bytes == 0

    # 2. Metadata-only blocks (no text/summary/data/signature) must still charge.
    env_meta = _StreamOutputEnvelope(max_tokens=4)  # 512 byte cap
    acc_meta: list[dict[str, Any]] = []
    with pytest.raises(StreamOutputEnvelopeExceeded):
        _accumulate_reasoning_details(
            acc_meta,
            [{"type": "reasoning.meta", "id": "m" * 600}],
            envelope=env_meta,
        )
    assert acc_meta == []

    # Repeated tiny metadata-only blocks must eventually hit the envelope cap.
    env_repeat = _StreamOutputEnvelope(max_tokens=4)  # 512 byte cap
    acc_repeat: list[dict[str, Any]] = []
    with pytest.raises(StreamOutputEnvelopeExceeded):
        for i in range(100):
            _accumulate_reasoning_details(
                acc_repeat,
                [{"type": "reasoning.meta", "index": i}],
                envelope=env_repeat,
            )
    assert env_repeat.bytes <= env_repeat.limit

    # 3. Large nested / unknown properties must fail BEFORE mutating acc.
    env_nested = _StreamOutputEnvelope(max_tokens=4)  # 512 byte cap
    acc_nested: list[dict[str, Any]] = []
    with pytest.raises(StreamOutputEnvelopeExceeded):
        _accumulate_reasoning_details(
            acc_nested,
            [{"type": "reasoning.future", "extra": {"nested_blob": "z" * 600}}],
            envelope=env_nested,
        )
    assert acc_nested == []
    assert env_nested.bytes == 0

    # 4. Normal text and ciphertext blocks within budget accumulate cleanly.
    env_ok = _StreamOutputEnvelope(max_tokens=4)  # 512 byte cap
    acc_ok: list[dict[str, Any]] = []
    deltas = _accumulate_reasoning_details(
        acc_ok,
        [
            {"type": "reasoning.text", "index": 0, "id": "t1", "text": "hello"},
            {"type": "reasoning.encrypted", "index": 1, "id": "e1", "data": "SIG=="},
        ],
        envelope=env_ok,
    )
    assert deltas == ["hello"]
    assert len(acc_ok) == 2
    assert 0 < env_ok.bytes <= env_ok.limit


@pytest.mark.asyncio
async def test_openrouter_gemini_reasoning_details_round_trip_and_no_double_render() -> None:
    """Real SSE stream -> Message JSON persistence -> replay on next turn, with:
    - no double StreamReasoningDelta when chunk sends both ``reasoning`` & ``reasoning_details``
    - readable delta emitted when chunk sends ONLY ``reasoning_details``
    - no delta emitted for opaque ``reasoning.encrypted``
    - exact replay on matching route/credential/upstream, dropped on mismatches.
    """
    sse_bytes = _sse_compat(
        [
            # Chunk 1: both delta.reasoning AND reasoning_details.text -> emit ONCE.
            {
                "id": "gen-gem-1",
                "provider": "Google AI Studio",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning": "Thinking ",
                            "reasoning_details": [
                                {
                                    "type": "reasoning.text",
                                    "index": 0,
                                    "id": "rt_1",
                                    "format": "google-gemini-v1",
                                    "text": "Thinking ",
                                }
                            ],
                        },
                    }
                ],
            },
            # Chunk 2: reasoning_details-only text continuation -> emit ONCE.
            {
                "id": "gen-gem-1",
                "provider": "Google AI Studio",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_details": [
                                {
                                    "type": "reasoning.text",
                                    "index": 0,
                                    "text": "deeply.",
                                }
                            ]
                        },
                    }
                ],
            },
            # Chunk 3: two encrypted thought_signature blocks + tool call.
            {
                "id": "gen-gem-1",
                "provider": "Google AI Studio",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_details": [
                                {
                                    "type": "reasoning.encrypted",
                                    "index": 1,
                                    "id": "sig_1",
                                    "format": "google-gemini-v1",
                                    "data": "THOUGHT_SIG_1==",
                                },
                                {
                                    "type": "reasoning.encrypted",
                                    "index": 2,
                                    "id": "sig_2",
                                    "format": "google-gemini-v1",
                                    "data": "THOUGHT_SIG_2==",
                                },
                            ],
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_read_1",
                                    "type": "function",
                                    "function": {"name": "read", "arguments": '{"path": "a.py"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        ]
    )

    spec = _compat_spec("openrouter", "google/gemini-4-neon")
    sent_bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(req.content))
        return httpx.Response(200, content=sse_bytes, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient("https://openrouter.ai/api/v1", http_client=http)
        turn1 = ChatRequest(
            model=spec,
            messages=[Message.user("read a.py")],
            prompt_cache_key="sess-or-gem",
        )
        events = [e async for e in client.stream(turn1, "sk-or-1")]

        # Verify no double UI rendering and no encrypted leak.
        reasoning_deltas = [e.delta for e in events if isinstance(e, StreamReasoningDelta)]
        assert reasoning_deltas == ["Thinking ", "deeply."]

        assistant_msg = _message_from_compat_stream(events)
        tool_result = Message(
            role="tool",
            tool_call_id="call_read_1",
            tool_name="read",
            content=[TextContent(text="print('hi')")],
        )
        history = [Message.user("read a.py"), assistant_msg, tool_result]

        # Turn 2: matching route, credential, and same provider_affinity -> replays cleanly!
        scope = credential_scope("sk-or-1", None)
        body_same = client._build_body(
            ChatRequest(
                model=spec,
                messages=history,
                prompt_cache_key="sess-or-gem",
                provider_affinity="Google AI Studio",
            ),
            scope=scope,
        )
        replayed = body_same["messages"][1]
        assert replayed["reasoning"] == "Thinking "
        expected_details = [
            {
                "type": "reasoning.text",
                "index": 0,
                "id": "rt_1",
                "format": "google-gemini-v1",
                "text": "Thinking deeply.",
            },
            {
                "type": "reasoning.encrypted",
                "index": 1,
                "id": "sig_1",
                "format": "google-gemini-v1",
                "data": "THOUGHT_SIG_1==",
            },
            {
                "type": "reasoning.encrypted",
                "index": 2,
                "id": "sig_2",
                "format": "google-gemini-v1",
                "data": "THOUGHT_SIG_2==",
            },
        ]
        assert replayed["reasoning_details"] == expected_details
        # Deep-copy isolation: mutating the wire dict must not mutate persisted payload.
        replayed["reasoning_details"][0]["text"] = "MUTATED"
        body_again = client._build_body(
            ChatRequest(model=spec, messages=history, provider_affinity=None),
            scope=scope,
        )
        assert body_again["messages"][1]["reasoning_details"] == expected_details

        # Upstream mismatch guard: switched from Google AI Studio -> Google Vertex drops
        # reasoning_details so one upstream's signature isn't sent to another.
        body_other_upstream = client._build_body(
            ChatRequest(
                model=spec,
                messages=history,
                provider_affinity="Google Vertex",
            ),
            scope=scope,
        )
        assert "reasoning_details" not in body_other_upstream["messages"][1]

        # Credential scope mismatch drops replay completely.
        body_other_cred = client._build_body(
            ChatRequest(model=spec, messages=history),
            scope=credential_scope("sk-or-different", None),
        )
        assert "reasoning_details" not in body_other_cred["messages"][1]

        # Model switch drops replay completely.
        body_other_model = client._build_body(
            ChatRequest(
                model=_compat_spec("openrouter", "google/gemini-3.8-flash"),
                messages=history,
            ),
            scope=scope,
        )
        assert "reasoning_details" not in body_other_model["messages"][1]

        # Endpoint switch drops replay completely.
        other_client = OpenAICompatClient("https://api.radienthq.com/v1")
        body_other_endpoint = other_client._build_body(
            ChatRequest(model=spec, messages=history),
            scope=scope,
        )
        assert "reasoning_details" not in body_other_endpoint["messages"][1]

        # Visible fingerprint mismatch (edited tool args) drops replay completely.
        edited_assistant = assistant_msg.model_copy(
            update={
                "tool_calls": [
                    ToolCall(id="call_read_1", name="read", arguments={"path": "edited.py"})
                ]
            }
        )
        body_edited = client._build_body(
            ChatRequest(
                model=spec, messages=[Message.user("read a.py"), edited_assistant, tool_result]
            ),
            scope=scope,
        )
        assert "reasoning_details" not in body_edited["messages"][1]

        # Error/aborted/length stop_reason drops replay completely.
        for bad_stop in ("error", "aborted", "length"):
            bad_msg = assistant_msg.model_copy(update={"stop_reason": bad_stop})
            body_bad = client._build_body(
                ChatRequest(model=spec, messages=[Message.user("read a.py"), bad_msg, tool_result]),
                scope=scope,
            )
            assert "reasoning_details" not in body_bad["messages"][1]


@pytest.mark.asyncio
async def test_reasoning_details_only_turn_still_persists_and_replays() -> None:
    """When a turn sends ONLY ``reasoning_details`` (no ``reasoning``/``reasoning_content``),
    the encrypted thought_signature is still persisted and replayed cleanly."""
    sse_bytes = _sse_compat(
        [
            {
                "id": "gen-enc-only",
                "provider": "Google AI Studio",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_details": [
                                {
                                    "type": "reasoning.encrypted",
                                    "index": 0,
                                    "id": "enc_only",
                                    "format": "google-gemini-v1",
                                    "data": "OPAQUE_SIG==",
                                }
                            ],
                            "content": "Done.",
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ]
    )
    spec = _compat_spec("openrouter", "google/gemini-4-neon")
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200, content=sse_bytes, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://openrouter.ai/api/v1", http_client=http)
        events = [
            e
            async for e in client.stream(
                ChatRequest(model=spec, messages=[Message.user("hi")]), "sk-enc"
            )
        ]
        assert not [e for e in events if isinstance(e, StreamReasoningDelta)]
        msg = _message_from_compat_stream(events)
        scope = credential_scope("sk-enc", None)
        body = client._build_body(
            ChatRequest(model=spec, messages=[Message.user("hi"), msg, Message.user("next")]),
            scope=scope,
        )
        assert body["provider"] == {
            "order": ["Google AI Studio"],
            "allow_fallbacks": False,
        }
        assert body["messages"][1]["reasoning_details"] == [
            {
                "type": "reasoning.encrypted",
                "index": 0,
                "id": "enc_only",
                "format": "google-gemini-v1",
                "data": "OPAQUE_SIG==",
            }
        ]
        assert "reasoning" not in body["messages"][1]
        assert "reasoning_content" not in body["messages"][1]


@pytest.mark.parametrize(
    ("provider_obj", "provider_avoid", "expected"),
    [
        ({"only": ["Google AI Studio"]}, (), "Google AI Studio"),
        ({"only": ["Google AI Studio", "Google AI Studio"]}, (), "Google AI Studio"),
        ({"only": ["Google AI Studio", "Google Vertex"]}, (), None),
        # Unsent provider_avoid must NOT narrow a multi-host ``only`` down to one!
        ({"only": ["Google AI Studio", "Google Vertex"]}, ("Google Vertex",), None),
        # Wire ignore DOES narrow ``only`` on OpenRouter.
        (
            {"only": ["Google AI Studio", "Google Vertex"], "ignore": ["Google Vertex"]},
            (),
            "Google AI Studio",
        ),
        ({"only": ["Google AI Studio"], "ignore": ["Google AI Studio"]}, (), None),
        ({"only": ["Google AI Studio"]}, ("Google AI Studio",), None),
        (
            {
                "only": ["Google AI Studio", "Google Vertex"],
                "order": ["Google AI Studio"],
                "allow_fallbacks": False,
            },
            (),
            "Google AI Studio",
        ),
        (
            {
                "only": ["Google AI Studio", "Google Vertex"],
                "order": ["Google AI Studio"],
                "allow_fallbacks": True,
            },
            (),
            None,
        ),
        (
            {
                "only": ["Google AI Studio", "Google Vertex"],
                "order": ["Google AI Studio", "Google Vertex"],
                "allow_fallbacks": False,
            },
            (),
            None,
        ),
        ({"order": ["Google AI Studio"], "allow_fallbacks": False}, (), "Google AI Studio"),
        ({"order": ["Google AI Studio"], "allow_fallbacks": True}, (), None),
        ({"order": ["Google AI Studio"]}, (), None),
        (
            {"order": ["Google AI Studio", "Google Vertex"], "allow_fallbacks": False},
            (),
            None,
        ),
        (
            {
                "order": ["Google AI Studio"],
                "ignore": ["Google AI Studio"],
                "allow_fallbacks": False,
            },
            (),
            None,
        ),
        (
            {"order": ["Google AI Studio"], "allow_fallbacks": False},
            ("Google AI Studio",),
            None,
        ),
        ({}, (), None),
    ],
)
def test_effective_single_upstream_rules(
    provider_obj: dict[str, Any],
    provider_avoid: tuple[str, ...],
    expected: str | None,
) -> None:
    """R1 helper: fail-closed resolution of single guaranteed OpenRouter upstream."""
    assert _effective_single_upstream(provider_obj, provider_avoid=provider_avoid) == expected


@pytest.mark.asyncio
async def test_openrouter_reasoning_details_route_aware_replay_across_transcript_reload(
    tmp_path: Path,
) -> None:
    """R1: Upstream-bound ``reasoning_details`` saved to a real ``Transcript``
    and reloaded must ONLY replay when the effective wire route guarantees the
    origin upstream without cross-upstream fallback, while preserving same-
    upstream continuation and never overriding user routing/fallback policy."""

    def _make_turn_sse(served_provider: str, sig: str, call_id: str) -> bytes:
        return _sse_compat(
            [
                {
                    "id": f"gen-{call_id}",
                    "provider": served_provider,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "reasoning_details": [
                                    {
                                        "type": "reasoning.encrypted",
                                        "index": 0,
                                        "id": f"id-{call_id}",
                                        "format": "google-gemini-v1",
                                        "data": sig,
                                    }
                                ],
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {
                                            "name": "read",
                                            "arguments": '{"path": "a.py"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            ]
        )

    spec = _compat_spec("openrouter", "google/gemini-4-neon")
    scope = credential_scope("sk-or-r1", None)
    turn1_sse = _make_turn_sse("Google AI Studio", "AI_STUDIO_SIG==", "call_1")
    turn2_sse = _make_turn_sse("Google Vertex", "VERTEX_SIG==", "call_2")

    # Record Turn 1 from Google AI Studio and persist to a real Transcript on disk.
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, content=turn1_sse, headers={"content-type": "text/event-stream"}
            )
        )
    ) as http:
        t1_client = OpenAICompatClient("https://openrouter.ai/api/v1", http_client=http)
        t1_events = [
            e
            async for e in t1_client.stream(
                ChatRequest(model=spec, messages=[Message.user("read a.py")]), "sk-or-r1"
            )
        ]

    assistant_ai_studio = _message_from_compat_stream(t1_events)
    tool_res_1 = Message(
        role="tool",
        tool_call_id="call_1",
        tool_name="read",
        content=[TextContent(text="print('hi')")],
    )
    session_dir = tmp_path / "sess-r1"
    transcript = Transcript(session_dir)
    try:
        await transcript.append_messages(
            [Message.user("read a.py"), assistant_ai_studio, tool_res_1]
        )
    finally:
        transcript.close()

    # Reload from disk into a fresh Transcript instance (as after process restart).
    reloaded = Transcript(session_dir)
    try:
        reloaded_history = [m for m in reloaded.build_llm_history() if isinstance(m, Message)]
    finally:
        reloaded.close()
    assert len(reloaded_history) == 3

    expected_ai_studio_details = [
        {
            "type": "reasoning.encrypted",
            "index": 0,
            "id": "id-call_1",
            "format": "google-gemini-v1",
            "data": "AI_STUDIO_SIG==",
        }
    ]

    # 1. Reloaded AI Studio turn continued with only=["Google Vertex"] -> OMITTED!
    vertex_only_client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        openrouter_provider_preferences={"only": ["Google Vertex"]},
    )
    body_vertex_only = vertex_only_client._build_body(
        ChatRequest(
            model=spec,
            messages=reloaded_history,
            provider_affinity="Google AI Studio",
        ),
        scope=scope,
    )
    assert body_vertex_only["provider"] == {"only": ["Google Vertex"]}
    assert "reasoning_details" not in body_vertex_only["messages"][1]

    # 2. only=["Google AI Studio"] -> REPLAYED verbatim, user config untouched.
    ai_only_client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        openrouter_provider_preferences={"only": ["Google AI Studio"]},
    )
    body_ai_only = ai_only_client._build_body(
        ChatRequest(model=spec, messages=reloaded_history),
        scope=scope,
    )
    assert body_ai_only["provider"] == {"only": ["Google AI Studio"]}
    assert body_ai_only["messages"][1]["reasoning_details"] == expected_ai_studio_details

    # 3. only=["Google AI Studio", "Google Vertex"] -> OMITTED, user config untouched.
    both_only_client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        openrouter_provider_preferences={"only": ["Google AI Studio", "Google Vertex"]},
    )
    body_both_only = both_only_client._build_body(
        ChatRequest(model=spec, messages=reloaded_history),
        scope=scope,
    )
    assert body_both_only["provider"] == {"only": ["Google AI Studio", "Google Vertex"]}
    assert "reasoning_details" not in body_both_only["messages"][1]

    # 4. ignore=["Google AI Studio"] -> OMITTED, user config untouched.
    ignore_client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        openrouter_provider_preferences={"ignore": ["Google AI Studio"]},
    )
    body_ignored = ignore_client._build_body(
        ChatRequest(model=spec, messages=reloaded_history),
        scope=scope,
    )
    assert body_ignored["provider"] == {"ignore": ["Google AI Studio"]}
    assert "reasoning_details" not in body_ignored["messages"][1]

    # 5. provider_avoid=["Google AI Studio"] (no user prefs) -> OMITTED and NOT pinned.
    default_client = OpenAICompatClient("https://openrouter.ai/api/v1")
    body_avoid = default_client._build_body(
        ChatRequest(
            model=spec,
            messages=reloaded_history,
            provider_avoid=["Google AI Studio"],
        ),
        scope=scope,
    )
    assert body_avoid["provider"] == {"ignore": ["Google AI Studio"]}
    assert "order" not in body_avoid["provider"]
    assert "allow_fallbacks" not in body_avoid["provider"]
    assert "reasoning_details" not in body_avoid["messages"][1]

    # 6. order=["Google AI Studio"] with allow_fallbacks=True or omitted -> OMITTED, untouched.
    for order_prefs in (
        {"order": ["Google AI Studio"]},
        {"order": ["Google AI Studio"], "allow_fallbacks": True},
    ):
        c = OpenAICompatClient(
            "https://openrouter.ai/api/v1", openrouter_provider_preferences=order_prefs
        )
        b = c._build_body(ChatRequest(model=spec, messages=reloaded_history), scope=scope)
        assert b["provider"] == order_prefs
        assert "reasoning_details" not in b["messages"][1]

    # 7. order=["Google AI Studio"] with explicit allow_fallbacks=False -> REPLAYED.
    strict_order_client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        openrouter_provider_preferences={
            "order": ["Google AI Studio"],
            "allow_fallbacks": False,
        },
    )
    body_strict_order = strict_order_client._build_body(
        ChatRequest(model=spec, messages=reloaded_history),
        scope=scope,
    )
    assert body_strict_order["provider"] == {
        "order": ["Google AI Studio"],
        "allow_fallbacks": False,
    }
    assert body_strict_order["messages"][1]["reasoning_details"] == expected_ai_studio_details

    # 8. order=["Google AI Studio", "Google Vertex"] with allow_fallbacks=False -> OMITTED.
    multi_order_client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        openrouter_provider_preferences={
            "order": ["Google AI Studio", "Google Vertex"],
            "allow_fallbacks": False,
        },
    )
    body_multi_order = multi_order_client._build_body(
        ChatRequest(model=spec, messages=reloaded_history),
        scope=scope,
    )
    assert body_multi_order["provider"] == {
        "order": ["Google AI Studio", "Google Vertex"],
        "allow_fallbacks": False,
    }
    assert "reasoning_details" not in body_multi_order["messages"][1]

    # 9. User explicit allow_fallbacks=True alone with affinity -> user policy preserved, OMITTED.
    allow_fb_client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        openrouter_provider_preferences={"allow_fallbacks": True},
    )
    body_allow_fb = allow_fb_client._build_body(
        ChatRequest(
            model=spec,
            messages=reloaded_history,
            provider_affinity="Google AI Studio",
        ),
        scope=scope,
    )
    assert body_allow_fb["provider"] == {
        "allow_fallbacks": True,
        "order": ["Google AI Studio"],
    }
    assert "reasoning_details" not in body_allow_fb["messages"][1]

    # 10. Same-provider default continuation (with affinity AND reloaded with affinity=None):
    #     constrains order + allow_fallbacks=False and replays reasoning_details!
    for affinity in ("Google AI Studio", None):
        body_default = default_client._build_body(
            ChatRequest(
                model=spec,
                messages=reloaded_history,
                provider_affinity=affinity,
            ),
            scope=scope,
        )
        assert body_default["provider"] == {
            "order": ["Google AI Studio"],
            "allow_fallbacks": False,
        }
        assert body_default["messages"][1]["reasoning_details"] == expected_ai_studio_details

    # 11. Mixed history: Turn 1 AI Studio + Turn 2 Vertex -> Turn 3 pinned to Vertex
    #     omits Turn 1 AI Studio blob and replays Turn 2 Vertex blob!
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, content=turn2_sse, headers={"content-type": "text/event-stream"}
            )
        )
    ) as http:
        t2_client = OpenAICompatClient("https://openrouter.ai/api/v1", http_client=http)
        t2_events = [
            e
            async for e in t2_client.stream(
                ChatRequest(model=spec, messages=reloaded_history), "sk-or-r1"
            )
        ]

    assistant_vertex = _message_from_compat_stream(t2_events)
    tool_res_2 = Message(
        role="tool",
        tool_call_id="call_2",
        tool_name="read",
        content=[TextContent(text="print('bye')")],
    )
    mixed_history = [*reloaded_history, assistant_vertex, tool_res_2]
    expected_vertex_details = [
        {
            "type": "reasoning.encrypted",
            "index": 0,
            "id": "id-call_2",
            "format": "google-gemini-v1",
            "data": "VERTEX_SIG==",
        }
    ]

    for mix_client, mix_affinity, expected_provider in (
        (
            default_client,
            "Google Vertex",
            {"order": ["Google Vertex"], "allow_fallbacks": False},
        ),
        (
            default_client,
            None,
            {"order": ["Google Vertex"], "allow_fallbacks": False},
        ),
        (
            vertex_only_client,
            None,
            {"only": ["Google Vertex"]},
        ),
    ):
        body_mixed = mix_client._build_body(
            ChatRequest(
                model=spec,
                messages=mixed_history,
                provider_affinity=mix_affinity,
            ),
            scope=scope,
        )
        assert body_mixed["provider"] == expected_provider
        assert "reasoning_details" not in body_mixed["messages"][1]
        assert body_mixed["messages"][3]["reasoning_details"] == expected_vertex_details

    # 12. Non-reasoning_details OpenRouter requests keep provider_obj untouched (no fallbacks key).
    plain_body = default_client._build_body(
        ChatRequest(
            model=spec,
            messages=[Message.user("hello")],
            provider_affinity="Google AI Studio",
        ),
        scope=scope,
    )
    assert plain_body["provider"] == {"order": ["Google AI Studio"]}
    assert "allow_fallbacks" not in plain_body["provider"]

    plain_no_affinity = default_client._build_body(
        ChatRequest(model=spec, messages=[Message.user("hello")]),
        scope=scope,
    )
    assert "provider" not in plain_no_affinity


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "base_url", "raw_provider"),
    [
        ("openrouter", "https://openrouter.ai/api/v1", None),
        ("openrouter", "https://openrouter.ai/api/v1", "  "),
        ("openrouter", "https://openrouter.ai/api/v1", "Google\x00AI"),
        ("radient", "https://api.radienthq.com/v1", None),
        ("radient", "https://api.radienthq.com/v1", "  "),
        ("radient-key", "https://api.radienthq.com/v1", None),
    ],
)
async def test_aggregator_unattributed_reasoning_details_fails_closed_across_transcript_reload(
    tmp_path: Path,
    provider: str,
    base_url: str,
    raw_provider: str | None,
) -> None:
    """R1 fail-closed: multi-upstream aggregators MUST omit ``reasoning_details``
    when SSE ``provider`` is omitted or rejected, across both ``only=[...]``
    and unconstrained default POSTs after ``Transcript`` persistence reload."""
    chunk: dict[str, Any] = {
        "id": "gen-unattributed",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "reasoning": "Thinking ",
                    "reasoning_details": [
                        {
                            "type": "reasoning.encrypted",
                            "index": 0,
                            "id": "sig_unknown",
                            "format": "google-gemini-v1",
                            "data": "UNATTRIBUTED_SIG==",
                        }
                    ],
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_unattr_1",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": '{"path": "a.py"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    if raw_provider is not None:
        chunk["provider"] = raw_provider

    t1_sse = _sse_compat([chunk])
    t2_sse = _sse_compat(
        [
            {
                "id": "gen-done",
                "choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}],
            }
        ]
    )
    spec = _compat_spec(provider, "google/gemini-4-neon")
    api_key = f"sk-{provider}-r1"

    # Turn 1: stream unattributed SSE response.
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, content=t1_sse, headers={"content-type": "text/event-stream"}
            )
        )
    ) as http:
        t1_client = OpenAICompatClient(base_url, http_client=http)
        t1_events = [
            e
            async for e in t1_client.stream(
                ChatRequest(model=spec, messages=[Message.user("read a.py")]), api_key
            )
        ]

    end = next(e for e in reversed(t1_events) if isinstance(e, StreamEndEvent))
    assert end.served_provider is None

    assistant_msg = _message_from_compat_stream(t1_events)
    tool_res = Message(
        role="tool",
        tool_call_id="call_unattr_1",
        tool_name="read",
        content=[TextContent(text="print('hi')")],
    )

    # Save to a real Transcript on disk, close, and reopen fresh.
    session_dir = tmp_path / f"sess-{provider}"
    transcript = Transcript(session_dir)
    try:
        await transcript.append_messages([Message.user("read a.py"), assistant_msg, tool_res])
    finally:
        transcript.close()

    reloaded = Transcript(session_dir)
    try:
        reloaded_history = [m for m in reloaded.build_llm_history() if isinstance(m, Message)]
    finally:
        reloaded.close()
    assert len(reloaded_history) == 3
    # Confirm the unattributed reasoning_details survived persistence (so the
    # reload replay gate itself is exercised below).
    reloaded_items = (reloaded_history[1].provider_payload or {})["native_replay"]["items"]
    assert reloaded_items[0]["reasoning_details"][0]["data"] == "UNATTRIBUTED_SIG=="
    assert "served_provider" not in reloaded_items[0]

    async def _post_body(
        *,
        prefs: dict[str, Any] | None = None,
        affinity: str | None = None,
        history: list[Message] = reloaded_history,
    ) -> dict[str, Any]:
        captured: list[dict[str, Any]] = []

        def _handler(req: httpx.Request) -> httpx.Response:
            captured.append(json.loads(req.content))
            return httpx.Response(
                200, content=t2_sse, headers={"content-type": "text/event-stream"}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            client = OpenAICompatClient(
                base_url,
                http_client=http,
                openrouter_provider_preferences=prefs,
            )
            _ = [
                e
                async for e in client.stream(
                    ChatRequest(
                        model=spec,
                        messages=history,
                        provider_affinity=affinity,
                    ),
                    api_key,
                )
            ]
        assert len(captured) == 1
        return captured[0]

    # 1. Explicit only=["Google Vertex"] -> OMITS reasoning_details, keeps reasoning text.
    vertex_post = await _post_body(prefs={"only": ["Google Vertex"]})
    assert vertex_post["provider"] == {"only": ["Google Vertex"]}
    assert "reasoning_details" not in vertex_post["messages"][1]
    assert vertex_post["messages"][1]["reasoning"] == "Thinking "

    # 2. Explicit only=["Google AI Studio"] -> still OMITS unattributed reasoning_details.
    ai_studio_post = await _post_body(prefs={"only": ["Google AI Studio"]})
    assert ai_studio_post["provider"] == {"only": ["Google AI Studio"]}
    assert "reasoning_details" not in ai_studio_post["messages"][1]

    # 3. Unconstrained default POST -> OMITS reasoning_details AND adds NO provider object.
    default_post = await _post_body()
    assert "provider" not in default_post
    assert "reasoning_details" not in default_post["messages"][1]
    assert default_post["messages"][1]["reasoning"] == "Thinking "

    # 4. Default POST with provider_affinity -> still OMITS reasoning_details and
    #    never synthesizes allow_fallbacks=False from an unattributed block.
    affinity_post = await _post_body(affinity="Google AI Studio")
    assert "reasoning_details" not in affinity_post["messages"][1]
    if provider == "openrouter":
        assert affinity_post["provider"] == {"order": ["Google AI Studio"]}
    else:
        assert "provider" not in affinity_post

    # 5. Even a corrupted/persisted whitespace served_provider fails closed.
    corrupted_payload = copy.deepcopy(reloaded_history[1].provider_payload)
    assert corrupted_payload is not None
    corrupted_payload["native_replay"]["items"][0]["served_provider"] = "  "
    corrupted_msg = reloaded_history[1].model_copy(update={"provider_payload": corrupted_payload})
    corrupted_history = [reloaded_history[0], corrupted_msg, reloaded_history[2]]
    corrupted_default = await _post_body(history=corrupted_history)
    assert "provider" not in corrupted_default
    assert "reasoning_details" not in corrupted_default["messages"][1]
    corrupted_vertex = await _post_body(
        prefs={"only": ["Google Vertex"]}, history=corrupted_history
    )
    assert "reasoning_details" not in corrupted_vertex["messages"][1]


@pytest.mark.asyncio
async def test_direct_compat_server_unattributed_reasoning_details_stays_endpoint_scoped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 positive control: a direct single-upstream compatible server that never
    emits ``provider`` attribution still persists and replays ``reasoning_details``
    across ``Transcript`` reload when endpoint/credential/model/visible args match,
    and drops replay when any of those change."""
    expected_details = [
        {
            "type": "reasoning.encrypted",
            "index": 0,
            "id": "sig_direct_1",
            "format": "google-gemini-v1",
            "data": "DIRECT_SERVER_SIG==",
        }
    ]
    t1_sse = _sse_compat(
        [
            {
                "id": "gen-direct-1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_details": expected_details,
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_direct_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": '{"path": "a.py"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        ]
    )
    t2_sse = _sse_compat(
        [
            {
                "id": "gen-direct-2",
                "choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}],
            }
        ]
    )
    base_url = "https://direct-gemini.example/v1"
    monkeypatch.setattr("local_operator.providers.local.resolve_base_url", lambda _p: base_url)
    spec = _compat_spec("openai-compatible", "gemini-4-neon")
    monkeypatch.setenv("TEST_DIRECT_COMPAT_API_KEY", "synthetic-endpoint-scope")
    api_key = os.environ["TEST_DIRECT_COMPAT_API_KEY"]

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, content=t1_sse, headers={"content-type": "text/event-stream"}
            )
        )
    ) as http:
        t1_client = OpenAICompatClient(base_url, http_client=http)
        t1_events = [
            e
            async for e in t1_client.stream(
                ChatRequest(model=spec, messages=[Message.user("read a.py")]), api_key
            )
        ]

    assistant_msg = _message_from_compat_stream(t1_events)
    tool_res = Message(
        role="tool",
        tool_call_id="call_direct_1",
        tool_name="read",
        content=[TextContent(text="print('ok')")],
    )

    session_dir = tmp_path / "sess-direct"
    transcript = Transcript(session_dir)
    try:
        await transcript.append_messages([Message.user("read a.py"), assistant_msg, tool_res])
    finally:
        transcript.close()

    reloaded = Transcript(session_dir)
    try:
        reloaded_history = [m for m in reloaded.build_llm_history() if isinstance(m, Message)]
    finally:
        reloaded.close()

    # Matching endpoint/credential/model/visible args -> replays verbatim on real POST.
    captured: list[dict[str, Any]] = []

    def _capture(req: httpx.Request) -> httpx.Response:
        captured.append(json.loads(req.content))
        return httpx.Response(200, content=t2_sse, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_capture)) as http:
        t2_client = OpenAICompatClient(base_url, http_client=http)
        _ = [
            e
            async for e in t2_client.stream(
                ChatRequest(model=spec, messages=reloaded_history), api_key
            )
        ]

    assert len(captured) == 1
    assert "provider" not in captured[0]
    assert captured[0]["messages"][1]["reasoning_details"] == expected_details

    scope = credential_scope(api_key, None)
    # Changed endpoint -> OMITTED.
    other_endpoint_client = OpenAICompatClient("https://other-direct.example/v1")
    body_other_ep = other_endpoint_client._build_body(
        ChatRequest(model=spec, messages=reloaded_history),
        scope=scope,
    )
    assert "reasoning_details" not in body_other_ep["messages"][1]

    # Changed credential -> OMITTED.
    same_client = OpenAICompatClient(base_url)
    body_other_cred = same_client._build_body(
        ChatRequest(model=spec, messages=reloaded_history),
        scope=credential_scope("sk-direct-different", None),
    )
    assert "reasoning_details" not in body_other_cred["messages"][1]

    # Changed model -> OMITTED.
    body_other_model = same_client._build_body(
        ChatRequest(
            model=_compat_spec("openai-compatible", "gemini-3.8-flash"),
            messages=reloaded_history,
        ),
        scope=scope,
    )
    assert "reasoning_details" not in body_other_model["messages"][1]

    # Edited visible tool args -> OMITTED.
    edited_assistant = reloaded_history[1].model_copy(
        update={
            "tool_calls": [
                ToolCall(id="call_direct_1", name="read", arguments={"path": "edited.py"})
            ]
        }
    )
    body_edited = same_client._build_body(
        ChatRequest(
            model=spec,
            messages=[reloaded_history[0], edited_assistant, reloaded_history[2]],
        ),
        scope=scope,
    )
    assert "reasoning_details" not in body_edited["messages"][1]

    # Direct server that ALSO emits served_provider replays when unconstrained
    # or matching, and omits only when a single-upstream constraint disagrees.
    attributed_payload = copy.deepcopy(reloaded_history[1].provider_payload)
    assert attributed_payload is not None
    attributed_payload["native_replay"]["items"][0]["served_provider"] = "DirectHost"
    attributed_msg = reloaded_history[1].model_copy(update={"provider_payload": attributed_payload})
    attributed_history = [reloaded_history[0], attributed_msg, reloaded_history[2]]

    body_direct_unconstrained = same_client._build_body(
        ChatRequest(model=spec, messages=attributed_history), scope=scope
    )
    assert body_direct_unconstrained["messages"][1]["reasoning_details"] == expected_details

    matching_direct_client = OpenAICompatClient(
        base_url, openrouter_provider_preferences={"only": ["DirectHost"]}
    )
    body_direct_match = matching_direct_client._build_body(
        ChatRequest(model=spec, messages=attributed_history), scope=scope
    )
    assert body_direct_match["messages"][1]["reasoning_details"] == expected_details

    mismatch_direct_client = OpenAICompatClient(
        base_url, openrouter_provider_preferences={"only": ["OtherHost"]}
    )
    body_direct_mismatch = mismatch_direct_client._build_body(
        ChatRequest(model=spec, messages=attributed_history), scope=scope
    )
    assert "reasoning_details" not in body_direct_mismatch["messages"][1]


@pytest.mark.asyncio
async def test_radient_known_provider_reasoning_details_requires_guaranteed_single_upstream() -> (
    None
):
    """R1: Even with known SSE ``provider``, Radient fails closed on default
    unconstrained routes and replays only when an explicit single-upstream wire
    constraint matches."""
    expected_details = [
        {
            "type": "reasoning.encrypted",
            "index": 0,
            "id": "sig_rad_1",
            "format": "google-gemini-v1",
            "data": "RADIENT_SIG==",
        }
    ]
    t1_sse = _sse_compat(
        [
            {
                "id": "gen-rad-1",
                "provider": "Google AI Studio",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_details": expected_details,
                            "content": "ok",
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ]
    )
    base_url = "https://api.radienthq.com/v1"
    spec = _compat_spec("radient", "google/gemini-4-neon")
    api_key = "radient-test-token-1"

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, content=t1_sse, headers={"content-type": "text/event-stream"}
            )
        )
    ) as http:
        t1_client = OpenAICompatClient(base_url, http_client=http)
        events = [
            e
            async for e in t1_client.stream(
                ChatRequest(model=spec, messages=[Message.user("hi")]), api_key
            )
        ]

    msg = _message_from_compat_stream(events)
    history = [Message.user("hi"), msg, Message.user("next")]
    scope = credential_scope(api_key, None)

    default_body = OpenAICompatClient(base_url)._build_body(
        ChatRequest(model=spec, messages=history), scope=scope
    )
    assert "provider" not in default_body
    assert "reasoning_details" not in default_body["messages"][1]

    matching_body = OpenAICompatClient(
        base_url, openrouter_provider_preferences={"only": ["Google AI Studio"]}
    )._build_body(ChatRequest(model=spec, messages=history), scope=scope)
    assert matching_body["messages"][1]["reasoning_details"] == expected_details

    mismatch_body = OpenAICompatClient(
        base_url, openrouter_provider_preferences={"only": ["Google Vertex"]}
    )._build_body(ChatRequest(model=spec, messages=history), scope=scope)
    assert "reasoning_details" not in mismatch_body["messages"][1]


# ---------------------------------------------------------------------------
# Part 4: Gemini 4+ hard sampling omission + canonical tool schemas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [
        ("google", "gemini-4-neon"),
        ("google-vertex", "gemini-4-neon"),
        ("openrouter", "google/gemini-4-hydrogen:nitro"),
        ("radient", "google/gemini-4-pro"),
        ("google", "gemini-5-pro"),
        ("google", "gemini-10-ultra"),
    ],
)
def test_gemini_4_plus_hard_rejects_sampling_across_all_wires(provider: str, model_id: str) -> None:
    configured = configure_mod.configure_model(provider, model_id, None, temperature=0.2, top_p=0.9)
    assert configured.spec.supports_sampling_params is False

    # Even a synthetic ModelSpec with supports_sampling_params=True AND explicit
    # ChatRequest temperature/top_p must be stripped by _sampling_params!
    synthetic_spec = ModelSpec(
        provider=provider,
        model_id=model_id,
        supports_sampling_params=True,
        temperature=0.5,
        top_p=0.8,
    )
    request = ChatRequest(
        model=synthetic_spec,
        messages=[Message.user("hi")],
        temperature=0.2,
        top_p=0.7,
    )
    compat = OpenAICompatClient("https://openrouter.ai/api/v1")
    for body, top_p_key in (
        (compat._build_body(request), "top_p"),
        (compat._build_responses_body(request), "top_p"),
        (AnthropicClient()._build_body(request), "top_p"),
        (GoogleClient()._build_body(request)["generationConfig"], "topP"),
    ):
        assert "temperature" not in body
        assert top_p_key not in body


def test_gemini_3_and_2_5_sampling_policies_remain_intact() -> None:
    g3 = configure_mod.configure_model(
        "google", "gemini-3.8-flash", None, temperature=0.2, top_p=0.9
    )
    assert g3.spec.supports_sampling_params is True
    g3_body = GoogleClient()._build_body(ChatRequest(model=g3.spec, messages=[Message.user("hi")]))[
        "generationConfig"
    ]
    assert g3_body["temperature"] == 0.2
    assert g3_body["topP"] == 0.9

    g25 = configure_mod.build_model_spec("google", "gemini-2.5-pro")
    assert g25.supports_sampling_params is True
    assert g25.temperature == 1.0
    assert g25.top_p == 0.95


def test_non_gemini_lookalikes_do_not_trigger_gemini_sampling_rejection() -> None:
    """R5: Unanchored regexes must not misclassify non-Gemini lookalikes such
    as ``custom/xgemini-4``; actual prefixed/suffixed Gemini 4+ ids still hard-
    reject sampling while Gemini 3 and 2.5 retain their policies."""
    compat = OpenAICompatClient("https://openrouter.ai/api/v1")

    for lookalike in ("custom/xgemini-4", "custom/my-gemini-4-clone"):
        cfg = configure_mod.configure_model(
            "openrouter", lookalike, None, temperature=0.3, top_p=0.7
        )
        assert cfg.spec.supports_sampling_params is True
        assert cfg.spec.temperature == 0.3
        assert cfg.spec.top_p == 0.7
        wire = compat._build_body(ChatRequest(model=cfg.spec, messages=[Message.user("hi")]))
        assert wire["temperature"] == 0.3
        assert wire["top_p"] == 0.7

    # Actual prefixed/suffixed Gemini 4+ on OpenRouter -> hard rejected on wire.
    or_g4 = configure_mod.configure_model(
        "openrouter", "google/gemini-4-neon:nitro", None, temperature=0.3, top_p=0.7
    )
    assert or_g4.spec.supports_sampling_params is False
    or_wire = compat._build_body(ChatRequest(model=or_g4.spec, messages=[Message.user("hi")]))
    assert "temperature" not in or_wire
    assert "top_p" not in or_wire

    # Actual Vertex resource-prefixed + @version-pinned Gemini 4 -> hard rejected on wire.
    vx_g4 = configure_mod.configure_model(
        "google-vertex",
        "publishers/google/models/gemini-4@001",
        None,
        temperature=0.3,
        top_p=0.7,
    )
    assert vx_g4.spec.supports_sampling_params is False
    vx_wire = GoogleClient(vertex=True)._build_body(
        ChatRequest(model=vx_g4.spec, messages=[Message.user("hi")])
    )["generationConfig"]
    assert "temperature" not in vx_wire
    assert "topP" not in vx_wire

    # Gemini 3 preserves _OMIT_SAMPLING (defaults None, explicit rides).
    g3_default = configure_mod.configure_model("google", "gemini-3.8-flash", None)
    assert g3_default.spec.supports_sampling_params is True
    assert g3_default.spec.temperature is None
    assert g3_default.spec.top_p is None

    g3_explicit = configure_mod.configure_model(
        "google", "gemini-3.8-flash", None, temperature=0.3, top_p=0.7
    )
    assert g3_explicit.spec.supports_sampling_params is True
    g3_wire = GoogleClient()._build_body(
        ChatRequest(model=g3_explicit.spec, messages=[Message.user("hi")])
    )["generationConfig"]
    assert g3_wire["temperature"] == 0.3
    assert g3_wire["topP"] == 0.7


def test_canonicalize_tool_schema_determinism_list_order_and_required_dedupe() -> None:
    schema_order_a = {
        "type": "object",
        "required": ["beta", "alpha", "beta", "gamma", "alpha"],
        "propertyOrdering": ["beta", "alpha"],
        "properties": {
            "beta": {"enum": ["z", "a", "m"], "type": "string"},
            "alpha": {
                "anyOf": [{"type": "integer"}, {"type": "string"}],
                "description": "first",
            },
            # A property literally named "required" has a dict value and must stay intact.
            "required": {"type": "boolean", "description": "is required flag"},
        },
        "$defs": {
            "Nested": {
                "properties": {"b": {"type": "number"}, "a": {"type": "string"}},
                "required": ["b", "b", "a"],
            }
        },
    }
    schema_order_b = {
        "$defs": {
            "Nested": {
                "required": ["b", "a", "b"],
                "properties": {"a": {"type": "string"}, "b": {"type": "number"}},
            }
        },
        "properties": {
            "required": {"description": "is required flag", "type": "boolean"},
            "alpha": {
                "description": "first",
                "anyOf": [{"type": "integer"}, {"type": "string"}],
            },
            "beta": {"type": "string", "enum": ["z", "a", "m"]},
        },
        "propertyOrdering": ["beta", "alpha"],
        "required": ["beta", "alpha", "gamma"],
        "type": "object",
    }

    before_a = copy.deepcopy(schema_order_a)
    canon_a = _canonicalize_tool_schema(schema_order_a)
    canon_b = _canonicalize_tool_schema(schema_order_b)

    # Caller input never mutated.
    assert schema_order_a == before_a
    # Byte-identical JSON despite different input key ordering and duplicate required entries.
    json_a = json.dumps(canon_a, sort_keys=False)
    json_b = json.dumps(canon_b, sort_keys=False)
    assert json_a == json_b
    # Required deduped preserving first-seen order; other lists keep exact order.
    assert canon_a["required"] == ["beta", "alpha", "gamma"]
    assert canon_a["$defs"]["Nested"]["required"] == ["b", "a"]
    assert canon_a["properties"]["beta"]["enum"] == ["z", "a", "m"]
    assert canon_a["properties"]["alpha"]["anyOf"] == [{"type": "integer"}, {"type": "string"}]
    assert canon_a["propertyOrdering"] == ["beta", "alpha"]
    assert canon_a["properties"]["required"] == {
        "description": "is required flag",
        "type": "boolean",
    }

    # Verify byte-identical wire serialization on AI Studio, Vertex, and OpenAI-compat!
    tool_a = AgentTool(
        name="probe", description="d", parameters=schema_order_a, execute=MagicMock()
    )
    tool_b = AgentTool(
        name="probe", description="d", parameters=schema_order_b, execute=MagicMock()
    )

    for provider, client in (
        ("google", GoogleClient()),
        ("google-vertex", GoogleClient(vertex=True)),
        ("openrouter", OpenAICompatClient("https://openrouter.ai/api/v1")),
    ):
        model = _compat_spec(
            provider, "google/gemini-4-neon" if provider == "openrouter" else "gemini-4-neon"
        )
        body_a = client._build_body(
            ChatRequest(model=model, messages=[Message.user("hi")], tools=[tool_a])
        )
        body_b = client._build_body(
            ChatRequest(model=model, messages=[Message.user("hi")], tools=[tool_b])
        )
        assert json.dumps(body_a["tools"], sort_keys=False) == json.dumps(
            body_b["tools"], sort_keys=False
        )


def test_canonicalize_tool_schema_preserves_literal_values_and_validation_equivalence() -> None:
    """R3: Sorting object keys must NEVER mutate literal JSON data under
    ``enum``, ``const``, ``default``, ``examples``, or extension keywords, while
    still deduplicating schema-level ``required`` across all schema keywords."""
    literal_obj = {"required": ["a", "a"], "z": 1, "a": 2}

    enum_schema = {"enum": [copy.deepcopy(literal_obj)]}
    const_schema = {"const": copy.deepcopy(literal_obj)}
    rich_schema = {
        "type": "object",
        "required": ["x", "x", "enum"],
        "default": copy.deepcopy(literal_obj),
        "examples": [copy.deepcopy(literal_obj)],
        "x-ext": copy.deepcopy(literal_obj),
        "properties": {
            "x": {
                "type": "object",
                "required": ["k", "k"],
                "enum": [copy.deepcopy(literal_obj)],
            },
            # A property literally named "enum" is still a schema dict!
            "enum": {
                "type": "object",
                "required": ["p", "p"],
                "const": copy.deepcopy(literal_obj),
            },
            "arr_single": {
                "type": "array",
                "items": {"type": "object", "required": ["i", "i"]},
            },
            "arr_tuple": {
                "type": "array",
                "items": [{"type": "object", "required": ["t", "t"]}],
                "prefixItems": [{"type": "object", "required": ["pf", "pf"]}],
            },
            "union": {
                "anyOf": [
                    {"type": "object", "required": ["u", "u"]},
                    {"const": copy.deepcopy(literal_obj)},
                ]
            },
        },
        "$defs": {
            "T": {
                "type": "object",
                "required": ["d", "d"],
                "additionalProperties": False,
            }
        },
    }

    canon_enum = _canonicalize_tool_schema(enum_schema)
    canon_const = _canonicalize_tool_schema(const_schema)
    canon_rich = _canonicalize_tool_schema(rich_schema)

    # Literal ``required: ["a", "a"]`` preserved verbatim everywhere (never deduplicated).
    expected_literal = {"a": 2, "required": ["a", "a"], "z": 1}
    assert canon_enum == {"enum": [expected_literal]}
    assert list(canon_enum["enum"][0].keys()) == ["a", "required", "z"]
    assert canon_const == {"const": expected_literal}
    assert canon_rich["default"] == expected_literal
    assert canon_rich["examples"] == [expected_literal]
    assert canon_rich["x-ext"] == expected_literal
    assert canon_rich["properties"]["x"]["enum"] == [expected_literal]
    assert canon_rich["properties"]["enum"]["const"] == expected_literal
    assert canon_rich["properties"]["union"]["anyOf"][1]["const"] == expected_literal

    # Real Draft202012Validator equivalence on enum and const!
    for orig, canon in ((enum_schema, canon_enum), (const_schema, canon_const)):
        orig_v = Draft202012Validator(orig)
        canon_v = Draft202012Validator(canon)
        for sample in (
            {"required": ["a", "a"], "z": 1, "a": 2},
            {"required": ["a"], "z": 1, "a": 2},
            {"required": ["a", "a"]},
        ):
            assert canon_v.is_valid(sample) is orig_v.is_valid(sample)
        assert canon_v.is_valid({"required": ["a", "a"], "z": 1, "a": 2}) is True
        assert canon_v.is_valid({"required": ["a"], "z": 1, "a": 2}) is False

    # Schema-level ``required`` still deduplicates preserving order across all schema keywords.
    assert canon_rich["required"] == ["x", "enum"]
    assert canon_rich["properties"]["x"]["required"] == ["k"]
    assert canon_rich["properties"]["enum"]["required"] == ["p"]
    assert canon_rich["properties"]["arr_single"]["items"]["required"] == ["i"]
    assert canon_rich["properties"]["arr_tuple"]["items"][0]["required"] == ["t"]
    assert canon_rich["properties"]["arr_tuple"]["prefixItems"][0]["required"] == ["pf"]
    assert canon_rich["properties"]["union"]["anyOf"][0]["required"] == ["u"]
    assert canon_rich["$defs"]["T"]["required"] == ["d"]
    assert canon_rich["$defs"]["T"]["additionalProperties"] is False


# ---------------------------------------------------------------------------
# Part 5: Native Google / Vertex cache-miss diagnostics (all 5 fixes)
# ---------------------------------------------------------------------------


def test_google_diagnosis_prefix_order_and_thinking_and_response_format() -> None:
    base_body: dict[str, Any] = {
        "generationConfig": {
            "maxOutputTokens": 4096,
            "thinkingConfig": {"thinkingLevel": "low"},
            "responseMimeType": "text/plain",
        },
        "tools": [{"function_declarations": [{"name": "a"}]}],
        "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        "systemInstruction": {"parts": [{"text": "sys"}]},
        "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
    }
    prev = _google_prefix_snapshot(base_body, model_id="gemini-4-neon")._replace(
        prompt_tokens=30_000
    )

    # maxOutputTokens alone is NOT part of the prompt prefix.
    same_prefix = copy.deepcopy(base_body)
    same_prefix["generationConfig"]["maxOutputTokens"] = 8192
    assert _google_cache_diagnosis(
        prev, _google_prefix_snapshot(same_prefix, model_id="gemini-4-neon"), 30_000
    ) == ("unchanged", 0)

    # 1. thinkingConfig precedes responseMimeType and tools.
    changed_thinking_and_tools = copy.deepcopy(base_body)
    changed_thinking_and_tools["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "high"}
    changed_thinking_and_tools["generationConfig"]["responseMimeType"] = "application/json"
    changed_thinking_and_tools["tools"] = [{"function_declarations": [{"name": "b"}]}]
    assert _google_cache_diagnosis(
        prev, _google_prefix_snapshot(changed_thinking_and_tools, model_id="gemini-4-neon"), 0
    ) == ("thinking_config_changed", 30_000)

    # 2. responseMimeType precedes tools.
    changed_fmt_and_tools = copy.deepcopy(base_body)
    changed_fmt_and_tools["generationConfig"]["responseMimeType"] = "application/json"
    changed_fmt_and_tools["tools"] = [{"function_declarations": [{"name": "b"}]}]
    assert _google_cache_diagnosis(
        prev, _google_prefix_snapshot(changed_fmt_and_tools, model_id="gemini-4-neon"), 0
    ) == ("response_format_changed", 30_000)

    # 3. tools precedes systemInstruction (Google's actual serialization order!).
    changed_tools_and_system = copy.deepcopy(base_body)
    changed_tools_and_system["tools"] = [{"function_declarations": [{"name": "b"}]}]
    changed_tools_and_system["systemInstruction"] = {"parts": [{"text": "new sys"}]}
    assert _google_cache_diagnosis(
        prev, _google_prefix_snapshot(changed_tools_and_system, model_id="gemini-4-neon"), 0
    ) == ("tools_changed", 30_000)

    # 4. toolConfig precedes systemInstruction.
    changed_toolcfg_and_system = copy.deepcopy(base_body)
    changed_toolcfg_and_system["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
    changed_toolcfg_and_system["systemInstruction"] = {"parts": [{"text": "new sys"}]}
    assert _google_cache_diagnosis(
        prev, _google_prefix_snapshot(changed_toolcfg_and_system, model_id="gemini-4-neon"), 0
    ) == ("tool_config_changed", 30_000)

    # 5. systemInstruction precedes contents.
    changed_sys_and_msgs = copy.deepcopy(base_body)
    changed_sys_and_msgs["systemInstruction"] = {"parts": [{"text": "new sys"}]}
    changed_sys_and_msgs["contents"] = [{"role": "user", "parts": [{"text": "mutated"}]}]
    assert _google_cache_diagnosis(
        prev, _google_prefix_snapshot(changed_sys_and_msgs, model_id="gemini-4-neon"), 0
    ) == ("system_changed", 30_000)


def test_google_digest_detects_wire_json_key_order_drift() -> None:
    assert _google_digest({"a": 1, "b": 2}) != _google_digest({"b": 2, "a": 1})
    body1 = {
        "systemInstruction": {"role": "user", "parts": [{"text": "s"}]},
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
    }
    body2 = {
        "systemInstruction": {"parts": [{"text": "s"}], "role": "user"},
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
    }
    snap1 = _google_prefix_snapshot(body1)._replace(prompt_tokens=20_000)
    snap2 = _google_prefix_snapshot(body2)
    assert _google_cache_diagnosis(snap1, snap2, 0) == ("system_changed", 20_000)


@pytest.mark.asyncio
async def test_google_snapshot_records_accepted_body_after_thinking_level_retry() -> None:
    """Turn 1 retries without a refused thinkingConfig; Turn 2 (which skips it)
    must diagnose ``unchanged`` rather than false ``thinking_config_changed``."""
    attempts: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        attempts.append(body)
        if "thinkingConfig" in body.get("generationConfig", {}):
            return httpx.Response(
                400,
                json={"error": {"message": "Thinking level is unsupported for this model."}},
            )
        cached = 0 if len(attempts) == 2 else 30_000
        return httpx.Response(200, content=_sse_google(prompt=30_000, cached=cached))

    spec = ModelSpec(
        provider="google",
        model_id="gemini-4-neon",
        reasoning_efforts=("minimal", "low", "high"),
        reasoning_effort="minimal",
    )
    req1 = ChatRequest(
        model=spec,
        system_blocks=["stable"],
        messages=[Message.user("turn 1")],
        cache_diagnostics=True,
        cache_diagnostics_chain="retry-chain",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        events1 = [e async for e in GoogleClient(http_client=http).stream(req1, "k")]
        end1 = next(e for e in events1 if isinstance(e, StreamEndEvent))
        assert end1.cache_miss_type == "baseline"

        req2 = req1.model_copy(update={"messages": [*req1.messages, Message.user("turn 2")]})
        events2 = [e async for e in GoogleClient(http_client=http).stream(req2, "k")]
        end2 = next(e for e in events2 if isinstance(e, StreamEndEvent))
        assert end2.cache_miss_type == "unchanged"
        assert end2.cache_missed_tokens == 0
    # Attempt 1 had thinkingConfig (400), attempt 2 retried without it (200),
    # attempt 3 remembered refusal and omitted it from the start (200).
    assert len(attempts) == 3
    assert "thinkingConfig" in attempts[0]["generationConfig"]
    assert "thinkingConfig" not in attempts[1]["generationConfig"]
    assert "thinkingConfig" not in attempts[2]["generationConfig"]


@pytest.mark.asyncio
async def test_vertex_cache_chain_is_scoped_by_project_and_location() -> None:
    """Switching Vertex location or project under the same OAuth account starts
    a fresh ``baseline`` instead of falsely logging ``evicted_or_rerouted``."""
    assert (
        _google_route_key(
            "https://user:secret@us-central1-aiplatform.googleapis.com/v1/projects/p1/"
            "locations/us-central1/publishers/google/models/gemini-4-neon:streamGenerateContent"
            "?alt=sse&key=SECRET"
        )
        == "https://us-central1-aiplatform.googleapis.com/v1/projects/p1/"
        "locations/us-central1/publishers/google/models/gemini-4-neon"
    )

    def oauth(project: str, location: str) -> OAuthAccess:
        return OAuthAccess(
            access_token="ya29.synthetic",
            credential_id=1,
            account_id="acct-same",
            kind="oauth",
            raw={"project_id": project, "location": location, "auth_mode": "oauth"},
        )

    transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, content=_sse_google(prompt=30_000, cached=0))
    )
    request = ChatRequest(
        model=ModelSpec(provider="google-vertex", model_id="gemini-4-neon"),
        system_blocks=["stable"],
        messages=[Message.user("hi")],
        cache_diagnostics=True,
        cache_diagnostics_chain="vertex-route-chain",
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = GoogleClient(vertex=True, http_client=http)

        async def run(access: OAuthAccess) -> str | None:
            events = [e async for e in client.stream(request, None, oauth_access=access)]
            return next(e for e in events if isinstance(e, StreamEndEvent)).cache_miss_type

        assert await run(oauth("proj-a", "global")) == "baseline"
        # Same project + location: genuine miss -> evicted_or_rerouted.
        assert await run(oauth("proj-a", "global")) == "evicted_or_rerouted"
        # Different location -> fresh baseline!
        assert await run(oauth("proj-a", "us-central1")) == "baseline"
        # Different project -> fresh baseline!
        assert await run(oauth("proj-b", "us-central1")) == "baseline"


@pytest.mark.parametrize(
    ("model_id", "vertex", "expected"),
    [
        ("gemini-3-flash-preview", True, 6144),
        ("gemini-3-flash-preview-cyber", True, 6144),
        ("gemini-3.0-flash-preview", True, 6144),
        ("gemini-3.1-pro-preview", True, 6144),
        ("gemini-3.1-pro-preview-cyber", True, 6144),
        ("gemini-3.7-flash", True, 6144),
        ("gemini-3.8-flash", True, 6144),
        ("gemini-3.8-flash-cyber", True, 6144),
        ("publishers/google/models/gemini-3.8-flash@001", True, 6144),
        # AI Studio uses 4096 for Gemini 3.
        ("gemini-3.8-flash", False, 4096),
        ("gemini-3.1-pro-preview", False, 4096),
        # Gemini 2.x uses 2048 on both AI Studio and Vertex.
        ("gemini-2.5-pro", False, 2048),
        ("gemini-2.5-pro", True, 2048),
        ("gemini-2.0-flash", False, 2048),
        # Gemini 4+ uses 4096 on both AI Studio and Vertex.
        ("gemini-4-neon", False, 4096),
        ("gemini-4-neon", True, 4096),
        # Unknown/empty defaults to 4096.
        ("", False, 4096),
    ],
)
def test_google_implicit_cache_min_tokens(model_id: str, vertex: bool, expected: int) -> None:
    assert _google_implicit_cache_min_tokens(model_id, vertex=vertex) == expected


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("gemini-4-neon", 2050),
        ("google/gemini-4-hydrogen:nitro", 2050),
        ("gemini-5-pro", 2050),
        ("gemini-3.8-flash", 2049),
        ("gemini-2.5-pro", 2049),
        ("", 2049),
    ],
)
def test_google_cache_block_tail_tokens(model_id: str, expected: int) -> None:
    assert _google_cache_block_tail_tokens(model_id) == expected


def test_google_diagnosis_model_specific_thresholds_and_backcompat() -> None:
    body = {"systemInstruction": {"parts": [{"text": "s"}]}, "contents": [{"role": "user"}]}

    # Vertex gemini-3.8-flash: min=6144, tail=2049.
    v38 = _google_prefix_snapshot(body, model_id="gemini-3.8-flash", vertex=True)
    assert _google_cache_diagnosis(v38._replace(prompt_tokens=6143), v38, 0) == ("unchanged", 0)
    assert _google_cache_diagnosis(v38._replace(prompt_tokens=6144), v38, 0) == (
        "evicted_or_rerouted",
        6144,
    )
    assert _google_cache_diagnosis(v38._replace(prompt_tokens=10_000), v38, 10_000 - 2049) == (
        "unchanged_block_tail",
        2049,
    )
    assert _google_cache_diagnosis(v38._replace(prompt_tokens=10_000), v38, 10_000 - 2050) == (
        "partial_eviction",
        2050,
    )

    # Gemini 2.5 Pro: min=2048.
    g25 = _google_prefix_snapshot(body, model_id="gemini-2.5-pro", vertex=False)
    assert _google_cache_diagnosis(g25._replace(prompt_tokens=2047), g25, 0) == ("unchanged", 0)
    assert _google_cache_diagnosis(g25._replace(prompt_tokens=2048), g25, 0) == (
        "evicted_or_rerouted",
        2048,
    )

    # Gemini 4 Neon: tail=2050.
    g4 = _google_prefix_snapshot(body, model_id="gemini-4-neon", vertex=False)
    assert _google_cache_diagnosis(g4._replace(prompt_tokens=10_000), g4, 10_000 - 2050) == (
        "unchanged_block_tail",
        2050,
    )
    assert _google_cache_diagnosis(g4._replace(prompt_tokens=10_000), g4, 10_000 - 2051) == (
        "partial_eviction",
        2051,
    )

    # Backwards-compatible 3-arg call with default snapshot (model_id="", vertex=False).
    legacy = _google_prefix_snapshot(body)
    assert _google_cache_diagnosis(legacy._replace(prompt_tokens=4095), legacy, 0) == (
        "unchanged",
        0,
    )
    assert _google_cache_diagnosis(legacy._replace(prompt_tokens=4096), legacy, 0) == (
        "evicted_or_rerouted",
        4096,
    )
    assert _google_cache_diagnosis(
        legacy._replace(prompt_tokens=10_000), legacy, 10_000 - 2049
    ) == (
        "unchanged_block_tail",
        2049,
    )
    assert _google_cache_diagnosis(
        legacy._replace(prompt_tokens=10_000), legacy, 10_000 - 2050
    ) == (
        "partial_eviction",
        2050,
    )


# ---------------------------------------------------------------------------
# Part 6 (v2): Warm-prefix fork toolConfig/tool_choice, durable SSD & 95%-off
# pruning calibration, and Google / Vertex account affinity
# ---------------------------------------------------------------------------


def _sample_tools() -> list[AgentTool]:
    return [
        AgentTool(
            name="bash",
            description="run shell",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            execute=MagicMock(),
        ),
        AgentTool(
            name="read",
            description="read file",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            execute=MagicMock(),
        ),
    ]


def test_google_client_warm_fork_none_matches_auto_and_empty_tools_omits_both() -> None:
    """``GoogleClient._build_body`` preserves ``AUTO`` for ``tool_choice="none"``
    with non-empty tools, keeps ``ANY`` for ``required``, and omits both keys
    when ``tools=[]``."""
    client = GoogleClient(vertex=True, base_url=clients.VERTEX_API_URL)
    base_kwargs: dict[str, Any] = {
        "model": ModelSpec(provider="google-vertex", model_id="gemini-4-neon"),
        "system_blocks": ["stable system prompt"],
        "messages": [Message.user("inspect")],
    }
    auto_body = client._build_body(
        ChatRequest(**base_kwargs, tools=_sample_tools(), tool_choice="auto")
    )
    none_body = client._build_body(
        ChatRequest(**base_kwargs, tools=_sample_tools(), tool_choice="none")
    )
    req_body = client._build_body(
        ChatRequest(**base_kwargs, tools=_sample_tools(), tool_choice="required")
    )
    empty_body = client._build_body(ChatRequest(**base_kwargs, tools=[], tool_choice="none"))

    assert none_body["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"
    assert none_body["tools"] == auto_body["tools"]
    assert none_body["toolConfig"] == auto_body["toolConfig"]
    assert none_body == auto_body
    assert req_body["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"
    assert "tools" not in empty_body
    assert "toolConfig" not in empty_body


@pytest.mark.parametrize(
    ("provider", "base_url", "model_id", "expected_none_choice"),
    [
        ("openrouter", "https://openrouter.ai/api/v1", "google/gemini-4-neon", "auto"),
        ("radient", "https://api.radienthq.com/v1", "gemini-4-carbon:thinking", "auto"),
        ("custom-gw", "https://gw.example/v1", "gemini-2.5-pro", "auto"),
        ("openrouter", "https://openrouter.ai/api/v1", "openai/gpt-5", "none"),
        ("openrouter", "https://openrouter.ai/api/v1", "google/gemma-3-27b-it", "none"),
        ("openrouter", "https://openrouter.ai/api/v1", "openrouter/auto", "none"),
    ],
)
def test_openai_compat_tool_choice_none_maps_to_auto_only_for_gemini(
    provider: str, base_url: str, model_id: str, expected_none_choice: str
) -> None:
    client = OpenAICompatClient(base_url)
    with_tools = client._build_body(
        ChatRequest(
            model=_compat_spec(provider, model_id),
            messages=[Message.user("check")],
            tools=_sample_tools(),
            tool_choice="none",
        )
    )
    assert with_tools["tool_choice"] == expected_none_choice
    assert len(with_tools["tools"]) == 2

    empty_tools = client._build_body(
        ChatRequest(
            model=_compat_spec(provider, model_id),
            messages=[Message.user("check")],
            tools=[],
            tool_choice="none",
        )
    )
    assert "tools" not in empty_tools
    assert "tool_choice" not in empty_tools


@pytest.mark.parametrize(
    ("model", "expected_idle_ms", "expected_ceilings"),
    [
        (
            ModelSpec(provider="google-vertex", model_id="gemini-4-neon"),
            24 * 3_600_000,
            (24, 512_000),
        ),
        (
            ModelSpec(
                provider="google-vertex", model_id="publishers/google/models/gemini-4-neon@001"
            ),
            24 * 3_600_000,
            (24, 512_000),
        ),
        (
            ModelSpec(provider="google", model_id="gemini-4-neon"),
            12 * 3_600_000,
            (24, 512_000),
        ),
        (
            ModelSpec(provider="openrouter", model_id="google/gemini-4-carbon:thinking"),
            12 * 3_600_000,
            (24, 512_000),
        ),
        (
            ModelSpec(provider="google-oauth", model_id="gemini-4-hydrogen"),
            12 * 3_600_000,
            (24, 512_000),
        ),
        (
            ModelSpec(provider="google-vertex", model_id="gemini-3.8-flash"),
            5_400_000,
            (STALE_FLUSH_MAX_FRAMES, 128_000),
        ),
        (
            ModelSpec(provider="google", model_id="gemini-2.5-pro"),
            5_400_000,
            (STALE_FLUSH_MAX_FRAMES, 128_000),
        ),
        (
            ModelSpec(provider="anthropic", model_id="claude-opus-4-6"),
            5_400_000,
            (STALE_FLUSH_MAX_FRAMES, 128_000),
        ),
        (
            ModelSpec(provider="openai", model_id="gpt-5"),
            5_400_000,
            (STALE_FLUSH_MAX_FRAMES, 128_000),
        ),
        (None, 5_400_000, (STALE_FLUSH_MAX_FRAMES, 128_000)),
    ],
)
def test_gemini_4_idle_flush_and_stale_ceilings_helpers(
    model: ModelSpec | None,
    expected_idle_ms: int,
    expected_ceilings: tuple[int, int],
) -> None:
    from local_operator.compaction import api as compaction_api
    from local_operator.compaction import pruning

    assert compaction_api.GEMINI_4_DURABLE_IDLE_FLUSH_MS == 12 * 3_600_000
    assert compaction_api.GEMINI_4_VERTEX_DURABLE_IDLE_FLUSH_MS == 24 * 3_600_000
    assert compaction_api.GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES == 512_000
    assert compaction_api.GEMINI_4_STALE_FLUSH_MAX_FRAMES == 24
    assert pruning.idle_flush_ms_for_model(model) == expected_idle_ms
    assert compaction_api.idle_flush_ms_for_model(model) == expected_idle_ms
    assert pruning.stale_flush_ceilings_for_model(model) == expected_ceilings
    assert compaction_api.stale_flush_ceilings_for_model(model) == expected_ceilings


def test_stale_flush_due_gemini_4_ceilings_and_hard_caps() -> None:
    import base64

    from local_operator.compaction.pruning import (
        GEMINI_4_STALE_FLUSH_MAX_FRAMES,
        GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        STALE_FLUSH_MAX_REQUEST_IMAGES,
        STALE_FLUSH_WIRE_TRIGGER_SHARE,
        stale_flush_due,
    )
    from local_operator.harness.types import ImageContent

    def superseded_read(path: str, size_bytes: int) -> list[Message]:
        old = Message(
            role="tool",
            tool_call_id=f"old-{path}",
            tool_name="read",
            content=[TextContent(text="x" * size_bytes)],
            provider_payload={"details": {"path": path}},
        )
        new = Message(
            role="tool",
            tool_call_id=f"new-{path}",
            tool_name="read",
            content=[TextContent(text="fresh")],
            provider_payload={"details": {"path": path}},
        )
        return [old, new]

    # 150 KB stale text: crosses default 128 KB ceiling, stays under Gemini 4's 512 KB.
    mid_text = superseded_read("/repo/big.py", 150_000)
    assert stale_flush_due(mid_text, context_window=1_000_000) is True
    assert (
        stale_flush_due(
            mid_text,
            context_window=1_000_000,
            max_frames=GEMINI_4_STALE_FLUSH_MAX_FRAMES,
            max_text_bytes=GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        )
        is False
    )

    # 520 KB stale text: crosses Gemini 4's 512 KB ceiling.
    over_text = superseded_read("/repo/huge.py", 520_000)
    assert (
        stale_flush_due(
            over_text,
            context_window=1_000_000,
            max_frames=GEMINI_4_STALE_FLUSH_MAX_FRAMES,
            max_text_bytes=GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        )
        is True
    )

    # 12 stale frames (14 total with keep_recent_frames=2): crosses a tighter
    # explicit max_frames=8 override, stays under Gemini 4's 24 ceiling.
    tiny_png = base64.b64encode(b"png-bytes").decode()

    def frame(idx: int) -> Message:
        return Message(
            role="tool",
            tool_call_id=f"f-{idx}",
            tool_name="browser",
            content=[ImageContent(data=tiny_png, mime_type="image/png")],
            provider_payload={"details": {"path": f"/shot-{idx}.png", "mime_type": "image/png"}},
        )

    frames_14 = [frame(i) for i in range(14)]
    assert stale_flush_due(frames_14, context_window=1_000_000, max_frames=8) is True
    assert (
        stale_flush_due(
            frames_14,
            context_window=1_000_000,
            max_frames=GEMINI_4_STALE_FLUSH_MAX_FRAMES,
            max_text_bytes=GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        )
        is False
    )

    # Default ceiling boundary: STALE_FLUSH_MAX_FRAMES - 1 stale stays resident;
    # STALE_FLUSH_MAX_FRAMES stale triggers the batch flush.
    below_default = [
        frame(i) for i in range(STALE_FLUSH_MAX_FRAMES - 1 + SESSION_KEEP_RECENT_FRAMES)
    ]
    at_default = [frame(i) for i in range(STALE_FLUSH_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES)]
    assert stale_flush_due(below_default, context_window=1_000_000) is False
    assert stale_flush_due(at_default, context_window=1_000_000) is True

    # Gemini 4 ceiling boundary: 23 stale stays resident; 24 stale triggers flush.
    below_g4 = [
        frame(i) for i in range(GEMINI_4_STALE_FLUSH_MAX_FRAMES - 1 + SESSION_KEEP_RECENT_FRAMES)
    ]
    at_g4 = [frame(i) for i in range(GEMINI_4_STALE_FLUSH_MAX_FRAMES + SESSION_KEEP_RECENT_FRAMES)]
    assert (
        stale_flush_due(
            below_g4,
            context_window=1_000_000,
            max_frames=GEMINI_4_STALE_FLUSH_MAX_FRAMES,
            max_text_bytes=GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        )
        is False
    )
    assert (
        stale_flush_due(
            at_g4,
            context_window=1_000_000,
            max_frames=GEMINI_4_STALE_FLUSH_MAX_FRAMES,
            max_text_bytes=GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        )
        is True
    )

    # Hard caps still hold even with generous max_frames / max_text_bytes:
    # (b) total images >= STALE_FLUSH_MAX_REQUEST_IMAGES (50) with >=1 stale frame.
    user_images = [
        Message(role="user", content=[ImageContent(data=tiny_png, mime_type="image/png")])
        for _ in range(STALE_FLUSH_MAX_REQUEST_IMAGES - 3)
    ]
    hard_cap_frames = user_images + [frame(i) for i in range(3)]  # 1 stale, 50 total
    assert (
        stale_flush_due(
            hard_cap_frames,
            context_window=1_000_000,
            max_frames=GEMINI_4_STALE_FLUSH_MAX_FRAMES,
            max_text_bytes=GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        )
        is True
    )

    # (c) wire_bytes_trigger share still triggers below the 512 KB text ceiling.
    assert (
        stale_flush_due(
            mid_text,
            context_window=1_000_000,
            wire_bytes_trigger=int(150_000 / STALE_FLUSH_WIRE_TRIGGER_SHARE) - 10_000,
            max_frames=GEMINI_4_STALE_FLUSH_MAX_FRAMES,
            max_text_bytes=GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        )
        is True
    )
    assert (
        stale_flush_due(
            mid_text,
            context_window=1_000_000,
            wire_bytes_trigger=int(150_000 / STALE_FLUSH_WIRE_TRIGGER_SHARE) + 10_000,
            max_frames=GEMINI_4_STALE_FLUSH_MAX_FRAMES,
            max_text_bytes=GEMINI_4_STALE_FLUSH_MAX_TEXT_BYTES,
        )
        is False
    )


@pytest.mark.asyncio
async def test_session_sweeps_respect_gemini_4_idle_and_stale_ceilings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from local_operator.compaction import api as compaction_api
    from local_operator.session.session import Session

    now_ms = 1_800_000_000_000
    monkeypatch.setattr("local_operator.session.session.time.time", lambda: now_ms / 1000.0)

    def make_history(stale_bytes: int) -> list[Message]:
        old = Message(
            id="old-read",
            role="tool",
            tool_call_id="c1",
            tool_name="read",
            content=[TextContent(text="a" * stale_bytes)],
            provider_payload={"details": {"path": "/repo/x.py"}},
        )
        # Large warm suffix so non-flush active sweep skips ``old``.
        mid = Message(id="mid", role="assistant", content=[TextContent(text="filler " * 20_000)])
        new = Message(
            id="new-read",
            role="tool",
            tool_call_id="c2",
            tool_name="read",
            content=[TextContent(text="fresh")],
            provider_payload={"details": {"path": "/repo/x.py"}},
        )
        return [old, mid, new]

    class _SweepHost:
        def __init__(self, model: ModelSpec, last_ms: int) -> None:
            self.effective_model = model
            self._last_provider_request_ms = last_ms
            self._stream_fn = types.SimpleNamespace(_saver_chain=None)
            self._compaction_settings = compaction_api.CompactionSettings()
            self._did_before_run_sweep = False
            self._history: list[Message] = []

        def _wire_trigger_bytes(self, api: Any, settings: Any) -> int:
            return 0

        async def _journal_prunes(self, history: Any, before: Any) -> None:
            return None

        def _demote_cold_mcp_tools(self) -> bool:
            return False

        def _render_for_compaction(self) -> list[Message]:
            return self._history

        _saver_frontier = Session._saver_frontier
        _elided_only_read_text_anchor_indices = Session._elided_only_read_text_anchor_indices
        _sweep_stale_outputs = Session._sweep_stale_outputs
        _sweep_before_run = Session._sweep_before_run

    vertex_g4 = ModelSpec(
        provider="google-vertex", model_id="gemini-4-neon", context_window=1_000_000
    )
    studio_g4 = ModelSpec(provider="google", model_id="gemini-4-neon", context_window=1_000_000)
    anthropic = ModelSpec(provider="anthropic", model_id="claude-opus-4-6", context_window=200_000)

    # 1. Idle flush: 5.5h idle does NOT flush Vertex Gemini 4; 24h+1s DOES.
    h_vertex_5h = make_history(2_000)
    host = _SweepHost(vertex_g4, now_ms - int(5.5 * 3_600_000))
    host._history = h_vertex_5h
    await host._sweep_before_run()
    assert not (h_vertex_5h[0].provider_payload or {}).get("pruned")

    h_vertex_25h = make_history(2_000)
    host = _SweepHost(vertex_g4, now_ms - (24 * 3_600_000 + 1_000))
    host._history = h_vertex_25h
    await host._sweep_before_run()
    assert (h_vertex_25h[0].provider_payload or {}).get("pruned") is True

    # 2. AI Studio Gemini 4: 6h idle does NOT flush; 12h+1s DOES.
    h_studio_6h = make_history(2_000)
    host = _SweepHost(studio_g4, now_ms - 6 * 3_600_000)
    host._history = h_studio_6h
    await host._sweep_before_run()
    assert not (h_studio_6h[0].provider_payload or {}).get("pruned")

    h_studio_13h = make_history(2_000)
    host = _SweepHost(studio_g4, now_ms - (12 * 3_600_000 + 1_000))
    host._history = h_studio_13h
    await host._sweep_before_run()
    assert (h_studio_13h[0].provider_payload or {}).get("pruned") is True

    # 3. Anthropic: 5.5h idle (> 90m) STILL flushes as before.
    h_anth_5h = make_history(2_000)
    host = _SweepHost(anthropic, now_ms - int(5.5 * 3_600_000))
    host._history = h_anth_5h
    await host._sweep_before_run()
    assert (h_anth_5h[0].provider_payload or {}).get("pruned") is True

    # 4. Mid-run stale batch flush: 150 KB stale text does NOT flush Gemini 4,
    #    520 KB DOES flush Gemini 4, and 150 KB STILL flushes Anthropic.
    h_g4_150k = make_history(150_000)
    host = _SweepHost(vertex_g4, now_ms - 10_000)
    flushed = await host._sweep_stale_outputs(
        compaction_api, host._compaction_settings, h_g4_150k, only_if_due=True
    )
    assert flushed is False
    assert not (h_g4_150k[0].provider_payload or {}).get("pruned")

    h_g4_520k = make_history(520_000)
    host = _SweepHost(vertex_g4, now_ms - 10_000)
    flushed = await host._sweep_stale_outputs(
        compaction_api, host._compaction_settings, h_g4_520k, only_if_due=True
    )
    assert flushed is True
    assert (h_g4_520k[0].provider_payload or {}).get("pruned") is True

    h_anth_150k = make_history(150_000)
    host = _SweepHost(anthropic, now_ms - 10_000)
    flushed = await host._sweep_stale_outputs(
        compaction_api, host._compaction_settings, h_anth_150k, only_if_due=True
    )
    assert flushed is True
    assert (h_anth_150k[0].provider_payload or {}).get("pruned") is True

    # 5. Duck-typed legacy hook (3 positional args only, no idle_flush_ms/max_* kwargs)
    #    and stub host lacking effective_model keep working without TypeError/AttributeError.
    legacy_calls: list[int] = []

    def legacy_prune(messages: list[Message], now: int, last: int) -> tuple[list[Message], bool]:
        legacy_calls.append(len(messages))
        return messages, False

    class _BareHost:
        _last_provider_request_ms = now_ms - 1_000
        _stream_fn = types.SimpleNamespace(_saver_chain=None)

        async def _journal_prunes(self, history: Any, before: Any) -> None:
            return None

        _saver_frontier = Session._saver_frontier
        _elided_only_read_text_anchor_indices = Session._elided_only_read_text_anchor_indices
        _sweep_stale_outputs = Session._sweep_stale_outputs

    legacy_api = types.SimpleNamespace(prune_tool_outputs=legacy_prune)
    await _BareHost()._sweep_stale_outputs(legacy_api, None, make_history(1_000))
    assert legacy_calls == [3]


@pytest.mark.asyncio
async def test_run_compaction_pass_uses_gemini_4_idle_flush_window() -> None:
    from local_operator.compaction.pass_ import run_compaction_pass
    from local_operator.compaction.thresholds import CompactionSettings

    now_ms = 1_800_000_000_000
    five_half_hours_ago = now_ms - int(5.5 * 3_600_000)

    def make_msgs() -> list[Message]:
        old = Message(
            role="tool",
            tool_call_id="c1",
            tool_name="read",
            content=[TextContent(text="content " * 400)],
            provider_payload={"details": {"path": "/repo/a.py"}},
        )
        mid = Message.assistant("filler " * 20_000)
        new = Message(
            role="tool",
            tool_call_id="c2",
            tool_name="read",
            content=[TextContent(text="fresh")],
            provider_payload={"details": {"path": "/repo/a.py"}},
        )
        return [Message.user("go"), old, mid, new]

    settings = CompactionSettings(enabled=True, threshold_tokens=400_000)
    g4_result = await run_compaction_pass(
        make_msgs(),
        settings=settings,
        model=ModelSpec(
            provider="google-vertex", model_id="gemini-4-neon", context_window=1_000_000
        ),
        summarize=None,
        now_ms=now_ms,
        last_activity_ms=five_half_hours_ago,
    )
    assert g4_result.pruned is False

    anth_result = await run_compaction_pass(
        make_msgs(),
        settings=settings,
        model=ModelSpec(provider="anthropic", model_id="claude-opus-4-6", context_window=200_000),
        summarize=None,
        now_ms=now_ms,
        last_activity_ms=five_half_hours_ago,
    )
    assert anth_result.pruned is True


def _vertex_api_key_mode(base_url: str) -> str:
    route = (base_url.rstrip("/"), "api_key", "", "")
    digest = hashlib.sha256(json.dumps(route, separators=(",", ":")).encode()).hexdigest()[:16]
    return f"google-vertex:content:{digest}"


@pytest.mark.parametrize(
    ("vertex", "base_url", "provider", "model_id", "expected_mode", "expected_ttl"),
    [
        (
            True,
            clients.VERTEX_API_URL,
            "google-vertex",
            "gemini-4-neon",
            _vertex_api_key_mode(clients.VERTEX_API_URL),
            3_600_000,
        ),
        (
            True,
            "https://us-central1-aiplatform.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            _vertex_api_key_mode("https://us-central1-aiplatform.googleapis.com"),
            3_600_000,
        ),
        (
            True,
            "https://europe-west4-aiplatform.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            _vertex_api_key_mode("https://europe-west4-aiplatform.googleapis.com"),
            3_600_000,
        ),
        (
            True,
            "https://northamerica-northeast1-aiplatform.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            _vertex_api_key_mode("https://northamerica-northeast1-aiplatform.googleapis.com"),
            3_600_000,
        ),
        (
            True,
            "https://us-aiplatform.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            _vertex_api_key_mode("https://us-aiplatform.googleapis.com"),
            3_600_000,
        ),
        (
            True,
            "https://eu-aiplatform.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            _vertex_api_key_mode("https://eu-aiplatform.googleapis.com"),
            3_600_000,
        ),
        (
            True,
            "https://aiplatform.us.rep.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            _vertex_api_key_mode("https://aiplatform.us.rep.googleapis.com"),
            3_600_000,
        ),
        (
            True,
            "https://aiplatform.eu.rep.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            _vertex_api_key_mode("https://aiplatform.eu.rep.googleapis.com"),
            3_600_000,
        ),
        (
            True,
            clients.VERTEX_API_URL,
            "google-vertex",
            "gemini-3.8-flash",
            _vertex_api_key_mode(clients.VERTEX_API_URL),
            300_000,
        ),
        (
            True,
            clients.VERTEX_API_URL,
            "google-vertex",
            "gemini-2.5-pro",
            _vertex_api_key_mode(clients.VERTEX_API_URL),
            300_000,
        ),
        (False, clients.GOOGLE_API_URL, "google", "gemini-4-neon", "google:content", 3_600_000),
        (False, clients.GOOGLE_API_URL, "google", "gemini-2.5-pro", "google:content", 300_000),
        # Pre-2.5 models: fail closed (no implicit caching).
        (False, clients.GOOGLE_API_URL, "google", "gemini-2.0-flash", None, None),
        (True, clients.VERTEX_API_URL, "google-vertex", "gemini-1.5-pro", None, None),
        # Untrusted / non-HTTPS / spoofed / custom-port / path-bearing / malformed URLs:
        # fail closed without raising.
        (True, "https://proxy.example.com", "google-vertex", "gemini-4-neon", None, None),
        (False, "https://proxy.example.com", "google", "gemini-4-neon", None, None),
        (False, "http://generativelanguage.googleapis.com", "google", "gemini-4-neon", None, None),
        (True, "http://aiplatform.googleapis.com", "google-vertex", "gemini-4-neon", None, None),
        (
            True,
            "https://aiplatform.googleapis.com.evil.com",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            True,
            "https://aiplatform.googleapis.com:8443",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            True,
            "https://aiplatform.googleapis.com:bad",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            False,
            "https://generativelanguage.googleapis.com:bad",
            "google",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            True,
            "https://[::1",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            True,
            "https://aiplatform.googleapis.com/custom-proxy",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            True,
            "https://user:pass@aiplatform.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            True,
            "https://@aiplatform.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            False,
            "https://@generativelanguage.googleapis.com",
            "google",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            True,
            "https://made-up-aiplatform.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            True,
            "https://foo.aiplatform.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
        (
            True,
            "https://aiplatform.ca.rep.googleapis.com",
            "google-vertex",
            "gemini-4-neon",
            None,
            None,
        ),
    ],
)
def test_google_client_account_cache_endpoint_mode_and_wire_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    vertex: bool,
    base_url: str,
    provider: str,
    model_id: str,
    expected_mode: str | None,
    expected_ttl: int | None,
) -> None:
    from local_operator.providers import account_affinity as affinity

    req = ChatRequest(
        model=ModelSpec(provider=provider, model_id=model_id),
        messages=[Message.user("hello")],
    )
    client = GoogleClient(base_url=base_url, vertex=vertex)
    assert client.account_cache_endpoint_mode(req) == expected_mode

    affinity.clear_wire_hint()
    try:
        client._build_body(req)
        hint = affinity.wire_hint()
    finally:
        affinity.clear_wire_hint()

    if expected_mode is None:
        assert hint is None
        return

    assert hint is not None
    assert expected_ttl is not None
    assert hint.endpoint_mode == expected_mode
    assert hint.ttl_ms == expected_ttl
    assert hint.ttl_source == "bounded-heuristic"
    assert hint.compatibility == affinity.request_compatibility(req)

    # Verify the emitted hint passes AccountAffinityStore validation & disk round-trip.
    now_ms = 1_800_000_000_000
    monkeypatch.setattr(affinity.time, "time", lambda: now_ms / 1000.0)
    monkeypatch.setattr(affinity.time, "monotonic", lambda: 1000.0)
    store = affinity.AccountAffinityStore(tmp_path / "auth.db")
    assert store.record(
        session_id="synthetic-gemini-session",
        provider=provider,
        account_id=7,
        account_created_at=1234,
        model_id=model_id,
        hint=hint,
        sent_at_ms=now_ms,
        sent_monotonic=1000.0,
    )
    reloaded = affinity.AccountAffinityStore(tmp_path / "auth.db")
    receipt = reloaded.get(
        session_id="synthetic-gemini-session",
        provider=provider,
        model_id=model_id,
        compatibility=hint.compatibility,
    )
    assert receipt is not None
    assert receipt.account_id == 7
    assert receipt.endpoint_mode == expected_mode
    assert receipt.expires_at_ms == now_ms + expected_ttl
    assert receipt.ttl_source == "bounded-heuristic"


@pytest.mark.parametrize(
    ("provider", "model_id", "should_match"),
    [
        ("google-vertex", "gemini-4-neon", True),
        ("google", "gemini-4-neon", True),
        ("google-vertex-key", "gemini-4-neon", True),
        ("google-vertex-sa", "gemini-4-neon", True),
        ("anthropic", "claude-sonnet-5", True),
        ("anthropic-key", "claude-sonnet-5", True),
        ("openrouter", "google/gemini-4-neon", True),
        ("radient", "gemini-4-carbon:thinking", True),
        # Non-Gemini OpenAI-compatible and Ollama keep literal tool_choice="none".
        ("openai", "gpt-5", False),
        ("openrouter", "openai/gpt-5", False),
        ("openrouter", "google/gemma-3-27b-it", False),
        ("ollama", "gemini-4-neon", False),
    ],
)
def test_request_compatibility_normalizes_warm_fork_tool_choice_only_on_mapping_wires(
    provider: str, model_id: str, should_match: bool
) -> None:
    from local_operator.providers.account_affinity import request_compatibility

    base = ChatRequest(
        model=ModelSpec(provider=provider, model_id=model_id),
        system_blocks=["stable prompt"],
        messages=[Message.user("inspect")],
        tools=_sample_tools(),
        tool_choice="auto",
        prompt_cache_key="synthetic-compat",
    )
    fork = base.model_copy(update={"tool_choice": "none"})
    assert (request_compatibility(base) == request_compatibility(fork)) is should_match

    # Empty tools always keep literal tool_choice distinct from auto.
    empty_auto = base.model_copy(update={"tools": [], "tool_choice": "auto"})
    empty_none = base.model_copy(update={"tools": [], "tool_choice": "none"})
    assert request_compatibility(empty_auto) != request_compatibility(empty_none)
    assert request_compatibility(base) != request_compatibility(empty_none)


def _vertex_sse_text(text: str) -> bytes:
    events = [
        {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]},
        {
            "candidates": [{"finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 5},
        },
    ]
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()


@pytest.mark.asyncio
async def test_vertex_two_account_warm_fork_shares_affinity_and_bare_call_retry_is_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-account Vertex OAuth: main turn -> warm fork (aside & project_sync)
    -> main turn stay sticky on the SAME OAuth account; bare-call ``tools=[]``
    retry runs ``isolated=True`` and never displaces the main receipt."""
    from local_operator.providers import account_affinity as affinity
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.failover import stream_with_failover
    from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport

    now_ms = 1_800_000_000_000
    clock = {"wall": now_ms, "mono": 1000.0}
    monkeypatch.setattr(affinity.time, "time", lambda: clock["wall"] / 1000.0)
    monkeypatch.setattr(affinity.time, "monotonic", lambda: clock["mono"])

    store = AuthStore(db_path=tmp_path / "auth.db")
    rows = [
        store.upsert_credential(
            "google-vertex",
            {
                "type": "oauth",
                "access": f"synthetic-vertex-tok-{i}",
                "refresh": f"synthetic-vertex-ref-{i}",
                "expires": None,
                "email": f"vertex-{i}@example.invalid",
                "project_id": f"proj-shared-{i}",
                "location": "global",
            },
        )
        for i in range(2)
    ]
    # Initially row 0 ranks ahead (more headroom / sooner reset).
    remaining = [0.9, 0.2]

    def report(row: Any, provider: str) -> UsageReport:
        idx = next(i for i, item in enumerate(rows) if item.id == row.id)
        return UsageReport(
            provider,
            fetched_at=now_ms,
            limits=[
                UsageLimit(
                    id="vertex:shared",
                    label="shared",
                    window="7 day",
                    shared=True,
                    amount=UsageAmount(used_fraction=1.0 - remaining[idx]),
                    resets_at_ms=now_ms + 600_000,
                )
            ],
        )

    monkeypatch.setattr(store, "_cached_usage_report", report)

    attempts: list[tuple[str, str, dict[str, Any]]] = []

    def transport(wire: httpx.Request) -> httpx.Response:
        body = json.loads(wire.content)
        attempts.append((wire.headers.get("authorization", ""), str(wire.url), body))
        return httpx.Response(
            200,
            content=_vertex_sse_text("ok"),
            headers={"Content-Type": "text/event-stream"},
        )

    model = ModelSpec(provider="google-vertex", model_id="gemini-4-neon")
    tools = _sample_tools()
    main_req = ChatRequest(
        model=model,
        system_blocks=["stable system"],
        messages=[Message.user("turn 1")],
        tools=tools,
        tool_choice="auto",
        prompt_cache_key="vertex-warm-fork-session",
    )
    aside_req = main_req.model_copy(
        update={
            "purpose": "aside",
            "tool_choice": "none",
            "messages": [*main_req.messages, Message.user("aside question")],
        }
    )
    project_sync_req = main_req.model_copy(
        update={
            "purpose": "project_sync",
            "tool_choice": "none",
            "messages": [*main_req.messages, Message.user("sync check")],
        }
    )
    main_turn_2 = main_req.model_copy(
        update={"messages": [*main_req.messages, Message.assistant("ok"), Message.user("turn 2")]}
    )
    bare_call_retry = aside_req.model_copy(
        update={
            "tools": [],
            "isolated": True,
            "messages": [*aside_req.messages, Message.user("retry without tools")],
        }
    )

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            client = GoogleClient(base_url=clients.VERTEX_API_URL, vertex=True, http_client=http)

            async def send(req: ChatRequest) -> None:
                events = [
                    event
                    async for event in stream_with_failover(
                        req,
                        store,
                        {
                            "retry": {
                                "maxRetries": 0,
                                "modelFallback": False,
                                "accountSelectionPolicy": "headroom",
                            }
                        },
                        lambda spec: client,
                        session_id="vertex-warm-fork-session",
                    )
                ]
                assert events[-1].type == "end"

            # 1. Main turn 1 picks Account 0 and records its Vertex receipt.
            await send(main_req)
            receipt_after_turn1 = store._account_affinity_store().get(
                "vertex-warm-fork-session",
                "google-vertex",
                "gemini-4-neon",
                affinity.request_compatibility(main_req),
            )
            assert receipt_after_turn1 is not None
            assert receipt_after_turn1.account_id == rows[0].id

            # Flip headroom strongly to Account 1 so any compatibility miss switches accounts!
            remaining[:] = [0.1, 0.95]
            clock.update(wall=now_ms + 5_000, mono=1005.0)

            # 2. Warm forks (aside + project_sync) and main turn 2 all stay on Account 0.
            await send(aside_req)
            await send(project_sync_req)
            await send(main_turn_2)

            assert [auth for auth, _, _ in attempts] == [f"Bearer {rows[0].data['access']}"] * 4
            assert attempts[1][2]["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"
            assert attempts[2][2]["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"

            receipt_before_retry = store._account_affinity_store().get(
                "vertex-warm-fork-session",
                "google-vertex",
                "gemini-4-neon",
                affinity.request_compatibility(main_req),
            )
            assert receipt_before_retry is not None
            assert receipt_before_retry.account_id == rows[0].id

            # 3. Bare-call tools=[] retry runs isolated=True: borrows Account 0
            #    read-only and MUST NOT displace or overwrite the main receipt.
            clock.update(wall=now_ms + 10_000, mono=1010.0)
            await send(bare_call_retry)
            assert attempts[-1][0] == f"Bearer {rows[0].data['access']}"
            assert "tools" not in attempts[-1][2]

            receipt_after_retry = store._account_affinity_store().get(
                "vertex-warm-fork-session",
                "google-vertex",
                "gemini-4-neon",
                affinity.request_compatibility(main_req),
            )
            assert receipt_after_retry == receipt_before_retry
    finally:
        store.close()

    # 4. Also verify real Session.complete_aside and Session.complete_project_sync
    #    stamp ``isolated=True`` on their bare-tool-call retries while keeping
    #    ``isolated=False`` on the warm first attempt.
    from local_operator.harness.types import AgentTool, ToolResult
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript

    recorded_requests: list[ChatRequest] = []

    async def fake_stream(request: ChatRequest, signal: Any = None):
        recorded_requests.append(request)
        if request.tools:
            yield StreamToolCallDelta(index=0, id="tc-1", name="read", argument_delta="{}")
            yield StreamEndEvent(stop_reason="toolUse")
        else:
            yield StreamTextDelta(delta="VERDICT: ok")
            yield StreamEndEvent(stop_reason="stop")

    async def _noop_exec(*_args: Any, **_kwargs: Any) -> ToolResult:
        raise AssertionError("warm-fork tool must not be executed")

    live_tools = [
        AgentTool(
            name=spec.name,
            description=spec.description,
            parameters=spec.parameters,
            execute=_noop_exec,
        )
        for spec in tools
    ]
    session = Session(
        model=model,
        tools=live_tools,
        stream_fn=fake_stream,
        transcript=Transcript(tmp_path / "sess-iso"),
        system_blocks_provider=lambda: ["stable system"],
    )
    try:
        assert await session.complete_aside([Message.user("quick question")]) == "VERDICT: ok"
        aside_first, aside_retry = recorded_requests[-2:]
        assert aside_first.isolated is False and len(aside_first.tools) > 0
        assert aside_retry.isolated is True and aside_retry.tools == []

        assert await session.complete_project_sync([Message.user("check")]) == "VERDICT: ok"
        sync_first, sync_retry = recorded_requests[-2:]
        assert sync_first.isolated is False and len(sync_first.tools) > 0
        assert sync_retry.isolated is True and sync_retry.tools == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_vertex_relogin_route_binding_and_receipt_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vertex affinity receipts bind to ``(host, auth_kind, project_id, location)``:
    same-row re-login stays sticky only when route matches; project/location/env/
    auth-kind changes reject the old receipt; malformed modes fail closed."""
    from local_operator.providers import account_affinity as affinity
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.failover import stream_with_failover
    from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport

    now_ms = 1_800_000_000_000
    monkeypatch.setattr(affinity.time, "time", lambda: now_ms / 1000.0)
    monkeypatch.setattr(affinity.time, "monotonic", lambda: 1000.0)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("VERTEX_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)

    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        row0 = store.upsert_credential(
            "google-vertex",
            {
                "type": "oauth",
                "access": "secret-access-0",
                "refresh": "secret-refresh-0",
                "expires": None,
                "email": "relogin-a@example.invalid",
                "project_id": "proj-alpha",
                "location": "us-central1",
                "org_id": "org-1",
            },
        )
        row1 = store.upsert_credential(
            "google-vertex",
            {
                "type": "oauth",
                "access": "secret-access-1",
                "refresh": "secret-refresh-1",
                "expires": None,
                "email": "relogin-b@example.invalid",
                "project_id": "proj-beta",
                "location": "global",
            },
        )

        # Selection identity carries only non-secret routing metadata, never tokens.
        sel_id = store._selection_identity(row0)
        assert sel_id.raw == {
            "project_id": "proj-alpha",
            "location": "us-central1",
            "org_id": "org-1",
        }
        assert "access" not in (sel_id.raw or {})
        assert "refresh" not in (sel_id.raw or {})

        remaining = [0.9, 0.2]

        def report(row: Any, provider: str) -> UsageReport:
            idx = 0 if row.id == row0.id else 1
            return UsageReport(
                provider,
                fetched_at=now_ms,
                limits=[
                    UsageLimit(
                        id="vertex:shared",
                        label="shared",
                        window="7 day",
                        shared=True,
                        amount=UsageAmount(used_fraction=1.0 - remaining[idx]),
                        resets_at_ms=now_ms + 600_000,
                    )
                ],
            )

        monkeypatch.setattr(store, "_cached_usage_report", report)

        model = ModelSpec(provider="google-vertex", model_id="gemini-4-neon")
        req = ChatRequest(
            model=model,
            messages=[Message.user("hello")],
            prompt_cache_key="vertex-relogin-session",
        )
        urls: list[str] = []

        def transport(wire: httpx.Request) -> httpx.Response:
            urls.append(str(wire.url))
            return httpx.Response(
                200,
                content=_vertex_sse_text("ok"),
                headers={"Content-Type": "text/event-stream"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            client = GoogleClient(base_url=clients.VERTEX_API_URL, vertex=True, http_client=http)
            events = [
                event
                async for event in stream_with_failover(
                    req,
                    store,
                    {
                        "retry": {
                            "maxRetries": 0,
                            "modelFallback": False,
                            "accountSelectionPolicy": "headroom",
                        }
                    },
                    lambda spec: client,
                    session_id="vertex-relogin-session",
                )
            ]
            assert events[-1].type == "end"
            assert "us-central1-aiplatform.googleapis.com" in urls[-1]
            assert "/projects/proj-alpha/locations/us-central1/" in urls[-1]

            # Flip headroom to row1 so only a matching receipt keeps row0 sticky.
            remaining[:] = [0.1, 0.95]
            resolver = affinity.endpoint_mode_resolver(client, req)

            async def pick_id() -> int:
                with affinity.selection_context(req, "headroom", endpoint_mode=resolver):
                    access = await store.get_oauth_access(
                        "google-vertex",
                        "vertex-relogin-session",
                        model_id="gemini-4-neon",
                        read_only=True,
                    )
                assert access is not None
                return access.credential_id

            # (a) Same-email re-login with same project_id + location preserves row.id
            #     and created_at -> receipt stays sticky on row0!
            same_route_row = store.upsert_credential(
                "google-vertex",
                {
                    "type": "oauth",
                    "access": "refreshed-access-0",
                    "refresh": "refreshed-refresh-0",
                    "expires": None,
                    "email": "relogin-a@example.invalid",
                    "project_id": "proj-alpha",
                    "location": "us-central1",
                    "org_id": "org-1",
                },
            )
            assert same_route_row.id == row0.id
            assert same_route_row.created_at == row0.created_at
            assert await pick_id() == row0.id

            # (b) Same-email re-login with CHANGED project_id -> receipt does NOT match!
            changed_project_row = store.upsert_credential(
                "google-vertex",
                {
                    "type": "oauth",
                    "access": "refreshed-access-0b",
                    "refresh": "refreshed-refresh-0b",
                    "expires": None,
                    "email": "relogin-a@example.invalid",
                    "project_id": "proj-gamma",
                    "location": "us-central1",
                    "org_id": "org-1",
                },
            )
            assert changed_project_row.id == row0.id
            assert changed_project_row.created_at == row0.created_at
            assert await pick_id() == row1.id

            # (c) Same-email re-login with CHANGED location -> receipt does NOT match!
            changed_loc_row = store.upsert_credential(
                "google-vertex",
                {
                    "type": "oauth",
                    "access": "refreshed-access-0c",
                    "refresh": "refreshed-refresh-0c",
                    "expires": None,
                    "email": "relogin-a@example.invalid",
                    "project_id": "proj-alpha",
                    "location": "europe-west4",
                    "org_id": "org-1",
                },
            )
            assert changed_loc_row.id == row0.id
            assert changed_loc_row.created_at == row0.created_at
            assert await pick_id() == row1.id

            # (d) Env-derived project/location defaults: empty credential fields
            #     match when env matches and stop matching when GOOGLE_CLOUD_PROJECT
            #     or GOOGLE_CLOUD_LOCATION changes!
            env_row = store.upsert_credential(
                "google-vertex",
                {
                    "type": "oauth",
                    "access": "refreshed-access-0d",
                    "refresh": "refreshed-refresh-0d",
                    "expires": None,
                    "email": "relogin-a@example.invalid",
                    "org_id": "org-1",
                },
            )
            assert env_row.id == row0.id
            assert env_row.created_at == row0.created_at
            monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-alpha")
            monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
            assert await pick_id() == row0.id

            monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-other-env")
            assert await pick_id() == row1.id

            monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-alpha")
            monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
            assert await pick_id() == row1.id

            # (e) OAuth vs express API key produce distinct modes and never match.
            oauth_access = OAuthAccess(
                access_token="tok",
                credential_id=row0.id,
                kind="oauth",
                raw={"project_id": "proj-alpha", "location": "us-central1"},
            )
            api_key_access = OAuthAccess(access_token="key", credential_id=99, kind="api_key")
            oauth_mode = client.account_cache_endpoint_mode(req, oauth_access)
            api_key_mode = client.account_cache_endpoint_mode(req, api_key_access)
            assert oauth_mode is not None and api_key_mode is not None
            assert oauth_mode != api_key_mode

            # (f) Persisted reload validates google-vertex:content:<16-hex> cleanly
            #     and rejects forged/malformed modes in both valid() and resolver.
            reloaded = affinity.AccountAffinityStore(tmp_path / "auth.db")
            receipt = reloaded.get(
                "vertex-relogin-session",
                "google-vertex",
                "gemini-4-neon",
                affinity.request_compatibility(req),
            )
            assert receipt is not None
            assert receipt.endpoint_mode == oauth_mode
            assert affinity.receipt_endpoint_matches(receipt, oauth_access, resolver) is True
            assert affinity.receipt_endpoint_matches(receipt, api_key_access, resolver) is False

            for bad_mode in (
                "google-vertex:content:nothex",
                "google-vertex:content:",
                "google-vertex:content:0123456789ABCDEF",
                "google-vertex:content:0123456789abcdef0",
                "google-vertex:content:0123456789abcde",
                "google:content:0123456789abcdef",
            ):
                forged = affinity.AccountAffinityReceipt(
                    schema=receipt.schema,
                    session_id=receipt.session_id,
                    provider=receipt.provider,
                    namespace=receipt.namespace,
                    account_id=receipt.account_id,
                    account_created_at=receipt.account_created_at,
                    model_id=receipt.model_id,
                    endpoint_mode=bad_mode,
                    compatibility=receipt.compatibility,
                    sent_at_ms=receipt.sent_at_ms,
                    completed_at_ms=receipt.completed_at_ms,
                    expires_at_ms=receipt.expires_at_ms,
                    ttl_source=receipt.ttl_source,
                )
                assert forged.valid(now_ms) is False

                class _BadModeClient:
                    def account_cache_endpoint_mode(
                        self, _req: ChatRequest, _acc: OAuthAccess
                    ) -> str:
                        return bad_mode

                assert affinity.endpoint_mode_resolver(_BadModeClient(), req)(oauth_access) is None
    finally:
        store.close()


@pytest.mark.asyncio
async def test_session_sweep_mixed_legacy_prune_hooks_on_gemini_4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real ``compaction_api`` with a monkeypatched legacy 3-arg
    ``prune_tool_outputs(messages, now_ms, last_activity_ms)`` (and legacy
    frame/due hooks) on a Gemini 4 session must never raise ``TypeError``."""
    import base64
    import types

    from local_operator.compaction import api as compaction_api
    from local_operator.harness.types import ImageContent
    from local_operator.session.session import Session

    now_ms = 1_800_000_000_000
    monkeypatch.setattr("local_operator.session.session.time.time", lambda: now_ms / 1000.0)

    prune_calls: list[tuple[int, int, int]] = []
    frame_calls: list[tuple[int, int, int]] = []
    due_calls: list[int] = []

    def legacy_prune(messages: list[Message], now: int, last: int) -> tuple[list[Message], bool]:
        prune_calls.append((len(messages), now, last))
        return messages, False

    def legacy_frames(
        messages: list[Message], *, now_ms: int, last_activity_ms: int
    ) -> tuple[list[Message], bool]:
        frame_calls.append((len(messages), now_ms, last_activity_ms))
        return messages, False

    def legacy_due(
        messages: list[Message],
        *,
        context_window: int,
        wire_bytes_trigger: int = 0,
        stale: Any = None,
    ) -> bool:
        due_calls.append(context_window)
        return True

    monkeypatch.setattr(compaction_api, "prune_tool_outputs", legacy_prune)
    monkeypatch.setattr(compaction_api, "prune_stale_frames_in_place", legacy_frames)
    monkeypatch.setattr(compaction_api, "stale_flush_due", legacy_due)

    class _MixedHost:
        effective_model = ModelSpec(
            provider="google-vertex", model_id="gemini-4-neon", context_window=1_000_000
        )
        _last_provider_request_ms = now_ms - 10_000
        _stream_fn = types.SimpleNamespace(_saver_chain=None)
        _compaction_settings = compaction_api.CompactionSettings()

        def _wire_trigger_bytes(self, api: Any, settings: Any) -> int:
            return 0

        async def _journal_prunes(self, history: Any, before: Any) -> None:
            return None

        _saver_frontier = Session._saver_frontier
        _elided_only_read_text_anchor_indices = Session._elided_only_read_text_anchor_indices
        _sweep_stale_outputs = Session._sweep_stale_outputs

    tiny_png = base64.b64encode(b"png-bytes").decode()
    history = [
        Message(
            id="frame-1",
            role="tool",
            tool_call_id="f1",
            tool_name="browser",
            content=[ImageContent(data=tiny_png, mime_type="image/png")],
            provider_payload={
                "details": {"path": "/shot-1.png", "mime_type": "image/png", "bytes": 128}
            },
        )
    ]

    flushed = await _MixedHost()._sweep_stale_outputs(
        compaction_api, _MixedHost._compaction_settings, history
    )
    assert flushed is True
    assert due_calls == [1_000_000]
    assert prune_calls == [(1, now_ms, now_ms - 10_000)]
    assert frame_calls == [(1, now_ms, now_ms - 10_000)]


@pytest.mark.asyncio
async def test_gemini_4_neon_prefix_snapshot_zero_messages_changed_with_project_sync_and_reminders(
    tmp_path: Path,
) -> None:
    """End-to-end Vertex AI ``gemini-4-neon`` wire-prefix check across a multi-step
    session exercising todo reminders, compact isolated ``project_sync``, project
    reminders, store mutations, ``_read_only_prompt`` (cache keep-alive), and a
    second user turn: every consecutive turn request must diagnose ``unchanged``
    with ZERO ``messages_changed`` and strictly append-only ``contents_hashes``."""
    from local_operator.harness.types import ToolContext
    from local_operator.projects import ProjectEdit, ProjectMilestone, ProjectRegistry
    from local_operator.session import project_sync
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript
    from local_operator.tools import builtin
    from local_operator.tools.registry import create_tools

    session_id = "abcdef012345"
    builtin.TODO_STORE.clear()
    try:
        store = ProjectRegistry(tmp_path / "config")
        project = store.create_project(
            ProjectEdit(
                name="neon-cache",
                status="active",
                milestones=[ProjectMilestone(name="m1"), ProjectMilestone(name="m2")],
            ),
            sessions=[session_id],
        )
        store.update_project(
            project.id,
            ProjectEdit(progress="2026-12-08: initial baseline"),
            reporter=session_id,
        )
        store = ProjectRegistry(tmp_path / "config")
        builtin.TODO_STORE[session_id] = [{"text": "complete m1", "status": "pending"}]

        model = ModelSpec(
            provider="google-vertex",
            model_id="gemini-4-neon",
            context_window=1_000_000,
            reasoning_efforts=("low", "medium", "high", "xhigh"),
            reasoning_effort="xhigh",
            supports_prompt_cache=True,
        )

        def _tc(cid: str, name: str, payload: dict[str, Any]) -> list[Any]:
            return [
                StreamToolCallDelta(index=0, id=cid, name=name),
                StreamToolCallDelta(index=0, argument_delta=json.dumps(payload)),
            ]

        def _prose(text: str) -> list[Any]:
            return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]

        turn_script: list[list[Any]] = [
            # Turn 1, call 0: prose with pending todo -> injects TODO_REMINDER
            _prose("Starting work."),
            # Turn 1, call 1: sees TODO_REMINDER -> resolves todo
            _tc("c1", "todo", {"op": "done", "items": ["complete m1"]}),
            # Turn 1, call 2: sees pinned TODO_REMINDER -> prose -> triggers compact project_sync
            _prose("Finished m1 work."),
            # Turn 1, call 3: sees pinned TODO_REMINDER + PROJECT_REMINDER -> updates project
            _tc(
                "c2",
                "project",
                {
                    "op": "milestone",
                    "name": "neon-cache",
                    "milestone": "m1",
                    "milestone_completed": True,
                    "progress": "2026-12-08: m1 verified",
                },
            ),
            # Turn 1, call 4: sees BOTH pinned reminders -> final prose
            _prose("Milestone synced cleanly."),
            # Turn 2, call 5: next user turn -> BOTH reminders still pinned, append-only
            _prose("Continuing with turn 2."),
        ]

        turn_requests: list[ChatRequest] = []
        sync_requests: list[ChatRequest] = []

        def fake_stream(request: ChatRequest, signal: Any = None):
            if request.purpose == "project_sync":
                sync_requests.append(request)
                events = _prose(
                    "VERDICT: update\nACTIONS:\n- Mark milestone 'm1' complete on neon-cache"
                )
            else:
                idx = len(turn_requests)
                turn_requests.append(request)
                events = turn_script[idx] if idx < len(turn_script) else []

            async def gen():
                for ev in events:
                    yield ev
                if not events:
                    yield StreamEndEvent(stop_reason="stop")

            return gen()

        ctx = ToolContext(cwd=str(tmp_path), session_id=session_id, project_registry=store)
        tools = create_tools(ctx, ["todo", "project"])
        session = Session(
            model=model,
            stream_fn=fake_stream,
            tools=tools,
            transcript=Transcript(tmp_path / "sess"),
            session_id=session_id,
            cwd=str(tmp_path),
            system_blocks_provider=lambda: ["stable system prompt"],
            project_registry=store,
        )
        try:
            await session.prompt("complete m1 and sync")
            # Capture a read-only keep-alive / aside prompt after Turn 1 completes.
            ka_blocks, ka_messages = await session._read_only_prompt([])
            ka_request = ChatRequest(
                model=model,
                purpose="cache_keepalive",
                system_blocks=list(ka_blocks),
                messages=ka_messages,
                tools=session._side_channel_tools(),
                tool_choice="auto",
            )
            await session.prompt("thanks, next question")
        finally:
            await session.dispose()

        # Pillar 1 verified: project_sync ran once as compact isolated low-effort check.
        assert len(sync_requests) == 1
        assert sync_requests[0].isolated is True
        assert sync_requests[0].tools == []
        assert sync_requests[0].model.reasoning_effort == "low"
        assert sync_requests[0].max_tokens == project_sync.COMPACT_SYNC_MAX_TOKENS
        # Verify Vertex wire body for compact sync encodes low thinkingLevel cleanly.
        client = GoogleClient(vertex=True)
        sync_body, _ = client._build_body_with_meta(sync_requests[0])
        assert sync_body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "low"
        assert "tools" not in sync_body

        # Pillar 2 verified: EVERY consecutive turn request (and the inter-turn
        # cache_keepalive request) has strictly append-only Vertex wire prefix
        # and ZERO ``messages_changed`` diagnoses!
        assert len(turn_requests) == 6
        sequence = [*turn_requests[:5], ka_request, turn_requests[5]]
        prev_snapshot = None
        for idx, req in enumerate(sequence):
            body, has_cont = client._build_body_with_meta(req)
            snap = _google_prefix_snapshot(
                body,
                has_inline_ui_suffix=req.inline_ui_hint is not None,
                has_continuation_suffix=has_cont,
                model_id=req.model.model_id,
                vertex=True,
            )._replace(prompt_tokens=30_000 + idx * 1_000)
            if prev_snapshot is not None:
                miss_type, missed = _google_cache_diagnosis(
                    prev_snapshot, snap, prev_snapshot.prompt_tokens
                )
                assert (miss_type, missed) == (
                    "unchanged",
                    0,
                ), f"prefix broke at step {idx} ({req.purpose}): {miss_type}"
                assert snap.contents_hashes[: len(prev_snapshot.contents_hashes)] == (
                    prev_snapshot.contents_hashes
                )
            prev_snapshot = snap
    finally:
        builtin.TODO_STORE.clear()
