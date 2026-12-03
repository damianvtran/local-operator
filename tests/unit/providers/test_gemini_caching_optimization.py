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
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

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
    ProviderError,
    _accumulate_reasoning_details,
    _canonicalize_tool_schema,
    _google_cache_block_tail_tokens,
    _google_cache_diagnosis,
    _google_digest,
    _google_implicit_cache_min_tokens,
    _google_prefix_snapshot,
    _google_route_key,
    _is_gemini_3_or_later,
    _openrouter_session_id,
    _StreamOutputEnvelope,
)
from local_operator.providers.replay import credential_scope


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
    with pytest.raises(ProviderError):
        _accumulate_reasoning_details(
            acc,
            [{"type": "reasoning.encrypted", "index": 0, "data": "A" * 512}],
            envelope=env,
        )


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
