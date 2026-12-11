"""Comprehensive wire-contract and failure-matrix tests for Radient Meta chat replay.

Covers Architect §2.1 failure matrix for ``radient`` and ``radient-key``:
- Direct Meta binding (``X-Radient-Routed-Provider: meta`` + canonical
  ``X-Radient-Routed-Model: meta/muse-ember-1.1`` + coherent chunk body identity
  across ALL SSE frames including usage-only frames).
- Exact 5-field ``meta-responses-v1`` block validation and SEC-9 byte budgets
  (64 KiB/block, 512 KiB/message, 2 MiB/request newest-first eviction).
- Contiguous compatible suffix of assistant history (never resuming Meta
  continuity across a 429/fallback/provider/model switch).
- Phase-only commentary turns without tool calls or reasoning blocks.
- Zero synthetic sentinel leak to non-Radient/foreign providers, UI events, or logs.
- Preservation of Vertex Gemini ``extra_content`` and OpenRouter pinning/replay.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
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
from local_operator.providers.clients import (
    _RADIENT_META_MAX_BLOCK_BYTES,
    _RADIENT_META_MAX_MESSAGE_BYTES,
    _RADIENT_META_MAX_REQUEST_BYTES,
    OpenAICompatClient,
    _can_replay_radient_meta_reasoning,
    _validate_radient_meta_reasoning_block,
)
from local_operator.providers.replay import credential_scope, native_payload
from local_operator.session.transcript import Transcript

_RADIENT_BASE_URL = "https://api.radienthq.com/v1"
_RADIENT_ENDPOINT = f"{_RADIENT_BASE_URL}/chat/completions"
_RADIENT_API_KEY = "radient-test-token-meta"
_SENTINEL = "SYNTHETIC_META_CIPHERTEXT_SENTINEL_9f8a7b6c"

_META_HEADERS = {
    "X-Radient-Routed-Provider": "meta",
    "X-Radient-Routed-Model": "meta/muse-ember-1.1",
}


def _sse(chunks: list[dict[str, Any]]) -> bytes:
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks).encode("utf-8") + (
        b"data: [DONE]\n\n"
    )


def _spec(provider: str = "radient", model_id: str = "auto") -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model_id=model_id,
        context_window=1_048_576,
        max_output_tokens=16_384,
        supports_tools=True,
        supports_prompt_cache=True,
    )


def _sample_tool() -> AgentTool:
    return AgentTool(
        name="read_file",
        description="Read a file.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        execute=MagicMock(),
    )


def _tool_result(call_id: str, text: str = "ok") -> Message:
    return Message(
        role="tool",
        tool_call_id=call_id,
        tool_name="read_file",
        content=[TextContent(text=text)],
    )


def _meta_block(
    block_id: str = "rs_turn1_0",
    data: str = _SENTINEL,
    index: int = 0,
    **overrides: Any,
) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "reasoning.encrypted",
        "format": "meta-responses-v1",
        "id": block_id,
        "data": data,
        "index": index,
    }
    block.update(overrides)
    return block


def _message_from_stream(events: list[Any]) -> Message:
    text_parts: list[str] = []
    tool_states: dict[int, dict[str, Any]] = {}
    end: StreamEndEvent | None = None
    for event in events:
        if isinstance(event, StreamTextDelta):
            text_parts.append(event.delta)
        elif isinstance(event, StreamToolCallDelta):
            state = tool_states.setdefault(event.index, {"id": "", "name": "", "arguments": ""})
            if event.id:
                state["id"] = event.id
            if event.name:
                state["name"] += event.name
            if event.argument_delta:
                state["arguments"] += event.argument_delta
        elif isinstance(event, StreamEndEvent):
            end = event
    assert end is not None
    calls = [
        ToolCall(
            id=state["id"],
            name=state["name"],
            arguments=json.loads(state["arguments"] or "{}"),
        )
        for _, state in sorted(tool_states.items())
    ]
    text = "".join(text_parts)
    return Message(
        role="assistant",
        content=[TextContent(text=text)] if text else [],
        tool_calls=calls,
        stop_reason=end.stop_reason,
        provider_payload=end.provider_payload,
    )


async def _run_turn(
    sse_bytes: bytes,
    spec: ModelSpec,
    *,
    messages: list[Message] | None = None,
    base_url: str = _RADIENT_BASE_URL,
    api_key: str = _RADIENT_API_KEY,
    response_headers: dict[str, str] | list[tuple[str, str]] | None = None,
    tools: list[AgentTool] | None = None,
    provider_preferences: dict[str, Any] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    captured: list[dict[str, Any]] = []
    headers_list: list[tuple[str, str]] = [("content-type", "text/event-stream")]
    if isinstance(response_headers, dict):
        headers_list.extend(response_headers.items())
    elif isinstance(response_headers, list):
        headers_list.extend(response_headers)

    def _handler(req: httpx.Request) -> httpx.Response:
        captured.append(json.loads(req.content))
        return httpx.Response(200, content=sse_bytes, headers=headers_list)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        client = OpenAICompatClient(
            base_url,
            http_client=http,
            openrouter_provider_preferences=provider_preferences,
        )
        req = ChatRequest(
            model=spec,
            messages=messages or [Message.user("inspect repo")],
            tools=tools or [],
        )
        events = [event async for event in client.stream(req, api_key)]
    assert len(captured) == 1
    return events, captured[0]


def _make_verified_meta_message(
    spec: ModelSpec,
    *,
    text: str = "Checking file.",
    call_id: str | None = "call_1",
    blocks: list[dict[str, Any]] | None = None,
    phase: str | None = "commentary",
    endpoint: str = _RADIENT_ENDPOINT,
    api_key: str = _RADIENT_API_KEY,
    stop_reason: str | None = None,
    served_model: str = "muse-ember-1.1",
) -> Message:
    calls = [ToolCall(id=call_id, name="read_file", arguments={"path": "a.py"})] if call_id else []
    replay_item: dict[str, Any] = {
        "served_provider": "meta",
        "served_model": served_model,
        "radient_routed_provider": "meta",
        "radient_routed_model": "meta/muse-ember-1.1",
    }
    if blocks is not None:
        replay_item["reasoning_details"] = blocks
    if phase is not None:
        replay_item["phase"] = phase
    payload = native_payload(
        spec,
        endpoint,
        "openai-chat",
        [replay_item],
        text,
        [{"id": c.id, "name": c.name, "args": c.arguments} for c in calls],
        credential_scope(api_key),
    )
    resolved_stop = stop_reason if stop_reason is not None else ("toolUse" if calls else "stop")
    return Message(
        role="assistant",
        content=[TextContent(text=text)] if text else [],
        tool_calls=calls,
        stop_reason=resolved_stop,
        provider_payload=payload,
    )


def _simple_stop_sse(provider: str = "meta", model: str = "muse-ember-1.1") -> bytes:
    return _sse(
        [
            {
                "id": "chatcmpl-next",
                "provider": provider,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}],
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["radient", "radient-key"])
@pytest.mark.parametrize("requested_model", ["auto", "meta/muse-ember-1.1"])
@pytest.mark.parametrize("chunk_model", ["muse-ember-1.1", "meta/muse-ember-1.1"])
async def test_radient_meta_capture_persists_replays_canonical_5_fields_and_phase(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    provider: str,
    requested_model: str,
    chunk_model: str,
) -> None:
    """Verified Radient Meta SSE captures exact 5-field blocks + phase, survives
    transcript reload, replays canonically, and never leaks ciphertext to UI/logs."""
    spec = _spec(provider, requested_model)
    block0 = _meta_block("rs_alpha_0", _SENTINEL, 0)
    block1 = _meta_block("rs_alpha_1", f"{_SENTINEL}_2", 2)
    turn1_sse = _sse(
        [
            {
                "id": "chatcmpl-meta-1",
                "provider": "meta",
                "model": chunk_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Reading the file.", "phase": "commentary"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-meta-1",
                # Missing provider/model on an intermediate frame is neutral.
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"a.py"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-meta-1",
                "provider": "meta",
                "model": chunk_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_details": [block0, block1]},
                        "finish_reason": None,
                    }
                ],
            },
            # Exact duplicate retransmission must deduplicate cleanly.
            {
                "id": "chatcmpl-meta-1",
                "provider": "meta",
                "model": chunk_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"reasoning_details": [block0]},
                        "finish_reason": "tool_calls",
                    }
                ],
            },
            # Usage-only trailer frame with coherent Meta identity.
            {
                "id": "chatcmpl-meta-1",
                "provider": "meta",
                "model": chunk_model,
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 25,
                    "completion_tokens_details": {"reasoning_tokens": 10},
                },
            },
        ]
    )

    with caplog.at_level(logging.DEBUG):
        events, _ = await _run_turn(
            turn1_sse, spec, response_headers=_META_HEADERS, tools=[_sample_tool()]
        )
        # Opaque ciphertext must NEVER appear in streamed UI events.
        for event in events:
            if isinstance(event, (StreamTextDelta, StreamReasoningDelta)):
                assert _SENTINEL not in event.delta
            elif isinstance(event, StreamToolCallDelta):
                assert _SENTINEL not in (event.argument_delta or "")

        end = next(e for e in events if isinstance(e, StreamEndEvent))
        assert end.served_provider == "meta"
        assert end.served_model == chunk_model
        assert end.usage is not None
        assert end.usage.reasoning_tokens == 10
        assert end.usage.reasoning_tokens_reported is True

        assistant_msg = _message_from_stream(events)

        # Persist through real Transcript on disk and reload fresh.
        session_dir = tmp_path / f"sess-{provider}-{requested_model.replace('/', '_')}"
        transcript = Transcript(session_dir)
        try:
            await transcript.append_messages(
                [Message.user("inspect repo"), assistant_msg, _tool_result("call_1", "contents")]
            )
        finally:
            transcript.close()

        reloaded_transcript = Transcript(session_dir)
        try:
            reloaded = [
                m for m in reloaded_transcript.build_llm_history() if isinstance(m, Message)
            ]
        finally:
            reloaded_transcript.close()

        _, turn2_body = await _run_turn(
            _simple_stop_sse(),
            spec,
            messages=reloaded,
            response_headers=_META_HEADERS,
            tools=[_sample_tool()],
        )

    replayed = turn2_body["messages"][1]
    assert replayed["role"] == "assistant"
    assert replayed["content"] == "Reading the file."
    assert replayed["phase"] == "commentary"
    assert replayed["reasoning_details"] == [block0, block1]
    assert all(
        set(b.keys()) == {"type", "format", "id", "data", "index"}
        for b in replayed["reasoning_details"]
    )
    assert "extra_content" not in replayed
    assert all("extra_content" not in tc for tc in replayed["tool_calls"])

    # Diagnostics log safe metadata only — NEVER ciphertext or raw IDs.
    debug_lines = [
        r.getMessage() for r in caplog.records if "radient meta replay" in r.getMessage()
    ]
    assert any("accepted" in line and "blocks=2" in line for line in debug_lines)
    for record in caplog.records:
        msg = record.getMessage()
        assert _SENTINEL not in msg
        assert "rs_alpha_0" not in msg


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["radient", "radient-key"])
@pytest.mark.parametrize("requested_model", ["auto", "meta/muse-ember-1.1"])
async def test_radient_meta_fails_closed_without_verified_routing_headers(
    provider: str, requested_model: str
) -> None:
    """Older gateways or explicit routes lacking verified X-Radient-Routed-* headers
    must degrade to visible-only (never trusting chunk body alone)."""
    spec = _spec(provider, requested_model)
    sse = _sse(
        [
            {
                "id": "chatcmpl-no-hdr",
                "provider": "meta",
                "model": "muse-ember-1.1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "Checking.",
                            "phase": "commentary",
                            "reasoning_details": [_meta_block()],
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ]
    )
    events, _ = await _run_turn(sse, spec, response_headers={})
    assistant = _message_from_stream(events)
    _, turn2_body = await _run_turn(
        _simple_stop_sse(),
        spec,
        messages=[Message.user("hi"), assistant, Message.user("next")],
        response_headers=_META_HEADERS,
    )
    replayed = turn2_body["messages"][1]
    assert "reasoning_details" not in replayed
    assert "phase" not in replayed
    assert _SENTINEL not in json.dumps(turn2_body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "headers", "chunks"),
    [
        (
            "conflicting_chunk_provider",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "hi",
                                "phase": "commentary",
                                "reasoning_details": [_meta_block()],
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "c1",
                    "provider": "togetherai",
                    "model": "muse-ember-1.1",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ],
        ),
        (
            "usage_only_frame_contradicts_provider",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "hi",
                                "phase": "commentary",
                                "reasoning_details": [_meta_block()],
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
                {
                    "id": "c1",
                    "provider": "openrouter",
                    "model": "muse-ember-1.1",
                    "choices": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            ],
        ),
        (
            "usage_only_frame_contradicts_model_auto",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "hi",
                                "reasoning_details": [_meta_block()],
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "auto",
                    "choices": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            ],
        ),
        (
            "chunk_provider_display_string_capitalized",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "Meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "hi", "reasoning_details": [_meta_block()]},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ],
        ),
        (
            "unregistered_meta_model_spark",
            {
                "X-Radient-Routed-Provider": "meta",
                "X-Radient-Routed-Model": "meta/muse-spark-1.3",
            },
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-spark-1.3",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "hi", "reasoning_details": [_meta_block()]},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ],
        ),
        (
            "missing_body_provider",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "hi", "reasoning_details": [_meta_block()]},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ],
        ),
        (
            "missing_body_model",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "hi", "reasoning_details": [_meta_block()]},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ],
        ),
        (
            "conflicting_duplicate_headers",
            [
                ("X-Radient-Routed-Provider", "meta"),
                ("X-Radient-Routed-Provider", "togetherai"),
                ("X-Radient-Routed-Model", "meta/muse-ember-1.1"),
            ],
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "hi", "reasoning_details": [_meta_block()]},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ],
        ),
        (
            "mixed_phase_commentary_and_final",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "Working...",
                                "phase": "commentary",
                                "reasoning_details": [_meta_block()],
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": " Done.", "phase": "final_answer"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            ],
        ),
        (
            "invalid_terminal_length",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "cut", "reasoning_details": [_meta_block()]},
                            "finish_reason": "length",
                        }
                    ],
                }
            ],
        ),
        (
            "invalid_terminal_refusal",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "no",
                                "refusal": "cannot comply",
                                "reasoning_details": [_meta_block()],
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ],
        ),
        (
            "conflicting_duplicate_block_data",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "hi",
                                "reasoning_details": [_meta_block("rs_1", _SENTINEL, 0)],
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"reasoning_details": [_meta_block("rs_1", "DIFFERENT", 0)]},
                            "finish_reason": "stop",
                        }
                    ],
                },
            ],
        ),
        (
            "mixed_namespace_google_and_meta",
            _META_HEADERS,
            [
                {
                    "id": "c1",
                    "provider": "meta",
                    "model": "muse-ember-1.1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "hi",
                                "reasoning_details": [
                                    _meta_block("rs_1", _SENTINEL, 0),
                                    {
                                        "type": "reasoning.encrypted",
                                        "format": "google-gemini-v1",
                                        "id": "g_1",
                                        "data": "SIG==",
                                        "index": 1,
                                    },
                                ],
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ],
        ),
    ],
)
async def test_radient_meta_poisoned_or_conflicting_turns_fail_closed(
    label: str,
    headers: dict[str, str] | list[tuple[str, str]],
    chunks: list[dict[str, Any]],
) -> None:
    spec = _spec("radient", "auto")
    events, _ = await _run_turn(_sse(chunks), spec, response_headers=headers)
    assistant = _message_from_stream(events)
    _, turn2_body = await _run_turn(
        _simple_stop_sse(),
        spec,
        messages=[Message.user("start"), assistant, Message.user("continue")],
        response_headers=_META_HEADERS,
    )
    replayed = turn2_body["messages"][1]
    assert "reasoning_details" not in replayed, label
    assert "phase" not in replayed, label
    assert _SENTINEL not in json.dumps(turn2_body), label


@pytest.mark.asyncio
async def test_radient_meta_phase_only_turn_without_tool_calls_persists_and_replays() -> None:
    """A pure commentary turn with no reasoning_details and no tool calls still
    creates a native_payload and preserves phase:'commentary' on replay."""
    spec = _spec("radient", "auto")
    sse = _sse(
        [
            {
                "id": "chatcmpl-phase-only",
                "provider": "meta",
                "model": "muse-ember-1.1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Inspecting logs first.", "phase": "commentary"},
                        "finish_reason": "stop",
                    }
                ],
            }
        ]
    )
    events, _ = await _run_turn(sse, spec, response_headers=_META_HEADERS)
    assistant = _message_from_stream(events)
    assert assistant.provider_payload is not None
    assert "native_replay" in assistant.provider_payload

    _, turn2_body = await _run_turn(
        _simple_stop_sse(),
        spec,
        messages=[Message.user("check"), assistant, Message.user("go on")],
        response_headers=_META_HEADERS,
    )
    replayed = turn2_body["messages"][1]
    assert replayed["content"] == "Inspecting logs first."
    assert replayed["phase"] == "commentary"
    assert "reasoning_details" not in replayed


@pytest.mark.asyncio
async def test_radient_meta_contiguous_suffix_breaks_on_429_fallback_and_unattributed_turns() -> (
    None
):
    """Never resume old Meta continuity across a foreign/fallback/unattributed turn,
    while allowing new user/tool turns and verified plain-text Meta turns inside the suffix."""
    spec = _spec("radient", "auto")
    turn1_meta = _make_verified_meta_message(
        spec,
        text="Turn 1 Meta",
        call_id="c1",
        blocks=[_meta_block("rs_t1", f"{_SENTINEL}_T1", 0)],
    )
    turn3_fallback_deepseek = Message(
        role="assistant",
        content=[TextContent(text="Fallback DeepSeek answer")],
        stop_reason="stop",
    )
    turn5_meta = _make_verified_meta_message(
        spec,
        text="Turn 5 Meta",
        call_id="c5",
        blocks=[_meta_block("rs_t5", f"{_SENTINEL}_T5", 0)],
    )
    turn7_meta_plain_final = _make_verified_meta_message(
        spec,
        text="Plain final Meta answer",
        call_id=None,
        blocks=None,
        phase=None,
        stop_reason="stop",
    )

    # Case A: Fallback is the latest assistant turn -> Turn 1 Meta is NOT replayed.
    _, body_after_fallback = await _run_turn(
        _simple_stop_sse(),
        spec,
        messages=[
            Message.user("u1"),
            turn1_meta,
            _tool_result("c1"),
            turn3_fallback_deepseek,
            Message.user("u2"),
        ],
        response_headers=_META_HEADERS,
        tools=[_sample_tool()],
    )
    assert f"{_SENTINEL}_T1" not in json.dumps(body_after_fallback)
    assert "reasoning_details" not in body_after_fallback["messages"][1]
    assert "phase" not in body_after_fallback["messages"][1]

    # Case B: Back to Meta on Turn 5 + plain Meta on Turn 7 -> Turn 5 replays,
    # Turn 1 STILL does not resume across Turn 3 fallback.
    _, body_resumed = await _run_turn(
        _simple_stop_sse(),
        spec,
        messages=[
            Message.user("u1"),
            turn1_meta,
            _tool_result("c1"),
            turn3_fallback_deepseek,
            Message.user("u2"),
            turn5_meta,
            _tool_result("c5"),
            turn7_meta_plain_final,
            Message.user("u3"),
        ],
        response_headers=_META_HEADERS,
        tools=[_sample_tool()],
    )
    assert "reasoning_details" not in body_resumed["messages"][1]
    assert f"{_SENTINEL}_T1" not in json.dumps(body_resumed)
    assert body_resumed["messages"][5]["reasoning_details"] == [
        _meta_block("rs_t5", f"{_SENTINEL}_T5", 0)
    ]
    assert body_resumed["messages"][5]["phase"] == "commentary"
    assert "reasoning_details" not in body_resumed["messages"][7]
    assert "phase" not in body_resumed["messages"][7]


@pytest.mark.asyncio
async def test_radient_meta_scope_endpoint_model_provider_switches_and_zero_sentinel_leak() -> None:
    """Credential, endpoint, requested model, provider switches, compaction edits,
    and old-transcript provenance all fail closed with zero synthetic sentinel leak."""
    radient_spec = _spec("radient", "auto")
    turn1 = _make_verified_meta_message(
        radient_spec,
        text="Checking",
        call_id="c1",
        blocks=[_meta_block("rs_leak", _SENTINEL, 0)],
    )
    history = [Message.user("u1"), turn1, _tool_result("c1", "output")]

    # 1. Credential scope switch (different API key on same Radient provider)
    _, body_key = await _run_turn(
        _simple_stop_sse(), radient_spec, messages=history, api_key="different-key"
    )
    assert _SENTINEL not in json.dumps(body_key)

    # 2. radient -> radient-key crossover
    _, body_flavour = await _run_turn(
        _simple_stop_sse(), _spec("radient-key", "auto"), messages=history
    )
    assert _SENTINEL not in json.dumps(body_flavour)

    # 3. Endpoint change
    _, body_ep = await _run_turn(
        _simple_stop_sse(),
        radient_spec,
        messages=history,
        base_url="http://127.0.0.1:18080/v1",
    )
    assert _SENTINEL not in json.dumps(body_ep)

    # 4. Requested model change
    _, body_model = await _run_turn(
        _simple_stop_sse(), _spec("radient", "meta/muse-ember-1.1"), messages=history
    )
    assert _SENTINEL not in json.dumps(body_model)

    # 5. Foreign providers (OpenRouter, OpenAI, DeepSeek, Together, custom compat)
    for foreign_provider, foreign_model, foreign_url in (
        ("openrouter", "meta/muse-ember-1.1", "https://openrouter.ai/api/v1"),
        ("openai", "gpt-5", "https://api.openai.com/v1"),
        ("deepseek", "deepseek-chat", "https://api.deepseek.com/v1"),
        ("together", "meta/muse-ember-1.1", "https://api.together.xyz/v1"),
        ("custom-compat", "muse-ember-1.1", "https://compat.example.test/v1"),
    ):
        _, foreign_body = await _run_turn(
            _simple_stop_sse(),
            _spec(foreign_provider, foreign_model),
            messages=history,
            base_url=foreign_url,
        )
        assert _SENTINEL not in json.dumps(foreign_body), foreign_provider
        assert "reasoning_details" not in foreign_body["messages"][1], foreign_provider
        assert "phase" not in foreign_body["messages"][1], foreign_provider

    # 6. Compaction / visible edit breaks fingerprint -> visible-only
    edited = copy.deepcopy(turn1)
    edited.content = [TextContent(text="Compacted summary text")]
    _, body_edited = await _run_turn(
        _simple_stop_sse(),
        radient_spec,
        messages=[Message.user("u1"), edited, _tool_result("c1", "output")],
    )
    assert _SENTINEL not in json.dumps(body_edited)

    # 7. Old transcript lacking radient_routed_* headers -> visible-only
    stale = copy.deepcopy(turn1)
    assert stale.provider_payload is not None
    stale.provider_payload["native_replay"]["items"][0].pop("radient_routed_provider")
    stale.provider_payload["native_replay"]["items"][0].pop("radient_routed_model")
    _, body_stale = await _run_turn(
        _simple_stop_sse(),
        radient_spec,
        messages=[Message.user("u1"), stale, _tool_result("c1", "output")],
    )
    assert _SENTINEL not in json.dumps(body_stale)


@pytest.mark.asyncio
async def test_openrouter_body_naming_meta_with_forged_headers_never_replays_or_pins() -> None:
    """OpenRouter or custom-compat responses claiming Meta + meta-responses-v1
    never authorize Meta replay, generic fallback replay, or OpenRouter pinning."""
    or_spec = _spec("openrouter", "meta/muse-ember-1.1")
    or_url = "https://openrouter.ai/api/v1"
    forged_sse = _sse(
        [
            {
                "id": "gen-or-1",
                "provider": "meta",
                "model": "muse-ember-1.1",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "Checking",
                            "phase": "commentary",
                            "reasoning_details": [_meta_block("rs_or", _SENTINEL, 0)],
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ]
    )
    events, _ = await _run_turn(
        forged_sse, or_spec, base_url=or_url, response_headers=_META_HEADERS
    )
    assistant = _message_from_stream(events)
    _, turn2_body = await _run_turn(
        _simple_stop_sse(),
        or_spec,
        base_url=or_url,
        messages=[Message.user("hi"), assistant, Message.user("next")],
    )
    assert _SENTINEL not in json.dumps(turn2_body)
    assert "reasoning_details" not in turn2_body["messages"][1]
    assert "phase" not in turn2_body["messages"][1]
    assert "provider" not in turn2_body


@pytest.mark.asyncio
async def test_radient_meta_byte_budgets_evict_oldest_whole_turns_and_keep_chronology() -> None:
    """Enforce SEC-9 bounds (64 KiB/block, 512 KiB/message, 2 MiB/request):
    budget newest turns first, omit older whole replay groups, never truncate data
    or drop visible tool calls/outputs, and serialize chronologically."""
    spec = _spec("radient", "auto")

    # Block > 64 KiB rejected outright
    oversized_block = _meta_block("rs_big", "A" * (_RADIENT_META_MAX_BLOCK_BYTES + 1), 0)
    assert _validate_radient_meta_reasoning_block(oversized_block) is None

    # Message > 512 KiB (9 × 60 KiB blocks = 540 KiB) rejected outright
    nine_blocks = [_meta_block(f"rs_m_{i}", "B" * (60 * 1024), i) for i in range(9)]
    oversized_msg = _make_verified_meta_message(spec, call_id="c_big", blocks=nine_blocks)
    assert not _can_replay_radient_meta_reasoning(
        spec, oversized_msg, oversized_msg.provider_payload["native_replay"]["items"][0]
    )

    # Aggregate > 2 MiB across 5 turns (each ~480 KiB -> 4 fit = ~1.92 MiB <= 2 MiB;
    # oldest turn evicted whole while visible text/calls/tool results remain intact).
    turns: list[Message] = [Message.user("start")]
    for turn_no in range(5):
        blocks = [
            _meta_block(f"rs_t{turn_no}_b{b}", chr(ord("A") + turn_no) * (60 * 1024), b)
            for b in range(8)
        ]
        msg_bytes = len(json.dumps(blocks, separators=(",", ":")).encode("utf-8"))
        assert msg_bytes <= _RADIENT_META_MAX_MESSAGE_BYTES
        turns.append(
            _make_verified_meta_message(
                spec,
                text=f"Step {turn_no}",
                call_id=f"call_{turn_no}",
                blocks=blocks,
                phase="commentary",
            )
        )
        turns.append(_tool_result(f"call_{turn_no}", f"result_{turn_no}"))

    assert 5 * msg_bytes > _RADIENT_META_MAX_REQUEST_BYTES
    assert 4 * msg_bytes <= _RADIENT_META_MAX_REQUEST_BYTES

    _, body = await _run_turn(
        _simple_stop_sse(),
        spec,
        messages=turns,
        response_headers=_META_HEADERS,
        tools=[_sample_tool()],
    )
    wire_messages = body["messages"]
    # Chronological order and ALL visible text/tool outputs preserved.
    assistant_entries = [m for m in wire_messages if m["role"] == "assistant"]
    tool_entries = [m for m in wire_messages if m["role"] == "tool"]

    def _visible_text(entry: dict[str, Any]) -> str:
        content = entry["content"]
        if isinstance(content, str):
            return content
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))

    assert [_visible_text(m) for m in assistant_entries] == [f"Step {i}" for i in range(5)]
    assert [_visible_text(m) for m in tool_entries] == [f"result_{i}" for i in range(5)]

    # Oldest turn (Step 0) evicted whole; newest 4 turns (Steps 1..4) retained untouched.
    assert "reasoning_details" not in assistant_entries[0]
    assert "phase" not in assistant_entries[0]
    total_replayed_bytes = 0
    for idx in range(1, 5):
        details = assistant_entries[idx]["reasoning_details"]
        assert len(details) == 8
        assert assistant_entries[idx]["phase"] == "commentary"
        assert details[0]["data"] == chr(ord("A") + idx) * (60 * 1024)
        total_replayed_bytes += len(json.dumps(details, separators=(",", ":")).encode("utf-8"))
    assert total_replayed_bytes <= _RADIENT_META_MAX_REQUEST_BYTES


@pytest.mark.asyncio
async def test_radient_meta_cross_turn_duplicate_replay_id_drops_older_turn() -> None:
    spec = _spec("radient", "auto")
    older = _make_verified_meta_message(
        spec, text="Older", call_id="c1", blocks=[_meta_block("rs_dup", "OLD", 0)]
    )
    newer = _make_verified_meta_message(
        spec, text="Newer", call_id="c2", blocks=[_meta_block("rs_dup", "NEW", 0)]
    )
    _, body = await _run_turn(
        _simple_stop_sse(),
        spec,
        messages=[Message.user("u"), older, _tool_result("c1"), newer, _tool_result("c2")],
        response_headers=_META_HEADERS,
        tools=[_sample_tool()],
    )
    assistants = [m for m in body["messages"] if m["role"] == "assistant"]
    assert "reasoning_details" not in assistants[0]
    assert assistants[1]["reasoning_details"] == [_meta_block("rs_dup", "NEW", 0)]


def test_validate_radient_meta_reasoning_block_rejects_all_malformed_shapes() -> None:
    assert _validate_radient_meta_reasoning_block(_meta_block("rs_ok", "opaque", 0)) is not None
    bad_blocks: list[Any] = [
        None,
        "not-a-dict",
        _meta_block(extra="unexpected"),
        {k: v for k, v in _meta_block().items() if k != "index"},
        _meta_block(type="reasoning.text"),
        _meta_block(format="google-gemini-v1"),
        _meta_block(id="fc_call_id"),
        _meta_block(id="rs_"),
        _meta_block(id="rs_   "),
        _meta_block(id="rs_ok with space"),
        _meta_block(id="rs_ok\nctrl"),
        _meta_block(data=""),
        _meta_block(data="   "),
        _meta_block(data="skip_thought_signature_validator"),
        _meta_block(data="bad\x00null"),
        _meta_block(index=-1),
        _meta_block(index=True),
        _meta_block(index=False),
        _meta_block(index=0.0),
        _meta_block(index="0"),
        _meta_block(index=1 << 35),
    ]
    for bad in bad_blocks:
        assert _validate_radient_meta_reasoning_block(bad) is None, bad


@pytest.mark.asyncio
async def test_radient_meta_never_combines_extra_content_and_reasoning_details() -> None:
    """If a crafted message carries both Vertex extra_content and Meta reasoning_details,
    never emit both carriers on the same outbound message."""
    spec = _spec("radient", "auto")
    item = {
        "served_provider": "vertexai",
        "served_model": "google/gemini-4-neon",
        "extra_content": {"google": {"thought_signature": "VERTEX_SIG=="}},
        "reasoning_details": [_meta_block("rs_mixed", _SENTINEL, 0)],
        "phase": "commentary",
    }
    msg = Message(
        role="assistant",
        content=[TextContent(text="Mixed")],
        stop_reason="stop",
        provider_payload=native_payload(
            spec,
            _RADIENT_ENDPOINT,
            "openai-chat",
            [item],
            "Mixed",
            [],
            credential_scope(_RADIENT_API_KEY),
        ),
    )
    _, body = await _run_turn(
        _simple_stop_sse(),
        spec,
        messages=[Message.user("u"), msg, Message.user("next")],
    )
    replayed = body["messages"][1]
    assert replayed["extra_content"] == {"google": {"thought_signature": "VERTEX_SIG=="}}
    assert "reasoning_details" not in replayed
    assert "phase" not in replayed
    assert _SENTINEL not in json.dumps(body)
