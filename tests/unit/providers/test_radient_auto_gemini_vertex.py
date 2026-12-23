"""Tests for Radient Vertex Gemini ``thought_signature`` round-trip and router effort ladder.

Companion coverage for the Radient Auto Routing RFC:
- Streaming capture of ``extra_content.google.thought_signature`` on both
  ``delta.tool_calls[i]`` and signed text-only ``delta`` frames.
- Envelope accounting BEFORE retention or delta forwarding.
- Provenance-gated replay restricted to ``radient`` / ``radient-key`` when
  ``served_provider`` is Vertex (``"vertexai"`` or ``"Google Vertex"``) and
  ``is_gemini_model(served_model)`` is ``True``.
- Strict mutual exclusion between ``extra_content`` and ``reasoning_details``.
- SSE ``: keep-alive`` comments, ``X-Radient-*`` response headers,
  ``tool_choice="none"`` / ``cache_control`` semantics, and the 8-rung Radient
  router effort ladder.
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
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
)
from local_operator.model import configure as configure_mod
from local_operator.model import discovery
from local_operator.providers.clients import (
    OpenAICompatClient,
    StreamOutputEnvelopeExceeded,
    _extract_google_thought_signature,
)
from local_operator.providers.replay import credential_scope
from local_operator.session.transcript import Transcript

_RADIENT_BASE_URL = "https://api.radienthq.com/v1"
_RADIENT_API_KEY = "radient-test-token-vertex"
_RADIENT_FULL_LADDER = (
    "auto",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)


def _sse_compat(chunks: list[dict[str, Any]], *, prefix: str = "", between: str = "") -> bytes:
    parts: list[str] = []
    if prefix:
        parts.append(prefix)
    for chunk in chunks:
        parts.append(f"data: {json.dumps(chunk)}\n\n")
        if between:
            parts.append(between)
    parts.append("data: [DONE]\n\n")
    return "".join(parts).encode("utf-8")


def _compat_spec(
    provider: str = "radient",
    model_id: str = "auto",
    *,
    max_output_tokens: int = 4096,
    supports_prompt_cache: bool = True,
) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model_id=model_id,
        context_window=1_048_576,
        max_output_tokens=max_output_tokens,
        supports_tools=True,
        supports_prompt_cache=supports_prompt_cache,
    )


def _message_from_compat_stream(events: list[Any]) -> Message:
    """Assemble an assistant Message using AgentLoop's sorted-index tool order."""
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


async def _run_stream(
    sse_bytes: bytes,
    spec: ModelSpec,
    *,
    base_url: str = _RADIENT_BASE_URL,
    api_key: str = _RADIENT_API_KEY,
    headers: dict[str, str] | None = None,
) -> list[Any]:
    response_headers = {"content-type": "text/event-stream", **(headers or {})}
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, content=sse_bytes, headers=response_headers)
        )
    ) as http:
        client = OpenAICompatClient(base_url, http_client=http)
        return [
            event
            async for event in client.stream(
                ChatRequest(model=spec, messages=[Message.user("inspect repo")]),
                api_key,
            )
        ]


def _tool_result(call_id: str, name: str, text: str) -> Message:
    return Message(
        role="tool",
        tool_call_id=call_id,
        tool_name=name,
        content=[TextContent(text=text)],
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


def test_extract_google_thought_signature_guards() -> None:
    assert _extract_google_thought_signature({"google": {"thought_signature": "SIG_OK=="}}) == (
        "SIG_OK=="
    )
    for bad in (
        None,
        "SIG_OK==",
        [],
        {},
        {"google": None},
        {"google": "bad"},
        {"google": {}},
        {"google": {"thought_signature": None}},
        {"google": {"thought_signature": 123}},
        {"google": {"thought_signature": ""}},
        {"google": {"thought_signature": "   \t  "}},
        {"google": {"thought_signature": "skip_thought_signature_validator"}},
        {"google": {"thought_signature": "SIG\nINJECT"}},
        {"google": {"thought_signature": "SIG\x00NULL"}},
        {"google": {"thought_signature": "SIG\x7fDEL"}},
    ):
        assert _extract_google_thought_signature(bad) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["radient", "radient-key"])
@pytest.mark.parametrize("served_provider", ["vertexai", "Google Vertex"])
@pytest.mark.parametrize(
    ("requested_model", "served_model"),
    [
        ("auto", "google/gemini-4-neon"),
        ("auto", "gemini-4-neon"),
        ("google/gemini-4-neon", "google/gemini-4-neon"),
    ],
)
async def test_radient_tool_call_thought_signature_capture_non_concat_and_replay(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    provider: str,
    served_provider: str,
    requested_model: str,
    served_model: str,
) -> None:
    """Multi-chunk SSE tool calls keep the FIRST non-empty signature per index,
    never concatenate or overwrite, survive transcript reload, replay on Radient,
    and never log raw signature strings."""
    sig_call_0 = "Q2FsbDBTaWduYXR1cmVPcGFxdWVCYXNlNjQ=="
    sig_call_0_second = "U0VDT05EU2lnbmF0dXJlTXVzdE5vdE92ZXJ3cml0ZQ=="
    sig_call_2_late = "Q2FsbDJMYXRlU2lnbmF0dXJl=="

    sse = _sse_compat(
        [
            # Out-of-order: index 2 arrives first without a signature yet.
            {
                "id": "chatcmpl-rad-1",
                "provider": served_provider,
                "model": served_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 2,
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": '{"path":'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            # Index 0 carries the real signature on its introducing chunk.
            {
                "id": "chatcmpl-rad-1",
                "provider": served_provider,
                "model": served_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": '{"path":'},
                                    "extra_content": {"google": {"thought_signature": sig_call_0}},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            # Index 1 is an unsigned parallel function call (standard Vertex shape).
            {
                "id": "chatcmpl-rad-1",
                "provider": served_provider,
                "model": served_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"b.py"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            # Later argument deltas for index 0 carry None, empty, and a second sig:
            # NONE of them may overwrite or concatenate onto sig_call_0.
            {
                "id": "chatcmpl-rad-1",
                "provider": served_provider,
                "model": served_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": '"a'},
                                    "extra_content": None,
                                },
                                {
                                    "index": 0,
                                    "function": {"arguments": ".py"},
                                    "extra_content": {"google": {"thought_signature": ""}},
                                },
                                {
                                    "index": 0,
                                    "function": {"arguments": '"}'},
                                    "extra_content": {
                                        "google": {"thought_signature": sig_call_0_second}
                                    },
                                },
                                {
                                    "index": 2,
                                    "function": {"arguments": '"c.py"}'},
                                    "extra_content": {
                                        "google": {"thought_signature": sig_call_2_late}
                                    },
                                },
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        ]
    )

    spec = _compat_spec(provider, requested_model)
    with caplog.at_level(logging.DEBUG):
        events = await _run_stream(sse, spec)
        end = next(e for e in events if isinstance(e, StreamEndEvent))
        assert end.served_provider == served_provider
        assert end.served_model == served_model

        assistant_msg = _message_from_compat_stream(events)
        assert [call.id for call in assistant_msg.tool_calls] == ["call_0", "call_1", "call_2"]

        # Persist to a real Transcript on disk, close, and reopen fresh.
        session_dir = tmp_path / f"sess-{provider}"
        transcript = Transcript(session_dir)
        try:
            await transcript.append_messages(
                [
                    Message.user("inspect repo"),
                    assistant_msg,
                    _tool_result("call_0", "read_file", "a"),
                    _tool_result("call_1", "read_file", "b"),
                    _tool_result("call_2", "read_file", "c"),
                ]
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

        # Exercise the real HTTP POST path on Turn 2 and inspect wire JSON.
        turn2_bodies: list[dict[str, Any]] = []
        turn2_sse = _sse_compat(
            [
                {
                    "id": "chatcmpl-rad-2",
                    "provider": served_provider,
                    "model": served_model,
                    "choices": [
                        {"index": 0, "delta": {"content": "all read"}, "finish_reason": "stop"}
                    ],
                }
            ]
        )

        def _turn2_handler(req: httpx.Request) -> httpx.Response:
            turn2_bodies.append(json.loads(req.content))
            return httpx.Response(
                200,
                content=turn2_sse,
                headers={"content-type": "text/event-stream"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_turn2_handler)) as http:
            turn2_client = OpenAICompatClient(_RADIENT_BASE_URL, http_client=http)
            _ = [
                e
                async for e in turn2_client.stream(
                    ChatRequest(model=spec, messages=reloaded, tools=[_sample_tool()]),
                    _RADIENT_API_KEY,
                )
            ]
        assert len(turn2_bodies) == 1
        body = turn2_bodies[0]

    replayed_calls = body["messages"][1]["tool_calls"]
    assert [c["id"] for c in replayed_calls] == ["call_0", "call_1", "call_2"]
    assert replayed_calls[0]["extra_content"] == {"google": {"thought_signature": sig_call_0}}
    assert "extra_content" not in replayed_calls[1]
    assert replayed_calls[2]["extra_content"] == {"google": {"thought_signature": sig_call_2_late}}
    assert "extra_content" not in body["messages"][1]
    assert "reasoning_details" not in body["messages"][1]

    # Raw signatures must never appear in any log record.
    for record in caplog.records:
        rendered = record.getMessage()
        assert sig_call_0 not in rendered
        assert sig_call_0_second not in rendered
        assert sig_call_2_late not in rendered


@pytest.mark.asyncio
async def test_radient_signed_text_delta_capture_and_replay_with_cache_markers() -> None:
    """Signed text-only assistant turns retain the first non-empty
    ``delta.extra_content.google.thought_signature`` and preserve it even when
    ``_message_cache_markers`` rewrites ``entry['content']`` to a block list."""
    sig_text = "VGV4dFBhcnRTaWduYXR1cmU=="
    sse = _sse_compat(
        [
            {
                "id": "chatcmpl-text-1",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [{"index": 0, "delta": {"content": "Hello "}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl-text-1",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "world",
                            "extra_content": {"google": {"thought_signature": sig_text}},
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-text-1",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "!",
                            "extra_content": {"google": {"thought_signature": "LATER_SIG=="}},
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        ]
    )
    spec = _compat_spec("radient", "auto")
    events = await _run_stream(sse, spec)
    assistant_msg = _message_from_compat_stream(events)
    assert assistant_msg.text == "Hello world!"

    scope = credential_scope(_RADIENT_API_KEY, None)
    body = OpenAICompatClient(_RADIENT_BASE_URL)._build_body(
        ChatRequest(
            model=spec,
            messages=[Message.user("hi"), assistant_msg],
            cache_markers="auto",
        ),
        scope=scope,
    )
    replayed = body["messages"][1]
    assert replayed["extra_content"] == {"google": {"thought_signature": sig_text}}
    # Confirm cache_control conversion on tail assistant text kept extra_content intact.
    assert isinstance(replayed["content"], list)
    assert replayed["content"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other_provider", ["openrouter", "openai", "together", "deepseek", "custom"]
)
async def test_extra_content_never_replays_on_non_radient_providers(other_provider: str) -> None:
    """Even when a non-Radient compat provider emits Vertex/Gemini provenance and
    passes endpoint/scope/visible checks, ``extra_content`` NEVER replays outside
    ``radient`` / ``radient-key``."""
    sig = "Tm9uUmFkaWVudFNpZ25hdHVyZQ=="
    base_url = f"https://{other_provider}.example.invalid/v1"
    api_key = "other-key"
    spec = _compat_spec(other_provider, "google/gemini-4-neon")
    sse = _sse_compat(
        [
            {
                "id": "chatcmpl-other-1",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "hi",
                            "extra_content": {"google": {"thought_signature": sig}},
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"a.py"}',
                                    },
                                    "extra_content": {"google": {"thought_signature": sig}},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        ]
    )
    events = await _run_stream(sse, spec, base_url=base_url, api_key=api_key)
    assistant_msg = _message_from_compat_stream(events)

    body = OpenAICompatClient(base_url)._build_body(
        ChatRequest(
            model=spec,
            messages=[
                Message.user("inspect"),
                assistant_msg,
                _tool_result("call_0", "read_file", "ok"),
            ],
        ),
        scope=credential_scope(api_key, None),
    )
    replayed = body["messages"][1]
    assert "extra_content" not in replayed
    assert "extra_content" not in replayed["tool_calls"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("served_provider", "served_model"),
    [
        ("togetherai", "deepseek/deepseek-v4.1-flash"),
        ("bedrock", "openai/gpt-6.1-terra"),
        ("Google AI Studio", "google/gemini-4-neon"),
        ("vertexai", "meta/muse-ember"),
        ("vertexai", "anthropic/claude-haiku-5.5"),
        (None, "google/gemini-4-neon"),
        ("vertexai", None),
        ("   ", "google/gemini-4-neon"),
        ("vertexai", "   "),
    ],
)
async def test_radient_extra_content_fails_closed_on_wrong_or_missing_provenance(
    served_provider: str | None,
    served_model: str | None,
) -> None:
    chunk: dict[str, Any] = {
        "id": "chatcmpl-bad-prov",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": "answer",
                    "extra_content": {"google": {"thought_signature": "U0lH"}},
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"x"}'},
                            "extra_content": {"google": {"thought_signature": "U0lH"}},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    if served_provider is not None:
        chunk["provider"] = served_provider
    if served_model is not None:
        chunk["model"] = served_model

    spec = _compat_spec("radient", "auto")
    events = await _run_stream(_sse_compat([chunk]), spec)
    assistant_msg = _message_from_compat_stream(events)

    body = OpenAICompatClient(_RADIENT_BASE_URL)._build_body(
        ChatRequest(
            model=spec,
            messages=[
                Message.user("inspect"),
                assistant_msg,
                _tool_result("call_0", "read_file", "ok"),
            ],
        ),
        scope=credential_scope(_RADIENT_API_KEY, None),
    )
    replayed = body["messages"][1]
    assert "extra_content" not in replayed
    assert "extra_content" not in replayed["tool_calls"][0]


@pytest.mark.asyncio
async def test_radient_extra_content_fails_closed_on_tampered_provenance() -> None:
    sig = "VmFsaWRTaWduYXR1cmU=="
    sse = _sse_compat(
        [
            {
                "id": "chatcmpl-tamper",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"a.py"}',
                                    },
                                    "extra_content": {"google": {"thought_signature": sig}},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        ]
    )
    spec = _compat_spec("radient", "auto")
    events = await _run_stream(sse, spec)
    msg = _message_from_compat_stream(events)
    scope = credential_scope(_RADIENT_API_KEY, None)

    def _replay_call(
        candidate: Message,
        *,
        replay_spec: ModelSpec = spec,
        base_url: str = _RADIENT_BASE_URL,
        replay_scope: str | None = scope,
    ) -> dict[str, Any]:
        body = OpenAICompatClient(base_url)._build_body(
            ChatRequest(
                model=replay_spec,
                messages=[
                    Message.user("go"),
                    candidate,
                    _tool_result("call_0", "read_file", "ok"),
                ],
            ),
            scope=replay_scope,
        )
        return body["messages"][1]["tool_calls"][0]

    # Edited tool arguments break visible_fingerprint.
    edited = msg.model_copy(
        update={
            "tool_calls": [ToolCall(id="call_0", name="read_file", arguments={"path": "edited.py"})]
        }
    )
    assert "extra_content" not in _replay_call(edited)
    # Different credential scope.
    assert "extra_content" not in _replay_call(
        msg, replay_scope=credential_scope("different-key", None)
    )
    # Different endpoint.
    assert "extra_content" not in _replay_call(msg, base_url="https://other.radienthq.com/v1")
    # Different model route (cross-provider leakage blocked).
    assert "extra_content" not in _replay_call(msg, replay_spec=_compat_spec("openrouter", "auto"))
    # Incomplete stop_reason fails closed.
    for bad_stop in ("error", "aborted", "length"):
        assert "extra_content" not in _replay_call(msg.model_copy(update={"stop_reason": bad_stop}))
    # Tampered persisted sentinel is never sent back to agent-server.
    tampered_payload = copy.deepcopy(msg.provider_payload)
    assert tampered_payload is not None
    tampered_payload["native_replay"]["items"][0]["tool_call_extra_content"][0] = {
        "google": {"thought_signature": "skip_thought_signature_validator"}
    }
    assert "extra_content" not in _replay_call(
        msg.model_copy(update={"provider_payload": tampered_payload})
    )


@pytest.mark.asyncio
async def test_never_emits_dual_extra_content_and_reasoning_details_on_same_message() -> None:
    """``agent-server`` returns 400 if a message carries both ``extra_content``
    and ``reasoning_details``. When ``extra_content`` attaches, ``reasoning_details``
    is suppressed even if an explicit single-upstream constraint matches."""
    details = [
        {
            "type": "reasoning.encrypted",
            "index": 0,
            "id": "sig_1",
            "format": "google-gemini-v1",
            "data": "RU5DUllQVEVE",
        }
    ]
    sse = _sse_compat(
        [
            {
                "id": "chatcmpl-dual",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_details": details,
                            "content": "done",
                            "extra_content": {"google": {"thought_signature": "RVhUUkE="}},
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ]
    )
    spec = _compat_spec("radient", "google/gemini-4-neon")
    events = await _run_stream(sse, spec)
    msg = _message_from_compat_stream(events)
    scope = credential_scope(_RADIENT_API_KEY, None)

    client = OpenAICompatClient(
        _RADIENT_BASE_URL,
        openrouter_provider_preferences={"only": ["vertexai"]},
    )
    body = client._build_body(
        ChatRequest(model=spec, messages=[Message.user("hi"), msg, Message.user("next")]),
        scope=scope,
    )
    replayed = body["messages"][1]
    assert replayed["extra_content"] == {"google": {"thought_signature": "RVhUUkE="}}
    assert "reasoning_details" not in replayed

    # Also guard multi-item native_replay where item 0 sets reasoning_details
    # and item 1 attaches extra_content.
    multi_payload = copy.deepcopy(msg.provider_payload)
    assert multi_payload is not None
    multi_payload["native_replay"]["items"] = [
        {"reasoning_details": details, "served_provider": "vertexai"},
        {
            "extra_content": {"google": {"thought_signature": "RVhUUkE="}},
            "served_provider": "vertexai",
            "served_model": "google/gemini-4-neon",
        },
    ]
    body_multi = client._build_body(
        ChatRequest(
            model=spec,
            messages=[
                Message.user("hi"),
                msg.model_copy(update={"provider_payload": multi_payload}),
                Message.user("next"),
            ],
        ),
        scope=scope,
    )
    replayed_multi = body_multi["messages"][1]
    assert replayed_multi["extra_content"] == {"google": {"thought_signature": "RVhUUkE="}}
    assert "reasoning_details" not in replayed_multi


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["tool_delta", "message_delta", "repeated_tool_delta"])
async def test_thought_signature_charges_stream_envelope_before_retaining(
    location: str,
) -> None:
    """Oversized ``thought_signature`` hits ``StreamOutputEnvelopeExceeded``
    before retaining or forwarding tool call deltas."""
    # max_output_tokens=1 -> STREAM_OUTPUT_BYTES_PER_TOKEN = 128 bytes limit.
    spec = _compat_spec("radient", "auto", max_output_tokens=1)
    if location == "tool_delta":
        chunks = [
            {
                "id": "chatcmpl-env-1",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "function": {"name": "read_file", "arguments": "{}"},
                                    "extra_content": {"google": {"thought_signature": "A" * 200}},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        ]
    elif location == "message_delta":
        chunks = [
            {
                "id": "chatcmpl-env-2",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "hi",
                            "extra_content": {"google": {"thought_signature": "B" * 200}},
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ]
    else:
        chunks = [
            {
                "id": "chatcmpl-env-3",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_0",
                                    "function": {"name": "f", "arguments": "{"},
                                    "extra_content": {"google": {"thought_signature": "SMALL"}},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-env-3",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": "}"},
                                    "extra_content": {"google": {"thought_signature": "C" * 200}},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        ]

    forwarded_tool_deltas: list[StreamToolCallDelta] = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                content=_sse_compat(chunks),
                headers={"content-type": "text/event-stream"},
            )
        )
    ) as http:
        client = OpenAICompatClient(_RADIENT_BASE_URL, http_client=http)
        with pytest.raises(StreamOutputEnvelopeExceeded):
            async for event in client.stream(
                ChatRequest(model=spec, messages=[Message.user("hi")]),
                _RADIENT_API_KEY,
            ):
                if isinstance(event, StreamToolCallDelta):
                    forwarded_tool_deltas.append(event)

    if location == "tool_delta":
        assert forwarded_tool_deltas == []


@pytest.mark.asyncio
async def test_sse_keepalive_comments_and_radient_routed_headers_pass_cleanly() -> None:
    """SSE ``: keep-alive`` comments (LF and CRLF) and ``X-Radient-Routed-*`` /
    ``X-Radient-Resolved-Effort`` response headers must not break streaming."""
    sse = _sse_compat(
        [
            {
                "id": "chatcmpl-ka",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [{"index": 0, "delta": {"content": "hello "}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl-ka",
                "provider": "vertexai",
                "model": "google/gemini-4-neon",
                "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}],
            },
        ],
        prefix=": keep-alive\n\n",
        between=": keep-alive\r\n\r\n",
    )
    events = await _run_stream(
        sse,
        _compat_spec("radient", "auto"),
        headers={
            "X-Radient-Routed-Model": "google/gemini-4-neon",
            "X-Radient-Routed-Provider": "vertexai",
            "X-Radient-Routed-Tier": "most_capable",
            "X-Radient-Resolved-Effort": "medium",
        },
    )
    msg = _message_from_compat_stream(events)
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    assert msg.text == "hello world"
    assert end.stop_reason == "stop"
    assert end.served_provider == "vertexai"
    assert end.served_model == "google/gemini-4-neon"


def test_radient_tool_choice_none_and_cache_control_semantics() -> None:
    """``radient/auto`` keeps ``tool_choice='none'`` and explicit ``cache_control``
    (server strips/adapts per active tier); explicit ``radient/google/gemini-4-neon``
    suppresses ``cache_control`` and remaps ``tool_choice='none'`` to ``'auto'``."""
    client = OpenAICompatClient(_RADIENT_BASE_URL)
    tool = _sample_tool()

    auto_body = client._build_body(
        ChatRequest(
            model=_compat_spec("radient", "auto"),
            system_blocks=["sys1", "sys2", "sys3"],
            messages=[Message.user("hi")],
            tools=[tool],
            tool_choice="none",
            cache_markers="auto",
        )
    )
    assert auto_body["tool_choice"] == "none"
    assert isinstance(auto_body["messages"][0]["content"], list)
    assert auto_body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}

    neon_body = client._build_body(
        ChatRequest(
            model=_compat_spec("radient", "google/gemini-4-neon"),
            system_blocks=["sys1", "sys2", "sys3"],
            messages=[Message.user("hi")],
            tools=[tool],
            tool_choice="none",
            cache_markers="auto",
        )
    )
    assert neon_body["tool_choice"] == "auto"
    assert neon_body["messages"][0]["content"] == "sys1"


@pytest.mark.parametrize("provider", ["radient", "radient-key"])
@pytest.mark.parametrize("rung", _RADIENT_FULL_LADDER)
def test_radient_router_effort_ladder_emits_all_eight_rungs(provider: str, rung: str) -> None:
    """Both ``radient/auto`` and ``radient-key/auto`` expose all 8 rungs, seed
    ``auto``, and emit every rung verbatim as ``body['reasoning_effort']``."""
    spec = configure_mod.build_model_spec(provider, "auto")
    assert spec.reasoning_efforts == _RADIENT_FULL_LADDER
    assert spec.reasoning_effort == "auto"

    chosen = spec.model_copy(update={"reasoning_effort": rung})
    body = OpenAICompatClient(_RADIENT_BASE_URL)._build_body(
        ChatRequest(model=chosen, messages=[Message.user("hi")])
    )
    assert body["reasoning_effort"] == rung


def test_radient_explicit_gemini_4_neon_live_models_effort_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit ``radient/google/gemini-4-neon`` adopts ``reasoning.supported_efforts``
    from Radient's live ``/v1/models`` row without hardcoding an unverified reseller row."""
    live_row = discovery.DiscoveredModel(
        id="google/gemini-4-neon",
        reasoning_efforts=("low", "medium", "high", "xhigh"),
    )
    monkeypatch.setattr(
        configure_mod,
        "_listing_effort",
        lambda provider, model_id: (
            live_row.reasoning_efforts
            if provider == "radient" and model_id == "google/gemini-4-neon"
            else None
        ),
    )
    spec = configure_mod.build_model_spec("radient", "google/gemini-4-neon")
    assert spec.reasoning_efforts == ("low", "medium", "high", "xhigh")
    assert spec.reasoning_effort is None
    for rung in ("low", "medium", "high", "xhigh"):
        body = OpenAICompatClient(_RADIENT_BASE_URL)._build_body(
            ChatRequest(
                model=spec.model_copy(update={"reasoning_effort": rung}),
                messages=[Message.user("hi")],
            )
        )
        assert body["reasoning_effort"] == rung
