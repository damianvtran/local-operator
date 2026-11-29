"""Real Session/task -> provider wire; requests cannot escape loopback."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.agents import AgentRegistry
from local_operator.harness.types import AgentEvent, NoticeEvent
from local_operator.model.configure import build_model_spec, create_stream_fn
from local_operator.providers.auth_store import AuthStore
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools.agent_tool import AgentParams, write_profile
from local_operator.tools.builtin import execute_task
from tests.unit.session.test_pinned_subagent_model import (
    wait_for,
    write_model_choice_config,
)

PARENT = "openai/gpt-4.1-mini"
SUGGESTED = "openai/gpt-5-mini"
DEFAULT = "openai/gpt-5-nano"
HOP = "openai/gpt-4.1"
CROSS_VENDOR = "anthropic/claude-sonnet-4.6"
SAFETY_DEFAULT = "deepseek-chat"
BEDROCK = "us.anthropic.claude-sonnet-4-6"
WIRE_HOSTS = {"openrouter.ai", "bedrock-runtime.us-west-2.amazonaws.com", "api.deepseek.com"}
SSE_ERRORS = {"partial", "safety-sse", "safety-chain"}
AVAILABLE_DENIALS = {"no-endpoint", "typed-missing", "bedrock-model"}
TODO_CALL = {
    "index": 0,
    "id": "todo-1",
    "type": "function",
    "function": {"name": "todo", "arguments": '{"op":"view"}'},
}
DENIALS = {
    "auth401": (401, {"message": "invalid API key"}),
    "auth403": (403, {"message": "Permission denied: invalid API key for model endpoint"}),
    "bedrock-model": (403, {"message": "You don't have access to the model with this ID."}),
    "bedrock-auth": (403, {"message": "Invalid API Key format: Base64 decoding failed"}),
    "no-endpoint": (404, {"message": f"No endpoints found for {SUGGESTED}."}),
    "typed-missing": (404, {"code": "model_not_found", "message": "Not available"}),
    "request400": (400, {"message": "Invalid request."}),
    "request404": (404, {"message": f"No endpoints found for {SUGGESTED} that support tool use."}),
}


@asynccontextmanager
async def _upstream(
    mode: str,
    sent: asyncio.Event,
    release: asyncio.Event,
) -> AsyncIterator[tuple[httpx.AsyncClient, list[tuple[str, Any, int]]]]:
    received: list[tuple[str, Any, int]] = []

    async def reply(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode().removesuffix("\r\n\r\n")
            start, *headers = head.splitlines()
            method, path, _ = start.split()
            bedrock = path.startswith(f"/model/{BEDROCK}/")
            assert method == "POST" and (
                bedrock or path in {"/api/v1/chat/completions", "/v1/chat/completions"}
            )
            fields = dict(line.split(":", 1) for line in headers)
            length = next(
                int(value) for key, value in fields.items() if key.lower() == "content-length"
            )
            data = json.loads(await reader.readexactly(length))
            model = BEDROCK if bedrock else data["model"]
            error: dict[str, Any] = {"message": "fixture model access denied"}
            status, tool_call = 200, False
            if model in {SUGGESTED, BEDROCK} and mode not in SSE_ERRORS:
                status, error = DENIALS.get(mode, (403, error))
            if mode.startswith("batch") and model in {DEFAULT, HOP}:
                result = next((m for m in data["messages"] if m["role"] == "tool"), None)
                if result:
                    assert result["tool_call_id"] == "todo-1"
                    assert "No todos recorded" in json.dumps(result["content"]), result
                    if model == DEFAULT and mode != "batch-healthy":
                        status, error = 429, {"message": "fixture rate limited"}
                elif model == DEFAULT:
                    tool_call = True
                    if mode == "batch-no-recursion" and received and received[0][0] == SUGGESTED:
                        status, error = 400, {"message": "Invalid request."}
            # Exclude the unrelated parent title; count every other request.
            if model != PARENT:
                effort = data.get("output_config", data).get(
                    "effort" if bedrock else "reasoning_effort"
                )
                received.append((model, effort, status))
            if status >= 400:
                if mode == "cancel":
                    sent.set()
                    await release.wait()
                if mode == "safety":
                    error["code"] = "content_policy_violation"
                body = json.dumps(
                    {"__type": "AccessDeniedException", **error} if bedrock else {"error": error}
                ).encode()
                content_type = "application/json"
            else:
                choice = {"index": 0, "delta": {"role": "assistant", "content": "served offline"}}
                frames: list[dict[str, Any]] = [{"id": "fixture", "choices": [choice]}]
                if mode.startswith("safety-") and model == SUGGESTED:
                    # Match the HTTP refusal: only the structured field says
                    # policy, and no StreamStartEvent preceded this frame.
                    frames = [{"error": {**error, "code": 403, "type": "content_policy_violation"}}]
                elif tool_call:
                    choice.update(delta={"tool_calls": [TODO_CALL]}, finish_reason="tool_calls")
                elif mode == "partial" and model == SUGGESTED:
                    frames.append(
                        {"error": {"code": 403, "message": "fixture model access denied"}}
                    )
                else:
                    choice["finish_reason"] = "stop"
                body = b"".join(
                    b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames
                )
                body += b"data: [DONE]\n\n"
                content_type = "text/event-stream"
            writer.write(
                f"HTTP/1.1 {status} Fixture\r\nContent-Type: {content_type}\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(reply, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]

        class LoopbackOnly(httpx.AsyncHTTPTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                assert request.url.host in WIRE_HOSTS, request.url.host
                request.url = request.url.copy_with(scheme="http", host="127.0.0.1", port=port)
                return await super().handle_async_request(request)

        async with httpx.AsyncClient(transport=LoopbackOnly(), trust_env=False, timeout=5) as http:
            yield http, received


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "default",
        "configured",
        "explicit",
        "safety",
        "safety-sse",
        "safety-chain",
        "partial",
        "cancel",
        *DENIALS,
        "batch",
        "batch-healthy",
        "batch-no-recursion",
        "batch-strict",
    ],
)
async def test_first_wire_access_denial_uses_only_the_authorized_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    safety_cross_provider = mode in {"safety", "safety-sse", "safety-chain"}
    default = SAFETY_DEFAULT if safety_cross_provider else DEFAULT
    old = f"deepseek/{default}" if safety_cross_provider else f"openrouter/{default}"
    depth = None if safety_cross_provider else "low"
    write_model_choice_config(config, {"hi": {"model": old, "effort": depth}})
    tier_config = (config / "config.yml").read_bytes()
    agents = AgentRegistry(config)
    write_profile(
        agents,
        AgentParams(
            op="create", name="wire-role", instructions="Answer.", effort="hi", tools=["todo"]
        ),
        creating=True,
        scope="global",
    )
    auth = AuthStore(config / "auth.db", config_dir=config)
    auth.set_runtime_api_key("openrouter", "synthetic-wire-credential")
    if safety_cross_provider:
        auth.set_runtime_api_key("deepseek", "synthetic-wire-credential")
    # Eligibility is intentionally known ahead of time. The failure under test
    # must happen in the real adapter's POST, not during catalogue discovery.
    monkeypatch.setattr(
        "local_operator.mobile.peer_model.validate_peer_selection", build_model_spec
    )
    suggestion = f"openrouter/{SUGGESTED}"
    if mode.startswith("bedrock-"):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "synthetic-bedrock-bearer")
        auth.set_runtime_api_key("bedrock", "bedrock://env-bearer?region=us-west-2")
        suggestion = f"bedrock/{BEDROCK}"
    chain: dict[str, list[str]] = {}
    if mode in {"configured", "safety-chain"}:
        chain[suggestion] = [old]
    if mode.startswith("batch"):
        hops = [CROSS_VENDOR, SUGGESTED] if mode == "batch-strict" else [HOP]
        chain[old] = [f"openrouter/{hop}" for hop in hops]
    pin_policy = "same-family" if mode == "batch-strict" else "cross-family"
    settings = {"retry": {"maxRetries": 0, "pinnedFallback": pin_policy, "fallbackChains": chain}}
    notices: list[str] = []

    sent, release = asyncio.Event(), asyncio.Event()
    async with _upstream(mode, sent, release) as (http, received):
        stream = create_stream_fn(
            auth, settings, session_id="wire-root", http_client=http, use_auto_effort=False
        )
        session = Session(
            model=build_model_spec("openrouter", PARENT),
            stream_fn=stream,
            tools=[],
            transcript=Transcript(config / "sessions" / "wire-root"),
            system_blocks_provider=lambda: ["stable"],
            agent_registry=agents,
        )

        def record(event: AgentEvent) -> None:
            if isinstance(event, NoticeEvent):
                notices.append(event.text)

        session.subscribe(record)

        async def task(*, cancel: bool = False, **override: str):
            result = await execute_task(
                "wire-call",
                {"agent": "wire-role", "label": "wire", "prompt": "Wire test.", **override},
                None,
                None,
                session._build_tool_context(),
            )
            assert not result.is_error and result.details is not None, result.content
            job_id = result.details["jobs"][0]["job_id"]
            job = session.jobs.get(job_id)
            assert job is not None
            if cancel:
                try:
                    await asyncio.wait_for(sent.wait(), timeout=5)
                    cancelled = await session.subagent_comms.cancel(job_id)
                    assert cancelled.outcome == "cancelled", cancelled
                finally:
                    release.set()
            await wait_for(lambda: job.status in ("completed", "failed", "cancelled"), timeout=10)
            return job

        def assert_wire(expected: list[tuple[str, Any, int]]) -> None:
            print(f"{mode}: {received!r}")
            assert received == expected

        later = [(default, depth, 200)]
        if mode == "batch-healthy":
            later += [(DEFAULT, "low", 200)]
        elif mode.startswith("batch"):
            later += [(DEFAULT, "low", 429)]
            if mode != "batch-strict":
                later += [(HOP, None, 200)]
        try:
            prior = await task()
            assert prior.status == (
                "failed" if mode == "batch-strict" else "completed"
            ), prior.error_text
            # The unset route may ask Mini as a configured hop. A later walk
            # with an already-refused suggestion must skip that entry too.
            assert_wire(later + ([(SUGGESTED, "low", 403)] if mode == "batch-strict" else []))
            received.clear()
            write_profile(
                agents,
                AgentParams(
                    op="update",
                    name="wire-role",
                    suggested_model=suggestion,
                    suggested_effort="high",
                ),
                creating=False,
                scope="global",
            )
            job = await task(
                cancel=mode == "cancel",
                **({"model": suggestion} if mode == "explicit" else {}),
            )
            print(
                f"{mode}: job {job.status}, serving {job.model_label}, reason {job.model_fallback_reason!r}"
            )
            selected = BEDROCK if mode.startswith("bedrock-") else SUGGESTED
            status = DENIALS.get(mode, (403, {}))[0]
            if mode in SSE_ERRORS:
                status = 200
            first = (selected, None if mode == "explicit" else "high", status)
            if mode in AVAILABLE_DENIALS or mode in {
                "default",
                "configured",
                "batch",
                "batch-healthy",
            }:
                assert_wire([first, *([(DEFAULT, None, 200)] if mode == "configured" else later)])
                assert job.status == "completed", job.error_text
                assert job.model_label == f"openrouter/{HOP if mode == 'batch' else DEFAULT}"
                if mode == "default":
                    assert "denied model access (HTTP 403)" in job.model_fallback_reason
                    assert any(
                        "denied model access" in note
                        and "gpt-5-mini" in note
                        and "gpt-5-nano" in note
                        for note in notices
                    )
            else:
                expected: list[tuple[str, Any, int]] = [first]
                if mode == "batch-no-recursion":
                    expected += [(DEFAULT, "low", 400)]
                elif mode == "batch-strict":
                    expected += later
                    assert job.error_text and "same family only" in job.error_text
                assert_wire(expected)
                assert job.status == ("cancelled" if mode == "cancel" else "failed")
                if mode != "batch-strict":
                    assert not any("role suggestion skipped" in note for note in notices)
                if safety_cross_provider:
                    assert job.error_text and "fixture model access denied" in job.error_text
            assert (config / "config.yml").read_bytes() == tier_config
        finally:
            await session.dispose()
            await stream.close()
            auth.close()
