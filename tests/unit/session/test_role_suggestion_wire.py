"""Real Session/task -> OpenRouter wire; requests cannot escape loopback."""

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

SUGGESTED = "openai/gpt-5-mini"
DEFAULT = "openai/gpt-5-nano"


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
            assert start.split()[:2] == ["POST", "/api/v1/chat/completions"]
            fields = dict(line.split(":", 1) for line in headers)
            length = next(
                int(value) for key, value in fields.items() if key.lower() == "content-length"
            )
            data = json.loads(await reader.readexactly(length))
            model = data["model"]
            status = 403 if model == SUGGESTED and mode != "partial" else 200
            # The parent may name the conversation asynchronously. It is not
            # the child's turn; keep only the actual suggested/default routes.
            if model in {SUGGESTED, DEFAULT}:
                received.append((model, data.get("reasoning_effort"), status))
            if status == 403:
                if mode == "cancel":
                    sent.set()
                    await release.wait()
                error = {"message": "fixture model access denied"}
                if mode == "safety":
                    error["code"] = "content_policy_violation"
                body = json.dumps({"error": error}).encode()
                content_type = "application/json"
            else:
                choice = {"index": 0, "delta": {"role": "assistant", "content": "served offline"}}
                frames: list[dict[str, Any]] = [{"id": "fixture", "choices": [choice]}]
                if mode == "partial" and model == SUGGESTED:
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
                assert request.url.host == "openrouter.ai", request.url.host
                request.url = request.url.copy_with(scheme="http", host="127.0.0.1", port=port)
                return await super().handle_async_request(request)

        async with httpx.AsyncClient(transport=LoopbackOnly(), trust_env=False, timeout=5) as http:
            yield http, received


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["default", "configured", "explicit", "safety", "partial", "cancel"]
)
async def test_first_wire_access_denial_uses_only_the_authorized_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_model_choice_config(config, {"hi": {"model": f"openrouter/{DEFAULT}", "effort": "low"}})
    agents = AgentRegistry(config)
    write_profile(
        agents,
        AgentParams(op="create", name="wire-role", instructions="Answer.", effort="hi"),
        creating=True,
        scope="global",
    )
    auth = AuthStore(config / "auth.db", config_dir=config)
    auth.set_runtime_api_key("openrouter", "synthetic-wire-credential")
    # Eligibility is intentionally known ahead of time. The failure under test
    # must happen in the real adapter's POST, not during catalogue discovery.
    monkeypatch.setattr(
        "local_operator.mobile.peer_model.validate_peer_selection", build_model_spec
    )
    chain = {f"openrouter/{SUGGESTED}": [f"openrouter/{DEFAULT}"]} if mode == "configured" else {}
    settings = {"retry": {"maxRetries": 0, "fallbackChains": chain}}
    notices: list[str] = []

    sent, release = asyncio.Event(), asyncio.Event()
    async with _upstream(mode, sent, release) as (http, received):
        stream = create_stream_fn(
            auth, settings, session_id="wire-root", http_client=http, use_auto_effort=False
        )
        session = Session(
            model=build_model_spec("openrouter", "openai/gpt-4.1-mini"),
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

        try:
            prior = await task()
            assert prior.status == "completed", prior.error_text
            assert received == [(DEFAULT, "low", 200)]
            received.clear()
            write_profile(
                agents,
                AgentParams(
                    op="update",
                    name="wire-role",
                    suggested_model=f"openrouter/{SUGGESTED}",
                    suggested_effort="high",
                ),
                creating=False,
                scope="global",
            )
            job = await task(
                cancel=mode == "cancel",
                **({"model": f"openrouter/{SUGGESTED}"} if mode == "explicit" else {}),
            )
            if mode in {"default", "configured"}:
                assert job.status == "completed", job.error_text
                assert received == [
                    (SUGGESTED, "high", 403),
                    (DEFAULT, "low" if mode == "default" else None, 200),
                ]
                assert job.model_label == f"openrouter/{DEFAULT}"
                if mode == "default":
                    assert "denied model access (HTTP 403)" in job.model_fallback_reason
                    assert any(
                        "denied model access" in note
                        and "gpt-5-mini" in note
                        and "gpt-5-nano" in note
                        for note in notices
                    )
            else:
                assert job.status == ("cancelled" if mode == "cancel" else "failed")
                assert [(model, status) for model, _, status in received] == [
                    (SUGGESTED, 200 if mode == "partial" else 403)
                ]
        finally:
            await session.dispose()
            await stream.close()
            auth.close()
