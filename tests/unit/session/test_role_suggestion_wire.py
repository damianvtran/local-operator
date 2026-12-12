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
from local_operator.harness.jobs import AsyncJob, humanize_subagent_label
from local_operator.harness.types import ModelSpec
from local_operator.model.configure import (
    ModelSelectionRefused,
    build_model_spec,
    create_stream_fn,
)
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
SUGGESTION_PICK = f"openrouter/{SUGGESTED}"
DEFAULT_PICK = f"openrouter/{DEFAULT}"
WirePost = tuple[str, str | None, int]

# Launch normalization (#5163) stores the natural label, so the wake notice
# interpolates 'Wire', not the authored slug 'wire'. Derive the expected
# form through the product's own humanizer so this tracks the invariant
# (notified under the normalized label) rather than a hardcoded spelling.
_WIRE_LABEL = humanize_subagent_label("wire")
_WIRE_WAKE_PREFIX = f"background job '{_WIRE_LABEL}' "


def _is_parent_wake(model: str, last: dict[str, Any]) -> bool:
    # A job result can start an independent parent turn. Match the notification,
    # not just the model: a delegated retry could inherit that same parent model.
    if model != PARENT or last["role"] != "user":
        return False
    content = last.get("content")
    # The compatible adapter flattens text-only content but can also send blocks.
    text_parts: list[object]
    if isinstance(content, str):
        text_parts = [content]
    elif isinstance(content, list):
        text_parts = [part.get("text") for part in content if isinstance(part, dict)]
    else:
        return False
    return any(isinstance(text, str) and text.startswith(_WIRE_WAKE_PREFIX) for text in text_parts)


@asynccontextmanager
async def _upstream(
    deny_suggestion: bool,
) -> AsyncIterator[tuple[httpx.AsyncClient, list[WirePost], list[dict[str, Any]]]]:
    received: list[WirePost] = []
    parent_wakes: list[dict[str, Any]] = []

    async def reply(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode().removesuffix("\r\n\r\n")
            start, *headers = head.splitlines()
            method, path, _ = start.split()
            assert method == "POST" and path == "/api/v1/chat/completions"
            fields = dict(line.split(":", 1) for line in headers)
            length = next(
                int(value) for key, value in fields.items() if key.lower() == "content-length"
            )
            data = json.loads(await reader.readexactly(length))
            model = data["model"]
            status = 403 if deny_suggestion and model == SUGGESTED else 200
            last = data["messages"][-1]
            if _is_parent_wake(model, last):
                parent_wakes.append(last)
            else:
                received.append((model, data.get("reasoning_effort"), status))
            if status == 403:
                body = b'{"error":{"message":"fixture model access denied"}}'
                content_type = "application/json"
            else:
                choice = {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "served offline"},
                    "finish_reason": "stop",
                }
                frame = {"id": "fixture", "choices": [choice]}
                body = b"data: " + json.dumps(frame).encode() + b"\n\ndata: [DONE]\n\n"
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
            yield http, received, parent_wakes


@pytest.mark.parametrize("plain", [True, False], ids=["string", "text-blocks"])
def test_parent_wake_classifier_keeps_inherited_child_posts(plain: bool) -> None:
    def message(text: str, role: str = "user") -> dict[str, Any]:
        return {"role": role, "content": text if plain else [{"type": "text", "text": text}]}

    notice = f"background job '{_WIRE_LABEL}' completed:\nserved offline"
    assert _is_parent_wake(PARENT, message(notice))
    assert not _is_parent_wake(PARENT, message("Wire test."))
    assert not _is_parent_wake(PARENT, message(f"Continue wire test.\n{notice}"))
    assert not _is_parent_wake(PARENT, message(notice, role="assistant"))
    assert not _is_parent_wake(SUGGESTED, message(notice))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["selection", "denied-no-hop", "denied-bare-hop", "denied-depth-hop"]
)
async def test_role_suggestion_stops_at_the_dispatch_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_model_choice_config(config, {"hi": {"model": DEFAULT_PICK, "effort": "low"}})
    tier_config = (config / "config.yml").read_bytes()
    agents = AgentRegistry(config)
    write_profile(
        agents,
        AgentParams(op="create", name="wire-role", instructions="Answer.", effort="hi"),
        creating=True,
        scope="global",
    )

    def save_suggestion(selector: str, depth: str) -> None:
        write_profile(
            agents,
            AgentParams(
                op="update", name="wire-role", suggested_model=selector, suggested_effort=depth
            ),
            creating=False,
            scope="global",
        )

    # Only the catalogue result is synthetic. A known absence happens before
    # the POST; an eligible suggestion may still be refused by the real adapter.
    unavailable = False

    def validate(provider: str, model_id: str) -> ModelSpec:
        if unavailable and model_id == SUGGESTED:
            raise ModelSelectionRefused("model_unknown", "synthetic catalogue absence")
        return build_model_spec(provider, model_id)

    monkeypatch.setattr("local_operator.mobile.peer_model.validate_peer_selection", validate)
    chain: dict[str, list[Any]] = {}
    if mode == "denied-bare-hop":
        chain[SUGGESTION_PICK] = [DEFAULT_PICK]
    elif mode == "denied-depth-hop":
        chain[SUGGESTION_PICK] = [{"provider": "openrouter", "model": DEFAULT, "effort": "medium"}]
    settings = {
        "retry": {"maxRetries": 0, "pinnedFallback": "cross-family", "fallbackChains": chain}
    }
    auth = AuthStore(config / "auth.db", config_dir=config)
    auth.set_runtime_api_key("openrouter", "synthetic-wire-credential")

    async with _upstream(mode != "selection") as (http, received, parent_wakes):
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
            # Without an explicit cwd the children inherit the process cwd (the
            # developer checkout), and every FAILED child takes a forced
            # WipCheckpointer snapshot: `git add -A` over ~19.5k files into a
            # fresh index (~1.2 s each, 2-3 per denied mode, far longer under
            # shared-host disk load), which pushed `settled` past its 10 s bound.
            # A dirty checkout would also get refs/lop/wip/* commits. Same fix
            # as test_launch_subagent.make_session.
            cwd=str(tmp_path),
        )

        async def settled(job_id: str) -> AsyncJob:
            job = session.jobs.get(job_id)
            assert job is not None
            await wait_for(lambda: job.status in ("completed", "failed", "cancelled"), timeout=10)
            return job

        async def task(**override: str) -> tuple[AsyncJob, str]:
            result = await execute_task(
                "wire-call",
                {"agent": "wire-role", "label": "wire", "prompt": "Wire test.", **override},
                None,
                None,
                session._build_tool_context(),
            )
            assert not result.is_error and result.details is not None, result.content
            return await settled(result.details["jobs"][0]["job_id"]), str(result.content)

        async def resume(job: AsyncJob) -> AsyncJob:
            job_id, error = await session.subagent_comms.resume_async(job.id, "Continue wire test.")
            assert error is None and job_id is not None, error
            return await settled(job_id)

        def assert_wire(label: str, job: AsyncJob, *expected: WirePost) -> None:
            print(f"{label}: {received!r}; {job.status} on {job.model_label}")
            assert received == list(expected)
            assert job.status == (
                "completed" if expected[-1][2] == 200 else "failed"
            ), job.error_text
            assert job.model_label == f"openrouter/{expected[-1][0]}"
            received.clear()

        try:
            prior, _ = await task()
            # Observe the real follow-up POST before checking its exclusion;
            # settling the child alone does not guarantee the parent has sent it.
            await wait_for(lambda: bool(parent_wakes), timeout=10)
            print(f"excluded parent wake: {parent_wakes[0]!r}")
            assert_wire("unset", prior, (DEFAULT, "low", 200))
            save_suggestion(SUGGESTION_PICK, "high")
            job, _ = await task()
            assert job.model_selection_source == "role_suggestion"
            if mode != "selection":
                # An explicit chain is the only authority to reach Nano here.
                # It has the same effort as the pre-existing exact pin's hop,
                # not the suggested high or the role tier's independent low.
                depth = "medium" if mode == "denied-depth-hop" else None
                hop: list[WirePost] = [(DEFAULT, depth, 200)] if chain else []
                assert_wire(mode, job, (SUGGESTED, "high", 403), *hop)
                if chain:
                    assert job.model_fallback_reason
                else:
                    assert job.error_text and "fixture model access denied" in job.error_text
                    assert not job.model_fallback_reason
                assert not job.model_selection_note
                exact, _ = await task(model=SUGGESTION_PICK)
                assert_wire(f"{mode} exact-pin control", exact, (SUGGESTED, None, 403), *hop)
            else:
                assert_wire("preference", job, (SUGGESTED, "high", 200))
                resumed = await resume(job)
                assert_wire("resume", resumed, (SUGGESTED, "high", 200))
                exact, _ = await task(model=SUGGESTION_PICK)
                assert_wire("exact override", exact, (SUGGESTED, None, 200))
                tier, _ = await task(effort="hi")
                assert_wire("hi override", tier, (DEFAULT, "low", 200))
                unavailable = True
                skipped, receipt = await task()
                assert_wire("known unavailable", skipped, (DEFAULT, "low", 200))
                assert "skipped role suggestion" in receipt and SUGGESTION_PICK in receipt
                assert "this provider doesn't offer the model here" in receipt
                print(f"known-unavailable receipt: {skipped.model_selection_note}")
                unavailable = False
                save_suggestion("inherit", "inherit")
                cleared, _ = await task()
                assert_wire("cleared", cleared, (DEFAULT, "low", 200))
                assert_wire("resume after clear", await resume(resumed), (DEFAULT, "low", 200))
            assert (config / "config.yml").read_bytes() == tier_config
        finally:
            await session.dispose()
            await stream.close()
            auth.close()
