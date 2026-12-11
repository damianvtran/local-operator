"""``agent_end.provider_failure``: typed evidence about the last failed request.

An external supervisor (Minerva's agent-runtime-svc) decides from this record
alone whether a failed ``lop exec`` turn may be handed to another provider, so
every case here drives the REAL path: ``AgentLoop.run`` -> the real
``stream_with_failover`` walk -> the real ``MetaModelApiClient`` over an
``httpx.MockTransport`` (or a real refused socket), and reads the record off the
``AgentEndEvent`` and its JSON dump, never off an internal helper. No live
provider traffic and no credentials.
"""

from __future__ import annotations

import json
import socket
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from local_operator.harness.loop import AgentLoop, LoopContext
from local_operator.harness.types import (
    AbortSignal,
    AgentEndEvent,
    ChatRequest,
    LoopConfig,
    Message,
    ProviderTurnStartEvent,
)
from local_operator.model.configure import build_model_spec
from local_operator.providers.clients import client_for_spec
from local_operator.providers.failover import stream_with_failover
from local_operator.providers.failure_evidence import transport_phase_of

KEY = "LLM_1000000000000000_fixture_payg_key"
MODEL_ID = "muse-ember-1.1"


class _OneKeyAuth:
    """Minimal ``FailoverAuthStore``: one key, no sibling to rotate to."""

    def __init__(self, key: str = KEY) -> None:
        self.key = key

    async def get_api_key(self, provider: str, session_id: str | None = None, **_: Any) -> str:
        return self.key

    def rotate_sibling(self, *args: Any, **kwargs: Any) -> bool:
        return False


def _sse(*frames: dict[str, Any]) -> bytes:
    return "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames).encode()


async def _run(
    handler: Callable[[httpx.Request], httpx.Response] | None = None,
    *,
    base_url: str | None = None,
    retry: dict[str, Any] | None = None,
    provider: str = "meta",
    model_id: str = MODEL_ID,
    key: str = KEY,
    signal: AbortSignal | None = None,
    graceful_cancel_requested: Callable[[], bool] | None = None,
) -> tuple[AgentEndEvent, list[Any]]:
    """One real turn (``meta/muse-ember-1.1`` by default); retries off unless ``retry`` says."""
    spec = build_model_spec(provider, model_id)
    if base_url is not None:
        spec = spec.model_copy(update={"base_url": base_url})
    transport = httpx.MockTransport(handler) if handler is not None else None
    http = httpx.AsyncClient(transport=transport) if transport is not None else None

    async def client_for(model: Any) -> Any:
        return client_for_spec(model, http_client=http)

    async def stream_fn(request: ChatRequest, signal: AbortSignal | None) -> AsyncIterator[Any]:
        async for event in stream_with_failover(
            request,
            _OneKeyAuth(key),
            {"retry": retry or {"enabled": False}},
            client_for,
            signal=signal,
        ):
            yield event

    config = LoopConfig(
        model=spec,
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        stream_fn=stream_fn,
        graceful_cancel_requested=graceful_cancel_requested,
    )
    events: list[Any] = []
    try:
        async for event in AgentLoop().run(
            [Message.user("Reply OK.")], LoopContext(tools=[]), config, signal
        ):
            events.append(event)
    finally:
        if http is not None:
            await http.aclose()
    ends = [event for event in events if isinstance(event, AgentEndEvent)]
    assert len(ends) == 1
    return ends[0], events


def _dumped(end: AgentEndEvent) -> dict[str, Any]:
    """The record exactly as ``lop exec --json`` serializes the frame."""
    return json.loads(end.model_dump_json())


def _error_response(status: int, error: dict[str, Any], **headers: str) -> httpx.Response:
    return httpx.Response(status, json={"error": error}, headers=headers)


@pytest.mark.asyncio
async def test_429_with_retry_after_is_a_typed_pre_acceptance_quota_refusal():
    end, events = await _run(
        lambda _r: _error_response(
            429,
            {
                "type": "rate_limit_error",
                "code": "rate_limit_exceeded",
                "message": f"slow down; your key {KEY} is rate limited",
            },
            **{"retry-after": "12"},
        )
    )
    assert end.error and not end.aborted
    record = _dumped(end)["provider_failure"]
    assert record == {
        "provider": "meta",
        "model_id": MODEL_ID,
        "status": 429,
        "kind": "quota",
        "error_type": "rate_limit_error",
        "error_code": "rate_limit_exceeded",
        "request_sent": True,
        "accepted": False,
        "transport_phase": "",
        "retry_after_ms": 12_000,
        "failover_from": "",
    }
    # Typed fields only: no provider prose (or the echoed key) in the record.
    assert KEY not in json.dumps(record)
    assert not any(isinstance(event, ProviderTurnStartEvent) for event in events)


@pytest.mark.asyncio
async def test_503_service_overloaded_carries_meta_server_error_code():
    end, _ = await _run(
        lambda _r: _error_response(
            503, {"type": "server_error", "code": "service_overloaded", "message": "busy"}
        )
    )
    record = _dumped(end)["provider_failure"]
    assert (record["status"], record["error_type"], record["error_code"]) == (
        503,
        "server_error",
        "service_overloaded",
    )
    assert record["kind"] == "transient"
    assert (record["request_sent"], record["accepted"]) == (True, False)
    assert "retry_after_ms" not in record


@pytest.mark.asyncio
async def test_401_is_kind_auth_and_an_unknown_code_is_never_published():
    end, _ = await _run(
        lambda _r: _error_response(
            401, {"type": "authentication_error", "code": "sk-secret-looking-code-123"}
        )
    )
    record = _dumped(end)["provider_failure"]
    assert (record["status"], record["kind"], record["accepted"]) == (401, "auth", False)
    assert record["error_type"] == "authentication_error"
    # Outside the allowlist -> dropped, never echoed.
    assert record["error_code"] == ""


@pytest.mark.asyncio
async def test_the_record_describes_the_last_request_not_the_reported_one():
    """Retried on the same target: the LAST request (a 503) is described."""
    sent: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["model"])
        if len(sent) == 1:
            return _error_response(429, {"type": "rate_limit_error", "code": "rate_limit_exceeded"})
        return _error_response(503, {"type": "server_error", "code": "backend_unavailable"})

    end, _ = await _run(handle, retry={"baseDelayMs": 1, "maxRetries": 1})
    assert len(sent) == 2
    record = _dumped(end)["provider_failure"]
    assert (record["status"], record["error_code"]) == (503, "backend_unavailable")


@pytest.mark.asyncio
async def test_a_lop_internal_failover_is_named_on_the_record():
    """A configured chain moved the turn: the last request names its own model."""

    def handle(request: httpx.Request) -> httpx.Response:
        return _error_response(429, {"type": "rate_limit_error", "code": "rate_limit_exceeded"})

    end, _ = await _run(
        handle,
        retry={
            "baseDelayMs": 1,
            "maxRetries": 0,
            "fallbackChains": {f"meta/{MODEL_ID}": ["meta/muse-spark-1.3"]},
        },
    )
    record = _dumped(end)["provider_failure"]
    assert record["model_id"] == "muse-spark-1.3"
    assert record["failover_from"] == f"meta/{MODEL_ID}"


@pytest.mark.asyncio
async def test_the_record_is_generic_across_openai_compatible_providers():
    """Not Meta-only: DeepSeek's chat-completions 429 fills the same record."""
    end, _ = await _run(
        lambda _r: _error_response(
            429,
            {"type": "rate_limit_error", "code": "rate_limit_exceeded", "message": "busy"},
            **{"retry-after": "3"},
        ),
        provider="deepseek",
        model_id="deepseek-flash",
    )
    record = _dumped(end)["provider_failure"]
    assert (record["provider"], record["model_id"]) == ("deepseek", "deepseek-flash")
    assert (record["status"], record["kind"], record["accepted"]) == (429, "quota", False)
    assert (record["error_type"], record["error_code"]) == (
        "rate_limit_error",
        "rate_limit_exceeded",
    )
    assert record["retry_after_ms"] == 3_000


@pytest.mark.asyncio
async def test_a_local_refusal_before_dispatch_was_never_sent_or_accepted():
    """A Muse Code subscription key on ``meta`` is refused locally, never sent."""
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500)

    end, _ = await _run(handle, key="LLM|1000000000000000|fixture-subscription")
    assert sent == []
    record = _dumped(end)["provider_failure"]
    assert (record["request_sent"], record["accepted"]) == (False, False)
    # The 401 on the error is the harness's own, not one Meta sent.
    assert "status" not in record
    assert record["transport_phase"] == ""


@pytest.mark.asyncio
async def test_a_user_abort_mid_request_publishes_no_provider_failure(monkeypatch):
    """Wave-1 review m-2: an abort is the user's stop, never provider evidence.

    The signal fires while the request is streaming and the socket then dies,
    so the loop sees a provider exception with the signal set. The record must
    not be BUILT for it (``_model_turn`` gates on ``stop_reason == "error"``),
    let alone published.
    """
    from local_operator.providers import failure_evidence

    built: list[Any] = []
    real = failure_evidence.provider_failure_record

    def spy(error: Any) -> Any:
        built.append(error)
        return real(error)

    monkeypatch.setattr(failure_evidence, "provider_failure_record", spy)
    signal = AbortSignal()

    async def body() -> AsyncIterator[bytes]:
        yield _sse({"type": "response.created", "response": {"id": "resp-1"}})
        signal.abort()
        raise httpx.ReadError("cancelled under an in-flight request")

    end, _ = await _run(
        lambda _r: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body()
        ),
        signal=signal,
    )
    assert end.aborted
    assert end.provider_failure is None and "provider_failure" not in _dumped(end)
    assert built == []


@pytest.mark.asyncio
async def test_a_graceful_stop_after_a_provider_failure_publishes_no_provider_failure():
    """The other abort path: a supervisor's graceful stop lands while the request
    fails. The turn ends ``aborted`` (the caller asked), so the provider error
    that ended it is not evidence a supervisor should act on either."""
    stop = {"requested": False}

    def handle(_request: httpx.Request) -> httpx.Response:
        stop["requested"] = True
        return _error_response(429, {"type": "rate_limit_error", "code": "rate_limit_exceeded"})

    end, _ = await _run(handle, graceful_cancel_requested=lambda: stop["requested"])
    assert stop["requested"] and end.aborted
    assert end.provider_failure is None and "provider_failure" not in _dumped(end)


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.asyncio
async def test_connect_refused_proves_the_request_was_never_sent():
    # A REAL refused socket: nothing listens on a port we just released.
    end, events = await _run(base_url=f"http://127.0.0.1:{_closed_port()}/v1")
    record = _dumped(end)["provider_failure"]
    assert record["transport_phase"] == "connect"
    assert (record["request_sent"], record["accepted"]) == (False, False)
    assert "status" not in record
    assert record["provider"] == "meta" and record["model_id"] == MODEL_ID
    assert not any(isinstance(event, ProviderTurnStartEvent) for event in events)


@pytest.mark.asyncio
async def test_a_mid_stream_failure_after_events_is_accepted():
    frames = _sse(
        {"type": "response.created", "response": {"id": "resp-1"}},
        {"type": "response.output_text.delta", "delta": "Partial"},
    )

    async def body() -> AsyncIterator[bytes]:
        yield frames
        raise httpx.ReadError("connection reset mid-stream")

    end, events = await _run(
        lambda _r: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body()
        )
    )
    assert end.error
    record = _dumped(end)["provider_failure"]
    assert record["accepted"] is True and record["request_sent"] is True
    assert record["transport_phase"] == "read"
    assert any(isinstance(event, ProviderTurnStartEvent) for event in events)


@pytest.mark.asyncio
async def test_a_successful_turn_has_no_provider_failure_key():
    frames = _sse(
        {"type": "response.created", "response": {"id": "resp-1"}},
        {"type": "response.output_text.delta", "delta": "OK"},
        {
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "OK"}],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 1},
            },
        },
    )
    end, _ = await _run(
        lambda _r: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=frames
        )
    )
    assert end.error is None and end.provider_failure is None
    assert "provider_failure" not in _dumped(end)
    assert "provider_failure" not in end.model_dump()


def test_transport_phase_reads_exception_types_not_messages():
    import ssl

    def chained(outer: BaseException, inner: BaseException) -> BaseException:
        outer.__cause__ = inner
        return outer

    assert transport_phase_of(chained(httpx.ConnectError("x"), socket.gaierror(8, "x"))) == "dns"
    assert transport_phase_of(chained(httpx.ConnectError("x"), ssl.SSLError(1, "x"))) == "tls"
    assert transport_phase_of(httpx.ConnectError("dns failed")) == "connect"
    assert transport_phase_of(httpx.ConnectTimeout("x")) == "connect"
    assert transport_phase_of(httpx.WriteError("x")) == "write"
    assert transport_phase_of(httpx.ReadTimeout("x")) == "read"
    assert transport_phase_of(RuntimeError("connect refused")) == ""
    assert transport_phase_of(None) == ""
