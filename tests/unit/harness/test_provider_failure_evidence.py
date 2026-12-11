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
from typing import Any, Literal

import httpx
import pytest

from local_operator.harness.loop import AgentLoop, LoopContext
from local_operator.harness.types import (
    AbortSignal,
    AgentEndEvent,
    AgentTool,
    ChatRequest,
    LoopConfig,
    Message,
    ProviderTurnStartEvent,
    ToolResult,
)
from local_operator.i18n.keys import providers_meta_model_api as meta_messages
from local_operator.i18n.messages import render_resolved
from local_operator.model.configure import build_model_spec
from local_operator.providers.clients import client_for_spec
from local_operator.providers.failover import ProviderError, stream_with_failover
from local_operator.providers.failure_evidence import (
    provider_failure_record,
    transport_phase_of,
)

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
    prompt: str = "Reply OK.",
    spec_update: dict[str, Any] | None = None,
) -> tuple[AgentEndEvent, list[Any]]:
    """One real turn (``meta/muse-ember-1.1`` by default); retries off unless ``retry`` says."""
    spec = build_model_spec(provider, model_id)
    if base_url is not None:
        spec = spec.model_copy(update={"base_url": base_url})
    if spec_update:
        spec = spec.model_copy(update=spec_update)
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
            [Message.user(prompt)], LoopContext(tools=[]), config, signal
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
    # A real 429 still renders as Meta's rate limit, never as a rejected request.
    assert render_resolved(meta_messages.inference_rate_limited()) in end.error
    assert render_resolved(meta_messages.inference_request_rejected()) not in end.error


#: What Meta Model API answered in the Minerva benchmark on v0.118.43: HTTP 400
#: ``invalid_request_error`` whose message ECHOES the rejected tool schema. A
#: tool enum value (``insufficient_evidence``) matched the weak quota marker, so
#: the schema defect rendered as "rate limit reached ... (HTTP 429)".
_SCHEMA_ECHO = (
    "Invalid JSON schema for function 'grade_claim': {'type': 'object', 'properties': "
    "{'verdict': {'type': 'string', 'enum': ['supported', 'refuted', "
    "'insufficient_evidence']}, 'citations': {'type': 'array', 'items': None}}}: "
    "None is not of type 'array'"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "echo",
    [
        pytest.param(_SCHEMA_ECHO, id="insufficient-enum-echo"),
        pytest.param("Unknown enum 'over_quota' in tools[0].parameters", id="quota-echo"),
        pytest.param("Invalid tool 'check_rate_limit': rate limit is not a type", id="rate-echo"),
        pytest.param("tools[1].name 'usage_report' is invalid", id="usage-echo"),
    ],
)
async def test_a_400_whose_body_echoes_quota_words_is_a_request_rejection(echo: str):
    """Status and structured type decide the kind; the echoed body never does."""
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _error_response(
            400, {"type": "invalid_request_error", "message": echo, "param": "tools"}
        )

    end, _ = await _run(handle)
    assert len(sent) == 1
    record = _dumped(end)["provider_failure"]
    assert (record["status"], record["kind"], record["error_type"]) == (
        400,
        "request",
        "invalid_request_error",
    )
    assert (record["request_sent"], record["accepted"]) == (True, False)
    assert "retry_after_ms" not in record
    error = end.error
    assert error
    assert render_resolved(meta_messages.inference_request_rejected()) in error
    assert render_resolved(meta_messages.inference_rate_limited()) not in error
    # The provider body (which echoes the request) is never surfaced.
    assert echo not in error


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


def _never_called(sent: list[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500)

    return handle


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model_id"), [("meta", MODEL_ID), ("deepseek", "deepseek-flash")]
)
async def test_a_prompt_too_large_for_the_window_is_refused_locally_and_never_sent(
    provider: str, model_id: str
):
    """Release review O-1 (PR #5041): the context-window refusal never left the machine.

    ``_effective_max_tokens`` refuses a prompt that leaves no room for a reply
    while the body is being built, so no request exists. The record said
    ``request_sent: true`` because the refusal carried the constructor's default;
    it must read never sent, never accepted, no HTTP status, no socket phase.
    """
    sent: list[httpx.Request] = []
    end, events = await _run(
        _never_called(sent),
        provider=provider,
        model_id=model_id,
        prompt="word " * 8000,
        spec_update={"context_window": 4096},
    )
    assert sent == []
    assert end.error
    record = _dumped(end)["provider_failure"]
    assert (record["provider"], record["model_id"], record["kind"]) == (
        provider,
        model_id,
        "request",
    )
    assert (record["request_sent"], record["accepted"]) == (False, False)
    assert "status" not in record
    assert record["transport_phase"] == ""
    assert not any(isinstance(event, ProviderTurnStartEvent) for event in events)


async def _walk_record(
    request: ChatRequest, *, key: str = KEY
) -> tuple[dict[str, Any], list[httpx.Request], str]:
    """Drive ONE request through the real failover walk; the record its error yields."""
    sent: list[httpx.Request] = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(_never_called(sent)))

    async def client_for(model: Any) -> Any:
        return client_for_spec(model, http_client=http)

    try:
        with pytest.raises(ProviderError) as caught:
            async for _event in stream_with_failover(
                request, _OneKeyAuth(key), {"retry": {"enabled": False}}, client_for
            ):
                pass
    finally:
        await http.aclose()
    record = provider_failure_record(caught.value)
    assert record is not None
    return json.loads(record.model_dump_json()), sent, str(caught.value)


async def _no_op(*_args: Any) -> ToolResult:
    raise AssertionError("a refused request never runs a tool")


_TOOL = AgentTool(
    name="lookup", description="lookup", parameters={"type": "object"}, execute=_no_op
)


def _request(
    base: str,
    model_id: str,
    *,
    tool_choice: Literal["auto", "none", "required"] = "required",
    **update: Any,
) -> ChatRequest:
    """``base``'s spec for ``model_id``; ``update`` may re-point it (``provider=``)."""
    spec = build_model_spec(base, model_id)
    if update:
        spec = spec.model_copy(update=update)
    return ChatRequest(
        model=spec, messages=[Message.user("Reply OK.")], tools=[_TOOL], tool_choice=tool_choice
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_for", "refusal"),
    [
        # Meta's dialect: required tool choice is refused while building the body.
        pytest.param(
            lambda: _request("meta", MODEL_ID),
            "supports automatic tool selection only",
            id="meta-tool-choice-required",
        ),
        # Muse Code without an ``LLM|`` key: refused while building headers. The
        # tool choice is ``auto`` so the body (built first) is not refused before
        # the headers are; the Muse wrapper re-words the 401 as a failed request.
        pytest.param(
            lambda: _request("meta-muse", "muse-spark-1.3", tool_choice="auto"),
            "Unofficial Muse Code request failed (HTTP 401)",
            id="meta-muse-key-unavailable",
        ),
        # OpenAI-compatible body: required tools on a model without tool support.
        pytest.param(
            lambda: _request("deepseek", "deepseek-flash", supports_tools=False),
            "does not support required tool use",
            id="chat-completions-required-tools-unsupported",
        ),
        # Ollama rejects tool_choice, so a required one is refused locally. The
        # spec keeps Ollama's own (preset) endpoint, so the endpoint check passes.
        pytest.param(
            lambda: _request("ollama", "qwen3:8b"),
            "Ollama does not support required tool choice",
            id="ollama-required-tool-choice",
        ),
        # A local server whose endpoint no longer matches the configured one.
        pytest.param(
            lambda: _request("ollama", "qwen3:8b", base_url="http://127.0.0.1:9/v1"),
            "Server endpoint changed",
            id="local-server-endpoint-changed",
        ),
    ],
)
async def test_every_local_refusal_before_dispatch_reports_never_sent(
    request_for: Callable[[], ChatRequest], refusal: str
):
    """The O-1 audit: each pre-dispatch refusal a client raises carries ``request_sent=False``.

    Each one fabricates an HTTP-looking status (400/401) for its own refusal; the
    record must not publish it as a status anyone received. ``refusal`` pins
    WHICH refusal fired, so a case cannot pass on an earlier one (review m-1).
    """
    record, sent, error = await _walk_record(request_for())
    assert refusal in error
    assert sent == []
    assert (record["request_sent"], record["accepted"]) == (False, False)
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
