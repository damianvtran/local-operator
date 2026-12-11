"""Meta prompt-cache keys on every route that reaches a Muse model.

Meta's prompt cache is KEYED: measured live on api.meta.ai/v1 (2026-12-09,
muse-ember-1.1) an identical 4.2K-token prefix read 0 cached tokens on 5/5
repeats without ``prompt_cache_key`` and ~97% with a stable one, and the key
picks the backend (same prefix, different key: cold). So both routes must send
ONE stable key per lineage, and the prefix ahead of the newest turn must not
churn (Meta matches from token 0):

* ``meta-muse`` (Muse Code subscription, Responses wire): an opaque digest of
  the lineage, never the local session label, sent whatever the listing says
  about cache prices; retention stays unsent (Muse Code never sends it).
* Radient (``radient``/``radient-key``, Chat and Responses wires): the key is
  sent even when the listing quotes no cache-read price, because agent-server
  forwards it to Meta (``meta/muse-ember-1.1:free`` lists 0.0).

Every assertion reads the bytes the shipped client put on an in-memory HTTP
transport, not a copied serializer.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx
import pytest

from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    Message,
    ModelSpec,
    StreamUsageEvent,
)
from local_operator.model.configure import build_model_spec, cost_for_usage
from local_operator.model.registry import meta_muse_models
from local_operator.providers.clients import OpenAICompatClient, client_for_spec
from local_operator.providers.meta_muse_client import (
    MetaMuseClient,
    muse_prompt_cache_key,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

# Shape-only fixture credential: the Muse client checks the ``LLM|`` prefix.
MUSE_FIXTURE_CREDENTIAL = "LLM|" + "fixture-cache-subscription"
MUSE_ENDPOINT = "https://api.meta.ai/v1/responses"
RADIENT_BASE = "https://api.radienthq.com/v1"
LINEAGE = "000471114995"  # the real lop session-id shape: 12 hex chars


async def never_execute(*_args, **_kwargs):
    raise AssertionError("Serialization fixtures never execute tools")


def tool(name: str, properties: dict[str, Any] | None = None) -> AgentTool:
    return AgentTool(
        name=name,
        description=f"{name} tool",
        execute=never_execute,
        parameters={"type": "object", "properties": properties or {}},
    )


TOOLS = [tool("read", {"path": {"type": "string"}}), tool("a-b"), tool("bash")]


def muse_frames(usage: dict[str, Any]) -> str:
    frames = [
        {"type": "response.output_text.delta", "delta": "OK"},
        {
            "type": "response.completed",
            "response": {"id": "fixture-response", "output": [], "usage": usage},
        },
        # A meter receipt for THIS request, or the client fails closed.
        {
            "type": "response.subscription_usage",
            "subscription": {"window": {"used_percent": 7, "resets_at": 1788431188}},
        },
    ]
    return "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)


def chat_frames() -> str:
    frames = [
        {"id": "chatcmpl-r", "choices": [{"delta": {"content": "OK"}}]},
        {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        },
    ]
    return "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"


class Wire:
    """One shipped client on a recording transport, usable as a Session stream_fn."""

    def __init__(self, spec: ModelSpec, credential: str, body: str):
        self.credential = credential
        self.requests: list[httpx.Request] = []
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(self._respond))
        self.client = client_for_spec(spec, http_client=self.http)
        self._body = body

    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=self._body
        )

    async def stream(self, request: ChatRequest, signal=None):
        # Production stamps the lineage in the configured client factory
        # (``configure``: ``prompt_cache_key = _cache_lineage_id``), not in
        # Session; mirror that one step so the Session path carries a key.
        if request.prompt_cache_key is None:
            request = request.model_copy(update={"prompt_cache_key": LINEAGE})
        async for event in self.client.stream(request, self.credential):
            yield event

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]


def encoded(value) -> bytes:
    # HTTPX's shipped JSON encoder, with no canonical sort that could hide churn.
    return httpx.Request("POST", MUSE_ENDPOINT, json=value).content


def volatile_provider():
    """A production-shaped block provider whose date/goal change between turns."""
    state = {"date": "2026-12-09", "goal": "Inspect."}

    def provider():
        return ["Standing authority.", "Tools.", state["date"], state["goal"]]

    # The opt-in every production provider sets (``session_factory``): the
    # system prefix freezes and later deltas ride AFTER history.
    setattr(provider, "append_only_state", True)
    return provider, state


# --- meta-muse (subscription) ------------------------------------------------


def test_muse_key_is_an_opaque_stable_digest_of_the_lineage():
    key = muse_prompt_cache_key(LINEAGE)
    assert key is not None
    assert key == str(uuid.uuid5(uuid.NAMESPACE_URL, f"local-operator:meta-muse-cache:{LINEAGE}"))
    assert LINEAGE not in key  # never the local session label verbatim
    assert muse_prompt_cache_key(LINEAGE) == key  # stable across calls/instances
    assert muse_prompt_cache_key("000471114996") != key  # one backend per lineage
    # A lineage outside Meta's key grammar (paths, spaces, >64 chars) still
    # yields a grammatical key rather than leaking or failing the request.
    odd = muse_prompt_cache_key("/Users/someone/.local-operator/sessions/x y" + "z" * 80)
    assert odd is not None and len(odd) == 36
    for empty in (None, "", "   "):
        assert muse_prompt_cache_key(empty) is None


@pytest.mark.parametrize("listed_cache", [True, False])
def test_muse_body_sends_key_without_retention_even_when_listing_is_unpriced(listed_cache):
    # A discovered Muse row with no cache-read price must not drop the key:
    # Meta caches every Muse model once one is present.
    spec = build_model_spec("meta-muse", "muse-wonder-1.0").model_copy(
        update={"supports_prompt_cache": listed_cache}
    )
    # Direct construction (the factory is pinned in test_meta_muse_client) so
    # this sync test opens no HTTP pool it cannot close.
    client = MetaMuseClient("https://api.meta.ai/v1", openai_api="responses")
    req = ChatRequest(
        model=spec, max_tokens=16, messages=[Message.user("hi")], prompt_cache_key=LINEAGE
    )
    body = client._build_responses_body(req)
    assert body["prompt_cache_key"] == muse_prompt_cache_key(LINEAGE)
    assert "prompt_cache_retention" not in body
    # No lineage (an isolated errand) means no key, not an invented one.
    bare = client._build_responses_body(req.model_copy(update={"prompt_cache_key": None}))
    assert "prompt_cache_key" not in bare


@pytest.mark.asyncio
async def test_muse_cached_tokens_reach_usage_and_cost():
    spec = build_model_spec("meta-muse", "muse-wonder-1.0")
    usage = {
        "input_tokens": 4198,
        "input_tokens_details": {"cached_tokens": 4084},
        "output_tokens": 10,
    }
    wire = Wire(spec, MUSE_FIXTURE_CREDENTIAL, muse_frames(usage))
    try:
        req = ChatRequest(
            model=spec, max_tokens=16, messages=[Message.user("hi")], prompt_cache_key=LINEAGE
        )
        events = [event async for event in wire.stream(req)]
    finally:
        await wire.http.aclose()
    (reported,) = [event.usage for event in events if isinstance(event, StreamUsageEvent)]
    assert reported.cache_read_tokens == 4084
    assert reported.input_tokens == 4198
    info = meta_muse_models["muse-wonder-1.0"]
    assert info.cache_reads_price is not None
    # Cached tokens are a SUBSET of input: 114 at the input rate, 4084 at the
    # cached rate, 10 output -- never the whole prompt at the input rate.
    expected = (
        114 * info.input_price + 4084 * info.cache_reads_price + 10 * info.output_price
    ) / 1_000_000
    assert cost_for_usage("meta-muse", info, reported) == pytest.approx(expected)
    uncached = (4198 * info.input_price + 10 * info.output_price) / 1_000_000
    assert cost_for_usage("meta-muse", info, reported) < uncached


@pytest.mark.asyncio
async def test_muse_two_session_turns_extend_instructions_tools_and_input(tmp_path):
    """Turn 1's instructions + tools + input items are a strict prefix of turn 2's.

    Runs the real Session (system-prefix epoch, tool publication, transcript
    replay) over the shipped Muse client. The JSON envelope's byte prefix is
    not the unit (``input`` precedes ``instructions`` and its closing bracket
    moves), so each logical segment is compared on its own encoded bytes.
    """
    spec = build_model_spec("meta-muse", "muse-wonder-1.0")
    usage = {"input_tokens": 4, "output_tokens": 1}
    wire = Wire(spec, MUSE_FIXTURE_CREDENTIAL, muse_frames(usage))
    provider, state = volatile_provider()
    session = Session(
        model=spec,
        stream_fn=wire.stream,
        tools=list(TOOLS),
        transcript=Transcript(tmp_path / "muse"),
        system_blocks_provider=provider,
    )
    try:
        await session.prompt("First turn.")
        # Volatile state changes between turns, as the date and goal do live.
        state.update(date="2026-12-10", goal="Inspect src only.")
        await session.prompt("Second turn.")
    finally:
        await session.dispose()
        await wire.http.aclose()
    assert all(str(request.url) == MUSE_ENDPOINT for request in wire.requests)
    first, second = wire.bodies()
    assert encoded(first["instructions"]) == encoded(second["instructions"])
    assert first["tools"] and encoded(first["tools"]) == encoded(second["tools"])
    n = len(first["input"])
    assert len(second["input"]) > n  # STRICT: turn 2 actually grew
    assert encoded(first["input"]) == encoded(second["input"][:n])
    # The changed state is appended after history, never rewritten ahead of it.
    assert "2026-12-10" in json.dumps(second["input"][n:])
    assert "2026-12-10" not in json.dumps(second["input"][:n]) + second["instructions"]
    # One backend for the whole session.
    assert first["prompt_cache_key"] == second["prompt_cache_key"]
    assert first["prompt_cache_key"] == muse_prompt_cache_key(LINEAGE)


# --- Radient --------------------------------------------------------------------


def radient_spec(provider: str, model_id: str, listed_cache: bool) -> ModelSpec:
    return ModelSpec(provider=provider, model_id=model_id, supports_prompt_cache=listed_cache)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model_id,listed_cache",
    [
        # The shipped router row (registry ``aggregator_router_model_info``).
        ("radient", "auto", None),
        # ``radient-key``'s router and an id whose listing quotes cache_read 0.0:
        # both resolve ``supports_prompt_cache=False`` and used to drop the key.
        ("radient-key", "auto", False),
        ("radient", "meta/muse-ember-1.1:free", False),
    ],
    ids=["radient-auto", "radient-key-auto", "radient-ember-free"],
)
async def test_radient_chat_wire_carries_prompt_cache_key(provider, model_id, listed_cache):
    spec = (
        build_model_spec(provider, model_id)
        if listed_cache is None
        else radient_spec(provider, model_id, listed_cache)
    )
    wire = Wire(spec, "synthetic-key", chat_frames())
    try:
        req = ChatRequest(model=spec, max_tokens=16, messages=[Message.user("hi")])
        [event async for event in wire.stream(req)]
    finally:
        await wire.http.aclose()
    (sent,) = wire.requests
    assert str(sent.url) == f"{RADIENT_BASE}/chat/completions"
    body = json.loads(sent.content)
    assert body["prompt_cache_key"] == LINEAGE
    # The lineage header is unchanged and still agrees with the body key.
    assert sent.headers["X-Radient-Client-Session-Id"] == LINEAGE


@pytest.mark.asyncio
async def test_radient_responses_wire_carries_key_but_not_unpriced_retention():
    spec = radient_spec("radient", "meta/muse-ember-1.1:free", False).model_copy(
        update={"supports_responses_api": True}
    )
    requests: list[httpx.Request] = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200,
            content=(
                'data: {"type":"response.completed","response":{"output":[],'
                '"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = OpenAICompatClient(RADIENT_BASE, http_client=http, openai_api="responses")
        req = ChatRequest(
            model=spec, max_tokens=16, messages=[Message.user("hi")], prompt_cache_key=LINEAGE
        )
        [event async for event in client.stream(req, "synthetic-key")]
    body = json.loads(requests[0].content)
    assert str(requests[0].url) == f"{RADIENT_BASE}/responses"
    assert body["prompt_cache_key"] == LINEAGE
    assert "prompt_cache_retention" not in body


@pytest.mark.parametrize(
    "provider,base",
    [
        ("openai", "https://api.openai.com/v1"),
        ("openrouter", "https://openrouter.ai/api/v1"),
        ("custom", "https://gateway.internal/v1"),
    ],
)
def test_other_unpriced_routes_still_omit_the_key(provider, base):
    # Negative control: the exemption is Radient's alone; any other provider
    # whose listing states no cache price keeps today's body.
    client = OpenAICompatClient(base)
    req = ChatRequest(
        model=radient_spec(provider, "some/model", False),
        max_tokens=16,
        messages=[Message.user("hi")],
        prompt_cache_key=LINEAGE,
    )
    assert "prompt_cache_key" not in client._build_body(req)
    assert "prompt_cache_key" not in client._build_responses_body(req)


def test_custom_provider_pointed_at_radient_host_carries_the_key():
    # Same host gate as the correlation headers: the hub serves it either way.
    client = OpenAICompatClient(RADIENT_BASE)
    req = ChatRequest(
        model=radient_spec("custom", "meta/muse-ember-1.1:free", False),
        max_tokens=16,
        messages=[Message.user("hi")],
        prompt_cache_key=LINEAGE,
    )
    assert client._build_body(req)["prompt_cache_key"] == LINEAGE


@pytest.mark.asyncio
async def test_radient_two_session_turns_extend_messages_and_tools(tmp_path):
    """The Chat wire's turn-1 messages + tools are a strict prefix of turn 2's."""
    spec = radient_spec("radient", "meta/muse-ember-1.1:free", False)
    wire = Wire(spec, "synthetic-key", chat_frames())
    provider, state = volatile_provider()
    session = Session(
        model=spec,
        stream_fn=wire.stream,
        tools=list(TOOLS),
        transcript=Transcript(tmp_path / "radient"),
        system_blocks_provider=provider,
    )
    try:
        await session.prompt("First turn.")
        state.update(date="2026-12-10", goal="Inspect src only.")
        await session.prompt("Second turn.")
    finally:
        await session.dispose()
        await wire.http.aclose()
    first, second = wire.bodies()
    assert first["tools"] and encoded(first["tools"]) == encoded(second["tools"])
    n = len(first["messages"])
    assert len(second["messages"]) > n
    assert encoded(first["messages"]) == encoded(second["messages"][:n])
    assert "2026-12-10" in json.dumps(second["messages"][n:])
    assert "2026-12-10" not in json.dumps(second["messages"][:n])
    assert first["prompt_cache_key"] == second["prompt_cache_key"] == LINEAGE
