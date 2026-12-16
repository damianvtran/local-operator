"""The pay-as-you-go Meta Model API provider (``meta``) and its separation from ``meta-muse``.

Drives the shipped factory/client over ``httpx.MockTransport`` (no live Meta
traffic, no credentials, no sockets). The live smoke evidence for the same
paths is on the PR; these pin the contracts that evidence relied on:

* registry/login: a paste-a-key provider of its own, with ``LLM|`` subscription
  keys refused before anything is stored or sent;
* wire: the stateless (ZDR-compatible) Responses body Meta documents --
  ``store: false``, encrypted reasoning replay, a per-lineage
  ``prompt_cache_key``, no ``tool_choice``/retention/``previous_response_id``;
* errors: 429 + ``Retry-After`` / 5xx / transport faults reach a USER-configured
  fallback chain, never fail-closed, never echoing the provider body;
* money: list prices (not the promo $0), cached tokens at the cached rate,
  Ember 1.0's whole-request long-context tier, a PAYG billing link;
* separation: neither route ever spends the other's key, and one route's
  encrypted reasoning is never replayed to the other.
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
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
)
from local_operator.model.configure import build_model_spec, cost_for_usage
from local_operator.model.registry import (
    get_model_info,
    meta_model_api_family_model_info,
)
from local_operator.providers.clients import client_for_spec
from local_operator.providers.failover import ProviderError, stream_with_failover
from local_operator.providers.meta_model_api_client import MetaModelApiClient
from local_operator.providers.meta_muse_client import MetaMuseClient
from local_operator.providers.meta_responses import muse_prompt_cache_key, tool_aliases
from local_operator.providers.replay import credential_scope, native_payload
from tests.unit.providers.test_failover import FakeAuth, ScriptedClient

PAYG_KEY = "LLM_1607358788850350_fixture-not-a-real-secret"
SUBSCRIPTION_KEY = "LLM|1234|fixture_subscription_key"
ENDPOINT = "https://api.meta.ai/v1/responses"


async def _never(*_args, **_kwargs):
    raise AssertionError("wire fixtures never execute tools")


def _spec(model: str = "muse-ember-1.1"):
    return build_model_spec("meta", model)


def _client(spec: Any = None, http: httpx.AsyncClient | None = None) -> MetaModelApiClient:
    """The SHIPPED factory's client, narrowed so its private seams type-check."""
    client = client_for_spec(spec if spec is not None else _spec(), http_client=http)
    assert isinstance(client, MetaModelApiClient)
    return client


def _login():
    """The registry row's own login callable (the one `lop login meta` runs)."""
    from local_operator.providers.registry import get_provider_definition

    definition = get_provider_definition("meta")
    assert definition is not None and definition.login is not None
    return definition.login


def _request(*, tools: tuple[str, ...] = (), choice: Any = "auto", **updates: Any) -> ChatRequest:
    return ChatRequest(
        model=_spec(),
        messages=[Message(role="user", content=[TextContent(text="Reply OK.")])],
        tools=[AgentTool(name=name, execute=_never) for name in tools],
        tool_choice=choice,
        max_tokens=16,
    ).model_copy(update=updates)


def _sse(*frames: dict[str, Any]) -> str:
    return "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)


def _completed(**usage: Any) -> dict[str, Any]:
    return {
        "type": "response.completed",
        "response": {
            "id": "resp-fixture",
            "output": [],
            "usage": {"input_tokens": 4, "output_tokens": 1, **usage},
        },
    }


# -- registry and login ---------------------------------------------------------


def test_meta_is_its_own_paste_key_provider_never_a_muse_flavour():
    from local_operator.providers.registry import (
        API_ONLY_PROVIDER_IDS,
        PLAN_ONLY_PROVIDER_IDS,
        SUBSCRIPTION_LOGIN_FLAVOURS,
        credential_provider_id,
        get_provider_definition,
        resolve_env_key,
    )

    meta = get_provider_definition("meta")
    muse = get_provider_definition("meta-muse")
    assert meta is not None and muse is not None
    assert meta.name == "Meta Model API"
    assert meta.base_url == "https://api.meta.ai/v1"
    assert meta.env_keys == ("META_API_KEY", "MODEL_API_KEY")
    assert meta.requires_paste_prompt and meta.paste_is_api_key
    # Separate credential rows: no aliasing in either direction.
    assert meta.store_credentials_as is None and muse.store_credentials_as is None
    assert credential_provider_id("meta") == "meta"
    assert credential_provider_id("meta-muse") == "meta-muse"
    # Billing basis: PAYG is metered, the subscription stays plan-only.
    assert "meta" in API_ONLY_PROVIDER_IDS
    assert "meta" not in SUBSCRIPTION_LOGIN_FLAVOURS | PLAN_ONLY_PROVIDER_IDS
    assert "meta-muse" in PLAN_ONLY_PROVIDER_IDS
    # Findability must not take the subscription row's vocabulary.
    assert not set(meta.search_aliases) & {"muse", "spark", "wonder", "meta"}
    assert "meta" in muse.search_aliases
    # meta-muse still reads NO ambient key, so META_API_KEY can never reach it.
    assert resolve_env_key("meta-muse") is None


def test_env_key_resolves_primary_first(monkeypatch):
    from local_operator.providers.registry import resolve_env_key

    monkeypatch.delenv("META_API_KEY", raising=False)
    monkeypatch.setenv("MODEL_API_KEY", "LLM_2_documented_name")
    assert resolve_env_key("meta") == "LLM_2_documented_name"
    monkeypatch.setenv("META_API_KEY", "LLM_1_muse_code_name")
    assert resolve_env_key("meta") == "LLM_1_muse_code_name"
    assert resolve_env_key("meta-muse") is None


def test_the_generic_model_api_key_counts_only_in_metas_grammar(monkeypatch, tmp_path):
    """Wave-1 review m-3: ``MODEL_API_KEY`` is a generic name.

    Any vendor's key exported under it would otherwise be sent as a Bearer to
    api.meta.ai. It now authenticates ``meta`` only in Meta's ``LLM_`` grammar,
    on every leg that reads the name (environment, store row, login-status);
    ``META_API_KEY`` is Meta-specific and stays ungated.
    """
    from local_operator.providers import auth_cli
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.registry import (
        env_key_in_use,
        provider_env_key,
        resolve_env_key,
        store_provider_key,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "empty-config"))
    monkeypatch.delenv("META_API_KEY", raising=False)

    def env_lines() -> list[str]:
        store = AuthStore(db_path=tmp_path / "auth.db", config_dir=tmp_path / "status")
        try:
            lines = auth_cli.format_logins(store, None)
        finally:
            store.close()
        return [line for line in lines if line.strip().startswith("meta ")]

    # A foreign key under the generic name: refused everywhere, listed nowhere.
    monkeypatch.setenv("MODEL_API_KEY", "sk-another-vendors-key")
    assert resolve_env_key("meta") is None
    assert env_key_in_use("meta") is None
    assert env_lines() == []

    # Meta's grammar: accepted, and login-status names the variable in use.
    monkeypatch.setenv("MODEL_API_KEY", "LLM_2_documented_name")
    assert resolve_env_key("meta") == "LLM_2_documented_name"
    assert env_key_in_use("meta") == "MODEL_API_KEY"
    lines = env_lines()
    assert len(lines) == 1 and lines[0].split() == ["meta", "MODEL_API_KEY=<set>"], lines
    assert "LLM_2_documented_name" not in "\n".join(lines)

    # META_API_KEY is ungated and wins: a non-LLM_ value there still counts
    # (Meta's own 401 judges it), and login-status names the primary.
    monkeypatch.setenv("META_API_KEY", "not-in-llm-grammar")
    assert resolve_env_key("meta") == "not-in-llm-grammar"
    assert env_key_in_use("meta") == "META_API_KEY"
    assert [line.split() for line in env_lines()] == [["meta", "META_API_KEY=<set>"]]

    # The provider-class STORE row under the generic name is gated the same way.
    monkeypatch.delenv("META_API_KEY")
    monkeypatch.delenv("MODEL_API_KEY")
    store_provider_key("MODEL_API_KEY", "sk-stored-foreign", base=tmp_path)
    assert provider_env_key("meta", base=tmp_path) is None
    store_provider_key("MODEL_API_KEY", "LLM_3_stored", base=tmp_path)
    assert provider_env_key("meta", base=tmp_path) == "LLM_3_stored"


@pytest.mark.asyncio
async def test_the_persisted_probe_applies_the_same_gate(monkeypatch, tmp_path):
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.registry import store_provider_key

    monkeypatch.delenv("META_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    store = AuthStore(db_path=tmp_path / "auth.db", config_dir=tmp_path)
    try:
        store_provider_key("MODEL_API_KEY", "sk-stored-foreign", base=tmp_path)
        assert await store.get_persisted_api_key("meta") is None
        store_provider_key("MODEL_API_KEY", "LLM_4_stored", base=tmp_path)
        assert await store.get_persisted_api_key("meta") == "LLM_4_stored"
    finally:
        store.close()


def test_the_presence_probes_apply_the_same_gate(monkeypatch, tmp_path):
    """PR #5036 review m-4: a stored row's NAME alone no longer configures ``meta``.

    ``persisted_providers()`` (which admits the phone's model rows), the desktop
    catalogue's "engaged" set and the mesh credential offer each matched the
    store's row names against ``meta``'s key names. A foreign key stored under
    the generic ``MODEL_API_KEY`` therefore listed Meta models that then stopped
    before sending, because every reader of the VALUE refuses it.
    """
    from local_operator.network.credentials.offers import _encrypted_provider_rows
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.controller import ProviderController
    from local_operator.providers.registry import store_provider_key
    from local_operator.server.routes.desktop_catalogues import (
        _finish_live_catalogue_offloop,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("META_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_API_KEY", raising=False)

    def engaged() -> bool:
        # Only an ENGAGED provider's failed listing is reported to the desktop.
        _models, failures, _known, _hidden = _finish_live_catalogue_offloop(
            entries=[],
            statuses={"meta": "stale"},
            config_dir=tmp_path,
            usable=set(),
            stored=set(),
            oauth_providers=set(),
            scope="all",
            current=None,
        )
        return "meta" in failures

    def offered() -> bool:
        return any(row.provider == "meta" for row in _encrypted_provider_rows(tmp_path))

    store = AuthStore(db_path=tmp_path / "auth.db", config_dir=tmp_path)
    controller = ProviderController(store, config_dir=tmp_path)
    try:
        store_provider_key("MODEL_API_KEY", "sk-stored-foreign", base=tmp_path)
        assert not controller.is_usable("meta")
        assert "meta" not in (controller.persisted_providers() or set())
        assert not engaged()
        assert not offered()

        # Meta's own grammar under the same name: configured on every probe.
        store_provider_key("MODEL_API_KEY", "LLM_5_stored", base=tmp_path)
        assert "meta" in (controller.persisted_providers() or set())
        assert engaged()
        assert offered()

        # The ungated primary name still counts by presence alone (Meta's own
        # 401 judges a wrong value there), even beside a refused generic row.
        store_provider_key("MODEL_API_KEY", "sk-stored-foreign", base=tmp_path)
        store_provider_key("META_API_KEY", "not-in-llm-grammar", base=tmp_path)
        assert "meta" in (controller.persisted_providers() or set())
        assert engaged()
        assert offered()
    finally:
        controller.close()
        store.close()


def _login_callbacks(paste: str | None):
    from local_operator.providers.oauth.callback_server import LoginCallbacks

    shown: list[str] = []
    return (
        LoginCallbacks(
            on_auth_url=lambda url, **_kw: shown.append(url),
            on_manual_code_input=lambda: paste,
        ),
        shown,
    )


@pytest.mark.asyncio
async def test_login_stores_a_payg_key_and_an_unfamiliar_spelling(
    monkeypatch: pytest.MonkeyPatch,
):
    from local_operator.providers import key_check

    # Keep the local grammar check isolated from live Meta API 401 responses.
    async def _accept_key(_provider: str, _key: str, **_kwargs: Any) -> key_check.KeyCheck:
        return key_check.KeyCheck(True, None)

    monkeypatch.setattr(key_check, "check_api_key", _accept_key)
    login = _login()
    callbacks, shown = _login_callbacks(f"  {PAYG_KEY}\n")
    assert await login(callbacks) == PAYG_KEY
    assert shown == ["https://dev.meta.ai/api-keys"]
    # A future key format is the provider's call, not a local guess.
    callbacks, _ = _login_callbacks("future-format-key")
    assert await login(callbacks) == "future-format-key"


@pytest.mark.asyncio
async def test_login_refuses_a_muse_code_subscription_key_before_storing():
    from local_operator.providers.oauth.callback_server import (
        LoginCancelledError,
        LoginError,
    )

    login = _login()
    callbacks, _ = _login_callbacks(SUBSCRIPTION_KEY)
    with pytest.raises(LoginError, match="/login meta-muse") as raised:
        await login(callbacks)
    assert not isinstance(raised.value, LoginCancelledError)
    callbacks, _ = _login_callbacks("   ")
    with pytest.raises(LoginCancelledError):
        await login(callbacks)


@pytest.mark.asyncio
async def test_desktop_key_check_refuses_subscription_key_without_a_request():
    from local_operator.providers.key_check import check_api_key

    def handle(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("a subscription key must never be sent to the PAYG host")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        verdict = await check_api_key("meta", SUBSCRIPTION_KEY, client=http)
    assert verdict.valid is False and "/login meta-muse" in (verdict.reason or "")


@pytest.mark.asyncio
async def test_desktop_key_check_uses_the_authenticated_listing():
    from local_operator.providers.key_check import check_api_key

    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        assert request.headers["authorization"] == "Bearer LLM_9_bad"
        # Meta's measured answer to a bad key (2026-12-09).
        return httpx.Response(
            401,
            json={
                "error": {
                    "code": "invalid_api_key",
                    "message": "Unauthorized",
                    "type": "authentication_error",
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        verdict = await check_api_key("meta", "LLM_9_bad", client=http)
    assert seen == ["https://api.meta.ai/v1/models"]
    assert verdict.valid is False


def test_login_catalogue_lists_meta_as_an_api_key_row():
    from local_operator.providers.login_catalog import (
        GROUP_API_KEY,
        PICKER_DESCRIPTION_BUDGET,
        PICKER_LABEL_BUDGET,
        group_of,
        picker_description,
        picker_label,
    )
    from local_operator.providers.registry import get_provider_definition

    definition = get_provider_definition("meta")
    assert definition is not None
    assert group_of(definition) == GROUP_API_KEY
    assert picker_label("meta") == "Meta Model API" != picker_label("meta-muse")
    assert len(picker_label("meta")) <= PICKER_LABEL_BUDGET
    assert 0 < len(picker_description("meta")) <= PICKER_DESCRIPTION_BUDGET


def test_billing_link_is_the_payg_billing_page_not_the_subscription():
    from local_operator.providers.billing_links import billing_link_for

    payg = billing_link_for("meta")
    subscription = billing_link_for("meta-muse")
    assert payg is not None and subscription is not None
    assert (payg.kind, payg.url) == ("balance", "https://dev.meta.ai/billing")
    assert subscription.kind == "subscription" and subscription.url != payg.url


# -- catalogue, discovery and money ---------------------------------------------


def test_static_rows_resolve_bare_and_qualified_ids():
    ember = get_model_info("meta", "muse-ember-1.1")
    assert get_model_info("meta", "meta/muse-ember-1.1") == ember
    assert (ember.context_window, ember.max_tokens) == (1_048_576, 524_288)
    assert ember.supports_images and ember.supports_prompt_cache and ember.supports_tools
    # LIST price, not the Dec 8-15 2026 promotional $0.
    assert (ember.input_price, ember.output_price, ember.cache_reads_price) == (0.07, 0.35, 0.002)
    spec = _spec("meta/muse-ember-1.1")
    assert spec.model_id == "muse-ember-1.1" and spec.supports_responses_api
    assert spec.reasoning_efforts == ("minimal", "low", "medium", "high", "xhigh", "max")
    assert spec.reasoning_effort == "max"  # Meta's documented Ember default
    assert isinstance(client_for_spec(spec), MetaModelApiClient)
    for model in ("muse-spark-1.3", "muse-spark-1.2", "muse-spark-1.1", "muse-wonder-1.0"):
        assert get_model_info("meta", model).input_price > 0


def test_unknown_point_release_inherits_limits_never_a_price_or_contributor():
    newer = meta_model_api_family_model_info("muse-ember-1.2")
    assert newer is not None and newer.context_window == 1_048_576
    assert newer.input_price == 0.0 and newer.cache_reads_price is None
    assert meta_model_api_family_model_info("muse-spark-1.3-contributor") is None
    assert meta_model_api_family_model_info("muse-image-1.0") is None


def test_price_catalogue_maps_meta_as_per_token_not_plan_billed():
    from local_operator.model import prices

    assert prices._PRICE_CATALOGUE_KEYS["meta"] == ("meta",)
    assert prices.OPENROUTER_NAMESPACE["meta"] == "meta"
    assert "meta" not in prices._PLAN_BILLED_KEYS


def test_cost_lines_bill_cached_tokens_at_the_cached_rate():
    ember = get_model_info("meta", "muse-ember-1.1")
    # The live tool-loop follow-up request (PR evidence): 16,781 input of which
    # 16,628 cached, 18 output -> $0.000050266.
    usage = {"input_tokens": 16_781, "cache_read_tokens": 16_628, "output_tokens": 18}
    assert cost_for_usage("meta", ember, usage) == pytest.approx(
        (153 * 0.07 + 16_628 * 0.002 + 18 * 0.35) / 1e6
    )
    cold = {"input_tokens": 16_499, "output_tokens": 14}
    assert cost_for_usage("meta", ember, cold) == pytest.approx((16_499 * 0.07 + 14 * 0.35) / 1e6)


def test_ember_1_0_bills_the_whole_request_at_long_context_rates_past_200k():
    old = get_model_info("meta", "muse-ember-1.0")
    short = {"input_tokens": 200_000, "output_tokens": 1_000}
    long = {"input_tokens": 200_001, "output_tokens": 1_000}
    assert cost_for_usage("meta", old, short) == pytest.approx(
        (200_000 * 0.10 + 1_000 * 0.50) / 1e6
    )
    assert cost_for_usage("meta", old, long) == pytest.approx((200_001 * 0.30 + 1_000 * 1.50) / 1e6)


def test_discovery_keeps_only_standard_mode_text_models():
    from local_operator.model.discovery import fetch_models

    # The exact listing GET /v1/models returned for a Model API team, 2026-12-09.
    listed = [
        "muse-ember-1.1",
        "muse-ember-1.0",
        "muse-wonder-1.0",
        "sam-3.1",
        "muse-spark-1.3-contributor",
        "muse-voice-transcribe-1.0",
        "muse-spark-1.3",
        "muse-image-1.0",
        "muse-spark-1.2-contributor",
        "muse-spark-1.2",
        "muse-spark-1.1",
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.meta.ai/v1/models"
        assert request.headers["authorization"] == f"Bearer {PAYG_KEY}"
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"id": i, "object": "model", "owned_by": "meta"} for i in listed],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        rows = fetch_models("meta", api_key=PAYG_KEY, client=http)
    assert rows is not None
    assert sorted(row.id for row in rows) == [
        "muse-ember-1.0",
        "muse-ember-1.1",
        "muse-spark-1.1",
        "muse-spark-1.2",
        "muse-spark-1.3",
        "muse-wonder-1.0",
    ]


# -- wire body --------------------------------------------------------------------


def test_body_is_stateless_and_cache_keyed():
    client = _client()
    body = client._build_responses_body(
        _request(tools=("read-file", "read_file"), prompt_cache_key="lineage-1")
    )
    assert body["store"] is False
    assert body["include"] == ["reasoning.encrypted_content"]
    for absent in (
        "tool_choice",
        "prompt_cache_retention",
        "previous_response_id",
        "background",
        "conversation",
    ):
        assert absent not in body
    # Same opaque per-lineage digest the subscription route sends.
    assert body["prompt_cache_key"] == muse_prompt_cache_key("lineage-1")
    assert uuid.UUID(body["prompt_cache_key"])
    names = [tool["name"] for tool in body["tools"]]
    assert sorted(names) == sorted(set(names)) and all("-" not in name for name in names)
    assert body["reasoning"] == {"effort": "max"}


def test_tool_choice_none_omits_tools_and_required_is_refused():
    client = _client()
    assert "tools" not in client._build_responses_body(_request(tools=("t",), choice="none"))
    with pytest.raises(ProviderError, match="automatic tool selection"):
        client._build_responses_body(_request(tools=("t",), choice="required"))


def test_a_hand_typed_contributor_id_is_refused_before_sending():
    client = _client()
    req = _request().model_copy(
        update={"model": _spec().model_copy(update={"model_id": "muse-spark-1.3-contributor"})}
    )
    with pytest.raises(ProviderError) as raised:
        client._build_responses_body(req)
    assert raised.value.fail_closed and not raised.value.request_sent
    assert "Standard-mode" in raised.value.message


def _replay_request(provider_spec, key: str) -> ChatRequest:
    opaque = {"type": "reasoning", "id": "rs-1", "summary": [], "encrypted_content": "opaque"}
    call = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": "a-b",
        "arguments": "{}",
        "status": "completed",
    }
    payload = native_payload(
        provider_spec,
        ENDPOINT,
        "openai-responses",
        [opaque, call],
        "",
        [{"id": "call-1", "name": "a-b", "args": {}}],
        credential_scope(key),
    )
    assistant = Message.assistant(
        "",
        tool_calls=[ToolCall(id="call-1", name="a-b", arguments={})],
        stop_reason="tool_use",
        provider_payload=payload,
    )
    assistant = Message.model_validate_json(assistant.model_dump_json())
    result = Message(role="tool", tool_call_id="call-1", content=[TextContent(text="ok")])
    return ChatRequest(
        model=_spec(),
        messages=[Message.user("Inspect."), assistant, result],
        tools=[AgentTool(name="a-b", execute=_never)],
        max_tokens=16,
    )


async def _captured_body(req: ChatRequest, key: str) -> dict[str, Any]:
    wires: list[bytes] = []

    def handle(request: httpx.Request) -> httpx.Response:
        wires.append(request.content)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(_completed())
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = _client(req.model, http=http)
        async for _ in client.stream(req, key):
            pass
    return json.loads(wires[-1])


@pytest.mark.asyncio
async def test_encrypted_reasoning_is_replayed_to_the_same_route():
    req = _replay_request(_spec(), PAYG_KEY)
    body = await _captured_body(req, PAYG_KEY)
    alias = tool_aliases(req)["a-b"]
    assert body["input"][1] == {
        "type": "reasoning",
        "id": "rs-1",
        "summary": [],
        "encrypted_content": "opaque",
    }
    assert body["input"][2]["type"] == "function_call" and body["input"][2]["name"] == alias


@pytest.mark.asyncio
async def test_subscription_reasoning_is_never_replayed_to_payg():
    # The same model id under meta-muse produced this payload; switching the
    # session to PAYG must not carry the subscription's opaque state across.
    req = _replay_request(build_model_spec("meta-muse", "muse-ember-1.1"), SUBSCRIPTION_KEY)
    body = await _captured_body(req, PAYG_KEY)
    assert not any(item.get("encrypted_content") == "opaque" for item in body["input"])


# -- the key gate, both directions -------------------------------------------------


def test_payg_headers_and_the_subscription_key_refusal():
    client = _client()
    headers = client._headers(PAYG_KEY)
    assert headers["Authorization"] == f"Bearer {PAYG_KEY}"
    assert "x-api-version" not in headers  # Muse Code's header stays on its route
    with pytest.raises(ProviderError) as raised:
        client._headers(SUBSCRIPTION_KEY)
    error = raised.value
    assert error.kind == "auth" and error.fail_closed and not error.request_sent
    assert "/login meta-muse" in error.message
    with pytest.raises(ProviderError) as missing:
        client._headers(None)
    assert missing.value.kind == "auth" and "/login meta" in missing.value.message


def test_meta_muse_still_refuses_a_payg_key():
    muse = client_for_spec(build_model_spec("meta-muse", "muse-wonder-1.0"))
    assert isinstance(muse, MetaMuseClient) and not isinstance(muse, MetaModelApiClient)
    with pytest.raises(ProviderError) as raised:
        muse._headers(PAYG_KEY)
    assert raised.value.fail_closed and raised.value.kind == "auth"
    assert not isinstance(client_for_spec(_spec()), MetaMuseClient)


@pytest.mark.asyncio
async def test_a_subscription_key_is_never_sent_on_the_wire():
    def handle(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request may leave with a subscription key")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = _client(http=http)
        with pytest.raises(ProviderError, match="/login meta-muse"):
            async for _ in client.stream(_request(), SUBSCRIPTION_KEY):
                pass


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["meta", "meta-muse"])
@pytest.mark.parametrize("tool_name", ["lookup_code", "lookup-code"])
async def test_streamed_turn_replays_encrypted_reasoning_even_for_an_aliased_tool(
    provider: str, tool_name: str
):
    """A STREAMED tool turn's encrypted reasoning reaches the next request.

    Regression (both Meta routes share the dialect): the replay fingerprint was
    taken under the wire alias while the transcript keeps the restored name, so
    any tool whose name needed an alias (``lookup-code``, MCP names) silently
    lost its reasoning on the next turn. Found live on muse-ember-1.1.
    """
    key = PAYG_KEY if provider == "meta" else SUBSCRIPTION_KEY
    spec = build_model_spec(provider, "muse-ember-1.1" if provider == "meta" else "muse-wonder-1.0")
    user = Message.user("go")
    tool = AgentTool(name=tool_name, execute=_never)
    first = ChatRequest(model=spec, messages=[user], tools=[tool], max_tokens=64)
    wire = tool_aliases(first).get(tool_name, tool_name)
    assert (wire == tool_name) == (tool_name == "lookup_code")
    reasoning = {"type": "reasoning", "id": "rs-1", "summary": [], "encrypted_content": "opaque"}
    call = {
        "type": "function_call",
        "id": "fc-1",
        "call_id": "call-1",
        "name": wire,
        "arguments": '{"name":"alpha"}',
        "status": "completed",
    }
    frames = [
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {**call, "arguments": ""},
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "item_id": "fc-1",
            "delta": '{"name":"alpha"}',
        },
    ]
    if provider == "meta-muse":
        frames.append(
            {
                "type": "response.subscription_usage",
                "subscription": {"window": {"used_percent": 1, "resets_at": 1788431188}},
            }
        )
    frames.append(
        {
            "type": "response.completed",
            "response": {
                "id": "r1",
                "output": [reasoning, call],
                "usage": {"input_tokens": 4, "output_tokens": 1},
            },
        }
    )
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(*frames)
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = client_for_spec(spec, http_client=http)
        events = [event async for event in client.stream(first, key)]
        deltas = [event for event in events if isinstance(event, StreamToolCallDelta)]
        end = [event for event in events if isinstance(event, StreamEndEvent)][-1]
        assert end.error is None and {d.name for d in deltas if d.name} == {tool_name}
        # The transcript's shape: restored name, JSON round trip.
        assistant = Message.model_validate_json(
            Message.assistant(
                "",
                tool_calls=[ToolCall(id="call-1", name=tool_name, arguments={"name": "alpha"})],
                stop_reason="tool_use",
                provider_payload=end.provider_payload,
            ).model_dump_json()
        )
        stored = json.dumps(assistant.provider_payload)
        assert '"name": "%s"' % tool_name in stored
        result = Message(role="tool", tool_call_id="call-1", content=[TextContent(text="ok")])
        second = first.model_copy(update={"messages": [user, assistant, result]})
        async for _ in client.stream(second, key):
            pass
    replayed = bodies[-1]["input"]
    assert [item.get("type", item.get("role")) for item in replayed] == [
        "user",
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert replayed[1]["encrypted_content"] == "opaque"
    # Aliased again on the way out: the wire only ever sees the wire name.
    assert replayed[2]["name"] == wire


# -- streaming and error classification ------------------------------------------


@pytest.mark.asyncio
async def test_stream_restores_tool_names_and_observes_rate_limits():
    req = _request(tools=("a-b", "a_b"))
    wire_name = tool_aliases(req)["a-b"]
    frames = _sse(
        {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "name": wire_name, "call_id": "call-1"},
        },
        {"type": "response.function_call_arguments.delta", "call_id": "call-1", "delta": "{}"},
        {
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": [
                    {
                        "type": "function_call",
                        "name": wire_name,
                        "call_id": "call-1",
                        "arguments": "{}",
                    }
                ],
                "usage": {
                    "input_tokens": 4000,
                    "input_tokens_details": {"cached_tokens": 3900},
                    "output_tokens": 5,
                },
            },
        },
    )

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == ENDPOINT
        assert request.headers["authorization"] == f"Bearer {PAYG_KEY}"
        assert "x-api-version" not in request.headers
        return httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "x-request-id": "589ae142-73ed-4813-8d63-37c6a910c0d5",
                "x-ratelimit-limit-requests": "150",
                "x-ratelimit-remaining-requests": "149",
                "x-ratelimit-limit-tokens": "3000000",
                "x-ratelimit-remaining-tokens": "2996000",
            },
            content=frames,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = _client(req.model, http=http)
        events = [event async for event in client.stream(req, PAYG_KEY)]
    names = {
        event.name for event in events if isinstance(event, StreamToolCallDelta) and event.name
    }
    assert names == {"a-b"}
    end = [event for event in events if isinstance(event, StreamEndEvent)][-1]
    assert end.error is None
    # No subscription receipt is required -- or invented -- on PAYG.
    assert "meta_muse" not in (end.provider_payload or {})
    assert end.usage is not None and end.usage.cache_read_tokens == 3900
    assert client.last_request_id == "589ae142-73ed-4813-8d63-37c6a910c0d5"
    assert client.last_rate_limit == {
        "limit-requests": 150,
        "remaining-requests": 149,
        "limit-tokens": 3_000_000,
        "remaining-tokens": 2_996_000,
    }


async def _raised(transport: httpx.MockTransport) -> ProviderError:
    async with httpx.AsyncClient(transport=transport) as http:
        client = _client(http=http)
        with pytest.raises(ProviderError) as raised:
            async for _ in client.stream(_request(), PAYG_KEY):
                pass
    return raised.value


def _status(status: int, body: dict[str, Any], headers: dict[str, str] | None = None):
    return httpx.MockTransport(lambda _r: httpx.Response(status, headers=headers, json=body))


@pytest.mark.asyncio
async def test_429_keeps_retry_after_and_stays_failover_eligible():
    error = await _raised(
        _status(
            429,
            {"error": {"type": "rate_limit_error", "message": f"slow down {PAYG_KEY}"}},
            {"Retry-After": "7"},
        )
    )
    assert error.status == 429 and error.kind == "quota" and error.retryable
    assert error.retry_after_ms == 7000
    assert not error.fail_closed
    assert "rate limit" in error.message and PAYG_KEY not in str(error)


@pytest.mark.asyncio
async def test_401_names_the_key_problem_without_echoing_the_body():
    error = await _raised(
        _status(
            401,
            {
                "error": {
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                    "message": f"bad key {PAYG_KEY}",
                }
            },
        )
    )
    assert error.kind == "auth" and error.status == 401 and not error.fail_closed
    assert "/login meta" in error.message and PAYG_KEY not in str(error)


@pytest.mark.asyncio
async def test_5xx_and_transport_faults_are_retryable_and_not_fail_closed():
    error = await _raised(_status(503, {"error": {"type": "server_error", "message": "x"}}))
    assert error.retryable and not error.fail_closed and "503" in error.message

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    error = await _raised(httpx.MockTransport(refuse))
    assert error.retryable and error.transport and not error.fail_closed


@pytest.mark.asyncio
async def test_only_a_pre_send_failure_says_couldnt_connect():
    """Wave-1 review m-1: a stream cut AFTER HTTP 200 read "Couldn't connect".

    The sentence is chosen by the typed socket phase: dns/connect/tls (the
    request never left) say "couldn't connect"; a read cut mid-stream, or any
    later failure, says the response ended early.
    """
    from local_operator.i18n.keys import providers_meta_model_api as copy
    from local_operator.i18n.messages import render_resolved

    connect_failed = render_resolved(copy.inference_connection_failed())
    stream_failed = render_resolved(copy.inference_stream_failed())

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    error = await _raised(httpx.MockTransport(refuse))
    assert error.message == connect_failed
    assert (error.transport_phase, error.request_sent) == ("connect", False)

    async def cut_body():
        yield _sse({"type": "response.created", "response": {"id": "resp-1"}}).encode()
        raise httpx.ReadError("connection reset by peer")

    error = await _raised(
        httpx.MockTransport(
            lambda _r: httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=cut_body()
            )
        )
    )
    assert error.message == stream_failed
    assert error.transport_phase == "read" and error.request_sent
    assert error.retryable and error.transport and not error.fail_closed

    def write_fails(request: httpx.Request) -> httpx.Response:
        raise httpx.WriteError("broken pipe", request=request)

    error = await _raised(httpx.MockTransport(write_fails))
    assert error.message == stream_failed and error.transport_phase == "write"


@pytest.mark.asyncio
async def test_context_overflow_and_request_errors_keep_only_safe_diagnostics():
    error = await _raised(
        _status(
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "message": "You passed 1200064 input tokens",
                }
            },
        )
    )
    assert error.kind == "request" and "context window" in error.message
    assert "1200064" not in error.message
    error = await _raised(
        _status(
            400,
            {"error": {"type": "invalid_request_error", "param": "tools", "message": "secret"}},
        )
    )
    assert error.kind == "request" and "param=tools" in error.message
    assert "secret" not in error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 503])
async def test_a_user_configured_chain_descends_from_meta(status: int):
    """meta -> deepseek, as Minerva would configure it: the REAL engine and client."""
    http = httpx.AsyncClient(
        transport=_status(status, {"error": {"message": "busy"}}, {"Retry-After": "1"})
    )
    seen: list[str] = []

    async def client_for(spec: Any) -> Any:
        seen.append(f"{spec.provider}/{spec.model_id}")
        if spec.provider == "meta":
            return client_for_spec(spec, http_client=http)
        return ScriptedClient(
            [StreamTextDelta(delta="fallback"), StreamEndEvent(stop_reason="stop")]
        )

    settings = {
        "retry": {
            "baseDelayMs": 1,
            "maxRetries": 0,
            "fallbackChains": {"default": ["deepseek/deepseek-v4.1-flash"]},
        }
    }
    auth = FakeAuth({"meta": [PAYG_KEY], "deepseek": ["k2"]})
    try:
        events = [
            event
            async for event in stream_with_failover(
                ChatRequest(model=_spec()), auth, settings, client_for
            )
        ]
    finally:
        await http.aclose()
    assert seen[0] == "meta/muse-ember-1.1" and seen[-1] == "deepseek/deepseek-v4.1-flash"
    assert "meta-muse" not in " ".join(seen)
    assert any(isinstance(event, StreamTextDelta) and event.delta == "fallback" for event in events)


@pytest.mark.asyncio
async def test_no_chain_means_no_fallback_into_meta_muse():
    http = httpx.AsyncClient(transport=_status(401, {"error": {"message": "nope"}}))
    seen: list[str] = []

    async def client_for(spec: Any) -> Any:
        seen.append(spec.provider)
        return client_for_spec(spec, http_client=http)

    # The operator holds BOTH credentials; nothing configured links them.
    auth = FakeAuth({"meta": [PAYG_KEY], "meta-muse": [SUBSCRIPTION_KEY]})
    try:
        with pytest.raises(ProviderError) as raised:
            async for _ in stream_with_failover(
                ChatRequest(model=_spec()), auth, {"retry": {"baseDelayMs": 1}}, client_for
            ):
                pass
    finally:
        await http.aclose()
    assert raised.value.kind == "auth"
    assert set(seen) == {"meta"}
