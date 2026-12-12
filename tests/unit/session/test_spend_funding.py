"""Serving-route evidence through dispatch, replay, job folding and the v1 wire."""

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from local_operator.harness.jobs import _merge_accounting_component
from local_operator.harness.types import (
    Message,
    StreamEndEvent,
    StreamUsageEvent,
    ToolContext,
    Usage,
)
from local_operator.providers.auth_store import OAuthAccess
from local_operator.providers.clients import client_for_spec
from local_operator.providers.failover import (
    ProviderError,
    _stamp_serving_spec,
    stream_with_failover,
)
from local_operator.session.channel_spend import (
    ChildrenSnapshot,
    InferenceSnapshot,
    combine,
    records_from_details,
)
from local_operator.session.frontend_state import (
    FrontendSpendChannels,
    _aggregate_usage,
    _children_snapshot,
    _folded_components,
    _ledger_cost,
)
from local_operator.session.spend import SessionSpend
from tests.unit.providers.test_failover import FakeAuth, _request
from tests.unit.session.test_channel_spend import record
from tests.unit.session.test_channel_spend_session import make_session


def _sse(*events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def _stream(http, provider, model, *, account="one", kind="oauth", history=None):
    class Auth(FakeAuth):
        async def get_oauth_access(self, *args, **kwargs):
            return OAuthAccess("synthetic", 1, kind=kind, org_id=account, account_id=account)

    async def client(spec):
        return client_for_spec(spec, http_client=http, codex_credits=history)

    return stream_with_failover(
        _request(provider, model),
        Auth({provider: ["synthetic"]}),
        {"retry": {"enabled": False}},
        client,
    )


async def _call(http, provider, model, **kwargs):
    events = [e async for e in _stream(http, provider, model, **kwargs)]
    (usage,) = (e.usage for e in events if isinstance(e, StreamUsageEvent))
    (end,) = (e for e in events if isinstance(e, StreamEndEvent))
    assert end.usage == usage
    return usage


@pytest.mark.asyncio
async def test_anthropic_current_success_only_through_snapshot(tmp_path):
    responses = iter(
        [
            ("rejected", "allowed_warning"),
            (None, None),
            ("allowed", "allowed"),
            ("rejected", "allowed"),
        ]
    )

    def serve(request):
        status, overage = next(responses)
        headers = (
            {
                "anthropic-ratelimit-unified-status": status,
                "anthropic-ratelimit-unified-overage-status": overage,
            }
            if status
            else {}
        )
        return httpx.Response(
            200,
            headers=headers,
            text=_sse(
                {"type": "message_start", "message": {"id": "s", "usage": {"input_tokens": 1000}}},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 100},
                },
                {"type": "message_stop"},
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as http:
        calls = [
            await _call(http, "anthropic", "claude-sonnet-4-5", kind=k)
            for k in ("oauth", "oauth", "oauth", "api_key")
        ]
    assert [u.funding for u in calls] == ["extra_credits", None, None, "api_key"]
    session = make_session(tmp_path)
    store = session._frontend_state_store
    for usage in calls:
        store.accrue_usage(session, usage)
    await asyncio.gather(*session._spend_tasks)
    wire = store.spend_channels_copy()
    assert wire and wire["total_micro"] > 0
    cost = wire["total_micro"] // 4
    assert wire["by_funding"] == {"extra_credits": cost, "api_key": cost, "subscription": cost * 2}
    assert wire["by_basis"]["billed"] == cost * 2
    assert wire["by_basis"]["subscription_api_equivalent"] == cost * 2
    assert "tools" not in wire
    assert session._spend_persist_task is not None
    await session._spend_persist_task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason,output,redirect,expected",
    [
        ("max_tokens", 150, False, "extra_credits"),
        ("refusal", 150, False, None),
        ("end_turn", None, False, None),
        ("end_turn", 150, True, None),
    ],
)
async def test_anthropic_overage_requires_direct_metered_success(
    reason, output, redirect, expected
):
    def serve(request):
        if redirect and request.url.host == "api.anthropic.com":
            return httpx.Response(307, headers={"location": "https://other.invalid/messages"})
        events = [{"type": "message_start", "message": {"usage": {"input_tokens": 1200}}}]
        if output is not None:
            events.append(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": reason},
                    "usage": {"output_tokens": output},
                }
            )
        return httpx.Response(
            200,
            headers={
                "anthropic-ratelimit-unified-status": "rejected",
                "anthropic-ratelimit-unified-overage-status": "allowed",
            },
            text=_sse(*events, {"type": "message_stop"}),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(serve), follow_redirects=True
    ) as http:
        usage = await _call(http, "anthropic", "claude-sonnet-4-5")
    assert (usage.input_tokens, usage.output_tokens) == (1200, output or 0)
    assert usage.funding == expected
    assert usage.billing_basis == ("billed" if expected else "subscription_api_equivalent")


@pytest.mark.asyncio
async def test_codex_needs_an_earlier_exhausted_matching_window_and_a_success():
    reset = int(time.time()) + 3600
    headers = {
        "x-codex-primary-used-percent": "100",
        "x-codex-primary-reset-at": str(reset),
        "x-codex-credits-has-credits": "true",
        "x-codex-credits-unlimited": "false",
        "x-codex-credits-balance": "0.5",
    }
    event = {
        "type": "codex.rate_limits",
        "metered_limit_name": "codex",
        "rate_limits": {"primary": {"used_percent": 100, "reset_at": reset}},
        "credits": {"has_credits": True, "unlimited": False, "balance": "0.50"},
    }
    done = {
        "type": "response.completed",
        "response": {"id": "r", "usage": {"input_tokens": 50, "output_tokens": 10}},
    }
    replies = iter(
        [
            ({**headers, "x-codex-primary-used-percent": "99"}, []),
            (headers, []),
            ({}, [event]),
            ({}, [event]),
            ({}, [event]),
            ({}, [dict(event, metered_limit_name="codex_spark")]),
            (headers, []),
            ({**headers, "x-codex-primary-reset-at": str(reset + 1)}, []),
            ({**headers, "x-codex-credits-balance": "0"}, []),
            ({"x-codex-primary-used-percent": "100", "x-codex-primary-reset-at": str(reset)}, []),
        ]
    )

    def serve(request):
        assert request.url.host == "chatgpt.com"
        hdrs, events = next(replies)
        return httpx.Response(200, headers=hdrs, text=_sse(done, *events))

    history = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as http:
        calls = [
            await _call(http, "openai", "gpt-5.4", history=history, account=account)
            for account in ["a", "a", "b", "a", "a", "a", "a", "a", "a", "a"]
        ]
    assert [i for i, u in enumerate(calls) if u.funding == "extra_credits"] == [3, 4]
    assert [i for i, u in enumerate(calls) if u.billing_basis == "billed"] == [3, 4]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["length", "redirect", "conflict", "expired_ms", "missing_output"])
async def test_codex_window_requires_direct_metered_success(case):
    now = int(time.time())
    reset = now + 3600
    trailer = {
        "type": "codex.rate_limits",
        "metered_limit_name": "codex",
        "credits": {"has_credits": True, "unlimited": False, "balance": "1"},
    }

    def serve(request):
        if middle and case == "redirect" and request.url.host == "chatgpt.com":
            return httpx.Response(307, headers={"location": "https://other.invalid/responses"})
        length = middle and case == "length"
        # A future reset expressed in either unit is still the same window.
        current_reset = reset * 1000 if length else reset
        if case == "expired_ms":
            current_reset = (now - 60) * 1000
        limits = {"primary": {"used_percent": 100, "reset_at": current_reset}}
        name = "codex_spark" if middle and case == "conflict" else "codex"
        usage = {"input_tokens": 50}
        if not (middle and case == "missing_output"):
            usage["output_tokens"] = 10
        terminal = {
            "type": "response.incomplete" if length else "response.completed",
            "response": {
                "usage": usage,
                "incomplete_details": {"reason": "max_output_tokens"} if length else None,
            },
        }
        return httpx.Response(
            200, text=_sse(terminal, dict(trailer, limit_id=name, rate_limits=limits))
        )

    history = {}
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(serve), follow_redirects=True
    ) as http:
        calls = []
        for middle in (False, True, False):
            calls.append(await _call(http, "openai", "gpt-5.4", history=history))
    # A length terminal can both spend against a prior window and establish
    # the next one. A failed evidence check must do neither.
    expected = "extra_credits" if case == "length" else None
    assert [u.funding for u in calls] == [None, expected, expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["disconnect", "cancel", "late_error", "unsupported_reason"])
async def test_codex_failed_tail_keeps_one_unattributed_receipt(failure):
    headers = {
        "x-codex-primary-used-percent": "100",
        "x-codex-primary-reset-at": str(int(time.time()) + 3600),
        "x-codex-credits-has-credits": "true",
        "x-codex-credits-unlimited": "false",
        "x-codex-credits-balance": "1",
    }
    usage = {
        "input_tokens": 1200,
        "output_tokens": 150,
        "input_tokens_details": {"cached_tokens": 0},
    }
    done = {"type": "response.completed", "response": {"usage": usage, "service_tier": "default"}}

    class Dropped(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse(done).encode()
            if failure == "cancel":
                # An abort cancels the pump in the next socket read, after usage arrived.
                raise asyncio.CancelledError
            raise httpx.ReadError("mock disconnect")

    def serve(request):
        if not failing:
            return httpx.Response(200, headers=headers, text=_sse(done))
        if failure in ("disconnect", "cancel"):
            return httpx.Response(200, headers=headers, stream=Dropped())
        if failure == "late_error":
            body = _sse(done, {"type": "error", "code": "server_error", "message": "mock"})
        else:
            body = _sse(
                {
                    "type": "response.incomplete",
                    "response": {
                        **done["response"],
                        "incomplete_details": {"reason": "server_error"},
                    },
                }
            )
        return httpx.Response(200, headers=headers, text=body)

    history = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as http:
        failing = False
        control = await _call(http, "openai", "gpt-6-astra", history=history)
        assert control.estimated_usd_cost and control.estimated_usd_cost > 0
        failing = True
        events = []
        with pytest.raises(asyncio.CancelledError if failure == "cancel" else ProviderError):
            async for event in _stream(http, "openai", "gpt-6-astra", history=history):
                events.append(event)
        (receipt,) = (e.usage for e in events if isinstance(e, StreamUsageEvent))
        assert (receipt.input_tokens, receipt.output_tokens) == (1200, 150)
        assert receipt.estimated_usd_cost == control.estimated_usd_cost
        assert receipt.billing_basis == "subscription_api_equivalent" and receipt.funding is None
        assert not any(isinstance(e, StreamEndEvent) for e in events)
        failing = False
        following = await _call(http, "openai", "gpt-6-astra", history=history)
        assert following.funding is None


@pytest.mark.parametrize(
    "provider,kind,source",
    [
        ("google-vertex", "oauth", "usage_based"),
        ("google-vertex", "api_key", "api_key"),
        ("google-vertex-sa", "oauth", "usage_based"),
        ("google-vertex", None, None),
        ("radient", "api_key", "usage_based"),
        ("radient", "oauth", "usage_based"),
        ("openrouter", "oauth", None),
        ("zai", "api_key", None),
    ],
)
def test_dispatch_does_not_guess_from_model_or_key_text(provider, kind, source):
    event = _stamp_serving_spec(
        StreamUsageEvent(usage=Usage(usd_cost=1)),
        _request(provider).model,
        access=SimpleNamespace(kind=kind),
        key="synthetic",
    )
    assert isinstance(event, StreamUsageEvent)
    assert event.usage.funding == source
    assert ("funding" in event.usage.model_dump()) == bool(source)


def test_reprice_replay_children_and_retained_job_components():
    spend = SessionSpend()
    components = []
    grouped = {}
    for i, source in enumerate([None, "extra_credits", "api_key", "usage_based"], 1):
        u = Usage(
            provider="openai",
            model_id="same",
            billing_basis="billed",
            funding=source,
            usd_cost=i / 1000,
        )
        components.append(u)
        _merge_accounting_component(grouped, u)
        token = spend.accrue(
            None if i % 2 else 10,
            {"provider": u.provider, "model_id": u.model_id},
            basis=u.billing_basis,
            funding=source,
        )
        spend.correct(token, i * 1000)
    assert len(grouped) == len(_folded_components(components)) == 4
    assert _aggregate_usage(components).funding is None
    ledger = _ledger_cost(
        SimpleNamespace(jobs=SimpleNamespace(accounting_components=lambda: list(grouped.values())))
    )
    child = _children_snapshot(ledger, {}, predates_process=True)
    restored = SessionSpend.from_details(json.loads(json.dumps(spend.to_details())))
    assert restored is not None
    wire = combine(
        [],
        tracked=True,
        inference=InferenceSnapshot(micro=restored.micro, by_identity=restored.by_identity),
        children=child,
    )
    assert wire["by_funding"] == {
        "billed": 2000,
        "extra_credits": 4000,
        "api_key": 6000,
        "usage_based": 8000,
    }
    assert wire["by_basis"]["billed"] == wire["total_micro"] == 20000
    assert wire["knowledge"] == "partial"


@pytest.mark.asyncio
async def test_rebuild_keeps_only_recorded_sources(tmp_path):
    session = make_session(tmp_path)
    for source in [None, "extra_credits"]:
        usage = Usage(
            provider="openai", model_id="same", usd_cost=1, billing_basis="billed", funding=source
        )
        await session._transcript.append_message(Message.assistant("test", usage=usage))
    await session._rebuild_spend()
    restored = make_session(tmp_path)
    assert restored.spend.by_identity["openai/same"]["funding"] == {"extra_credits": 1_000_000}
    assert restored.spend.micro == 2_000_000


@pytest.mark.asyncio
async def test_served_search_leg_through_tool_and_channel_replay(monkeypatch):
    from local_operator.web_search.models import SearchCost, SearchResponse
    from local_operator.web_search.tool import WebSearchService, execute_web_search

    answers = iter(
        [
            ("tavily", "api-key", 0.008),
            ("radient", "radient-credits", 0.01),
            ("tavily", "oauth-mcp", 0.002),
        ]
    )

    async def search(*args, **kwargs):
        provider, mode, usd = next(answers)
        return SearchResponse.model_validate(
            dict(
                provider=provider,
                auth_mode=mode,
                answer="synthetic",
                cost=SearchCost(
                    usd=usd,
                    basis="Tavily",
                    priced_from_usage=provider == "radient",
                    server_basis="billed" if provider == "radient" else None,
                ),
            )
        )

    monkeypatch.setattr(WebSearchService, "search", search)
    records = []
    context = ToolContext(cwd=".", session_id="synthetic", record_channel_spend=records.append)
    for i in range(3):
        await execute_web_search(str(i), {"query": "synthetic"}, context=context)
    wire = combine(records_from_details([r.to_details() for r in records]), tracked=True)
    assert wire["by_basis"]["estimated"] == 10000
    assert wire["by_funding"] == {"api_key": 8000, "usage_based": 10000, "estimated": 2000}
    assert wire["tools"] == {"amount_micro": 20000, "knowledge": "exact"}


def test_non_inference_subtotal_includes_relayed_services_once():
    from local_operator.clients.radient_cost import (
        RadientCost,
        channel_record_from_cost,
    )

    child = channel_record_from_cost(
        RadientCost(provider="elevenlabs", amount_micro=300, basis="billed"),
        channel="tts",
        record_id="voice",
    )
    unsized = record("unsized", amount_micro=None)
    failed = record("failed", amount_micro=None, status="failed")
    assert "tools" not in combine([failed], tracked=True)
    assert combine([unsized], tracked=True)["tools"] == {
        "amount_micro": None,
        "knowledge": "unknown",
    }
    assert combine([record(amount_micro=0)], tracked=True)["tools"] == {
        "amount_micro": 0,
        "knowledge": "exact",
    }
    wire = combine(
        [
            record(amount_micro=100),
            record("img", channel="image", amount_micro=200),
            failed,
            unsized,
        ],
        tracked=True,
        child_records=[child],
        children=ChildrenSnapshot(total_micro=2000),
        inference=InferenceSnapshot(micro=1000),
    )
    assert wire["tools"] == {"amount_micro": 600, "knowledge": "partial"}
    assert wire["by_funding"] == {"usage_based": 300, "estimated": 300, "not_tracked": 3000}
    assert sum(wire["by_funding"].values()) == wire["total_micro"] == 3600
    assert FrontendSpendChannels.model_validate(wire).model_dump() == wire


def test_bounded_breakdown_cannot_turn_inference_into_tools():
    from local_operator.session.channel_spend import SPEND_BREAKDOWN_ENTRY_CAP

    n = SPEND_BREAKDOWN_ENTRY_CAP + 1
    records = [record(str(i), channel=f"custom{i}", amount_micro=1) for i in range(n)]
    wire = combine(records, tracked=True, inference=InferenceSnapshot(micro=1000))
    sources = wire["breakdown"]["by_source"]
    assert sources[0]["id"] == "inference" and sources[-1]["id"] == "other"
    assert wire["tools"] == {"amount_micro": n, "knowledge": "exact"}


def test_image_routes_and_unsettled_quote_keep_price_basis():
    from local_operator.tools.image_tool import _record_image_channel

    rows = []
    context = ToolContext(cwd=".", record_channel_spend=rows.append)
    for i, (route, basis) in enumerate(
        [
            ("radient", "billed"),
            ("radient", "estimated"),
            ("xai", "subscription-api-equivalent"),
            ("xai", "billed"),
        ]
    ):
        _record_image_channel(
            context,
            route=route,
            model="synthetic",
            units=1,
            amount_usd=0.01,
            cost_source="reported",
            billing_basis=basis,
            cost_provenance=None,
            status="ok",
            request_id=str(i),
        )
    wire = combine(rows, tracked=True)
    assert wire["by_funding"] == dict(
        api_key=10000, usage_based=10000, estimated=10000, subscription=10000
    )
    assert wire["by_basis"]["billed"] == 20000


def test_stale_limit_or_reset_credit_cannot_prove_a_codex_draw(monkeypatch):
    from local_operator.providers import codex_funding as credit

    history = {}
    now = 1800000000
    monkeypatch.setattr(credit, "time", SimpleNamespace(time=lambda: now))
    headers = {
        "x-codex-secondary-used-percent": "100",
        "x-codex-secondary-reset-at": str(now + 7200),
        "x-codex-credits-has-credits": "true",
        "x-codex-credits-unlimited": "false",
        "x-codex-credits-balance": "10",
    }

    def draw(**changes):
        attempt = credit.CodexFunding(history, "scope", "account", "model")
        attempt.headers({**headers, **changes})
        return attempt.draw("model")

    assert not draw()
    now += credit.RESET_REPORT_MAX_AGE_MS // 1000 + 1
    assert not draw()
    assert draw()
    assert not draw(
        **{"x-codex-credits-has-credits": "false", "x-codex-rate-limit-reset-credits": "3"}
    )
    assert not draw()
    now += 7200
    assert not draw()
