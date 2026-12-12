"""Transport tests for Radient-hosted search (``web_search/radient.py``).

Wire shapes are the ones measured live against prod ``GET /v1/tools/search``
on 2026-11-24 (design §1): 200 with a ``cost`` object, 402 on insufficient
credits, 401 on a bad bearer, and a 200 that can still carry ``error``.
"""

from __future__ import annotations

import httpx
import pytest

from local_operator.web_search import radient as radient_module
from local_operator.web_search.models import WebSearchSettings

BASE = "https://radient.test/v1"

COST = {
    "v": 1,
    "amount_usd": 0.01,
    "basis": "billed",
    "units": 1,
    "unit": "search",
    "unit_price_usd": 0.01,
    "provider": "tavily",
    "tool_type": "web_search",
    "usage_record_id": "6b05ad92-usage",
}


@pytest.fixture(autouse=True)
def _signed_in(monkeypatch):
    radient_module.reset_radient_credit_cache_for_tests()
    monkeypatch.setattr(radient_module, "_radient_base_url", lambda _c: BASE)

    async def token(_c, _b):
        return "tok"

    monkeypatch.setattr(radient_module, "_radient_token", token)
    yield
    radient_module.reset_radient_credit_cache_for_tests()


async def _search(handler, calls: list[httpx.Request] | None = None):
    def record(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        return handler(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(record)) as client:
        return await radient_module.search_radient(client, None, WebSearchSettings(), "q", 2)


@pytest.mark.asyncio
async def test_200_maps_results_and_records_the_billed_cost() -> None:
    calls: list[httpx.Request] = []
    response = await _search(
        lambda _r: httpx.Response(
            200,
            json={
                "query": "q",
                "provider": "tavily",
                "total_found": 3,
                "results": [
                    {"title": "A", "url": "https://a.test", "content": "alpha", "score": 0.9},
                    {"title": "B", "url": "https://b.test", "content": "beta", "score": 0.5},
                    {"title": "C", "url": "https://c.test", "content": "gamma", "score": 0.1},
                ],
                "cost": COST,
            },
        ),
        calls,
    )
    assert [s.url for s in response.sources] == ["https://a.test", "https://b.test"]
    assert response.sources[0].snippet == "alpha"
    # The 0-1 score is a different scale from the 0-100 relevance hint.
    assert response.sources[0].relevance is None
    assert response.provider == "radient" and response.auth_mode == "radient-credits"
    assert response.cost is not None
    assert response.cost.usd == 0.01
    assert response.cost.basis == "billed by Radient (tavily)"
    assert response.cost.priced_from_usage is True
    assert response.usage is not None and response.usage.credits == 1.0
    assert response.request_id == "6b05ad92-usage"
    (request,) = calls
    assert str(request.url).startswith(f"{BASE}/tools/search?")
    assert request.headers["authorization"] == "Bearer tok"
    assert request.url.params["provider"] == "tavily"
    assert request.url.params["search_depth"] == "basic"
    assert request.url.params["include_raw"] == "false"


@pytest.mark.asyncio
@pytest.mark.parametrize("via", ["search", "read"])
@pytest.mark.parametrize(
    "server,basis,funding",
    [
        ("billed", "billed", "usage_based"),
        ("quote", "estimated", "estimated"),
        ("estimated", "estimated", "estimated"),
        ("unknown", "not_tracked", "not_tracked"),
        (None, "estimated", "usage_based"),  # local tariff, not a server quote
    ],
)
async def test_server_basis_survives_tool_and_replay(
    monkeypatch, tmp_path, via, server, basis, funding
):
    from local_operator.harness.types import ToolContext
    from local_operator.session.channel_spend import combine, records_from_details
    from local_operator.web_search import read_tool, tool
    from local_operator.web_search.service import WebSearchService

    payload: dict[str, object] = {
        "results": [{"title": "Mock", "url": "https://example.org", "content": "Result"}]
    }
    if server is not None:
        payload["cost"] = {**COST, "basis": server, "amount_usd": "0.012345"}
    response = await _search(lambda _: httpx.Response(200, json=payload))
    assert response.cost and ("billed by" in response.cost.basis) is (server == "billed")

    async def search(*args, **kwargs):
        return response

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(WebSearchService, "search", search)
    rows = []
    context = ToolContext(
        cwd=str(tmp_path), session_id=f"mock-{via}-{server}", record_channel_spend=rows.append
    )
    if via == "search":
        await tool.execute_web_search("s", {"query": "mock"}, context=context)
    else:
        # No replayable DeepSeek pages, but the initial search was served.
        await read_tool.execute_web_read(
            "r", {"search": "mock", "question": "summary"}, context=context
        )
    (record,) = records_from_details([row.to_details() for row in rows])
    assert record.billing_basis == basis
    assert record.cost_source == ("server_reported" if server else "catalogue")
    assert record.funding == ("usage_based" if funding == "usage_based" else None)
    assert record.usage_record_id == (COST["usage_record_id"] if server else "")
    wire = combine([record], tracked=True)
    amount = 12345 if server else 10000
    assert wire["by_funding"] == {funding: amount}
    assert wire["total_micro"] == wire["tools"]["amount_micro"] == amount


@pytest.mark.asyncio
async def test_200_without_cost_falls_back_to_the_published_rate() -> None:
    response = await _search(
        lambda _r: httpx.Response(
            200, json={"query": "q", "results": [{"title": "A", "url": "https://a.test"}]}
        )
    )
    assert response.cost is not None
    assert response.cost.usd == 0.01
    assert response.cost.priced_from_usage is False
    assert "Radient sent no cost" in response.cost.basis


@pytest.mark.asyncio
async def test_402_is_cached_and_the_next_search_makes_no_request() -> None:
    calls: list[httpx.Request] = []
    refused = lambda _r: httpx.Response(402, json={"error": "insufficient credits"})  # noqa: E731
    with pytest.raises(RuntimeError, match="credit balance is too low"):
        await _search(refused, calls)
    assert len(calls) == 1
    remaining = radient_module.radient_credit_refusal_remaining()
    assert remaining is not None and 0 < remaining <= radient_module.RADIENT_CREDIT_TTL_SECONDS
    with pytest.raises(RuntimeError, match="credit balance is too low"):
        await _search(refused, calls)
    assert len(calls) == 1, "a fresh 402 verdict must skip the round trip"


@pytest.mark.asyncio
async def test_401_asks_to_sign_in_again_and_is_not_cached() -> None:
    calls: list[httpx.Request] = []
    with pytest.raises(RuntimeError, match="local-operator login radient"):
        await _search(
            lambda _r: httpx.Response(401, json={"error": "invalid API key format"}), calls
        )
    assert radient_module.radient_credit_refusal_remaining() is None
    with pytest.raises(RuntimeError):
        await _search(lambda _r: httpx.Response(401), calls)
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_200_with_error_raises_the_server_text() -> None:
    with pytest.raises(RuntimeError, match="Radient search failed: upstream boom"):
        await _search(
            lambda _r: httpx.Response(
                200, json={"query": "q", "results": [], "error": "upstream boom"}
            )
        )


@pytest.mark.asyncio
async def test_empty_results_return_an_empty_response_for_the_chain_to_skip() -> None:
    response = await _search(lambda _r: httpx.Response(200, json={"query": "q", "results": []}))
    assert response.sources == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "match"),
    [
        (lambda _r: httpx.Response(200, text="<html>"), "non-JSON"),
        (lambda _r: httpx.Response(200, json=["not", "an", "object"]), "non-object"),
        (lambda _r: httpx.Response(500, text="boom"), "Radient returned HTTP 500"),
    ],
)
async def test_malformed_and_server_errors_raise(handler, match) -> None:
    with pytest.raises(RuntimeError, match=match):
        await _search(handler)


@pytest.mark.asyncio
async def test_a_missing_credential_at_call_time_names_the_login(monkeypatch) -> None:
    async def no_token(_c, _b):
        return ""

    monkeypatch.setattr(radient_module, "_radient_token", no_token)
    calls: list[httpx.Request] = []
    with pytest.raises(RuntimeError, match="not signed in to Radient"):
        await _search(lambda _r: httpx.Response(200, json={}), calls)
    assert calls == []


def test_the_sync_client_model_keeps_cost_and_total_found() -> None:
    from local_operator.clients.radient import RadientSearchResponse

    parsed = RadientSearchResponse.model_validate(
        {"query": "q", "results": [], "cost": COST, "total_found": 7}
    )
    assert parsed.cost == COST
    assert parsed.total_found == 7


def test_a_string_amount_is_billed_not_replaced_by_the_list_price() -> None:
    """R1-4 (PR #4553 review round 1): the Radient cost contract allows a decimal
    STRING ``amount_usd``; it used to fall through to the $0.01 list price."""
    cost, _usage = radient_module._search_cost({"cost": {**COST, "amount_usd": "0.0025"}})
    assert cost.usd == pytest.approx(0.0025)
    assert cost.priced_from_usage is True
    assert "Radient sent no cost" not in cost.basis


@pytest.mark.asyncio
async def test_the_402_verdict_belongs_to_one_account_at_one_hub(monkeypatch) -> None:
    """R1-6: a remembered 402 must not skip a DIFFERENT (funded) account or hub."""
    tokens = iter(["account-a", "account-a", "account-b"])

    async def token(_c, _b):
        return next(tokens)

    monkeypatch.setattr(radient_module, "_radient_token", token)
    calls: list[httpx.Request] = []
    refused = lambda _r: httpx.Response(402, json={"error": "insufficient credits"})  # noqa: E731
    with pytest.raises(RuntimeError, match="credit balance is too low"):
        await _search(refused, calls)
    # Same account: skipped locally, no request.
    with pytest.raises(RuntimeError, match="credit balance is too low"):
        await _search(refused, calls)
    assert len(calls) == 1
    # A different account reaches the server at once.
    response = await _search(
        lambda _r: httpx.Response(200, json={"results": [], "cost": COST}), calls
    )
    assert len(calls) == 2
    assert response.provider == "radient"
    # The cache holds a fingerprint, never the bearer itself.
    assert all("account-a" not in fp for _b, fp in radient_module._RADIENT_CREDIT_REFUSALS)


@pytest.mark.asyncio
async def test_a_served_search_clears_that_hubs_refusal() -> None:
    """A 200 proves the hub is funded again, so the status surfaces stop saying
    "out of credits" for it."""
    radient_module._remember_credit_refusal(BASE, "someone-else")
    assert radient_module.radient_credit_refusal_remaining() is not None
    await _search(lambda _r: httpx.Response(200, json={"results": [], "cost": COST}))
    assert radient_module.radient_credit_refusal_remaining() is None
