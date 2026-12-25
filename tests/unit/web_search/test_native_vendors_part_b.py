"""Native-search vendors, part B (google, kimi, zai, mistral, openrouter).

Same seams as ``test_native_vendors.py`` (whose helpers are reused): credentials
are pinned at ``web_search.native.credentials`` and every transport runs over
``httpx.MockTransport``. ``openrouter_responses_live.json`` is a trimmed, redacted
LIVE capture (2026-11-24); the other part-B fixtures are documented shapes
(no credential for those legs on the probe machine; each file's ``_note`` says so).

The chain rows put the plan-class Z.AI leg in the NATIVE band before Radient and
the model-key legs after it, cheapest-first (design §6 rows 7-9 with part-B
vendors in place).
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from local_operator.web_search.models import WebSearchSettings
from local_operator.web_search.native import google, kimi, mistral
from local_operator.web_search.native import openai as openai_vendor
from local_operator.web_search.native import openrouter, zai
from tests.unit.web_search.test_native_vendors import DEFAULT_FREE, FREE_MODES
from tests.unit.web_search.test_native_vendors import WebSearchService as _Service
from tests.unit.web_search.test_native_vendors import (
    _creds,
    _fixture,
    _key_bands,
    _modes,
    _run,
)

PART_B = ("google", "kimi", "zai", "mistral", "openrouter")


def _body(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content)


def test_part_b_vendors_are_registered_as_provider_ids() -> None:
    from local_operator.web_defaults import WEB_SEARCH_PROVIDER_IDS
    from local_operator.web_search.models import PROVIDER_IDS
    from local_operator.web_search.providers import NATIVE_VENDORS, PROVIDERS

    for vendor_id in PART_B:
        assert vendor_id in PROVIDER_IDS
        assert vendor_id in WEB_SEARCH_PROVIDER_IDS  # settable from /settings
        assert vendor_id in NATIVE_VENDORS
        assert PROVIDERS[vendor_id].search is not None


# -- OpenRouter (live fixture) ----------------------------------------------------


@pytest.mark.asyncio
async def test_openrouter_records_the_billed_cost_and_its_search_item(monkeypatch) -> None:
    _creds(monkeypatch, keys={"openrouter"})
    payload = _fixture("openrouter_responses_live.json")
    response, seen = await _run("openrouter", lambda _r: httpx.Response(200, json=payload))
    assert str(seen[0].url) == openrouter.RESPONSES_URL
    assert seen[0].headers["authorization"] == "Bearer " + "test-key"
    assert seen[0].headers["http-referer"] == "https://local-operator.com"
    assert seen[0].headers["x-openrouter-title"] == "Local Operator"
    assert seen[0].headers["x-title"] == "Local Operator"
    assert seen[0].headers["x-openrouter-categories"] == "cli-agent,personal-agent"
    tool = _body(seen[0])["tools"][0]
    assert tool["type"] == "openrouter:web_search"
    assert tool["parameters"] == {"engine": "exa", "max_results": 5, "max_uses": 1}
    assert [s.url for s in response.sources][:1] == [
        "https://www.python.org/downloads/release/python-3152/"
    ]
    assert len(response.sources) >= 3
    # The count comes from usage.server_tool_use_details, not a guessed item type.
    assert response.usage is not None
    assert response.usage.server_searches == 1
    assert response.cost is not None
    assert response.cost.usd == pytest.approx(0.007238)
    assert response.cost.basis == openrouter.BASIS_BILLED and response.cost.priced_from_usage
    assert response.request_id == "gen-REDACTED"


@pytest.mark.asyncio
async def test_openrouter_without_billed_cost_falls_back_to_the_estimate(monkeypatch) -> None:
    _creds(monkeypatch, keys={"openrouter"})
    payload = _fixture("openrouter_responses_live.json")
    payload["usage"].pop("cost")
    response, _seen = await _run("openrouter", lambda _r: httpx.Response(200, json=payload))
    assert response.cost is not None
    assert response.cost.basis != openrouter.BASIS_BILLED
    assert response.cost.usd is not None
    assert response.cost.usd >= openrouter.FEE_USD


def test_openrouter_search_item_counts_and_carries_sources() -> None:
    from local_operator.web_search.native import responses_wire

    payload = _fixture("openrouter_responses_live.json")
    del payload["usage"]["server_tool_use_details"]
    # Without the usage count the ``openrouter:web_search`` item is the count.
    assert responses_wire.search_call_count(payload) == 1
    for item in payload["output"]:
        if item["type"] == "message":
            item["content"][0]["annotations"] = []
    sources, _answer = responses_wire.parse_responses_search(payload, 5, "OpenRouter")
    assert sources, "consulted pages on the openrouter:web_search item were dropped"


# -- Google ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_google_grounding_sends_the_key_in_a_header_and_prices_fee_plus_tokens(
    monkeypatch,
) -> None:
    _creds(monkeypatch, keys={"google"}, key="AIza-SECRET")
    payload = _fixture("google_grounding_documented.json")
    response, seen = await _run("google", lambda _r: httpx.Response(200, json=payload))
    assert str(seen[0].url) == f"{google.API_BASE}/{google.HOST_MODEL}:generateContent"
    assert "AIza-SECRET" not in str(seen[0].url)
    assert seen[0].headers["x-goog-api-key"] == "AIza-SECRET"
    assert _body(seen[0])["tools"] == [{"google_search": {}}]
    assert [s.title for s in response.sources] == ["python.org", "blog.python.org"]
    assert response.sources[0].snippet == "Python 3.15.2 is the latest stable release."
    # Tool-use prompt tokens are input; thinking tokens are output.
    assert response.usage is not None
    assert response.usage.input_tokens == 912 and response.usage.output_tokens == 100
    assert response.usage.server_searches == 1
    assert response.cost is not None
    assert response.cost.priced_from_usage
    assert response.cost.usd is not None
    assert response.cost.usd > google.FEE_USD
    assert google.BASIS_NOTE in response.cost.basis


@pytest.mark.asyncio
async def test_google_ungrounded_answer_is_a_leg_failure(monkeypatch) -> None:
    _creds(monkeypatch, keys={"google"})
    payload = {"candidates": [{"content": {"parts": [{"text": "From memory: 3.12"}]}}]}
    with pytest.raises(RuntimeError, match="no grounding sources"):
        await _run("google", lambda _r: httpx.Response(200, json=payload))


# -- Kimi --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kimi_key_leg_is_a_search_api_priced_per_call(monkeypatch) -> None:
    _creds(monkeypatch, keys={"kimi"})
    payload = _fixture("kimi_search_documented.json")
    response, seen = await _run("kimi", lambda _r: httpx.Response(200, json=payload))
    assert [str(r.url) for r in seen] == [kimi.KEY_SEARCH_URLS[0]]
    assert _body(seen[0]) == {
        "text_query": "latest stable Python release",
        "limit": 5,
        "enable_page_crawling": False,
        "timeout_seconds": 30,
    }
    assert response.auth_mode == "api-key" and response.answer is None
    assert response.sources[0].published_date == "2026-10-25"
    assert response.cost is not None
    assert response.cost.usd == pytest.approx(0.002)


@pytest.mark.asyncio
async def test_kimi_key_retries_the_international_host_only_on_401(monkeypatch) -> None:
    _creds(monkeypatch, keys={"kimi"})
    payload = _fixture("kimi_search_documented.json")

    def by_host(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.moonshot.cn":
            return httpx.Response(401, json={"error": {"message": "Invalid Authentication"}})
        return httpx.Response(200, json=payload)

    response, seen = await _run("kimi", by_host)
    assert [r.url.host for r in seen] == ["api.moonshot.cn", "api.moonshot.ai"]
    assert response.sources

    with pytest.raises(RuntimeError, match="HTTP 429"):
        _response, seen = await _run("kimi", lambda _r: httpx.Response(429, text="slow down"))


@pytest.mark.asyncio
async def test_kimi_empty_results_fail_and_are_not_charged(monkeypatch) -> None:
    _creds(monkeypatch, keys={"kimi"})
    with pytest.raises(RuntimeError, match="no results"):
        await _run("kimi", lambda _r: httpx.Response(200, json={"search_results": []}))


def test_kimi_code_plan_leg_is_not_offered_until_probed(monkeypatch) -> None:
    _creds(monkeypatch, oauth={"kimi"})
    assert kimi.PLAN_LEG_PROBED is False
    assert kimi._modes(None, WebSearchSettings()) == []


@pytest.mark.asyncio
async def test_kimi_code_plan_leg_sends_the_grant_and_device_headers(monkeypatch) -> None:
    monkeypatch.setattr(kimi, "PLAN_LEG_PROBED", True)
    _creds(monkeypatch, keys={"kimi"}, oauth={"kimi"})
    payload = _fixture("kimi_search_documented.json")
    response, seen = await _run("kimi", lambda _r: httpx.Response(200, json=payload), mode="plan")
    assert str(seen[0].url) == kimi.PLAN_SEARCH_URL
    assert seen[0].headers["authorization"] == "Bearer test-grant"
    assert seen[0].headers["x-msh-platform"] == "kimi_cli"
    assert response.cost is not None
    assert response.auth_mode == "plan" and response.cost.usd is None


# -- Z.AI --------------------------------------------------------------------------


def test_zai_is_plan_class_with_either_credential(monkeypatch) -> None:
    _creds(monkeypatch, keys={"zai"})
    assert zai._modes(None, WebSearchSettings()) == [("plan", "plan")]
    _creds(monkeypatch, oauth={"zai"})
    assert zai._modes(None, WebSearchSettings()) == [("plan", "plan")]
    _creds(monkeypatch)
    assert zai._modes(None, WebSearchSettings()) == []


@pytest.mark.asyncio
async def test_zai_calls_web_search_prime_with_the_grant_first(monkeypatch) -> None:
    _creds(monkeypatch, keys={"zai"}, oauth={"zai"})
    payload = _fixture("zai_mcp_documented.json")
    response, seen = await _run("zai", lambda _r: httpx.Response(200, json=payload))
    assert str(seen[0].url) == zai.MCP_URL
    assert seen[0].headers["authorization"] == "Bearer test-grant"
    body = _body(seen[0])
    assert body["method"] == "tools/call"
    assert body["params"]["name"] == "webSearchPrime"
    assert body["params"]["arguments"]["search_query"] == "latest stable Python release"
    assert [s.url for s in response.sources] == [
        "https://www.python.org/downloads/",
        "https://www.python.org/downloads/release/python-3152/",
    ]
    assert response.cost is not None
    assert response.cost.usd is None and "GLM Coding Plan" in response.cost.basis


@pytest.mark.asyncio
async def test_zai_http_200_refusal_body_is_a_leg_failure(monkeypatch) -> None:
    _creds(monkeypatch, keys={"zai"})
    # Reproduced 2026-11-24 with no credential: HTTP 200, not a JSON-RPC envelope.
    refusal = {"code": 1001, "msg": "Authentication parameter not received", "success": False}
    with pytest.raises(RuntimeError, match="refused: 1001"):
        await _run("zai", lambda _r: httpx.Response(200, json=refusal))


# -- Mistral -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mistral_reads_tool_references_and_counts_connector_tokens(monkeypatch) -> None:
    _creds(monkeypatch, keys={"mistral"})
    payload = _fixture("mistral_conversations_documented.json")
    response, seen = await _run("mistral", lambda _r: httpx.Response(200, json=payload))
    assert str(seen[0].url) == mistral.CONVERSATIONS_URL
    body = _body(seen[0])
    assert body["tools"] == [{"type": "web_search"}] and body["store"] is False
    assert [s.title for s in response.sources] == [
        "Python Release Python 3.15.2",
        "Download Python",
    ]
    assert response.answer == "Python 3.15.2 is the latest stable release."
    assert response.usage is not None
    assert response.usage.input_tokens == 188 + 7112
    assert response.usage.server_searches == 1
    # The -latest alias is not in the price registry: fee only, stated as a floor.
    assert response.cost is not None
    assert response.cost.usd == pytest.approx(0.03) and "floor" in response.cost.basis


@pytest.mark.asyncio
@pytest.mark.parametrize("vendor", PART_B)
async def test_part_b_http_errors_carry_the_body_never_the_credential(monkeypatch, vendor) -> None:
    if vendor == "kimi":
        monkeypatch.setattr(kimi, "PLAN_LEG_PROBED", False)
    _creds(monkeypatch, keys={vendor}, key="sk-SECRET")
    with pytest.raises(RuntimeError) as caught:
        await _run(vendor, lambda _r: httpx.Response(403, json={"error": "forbidden"}))
    assert "HTTP 403" in str(caught.value) and "sk-SECRET" not in str(caught.value)


# -- the chain (design §6) -----------------------------------------------------------


def _chain(monkeypatch, tmp_path, *, radient, plan=(), model_keys=(), **cfg):
    from local_operator.web_search import radient as radient_module

    radient_module.reset_radient_credit_cache_for_tests()
    modes = dict(FREE_MODES)
    if radient:
        modes["radient"] = "radient-credits"
    _modes(monkeypatch, modes)
    monkeypatch.setattr(openai_vendor, "PLAN_LEG_PROBED", "openai" in plan)
    _creds(monkeypatch, keys=set(model_keys), oauth=set(plan))
    settings = WebSearchSettings(strategy="ordered", **cfg)
    return [leg.label for leg in _Service(settings, tmp_path).candidate_legs()]


#: Every part-B model-key vendor plus two part-A ones, cheapest-first:
#: kimi $0.002 < xai $0.005 < openrouter $0.007 < anthropic $0.01 < google $0.014
#: < mistral $0.03, whatever their registration order.
PAID = ("mistral", "google", "anthropic", "openrouter", "xai", "kimi")
PAID_ORDER = ["kimi", "xai", "openrouter", "anthropic", "google", "mistral"]


def test_row07b_zai_plan_leg_joins_native_before_radient(tmp_path, monkeypatch) -> None:
    chain = _chain(monkeypatch, tmp_path, radient=True, plan=("zai",))
    assert chain == [*DEFAULT_FREE, "zai", "radient"]


def test_row08b_model_key_legs_sort_cheapest_first_after_radient(tmp_path, monkeypatch) -> None:
    chain = _chain(monkeypatch, tmp_path, radient=True, model_keys=PAID)
    assert chain == [*DEFAULT_FREE, *_key_bands(["radient"], [], PAID_ORDER)]


def test_row09b_plans_then_radient_then_model_keys(tmp_path, monkeypatch) -> None:
    # A stored Z.AI KEY is still a plan leg: the key is the Coding Plan's own.
    chain = _chain(monkeypatch, tmp_path, radient=True, plan=("openai",), model_keys=("zai", *PAID))
    assert chain == [*DEFAULT_FREE, "openai", "zai", *_key_bands(["radient"], [], PAID_ORDER)]


def test_row12b_listing_a_paid_leg_first_never_lifts_it_past_radient(tmp_path, monkeypatch):
    chain = _chain(
        monkeypatch,
        tmp_path,
        radient=True,
        plan=("zai",),
        model_keys=("mistral", "kimi"),
        providers=["mistral", "radient", "zai"],
    )
    assert chain == [*DEFAULT_FREE, "zai", *_key_bands(["radient"], [], ["mistral", "kimi"])]


# -- PR #4569 round-1 remediation -------------------------------------------------


def test_model_key_native_legs_sit_after_radient_by_operator_decision() -> None:
    # Operator decision 2026-11-24: plan-class native legs run BEFORE Radient,
    # model-key native legs AFTER it. The matrix rows read this constant through
    # `_key_bands` by design, so this is the one explicit pin (review C-NIT-1).
    from local_operator.web_search.providers import NATIVE_MODEL_KEY_BAND

    assert NATIVE_MODEL_KEY_BAND == "metered"


@pytest.mark.asyncio
async def test_alibaba_reads_the_qwen3_billed_count_under_usage_x_tools(monkeypatch) -> None:
    # One `web_search_call` item but three billed searches: counting items is
    # what Alibaba says NOT to do, and it under-recorded the fee (C-MINOR-1).
    from local_operator.web_search.native import responses_wire

    _creds(monkeypatch, keys={"alibaba"})
    payload = _fixture("alibaba_responses_x_tools_documented.json")
    assert sum(1 for item in payload["output"] if item["type"] == "web_search_call") == 1
    assert responses_wire.search_call_count(payload) == 3
    response, _seen = await _run("alibaba", lambda _r: httpx.Response(200, json=payload))
    assert response.usage is not None and response.usage.server_searches == 3
    assert response.cost is not None and response.cost.usd == pytest.approx(0.03)


def test_native_setup_hints_name_a_command_that_stores_the_model_key() -> None:
    # `search setup <vendor>` has no branch for native vendors and stored
    # nothing; the hint must name the login (or credential) that does (C-MINOR-2).
    from local_operator.web_search.native import NATIVE_SEARCH_VENDORS
    from local_operator.web_search.providers import provider_setup_hint

    expected = {
        "openai": "`local-operator login openai-api-key` (OPENAI_API_KEY)",
        "anthropic": "`local-operator login anthropic-key` (ANTHROPIC_API_KEY)",
        "kimi": "`local-operator credential update KIMI_API_KEY` (KIMI_API_KEY)",
        "google": "`local-operator login google` (GOOGLE_AI_STUDIO_API_KEY)",
        "zai": "`local-operator login zai` (ZAI_API_KEY)",
    }
    for vendor_id in NATIVE_SEARCH_VENDORS:
        hint = provider_setup_hint(vendor_id)  # type: ignore[arg-type]
        assert "search setup" not in hint, (vendor_id, hint)
        if vendor_id in expected:
            assert hint == expected[vendor_id]


def _statuses(monkeypatch, tmp_path, *, modes=None, settings=None, **creds):
    from local_operator.web_search import radient as radient_module
    from local_operator.web_search.providers import provider_statuses

    radient_module.reset_radient_credit_cache_for_tests()
    _modes(monkeypatch, {**FREE_MODES, **(modes or {})})
    _creds(monkeypatch, **creds)
    rows = provider_statuses(settings or WebSearchSettings(), tmp_path)
    return {row.id: row for row in rows}


def test_key_class_native_rows_read_auto_native_paid(tmp_path, monkeypatch) -> None:
    # The plan rows say `auto native (plan)`; their paid twins said `auto paid`,
    # so the pair never read as a pair (design D5). DeepSeek keeps `auto paid`.
    from local_operator.web_search.providers import (
        provider_state_code,
        provider_state_label,
    )

    rows = _statuses(
        monkeypatch, tmp_path, modes={"deepseek": "api-key"}, keys={"openrouter", "mistral"}
    )
    for vendor_id in ("openrouter", "mistral"):
        assert provider_state_code(rows[vendor_id]) == "auto native paid"
        assert provider_state_label(rows[vendor_id]) == "auto native (paid)"
    assert provider_state_code(rows["deepseek"]) == "auto paid"


def test_a_signed_in_claude_user_is_pointed_at_the_opt_in(tmp_path, monkeypatch) -> None:
    # Grant stored, toggle off (default): the row used to say only `needs setup`
    # with the API-key detail, never naming the setting (design D2).
    from local_operator.web_search.providers import PROVIDERS, provider_copy

    static = provider_copy(PROVIDERS["anthropic"].detail)
    off = _statuses(monkeypatch, tmp_path, oauth={"anthropic"})["anthropic"]
    assert not off.available
    assert "Claude sign-in search (paid)" in off.detail and "/settings" in off.detail
    assert off.detail != static
    on = _statuses(
        monkeypatch,
        tmp_path,
        oauth={"anthropic"},
        settings=WebSearchSettings(claude_subscription_search=True),
    )["anthropic"]
    assert on.detail == static
    keyed = _statuses(monkeypatch, tmp_path, oauth={"anthropic"}, keys={"anthropic"})["anthropic"]
    assert keyed.detail == static
    nothing = _statuses(monkeypatch, tmp_path)["anthropic"]
    assert nothing.detail == static


def test_claude_toggle_copy_names_the_cost_and_fits_80_columns() -> None:
    # The opt-in is where a user decides to spend money; "sign-in" alone read as
    # "included in my plan" and the help clipped at 80 columns (design D1).
    from rich.cells import cell_len

    from local_operator.i18n.catalogues import load_catalogue
    from local_operator.i18n.resolve import SUPPORTED_LOCALES

    prefix = "wire.settings.web_search_claude_subscription_search"
    en = load_catalogue("en", "wire.settings")
    # "(paid)", not the ledger's "(billed)": 30 cells clipped the cost word at the
    # page's 29-cell label budget in the rendered frame.
    assert en[f"{prefix}.label"].endswith("(paid)")
    assert en[f"{prefix}.help"].startswith("Bills ")
    for locale in SUPPORTED_LOCALES:
        catalogue = load_catalogue(locale, "wire.settings")
        assert cell_len(catalogue[f"{prefix}.label"]) <= 29, locale
        assert cell_len(catalogue[f"{prefix}.help"]) <= 80, locale
        assert "Radient" in catalogue[f"{prefix}.help"], locale
