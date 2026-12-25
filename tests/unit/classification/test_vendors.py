"""The wire codec, the error taxonomy, and per-leg credential resolution.

Every test here drives the real leg classes over ``httpx.MockTransport``: the
request body, the status mapping and the response parsing are the parts a live
call would exercise, and doing it through the transport keeps the suite
hermetic. The one live call lives in ``test_live_openrouter.py``.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from local_operator.classification.types import (
    DecisionRequest,
    DecisionSchemaError,
    DecisionVendorError,
    Question,
)
from local_operator.classification.vendors import (
    OPENROUTER_MODEL,
    OpenRouterVendor,
    RadientVendor,
    TypeSafeVendor,
    build_vendor,
    questions_payload,
    request_body,
)
from local_operator.clients.radient_attribution import radient_client_headers
from tests.unit.classification.support import TEST_KEY, store_row

pytestmark = pytest.mark.asyncio

KEY = TEST_KEY


def request_of(*questions: Question) -> DecisionRequest:
    return DecisionRequest(state={"request": "deploy core to qa"}, questions=questions)


async def credential_of(vendor: Any, manager: Any) -> str | None:
    """The plain string a leg would send, or ``None`` — keeps assertions short."""
    value = await vendor.credential(manager)
    return value.get_secret_value() if value is not None else None


def choice_question(criteria: dict[str, str] | None = None) -> Question:
    return Question(
        id="recommend_skill",
        kind="choice",
        instructions="Which skill, if any, fits?",
        criteria=criteria or {"minerva-deploy": "Deploys a service", "none": "Nothing fits"},
    )


def client_for(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=httpx.Timeout(5.0))


def json_response(payload: object, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


# ---------------------------------------------------------------------------
# The request shape (§3)
# ---------------------------------------------------------------------------


async def test_choice_criteria_are_strings_and_score_criteria_are_an_array() -> None:
    """The measured shape, asserted as a shape rather than as "it works".

    A ``choice`` criterion value that is an object is what the contract forbids
    on the alpha route; a ``score`` criterion is an array because the vendor
    answers a score question with a float index into it. Both are asserted on
    the serialized payload, which is what actually goes on the wire.
    """
    payload = questions_payload(
        (
            choice_question(),
            Question(id="effort", kind="score", instructions="how hard?", criteria=("low", "high")),
            Question(
                id="needs_skill",
                kind="noul",
                instructions="needed?",
                criteria={"true": "yes", "false": "no"},
            ),
        )
    )
    assert payload["recommend_skill"] == {
        "type": "choice",
        "instructions": "Which skill, if any, fits?",
        "criteria": {"minerva-deploy": "Deploys a service", "none": "Nothing fits"},
    }
    assert all(isinstance(value, str) for value in payload["recommend_skill"]["criteria"].values())
    assert payload["effort"]["criteria"] == ["low", "high"]
    assert payload["needs_skill"]["criteria"] == {"true": "yes", "false": "no"}
    # And the whole body survives JSON round-tripping, i.e. no tuple leaks.
    assert json.loads(json.dumps(request_body(request_of(choice_question()), "m")))["model"] == "m"


async def test_the_leg_sends_the_measured_body_shape(manager) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return json_response(
            {
                "model": "typesafe/jev-1.13-20260917",
                "answers": {
                    "recommend_skill": {
                        "type": "choice",
                        "choice": "minerva-deploy",
                        "probabilities": {"minerva-deploy": 0.91, "none": 0.09},
                        "confidence": 0.88,
                    }
                },
                "usage": {"input_tokens": 519, "output_tokens": 102, "cost": 0.000021798},
            }
        )

    vendor = OpenRouterVendor(manager, client=client_for(handler))
    response = await vendor.decide(request_of(choice_question()), timeout_s=5.0)

    assert seen == [
        {
            "model": OPENROUTER_MODEL,
            "state": {"request": "deploy core to qa"},
            "questions": {
                "recommend_skill": {
                    "type": "choice",
                    "instructions": "Which skill, if any, fits?",
                    "criteria": {"minerva-deploy": "Deploys a service", "none": "Nothing fits"},
                }
            },
        }
    ]
    assert response.vendor == "openrouter"
    assert response.model == "typesafe/jev-1.13-20260917"
    assert response.input_tokens == 519
    assert response.output_tokens == 102
    assert response.cost_usd == pytest.approx(0.000021798)
    answer = response.answers["recommend_skill"]
    assert (answer.kind, answer.value, answer.confidence) == ("choice", "minerva-deploy", 0.88)
    assert answer.probabilities == {"minerva-deploy": 0.91, "none": 0.09}
    assert response.latency_s >= 0.0


async def test_the_model_override_replaces_the_vendors_own_id(manager) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return json_response({"model": "x", "answers": {}})

    vendor = OpenRouterVendor(manager, model="typesafe/jev-next", client=client_for(handler))
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert seen[0]["model"] == "typesafe/jev-next"


async def test_only_openrouter_decision_vendor_headers_carry_attribution(manager) -> None:
    secret = "synthetic-header-secret"
    base = {"Authorization": "Bearer " + secret, "Content-Type": "application/json"}
    # OpenRouter app-attribution headers (HTTP-Referer / X-OpenRouter-*) stay
    # exclusive to OpenRouter; Radient carries its own X-Radient-* harness
    # attribution and TypeSafe native carries neither.
    assert RadientVendor(manager)._headers(secret) == {
        **base,
        **radient_client_headers(),
    }
    assert TypeSafeVendor(manager)._headers(secret) == base

    or_headers = OpenRouterVendor(manager)._headers(secret)
    assert or_headers == {
        **base,
        "HTTP-Referer": "https://local-operator.com",
        "X-OpenRouter-Title": "Local Operator",
        "X-Title": "Local Operator",
        "X-OpenRouter-Categories": "cli-agent,personal-agent",
    }


async def test_openrouter_vendor_decide_sends_attribution_on_the_wire(manager, monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return json_response({"model": OPENROUTER_MODEL, "answers": {}})

    vendor = OpenRouterVendor(manager, client=client_for(handler))
    monkeypatch.setattr(
        vendor, "credential", AsyncMock(return_value=SecretStr("synthetic-or-decision"))
    )
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)

    assert len(seen) == 1
    assert str(seen[0].url) == "https://openrouter.ai/api/alpha/decisions"
    assert seen[0].headers["authorization"] == "Bearer " + "synthetic-or-decision"
    assert seen[0].headers["content-type"] == "application/json"
    assert seen[0].headers["http-referer"] == "https://local-operator.com"
    assert seen[0].headers["x-openrouter-title"] == "Local Operator"
    assert seen[0].headers["x-title"] == "Local Operator"
    assert seen[0].headers["x-openrouter-categories"] == "cli-agent,personal-agent"


# ---------------------------------------------------------------------------
# The answer shapes (§3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("probability", [0, 0.59, 1])
async def test_a_noul_answer_is_a_probability_with_no_distribution(manager, probability) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "model": "jev-1.13-20260917",
                "answers": {"needs_skill": {"type": "noul", "noul": probability}},
                "usage": {"input_tokens": 380, "output_tokens": 60, "cost": 0.00001596},
            }
        )

    question = Question(
        id="needs_skill", kind="noul", instructions="needed?", criteria={"true": "y", "false": "n"}
    )
    response = await OpenRouterVendor(manager, client=client_for(handler)).decide(
        request_of(question), timeout_s=5.0
    )
    answer = response.answers["needs_skill"]
    assert (answer.kind, answer.value) == ("noul", probability)
    assert isinstance(answer.value, float)
    assert answer.probabilities == {}
    assert answer.confidence is None


@pytest.mark.parametrize(
    "invalid",
    [
        True,
        False,
        -1,
        1.01,
        pytest.param(10**400, id="oversized-int"),
        float("nan"),
        float("inf"),
        float("-inf"),
        "0",
        None,
    ],
)
async def test_invalid_noul_is_a_response_error(manager, invalid) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # httpx's json= encoder rejects non-finite numbers before the decoder sees them.
        body = {"answers": {"action": {"type": "noul", "noul": invalid}}}
        return httpx.Response(200, content=json.dumps(body))

    question = Question("action", "noul", "Change?", {"true": "Modify it", "false": "Just look"})
    async with client_for(handler) as client:
        with pytest.raises(DecisionVendorError) as exc:
            await TypeSafeVendor(manager, client=client).decide(request_of(question), timeout_s=5.0)
    assert exc.value.kind == "response"


async def test_a_score_answer_is_the_float_the_vendor_reported(manager) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "answers": {
                    "effort": {
                        "type": "score",
                        "score": 1.11,
                        "legend": {"0": "trivial", "1": "routine", "2": "complex"},
                        "probabilities": {"0": 0.01, "1": 0.87, "2": 0.12},
                        "confidence": 0.81,
                    }
                }
            }
        )

    question = Question(id="effort", kind="score", instructions="how hard?", criteria=("a", "b"))
    response = await TypeSafeVendor(manager, client=client_for(handler)).decide(
        request_of(question), timeout_s=5.0
    )
    answer = response.answers["effort"]
    assert (answer.kind, answer.value, answer.confidence) == ("score", 1.11, 0.81)
    assert answer.probabilities == {"0": 0.01, "1": 0.87, "2": 0.12}


async def test_a_missing_cost_stays_missing(manager) -> None:
    """Neither source stated an amount, so the figure is unknown — never 0.

    The body carries no ``usage.cost`` AND no top-level ``cost`` object, which is
    the only shape that is genuinely unknown now that the Radient route's ``cost``
    object IS read (see the ``_server_cost_usd`` cases below).
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"answers": {}, "usage": {"input_tokens": 12}})

    response = await TypeSafeVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )
    assert response.cost_usd is None
    assert response.input_tokens == 12
    # The vendor sent a count for input and nothing for output, so output is
    # "not reported" rather than zero — a distinction the cost line depends on.
    assert response.output_tokens is None


async def test_absent_counts_are_none_while_a_reported_zero_is_zero(manager) -> None:
    """``usage`` is optional on this wire, and ``0`` is a legal figure in it.

    Both directions matter. A body with no ``usage`` block at all (the shape the
    live route is free to send, and the one that produced a fabricated
    ``tokens=0/0`` beside a real cost) must come back as ``None``; and a leg that
    really did report zero output tokens — Radient's documented billing shape —
    must come back as ``0``, because collapsing the two would make the operator's
    cost line unable to say which happened.
    """

    def no_usage(request: httpx.Request) -> httpx.Response:
        return json_response({"answers": {}})

    def explicit_zero(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "answers": {},
                "usage": {"input_tokens": 0, "output_tokens": 0, "cost": 0.000021},
            }
        )

    absent = await TypeSafeVendor(manager, client=client_for(no_usage)).decide(
        request_of(choice_question()), timeout_s=5.0
    )
    assert absent.input_tokens is None
    assert absent.output_tokens is None
    assert absent.cost_usd is None

    reported = await TypeSafeVendor(manager, client=client_for(explicit_zero)).decide(
        request_of(choice_question()), timeout_s=5.0
    )
    assert reported.input_tokens == 0
    assert reported.output_tokens == 0
    assert reported.cost_usd == pytest.approx(0.000021)


async def test_a_radient_top_level_cost_object_is_the_stated_charge(manager) -> None:
    """The measured Radient wire shape: no ``usage.cost``, a top-level ``cost``.

    Captured read-only from ``api.radienthq.com/v1/decisions`` on 2026-10-16. The
    route sends ``usage`` with token counts and NO ``cost`` key, and states the
    exact per-call charge in a versioned top-level object instead — which the
    parser used to drop, leaving a priced inference row beside a ``$—``
    classification row tagged "price not stated".
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "model": "jev-1.13",
                "answers": {},
                "usage": {"input_tokens": 310, "output_tokens": 16},
                "cost": {
                    "v": 1,
                    "amount_usd": 1.3692e-05,
                    "basis": "billed",
                    "units": 326,
                    "unit": "token",
                    "unit_price_usd": 4.2e-08,
                    "provider": "typesafe",
                    "model": "jev-1.13",
                    "usage_record_id": "a1b2c3d4e5f60718293a4b5c",
                    "price_version": "decisions-rate@2026-09-19",
                },
            }
        )

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    # Amount: the adapter's integer micro-USD (13.692 -> 14, ROUND_HALF_UP)
    # divided by 1e6 — the brief's explicit unit rule. NOTE the quantisation:
    # the ledger's currency is micro-USD, so the USD figure is the MICROS' own
    # value (1.4e-05), not a bit-exact echo of the wire float (1.3692e-05). The
    # stored number that matters is the integer 14 (asserted in the unit-pin
    # test below, at both boundaries); this float only feeds display and
    # ``Recommendation.cost_usd``, and it is derived, never re-read from the wire.
    # The brief's two assertions ("equals amount_usd exactly" AND "micro 14")
    # cannot both hold at 1.3692e-05: the round trip through integer micros is
    # lossy by construction. The unit pin wins — it is the one that catches a
    # 1000x slip — and the equivalence is pinned to the micros instead.
    assert response.cost_usd == 14 / 1_000_000
    assert response.cost_basis == "billed", "a settled charge is billed, not a guess"
    # The token counts still come from ``usage``, which this route does send.
    assert (response.input_tokens, response.output_tokens) == (310, 16)


async def test_the_top_level_amount_is_absolute_usd_and_converts_at_one_e6(manager) -> None:
    """Pin the UNIT: ``amount_usd`` is this call's absolute USD, so micros are x1e6.

    ``1.3692e-05`` USD is 13.692 micro-USD, which the adapter rounds HALF_UP to
    ``14`` and which must come back as the SAME dollar figure — a 1000x slip
    (per-1k vs per-1M thinking, or a forgotten ``1e6``) cannot pass silently.
    The per-1k/per-1M trap belongs to token-RATE rows; this path only mirrors
    the adapter's own ``amount x 1_000_000``. Asserted at BOTH boundaries: the
    adapter's integer micros and the parser's float USD.
    """
    from local_operator.clients.radient_cost import cost_from_payload

    payload = {"answers": {}, "cost": {"v": 1, "amount_usd": 1.3692e-05, "basis": "billed"}}
    parsed = cost_from_payload(payload)
    assert parsed is not None
    assert parsed.amount_micro == 14, "13.692 micro-USD rounds to 14"
    # The round trip the parser performs: micros back to USD. 14 micros is
    # 1.4e-05, whose scale is the measured 1.3692e-05 — not 1.3692e-02 (a
    # 1000x miss) and not 1.3692e-08 (a missed factor of 1000 the other way).
    assert 1e-05 < parsed.amount_micro / 1_000_000 < 2e-05

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(payload)

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )
    assert response.cost_usd == pytest.approx(1.4e-05)
    assert response.cost_usd == pytest.approx(14 / 1_000_000)


async def test_a_quoted_amount_is_estimated_and_never_a_charge(manager) -> None:
    """A ``quote`` basis must arrive as ``estimated``, never as a billed charge.

    The operator's rule (``basis_from_wire``, ``channel_spend.BASIS_META``): a
    figure that has not settled is an estimate, and a surface that printed it as
    a charge would overstate what was actually billed.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "answers": {},
                "cost": {
                    "v": 1,
                    "amount_usd": 0.00042,
                    "basis": "quote",
                    "units": 326,
                    "unit": "token",
                    "provider": "typesafe",
                    "model": "jev-1.13",
                },
            }
        )

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    assert response.cost_usd == pytest.approx(0.00042)
    assert response.cost_basis == "estimated"
    assert response.cost_basis != "billed"


async def test_usage_cost_wins_over_the_top_level_object(manager) -> None:
    """``usage.cost`` is authoritative and unchanged; it carries no basis.

    It is the request's own inline receipt (OpenRouter and TypeSafe send it), so
    it wins outright rather than being reconciled against the top-level object.
    ``cost_basis`` stays ``None`` — the wire's inline figure has no basis field,
    and inventing one here would move the ledger's documented default into the
    parser.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "answers": {},
                "usage": {"input_tokens": 5, "output_tokens": 1, "cost": 0.000021798},
                "cost": {"v": 1, "amount_usd": 9.99, "basis": "billed"},
            }
        )

    response = await OpenRouterVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    assert response.cost_usd == pytest.approx(0.000021798)
    assert response.cost_basis is None


async def test_a_cost_object_with_no_usable_amount_is_unknown(manager) -> None:
    """An object that states no figure is unknown, not free.

    The adapter's own rule (absence is ``None``, never 0) has to survive the
    cascade: an object carrying only ``units`` still tells us nothing about money.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {"answers": {}, "cost": {"v": 1, "basis": "billed", "units": 326, "unit": "token"}}
        )

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    assert response.cost_usd is None
    assert response.cost_basis is None


async def test_a_negative_server_amount_is_unknown_not_a_credit(manager) -> None:
    """A malformed receipt reads as unknown; the guard is the ``usage.cost`` one.

    ``-2.5`` does not describe this route's per-request charge: it is a credit or a
    bug, and neither may reach the operator's cost line as ``$-2.500000``. The
    top-level path therefore routes through the SAME ``_reported_cost`` guard the
    inline path uses, and an unusable amount takes its basis with it.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {"answers": {}, "cost": {"v": 1, "amount_usd": -2.5, "basis": "billed"}}
        )

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    assert response.cost_usd is None
    assert response.cost_basis is None


async def test_a_server_amount_with_no_basis_yields_no_basis(manager) -> None:
    """An absent wire ``basis`` is OUR ``not_tracked`` sentinel, which maps to None.

    The wire vocabulary is ``quote``/``billed``/``estimated`` (plus the subscription
    spelling); ``not_tracked`` is a harness spelling the server never sends, so it
    means "the server stated no basis". Returning it would be truthy and defeat
    ``answered_record``'s honest ``billed`` default, dropping a genuinely billed
    amount into ``not_tracked_micro`` instead of the billed bucket.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"answers": {}, "cost": {"v": 1, "amount_usd": 0.000027}})

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    assert response.cost_usd == pytest.approx(0.000027)
    assert response.cost_basis is None


async def test_an_oversized_server_amount_is_unknown_and_does_not_escape(manager) -> None:
    """A huge wire amount reads as unknown; it must not escape ``_parse_response``.

    ``amount_usd`` of 401 nines parses to a 408-digit integer micro-USD, and the
    micros -> USD division on it raises ``OverflowError: integer division result too
    large for a float`` — which, before the range check, escaped the parser entirely
    (a new escape path: the ``usage.cost`` arm returned ``None`` cleanly). The amount
    is now range-checked against the same bound ``answered_record`` uses, so it reads
    as unknown. Driven through the LEG, not by calling the helper, because the escape
    path is the thing under test.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {"answers": {}, "cost": {"v": 1, "amount_usd": int("9" * 401), "basis": "billed"}}
        )

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    assert response.cost_usd is None
    assert response.cost_basis is None


async def test_a_storable_large_server_amount_is_still_stated(manager) -> None:
    """The range guard must not swallow a large-but-plausible receipt.

    An upper bound that read as unknown too eagerly would hide real money; the bound
    is SQLite's signed INTEGER range in micro-USD, which is far above any real
    decision call.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {"answers": {}, "cost": {"v": 1, "amount_usd": 1234.5678, "basis": "billed"}}
        )

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    assert response.cost_usd == pytest.approx(1234.5678)
    assert response.cost_basis == "billed"


async def test_an_unanswered_question_is_not_a_failure(manager) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"answers": {}})

    response = await TypeSafeVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )
    assert response.answers == {}


async def test_an_invented_choice_id_is_refused(manager) -> None:
    """The model cannot invent an option; if it names one, the leg is unusable."""

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {"answers": {"recommend_skill": {"type": "choice", "choice": "made-up"}}}
        )

    with pytest.raises(DecisionVendorError, match="never offered") as caught:
        await TypeSafeVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert caught.value.kind == "response"


async def test_a_200_without_an_answers_block_is_a_leg_failure(manager) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"model": "x"})

    with pytest.raises(DecisionVendorError, match="no answers block"):
        await TypeSafeVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )


# ---------------------------------------------------------------------------
# The error taxonomy (§3, §4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "kind"),
    [(401, "auth"), (403, "auth"), (429, "rate-limit"), (529, "overloaded"), (503, "server")],
)
async def test_a_refusal_is_a_fall_through_error(manager, status: int, kind: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "nope"}})

    with pytest.raises(DecisionVendorError) as caught:
        await TypeSafeVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert (caught.value.kind, caught.value.status) == (kind, status)


async def test_a_plain_400_is_weather_not_our_bug(manager) -> None:
    """An unknown model id answers 400 with no field path — that is the next leg's turn."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "no such model", "code": 400}})

    with pytest.raises(DecisionVendorError) as caught:
        await OpenRouterVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert caught.value.kind == "http"
    assert not isinstance(caught.value, DecisionSchemaError)


async def test_a_field_level_400_is_a_schema_error_naming_the_question(manager) -> None:
    """Measured 2026-09-18: the alpha route reports a malformed question as a 400.

    The body is the real one, Zod ``path`` and all, because the discriminator in
    ``_schema_error`` keys off that path: without it a 400 and a 422 are
    indistinguishable from a bad model id.
    """
    body = {
        "error": {
            "message": json.dumps(
                [
                    {
                        "expected": "record",
                        "code": "invalid_type",
                        "path": ["questions", "recommend_skill", "criteria"],
                        "message": "Invalid input: expected record, received array",
                    }
                ]
            ),
            "code": 400,
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json=body)

    with pytest.raises(DecisionSchemaError) as caught:
        await OpenRouterVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert caught.value.shape == "recommend_skill"
    assert caught.value.status == 400
    assert "criteria" in str(caught.value)


async def test_a_422_zod_list_is_a_schema_error_too(manager) -> None:
    body = {"error": {"message": [{"path": ["questions", "recommend_guide"], "code": "invalid"}]}}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json=body)

    with pytest.raises(DecisionSchemaError) as caught:
        await TypeSafeVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert caught.value.shape == "recommend_guide"


async def test_a_schema_complaint_that_names_no_question_disables_nothing(manager) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"error": {"message": "invalid body"}})

    with pytest.raises(DecisionSchemaError) as caught:
        await TypeSafeVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert caught.value.shape is None


async def test_a_transport_failure_is_the_fall_through_class(manager) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    with pytest.raises(DecisionVendorError) as caught:
        await TypeSafeVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert caught.value.kind == "transport"
    assert not isinstance(caught.value, DecisionSchemaError)


async def test_an_error_body_echoing_our_key_is_scrubbed(manager) -> None:
    """A hostile/misconfigured upstream that echoes the bearer must not reach a log."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401, json={"error": {"message": f"bad token {KEY} sk-abcdefghij1234"}}
        )

    vendor = TypeSafeVendor(manager, client=client_for(handler))
    vendor._key = SecretStr(KEY)  # the credential this leg would send
    with pytest.raises(DecisionVendorError) as caught:
        await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert KEY not in str(caught.value)
    assert "sk-abcdefghij1234" not in str(caught.value)


# ---------------------------------------------------------------------------
# Credential resolution, per leg (§3's table)
# ---------------------------------------------------------------------------


async def test_typesafe_prefers_its_own_key_then_the_jev_alias(bare_manager) -> None:
    assert await credential_of(TypeSafeVendor(bare_manager), bare_manager) is None
    store_row(bare_manager, "JEV_API_KEY", "jev-key")
    assert await credential_of(TypeSafeVendor(bare_manager), bare_manager) == "jev-key"
    store_row(bare_manager, "TYPESAFE_API_KEY", "typesafe-key")
    assert await credential_of(TypeSafeVendor(bare_manager), bare_manager) == "typesafe-key"


async def test_openrouter_falls_back_to_the_dev_key(bare_manager) -> None:
    assert await credential_of(OpenRouterVendor(bare_manager), bare_manager) is None
    store_row(bare_manager, "OPENROUTER_API_KEY_DEV", "dev-key")
    assert await credential_of(OpenRouterVendor(bare_manager), bare_manager) == "dev-key"
    store_row(bare_manager, "OPENROUTER_API_KEY", "prod-key")
    assert await credential_of(OpenRouterVendor(bare_manager), bare_manager) == "prod-key"


async def test_radient_falls_back_to_the_static_key_when_the_session_has_none(bare_manager) -> None:
    """A store with no Radient row resolves through the static tier, not to None."""
    assert await credential_of(RadientVendor(bare_manager), bare_manager) is None
    store_row(bare_manager, "RADIENT_API_KEY", "radient-key")
    assert await credential_of(RadientVendor(bare_manager), bare_manager) == "radient-key"


async def test_a_leg_with_no_credential_refuses_before_any_http(bare_manager) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        calls.append(request)
        return json_response({"answers": {}})

    with pytest.raises(DecisionVendorError) as caught:
        await TypeSafeVendor(bare_manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert caught.value.kind == "auth"
    assert calls == []


async def test_the_resolved_credential_is_memoized_inside_its_ttl(manager) -> None:
    store_row(manager, "TYPESAFE_API_KEY", "first")
    vendor = TypeSafeVendor(manager)
    assert await credential_of(vendor, manager) == "first"
    store_row(manager, "TYPESAFE_API_KEY", "second")
    # Inside the TTL the memo answers, so the store is not read per message; the
    # TTL is the bound on how stale that can be (see the expiry test).
    assert await credential_of(vendor, manager) == "first"


async def test_build_vendor_refuses_an_unknown_leg(manager) -> None:
    with pytest.raises(KeyError):
        build_vendor("not-a-leg", manager)


# ---------------------------------------------------------------------------
# The credential memo: TTL, and the once-only re-resolve on a 401
# ---------------------------------------------------------------------------


async def test_the_credential_memo_ttl_matches_the_servers_auth_cache(bare_manager) -> None:
    """``internal/cache/auth_cache.go``: ``defaultAuthCacheTTL = 5 * time.Minute``."""
    from local_operator.classification.vendors import CREDENTIAL_TTL_S

    assert CREDENTIAL_TTL_S == 300.0


async def test_a_rotated_credential_is_picked_up_after_the_ttl(bare_manager) -> None:
    """The TTL is what stops a memo outliving a rotated or logged-out credential.

    Driven by an injected clock rather than by sleeping: a five-minute TTL that
    only a five-minute test can exercise is a TTL nobody tests.
    """
    now = [0.0]
    vendor = TypeSafeVendor(bare_manager, credential_ttl_s=300.0, clock=lambda: now[0])
    store_row(bare_manager, "TYPESAFE_API_KEY", "original")
    assert await credential_of(vendor, bare_manager) == "original"

    store_row(bare_manager, "TYPESAFE_API_KEY", "rotated")
    now[0] = 299.0
    # Still inside the TTL: the memo answers, and no store read happens.
    assert await credential_of(vendor, bare_manager) == "original"

    now[0] = 300.5
    assert await credential_of(vendor, bare_manager) == "rotated"


async def test_the_memo_is_per_instance_not_a_module_global(bare_manager, tmp_path) -> None:
    """Two services in one process may be signed into different accounts."""

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other = other_dir
    store_row(other, "TYPESAFE_API_KEY", "other-account-key")
    store_row(bare_manager, "TYPESAFE_API_KEY", "this-account-key")

    first = TypeSafeVendor(bare_manager)
    second = TypeSafeVendor(other)
    assert await credential_of(first, bare_manager) == "this-account-key"
    assert await credential_of(second, other) == "other-account-key"


async def test_a_401_invalidates_the_memo_once_and_re_resolves_exactly_once(manager) -> None:
    """A revoked key must not become a per-message retry loop.

    The REQUEST count IS the assertion: one initial attempt, one re-resolve, and at
    most one tier advance — three requests is the documented bound (see
    ``decide``), never a loop. There are three resolves too.

    The walk reaches index 0 (the ``authstore`` tier) here, and that is a
    consequence of the store-first readers rather than of this fixture: the
    ``AuthStore`` the authstore tier consults resolves the provider env key
    store-first itself, so the ``TYPESAFE_API_KEY`` store row this fixture armed
    is visible BOTH at the authstore tier and at its own tier. A host with a
    matching ``auth.db`` login row resolves that row first and never sees the
    double; the bound that matters — no request storm — holds either way.
    """
    resolves: list[int] = []
    requests: list[httpx.Request] = []

    class _Counting(TypeSafeVendor):
        async def _resolve_key(self, manager):  # type: ignore[no-untyped-def]
            resolves.append(1)
            return await super()._resolve_key(manager)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"error": {"message": "revoked"}})

    vendor = _Counting(manager, client=client_for(handler))
    with pytest.raises(DecisionVendorError) as caught:
        await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert caught.value.kind == "auth"
    assert len(requests) == 3
    assert len(resolves) == 3
    # The tier that refused is behind us for the rest of the session: tiers are
    # (authstore, TYPESAFE_API_KEY, JEV_API_KEY) and the refusal landed at index
    # 0, so the walk advanced once to index 1.
    assert vendor._tier == 1


async def test_a_401_that_heals_on_the_retry_answers_the_call(manager) -> None:
    resolves: list[int] = []
    requests: list[httpx.Request] = []

    class _Counting(TypeSafeVendor):
        async def _resolve_key(self, manager):  # type: ignore[no-untyped-def]
            resolves.append(1)
            return await super()._resolve_key(manager)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(401, json={"error": {"message": "expired"}})
        return json_response(
            {
                "answers": {
                    "recommend_skill": {"type": "choice", "choice": "minerva-deploy"},
                }
            }
        )

    vendor = _Counting(manager, client=client_for(handler))
    response = await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert response.answers["recommend_skill"].value == "minerva-deploy"
    assert len(requests) == 2
    assert len(resolves) == 2

    # The refreshed credential is memoized: a second call resolves nothing new.
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert len(resolves) == 2
    assert len(requests) == 3


async def test_a_403_is_handled_the_same_way(manager) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(403, json={"error": {"message": "forbidden"}})

    with pytest.raises(DecisionVendorError) as caught:
        await TypeSafeVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert caught.value.kind == "auth"
    # One attempt, one re-resolve, one tier advance — the documented bound (see
    # ``test_a_401_invalidates_the_memo_once_and_re_resolves_exactly_once`` for
    # why the store row is reachable at two tiers).
    assert len(requests) == 3


async def test_a_429_is_not_retried(manager) -> None:
    """Only an auth refusal invalidates a credential; a rate limit is the cascade's."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    with pytest.raises(DecisionVendorError) as caught:
        await TypeSafeVendor(manager, client=client_for(handler)).decide(
            request_of(choice_question()), timeout_s=5.0
        )
    assert caught.value.kind == "rate-limit"
    assert len(requests) == 1


# ---------------------------------------------------------------------------
# Where the credential actually lives: the login row in auth.db comes FIRST
#
# ``ProviderController.login`` writes a pasted key into the AuthStore under the
# provider id (``upsert_credential(store_credentials_as or provider_id, {"key":
# <pasted>, "source": "login", "type": "api_key"})``). A leg that read only
# ``CredentialManager`` — env and legacy ``credentials.env`` — ignored
# ``lop login typesafe`` entirely, silently: the user saw "Stored API key" and
# the classifier fell through to the next leg, or to no vendor at all.
# ---------------------------------------------------------------------------


def store_login_key(manager, provider: str, key: str, *, replace: bool = False) -> None:
    """Write a pasted-key row EXACTLY as ``ProviderController.login`` writes it.

    ``replace`` is how a ROTATION is expressed. The store resolves the first
    login row it has for a provider, so a second ``upsert_credential`` for the
    same provider adds a row that the resolver then ignores — that is the
    provider stack's own behaviour (a re-login without an identity key leaves the
    older row winning), not something this leg introduces, and it is why a test
    that means "the key changed" must delete the old row rather than add one.
    """
    from local_operator.providers.auth_store import AuthStore

    store = AuthStore(manager / "auth.db", config_dir=manager)
    try:
        if replace:
            for row in store.list_credentials():
                if row.provider == provider:
                    store.delete_credential(row.id)
        store.upsert_credential(provider, {"key": key, "source": "login", "type": "api_key"})
    finally:
        store.close()


@pytest.mark.parametrize(
    ("provider", "vendor_class"),
    [("typesafe", TypeSafeVendor), ("openrouter", OpenRouterVendor)],
    ids=["typesafe", "openrouter"],
)
async def test_a_key_stored_by_login_is_used_when_no_env_key_exists(
    bare_manager, provider: str, vendor_class: type
) -> None:
    """THE regression: nothing in the environment, everything in the store.

    Before the fix this leg resolved ``None`` — the login row was invisible — and
    the cascade either fell to a later leg or reported no vendor at all.
    """
    store_login_key(bare_manager, provider, f"{provider}-login-key")
    vendor = vendor_class(bare_manager)
    assert await credential_of(vendor, bare_manager) == f"{provider}-login-key"


async def test_a_leg_still_resolves_an_exported_environment_key(bare_manager, monkeypatch) -> None:
    """The env tier survives PR2a: an explicit export is still a real instruction.

    Only the plaintext ``credentials.env`` leg was removed; a variable the
    operator exported still runs the leg, with the store empty.
    """
    monkeypatch.setenv("TYPESAFE_API_KEY", "env-key")
    assert not (bare_manager / "auth.db").exists()
    assert not (bare_manager / "secrets").exists()
    assert await credential_of(TypeSafeVendor(bare_manager), bare_manager) == "env-key"
    # Resolving did not create a store: the env tier needs no row.
    assert not (bare_manager / "secrets").exists()


async def test_the_login_row_wins_over_the_environment_key(bare_manager, monkeypatch) -> None:
    """THE precedence rule: the store row first, the env tiers behind it.

    Both are "the credential", and they disagree, so the order has to be stated
    rather than left to whichever tier a reader happened to look at first: the
    login row is the credential the operator actively stored in this harness,
    while an exported variable is ambient and may belong to another tool.
    """
    store_login_key(bare_manager, "typesafe", "login-row-key")
    monkeypatch.setenv("TYPESAFE_API_KEY", "env-key")
    assert await credential_of(TypeSafeVendor(bare_manager), bare_manager) == "login-row-key"

    store_login_key(bare_manager, "openrouter", "login-row-key")
    monkeypatch.setenv("OPENROUTER_API_KEY_DEV", "dev-env-key")
    assert await credential_of(OpenRouterVendor(bare_manager), bare_manager) == "login-row-key"


async def test_the_alternates_still_answer_behind_the_store_and_the_primary_env_key(
    bare_manager,
) -> None:
    store_row(bare_manager, "JEV_API_KEY", "jev-key")
    assert await credential_of(TypeSafeVendor(bare_manager), bare_manager) == "jev-key"


async def test_a_login_stored_key_is_memoized_and_re_resolved_once_on_a_401(bare_manager) -> None:
    """The store tier goes through the same memo and the same once-only retry.

    The retry is proven to have RE-READ the store: the row is rotated between the
    two attempts, and the second request's bearer is the rotated key.
    """
    store_login_key(bare_manager, "openrouter", "first-key")
    resolves: list[int] = []
    bearers: list[str] = []

    class _Counting(OpenRouterVendor):
        async def _resolve_key(self, manager):  # type: ignore[no-untyped-def]
            resolves.append(1)
            return await super()._resolve_key(manager)

    def handler(request: httpx.Request) -> httpx.Response:
        bearers.append(request.headers["Authorization"])
        if len(bearers) == 1:
            store_login_key(bare_manager, "openrouter", "rotated-key", replace=True)
            return httpx.Response(401, json={"error": {"message": "stale"}})
        return json_response(
            {"answers": {"recommend_skill": {"type": "choice", "choice": "minerva-deploy"}}}
        )

    vendor = _Counting(bare_manager, client=client_for(handler))
    response = await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert response.answers["recommend_skill"].value == "minerva-deploy"
    assert bearers == ["Bearer first-key", "Bearer rotated-key"]
    assert len(resolves) == 2  # one initial + one re-resolve, never a loop

    # The refreshed row is memoized: a third call resolves nothing new.
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert len(resolves) == 2
    assert bearers[2] == "Bearer rotated-key"


async def test_a_rotated_login_key_is_picked_up_after_the_ttl(bare_manager) -> None:
    now = [0.0]
    store_login_key(bare_manager, "typesafe", "old-row-key")
    vendor = TypeSafeVendor(bare_manager, credential_ttl_s=300.0, clock=lambda: now[0])
    assert await credential_of(vendor, bare_manager) == "old-row-key"

    store_login_key(bare_manager, "typesafe", "new-row-key", replace=True)
    now[0] = 299.0
    assert await credential_of(vendor, bare_manager) == "old-row-key"
    now[0] = 300.5
    assert await credential_of(vendor, bare_manager) == "new-row-key"


async def test_the_storage_id_follows_the_registrys_store_credentials_as(bare_manager) -> None:
    """Derived, not hardcoded: a registry alias would otherwise be missed.

    ``xai-oauth`` is the registry's own example (it stores under ``xai``), and
    the login path resolves the same expression before writing.
    """
    from local_operator.classification.vendors import storage_provider_id

    assert storage_provider_id("xai-oauth") == "xai"
    assert storage_provider_id("openrouter") == "openrouter"
    # A provider with no registry row degrades to its own id rather than raising,
    # so this leg still works in a tree where the registry entry has not landed.
    assert storage_provider_id("not-a-provider") == "not-a-provider"


# ---------------------------------------------------------------------------
# The preference order, and the fallback behind it (operator requirement,
# 2026-09-18): the login row is PREFERRED, the static key is LEGACY.
# ---------------------------------------------------------------------------


def _answers_choice() -> httpx.Response:
    return json_response(
        {"answers": {"recommend_skill": {"type": "choice", "choice": "minerva-deploy"}}}
    )


async def test_cancellation_during_store_acquisition_never_reads_borrows_or_posts(
    bare_manager, monkeypatch
) -> None:
    from local_operator.network import credentials
    from local_operator.providers import auth_store

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    returned = asyncio.Event()
    reads = []
    posts = []

    class Store:
        async def get_api_key(self, provider, *, read_only, offload_static_key):
            reads.append((asyncio.get_running_loop(), provider, read_only, offload_static_key))
            return KEY

    def acquire(db_path, *, config_dir):
        loop.call_soon_threadsafe(entered.set)
        # Don't deadlock the negative control: an on-loop acquisition returns
        # before the caller can observe entry, failing the ordering check below.
        if threading.get_ident() != loop_thread:
            release.wait(30)
        loop.call_soon_threadsafe(returned.set)
        return Store()

    borrow = AsyncMock(return_value=None)
    monkeypatch.setattr(auth_store, "shared_auth_store", acquire)
    monkeypatch.setattr(credentials, "borrowed_provider_key", borrow)

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(request.method)
        return _answers_choice()

    async with client_for(handler) as client, asyncio.timeout(30):
        vendor = RadientVendor(bare_manager, client=client)
        request = request_of(choice_question())
        pending = asyncio.create_task(vendor.decide(request, timeout_s=5.0))
        try:
            await entered.wait()
            assert not returned.is_set(), "store acquisition blocked the event loop"
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert not returned.is_set()
        finally:
            release.set()
        await returned.wait()
        assert reads == []
        assert posts == []
        borrow.assert_not_called()

        # The same leg can still resolve normally, on the original event loop.
        await vendor.decide(request, timeout_s=5.0)
        assert reads == [(loop, "radient", True, True)]
        assert posts == ["POST"]
        borrow.assert_not_called()


async def test_the_radient_leg_prefers_the_login_session_over_the_static_key(
    bare_manager,
) -> None:
    """Both credits present and disagreeing: the LOGIN row is what gets sent.

    Radient's own case of the documented precedence — the OAuth session an
    interactive login wrote is the preferred credential, and ``RADIENT_API_KEY``
    is the legacy static tier behind it. Asserted on the WIRE rather than on the
    resolver, because "which one is preferred" is only observable as the bearer
    the vendor receives.
    """
    store_login_key(bare_manager, "radient", "oauth-session-bearer")
    store_row(bare_manager, "RADIENT_API_KEY", "legacy-static-key")
    bearers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bearers.append(request.headers["Authorization"])
        return _answers_choice()

    vendor = RadientVendor(bare_manager, client=client_for(handler))
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)

    assert bearers == ["Bearer oauth-session-bearer"]


async def test_a_dead_login_row_falls_back_to_the_legacy_static_key(bare_manager) -> None:
    """The login row is preferred, not absolute: a dead one stops hiding the key.

    Before the fallback, the once-only retry re-resolved from the top, got the
    SAME stored row back, and the leg failed for the whole session — so a legacy
    static key the operator had exported was unreachable in practice. The
    sequence asserted here is: refused login row, one re-read (which proves the
    value did not rotate), then the tier behind it.
    """
    store_login_key(bare_manager, "radient", "dead-oauth-bearer")
    store_row(bare_manager, "RADIENT_API_KEY", "legacy-static-key")
    bearers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bearer = request.headers["Authorization"]
        bearers.append(bearer)
        if bearer == "Bearer dead-oauth-bearer":
            return httpx.Response(401, json={"error": {"message": "revoked"}})
        return _answers_choice()

    vendor = RadientVendor(bare_manager, client=client_for(handler))
    response = await vendor.decide(request_of(choice_question()), timeout_s=5.0)

    assert response.answers["recommend_skill"].value == "minerva-deploy"
    assert bearers == [
        "Bearer dead-oauth-bearer",
        "Bearer dead-oauth-bearer",
        "Bearer legacy-static-key",
    ]

    # The advance is MEMOIZED for the session: the next message starts at the
    # fallback tier instead of paying the dead row again.
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert bearers[3] == "Bearer legacy-static-key"
    assert len(bearers) == 4


async def test_a_rotated_login_row_still_heals_without_advancing_a_tier(
    bare_manager,
) -> None:
    """The fallback must not fire when the preferred tier merely rotated.

    Same shape as the store-rotation test above, asserted through the TIER INDEX:
    a refreshed value is not a dead tier, so the session keeps using the login
    row rather than silently downgrading to the legacy key.
    """
    store_login_key(bare_manager, "radient", "first-bearer")
    store_row(bare_manager, "RADIENT_API_KEY", "legacy-static-key")
    bearers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bearer = request.headers["Authorization"]
        bearers.append(bearer)
        if len(bearers) == 1:
            store_login_key(bare_manager, "radient", "rotated-bearer", replace=True)
            return httpx.Response(401, json={"error": {"message": "stale"}})
        return _answers_choice()

    vendor = RadientVendor(bare_manager, client=client_for(handler))
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)

    assert bearers == ["Bearer first-bearer", "Bearer rotated-bearer"]
    assert vendor._tier == 0


async def test_every_tier_dead_walks_each_of_them_at_most_once(bare_manager) -> None:
    """Bounded when nothing works: no per-message hammering of a dead store.

    The login row is the only credential here, so the walk runs out after
    advancing past it. The second call must therefore make NO request at all
    (the leg now reports "no credential"), which is what stops a genuinely
    revoked session from costing two store reads and two POSTs per message.
    """
    store_login_key(bare_manager, "radient", "dead-oauth-bearer")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(403, json={"error": {"message": "forbidden"}})

    vendor = RadientVendor(bare_manager, client=client_for(handler))
    with pytest.raises(DecisionVendorError) as first:
        await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert first.value.kind == "auth"
    assert len(requests) == 2

    with pytest.raises(DecisionVendorError) as second:
        await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert second.value.kind == "auth"
    assert "no credential" in str(second.value)
    assert len(requests) == 2
    assert vendor._tier == 1


async def test_the_walk_restarts_at_the_preferred_tier_when_the_memo_expires(
    bare_manager,
) -> None:
    """A re-login must revive a RUNNING session, so the fallback is not one-way.

    The tier index advances only on a refusal, so without the memo-expiry reset a
    session that fell back once would keep using the legacy key for the rest of its
    life — `lop login` could not bring the preferred tier back without a restart
    (agent review round 1). The reset rides the expiry that is already happening, so
    the extra consult costs no request of its own.
    """
    now = [0.0]
    store_login_key(bare_manager, "radient", "first-login-bearer")
    store_row(bare_manager, "RADIENT_API_KEY", "legacy-static-key")
    bearers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bearer = request.headers["Authorization"].replace("Bearer ", "")
        bearers.append(bearer)
        if bearer == "first-login-bearer":
            return httpx.Response(401, json={"error": {"message": "revoked"}})
        return _answers_choice()

    vendor = RadientVendor(
        bare_manager,
        client=client_for(handler),
        credential_ttl_s=300.0,
        clock=lambda: now[0],
    )

    # The login row refuses twice, so the walk falls back inside this call.
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert bearers[-1] == "legacy-static-key"
    assert vendor._tier == 1

    # The operator logs in again while the session is running, and the memo expires.
    store_login_key(bare_manager, "radient", "second-login-bearer", replace=True)
    now[0] = 301.0
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)

    assert bearers[-1] == "second-login-bearer"
    assert vendor._tier == 0


async def test_a_walk_that_ended_with_no_credential_still_resets(bare_manager) -> None:
    """The reset keys on the memo LAPSING, not on a memo still holding a value.

    The reproduction from round 1 that survived the first fix: every tier refused, so
    the leg ends holding NO credential at all — and a reset guarded by
    ``self._key is not None`` never fires for exactly that session, so a re-login
    could not revive it either (agent review round 2, major).
    """
    now = [0.0]
    store_login_key(bare_manager, "radient", "dead-bearer")
    bearers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bearer = request.headers["Authorization"].replace("Bearer ", "")
        bearers.append(bearer)
        if bearer == "dead-bearer":
            return httpx.Response(401, json={"error": {"message": "revoked"}})
        return _answers_choice()

    vendor = RadientVendor(
        bare_manager,
        client=client_for(handler),
        credential_ttl_s=300.0,
        clock=lambda: now[0],
    )

    with pytest.raises(DecisionVendorError):
        await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    # Nothing resolved at all — the state the old guard could not see.
    assert vendor._key is None
    assert vendor._tier == 1
    assert bearers == ["dead-bearer", "dead-bearer"]

    # Inside the TTL the walk stays where it is: a re-login is NOT consulted yet, and
    # costs no request (the monotone half of the bound).
    store_login_key(bare_manager, "radient", "fresh-bearer", replace=True)
    with pytest.raises(DecisionVendorError) as still_dead:
        await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert "no credential" in str(still_dead.value)
    assert bearers == ["dead-bearer", "dead-bearer"]

    # Once the memo has lapsed, the preferred tier is consulted again and the re-login
    # takes effect — no restart, no config edit.
    now[0] = 301.0
    await vendor.decide(request_of(choice_question()), timeout_s=5.0)
    assert bearers[-1] == "fresh-bearer"
    assert vendor._tier == 0


# ---------------------------------------------------------------------------
# The priced-from id (top-level cost.model) is separate from the vendor echo
# ---------------------------------------------------------------------------


async def test_the_cost_objects_model_is_captured_while_the_echo_is_unchanged(manager) -> None:
    """``model`` is the vendor echo; ``cost.model`` is what the amount was priced from.

    The live Radient body measured 2026-10-19 carries both: ``model:
    "jev-1.13.0"`` at the top level and ``cost.model: "jev-1.13"``. The ledger
    row must use the latter, so the parser keeps the two facts apart.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "model": "jev-1.13.0",
                "answers": {"recommend_skill": {"choice": "none", "confidence": 1.0}},
                "cost": {
                    "v": 1,
                    "amount_usd": 1.1424e-05,
                    "basis": "billed",
                    "model": "jev-1.13",
                },
            }
        )

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    assert response.model == "jev-1.13.0", "the vendor echo stays untouched"
    assert response.cost_model == "jev-1.13", "the priced-from id is the billing identity"


async def test_a_body_without_a_cost_object_has_no_priced_from_id(manager) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "model": "jev-1.13.0",
                "answers": {"recommend_skill": {"choice": "none"}},
                "usage": {"cost": 0.000027},
            }
        )

    response = await RadientVendor(manager, client=client_for(handler)).decide(
        request_of(choice_question()), timeout_s=5.0
    )

    assert response.cost_model is None
    assert response.model == "jev-1.13.0"
