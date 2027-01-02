"""Pricing resolution, the placeholder guard, and cache-aware cost arithmetic.

The defect these cover: the ten current-generation Claude rows and every
shipping `gpt-5.x` resolved to ``input_price=0.0``, so the TUI's status band
rendered "cost unavailable" for the models the app actually runs on while the
older OpenRouter-priced rows costed fine. Two separate causes — placeholder
prices nobody filled in, and no price source at all for a direct provider whose
own listing quotes none — so there are two separate guards here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from unittest.mock import patch

import pytest

from local_operator.harness.types import Usage
from local_operator.model import tariff
from local_operator.model.configure import (
    _from_aggregator_catalogue,
    _from_price_catalogue,
    calculate_cost,
    cost_for_usage,
    invalidate_model_info_cache,
    resolve_model_info,
)
from local_operator.model.discovery import DiscoveredModel
from local_operator.model.registry import (
    _STATIC_MODEL_MAPS,
    ModelInfo,
    anthropic_models,
    deepseek_models,
    get_model_info,
    static_models,
)
from local_operator.model.tariff import DEEPSEEK_TOU

#: Registry rows that are legitimately unpriced, with the reason. Every one was
#: checked against the provider's own pricing page on 2026-08-10 and found to
#: have no published price — Google's `-exp-`/`-preview-` Gemini ids were
#: free-of-charge-only releases that have since been shut down (see
#: https://ai.google.dev/gemini-api/docs/deprecations), and neither small
#: Qwen2.5-Coder appears in Alibaba's DashScope price list or in the OpenRouter
#: catalogue.
#:
#: This set is the WHOLE point of :func:`test_no_unexplained_placeholder_prices`.
#: A new row added with `input_price=0.0` fails that test until someone either
#: prices it or adds it here with a reason — which is what did not happen the
#: last time, when ten shipping Claude rows sat at 0.0 for a whole generation.
UNPRICED_BY_DESIGN: dict[str, str] = {
    "google/gemini-2.0-flash-lite-preview-02-05": "free-of-charge preview, shut down 2025-12-09",
    "google/gemini-2.0-pro-exp-02-05": "experimental, never carried a published price",
    "google/gemini-2.0-flash-thinking-exp-01-21": "experimental, no published price",
    "google/gemini-2.0-flash-thinking-exp-1219": "experimental, no published price",
    "google/gemini-2.0-flash-exp": "experimental, no published price",
    "google/gemini-1.5-flash-002": "retired; absent from the current pricing page",
    "google/gemini-1.5-flash-exp-0827": "experimental, no published price",
    "alibaba/qwen2.5-coder-1.5b-instruct": "no DashScope-international published price",
    "alibaba/qwen2.5-coder-0.5b-instruct": "no DashScope-international published price",
}

#: The providers whose shipped rows this module audits.
_AUDITED_PROVIDERS = ("anthropic", "openai", "google", "alibaba", "deepseek", "mistral")


def _static_rows() -> list[tuple[str, ModelInfo]]:
    rows: list[tuple[str, ModelInfo]] = []
    for provider in _AUDITED_PROVIDERS:
        for model_id, info in static_models(provider).items():
            rows.append((f"{provider}/{model_id}", info))
    return rows


def test_no_unexplained_placeholder_prices() -> None:
    """Every shipped registry row is priced, or is listed as unpriceable.

    Fails on a NEW `input_price=0.0` row, which is exactly how the current
    Claude generation shipped unpriced: the placeholder is invisible in review
    because it is a valid float, and the only symptom is a status band that
    quietly says nothing.
    """
    unpriced = {
        label for label, info in _static_rows() if not (info.input_price or info.output_price)
    }
    unexplained = sorted(unpriced - set(UNPRICED_BY_DESIGN))
    assert not unexplained, (
        "registry rows carry placeholder 0.0 prices with no published-price "
        f"exemption: {unexplained}. Add the real per-MILLION-token price from the "
        "provider's own pricing page, or add the id to UNPRICED_BY_DESIGN with the "
        "reason it has none."
    )


def test_no_cache_read_costs_as_much_as_a_fresh_input_token() -> None:
    """A cache hit must be cheaper than reading the token for the first time.

    Otherwise caching is a cost, which is backwards on its face — Anthropic's own
    published multiplier is 0.1x base input, and no provider has ever charged a
    premium for a hit.

    This class of bad data used to be INERT: `calculate_cost` took input and output
    only, so a nonsense `cache_reads_price` sat in the registry unread. Pricing the
    cache buckets made it billable, and it would have over-billed exactly the
    warm-cache turns this agent runs all day. Nineteen rows were wrong when the
    guard was written: five Claude rows using `cache_reads_price = input_price` as
    a "no separate rate known" placeholder, and fourteen Qwen rows that had the
    four price fields filled in the order (input, output, input, output), making a
    cached read cost up to 4x a fresh one.

    ``None`` is the right value when a provider publishes no cache rate;
    `calculate_cost` falls back to the input price for it, which is wrong by the
    unknown discount rather than wrong in the expensive direction.
    """
    offenders = [
        f"{label} (input {info.input_price}, cache read {info.cache_reads_price})"
        for label, info in _static_rows()
        if info.cache_reads_price is not None
        and info.input_price
        and info.cache_reads_price >= info.input_price
    ]
    assert not offenders, (
        "these rows charge as much or more to read a CACHED token as a fresh one, "
        f"which now bills real money: {offenders}. Use the provider's published "
        "cache rate, or None if it publishes none \u2014 never the input or output price."
    )


def test_unpriced_exemptions_have_not_rotted() -> None:
    """An exemption for a row that no longer exists, or is now priced, is stale."""
    by_label = {label: info for label, info in _static_rows()}
    for label in UNPRICED_BY_DESIGN:
        info = by_label.get(label)
        assert info is not None, f"{label} is exempted from pricing but is not in the registry"
        assert not (
            info.input_price or info.output_price
        ), f"{label} is now priced — drop its UNPRICED_BY_DESIGN entry"


@pytest.mark.parametrize(
    "model_id,input_price,output_price,cache_read,cache_write",
    [
        # Anthropic's own "Model pricing" table, read 2026-08-10:
        # https://platform.claude.com/docs/en/about-claude/pricing
        ("claude-opus-5", 5.0, 25.0, 0.50, 6.25),
        # Introductory rate, in effect until 2026-08-31; guarded below.
        ("claude-sonnet-5", 2.0, 10.0, 0.20, 2.50),
        ("claude-fable-5", 10.0, 50.0, 1.0, 12.50),
        ("claude-haiku-4-5-20251001", 1.0, 5.0, 0.10, 1.25),
    ],
)
def test_current_generation_claude_is_priced(
    model_id: str,
    input_price: float,
    output_price: float,
    cache_read: float,
    cache_write: float,
) -> None:
    """The rows the app actually runs on carry the published rate, cache included."""
    info = anthropic_models[model_id]
    assert (info.input_price, info.output_price) == (input_price, output_price)
    assert (info.cache_reads_price, info.cache_writes_price) == (cache_read, cache_write)


# ---------------------------------------------------------------------------
# The catalogue fallback (a placeholder self-heals)
# ---------------------------------------------------------------------------
#
# Leg 2 of resolution is the ranked keyless chain (`_from_price_catalogue` →
# `prices.price_row`): models.dev FIRST, and OpenRouter's public listing under the
# vendor namespace ONLY when models.dev has no priced row. A user signed in only
# to Anthropic gets a release-day price from models.dev without another
# aggregator's document being fresh — and a gap in models.dev alone does not
# unprice the model, because the independent secondary still answers. Leg 3
# (`_from_aggregator_catalogue`) survives for an aggregator's OWN ids only.


def _catalogue(*rows: DiscoveredModel):
    """Patch the aggregator listing to answer with exactly ``rows``."""
    return patch(
        "local_operator.model.discovery.available_models",
        return_value=(list(rows), "ok"),
    )


def _price_catalogue(row: DiscoveredModel | None):
    """Patch the models.dev lookup to answer with exactly ``row``."""
    return patch("local_operator.model.prices.price_catalogue_row", return_value=row)


def test_zero_priced_registry_row_falls_back_to_the_catalogue() -> None:
    """A direct provider's placeholder is healed by the neutral catalogue's price.

    This is the mechanism that stops the placeholder class of bug recurring: a
    row added tomorrow with `0.0` starts costing correctly instead of silently
    reading as free. Anthropic's `/v1/models` quotes no prices at all, so
    without this leg the registry is the ONLY price source for a direct provider
    and a missing row is permanent.
    """
    placeholder = ModelInfo(id="claude-nova-6", name="claude-nova-6", description="")
    row = DiscoveredModel(
        id="claude-nova-6",
        name="Claude Nova 6",
        input_price=7.0,
        output_price=35.0,
        cache_read_price=0.7,
        cache_write_price=8.75,
    )
    with _price_catalogue(row):
        healed = _from_price_catalogue("anthropic", "claude-nova-6", placeholder)
    assert (healed.input_price, healed.output_price) == (7.0, 35.0)
    assert healed.cache_reads_price == 0.7
    assert healed.supports_prompt_cache is True


def test_the_write_price_reaches_model_info() -> None:
    """`cache_writes_price` is the catalogue's number, not the input price.

    The input-price stand-in under-states an Anthropic 5m write by 20%; both
    consumers used to substitute it because `DiscoveredModel` had no write price.
    """
    placeholder = ModelInfo(id="claude-fable-5-1", name="x", description="")
    row = DiscoveredModel(
        id="claude-fable-5-1",
        input_price=10.0,
        output_price=50.0,
        cache_read_price=0.25,
        cache_write_price=12.5,
    )
    with _price_catalogue(row):
        healed = _from_price_catalogue("anthropic", "claude-fable-5-1", placeholder)
    assert healed.cache_writes_price == 12.5, "the input price was substituted for the write"


def test_the_input_price_fallback_survives_a_listing_with_no_write_price() -> None:
    """A catalogue that quotes a read price and no write price still gets the floor."""
    placeholder = ModelInfo(id="gpt-9", name="x", description="")
    row = DiscoveredModel(id="gpt-9", input_price=2.0, output_price=8.0, cache_read_price=0.2)
    with _price_catalogue(row):
        healed = _from_price_catalogue("openai", "gpt-9", placeholder)
    assert healed.cache_writes_price == 2.0


def test_a_direct_provider_is_priced_from_the_neutral_catalogue_not_openrouter() -> None:
    """Zero OpenRouter requests on an Anthropic-only install when models.dev answers.

    The provider's own listing answers unpriced (as Anthropic's does), models.dev
    prices it, and the OpenRouter document is never read for a direct id the
    primary already priced.
    """
    invalidate_model_info_cache()
    unpriced = DiscoveredModel(id="claude-nova-6", context_window=1_000_000, max_tokens=128_000)
    priced = DiscoveredModel(
        id="claude-nova-6",
        input_price=7.0,
        output_price=35.0,
        cache_read_price=0.7,
        cache_write_price=8.75,
    )
    consulted: list[str] = []

    def listing(provider_id, **kwargs):
        consulted.append(provider_id)
        return [unpriced], "ok"

    with (
        patch("local_operator.model.discovery.available_models", side_effect=listing),
        _price_catalogue(priced),
    ):
        info = resolve_model_info("anthropic", "claude-nova-6")
    invalidate_model_info_cache()

    assert (info.input_price, info.output_price) == (7.0, 35.0)
    assert info.cache_writes_price == 8.75
    assert info.context_window == 1_000_000, "the provider's own limit wins over the catalogue"
    assert consulted == ["anthropic"], f"OpenRouter was consulted for a direct id: {consulted}"


def test_openrouter_ids_still_fall_back_to_their_own_listing() -> None:
    """Leg 3 is for an aggregator's own ids, and nothing else."""
    placeholder = ModelInfo(id="some/model", name="x", description="")
    row = DiscoveredModel(id="some/model", input_price=9.0, output_price=27.0)
    with _catalogue(row) as listing:
        healed = _from_aggregator_catalogue("openrouter", "some/model", placeholder)
    assert healed.input_price == 9.0
    assert listing.call_args.kwargs["want_id"] == "some/model"


def test_the_aggregator_leg_refuses_a_direct_provider() -> None:
    """Leg 3 never prices a direct id: OpenRouter reaches those only as the
    SECONDARY step of leg 2's chain, behind models.dev, never on its own."""
    placeholder = ModelInfo(id="claude-nova-6", name="x", description="")
    row = DiscoveredModel(id="anthropic/claude-nova-6", input_price=7.0)
    with _catalogue(row) as listing:
        untouched = _from_aggregator_catalogue("anthropic", "claude-nova-6", placeholder)
    assert untouched.input_price == 0.0
    listing.assert_not_called()


def test_catalogue_fallback_supplies_a_missing_context_window() -> None:
    """A shipping model with no window is the same defect wearing a different hat.

    `openai/gpt-5.4` has no registry row and OpenAI's `/v1/models` is bare ids, so
    it resolved with no window at all: the band rendered `311.0k/—` and, worse,
    the compaction threshold derives from the window, so compaction silently never
    fires and the turn eventually 400s on the provider's real limit.
    """
    bare = ModelInfo(id="gpt-9", name="gpt-9", description="", context_window=-1, max_tokens=-1)
    row = DiscoveredModel(
        id="gpt-9",
        name="",
        input_price=2.0,
        output_price=8.0,
        context_window=400_000,
        max_tokens=64_000,
    )
    with _price_catalogue(row):
        healed = _from_price_catalogue("openai", "gpt-9", bare)
    assert (healed.context_window, healed.max_tokens) == (400_000, 64_000)


def test_catalogue_fallback_never_overrides_a_window_we_already_have() -> None:
    """The direct provider's own limits win where they exist.

    OpenRouter advertises the LARGEST window across its routes, which is the wrong
    number for one specific upstream endpoint — so this leg fills holes and never
    corrects.
    """
    described = ModelInfo(
        id="claude-opus-4-5-20251101",
        name="x",
        description="",
        context_window=200_000,
        max_tokens=64_000,
    )
    row = DiscoveredModel(
        id="claude-opus-4.5",
        name="",
        input_price=5.0,
        context_window=1_000_000,
        max_tokens=128_000,
    )
    with _price_catalogue(row):
        untouched = _from_price_catalogue("anthropic", "claude-opus-4-5-20251101", described)
    assert (untouched.context_window, untouched.max_tokens) == (200_000, 64_000)
    assert untouched.input_price == 5.0, "the price hole was still filled"


def test_catalogue_fallback_leaves_an_unknown_model_alone() -> None:
    """No match means no price, not a plausible neighbour's price."""
    placeholder = ModelInfo(id="claude-nova-6", name="x", description="")
    with _price_catalogue(None):
        untouched = _from_price_catalogue("anthropic", "claude-nova-6", placeholder)
    assert (untouched.input_price, untouched.output_price) == (0.0, 0.0)


def test_catalogue_fallback_ignores_a_stub_with_no_cost_and_no_limit() -> None:
    """A plan-catalogue stub answers neither question this leg is here for."""
    placeholder = ModelInfo(id="k3", name="x", description="")
    with _price_catalogue(DiscoveredModel(id="k3", name="Kimi K3")):
        untouched = _from_price_catalogue("kimi", "k3", placeholder)
    assert untouched == placeholder


def test_a_priced_row_never_reaches_the_aggregator_leg() -> None:
    """The SECOND listing is what a described row must not pay for.

    The aggregator leg re-evaluates ``_needs_enrichment`` after the provider's own
    listing rather than sharing one gate with it, precisely so this stays true. The
    provider's own listing IS consulted for `claude-opus-5` — that row's limits are
    a dated transcription of it (`limits_from_listing`) — but once it has answered,
    nothing is missing and the aggregator is never asked.
    """
    invalidate_model_info_cache()
    with patch(
        "local_operator.model.discovery.available_models", return_value=([], "ok")
    ) as listing:
        info = resolve_model_info("anthropic", "claude-opus-5")
    assert info.input_price == 5.0
    consulted = [call.args[0] for call in listing.call_args_list]
    assert "openrouter" not in consulted, (
        "a fully described row paid for the aggregator catalogue: " f"{consulted}"
    )


def test_a_transcribed_row_re_asks_the_provider_so_a_window_can_be_corrected() -> None:
    """Pricing the Claude rows must not freeze their limits at the transcription.

    Those ten rows entered enrichment only through the PRICE clause, by accident of
    carrying `0.0`. Pricing them closed that door, and with it Anthropic's ability
    to ever correct an Opus 5 window again — the exact `1.8%/200k`-on-a-1M-model
    failure the registry header blames for the rows existing. `limits_from_listing`
    is what reopens it.
    """
    invalidate_model_info_cache()
    live = DiscoveredModel(
        id="claude-opus-5", name="Claude Opus 5", context_window=2_000_000, max_tokens=200_000
    )
    with _catalogue(live):
        info = resolve_model_info("anthropic", "claude-opus-5")
    assert (info.context_window, info.max_tokens) == (2_000_000, 200_000)
    assert info.input_price == 5.0, "the listing quotes no price; the registry's must survive"
    invalidate_model_info_cache()


def test_an_opportunistic_refresh_gets_a_short_budget_and_a_blocking_one_does_not() -> None:
    """A re-ask must not be able to freeze a repaint for the full listing ceiling.

    `limits_from_listing` puts the ten Claude rows back on the listing path, and
    that path is reachable from the TUI's subagent panel, which resolves a child's
    model on its paint timer. A complete row already has a usable answer, so a slow
    provider must cost a stale number rather than the frame. A row that is genuinely
    missing its window keeps the full ceiling: the session cannot run without it.
    """
    from local_operator.model.discovery import DEFAULT_TIMEOUT_S

    seen: list[float | None] = []

    def record(provider_id, **kwargs):
        seen.append(kwargs.get("timeout"))
        return [], "ok"

    with patch("local_operator.model.discovery.available_models", side_effect=record):
        invalidate_model_info_cache()
        resolve_model_info("anthropic", "claude-opus-5")  # complete + transcribed
        refresh = seen[0]
        seen.clear()
        resolve_model_info("anthropic", "claude-nova-6")  # nothing known about it
        blocking = seen[0]
    invalidate_model_info_cache()

    assert (
        refresh is not None and refresh < DEFAULT_TIMEOUT_S
    ), f"an opportunistic refresh may block for {refresh}s on a paint path"
    assert blocking == DEFAULT_TIMEOUT_S, "a model with no window must still be waited for"


def test_the_two_listing_legs_share_one_ceiling_rather_than_summing() -> None:
    """An unresolvable model must not block for both budgets in series.

    Independent per-leg ceilings COMPOSE INTO THEIR SUM, so adding the aggregator
    leg silently took an unknown model's worst case above the one ceiling every
    caller of this module budgets for. That model is not exotic for the subagent
    panel — a child launched on a `model_spec` override the registry has never
    heard of is exactly what that panel exists to make visible.
    """
    from local_operator.model.discovery import DEFAULT_TIMEOUT_S

    # What is asserted is elapsed-so-far PLUS the next grant, not grant plus
    # grant: leg 1 is allowed the full ceiling, and the guarantee is that leg 2
    # only ever gets what leg 1 did not actually spend. `spent` makes leg 1 burn
    # nearly the whole budget so leg 2's share is squeezed to almost nothing —
    # the shape of the case the panel hits.
    spent = DEFAULT_TIMEOUT_S - 0.4
    seen: list[float | None] = []
    clock = [0.0]

    def slow(provider_id, **kwargs):
        seen.append(kwargs.get("timeout"))
        if len(seen) == 1:
            clock[0] += spent  # leg 1 blocks for nearly the whole ceiling
        return [], "ok"

    def price_leg(provider, model_id, *, timeout, **kwargs):
        seen.append(timeout)
        return None

    with (
        patch("local_operator.model.discovery.available_models", side_effect=slow),
        patch("local_operator.model.prices.price_catalogue_row", side_effect=price_leg),
        patch("local_operator.model.configure.time.monotonic", side_effect=lambda: clock[0]),
    ):
        invalidate_model_info_cache()
        resolve_model_info("anthropic", "claude-nova-6")
    invalidate_model_info_cache()

    assert len(seen) == 2, f"expected the provider leg then the price-catalogue leg, got {seen}"
    provider_leg, price_leg_budget = seen
    assert provider_leg == DEFAULT_TIMEOUT_S, "a blocking resolve must keep the full ceiling"
    assert price_leg_budget is not None
    assert spent + price_leg_budget <= DEFAULT_TIMEOUT_S + 0.01, (
        f"leg 1 spent {spent}s and leg 2 was still granted {price_leg_budget}s, "
        f"over the {DEFAULT_TIMEOUT_S}s ceiling"
    )


def test_sonnet_5_carries_the_standard_price() -> None:
    """Sonnet 5's $2/$10/$2.50/$0.20 is the permanent standard rate — pin it.

    This replaces a dated guard that watched for the introductory period ending
    2026-08-31. That expiry never happened: Anthropic cancelled the scheduled
    2026-09-01 rise to $3/$15 and made these rates permanent on 2026-08-10
    (launch-post changelog edit on https://www.anthropic.com/news/claude-sonnet-5,
    and the `claude-sonnet-5-introductory-pricing` note on
    https://platform.claude.com/docs/en/about-claude/pricing). The old guard duly
    fired on 2026-09-01 UTC and failed every PR in the repo while instructing an
    edit that would have over-reported every Sonnet 5 call by 50%.

    With no announced end date there is no longer a date worth watching, so the
    risk inverts: not "a correct value goes stale on a known day" but "someone
    copies one of the many third-party tables that still print the cancelled
    $3/$15 increase". Hence a pin on the published numbers rather than a clock —
    deliberately time-insensitive, so it can never fail for merely being run on a
    later date.
    """
    info = anthropic_models["claude-sonnet-5"]
    actual = (
        info.input_price,
        info.output_price,
        info.cache_writes_price,
        info.cache_reads_price,
    )
    assert actual == (2.0, 10.0, 2.50, 0.20), (
        f"Claude Sonnet 5's registry price is {actual}, not the published standard "
        "(2.0, 10.0, 2.50, 0.20). $2/$10 is permanent as of 2026-08-10 — the "
        "$3/$15 increase once scheduled for 2026-09-01 was cancelled. Re-verify "
        "against https://platform.claude.com/docs/en/about-claude/pricing before "
        "changing this, not against a third-party pricing table."
    )


def test_sonnet_5_5_carries_the_standard_price() -> None:
    """Sonnet 5.5's $2/$10/$2.50/$0.20 comes straight from the pricing table.

    Read from https://platform.claude.com/docs/en/about-claude/pricing on
    2026-09-29. Unlike Opus 5.5 — whose cache hit carries the page's 0.05x
    footnote — Sonnet 5.5's cache hit is the standard 0.1x multiplier of its
    $2 base input, with no footnote exception to transcribe.
    """
    info = anthropic_models["claude-sonnet-5-5"]
    actual = (
        info.input_price,
        info.output_price,
        info.cache_writes_price,
        info.cache_reads_price,
    )
    assert actual == (2.0, 10.0, 2.50, 0.20), (
        f"Claude Sonnet 5.5's registry price is {actual}, not the published "
        "(2.0, 10.0, 2.50, 0.20). Re-verify against "
        "https://platform.claude.com/docs/en/about-claude/pricing before "
        "changing this."
    )


# ---------------------------------------------------------------------------
# Cache-aware arithmetic
# ---------------------------------------------------------------------------


def _priced(**overrides: Any) -> ModelInfo:
    fields: dict[str, Any] = {
        "id": "m",
        "name": "m",
        "description": "",
        "input_price": 10.0,
        "output_price": 100.0,
        "cache_reads_price": 1.0,
        "cache_writes_price": 12.5,
    }
    fields.update(overrides)
    return ModelInfo(**fields)


def test_calculate_cost_prices_each_bucket_at_its_own_rate() -> None:
    cost = calculate_cost(_priced(), 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert cost == pytest.approx(10.0 + 100.0 + 1.0 + 12.5)


def test_calculate_cost_falls_back_to_input_rate_without_a_cache_price() -> None:
    """Cached tokens were billed at SOMETHING; free is the one certainly-wrong answer."""
    model = _priced(cache_reads_price=None, cache_writes_price=None)
    assert calculate_cost(model, 0, 0, 1_000_000, 0) == pytest.approx(10.0)
    assert calculate_cost(model, 0, 0, 0, 1_000_000) == pytest.approx(10.0)


def test_calculate_cost_keeps_its_legacy_two_count_contract() -> None:
    """The three-argument form still prices input and output only."""
    assert calculate_cost(_priced(), 1_000_000, 1_000_000) == pytest.approx(110.0)


def test_anthropic_cache_tokens_are_billed_alongside_input_not_within_it() -> None:
    """Anthropic reports ``input_tokens`` EXCLUDING its cache buckets.

    So the three buckets are disjoint and each is priced at its own rate, with
    nothing added to or subtracted from the input count. Dropping the cache
    buckets would undercount a warm agent turn by most of its input: prompt
    caching is on and the cached prefix is the bulk of the prompt.
    """
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=0,
        cache_read_tokens=1_000_000,
        cache_write_tokens=1_000_000,
    )
    assert cost_for_usage("anthropic", _priced(), usage) == pytest.approx(10.0 + 1.0 + 12.5)


@pytest.mark.parametrize(
    "one_hour,expected", [(0, 12.5), (250_000, 14.375), (1_000_000, 20.0), (2_000_000, 20.0)]
)
def test_anthropic_duration_prices_only_measured_write_subset(
    one_hour: int, expected: float
) -> None:
    usage = Usage(cache_write_tokens=1_000_000, cache_write_1h_tokens=one_hour)
    assert cost_for_usage("anthropic", _priced(), usage) == pytest.approx(expected)


def test_folded_anthropic_overflow_is_clamped_per_receipt() -> None:
    from local_operator.session.frontend_state import _folded_components

    usages = [
        Usage(
            provider="anthropic",
            model_id="claude-test",
            cache_write_tokens=100,
            cache_write_1h_tokens=200,
        ),
        Usage(
            provider="anthropic",
            model_id="claude-test",
            cache_write_tokens=100,
            cache_write_1h_tokens=0,
        ),
    ]
    before = sum(cost_for_usage("anthropic", _priced(), usage) for usage in usages)
    after = sum(
        cost_for_usage("anthropic", _priced(), usage) for usage in _folded_components(usages)
    )
    assert after == pytest.approx(before)


@pytest.mark.parametrize("count,expected", [(272_000, 0.97), (272_001, 1.69002), (300_000, 2.25)])
def test_openai_astra_long_context_prices_entire_request(count: int, expected: float) -> None:
    """The long-context rates apply to all input and output, not only excess."""
    model = _priced(
        id="gpt-6-astra", name="gpt-6-astra", input_price=10, output_price=50, cache_reads_price=1
    )
    usage = Usage(
        input_tokens=count,
        output_tokens=10_000,
        cache_read_tokens=250_000,
        openai_long_context=count > 272_000,
    )
    assert cost_for_usage("openai", model, usage) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("model_id", "count", "tier", "expected"),
    [
        ("gpt-6.2-sol", 272_000, "default", 0.169),
        ("gpt-6.2-sol", 272_001, "default", 0.288004),
        ("gpt-6.3-astra", 272_000, "default", 0.676),
        ("gpt-6.3-astra", 300_000, "default", 1.6),
        ("gpt-6.3-astra", 300_000, "fast", 3.2),
    ],
)
def test_openai_defaults_use_their_documented_tier_prices(
    model_id: str, count: int, tier: Literal["default", "fast"], expected: float
) -> None:
    model = get_model_info("openai", model_id)
    usage = Usage(
        openai_service_tier=tier,
        input_tokens=count,
        output_tokens=10_000,
        cache_read_tokens=250_000,
        openai_long_context=count > 272_000,
    )
    assert cost_for_usage("openai", model, usage) == pytest.approx(expected)


@pytest.mark.parametrize("counts", [(200_000, 200_000), (300_000, 100_000)])
def test_unpriced_folded_receipts_keep_each_request_tier(counts: tuple[int, int]) -> None:
    from local_operator.session.frontend_state import _folded_components

    model = _priced(id="gpt-6-astra", input_price=10, output_price=50, cache_reads_price=1)
    usages = [
        Usage(
            provider="openai",
            model_id="gpt-6-astra",
            input_tokens=n,
            output_tokens=1000,
            openai_long_context=n > 272_000,
        )
        for n in counts
    ]
    before = sum(cost_for_usage("openai", model, usage) for usage in usages)
    after = sum(cost_for_usage("openai", model, usage) for usage in _folded_components(usages))
    assert after == pytest.approx(before)


@pytest.mark.parametrize("tier", ["default", "fast", "unknown"])
def test_service_tier_survives_usage_roundtrip(tier: Literal["default", "fast", "unknown"]) -> None:
    usage = Usage(openai_service_tier=tier)
    assert usage.model_copy(deep=True).openai_service_tier == tier
    assert Usage.model_validate(usage.model_dump()).openai_service_tier == tier
    assert "openai_service_tier" not in Usage().model_dump()


@pytest.mark.parametrize("tier", ["fast", "unknown"])
def test_reported_usd_wins_over_service_tier(tier: Literal["fast", "unknown"]) -> None:
    model = _priced(id="gpt-6-astra", input_price=10, output_price=50)
    usage = Usage(
        input_tokens=300_000,
        output_tokens=10_000,
        cache_write_tokens=100,
        usd_cost=0.123,
        openai_service_tier=tier,
    )
    assert cost_for_usage("openai", model, usage) == pytest.approx(0.123)
    assert cost_for_usage("openrouter", model, usage) == pytest.approx(0.123)


@pytest.mark.parametrize("provider", ["openai", "openai-device", "openai-api-key"])
@pytest.mark.parametrize("long_context", [False, True])
def test_fast_tier_pricing_respects_alias_and_long_context(
    provider: str, long_context: bool
) -> None:
    model = _priced(id="gpt-6-astra", input_price=10, output_price=50, cache_reads_price=1)
    usage = Usage(
        input_tokens=300_000,
        output_tokens=10_000,
        cache_read_tokens=250_000,
        openai_long_context=long_context,
        openai_service_tier="fast",
    )
    assert cost_for_usage(provider, model, usage) == pytest.approx(4.5 if long_context else 2.5)


def test_unknown_tier_zero_counts_remain_unpriced_on_rebuild() -> None:
    from local_operator.session.spend import has_reported_tokens

    assert has_reported_tokens(
        {"openai_service_tier": "unknown", "input_tokens": 0, "output_tokens": 0}
    )
    assert not has_reported_tokens({"input_tokens": 0, "output_tokens": 0})


@pytest.mark.parametrize(
    ("model_id", "input_rate", "output_rate", "expected"),
    [("gpt-5.5", 5.0, 30.0, 2.0), ("gpt-5.4", 2.5, 15.0, 0.8)],
)
def test_published_older_fast_rates_are_not_assumed_double(
    model_id: str, input_rate: float, output_rate: float, expected: float
) -> None:
    model = _priced(id=model_id, input_price=input_rate, output_price=output_rate)
    short = Usage(input_tokens=100_000, output_tokens=10_000, openai_service_tier="fast")
    assert cost_for_usage("openai", model, short) == pytest.approx(expected)
    # The Fast table gives no long-context tariff for these models; using the
    # standard long-context uplift would invent a price.
    long = short.model_copy(update={"input_tokens": 300_000, "openai_long_context": True})
    with pytest.raises(ValueError):
        cost_for_usage("openai", model, long)


@pytest.mark.parametrize("tier", ["default", "fast"])
def test_fast_cache_write_without_ttl_is_unpriceable(tier: Literal["default", "fast"]) -> None:
    # Both Standard and Fast list different 30-minute and 12-hour write
    # tariffs. A total without duration cannot safely select either one.
    model = _priced(id="gpt-6-astra", input_price=10, output_price=50, cache_writes_price=12.5)
    usage = Usage(
        input_tokens=1000, output_tokens=1, cache_write_tokens=100, openai_service_tier=tier
    )
    with pytest.raises(ValueError):
        cost_for_usage("openai", model, usage)


def test_fast_subscription_remains_catalogue_equivalent() -> None:
    from local_operator.session.spend import inference_billing_labels

    assert inference_billing_labels("openai-device", None, credential_kind="oauth") == (
        "subscription_api_equivalent",
        "catalogue",
    )


@pytest.mark.parametrize(
    ("tier", "expected"),
    [("unknown", (0, False)), ("default", (1_500_000, True)), ("fast", (3_000_000, True))],
)
def test_unknown_fast_tier_is_not_reported_as_known(
    tier: Literal["unknown", "default", "fast"],
    expected: tuple[int, bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.analytics.model import CallSnapshot, price_snapshot
    from local_operator.model import configure
    from local_operator.session.spend import price_call

    model = _priced(id="gpt-6-astra", input_price=10, output_price=50)
    monkeypatch.setattr(configure, "resolve_model_info", lambda *_: model)
    usage = Usage(input_tokens=100_000, output_tokens=10_000, openai_service_tier=tier)
    snap = CallSnapshot(
        ts_ms=1,
        session_id="synthetic",
        provider="openai",
        model_id="gpt-6-astra",
        input_tokens=100_000,
        output_tokens=10_000,
        cache_read_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=0,
        context_tokens=100_000,
        openai_service_tier=tier,
    )
    assert price_call("openai", "gpt-6-astra", usage) == expected
    assert price_snapshot(snap) == expected


def test_service_tier_survives_both_accounting_folds() -> None:
    from local_operator.harness.jobs import _merge_accounting_component
    from local_operator.session.frontend_state import _folded_components

    model = _priced(id="gpt-6-astra", input_price=10, output_price=50)
    calls = [
        Usage(
            provider="openai",
            model_id="gpt-6-astra",
            input_tokens=100_000,
            output_tokens=10_000,
            openai_service_tier=tier,
        )
        for tier in ("default", "fast")
    ]
    grouped = {}
    for call in calls:
        _merge_accounting_component(grouped, call)
    for folded in (_folded_components(calls), list(grouped.values())):
        assert len(folded) == 2
        assert sum(cost_for_usage("openai", model, call) for call in folded) == pytest.approx(4.5)


def test_crowded_diagnostic_tail_yields_without_changing_accounting(monkeypatch) -> None:
    from copy import deepcopy

    from local_operator.session import frontend_state as frontend

    receipts = [
        Usage(input_tokens=n, openai_long_context=n > 272_000).model_dump(mode="json")
        for n in (1, 300_000, 2)
    ]
    snapshot = {
        "usage_components": deepcopy(receipts),
        "parent_cost": 7.0,
        "basis": {"billed": 7.0},
        "jobs": [{"usage": {"cost_components": deepcopy(receipts)}}],
    }
    payload = {"snapshot": snapshot}
    source = deepcopy(snapshot)
    original = frontend._frame_line_bytes(payload)
    monkeypatch.setattr(
        frontend,
        "_MODEL_CATALOGUE_LINE_LIMIT",
        original - len(__import__("json").dumps(receipts[0]).encode()) - 1,
    )
    frontend._bound_usage_diagnostics_in_place(payload, snapshot)
    assert snapshot["usage_components"] == receipts[1:]
    assert snapshot["jobs"] == source["jobs"]
    assert snapshot["parent_cost"] == 7.0 and snapshot["basis"] == source["basis"]
    assert source["usage_components"] == receipts
    assert frontend._frame_line_bytes(payload) < frontend._MODEL_CATALOGUE_LINE_LIMIT

    # If even an empty diagnostic tail cannot fit, do not pretend it did.
    monkeypatch.setattr(frontend, "_MODEL_CATALOGUE_LINE_LIMIT", 1)
    frontend._bound_usage_diagnostics_in_place(payload, snapshot)
    assert snapshot["usage_components"] == []
    assert frontend._frame_line_bytes(payload) >= frontend._MODEL_CATALOGUE_LINE_LIMIT


def test_accounting_fold_separates_tiers_and_clamps_each_anthropic_subset() -> None:
    from local_operator.harness.jobs import _merge_accounting_component

    grouped = {}
    for count in (300_000, 100_000):
        _merge_accounting_component(
            grouped,
            Usage(
                provider="openai",
                model_id="gpt-6-astra",
                input_tokens=count,
                openai_long_context=count > 272_000,
            ),
        )
    assert len(grouped) == 2
    model = _priced(id="gpt-6-astra", input_price=10)
    assert sum(cost_for_usage("openai", model, item) for item in grouped.values()) == pytest.approx(
        7.0
    )
    grouped = {}
    for hour in (200, 0):
        _merge_accounting_component(
            grouped,
            Usage(
                provider="anthropic",
                model_id="claude-test",
                cache_write_tokens=100,
                cache_write_1h_tokens=hour,
            ),
        )
    assert sum(
        cost_for_usage("anthropic", _priced(), item) for item in grouped.values()
    ) == pytest.approx(0.00325)


def test_openai_long_context_uses_canonical_id_not_display_name() -> None:
    model = _priced(
        id="gpt-6-astra", name="GPT-6 Astra", input_price=10, output_price=50, cache_reads_price=1
    )
    usage = Usage(
        input_tokens=300_000,
        output_tokens=10_000,
        cache_read_tokens=250_000,
        openai_long_context=True,
    )
    assert cost_for_usage("openai", model, usage) == pytest.approx(2.25)


@pytest.mark.parametrize(
    "model_id",
    [
        "gpt-6-astra",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "gpt-6-sol",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.5",
        "gpt-5.5-pro",
        "gpt-5.4",
        "gpt-5.4-pro",
        "gpt-6-astra-2026-10-01",
    ],
)
def test_openai_long_context_documented_ids(model_id: str) -> None:
    usage = Usage(
        input_tokens=300_000,
        output_tokens=10_000,
        cache_read_tokens=250_000,
        openai_long_context=True,
    )
    model = _priced(id=model_id, input_price=10, output_price=50, cache_reads_price=1)
    assert cost_for_usage("openai", model, usage) == pytest.approx(2.25)


@pytest.mark.parametrize(
    "provider,model_id,receipt,expected",
    [
        ("openrouter", "gpt-6-astra", None, 1.25),
        ("openai", "gpt-6-astra-mini", None, 1.25),
        ("openai", "openai/gpt-6-astra", None, 1.25),
        ("openai", "gpt-6-astra", 0.123, 0.123),
    ],
)
def test_long_context_never_guesses_other_models_routes_or_receipts(
    provider, model_id, receipt, expected
) -> None:
    usage = Usage(
        input_tokens=300_000, output_tokens=10_000, cache_read_tokens=250_000, usd_cost=receipt
    )
    model = _priced(id=model_id, input_price=10, output_price=50, cache_reads_price=1)
    assert cost_for_usage(provider, model, usage) == pytest.approx(expected)


@pytest.mark.parametrize("provider", ["openai-device", "openai-api-key"])
def test_openai_flavours_price_as_the_canonical_provider(provider: str) -> None:
    model = _priced(id="gpt-6-astra", input_price=10)
    usage = Usage(input_tokens=300_000, openai_long_context=True)
    assert cost_for_usage(provider, model, usage) == pytest.approx(6.0)


def test_anthropic_key_prices_one_hour_as_the_canonical_provider() -> None:
    usage = Usage(cache_write_tokens=1_000_000, cache_write_1h_tokens=1_000_000)
    assert cost_for_usage("anthropic-key", _priced(), usage) == pytest.approx(20.0)


@pytest.mark.parametrize(
    "provider,model_id,usage,expected",
    [
        (
            "openai-device",
            "gpt-6-astra",
            Usage(input_tokens=300_000, openai_long_context=True),
            6.0,
        ),
        (
            "openai-api-key",
            "gpt-6-astra",
            Usage(input_tokens=300_000, openai_long_context=True),
            6.0,
        ),
        (
            "anthropic-key",
            "claude-test",
            Usage(cache_write_tokens=1_000_000, cache_write_1h_tokens=1_000_000),
            20.0,
        ),
    ],
)
def test_alias_shared_paint_and_ledger_pricing(provider, model_id, usage, expected) -> None:
    from local_operator.analytics.model import CallSnapshot, price_snapshot
    from local_operator.model import costs

    model = _priced(id=model_id, input_price=10)
    snapshot = CallSnapshot(
        ts_ms=1,
        session_id="synthetic",
        provider=provider,
        model_id=model_id,
        input_tokens=usage.input_tokens,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=usage.cache_write_tokens,
        cache_write_1h_tokens=usage.cache_write_1h_tokens,
        reasoning_tokens=0,
        context_tokens=0,
        openai_long_context=usage.openai_long_context,
    )
    with (
        patch.object(costs, "_resolve_for_paint", return_value=model),
        patch("local_operator.model.configure.resolve_model_info", return_value=model),
    ):
        assert costs.turn_cost(f"{provider}/{model_id}", usage) == pytest.approx(expected)
        assert price_snapshot(snapshot) == (round(expected * 1_000_000), True)


def test_custom_openai_gateway_does_not_inherit_openai_long_context_tariff() -> None:
    from local_operator.harness.types import ModelSpec, StreamUsageEvent
    from local_operator.providers.clients import OpenAICompatClient, client_for_spec
    from local_operator.providers.failover import _stamp_serving_spec

    spec = ModelSpec(
        provider="openai", model_id="gpt-6-astra", base_url="https://gateway.example/v1"
    )
    client = client_for_spec(spec)
    assert isinstance(client, OpenAICompatClient)
    assert client._base_url == "https://gateway.example/v1"
    event = _stamp_serving_spec(StreamUsageEvent(usage=Usage(input_tokens=300_000)), spec)
    assert isinstance(event, StreamUsageEvent)
    assert cost_for_usage(
        "openai", _priced(id="gpt-6-astra", input_price=10), event.usage
    ) == pytest.approx(3.0)


def test_openai_usage_carves_cache_tokens_out_of_input() -> None:
    """OpenAI reports cached tokens as a SUBSET of ``input_tokens``.

    Pricing input and cache_read side by side would charge the cached prefix
    twice — once at the full rate and once at the cached rate.
    """
    usage = Usage(input_tokens=1_000_000, output_tokens=0, cache_read_tokens=900_000)
    # 100k uncached at $10/MTok + 900k cached at $1/MTok.
    assert cost_for_usage("openai", _priced(), usage) == pytest.approx(1.0 + 0.9)


def test_cache_tokens_exceeding_input_never_bill_negative() -> None:
    """A malformed provider report is not a reason to hand back a credit."""
    usage = Usage(input_tokens=10, output_tokens=0, cache_read_tokens=1_000_000)
    assert cost_for_usage("openai", _priced(), usage) == pytest.approx(1.0)


def test_cost_for_usage_reads_a_serialized_usage_mapping() -> None:
    """A child's usage arrives rehydrated from a serialized event, as a dict."""
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    assert cost_for_usage("anthropic", _priced(), usage) == pytest.approx(10.0)


def test_cost_for_usage_prefers_a_provider_reported_dollar() -> None:
    """OpenRouter's ``usage.cost`` is the provider's own bill: it must be
    returned verbatim, never re-derived from tokens — a reconstruction cannot
    reproduce the per-route price, reasoning split, or override that produced it."""
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, usd_cost=0.0075)
    # Note the token-shaped usage would price to ~110.0 here; the reported
    # figure must WIN, so the assertion is the figure, not the estimate.
    assert cost_for_usage("openrouter", _priced(), usage) == pytest.approx(0.0075)


def test_cost_for_usage_reported_dollar_wins_even_against_big_table_price() -> None:
    """The preference is by presence, not by magnitude: even when the table
    would price the token counts far higher, the provider's printed number is the
    fact and the table is the estimate."""
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "usd_cost": 0.0075}
    assert cost_for_usage("openrouter", _priced(), usage) == pytest.approx(0.0075)


def test_cost_for_usage_falls_back_to_estimate_without_a_reported_dollar() -> None:
    """``usd_cost`` absent means the estimate is still the answer."""
    usage = Usage(input_tokens=1_000_000, output_tokens=0)
    assert cost_for_usage("openrouter", _priced(), usage) == pytest.approx(10.0)


def test_cost_for_usage_treats_a_malformed_reported_dollar_as_absent() -> None:
    """A non-numeric or negative reported amount is provider noise, not money:
    it must degrade to the estimate, not raise or bill a credit."""
    assert cost_for_usage(
        "openrouter", _priced(), Usage(input_tokens=1_000_000, usd_cost=-5)
    ) == pytest.approx(10.0)
    assert cost_for_usage(
        "openrouter", _priced(), {"input_tokens": 1_000_000, "usd_cost": "x"}
    ) == pytest.approx(10.0)


def test_cost_for_usage_non_finite_reported_dollar_falls_back_to_estimate() -> None:
    """A non-finite reported amount is malformed provider data and is
    wire-reachable (``json.loads`` accepts ``Infinity``/``NaN`` by default). An
    unfloored ``inf`` would poison every summed total forever, so it must degrade
    to the token estimate exactly like a negative or non-numeric amount, and the
    result must be finite."""
    import math

    for bad in (float("inf"), float("-inf"), float("nan")):
        result = cost_for_usage(
            "openrouter", _priced(), Usage(input_tokens=1_000_000, usd_cost=bad)
        )
        assert result == pytest.approx(10.0)
        assert math.isfinite(result)


def test_cost_for_usage_reported_zero_is_a_fact_not_an_absence() -> None:
    """A real ``0.0`` from the provider means "billed as free", which is not the
    same as "not reported" — it must return 0.0, not fall through to the estimate."""
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, usd_cost=0.0)
    assert cost_for_usage("openrouter", _priced(), usage) == 0.0


# --- Time-of-use tariffs (model/tariff.py) ------------------------------------
#
# The defect these cover: DeepSeek bills peak/off-peak and the registry stores
# the PEAK rates, so every DeepSeek figure the app produced was 2x the real one
# for the ~79% of the week that is off-peak.

#: 2026-09-14 is a Monday. 07:00 UTC is inside the 06:00-10:00 window; 12:00 UTC
#: is outside every window. Both are passed EXPLICITLY — a test that reads the
#: wall clock passes on a Wednesday and fails on a Saturday.
PEAK = datetime(2026, 9, 14, 7, 0, tzinfo=timezone.utc)
OFF_PEAK = datetime(2026, 9, 14, 12, 0, tzinfo=timezone.utc)


def _flash() -> ModelInfo:
    return deepseek_models["deepseek-flash"]


def test_a_tariffed_row_scales_all_four_rates() -> None:
    """Every bucket moves with the window, not just input and output.

    Cache reads and writes are separate rates that the schedule has to reach
    too — this is the easiest thing to get half-right, and getting it wrong
    leaves a cache-heavy turn billed at the peak cache rate while its input is
    discounted, which is a number nothing else in the app can explain.
    """
    args = (1_000_000, 1_000_000, 1_000_000, 1_000_000)
    peak = calculate_cost(_flash(), *args, moment=PEAK)
    off = calculate_cost(_flash(), *args, moment=OFF_PEAK)
    assert peak == pytest.approx(0.30 + 1.20 + 0.30 + 0.006)
    assert off == pytest.approx(peak / 2)
    # And each bucket on its own, so a dropped multiply cannot be masked by
    # another bucket being scaled twice.
    for index, rate in enumerate((0.30, 1.20, 0.006, 0.30)):
        counts = [0, 0, 0, 0]
        counts[index] = 1_000_000
        assert calculate_cost(_flash(), *counts, moment=OFF_PEAK) == pytest.approx(rate / 2), index


def test_the_cache_fallbacks_are_scaled_as_the_input_rate_they_borrow() -> None:
    """A missing cache rate falls back to the input price, and that borrowed
    price is scaled AFTER the fallback — otherwise a row with no published cache
    rate would charge its cache tokens at the raw peak input price."""
    row = _flash().model_copy(update={"cache_reads_price": None, "cache_writes_price": None})
    args = (0, 0, 1_000_000, 1_000_000)
    peak = calculate_cost(row, *args, moment=PEAK)
    off = calculate_cost(row, *args, moment=OFF_PEAK)
    assert peak == pytest.approx(0.30 + 0.30)
    assert off == pytest.approx(peak / 2)


def test_a_row_without_a_schedule_is_identical_at_every_moment() -> None:
    """The overwhelmingly common case: nothing changes, at any moment.

    ``deepseek-chat`` is deliberately flat (its era's window and discount are not
    the published ones), and so is every non-DeepSeek row.
    """
    args = (1_000_000, 1_000_000, 1_000_000, 1_000_000)
    for label, row in (
        ("deepseek-chat", deepseek_models["deepseek-chat"]),
        ("anthropic", anthropic_models["claude-opus-5"]),
    ):
        assert row.time_of_use is None, label
        at_peak = calculate_cost(row, *args, moment=PEAK)
        assert at_peak == calculate_cost(row, *args, moment=OFF_PEAK) == calculate_cost(row, *args)


def test_an_unknown_schedule_name_prices_at_the_base_rate() -> None:
    """A name this build does not ship must neither discount nor raise."""
    row = _flash().model_copy(update={"time_of_use": "some-future-schedule"})
    args = (1_000_000, 1_000_000)
    assert calculate_cost(row, *args, moment=OFF_PEAK) == calculate_cost(row, *args, moment=PEAK)


def test_cost_for_usage_never_scales_a_provider_reported_receipt() -> None:
    """The regression guard for the receipt path, with a tariffed row.

    OpenRouter's ``usage.cost`` is the provider's own final figure — a receipt,
    not a published peak rate awaiting a multiplier. Scaling it by 0.5 off-peak
    would invent a discount the provider never gave.
    """
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, usd_cost=0.0075)
    assert cost_for_usage("deepseek", _flash(), usage, moment=OFF_PEAK) == pytest.approx(0.0075)
    assert cost_for_usage("deepseek", _flash(), usage, moment=PEAK) == pytest.approx(0.0075)
    # A reported ZERO survives too, and is not confused with "not reported".
    assert cost_for_usage("deepseek", _flash(), Usage(usd_cost=0.0), moment=OFF_PEAK) == 0.0


def test_cost_for_usage_resolves_the_moment_from_the_usages_own_stamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit argument, then ``at_ms``, then the clock — in that order.

    The middle rung is what makes a RESTORED call price at the call's own window
    instead of at view time, which is the 2x error ``Usage.at_ms`` exists for.
    """
    monkeypatch.setattr(tariff, "now_utc", lambda: OFF_PEAK)
    peak_ms = int(PEAK.timestamp() * 1000)
    off_ms = int(OFF_PEAK.timestamp() * 1000)
    flash = _flash()

    # No stamp: the clock rules.
    assert cost_for_usage("deepseek", flash, {"input_tokens": 1_000_000}) == pytest.approx(0.15)
    # A stamp beats the clock, in both directions.
    assert cost_for_usage(
        "deepseek", flash, {"input_tokens": 1_000_000, "at_ms": peak_ms}
    ) == pytest.approx(0.30)
    monkeypatch.setattr(tariff, "now_utc", lambda: PEAK)
    assert cost_for_usage(
        "deepseek", flash, {"input_tokens": 1_000_000, "at_ms": off_ms}
    ) == pytest.approx(0.15)
    # An explicit argument beats the stamp.
    assert cost_for_usage(
        "deepseek", flash, {"input_tokens": 1_000_000, "at_ms": peak_ms}, moment=OFF_PEAK
    ) == pytest.approx(0.15)


def test_a_mapping_usage_prices_identically_to_a_usage_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``cost_for_usage`` promises to duck-type its usage; the tariff must not
    break that promise, because a rehydrated child event arrives as a mapping and
    the two paths must not disagree about money.

    The expected figure also pins the ORDER of the two transforms: DeepSeek's
    cache tokens are reported INSIDE ``input_tokens``, so the 900 splits into 400
    fresh + 400 read + 100 written, and the schedule is then applied to the
    normalized buckets (700 priced tokens, not 1000). Scaling before the
    subtraction would bill the cache reads at the fresh-input rate.
    """
    monkeypatch.setattr(tariff, "now_utc", lambda: OFF_PEAK)
    at = int(PEAK.timestamp() * 1000)
    fields: dict[str, Any] = {
        "input_tokens": 900,
        "output_tokens": 300,
        "cache_read_tokens": 400,
        "cache_write_tokens": 100,
        "at_ms": at,
    }
    expected = (400 * 0.30 + 300 * 1.20 + 400 * 0.006 + 100 * 0.30) / 1e6
    as_model = cost_for_usage("deepseek", _flash(), Usage(**fields))
    as_mapping = cost_for_usage("deepseek", _flash(), dict(fields))
    assert as_model == as_mapping == pytest.approx(expected)


def test_a_garbage_stamp_degrades_to_the_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """A malformed timestamp must never reach the arithmetic as an exception."""
    monkeypatch.setattr(tariff, "now_utc", lambda: OFF_PEAK)
    for bad in (None, -1, "x", True, float("nan"), 10**400):
        got = cost_for_usage("deepseek", _flash(), {"input_tokens": 1_000_000, "at_ms": bad})
        assert got == pytest.approx(0.15), bad


#: DeepSeek rows that deliberately carry NO schedule, id -> the reason. Each is
#: absent from the live pricing page, so no window ratio for it is published;
#: attaching today's uniform half-off rule to a row from an earlier pricing era
#: (a different window, and a non-uniform discount) would be inventing a number
#: rather than correcting one. The stored price stays a conservative PEAK
#: estimate. Same shape as UNPRICED_BY_DESIGN above, and for the same reason:
#: a new priced deepseek row cannot quietly ship without this decision being
#: made explicitly.
FLAT_BY_DESIGN: dict[str, str] = {
    "deepseek-chat": "no longer on the pricing page; its era's window/discount differ from today's",
    "deepseek-reasoner": "no longer on the pricing page; era discount was non-uniform",
    "deepseek-v4-flash-0731": "pinned snapshot id, not priced by the current page",
}


def test_every_priced_deepseek_row_declares_its_time_structure() -> None:
    """Every priced DeepSeek row either names a schedule or is flat by design."""
    undeclared = sorted(
        model_id
        for model_id, info in deepseek_models.items()
        if (info.input_price or info.output_price)
        and info.time_of_use is None
        and model_id not in FLAT_BY_DESIGN
    )
    assert not undeclared, (
        "priced deepseek rows with no time-of-use decision: "
        f"{undeclared}. Set `time_of_use=DEEPSEEK_TOU` with the published off-peak "
        "ratio, or add the id to FLAT_BY_DESIGN with the reason it has none."
    )
    for model_id, reason in FLAT_BY_DESIGN.items():
        assert model_id in deepseek_models, f"{model_id} is not a shipped row"
        assert reason.strip(), f"{model_id} needs a reason, not just an exemption"
        assert deepseek_models[model_id].time_of_use is None, (
            f"{model_id} declares a schedule and is also listed flat — delete the "
            "stale FLAT_BY_DESIGN entry"
        )


def test_every_named_schedule_in_the_registry_resolves() -> None:
    """A row may only name a schedule this build actually ships.

    Checked across the WHOLE shipped registry rather than DeepSeek alone: the
    field is generic, and a typo anywhere would otherwise price at the base rate
    forever without a symptom.
    """
    checked = 0
    for hosting, rows in _STATIC_MODEL_MAPS.items():
        for model_id, info in rows.items():
            if info.time_of_use is None:
                continue
            checked += 1
            assert tariff.get_tariff(info.time_of_use) is not None, f"{hosting}/{model_id}"
    assert checked >= 2, "the tariffed rows went missing"


def test_the_two_published_rows_share_one_schedule_and_its_aliases_inherit_it() -> None:
    assert deepseek_models["deepseek-flash"].time_of_use == DEEPSEEK_TOU
    assert deepseek_models["deepseek-v4-pro"].time_of_use == DEEPSEEK_TOU
    # The aliases are `deepseek-flash` copies, so they inherit it by
    # construction — and the live page's footnote bills them at the Flash price,
    # which is why they must not drift apart from it.
    for alias in ("deepseek-v4-flash", "deepseek-v4-flash-vision-exp"):
        assert deepseek_models[alias].time_of_use == DEEPSEEK_TOU, alias
        assert deepseek_models[alias].input_price == deepseek_models["deepseek-flash"].input_price


# ---------------------------------------------------------------------------
# Kimi K3.2 Flash (coding-plan OAuth route)
# ---------------------------------------------------------------------------
#
# Kimi Code's /coding/v1/models listing quotes NO ``pricing`` block, so without
# a priced registry row ``turn_cost("kimi/k3.2-flash", usage)`` was ``None`` and
# the status band rendered ``$–``. Published list rates (read 2026-12-24):
# https://www.kimi.ai/resources/kimi-k3-2-flash-pricing


def _kimi_k32_listing_row() -> DiscoveredModel:
    """A row shaped like Kimi Code's live price-less ``/coding/v1/models`` entry."""
    return DiscoveredModel(
        id="k3.2-flash",
        name="K3.2 Flash",
        context_window=1_048_576,
        input_price=0,
        output_price=0,
        supports_images=True,
        reasoning=True,
        reasoning_efforts=("low", "high", "max"),
    )


def test_kimi_k32_flash_prices_uncached_and_cached_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``turn_cost`` and ``stamp_record_estimate`` price ``kimi/k3.2-flash``.

    Kimi speaks an OpenAI-shaped wire: ``cache_read_tokens`` and
    ``cache_write_tokens`` are a SUBSET of ``input_tokens``
    (``_cache_tokens_are_inside_input("kimi")`` is True), so ``cost_for_usage``
    bills ``input - read - written`` at the fresh-input rate plus the two cache
    buckets at their own rates.
    """
    from local_operator.model.costs import stamp_record_estimate, turn_cost

    # Hermetic: stub the background refresh a cold paint-memo miss schedules and
    # never let any catalogue leg touch the network.
    monkeypatch.setattr(
        "local_operator.model.configure.refresh_model_info_background", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        "local_operator.model.discovery.available_models",
        lambda *a, **kw: ([_kimi_k32_listing_row()], "ok"),
    )
    monkeypatch.setattr("local_operator.model.prices.price_catalogue_row", lambda *a, **kw: None)
    invalidate_model_info_cache()
    try:
        # Uncached: 1M input * $0.30/MTok + 1M output * $1.20/MTok = $1.50.
        uncached = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
        cold_cost = turn_cost("kimi/k3.2-flash", uncached)
        assert cold_cost is not None and cold_cost > 0
        assert cold_cost == pytest.approx(1.50)

        # Warm the paint memo through the live-resolution path (stubbed listing).
        resolved = resolve_model_info("kimi", "k3.2-flash")
        assert resolved.input_price == pytest.approx(0.30)
        assert resolved.output_price == pytest.approx(1.20)
        assert turn_cost("kimi/k3.2-flash", uncached) == pytest.approx(1.50)

        # Cached: 1M total prompt tokens of which 500k cache-read and 100k
        # cache-write -> plain input = 1,000,000 - 500,000 - 100,000 = 400,000.
        # (400,000 * $0.30 + 500,000 * $0.006 + 100,000 * $0.30 + 200,000 * $1.20) / 1e6
        # = ($0.12 + $0.003 + $0.03 + $0.24) = $0.393.
        cached = Usage(
            input_tokens=1_000_000,
            output_tokens=200_000,
            cache_read_tokens=500_000,
            cache_write_tokens=100_000,
        )
        cached_cost = turn_cost("kimi/k3.2-flash", cached)
        assert cached_cost is not None and cached_cost > 0
        assert cached_cost == pytest.approx(0.393)

        # A realistic turn (~12k in, 1.5k cached read, 800 out) yields a positive
        # sub-cent estimate and gets stamped onto the durable usage record while
        # ``usd_cost`` stays None (no provider receipt).
        realistic = Usage(
            input_tokens=12_000,
            output_tokens=800,
            cache_read_tokens=1_500,
        )
        realistic_cost = turn_cost("kimi/k3.2-flash", realistic)
        assert realistic_cost is not None and 0 < realistic_cost < 0.01
        stamped = stamp_record_estimate(realistic, "kimi", "k3.2-flash")
        assert stamped.estimated_usd_cost == pytest.approx(realistic_cost)
        assert stamped.usd_cost is None
    finally:
        invalidate_model_info_cache()


def test_kimi_k32_flash_registry_prices_survive_priceless_listing() -> None:
    """A 0/0 listing row fills limits and capabilities without wiping list prices."""
    from local_operator.model.configure import info_from_discovered_model

    row = _kimi_k32_listing_row()
    assert row.input_price == 0 and row.output_price == 0
    merged = info_from_discovered_model(
        "kimi", "k3.2-flash", row, get_model_info("kimi", "k3.2-flash")
    )
    assert merged.input_price == pytest.approx(0.30)
    assert merged.output_price == pytest.approx(1.20)
    assert merged.cache_reads_price == pytest.approx(0.006)
    assert merged.cache_writes_price == pytest.approx(0.30)
    assert merged.context_window == 1_048_576
    assert merged.max_tokens == 131_072
    assert merged.supports_images is True


# ---------------------------------------------------------------------------
# Kimi K3.1 Pro (coding-plan OAuth route)
# ---------------------------------------------------------------------------
#
# Same gap as K3.2 Flash above, caught by Guard's ``unpriced_sessions`` on a
# ``kimi/k3.1-pro`` subscription trace: Kimi Code's /coding/v1/models listing
# quotes NO ``pricing`` block, and the OAuth registry row carried no list
# rates, so ``turn_cost("kimi/k3.1-pro", usage)`` was ``None``. Published list
# rates (read 2027-01-02; same rates as ``kimi-k3.1-pro``):
# https://www.kimi.ai/resources/kimi-k3-1-pro-pricing


def _kimi_k31_pro_listing_row() -> DiscoveredModel:
    """A row shaped like Kimi Code's live price-less ``/coding/v1/models`` entry."""
    return DiscoveredModel(
        id="k3.1-pro",
        name="K3.1 Pro",
        context_window=1_048_576,
        input_price=0,
        output_price=0,
        supports_images=True,
        reasoning=True,
        reasoning_efforts=("low", "high", "max"),
    )


def test_kimi_k31_pro_prices_uncached_and_cached_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``turn_cost`` and ``stamp_record_estimate`` price ``kimi/k3.1-pro``.

    The OAuth row carries the same Moonshot list rates as its API-key twin
    ``kimi-k3.1-pro`` ($2.00 in / $10.00 out / $0.20 cache read / $2.00 cache
    write per MTok). On this OpenAI-shaped wire ``cache_read_tokens`` and
    ``cache_write_tokens`` are a SUBSET of ``input_tokens``, so
    ``cost_for_usage`` bills ``input - read - written`` at the fresh-input rate
    plus the two cache buckets at their own rates.
    """
    from local_operator.model.costs import stamp_record_estimate, turn_cost

    # Hermetic: stub the background refresh a cold paint-memo miss schedules and
    # never let any catalogue leg touch the network.
    monkeypatch.setattr(
        "local_operator.model.configure.refresh_model_info_background", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        "local_operator.model.discovery.available_models",
        lambda *a, **kw: ([_kimi_k31_pro_listing_row()], "ok"),
    )
    monkeypatch.setattr("local_operator.model.prices.price_catalogue_row", lambda *a, **kw: None)
    invalidate_model_info_cache()
    try:
        # Uncached: 1M input * $2.00/MTok + 1M output * $10.00/MTok = $12.00.
        uncached = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
        cold_cost = turn_cost("kimi/k3.1-pro", uncached)
        assert cold_cost is not None and cold_cost > 0
        assert cold_cost == pytest.approx(12.00)

        # Warm the paint memo through the live-resolution path (stubbed listing).
        resolved = resolve_model_info("kimi", "k3.1-pro")
        assert resolved.input_price == pytest.approx(2.00)
        assert resolved.output_price == pytest.approx(10.00)
        assert resolved.cache_reads_price == pytest.approx(0.20)
        assert resolved.cache_writes_price == pytest.approx(2.00)
        assert turn_cost("kimi/k3.1-pro", uncached) == pytest.approx(12.00)

        # Cached: 1M total prompt tokens of which 500k cache-read and 100k
        # cache-write -> plain input = 1,000,000 - 500,000 - 100,000 = 400,000.
        # (400,000 * $2.00 + 500,000 * $0.20 + 100,000 * $2.00
        #  + 200,000 * $10.00) / 1e6 = $0.80 + $0.10 + $0.20 + $2.00 = $3.10.
        cached = Usage(
            input_tokens=1_000_000,
            output_tokens=200_000,
            cache_read_tokens=500_000,
            cache_write_tokens=100_000,
        )
        cached_cost = turn_cost("kimi/k3.1-pro", cached)
        assert cached_cost is not None and cached_cost > 0
        assert cached_cost == pytest.approx(3.10)

        # A realistic subscription turn (12k in incl. 1.5k cached read, 800 out):
        # (10,500 * $2.00 + 1,500 * $0.20 + 800 * $10.00) / 1e6
        # = $0.021 + $0.0003 + $0.008 = $0.0293.
        realistic = Usage(
            input_tokens=12_000,
            output_tokens=800,
            cache_read_tokens=1_500,
        )
        realistic_cost = turn_cost("kimi/k3.1-pro", realistic)
        assert realistic_cost == pytest.approx(0.0293)
        stamped = stamp_record_estimate(realistic, "kimi", "k3.1-pro")
        assert stamped.estimated_usd_cost == pytest.approx(realistic_cost)
        assert stamped.usd_cost is None

        # A provider receipt stays authoritative and is never overwritten.
        receipt = Usage(input_tokens=12_000, output_tokens=800, usd_cost=0.42)
        assert turn_cost("kimi/k3.1-pro", receipt) == pytest.approx(0.42)
        receipt_stamped = stamp_record_estimate(receipt, "kimi", "k3.1-pro")
        assert receipt_stamped.usd_cost == pytest.approx(0.42)
        assert receipt_stamped.estimated_usd_cost is None
    finally:
        invalidate_model_info_cache()


def test_kimi_k31_pro_registry_prices_survive_priceless_listing() -> None:
    """A 0/0 listing row fills limits and capabilities without wiping list prices."""
    from local_operator.model.configure import info_from_discovered_model

    row = _kimi_k31_pro_listing_row()
    assert row.input_price == 0 and row.output_price == 0
    merged = info_from_discovered_model("kimi", "k3.1-pro", row, get_model_info("kimi", "k3.1-pro"))
    assert merged.input_price == pytest.approx(2.00)
    assert merged.output_price == pytest.approx(10.00)
    assert merged.cache_reads_price == pytest.approx(0.20)
    assert merged.cache_writes_price == pytest.approx(2.00)
    assert merged.context_window == 1_048_576
    assert merged.max_tokens == 131_072
    assert merged.supports_images is True
