"""Deterministic ``guide://places`` recommendation for location-dependent turns.

One inline rule, zero always-on prompt cost: it is rendered only when the user
message is about somewhere (``looks_location_relevant``) AND the session holds
the deferred ``places`` tool (Radient signed in). Regression for the BMW
session: a saved home-address memory existed, the model asked the user for a
country instead of recalling it, priced the repair, and saved nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from local_operator.compaction.tokens import count_text_tokens
from local_operator.location_intent import looks_location_relevant
from local_operator.session_factory import (
    _KnowledgeHooks,
    _places_recommendation,
    _select_knowledge_block,
)

BMW_COST_QUERIES = (
    "Occasionally in my car there's a sulfurous/fart smelling odour ... how expensive is "
    "the repair likely to be? No engine light or anything BMW 2018 440i xDrive",
    "What's the cost to fix an exhaust leak, plus routine maintenance like fluids and oil "
    "change (last oil change about a year ago)",
    "Are you assuming based on my location for these prices?",
)


def _hooks(tool_names: frozenset[str] | None) -> _KnowledgeHooks:
    return _KnowledgeHooks(tool_names=tool_names)


@pytest.mark.parametrize(
    "query",
    [
        *BMW_COST_QUERIES,
        "coffee near me",
        "restaurants nearby",
        "what's good around here",
        "any pizza close to me",
        "where is the closest pharmacy",
        "nearest gas station",
        "how far is the airport",
        "distance from home to the office",
        "directions to Union Station",
        "route to the airport",
        "how do I get to the ROM",
        "drive time to Hamilton",
        "travel time to Montreal",
        "what's the eta",
        "where can I find a good plumber",
        "where to find parking",
        "in my area who fixes bikes",
        "in my neighbourhood",
        "local restaurants",
        "local plumber prices",
        "how much is a plumber",
        "cheapest dentist in town",
        "quote for an electrician",
        "plumber rates",
        "how much does a mechanic charge",
    ],
)
def test_looks_location_relevant_fires(query: str) -> None:
    assert looks_location_relevant(query) is True, f"missed: {query!r}"


@pytest.mark.parametrize(
    "query",
    [
        "what is the cost of a GPU token",
        "how far along is PR 123",
        "fix this unit test",
        "what's the weather",
        "run the local tests",
        "local development setup",
        "add a route handler to the API",
        "what's the rate limit on the API",
        "update the location parser code",
        "how much does the GPU cost",
        "what is the distance between two embeddings",
    ],
)
def test_looks_location_relevant_stays_quiet(query: str) -> None:
    assert looks_location_relevant(query) is False, f"false positive: {query!r}"


@pytest.mark.parametrize("query", BMW_COST_QUERIES)
def test_places_recommendation_fires_for_bmw_messages_when_places_held(
    query: str,
) -> None:
    hooks = _hooks(frozenset({"bash", "read", "places"}))
    cand = _places_recommendation(query, hooks)
    assert cand is not None, f"expected trigger for: {query!r}"
    assert cand.kind == "guide"
    assert cand.name == "places"
    assert cand.resource_url == "guide://places"
    # The inline rule carries all three moves, and stays a one-liner budget.
    assert "global memory" in cand.description
    assert "near='me'" in cand.description
    assert "coarse area" in cand.description.lower()
    assert len(cand.description) <= 140
    assert count_text_tokens(cand.description) <= 32


def test_places_recommendation_fails_closed_without_places_tool() -> None:
    query = "how expensive is the repair likely to be?"
    # Signed out / child / confined sessions never hold the tool.
    assert _places_recommendation(query, _hooks(frozenset({"bash", "read"}))) is None
    # No inventory supplied (bare unit-test hooks) fails closed like
    # ``_guide_recommendation_eligible`` does for guide://places.
    assert _places_recommendation(query, _hooks(None)) is None
    # Held tool, non-location question: quiet.
    held = _hooks(frozenset({"bash", "read", "places"}))
    assert _places_recommendation("fix this unit test", held) is None
    assert _places_recommendation("what is the cost of a GPU token", held) is None


@pytest.mark.asyncio
async def test_select_knowledge_block_renders_the_inline_places_rule() -> None:
    hooks = _hooks(frozenset({"bash", "read", "places"}))
    block = await _select_knowledge_block(
        hooks,
        "What's the cost to fix an exhaust leak, plus routine maintenance?",
        task_id="t-places-1",
    )
    assert "guide://places" in block
    lines = [line for line in block.splitlines() if "guide://places" in line]
    assert lines == [
        "- guide://places — Location-dependent: check saved location in global memory "
        "first; else places near='me' (consent), then save coarse area to global memory."
    ]


@pytest.mark.asyncio
async def test_select_knowledge_block_places_stays_quiet_when_signed_out_or_off_topic() -> None:
    off_topic = await _select_knowledge_block(
        _hooks(frozenset({"bash", "read", "places"})),
        "fix this unit test",
        task_id="t-places-2",
    )
    assert "guide://places" not in off_topic

    signed_out = await _select_knowledge_block(
        _hooks(frozenset({"bash", "read"})),
        "cheapest plumber near me",
        task_id="t-places-3",
    )
    assert "guide://places" not in signed_out

    no_inventory = await _select_knowledge_block(
        _hooks(None),
        "cheapest plumber near me",
        task_id="t-places-4",
    )
    assert "guide://places" not in no_inventory


@dataclass
class _Recommendation:
    resources: tuple[Any, ...] = ()
    skipped: str | None = None


class _Classifier:
    """Minimal seam double: ``recommend_resources`` only."""

    def __init__(self, recommendation: _Recommendation) -> None:
        self.recommendation = recommendation

    async def recommend_resources(self, request: Any) -> _Recommendation:
        return self.recommendation


@dataclass
class _Candidate:
    kind: str
    name: str
    description: str
    resource_url: str


@pytest.mark.asyncio
async def test_classifier_places_answer_is_deduped_against_the_deterministic_line() -> None:
    """The deterministic rule renders first and fills ``carried``; a vendor
    answer naming the same guide://places must not spend a second line."""
    # Liveness control: a vendor answer for a DIFFERENT resource does render,
    # so the one-place line below is dedupe, not a dead classifier path.
    control = _hooks(frozenset({"bash", "read", "places"}))
    control.classifier = _Classifier(
        _Recommendation(resources=(_Candidate("guide", "memory", "vendor copy", "guide://memory"),))
    )
    control.classification_wait_s = 5.0
    control_block = await _select_knowledge_block(
        control, "how much is a plumber near me?", task_id="t-places-dedupe-control"
    )
    assert "- guide://memory" in control_block

    hooks = _hooks(frozenset({"bash", "read", "places"}))
    hooks.classifier = _Classifier(
        _Recommendation(resources=(_Candidate("guide", "places", "vendor copy", "guide://places"),))
    )
    hooks.classification_wait_s = 5.0
    block = await _select_knowledge_block(
        hooks, "how much is a plumber near me?", task_id="t-places-dedupe"
    )
    assert block.count("guide://places") == 1
    assert "Location-dependent:" in block
    assert "vendor copy" not in block


@pytest.mark.asyncio
async def test_places_never_displaces_higher_priority_deterministic_under_cap() -> None:
    """It is appended last among deterministic triggers: with a one-slot cap a
    co-firing memory-save recommendation wins the slot."""
    hooks = _hooks(frozenset({"bash", "read", "places"}))
    hooks.classification_max_recommendations = 1
    block = await _select_knowledge_block(
        hooks, "Remember my location is Toronto", task_id="t-places-cap"
    )
    assert "guide://memory" in block
    assert "guide://places" not in block

    hooks.classification_max_recommendations = 3
    both = await _select_knowledge_block(
        hooks, "Remember my location is Toronto", task_id="t-places-cap-2"
    )
    assert "guide://memory" in both
    assert "guide://places" in both
    # Memory keeps its earlier position when both fit.
    assert both.index("guide://memory") < both.index("guide://places")
