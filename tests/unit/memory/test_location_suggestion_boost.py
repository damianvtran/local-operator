"""Location-dependent queries surface a saved global location memory.

The BMW session's suggestion block carried unrelated cost memories while a
saved home-address fact sat in global memory. The message's own 14+ words can
never admit a short saved-location fact under the suggestion admission rule
(term coverage >= 0.4), so ``memory_capture._session_tail`` runs a small
location probe beside the real query and leads with its hits — inside the same
180-token ``suggestion_block`` budget and the same recall accounting.
"""

from __future__ import annotations

import pytest

import local_operator.memory_capture as capture
from local_operator.compaction.tokens import count_text_tokens
from local_operator.harness.types import ModelSpec, StreamEndEvent, StreamTextDelta
from local_operator.memory import (
    SUGGESTION_TOKENS,
    MemoryIdentity,
    MemoryStore,
    suggest_line,
    suggestion_block,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

HOME_TITLE = (
    "Damian lives at 30 Nelson St, Toronto, ON and prefers flying out of "
    "Billy Bishop Toronto City Airport"
)
HOME_BODY = (
    "Damian lives at 30 Nelson St, Toronto, ON and prefers flying out of "
    "Billy Bishop Toronto City Airport (YTZ) when possible."
)
BMW_COST_QUERY = (
    "What's the cost to fix an exhaust leak, plus routine maintenance like fluids "
    "and oil change (last oil change about a year ago)"
)
BMW_LONG_QUERY = (
    "Occasionally in my car there's a sulfurous/fart smelling odour ... how "
    "expensive is the repair likely to be? No engine light or anything BMW 2018 "
    "440i xDrive"
)
BMW_FOLLOWUP = "Are you assuming based on my location for these prices?"


def _stream(request, signal):
    async def events():
        yield StreamTextDelta(delta="ok")
        yield StreamEndEvent(stop_reason="stop")

    return events()


def _fixture(tmp_path) -> tuple[Session, MemoryStore]:
    root = tmp_path / "config"
    root.mkdir()
    (root / "config.yml").write_text(
        '{"values":{"memory":{"enabled":true,"capture":false,"suggest":true}}}'
    )
    transcript = Transcript(root / "sessions" / "loc-suggest")
    session = Session(
        model=ModelSpec(provider="test", model_id="d", context_window=100000),
        stream_fn=_stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: ["stable"],
        session_id="loc-suggest",
    )
    session._config_dir = root
    store = MemoryStore(root, MemoryIdentity("loc-suggest", "", "main"), transcript.directory)
    return session, store


def _seed_home(store: MemoryStore) -> str:
    returned = store.put("global", {"title": HOME_TITLE, "body": HOME_BODY})
    home_id = str(returned["id"])
    assert home_id
    return home_id


def _seed_noise(store: MemoryStore) -> None:
    store.put(
        "global", {"title": "Damian prefers concise answers", "body": "Lead with the answer."}
    )
    store.put(
        "global", {"title": "Allergy: penicillin", "body": "Damian is allergic to penicillin."}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("query", [BMW_LONG_QUERY, BMW_COST_QUERY, BMW_FOLLOWUP])
async def test_bmw_location_queries_surface_the_saved_location_memory_within_budget(
    tmp_path, query: str
) -> None:
    session, store = _fixture(tmp_path)
    home_id = _seed_home(store)
    _seed_noise(store)
    try:
        # Precondition / measurement: the message's own terms admit NOTHING for
        # this saved fact under the plain suggestion search (coverage gate).
        plain = store.search(query, tokens=SUGGESTION_TOKENS, limit=3, suggest=True)
        assert home_id not in {str(item["id"]) for item in plain}

        await session.prompt(query)
        tail = await capture.session_tail(session)
        assert f"memory://global/{home_id}" in tail, tail
        assert "<memory_suggestions>" in tail
        # Same 180-token wire budget: the whole tail (no compaction hint here)
        # is the suggestion block and stays inside it.
        assert count_text_tokens(tail) <= SUGGESTION_TOKENS
        assert count_text_tokens(suggestion_block("")) <= SUGGESTION_TOKENS
        # Unchanged renderer: every line is a suggest_line of a search item.
        for line in (
            tail.split("<memory_suggestions>\n", 1)[1]
            .split("</memory_suggestions>", 1)[0]
            .splitlines()
        ):
            if line.startswith("- memory://"):
                assert line.startswith("- memory://global/")
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_non_location_query_keeps_prior_behavior(tmp_path) -> None:
    session, store = _fixture(tmp_path)
    home_id = _seed_home(store)
    store.put(
        "global",
        {
            "title": "Cost of GPU token pricing comparison",
            "body": "GPU token costs across providers.",
        },
    )
    try:
        await session.prompt("what is the cost of a GPU token")
        tail = await capture.session_tail(session)
        # The unrelated cost memory still renders exactly as search admitted it,
        # and the location memory was NOT probed in (non-location query).
        plain = store.search(
            "what is the cost of a GPU token", tokens=SUGGESTION_TOKENS, limit=3, suggest=True
        )
        assert plain, "fixture must admit the cost memory"
        assert tail == suggestion_block("".join(suggest_line(item) for item in plain))
        assert f"memory://global/{home_id}" not in tail

        # A non-location query with no matching memory renders no block at all.
        await session.prompt("fix this unit test")
        quiet = await capture.session_tail(session)
        assert quiet == ""
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_location_query_without_saved_location_memory_is_unchanged(
    tmp_path,
) -> None:
    session, store = _fixture(tmp_path)
    _seed_noise(store)
    try:
        await session.prompt(BMW_COST_QUERY)
        tail = await capture.session_tail(session)
        plain = store.search(BMW_COST_QUERY, tokens=SUGGESTION_TOKENS, limit=3, suggest=True)
        expected = suggestion_block("".join(suggest_line(item) for item in plain)) if plain else ""
        assert tail == expected
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_location_probe_keeps_unrelated_home_memories_out_of_the_block(
    tmp_path,
) -> None:
    """Single-rare-word admission ("home …") must not lead a network digest or
    an insurance policy into a location-dependent suggestion block (round-1
    m2 / security S-1); the saved location fact still leads it."""
    session, store = _fixture(tmp_path)
    home_id = _seed_home(store)
    network = store.put(
        "global",
        {
            "title": "Home network: 192.168.1.1 gateway",
            "body": "Router gateway 192.168.1.1; DNS at 192.168.1.53.",
        },
    )["id"]
    insurance = store.put(
        "global",
        {
            "title": "Home office insurance policy — contents and liability",
            "body": "Policy number #ZZZ-9981 renews in March.",
        },
    )["id"]
    try:
        await session.prompt(BMW_COST_QUERY)
        tail = await capture.session_tail(session)
        assert f"memory://global/{home_id}" in tail, tail
        assert str(network) not in tail
        assert str(insurance) not in tail
        lines = [line for line in tail.splitlines() if line.startswith("- memory://")]
        assert lines and lines[0].startswith(f"- memory://global/{home_id}")
        assert count_text_tokens(tail) <= SUGGESTION_TOKENS
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_probe_noise_alone_never_produces_a_location_block(tmp_path) -> None:
    """Without the content filter these two match the "home location" probe on
    the single rare word "home" — and with no saved location fact the block
    must stay empty."""
    session, store = _fixture(tmp_path)
    store.put(
        "global",
        {
            "title": "Home network: 192.168.1.1 gateway",
            "body": "Router gateway 192.168.1.1; DNS at 192.168.1.53.",
        },
    )
    store.put(
        "global",
        {
            "title": "Home office insurance policy — contents and liability",
            "body": "Policy number #ZZZ-9981 renews in March.",
        },
    )
    try:
        # Precondition: the raw probe really admits this noise.
        raw = store.search(
            "home location", scope="global", tokens=SUGGESTION_TOKENS, limit=3, suggest=True
        )
        assert len(raw) >= 2, [item["title"] for item in raw]
        await session.prompt(BMW_COST_QUERY)
        tail = await capture.session_tail(session)
        assert tail == ""
    finally:
        await session.dispose()
