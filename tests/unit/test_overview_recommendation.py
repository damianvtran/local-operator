"""Unit tests for deterministic ``tool://overview`` recommendation & Aida cadence pointer."""

from __future__ import annotations

import pytest

from local_operator.aida import onboarding, proactive
from local_operator.harness.wake_limits import MAX_WAKE_MESSAGE_CHARS
from local_operator.session_factory import (
    _TOOL_ROSTER_NAMES,
    _KnowledgeHooks,
    _overview_recommendation,
    _select_knowledge_block,
)


@pytest.mark.parametrize(
    "query",
    [
        "give me a status of everything",
        "what's the status of all work?",
        "can you give me a summary of everything going on",
        "overview of in-flight work",
        "roll-up of all active projects",
        "give me a lay of the land",
        "what is the state of things right now",
        "state of play across our work",
        "state of the world",
        "what's going on?",
        "what is in flight?",
        "what's blocked right now?",
        "anything stalled or stuck?",
        "what's pending?",
        "what needs me?",
        "what needs my attention?",
        "what's waiting on me?",
        "anything waiting on me?",
        "what needs us today?",
        "catch me up",
        "where do things stand?",
        "where do we stand?",
        "are all the things done?",
        "are all projects shipped?",
        "did everything get sent out?",
        "status across sessions",
        "give me a cross-session overview",
    ],
)
def test_overview_recommendation_fires_on_broad_status_queries(query: str) -> None:
    hooks = _KnowledgeHooks(tool_names=frozenset({"bash", "read", "overview"}))
    cand = _overview_recommendation(query, hooks)
    assert cand is not None, f"expected trigger for: {query!r}"
    assert cand.kind == "tool"
    assert cand.name == "overview"
    assert cand.resource_url == "tool://overview"
    assert "overview()" in cand.description


@pytest.mark.parametrize(
    "query",
    [
        "git status",
        "run git status and check the diff",
        "HTTP status 404 from the endpoint",
        "the status bar is clipping on narrow terminals",
        "add a status field to the pydantic model",
        "check systemd service status",
        "why did bash return exit status 2",
        "check PR #123 status",
        "what is the status of this file",
        "what's going on in this function",
        "what is blocked in this test",
        "what's going on with this bug?",
        "what is stuck in the queue?",
        "what's blocked on PR #42?",
        "what's pending on MR !17?",
        "what is going on with that issue?",
        "what's stalled on issue #99?",
        "update the status column in SQLite",
        "implement a new feature for user login",
    ],
)
def test_overview_recommendation_stays_quiet_on_technical_status_queries(query: str) -> None:
    hooks = _KnowledgeHooks(tool_names=frozenset({"bash", "read", "overview"}))
    assert _overview_recommendation(query, hooks) is None, f"false positive for: {query!r}"


def test_overview_recommendation_respects_tool_inventory_gate() -> None:
    hooks_without = _KnowledgeHooks(tool_names=frozenset({"bash", "read"}))
    assert _overview_recommendation("what's the lay of the land?", hooks_without) is None

    # None (bare unit tests) remains permissive.
    hooks_none = _KnowledgeHooks(tool_names=None)
    assert _overview_recommendation("what's the lay of the land?", hooks_none) is not None


def test_overview_is_in_tool_roster_names() -> None:
    assert "overview" in _TOOL_ROSTER_NAMES


@pytest.mark.asyncio
async def test_select_knowledge_block_injects_overview_and_skips_peer_queries(
    tmp_path,
) -> None:
    hooks = _KnowledgeHooks(tool_names=frozenset({"bash", "read", "overview"}))
    block = await _select_knowledge_block(
        hooks,
        "give me the lay of the land — what needs my attention?",
        cwd=str(tmp_path),
        task_id="t1",
    )
    assert "tool://overview" in block
    assert "overview()" in block

    # Peer queries must NOT trigger the overview recommendation.
    hooks_peer = _KnowledgeHooks(tool_names=frozenset({"bash", "read", "overview"}))
    peer_block = await _select_knowledge_block(
        hooks_peer,
        "",
        cwd=str(tmp_path),
        task_id="t2",
        peer_query="give me the lay of the land — what needs my attention?",
    )
    assert "tool://overview" not in peer_block


def test_aida_cadence_message_points_to_overview_within_wake_limit() -> None:
    assert "overview()" in proactive.CADENCE_MESSAGE
    assert proactive.QUIET_REPLY in proactive.CADENCE_MESSAGE
    # Even combined with onboarding clauses, stays well below MAX_WAKE_MESSAGE_CHARS.
    worst_case = (
        proactive.CADENCE_MESSAGE
        + "\n\n"
        + getattr(onboarding, "NUDGE_CLAUSE", "")
        + "\n\n"
        + "x" * 300
    )
    assert len(worst_case) < MAX_WAKE_MESSAGE_CHARS
