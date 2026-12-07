"""Team Bridge as the ONE channel for teammate messaging (deterministic trigger).

Why this exists: an agent asked to coordinate with a colleague's chief of staff
sent the same request over Slack DM, Team Bridge and other channels at once —
duplicate, conflicting threads with unverifiable provenance. When the session
can use Team Bridge (signed in to Radient + enrolled in a Team org), a
coordination turn now carries ``guide://team-bridge`` plus a one-line rule.

The gate is drawn from the REAL persisted path (``Store.commit_enrollment`` ->
``bridge_runtime_for_session`` -> ``build_bridge_tool`` -> the session probe),
never from a hand-set flag, and it must never touch the network.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest

from local_operator.compaction.tokens import count_text_tokens
from local_operator.harness.types import ToolContext
from local_operator.session.session import Session
from local_operator.session_factory import (
    _TEAM_BRIDGE_RULE,
    _KnowledgeHooks,
    _select_knowledge_block,
    _team_bridge_recommendation,
    _tool_roster_rows,
)
from local_operator.team_bridge.host import bridge_runtime_for_session
from local_operator.team_bridge.store import OwnerReceipt, OwnerSnapshot, Store
from local_operator.team_bridge.tool import build_bridge_tool

OWNER = OwnerSnapshot(
    credential_id=7,
    account_id="acc_synthetic",
    tenant_id="tnt_synthetic",
    endpoint_id="bep_synthetic",
    canonical_base_url="https://hub.example.invalid/v1",
    enrollment_generation=1,
)
INCIDENT = "Coordinate with Damian's chief of staff on the QA plan and get his approval."


class _Config:
    """The two fields ``TeamBridgeSettings.from_config`` reads."""

    def __init__(self, root: Path, *, enabled: bool = True) -> None:
        self.config_dir = root
        self._values: dict[str, Any] = {"team_bridge": {"enabled": enabled, "session": "s1"}}

    def get_nested_value(self, path: tuple[str, ...], default: Any = None) -> Any:
        node: Any = self._values
        for step in path:
            if not isinstance(node, dict) or step not in node:
                return default
            node = node[step]
        return node


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any HTTP request from the gate or the trigger is a failure, not a slow path."""

    def _refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the Team Bridge recommendation gate made a network call")

    monkeypatch.setattr(httpx.Client, "send", _refuse)
    monkeypatch.setattr(httpx.AsyncClient, "send", _refuse)


def _session_probe(tmp_path: Path, *, enrolled: bool, enabled: bool = True) -> Any:
    """Build the real runtime + tool from persisted state, then the session probe."""
    if enrolled:
        Store(tmp_path).commit_enrollment(
            OWNER, OwnerReceipt("bridge_consent_v1", "ref-1"), cos_session_id="s1"
        )
    runtime = bridge_runtime_for_session(
        config_manager=_Config(tmp_path, enabled=enabled), session_id="s1"
    )
    tool = build_bridge_tool(ToolContext(bridge_runtime=runtime))
    fake = SimpleNamespace(bridge_runtime=runtime, _tools=[tool] if tool else [])
    return runtime, tool, (lambda: Session._team_bridge_available(fake))  # type: ignore[arg-type]


def _hooks(
    probe: Any, *, guide: bool = True, include_resources_catalog: bool = True
) -> _KnowledgeHooks:
    """Hooks as a session build leaves them: the probe PLUS the catalogue.

    The recommendation keys on both, because the guide it names has a
    ``requires:`` gate — a session with the bridge runtime but no ``team-bridge``
    in ``guides_by_name`` cannot open the guide, so recommending it is a dead end.
    """
    hooks = _KnowledgeHooks(include_resources_catalog=include_resources_catalog)
    hooks.team_bridge_available = probe
    if guide:
        as_guide = SimpleNamespace(name="team-bridge")
        hooks.guides_by_name = {"team-bridge": as_guide}  # type: ignore[dict-item]
    return hooks


def test_signed_in_on_a_team_recommends_the_guide_with_the_rule(tmp_path: Path) -> None:
    runtime, tool, probe = _session_probe(tmp_path, enrolled=True)
    assert runtime is not None and tool is not None and runtime.admission == "pending"
    hit = _team_bridge_recommendation(INCIDENT, _hooks(probe))
    assert hit is not None
    assert hit.resource_url == "guide://team-bridge"
    assert "ONE channel" in hit.description and "no Slack/email/send fan-out" in hit.description


def test_signed_in_but_not_on_a_team_does_not_recommend(tmp_path: Path) -> None:
    # Radient credential may exist, but no Team-org enrollment was committed.
    runtime, tool, probe = _session_probe(tmp_path, enrolled=False)
    assert runtime is None and tool is None
    assert _team_bridge_recommendation(INCIDENT, _hooks(probe)) is None


def test_bridge_disabled_does_not_recommend(tmp_path: Path) -> None:
    _runtime, _tool, probe = _session_probe(tmp_path, enrolled=True, enabled=False)
    assert _team_bridge_recommendation(INCIDENT, _hooks(probe)) is None


@pytest.mark.parametrize("state", ["signin", "disabled", "paused"])
def test_a_known_negative_admission_does_not_recommend(tmp_path: Path, state: str) -> None:
    runtime, _tool, probe = _session_probe(tmp_path, enrolled=True)
    runtime.admission = state
    assert _team_bridge_recommendation(INCIDENT, _hooks(probe)) is None
    runtime.admission = "admitted"
    assert _team_bridge_recommendation(INCIDENT, _hooks(probe)) is not None


def test_a_guide_missing_from_the_catalogue_is_never_recommended(tmp_path: Path) -> None:
    """QA round 1, Q1: the trigger must not outlive the guide it names.

    ``team_bridge_available`` answers over the bridge RUNTIME and can stay true
    while ``guides_by_name`` — built from the post-``requires:`` catalogue — has
    dropped ``team-bridge`` (a lapsed or absent ``hub/org_catalogue.json`` cache is
    the reproduction). Rendering ``guide://team-bridge`` then hands the model a
    resolver answer of ``Unknown guide: team-bridge``, so the recommendation is
    itself the defect. Both answers must come from one question.
    """
    _runtime, _tool, probe = _session_probe(tmp_path, enrolled=True)
    # The runtime really does say yes on its own...
    assert _team_bridge_recommendation(INCIDENT, _hooks(probe)) is not None
    # ...and it must still be silent once the gated guide is not in the catalogue.
    assert _team_bridge_recommendation(INCIDENT, _hooks(probe, guide=False)) is None


def test_unknown_membership_is_silent_and_offline() -> None:
    # No probe attached (not signed in / hooks built before the session) and a
    # probe that raises: both fail closed; the autouse fixture proves no fetch.
    assert _team_bridge_recommendation(INCIDENT, _KnowledgeHooks()) is None
    assert _team_bridge_recommendation(INCIDENT, _hooks(None)) is None

    def _boom() -> bool:
        raise RuntimeError("store unreadable")

    assert _team_bridge_recommendation(INCIDENT, _hooks(_boom)) is None


@pytest.mark.parametrize(
    "query",
    [
        INCIDENT,
        "ask Ben to review the rollout doc",
        "ping Aida's agent about the launch",
        "follow up with my manager about the budget approval",
        "message the teammate who owns QA coordination",
        "DM Sarah the meeting notes",
        # Review round 1, R4: a technical word in the TOPIC, not the target.
        "message Sarah about the implementation plan",
        "Ask Ben's agent about the endpoint rollout",
        # R4: the added verbs, with the person as the object.
        "email Priya that the deck is ready",
        "slack Marco about the demo",
        "send Sarah the slides",
        "send my manager the deck",
        "let Ben know the build is out",
        "let my manager know I'm late",
        # The coordination arm: phrasing that names NO person. The shared-QA
        # window is where the duplicate-thread incident actually happened, and it
        # matched neither person arm.
        "Coordinate the shared QA window with the QA team",
        "Post the shared-QA update in the QA room",
        "QA coordination is at 3pm today",
        "ask the team which review slot works",
        "sync with the team on the QA rotation",
        # The incident's own wording: "the bridge room" is what the Slack thread
        # the rule came from actually called it.
        "post the update in the bridge room",
        "share it with the bridge room",
    ],
)
def test_coordination_intent_fires(query: str) -> None:
    assert _team_bridge_recommendation(query, _hooks(lambda: True)) is not None, query


@pytest.mark.parametrize(
    "query",
    [
        "send a message to the queue",
        "ask the API for the user list",
        "notify via webhook code when the build fails",
        "tell me about the chief of staff role",
        "Ask Claude to summarise this file",
        "implement a function that pings teammates on failure",
        "fix the message broker retry for agent tasks",
        "what does the bridge module do?",
        # Review round 1, R3: capitalised non-names after the verb.
        "Tell What the config does",
        "ask How to configure it",
        "Ask Please summarise the logs",
        "ask Docker to restart the container",
        "Ping Kubernetes about the pod",
        "Notify Monday about the release",
        "tell Pergamon about the outage",
        # R4: the veto still holds inside the verb's own window, and the general
        # verbs need the person as their direct object.
        "write code to notify my manager via webhook",
        "send the logs to the endpoint",
        "send the teammates list to the API",
        "let it know",
        "Let teammates decide",
        # The coordination arm stays NOUN-SHAPED: ordinary work keeps its verbs
        # and its technical objects and must never carry the rule.
        "coordinate the deploy",
        "sync the branch with origin",
        "QA the build before you ship",
        "share the test results in the channel",
        "set up the team channel integration",
        # Round 1 remediation: the noun arm's object is the TAIL of the sentence,
        # so these read as coordination while the only technical word sits after
        # the phrase. Each one fired before the tail scan existed.
        "coordinate the deploy in the team channel",
        "sync with the team on the API",
        "fix the QA coordination script",
        "the QA coordination module has a bug",
        # ...and the bridge room obeys the same lead+tail scan.
        "fix the bridge room config script",
    ],
)
def test_technical_and_self_addressed_turns_stay_quiet(query: str) -> None:
    assert _team_bridge_recommendation(query, _hooks(lambda: True)) is None, query


def test_the_rule_line_stays_inside_its_token_budget() -> None:
    # Harness-owned prompt text paid on every matching turn: one short line.
    assert "\n" not in _TEAM_BRIDGE_RULE
    assert len(_TEAM_BRIDGE_RULE) <= 160
    assert count_text_tokens(_TEAM_BRIDGE_RULE) <= 30


@pytest.mark.asyncio
async def test_the_line_reaches_the_rendered_block_once_and_freezes(tmp_path: Path) -> None:
    _runtime, _tool, probe = _session_probe(tmp_path, enrolled=True)
    hooks = _hooks(probe)
    block = await _select_knowledge_block(hooks, INCIDENT, task_id="t1")
    assert "<resource_recommendations>" in block
    assert block.count("guide://team-bridge") == 1
    assert f"- guide://team-bridge — {_TEAM_BRIDGE_RULE}" in block
    # Same task: the frozen block is reused verbatim, no second line.
    assert await _select_knowledge_block(hooks, INCIDENT, task_id="t1") == block


@pytest.mark.asyncio
async def test_unrelated_turn_renders_nothing_even_when_available(tmp_path: Path) -> None:
    _runtime, _tool, probe = _session_probe(tmp_path, enrolled=True)
    block = await _select_knowledge_block(_hooks(probe), "summarise this CSV", task_id="t2")
    assert "guide://team-bridge" not in block


def test_the_bridge_tool_joins_the_classifier_roster_only_when_held(tmp_path: Path) -> None:
    _runtime, tool, _probe = _session_probe(tmp_path, enrolled=True)
    rows = {row.name: row for row in _tool_roster_rows([tool])}
    assert rows["bridge"].resource_url == "tool://bridge"
    assert "bridge" not in {row.name for row in _tool_roster_rows([])}


async def _boot_and_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, enrolled: bool
) -> tuple[Any, str]:
    """Real ``create_session`` on an isolated config dir, then the incident turn's block."""
    import argparse

    from local_operator import settings_io
    from local_operator.agents import AgentRegistry
    from local_operator.config import ConfigManager
    from local_operator.session_factory import create_session

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("LOP_RUNTIME_ADOPT_SESSION", raising=False)
    monkeypatch.delenv("LOP_RUNTIME_DEFER_MATERIALISE", raising=False)
    config_dir = tmp_path / ".local-operator"
    config_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    config = ConfigManager(config_dir)
    if enrolled:
        settings_io.write_setting(config, settings_io.BY_KEY["team_bridge.enabled"], True)
        Store(config_dir).commit_enrollment(
            OWNER, OwnerReceipt("bridge_consent_v1", "ref-1"), cos_session_id="s1"
        )
    args = argparse.Namespace(
        hosting="test", model="test", agent_name=None, agent_id=None, yolo=True, train=False
    )
    session = cast(Session, await create_session(args, config, AgentRegistry(config_dir)))
    hooks = session._knowledge_hooks
    assert hooks is not None
    return session, await _select_knowledge_block(hooks, INCIDENT, task_id="real")


def _on_a_radient_team(monkeypatch: pytest.MonkeyPatch, *, member: bool) -> None:
    """Make the ``requires: radient-team`` predicate answer ``member``.

    Team membership is what keeps the gated guide in the catalogue, and the
    recommendation now keys on the catalogue rather than on the runtime probe
    alone — so a real-boot test has to say which side of the gate the session is
    on. Patched through the lazy import ``guides.discovery`` itself performs, so
    the production code path is the one under test.
    """
    from local_operator.hub_org import eligibility

    monkeypatch.setattr(eligibility, "is_eligible", lambda _root: member)


@pytest.mark.asyncio
async def test_a_real_factory_session_attaches_the_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The REAL boot path: enrolled config dir -> create_session -> hooks -> block.

    Guards the attach point (``Session._refresh_tool_roster``): a probe only the
    fake above exercises would be a feature no live session ever turns on. The
    GATED rule line itself is asserted, not merely a guide listing: the lexical
    guide index is ungated, and when it listed the guide the advisory copy was
    deduped away (review round 1, R1/Q2) — so the guide's frontmatter stays
    receiver-shaped and the incident turn must reach THIS line.

    Membership is part of the precondition, not a detail: the guide carries
    ``requires: radient-team``, and a session that cannot open the guide must not
    be told to read it (QA round 1, Q1). Enrolled + on a team is the state a real
    chief of staff is in.
    """
    _on_a_radient_team(monkeypatch, member=True)
    session, block = await _boot_and_render(tmp_path, monkeypatch, enrolled=True)
    try:
        assert session.bridge_runtime is not None
        assert "bridge" in {row.name for row in session._knowledge_hooks.tool_roster}
        assert "team-bridge" in session._knowledge_hooks.guides_by_name
        assert block.count(f"- guide://team-bridge — {_TEAM_BRIDGE_RULE}") == 1, block
        assert "- team-bridge:" not in block, "the ungated listing must not carry it"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_real_session_with_the_runtime_but_no_gated_guide_is_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q1 through the REAL boot path: the trigger must not outlive the guide.

    Enrolled (so ``bridge_runtime`` and therefore the probe exist) but NOT on a
    team, which is what an expired ``hub/org_catalogue.json`` cache looks like:
    ``guides_by_name`` has no ``team-bridge`` entry, so rendering the rule line
    would hand the model a resolver answer of ``Unknown guide: team-bridge``.
    Silence is the fix; advertising a guide that cannot open is the defect.
    """
    _on_a_radient_team(monkeypatch, member=False)
    session, block = await _boot_and_render(tmp_path, monkeypatch, enrolled=True)
    try:
        assert session.bridge_runtime is not None, "the runtime half must be live"
        assert "team-bridge" not in session._knowledge_hooks.guides_by_name
        assert "guide://team-bridge" not in block, block
        assert _TEAM_BRIDGE_RULE not in block, block
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_real_unenrolled_session_gets_no_team_bridge_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control for the boot above: not on a team -> nothing at all."""
    session, block = await _boot_and_render(tmp_path, monkeypatch, enrolled=False)
    try:
        assert session.bridge_runtime is None
        assert "team-bridge" not in block, block
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_ungated_guide_index_does_not_route_the_incident_turn(tmp_path: Path) -> None:
    """The lexical guide index has no sign-in/team gate, so it must stay quiet here.

    Review round 1 (R1/Q1/Q2): a coordination-shaped frontmatter description
    made the index list ``team-bridge`` for users who are NOT on a team, and on
    an enrolled session that listing deduped the gated rule line away. The
    gated deterministic line is the one delivery path for this rule; the
    guide's description stays receiver-shaped.
    """
    from local_operator.guides import discover_guides
    from local_operator.skills.embeddings import LocalEmbedder
    from local_operator.skills.index import SkillIndex

    index = SkillIndex(cast(Any, discover_guides()), LocalEmbedder(), cache_dir=tmp_path / "cache")
    await index.build()
    for query in (INCIDENT, "Coordinate with Damian's chief of staff on the QA plan"):
        assert "team-bridge" not in {guide.name for guide in await index.select(query)}, query


@pytest.mark.asyncio
async def test_the_prompt_clause_and_the_bridge_guide_are_one_unit(tmp_path: Path) -> None:
    """QA round 2, Q2: the clause must not name a guide this session does not have.

    ``has_bridge`` was derived from tool MEMBERSHIP alone, while the guide it
    names carries ``requires: radient-team`` and is gated on the cached,
    fail-closed ``hub/org_catalogue.json``. A session holding the tool with an
    absent, expired or other-base cache therefore rendered ``guide://team-bridge``
    on every turn while reading it answered ``Unknown guide: team-bridge`` — the
    same dead end the recommendation trigger was fixed for above, one surface
    over. The clause and the guide are ONE unit, so the clause takes the same
    answer the resolver and the trigger take.

    All three states are pinned through the PRODUCTION closure
    (``_make_system_blocks_provider``), on a tool and a catalogue both built from
    the real persisted path, never a hand-set flag.
    """
    from local_operator.harness.types import AgentTool, TextContent, ToolResult
    from local_operator.session.transcript import Transcript
    from local_operator.session_factory import _make_system_blocks_provider

    _runtime, tool, _probe = _session_probe(tmp_path, enrolled=True)
    assert tool is not None

    async def _noop_read(
        tool_call_id: str,
        args: dict[str, Any],
        signal: Any,
        on_update: Any,
        context: ToolContext,
    ) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="read", content=[TextContent(text="")]
        )

    # Interactive sessions carry `read`, which enables `has_resources_catalog`
    # so `guide://team-bridge` is readable and rendered alongside the bridge clause.
    read_tool = AgentTool(
        name="read",
        description="Read files and resource URIs.",
        parameters={"type": "object", "properties": {}},
        execute=_noop_read,
    )

    async def _head(
        tools: list[AgentTool],
        *,
        guide: bool,
        include_resources_catalog: bool = True,
    ) -> str:
        provider = _make_system_blocks_provider(
            tools,
            Transcript(tmp_path / "prompt"),
            _hooks(None, guide=guide, include_resources_catalog=include_resources_catalog),
        )
        return (await provider())[0]

    # tool + read + guide: the common interactive case (enrolled, fresh cache).
    both = await _head([read_tool, tool], guide=True)
    assert "Coordination with another person's agent" in both, both
    assert both.count("guide://team-bridge") == 1, both
    # tool + read, no guide: the defect. No clause, so no pointer into an unreadable guide.
    tool_only = await _head([read_tool, tool], guide=False)
    assert "Coordination with another person's agent" not in tool_only, tool_only
    assert "guide://team-bridge" not in tool_only, tool_only
    # no bridge tool: the guide half cannot conjure the clause on its own...
    guide_only = await _head([read_tool], guide=True)
    assert "Coordination with another person's agent" not in guide_only, guide_only
    assert "guide://team-bridge" not in guide_only, guide_only
    # ...and adds nothing of its own, so a solo or signed-out session stays
    # byte-identical to a prompt that never knew the clause existed.
    assert guide_only == await _head([read_tool], guide=False)
    # Without `read` (or with `include_resources_catalog=False`), the bridge clause
    # still renders while the `guide://team-bridge` pointer is withheld (#4880).
    no_read = await _head([tool], guide=True)
    assert "Coordination with another person's agent" in no_read, no_read
    assert "guide://team-bridge" not in no_read, no_read
    headless = await _head([read_tool, tool], guide=True, include_resources_catalog=False)
    assert "Coordination with another person's agent" in headless, headless
    assert "guide://team-bridge" not in headless, headless
