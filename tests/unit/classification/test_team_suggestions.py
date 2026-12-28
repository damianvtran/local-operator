"""`team` resource kind in System 1 classification: state, rubric, service, render.

Covers the package side of System 1 team suggestions: `team` state key and
round-trip, `KIND_DROP_ORDER` / `QUESTION_KIND_ORDER` mirror and ladder position,
the team-specific choice rubric and `none` mapping, block rendering, and that
`recommend_team` travels in ONE `DecisionRequest` alongside other kinds.
"""

from __future__ import annotations

from typing import Any

import pytest

from local_operator.classification.context import (
    KIND_DROP_ORDER,
    KIND_FROM_STATE_KEY,
    KIND_TO_STATE_KEY,
    Candidate,
    build_state,
    candidate_line,
    serialized_size,
    shortlist,
)
from local_operator.classification.recommend import (
    NONE_OPTION,
    NONE_OPTION_TEXT,
    QUESTION_KIND_ORDER,
    Recommendation,
    RecommendationRequest,
    build_questions,
    collect_resources,
    render_block,
)
from local_operator.classification.service import ClassificationService
from local_operator.classification.types import Answer, DecisionResponse
from tests.unit.classification.support import candidate

_STATE_KEY_FOR = {
    "skill": "skills",
    "guide": "guides",
    "mcp": "mcp_servers",
    "project": "projects",
    "tool": "tools",
    "team": "teams",
}


def _team(name: str = "lopdev", description: str = "Ship local-operator features") -> Candidate:
    return Candidate(
        kind="team",
        name=name,
        description=description,
        resource_url=f"team:{name}",
    )


def _choice(qid: str, value: str, confidence: float = 0.9) -> Answer:
    return Answer(
        id=qid,
        kind="choice",
        value=value,
        probabilities={value: confidence, "none": round(1.0 - confidence, 4)},
        confidence=confidence,
    )


def _response(answers: dict[str, Answer]) -> DecisionResponse:
    return DecisionResponse(
        vendor="stub",
        model="stub-model",
        answers=answers,
        input_tokens=100,
        output_tokens=10,
        cost_usd=0.00002,
    )


def test_team_state_key_and_inverse_round_trip() -> None:
    assert KIND_TO_STATE_KEY["team"] == "teams"
    assert KIND_FROM_STATE_KEY["teams"] == "team"
    assert set(KIND_TO_STATE_KEY) == {"skill", "guide", "mcp", "project", "tool", "team"}
    for kind, key in KIND_TO_STATE_KEY.items():
        assert KIND_FROM_STATE_KEY[key] == kind

    state = build_state(
        user_message="implement a complex feature",
        context=None,
        candidates=[_team(), candidate("minerva-deploy")],
    )
    assert state["candidates"]["teams"] == ["lopdev: Ship local-operator features"]
    assert state["candidates"]["skills"] == ["minerva-deploy: does a thing"]


def test_team_orders_and_budget_ladder_drop_team_after_tool_before_mcp() -> None:
    assert KIND_DROP_ORDER == ("project", "tool", "team", "mcp", "guide", "skill")
    assert QUESTION_KIND_ORDER == ("skill", "guide", "mcp", "team", "tool", "project")
    assert QUESTION_KIND_ORDER == tuple(reversed(KIND_DROP_ORDER))

    kinds = ("skill", "guide", "mcp", "team", "tool", "project")
    items = [
        Candidate(
            kind=kind,  # type: ignore[arg-type]
            name=f"{kind}-{i}",
            description="d" * 120,
            resource_url=f"{kind}:{kind}-{i}",
        )
        for kind in kinds
        for i in range(3)
    ]

    def size_remaining(remaining: tuple[str, ...]) -> int:
        lines = {
            _STATE_KEY_FOR[kind]: [candidate_line(item, 60) for item in items if item.kind == kind]
            for kind in remaining
        }
        return serialized_size({"request": "hi", "candidates": lines})

    s_no_project = size_remaining(("tool", "team", "mcp", "guide", "skill"))
    s_no_tool = size_remaining(("team", "mcp", "guide", "skill"))
    s_no_team = size_remaining(("mcp", "guide", "skill"))
    s_no_mcp = size_remaining(("guide", "skill"))
    assert s_no_project > s_no_tool > s_no_team > s_no_mcp

    roomy = build_state(user_message="hi", context=None, candidates=items, max_chars=20_000)
    assert "teams" in roomy["candidates"] and "tools" in roomy["candidates"]

    no_project = build_state(
        user_message="hi", context=None, candidates=items, max_chars=s_no_project
    )
    assert "projects" not in no_project["candidates"]
    assert "tools" in no_project["candidates"] and "teams" in no_project["candidates"]

    no_tool = build_state(user_message="hi", context=None, candidates=items, max_chars=s_no_tool)
    assert "projects" not in no_tool["candidates"]
    assert "tools" not in no_tool["candidates"]
    assert "teams" in no_tool["candidates"] and "mcp_servers" in no_tool["candidates"]

    # The load-bearing step: team gives way BEFORE mcp/guide/skill, never after.
    no_team = build_state(user_message="hi", context=None, candidates=items, max_chars=s_no_team)
    assert "teams" not in no_team["candidates"]
    assert "mcp_servers" in no_team["candidates"]
    assert "guides" in no_team["candidates"] and "skills" in no_team["candidates"]

    no_mcp = build_state(user_message="hi", context=None, candidates=items, max_chars=s_no_mcp)
    assert "mcp_servers" not in no_mcp["candidates"]
    assert "guides" in no_mcp["candidates"] and "skills" in no_mcp["candidates"]


def test_build_questions_team_choice_rubric_none_and_collect() -> None:
    cands = [
        candidate("alpha", kind="skill", description="Alpha skill"),
        _team("lopdev", "Ship local-operator features"),
        _team("ops", "Run production operations"),
    ]
    plan = build_questions(cands)
    assert plan.kind_of("recommend_team") == "team"
    question = next(q for q in plan.questions if q.id == "recommend_team")
    assert question.kind == "choice"
    assert question.id == "recommend_team"
    text = question.instructions
    assert "Choose 'none'" in text
    for phrase in ("coordinated multi-agent roster", "substantial", "multi-step", "NOT"):
        assert phrase in text
    assert isinstance(question.criteria, dict)
    assert NONE_OPTION in question.criteria
    assert question.criteria[NONE_OPTION] == NONE_OPTION_TEXT
    assert question.criteria["lopdev"] == "lopdev: Ship local-operator features"

    picked = collect_resources(
        _response({"recommend_team": _choice("recommend_team", "ops", 0.8)}),
        plan,
        max_recommendations=3,
    )
    assert len(picked) == 1
    assert picked[0].kind == "team" and picked[0].name == "ops"
    assert picked[0].resource_url == "team:ops"

    none_pick = collect_resources(
        _response({"recommend_team": _choice("recommend_team", "none", 0.95)}),
        plan,
        max_recommendations=3,
    )
    assert none_pick == ()

    only_skill = build_questions([candidate("alpha")])
    assert "recommend_team" not in only_skill.kinds
    assert "recommend_team" not in only_skill.options


def test_render_block_team_line_and_shortlist_name_reachability() -> None:
    block = render_block([_team("lopdev", "Ship local-operator features")])
    assert block.splitlines() == [
        "<resource_recommendations>",
        "These may help with this request — read the ones that actually fit, ignore the rest:",
        (
            "- team:lopdev — Ship local-operator features "
            "(attach with team op='attach' name='lopdev' if it fits "
            "and the user has not declined a team)"
        ),
        "</resource_recommendations>",
    ]
    # Degenerate bare team row (no description) still renders a safe token line.
    assert "- team:bare" in render_block([_team("bare", "")])

    # `shortlist` caps per kind at 12 by query relevance, so naming a team past
    # the alphabetical first 12 still reaches it when >12 teams exist.
    many = [_team(f"team-{i:02d}") for i in range(15)]
    short = shortlist(many, "use team-13 for this work", 12)
    teams_in_short = [c.name for c in short if c.kind == "team"]
    assert len(teams_in_short) == 12
    assert "team-13" in teams_in_short


@pytest.mark.asyncio
async def test_service_sends_team_and_other_kinds_in_one_decision_request(
    manager: Any, install_legs: Any
) -> None:
    team = _team("lopdev", "Ship local-operator features")
    skill = candidate("minerva-deploy", kind="skill", description="Deploy a Minerva service")
    guide = candidate("delivery", kind="guide", description="Delivery rules")
    mcp = candidate("github", kind="mcp", description="GitHub tools")

    svc = ClassificationService(config_dir=manager, settings={"classification": {"auto": True}})
    # install_legs patches VENDOR_CLASSES used when the cascade builds legs.
    behaviours = install_legs(
        radient={
            "script": [
                _response(
                    {
                        "recommend_skill": _choice("recommend_skill", "minerva-deploy", 0.7),
                        "recommend_team": _choice("recommend_team", "lopdev", 0.95),
                    }
                )
            ]
        }
    )
    recommendation = await svc.recommend_resources(
        RecommendationRequest(
            user_message="implement a cross-cutting feature end to end",
            context=None,
            candidates=[skill, guide, mcp, team],
        )
    )
    assert recommendation.skipped is None
    assert len(behaviours["radient"].calls) == 1, "team must not cost a second vendor call"
    sent = behaviours["radient"].calls[0]
    qids = [q.id for q in sent.questions]
    assert "recommend_skill" in qids and "recommend_guide" in qids and "recommend_mcp" in qids
    assert "recommend_team" in qids
    assert sent.state["candidates"]["teams"] == ["lopdev: Ship local-operator features"]
    assert {r.name for r in recommendation.resources} == {"minerva-deploy", "lopdev"}
    assert "- team:lopdev — Ship local-operator features" in recommendation.block
    assert "name='lopdev'" in recommendation.block
    assert recommendation.block == render_block(recommendation.resources)

    # Without team candidates there is no `recommend_team` question at all.
    svc2 = ClassificationService(config_dir=manager, settings={"classification": {"auto": True}})
    behaviours2 = install_legs(radient={"script": [_response({})]})
    await svc2.recommend_resources(
        RecommendationRequest(
            user_message="deploy core",
            context=None,
            candidates=[skill],
        )
    )
    sent2 = behaviours2["radient"].calls[0]
    assert [q.id for q in sent2.questions] == ["recommend_skill"]
    assert "teams" not in sent2.state.get("candidates", {})


@pytest.mark.asyncio
async def test_service_marks_team_auto_attach_confident_from_probability_and_margin(
    manager: Any, install_legs: Any
) -> None:
    """Low-confidence / close-margin team picks stay in `resources` + `block` as
    advisory lines but carry `team_auto_attach_confident=False` so pre-call
    auto-attach never claims the session's speaker slot on a guess. Confident
    picks carry True, and seam-constructed `Recommendation` defaults to True."""
    team = _team("lopdev", "Ship local-operator features")
    other = _team("ops", "Run production operations")

    def _resp(probs: dict[str, float], conf: float) -> DecisionResponse:
        return _response(
            {
                "recommend_team": Answer(
                    id="recommend_team",
                    kind="choice",
                    value="lopdev",
                    probabilities=probs,
                    confidence=conf,
                )
            }
        )

    def _req() -> RecommendationRequest:
        return RecommendationRequest(
            user_message="fix lop mobile UI", context=None, candidates=[team, other]
        )

    # 1) Confident, well-separated pick.
    install_legs(radient={"script": [_resp({"lopdev": 0.92, "ops": 0.05, "none": 0.03}, 0.92)]})
    svc = ClassificationService(config_dir=manager, settings={"classification": {"auto": True}})
    rec_hi = await svc.recommend_resources(_req())
    assert [r.name for r in rec_hi.resources] == ["lopdev"]
    assert rec_hi.team_auto_attach_confident is True
    assert "- team:lopdev" in rec_hi.block
    await svc.aclose()

    # 2) Low top probability (close to another team) -> advisory only.
    install_legs(radient={"script": [_resp({"lopdev": 0.62, "ops": 0.33, "none": 0.05}, 0.62)]})
    svc = ClassificationService(config_dir=manager, settings={"classification": {"auto": True}})
    rec_lo = await svc.recommend_resources(_req())
    assert [r.name for r in rec_lo.resources] == ["lopdev"], "advisory pick is preserved"
    assert rec_lo.team_auto_attach_confident is False
    assert "- team:lopdev" in rec_lo.block
    await svc.aclose()

    # 3) Clear top probability relative to 'none' but close second team (margin guard).
    install_legs(radient={"script": [_resp({"lopdev": 0.78, "ops": 0.42, "none": 0.02}, 0.78)]})
    svc = ClassificationService(config_dir=manager, settings={"classification": {"auto": True}})
    rec_margin = await svc.recommend_resources(_req())
    assert [r.name for r in rec_margin.resources] == ["lopdev"]
    assert rec_margin.team_auto_attach_confident is False
    await svc.aclose()
    assert Recommendation(resources=(team,)).team_auto_attach_confident is True
