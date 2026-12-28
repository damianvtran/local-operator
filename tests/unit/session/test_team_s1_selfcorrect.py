"""Regressions for System 1 target-vs-reference team disambiguation, confidence-gated
pre-call auto-attach, and ``<team>`` self-switch guidance (incident ``66abbcd6970b``).

Incident ``66abbcd6970b``: a Local Operator UI bug spotted in a screenshot from a
``hyperplane`` conversation auto-attached ``hyperplanedev`` instead of ``lopdev``,
and the attached session was never told it could switch/detach its own team.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import session_factory as sf
from local_operator.agent_profiles import install_seed
from local_operator.agents import AgentRegistry
from local_operator.classification import recommend as rec_mod
from local_operator.classification.context import Candidate
from local_operator.classification.recommend import (
    NONE_OPTION,
    NONE_OPTION_TEXT,
    Recommendation,
    build_questions,
    render_block,
)
from local_operator.classification.types import Answer
from local_operator.harness.types import (
    AgentTool,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    ToolContext,
)
from local_operator.prompts_api import (
    STABLE_HEAD_BLOCK_COUNT,
    assemble_system_block_sections,
    build_system_blocks,
    split_tail_sections,
)
from local_operator.resume import ORIGIN_AGENT_CONFIG, mark_session_origin
from local_operator.session.goal import GoalState
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from local_operator.tools.team_tool import TeamParams, build_team_tool
from local_operator.tools.tool_docs import TOOL_NOTES

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)
LOP_DESC = (
    "Development team for the local-operator (lop) codebase: features, fixes, "
    "TUI/UX work, mobile relay surface, and releases."
)
INCIDENT_66ABB = (
    "There seems to be an issue on mobile and sometimes on the UI where there’s a "
    "lag/delay to rendering the generative UI for image grids. In the screenshot "
    "here in the conversation working on hyperplane, a grid is supposed to be shown "
    "and it showed for a bit and then flipped back to text only, can you review why "
    "that happens and improve the stability of that implementation"
)

# ``recommend_team`` instructions on origin/main were 602 chars (~133 o200k tokens);
# the slice budget caps net growth at ~260 chars (~65 tokens).
_BASELINE_TEAM_RUBRIC_CHARS = 602


def _team(name: str = "lopdev", description: str = LOP_DESC) -> Candidate:
    return Candidate(kind="team", name=name, description=description, resource_url=f"team:{name}")


def _team_q_text() -> str:
    plan = build_questions([_team("lopdev"), _team("otherapp", "Other app engineering")])
    q = next(q for q in plan.questions if q.id == "recommend_team")
    return q.instructions


# ---------------------------------------------------------------------------
# 1. Team rubric: target system vs reference-only product mentions
# ---------------------------------------------------------------------------


def test_team_rubric_distinguishes_target_from_reference_context() -> None:
    cands = [
        _team("lopdev"),
        _team("otherapp", "Other app engineering"),
    ]
    plan = build_questions(cands)
    assert plan.kind_of("recommend_team") == "team"
    q = next(item for item in plan.questions if item.id == "recommend_team")
    assert q.kind == "choice" and q.id == "recommend_team"
    text = q.instructions

    # Target-owned system vs reference-only product context (screenshot/conversation).
    assert "TARGET" in text or "target" in text
    assert "being changed/fixed" in text
    assert "reference" in text and "screenshot source" in text
    assert "another product's session" in text
    assert "UI/harness" in text
    assert "genuinely unclear between products" in text

    # Existing structured-choice / none / opt-out contract stays intact.
    criteria = q.criteria
    assert isinstance(criteria, Mapping)
    assert NONE_OPTION in criteria and criteria[NONE_OPTION] == NONE_OPTION_TEXT
    assert len(criteria) == 3  # two teams + none; no option-shape change
    assert "Choose 'none'" in text
    for phrase in ("coordinated multi-agent roster", "substantial", "multi-step", "NOT"):
        assert phrase in text

    # Token/char budget: net rubric growth stays <= ~260 chars.
    assert len(text) - _BASELINE_TEAM_RUBRIC_CHARS <= 260


# ---------------------------------------------------------------------------
# 2. Auto-attach confidence / margin guard (same S1 response, zero extra calls)
# ---------------------------------------------------------------------------


def _choice_answer(
    value: str, probs: dict[str, float] | None = None, conf: float | None = None
) -> Answer:
    return Answer(
        id="recommend_team",
        kind="choice",
        value=value,
        probabilities=probs or {},
        confidence=conf,
    )


def test_team_pick_auto_attach_confident_thresholds() -> None:
    TEAM_AUTO_ATTACH_MIN_PROBABILITY = rec_mod.TEAM_AUTO_ATTACH_MIN_PROBABILITY
    TEAM_AUTO_ATTACH_MIN_MARGIN = rec_mod.TEAM_AUTO_ATTACH_MIN_MARGIN
    team_pick_auto_attach_confident = rec_mod.team_pick_auto_attach_confident
    assert 0.0 < TEAM_AUTO_ATTACH_MIN_PROBABILITY <= 1.0
    assert 0.0 < TEAM_AUTO_ATTACH_MIN_MARGIN <= 1.0

    # Confident, well-separated pick -> auto-attach eligible.
    assert (
        team_pick_auto_attach_confident(
            _choice_answer("lopdev", {"lopdev": 0.91, "otherapp": 0.05, "none": 0.04}, 0.92)
        )
        is True
    )

    # Low-confidence / flat distribution -> advisory only.
    assert (
        team_pick_auto_attach_confident(
            _choice_answer(
                "hyperplanedev", {"hyperplanedev": 0.62, "lopdev": 0.32, "none": 0.06}, 0.63
            )
        )
        is False
    )

    # High top-1 probability but close runner-up margin -> close-margin abstention.
    # Construct a distribution whose top-1 clears MIN_PROBABILITY but margin < MIN_MARGIN.
    p_top = max(TEAM_AUTO_ATTACH_MIN_PROBABILITY, 0.78)
    p_second = p_top - (TEAM_AUTO_ATTACH_MIN_MARGIN / 2)
    narrow = {"lopdev": p_top, "otherapp": p_second}
    assert p_top - p_second < TEAM_AUTO_ATTACH_MIN_MARGIN
    assert team_pick_auto_attach_confident(_choice_answer("lopdev", narrow, p_top)) is False

    # Explicit refusal / none and missing answers never auto-attach.
    assert team_pick_auto_attach_confident(_choice_answer("none", {"none": 0.99}, 0.99)) is False
    assert team_pick_auto_attach_confident(None) is False

    # Missing distribution falls back to calibrated confidence; missing both fails
    # closed to advisory (an unquantified guess must not claim the speaker slot).
    assert team_pick_auto_attach_confident(_choice_answer("lopdev", {}, 0.9)) is True
    assert team_pick_auto_attach_confident(_choice_answer("lopdev", {}, 0.6)) is False
    assert team_pick_auto_attach_confident(_choice_answer("lopdev", {}, None)) is False

    # Seam-only Recommendation default preserves pre-guard auto-attach behavior.
    assert Recommendation(resources=(_team(),)).team_auto_attach_confident is True


class _FixedClassifier:
    """Bare seam classifier (no ``vertex_hint_enabled`` -> stock request seam)."""

    timeout_s = 1.0

    def __init__(self, result: Recommendation) -> None:
        self.result = result
        self.calls = 0

    async def recommend_resources(self, request: Any) -> Recommendation:
        self.calls += 1
        return self.result


def _bare_hooks_for_auto_attach(classifier: Any) -> tuple[sf._KnowledgeHooks, list[str]]:
    registry = SimpleNamespace(
        list_teams=lambda: [SimpleNamespace(name="lopdev", description=LOP_DESC)]
    )
    hooks = sf._KnowledgeHooks(team_registry=registry, team_suggestions_eligible=lambda: True)
    hooks.index = None
    hooks.classifier = classifier
    hooks.classification_wait_s = 0.2
    hooks.classification_max_recommendations = 3
    hooks.classification_team_auto_attach = True
    hooks.classification_team_auto_attach_timeout_s = 0.3
    attach_calls: list[str] = []

    def _attach(name: str, _query: str) -> bool:
        attach_calls.append(name)
        return True

    hooks.team_auto_attach = _attach
    return hooks, attach_calls


@pytest.mark.asyncio
async def test_low_confidence_pick_abstains_from_auto_attach_but_still_advises() -> None:
    team = _team("lopdev")
    rec = Recommendation(
        resources=(team,),
        block=render_block([team]),
        team_auto_attach_confident=False,
    )
    clf = _FixedClassifier(rec)
    hooks, attach_calls = _bare_hooks_for_auto_attach(clf)

    # First in-budget pre-call window abstains instead of attaching.
    out1 = await sf._classification_recommendation(hooks, INCIDENT_66ABB, task_id="task-1")
    assert out1 is not None
    assert attach_calls == [], "low-confidence team pick must NOT auto-attach"
    assert hooks.classification_team_auto_attach_succeeded is False
    # Window was armed once and this task_id is deduped: a re-render of the SAME
    # task must not arm a second pre-call auto-attach attempt.
    assert "task-1" in hooks.classification_team_auto_attach_task_ids
    assert hooks.classification_team_auto_attach_attempts == 1

    # The pick is NOT dropped: advisory `team:` line still renders while unteamed.
    block1 = sf._classification_block(hooks, out1, picked=[], catalogue="")
    assert "<resource_recommendations>" in block1 and "- team:lopdev" in block1

    out2 = await sf._classification_recommendation(hooks, INCIDENT_66ABB, task_id="task-1")
    assert out2 is not None
    assert attach_calls == []
    assert hooks.classification_team_auto_attach_attempts == 1


@pytest.mark.asyncio
async def test_confident_pick_and_default_seam_recommendation_still_auto_attach() -> None:
    team = _team("lopdev")
    # Explicit confident flag from service -> auto-attaches.
    rec_yes = Recommendation(
        resources=(team,),
        block=render_block([team]),
        team_auto_attach_confident=True,
    )
    hooks_yes, calls_yes = _bare_hooks_for_auto_attach(_FixedClassifier(rec_yes))
    await sf._classification_recommendation(hooks_yes, INCIDENT_66ABB, task_id="t-yes")
    assert calls_yes == ["lopdev"]
    assert hooks_yes.classification_team_auto_attach_succeeded is True

    # Direct seam construction without the new field uses documented default True.
    rec_default = Recommendation(resources=(team,))
    hooks_def, calls_def = _bare_hooks_for_auto_attach(_FixedClassifier(rec_default))
    await sf._classification_recommendation(hooks_def, INCIDENT_66ABB, task_id="t-def")
    assert calls_def == ["lopdev"]
    assert hooks_def.classification_team_auto_attach_succeeded is True


# ---------------------------------------------------------------------------
# 3. ``<team>`` self-switch / detach guidance, gated by real permissions
# ---------------------------------------------------------------------------


async def _noop_tool(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("not executed in prompt tests")


_TOOLS = [
    AgentTool(name="bash", description="run commands", execute=_noop_tool),
    AgentTool(name="team", description="teams", execute=_noop_tool),
]
_SKILLS = "<skills/>"
_ENV = "cwd: /tmp/work"
_DATE = "2026-12-28"
_ATTACH_OPS = frozenset({"attach", "detach"})
_ALL_SELF_CONTROL_OPS = frozenset({"attach", "detach", "list"})


def _self_correct_line(tb: str) -> str:
    return next(line for line in tb.splitlines() if line.startswith("Self-correct:"))


def _team_block(blocks: list[str]) -> str:
    assert "<team>" not in "\n".join(blocks[:-1])
    sections = split_tail_sections(blocks[-1])
    return sections.get("team", "")


def test_build_system_blocks_team_self_control_ops_variants() -> None:
    base_blocks = build_system_blocks(_TOOLS, _SKILLS, _ENV, _DATE)
    # Bare callers (default empty ops) emit nothing new even with a team brief,
    # and unteamed sessions emit zero added tokens regardless of ops flags.
    bare_with_team = build_system_blocks(_TOOLS, _SKILLS, _ENV, _DATE, team_brief="brief")
    assert _team_block(bare_with_team) == "<team>\nbrief\n</team>"
    unteamed = build_system_blocks(
        _TOOLS, _SKILLS, _ENV, _DATE, team_brief="", team_self_control_ops=_ATTACH_OPS
    )
    assert unteamed == base_blocks
    assert "<team>" not in unteamed[-1]

    # Attach+detach self-control WITHOUT list: never advertise refused list.
    both = build_system_blocks(
        _TOOLS, _SKILLS, _ENV, _DATE, team_brief="brief", team_self_control_ops=_ATTACH_OPS
    )
    tb = _team_block(both)
    assert tb.startswith("<team>\nbrief\n")
    assert tb.endswith("</team>")
    assert "team(op='attach', name='<slug>')" in tb
    assert "team(op='detach')" in tb
    assert "list" not in tb.lower()
    assert "replaces" in tb
    # Head blocks stay byte-identical; guidance rides ONLY the tail.
    assert both[:3] == base_blocks[:3]
    assert STABLE_HEAD_BLOCK_COUNT == 2
    sections = split_tail_sections(both[-1])
    assert assemble_system_block_sections(3, sections) == both[-1]

    # Attach+detach+list self-control: all three advertised within token budget.
    full_ops = build_system_blocks(
        _TOOLS,
        _SKILLS,
        _ENV,
        _DATE,
        team_brief="brief",
        team_self_control_ops=_ALL_SELF_CONTROL_OPS,
    )
    tb_full = _team_block(full_ops)
    assert "team(op='attach', name='<slug>')" in tb_full
    assert "team(op='detach')" in tb_full and "team(op='list')" in tb_full
    assert len(_self_correct_line(tb_full)) <= 200  # 181 chars / ~50 o200k tokens

    # Attach-only ops: never advertise detach or (without list scope) list.
    only_attach = _team_block(
        build_system_blocks(
            _TOOLS,
            _SKILLS,
            _ENV,
            _DATE,
            team_brief="brief",
            team_self_control_ops=frozenset({"attach"}),
        )
    )
    assert "team(op='attach'" in only_attach and "replaces" in only_attach
    assert "detach" not in only_attach.lower()
    assert "list" not in only_attach.lower()

    # Attach+list (no detach): attach and list named, detach never.
    attach_list = _team_block(
        build_system_blocks(
            _TOOLS,
            _SKILLS,
            _ENV,
            _DATE,
            team_brief="brief",
            team_self_control_ops=frozenset({"attach", "list"}),
        )
    )
    assert "team(op='attach'" in attach_list and "team(op='list')" in attach_list
    assert "detach" not in attach_list.lower()

    # Detach-only ops: mention detach only (never attach/list switch).
    only_detach = _team_block(
        build_system_blocks(
            _TOOLS,
            _SKILLS,
            _ENV,
            _DATE,
            team_brief="brief",
            team_self_control_ops=frozenset({"detach"}),
        )
    )
    assert "team(op='detach')" in only_detach
    assert "team(op='attach'" not in only_detach and "team(op='list')" not in only_detach


def _stream() -> Any:
    class _S:
        def __call__(self, request: Any, signal: Any) -> Any:
            async def gen():
                yield StreamTextDelta(delta="ok")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    return _S()


def _registries(tmp_path: Path) -> tuple[AgentRegistry, TeamRegistry]:
    agents = AgentRegistry(tmp_path)
    assert install_seed("manager", registry=agents, scope="global") is not None
    teams = TeamRegistry(tmp_path)
    teams.create_team(
        TeamEditFields(
            name="lopdev",
            label="Local Operator Development",
            description=LOP_DESC,
            manager="manager",
            members=[TeamMember(role="coder"), TeamMember(role="reviewer")],
            instructions="Ship reviewed local-operator work.",
            project="local-operator",
        )
    )
    teams.create_team(
        TeamEditFields(
            name="designpod",
            label="Design Pod",
            description="Design systems delivery",
            manager="manager",
            members=[TeamMember(role="designer")],
            instructions="Design first.",
            project="design",
        )
    )
    return agents, teams


def _make_session(
    tmp_path: Path,
    regs: tuple[AgentRegistry, TeamRegistry],
    *,
    directory: Path | None = None,
    **kw: Any,
) -> Session:
    agents, teams = regs
    team_tool = build_team_tool(ToolContext(cwd=str(tmp_path), team_registry=teams))
    assert team_tool is not None
    tools = [team_tool]
    assert tools[0] is not None
    transcript = Transcript(directory or (tmp_path / f"s-{len(list(tmp_path.glob('s-*')))}"))
    goal_state = GoalState()
    hooks = sf._KnowledgeHooks()
    provider = sf._make_system_blocks_provider(
        tools,  # type: ignore[arg-type]
        transcript,
        hooks,
        cwd=str(tmp_path),
        goal_state=goal_state,
        session_id="sess",
    )
    session = Session(
        model=MODEL,
        stream_fn=_stream(),
        tools=tools,  # type: ignore[arg-type]
        transcript=transcript,
        cwd=str(tmp_path),
        system_blocks_provider=provider,
        goal_state=goal_state,
        agent_registry=agents,
        team_registry=teams,
        **kw,
    )
    session.set_knowledge_hooks(hooks)
    return session


async def _blocks(session: Session) -> list[str]:
    b = session._system_blocks()
    if isinstance(b, list):
        return b
    return await b


@pytest.mark.asyncio
async def test_session_team_tail_self_switch_gated_and_head_byte_stable(
    tmp_path: Path,
) -> None:
    regs = _registries(tmp_path)
    s = _make_session(tmp_path, regs)
    try:
        reg = s.team_registry
        assert reg is not None
        lop = reg.get_team_by_name("lopdev")
        des = reg.get_team_by_name("designpod")
        assert lop is not None and des is not None

        unteamed_blocks = await _blocks(s)
        assert "<team>" not in unteamed_blocks[-1]

        s.attach_team(lop)
        b_lop = await _blocks(s)
        assert "<team>" in b_lop[-1] and "Self-correct" in b_lop[-1]
        assert "team(op='attach', name='<slug>')" in b_lop[-1]
        assert "team(op='detach')" in b_lop[-1]
        assert "team(op='list')" in b_lop[-1]  # unscoped session may list teams

        # Swap team: self-switch guidance follows the live attached state and
        # base/head blocks stay byte-identical (brief rides tail only).
        s.attach_team(des)
        b_des = await _blocks(s)
        assert b_lop[:STABLE_HEAD_BLOCK_COUNT] == b_des[:STABLE_HEAD_BLOCK_COUNT]
        assert b_lop[0] == unteamed_blocks[0]
        assert b_des[:STABLE_HEAD_BLOCK_COUNT] == unteamed_blocks[:STABLE_HEAD_BLOCK_COUNT]
        assert b_des[2] == unteamed_blocks[2]  # env block unchanged too
        assert b_lop[1] == b_des[1]  # tool inventory block unchanged on team swap

        # Switch back to a different team via the actual control door.
        res = s._team_control("attach", name="lopdev")
        assert res["ok"] is True and s.active_team_name == "lopdev"
        assert "Self-correct" in (await _blocks(s))[-1]

        # Detach removes `<team>` and the guidance completely.
        s.attach_team(None)
        after_detach = await _blocks(s)
        assert after_detach == unteamed_blocks
    finally:
        await s.dispose()


async def _scoped_team_call(s: Session, args: dict[str, Any]) -> Any:
    tool = next(t for t in s._tools if t.name == "team")
    return await tool.execute("tc-ops", args, None, None, s._build_tool_context())


@pytest.mark.asyncio
async def test_session_team_tail_guidance_respects_ops_scope_and_non_control_shapes(
    tmp_path: Path,
) -> None:
    regs = _registries(tmp_path)

    async def _attached_session(label: str, scope: tuple[str, ...] | None) -> Session:
        s = _make_session(tmp_path, regs, directory=tmp_path / label)
        reg = s.team_registry
        assert reg is not None
        team = reg.get_team_by_name("lopdev")
        assert team is not None
        s.attach_team(team)
        if scope is not None:
            s.set_tool_inventory(["team"], unattended=True, ops={"team": scope})
        return s

    # A) Attach before narrowing ops scope to detach+list -> mention ONLY detach & list.
    s_detach = await _attached_session("ops-detach", ("list", "detach"))
    try:
        assert s_detach._team_declared_op_allowed("attach") is False
        assert s_detach._team_declared_op_allowed("detach") is True
        tb = _team_block(await _blocks(s_detach))
        assert "team(op='detach')" in tb and "team(op='list')" in tb
        assert "team(op='attach'" not in tb
        assert (await _scoped_team_call(s_detach, {"op": "list"})).is_error is False
    finally:
        await s_detach.dispose()

    # A2) Attach-only declared scope: list is REFUSED by the door and NOT advertised.
    s_attach_only = await _attached_session("ops-attach-only", ("attach",))
    try:
        assert s_attach_only._team_control_available() is True
        refused_list = await _scoped_team_call(s_attach_only, {"op": "list"})
        assert refused_list.is_error is True and "Available ops: attach" in refused_list.text
        line = _self_correct_line(_team_block(await _blocks(s_attach_only)))
        assert "team(op='attach', name='<slug>')" in line
        assert "team(op='detach')" not in line
        assert "list" not in line.lower()
    finally:
        await s_attach_only.dispose()

    # A3) Attach+detach declared scope WITHOUT list: list refused and NOT advertised.
    s_ad_no_list = await _attached_session("ops-ad-no-list", ("attach", "detach"))
    try:
        refused_list = await _scoped_team_call(s_ad_no_list, {"op": "list"})
        assert refused_list.is_error is True
        tb = _team_block(await _blocks(s_ad_no_list))
        line = _self_correct_line(tb)
        assert "team(op='attach', name='<slug>')" in line and "team(op='detach')" in line
        assert "list" not in line.lower()
    finally:
        await s_ad_no_list.dispose()

    # A4) Attach+list declared scope: attach and list named, detach never advertised.
    s_al = await _attached_session("ops-attach-list", ("attach", "list"))
    try:
        assert (await _scoped_team_call(s_al, {"op": "list"})).is_error is False
        tb = _team_block(await _blocks(s_al))
        assert "team(op='attach'" in tb and "team(op='list')" in tb
        assert "team(op='detach')" not in tb
    finally:
        await s_al.dispose()

    # B) ops scope excludes both attach and detach -> no self-switch guidance.
    s_none = await _attached_session("ops-none", ("list", "show"))
    try:
        assert s_none._team_control_available() is False
        tb = _team_block(await _blocks(s_none))
        assert tb and "Self-correct" not in tb and "team(op='detach')" not in tb
    finally:
        await s_none.dispose()

    # C) Subagent, confined, side-conversation, and non-chat shapes emit NO line
    # even when a team brief is present on the tail.
    non_control_cases = [
        ("subagent", {"parent_session_id": "parent-1"}, {}, {}),
        ("confined", {"confinement_root": str(tmp_path)}, {}, {}),
        ("side", {}, {"_side_conversation": True}, {}),
        ("config-run", {}, {}, {"origin": ORIGIN_AGENT_CONFIG}),
    ]
    for label, init_kw, attrs, markers in non_control_cases:
        directory = tmp_path / f"nc-{label}"
        directory.mkdir(parents=True, exist_ok=True)
        if "origin" in markers:
            mark_session_origin(directory, markers["origin"])
        s_nc = _make_session(tmp_path, regs, directory=directory, **init_kw)
        try:
            reg_nc = s_nc.team_registry
            assert reg_nc is not None
            team_nc = reg_nc.get_team_by_name("lopdev")
            assert team_nc is not None
            s_nc.attach_team(team_nc)
            for k, v in attrs.items():
                setattr(s_nc, k, v)
            assert s_nc._team_control_available() is False, label
            blocks = await _blocks(s_nc)
            tb = _team_block(blocks)
            assert "<team>" in tb, label
            assert "Self-correct" not in tb and "team(op='detach')" not in tb, label
        finally:
            await s_nc.dispose()


# ---------------------------------------------------------------------------
# 4. ``team`` tool description and docs advertise switch/replace; schema fixed
# ---------------------------------------------------------------------------

_EXPECTED_TEAM_SCHEMA_PROPS = {
    "aliases",
    "as_name",
    "backup_id",
    "base_revision",
    "confirm_replace",
    "description",
    "edits",
    "field",
    "instructions",
    "label",
    "manager",
    "members",
    "name",
    "op",
    "overrides",
    "part",
    "project",
    "replace",
    "scope",
}


def test_team_tool_description_and_docs_advertise_switch_without_schema_change(
    tmp_path: Path,
) -> None:
    teams = TeamRegistry(tmp_path)
    tool = build_team_tool(ToolContext(cwd=str(tmp_path), team_registry=teams))
    assert tool is not None
    desc = tool.description.lower()
    assert "op='attach'" in desc
    assert "replaces" in desc and "switch" in desc
    assert "without detaching" in desc

    schema = TeamParams.model_json_schema()
    assert set(schema["properties"]) == _EXPECTED_TEAM_SCHEMA_PROPS
    assert schema.get("required") == ["op"]
    assert schema.get("additionalProperties") is False
    assert tool.parameters == schema

    notes = TOOL_NOTES["team"].notes
    self_assign = next(line for line in notes.splitlines() if line.startswith("SELF-ASSIGN:"))
    assert "replaces" in self_assign.lower() or "switch" in self_assign.lower()
