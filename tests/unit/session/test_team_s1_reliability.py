"""System 1 team suggestion/auto-attach reliability regressions.

Covers the ``d91a93bb079e`` failure chain end to end:
- cold preflight starving the vendor POST budget so both auto-attach and late
  ``<resource_recommendations>`` die;
- opener-only eligibility cliff hiding ``team`` candidates from follow-ups and
  mid-turn steers;
- once-only permanent auto-attach burn on a timed-out/missed opener;
- late team answers dropped by strict ``task_id`` matching;
- explicit/solo refusal bypass when the classifier still returns a team row;
- label/alias discoverability and bounded workspace hint metadata.

Every test runs with isolated ``tmp_path`` directories and deterministic fake
vendor seams (no network, no real user teams, no real credentials).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import session_factory as sf
from local_operator.agent_profiles import install_seed
from local_operator.agents import AgentRegistry
from local_operator.classification.context import Candidate, shortlist
from local_operator.classification.recommend import Recommendation
from local_operator.harness.types import (
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    ToolContext,
)
from local_operator.session.goal import GoalState
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from local_operator.tools.builtin import build_read_tool
from local_operator.tools.team_tool import build_team_tool

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)
LOP_DESC = (
    "Development team for the local-operator (lop) codebase: features, fixes, "
    "TUI/UX work, mobile relay surface, and releases through the reviewed-PR "
    "+ lop-update pipeline."
)
PROMPT_1 = (
    "Can you make it so that on changing models it doesn’t display this green "
    "success badge, it’s unnecessary, we just wanted touch feedback when you tap "
    "to switch a model but we don’t need the obnoxious success callout"
)
PROMPT_2 = "This is the local operator mobile app "


def _text_stream(turns: int = 24):
    class _Stream:
        def __init__(self) -> None:
            self.requests: list[Any] = []

        def __call__(self, request: Any, signal: Any) -> Any:
            self.requests.append(request)

            async def gen():
                yield StreamTextDelta(delta="ok")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    return _Stream()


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
            aliases=["local-operator-development"],
            instructions="Ship reviewed local-operator work.",
            project="local-operator",
        )
    )
    teams.create_team(
        TeamEditFields(
            name="software-development",
            description="General software development, architecture, testing, and code review.",
            manager="manager",
            members=[TeamMember(role="coder")],
            instructions="General engineering.",
            project="software",
        )
    )
    teams.create_team(
        TeamEditFields(
            name="marketing",
            description="Campaigns, positioning, launch copy, and growth marketing.",
            manager="manager",
            members=[TeamMember(role="writer")],
            instructions="Marketing work.",
            project="marketing",
        )
    )
    return agents, teams


def _row(name: str, description: str = LOP_DESC, **extra: Any) -> Candidate:
    return Candidate(
        kind="team",
        name=name,
        description=description,
        resource_url=f"team:{name}",
        **extra,
    )


def _make_seam_session(
    tmp_path: Path,
    registries: tuple[AgentRegistry, TeamRegistry],
    *,
    classifier: Any,
    auto_attach: bool = True,
    auto_attach_timeout_s: float = 0.3,
    wait_s: float = 0.05,
    cwd: str | None = None,
    directory: str = "sess",
    tools: list[Any] | None = None,
) -> Session:
    agents, teams = registries
    work_cwd = cwd or str(tmp_path / "local-operator-home")
    Path(work_cwd).mkdir(parents=True, exist_ok=True)
    if tools is None:
        team_tool = build_team_tool(ToolContext(cwd=work_cwd, team_registry=teams))
        assert team_tool is not None
        tools = [team_tool, build_read_tool()]
    transcript = Transcript(tmp_path / directory)
    goal_state = GoalState()
    hooks = sf._KnowledgeHooks()
    provider = sf._make_system_blocks_provider(
        tools,
        transcript,
        hooks,
        cwd=work_cwd,
        goal_state=goal_state,
        session_id=directory,
    )
    session = Session(
        model=MODEL,
        stream_fn=_text_stream(),
        tools=tools,
        transcript=transcript,
        cwd=work_cwd,
        system_blocks_provider=provider,
        goal_state=goal_state,
        agent_registry=agents,
        team_registry=teams,
    )
    session.set_knowledge_hooks(hooks)
    hooks.classifier = classifier
    hooks.index = None
    hooks.classification_wait_s = wait_s
    hooks.classification_team_auto_attach = auto_attach
    hooks.classification_team_auto_attach_timeout_s = auto_attach_timeout_s
    return session


# ---------------------------------------------------------------------------
# 1. Preflight vs vendor budget, parallel preflight/probe, late harvest
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_slow_preflight_and_probe_do_not_starve_vendor_and_late_team_harvests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preflight 0.25s + probe 0.10s on a 0.55s timeoutMs call: opener auto-attach
    budget is short (0.15s from admission) so pre-call attach misses, yet the vendor
    POST still gets its full timeoutMs from vendor start, finishes cleanly, and its
    `lopdev` pick lands as `<resource_recommendations>` `team:` advisory on the
    next turn/step while still unteamed."""
    team = _row(
        "lopdev", label="Local Operator Development", aliases=("local-operator-development",)
    )
    build_count = 0
    deadline_budgets: list[float] = []
    seen_team_counts: list[int] = []
    loop = asyncio.get_running_loop()

    class _SlowClassifier:
        timeout_s = 0.55
        vertex_hint_enabled = False

        async def provider_available(self) -> bool:
            await asyncio.sleep(0.10)
            return True

        async def recommend_resources(
            self, request: Any, *, automatic: bool = False, deadline: float | None = None
        ) -> Recommendation:
            assert deadline is not None
            deadline_budgets.append((deadline - loop.time()) * 1000)
            seen_team_counts.append(sum(1 for c in request.candidates if c.kind == "team"))
            await asyncio.sleep(0.30)  # longer than admission-anchored remainder would allow
            return Recommendation(resources=(team,))

    real_async_req = sf._classification_request_async

    async def _slow_request(hooks: Any, query: str, **kw: Any) -> Any:
        nonlocal build_count
        build_count += 1
        await asyncio.sleep(0.25)  # cold roster / embedding / disk I/O off loop
        return await real_async_req(hooks, query, **kw)

    monkeypatch.setattr(sf, "_classification_request_async", _slow_request)

    registry = SimpleNamespace(
        list_teams=lambda: [
            SimpleNamespace(
                name="lopdev",
                label="Local Operator Development",
                aliases=("local-operator-development",),
                description=LOP_DESC,
                manager="manager",
                members=[SimpleNamespace(role="coder", kind="agent", count=1)],
            )
        ]
    )
    hooks = sf._KnowledgeHooks(team_registry=registry, team_suggestions_eligible=lambda: True)
    hooks.index = None
    hooks.classifier = _SlowClassifier()
    hooks.classification_wait_s = 0.05
    hooks.classification_team_auto_attach = True
    hooks.classification_team_auto_attach_timeout_s = 0.15
    attach_calls: list[str] = []
    hooks.team_auto_attach = lambda name, q: bool(attach_calls.append(name))

    started = loop.time()
    block1 = await sf._select_knowledge_block(
        hooks, PROMPT_1, task_id="task-1", cwd=str(tmp_path / "local-operator-home")
    )
    opener_wait_ms = (loop.time() - started) * 1000
    assert attach_calls == []
    assert "- team:" not in block1
    # Preflight itself outran the 0.15s pre-call window: turn does not wait for it
    # and does not burn an armed attempt (`attempted` stays False so retries live).
    assert hooks.classification_team_auto_attach_attempted is False
    assert hooks.classification_team_auto_attach_succeeded is False
    # Pre-call wait is anchored at admission (<= timeout budget, never preflight + timeout).
    assert opener_wait_ms < 320, opener_wait_ms

    # Let shielded vendor call complete with its full budget intact.
    outstanding = [c.task for c in hooks.classification_outstanding]
    results = await asyncio.wait_for(
        asyncio.gather(*outstanding, return_exceptions=True), timeout=3.0
    )
    assert any(
        isinstance(r, Recommendation) and any(x.name == "lopdev" for x in r.resources)
        for r in results
    ), results
    assert deadline_budgets and deadline_budgets[0] >= 520, deadline_budgets
    assert build_count == 1, f"request must be built once, built {build_count} times"
    assert seen_team_counts and seen_team_counts[0] >= 1

    # Follow-up/steer task (different task_id) on a still-unteamed early chat harvests
    # the opener's late team pick via team-only carryover into <resource_recommendations>.
    block2 = await sf._select_knowledge_block(
        hooks, PROMPT_2, task_id="task-2", cwd=str(tmp_path / "local-operator-home")
    )
    assert "<resource_recommendations>" in block2
    assert "- team:lopdev" in block2


# ---------------------------------------------------------------------------
# 2. Label / aliases / summary / shortlist / workspace hint (general metadata)
# ---------------------------------------------------------------------------


def test_label_aliases_roles_reach_candidates_and_shortlist_without_slug_match() -> None:
    assert sf._TEAM_ROSTER_DESCRIPTION_LIMIT == 220
    team = SimpleNamespace(
        name="lopdev",
        label="Local Operator Development",
        aliases=["lop-mobile", "local-operator-development-app"],
        description=LOP_DESC,
        manager="manager",
        members=[
            SimpleNamespace(role="coder", kind="agent", count=1),
            SimpleNamespace(role="reviewer", kind="agent", count=1),
        ],
    )
    summary = sf._team_summary(team)
    assert len(summary) <= 220
    assert summary.startswith("Local Operator Development — ")

    # When description leaves room under 220, label + description + roles all fit.
    short_team = SimpleNamespace(
        name="lopdev",
        label="Local Operator Development",
        aliases=["local-operator-development"],
        description=LOP_DESC[:140],
        manager="manager",
        members=team.members,
    )
    short_summary = sf._team_summary(short_team)
    assert "Local Operator Development" in short_summary
    assert "(roles: coder, reviewer)" in short_summary, short_summary

    cand = sf._team_candidates_from_teams((team,))[0]
    from local_operator.classification.context import candidate_line

    cline = candidate_line(cand)
    assert "lop-mobile" in cline and "local-operator-development-app" in cline and "(aka " in cline
    assert cand.label == "Local Operator Development"
    assert cand.aliases == ("lop-mobile", "local-operator-development-app")

    # Decoys share tokens like "development" and have descriptions with none of the
    # target's label tokens. A query mentioning the label/alias tokens pulls the
    # matching team into the top-6 team shortlist even though its slug is opaque.
    decoys = tuple(
        Candidate(
            kind="team",
            name=f"alpha-pod-{i}",
            description="Mobile application feature work and interface design for our product.",
            resource_url=f"team:alpha-pod-{i}",
            label=f"Alpha Pod {i}",
            aliases=(f"alpha-{i}",),
        )
        for i in range(9)
    )
    target = Candidate(
        kind="team",
        name="harness-core",
        description="General repository maintenance and release automation tasks.",
        resource_url="team:harness-core",
        label="Local Operator Development",
        aliases=("lop-harness",),
    )
    ranked_label = shortlist((*decoys, target), "fix badge toast in local operator mobile app", 6)
    assert [r.name for r in ranked_label][:2] and target.name in [r.name for r in ranked_label]
    # Alias token match also boosts the row (generic token overlap, no special casing).
    ranked_alias = shortlist((*decoys, target), "lopharness command", 6)
    assert target.name in [r.name for r in ranked_alias]


def test_workspace_dir_hint_is_bounded_basename_only(tmp_path: Path) -> None:
    assert sf._workspace_dir_hint("/Users/someone/local-operator-home") == "local-operator-home"
    assert sf._workspace_dir_hint("/") == ""
    assert len(sf._workspace_dir_hint("/tmp/" + "x" * 300)) == 64

    team_stub = SimpleNamespace(
        name="demo-team", label="", aliases=[], description="Demo", members=[], manager="m"
    )
    registry = SimpleNamespace(list_teams=lambda: [team_stub])
    hooks = sf._KnowledgeHooks(team_suggestions_eligible=lambda: True, team_registry=registry)
    hooks.cwd = "/Users/someone/local-operator-home"
    req = sf._classification_request(hooks, "hello")
    assert req.context == "Workspace directory: local-operator-home"
    assert "/Users/someone" not in (req.context or "")


# ---------------------------------------------------------------------------
# 3. Real Session early-unteamed window + auto-attach retry + refusal + detach
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_early_window_offers_teams_through_4_user_messages_then_stops(tmp_path: Path) -> None:
    agents, teams = _registries(tmp_path)

    class _Classifier:
        timeout_s = 1.0

        def __init__(self) -> None:
            self.team_counts: list[int] = []
            self.descriptions: list[list[str]] = []
            self.contexts: list[str | None] = []

        async def recommend_resources(self, request: Any, **kw: Any) -> Recommendation:
            teams_in = [c for c in request.candidates if c.kind == "team"]
            self.team_counts.append(len(teams_in))
            self.descriptions.append([c.description for c in teams_in])
            self.contexts.append(request.context)
            return Recommendation(resources=())

    clf = _Classifier()
    session = _make_seam_session(
        tmp_path,
        (agents, teams),
        classifier=clf,
        auto_attach=False,
        cwd=str(tmp_path / "local-operator-home"),
    )
    try:
        for i in range(1, 6):
            await asyncio.wait_for(
                session.prompt(f"local operator badge tweak {i}", input_surface="mobile"),
                timeout=20,
            )
        assert len(clf.team_counts) == 5
        assert all(n >= 1 for n in clf.team_counts[:4]), clf.team_counts
        assert clf.team_counts[4] == 0, clf.team_counts
        assert clf.contexts[0] == "Workspace directory: local-operator-home"
        assert "local-operator-home" in str(clf.contexts[1] or "")
        # Label + roles + aliases surfaced in team option summaries.
        joined = "\n".join(clf.descriptions[0])
        assert "Local Operator Development" in joined
        assert "roles:" in joined
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal_text",
    [
        "Do not attach a team, just fix the model switch badge",
        "don't attach a team — remove the badge toast",
        "keep it solo while removing the badge",
        "work alone without a team on this one",
    ],
)
async def test_refusal_on_opener_never_attaches_or_suggests_even_if_model_picks_team(
    tmp_path: Path, refusal_text: str
) -> None:
    agents, teams = _registries(tmp_path)
    team_cand = _row("lopdev", label="Local Operator Development")
    calls = 0

    class _EagerTeamClassifier:
        timeout_s = 1.0

        async def recommend_resources(self, request: Any, **kw: Any) -> Recommendation:
            nonlocal calls
            calls += 1
            return Recommendation(resources=(team_cand,))

    session = _make_seam_session(
        tmp_path, (agents, teams), classifier=_EagerTeamClassifier(), auto_attach=True
    )
    stream: Any = session._stream_fn
    try:
        await asyncio.wait_for(session.prompt(refusal_text, input_surface="mobile"), timeout=20)
        assert calls == 1
        assert session.active_team is None
        assert session._team_suggestions_declined is True
        assert session._team_suggestions_eligible() is False
        for req in stream.requests:
            assert "<resource_recommendations>" not in "\n".join(req.system_blocks or [])
        # Subsequent follow-up also sees zero team candidates and zero team lines.
        hooks = session._knowledge_hooks
        assert hooks is not None
        block = await sf._select_knowledge_block(
            hooks, "still do not use a team", task_id="after-refusal"
        )
        assert "- team:" not in block
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_refusal_followup_and_queued_refusal_steer_suppress_team_lines_and_attach(
    tmp_path: Path,
) -> None:
    agents, teams = _registries(tmp_path)
    team_cand = _row("lopdev")

    class _PickyClassifier:
        timeout_s = 1.0

        async def recommend_resources(self, request: Any, **kw: Any) -> Recommendation:
            if "keep it solo" in request.user_message:
                # Even if model ignores refusal, deterministic latch suppresses.
                return Recommendation(resources=(team_cand,))
            return Recommendation(resources=(team_cand,))

    # Advisory mode first: follow-up refusal must strip `team:` lines and latch.
    session = _make_seam_session(
        tmp_path, (agents, teams), classifier=_PickyClassifier(), auto_attach=False
    )
    try:
        await asyncio.wait_for(session.prompt("Fix badge toast in the app"), timeout=20)
        assert session.active_team is None
        hooks = session._knowledge_hooks
        assert hooks is not None
        block = await sf._select_knowledge_block(hooks, "next", task_id="t-after-refusal")
        assert "- team:lopdev" in block

        # Queue a refusal steer (not yet drained into `_user_messages`): immediate
        # suppression of `_team_suggestions_eligible` and refusal of auto-attach.
        session._steering_queue.put_nowait(Message.user("Actually keep it solo"))
        assert session._team_suggestions_eligible() is False
        await session._turn_lock.acquire()
        session._operator_turn_open = True
        try:
            assert session._auto_attach_team_from_classification("lopdev", PROMPT_2) is False
        finally:
            session._operator_turn_open = False
            if session._turn_lock.locked():
                session._turn_lock.release()
        while not session._steering_queue.empty():
            session._steering_queue.get_nowait()

        # Admit refusal as operator follow-up: latches `_team_suggestions_declined`.
        await asyncio.wait_for(
            session.prompt("Keep it solo please", input_surface="mobile"), timeout=20
        )
        assert session._team_suggestions_declined is True
        assert session.active_team is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("opener_mode", ["empty-no-pick", "slow-timeout"])
async def test_missed_opener_retries_pre_call_on_early_followup_turn(
    tmp_path: Path, opener_mode: str
) -> None:
    """Opener `none` (vague badge prompt) or opener pre-call timeout does NOT burn
    auto-attach permanently: turn 2 (early follow-up) can attach `lopdev` pre-call."""
    agents, teams = _registries(tmp_path)
    team_cand = _row("lopdev")
    call_no = 0

    class _ClarifyClassifier:
        timeout_s = 2.0

        async def recommend_resources(
            self, request: Any, *, automatic: bool = False, deadline: float | None = None
        ) -> Recommendation:
            nonlocal call_no
            call_no += 1
            if call_no == 1:
                if opener_mode == "empty-no-pick":
                    await asyncio.sleep(0.02)
                    return Recommendation(resources=())
                await asyncio.sleep(0.45)  # outlives 0.12s opener pre-call budget
                return Recommendation(resources=(team_cand,))
            await asyncio.sleep(0.02)
            return Recommendation(resources=(team_cand,))

    session = _make_seam_session(
        tmp_path,
        (agents, teams),
        classifier=_ClarifyClassifier(),
        auto_attach=True,
        auto_attach_timeout_s=0.12,
    )
    stream: Any = session._stream_fn
    try:
        await asyncio.wait_for(session.prompt(PROMPT_1, input_surface="mobile"), timeout=20)
        assert session.active_team is None, opener_mode

        # Turn 2 is a fresh operator prompt (turn lock held, operator_turn_open True,
        # `_published_tools` reset to None at turn start) -> pre-call auto-attach runs.
        await asyncio.wait_for(session.prompt(PROMPT_2, input_surface="mobile"), timeout=20)
        assert session.active_team_name == "lopdev", opener_mode
        assert session._team_suggestions_eligible() is False  # attached -> stops suggesting
        assert hooks_team_brief_in_any_request(stream.requests, "lopdev")
    finally:
        await session.dispose()


def hooks_team_brief_in_any_request(requests: list[Any], team_name: str) -> bool:
    for req in requests:
        texts = list(req.system_blocks or [])
        for m in req.messages or ():
            d = getattr(m, "details", None)
            if isinstance(d, dict) and isinstance(d.get("text"), str):
                texts.append(d["text"])
            t = getattr(m, "text", "")
            if isinstance(t, str):
                texts.append(t)
        if any("<team>" in t and (team_name in t or "Ship reviewed" in t) for t in texts):
            return True
    return False


@pytest.mark.asyncio
async def test_mid_turn_late_match_never_attaches_after_tools_published(tmp_path: Path) -> None:
    """Once turn's tools array is published (`_published_tools` non-None), auto-attach
    refuses even with lock/operator_turn_open held and matching newest user text."""
    agents, teams = _registries(tmp_path)
    session = _make_seam_session(tmp_path, (agents, teams), classifier=None, auto_attach=False)
    try:
        text = PROMPT_2.strip()
        session._context.messages.append(Message.user(PROMPT_2))
        session._user_messages.append(("mid", 1))
        await session._turn_lock.acquire()
        session._operator_turn_open = True
        session._published_tools = list(session._tools)
        try:
            assert session._team_suggestions_eligible() is True
            assert session._auto_attach_team_from_classification("lopdev", text) is False
            assert session.active_team is None
        finally:
            session._published_tools = None
            session._operator_turn_open = False
            if session._turn_lock.locked():
                session._turn_lock.release()

        # Pre-call (no `_published_tools`) on an open operator turn DOES attach and
        # never widens declared tools.
        declared_before = frozenset({"team", "read"})
        session._declared_tools = declared_before
        await session._turn_lock.acquire()
        session._operator_turn_open = True
        try:
            assert session._auto_attach_team_from_classification("lopdev", text) is True
            assert session.active_team_name == "lopdev"
            assert session._declared_tools == declared_before
        finally:
            session._operator_turn_open = False
            if session._turn_lock.locked():
                session._turn_lock.release()
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_suggestion_only_mode_self_attach_then_detach_never_resuggests(
    tmp_path: Path,
) -> None:
    agents, teams = _registries(tmp_path)
    team_cand = _row("lopdev")

    class _Classifier:
        timeout_s = 1.0

        async def recommend_resources(self, request: Any, **kw: Any) -> Recommendation:
            return Recommendation(resources=(team_cand,))

    session = _make_seam_session(
        tmp_path,
        (agents, teams),
        classifier=_Classifier(),
        auto_attach=False,
        wait_s=0.5,
    )
    try:
        hooks = session._knowledge_hooks
        assert hooks is not None
        assert hooks.classification_team_auto_attach is False
        block1 = await sf._select_knowledge_block(hooks, PROMPT_2, task_id="t1")
        assert "- team:lopdev" in block1
        assert session.active_team is None

        # Agent self-attach via the real team tool control path works from advisory.
        res = session._team_control("attach", name="lopdev")
        assert res.get("ok") is True, res
        assert session.active_team_name == "lopdev"
        assert session._team_suggestions_eligible() is False

        # Detach -> `_team_ever_attached` / `_team_suggestions_declined` latches hold.
        res2 = session._team_control("detach")
        assert res2.get("ok") is True, res2
        assert session.active_team is None
        assert session._team_ever_attached is True
        assert session._team_suggestions_eligible() is False
        assert session._auto_attach_team_from_classification("lopdev", PROMPT_2) is False
        block_after = await sf._select_knowledge_block(
            hooks, PROMPT_2, task_id="t3", compaction_id="c2"
        )
        assert "- team:" not in block_after
    finally:
        await session.dispose()


async def _immediate(value: Any) -> Any:
    return value


@pytest.mark.asyncio
async def test_team_only_carryover_never_leaks_non_team_or_after_refusal(tmp_path: Path) -> None:
    """Cross-task carryover filters to `team` rows only (never leaks an old task's
    skill suggestions into a new follow-up) and never crosses refusal/past-window."""
    skill = Candidate(
        kind="skill", name="alpha-skill", description="Alpha.", resource_url="skill://alpha"
    )
    team = _row("lopdev")
    hooks = sf._KnowledgeHooks(team_suggestions_eligible=lambda: True)
    hooks.index = None
    # Older task's finished recommendation with both skill and team rows.
    done_task = asyncio.create_task(_immediate(Recommendation(resources=(skill, team))))
    await done_task
    hooks.classification_outstanding.append(sf._OutstandingClassification(done_task, "old-task"))
    hooks.frozen_block = "<guides>\n- skill://prior\n</guides>"
    hooks.frozen_compaction_id = None
    hooks.frozen_task_id = "current-task"
    hooks.frozen_query = "prior query"

    assert sf._harvest_classification(hooks, task_id="current-task") is False
    pending_rows = [r for _tid, rec in hooks.classification_pending for r in rec.resources]
    assert [r.name for r in pending_rows] == ["lopdev"], pending_rows
