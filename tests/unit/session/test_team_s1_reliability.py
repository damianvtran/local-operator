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
    AgentTool,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolContext,
    ToolResult,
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
    vendor_started = asyncio.Event()
    release_vendor = asyncio.Event()
    vendor_answered = asyncio.Event()
    loop = asyncio.get_running_loop()

    class _SlowClassifier:
        timeout_s = 0.55
        vertex_hint_enabled = False

        async def provider_available(self) -> bool:
            await asyncio.sleep(0.05)
            return True

        async def recommend_resources(
            self, request: Any, *, automatic: bool = False, deadline: float | None = None
        ) -> Recommendation:
            assert deadline is not None
            deadline_budgets.append((deadline - loop.time()) * 1000)
            seen_team_counts.append(sum(1 for c in request.candidates if c.kind == "team"))
            # Park on an event gate (not a wall sleep) until the test releases:
            # proving the pre-call leg returned while the vendor POST was still
            # in flight is causal and load-independent.
            vendor_started.set()
            await asyncio.wait_for(release_vendor.wait(), timeout=5.0)
            vendor_answered.set()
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

    # Prewarm lazy post-gather imports on throwaway hooks so one-time import
    # cost never pollutes the pre-call leg (MAJOR-3).
    await sf._select_knowledge_block(sf._KnowledgeHooks(), "warmup", task_id="warm")

    started = loop.time()
    block1 = await asyncio.wait_for(
        sf._select_knowledge_block(
            hooks, PROMPT_1, task_id="task-1", cwd=str(tmp_path / "local-operator-home")
        ),
        timeout=3.0,  # outer deadlock guard only (not a latency assertion)
    )
    opener_wait_ms = (loop.time() - started) * 1000
    print(f"S1_METRIC slow_preflight_pre_call_return_ms={opener_wait_ms:.1f}")
    # Causal proof of budget-bounded return: vendor POST had NOT answered yet.
    assert not vendor_answered.is_set(), "pre-call returned only after vendor answered"
    assert attach_calls == []
    assert "- team:" not in block1
    # Preflight itself outran the 0.15s pre-call window: no in-budget attach and
    # vendor is still in flight (shielded for late advisory harvest). An armed
    # window ran (`attempted=True`, `attempts=1` bounded — never blocks retry on
    # a later early clarification `task_id`).
    assert hooks.classification_team_auto_attach_attempted is True
    assert hooks.classification_team_auto_attach_attempts == 1
    assert hooks.classification_team_auto_attach_succeeded is False

    # Let shielded preflight finish and reach the vendor POST with its full budget.
    await asyncio.wait_for(vendor_started.wait(), timeout=5.0)
    assert deadline_budgets and deadline_budgets[0] >= 520, deadline_budgets
    assert build_count == 1, f"request must be built once, built {build_count} times"
    assert seen_team_counts and seen_team_counts[0] >= 1

    # Release and complete the shielded vendor call with its full budget intact.
    release_vendor.set()
    outstanding = [c.task for c in hooks.classification_outstanding]
    results = await asyncio.wait_for(
        asyncio.gather(*outstanding, return_exceptions=True), timeout=5.0
    )
    assert any(
        isinstance(r, Recommendation) and any(x.name == "lopdev" for x in r.resources)
        for r in results
    ), results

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
    tmp_path: Path, opener_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opener `none` (vague badge prompt) or opener pre-call timeout does NOT burn
    auto-attach permanently: turn 2 (early follow-up) can attach `lopdev` pre-call."""
    agents, teams = _registries(tmp_path)
    team_cand = _row("lopdev")
    release_opener = asyncio.Event()
    call_no = 0

    class _ClarifyClassifier:
        timeout_s = 2.0

        async def recommend_resources(
            self, request: Any, *, automatic: bool = False, deadline: float | None = None
        ) -> Recommendation:
            nonlocal call_no
            call_no += 1
            if call_no == 1 and opener_mode == "slow-timeout":
                # Park on an event gate until after turn 1's budget expires —
                # never relies on wall sleep duration vs budget races.
                await asyncio.wait_for(release_opener.wait(), timeout=5.0)
                return Recommendation(resources=(team_cand,))
            if call_no == 1 and opener_mode == "empty-no-pick":
                return Recommendation(resources=())
            return Recommendation(resources=(team_cand,))

    # Inline request build over in-memory fixture teams so pre-call retry
    # semantics never depend on `asyncio.to_thread` pool dispatch under host load.
    async def _inline_req(h: Any, q: str) -> Any:
        return sf._classification_request(h, q)

    monkeypatch.setattr(sf, "_classification_request_async", _inline_req)
    session = _make_seam_session(
        tmp_path,
        (agents, teams),
        classifier=_ClarifyClassifier(),
        auto_attach=True,
        auto_attach_timeout_s=0.5,
    )
    hooks = session._knowledge_hooks
    assert hooks is not None
    stream: Any = session._stream_fn
    try:
        await asyncio.wait_for(session.prompt(PROMPT_1, input_surface="mobile"), timeout=20)
        assert session.active_team is None, opener_mode

        if opener_mode == "slow-timeout":
            assert hooks.classification_team_auto_attach_attempts == 1
            release_opener.set()
            outstanding = [c.task for c in hooks.classification_outstanding]
            if outstanding:
                await asyncio.wait_for(
                    asyncio.gather(*outstanding, return_exceptions=True), timeout=5.0
                )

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


# ---------------------------------------------------------------------------
# Wave 1 review regressions (MAJOR-1 resume latches, MAJOR-2 steer budget burn,
# MINOR-1 refusal precision, NIT-1 alias lead dedupe)
# ---------------------------------------------------------------------------


class _EagerLopClassifier:
    """Fake vendor returning `lopdev` quickly, recording candidate counts per call."""

    timeout_s = 1.5

    def __init__(self) -> None:
        self.requests: list[Any] = []

    async def recommend_resources(self, request: Any, **kw: Any) -> Recommendation:
        self.requests.append(request)
        return Recommendation(resources=(_row("lopdev", label="Local Operator Development"),))


def _resume_seam(
    tmp_path: Path,
    registries: tuple[AgentRegistry, TeamRegistry],
    directory: str,
    classifier: Any,
    *,
    auto_attach: bool = True,
) -> Session:
    return _make_seam_session(
        tmp_path,
        registries,
        classifier=classifier,
        auto_attach=auto_attach,
        auto_attach_timeout_s=0.8,
        wait_s=0.4,
        directory=directory,
    )


def _assert_zero_team_surface_after_resume(session: Session, clf: _EagerLopClassifier) -> None:
    """Assert no team candidates offered and no visible `team:` lines post-resume."""
    for req in clf.requests:
        assert sum(1 for c in req.candidates if c.kind == "team") == 0
    vis = [line for block in session._visible_state_blocks() for line in block.splitlines()]
    assert not any(line.startswith("- team:") for line in vis), vis
    assert session.active_team is None and session.active_team_name == ""


@pytest.mark.asyncio
async def test_resume_preserves_opener_refusal_opt_out(tmp_path: Path) -> None:
    """(MAJOR-1a) Opener refusal -> dispose/resume -> still latched, 0 attach/lines."""
    registries = _registries(tmp_path)
    d = "resume_refuse"
    s1 = _resume_seam(tmp_path, registries, d, _EagerLopClassifier())
    try:
        await asyncio.wait_for(
            s1.prompt("Do not attach a team, just help with the local operator model badge"),
            timeout=20,
        )
        assert s1.active_team is None
        assert s1._team_suggestions_declined is True
        assert s1._team_suggestions_eligible() is False
    finally:
        await s1.dispose()

    clf2 = _EagerLopClassifier()
    s2 = _resume_seam(tmp_path, registries, d, clf2)
    try:
        assert s2._team_suggestions_declined is True, "refusal latch lost on resume"
        assert s2._team_suggestions_eligible() is False
        await asyncio.wait_for(
            s2.prompt("Now fix the local operator model switch badge toast"), timeout=20
        )
        _assert_zero_team_surface_after_resume(s2, clf2)
    finally:
        await s2.dispose()


@pytest.mark.asyncio
async def test_resume_preserves_attach_then_team_clear_no_resuggest(tmp_path: Path) -> None:
    """(MAJOR-1b) Attach -> `/team clear` (`attach_team(None)`) -> resume -> never re-attaches."""
    from local_operator.resume import read_team_suggestion_latches

    registries = _registries(tmp_path)
    d = "resume_clear"
    s1 = _resume_seam(tmp_path, registries, d, _EagerLopClassifier())
    try:
        await asyncio.wait_for(
            s1.prompt("Fix the model switch badge in the local operator app"), timeout=20
        )
        assert s1.active_team_name == "lopdev"
        # Exact `serving.py` `/team clear` call.
        s1.attach_team(None)
        assert s1.active_team is None
        assert s1._team_suggestions_declined is True
        ever, declined = read_team_suggestion_latches(tmp_path / d)
        assert ever and declined
    finally:
        await s1.dispose()

    clf2 = _EagerLopClassifier()
    s2 = _resume_seam(tmp_path, registries, d, clf2)
    try:
        assert s2._team_ever_attached is True and s2._team_suggestions_declined is True
        assert s2._team_suggestions_eligible() is False
        await asyncio.wait_for(
            s2.prompt("Now adjust the local operator mobile badge spacing"), timeout=20
        )
        _assert_zero_team_surface_after_resume(s2, clf2)
    finally:
        await s2.dispose()


@pytest.mark.asyncio
async def test_resume_preserves_tool_detach_no_resuggest(tmp_path: Path) -> None:
    """(MAJOR-1c) `team(op='detach')` -> resume -> never re-suggests or re-attaches."""
    registries = _registries(tmp_path)
    d = "resume_detach"
    s1 = _resume_seam(tmp_path, registries, d, _EagerLopClassifier())
    try:
        await asyncio.wait_for(s1.prompt("Build a local operator feature together"), timeout=20)
        assert s1.active_team_name == "lopdev"
        res = s1._team_control("detach")
        assert res.get("ok") is True, res
        assert s1.active_team is None
    finally:
        await s1.dispose()

    clf2 = _EagerLopClassifier()
    s2 = _resume_seam(tmp_path, registries, d, clf2)
    try:
        assert s2._team_ever_attached is True and s2._team_suggestions_declined is True
        assert s2._team_suggestions_eligible() is False
        await asyncio.wait_for(
            s2.prompt("Now adjust the local operator mobile badge spacing"), timeout=20
        )
        _assert_zero_team_surface_after_resume(s2, clf2)
    finally:
        await s2.dispose()


@pytest.mark.asyncio
async def test_resume_keeps_never_attached_never_refused_early_window(tmp_path: Path) -> None:
    """(MAJOR-1d) Never-attached/never-refused ≤4-message session keeps early window on resume."""
    registries = _registries(tmp_path)
    d = "resume_early_clean"

    class _NoneClassifier:
        timeout_s = 1.0

        async def recommend_resources(self, request: Any, **kw: Any) -> Recommendation:
            return Recommendation(resources=())

    s1 = _make_seam_session(
        tmp_path,
        registries,
        classifier=_NoneClassifier(),
        auto_attach=False,
        wait_s=0.2,
        directory=d,
    )
    try:
        await asyncio.wait_for(
            s1.prompt("Help me understand this stack trace in our app"), timeout=20
        )
        assert s1._team_ever_attached is False and s1._team_suggestions_declined is False
    finally:
        await s1.dispose()

    s2 = _make_seam_session(
        tmp_path,
        registries,
        classifier=_NoneClassifier(),
        auto_attach=False,
        wait_s=0.2,
        directory=d,
    )
    try:
        assert s2._team_ever_attached is False
        assert s2._team_suggestions_declined is False
        assert len(s2._user_messages) == 1
        assert s2._team_suggestions_eligible() is True
    finally:
        await s2.dispose()


@pytest.mark.asyncio
async def test_mid_turn_steers_do_not_burn_auto_attach_attempts_and_turn2_attaches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(MAJOR-2 / reviewer B8) Opener no-pick (attempts=1) + 2 mid-turn steers while
    turn 1 tools are published must leave attempts at 1 and pay stock `wait_s` (never
    wait out `teamAutoAttachTimeoutMs` on parked steers); fresh turn 2 then auto-attaches."""
    from local_operator import analytics

    # Analytics' process-global writer thread is unrelated and must not outlive
    # this test's isolated sessions.
    monkeypatch.setattr(analytics, "record_tool_call", lambda *args, **kwargs: None)
    OPENER = "opener vague question about UI polish"
    STEER_1 = "first mid-turn detail about the local operator app"
    STEER_2 = "second mid-turn detail about the local operator mobile surface"
    TURN_2 = "Now please change the model badge in local operator mobile app"

    steer_gates = [asyncio.Event(), asyncio.Event()]
    steer_answered = [False, False]
    steer_team_cand_counts: list[int] = []
    attempt_counts_at_steer_cls: list[int] = []

    tool_started = [asyncio.Event(), asyncio.Event()]
    tool_release = [asyncio.Event(), asyncio.Event()]
    probe_calls: list[str] = []

    async def _probe_exec(tool_call_id: str, *args: Any, **kwargs: Any) -> ToolResult:
        idx = len(probe_calls)
        probe_calls.append(tool_call_id)
        if idx < len(tool_started):
            tool_started[idx].set()
            await tool_release[idx].wait()
        return ToolResult(tool_call_id=tool_call_id, content=[TextContent(text="probe ok")])

    probe_tool = AgentTool(name="hold_probe", description="probe", execute=_probe_exec)
    registries = _registries(tmp_path)
    team_tool = build_team_tool(ToolContext(cwd=str(tmp_path), team_registry=registries[1]))
    assert team_tool is not None
    tools = [team_tool, build_read_tool(), probe_tool]
    s_ref = _make_seam_session(
        tmp_path,
        registries,
        classifier=None,
        auto_attach=True,
        auto_attach_timeout_s=0.8,
        wait_s=0.05,
        directory="b8_sess",
        tools=tools,
    )
    hooks_ref = s_ref._knowledge_hooks
    assert hooks_ref is not None

    class _B8Classifier:
        timeout_s = 1.0

        async def recommend_resources(self, request: Any, **kw: Any) -> Recommendation:
            q = str(getattr(request, "user_message", "") or "")
            pick = _row("lopdev", label="Local Operator Development")
            if STEER_1 in q or STEER_2 in q:
                idx = 0 if STEER_1 in q else 1
                attempt_counts_at_steer_cls.append(
                    hooks_ref.classification_team_auto_attach_attempts
                )
                steer_team_cand_counts.append(
                    sum(1 for c in request.candidates if c.kind == "team")
                )
                await asyncio.wait_for(steer_gates[idx].wait(), timeout=10.0)
                steer_answered[idx] = True
                return Recommendation(resources=(pick,))
            if OPENER in q:
                return Recommendation(resources=())
            return Recommendation(resources=(pick,))

    step3_snap: dict[str, Any] = {}

    class _Script:
        def __init__(self) -> None:
            self.n = 0

        def __call__(self, request: Any, signal: Any) -> Any:
            self.n += 1
            n = self.n

            async def gen():
                if n in (1, 2):
                    yield StreamToolCallDelta(
                        index=0, id=f"probe-{n}", name="hold_probe", argument_delta="{}"
                    )
                    yield StreamEndEvent(stop_reason="toolUse")
                    return
                if n == 3:
                    step3_snap.update(
                        attempts=hooks_ref.classification_team_auto_attach_attempts,
                        published_tools_none=s_ref._published_tools is None,
                        steer_answered=list(steer_answered),
                    )
                yield StreamTextDelta(delta="done")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    s_ref._stream_fn = _Script()
    hooks_ref.classifier = _B8Classifier()
    hooks_ref.index = None

    # _B8Classifier closure reads `session` — bind it to this session.
    try:
        t1 = asyncio.create_task(s_ref.prompt(OPENER, input_surface="mobile"))
        try:
            await asyncio.wait_for(tool_started[0].wait(), timeout=10)
            assert s_ref._published_tools is not None, "model call #1 must have published tools"
            assert hooks_ref.classification_team_auto_attach_attempts == 1
            s_ref.steer(STEER_1, message_id="b8-s1", delivery="queue")
            tool_release[0].set()

            await asyncio.wait_for(tool_started[1].wait(), timeout=10)
            assert s_ref._published_tools is not None
            assert (
                hooks_ref.classification_team_auto_attach_attempts == 1
            ), "steer 1 burned auto-attach attempt"
            assert not steer_answered[0], "steer 1 pre-call waited for parked vendor answer"
            s_ref.steer(STEER_2, message_id="b8-s2", delivery="queue")
            tool_release[1].set()

            await asyncio.wait_for(t1, timeout=15)
        finally:
            tool_release[0].set()
            tool_release[1].set()
            if not t1.done():
                t1.cancel()
                await asyncio.gather(t1, return_exceptions=True)

        assert step3_snap, "model call #3 never ran"
        assert step3_snap["attempts"] == 1
        assert step3_snap["published_tools_none"] is False  # mid-turn model call #3
        assert step3_snap["steer_answered"] == [False, False], step3_snap
        assert hooks_ref.classification_team_auto_attach_attempts == 1
        assert s_ref.active_team is None
        assert len(s_ref._user_messages) >= 3
        # Early-window team candidates were STILL offered to steer's classifier
        # so late advisory `team:` lines work without auto-attach.
        assert steer_team_cand_counts and all(n >= 1 for n in steer_team_cand_counts[:2])

        # Let parked steer classifications finish & drain cleanly before turn 2.
        steer_gates[0].set()
        steer_gates[1].set()
        outstanding = [c.task for c in hooks_ref.classification_outstanding]
        if outstanding:
            await asyncio.wait_for(
                asyncio.gather(*outstanding, return_exceptions=True), timeout=5.0
            )

        # Fresh turn 2 at clean pre-call boundary auto-attaches `lopdev` (attempts=2).
        await asyncio.wait_for(s_ref.prompt(TURN_2, input_surface="mobile"), timeout=15)
        assert s_ref.active_team_name == "lopdev", (
            "turn 2 failed to auto-attach after steers; "
            f"attempts={hooks_ref.classification_team_auto_attach_attempts}"
        )
        assert hooks_ref.classification_team_auto_attach_attempts == 2
        assert hooks_ref.classification_team_auto_attach_succeeded is True
    finally:
        steer_gates[0].set()
        steer_gates[1].set()
        await s_ref.dispose()


@pytest.mark.parametrize(
    "text",
    [
        "I have no teams yet, how do I create one for local-operator?",
        "Why do I have no teams configured?",
        "work alone on this branch without creating a PR",
        "Explain how teams work when working alone in a repo",
    ],
)
@pytest.mark.asyncio
async def test_non_refusal_team_questions_do_not_latch_declined(tmp_path: Path, text: str) -> None:
    from local_operator.session.session import _is_team_refusal_text

    assert _is_team_refusal_text(text) is False
    registries = _registries(tmp_path)
    s = _make_seam_session(
        tmp_path,
        registries,
        classifier=_EagerLopClassifier(),
        auto_attach=False,
        directory="neg-refuse",
    )
    try:
        await asyncio.wait_for(s.prompt(text), timeout=20)
        assert s._team_suggestions_declined is False
        assert s._team_suggestions_eligible() is True
    finally:
        await s.dispose()


@pytest.mark.parametrize(
    "text",
    [
        "Do not attach a team",
        "keep it solo",
        "don't use a team",
        "work without a team",
    ],
)
@pytest.mark.asyncio
async def test_real_refusals_latch_declined_on_real_session(tmp_path: Path, text: str) -> None:
    from local_operator.session.session import _is_team_refusal_text

    assert _is_team_refusal_text(text) is True
    registries = _registries(tmp_path)
    s = _make_seam_session(
        tmp_path,
        registries,
        classifier=_EagerLopClassifier(),
        auto_attach=True,
        directory="pos-refuse",
    )
    try:
        await asyncio.wait_for(s.prompt(text), timeout=20)
        assert s._team_suggestions_declined is True
        assert s._team_suggestions_eligible() is False
        assert s.active_team is None
    finally:
        await s.dispose()


def test_team_summary_no_alias_lead_duplication_when_label_redundant() -> None:
    from local_operator.classification.context import candidate_line

    mkt = SimpleNamespace(
        name="marketing",
        label="Marketing",  # compact-equal to name -> omitted by _team_label_and_aliases
        aliases=["growth", "paid-social"],
        description="Runs paid campaigns and lifecycle programs.",
        manager="manager",
        members=[SimpleNamespace(role="copywriter", kind="agent", count=1)],
    )
    summary = sf._team_summary(mkt)
    assert not summary.startswith("growth"), summary
    assert summary.startswith("Runs paid campaigns"), summary
    cand = sf._team_candidates_from_teams((mkt,))[0]
    line = candidate_line(cand)
    assert line.count("growth") == 1, line
    assert "(aka growth, paid-social)" in line, line


# ---------------------------------------------------------------------------
# 7. Fork (`fork_session`) carries durable latches (MAJOR-4)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fork_after_attach_then_team_clear_preserves_opt_out(tmp_path: Path) -> None:
    from local_operator.fork import fork_session
    from local_operator.resume import (
        TEAM_SUGGESTION_LATCH_SIDECAR_NAME,
        read_team_suggestion_latches,
    )

    registries = _registries(tmp_path)
    s1 = _make_seam_session(
        tmp_path,
        registries,
        classifier=_EagerLopClassifier(),
        auto_attach=False,
        wait_s=0.4,
        directory="sessions/p-fork-clear",
    )
    try:
        await asyncio.wait_for(s1.prompt("Start looking at the model switch badge"), timeout=20)
        res = s1._team_control("attach", name="lopdev")
        assert res.get("ok") is True, res
        assert s1.active_team_name == "lopdev"
        # `/team clear` ends in `attach_team(None)`; test both the direct method and
        # verify explicit user clear sets the declined latch synchronously on disk.
        s1.attach_team(None)
        assert s1._team_suggestions_declined is True
        assert read_team_suggestion_latches(tmp_path / "sessions" / "p-fork-clear") == (True, True)
    finally:
        await s1.dispose()

    fork_id = fork_session(tmp_path, "p-fork-clear")
    fork_dir = tmp_path / "sessions" / fork_id
    assert (fork_dir / TEAM_SUGGESTION_LATCH_SIDECAR_NAME).is_file()

    clf = _EagerLopClassifier()
    s_fork = _make_seam_session(
        tmp_path,
        registries,
        classifier=clf,
        auto_attach=True,
        auto_attach_timeout_s=0.8,
        wait_s=0.4,
        directory=f"sessions/{fork_id}",
    )
    try:
        # Within early-window user-message count (so only the latch blocks auto-attach).
        assert len(s_fork._user_messages) <= 4
        assert s_fork._team_suggestions_declined is True
        assert s_fork._team_ever_attached is True
        assert s_fork._team_suggestions_eligible() is False
        await asyncio.wait_for(
            s_fork.prompt("Now fix the local operator mobile model badge"), timeout=20
        )
        _assert_zero_team_surface_after_resume(s_fork, clf)
    finally:
        await s_fork.dispose()


@pytest.mark.asyncio
async def test_fork_after_team_tool_detach_preserves_opt_out(tmp_path: Path) -> None:
    from local_operator.fork import fork_session

    registries = _registries(tmp_path)
    s1 = _make_seam_session(
        tmp_path,
        registries,
        classifier=_EagerLopClassifier(),
        auto_attach=False,
        wait_s=0.4,
        directory="sessions/p-fork-detach",
    )
    try:
        await asyncio.wait_for(s1.prompt("Start looking at the mobile app UI"), timeout=20)
        assert s1._team_control("attach", name="lopdev").get("ok") is True
        # Real agent `team(op='detach')` control handler path.
        res = s1._team_control("detach")
        assert res.get("ok") is True, res
        assert s1.active_team is None
        assert s1._team_suggestions_declined is True
        assert s1._team_ever_attached is True
    finally:
        await s1.dispose()

    fork_id = fork_session(tmp_path, "p-fork-detach")
    clf = _EagerLopClassifier()
    s_fork = _make_seam_session(
        tmp_path,
        registries,
        classifier=clf,
        auto_attach=True,
        auto_attach_timeout_s=0.8,
        wait_s=0.4,
        directory=f"sessions/{fork_id}",
    )
    try:
        assert len(s_fork._user_messages) <= 4
        assert s_fork._team_suggestions_declined is True
        assert s_fork._team_suggestions_eligible() is False
        await asyncio.wait_for(s_fork.prompt("Now update the local operator app UI"), timeout=20)
        _assert_zero_team_surface_after_resume(s_fork, clf)
    finally:
        await s_fork.dispose()


# ---------------------------------------------------------------------------
# 8. Cold-preflight fairness: the armed window also anchors at the vendor phase
#    start, so a cold credential probe + roster build cannot starve auto-attach
# ---------------------------------------------------------------------------

#: Preflight shape replayed from the live cold `lop exec` opener (0.136.0): a
#: cold credential probe + roster build spends > teamAutoAttachTimeoutMs before
#: the vendor POST is even sent; the vendor then answers ~0.65-0.92 s later.
_COLD_PROBE_S = 0.30
_COLD_REQUEST_S = 0.20
_COLD_VENDOR_S = 0.02
_COLD_TEAM_TIMEOUT_S = 0.30


def _cold_team_registry() -> SimpleNamespace:
    return SimpleNamespace(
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


class _ColdPreflightClassifier:
    """Shipped-service-shaped seam: slow cold probe, then a slow vendor answer.

    ``vertex_hint_enabled`` is a bool so ``_classification_recommendation``
    treats this as the real routing seam (admission-anchored preflight deadline
    + fresh vendor-phase ``timeout_s`` budget), and ``provider_available`` costs
    what the live cold credential-store probe costs. ``timeout_s`` sits above
    the live 1500 ms so a loaded host's sleep stretch cannot turn the preflight
    into a preflight-timeout (it is not the quantity under test).
    """

    timeout_s = 3.0
    vertex_hint_enabled = False

    def __init__(self, resources: tuple[Any, ...]) -> None:
        self.resources = resources
        self.requests: list[Any] = []

    async def provider_available(self) -> bool:
        await asyncio.sleep(_COLD_PROBE_S)
        return True

    async def recommend_resources(
        self, request: Any, *, automatic: bool = False, deadline: float | None = None
    ) -> Recommendation:
        self.requests.append(request)
        await asyncio.sleep(_COLD_VENDOR_S)
        return Recommendation(resources=self.resources)


def _slow_request_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the off-loop roster build cost what a cold prefetch/discovery costs."""
    real_async_req = sf._classification_request_async

    async def _slow_request(hooks: Any, query: str, **kw: Any) -> Any:
        await asyncio.sleep(_COLD_REQUEST_S)
        return await real_async_req(hooks, query, **kw)

    monkeypatch.setattr(sf, "_classification_request_async", _slow_request)


@pytest.mark.asyncio
async def test_cold_preflight_outlasting_admission_window_still_attaches_pre_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight (0.50 s) outruns the admission-anchored window (0.30 s); the
    vendor answers right after preflight (0.52 s). Pre-fix the wait expired at
    0.30 s and the turn went out unteamed; the window re-anchors at the vendor
    phase start (0.50 s + 0.30 s), so the answer attaches in-budget and no
    ``team:`` advisory line is left behind."""
    team = _row("lopdev", label="Local Operator Development")
    loop = asyncio.get_running_loop()
    assert (
        _COLD_PROBE_S + _COLD_REQUEST_S > _COLD_TEAM_TIMEOUT_S
    ), "preflight must outlast the admission window"
    assert _COLD_PROBE_S + _COLD_REQUEST_S + _COLD_VENDOR_S < (
        _COLD_PROBE_S + _COLD_REQUEST_S + _COLD_TEAM_TIMEOUT_S
    )
    assert (
        _COLD_PROBE_S + _COLD_REQUEST_S + _COLD_VENDOR_S > _COLD_TEAM_TIMEOUT_S
    ), "answer lands after the old window"
    _slow_request_build(monkeypatch)

    attach_calls: list[str] = []
    # Mirrors Session._team_suggestions_eligible: the probe reads the live
    # attachment state, so an attached session stops advertising `team:` lines.
    hooks = sf._KnowledgeHooks(
        team_registry=_cold_team_registry(),
        team_suggestions_eligible=lambda: not attach_calls,
    )
    hooks.index = None
    hooks.classifier = _ColdPreflightClassifier((team,))
    hooks.classification_wait_s = 0.05
    hooks.classification_team_auto_attach = True
    hooks.classification_team_auto_attach_timeout_s = _COLD_TEAM_TIMEOUT_S

    def _attach(name: str, q: str) -> bool:
        attach_calls.append(name)
        return True

    hooks.team_auto_attach = _attach

    # Prewarm lazy post-gather imports on throwaway hooks so first-import cost
    # never pollutes the measured pre-call leg (same as the slow-preflight test).
    await sf._select_knowledge_block(sf._KnowledgeHooks(), "warmup", task_id="warm")

    started = loop.time()
    block = await asyncio.wait_for(
        sf._select_knowledge_block(hooks, "delay in the system", task_id="cold-preflight-1"),
        timeout=5.0,
    )
    elapsed_ms = (loop.time() - started) * 1000
    assert attach_calls == ["lopdev"]
    assert hooks.classification_team_auto_attach_succeeded is True
    assert hooks.classification_team_auto_attach_attempted is True
    assert hooks.classification_team_auto_attach_attempts == 1
    assert "- team:" not in block, "attached → advisory team line suppressed"
    # Bounded: preflight is capped by `timeoutMs` from admission and the
    # re-anchored window adds at most teamAutoAttachTimeoutMs, plus slack —
    # never an unbounded wait for a stalled vendor.
    bound_ms = (_ColdPreflightClassifier.timeout_s + _COLD_TEAM_TIMEOUT_S) * 1000 + 500
    assert elapsed_ms < bound_ms, f"extended window must stay bounded, got {elapsed_ms:.1f} ms"
    # The extension never shortens the admission-anchored path: the attach
    # cannot happen before the preflight it waited for has completed.
    assert elapsed_ms >= (_COLD_PROBE_S + _COLD_REQUEST_S) * 1000


@pytest.mark.asyncio
async def test_agent_started_cold_session_attaches_before_model_call_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``lop exec --workstream`` (agent-workstream) shape end to end through
    a real ``Session.prompt``: cold slow probe + cold roster build, then a team
    pick. The opener attaches ``lopdev`` pre-call, so model call #1's frozen
    ``system_blocks`` already carry ``<team>`` and there is one model request."""
    agents, teams = _registries(tmp_path)
    team_cand = _row("lopdev", label="Local Operator Development")
    _slow_request_build(monkeypatch)
    classifier = _ColdPreflightClassifier((team_cand,))
    session = _make_seam_session(
        tmp_path,
        (agents, teams),
        classifier=classifier,
        auto_attach=True,
        auto_attach_timeout_s=_COLD_TEAM_TIMEOUT_S,
        wait_s=0.05,
        cwd=str(tmp_path / "local-operator-home"),
    )
    stream: Any = session._stream_fn
    try:
        await asyncio.wait_for(
            session.prompt("You own the Radient Cloud startup-latency workstream"),
            timeout=20,
        )
        hooks = session._knowledge_hooks
        assert hooks is not None
        assert session.active_team_name == "lopdev"
        assert hooks.classification_team_auto_attach_succeeded is True
        assert hooks.classification_team_auto_attach_attempts == 1
        assert len(classifier.requests) == 1, "request built and sent exactly once"
        assert len(stream.requests) == 1, "one model call — attach landed before it"
        assert "<team>" in "\n".join(stream.requests[0].system_blocks or ())
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_out", ["auto_attach_false", "declined_latch"])
async def test_explicit_opt_out_stays_unteamed_and_never_extends_the_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opt_out: str
) -> None:
    """Advisory-mode opt-outs (``teamAutoAttach: false`` / a declined latch)
    keep the stock ``waitMs``: a slow cold preflight neither attaches nor
    extends the wait, and the late team pick stays advisory only.

    Deterministic, load-independent: the cold probe is parked on a gate rather
    than a wall-clock sleep, so the opt-out turn can only return while the
    shielded classification call is demonstrably still parked at
    ``provider_available`` (never at the vendor). Releasing the gate afterwards
    proves the late team pick stays advisory.
    """
    agents, teams = _registries(tmp_path)
    team_cand = _row("lopdev", label="Local Operator Development")
    probe_entered = asyncio.Event()
    release_probe = asyncio.Event()

    class _GatedPreflightClassifier(_ColdPreflightClassifier):
        timeout_s = 5.0

        async def provider_available(self) -> bool:
            probe_entered.set()
            await release_probe.wait()
            return True

    _slow_request_build(monkeypatch)
    classifier = _GatedPreflightClassifier((team_cand,))
    auto_attach = opt_out != "auto_attach_false"
    session = _make_seam_session(
        tmp_path,
        (agents, teams),
        classifier=classifier,
        auto_attach=auto_attach,
        auto_attach_timeout_s=_COLD_TEAM_TIMEOUT_S if auto_attach else 0.0,
        wait_s=0.05,
        cwd=str(tmp_path / "local-operator-home"),
    )
    hooks = session._knowledge_hooks
    assert hooks is not None
    if opt_out == "declined_latch":
        hooks.team_suggestions_eligible = lambda: False
    try:
        await asyncio.wait_for(
            session.prompt("You own the Radient Cloud startup-latency workstream"),
            timeout=20,
        )
        # Causal proof the opt-out turn rode the stock waitMs without waiting
        # for the cold preflight: the prompt returned while the shielded call
        # is parked at the gated probe, so the vendor phase was never reached.
        await asyncio.wait_for(probe_entered.wait(), timeout=5.0)
        assert not release_probe.is_set()
        outstanding = [call.task for call in hooks.classification_outstanding]
        assert outstanding and not all(task.done() for task in outstanding)
        assert classifier.requests == [], "opt-out turn waited for the vendor phase"
        assert hooks.classification_team_auto_attach_attempted is False
        assert session.active_team is None
        # Release the gate: the shielded call now runs to completion with its
        # team pick, and it still never attaches.
        release_probe.set()
        await asyncio.wait_for(asyncio.gather(*outstanding, return_exceptions=True), timeout=5.0)
        assert len(classifier.requests) == 1, "released call never reached the vendor"
        assert session.active_team is None
        assert not session.active_team_name
        assert hooks.classification_team_auto_attach_succeeded is False
    finally:
        release_probe.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_abort_still_wins_during_the_extended_post_preflight_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``session.abort()`` (Esc/Stop) ends the EXTENDED window promptly too: a
    waiting turn inside ``vendor_start + teamAutoAttachTimeoutMs`` returns
    without attaching, cancels the inner call, and leaves no outstanding task."""
    from local_operator.harness.types import AbortSignal

    team = _row("lopdev", label="Local Operator Development")
    loop = asyncio.get_running_loop()
    sig = AbortSignal()
    vendor_started = asyncio.Event()
    abort_window_s = 0.5
    probe_s = 0.8
    assert probe_s > abort_window_s, "probe must outlast the admission window"

    class _ColdNeverClassifier(_ColdPreflightClassifier):
        timeout_s = 5.0

        async def provider_available(self) -> bool:
            await asyncio.sleep(probe_s)
            return True

        async def recommend_resources(
            self, request: Any, *, automatic: bool = False, deadline: float | None = None
        ) -> Recommendation:
            self.requests.append(request)
            vendor_started.set()
            await asyncio.sleep(30.0)
            return Recommendation(resources=(team,))

    hooks = sf._KnowledgeHooks(
        team_registry=_cold_team_registry(), team_suggestions_eligible=lambda: True
    )
    hooks.index = None
    hooks.classifier = _ColdNeverClassifier((team,))
    hooks.classification_wait_s = 0.02
    hooks.classification_team_auto_attach = True
    hooks.classification_team_auto_attach_timeout_s = abort_window_s
    calls: list[str] = []
    hooks.team_auto_attach = lambda name, q: bool(calls.append(name))
    hooks.team_auto_attach_abort_signal = lambda: sig

    await sf._select_knowledge_block(sf._KnowledgeHooks(), "warmup", task_id="warm")
    started = loop.time()
    wait_task = asyncio.create_task(
        sf._classification_recommendation(hooks, "delay in the system", task_id="cold-abort")
    )
    try:
        await asyncio.wait_for(vendor_started.wait(), timeout=5.0)
        # The probe slept past the admission-anchored window (probe_s >
        # abort_window_s), so reaching the vendor phase at all means the wait
        # is now in the re-anchored window (vendor_start + abort_window_s).
        assert loop.time() - started >= abort_window_s
        assert hooks.classification_team_auto_attach_attempted is True
        assert not wait_task.done(), "turn ended before the abort raced the extended window"
        t_abort = loop.time()
        sig.abort("user-esc")
        result = await asyncio.wait_for(wait_task, timeout=2.0)
        abort_ms = (loop.time() - t_abort) * 1000
        assert result is None and abort_ms < 200.0, f"abort took {abort_ms:.1f} ms"
        assert calls == []
        assert hooks.classification_outstanding == []
    finally:
        if not wait_task.done():
            wait_task.cancel()
            await asyncio.gather(wait_task, return_exceptions=True)
        for call in list(hooks.classification_outstanding):
            call.task.cancel()
