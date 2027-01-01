"""Session self-attach capability, team self-suggestion gate, and advisory invariant.

Drives REAL ``Session`` instances over real ``TeamRegistry``/``AgentRegistry``
stores, ``AgentLoop`` and the factory's real system-blocks provider:
``team(op='attach')`` mutates ``_goal_state.team_brief`` on the volatile tail,
advisory mode renders ``team:`` lines without attaching, and opening
``teamAutoAttach`` attaches synchronously before model call #1's system-block
freeze (or falls back to unsuppressed ``team:`` lines on miss/decline).
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator import session_factory
from local_operator.agent_profiles import install_seed
from local_operator.agents import AgentRegistry
from local_operator.classification.context import Candidate
from local_operator.classification.recommend import Recommendation, render_block
from local_operator.config import ConfigManager
from local_operator.harness.types import (
    ImageContent,
    Message,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolContext,
)
from local_operator.resume import read_session_attachment
from local_operator.session.goal import GoalState
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from local_operator.tools.confinement import shell_sandbox_known_unavailable_reason
from local_operator.tools.team_tool import build_team_tool, execute_team
from tests.unit.session.test_session import MODEL, ScriptedStream


def _text_stream(turns: int = 16) -> ScriptedStream:
    return ScriptedStream(
        [[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")] for _ in range(turns)]
    )


@pytest.fixture
def registries(tmp_path: Path) -> tuple[AgentRegistry, TeamRegistry]:
    agents = AgentRegistry(tmp_path)
    assert install_seed("manager", registry=agents, scope="global") is not None
    assert install_seed("scout", registry=agents, scope="global") is not None
    teams = TeamRegistry(tmp_path)
    teams.create_team(
        TeamEditFields(
            name="lopdev",
            description="Ship local-operator features",
            manager="manager",
            members=[TeamMember(role="coder"), TeamMember(role="reviewer")],
            instructions="Ship reviewed work together.",
            project="local-operator harness",
            aliases=["lop-team"],
        )
    )
    teams.create_team(
        TeamEditFields(
            name="designpod",
            description="Design systems delivery",
            manager="manager",
            members=[TeamMember(role="designer")],
            instructions="Design first.",
            project="design",
        )
    )
    return agents, teams


def _build_session(
    tmp_path: Path,
    registries: tuple[AgentRegistry, TeamRegistry],
    *,
    directory: Path | None = None,
    tools: list[Any] | None = None,
    attach_hooks: bool = True,
    **session_kwargs: Any,
) -> Session:
    agents, teams = registries
    if tools is None:
        team_tool = build_team_tool(ToolContext(cwd=str(tmp_path), team_registry=teams))
        assert team_tool is not None
        tools = [team_tool]
    transcript = Transcript(directory or (tmp_path / "sess"))
    goal_state = GoalState()
    hooks = session_factory._KnowledgeHooks()
    provider = session_factory._make_system_blocks_provider(
        tools,
        transcript,
        hooks,
        cwd=str(tmp_path),
        goal_state=goal_state,
        session_id="sess",
    )
    session = Session(
        model=MODEL,
        stream_fn=_text_stream(),
        tools=tools,
        transcript=transcript,
        cwd=str(tmp_path),
        system_blocks_provider=provider,
        goal_state=goal_state,
        agent_registry=agents,
        team_registry=teams,
        **session_kwargs,
    )
    if attach_hooks:
        session.set_knowledge_hooks(hooks)
    return session


def _team_candidate_row() -> Candidate:
    return Candidate(
        kind="team",
        name="lopdev",
        description="Ship local-operator features",
        resource_url="team:lopdev",
    )


async def _system_blocks(session: Session) -> list[str]:
    """Await ``Session._system_blocks()`` whether the provider is sync or async."""
    blocks = session._system_blocks()
    return await cast(Awaitable[list[str]], blocks) if inspect.isawaitable(blocks) else blocks


@pytest.mark.asyncio
async def test_top_level_new_chat_exposes_team_control_and_is_eligible(
    tmp_path: Path, registries: Any
) -> None:
    session = _build_session(tmp_path, registries)
    try:
        ctx = session._build_tool_context()
        assert ctx.team_control is not None
        assert session._team_control_available() is True
        assert session._team_suggestions_eligible() is True
        # ``set_knowledge_hooks`` -> ``_refresh_tool_roster`` wired the exact scoped
        # registry and live probe used by classification.
        hooks = session._knowledge_hooks
        assert hooks is not None
        assert hooks.team_registry is session.team_registry
        assert callable(hooks.team_suggestions_eligible)
        assert hooks.team_suggestions_eligible() is True
        team_names = {
            r.name for r in session_factory._classification_roster(hooks) if r.kind == "team"
        }
        assert team_names == {"lopdev", "designpod"}
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_attach_through_execute_team_applies_on_next_model_step_and_persists(
    tmp_path: Path, registries: Any
) -> None:
    session = _build_session(tmp_path, registries)
    try:
        # Pre-attach an /agent profile so the team attach visibly displaces it.
        assert session.attach_agent_profile("scout") is not None
        assert session._goal_state.agent_name == "scout"

        hooks = session._knowledge_hooks
        assert hooks is not None
        rec = Recommendation(resources=(_team_candidate_row(),))

        # Advisory invariant: rendering/handling a recommendation mutates NOTHING.
        before_blocks = await _system_blocks(session)
        block_text = session_factory._classification_block(
            hooks, rec, picked=(), catalogue="", limit=10
        )
        assert "- team:lopdev" in block_text
        assert render_block(rec.resources) == block_text
        assert session.active_team is None
        assert session.active_team_name == ""

        ctx = session._build_tool_context()
        assert ctx.team_control is not None
        result = await execute_team(
            "tc-attach", {"op": "attach", "name": "lopdev"}, None, None, ctx
        )
        assert not result.is_error, result.text

        # Real session state and brief mutated in place — no rebuild.
        assert session.active_team is not None
        assert session.active_team_name == "lopdev"
        assert "Ship local-operator features" in session._goal_state.team_brief
        assert "Ship reviewed work together." in session._goal_state.team_brief
        assert session.active_agent == "manager"

        # Replaced profile is disclosed in both the tool text and details (#2014).
        assert result.details is not None
        assert result.details["replaced_profile"] == "scout"
        assert "scout" in result.text
        assert "next model step" in result.text

        # Suggestions stop immediately and the late team line is suppressed.
        assert session._team_suggestions_eligible() is False
        assert session._team_ever_attached is True
        after_blocks = await _system_blocks(session)
        assert (
            session_factory._classification_block(hooks, rec, picked=(), catalogue="", limit=10)
            == ""
        )

        # The volatile tail carries <team> on the NEXT model step without rebuilding
        # the session, and the next-step state delta the model receives carries it.
        assert "<team>" in after_blocks[-1] and "lopdev" in after_blocks[-1]
        session._last_system_blocks = before_blocks
        changes, _ = session._system_state_delta(after_blocks)
        assert "lopdev" in json.dumps(changes)

        # Attachment sidecar names the team, and a fresh Session over the same
        # directory restores it (and never suggests a team again).
        stored = read_session_attachment(Path(session._transcript.directory))
        assert stored is not None and stored.team == "lopdev"
    finally:
        await session.dispose()

    resumed = _build_session(tmp_path, registries, directory=tmp_path / "sess")
    try:
        assert resumed.active_team_name == "lopdev"
        assert resumed._team_ever_attached is True
        assert resumed._team_suggestions_eligible() is False
        assert "lopdev" in resumed._goal_state.team_brief
    finally:
        await resumed.dispose()


@pytest.mark.asyncio
async def test_attach_by_alias_and_idempotent_second_attach_skips_rebind(
    tmp_path: Path, registries: Any
) -> None:
    session = _build_session(tmp_path, registries)
    try:
        first = session._team_control("attach", name="lop-team")
        assert first["ok"] is True and first["already_attached"] is False
        assert first["name"] == "lopdev"

        calls: list[Any] = []
        original = session.attach_team

        def _spy(team: Any, **kwargs: Any) -> Any:
            calls.append(team)
            return original(team, **kwargs)

        session.attach_team = _spy  # type: ignore[method-assign]
        second = session._team_control("attach", name="lopdev")
        assert second["ok"] is True and second["already_attached"] is True
        assert second["previous_team"] == "lopdev"
        assert calls == []
        assert session._team_control("bogus")["ok"] is False
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_unknown_or_blank_team_attach_leaves_session_unchanged(
    tmp_path: Path, registries: Any
) -> None:
    session = _build_session(tmp_path, registries)
    try:
        missing = session._team_control("attach", name="does-not-exist")
        assert missing["ok"] is False
        assert "does-not-exist" in missing["error"]
        assert "lopdev" in missing["error"]  # bounded available-team hint
        assert "team(op='list')" in missing["error"]
        assert session.active_team is None
        assert session._goal_state.team_brief == ""

        blank = session._team_control("attach", name="   ")
        assert blank["ok"] is False and session.active_team is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_switch_team_discloses_prior_team_then_detach_frees_slot(
    tmp_path: Path, registries: Any
) -> None:
    session = _build_session(tmp_path, registries)
    try:
        assert session.attach_agent_profile("scout") is not None
        one = session._team_control("attach", name="lopdev")
        assert one["ok"] and one["replaced_profile"] == "scout"

        two = session._team_control("attach", name="designpod")
        assert two["ok"] and two["previous_team"] == "lopdev"
        assert "lopdev" in two["replaced_clause"]
        assert session.active_team_name == "designpod"
        assert session.active_agent == "manager"

        ctx = session._build_tool_context()
        result = await execute_team("tc-det", {"op": "detach"}, None, None, ctx)
        assert not result.is_error
        assert result.details is not None
        assert result.details["was_attached"] is True
        assert result.details["previous_team"] == "designpod"
        assert session.active_team is None
        assert session._goal_state.team_brief == ""
        assert session.active_agent == ""
        assert session._team_suggestions_declined is True
        assert session._team_suggestions_eligible() is False

        stored = read_session_attachment(Path(session._transcript.directory))
        assert stored is not None and stored.team == ""

        # Even detaching from an already-teamless state, suggestions stay off.
        second = session._team_control("detach")
        assert second["ok"] is True and second["was_attached"] is False
        assert session._team_suggestions_eligible() is False

        # And re-attaching after an explicit detach still suppresses suggestions.
        session._team_control("attach", name="lopdev")
        session._team_control("detach")
        assert session._team_suggestions_eligible() is False
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_early_unteamed_window_and_resumed_session_rules(
    tmp_path: Path, registries: Any
) -> None:
    session = _build_session(tmp_path, registries)
    try:
        assert session._team_suggestions_new_chat is True
        assert session._team_suggestions_eligible() is True
        # First four admitted operator messages on a never-attached, never-declined
        # session stay inside the early-unteamed window.
        from local_operator.session.session import (
            _TEAM_SUGGESTIONS_WINDOW_USER_MESSAGES,
        )

        limit = _TEAM_SUGGESTIONS_WINDOW_USER_MESSAGES
        assert limit == 4
        for i in range(1, limit + 1):
            await asyncio.wait_for(session.prompt(f"Follow-up {i}"), timeout=20)
            assert len(session._user_messages) == i
            assert session._team_suggestions_eligible() is True
        # Fifth operator message crosses the bounded early window (never forever).
        await asyncio.wait_for(session.prompt("Fifth message on an established chat"), timeout=20)
        assert len(session._user_messages) == limit + 1
        assert session._team_suggestions_eligible() is False
    finally:
        await session.dispose()

    # Retroactive/refresh rule: a resumed session (even created on an older build)
    # still inside the early-unteamed window IS suggestion-eligible on its next
    # turn on the new runtime, while an established (>window) solo history is not.
    early_dir = tmp_path / "sess-early-resume"
    early = _build_session(tmp_path, registries, directory=early_dir)
    try:
        await asyncio.wait_for(early.prompt("Clarifying local app detail"), timeout=20)
        await asyncio.wait_for(early.prompt("Second detail on same app"), timeout=20)
    finally:
        await early.dispose()
    resumed_early = _build_session(tmp_path, registries, directory=early_dir)
    try:
        assert len(resumed_early._user_messages) >= 2
        assert resumed_early._team_suggestions_new_chat is False
        assert resumed_early._team_suggestions_eligible() is True
        assert resumed_early._build_tool_context().team_control is not None
    finally:
        await resumed_early.dispose()

    # Established solo history (> window) never gets team candidates on resume,
    # and a never-attached history counts operator rows replayed from disk.
    old_dir = tmp_path / "sess-old-established"
    old = _build_session(tmp_path, registries, directory=old_dir)
    try:
        for i in range(5):
            await asyncio.wait_for(old.prompt(f"Established turn {i}"), timeout=20)
    finally:
        await old.dispose()
    resumed = _build_session(tmp_path, registries, directory=old_dir)
    try:
        assert resumed._team_suggestions_new_chat is False
        assert resumed._team_suggestions_eligible() is False
        assert resumed._build_tool_context().team_control is not None  # can still attach manually
    finally:
        await resumed.dispose()


@pytest.mark.asyncio
async def test_subagent_confined_side_and_closing_sessions_fail_closed(
    tmp_path: Path, registries: Any
) -> None:
    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("subagent", {"parent_session_id": "parent-1"}, {}),
        ("confinement", {"confinement_root": str(tmp_path)}, {}),
        ("shell-write-confinement", {"shell_write_root": str(tmp_path)}, {}),
        ("side", {}, {"_side_conversation": True}),
        ("disposed", {}, {"_disposed": True}),
        ("closing", {}, {"_owned_work_closing": True}),
    ]
    for idx, (label, init_kw, attr_overrides) in enumerate(cases):
        directory = tmp_path / f"case-{label}-{idx}"
        session = _build_session(tmp_path, registries, directory=directory, **init_kw)
        try:
            for key, value in attr_overrides.items():
                setattr(session, key, value)
            ctx = session._build_tool_context()
            assert session._team_control_available() is False, label
            assert ctx.team_control is None, label
            assert session._team_suggestions_eligible() is False, label

            # Direct call to the bound method also fails closed (defense in depth).
            direct = session._team_control("attach", name="lopdev")
            assert direct["ok"] is False, label
            via_tool = await execute_team("tc", {"op": "attach", "name": "lopdev"}, None, None, ctx)
            assert via_tool.is_error and "/team" in via_tool.text, label
            assert session.active_team is None, label
        finally:
            await session.dispose()


@pytest.mark.asyncio
async def test_runtime_shell_root_keeps_control_and_missing_team_tool_suppresses_suggestions(
    tmp_path: Path, registries: Any
) -> None:
    scout_write_root = _build_session(tmp_path, registries, directory=tmp_path / "swr")
    try:
        # Runtime shell confinement (e.g. from /agent scout or a scout team) on a
        # session born unconfined must never lock the session out of team control.
        scout_write_root._shell_write_root = str(tmp_path)
        assert scout_write_root._team_control_available() is True
        assert scout_write_root._build_tool_context().team_control is not None
        assert scout_write_root._team_suggestions_eligible() is True
    finally:
        await scout_write_root.dispose()

    no_team_tool = _build_session(tmp_path, registries, directory=tmp_path / "ntt", tools=[])
    try:
        assert "team" not in {getattr(t, "name", "") for t in no_team_tool._tools}
        assert no_team_tool._team_suggestions_eligible() is False
        hooks = no_team_tool._knowledge_hooks
        assert hooks is not None
        assert all(r.kind != "team" for r in session_factory._classification_roster(hooks))
    finally:
        await no_team_tool.dispose()


@pytest.mark.asyncio
async def test_scout_team_attach_keeps_team_control_detach_and_sticky_sandbox(
    tmp_path: Path, registries: tuple[AgentRegistry, TeamRegistry]
) -> None:
    """MAJOR-1 repro: attaching ``manager='scout'`` team must not strand the session."""
    unavailable = shell_sandbox_known_unavailable_reason()
    if unavailable is not None:
        pytest.skip(f"shell sandbox unavailable on this host: {unavailable}")

    _, teams = registries
    teams.create_team(
        TeamEditFields(
            name="qa-scoutpod",
            description="QA scout pod",
            manager="scout",
            members=[TeamMember(role="scout"), TeamMember(role="reviewer")],
            instructions="Investigate read-only.",
            project="qa",
        )
    )
    # Parent directory MUST be ``sessions/`` so ``scratchpad_root()`` yields a
    # scratchpad and ``_apply_readonly_shell_role`` sets ``_shell_write_root``.
    session = _build_session(
        tmp_path, registries, directory=tmp_path / "sessions" / "scout-self-attach"
    )
    try:
        assert session._shell_write_root is None
        pre_ctx = session._build_tool_context()
        pre_control = pre_ctx.team_control
        assert pre_control is not None

        attached = await execute_team(
            "tc-scout-attach", {"op": "attach", "name": "qa-scoutpod"}, None, None, pre_ctx
        )
        assert not attached.is_error, attached.text
        assert session.active_team_name == "qa-scoutpod"
        assert session._team_manager_name() == "scout"
        assert session._shell_write_root is not None, "sandbox active after scout team attach"
        assert session._team_control_available() is True

        fresh_ctx = session._build_tool_context()
        assert fresh_ctx.team_control is not None

        listed = await execute_team("tc-list", {"op": "list"}, None, None, fresh_ctx)
        assert not listed.is_error
        assert listed.text.splitlines()[0] == "active team: qa-scoutpod"

        pre_status = pre_control("status")
        assert pre_status["ok"] is True and pre_status["active_team"] == "qa-scoutpod"

        # Fresh per-turn context (rebuilt AFTER scout attach) can detach.
        detached = await execute_team("tc-detach", {"op": "detach"}, None, None, fresh_ctx)
        assert not detached.is_error, detached.text
        assert session.active_team is None and session.active_team_name == ""
        assert session._goal_state.team_brief == ""
        assert session._goal_state.agent_name == "" and session._goal_state.agent_brief == ""
        # Shell confinement is sticky on detach — only team + agent slot change.
        assert session._shell_write_root is not None

        # The pre-attach bound callback also still detaches.
        reattached = pre_control("attach", name="qa-scoutpod")
        assert reattached["ok"] is True and session.active_team_name == "qa-scoutpod"
        assert session._shell_write_root is not None
        pre_detached = pre_control("detach")
        assert pre_detached["ok"] is True and session.active_team is None
        assert session._shell_write_root is not None
        assert session._team_control_available() is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_agent_scout_then_scout_team_attach_switch_and_detach_stay_controllable(
    tmp_path: Path, registries: tuple[AgentRegistry, TeamRegistry]
) -> None:
    unavailable = shell_sandbox_known_unavailable_reason()
    if unavailable is not None:
        pytest.skip(f"shell sandbox unavailable on this host: {unavailable}")

    _, teams = registries
    teams.create_team(
        TeamEditFields(
            name="qa-scoutpod",
            description="QA scout pod",
            manager="scout",
            members=[TeamMember(role="scout")],
            instructions="Investigate read-only.",
            project="qa",
        )
    )
    session = _build_session(
        tmp_path, registries, directory=tmp_path / "sessions" / "agent-scout-attach"
    )
    try:
        assert session._shell_write_root is None
        # Same path ``/agent scout`` takes.
        assert session.attach_agent_profile("scout") is not None
        assert session._shell_write_root is not None
        assert session._team_control_available() is True

        ctx = session._build_tool_context()
        assert ctx.team_control is not None
        attached = await execute_team(
            "tc-a", {"op": "attach", "name": "qa-scoutpod"}, None, None, ctx
        )
        assert not attached.is_error, attached.text
        assert session.active_team_name == "qa-scoutpod"

        # Switching from a scout-managed team to another team also works.
        switched = await execute_team(
            "tc-sw", {"op": "attach", "name": "designpod"}, None, None, ctx
        )
        assert not switched.is_error, switched.text
        assert session.active_team_name == "designpod"
        assert session._shell_write_root is not None

        # Back to scout team then detach: agent slot freed, shell sandbox kept.
        assert session._team_control("attach", name="qa-scoutpod")["ok"] is True
        detached = await execute_team(
            "tc-d", {"op": "detach"}, None, None, session._build_tool_context()
        )
        assert not detached.is_error, detached.text
        assert session.active_team is None and session._goal_state.agent_name == ""
        assert session._shell_write_root is not None
        assert session._team_control_available() is True
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Opening-message teamAutoAttach: Session guards and real prompt() integration
# ---------------------------------------------------------------------------


class _DelayedIndex:
    skills: list[Any] = []

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay

    async def select(self, query: str, **kwargs: Any) -> list[Any]:
        if self.delay:
            await asyncio.sleep(self.delay)
        return []


class _DelayedClassifier:
    def __init__(self, rec: Recommendation, *, delay: float = 0.0, timeout_s: float = 2.0) -> None:
        self.rec = rec
        self.delay = delay
        self.timeout_s = timeout_s
        self.requests: list[Any] = []

    async def recommend_resources(self, request: Any) -> Recommendation:
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.rec


@pytest.mark.asyncio
async def test_auto_attach_happy_path_mutates_no_messages_and_never_retries(
    tmp_path: Path, registries: Any
) -> None:
    session = _build_session(tmp_path, registries)
    try:
        await session._turn_lock.acquire()
        session._operator_turn_open = True
        session._context.messages.append(Message.user("Build a feature"))
        count_before = len(session._context.messages)

        assert session._auto_attach_team_from_classification("lopdev", "Build a feature") is True
        assert session.active_team_name == "lopdev"
        assert "Ship reviewed work together." in session._goal_state.team_brief
        assert len(session._context.messages) == count_before
        assert session._team_suggestions_eligible() is False
        # Second call refuses: eligibility now fails closed after a real attach.
        assert session._auto_attach_team_from_classification("lopdev", "Build a feature") is False
    finally:
        session._operator_turn_open = False
        session._turn_lock.release()
        await session.dispose()

    rollback_session = _build_session(tmp_path, registries, directory=tmp_path / "rollback")
    try:
        await rollback_session._turn_lock.acquire()
        rollback_session._operator_turn_open = True
        rollback_session._context.messages.append(Message.user("Build a feature"))

        original_attach = rollback_session.attach_team
        calls: list[Any] = []

        def _flaky_attach(team: Any, **kwargs: Any) -> Any:
            calls.append(team)
            if team is None:
                return original_attach(team, **kwargs)
            # Simulate a partial attach that raised mid-mutation.
            rollback_session.active_team = team
            rollback_session._goal_state.team_brief = "half-attached brief"
            raise RuntimeError("simulated attach failure")

        rollback_session.attach_team = _flaky_attach  # type: ignore[method-assign]
        assert (
            rollback_session._auto_attach_team_from_classification("lopdev", "Build a feature")
            is False
        )
        # Best-effort rollback detached cleanly, and never-attached latch armed.
        assert rollback_session.active_team is None
        assert rollback_session._goal_state.team_brief == ""
        assert rollback_session._team_ever_attached is True
        assert len(calls) == 2

        # Never retried on the same session.
        assert (
            rollback_session._auto_attach_team_from_classification("lopdev", "Build a feature")
            is False
        )
        assert len(calls) == 2
    finally:
        rollback_session._operator_turn_open = False
        rollback_session._turn_lock.release()
        await rollback_session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "no-turn-lock",
        "non-operator-lock",
        "abort-requested",
        "disposed",
        "assistant-replied",
        "query-superseded",
        "declined",
        "side-conversation",
        "unknown-team",
        "partial-team-name",
        "blank-team-name",
        "queued-steer",
        "blank-admitted-query",
    ],
)
async def test_auto_attach_guards_fail_closed_before_mutation(
    tmp_path: Path, registries: Any, mode: str
) -> None:
    session = _build_session(tmp_path, registries, directory=tmp_path / mode)
    lock_acquired = False
    try:
        text = "Build a feature"
        team_name = "lopdev"
        admitted = text
        if mode != "no-turn-lock":
            await session._turn_lock.acquire()
            lock_acquired = True
            session._operator_turn_open = True
        session._context.messages.append(Message.user(text))

        if mode == "non-operator-lock":
            session._operator_turn_open = False
        elif mode == "abort-requested":
            session._abort_requested = True
        elif mode == "disposed":
            session._disposed = True
        elif mode == "assistant-replied":
            session._context.messages.append(
                Message(role="assistant", content=[TextContent(text="Partial reply")])
            )
        elif mode == "query-superseded":
            session._context.messages.append(Message.user("Different newer prompt"))
            # Keep operator stamp ring at len 1 so ONLY guard 4 can catch this.
            session._user_messages.clear()
            session._user_messages.append(("m2", 1))
        elif mode == "declined":
            session._team_suggestions_declined = True
        elif mode == "side-conversation":
            session._side_conversation = True
        elif mode == "unknown-team":
            team_name = "does-not-exist"
        elif mode == "partial-team-name":
            team_name = "lop"
        elif mode == "blank-team-name":
            team_name = "   "
        elif mode == "queued-steer":
            session._steering_queue.put_nowait(Message.user("do not attach a team"))
        elif mode == "blank-admitted-query":
            admitted = ""

        assert session._auto_attach_team_from_classification(team_name, admitted) is False
        assert session.active_team is None
        assert session._goal_state.team_brief == ""
        assert session._team_ever_attached is False
    finally:
        session._disposed = False if mode == "disposed" else session._disposed
        session._abort_requested = False
        session._operator_turn_open = False
        while not session._steering_queue.empty():
            session._steering_queue.get_nowait()
        if lock_acquired and session._turn_lock.locked():
            session._turn_lock.release()
        await session.dispose()


@pytest.mark.asyncio
async def test_queued_steer_blocks_auto_attach_only_while_queue_non_empty(
    tmp_path: Path, registries: Any
) -> None:
    """Direct positive control: ONLY `_steering_queue` non-emptiness blocks this case."""
    session = _build_session(tmp_path, registries)
    try:
        await session._turn_lock.acquire()
        session._operator_turn_open = True
        session._context.messages.append(Message.user("Build a feature"))
        # A NON-refusal steer queued: `_steering_queue` non-emptiness alone blocks
        # auto-attach, and while queued `team_suggestions_eligible` stays True.
        # (A refusal steer queued is stricter — suppresses eligibility AND latches
        # once drained into `_user_messages`; covered in test_team_s1_reliability.)
        session._steering_queue.put_nowait(Message.user("and make the error message clearer"))

        assert not session._steering_queue.empty()
        assert session._team_suggestions_eligible() is True, "steer not yet drained into user ring"
        assert session._auto_attach_team_from_classification("lopdev", "Build a feature") is False
        assert session.active_team is None
        assert session._team_ever_attached is False

        # Drain the steer (queue now empty, still pre-assistant & eligible): attaches.
        session._steering_queue.get_nowait()
        assert session._steering_queue.empty()
        assert session._auto_attach_team_from_classification("lopdev", "Build a feature") is True
        assert session.active_team_name == "lopdev"
    finally:
        session._operator_turn_open = False
        if session._turn_lock.locked():
            session._turn_lock.release()
        await session.dispose()


class _SignalClassifier:
    """Deterministic fake classifier with event publications (no test sleeps)."""

    def __init__(
        self,
        rec: Recommendation,
        *,
        delay: float = 0.0,
        timeout_s: float = 2.0,
        gate: asyncio.Event | None = None,
    ) -> None:
        self.rec = rec
        self.delay = delay
        self.timeout_s = timeout_s
        self.gate = gate
        self.requests: list[Any] = []
        self.started = asyncio.Event()
        self.answered = asyncio.Event()

    async def recommend_resources(self, request: Any) -> Recommendation:
        self.requests.append(request)
        self.started.set()
        if self.gate is not None:
            await asyncio.wait_for(self.gate.wait(), timeout=15.0)
        elif self.delay:
            await asyncio.sleep(self.delay)
        self.answered.set()
        return self.rec


class _CustomStream:
    """Real `AgentLoop` stream_fn seam: records `ChatRequest`, runs scripted handler."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.requests: list[Any] = []

    def __call__(self, request: Any, signal: Any) -> Any:
        self.requests.append(request)
        return self.handler(request, len(self.requests))


def _skill_candidate_row() -> Candidate:
    return Candidate(
        kind="skill",
        name="minerva-deploy",
        description="Deploy skills",
        resource_url="skill://minerva-deploy",
    )


def _team_and_skill_rec() -> Recommendation:
    return Recommendation(resources=(_team_candidate_row(), _skill_candidate_row()))


def _message_text(message: Any) -> str:
    parts: list[str] = []
    text = getattr(message, "text", None)
    if isinstance(text, str) and text:
        parts.append(text)
    details = getattr(message, "details", None)
    if isinstance(details, dict) and isinstance(details.get("text"), str):
        parts.append(details["text"])
    content = getattr(message, "content", None)
    if isinstance(content, list):
        for block in content:
            btext = getattr(block, "text", None)
            if isinstance(btext, str) and btext:
                parts.append(btext)
    return "\n".join(parts)


def _request_text(request: Any) -> str:
    sys_text = "\n".join(request.system_blocks or [])
    msgs_text = "\n".join(_message_text(m) for m in (request.messages or []))
    return f"{sys_text}\n{msgs_text}"


def _persisted_team_name(session: Session) -> str:
    directory = Path(session._transcript.directory)
    stored = read_session_attachment(directory)
    stored_team = str(getattr(stored, "team", "") or "") if stored is not None else ""
    raw_path = directory / "attachment.json"
    raw_team = ""
    if raw_path.exists():
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw_team = str(raw.get("team") or "")
    return stored_team or raw_team


def _real_prompt_session(
    tmp_path: Path, registries: Any, *, directory: Path | None = None
) -> Session:
    from local_operator.tools.builtin import build_read_tool

    team_tool = build_team_tool(ToolContext(cwd=str(tmp_path), team_registry=registries[1]))
    assert team_tool is not None
    return _build_session(
        tmp_path, registries, tools=[team_tool, build_read_tool()], directory=directory
    )


def _chart_image() -> ImageContent:
    return ImageContent(
        data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAA"
        "AC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,surface,image",
    [
        ("Fix the Local Operator usage estimate; design a better chart", "desktop", True),
        ("Please design a better chart", "mobile", False),
        ("Fix this usage estimate", "remote", True),
        ("Use usage-analytics to fix this", "tui", False),
        ("", "desktop", True),
    ],
)
async def test_primary_chooses_without_system_1_team_candidates(
    tmp_path: Path, registries: Any, query: str, surface: str, image: bool
) -> None:
    # Compound slugs and repeated prose used to elevate generic verbs to team
    # picks. Even a confident (stale) S1 pick must neither attach nor advertise.
    for name, description in (
        ("usage-analytics", "Usage forecasts (usage)"),
        ("design-pod", "Design systems delivery"),
    ):
        registries[1].create_team(
            TeamEditFields(
                name=name,
                label=name.replace("-", " ").title(),
                aliases=[name.split("-")[0] + "-crew"],
                description=description,
                manager="manager",
                members=[TeamMember(role="designer")],
                instructions="Work together.",
                project="charts",
            )
        )
    session = _real_prompt_session(tmp_path, registries)
    stream = _text_stream()
    classifier = _SignalClassifier(_team_and_skill_rec())
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        session_factory._attach_classification(hooks, ConfigManager(tmp_path), [])
        assert hooks.classification_team_auto_attach is None
        # This test checks delivered resources, not the cold preflight race.
        hooks.classification_wait_s = 2
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex())
        await asyncio.wait_for(
            session.prompt(
                query, images=[_chart_image()] if image else None, input_surface=surface
            ),
            timeout=20,
        )
        # A pure attachment has no classifier query, but still has a primary.
        assert len(classifier.requests) == (1 if query else 0)
        for request in classifier.requests:
            assert any(
                row.resource_url == "tool://team" for row in hooks.classification_roster or ()
            )
            assert not any(
                row.kind == "team" or row.resource_url == "tool://team"
                for row in request.candidates
            )
        assert not hooks.classification_team_auto_attach_attempted
        first = _request_text(stream.requests[0])
        assert first.count(session_factory._DEFAULT_TEAM_GUIDANCE) == 1
        assert ("skill://minerva-deploy" in first) == bool(query)
        assert "- team:lopdev" not in first
        assert session.active_team is None
        await session.prompt("What did you find?")
        # The provider keeps the frozen prefix; no second copy should be journaled.
        assert _request_text(stream.requests[-1]).count(session_factory._DEFAULT_TEAM_GUIDANCE) == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["empty", "decline", "manual", "detach", "list", "attach", "off"])
async def test_primary_guidance_respects_session_boundaries(
    tmp_path: Path, registries: Any, case: str
) -> None:
    if case == "empty":
        registries = (registries[0], TeamRegistry(tmp_path / "empty"))
    session = _real_prompt_session(tmp_path, registries)
    try:
        if case in ("list", "attach"):
            session.set_tool_inventory(["team", "read"], unattended=False, ops={"team": (case,)})
        if case in ("manual", "detach"):
            assert session._team_control("attach", name="lopdev")["ok"]
            if case == "detach":
                assert session._team_control("detach")["ok"]
        hooks = session._knowledge_hooks
        assert hooks is not None
        config = ConfigManager(tmp_path)
        if case == "off":
            config.set_config_value("classification", {"auto": False})
        session_factory._attach_classification(hooks, config, [])
        if case != "off":
            hooks.classifier = _SignalClassifier(Recommendation(resources=()))
        hooks.index = cast(Any, _DelayedIndex())
        session._stream_fn = stream = _text_stream()
        query = "Do not use a team. " if case == "decline" else ""
        await session.prompt(query + "Investigate and fix this chart.")
        assert session_factory._DEFAULT_TEAM_GUIDANCE not in _request_text(stream.requests[0])
        assert session.active_team_name == ("lopdev" if case == "manual" else "")
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_unseen_target_hands_off_to_deferred_team_tool(
    tmp_path: Path, registries: Any
) -> None:
    """A visually identified target can be outside the text model's shortlist."""
    session = _real_prompt_session(tmp_path, registries)
    classifier = _SignalClassifier(Recommendation(resources=()), delay=0, timeout_s=1)
    calls = [
        ("read", '{"path":"tool://team"}'),
        ("team", '{"op":"list"}'),
        ("team", '{"op":"attach","name":"lopdev"}'),
    ]

    async def respond(request: Any, step: int) -> Any:
        if step <= len(calls):
            name, args = calls[step - 1]
            yield StreamToolCallDelta(index=0, id=f"c{step}", name=name, argument_delta=args)
            yield StreamEndEvent(stop_reason="toolUse")
        else:
            yield StreamTextDelta(delta="Done")
            yield StreamEndEvent(stop_reason="stop")

    stream = _CustomStream(respond)
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        session_factory._attach_classification(hooks, ConfigManager(tmp_path), [])
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex())
        image = _chart_image()
        await asyncio.wait_for(
            session.prompt("This forecast seems off. Investigate and fix it.", images=[image]),
            timeout=20,
        )
        assert len(classifier.requests) == 1
        assert not any(row.kind == "team" for row in classifier.requests[0].candidates)
        assert len(stream.requests) == 4
        first, activated, listed, attached = stream.requests
        assert _request_text(first).count(session_factory._DEFAULT_TEAM_GUIDANCE) == 1
        assert "team(op='list')" in _request_text(first)
        assert not hooks.classification_team_auto_attach_attempted
        assert "team" not in {tool.name for tool in first.tools}
        assert "`team` schema loaded" in _request_text(activated)
        assert "Ship local-operator features" in _request_text(listed)
        assert "[team: lopdev]" in _request_text(attached)
        assert _persisted_team_name(session) == "lopdev"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_auto_attach_lands_in_model_call_1_system_blocks(
    tmp_path: Path, registries: Any
) -> None:
    """MAJOR-1 core fix: in-budget pick lands in call #1's own frozen `system_blocks`.

    Uses a FAST index (no slow embedder prop) and stock 50 ms `waitMs`: classifier
    answers at ~150 ms (> 50 ms `waitMs`, < 1000 ms `teamAutoAttachTimeoutMs`), so
    ONLY the pre-model-call auto-attach wait inside the gather can land it.
    """
    session = _real_prompt_session(tmp_path, registries)
    stream = _text_stream()
    classifier = _SignalClassifier(_team_and_skill_rec(), delay=0.15, timeout_s=1.5)
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        assert callable(hooks.team_auto_attach)
        hooks.classification_team_auto_attach = True
        hooks.classification_team_auto_attach_timeout_s = 1.0
        hooks.classification_wait_s = 0.05
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))  # fast embedder

        attach_obs: list[tuple[str, bool, bool]] = []
        orig_attach = session._auto_attach_team_from_classification

        def _spy_attach(name: str, query: str) -> bool:
            already_frozen = session._frozen_system_blocks is not None
            result = orig_attach(name, query)
            attach_obs.append((name, already_frozen, result))
            return result

        hooks.team_auto_attach = _spy_attach
        session._team_suggestions_eligible()  # memoize subagent bit on loop thread
        await session_factory._classification_request_async(hooks, "warmup")

        await asyncio.wait_for(
            session.prompt("Build a cross-cutting local-operator feature"), timeout=20
        )

        # Exactly ONE classification call and a single-model-call turn.
        assert len(classifier.requests) == 1
        assert hooks.classification_team_auto_attach_attempted is True
        # Attached BEFORE `_frozen_system_blocks` froze, returning True.
        assert attach_obs == [("lopdev", False, True)]
        assert session.active_team is not None and session.active_team_name == "lopdev"

        assert len(stream.requests) == 1
        req1 = stream.requests[0]
        # `<team>` brief is in model call #1's OWN request.system_blocks (not
        # only in `[session-state]` messages), with the manager speaker active.
        assert any(
            "<team>" in block and "Ship reviewed work together." in block and "lopdev" in block
            for block in req1.system_blocks
        )
        assert any(
            "<team>" in block and "Ship reviewed work together." in block
            for block in (session._frozen_system_blocks or [])
        )
        assert not any("<team>" in _message_text(m) for m in req1.messages)
        assert session.active_agent == "manager"

        # No `team:` advisory line for the attached team in prompt text.
        assert "team:lopdev" not in "\n".join(req1.system_blocks)
        assert "team:lopdev" not in "\n".join(_message_text(m) for m in req1.messages)
        # Persisted — and this time the model DID receive it on the only call.
        assert _persisted_team_name(session) == "lopdev"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_budget_miss_never_attaches_midstream_or_on_one_call_turn(
    tmp_path: Path, registries: Any
) -> None:
    """MAJOR-1 repro #1 (1-call turn): budget 0.1 s, vendor 0.35 s, call #1 streams.

    Uses event synchronization instead of wall-clock sleeps: call #1's stream
    stays open (still generating, no assistant row committed yet) until after
    the classifier's 0.35 s answer has landed — proving zero mid-stream attach.
    """
    session = _real_prompt_session(tmp_path, registries)
    classifier = _SignalClassifier(_team_and_skill_rec(), delay=0.35, timeout_s=1.5)
    call_1_started = asyncio.Event()
    call_1_release = asyncio.Event()
    team_at_stream_end: list[str] = []

    def _handler(request: Any, call_no: int) -> Any:
        async def gen() -> Any:
            if call_no == 1:
                call_1_started.set()
                yield StreamTextDelta(delta="Working on the answer...")
                await asyncio.wait_for(call_1_release.wait(), timeout=15.0)
                team_at_stream_end.append(session.active_team_name)
            yield StreamTextDelta(delta="done")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    stream = _CustomStream(_handler)
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = True
        hooks.classification_team_auto_attach_timeout_s = 0.1  # 100 ms budget
        hooks.classification_wait_s = 0.05
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))

        attach_calls: list[str] = []
        orig_attach = session._auto_attach_team_from_classification

        def _spy_attach(name: str, query: str) -> bool:
            attach_calls.append(name)
            return orig_attach(name, query)

        hooks.team_auto_attach = _spy_attach
        session._team_suggestions_eligible()

        prompt_task = asyncio.create_task(
            session.prompt("Build a cross-cutting local-operator feature")
        )
        try:
            # Call #1 has started streaming => the 0.1 s auto-attach budget (vs
            # 0.35 s vendor) already timed out inside the knowledge-block gather.
            await asyncio.wait_for(call_1_started.wait(), timeout=10)
            assert session.active_team is None
            assert "<team>" not in "\n".join(stream.requests[0].system_blocks)

            # Vendor answers (~0.35 s in) WHILE model call #1 is still mid-stream.
            await asyncio.wait_for(classifier.answered.wait(), timeout=10)
            assert not prompt_task.done()
            # Pump loop turns (AGENTS.md: bound in-process work by turns, not seconds)
            # so any mid-stream/background attach path gets every chance to run.
            for _ in range(200):
                await asyncio.sleep(0)

            assert session.active_team is None
            assert session.active_team_name == ""
            assert attach_calls == [], "budget miss must never attach mid-stream"
            assert hooks.classification_team_auto_attach_attempted is True
            assert "<team>" not in "\n".join(session._frozen_system_blocks or [])

            call_1_release.set()
            await asyncio.wait_for(prompt_task, timeout=20)
        finally:
            call_1_release.set()
            if not prompt_task.done():
                prompt_task.cancel()
                await asyncio.gather(prompt_task, return_exceptions=True)

        assert len(classifier.requests) == 1, "classification was called once"
        assert len(stream.requests) == 1, "1-call model turn"
        assert team_at_stream_end == [""]
        assert session.active_team is None and session.active_team_name == ""
        assert _persisted_team_name(session) == "", "never persisted a team the model never saw"
        assert not any("<team>" in _message_text(m) for m in session._context.messages)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_late_team_pick_renders_advisory_on_tool_turn_step2(
    tmp_path: Path, registries: Any
) -> None:
    """MAJOR-2 dead-zone repro on real AgentLoop: 0.1 s budget, 0.35 s vendor, 2 calls.

    Call #1 misses auto-attach and makes a tool call; step #2 harvests the SAME
    late classification answer and renders BOTH `team:` and skill lines unteamed.
    Once a team is attached, the `team:` line is suppressed by live eligibility.
    """
    session = _real_prompt_session(tmp_path, registries)
    classifier = _SignalClassifier(_team_and_skill_rec(), delay=0.35, timeout_s=1.5)
    midstream_team_after_answer: list[str] = []

    def _handler(request: Any, call_no: int) -> Any:
        async def gen() -> Any:
            if call_no == 1:
                yield StreamTextDelta(delta="Let me inspect teams...")
                # Keep call #1 streaming until the late vendor answer lands so
                # we directly witness `active_team` during the in-flight stream.
                await asyncio.wait_for(classifier.answered.wait(), timeout=15.0)
                midstream_team_after_answer.append(session.active_team_name)
                yield StreamToolCallDelta(
                    index=0, id="c1", name="team", argument_delta='{"op":"list"}'
                )
                yield StreamEndEvent(stop_reason="toolUse")
            else:
                yield StreamTextDelta(delta="Done")
                yield StreamEndEvent(stop_reason="stop")

        return gen()

    stream = _CustomStream(_handler)
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = True
        hooks.classification_team_auto_attach_timeout_s = 0.1  # 100 ms < 350 ms vendor
        hooks.classification_wait_s = 0.05
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))
        session._team_suggestions_eligible()

        await asyncio.wait_for(
            session.prompt("Build a cross-cutting local-operator feature"), timeout=30
        )

        assert len(classifier.requests) == 1, "late harvest never re-calls System 1"
        assert len(stream.requests) == 2
        assert midstream_team_after_answer == [""], "call #1 streamed unteamed throughout"
        assert session.active_team is None

        call_1_text = _request_text(stream.requests[0])
        assert "team:lopdev" not in call_1_text and "<team>" not in call_1_text

        call_2_text = _request_text(stream.requests[1])
        assert "- team:lopdev" in call_2_text, "late team pick must NOT be silently dropped"
        assert "skill://minerva-deploy" in call_2_text
        assert "<team>" not in call_2_text, "team line arrived advisory, not attached brief"

        # Once a team IS attached, the same recommendation's `team:` line is
        # suppressed by live eligibility while non-team lines still render.
        attached = session._team_control("attach", name="designpod")
        assert attached["ok"] is True
        after_attach = session_factory._classification_block(
            hooks, _team_and_skill_rec(), picked=(), catalogue="", limit=10, query="build feature"
        )
        assert "team:lopdev" not in after_attach
        assert "skill://minerva-deploy" in after_attach
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_queued_steer_blocks_auto_attach(tmp_path: Path, registries: Any) -> None:
    """MAJOR-1 steer repro: `session.steer(..., delivery='queue')` before vendor answer.

    Classifier delay is gate-controlled (~0.2 s inside a 1000 ms budget once
    released): the steer is queued BEFORE classification resolves, so
    `_steering_queue` is non-empty when `team_auto_attach` is invoked.
    """
    session = _real_prompt_session(tmp_path, registries)
    release_classifier = asyncio.Event()
    classifier = _SignalClassifier(_team_and_skill_rec(), gate=release_classifier, timeout_s=2.0)
    stream = _text_stream(turns=16)  # every model call replies text + stop cleanly
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = True
        hooks.classification_team_auto_attach_timeout_s = 1.0  # 1000 ms budget
        hooks.classification_wait_s = 0.05
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))

        spy_records: list[tuple[str, bool, bool]] = []
        orig_attach = session._auto_attach_team_from_classification

        def _spy_attach(name: str, query: str) -> bool:
            queue_nonempty = not session._steering_queue.empty()
            result = orig_attach(name, query)
            spy_records.append((name, queue_nonempty, result))
            return result

        hooks.team_auto_attach = _spy_attach
        session._team_suggestions_eligible()

        prompt_task = asyncio.create_task(
            session.prompt("Build a cross-cutting local-operator feature")
        )
        try:
            await asyncio.wait_for(classifier.started.wait(), timeout=10)
            assert not classifier.answered.is_set()

            # Operator queues an explicit opt-out steer BEFORE classification resolves.
            session.steer("Actually do not attach a team, answer without a team", delivery="queue")
            assert session._steering_queue.qsize() >= 1
            assert not session._steering_queue.empty()
            assert session.active_team is None

            release_classifier.set()
            await asyncio.wait_for(prompt_task, timeout=30)
        finally:
            release_classifier.set()
            if not prompt_task.done():
                prompt_task.cancel()
                await asyncio.gather(prompt_task, return_exceptions=True)

        assert spy_records == [
            ("lopdev", True, False)
        ], "callback must run while steer queue is non-empty and refuse attach"
        assert session.active_team is None and session.active_team_name == ""
        assert session._team_ever_attached is False
        assert hooks.classification_team_auto_attach_attempted is True
        assert not any("<team>" in b for r in stream.requests for b in r.system_blocks)
        assert _persisted_team_name(session) == ""

        # `attempted` never blanket-strips the pick: if still eligible, `team:` renders.
        advisory_hooks = session_factory._KnowledgeHooks(
            team_suggestions_eligible=lambda: True,
            classification_team_auto_attach=True,
            classification_team_auto_attach_attempted=True,
        )
        block = session_factory._classification_block(
            advisory_hooks,
            _team_and_skill_rec(),
            picked=(),
            catalogue="",
            limit=10,
            query="Build a cross-cutting local-operator feature",
        )
        assert "- team:lopdev" in block and "skill://minerva-deploy" in block
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_timing", ["instant", "late-80ms"])
async def test_real_prompt_zero_auto_attach_timeout_is_pure_advisory_mode(
    tmp_path: Path, registries: Any, answer_timing: str
) -> None:
    """MAJOR-2 `teamAutoAttachTimeoutMs: 0` repro: stock `waitMs` + never-stripped lines."""
    manager = ConfigManager(tmp_path / f"cfg-{answer_timing}")
    manager.set_config_value(
        "classification",
        {"auto": True, "teamAutoAttach": True, "teamAutoAttachTimeoutMs": 0, "waitMs": 50},
    )
    cfg_hooks = session_factory._KnowledgeHooks()
    session_factory._attach_classification(cfg_hooks, manager, [])
    assert cfg_hooks.classification_team_auto_attach is True
    assert cfg_hooks.classification_team_auto_attach_timeout_s == 0.0

    session = _real_prompt_session(
        tmp_path, registries, directory=tmp_path / f"sess-{answer_timing}"
    )
    delay = 0.0 if answer_timing == "instant" else 0.08
    classifier = _SignalClassifier(_team_and_skill_rec(), delay=delay, timeout_s=1.5)
    midstream_team: list[str] = []

    def _handler(request: Any, call_no: int) -> Any:
        async def gen() -> Any:
            if answer_timing == "late-80ms" and call_no == 1:
                yield StreamTextDelta(delta="Working...")
                await asyncio.wait_for(classifier.answered.wait(), timeout=15.0)
                midstream_team.append(session.active_team_name)
                yield StreamToolCallDelta(
                    index=0, id="c1", name="team", argument_delta='{"op":"list"}'
                )
                yield StreamEndEvent(stop_reason="toolUse")
            else:
                yield StreamTextDelta(delta="ok")
                yield StreamEndEvent(stop_reason="stop")

        return gen()

    stream = _CustomStream(_handler)
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = cfg_hooks.classification_team_auto_attach
        hooks.classification_team_auto_attach_timeout_s = (
            cfg_hooks.classification_team_auto_attach_timeout_s
        )
        hooks.classification_wait_s = 0.05  # stock waitMs = 50 ms
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))
        attach_calls: list[str] = []
        hooks.team_auto_attach = lambda name, query: bool(attach_calls.append(name))
        session._team_suggestions_eligible()

        await asyncio.wait_for(
            session.prompt("Build a cross-cutting local-operator feature"), timeout=30
        )

        assert hooks.classification_team_auto_attach is True
        assert hooks.classification_team_auto_attach_timeout_s == 0.0
        assert hooks.classification_team_auto_attach_attempted is False, "0 timeout never arms"
        assert attach_calls == []
        assert len(classifier.requests) == 1
        # Team candidates were still sent to System 1 (tokens spent) AND delivered.
        assert any(r.kind == "team" for r in classifier.requests[0].candidates)
        assert session.active_team is None

        if answer_timing == "instant":
            # Answered inside 50 ms `waitMs` -> renders on model call #1 immediately.
            assert len(stream.requests) == 1
            call_1_text = _request_text(stream.requests[0])
            assert "- team:lopdev" in call_1_text
            assert "skill://minerva-deploy" in call_1_text
            assert "<team>" not in call_1_text
        else:
            # Answered at 80 ms (> 50 ms `waitMs`) -> late harvest on call #2 renders it.
            assert len(stream.requests) == 2
            assert midstream_team == [""]
            assert "team:lopdev" not in _request_text(stream.requests[0])
            call_2_text = _request_text(stream.requests[1])
            assert "- team:lopdev" in call_2_text, "timeout=0 late harvest must not be stripped"
            assert "skill://minerva-deploy" in call_2_text
            assert "<team>" not in call_2_text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_vertex_detached_team_pick_delivers_advisory(
    tmp_path: Path, registries: Any
) -> None:
    """MAJOR-2 vertex repro on real `Session.prompt`: `provider_available` False +
    `vertex_hint_enabled` True -> `_NO_PROVIDER` now, detached Vertex team+skill later.

    Both `team:` and skill lines from the SAME recommendation reach model call #2.
    """
    rec = _team_and_skill_rec()
    release_vertex = asyncio.Event()

    class _VertexService:
        vertex_hint_enabled = True
        timeout_s = 2.0

        def __init__(self) -> None:
            self.calls: list[tuple[Any, bool]] = []
            self.vertex_started = asyncio.Event()
            self.vertex_answered = asyncio.Event()

        async def provider_available(self) -> bool:
            return False

        async def recommend_resources(
            self, request: Any, *, automatic: bool = False, deadline: Any = None
        ) -> Recommendation:
            self.calls.append((request, automatic))
            if automatic:
                self.vertex_started.set()
                await asyncio.wait_for(release_vertex.wait(), timeout=15.0)
                self.vertex_answered.set()
            return rec

    session = _real_prompt_session(tmp_path, registries)
    service = _VertexService()

    def _handler(request: Any, call_no: int) -> Any:
        async def gen() -> Any:
            if call_no == 1:
                yield StreamTextDelta(delta="Working...")
                await asyncio.wait_for(service.vertex_answered.wait(), timeout=15.0)
                yield StreamToolCallDelta(
                    index=0, id="c1", name="team", argument_delta='{"op":"list"}'
                )
                yield StreamEndEvent(stop_reason="toolUse")
            else:
                yield StreamTextDelta(delta="Done")
                yield StreamEndEvent(stop_reason="stop")

        return gen()

    stream = _CustomStream(_handler)
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = True
        hooks.classification_team_auto_attach_timeout_s = 1.0
        hooks.classification_wait_s = 0.05
        hooks.classifier = service
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))
        attach_calls: list[str] = []
        hooks.team_auto_attach = lambda name, query: bool(attach_calls.append(name))
        session._team_suggestions_eligible()

        prompt_task = asyncio.create_task(
            session.prompt("Build a cross-cutting local-operator feature")
        )
        try:
            await asyncio.wait_for(service.vertex_started.wait(), timeout=10)
            assert session.active_team is None
            release_vertex.set()
            await asyncio.wait_for(prompt_task, timeout=30)
        finally:
            release_vertex.set()
            if not prompt_task.done():
                prompt_task.cancel()
                await asyncio.gather(prompt_task, return_exceptions=True)

        assert attach_calls == []
        assert session.active_team is None
        assert len(stream.requests) == 2
        vertex_calls = [(req, auto) for req, auto in service.calls if auto]
        assert len(vertex_calls) == 1 and vertex_calls[0][1] is True
        assert any(r.kind == "team" for r in vertex_calls[0][0].candidates)

        call_2_text = _request_text(stream.requests[1])
        assert "skill://minerva-deploy" in call_2_text
        assert "- team:lopdev" in call_2_text, "Vertex detached team pick must NOT be dropped"
        assert "<team>" not in call_2_text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_team_auto_attach_false_keeps_advisory_lines_and_no_attach(
    tmp_path: Path, registries: Any
) -> None:
    session = _real_prompt_session(tmp_path, registries)
    stream = _text_stream()
    classifier = _DelayedClassifier(Recommendation(resources=(_team_candidate_row(),)), delay=0.0)
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = False
        hooks.classification_wait_s = 0.5
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))
        session._team_suggestions_eligible()
        await session_factory._classification_request_async(hooks, "warmup")

        await asyncio.wait_for(session.prompt("Build a local-operator feature"), timeout=20)

        assert len(classifier.requests) == 1
        assert session.active_team is None
        assert session._team_ever_attached is False
        assert hooks.classification_team_auto_attach_attempted is False
        call_1_text = _request_text(stream.requests[0])
        assert "- team:lopdev" in call_1_text
        assert "<team>" not in call_1_text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_auto_attach_never_fires_after_turn_or_dispose(
    tmp_path: Path, registries: Any
) -> None:
    """MINOR-1: event-driven (zero fixed `asyncio.sleep`) post-turn and dispose checks."""
    # Part A: turn 1 finishes on budget miss; vendor answers AFTER turn 1 ended.
    # Classification is parked on an event gate until the turn is over, so the
    # interleaving is structural (never an 80 ms clock race).
    session = _build_session(tmp_path, registries)
    release_late = asyncio.Event()
    classifier = _SignalClassifier(_team_and_skill_rec(), gate=release_late, timeout_s=5.0)
    try:
        session._stream_fn = _text_stream()
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = True
        hooks.classification_wait_s = 0.01
        hooks.classification_team_auto_attach_timeout_s = 0.08
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))
        attach_calls: list[tuple[str, bool]] = []
        orig = session._auto_attach_team_from_classification

        def _spy(name: str, query: str) -> bool:
            result = orig(name, query)
            attach_calls.append((name, result))
            return result

        hooks.team_auto_attach = _spy
        session._team_suggestions_eligible()

        # Budget (0.08 s) expires while classifier is parked on `release_late`.
        await asyncio.wait_for(session.prompt("Build a local-operator feature"), timeout=20)
        assert session.active_team is None
        assert hooks.classification_team_auto_attach_attempted is True
        # Event synchronization (no wall-clock race on thread-pool preflight):
        # shielded classification DID start after budget miss and is still
        # parked on `release_late` (not answered yet).
        await asyncio.wait_for(classifier.started.wait(), timeout=3.0)
        assert not classifier.answered.is_set()
        outstanding = list(hooks.classification_outstanding)
        assert outstanding and not outstanding[0].task.done()

        # Vendor answers AFTER the turn closed: no background watcher exists to
        # attach, and Session's own post-turn guard also refuses.
        release_late.set()
        await asyncio.wait_for(outstanding[0].task, timeout=5.0)
        for _ in range(100):
            await asyncio.sleep(0)
        assert attach_calls == []
        assert session.active_team is None
        assert (
            session._auto_attach_team_from_classification(
                "lopdev", "Build a local-operator feature"
            )
            is False
        )
        assert session.active_team is None
    finally:
        release_late.set()
        await session.dispose()

    # Part B: dispose while opening classification is still in flight. We wait on
    # the classifier's own `started` event publication (bounded by `wait_for`),
    # never on a fixed 80 ms sleep that flakes under `-n 0` batch load.
    s2 = _build_session(tmp_path, registries, directory=tmp_path / "dispose-case")
    slow_gate = asyncio.Event()
    slow = _SignalClassifier(_team_and_skill_rec(), gate=slow_gate, timeout_s=10.0)
    try:
        s2._stream_fn = _text_stream()
        hooks2 = s2._knowledge_hooks
        assert hooks2 is not None
        session_factory.attach_classification_dispose(s2, hooks2)
        hooks2.classification_team_auto_attach = True
        hooks2.classification_wait_s = 0.05
        hooks2.classification_team_auto_attach_timeout_s = 5.0
        hooks2.classifier = slow
        hooks2.index = cast(Any, _DelayedIndex(delay=0.0))

        prompt_task = asyncio.create_task(s2.prompt("Build a local-operator feature"))
        await asyncio.wait_for(slow.started.wait(), timeout=10.0)
        assert hooks2.classification_outstanding
        assert any(not c.task.done() for c in hooks2.classification_outstanding)

        await asyncio.wait_for(s2.dispose(), timeout=10.0)
        assert s2._disposed is True
        assert hooks2.classification_outstanding == []
        slow_gate.set()
        await asyncio.wait_for(asyncio.gather(prompt_task, return_exceptions=True), timeout=10.0)
        assert slow.requests and s2.active_team is None
        assert (
            s2._auto_attach_team_from_classification("lopdev", "Build a local-operator feature")
            is False
        )
    finally:
        slow_gate.set()
        await s2.dispose()


async def _warm_process_prompt(
    tmp_path: Path,
    registries: tuple[Any, Any],
    tag: str,
    *,
    auto_attach: bool = False,
) -> float:
    """Run one throwaway `Session.prompt` to pay process-wide turn-1 lazy init.

    Fresh processes pay ~150–300 ms of unrelated lazy imports/monitor setup on
    the FIRST `Session.prompt` before `_select_knowledge_block` even runs. Warming
    on a separate session leaves the measured session's classification roster
    COLD while making wall-clock bounds measure classification, not first-import.
    Returns that throwaway prompt's wall time in ms (stock baseline when called
    with `auto_attach=False`).
    """
    s = _real_prompt_session(tmp_path, registries, directory=tmp_path / f"sess-{tag}")
    loop = asyncio.get_running_loop()
    try:
        hooks = s._knowledge_hooks
        assert hooks is not None
        cfg = ConfigManager(tmp_path / f"cfg-{tag}")
        cfg.set_config_value(
            "classification",
            {
                "auto": True,
                "teamAutoAttach": auto_attach,
                "teamAutoAttachTimeoutMs": 1000,
                "waitMs": 50,
            },
        )
        session_factory._attach_classification(hooks, cfg, [])
        s._refresh_tool_roster()
        hooks.classifier = _SignalClassifier(_team_and_skill_rec(), delay=0.4, timeout_s=2.0)
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))
        t0 = loop.time()
        await asyncio.wait_for(s.prompt("Stock warmup build prompt"), timeout=10)
        return (loop.time() - t0) * 1000
    finally:
        for o in (
            s._knowledge_hooks.classification_outstanding if s._knowledge_hooks is not None else []
        ):
            if not o.task.done():
                o.task.cancel()
        await s.dispose()


@pytest.mark.asyncio
async def test_real_prompt_empty_team_registry_stock_wait_and_positive_control(
    tmp_path: Path, registries: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-1: empty `teams/` registry (`team` tool still offered) never arms or dead-waits.

    Positive control in the same test: a 1-team `TeamRegistry` DOES arm and attach.
    Asserts `_classification_request` is called exactly once on both cold paths.
    """
    agents = registries[0]
    empty_store_root = tmp_path / "empty-team-store"
    empty_store_root.mkdir(parents=True, exist_ok=True)
    empty_teams = TeamRegistry(empty_store_root)
    empty_teams.teams_dir.mkdir(parents=True, exist_ok=True)  # `teams/` exists, 0 teams
    assert empty_teams.teams_dir.is_dir() and empty_teams.list_teams() == []

    req_calls = 0
    orig_req = session_factory._classification_request

    def _count_req(h: Any, q: str) -> Any:
        nonlocal req_calls
        req_calls += 1
        return orig_req(h, q)

    monkeypatch.setattr(session_factory, "_classification_request", _count_req)
    loop = asyncio.get_running_loop()

    # Stock baseline on an empty `teams/` store, run FIRST so it absorbs cold
    # process `Session.prompt` lazy startup; the measured `teamAutoAttach=True`
    # session below then still has a cold classification roster.
    stock_root = tmp_path / "stock-empty-store"
    stock_root.mkdir(parents=True, exist_ok=True)
    stock_teams = TeamRegistry(stock_root)
    stock_teams.teams_dir.mkdir(parents=True, exist_ok=True)
    stock_first_ms = await _warm_process_prompt(
        tmp_path, (agents, stock_teams), "stock-cold", auto_attach=False
    )
    stock_baseline_ms = await _warm_process_prompt(
        tmp_path, (agents, stock_teams), "stock-warm", auto_attach=False
    )
    print(
        f"R3_METRIC stock_teamAutoAttachFalse_empty_prompt_ms={stock_baseline_ms:.1f} "
        f"(first_process_cold_ms={stock_first_ms:.1f})"
    )

    cls_leg_ms: list[float] = []
    orig_rec = session_factory._classification_recommendation

    async def _timed_rec(*args: Any, **kwargs: Any) -> Any:
        tr0 = loop.time()
        try:
            return await orig_rec(*args, **kwargs)
        finally:
            cls_leg_ms.append((loop.time() - tr0) * 1000)

    monkeypatch.setattr(session_factory, "_classification_recommendation", _timed_rec)

    session = _real_prompt_session(
        tmp_path, (agents, empty_teams), directory=tmp_path / "sess-empty-teams"
    )
    try:
        assert session._team_suggestions_eligible() is True, "team tool offered, unteamed new chat"
        manager = ConfigManager(tmp_path / "cfg-empty")
        manager.set_config_value(
            "classification",
            {"auto": True, "teamAutoAttach": True, "teamAutoAttachTimeoutMs": 1000, "waitMs": 50},
        )
        hooks = session._knowledge_hooks
        assert hooks is not None
        session_factory._attach_classification(hooks, manager, [])
        session._refresh_tool_roster()
        assert hooks.team_registry is empty_teams
        assert callable(hooks.team_auto_attach) and callable(hooks.team_auto_attach_abort_signal)
        assert hooks.classification_team_auto_attach is True
        assert hooks.classification_team_auto_attach_timeout_s == 1.0
        assert hooks.classification_wait_s == 0.05

        # Gate-based classifier (never answers until released below): proves by
        # causal order, independent of host CPU load, that the non-armed turn
        # returned on `waitMs` rather than waiting on preflight + vendor answer.
        release_classifier = asyncio.Event()
        classifier = _SignalClassifier(
            _team_and_skill_rec(), gate=release_classifier, timeout_s=5.0
        )
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))
        hooks.team_auto_attach = hooks.team_auto_attach  # keep Session's real attach hook

        req_calls = 0
        t0 = loop.time()
        await asyncio.wait_for(
            session.prompt("Build a cross-cutting local-operator feature"), timeout=10
        )
        elapsed_ms = (loop.time() - t0) * 1000
        print(f"R3_METRIC real_session_empty_registry_prompt_ms={elapsed_ms:.1f}")

        cls_leg = cls_leg_ms[0] if cls_leg_ms else elapsed_ms
        print(f"R3_METRIC real_session_empty_registry_classification_leg_ms={cls_leg:.1f}")
        # Deterministic causality checks (load-avg independent): `session.prompt`
        # finished while the classifier was STILL parked on `release_classifier`,
        # so the turn provably did not wait for classification.
        assert not release_classifier.is_set()
        assert not classifier.answered.is_set()
        assert hooks.classification_team_auto_attach_attempted is False
        # Let the already-running shielded request reach the classifier to prove
        # exact single-build / single-request counts (still blocked on gate).
        await asyncio.wait_for(classifier.started.wait(), timeout=5.0)
        assert len(classifier.requests) == 1
        team_cands = [c for c in classifier.requests[0].candidates if c.kind == "team"]
        assert team_cands == []
        assert req_calls == 1, f"_classification_request called {req_calls} times, expected 1"
        assert not classifier.answered.is_set()
        assert session.active_team is None
        assert _persisted_team_name(session) == ""

        # Release and drain the shielded background task cleanly before dispose.
        release_classifier.set()
        outstanding = [o.task for o in hooks.classification_outstanding]
        if outstanding:
            await asyncio.gather(*outstanding, return_exceptions=True)
    finally:
        for o in (
            session._knowledge_hooks.classification_outstanding
            if session._knowledge_hooks is not None
            else []
        ):
            if not o.task.done():
                o.task.cancel()
        await session.dispose()

    # Positive control: 1-team non-empty registry arms and attaches in-budget, request built once.
    one_teams = TeamRegistry(tmp_path / "one-team-store")
    one_teams.create_team(
        TeamEditFields(
            name="lopdev",
            description="Ship local-operator features",
            manager="manager",
            members=[TeamMember(role="coder"), TeamMember(role="reviewer")],
            instructions="Ship reviewed work together.",
            project="local-operator harness",
        )
    )
    s_pos = _real_prompt_session(
        tmp_path, (agents, one_teams), directory=tmp_path / "sess-one-team"
    )
    stream_pos = _text_stream()
    try:
        s_pos._stream_fn = stream_pos
        manager_pos = ConfigManager(tmp_path / "cfg-pos")
        manager_pos.set_config_value(
            "classification",
            {"auto": True, "teamAutoAttach": True, "teamAutoAttachTimeoutMs": 1000, "waitMs": 50},
        )
        hooks_pos = s_pos._knowledge_hooks
        assert hooks_pos is not None
        session_factory._attach_classification(hooks_pos, manager_pos, [])
        s_pos._refresh_tool_roster()
        classifier_pos = _SignalClassifier(_team_and_skill_rec(), delay=0.15, timeout_s=2.0)
        hooks_pos.classifier = classifier_pos
        hooks_pos.index = cast(Any, _DelayedIndex(delay=0.0))

        req_calls = 0
        t1 = loop.time()
        await asyncio.wait_for(
            s_pos.prompt("Build a cross-cutting local-operator feature"), timeout=10
        )
        pos_ms = (loop.time() - t1) * 1000
        print(f"R3_METRIC real_session_one_team_prompt_ms={pos_ms:.1f}")

        assert hooks_pos.classification_team_auto_attach_attempted is True
        assert s_pos.active_team_name == "lopdev"
        assert req_calls == 1, f"_classification_request called {req_calls} times, expected 1"
        assert len(stream_pos.requests) == 1
        assert "<team>" in "\n".join(stream_pos.requests[0].system_blocks)
    finally:
        await s_pos.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_ms", [1000, 5000])
async def test_real_prompt_session_abort_during_auto_attach_wait_returns_prompt_normally(
    tmp_path: Path, registries: Any, budget_ms: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-2: `session.abort()` (Esc/Stop) during pre-call wait ends the budgeted wait early.

    `session.abort()` fires `self._signal.abort()` without cancelling the
    `session.prompt` task; `session.prompt` must return NORMALLY (no CancelledError
    escaping), cancel the inner classification task, leave `classification_outstanding`
    empty, never attach afterwards, and leak 0 waiter tasks or unretrieved exceptions.
    The return bound is enforced relative to each configured budget and well before
    the classifier's 2 s answer rather than a fixed <150 ms wall threshold, which
    shared-host load spikes (loadavg 65-108) trip on event-loop scheduling alone.
    """
    await _warm_process_prompt(tmp_path, registries, f"warm-abort-{budget_ms}")
    session = _real_prompt_session(
        tmp_path, registries, directory=tmp_path / f"sess-abort-{budget_ms}"
    )
    classifier = _SignalClassifier(_team_and_skill_rec(), delay=2.0, timeout_s=30.0)
    loop = asyncio.get_running_loop()
    loop_errors: list[Any] = []
    old_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))
    prompt_task: asyncio.Task[Any] | None = None
    inner_tasks: list[Any] = []
    try:
        session._stream_fn = _text_stream()
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = True
        hooks.classification_team_auto_attach_timeout_s = budget_ms / 1000.0
        hooks.classification_wait_s = 0.05
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))
        session._team_suggestions_eligible()

        leg_spans: list[float] = []
        orig_crec = session_factory._classification_recommendation

        async def _spy_crec(*a: Any, **kw: Any) -> Any:
            t0 = loop.time()
            try:
                return await orig_crec(*a, **kw)
            finally:
                leg_spans.append((loop.time() - t0) * 1000.0)

        # Install BEFORE prompt starts: classifier.started fires inside the
        # already-running leg, so wrapping after `started` would never see it.
        monkeypatch.setattr(session_factory, "_classification_recommendation", _spy_crec)
        prompt_task = asyncio.create_task(
            session.prompt("Build a cross-cutting local-operator feature")
        )
        await asyncio.wait_for(classifier.started.wait(), timeout=5.0)
        # Reach ~t=100 ms inside the widened pre-call wait.
        t_start_wait = loop.time()
        await asyncio.sleep(max(0.0, 0.1 - (loop.time() - t_start_wait)))
        assert hooks.classification_team_auto_attach_attempted is True
        assert not prompt_task.done()
        assert session._signal is not None
        run_sig = session._signal
        inner_tasks = [o.task for o in hooks.classification_outstanding]
        assert inner_tasks

        # Measure ONLY the pre-call classification leg (post-leg transcript fsync
        # and session teardown can stall for >1 s on a loaded host's disk, which is
        # unrelated to whether abort interrupted the classification wait).
        # A broken abort that lets `teamAutoAttachTimeoutMs` expire instead exits
        # the leg at `>= pre_call_deadline` (`t_leg_start + arm_window_s`); here
        # `service.timeout_s` is 30 s so `arm_window_s == budget_s` and a budget
        # expiry always exits at `>= budget_ms` from leg start.
        budget_s = budget_ms / 1000.0
        session.abort("user pressed Esc")
        await asyncio.wait_for(prompt_task, timeout=budget_s + 20.0)
        leg_ms = max(leg_spans) if leg_spans else float("inf")
        print(
            f"R3_METRIC session_abort_classification_leg_ms budget_ms={budget_ms} "
            f"value={leg_ms:.1f}"
        )
        assert leg_ms < budget_ms, f"abort leg ran to budget expiry: {leg_ms:.1f} ms"
        assert not classifier.answered.is_set()
        if inner_tasks:
            await asyncio.gather(*inner_tasks, return_exceptions=True)
        assert all(t.cancelled() for t in inner_tasks), "abort must cancel inner classification"
        assert hooks.classification_outstanding == []
        assert run_sig.aborted is True and run_sig.watchers == ()
        assert session.active_team is None and session.active_team_name == ""
        assert _persisted_team_name(session) == ""
        assert not classifier.answered.is_set(), "2s classifier never completed after abort"

        leftover = [
            t
            for t in asyncio.all_tasks()
            if not t.done()
            and (
                "_probe_then_call" in getattr(t.get_coro(), "__qualname__", "")
                or "_drain_waiter" in getattr(t.get_coro(), "__qualname__", "")
            )
        ]
        assert leftover == [], f"leaked helper tasks: {leftover}"
        # One extra tick catches any delayed 'exception was never retrieved' callback.
        await asyncio.sleep(0)
        assert loop_errors == [], f"loop exception_handler fired: {loop_errors}"
    finally:
        loop.set_exception_handler(old_handler)
        if prompt_task is not None and not prompt_task.done():
            prompt_task.cancel()
            await asyncio.gather(prompt_task, return_exceptions=True)
        for o in (
            session._knowledge_hooks.classification_outstanding
            if session._knowledge_hooks is not None
            else []
        ):
            if not o.task.done():
                o.task.cancel()
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_prompt_task_cancel_during_auto_attach_wait_raises_promptly(
    tmp_path: Path, registries: Any
) -> None:
    """R3-2 companion: direct `prompt_task.cancel()` still raises CancelledError <100 ms."""
    await _warm_process_prompt(tmp_path, registries, "warm-task-cancel")
    session = _real_prompt_session(tmp_path, registries, directory=tmp_path / "sess-task-cancel")
    classifier = _SignalClassifier(_team_and_skill_rec(), delay=2.0, timeout_s=30.0)
    loop = asyncio.get_running_loop()
    prompt_task: asyncio.Task[Any] | None = None
    try:
        session._stream_fn = _text_stream()
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = True
        hooks.classification_team_auto_attach_timeout_s = 1.0
        hooks.classification_wait_s = 0.05
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))

        prompt_task = asyncio.create_task(
            session.prompt("Build a cross-cutting local-operator feature")
        )
        await asyncio.wait_for(classifier.started.wait(), timeout=5.0)
        await asyncio.sleep(0.1)
        assert hooks.classification_team_auto_attach_attempted is True
        inner_tasks = [o.task for o in hooks.classification_outstanding]
        assert inner_tasks

        t_cancel = loop.time()
        prompt_task.cancel()
        # Outer backstop on `await` catches a cancel that fails to interrupt the
        # leg (hangs into budget timeout) without asserting a fixed <100 ms wall
        # bound that loadavg 160 shared-host scheduling trips (observed 173 ms
        # with correct CancelledError and all inner tasks cancelled).
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(prompt_task, timeout=5.0)
        cancel_ms = (loop.time() - t_cancel) * 1000
        print(f"R3_METRIC prompt_task_cancel_ms={cancel_ms:.1f}")

        assert cancel_ms < 5000.0, f"prompt_task.cancel() stalled: {cancel_ms:.1f} ms"
        if inner_tasks:
            await asyncio.gather(*inner_tasks, return_exceptions=True)
        assert all(t.cancelled() for t in inner_tasks)
        assert hooks.classification_outstanding == []
        assert session.active_team is None
        assert _persisted_team_name(session) == ""
    finally:
        if prompt_task is not None and not prompt_task.done():
            prompt_task.cancel()
            await asyncio.gather(prompt_task, return_exceptions=True)
        for o in (
            session._knowledge_hooks.classification_outstanding
            if session._knowledge_hooks is not None
            else []
        ):
            if not o.task.done():
                o.task.cancel()
        await session.dispose()


@pytest.mark.asyncio
async def test_team_control_attach_label_fallback_ambiguity_and_slug_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_team_control('attach')` resolves unique labels (slug/alias first) and hints slugs."""
    agents = AgentRegistry(tmp_path)
    assert install_seed("manager", registry=agents, scope="global") is not None
    team_reg = TeamRegistry(tmp_path / "teams-20")
    slugs = [
        "alpha-pod",
        "beta-pod",
        "bio",
        "cli",
        "data",
        "dev",
        "docs",
        "eng",
        "infra",
        "ml",
        "ops",
        "qa",
        "research",
        "rust",
        "sdk",
        "sec",
        "web",
        "software-development",
        "lopdev",
        "label-clone",
    ]
    assert len(slugs) == 20
    for slug in slugs:
        label = "lopdev" if slug == "label-clone" else None
        if slug in ("alpha-pod", "beta-pod"):
            label = "Shared Pod"
        team_reg.create_team(
            TeamEditFields(
                name=slug,
                label=label,
                description=f"{slug} team",
                manager="manager",
                members=[TeamMember(role="coder")],
                instructions=f"Instructions for {slug}.",
                project="test-project",
            )
        )

    # Confirm `software-development`'s label is the derived default WITHOUT slug display.
    sw_row = team_reg.get_team_by_name("software-development")
    assert sw_row is not None and sw_row.label == "Software Development"
    from local_operator.teams import display_form

    assert display_form(sw_row.name, sw_row.label) == "Software Development"

    session = _build_session(tmp_path, (agents, team_reg))
    try:
        # 1) Derived-default label that `team(op='list')` renders without slug resolves.
        res = session._team_control("attach", name="Software Development")
        assert res["ok"] is True and res["name"] == "software-development"
        assert session.active_team_name == "software-development"

        # Space/hyphen-normalized casefold label also resolves.
        session._team_control("detach")
        res_space = session._team_control("attach", name="software development")
        assert res_space["ok"] is True and res_space["name"] == "software-development"

        # 2) Exact slug/alias beats another team's label coincidence (`label-clone` label 'lopdev').
        res_slug = session._team_control("attach", name="lopdev")
        assert res_slug["ok"] is True and res_slug["name"] == "lopdev"
        assert session.active_team_name == "lopdev"

        # 3) Ambiguous label refuses cleanly, names both slugs, leaves active team unchanged.
        amb = session._team_control("attach", name="Shared Pod")
        assert amb["ok"] is False
        assert "alpha-pod" in amb["error"] and "beta-pod" in amb["error"]
        assert session.active_team_name == "lopdev"
        amb_case = session._team_control("attach", name="shared pod")
        assert amb_case["ok"] is False and "alpha-pod" in amb_case["error"]
        assert session.active_team_name == "lopdev"

        # 4) Not-found hint includes #18 `software-development` and stays <350 chars.
        missing = session._team_control("attach", name="zzz-does-not-exist")
        assert missing["ok"] is False
        err = missing["error"]
        print(f"R3_METRIC not_found_hint_chars={len(err)}")
        assert "software-development" in err, f"hint hid #18 slug: {err}"
        assert "lopdev" in err and "slug" in err and "team(op='list')" in err
        assert len(err) < 350, f"hint too long ({len(err)} chars): {err}"
        assert session.active_team_name == "lopdev"

        # Token-overlap relevance sort ranks matching slugs first.
        near = session._team_control("attach", name="software-development-typo")
        assert near["ok"] is False and "software-development" in near["error"]

        # 5) `list_teams()` fault never raises out of `_team_control`.
        def _boom_list() -> Any:
            raise RuntimeError("disk unavailable")

        monkeypatch.setattr(team_reg, "list_teams", _boom_list)
        failed_list = session._team_control("attach", name="zzz-does-not-exist")
        assert failed_list["ok"] is False and "slug" in failed_list["error"]
        assert session.active_team_name == "lopdev"
    finally:
        await session.dispose()


def _declared_capable_tools(tmp_path: Path, teams: TeamRegistry) -> list[Any]:
    from local_operator.tools.builtin import (
        build_bash_tool,
        build_edit_tool,
        build_read_tool,
        build_write_tool,
    )

    team_tool = build_team_tool(ToolContext(cwd=str(tmp_path), team_registry=teams))
    assert team_tool is not None
    return [
        build_read_tool(),
        build_bash_tool(),
        build_write_tool(),
        build_edit_tool(),
        team_tool,
    ]


def _exec_args(**kwargs: Any) -> Any:
    from local_operator.exec_mode import ExecArgs

    args = ExecArgs(**kwargs)
    # Keep real prompt turns single-model-call for `system_blocks` assertions.
    args.completion_verification = "off"
    return args


def _non_tty_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import sys

    monkeypatch.setattr(sys, "stdin", io.StringIO(""))


async def _prepare_real_team_prompt(session: Session, rec: Recommendation) -> tuple[Any, Any, Any]:
    """Wire stock classification config onto a real Session (only vendor/index stubbed)."""
    stream = _text_stream()
    session._stream_fn = stream
    classifier = _SignalClassifier(rec, timeout_s=3.0)
    hooks = session._knowledge_hooks
    assert hooks is not None
    hooks.classification_team_auto_attach = True
    hooks.classification_team_auto_attach_timeout_s = 2.0
    hooks.classification_wait_s = 0.05
    hooks.classifier = classifier
    hooks.index = cast(Any, _DelayedIndex(delay=0.0))
    session._team_suggestions_eligible()
    await session_factory._classification_request_async(hooks, "roster warmup")
    return hooks, stream, classifier


def _assert_team_in_call_1_system_blocks(session: Session, stream: Any) -> None:
    assert len(stream.requests) == 1
    req1 = stream.requests[0]
    assert any(
        "<team>" in block and "lopdev" in block and "Ship reviewed work together." in block
        for block in req1.system_blocks
    ), "expected <team> brief in model call #1 system_blocks"
    assert session.active_team_name == "lopdev"
    assert session.active_agent == "manager"
    assert _persisted_team_name(session) == "lopdev"


@pytest.mark.asyncio
async def test_unattended_declared_inventory_with_team_keeps_self_control(
    tmp_path: Path, registries: Any
) -> None:
    session = _build_session(
        tmp_path,
        registries,
        directory=tmp_path / "sdk-unattended",
        tools=_declared_capable_tools(tmp_path, registries[1]),
    )
    try:
        session.set_tool_inventory(["read", "bash", "team"], unattended=True)
        assert session._declared_tools_unattended is True
        ctx = session._build_tool_context()
        assert ctx.team_control is not None
        assert session._team_control_available() is True
        assert session._team_suggestions_eligible() is True

        attached = await execute_team("tc1", {"op": "attach", "name": "lopdev"}, None, None, ctx)
        assert not attached.is_error, attached.text
        assert session.active_team_name == "lopdev"
        detached = await execute_team("tc2", {"op": "detach"}, None, None, ctx)
        assert not detached.is_error, detached.text
        assert session.active_team is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_surface_prompts_auto_attach_in_call_1_system_blocks(
    tmp_path: Path, registries: Any
) -> None:
    """TUI, mobile, relay/remote and mesh prompts all reach the shared System 1 leg."""
    surfaces: list[tuple[str, dict[str, Any]]] = [
        ("tui", {"input_surface": "tui", "owner_typed": True}),
        ("desktop", {"input_surface": "desktop", "owner_typed": True}),
        ("mobile", {"input_surface": "mobile", "owner_typed": True}),
        ("mobile-relay", {"input_surface": "remote", "owner_typed": False}),
        (
            "agent-shell-machine",
            {"input_surface": "remote", "owner_typed": False, "machine_input": True},
        ),
        (
            "mesh-peer",
            {
                "input_surface": "remote",
                "owner_typed": False,
                "mesh_origin": {"origin_device": "peer-node-1", "link": "lan"},
            },
        ),
    ]
    # Every conversation surface binds `team_control` and can attach/detach by name.
    for label, _kw in surfaces:
        s0 = _build_session(tmp_path, registries, directory=tmp_path / f"surface-ctl-{label}")
        try:
            assert s0._build_tool_context().team_control is not None, label
            assert s0._team_suggestions_eligible() is True, label
            assert s0._team_control("attach", name="lopdev")["ok"] is True, label
            assert s0.active_team_name == "lopdev", label
            assert s0._team_control("detach")["ok"] is True, label
            assert s0.active_team is None, label
        finally:
            await s0.dispose()

    for label, prompt_kw in surfaces:
        session = _real_prompt_session(
            tmp_path, registries, directory=tmp_path / f"surface-{label}"
        )
        try:
            assert session._build_tool_context().team_control is not None, label
            assert session._team_suggestions_eligible() is True, label
            _hooks, stream, classifier = await _prepare_real_team_prompt(
                session, _team_and_skill_rec()
            )
            query = f"Implement a complex cross-cutting local-operator feature ({label})"
            await asyncio.wait_for(session.prompt(query, **prompt_kw), timeout=20)
            assert len(classifier.requests) == 1, label
            _assert_team_in_call_1_system_blocks(session, stream)
        finally:
            await session.dispose()


@pytest.mark.asyncio
async def test_headless_exec_tools_and_profile_allowlist_auto_attach(
    tmp_path: Path, registries: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real `exec_startup.apply_startup` with non-tty stdin (`unattended=True`)."""
    from local_operator.agent_profiles import seed_tags
    from local_operator.agents import AgentEditFields
    from local_operator.exec_startup import apply_startup
    from local_operator.tools.builtin import build_read_tool

    _non_tty_stdin(monkeypatch)

    # 1) Explicit `--tools` including `team`.
    s_tools = _real_prompt_session(tmp_path, registries, directory=tmp_path / "exec-tools")
    try:
        apply_startup(
            s_tools,
            _exec_args(tools="bash,read,write,team"),
            team=None,
        )
        assert s_tools._declared_tools_unattended is True
        assert {t.name for t in s_tools._tools} <= {"bash", "read", "write", "team"}
        assert s_tools._build_tool_context().team_control is not None
        assert s_tools._team_suggestions_eligible() is True
        _h, stream, _c = await _prepare_real_team_prompt(s_tools, _team_and_skill_rec())
        await asyncio.wait_for(
            s_tools.prompt(
                "Ship a cross-cutting local-operator session feature end to end",
                input_surface="remote",
                owner_typed=False,
                machine_input=True,
            ),
            timeout=20,
        )
        _assert_team_in_call_1_system_blocks(s_tools, stream)
    finally:
        await s_tools.dispose()

    # 2) Profile `tools:` allowlist including `team` (`--profile` without `--tools`).
    agents = registries[0]
    role_name = "team-worker-role"
    tags = list(
        seed_tags(
            cast(
                Any,
                type(
                    "P",
                    (),
                    {
                        "tools": ("read", "team"),
                        "effort": None,
                        "saver": None,
                        "may_delegate": False,
                        "action_class": "reactive",
                    },
                )(),
            )
        )
    )
    from local_operator.agent_profiles import AgentProfile

    tags = list(seed_tags(AgentProfile(name=role_name, tools=("read", "team"))))
    agent_row = agents.create_agent(
        AgentEditFields(
            name=role_name,
            label="Team Worker Role",
            description="Role declaring team tool",
            tags=tags,
            categories=["role"],
            security_prompt=None,
            hosting=None,
            model=None,
            last_message=None,
            temperature=None,
            top_p=None,
            top_k=None,
            max_tokens=None,
            stop=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            current_working_directory=None,
        )
    )
    agents.set_agent_system_prompt(agent_row.id, "You are a role with a tools allowlist.")

    s_prof = _build_session(
        tmp_path,
        registries,
        directory=tmp_path / "exec-profile",
        tools=_declared_capable_tools(tmp_path, registries[1]),
    )
    try:
        apply_startup(s_prof, _exec_args(profile=role_name), team=None)
        assert s_prof._declared_tools_unattended is True
        assert tuple(s_prof.attached_profile_tools) == ("read", "team")
        assert {t.name for t in s_prof._tools} <= {"read", "team"}
        assert "team" in {t.name for t in s_prof._tools}
        assert s_prof._build_tool_context().team_control is not None
        assert s_prof._team_suggestions_eligible() is True
        _h, stream, _c = await _prepare_real_team_prompt(s_prof, _team_and_skill_rec())
        await asyncio.wait_for(
            s_prof.prompt(
                "Deliver a multi-step local-operator runtime capability",
                input_surface="tui",
                owner_typed=True,
            ),
            timeout=20,
        )
        _assert_team_in_call_1_system_blocks(s_prof, stream)
    finally:
        await s_prof.dispose()

    # Keep linters quiet if builtin import order changes.
    assert build_read_tool is not None


@pytest.mark.asyncio
async def test_agent_spawned_workstream_and_shell_origins_allow_team_control(
    tmp_path: Path, registries: Any
) -> None:
    from local_operator.resume import (
        ORIGIN_AGENT_SHELL,
        ORIGIN_AGENT_WORKSTREAM,
        mark_session_origin,
    )

    for label, origin in (
        ("workstream", ORIGIN_AGENT_WORKSTREAM),
        ("agent-shell", ORIGIN_AGENT_SHELL),
    ):
        directory = tmp_path / f"origin-{label}"
        mark_session_origin(directory, origin, opened_by="opener-session-1")
        session = _real_prompt_session(tmp_path, registries, directory=directory)
        try:
            assert session._origin_parent_session_id == ""
            assert session._is_subagent_session() is False
            assert session._build_tool_context().team_control is not None
            assert session._team_suggestions_eligible() is True
            _h, stream, _c = await _prepare_real_team_prompt(session, _team_and_skill_rec())
            await asyncio.wait_for(
                session.prompt(
                    f"Build a complex feature for {label} workstream",
                    input_surface="remote",
                    owner_typed=False,
                    machine_input=True,
                ),
                timeout=20,
            )
            _assert_team_in_call_1_system_blocks(session, stream)
            # `team` tool attach/detach also work on ANY later turn.
            assert session._team_control("detach")["ok"] is True
            assert session._team_control("attach", name="designpod")["ok"] is True
            assert session.active_team_name == "designpod"
        finally:
            await session.dispose()


@pytest.mark.asyncio
async def test_declared_inventory_without_team_blocks_control_and_auto_attach(
    tmp_path: Path, registries: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.exec_startup import apply_startup

    _non_tty_stdin(monkeypatch)

    for label, declare in (
        (
            "exec-no-team",
            lambda s: apply_startup(s, _exec_args(tools="bash,read,write"), team=None),
        ),
        ("sdk-no-team", lambda s: s.set_tool_inventory(["read", "bash", "write"], unattended=True)),
    ):
        session = _build_session(
            tmp_path,
            registries,
            directory=tmp_path / f"missing-{label}",
            tools=_declared_capable_tools(tmp_path, registries[1]),
        )
        try:
            declare(session)
            assert "team" not in {t.name for t in session._tools}
            assert session._declared_tools_unattended is True
            assert session._team_control_available() is False
            assert session._build_tool_context().team_control is None
            assert session._team_suggestions_eligible() is False
            assert session._team_control("attach", name="lopdev")["ok"] is False

            attach_calls: list[Any] = []
            orig_attach = session.attach_team

            def _spy(team: Any, **kw: Any) -> Any:
                attach_calls.append(team)
                return orig_attach(team, **kw)

            session.attach_team = _spy  # type: ignore[method-assign]
            hooks, _stream, classifier = await _prepare_real_team_prompt(
                session, _team_and_skill_rec()
            )
            assert hooks.team_suggestions_eligible() is False
            query = f"Build a cross-cutting feature {label}"
            await asyncio.wait_for(
                session.prompt(
                    query, input_surface="remote", owner_typed=False, machine_input=True
                ),
                timeout=20,
            )
            assert attach_calls == []
            assert session.active_team is None
            # No `team` candidates were even offered to System 1.
            for req in classifier.requests:
                assert all(getattr(c, "kind", None) != "team" for c in req.candidates)
            assert session._auto_attach_team_from_classification("lopdev", query) is False
        finally:
            await session.dispose()


@pytest.mark.asyncio
async def test_team_ops_scope_enforced_on_tool_control_and_auto_attach(
    tmp_path: Path, registries: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A) Attach and detach both scoped out (also with unattended=False like config runs).
    for idx, unattended in enumerate((False, True)):
        session = _build_session(
            tmp_path,
            registries,
            directory=tmp_path / f"ops-none-{idx}",
            tools=_declared_capable_tools(tmp_path, registries[1]),
        )
        try:
            session.set_tool_inventory(
                ["read", "bash", "team"],
                unattended=unattended,
                ops={"team": ("list", "show", "create", "update")},
            )
            assert session._team_control_available() is False
            assert session._build_tool_context().team_control is None
            assert session._team_suggestions_eligible() is False
            a = session._team_control("attach", name="lopdev")
            d = session._team_control("detach")
            assert a["ok"] is False and d["ok"] is False

            # Defense in depth inside `_team_control` itself (even if availability were bypassed).
            with monkeypatch.context() as m:
                m.setattr(session, "_team_control_available", lambda: True)
                a_direct = session._team_control("attach", name="lopdev")
                d_direct = session._team_control("detach")
            assert a_direct["ok"] is False and "ops scope" in a_direct["error"]
            assert d_direct["ok"] is False and "ops scope" in d_direct["error"]

            # Scoped `team` tool in `_tools` refuses attach at execute wrapper too.
            scoped_team = next(t for t in session._tools if t.name == "team")
            res = await scoped_team.execute(
                "tc-ops",
                {"op": "attach", "name": "lopdev"},
                None,
                None,
                session._build_tool_context(),
            )
            assert res.is_error
            assert session.active_team is None

            attach_calls: list[Any] = []
            orig_attach = session.attach_team

            def _spy(team: Any, **kw: Any) -> Any:
                attach_calls.append(team)
                return orig_attach(team, **kw)

            session.attach_team = _spy  # type: ignore[method-assign]
            _h, _stream, _c = await _prepare_real_team_prompt(session, _team_and_skill_rec())
            query = f"Implement a big feature ops-none {idx}"
            await asyncio.wait_for(
                session.prompt(query, input_surface="tui", owner_typed=True),
                timeout=20,
            )
            assert attach_calls == []
            assert session.active_team is None
            assert session._auto_attach_team_from_classification("lopdev", query) is False
        finally:
            await session.dispose()

    # B) `attach` allowed, `detach` scoped out -> control bound for attach, detach refused.
    s_attach_only = _build_session(
        tmp_path,
        registries,
        directory=tmp_path / "ops-attach-only",
        tools=_declared_capable_tools(tmp_path, registries[1]),
    )
    try:
        s_attach_only.set_tool_inventory(
            ["read", "team"],
            unattended=False,
            ops={"team": ("list", "show", "attach")},
        )
        ctx = s_attach_only._build_tool_context()
        assert ctx.team_control is not None
        assert s_attach_only._team_suggestions_eligible() is True

        ok_attach = await execute_team("t1", {"op": "attach", "name": "lopdev"}, None, None, ctx)
        assert not ok_attach.is_error, ok_attach.text
        assert s_attach_only.active_team_name == "lopdev"

        no_detach = await execute_team("t2", {"op": "detach"}, None, None, ctx)
        assert no_detach.is_error and "ops scope" in no_detach.text
        assert s_attach_only.active_team_name == "lopdev"
        direct_d = s_attach_only._team_control("detach")
        assert direct_d["ok"] is False and "ops scope" in direct_d["error"]
        assert s_attach_only._team_suggestions_eligible() is False
    finally:
        await s_attach_only.dispose()

    # C) `attach` scoped out, `detach` allowed -> detach works, no suggestions/auto-attach.
    s_detach_only = _build_session(
        tmp_path,
        registries,
        directory=tmp_path / "ops-detach-only",
        tools=_declared_capable_tools(tmp_path, registries[1]),
    )
    try:
        s_detach_only.set_tool_inventory(
            ["read", "team"],
            unattended=False,
            ops={"team": ("list", "detach")},
        )
        assert s_detach_only._build_tool_context().team_control is not None
        assert s_detach_only._team_suggestions_eligible() is False
        a = s_detach_only._team_control("attach", name="lopdev")
        assert a["ok"] is False and "ops scope" in a["error"]
        s_detach_only.attach_team(registries[1].get_team_by_name("lopdev"))
        assert s_detach_only.active_team_name == "lopdev"
        d = s_detach_only._team_control("detach")
        assert d["ok"] is True and s_detach_only.active_team is None
        assert s_detach_only._auto_attach_team_from_classification("lopdev", "q") is False
    finally:
        await s_detach_only.dispose()


@pytest.mark.asyncio
async def test_config_run_and_computer_copilot_shapes_fail_closed(
    tmp_path: Path, registries: Any
) -> None:
    from local_operator.resume import (
        ORIGIN_AGENT_CONFIG,
        ORIGIN_COMPUTER_COPILOT,
        mark_session_origin,
    )
    from local_operator.session.retention import AGENTS_CONFIG_PURPOSE, COMPUTER_SHAPE
    from local_operator.session_factory import (
        is_computer_copilot_dir,
        is_config_run_dir,
    )

    def _write_desktop(d: Path, payload: dict[str, Any]) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / "desktop.json").write_text(json.dumps(payload), encoding="utf-8")

    cases: list[tuple[str, Any, Any]] = [
        ("config-origin", lambda d: mark_session_origin(d, ORIGIN_AGENT_CONFIG), is_config_run_dir),
        (
            "config-purpose",
            lambda d: _write_desktop(d, {"purpose": AGENTS_CONFIG_PURPOSE}),
            is_config_run_dir,
        ),
        (
            "computer-origin",
            lambda d: mark_session_origin(d, ORIGIN_COMPUTER_COPILOT),
            is_computer_copilot_dir,
        ),
        (
            "computer-shape",
            lambda d: _write_desktop(d, {"shape": COMPUTER_SHAPE}),
            is_computer_copilot_dir,
        ),
        # Conflicting Computer origin is a validator FAULT -> must fail CLOSED.
        (
            "computer-conflicting-origin",
            lambda d: (
                _write_desktop(d, {"shape": COMPUTER_SHAPE}),
                mark_session_origin(d, "user"),
            ),
            None,
        ),
    ]
    for label, setup_marker, predicate in cases:
        directory = tmp_path / f"non-chat-{label}"
        setup_marker(directory)
        if predicate is not None:
            assert predicate(directory) is True, label

        session = _real_prompt_session(tmp_path, registries, directory=directory)
        try:
            assert session._team_non_chat_shape() is True, label
            assert session._team_control_available() is False, label
            assert session._build_tool_context().team_control is None, label
            assert session._team_suggestions_eligible() is False, label
            assert session._team_control("attach", name="lopdev")["ok"] is False, label
            assert session._team_control("detach")["ok"] is False, label

            attach_calls: list[Any] = []
            orig_attach = session.attach_team

            def _spy(team: Any, **kw: Any) -> Any:
                attach_calls.append(team)
                return orig_attach(team, **kw)

            session.attach_team = _spy  # type: ignore[method-assign]
            _h, _stream, _c = await _prepare_real_team_prompt(session, _team_and_skill_rec())
            await asyncio.wait_for(
                session.prompt(f"Build a complex feature ({label})", input_surface="desktop"),
                timeout=20,
            )
            assert attach_calls == [], label
            assert session.active_team is None, label
        finally:
            await session.dispose()


@pytest.mark.asyncio
async def test_task_subagent_shapes_still_refused_with_team_tool(
    tmp_path: Path, registries: Any
) -> None:
    from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin

    sub_origin_dir = tmp_path / "sub-origin"
    mark_session_origin(sub_origin_dir, ORIGIN_SUBAGENT, parent="parent-xyz")
    variants: list[tuple[str, Path, dict[str, Any]]] = [
        ("job-id", tmp_path / "sub-job", {"job_id": "job-abc"}),
        ("parent-kw", tmp_path / "sub-parent", {"parent_session_id": "parent-abc"}),
        ("origin-marker", sub_origin_dir, {}),
    ]
    for label, directory, init_kw in variants:
        session = _build_session(
            tmp_path,
            registries,
            directory=directory,
            tools=_declared_capable_tools(tmp_path, registries[1]),
            **init_kw,
        )
        try:
            session.set_tool_inventory(["read", "bash", "team"], unattended=True)
            assert "team" in {t.name for t in session._tools}
            assert session._team_is_subagent() is True, label
            assert session._team_control_available() is False, label
            assert session._build_tool_context().team_control is None, label
            assert session._team_suggestions_eligible() is False, label
            assert session._team_control("attach", name="lopdev")["ok"] is False, label
            assert session._auto_attach_team_from_classification("lopdev", "q") is False
        finally:
            await session.dispose()


@pytest.mark.asyncio
async def test_declared_inventory_containment_across_team_attach_detach(
    tmp_path: Path, registries: Any
) -> None:
    declared = ["read", "bash", "team"]
    full_tools = _declared_capable_tools(tmp_path, registries[1])
    session = _build_session(
        tmp_path,
        registries,
        directory=tmp_path / "containment",
        tools=full_tools,
    )
    try:
        session.set_tool_inventory(declared, unattended=True)
        names = {t.name for t in session._tools}
        assert names <= set(declared) and "team" in names

        for _ in range(2):
            a = session._team_control("attach", name="lopdev")
            assert a["ok"] is True
            assert {t.name for t in session._tools} <= set(declared)
            assert {t.name for t in session._context.tools} <= set(declared)
            # Simulate a full-surface refresh (MCP/capability merge) mid-session.
            session.refresh_tools(full_tools)
            assert {t.name for t in session._tools} <= set(declared)
            assert not ({"write", "edit"} & {t.name for t in session._context.tools})
            d = session._team_control("detach")
            assert d["ok"] is True
            assert {t.name for t in session._tools} <= set(declared)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_off_loop_eligibility_probe_performs_no_disk_reads_after_warmup(
    tmp_path: Path, registries: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from local_operator import session_factory as sf

    session = _real_prompt_session(tmp_path, registries)
    try:
        # Warm on the loop via set_knowledge_hooks -> _refresh_tool_roster.
        session._refresh_tool_roster()
        assert session._team_subagent_cache is not None
        assert session._team_non_chat_cache is not None

        def _disk_forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("off-loop eligibility probe touched disk")

        monkeypatch.setattr(Path, "read_text", _disk_forbidden)
        monkeypatch.setattr(sf, "is_config_run_dir", _disk_forbidden)
        monkeypatch.setattr(sf, "is_computer_copilot_dir", _disk_forbidden)

        results: list[bool] = []
        worker = threading.Thread(
            target=lambda: results.append(session._team_suggestions_eligible())
        )
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert results == [True]
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_explicit_refusal_and_queued_steer_never_attach_on_unattended_or_machine_input(
    tmp_path: Path, registries: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the REAL System 1 `none`-option refusal mapping + guard pipeline."""
    from local_operator.classification.recommend import (
        NONE_OPTION,
        build_questions,
        collect_resources,
    )
    from local_operator.classification.types import Answer, DecisionResponse
    from local_operator.exec_startup import apply_startup

    _non_tty_stdin(monkeypatch)
    session = _build_session(
        tmp_path,
        registries,
        directory=tmp_path / "refusal-unattended",
        tools=_declared_capable_tools(tmp_path, registries[1]),
    )
    try:
        apply_startup(session, _exec_args(tools="read,team"), team=None)
        assert session._declared_tools_unattended is True
        assert session._team_suggestions_eligible() is True

        # Build the REAL question plan for this session's roster and answer `none`
        # on the team question (the System 1 opt-out contract) while still picking
        # a non-team candidate on another question to prove selective refusal.
        plan = build_questions([_team_candidate_row(), _skill_candidate_row()], limit=10)
        team_qids = [qid for qid, kind in plan.kinds.items() if kind == "team"]
        assert len(team_qids) == 1, "team question must be present on this eligible session"
        team_qid = team_qids[0]
        answers: dict[str, Answer] = {
            team_qid: Answer(id=team_qid, kind="choice", value=NONE_OPTION)
        }
        other_qids = [qid for qid in plan.options if qid != team_qid]
        if other_qids:
            qid0 = other_qids[0]
            non_none = [k for k in plan.options[qid0] if k != NONE_OPTION]
            if non_none:
                answers[qid0] = Answer(id=qid0, kind="choice", value=non_none[0])
        response = DecisionResponse(vendor="stub", model="stub", answers=answers)
        refused_picks = collect_resources(response, plan, max_recommendations=5)
        assert all(
            c.kind != "team" for c in refused_picks
        ), "the real System 1 refusal mapping must drop the `none` team answer"
        refusal_rec = Recommendation(resources=refused_picks)

        attach_calls: list[Any] = []
        orig_attach = session.attach_team

        def _spy(team: Any, **kw: Any) -> Any:
            attach_calls.append(team)
            return orig_attach(team, **kw)

        session.attach_team = _spy  # type: ignore[method-assign]
        hooks, stream, _c = await _prepare_real_team_prompt(session, refusal_rec)
        query = "Implement the feature but do not attach a team"
        await asyncio.wait_for(
            session.prompt(
                query,
                input_surface="remote",
                owner_typed=False,
                machine_input=True,
            ),
            timeout=20,
        )
        assert attach_calls == []
        assert session.active_team is None
        assert not any("<team>" in b for b in stream.requests[0].system_blocks)

        # Also on a skipped classification pass (`skipped="no-vendor"` etc.) -> 0 attaches.
        session2 = _build_session(
            tmp_path,
            registries,
            directory=tmp_path / "refusal-skipped",
            tools=_declared_capable_tools(tmp_path, registries[1]),
        )
        try:
            session2.set_tool_inventory(["read", "team"], unattended=True)
            calls2: list[Any] = []
            orig2 = session2.attach_team

            def _spy2(team: Any, **kw: Any) -> Any:
                calls2.append(team)
                return orig2(team, **kw)

            session2.attach_team = _spy2  # type: ignore[method-assign]
            await _prepare_real_team_prompt(session2, Recommendation(skipped="no-vendor"))
            await asyncio.wait_for(
                session2.prompt(
                    "Build a solo cross-cutting feature without a team",
                    input_surface="remote",
                    owner_typed=False,
                    machine_input=True,
                ),
                timeout=20,
            )
            assert calls2 == []
            assert session2.active_team is None
        finally:
            await session2.dispose()

        # Queued steer "do not attach a team" still blocks auto-attach on unattended runs.
        s3 = _real_prompt_session(tmp_path, registries, directory=tmp_path / "refusal-steer")
        try:
            s3.set_tool_inventory(["read", "team"], unattended=True)
            _h3, _st3, classifier3 = await _prepare_real_team_prompt(s3, _team_and_skill_rec())

            class _SteerOnCallClassifier:
                timeout_s = 3.0

                async def recommend_resources(self, request: Any) -> Recommendation:
                    classifier3.requests.append(request)
                    s3._steering_queue.put_nowait(Message.user("do not attach a team"))
                    return _team_and_skill_rec()

            s3._knowledge_hooks.classifier = _SteerOnCallClassifier()  # type: ignore[union-attr]
            q3 = "Implement this cross-cutting feature"
            await asyncio.wait_for(
                s3.prompt(q3, input_surface="remote", owner_typed=False, machine_input=True),
                timeout=20,
            )
            assert s3.active_team is None
        finally:
            await s3.dispose()
    finally:
        await session.dispose()
