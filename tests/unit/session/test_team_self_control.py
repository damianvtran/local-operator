"""Session self-attach capability, team self-suggestion gate, and advisory invariant.

Drives REAL ``Session`` instances over real ``TeamRegistry``/``AgentRegistry``
stores and the factory's real system-blocks provider: ``team(op='attach')``
mutates ``_goal_state.team_brief`` on the volatile tail read by the very next
``_system_blocks()`` call without rebuilding the session, while classification
itself never attaches a team on its own.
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
from local_operator.harness.types import StreamEndEvent, StreamTextDelta, ToolContext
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
async def test_opening_prompt_window_and_resumed_session_rules(
    tmp_path: Path, registries: Any
) -> None:
    session = _build_session(tmp_path, registries)
    try:
        assert session._team_suggestions_new_chat is True
        assert session._team_suggestions_eligible() is True
        # First operator prompt admitted: still inside the opening task.
        await asyncio.wait_for(session.prompt("Build a cross-cutting feature"), timeout=20)
        assert len(session._user_messages) == 1
        assert session._team_suggestions_eligible() is True
        # Second operator prompt admitted: no longer the opening request.
        await asyncio.wait_for(session.prompt("Now do a second thing"), timeout=20)
        assert len(session._user_messages) >= 2
        assert session._team_suggestions_eligible() is False
    finally:
        await session.dispose()

    # A resumed session with prior user turns is NEVER suggestion-eligible.
    resumed = _build_session(tmp_path, registries, directory=tmp_path / "sess")
    try:
        assert resumed._team_suggestions_new_chat is False
        assert resumed._team_suggestions_eligible() is False
        assert resumed._build_tool_context().team_control is not None  # can still attach manually
    finally:
        await resumed.dispose()


@pytest.mark.asyncio
async def test_subagent_confined_side_and_unattended_sessions_fail_closed(
    tmp_path: Path, registries: Any
) -> None:
    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("subagent", {"parent_session_id": "parent-1"}, {}),
        ("confinement", {"confinement_root": str(tmp_path)}, {}),
        ("shell-write-confinement", {"shell_write_root": str(tmp_path)}, {}),
        ("side", {}, {"_side_conversation": True}),
        ("unattended", {}, {"_declared_tools_unattended": True}),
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
