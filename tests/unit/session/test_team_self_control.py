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
from local_operator.harness.types import (
    Message,
    StreamEndEvent,
    StreamTextDelta,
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

        assert session._auto_attach_team_from_classification(team_name, admitted) is False
        assert session.active_team is None
        assert session._goal_state.team_brief == ""
        assert session._team_ever_attached is False
    finally:
        session._disposed = False if mode == "disposed" else session._disposed
        session._abort_requested = False
        session._operator_turn_open = False
        if lock_acquired and session._turn_lock.locked():
            session._turn_lock.release()
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_auto_attach_lands_in_model_call_1_system_blocks(
    tmp_path: Path, registries: Any
) -> None:
    from local_operator.tools.builtin import build_read_tool

    team_tool = build_team_tool(ToolContext(cwd=str(tmp_path), team_registry=registries[1]))
    assert team_tool is not None
    stream = _text_stream()
    session = _build_session(tmp_path, registries, tools=[team_tool, build_read_tool()])
    classifier = _DelayedClassifier(Recommendation(resources=(_team_candidate_row(),)), delay=0.08)
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        assert callable(hooks.team_auto_attach)
        hooks.classification_team_auto_attach = True
        hooks.classification_team_auto_attach_timeout_s = 1.2
        hooks.classification_wait_s = 0.02
        hooks.classifier = classifier
        # Embedder/index selection outlives classification+attach, like the live
        # path (~1.7 s blocks vs ~0.5 s classify), so team_brief is read after attach.
        hooks.index = cast(Any, _DelayedIndex(delay=0.4))
        session._team_suggestions_eligible()  # memoize subagent bit on loop thread
        # Warm the thread pool + cached roster so cold ``to_thread`` startup is
        # not charged inside the timing window.
        await session_factory._classification_request_async(hooks, "warmup")

        await asyncio.wait_for(
            session.prompt("Build a cross-cutting local-operator feature"), timeout=20
        )
        await asyncio.sleep(0.01)

        assert len(classifier.requests) == 1
        assert session.active_team_name == "lopdev"
        assert len(stream.requests) >= 1
        call_1_system = "\n".join(stream.requests[0].system_blocks)
        assert "<team>" in call_1_system
        assert "Ship reviewed work together." in call_1_system
        assert "team:lopdev" not in call_1_system
        assert "- team:" not in call_1_system
        assert (
            hooks.classification_team_auto_attach_watched_task_ids
            == [hooks.classification_team_auto_attach_watched_task_ids[0]]
            and len(hooks.classification_team_auto_attach_watched_task_ids) == 1
        )
        assert hooks.classification_team_auto_attach_watchers == set()
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_team_auto_attach_false_keeps_advisory_lines_and_no_attach(
    tmp_path: Path, registries: Any
) -> None:
    from local_operator.tools.builtin import build_read_tool

    team_tool = build_team_tool(ToolContext(cwd=str(tmp_path), team_registry=registries[1]))
    assert team_tool is not None
    stream = _text_stream()
    session = _build_session(tmp_path, registries, tools=[team_tool, build_read_tool()])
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
        call_1_system = "\n".join(stream.requests[0].system_blocks)
        assert "- team:lopdev" in call_1_system
        assert "<team>" not in call_1_system
        assert hooks.classification_team_auto_attach_watched_task_ids == []
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_real_prompt_auto_attach_never_fires_after_turn_or_dispose(
    tmp_path: Path, registries: Any
) -> None:
    # Turn finishes well before classifier answers: late answer must not attach.
    stream = _text_stream()
    session = _build_session(tmp_path, registries)
    classifier = _DelayedClassifier(Recommendation(resources=(_team_candidate_row(),)), delay=0.35)
    try:
        session._stream_fn = stream
        hooks = session._knowledge_hooks
        assert hooks is not None
        hooks.classification_team_auto_attach = True
        hooks.classification_wait_s = 0.01
        hooks.classification_team_auto_attach_timeout_s = 2.0
        hooks.classifier = classifier
        hooks.index = cast(Any, _DelayedIndex(delay=0.0))
        saw_calls: list[tuple[str, bool]] = []
        orig = session._auto_attach_team_from_classification

        def _spy(name: str, query: str) -> bool:
            result = orig(name, query)
            saw_calls.append((name, result))
            return result

        hooks.team_auto_attach = _spy

        await asyncio.wait_for(session.prompt("Build a local-operator feature"), timeout=20)
        assert session.active_team is None
        # Watcher fires when classifier finishes (~0.35s), AFTER the turn ended:
        # Session's own guard must refuse the attach.
        await asyncio.sleep(0.5)
        assert saw_calls == [("lopdev", False)]
        assert session.active_team is None
    finally:
        await session.dispose()

    # Dispose while classification + watcher are still running: watchers cancelled
    # with outstanding classification tasks and nothing attaches afterwards.
    s2 = _build_session(tmp_path, registries, directory=tmp_path / "dispose-case")
    slow = _DelayedClassifier(Recommendation(resources=(_team_candidate_row(),)), delay=1.0)
    try:
        s2._stream_fn = _text_stream()
        hooks2 = s2._knowledge_hooks
        assert hooks2 is not None
        session_factory.attach_classification_dispose(s2, hooks2)
        hooks2.classification_team_auto_attach = True
        hooks2.classification_wait_s = 0.01
        hooks2.classification_team_auto_attach_timeout_s = 5.0
        hooks2.classifier = slow
        hooks2.index = cast(Any, _DelayedIndex(delay=0.0))

        prompt_task = asyncio.create_task(s2.prompt("Build a local-operator feature"))
        await asyncio.sleep(0.08)
        assert hooks2.classification_team_auto_attach_watchers
        await s2.dispose()
        assert hooks2.classification_team_auto_attach_watchers == set()
        assert hooks2.classification_team_auto_attach_watched_task_ids == []
        await asyncio.gather(prompt_task, return_exceptions=True)
        assert slow.requests and not hooks2.classification_outstanding
        assert s2.active_team is None
    finally:
        await s2.dispose()
