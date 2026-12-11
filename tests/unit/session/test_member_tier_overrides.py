"""TeamMember ``tier``/``effort`` overrides: what a member launch RESOLVES to.

Design note layer 2 (``agent-model-tiers-design.md``), plan PR A. Every test
asserts something an operator or a child OBSERVES — the model and reasoning
depth the child's own provider request carried, the refusal text, the bytes on
disk, the receipt line — never an internal call. The point of the feature is
that one roster can pin ONE member's model without moving the rest, so the
observable is always "which model did that child run on", and the negative half
("which model did the OTHER child run on") is asserted beside it in the arms
where an over-broad lookup would pass silently.

The rig is a real ``Session`` with a real ``TeamRegistry`` and a real launch:
``_launch_subagent`` → a job row → the request the child actually sent. Resumes
go through ``hub op='resume'`` on the same rig, because a resume is a SECOND
LAUNCH and the roster has to be re-derived from the child's record.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from local_operator.agents import AgentRegistry
from local_operator.harness.subagent import SubagentModelUnavailable, TeamLaunchError
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    TextContent,
    ToolContext,
)
from local_operator.i18n.keys import session_attachment as attachment_copy
from local_operator.i18n.messages import Msg, render_resolved
from local_operator.network.move_team import (
    KEY,
    LOCAL_BINDING_NAME,
    MEMBER_TIERS_KEY,
    ROLE_EFFORTS_KEY,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from local_operator.tools.agent_tool import AgentParams, write_profile
from local_operator.tools.builtin import execute_hub, execute_task
from local_operator.tools.team_tool import execute_team

#: The held-back reason's line lead, spelled out rather than imported so a
#: drift in ``builtin.SELECTION_NOTE_LEAD`` fails here instead of moving the
#: expectation with it.
_NOTE_LEAD = "  selection not applied: "


def assert_held_back(receipt: str, source: str, reason: str) -> None:
    """The receipt names ``source`` on the launch line and carries ``reason``,
    WHOLE, as its own following line led by the advisory lead the tool card
    wraps (design review D1): as the tag's tail it was cropped to one row."""
    lines = receipt.splitlines()
    note = f"{_NOTE_LEAD}{reason}"
    assert note in lines, receipt
    at = lines.index(note)
    assert at > 0 and lines[at - 1].endswith(f"[selection: {source}]"), receipt


#: The launching session's own model, with a real ladder so an inherited EFFORT
#: is observable on the child's request rather than only a model label.
BIRTH = ModelSpec(
    provider="openrouter",
    model_id="anthropic/claude-opus-5-5",
    context_window=100_000,
    max_output_tokens=4_096,
    reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
    reasoning_effort="high",
    reasoning_default_effort="medium",
)

#: A second model WITH a ladder, so a member tier that moves the MODEL can be
#: told apart from one that only moves the depth (Opus 4.5 stops at ``high``).
OTHER = "anthropic/claude-opus-4-5"
#: Models the catalogue does not know at all: the launch still builds a spec,
#: which is exactly what a tier pointing at a new provider looks like.
LO = "test/lo-model"
MED = "test/med-model"
HI = "test/hi-model"

#: The role these roster tests run on when they are about the ROSTER and not
#: about a role's own pin. It is deliberately NOT ``coder``: the packaged coder
#: seed carries the inherit sentinel ("always run on the launching session's
#: model"), and that pin outranks the roster, so a roster's own mechanics — the
#: slot's tier moving the model, an unconfigured slot tier refusing the launch,
#: the receipt naming the team as the decider — are exercised on a role that
#: pins nothing. The interaction between the two has its own tests.

RESUME_PROMPT = "carry on from where you stopped"


class RecordingStream:
    """Answers every call at once and records the request that asked."""

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)

        async def gen():
            yield StreamTextDelta(delta="done")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    def _text(self, request: ChatRequest) -> str:
        return " ".join(
            block.text
            for message in request.messages
            for block in (getattr(message, "content", None) or [])
            if isinstance(block, TextContent)
        )

    def requests_for(self, needle: str) -> list[ChatRequest]:
        """The requests whose conversation carries ``needle``.

        The parent and every child share this stream, so a launch's own calls
        are picked out by a marker only that launch's prompt contains.
        """
        return [request for request in self.requests if needle in self._text(request)]

    def model_for(self, needle: str) -> str:
        (request,) = self.requests_for(needle)
        return f"{request.model.provider}/{request.model.model_id}"

    def effort_for(self, needle: str) -> str | None:
        (request,) = self.requests_for(needle)
        return request.model.reasoning_effort


class HoldingStream(RecordingStream):
    """Holds ONE launch's first turn open so the child stays a live session.

    Needed wherever a child has to launch a child of its own: a child that has
    answered its only turn is settled, and a settled session cannot launch.
    """

    def __init__(self, hold: str) -> None:
        super().__init__()
        self.hold = hold
        self.release = asyncio.Event()

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)
        holding = self.hold in self._text(request) and not self.release.is_set()

        async def gen():
            if holding:
                await self.release.wait()
            yield StreamTextDelta(delta="done")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    def model_for(self, needle: str) -> str:
        (request,) = self.requests_for(needle)
        return f"{request.model.provider}/{request.model.model_id}"

    def effort_for(self, needle: str) -> str | None:
        (request,) = self.requests_for(needle)
        return request.model.reasoning_effort


async def wait_for(predicate, timeout: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.005)


def write_config(config_dir: Path, **values: Any) -> None:
    """Write ``values.subagents.*`` verbatim, the way ``lop config`` does."""
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.yml").write_text(yaml.safe_dump({"values": {"subagents": values}}))


def write_tiers(config_dir: Path, **tiers: Any) -> None:
    write_config(config_dir, models=tiers)


def make_team(registry: TeamRegistry, name: str, members: list[TeamMember], **kwargs: Any) -> Any:
    return registry.create_team(
        TeamEditFields(
            name=name,
            manager=kwargs.pop("manager", "manager"),
            members=members,
            instructions=kwargs.pop("instructions", "Work together."),
            project=kwargs.pop("project", "widgets"),
            **kwargs,
        )
    )


def pin_role(registry: AgentRegistry, name: str, effort: str) -> None:
    """A role row carrying an ``effort:`` tier pin — the layer under the roster."""
    write_profile(
        registry,
        AgentParams(
            op="create",
            name=name,
            description=f"{name} role",
            instructions=f"You are {name}.",
            effort=effort,
        ),
        creating=True,
        scope="global",
    )


def make_session(
    tmp_path: Path,
    registry: TeamRegistry,
    stream: RecordingStream,
    *,
    team: str | None = None,
    agents: AgentRegistry | None = None,
    transcript: Path | None = None,
) -> Session:
    session = Session(
        model=BIRTH,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(transcript or (tmp_path / "sess")),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
        team_registry=registry,
    )
    if agents is not None:
        session.agent_registry = agents
    if team is not None:
        found = registry.get_team_by_name(team)
        assert found is not None
        session.attach_team(found)
    return session


def job_row(session: Session, job_id: str) -> Any:
    return session.subagent_comms.job(job_id)


def completed(session: Session, job_id: str) -> bool:
    row = job_row(session, job_id)
    return row is not None and row.status == "completed"


async def launch(session: Session, stream: RecordingStream, marker: str, **kwargs: Any) -> Any:
    """Launch one child on ``marker``, wait for it to finish, return its row."""
    job_id = session._launch_subagent(label=kwargs.pop("label", "child"), prompt=marker, **kwargs)
    await wait_for(lambda: completed(session, job_id))
    return job_row(session, job_id)


async def hub_resume(session: Session, job_id: str) -> str:
    result = await execute_hub(
        "call-resume",
        {"op": "resume", "to": [job_id], "message": RESUME_PROMPT},
        None,
        None,
        session._build_tool_context(),
    )
    assert not result.is_error, result
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def resumed_id(session: Session, text: str) -> str:
    marker = "resumed as job "
    assert marker in text, text
    return text.split(marker, 1)[1].split()[0]


# ---------------------------------------------------------------------------
# 1-3: resolution, and each field falling through on its own
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_member_tier_moves_only_the_role_the_roster_names(tmp_path, monkeypatch):
    """Plan A.1. The override belongs to ONE slot of ONE roster.

    The same role launched from a team that does not name it, and from a
    session with no team at all, must stay on the row's own ``effort:`` tag —
    a lookup that read the wrong roster (or ignored the roster entirely) would
    move all three.
    """
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "med": MED, "hi": HI})
    agents = AgentRegistry(tmp_path / "agents")
    pin_role(agents, "coder", "med")
    registry = TeamRegistry(config)
    make_team(registry, "pinned", [TeamMember(role="coder", tier="hi")])
    make_team(registry, "plain", [TeamMember(role="coder")])

    stream = RecordingStream()
    pinned = make_session(tmp_path, registry, stream, team="pinned", agents=agents)
    plain = make_session(tmp_path, registry, stream, team="plain", agents=agents)
    rootless = make_session(tmp_path, registry, stream, agents=agents)
    try:
        assert (await launch(pinned, stream, "run-under-pinned", agent="coder")).model_label == HI
        assert (await launch(plain, stream, "run-under-plain", agent="coder")).model_label == MED
        assert (
            await launch(rootless, stream, "run-under-nothing", agent="coder")
        ).model_label == MED
        # And the request itself, not only the label the row carries.
        assert stream.model_for("run-under-pinned") == HI
    finally:
        await pinned.dispose()
        await plain.dispose()
        await rootless.dispose()


@pytest.mark.asyncio
async def test_a_member_effort_alone_keeps_the_row_tiers_model(tmp_path, monkeypatch):
    """Plan A.2, first bullet. The two fields fall through INDEPENDENTLY: an
    ``effort`` with no ``tier`` is not a model choice, so the row's tier still
    decides the model and the member decides the depth."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"med": "anthropic/claude-opus-5-5"})
    agents = AgentRegistry(tmp_path / "agents")
    pin_role(agents, "coder", "med")
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="coder", effort="high")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork", agents=agents)
    try:
        row = await launch(session, stream, "effort-only", agent="coder")
        assert row.model_label == "anthropic/claude-opus-5-5"
        assert stream.effort_for("effort-only") == "high"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_member_tier_alone_uses_that_tiers_own_effort(tmp_path, monkeypatch):
    """Plan A.2, second bullet. ``tier: hi`` with no effort takes the tier map's
    effort (``xhigh``), not the model's own default (``medium``)."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(
        config, model_choice="model", models={"hi": {"model": BIRTH.model_id, "effort": "xhigh"}}
    )
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker", tier="hi")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        await launch(session, stream, "tier-only", agent="worker")
        assert stream.effort_for("tier-only") == "xhigh"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_auto_overrides_the_tier_map_effort_to_the_models_default(tmp_path, monkeypatch):
    """Plan A.2, third bullet, and the reason ``auto`` is not ``None``: a team
    takes tier ``hi`` WITHOUT inheriting the ``xhigh`` the operator configured
    on that tier. Both arms run in one test, on one tier map, so the difference
    is the member's word and nothing else."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(
        config, model_choice="model", models={"hi": {"model": BIRTH.model_id, "effort": "xhigh"}}
    )
    registry = TeamRegistry(config)
    make_team(
        registry,
        "teamwork",
        [
            TeamMember(role="worker", tier="hi"),
            TeamMember(role="reviewer", tier="hi", effort="auto"),
        ],
    )

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        await launch(session, stream, "inherit-the-map", agent="worker")
        await launch(session, stream, "take-the-default", agent="reviewer")
        assert stream.effort_for("inherit-the-map") == "xhigh"
        assert stream.effort_for("take-the-default") == "medium"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_launch_tier_beats_the_member_tier_and_the_member_effort_survives(
    tmp_path, monkeypatch
):
    """Plan A.3, first two clauses. A caller's ``effort=`` is the operator's own
    argument and outranks the roster; the member's EFFORT still applies, because
    the fields are independent."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"med": BIRTH.model_id, "hi": OTHER})
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker", tier="hi", effort="high")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        row = await launch(session, stream, "launch-wins", agent="worker", effort="med")
        assert row.model_label == BIRTH.model_id
        assert stream.effort_for("launch-wins") == "high"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_explicit_model_keeps_the_members_own_effort(tmp_path, monkeypatch):
    """Plan A.3, third clause. ``model=`` moves the MODEL; a member's ``effort``
    is not a model statement, so it still applies to the chosen spec."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO})
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker", effort="high")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        # Credentials are outside this clause: the scripted provider only needs
        # the validated pin spec, never a live API key (the same allowance
        # ``test_pinned_subagent_model`` makes for a per-run ``model=``).
        monkeypatch.setattr(
            "local_operator.mobile.peer_model.validate_subagent_selection",
            lambda provider, model_id: ModelSpec(
                provider=provider,
                model_id=model_id,
                context_window=100_000,
                # A ladder that does NOT start at ``high``, so the member's
                # effort is observable as a CHANGE rather than as a value
                # the spec already carried.
                reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
                reasoning_effort="low",
                reasoning_default_effort="medium",
            ),
        )
        await launch(session, stream, "explicit-model", agent="worker", model=OTHER)
        assert stream.model_for("explicit-model") == OTHER
        assert stream.effort_for("explicit-model") == "high"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_inherit_runs_on_the_parents_model_and_depth(tmp_path, monkeypatch):
    """Plan A.3, last clause: ``model='inherit'`` is the explicit statement that
    the child runs AS ITS PARENT, so a member override does not reach it."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"hi": OTHER})
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker", tier="hi", effort="low")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        row = await launch(session, stream, "inherits", agent="worker", model="inherit")
        assert stream.model_for("inherits") == f"{BIRTH.provider}/{BIRTH.model_id}"
        assert stream.effort_for("inherits") == BIRTH.reasoning_effort
        assert row.owns_model is False
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_member_tier_that_is_not_configured_refuses_the_launch(tmp_path, monkeypatch):
    """Plan A.4. Configured-ness is checked at LAUNCH, and the refusal NAMES the
    tier: silently inheriting the parent's model is the self-review collapse the
    strict launch path exists to prevent."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO})  # no `hi`
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker", tier="hi")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        with pytest.raises(SubagentModelUnavailable) as caught:
            session._launch_subagent(label="child", prompt="go", agent="worker")
        assert caught.value.tier == "hi"
        assert "no model configured at subagents.models.hi" in caught.value.reason
        assert not session.jobs.list()
        assert stream.requests == []
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# 5: nested teams
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_team_slot_pins_the_sub_teams_manager_not_its_members(tmp_path, monkeypatch):
    """Plan A.5. On ``team:pod`` the override belongs to the role THIS roster
    launches — pod's manager — while pod's own members keep reading pod's
    ``team.yml``, which pins the worker to ``lo`` here. A lookup keyed on the
    resolved ROLE (pod's manager) instead of the SLOT would move neither.
    """
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": HI})
    registry = TeamRegistry(config)
    make_team(registry, "pod", [TeamMember(role="worker", tier="lo")], manager="manager")
    make_team(
        registry,
        "org",
        [TeamMember(role="pod", kind="team", tier="hi")],
    )

    stream = RecordingStream()
    root = make_session(tmp_path, registry, stream, team="org")
    try:
        row = await launch(root, stream, "launch-the-pod", agent="team:pod")
        assert row.model_label == HI
        assert stream.requests, "the pod manager took a turn"

        # Inside pod, the same roster's own slot decides: `lo`, not `hi`.
        inner = make_session(tmp_path, registry, stream, team="pod")
        try:
            assert (await launch(inner, stream, "worker-inside", agent="worker")).model_label == LO
        finally:
            await inner.dispose()
    finally:
        await root.dispose()


@pytest.mark.asyncio
async def test_a_member_tier_on_an_unknown_sub_team_is_not_silently_ignored(tmp_path, monkeypatch):
    """A ``team:`` slot naming a team that does not exist is still the launch
    error it always was; the override must not turn it into an inherited child."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"hi": HI})
    registry = TeamRegistry(config)
    make_team(registry, "org", [TeamMember(role="ghost", kind="team", tier="hi")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="org")
    try:
        with pytest.raises(TeamLaunchError):
            session._launch_subagent(label="child", prompt="go", agent="team:ghost")
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# 6: resume
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_resumed_child_comes_back_on_its_member_overrides_model(tmp_path, monkeypatch):
    """Plan A.6, first clause, end to end: launch → settle → ``hub op='resume'``,
    asserted on the request the resumed child SENT. The roster is RE-DERIVED
    from the child's recorded lineage, because nothing about the override is
    persisted on the child."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "med": MED})
    agents = AgentRegistry(tmp_path / "agents")
    pin_role(agents, "worker", "med")
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork", agents=agents)
    try:
        row = await launch(session, stream, "do the work", agent="worker")
        assert row.model_label == LO
        child_id = row.id

        text = await hub_resume(session, child_id)
        new_id = resumed_id(session, text)
        await wait_for(lambda: completed(session, new_id))
        assert stream.model_for(RESUME_PROMPT) == LO
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_a_resume_follows_an_override_edited_since_the_launch(tmp_path, monkeypatch):
    """Plan A.6, second clause — the documented resume rule (a resume follows a
    tier edit), now for a roster slot. The row pin stays where it was, so only
    the roster half can produce the new model."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": HI, "med": MED})
    agents = AgentRegistry(tmp_path / "agents")
    pin_role(agents, "worker", "med")
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork", agents=agents)
    try:
        row = await launch(session, stream, "do the work", agent="worker")
        assert row.model_label == LO

        # The operator re-pins the slot, as the desktop editor or the team tool
        # would. Nothing on the child's record changes.
        registry.update_team(
            team.id, TeamEditFields(members=[TeamMember(role="worker", tier="hi")])
        )

        text = await hub_resume(session, row.id)
        new_id = resumed_id(session, text)
        await wait_for(lambda: completed(session, new_id))
        assert stream.model_for(RESUME_PROMPT) == HI
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# The split (branch fix/mobility-team-identity, decision A): a bound session
# snapshots TOOL AUTHORITY at /team attach and reads only tier/effort live, and
# only to a provider the binding already authorized
# (``move_team.live_member_roster``).
# ---------------------------------------------------------------------------


def _tool_names(request: ChatRequest) -> set[str]:
    return {tool.name for tool in request.tools}


def _pin_tools(agents: AgentRegistry, tools: list[str], *, creating: bool) -> None:
    write_profile(
        agents,
        AgentParams(
            op="create" if creating else "update",
            name="worker",
            description="worker role",
            instructions="You are worker.",
            tools=tools,
        ),
        creating=creating,
        scope="global",
    )


@pytest.mark.asyncio
async def test_split_a_tier_edit_reaches_a_resumed_bound_child(tmp_path, monkeypatch):
    """The documented resume rule on a BOUND session: the slot's tier is edited
    after the launch (same provider), and the resumed child runs on the new
    tier's model."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": HI})
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        assert session._team_authority is not None and session._team_authority.explicit_local
        row = await launch(session, stream, "do the work", agent="worker")
        assert row.model_label == LO

        registry.update_team(
            team.id, TeamEditFields(members=[TeamMember(role="worker", tier="hi")])
        )
        text = await hub_resume(session, row.id)
        await wait_for(lambda: completed(session, resumed_id(session, text)))
        assert stream.model_for(RESUME_PROMPT) == HI
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_split_a_tool_authority_edit_does_not_reach_a_resumed_child(tmp_path, monkeypatch):
    """The confinement half: the role gains a tool pin, and the roster gains a
    slot alongside the tier edit. The resumed child keeps the attach-time tools,
    and because the row is no longer a tier-only edit the tier is NOT taken
    either -- a live read cannot ride in beside an authority change."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": HI})
    agents = AgentRegistry(tmp_path / "agents")
    _pin_tools(agents, ["hub"], creating=True)
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork", agents=agents)
    try:
        row = await launch(session, stream, "do the work", agent="worker")
        (born,) = stream.requests_for("do the work")
        assert "hub" in _tool_names(born) and "jobs" not in _tool_names(born)

        _pin_tools(agents, ["hub", "jobs"], creating=False)
        registry.update_team(
            team.id,
            TeamEditFields(
                members=[TeamMember(role="worker", tier="hi"), TeamMember(role="intruder")]
            ),
        )
        text = await hub_resume(session, row.id)
        await wait_for(lambda: completed(session, resumed_id(session, text)))
        (resumed,) = stream.requests_for(RESUME_PROMPT)
        assert _tool_names(resumed) == _tool_names(born)
        assert stream.model_for(RESUME_PROMPT) == LO
        with pytest.raises(TeamLaunchError, match="outside the recorded roster"):
            session._launch_subagent(label="x", prompt="sneak", agent="intruder")
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_split_a_tier_edit_that_crosses_providers_is_refused_with_a_reason(
    tmp_path, monkeypatch, caplog
):
    """The provider ceiling: ``far`` routes to a provider the binding never
    authorized, so the resumed child keeps the snapshotted tier and the reason
    names both providers and the remedy."""
    import logging

    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    far = "elsewhere/far-model"
    write_config(config, model_choice="model", models={"lo": LO, "hi": far})
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        row = await launch(session, stream, "do the work", agent="worker")
        registry.update_team(
            team.id, TeamEditFields(members=[TeamMember(role="worker", tier="hi")])
        )
        with caplog.at_level(logging.WARNING, logger="local_operator.harness.subagent"):
            text = await hub_resume(session, row.id)
            await wait_for(lambda: completed(session, resumed_id(session, text)))
        assert stream.model_for(RESUME_PROMPT) == LO
        reason = (
            "team 'teamwork' slot 'worker': kept the attached "
            "tier 'lo' (provider test); the edited tier 'hi' routes to provider elsewhere, "
            "which this binding did not authorize; re-attach via /team to use it"
        )
        messages = [r.getMessage() for r in caplog.records]
        assert f"live tier edit not applied: {reason}" in messages, messages
        # SURFACED, not only logged: the hub receipt the operator reads names
        # the refusal inside the selection tag (product-owner ruling, MAJOR 2).
        assert_held_back(text, "team", reason)
    finally:
        await session.dispose()


def test_split_a_mesh_replica_keeps_the_snapshot_tier_until_a_local_team(tmp_path, monkeypatch):
    """A synced tier edit is a choice of provider: a binding no local /team made
    keeps the snapshot's tier even for a same-provider edit, and says why."""
    from dataclasses import replace

    from local_operator.network.move_team import _snapshot, live_member_roster

    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": HI})
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])
    authority = _snapshot(team, registry, AgentRegistry(tmp_path / "agents"), max_depth=3)
    live = team.model_copy(update={"members": [TeamMember(role="worker", tier="hi")]})

    roster, reasons = live_member_roster(authority, authority.team, live)
    assert roster is authority.team and authority.team.members[0].tier == "lo"
    assert reasons == [
        "team 'teamwork' slot 'worker': kept the attached tier 'lo'; a synced tier edit "
        "('hi') on a mesh replica is a choice of provider and waits for a local /team"
    ]
    local, held = live_member_roster(replace(authority, explicit_local=True), authority.team, live)
    assert local is not None and local.members[0].tier == "hi" and held == []


def _same_count_row_edit(team: Any, **member: Any) -> Any:
    """``team`` with its ONE slot's tier/effort changed AND a non-tier field
    (the description) changed: same slot count, so only the whole-row gate can
    hold the tier back (an extra slot would instead trip ``zip(strict=True)``)."""
    (slot,) = team.members
    return team.model_copy(
        update={
            "description": "edited beside the tier",
            "members": [slot.model_copy(update=member)],
        }
    )


@pytest.mark.parametrize(
    ("member", "label"),
    [({"tier": "hi"}, "tier"), ({"effort": "high"}, "effort-only (no tier change)")],
)
def test_split_whole_row_gate_holds_a_same_count_edit(tmp_path, monkeypatch, caplog, member, label):
    """m3 + m5. A tier (or effort-only) edit that rides beside a non-tier field
    change of the SAME row shape is not taken, and the held-back edit is LOGGED
    with the reason. The tier arm is a same-provider edit on a locally bound
    session, so every OTHER rule would admit it: if the whole-row gate were
    bypassed, the returned roster would carry ``hi`` (or ``high``) and this
    fails on the value, not on a crash. The effort-only arm covers the branch
    that skips the provider ceiling entirely."""
    import logging
    from dataclasses import replace

    from local_operator.network.move_team import _snapshot, live_member_roster

    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": HI})
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])
    authority = replace(
        _snapshot(team, registry, AgentRegistry(tmp_path / "agents"), max_depth=3),
        explicit_local=True,
    )
    live = _same_count_row_edit(authority.team, **member)

    with caplog.at_level(logging.WARNING, logger="local_operator.network.move_team"):
        roster, reasons = live_member_roster(authority, authority.team, live)
    # The VALUE first, so a bypassed gate fails here: the edit was taken.
    assert roster is not None, label
    assert (roster.members[0].tier, roster.members[0].effort) == ("lo", None), label
    assert roster is authority.team, label
    assert reasons == [], label
    assert [r.getMessage() for r in caplog.records] == [
        "team 'teamwork': tier/effort edit on slot(s) 'worker' not applied; the registry "
        "row also changed beyond tier/effort since /team attached it, so the attached "
        "roster is used whole; re-attach via /team to take the edit"
    ], label


def _repin_role(agents: AgentRegistry, name: str, effort: str) -> None:
    write_profile(
        agents,
        AgentParams(
            op="update",
            name=name,
            description=f"{name} role",
            instructions=f"You are {name}.",
            effort=effort,
        ),
        creating=False,
        scope="global",
    )


async def _task_receipt(session: Session, agent: str, prompt: str) -> str:
    result = await execute_task(
        "call-1",
        {"context": "goal", "tasks": [{"label": "again", "prompt": prompt, "agent": agent}]},
        None,
        None,
        session._build_tool_context(),
    )
    return "".join(block.text for block in result.content if isinstance(block, TextContent))


@pytest.mark.asyncio
async def test_split_a_role_effort_tag_edit_that_crosses_providers_is_refused_with_a_reason(
    tmp_path, monkeypatch
):
    """MAJOR 1 + 2 (product-owner ruling). The role's OWN ``effort:`` tag is a
    tier layer too, so on a bound session a role-pin edit to a tier on another
    provider must not move the child: the SNAPSHOTTED tag is kept and the reason
    shows on both receipts the operator reads (``task`` and ``hub`` resume).

    Negative control: with the ceiling bypassed on this path (the live tag used
    as read), the child runs on ``elsewhere/far-model`` and both the model and
    the receipt assertions fail."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": "elsewhere/far-model"})
    agents = AgentRegistry(tmp_path / "agents")
    pin_role(agents, "worker", "lo")
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork", agents=agents)
    try:
        assert session._team_authority is not None and session._team_authority.explicit_local
        row = await launch(session, stream, "do the work", agent="worker")
        assert row.model_label == LO

        _repin_role(agents, "worker", "hi")
        reason = (
            "role 'worker': kept the attached effort tag 'lo' (provider test); the edited "
            "tag 'hi' routes to provider elsewhere, which this binding did not authorize; "
            "re-attach via /team to use it"
        )
        text = await hub_resume(session, row.id)
        await wait_for(lambda: completed(session, resumed_id(session, text)))
        assert stream.model_for(RESUME_PROMPT) == LO
        assert_held_back(text, "role", reason)

        fresh = await _task_receipt(session, "worker", "fresh launch after the repin")
        assert_held_back(fresh, "role", reason)
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_split_a_resume_under_a_live_bound_parent_keeps_its_ceiling_after_root_clears_team(
    tmp_path, monkeypatch
):
    """The ``target.authority`` hinge in ``SubagentComms`` resume.

    A resume passes the LAUNCH PARENT's ``/team`` snapshot to
    ``_resolve_subagent_selection``; without it the resolver falls back to the
    ROOT's own binding. The two only differ when the launch parent is a live
    bound child and the root has since run ``/team clear`` -- exactly the shape
    here, and the only one where dropping the hinge is observable (every other
    resume test resumes under a still-bound root, so the fallback hides it).

    Shape: the root binds ``teamwork``; a ``task`` child (which inherits the
    bound authority) stays live and launches a ``worker`` grandchild on the
    snapshotted ``lo`` tag; the root clears ``/team``; the worker's tag is
    re-pinned to ``hi`` (another provider); the grandchild is resumed. Its
    launch parent is still the live child, whose snapshot keeps the provider
    ceiling: the child stays on ``lo`` and the receipt says why.

    Negative control (run when this test was written): with the comms resume
    passing ``authority=None`` instead of ``target.authority``, the root's
    cleared binding is used, no ceiling applies, the child runs on
    ``elsewhere/far-model`` and the model assertion below fails.
    """
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": "elsewhere/far-model"})
    agents = AgentRegistry(tmp_path / "agents")
    pin_role(agents, "worker", "lo")
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker")])

    stream = HoldingStream(hold="manage it")
    root = make_session(tmp_path, registry, stream, team="teamwork", agents=agents)
    try:
        lead_id = root._launch_subagent(label="lead", prompt="manage it")
        await wait_for(lambda: (r := root.subagent_comms._record(lead_id)) is not None and r.child)
        lead = root.subagent_comms._record(lead_id).child
        assert lead._team_authority is not None
        worker_id = lead._launch_subagent(label="worker", prompt="do the work", agent="worker")
        await wait_for(lambda: completed(lead, worker_id))
        assert stream.model_for("do the work") == LO

        # The root detaches (``/team clear``) while the bound child is live.
        root.attach_team(None)
        assert root._team_authority is None and root.active_team is None
        assert not root.subagent_comms._record(lead_id).settled

        _repin_role(agents, "worker", "hi")
        text = await hub_resume(root, worker_id)
        await wait_for(lambda: completed(root, resumed_id(root, text)))
        assert stream.model_for(RESUME_PROMPT) == LO
        reason = (
            "role 'worker': kept the attached effort tag 'lo' (provider test); the edited "
            "tag 'hi' routes to provider elsewhere, which this binding did not authorize; "
            "re-attach via /team to use it"
        )
        assert_held_back(text, "role", reason)
    finally:
        stream.release.set()
        await root.dispose()


@pytest.mark.asyncio
async def test_split_a_same_provider_role_effort_tag_edit_is_taken(tmp_path, monkeypatch):
    """The other arm of the ceiling, so it is not a blanket freeze: a role-pin
    edit to a tier on the SAME provider reaches the resumed child, with no
    refusal on the receipt."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": HI})
    agents = AgentRegistry(tmp_path / "agents")
    pin_role(agents, "worker", "lo")
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork", agents=agents)
    try:
        row = await launch(session, stream, "do the work", agent="worker")
        _repin_role(agents, "worker", "hi")
        text = await hub_resume(session, row.id)
        await wait_for(lambda: completed(session, resumed_id(session, text)))
        assert stream.model_for(RESUME_PROMPT) == HI
        assert "[selection: role]" in text and "not applied" not in text, text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_split_a_resumed_team_child_on_a_bound_session_passes_the_ceiling(
    tmp_path, monkeypatch
):
    """m2. The bound branch of ``_carried_roster`` for a ``team:`` child (the
    override sits on the ``team:pod`` slot of the PARENT's snapshotted roster).
    The slot is re-pointed to a tier on another provider after the launch: the
    resumed pod manager keeps ``lo`` and the receipt says why. With that branch
    replaced by an ungated live read, the resume would take ``hi`` (far) and
    this fails."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": "elsewhere/far-model"})
    registry = TeamRegistry(config)
    make_team(registry, "pod", [TeamMember(role="worker")], manager="manager")
    org = make_team(registry, "org", [TeamMember(role="pod", kind="team", tier="lo")])

    stream = RecordingStream()
    root = make_session(tmp_path, registry, stream, team="org")
    try:
        assert root._team_authority is not None and root._team_authority.explicit_local
        row = await launch(root, stream, "launch-the-pod", agent="team:pod")
        assert row.model_label == LO

        registry.update_team(
            org.id, TeamEditFields(members=[TeamMember(role="pod", kind="team", tier="hi")])
        )
        text = await hub_resume(root, row.id)
        await wait_for(lambda: completed(root, resumed_id(root, text)))
        assert stream.model_for(RESUME_PROMPT) == LO
        assert_held_back(
            text,
            "team",
            "team 'org' slot 'pod': kept the attached tier "
            "'lo' (provider test); the edited tier 'hi' routes to provider elsewhere, which "
            "this binding did not authorize; re-attach via /team to use it",
        )
    finally:
        await root.dispose()


# ---------------------------------------------------------------------------
# The split on RESTORE: a stored bound parent reopened after a tier edit
# ---------------------------------------------------------------------------
#
# The resume tests above keep the parent warm. These reopen it from disk (a new
# ``Session`` on the same transcript: ``_restore_attachment`` ->
# ``restore_bound`` -> ``bind_runtime_authority(restoring=True)``), the path
# ``lop exec --resume`` takes, where a tier-only roster edit used to fail the
# recorded-authority comparison and leave the conversation unable to send.


async def _bind_and_store(tmp_path: Path, registry: TeamRegistry, stream: RecordingStream) -> None:
    """Bind ``teamwork`` with a ``lo`` worker, launch once, close the session."""
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        assert session._team_authority is not None and session._team_authority.explicit_local
        row = await launch(session, stream, "before the edit", agent="worker")
        assert row.model_label == LO
    finally:
        await session.dispose()


def _reopen(tmp_path: Path, registry: TeamRegistry, stream: RecordingStream) -> Session:
    return make_session(tmp_path, registry, stream, transcript=tmp_path / "sess")


@pytest.mark.asyncio
async def test_local_team_suggestion_ceiling_survives_a_reopen(tmp_path, monkeypatch):
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="operator", models={"lo": LO})
    teams = TeamRegistry(config)
    team = make_team(teams, "teamwork", [TeamMember(role="worker", effort="low")])
    agents = AgentRegistry(config)
    pin_role(agents, "worker", "lo")

    def edit(selector):
        write_profile(
            agents,
            AgentParams(
                op="update", name="worker", suggested_model=selector, suggested_effort="high"
            ),
            creating=False,
            scope="global",
        )

    def validate(provider, model_id):
        assert provider == "test"  # A crossing may not even reach preparation.
        return ModelSpec(provider=provider, model_id=model_id, reasoning_efforts=("low", "high"))

    monkeypatch.setattr("local_operator.mobile.peer_model.validate_peer_selection", validate)
    edit("test/attached")
    stream = RecordingStream()
    session = make_session(tmp_path, teams, stream, team=team.name, agents=agents)
    try:
        receipt = await _task_receipt(session, "worker", "fresh local preference")
        await wait_for(lambda: bool(stream.requests_for("fresh local preference")))
        assert stream.model_for("fresh local preference") == "test/attached"
        assert stream.effort_for("fresh local preference") == "low"  # roster only overrides depth
        assert "selection: role_suggestion" in receipt
        # The move attestation is portable; the local provider grant isn't.
        assert session._team_authority is not None
        assert "role_suggestions" not in session._team_authority.record()
        updated = teams.update_team(
            team.id, TeamEditFields(members=[TeamMember(role="worker", tier="lo", effort="low")])
        )
        session.attach_team(updated)
        pinned = await _task_receipt(session, "worker", "roster tier wins")
        await wait_for(lambda: bool(stream.requests_for("roster tier wins")))
        assert stream.model_for("roster tier wins") == LO and "selection: team" in pinned
        updated = teams.update_team(
            team.id, TeamEditFields(members=[TeamMember(role="worker", effort="low")])
        )
        session.attach_team(updated)
    finally:
        await session.dispose()

    edit("ollama/not-attested")
    # The constructor normally receives the registry before restoring. This
    # fixture assigns it after construction, so bind through the production seam.
    from local_operator.network.move_team import bind_runtime_authority

    reopened = bind_runtime_authority(
        tmp_path / "sess", teams.get_team(team.id), teams, agents, restoring=True
    )
    from local_operator.harness.subagent import (
        qualify_member_suggestion,
        resolve_member_model,
    )

    choice = qualify_member_suggestion(
        resolve_member_model("worker", agent_registry=agents, bound_authority=reopened)
    )
    assert choice.selector == "test/attached" and choice.suggestion_status == "provider_ceiling"
    from dataclasses import replace

    replica = resolve_member_model(
        "worker", agent_registry=agents, bound_authority=replace(reopened, explicit_local=False)
    )
    assert replica.selector == LO and replica.suggestion_status == "local_attach_required"


@pytest.mark.asyncio
async def test_roster_depth_replaces_inherited_suggestion_provenance(tmp_path, monkeypatch):
    import json

    import httpx

    from local_operator.model.configure import build_model_spec
    from local_operator.providers.clients import client_for_spec
    from local_operator.providers.failover import stream_with_failover
    from tests.unit.providers.test_fallback_auto import _Auth

    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="operator", models={})
    teams = TeamRegistry(config)
    make_team(teams, "depth-team", [TeamMember(role="worker", effort="high")])
    stream = RecordingStream()
    session = make_session(tmp_path, teams, stream, team="depth-team")
    # This session is already a child of a suggestion; the roster's equal high
    # is a new owner, not permission to keep the suggestion-only provenance.
    model = build_model_spec("openrouter", "openai/gpt-5-mini").model_copy(
        update={"reasoning_effort": "high", "reasoning_effort_model_only": True}
    )
    session.set_model(model)
    try:
        receipt = await _task_receipt(session, "worker", "roster owns high")
        assert "selection: team" in receipt
        await wait_for(lambda: bool(stream.requests_for("roster owns high")))
        (request,) = stream.requests_for("roster owns high")
        assert request.model.reasoning_effort == "high"
        assert not request.model.reasoning_effort_model_only
    finally:
        await session.dispose()

    sent: list[tuple[str, str | None]] = []

    def respond(post: httpx.Request) -> httpx.Response:
        body = json.loads(post.content)
        sent.append((body["model"], body.get("reasoning_effort")))
        if post.url.host == "openrouter.ai":
            return httpx.Response(429, json={"error": {"message": "fixture quota exhausted"}})
        assert post.url.host == "api.radienthq.com"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                'data: {"choices":[{"delta":{"content":"fallback"},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    settings = {"retry": {"maxRetries": 0, "fallbackChains": {"default": ["radient/auto"]}}}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        events = [
            event
            async for event in stream_with_failover(
                request,
                _Auth("openrouter"),
                settings,
                lambda spec: client_for_spec(spec, http_client=http),
            )
        ]
    assert any(isinstance(event, StreamTextDelta) and event.delta == "fallback" for event in events)
    # The existing driver may re-ask a sibling credential before descending.
    assert sent[:-1] and set(sent[:-1]) == {("openai/gpt-5-mini", "high")}
    assert sent[-1] == ("auto", "high")


@pytest.mark.asyncio
@pytest.mark.parametrize("via_fork", [False, True], ids=["reopen", "fork"])
async def test_legacy_attachment_needs_local_reattach_for_new_suggestions(
    tmp_path, monkeypatch, via_fork
):
    from local_operator.fork import fork_session
    from local_operator.resume import write_session_attachment

    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="operator", models={"lo": LO})
    teams = TeamRegistry(config)
    team = make_team(teams, "older-team", [TeamMember(role="worker")])
    agents = AgentRegistry(config)
    pin_role(agents, "worker", "lo")
    directory = config / "sessions" / "older-session"
    transcript = Transcript(directory)
    await transcript.append_custom("fixture", {"text": "legacy conversation"})
    write_session_attachment(directory, team=team.name, agent="", goal="")
    write_profile(
        agents,
        AgentParams(op="update", name="worker", suggested_model="test/new-choice"),
        creating=False,
        scope="global",
    )
    calls: list[str] = []

    def validate(provider: str, model_id: str) -> ModelSpec:
        calls.append(f"{provider}/{model_id}")
        return ModelSpec(provider=provider, model_id=model_id)

    monkeypatch.setattr("local_operator.mobile.peer_model.validate_peer_selection", validate)
    if via_fork:
        directory = directory.parent / await asyncio.to_thread(fork_session, config, directory.name)
    stream = RecordingStream()
    session = Session(
        model=BIRTH,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(directory),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
        team_registry=teams,
        agent_registry=agents,
    )
    try:
        assert session.active_team is not None and session.active_team.name == team.name
        initial = await _task_receipt(session, "worker", "legacy launch")
        await wait_for(lambda: bool(stream.requests_for("legacy launch")))
        assert stream.model_for("legacy launch") == LO and calls == []
        assert (
            "skipped role suggestion test/new-choice" in initial
            and "re-attach via /team" in initial
        )
        session.attach_team(team)
        attached = await _task_receipt(session, "worker", "new attach launch")
        await wait_for(lambda: bool(stream.requests_for("new attach launch")))
        assert stream.model_for("new attach launch") == "test/new-choice"
        assert "selection: role_suggestion" in attached and calls == ["test/new-choice"]
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_restore_a_same_provider_tier_edit_reopens_on_the_new_tier(tmp_path, monkeypatch):
    """A tier-only roster edit to a tier on the SAME provider: the stored
    parent reopens bound to its team and the next launch runs on the edited tier.

    Negative control (run when this test was written): with the tier allowance
    disabled (``_with_recorded_tiers`` returning the live snapshot as read), the
    reopen refuses and the notice assertion fails on "team definition
    'teamwork' does not match; re-attach via /team"."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "med": MED})
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])
    stream = RecordingStream()
    await _bind_and_store(tmp_path, registry, stream)

    registry.update_team(team.id, TeamEditFields(members=[TeamMember(role="worker", tier="med")]))
    reopened = _reopen(tmp_path, registry, stream)
    try:
        assert not reopened.attachment_restore_notice, reopened.attachment_restore_notice
        assert reopened.active_team_name == "teamwork" and not reopened._unresolved_team
        receipt = await _task_receipt(reopened, "worker", "after the same-provider edit")
        await wait_for(lambda: len(stream.requests_for("after the same-provider edit")) == 1)
        assert stream.model_for("after the same-provider edit") == MED, receipt
        assert "not applied" not in receipt, receipt
    finally:
        await reopened.dispose()


@pytest.mark.asyncio
async def test_restore_a_cross_provider_tier_edit_reopens_on_the_snapshot_tier(
    tmp_path, monkeypatch
):
    """A tier-only edit to a tier on ANOTHER provider: the reopen still
    succeeds, but the recorded tier (not the edited one) stays the authority, so
    the provider ceiling keeps the child on ``lo`` and the receipt says why.

    The re-written binding keeps the ATTESTED pair, so a reopen never promotes
    the edited tier into authority.

    Negative control (run when this test was written): with the provider
    ceiling in ``live_member_roster`` bypassed (a crossing edit taken as if
    same-provider), the child runs on ``elsewhere/far-model`` and the model
    assertion fails."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": "elsewhere/far-model"})
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])
    stream = RecordingStream()
    await _bind_and_store(tmp_path, registry, stream)

    registry.update_team(team.id, TeamEditFields(members=[TeamMember(role="worker", tier="hi")]))
    reopened = _reopen(tmp_path, registry, stream)
    try:
        assert not reopened.attachment_restore_notice, reopened.attachment_restore_notice
        assert reopened.active_team_name == "teamwork" and not reopened._unresolved_team
        receipt = await _task_receipt(reopened, "worker", "after the cross-provider edit")
        await wait_for(lambda: len(stream.requests_for("after the cross-provider edit")) == 1)
        assert stream.model_for("after the cross-provider edit") == LO, receipt
        reason = (
            "team 'teamwork' slot 'worker': kept the attached tier 'lo' (provider test); the "
            "edited tier 'hi' routes to provider elsewhere, which this binding did not "
            "authorize; re-attach via /team to use it"
        )
        assert_held_back(receipt, "team", reason)
        binding = json.loads((tmp_path / "sess" / LOCAL_BINDING_NAME).read_text("utf-8"))
        assert binding[KEY][MEMBER_TIERS_KEY]["teamwork"] == [["lo", None]], binding
    finally:
        await reopened.dispose()


def _assert_restore_copy(session: Session, expected: Msg, key: str) -> None:
    copy = session._unresolved_team_restore_copy
    assert copy is not None
    assert copy.code == f"session.attachment.{key}"
    assert copy.params == {"team": "teamwork"}
    assert session.attachment_restore_notice == render_resolved(expected)


def _assert_restore_journal_issue(
    session: Session, caplog: pytest.LogCaptureFixture, issue: str
) -> None:
    _assert_restore_copy(
        session, attachment_copy.team_authority_missing(team="teamwork"), "team_authority_missing"
    )
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "local_operator.network.move_team"
        and record.getMessage().startswith("Team restore journal could not be verified:")
    ] == [f"Team restore journal could not be verified: {issue}"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "members",
    [
        pytest.param([TeamMember(role="other", tier="lo")], id="role"),
        pytest.param(
            [TeamMember(role="worker", tier="lo"), TeamMember(role="worker", tier="lo")],
            id="slot",
        ),
    ],
)
async def test_restore_a_roster_edit_beyond_tier_still_refuses(tmp_path, monkeypatch, members):
    """Anything beyond tier/effort is still an authority change: the reopen
    refuses with the existing /team remedy and leaves the team unresolved, so
    admission raises ``AttachmentUnavailable`` ("could not be restored").

    Negative control (run when this test was written): with the restore skipping
    the recorded-authority comparison, the role/slot edit attaches and the
    ``not active_team_name`` assertion fails."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "med": MED})
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])
    stream = RecordingStream()
    await _bind_and_store(tmp_path, registry, stream)

    registry.update_team(team.id, TeamEditFields(members=members))
    reopened = _reopen(tmp_path, registry, stream)
    try:
        assert not reopened.active_team_name and reopened.active_team is None
        assert reopened._unresolved_team == "teamwork"
        _assert_restore_copy(
            reopened,
            attachment_copy.team_definition_changed(team="teamwork"),
            "team_definition_changed",
        )
    finally:
        await reopened.dispose()


# The role's own ``effort:`` tag on RESTORE: the same split, one layer down.
# ``effort`` is a live preference and goes through ``live_role_tier``'s provider
# ceiling; a role's ``model:``/``hosting:`` are provider authority and the
# reopen still refuses them -- correct behaviour, not a gap.


def _role_session(
    tmp_path: Path, registry: TeamRegistry, agents: AgentRegistry, stream: RecordingStream
) -> Session:
    """A session whose AGENT registry is known at construction, because the
    restore (``_restore_attachment``) runs inside ``Session.__init__``."""
    return Session(
        model=BIRTH,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
        team_registry=registry,
        agent_registry=agents,
    )


async def _bind_role_and_store(
    tmp_path: Path, monkeypatch: Any, models: dict[str, str]
) -> tuple[TeamRegistry, AgentRegistry, RecordingStream]:
    """Bind ``teamwork`` whose ``worker`` role pins ``effort: lo`` and tools
    ``bash,read``; launch once; close the session so it is STORED only."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models=models)
    agents = AgentRegistry(config)
    _edit_worker(agents, creating=True)
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker")])
    stream = RecordingStream()
    session = _role_session(tmp_path, registry, agents, stream)
    try:
        session.attach_team(registry.get_team_by_name("teamwork"))
        row = await launch(session, stream, "before the role edit", agent="worker")
        assert row.model_label == LO
    finally:
        await session.dispose()
    return registry, agents, stream


def _edit_worker(
    agents: AgentRegistry,
    *,
    creating: bool = False,
    effort: str = "lo",
    tools: tuple[str, ...] = ("bash", "read"),
) -> None:
    write_profile(
        agents,
        AgentParams(
            op="create" if creating else "update",
            name="worker",
            description="worker role",
            instructions="You are worker.",
            effort=effort,
            tools=list(tools),
        ),
        creating=creating,
        scope="global",
    )


@pytest.mark.asyncio
async def test_restore_a_same_provider_role_effort_edit_reopens_on_the_new_tag(
    tmp_path, monkeypatch
):
    """Negative control (run when this test was written): with the effort
    substitution disabled (``_with_recorded_efforts`` returning the live
    snapshot), the reopen refuses and the notice assertion fails on "role
    definition 'worker' differs from the recorded one; re-attach via /team"."""
    registry, agents, stream = await _bind_role_and_store(
        tmp_path, monkeypatch, {"lo": LO, "med": MED}
    )
    _edit_worker(agents, effort="med")
    reopened = _role_session(tmp_path, registry, agents, stream)
    try:
        assert not reopened.attachment_restore_notice, reopened.attachment_restore_notice
        assert reopened.active_team_name == "teamwork" and not reopened._unresolved_team
        receipt = await _task_receipt(reopened, "worker", "after the same-provider tag edit")
        await wait_for(lambda: len(stream.requests_for("after the same-provider tag edit")) == 1)
        assert stream.model_for("after the same-provider tag edit") == MED, receipt
        assert "not applied" not in receipt, receipt
    finally:
        await reopened.dispose()


@pytest.mark.asyncio
async def test_restore_a_cross_provider_role_effort_edit_reopens_on_the_attested_tag(
    tmp_path, monkeypatch
):
    """The reopen succeeds, but the attested tag is the snapshot's, so the
    provider ceiling keeps the child on ``lo`` and the receipt says why; the
    re-written binding keeps the attested tag (a reopen never promotes it).

    Negative control (run when this test was written): with the ceiling in
    ``live_role_tier`` bypassed (a crossing tag taken as read), the child runs on
    ``elsewhere/far-model`` and the model assertion fails."""
    registry, agents, stream = await _bind_role_and_store(
        tmp_path, monkeypatch, {"lo": LO, "hi": "elsewhere/far-model"}
    )
    _edit_worker(agents, effort="hi")
    reopened = _role_session(tmp_path, registry, agents, stream)
    try:
        assert not reopened.attachment_restore_notice, reopened.attachment_restore_notice
        assert reopened.active_team_name == "teamwork" and not reopened._unresolved_team
        receipt = await _task_receipt(reopened, "worker", "after the cross-provider tag edit")
        await wait_for(lambda: len(stream.requests_for("after the cross-provider tag edit")) == 1)
        assert stream.model_for("after the cross-provider tag edit") == LO, receipt
        reason = (
            "role 'worker': kept the attached effort tag 'lo' (provider test); the edited "
            "tag 'hi' routes to provider elsewhere, which this binding did not authorize; "
            "re-attach via /team to use it"
        )
        assert_held_back(receipt, "role", reason)
        binding = json.loads((tmp_path / "sess" / LOCAL_BINDING_NAME).read_text("utf-8"))
        assert binding[KEY][ROLE_EFFORTS_KEY]["worker"] == "lo", binding
    finally:
        await reopened.dispose()


def _edit_worker_row(agents: AgentRegistry, **fields: Any) -> None:
    from local_operator.agents import AgentEditFields

    row = agents.get_agent_by_name("worker")
    assert row is not None
    agents.update_agent(row.id, AgentEditFields(**fields))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "edit",
    [
        # model:/hosting: are PROVIDER AUTHORITY, not a live preference: only
        # ``effort`` is substituted on restore, so these must keep refusing.
        pytest.param(
            lambda agents: _edit_worker_row(agents, model="elsewhere/far-model"), id="role-model"
        ),
        pytest.param(
            lambda agents: _edit_worker_row(agents, hosting="elsewhere"), id="role-hosting"
        ),
        pytest.param(
            lambda agents: _edit_worker(agents, tools=("bash", "read", "write")), id="tool-pin"
        ),
    ],
)
async def test_restore_a_role_authority_edit_still_refuses(tmp_path, monkeypatch, edit):
    """The boundary of the effort substitution: a role's model, hosting or a
    widened tool pin is authority, so the reopen refuses and the team stays
    unresolved. The localized notice does not disclose what changed.

    Negative control (run when this test was written): with the restore
    skipping ``_compare``, every case attaches and the ``not active_team_name``
    assertion fails."""
    registry, agents, stream = await _bind_role_and_store(
        tmp_path, monkeypatch, {"lo": LO, "med": MED}
    )
    edit(agents)
    reopened = _role_session(tmp_path, registry, agents, stream)
    try:
        assert not reopened.active_team_name and reopened.active_team is None
        assert reopened._unresolved_team == "teamwork"
        _assert_restore_copy(
            reopened,
            attachment_copy.team_definition_changed(team="teamwork"),
            "team_definition_changed",
        )
    finally:
        await reopened.dispose()


# The journals are a LOCAL file the restore trusts only as far as the record
# lets it: a recorded value is put back on the live row, then the unchanged
# ``_compare`` decides. These pin the refusals the code review (MINOR-2) probed
# by hand, so the journal can never become a way to launder an edit.


def _rewrite_binding(tmp_path: Path, mutate: Any) -> None:
    """Edit the stored session's binding journal in place, as a tamperer would."""
    path = tmp_path / "sess" / LOCAL_BINDING_NAME
    binding = json.loads(path.read_text("utf-8"))
    mutate(binding[KEY])
    path.write_text(json.dumps(binding), "utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mutate", "edited_effort", "issue"),
    [
        # A journal claiming a tag the record never attested: substituting it
        # re-derives a digest the record does not carry, so the reopen refuses
        # even though the role itself was never edited.
        pytest.param(
            lambda record: record[ROLE_EFFORTS_KEY].update(worker="med"),
            None,
            "role_effort_journal_unverified",
            id="tampered",
        ),
        # A non-string tag is ignored (the live bytes are compared), so the
        # edited role refuses exactly as it did before the journal existed.
        pytest.param(
            lambda record: record[ROLE_EFFORTS_KEY].update(worker=42),
            "med",
            "role_effort_journal_malformed",
            id="malformed",
        ),
        # A binding written before the key existed gets no substitution: the
        # pre-existing refusal for any edited role tag.
        pytest.param(
            lambda record: record.pop(ROLE_EFFORTS_KEY),
            "med",
            "role_effort_journal_missing",
            id="old-binding-no-key",
        ),
    ],
)
async def test_restore_an_untrustworthy_role_effort_journal_refuses(
    tmp_path, monkeypatch, caplog, mutate, edited_effort, issue
):
    caplog.set_level("DEBUG", logger="local_operator.network.move_team")
    registry, agents, stream = await _bind_role_and_store(
        tmp_path, monkeypatch, {"lo": LO, "med": MED}
    )
    _rewrite_binding(tmp_path, mutate)
    if edited_effort is not None:
        _edit_worker(agents, effort=edited_effort)
    journal = tmp_path / "sess" / LOCAL_BINDING_NAME
    before = journal.read_bytes()
    reopened = _role_session(tmp_path, registry, agents, stream)
    try:
        assert not reopened.active_team_name and reopened.active_team is None
        assert reopened._unresolved_team == "teamwork"
        _assert_restore_journal_issue(reopened, caplog, issue)
        assert journal.read_bytes() == before
    finally:
        await reopened.dispose()


@pytest.mark.asyncio
async def test_restore_a_wrong_slot_count_tier_journal_refuses_an_edited_tier(
    tmp_path, monkeypatch, caplog
):
    """A recorded pair list whose length is not the row's member count is
    malformed: the row is compared as read, so a same-provider tier edit that a
    well-formed journal would admit refuses instead."""
    caplog.set_level("DEBUG", logger="local_operator.network.move_team")
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "med": MED})
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])
    stream = RecordingStream()
    await _bind_and_store(tmp_path, registry, stream)
    _rewrite_binding(
        tmp_path, lambda record: record[MEMBER_TIERS_KEY].update(teamwork=[["lo", None]] * 2)
    )
    journal = tmp_path / "sess" / LOCAL_BINDING_NAME
    before = journal.read_bytes()

    registry.update_team(team.id, TeamEditFields(members=[TeamMember(role="worker", tier="med")]))
    reopened = _reopen(tmp_path, registry, stream)
    try:
        assert not reopened.active_team_name and reopened.active_team is None
        assert reopened._unresolved_team == "teamwork"
        _assert_restore_journal_issue(reopened, caplog, "member_tier_journal_wrong_slot_count")
        assert journal.read_bytes() == before
    finally:
        await reopened.dispose()


@pytest.mark.asyncio
async def test_restore_a_same_provider_manager_effort_edit_reopens(tmp_path, monkeypatch, caplog):
    """The manager branch of ``_with_recorded_efforts``: the team's MANAGER role
    is journalled and substituted like any member role, so a same-provider tag
    edit on it reopens, and a tampered manager tag refuses."""
    caplog.set_level("DEBUG", logger="local_operator.network.move_team")
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "med": MED})
    agents = AgentRegistry(config)
    _edit_worker(agents, creating=True)
    pin_role(agents, "lead", "lo")
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker")], manager="lead")
    stream = RecordingStream()
    session = _role_session(tmp_path, registry, agents, stream)
    try:
        session.attach_team(registry.get_team_by_name("teamwork"))
    finally:
        await session.dispose()
    binding = json.loads((tmp_path / "sess" / LOCAL_BINDING_NAME).read_text("utf-8"))
    assert binding[KEY][ROLE_EFFORTS_KEY]["lead"] == "lo", binding

    write_profile(
        agents,
        AgentParams(op="update", name="lead", effort="med"),
        creating=False,
        scope="global",
    )
    reopened = _role_session(tmp_path, registry, agents, stream)
    try:
        assert not reopened.attachment_restore_notice, reopened.attachment_restore_notice
        assert reopened.active_team_name == "teamwork" and not reopened._unresolved_team
    finally:
        await reopened.dispose()

    # The reopen re-journals the ATTESTED tag; claiming another one refuses.
    journal = tmp_path / "sess" / LOCAL_BINDING_NAME
    assert json.loads(journal.read_bytes())[KEY][ROLE_EFFORTS_KEY]["lead"] == "lo"
    _rewrite_binding(tmp_path, lambda record: record[ROLE_EFFORTS_KEY].update(lead="hi"))
    before = journal.read_bytes()
    tampered = _role_session(tmp_path, registry, agents, stream)
    try:
        assert not tampered.active_team_name and tampered._unresolved_team == "teamwork"
        _assert_restore_journal_issue(tampered, caplog, "role_effort_journal_unverified")
        assert journal.read_bytes() == before
    finally:
        await tampered.dispose()


@pytest.mark.asyncio
async def test_a_worker_of_a_settled_override_pinned_manager_takes_the_pin(tmp_path, monkeypatch):
    """Plan A.6, last clause: the ``_owned_model`` walk. A manager pinned by a
    ROSTER (no row pin, no ``effort`` argument) settles; its worker is resumed
    after a snapshot restart and after the tier the override names was
    RE-POINTED. The worker must land on the tier's NEW model — the pin is
    re-resolved from current config, not read off the manager's recorded label,
    which is what a roster-less walk would fall back to."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO})
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="lead", tier="lo")])

    stream = HoldingStream(hold="manage it")
    root = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        lead_id = root._launch_subagent(label="lead", prompt="manage it", agent="lead")
        await wait_for(lambda: (r := root.subagent_comms._record(lead_id)) is not None and r.child)
        lead = root.subagent_comms._record(lead_id).child
        assert lead.model_label == LO
        worker_id = lead._launch_subagent(label="worker", prompt="do the work")
        await wait_for(lambda: completed(lead, worker_id))
        assert stream.model_for("do the work") == LO
        stream.release.set()
        await wait_for(lambda: completed(root, lead_id))
        await root._persist_subagent_roster()
    finally:
        stream.release.set()
        await root.dispose()

    # Restart. The operator re-points the tier the override names.
    write_tiers(config, lo=HI)
    after = RecordingStream()
    revived = make_session(tmp_path, registry, after, team="teamwork")
    try:
        # ORPHAN-GENERIC RULE (branch fix/mobility-team-identity, 9497ea72f).
        # This worker is a GENERIC child born at depth 2 under the lead, whose
        # tool ceiling was the lead's narrower inventory. After the restart the
        # lead is gone and only the root can resume it -- and a root cannot
        # rebuild a missing parent's narrower tool limit, so resuming here would
        # run the worker on the ROOT's tools: a silent widening. The branch
        # deliberately removed that resume path; the remedy is an explicit
        # re-attach (and a fresh launch under the lead), not a widened resume.
        # The pre-branch tier assertion (``model_for(RESUME_PROMPT) == HI``)
        # is replaced by the rule it now encodes: a named refusal, no request.
        text = await hub_resume(revived, worker_id)
        assert "recorded delegation does not match; re-attach via /team" in text, text
        assert "resumed as job " not in text, text
        assert after.requests_for(RESUME_PROMPT) == []
    finally:
        await revived.dispose()


# ---------------------------------------------------------------------------
# 7: persistence
# ---------------------------------------------------------------------------


def test_a_roster_with_overrides_survives_a_reload(tmp_path):
    """Plan A.7, first clause."""
    registry = TeamRegistry(tmp_path / "config")
    make_team(
        registry,
        "teamwork",
        [TeamMember(role="coder", tier="hi", effort="xhigh"), TeamMember(role="pod", kind="team")],
    )

    reloaded = TeamRegistry(tmp_path / "config").get_team_by_name("teamwork")
    assert reloaded is not None
    assert (reloaded.members[0].tier, reloaded.members[0].effort) == ("hi", "xhigh")
    assert reloaded.members[1].is_default()


def test_a_roster_without_overrides_keeps_its_bytes_and_its_revision(tmp_path):
    """Plan A.7, second clause. ``tier: null, effort: null`` written into every
    member would move ``definition_revision`` for every team on its next save
    and turn the next save from every open editor into a spurious 409."""
    from local_operator.hub_sync.definition import definition_revision

    registry = TeamRegistry(tmp_path / "config")
    team = make_team(registry, "teamwork", [TeamMember(role="coder")])
    path = tmp_path / "config" / "teams" / team.id / "team.yml"
    before_bytes = path.read_text()
    before_revision = definition_revision("team", str(team.id), team.model_dump(mode="json"))

    # A second save of the loaded row is the shape that would churn.
    reloaded = registry.get_team_by_name("teamwork")
    assert reloaded is not None
    registry.save_team(reloaded)
    after = registry.get_team_by_name("teamwork")
    assert after is not None
    assert path.read_text() == before_bytes
    assert definition_revision("team", str(after.id), after.model_dump(mode="json")) == (
        before_revision
    )


def test_a_hand_edited_bad_override_word_drops_the_field_not_the_team(tmp_path, caplog):
    """Plan A.7, third clause. ``_load`` skips any row that fails validation, so
    a typo in ``team.yml`` must degrade to "no override" with a warning — a
    vanished team is a far worse cost than an ignored word."""
    import logging

    registry = TeamRegistry(tmp_path / "config")
    team = make_team(registry, "teamwork", [TeamMember(role="coder")])
    path = tmp_path / "config" / "teams" / team.id / "team.yml"
    payload = yaml.safe_load(path.read_text())
    payload["members"] = [{"role": "coder", "count": 1, "kind": "agent", "tier": "high"}]
    path.write_text(yaml.safe_dump(payload, default_flow_style=False, sort_keys=False))

    with caplog.at_level(logging.WARNING):
        loaded = TeamRegistry(tmp_path / "config").get_team_by_name("teamwork")
    assert loaded is not None, "the team itself must survive"
    assert [member.role for member in loaded.members] == ["coder"]
    assert loaded.members[0].tier is None
    assert any("ignoring the override" in record.message for record in caplog.records)


def test_a_bad_override_word_is_refused_on_every_write_path(tmp_path):
    """Plan A.7, last clause. Strict at the DATA layer, which every writer
    reaches: the model constructor, and the registry that the route and the
    tool both go through."""
    from pydantic import ValidationError

    # ``model_validate`` rather than the constructor so the payload is the one a
    # route or a hand-edited ``team.yml`` actually produces.
    with pytest.raises(ValidationError):
        TeamMember.model_validate({"role": "coder", "tier": "high"})
    with pytest.raises(ValidationError):
        TeamMember.model_validate({"role": "coder", "effort": "extreme"})
    with pytest.raises(ValidationError):
        TeamMember.model_validate({"role": "coder", "effort": 3})

    registry = TeamRegistry(tmp_path / "config")
    make_team(registry, "teamwork", [TeamMember(role="coder")])
    # A conflicting duplicate is refused at the SAVE choke point, which is the
    # only place a raw route roster can be caught: a launch reads the first
    # match, so the second slot's overrides would be silently inert.
    with pytest.raises(ValueError, match="different overrides"):
        registry.create_team(
            TeamEditFields(
                name="clashing",
                manager="manager",
                members=[TeamMember(role="coder"), TeamMember(role="coder", tier="hi")],
            )
        )


# ---------------------------------------------------------------------------
# 8-9: the writers that rebuild a roster, and the operator gate
# ---------------------------------------------------------------------------


async def _account_consent(_intent: Any) -> str:
    """A host that approves account writes.

    These tests exercise MODEL/EFFORT semantics on the account team store, not
    the consent seam (which has its own tests); after LOH-9 S2 a tool write into
    the account needs the host's consent, so the rig supplies it explicitly.
    """
    return "test-consent"


@pytest.mark.asyncio
async def test_a_members_update_keeps_the_overrides_and_inherit_clears_one(tmp_path, monkeypatch):
    """Plan A.8. ``members=`` replaces the roster wholesale, so a roster edit
    that silently dropped the overrides would put that child back on the model
    the operator moved it off. ``inherit`` is the way to take one off."""
    registry = TeamRegistry(tmp_path)
    context = ToolContext(cwd=".", team_registry=registry, authorize_durable_write=_account_consent)
    write_config(tmp_path, model_choice="model", models={"lo": LO, "hi": HI})
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    created = await execute_team(
        "tc",
        {
            "op": "create",
            "name": "teamwork",
            "manager": "manager",
            "scope": "global",
            "members": ["coder", "reviewer"],
            "overrides": [
                {"member": "coder", "tier": "hi", "effort": "xhigh"},
                {"member": "reviewer", "tier": "lo"},
            ],
        },
        None,
        None,
        context,
    )
    assert not created.is_error, created.text

    updated = await execute_team(
        "tc",
        {
            "op": "update",
            "name": "teamwork",
            "scope": "global",
            "members": ["coder", "reviewer", "scout"],
        },
        None,
        None,
        context,
    )
    assert not updated.is_error, updated.text
    team = registry.get_team_by_name("teamwork")
    assert team is not None
    by_role = {member.role: member for member in team.members}
    assert (by_role["coder"].tier, by_role["coder"].effort) == ("hi", "xhigh")
    assert by_role["reviewer"].tier == "lo"
    assert by_role["scout"].is_default()

    cleared = await execute_team(
        "tc",
        {"op": "update", "name": "teamwork", "overrides": [{"member": "coder", "tier": "inherit"}]},
        None,
        None,
        context,
    )
    assert not cleared.is_error, cleared.text
    team = registry.get_team_by_name("teamwork")
    assert team is not None
    by_role = {member.role: member for member in team.members}
    assert by_role["coder"].tier is None
    assert by_role["coder"].effort == "xhigh", "the other field is left alone"

    shown = await execute_team("tc", {"op": "show", "name": "teamwork"}, None, None, context)
    assert "effort xhigh" in shown.text
    assert "tier lo" in shown.text

    unknown = await execute_team(
        "tc",
        {"op": "update", "name": "teamwork", "overrides": [{"member": "ghost", "tier": "lo"}]},
        None,
        None,
        context,
    )
    assert unknown.is_error and "no roster slot named 'ghost'" in unknown.text

    # Configured-ness is checked at LAUNCH, not at write -- config moves
    # independently of teams -- so the receipt says it instead, while the edit is
    # still on screen rather than on the launch that would refuse.
    unconfigured = await execute_team(
        "tc",
        {"op": "update", "name": "teamwork", "overrides": [{"member": "scout", "tier": "med"}]},
        None,
        None,
        context,
    )
    assert not unconfigured.is_error, unconfigured.text
    assert "No model is configured for tier 'med'" in unconfigured.text
    assert "will refuse to launch" in unconfigured.text
    # And the write still went through: a warning, never a refusal.
    warned = registry.get_team_by_name("teamwork")
    assert warned is not None and warned.members[-1].tier == "med"


@pytest.mark.asyncio
async def test_the_team_tool_refuses_overrides_until_the_operator_delegates(tmp_path, monkeypatch):
    """Plan A.9. The same gate the ``agent`` tool puts on a role pin: with the
    shipped ``operator`` default a model cannot pin a member's model, and the
    refusal says who can."""
    registry = TeamRegistry(tmp_path)
    context = ToolContext(cwd=".", team_registry=registry, authorize_durable_write=_account_consent)
    args = {
        "op": "create",
        "name": "teamwork",
        "manager": "manager",
        "scope": "global",
        "members": ["coder"],
        "overrides": [{"member": "coder", "tier": "hi"}],
    }

    write_config(tmp_path, models={"hi": HI})  # model_choice absent: the shipped default
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    refused = await execute_team("tc", args, None, None, context)
    assert refused.is_error
    assert "subagents.model_choice" in refused.text
    assert registry.get_team_by_name("teamwork") is None

    # The same call under `model`, on the same rig, is accepted: the gate reads
    # the LIVE config, so this proves it is the setting and nothing else.
    write_config(tmp_path, model_choice="model", models={"hi": HI})
    allowed = await execute_team("tc", args, None, None, context)
    assert not allowed.is_error, allowed.text
    team = registry.get_team_by_name("teamwork")
    assert team is not None and team.members[0].tier == "hi"


@pytest.mark.asyncio
async def test_the_receipt_says_the_team_decided_the_model(tmp_path, monkeypatch):
    """Plan A.11. ``[selection: team]`` is how a delegating model — and the
    operator reading ``hub``/``jobs`` — can tell a roster override from a row
    pin, which is the difference between "the operator pinned this role" and
    "this roster pinned this one slot"."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"hi": HI})
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="worker", tier="hi")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        result = await execute_task(
            "call-1",
            {"context": "goal", "tasks": [{"label": "pinned", "prompt": "go", "agent": "worker"}]},
            None,
            None,
            session._build_tool_context(),
        )
        text = "".join(block.text for block in result.content if isinstance(block, TextContent))
        assert "[selection: team]" in text
        details = result.details or {}
        row = session.jobs.get(details["jobs"][0]["job_id"])
        assert row is not None and row.model_label == HI
    finally:
        await session.dispose()


def test_the_tier_vocabulary_is_re_exported_and_the_literal_matches_it():
    """``CANONICAL_EFFORT_TIERS`` moved to the leaf module and ``subagent``
    re-exports it, while the ``TeamMember.tier`` Literal is written out (a
    Literal cannot be built from a tuple). This pins the two spellings equal so
    widening the constant cannot leave a stale annotation behind."""
    from typing import get_args

    from local_operator.harness.subagent import CANONICAL_EFFORT_TIERS as re_exported
    from local_operator.model.effort import CANONICAL_EFFORT_TIERS

    field_type = TeamMember.model_fields["tier"].annotation
    literal = next(arg for arg in get_args(field_type) if arg is not type(None))
    assert re_exported is CANONICAL_EFFORT_TIERS
    assert set(get_args(literal)) == set(CANONICAL_EFFORT_TIERS)


def test_the_display_clamp_is_the_launch_clamp_where_a_ladder_exists():
    """``/effective``'s reported effort must be the level the LAUNCH would run at.

    Pinned as an EQUIVALENCE rather than as a table, because a table is two
    copies of the ladder rules by the time the next model lands. ``auto`` is in
    the list on purpose: it is the member's "this model's own default", not a
    rung, and the two sides have to agree about that too.

    Only models WITH a ladder are compared here. Where there is no ladder the
    contract deliberately DIVERGES from ``_with_tier_effort``: the launch leaves
    such a spec untouched (there is nothing to clamp), while the frozen §1 rule
    for the endpoint is that ``effort.value`` "equals ``requested``" when the
    model is not known. That half is asserted through the endpoint itself, in
    ``test_the_effective_endpoint_reports_the_requested_effort...``, because it is
    the response shape P3 consumes rather than this helper.
    """
    from local_operator.model.configure import build_model_spec
    from local_operator.server.utils.desktop_profiles import _clamped_effort
    from local_operator.session.session import (
        _member_reasoning_effort,
        _with_tier_effort,
    )

    for provider, model_id in (
        ("anthropic", "claude-opus-4-5"),  # ladder stops at ``high``
        ("anthropic", "claude-opus-5-5"),  # full ladder, default ``medium``
    ):
        spec = build_model_spec(provider, model_id)
        assert spec.reasoning_efforts, f"precondition: {model_id} has a ladder"
        for requested in (None, "auto", "none", "low", "medium", "high", "xhigh", "max"):
            # Exactly the route's expression for a known model: with nothing
            # requested, the value is what the spec already carries.
            reported = (
                spec.reasoning_effort if requested is None else _clamped_effort(spec, requested)
            )
            launched = _with_tier_effort(
                spec, _member_reasoning_effort(spec, requested)
            ).reasoning_effort
            assert reported == launched, (model_id, requested)


# ---------------------------------------------------------------------------
# Remediation round 1: I1/M2 (fresh roster), M1/I2/Q1 (tool strictness),
# I5 (config-read error), m1 (hand-edited conflict), m4 (row pin on a
# team:pod ancestor), Q3 (one warning per team/value)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_fresh_launch_uses_an_override_edited_mid_session(tmp_path, monkeypatch):
    """I1/M2, D8. The row the model came from is the one the NEXT launch sees.

    ``Session.active_team`` is assigned once, at ``attach_team``, and nothing
    refreshes it -- so a launch that read it would keep using the roster as it
    was when the session attached the team, while ``/effective`` and the resume
    (both registry reads) showed the edit. The P3 editor's whole loop is "edit
    the override, then the next launch uses it", so the launch has to read the
    same place they do.
    """
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"lo": LO, "hi": HI})
    registry = TeamRegistry(config)
    team = make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="teamwork")
    try:
        first = await launch(session, stream, "first", agent="worker")
        assert first.model_label == LO

        # The operator edits the slot; the session is NOT re-attached.
        registry.update_team(
            team.id, TeamEditFields(members=[TeamMember(role="worker", tier="hi")])
        )
        active = session.active_team
        assert active is not None and active.members[0].tier == "lo", (
            "precondition: the attached object is a snapshot, which is why it "
            "cannot be the roster a launch resolves against"
        )

        second = await launch(session, stream, "second", agent="worker")
        assert second.model_label == HI
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_team_tool_refuses_a_bad_override_word_on_both_ops(tmp_path, monkeypatch):
    """M1/I2/Q1, D9. ``model_copy`` skipped the validators, so the tool saved a
    word that the next load silently dropped -- the receipt claimed a pin that
    did not exist, and the child ran on a model the operator was not told about.

    ``high`` is the natural slip (a valid EFFORT word offered while the model is
    choosing a TIER), which is why the refused value is that one and not
    something absurd.
    """
    registry = TeamRegistry(tmp_path)
    context = ToolContext(cwd=".", team_registry=registry, authorize_durable_write=_account_consent)
    write_config(tmp_path, model_choice="model", models={"hi": HI})
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))

    async def call(**args: Any) -> Any:
        return await execute_team("tc", {**args, "scope": "global"}, None, None, context)

    created = await call(op="create", name="clean", manager="m", members=["worker"])
    assert not created.is_error, created.text

    for bad in ({"member": "worker", "tier": "high"}, {"member": "worker", "effort": "warp"}):
        refused = await call(op="update", name="clean", overrides=[bad])
        assert refused.is_error, refused.text
        assert "invalid arguments" in refused.text
        # Nothing landed -- not in the row, and not in the file a reload reads.
        stored = registry.get_team_by_name("clean")
        assert stored is not None and stored.members[0].is_default()
        written = next((tmp_path / "teams").glob("*/team.yml")).read_text()
        assert "high" not in written and "warp" not in written

    refused_create = await call(
        op="create",
        name="dirty",
        manager="m",
        members=["worker"],
        overrides=[{"member": "worker", "tier": "high"}],
    )
    assert refused_create.is_error, refused_create.text
    assert registry.get_team_by_name("dirty") is None

    # The valid path still works, so the refusal is the word and not the feature.
    accepted = await call(op="update", name="clean", overrides=[{"member": "worker", "tier": "hi"}])
    assert not accepted.is_error, accepted.text
    stored = registry.get_team_by_name("clean")
    assert stored is not None and stored.members[0].tier == "hi"


@pytest.mark.asyncio
async def test_a_config_read_error_is_named_as_the_config_not_the_registry(tmp_path, monkeypatch):
    """I5. The tier-targets read moved into the resolver, so its failure used to
    be reported as an unreadable AGENT REGISTRY -- two different problems, with
    two different remedies. It is a reason again, and the lenient path (session
    naming) must not die in a retry that reads the same broken config."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", lo=LO)
    registry = TeamRegistry(tmp_path / "config")
    session = make_session(tmp_path, registry, RecordingStream())

    def boom() -> Any:
        raise OSError("config.yml unreadable")

    monkeypatch.setattr("local_operator.harness.subagent.read_effort_tier_targets", boom)
    try:
        with pytest.raises(SubagentModelUnavailable) as caught:
            session._launch_subagent(label="x", prompt="go", effort="lo")
        assert "config could not be read" in caught.value.reason
        assert "agent registry" not in caught.value.reason
        assert not session.jobs.list()

        # Lenient: warns, then answers "inherit". No traceback, no raised error.
        assert session._resolve_subagent_model("task", "lo") is None

        # And a MEMBER tier reaches the same reason rather than the registry's.
        make_team(registry, "teamwork", [TeamMember(role="worker", tier="lo")])
        team = registry.get_team_by_name("teamwork")
        assert team is not None
        session.attach_team(team)
        with pytest.raises(SubagentModelUnavailable) as member_caught:
            session._launch_subagent(label="w", prompt="go", agent="worker")
        assert "config could not be read" in member_caught.value.reason
    finally:
        await session.dispose()


def test_a_hand_edited_conflict_does_not_block_an_unrelated_save(tmp_path):
    """m1. The conflict check is DELTA-based: a row already on disk with two
    disagreeing slots of one name still loads (the load is lenient by design), so
    refusing every later write would brick a row whose only fault is a hand edit
    the operator has not got to. A write that INTRODUCES or CHANGES the conflict
    is still refused, because that write is the one that would leave one of the
    two slots silently inert."""
    config = tmp_path / "config"
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="coder")])
    path = next((config / "teams").glob("*/team.yml"))
    path.write_text(
        path.read_text().replace(
            "- role: coder\n  count: 1\n  kind: agent\n",
            "- role: coder\n  count: 1\n  kind: agent\n  tier: hi\n"
            "- role: Coder\n  count: 1\n  kind: agent\n  tier: lo\n",
        )
    )

    reloaded = TeamRegistry(config)
    conflicted = reloaded.get_team_by_name("teamwork")
    assert (
        conflicted is not None and len(conflicted.members) == 2
    ), "precondition: the hand-edited row still loads"

    saved = reloaded.update_team(conflicted.id, TeamEditFields(description="tidy"))
    assert saved.description == "tidy"

    with pytest.raises(ValueError, match="different overrides"):
        reloaded.update_team(
            conflicted.id,
            TeamEditFields(
                members=[
                    TeamMember(role="coder", tier="hi"),
                    TeamMember(role="Coder", tier="med"),
                ]
            ),
        )


@pytest.mark.asyncio
async def test_a_worker_of_a_settled_team_launch_manager_takes_the_managers_row_pin(
    tmp_path, monkeypatch
):
    """m4. A ``team:pod`` launch runs as pod's MANAGER, so that manager's own row
    pin is what the launch and the resume resolve with -- but the two walk
    readers used the recorded ``team:pod`` TOKEN as the role, found no row of that
    name, and fell back to the manager's recorded label. With the tier re-pointed
    across a restart, that fallback answers the OLD model, which is exactly what
    the walk exists to avoid."""
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, models={"med": MED})
    agents = AgentRegistry(tmp_path / "agents")
    write_profile(
        agents,
        AgentParams(
            op="create",
            name="lead",
            description="leads a pod",
            instructions="Lead the pod.",
            effort="med",
            delegate=True,
        ),
        creating=True,
        scope="global",
    )
    registry = TeamRegistry(config)
    make_team(registry, "pod", [TeamMember(role="worker")], manager="lead")
    make_team(registry, "org", [TeamMember(role="pod", kind="team")])

    stream = HoldingStream(hold="manage it")
    root = make_session(tmp_path, registry, stream, team="org", agents=agents)
    try:
        lead_id = root._launch_subagent(label="pod", prompt="manage it", agent="team:pod")
        await wait_for(lambda: (r := root.subagent_comms._record(lead_id)) is not None and r.child)
        lead = root.subagent_comms._record(lead_id).child
        assert lead.model_label == MED
        worker_id = lead._launch_subagent(label="worker", prompt="do the work")
        await wait_for(lambda: completed(lead, worker_id))
        stream.release.set()
        await wait_for(lambda: completed(root, lead_id))
        await root._persist_subagent_roster()
    finally:
        stream.release.set()
        await root.dispose()

    # Restart, and the operator re-points the tier the manager's ROW pin names.
    write_tiers(config, med=HI)
    after = RecordingStream()
    revived = make_session(tmp_path, registry, after, team="org", agents=agents)
    try:
        # ORPHAN-GENERIC RULE (branch fix/mobility-team-identity, 9497ea72f).
        # This worker is a GENERIC child born at depth 2 under the lead, whose
        # tool ceiling was the lead's narrower inventory. After the restart the
        # lead is gone and only the root can resume it -- and a root cannot
        # rebuild a missing parent's narrower tool limit, so resuming here would
        # run the worker on the ROOT's tools: a silent widening. The branch
        # deliberately removed that resume path; the remedy is an explicit
        # re-attach (and a fresh launch under the lead), not a widened resume.
        # The pre-branch tier assertion (``model_for(RESUME_PROMPT) == HI``)
        # is replaced by the rule it now encodes: a named refusal, no request.
        text = await hub_resume(revived, worker_id)
        assert "recorded delegation does not match; re-attach via /team" in text, text
        assert "resumed as job " not in text, text
        assert after.requests_for(RESUME_PROMPT) == []
    finally:
        await revived.dispose()


def test_a_bad_override_word_warns_once_per_team_and_value(tmp_path, caplog):
    """Q3. The registry re-validates every row on every refresh, so an undeduped
    warning repeated for as long as the bad word sat in ``team.yml`` (QA measured
    four identical pairs inside one request burst). The message still names the
    fault, once per (team, field, value)."""
    import logging
    import uuid

    config = tmp_path / "config"
    registry = TeamRegistry(config)
    make_team(registry, "teamwork", [TeamMember(role="coder")])
    path = next((config / "teams").glob("*/team.yml"))
    # A word no other test can have used, so the once-per-key dedupe cannot be
    # satisfied by an earlier test in the same worker.
    bad = f"x{uuid.uuid4().hex[:6]}"
    path.write_text(
        path.read_text().replace(
            "- role: coder\n  count: 1\n  kind: agent\n",
            f"- role: coder\n  count: 1\n  kind: agent\n  tier: {bad}\n",
        )
    )

    # TWO registry instances, because the dedupe has to survive the reads a
    # running process makes over time -- and a single instance would not even
    # re-read inside its refresh interval, which is how a test can pass without
    # exercising the repeat.
    first_reader = TeamRegistry(config)
    with caplog.at_level(logging.WARNING, logger="local_operator.teams"):
        assert first_reader.list_teams(), "the row still loads"
        first = [r for r in caplog.records if "ignoring the override" in r.getMessage()]
        assert len(first) == 1, [r.getMessage() for r in first]
        TeamRegistry(config).list_teams()
        again = [r for r in caplog.records if "ignoring the override" in r.getMessage()]
        assert len(again) == 1, "the next read must not repeat it"


# ---------------------------------------------------------------------------
# the inherit sentinel against the roster: the absolute pin outranks the slot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_roster_slot_tier_does_not_move_a_role_that_pins_the_session_model(
    tmp_path, monkeypatch
):
    """The absolute pin outranks the roster too, and the roster is why.

    A roster slot's ``tier`` is NOT a safe place to leave above the role's
    pin, because the ``team`` tool lets a DELEGATING MODEL set one (the
    ``overrides`` list, available whenever ``subagents.model_choice=model``).
    A pin a model could move by writing the roster would not be a pin: the
    role would run on whatever the delegating model last asked for, which is
    the failure the sentinel exists to close.

    So the precedence is: the role's own inherit pin > the launch tier > the
    roster slot's tier > the role's own TIER pin. The roster is the operator's
    layer for every other kind of pin, and it stays that way — what it cannot
    do is move a role that has declared which model it must run on.
    """
    from local_operator.agent_profiles import install_seed

    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"hi": HI})
    agents = AgentRegistry(tmp_path / "agents")
    # The PACKAGED seed is where the pin travels: the published definition of
    # the role, and the only channel a teammate pulling it gets.
    assert install_seed("coder", registry=agents, scope="global") is not None
    registry = TeamRegistry(config)
    make_team(registry, "pinned", [TeamMember(role="coder", tier="hi")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="pinned", agents=agents)
    try:
        row = await launch(session, stream, "run-under-pinned", agent="coder")
        assert row.model_label == f"{BIRTH.provider}/{BIRTH.model_id}"
        # And the request itself, not only the label the row carries.
        assert stream.model_for("run-under-pinned") == f"{BIRTH.provider}/{BIRTH.model_id}"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_receipt_names_the_role_not_the_team_for_an_inherit_pinned_slot(
    tmp_path, monkeypatch
):
    """``[selection: role_inherit]`` — the layer that actually decided.

    A receipt that said ``team`` would send an operator looking at the roster
    for a setting that did not decide anything, and would hide the one that
    did. The narrowness matters as much: a roster slot whose role pins an
    ordinary TIER still reads ``team``, because the ordinary tier is the role's
    DEFAULT and the roster is free to move it.
    """
    from local_operator.agent_profiles import install_seed

    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_config(config, model_choice="model", models={"hi": HI})
    agents = AgentRegistry(tmp_path / "agents")
    assert install_seed("coder", registry=agents, scope="global") is not None
    registry = TeamRegistry(config)
    make_team(registry, "pinned", [TeamMember(role="coder", tier="hi")])

    stream = RecordingStream()
    session = make_session(tmp_path, registry, stream, team="pinned", agents=agents)
    try:
        result = await execute_task(
            "call-1",
            {"context": "goal", "tasks": [{"label": "pinned", "prompt": "go", "agent": "coder"}]},
            None,
            None,
            session._build_tool_context(),
        )
        text = "".join(block.text for block in result.content if isinstance(block, TextContent))
        assert "[selection: role_inherit]" in text
        assert "[selection: team]" not in text
    finally:
        await session.dispose()
