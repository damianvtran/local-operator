"""A DETACHED parent: team launches are paused, finished children resume teamless.

A session whose team restore was refused (the definition changed, or its
recorded authority could not be verified) runs with no team authority and
records the team in ``_unresolved_team``. The detach withholds that authority
on purpose, so nothing launched or resumed under it may regain the team from
the LIVE registry:

* a fresh ``team:<x>`` launch is refused while a team is not attached, from
  any turn origin (operator, wake, peer message);
* a FINISHED child resumes TEAMLESS — no team, no roster, the parent's lineage
  and a fresh launch's depth — is told so once in its first resumed turn, and
  the parent's hub receipt and listing say so;
* a child that led a team of its own cannot resume teamless and is refused
  with what works instead;
* an attached parent and a never-teamed session behave exactly as before.

The detached state is built the way a real arrival builds it:
``attachment.json`` plus ``require_replica_reauthorization``, then
``Session.__init__`` → ``_restore_attachment`` refuses the restore.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.agents import AgentRegistry
from local_operator.harness import subagent as subagent_mod
from local_operator.harness.comms import SubagentComms
from local_operator.harness.subagent import (
    LaunchTarget,
    TeamLaunchError,
    _effective_prompt,
    resolve_launch_target,
)
from local_operator.harness.types import (
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
)
from local_operator.harness.wake_types import DueWake, WakeSchedule
from local_operator.network.move_team import require_replica_reauthorization
from local_operator.resume import write_session_attachment
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from local_operator.tools.builtin import build_task_tool, execute_hub
from tests.unit.harness.test_comms import FakeChild

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)
BRIEF = "SENTINEL-LOCAL-ALPHA-BRIEF"
PAUSED = "team launches are paused"


class NoStream:
    def __call__(self, request, signal):  # pragma: no cover - never called
        raise AssertionError("no provider turn expected")


class Recording:
    """Answers every provider call with one short text turn, keeping each request."""

    def __init__(self) -> None:
        self.requests: list[Any] = []

    def __call__(self, request, signal):
        self.requests.append(request)

        async def gen():
            yield StreamTextDelta(delta="done")
            yield StreamEndEvent(stop_reason="stop")

        return gen()


class LaunchesTeam:
    """A turn that calls ``task(agent=<agent>)``, then stops; keeps every request."""

    def __init__(self, agent: str) -> None:
        self.agent = agent
        self.requests: list[Any] = []

    def __call__(self, request, signal):
        self.requests.append(request)
        first = len(self.requests) == 1
        args = json.dumps({"agent": self.agent, "prompt": "go", "label": "lead"})

        async def gen():
            if first:
                yield StreamToolCallDelta(index=0, id="t1", name="task", argument_delta=args)
                yield StreamEndEvent(stop_reason="toolUse")
            else:
                yield StreamTextDelta(delta="ok")
                yield StreamEndEvent(stop_reason="stop")

        return gen()


@pytest.fixture()
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "config"
    directory.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(directory))
    return directory


@pytest.fixture()
def teams(config: Path) -> TeamRegistry:
    registry = TeamRegistry(config)
    registry.create_team(
        TeamEditFields(
            name="synthalpha",
            manager="manager",
            members=[TeamMember(role="coder"), TeamMember(role="synthsecret")],
            instructions=BRIEF,
            project="SENTINEL-PROJECT",
        )
    )
    registry.create_team(
        TeamEditFields(
            name="synthother",
            manager="manager",
            members=[TeamMember(role="coder")],
            instructions="SENTINEL-OTHER-BRIEF",
            project="p",
        )
    )
    # The ATTACHED control's team: a roster that names synthother as a team
    # slot, so an attached team launch has a recorded slot to pass through.
    registry.create_team(
        TeamEditFields(
            name="synthorg",
            manager="manager",
            members=[TeamMember(role="coder"), TeamMember(role="synthother", kind="team")],
            instructions="SENTINEL-ORG-BRIEF",
            project="p",
        )
    )
    return registry


def _session(directory: Path, teams: TeamRegistry, stream: Any = None, tools=None) -> Session:
    return Session(
        model=MODEL,
        stream_fn=stream or NoStream(),
        tools=tools or [],
        transcript=Transcript(directory),
        cwd=str(directory.parent),
        system_blocks_provider=lambda: ["stable", "env"],
        team_registry=teams,
        agent_registry=AgentRegistry(teams.config_dir),
    )


def make_detached(
    tmp_path: Path, teams: TeamRegistry, stream: Any = None, tools=None, team: str = "synthalpha"
) -> Session:
    """A real arrival whose team restore is refused: no authority, team recorded."""
    directory = tmp_path / "sess-0000synthetic"
    directory.mkdir(exist_ok=True)
    write_session_attachment(directory, team=team, agent="", goal="")
    require_replica_reauthorization(directory)
    session = _session(directory, teams, stream, tools)
    assert session.active_team is None
    assert getattr(session, "_team_authority", None) is None
    assert session._unresolved_team == team.strip()
    return session


def make_attached(tmp_path: Path, teams: TeamRegistry, stream: Any = None) -> Session:
    session = _session(tmp_path / "sess-attached", teams, stream)
    team = teams.get_team_by_name("synthorg")
    assert team is not None
    session.attach_team(team)
    return session


def _alpha_id(teams: TeamRegistry) -> str:
    team = teams.get_team_by_name("synthalpha")
    assert team is not None
    return str(team.id)


def _finished_child(
    comms: SubagentComms,
    tmp_path: Path,
    job_id: str,
    *,
    agent_role: str = "coder",
    team_name: str = "synthalpha",
    team_lineage: tuple[str, ...] = (),
    depth: int = 1,
    parent_job_id: str | None = None,
) -> None:
    comms.record_launch(
        job_id,
        job_id,
        parent_job_id=parent_job_id,
        agent_role=agent_role,
        team_name=team_name,
        team_lineage=team_lineage,
        depth=depth,
    )
    directory = tmp_path / f"child-{job_id}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    comms._records[job_id].session_dir = directory
    comms._records[job_id].outcome = "completed"


def _resume_spy(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def spy(**kwargs):
        seen.update(kwargs)
        text, _ = _effective_prompt(
            kwargs["prompt"], kwargs["agent"], kwargs["parent_session"], kwargs["target"]
        )
        seen["effective_prompt"] = text
        return "job-new"

    monkeypatch.setattr("local_operator.harness.subagent.run_subagent", spy)
    return seen


def _text(result: Any) -> str:
    return "\n".join(getattr(block, "text", "") for block in result.content)


# -- fresh team launches --------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["team:synthalpha", "team:synthother", "team:SynthAlpha"])
async def test_team_launches_are_paused_while_a_team_is_not_attached(tmp_path, teams, agent):
    parent = make_detached(tmp_path, teams)
    with pytest.raises(TeamLaunchError) as raised:
        resolve_launch_target(agent, parent)
    message = str(raised.value)
    assert PAUSED in message
    assert "/team synthalpha" in message and "plain role launches still work" in message
    await parent.dispose()


@pytest.mark.asyncio
async def test_a_paused_team_launch_through_the_task_tool_starts_no_child(tmp_path, teams):
    parent = make_detached(tmp_path, teams)
    tool = build_task_tool(parent._build_tool_context())
    assert tool is not None
    result = await tool.execute(
        "t1",
        {"agent": "team:synthalpha", "prompt": "go", "label": "lead"},
        None,
        None,
        parent._build_tool_context(),
    )
    assert PAUSED in _text(result)
    # Refused before a job is registered: no child exists to carry any brief.
    assert list(parent.jobs.list()) == []
    assert parent.subagent_comms.roster() == []
    await parent.dispose()


@pytest.mark.asyncio
async def test_a_plain_role_launch_from_a_detached_parent_stays_teamless(tmp_path, teams):
    parent = make_detached(tmp_path, teams)
    for agent in ("coder", "synthalpha"):  # a bare team NAME is never a team launch here
        target = resolve_launch_target(agent, parent)
        assert target.team is None and not target.is_team_launch
        assert target.team_lineage == () and target.depth == 1
        assert target.detached_team == "synthalpha" and target.teamless_from == ""
        text, _ = _effective_prompt("go", agent, parent, target)
        assert "[team:" not in text and BRIEF not in text
    await parent.dispose()


@pytest.mark.asyncio
async def test_an_attached_parents_team_launch_is_unchanged(tmp_path, teams):
    parent = make_attached(tmp_path, teams)
    target = resolve_launch_target("team:synthother", parent)
    assert target.is_team_launch and target.team.name == "synthother"
    assert getattr(target, "detached_team", "") == "" and getattr(target, "teamless_from", "") == ""
    await parent.dispose()


@pytest.mark.asyncio
async def test_a_never_teamed_sessions_team_launch_is_unchanged(tmp_path, teams):
    parent = _session(tmp_path / "sess-teamless", teams)
    assert parent._unresolved_team == ""
    target = resolve_launch_target("team:synthalpha", parent)
    assert target.is_team_launch and target.team.name == "synthalpha"
    text, _ = _effective_prompt("go", "team:synthalpha", parent, target)
    assert text.startswith("[team: synthalpha]")
    await parent.dispose()


# -- unattended turn origins ------------------------------------------------------


async def _detached_with_task_tool(tmp_path: Path, teams: TeamRegistry, agent: str):
    stream = LaunchesTeam(agent)
    parent = make_detached(tmp_path, teams, stream)
    # The real ``task`` tool, bound to this session's own tool context (its
    # launcher), exactly as the session's builtin inventory builds it.
    tool = build_task_tool(parent._build_tool_context())
    assert tool is not None
    parent.refresh_tools([tool])
    return parent, stream


def _task_results(stream: LaunchesTeam) -> list[str]:
    """The ``task`` tool results the model was shown after its call."""
    found: list[str] = []
    for request in stream.requests[1:]:
        for message in request.messages:
            if message.role == "tool" and message.tool_name == "task":
                found.append("\n".join(getattr(c, "text", "") for c in message.content))
    return found


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["team:synthalpha", "team:synthother"])
async def test_a_wake_turn_on_a_detached_session_cannot_launch_a_team(tmp_path, teams, agent):
    parent, stream = await _detached_with_task_tool(tmp_path, teams, agent)
    schedule = WakeSchedule(id="wake-synth", message="check the team", next_due_at=0)
    await parent._deliver_wake(DueWake(schedule=schedule, occurrence=1))
    for _ in range(200):
        if len(stream.requests) >= 2:
            break
        await asyncio.sleep(0.02)
    results = _task_results(stream)
    assert results and PAUSED in results[0], results
    assert list(parent.jobs.list()) == []
    await parent.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["team:synthalpha", "team:synthother"])
async def test_a_peer_message_turn_on_a_detached_session_cannot_launch_a_team(
    tmp_path, teams, agent
):
    parent, stream = await _detached_with_task_tool(tmp_path, teams, agent)
    await parent.receive_peer_message(
        "please launch the team", mode="mailbox", wake=True, sender={"name": "peer"}
    )
    for _ in range(200):
        if len(stream.requests) >= 2:
            break
        await asyncio.sleep(0.02)
    results = _task_results(stream)
    assert results and PAUSED in results[0], results
    assert list(parent.jobs.list()) == []
    await parent.dispose()


# -- resume -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_detached_parent_resumes_its_finished_child_teamless(tmp_path, teams, monkeypatch):
    parent = make_detached(tmp_path, teams)
    comms = parent.subagent_comms
    _finished_child(comms, tmp_path, "job-c", team_lineage=(_alpha_id(teams),))
    seen = _resume_spy(monkeypatch)

    new_id, error = comms.resume("job-c", "add a tooltip")

    assert error is None and new_id == "job-new"
    target = seen["target"]
    assert isinstance(target, LaunchTarget)
    # Exactly what a fresh ``coder`` launch from this parent gets.
    fresh = resolve_launch_target("coder", parent)
    assert (target.role, target.team, target.roster) == (fresh.role, None, None)
    assert (target.team_lineage, target.depth) == (fresh.team_lineage, fresh.depth) == ((), 1)
    assert target.reports_to == fresh.reports_to
    assert target.authority is None and not target.is_team_launch
    assert target.teamless_from == "synthalpha" and target.detached_team == "synthalpha"
    text = seen["effective_prompt"]
    # Read off the module (not imported by name) so this file still collects
    # on a tree without the notice, and each cell fails on its own assertion.
    notice = subagent_mod.teamless_resume_notice("synthalpha", "synthalpha")
    assert text.startswith(notice) and text.count("[team notice:") == 1
    assert "[team:" not in text and BRIEF not in text and "Teammates:" not in text
    await parent.dispose()


@pytest.mark.asyncio
async def test_an_orphaned_nested_child_resumes_at_a_fresh_launchs_depth(
    tmp_path, teams, monkeypatch
):
    parent = make_detached(tmp_path, teams)
    comms = parent.subagent_comms
    other = teams.get_team_by_name("synthother")
    assert other is not None
    comms.record_launch("job-lead", "lead", agent_role="team:synthother", team_name="synthother")
    _finished_child(
        comms,
        tmp_path,
        "job-w",
        team_name="synthother",
        team_lineage=(_alpha_id(teams), str(other.id)),
        depth=2,
        parent_job_id="job-lead",
    )
    _finished_child(comms, tmp_path, "job-lead", agent_role="team:synthother", depth=1)
    seen = _resume_spy(monkeypatch)

    new_id, error = comms.resume("job-w", "carry on")

    assert error is None and seen["parent_session"] is parent
    target = seen["target"]
    assert target.team is None and target.team_lineage == () and target.depth == 1
    assert target.teamless_from == "synthother"
    assert "SENTINEL-OTHER-BRIEF" not in seen["effective_prompt"]
    await parent.dispose()


@pytest.mark.asyncio
async def test_a_child_that_led_a_team_is_told_to_launch_fresh_instead(
    tmp_path, teams, monkeypatch
):
    parent = make_detached(tmp_path, teams)
    comms = parent.subagent_comms
    _finished_child(
        comms, tmp_path, "job-lead", agent_role="team:synthother", team_name="synthother"
    )
    seen = _resume_spy(monkeypatch)

    new_id, error = comms.resume("job-lead", "carry on")

    assert new_id is None and seen == {}
    assert error is not None and "launch a fresh 'task'" in error
    assert "/team synthalpha" in error
    await parent.dispose()


@pytest.mark.asyncio
async def test_an_attached_parents_resume_is_unchanged(tmp_path, teams, monkeypatch):
    parent = make_attached(tmp_path, teams)
    org = teams.get_team_by_name("synthorg")
    assert org is not None
    comms = parent.subagent_comms
    _finished_child(comms, tmp_path, "job-c", team_name="synthorg", team_lineage=(str(org.id),))
    seen = _resume_spy(monkeypatch)

    new_id, error = comms.resume("job-c", "add a tooltip")

    assert error is None
    target = seen["target"]
    assert target.team is not None and target.team.name == "synthorg"
    assert getattr(target, "teamless_from", "") == "" and getattr(target, "detached_team", "") == ""
    assert seen["effective_prompt"].startswith(org.member_preamble("coder"))
    assert "[team notice:" not in seen["effective_prompt"]
    await parent.dispose()


@pytest.mark.asyncio
async def test_a_teamless_child_keeps_team_launches_paused_one_level_down(tmp_path, teams):
    parent = make_detached(tmp_path, teams)
    target = resolve_launch_target("task", parent)
    text, profile = _effective_prompt("go", "task", parent, target)
    child = await subagent_mod._build_child_session(
        label="c",
        prompt=text,
        parent_session=parent,
        model_spec=None,
        job_id="job-c",
        agent="task",
        profile=profile,
        target=target,
    )
    assert child._detached_team == "synthalpha"
    with pytest.raises(TeamLaunchError, match=PAUSED):
        resolve_launch_target("team:synthother", child)
    # And a resume under it stays teamless rather than re-entering a live team.
    carried = subagent_mod.CarriedLaunch(
        team_name="synthother", team_lineage=(_alpha_id(teams),), depth=2, reports_to=""
    )
    again = resolve_launch_target("coder", child, carried=carried)
    assert again.team is None and again.teamless_from == "synthother" and again.depth == 2
    await child.dispose()
    await parent.dispose()


@pytest.mark.asyncio
async def test_a_teamless_resume_keeps_the_birth_team_for_after_reattach(tmp_path, teams):
    parent = make_detached(tmp_path, teams)
    comms = parent.subagent_comms
    lineage = (_alpha_id(teams),)
    _finished_child(comms, tmp_path, "job-c", team_lineage=lineage)
    directory = comms._records["job-c"].session_dir
    birth = {"team_name": "synthalpha", "team_lineage": lineage, "depth": 1}
    teamless = {"teamless": True, "teamless_from": "synthalpha"}
    # The continuation the resume registers, record first (the usual order),
    # with the BIRTH facts passed explicitly (``LaunchTarget.birth``).
    comms.record_launch("job-r", "job-c", agent_role="coder", **birth, **teamless)
    comms.attach("job-r", FakeChild(), directory)  # type: ignore[arg-type]
    record = comms._records["job-r"]
    assert (record.team_name, record.team_lineage, record.depth) == ("synthalpha", lineage, 1)
    assert record.teamless_from == "synthalpha"
    # And attach first (an eager task factory), then a second teamless resume.
    record.child = None
    record.outcome = "completed"
    comms.attach("job-r2", FakeChild(), directory)  # type: ignore[arg-type]
    comms.record_launch("job-r2", "job-c", agent_role="coder", **birth, **teamless)
    again = comms._records["job-r2"]
    assert (again.team_name, again.team_lineage, again.depth) == ("synthalpha", lineage, 1)
    assert again.teamless_from == "synthalpha"
    restored = SubagentComms(parent)
    restored.restore(comms.snapshot())
    assert restored._records["job-r2"].teamless_from == "synthalpha"
    assert restored._records["job-r2"].teamless is True
    await parent.dispose()


# -- the real hub path ------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_teamless_resume_through_the_hub_tool(tmp_path, teams):
    """``hub op='resume'`` end to end: the rebuilt child carries no team brief or
    roster, reads the notice once in its first resumed turn, and the parent's
    receipt and listing both say it resumed teamless."""
    stream = Recording()
    parent = make_detached(tmp_path, teams, stream)
    alpha = teams.get_team_by_name("synthalpha")
    assert alpha is not None
    child_dir = tmp_path / "child-1111synthetic"
    transcript = Transcript(child_dir)
    await transcript.append_message(
        Message(role="user", content=[TextContent(text=alpha.member_preamble("coder") + "build")])
    )
    await transcript.append_message(
        Message(role="assistant", content=[TextContent(text="built")], stop_reason="stop")
    )
    comms = parent.subagent_comms
    comms.record_launch(
        "job-c",
        "button",
        agent_role="coder",
        team_name="synthalpha",
        team_lineage=(str(alpha.id),),
        depth=1,
    )
    comms._records["job-c"].session_dir = child_dir
    comms._records["job-c"].outcome = "completed"
    ctx = parent._build_tool_context()

    receipt = _text(
        await execute_hub(
            "h1", {"op": "resume", "to": ["job-c"], "message": "add a tooltip"}, None, None, ctx
        )
    )
    assert "resume: 1/1" in receipt
    assert "teamless (without team synthalpha's brief" in receipt
    for _ in range(250):
        if stream.requests:
            break
        await asyncio.sleep(0.02)
    assert stream.requests, "the resumed child never made a provider call"
    request = stream.requests[0]
    system = "\n\n".join(request.system_blocks)
    assert "[team:" not in system and BRIEF not in system and "Teammates:" not in system
    user_rows = [
        "\n".join(getattr(c, "text", "") for c in m.content)
        for m in request.messages
        if m.role == "user"
    ]
    # Exactly once, on the row this resume opened; the replayed birth row
    # (which still holds the old brief) is history the notice tells it to drop.
    assert sum(row.count("[team notice:") for row in user_rows) == 1
    assert user_rows[-1].startswith("[team notice: you now run without team synthalpha's brief")
    for _ in range(250):
        if not any(row.status == "running" for row in comms.roster()):
            break
        await asyncio.sleep(0.02)
    listing = _text(await execute_hub("h2", {"op": "list"}, None, None, ctx))
    assert "resumed teamless: runs without team synthalpha's brief" in listing
    await parent.dispose()


# -- round 1 remediation ------------------------------------------------------------


async def _hub_resume(
    parent: Session,
    tmp_path: Path,
    stream: Recording,
    *,
    job_id: str = "job-c",
    agent_role: str = "coder",
    birth: dict[str, Any] | None = None,
    birth_row: str = "",
) -> tuple[str, str, Path, Any]:
    """``hub op='resume'`` of a finished child end to end, run to completion.

    Returns the receipt, the new job id, the child's directory and the first
    provider request the resumed child made. ``birth`` is ``record_launch``'s
    team facts as recorded (``None``: a legacy row that recorded none).
    """
    child_dir = tmp_path / f"child-{job_id}synthetic"
    transcript = Transcript(child_dir)
    await transcript.append_message(
        Message(role="user", content=[TextContent(text=birth_row + "build")])
    )
    await transcript.append_message(
        Message(role="assistant", content=[TextContent(text="built")], stop_reason="stop")
    )
    comms = parent.subagent_comms
    if job_id not in comms._records:
        comms.record_launch(job_id, "button", agent_role=agent_role, **(birth or {}))
    comms._records[job_id].session_dir = child_dir
    comms._records[job_id].outcome = "completed"
    ctx = parent._build_tool_context()
    seen = len(stream.requests)
    receipt = _text(
        await execute_hub(
            "h1", {"op": "resume", "to": [job_id], "message": "add a tooltip"}, None, None, ctx
        )
    )
    assert "resume: 1/1" in receipt, receipt
    new_id = receipt.split("resumed as job ", 1)[1].split()[0]
    for _ in range(250):
        if len(stream.requests) > seen:
            break
        await asyncio.sleep(0.02)
    assert len(stream.requests) > seen, "the resumed child never made a provider call"
    for _ in range(250):
        if not any(row.status == "running" for row in comms.roster()):
            break
        await asyncio.sleep(0.02)
    return receipt, new_id, child_dir, stream.requests[seen]


def _user_rows(request: Any) -> list[str]:
    return [
        "\n".join(getattr(c, "text", "") for c in m.content)
        for m in request.messages
        if m.role == "user"
    ]


async def _hub_list(parent: Session) -> tuple[str, list[dict[str, Any]]]:
    result = await execute_hub("h2", {"op": "list"}, None, None, parent._build_tool_context())
    return _text(result), list((result.details or {}).get("children") or [])


@pytest.mark.asyncio
async def test_a_reopened_teamless_child_keeps_team_launches_paused(tmp_path, teams):
    """S1: the restriction lives in the child's ``origin.json``, so a stopped
    teamless child reconstructed from disk still refuses ``team:`` launches,
    still launches plain roles, and still resumes its own children teamless."""
    stream = Recording()
    parent = make_detached(tmp_path, teams, stream)
    alpha = teams.get_team_by_name("synthalpha")
    assert alpha is not None
    birth = {"team_name": "synthalpha", "team_lineage": (str(alpha.id),), "depth": 1}
    _, _, child_dir, _ = await _hub_resume(parent, tmp_path, stream, birth=birth)
    marker = json.loads((child_dir / "origin.json").read_text(encoding="utf-8"))
    assert marker["detached_team"] == "synthalpha"
    await parent.dispose()

    # The real reopen path: a fresh Session on the stopped child's directory.
    reopened = _session(child_dir, teams)
    assert reopened._origin_parent_session_id  # it is still known as a child
    assert getattr(reopened, "_team_authority", None) is None
    assert reopened._detached_team == "synthalpha"
    for agent in ("team:synthother", "team:synthalpha"):
        with pytest.raises(TeamLaunchError, match=PAUSED):
            resolve_launch_target(agent, reopened)
    tool = build_task_tool(reopened._build_tool_context())
    assert tool is not None
    result = await tool.execute(
        "t1",
        {"agent": "team:synthother", "prompt": "go", "label": "lead"},
        None,
        None,
        reopened._build_tool_context(),
    )
    assert PAUSED in _text(result) and list(reopened.jobs.list()) == []
    plain = resolve_launch_target("coder", reopened)
    assert plain.team is None and plain.detached_team == "synthalpha"
    carried = subagent_mod.CarriedLaunch(
        team_name="synthother", team_lineage=(str(alpha.id),), depth=2, reports_to=""
    )
    again = resolve_launch_target("coder", reopened, carried=carried)
    assert again.team is None and again.authority is None
    assert again.teamless and again.teamless_from == "synthother"
    await reopened.dispose()


@pytest.mark.asyncio
async def test_a_reopened_plain_child_of_a_detached_parent_keeps_team_launches_paused(
    tmp_path, teams
):
    """S1, fresh-launch variant: a plain-role child built under a detached
    parent is reopened from disk with team launches still paused."""
    parent = make_detached(tmp_path, teams)
    target = resolve_launch_target("task", parent)
    text, profile = _effective_prompt("go", "task", parent, target)
    child = await subagent_mod._build_child_session(
        label="c",
        prompt=text,
        parent_session=parent,
        model_spec=None,
        job_id="job-c",
        agent="task",
        profile=profile,
        target=target,
    )
    directory = child.transcript.directory
    await child.dispose()
    await parent.dispose()
    reopened = _session(directory, teams)
    with pytest.raises(TeamLaunchError, match=PAUSED):
        resolve_launch_target("team:synthother", reopened)
    assert resolve_launch_target("coder", reopened).team is None
    await reopened.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "marker", ['{"origin": "subagent", "parent": "x"', "[]", '{"detached_team": 5}']
)
async def test_an_unreadable_child_marker_keeps_team_launches_paused(tmp_path, teams, marker):
    """S1 fail-closed: a marker that exists but cannot say whether the child was
    restricted pauses team launches and says the record could not be read;
    plain roles still work, and attaching a team lifts it."""
    directory = tmp_path / "child-unreadable"
    directory.mkdir()
    (directory / "origin.json").write_text(marker, encoding="utf-8")
    reopened = _session(directory, teams)
    with pytest.raises(TeamLaunchError) as refused:
        resolve_launch_target("team:synthother", reopened)
    message = str(refused.value)
    assert PAUSED in message and "restriction record could not be read" in message
    assert "(unrecorded team)" not in message
    assert resolve_launch_target("coder", reopened).team is None
    team = teams.get_team_by_name("synthorg")
    assert team is not None
    reopened.attach_team(team)
    assert subagent_mod.detached_team_name(reopened) == ""
    await reopened.dispose()


@pytest.mark.asyncio
async def test_a_child_marker_without_the_restriction_is_unrestricted(tmp_path, teams):
    """A child built under an attached or never-teamed parent is unchanged."""
    directory = tmp_path / "child-plain"
    directory.mkdir()
    (directory / "origin.json").write_text('{"origin": "subagent", "parent": "p"}', "utf-8")
    reopened = _session(directory, teams)
    assert reopened._detached_team == ""
    assert resolve_launch_target("team:synthalpha", reopened).is_team_launch
    await reopened.dispose()


@pytest.mark.asyncio
async def test_a_child_whose_restriction_cannot_be_recorded_does_not_start(
    tmp_path, teams, monkeypatch
):
    """S1: the marker write is best-effort; the restriction is not."""
    parent = make_detached(tmp_path, teams)
    monkeypatch.setattr(subagent_mod, "mark_session_origin", lambda *a, **k: None)
    target = resolve_launch_target("task", parent)
    text, profile = _effective_prompt("go", "task", parent, target)
    with pytest.raises(TeamLaunchError, match="could not record"):
        await subagent_mod._build_child_session(
            label="c",
            prompt=text,
            parent_session=parent,
            model_spec=None,
            job_id="job-c",
            agent="task",
            profile=profile,
            target=target,
        )
    await parent.dispose()


@pytest.mark.asyncio
async def test_a_legacy_child_record_resumes_teamless_with_the_generic_notice(tmp_path, teams):
    """S2: a record with no birth-team metadata (pre-BEN-7: depth 0) still
    replays whatever brief it was born with, so it gets the generic notice and
    the teamless marker, and nothing is inferred or granted from the gap."""
    stream = Recording()
    parent = make_detached(tmp_path, teams, stream)
    alpha = teams.get_team_by_name("synthalpha")
    assert alpha is not None
    receipt, new_id, _, request = await _hub_resume(
        parent, tmp_path, stream, birth=None, birth_row=alpha.member_preamble("coder")
    )
    assert "teamless (without its former team's brief" in receipt
    system = "\n\n".join(request.system_blocks)
    assert "[team:" not in system and BRIEF not in system and "Teammates:" not in system
    rows = _user_rows(request)
    assert sum(row.count("[team notice:") for row in rows) == 1
    assert rows[-1].startswith(
        "[team notice: you now run without your former team's brief. "
        "Team synthalpha is not attached on your parent"
    )
    record = parent.subagent_comms._records[new_id]
    assert record.teamless and record.teamless_from == ""
    # "Unknown" stays unknown: no team, lineage or depth was invented for it.
    assert (record.team_name, record.team_lineage, record.depth) == ("", (), 0)
    listing, children = await _hub_list(parent)
    assert "resumed teamless: runs without its former team's brief" in listing
    row = next(item for item in children if item["job_id"] == new_id)
    assert row["teamless"] is True and row["teamless_from"] == ""
    await parent.dispose()


@pytest.mark.asyncio
async def test_a_child_recorded_as_born_teamless_resumes_without_a_notice(tmp_path, teams):
    """S2 control: a record that SAYS it was born without a team has no brief to
    drop, so its resume carries no notice and is not marked teamless."""
    parent = make_detached(tmp_path, teams)
    carried = subagent_mod.CarriedLaunch(
        team_name="", team_lineage=(), depth=1, reports_to="", recorded=("", (), 1)
    )
    target = resolve_launch_target("coder", parent, carried=carried)
    assert target.team is None and not target.teamless and target.birth == ("", (), 1)
    text, _ = _effective_prompt("go", "coder", parent, target)
    assert "[team notice:" not in text
    await parent.dispose()


@pytest.mark.asyncio
async def test_a_teamless_resume_at_the_roster_cap_keeps_the_nested_birth_team(tmp_path, teams):
    """R1: with a full ledger the continuation's registration evicts its own
    predecessor before ``attach`` could fold the birth facts over. They are
    registered explicitly, so a nested child keeps (synthother, its lineage,
    depth 2) across the resume and a sidecar reload, in either order."""
    from local_operator.harness.comms import MAX_RECORDS

    stream = Recording()
    parent = make_detached(tmp_path, teams, stream)
    comms = parent.subagent_comms
    alpha, other = teams.get_team_by_name("synthalpha"), teams.get_team_by_name("synthother")
    assert alpha is not None and other is not None
    lineage = (str(alpha.id), str(other.id))
    comms.record_launch("job-lead", "lead", agent_role="team:synthother", team_name="synthother")
    comms._records["job-lead"].settled_at = 1.0
    comms._records["job-lead"].outcome = "completed"
    birth = {"team_name": "synthother", "team_lineage": lineage, "depth": 2}
    comms.record_launch("job-w", "worker", agent_role="coder", parent_job_id="job-lead", **birth)
    # Newer settled fillers: the never-settled predecessor is the eviction victim.
    for index in range(MAX_RECORDS - len(comms._records)):
        comms.record_launch(f"job-fill-{index}", f"fill {index}", agent_role="coder")
        comms._records[f"job-fill-{index}"].settled_at = 100.0 + index
        comms._records[f"job-fill-{index}"].outcome = "completed"
    assert len(comms._records) == MAX_RECORDS

    _, new_id, child_dir, request = await _hub_resume(
        parent, tmp_path, stream, job_id="job-w", birth=birth
    )
    assert "job-w" not in comms._records  # the cap path really evicted it
    assert "SENTINEL-OTHER-BRIEF" not in "\n\n".join(request.system_blocks)
    record = comms._records[new_id]
    assert (record.team_name, record.team_lineage, record.depth) == ("synthother", lineage, 2)
    assert record.teamless and record.teamless_from == "synthother"
    restored = SubagentComms(parent)
    restored.restore(comms.snapshot())
    again = restored._records[new_id]
    assert (again.team_name, again.team_lineage, again.depth) == ("synthother", lineage, 2)
    carried = restored._carried_launch(again)
    assert (carried.team_name, carried.team_lineage, carried.depth) == ("synthother", lineage, 2)

    # The eager-factory order: attach first, then the registration.
    again.child = None
    again.outcome = "completed"
    target = resolve_launch_target("coder", parent, carried=restored._carried_launch(again))
    assert target.birth is not None and target.birth == ("synthother", lineage, 2)
    restored.attach("job-eager", FakeChild(), child_dir)  # type: ignore[arg-type]
    restored.record_launch(
        "job-eager",
        "worker",
        agent_role="coder",
        team_name=target.birth[0],
        team_lineage=target.birth[1],
        depth=target.birth[2],
        teamless=True,
        teamless_from=target.teamless_from,
    )
    eager = restored._records["job-eager"]
    assert (eager.team_name, eager.team_lineage, eager.depth) == ("synthother", lineage, 2)
    await parent.dispose()


MALFORMED = "synth\nalpha\x07<!-- x -->" + "y" * 200


@pytest.mark.asyncio
async def test_a_malformed_team_label_gets_generic_copy(tmp_path, teams):
    """R2: the unresolved attachment label and a recorded birth team are not
    validated names; the new copy renders them only within the bound the
    restore notice uses, and generically otherwise."""
    stream = Recording()
    parent = make_detached(tmp_path, teams, stream, team=MALFORMED)
    tool = build_task_tool(parent._build_tool_context())
    assert tool is not None
    refusal = _text(
        await tool.execute(
            "t1",
            {"agent": "team:synthother", "prompt": "go", "label": "lead"},
            None,
            None,
            parent._build_tool_context(),
        )
    )
    assert PAUSED in refusal and "this session's team isn't attached here" in refusal
    receipt, new_id, _, request = await _hub_resume(
        parent,
        tmp_path,
        stream,
        birth={"team_name": "bad\nteam\x1b[2J", "team_lineage": (), "depth": 1},
    )
    notice = _user_rows(request)[-1]
    assert notice.startswith(
        "[team notice: you now run without your former team's brief. "
        "Your parent's team is not attached on your parent"
    )
    listing, _ = await _hub_list(parent)
    for text in (refusal, notice.split("]\n\n", 1)[0], receipt, listing):
        for fragment in ("synth\nalpha", "\x07", "<!--", "y" * 100, "bad\nteam", "\x1b"):
            assert fragment not in text
    assert "teamless (without its former team's brief" in receipt
    assert "resumed teamless: runs without its former team's brief" in listing
    led = subagent_mod.teamless_resume_refused_message(MALFORMED, "team:x\ny")
    assert "\n" not in led and "\x07" not in led and led.startswith("This child led a team")
    await parent.dispose()


@pytest.mark.asyncio
async def test_an_ordinary_hub_list_row_carries_no_teamless_keys(tmp_path, teams):
    """R3: only a teamless resume's row gains detail keys."""
    parent = make_attached(tmp_path, teams)
    _finished_child(parent.subagent_comms, tmp_path, "job-c", team_name="synthorg")
    _, children = await _hub_list(parent)
    assert children and all(
        "teamless" not in row and "teamless_from" not in row for row in children
    )
    await parent.dispose()
