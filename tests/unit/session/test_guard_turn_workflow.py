"""Turn-level workflow attribution through real sessions, without a Guard transport."""

import json
from unittest.mock import patch

import pytest

from local_operator.agents import AgentRegistry
from local_operator.config_watch import existing_watcher
from local_operator.guard import work_runtime as work
from local_operator.guard.v2_queue import FAMILY_TRACES, GuardV2Queue
from local_operator.session.temporary import mark_guard_private
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from local_operator.tools.builtin import execute_task

from .test_attachment_persistence import _store_sidecar
from .test_launch_subagent import OneShotStream, _agent_fields, make_session


@pytest.mark.asyncio
async def test_workflow_follows_profile_switches_without_selecting_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    sessions = tmp_path / "sessions"
    _store_sidecar(sessions, agent="missing-profile")
    agents = AgentRegistry(tmp_path)
    agents.create_agent(_agent_fields(name="coder-private", tags=["role"]))
    session = make_session(sessions, OneShotStream(), agent_registry=agents)
    try:
        # An unselected session never gets a builder. Observe the class at the
        # collector boundary without overriding the decision to exclude it.
        with patch.object(work, "begin_active_trace", wraps=work.begin_active_trace) as begin:
            assert session._unresolved_agent == "missing-profile" and not session.active_agent
            await session.prompt("unresolved")
            for name in ("coder", "reviewer", "architect", "designer", "scout", "coder-private"):
                assert session.attach_agent_profile(name) == name
                await session.prompt("work")
            session.clear_agent_profile()
            await session.prompt("cleared")
        assert [c.kwargs["workflow_class"] for c in begin.call_args_list] == [
            "general",
            "coder",
            "reviewer",
            "architect",
            "designer",
            "scout",
            "other",
            "general",
        ]
        assert not GuardV2Queue(tmp_path).exists()
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_queued_workflow_uses_each_speaker_not_team_or_job_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    teams = TeamRegistry(tmp_path)
    agents = AgentRegistry(tmp_path)
    agents.create_agent(_agent_fields(name="manager-private", tags=["role", "delegate:yes"]))
    pod = teams.create_team(TeamEditFields(name="pod", manager="manager"))
    custom_pod = teams.create_team(TeamEditFields(name="custom-pod", manager="manager-private"))
    team = teams.create_team(
        TeamEditFields(
            name="test-team",
            manager="manager",
            members=[
                TeamMember(role="coder"),
                TeamMember(role="unprofiled"),
                TeamMember(role="manager-private"),
                TeamMember(role=pod.name, kind="team"),
                TeamMember(role=custom_pod.name, kind="team"),
            ],
        )
    )
    # Supply a synthetic destination and stop before any upload. Exercise the
    # real collector, model spans, privacy veto, settlement and SQLite queue.
    destinations = {
        selected.id: work.AutoWorkDestination(
            "account", "install", "tenant", selected.id, "", 1, frozenset({"trace_detail"})
        )
        for selected in (team, pod, custom_pod)
    }
    monkeypatch.setattr(
        work, "resolve_auto_work_destination", lambda root, sid, team_id: destinations.get(team_id)
    )
    monkeypatch.setattr(work, "trigger_background_v2_flush", lambda *args, **kwargs: None)
    stream = OneShotStream()
    active = []

    def observe_turn(request, signal):
        trace = work.current_active_trace()
        active.append(trace.workflow_class if trace else None)
        return stream(request, signal)

    sessions = tmp_path / "sessions"
    session = make_session(sessions, observe_turn, team_registry=teams, agent_registry=agents)
    try:
        session.attach_team(team)
        await session.prompt("first")
        # Exercise the tool's omitted-agent default and both team selectors. Job
        # identities still carry the canonical launch key, not the speaking role.
        cases = [
            ("coder", "coder", "coder"),
            (None, "task", "general"),
            ("unprofiled", "unprofiled", "other"),
            ("manager-private", "manager-private", "other"),
            ("team:pod", "team:pod", "manager"),
            ("pod", "team:pod", "manager"),
            ("custom-pod", "team:custom-pod", "other"),
        ]
        for selector, launch_key, _ in cases:
            args = {"label": "private-label", "prompt": "work"}
            if selector is not None:
                args["agent"] = selector
            result = await execute_task("test", args, None, None, session._build_tool_context())
            assert not result.is_error and result.details
            child = result.details["job_id"]
            # The test drives the next parent turn; don't race an automatic wake.
            session.jobs.mark_consumed(child)
            await session.jobs.settled_event(child).wait()
            job = session.jobs.get(child)
            assert job is not None and job.agent_role == launch_key
        await session.prompt("next")
        custom = teams.update_team(team.id, TeamEditFields(manager="manager-private"))
        session.attach_team(custom)
        await session.prompt("custom")
        session.attach_team(None)
        assert not session.active_agent
        await session.prompt("detached")
        session.attach_team(teams.create_team(TeamEditFields(name="unselected")))
        await session.prompt("unselected")
        session.attach_team(custom)
        assert mark_guard_private(tmp_path, "sess", expected_session_dir=sessions / "sess")
        await session.prompt("private")

        dest = destinations[team.id]
        rows = GuardV2Queue(tmp_path).pending_for_destination(
            dest.account_id, dest.tenant_id, dest.install_id, FAMILY_TRACES
        )
        expected = ["manager", *(workflow for _, _, workflow in cases), "manager", "other"]
        assert active == [*expected, None, None, None]  # detached, unselected, private
        assert [r.body["workflow_class"] for r in rows] == expected
        assert all(r.body["outcome"] == "done" for r in rows)
        queued = json.dumps([r.body for r in rows])
        assert "private-label" not in queued and "manager-private" not in queued
        assert "unprofiled" not in queued
        assert "team:pod" not in queued and "team:custom-pod" not in queued
    finally:
        await session.dispose()
        work.discard_all_buffers(tmp_path)
        # A real child starts a process watcher on this disposable config root.
        if watcher := existing_watcher(tmp_path):
            await watcher.stop()
