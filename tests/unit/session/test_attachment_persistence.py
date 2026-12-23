"""An attached ``/team``, ``/agent`` and ``/goal`` have to survive a resume.

The team and agent briefs ride the VOLATILE TAIL of the system prompt, and the
holder that tail is built from (``GoalState``) is constructed EMPTY by
``session_factory`` on every session. Nothing in the transcript reproduced it,
so a ``--resume`` did not merely blank the status band's team segment: it
dropped the persona from the model's instructions entirely, and the
conversation carried on as an ordinary session while the band honestly reported
nothing attached.

The fix journals the attachment to a sidecar beside the transcript and
re-resolves it at construction. Four properties are load-bearing and each has a
test below:

* **The BRIEF comes back, not just the name.** A band segment that names a team
  whose instructions are not in the prompt is the same bug wearing a label, so
  the round-trip test asserts on the tail's content.
* **Names are re-resolved, never replayed.** The stored value is a NAME; a team
  edited between sessions must resume with its CURRENT briefs.
* **A stale name degrades, and says so.** A team the operator deleted must not
  make the conversation unopenable, must not leave the band naming it, and must
  not be silent.
* **A restore does not overwrite the sidecar.** It is a read of state already on
  disk, and a partial restore that wrote back would erase the half it could not
  resolve.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.harness.types import Message, StreamEndEvent, StreamTextDelta
from local_operator.i18n.keys import session_attachment as attachment_keys
from local_operator.i18n.messages import render_resolved
from local_operator.resume import (
    ATTACHMENT_SIDECAR_NAME,
    read_session_attachment,
    write_session_attachment,
)
from local_operator.session.goal import GoalState
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript, TranscriptEntry
from local_operator.teams import Team, TeamRegistry

from .test_session import MODEL, ScriptedStream


def _role_fields(**overrides: Any) -> AgentEditFields:
    """``AgentEditFields`` spelled out in full (it validates in strict mode)."""
    base: dict[str, Any] = dict(
        name=None,
        description=None,
        tags=None,
        categories=None,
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
    base.update(overrides)
    return AgentEditFields(**base)


def _team(name: str, *, instructions: str = "Ship reviewed work.") -> Team:
    return Team(
        id=f"t-{name}",
        name=name,
        created_date=datetime.now(timezone.utc),
        manager="manager",
        instructions=instructions,
        project="local-operator",
    )


@pytest.fixture
def registries(tmp_path: Path) -> tuple[AgentRegistry, TeamRegistry]:
    agents = AgentRegistry(tmp_path)
    agents.create_agent(_role_fields(name="auditor", description="Audits", tags=["role"]))
    teams = TeamRegistry(tmp_path)
    teams.save_team(_team("lopdev"))
    return agents, teams


def _session(
    tmp_path: Path,
    registries: tuple[AgentRegistry, TeamRegistry],
    *,
    directory: Path | None = None,
    stream: ScriptedStream | None = None,
) -> Session:
    """A session over ``tmp_path/sess`` — reopening one RESUMES it, which is
    exactly the shape both ``--resume <id>`` and the ``/resume`` picker build."""
    agents, teams = registries
    return Session(
        model=MODEL,
        stream_fn=stream if stream is not None else ScriptedStream([[]]),
        tools=[],
        transcript=Transcript(directory or tmp_path / "sess"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: [],
        agent_registry=agents,
        team_registry=teams,
    )


def _sidecar(tmp_path: Path) -> dict[str, Any]:
    raw = (tmp_path / "sess" / ATTACHMENT_SIDECAR_NAME).read_text(encoding="utf-8")
    return json.loads(raw)


def _store_sidecar(tmp_path: Path, *, team: str = "", agent: str = "", goal: str = "") -> None:
    """Write the sidecar DIRECTLY, the way a build that predates the team rule did.

    Issue #2014 made ``/team`` + ``/agent`` unreachable through the mutators (a
    team owns the agent slot), so a fixture that needs a STORED PAIR — the
    legacy shape this file has to keep reading, and the widest miss notice —
    writes the file instead of reaching for the two attaches that would now
    raise. This is not a workaround around the rule: the pair on disk is exactly
    what an older build left behind, which is the input the restore must define
    behaviour for.
    """
    (tmp_path / "sess").mkdir(parents=True, exist_ok=True)
    write_session_attachment(tmp_path / "sess", team=team, agent=agent, goal=goal)


class TestTheRoundTrip:
    def test_an_attached_team_comes_back_with_its_manager_as_the_speaker(
        self, tmp_path, registries
    ):
        """THE bug: a resumed session opened with the persona gone.

        A team is the ONE persona a session carries now (issue #2014): attaching
        it claims the agent slot for its manager, so what a resume has to bring
        back is the team, its brief, and that claim — not a team/agent pair that
        was never a state this session could hold.
        """
        _, teams = registries
        first = _session(tmp_path, registries)
        first.attach_team(teams.get_team_by_name("lopdev"))
        first.set_goal("keep the band honest")

        resumed = _session(tmp_path, registries)
        assert resumed.active_team_name == "lopdev"
        assert resumed.active_agent == "manager"
        assert resumed.goal == "keep the band honest"

    def test_the_team_brief_is_back_in_the_prompt_tail(self, tmp_path, registries):
        """The NAME alone would be a display fix. What the model is told is the
        thing that was actually lost, so the brief itself has to be asserted."""
        _, teams = registries
        first = _session(tmp_path, registries)
        first.attach_team(teams.get_team_by_name("lopdev"))

        resumed = _session(tmp_path, registries)
        assert "Ship reviewed work." in resumed._goal_state.team_brief

    @pytest.mark.parametrize("manager", ["packaged", "installed", "custom team"])
    @pytest.mark.parametrize("has_ask", [True, False], ids=["ask", "no-ask"])
    def test_resolved_manager_prompt_surfaces_only_new_operator_decisions(
        self, tmp_path, registries, manager, has_ask, monkeypatch
    ):
        """Exercise attached/resumed instructions and the advertised ask schema together."""
        from local_operator.agent_profiles import install_seed
        from local_operator.asks import policy
        from local_operator.harness.types import AgentTool, ToolContext
        from local_operator.prompts_api import build_system_blocks
        from local_operator.providers.clients import _tools_to_openai_responses
        from local_operator.tools.builtin import build_ask_tool

        monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)

        agents, teams = registries
        first = _session(tmp_path, registries)
        if manager == "custom team":
            custom = agents.get_agent_by_name("auditor")
            assert custom is not None
            agents.set_agent_system_prompt(custom.id, "Audit the planned work.")
            team = _team("approval-check").model_copy(update={"manager": "auditor"})
            teams.save_team(team)
            first.attach_team(teams.get_team_by_name("approval-check"))
        else:
            if manager == "installed":
                assert install_seed("manager", registry=agents, scope="global") is not None
            first.attach_agent_profile("manager")

        resumed = _session(tmp_path, registries)
        assert resumed.active_agent == ("auditor" if manager == "custom team" else "manager")

        async def unused(*args, **kwargs):
            raise AssertionError("prompt construction must not execute a tool")

        tools = [
            AgentTool(name=name, description=name, execute=unused) for name in ("todo", "wake")
        ]
        if has_ask:
            ask = build_ask_tool(
                ToolContext(cwd=str(tmp_path), session_id="manager", ask_user=unused)
            )
            assert ask is not None
            tools.append(ask)
        prompt = " ".join(
            "\n".join(
                build_system_blocks(
                    tools,
                    "",
                    "",
                    "2026-11-29",
                    team_brief=resumed._goal_state.team_brief,
                    agent_brief=resumed.agent_brief,
                    interactive=has_ask,
                    host_has_browser=False,
                    host_has_console=False,
                )
            ).split()
        )
        if manager == "custom team":
            assert "Audit the planned work." in prompt
            assert "Ship reviewed work." in prompt
        else:
            assert "You coordinate and report. You do not implement." in prompt

        obsolete = (
            'Every end-of-turn status carries an "Operator-gated" section',
            "open operator gates always count",
            "must be named in your closing",
            "one per gate, cite after",
            'Say "nothing needs you"',
            "end the turn saying what is queued",
        )
        wire_tools = {
            tool["name"]: tool["description"] for tool in _tools_to_openai_responses(tools)
        }
        ask_description = wire_tools.get("ask", "")
        assert not [rule for rule in obsolete if rule in prompt or rule in ask_description]
        for rule in (
            "has not been raised with the operator (a child-only report does not count)",
            "Do not repeat an unchanged decision already raised with the operator",
            "do not imply no decision is needed while one is still open",
            "On a wake, re-check the gate; a wake never replaces the first ask",
            "Do not remind the operator about settled decisions",
            "external waits still record who to chase and when/how",
            "deliberate holds still record why work was not started",
            "Never proceed past required approval",
        ):
            assert rule in prompt
        if has_ask:
            assert "use `ask` once, now; a wake is no substitute" in prompt
            assert "end the turn without repeating the visible ask" in prompt
            assert "end the turn without repeating the ask" in ask_description
            assert "a receipt is never consent" in prompt
            assert "settle every ask the user's messages answered" in prompt
        else:
            assert "ask" not in wire_tools
            assert "state it in your first closing on that gate" in prompt
            assert "No `ask` tool in this session" in prompt

    def test_the_active_team_object_is_restored_not_just_its_name(self, tmp_path, registries):
        """``active_team`` is what every ``task`` child inherits its briefs
        from, so a restore that set only the band segment would leave a resumed
        manager delegating without the roster."""
        _, teams = registries
        first = _session(tmp_path, registries)
        first.attach_team(teams.get_team_by_name("lopdev"))

        resumed = _session(tmp_path, registries)
        assert resumed.active_team is not None
        assert resumed.active_team.name == "lopdev"

    def test_a_detach_survives_the_resume_too(self, tmp_path, registries):
        """A sidecar left naming a profile the user just dropped would silently
        re-attach it on the next resume."""
        first = _session(tmp_path, registries)
        first.attach_agent_profile("auditor")
        first.clear_agent_profile()

        resumed = _session(tmp_path, registries)
        assert resumed.active_agent == ""
        assert resumed._goal_state.agent_brief == ""

    def test_a_session_that_attached_nothing_writes_no_attachment(self, tmp_path, registries):
        """An unused feature must not litter every session directory."""
        _session(tmp_path, registries)
        assert not (tmp_path / "sess" / ATTACHMENT_SIDECAR_NAME).exists()


class TestNamesNotBriefs:
    def test_a_name_with_repeated_spaces_round_trips(self, tmp_path, registries):
        """R2: the stored value is a LOOKUP KEY, so it must not be normalised.

        Agent-profile names are free-form and ``AgentRegistry.create_agent``
        does not collapse whitespace, but every resolver matches with ``strip``
        only. Collapsing on write meant a profile named ``"Deep  Auditor"``
        attached live, was written as ``"Deep Auditor"``, then failed to resolve
        on resume and told the user it had been renamed or deleted. Team names
        cannot hit this (``_NAME_RE`` forbids spaces), so this is agent-only.
        """
        agents, teams = registries
        agents.create_agent(
            _role_fields(name="Deep  Auditor", description="Audits deeply", tags=["role"])
        )
        first = _session(tmp_path, registries)
        assert first.attach_agent_profile("Deep  Auditor") == "Deep  Auditor"
        assert _sidecar(tmp_path)["agent"] == "Deep  Auditor"

        resumed = _session(tmp_path, registries)
        assert resumed.active_agent == "Deep  Auditor"
        assert resumed.attachment_restore_notice == ""

    def test_surrounding_whitespace_is_still_stripped(self, tmp_path, registries):
        """Strip yes, collapse no: a stored key with stray edge whitespace would
        not match either, and stripping is what the resolvers themselves do."""
        from local_operator.resume import (
            read_session_attachment,
            write_session_attachment,
        )

        write_session_attachment(tmp_path, team="  lopdev ", agent=" a  b ", goal="  g ")
        stored = read_session_attachment(tmp_path)
        assert stored is not None
        assert (stored.team, stored.agent, stored.goal) == ("lopdev", "a  b", "g")

    def test_only_names_are_stored(self, tmp_path, registries):
        """Briefs are large and go stale; the sidecar holds names.

        A team's stored agent slot is the MANAGER it claimed (issue #2014), not
        a second profile: the slot is the team's, so the name on disk is the
        identity the team put there. The brief itself never reaches the file —
        only the two names and the goal.
        """
        _, teams = registries
        session = _session(tmp_path, registries)
        session.attach_team(teams.get_team_by_name("lopdev"))

        payload = _sidecar(tmp_path)
        assert payload == {"team": "lopdev", "agent": "manager", "goal": ""}
        assert "Ship reviewed work." not in json.dumps(payload)

    def test_an_agent_only_session_stores_its_profile_name(self, tmp_path, registries):
        """The other half of the same contract, and the shape a session keeps
        when no team is attached: the display name, nothing else."""
        session = _session(tmp_path, registries)
        session.attach_agent_profile("auditor")

        assert _sidecar(tmp_path) == {"team": "", "agent": "auditor", "goal": ""}

    def test_an_edited_team_resumes_with_its_current_briefs(self, tmp_path, registries):
        """Why re-resolving by NAME is the deliberate choice: the operator edits
        a team between sessions, and a stored brief would resume them onto
        instructions that no longer exist anywhere."""
        _, teams = registries
        first = _session(tmp_path, registries)
        first.attach_team(teams.get_team_by_name("lopdev"))

        edited = teams.get_team_by_name("lopdev")
        assert edited is not None
        edited.instructions = "Ship reviewed work, and always capture frames."
        teams.save_team(edited)

        resumed = _session(tmp_path, registries)
        assert "always capture frames" in resumed._goal_state.team_brief


class TestTheStaleName:
    def test_a_deleted_team_degrades_to_unattached_and_reports_it(self, tmp_path, registries):
        """Renamed or deleted: the resume must open, the band must not name it,
        and the user must be told once."""
        _, teams = registries
        first = _session(tmp_path, registries)
        first.attach_team(teams.get_team_by_name("lopdev"))

        # The registry the resumed session sees no longer has the team.
        empty_teams = TeamRegistry(tmp_path / "elsewhere")
        agents, _ = registries
        resumed = Session(
            model=MODEL,
            stream_fn=ScriptedStream([[]]),
            tools=[],
            transcript=Transcript(tmp_path / "sess"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: [],
            agent_registry=agents,
            team_registry=empty_teams,
        )
        assert resumed.active_team_name == ""
        assert resumed._goal_state.team_brief == ""
        assert "lopdev" in resumed.attachment_restore_notice
        # A completed lookup establishes absence here, not deletion or drift.
        assert resumed.attachment_restore_notice == (
            "Team lopdev isn’t available here yet — wait for definitions to sync, then try again."
        )

    def test_a_deleted_agent_degrades_the_same_way(self, tmp_path, registries):
        first = _session(tmp_path, registries)
        first.attach_agent_profile("auditor")

        teams = registries[1]
        resumed = Session(
            model=MODEL,
            stream_fn=ScriptedStream([[]]),
            tools=[],
            transcript=Transcript(tmp_path / "sess"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: [],
            agent_registry=AgentRegistry(tmp_path / "elsewhere"),
            team_registry=teams,
        )
        assert resumed.active_agent == ""
        assert "auditor" in resumed.attachment_restore_notice

    def test_a_successful_restore_reports_nothing(self, tmp_path, registries):
        """The notice is for a real miss; a clean resume must stay quiet."""
        _, teams = registries
        first = _session(tmp_path, registries)
        first.attach_team(teams.get_team_by_name("lopdev"))

        resumed = _session(tmp_path, registries)
        assert resumed.attachment_restore_notice == ""

    @pytest.mark.parametrize("locale", ["en", "fr", "ur"])
    def test_the_cause_is_only_claimed_when_it_has_been_established(
        self, tmp_path, registries, locale, monkeypatch
    ):
        """An inconclusive lookup must use the neutral notice in the resolved locale."""
        from local_operator.i18n import catalogues

        _, teams = registries
        agents, _ = registries
        first = _session(tmp_path, registries)
        first.attach_team(teams.get_team_by_name("lopdev"))

        def resumed_with(team_registry: Any) -> Session:
            return Session(
                model=MODEL,
                stream_fn=ScriptedStream([[]]),
                tools=[],
                transcript=Transcript(tmp_path / "sess"),
                cwd=str(tmp_path),
                system_blocks_provider=lambda: [],
                agent_registry=agents,
                team_registry=team_registry,
            )

        class Raises:
            def get_team_by_name(self, name: str, *, require_loaded=False) -> Any:
                raise RuntimeError("registry down")

        english = (
            "This session’s team isn’t active here because its attachment couldn’t be verified. "
            "Only the operator can re-attach it with /team."
        )
        expected = english
        if locale != "en":
            expected = catalogues.load_catalogue(locale, "session.attachment")[
                "session.attachment.team_restore_unverified"
            ]
            assert expected != english
        monkeypatch.setattr("local_operator.i18n.resolve.resolve_language", lambda: locale)
        for registry in (None, Raises()):
            session = resumed_with(registry)
            assert session.active_team is None
            assert session._unresolved_team_restore_copy is None
            assert session.attachment_restore_notice == expected
            assert "registry down" not in session.attachment_restore_notice

    def test_name_only_legacy_pair_gets_one_safe_notice(self, tmp_path):
        """Only the held team is reported; the unbound profile grants nothing."""
        # The legacy pair is not an authority record for either of its slots.
        _store_sidecar(tmp_path, team="lopdev", agent="auditor")

        resumed = Session(
            model=MODEL,
            stream_fn=ScriptedStream([[]]),
            tools=[],
            transcript=Transcript(tmp_path / "sess"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: [],
            agent_registry=AgentRegistry(tmp_path / "elsewhere"),
            team_registry=TeamRegistry(tmp_path / "elsewhere"),
        )
        assert resumed.attachment_restore_notice == render_resolved(
            attachment_keys.team_authority_missing(team="lopdev")
        )
        assert resumed.active_agent == ""

    def test_a_partial_restore_does_not_erase_the_name_it_could_not_resolve(
        self, tmp_path, registries
    ):
        """A restore is a READ. Writing back through the mutators it calls would
        persist ``team=""`` for a team that was only momentarily unresolvable
        (registry not wired on this host, a team directory not yet synced),
        turning a recoverable miss into permanent data loss."""
        agents, _ = registries
        # A stored pair whose TEAM is the half that cannot resolve. The agent
        # half resolves, and that is the point: a restore that wrote back
        # through ``attach_agent_profile`` would journal the empty team slot.
        _session(tmp_path, registries).attach_team(registries[1].get_team_by_name("lopdev"))
        _store_sidecar(tmp_path, team="lopdev", agent="auditor")
        Session(
            model=MODEL,
            stream_fn=ScriptedStream([[]]),
            tools=[],
            transcript=Transcript(tmp_path / "sess"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: [],
            agent_registry=agents,
            team_registry=TeamRegistry(tmp_path / "elsewhere"),
        )
        # The team name is still on disk, so a session opened once the registry
        # is available again resumes it.
        assert _sidecar(tmp_path)["team"] == "lopdev"
        recovered = _session(tmp_path, registries)
        assert recovered.active_team_name == "lopdev"

    def test_an_unresolved_name_survives_later_use_of_the_session(self, tmp_path, registries):
        """R1: the recovery must outlive the restore, not just the restore call.

        Suppressing the write DURING the restore only protected the stored name
        until the resumed session was used at all: ``active_team`` is ``None``
        for the half that missed, so the next ordinary mutation journalled that
        emptiness over the surviving name. A plain ``/goal`` was enough, and the
        team was then gone for good even once the registry came back — the exact
        scenario the suppression was written for, one command later. The
        previous version of this test stopped before any mutation, which is why
        it passed.
        """
        _, teams = registries
        agents, _ = registries
        # The stored pair, because the R1 scenario is a session that was carrying
        # one when the team registry went away mid-life.
        _session(tmp_path, registries).attach_team(registries[1].get_team_by_name("lopdev"))
        _store_sidecar(tmp_path, team="lopdev", agent="auditor")

        # Transient miss: the team registry is not wired on this host yet.
        resumed = Session(
            model=MODEL,
            stream_fn=ScriptedStream([[]]),
            tools=[],
            transcript=Transcript(tmp_path / "sess"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: [],
            agent_registry=agents,
            team_registry=TeamRegistry(tmp_path / "elsewhere"),
        )
        assert resumed.active_team_name == ""

        # Ordinary use of the resumed session, of each kind that journals.
        resumed.set_goal("carry on working")
        resumed.attach_agent_profile("auditor")
        assert _sidecar(tmp_path)["team"] == "lopdev"

        # And the recovery still works once the registry is back.
        recovered = _session(tmp_path, registries)
        assert recovered.active_team_name == "lopdev"
        assert recovered.goal == "carry on working"

    def test_attaching_another_team_retires_the_carried_name(self, tmp_path, registries):
        """The carried name is a recovery hint, not a permanent shadow.

        A user who resumes into a miss and then attaches something else has
        answered the question, so the old name must not survive to re-attach
        itself at the next resume.
        """
        _, teams = registries
        agents, _ = registries
        teams.save_team(_team("other", instructions="Different work."))
        first = _session(tmp_path, registries)
        first.attach_team(teams.get_team_by_name("lopdev"))

        resumed = Session(
            model=MODEL,
            stream_fn=ScriptedStream([[]]),
            tools=[],
            transcript=Transcript(tmp_path / "sess"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: [],
            agent_registry=agents,
            team_registry=TeamRegistry(tmp_path / "elsewhere"),
        )
        assert resumed.active_team_name == ""
        # The user picks a different team; the registry is reachable again.
        resumed.team_registry = teams
        resumed.attach_team(teams.get_team_by_name("other"))
        assert _sidecar(tmp_path)["team"] == "other"

    def test_an_explicit_detach_retires_the_carried_agent_name(self, tmp_path, registries):
        """``/agent clear`` after a miss must actually clear."""
        agents, _ = registries
        first = _session(tmp_path, registries)
        first.attach_agent_profile("auditor")

        resumed = Session(
            model=MODEL,
            stream_fn=ScriptedStream([[]]),
            tools=[],
            transcript=Transcript(tmp_path / "sess"),
            cwd=str(tmp_path),
            system_blocks_provider=lambda: [],
            agent_registry=AgentRegistry(tmp_path / "elsewhere"),
            team_registry=registries[1],
        )
        assert resumed.active_agent == ""
        resumed.clear_agent_profile()
        assert _sidecar(tmp_path)["agent"] == ""


class TestTheSidecarIsRobust:
    def test_a_corrupt_sidecar_does_not_break_the_resume(self, tmp_path, registries):
        """Losing an attachment is a notice; losing the conversation is not
        survivable. A file cut inside a multi-byte character decodes with
        ``errors="replace"`` rather than raising past an ``except OSError``."""
        session_dir = tmp_path / "sess"
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / ATTACHMENT_SIDECAR_NAME).write_bytes(b'{"team": "lop\xff\xfe')

        resumed = _session(tmp_path, registries)
        assert resumed.active_team_name == ""
        assert read_session_attachment(session_dir) is None

    def test_a_missing_sidecar_reads_as_nothing_attached(self, tmp_path):
        assert read_session_attachment(tmp_path / "nope") is None

    def test_writing_preserves_the_directory_mtime(self, tmp_path, registries):
        """Recency ranks the ``/resume`` picker by the transcript's mtime, but
        other readers look at the directory. Attaching a team is bookkeeping
        ABOUT a session, never activity IN it, so it must not reorder anything."""
        import os

        session = _session(tmp_path, registries)
        session_dir = tmp_path / "sess"
        os.utime(session_dir, (1_000_000, 1_000_000))

        session.set_goal("do not touch my mtime")
        assert session_dir.stat().st_mtime == 1_000_000


def _late_adoption_session(
    tmp_path: Path,
    registries: tuple[AgentRegistry, TeamRegistry],
) -> Session:
    """A session over ``tmp_path/sess`` constructed with NOTHING on disk yet.

    The warm-then-create ordering in miniature: construction runs while no
    sidecar exists (what the desktop's first-keystroke warm does), and the
    sidecar is written only afterwards (what ``create`` does on send). The
    provider reads the session's own ``GoalState`` at call time and renders
    through the REAL ``build_system_blocks``, so a tail asserted on it is the
    tail the model would receive.
    """
    agents, teams = registries
    goal_state = GoalState()

    def provider() -> list[str]:
        from local_operator.prompts_api import build_system_blocks

        return build_system_blocks(
            [],
            "<skills/>",
            "test environment",
            "2026-09-26",
            team_brief=goal_state.team_brief,
            agent_brief=goal_state.agent_brief,
        )

    setattr(provider, "append_only_state", True)
    return Session(
        model=MODEL,
        stream_fn=ScriptedStream([[StreamEndEvent(stop_reason="stop")]]),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        cwd=str(tmp_path),
        system_blocks_provider=provider,
        goal_state=goal_state,
        agent_registry=agents,
        team_registry=teams,
    )


def _system_prefix_snapshots(session: Session) -> list[TranscriptEntry]:
    """Every frozen ``system_prefix`` row on the session's own journal."""
    return [
        entry
        for entry in session._transcript.entries()
        if entry.payload.get("custom_type") == "system_prefix"
    ]


class TestLateAdoptionBeforeTheFirstTurn:
    """The desktop's warm-then-create ordering must still brief the first turn.

    Since the draft pre-engage pair (runtime #1607 / app #531) the new-chat
    flow is warm-then-create: the runtime — and so the Session — is constructed
    on the first keystroke, while ``attachment.json`` is written by ``create``
    only when the user sends. ``__init__`` was the sidecar's only reader, so the
    warm runtime read nothing and the first message ran bare on a session the
    user had launched with a team. The fix re-attempts the restore at the last
    safe moment — the top of the first ``_prepare_system_blocks``, before the
    first ``system_prefix`` snapshot is frozen — and these tests pin it, plus
    the guard that keeps it from ever firing on an answered conversation.
    """

    @pytest.mark.asyncio
    async def test_a_sidecar_written_after_construction_is_adopted_on_the_first_turn(
        self, tmp_path, registries
    ):
        """THE regression pin: warm construction + sidecar-on-send = briefed turn."""
        session = _late_adoption_session(tmp_path, registries)
        # The warm: constructed while NOTHING was on disk...
        assert not (tmp_path / "sess" / ATTACHMENT_SIDECAR_NAME).exists()
        # ...and the sidecar lands only now, the way ``create`` writes it.
        from local_operator.resume import bind_session_attachment

        assert bind_session_attachment(tmp_path / "sess", team="lopdev", agent="", root=tmp_path)

        await session.prompt("open the team")
        try:
            assert session.active_team_name == "lopdev"
            assert "Ship reviewed work." in session._goal_state.team_brief
            snapshots = _system_prefix_snapshots(session)
            assert len(snapshots) == 1, "the first turn froze more than one prefix"
            tail = snapshots[0].payload["details"]["blocks"][-1]
            # The brief itself reaches the FIRST snapshot's tail, and the
            # manager marker rides it the way ``manager_preamble`` stamps it.
            assert "<team>" in tail
            assert "[team: lopdev]" in tail
        finally:
            await session.dispose()

    @pytest.mark.asyncio
    async def test_an_agent_target_is_adopted_by_the_same_hook(self, tmp_path, registries):
        """The agent slot rides the same late sidecar and the same hook."""
        agents, _ = registries
        row = agents.get_agent_by_name("auditor")
        assert row is not None
        agents.set_agent_system_prompt(row.id, "Audit the work carefully.")
        session = _late_adoption_session(tmp_path, registries)
        write_session_attachment(tmp_path / "sess", team="", agent="auditor", goal="")

        await session.prompt("audit this")
        try:
            assert session.active_agent == "auditor"
            assert "[role: auditor]" in session._goal_state.agent_brief
            snapshots = _system_prefix_snapshots(session)
            assert len(snapshots) == 1
            tail = snapshots[0].payload["details"]["blocks"][-1]
            assert "<agent>" in tail
            assert "[role: auditor]" in tail
        finally:
            await session.dispose()

    @pytest.mark.asyncio
    async def test_an_answered_conversation_never_adopts_late(self, tmp_path, registries):
        """The guard: never retro-attach mid-life, however late the sidecar lands.

        The assistant row is written STRAIGHT to the journal — no turn runs
        first — so that the one-shot adoption attempt has NOT yet been consumed
        when the sidecar appears: what rejects the adoption here is the
        assistant-history guard itself, not the attempt having already run.
        """
        session = _late_adoption_session(tmp_path, registries)
        await session._transcript.append_message(Message.assistant("already answered"))
        write_session_attachment(tmp_path / "sess", team="lopdev", agent="", goal="")
        # The sidecar IS on disk and resolvable: the negative below is the
        # guard's doing, not a missing attachment.
        assert read_session_attachment(tmp_path / "sess") is not None

        await session.prompt("carry on")
        try:
            assert session.active_team_name == ""
            assert session._goal_state.team_brief == ""
        finally:
            await session.dispose()

    @pytest.mark.asyncio
    async def test_a_live_pre_turn_attach_is_not_reverted_by_a_stale_sidecar(
        self, tmp_path, registries, monkeypatch
    ):
        """F1 (review round 1): the attach the operator JUST made wins over a stale file.

        The sidecar write is best-effort (``write_session_attachment``
        swallows failures by contract), so a live ``/team`` / ``/agent`` /
        ``/goal`` made before the first turn can sit beside a file still
        holding the PREVIOUS life's values. The late adoption must not revert
        those live slots.

        This is the CROSS-SLOT case (issue #2014): the stale file names a team
        AND an agent, the live session has an agent attached and no team, and
        the two slots are mutually exclusive now. "The live value wins" may not
        mean "adopt the stored team and let it claim the slot" — that would drop
        the profile this life just attached, the precise revert F1 forbids. The
        stored team is skipped with the rest of the stale half.
        """
        from local_operator import resume as resume_module

        agents, teams = registries
        # The stale sidecar's values RESOLVE, so a guard-less adoption would
        # actually re-attach them and clobber the live ones — the failure F1
        # names. A stale value that merely fails to resolve would not.
        teams.save_team(_team("architects"))
        agents.create_agent(_role_fields(name="scribe", description="Writes", tags=["role"]))
        session = _late_adoption_session(tmp_path, registries)

        # The previous life left its values on disk...
        resume_module.write_session_attachment(
            tmp_path / "sess", team="architects", agent="scribe", goal="the stale goal"
        )
        # ...and the live attach below runs with the journal write failing
        # SILENTLY (a no-op writer is the observable end state of the real
        # best-effort contract), so the file keeps those old values.
        monkeypatch.setattr(resume_module, "write_session_attachment", lambda *a, **k: None)
        session.attach_agent_profile("auditor")
        session.set_goal("the live goal")

        await session.prompt("first")
        try:
            # Per slot: the live value survives, and the stored team does not
            # engage at all — there is no pair to form, which is the rule.
            assert session.active_team_name == ""
            assert session.active_agent == "auditor"
            assert session.goal == "the live goal"
            # The stale values never engaged at all — no carries, no notice.
            assert session._unresolved_team == ""
            assert session._unresolved_agent == ""
            assert session.attachment_restore_notice == ""
        finally:
            await session.dispose()


@pytest.mark.parametrize("damage", ["missing", "unreadable", "manager-pins"])
def test_moved_team_reopen_refuses_unverified_authority(tmp_path, registries, damage):
    from shutil import copyfile

    from local_operator.network.move_team import (
        KEY,
        TeamIdentityRefused,
        check_arrival,
        source_offer,
    )
    from local_operator.session.placement import MeshStamp, write_stamp_into

    source = _session(tmp_path, registries)
    source.attach_team(registries[1].get_team_by_name("lopdev"))
    directory = tmp_path / "arrived"
    directory.mkdir()
    copyfile(tmp_path / "sess" / ATTACHMENT_SIDECAR_NAME, directory / ATTACHMENT_SIDECAR_NAME)
    offer = source_offer(tmp_path, tmp_path / "sess", supported=True)
    binding = check_arrival(tmp_path, directory, offer)
    assert binding is not None
    write_stamp_into(directory, MeshStamp(session_id="000000000000", origin={KEY: binding}))

    if damage == "missing":
        (directory / ATTACHMENT_SIDECAR_NAME).unlink()
        reason = "lopdev: attachment evidence is unavailable"
    elif damage == "unreadable":
        (directory / ATTACHMENT_SIDECAR_NAME).write_text("{", encoding="utf-8")
        reason = "lopdev: attachment evidence is unreadable"
    else:
        agents, _ = registries
        agents.create_agent(_role_fields(name="manager", tags=["role", "tools:edit"]))
        # A pin mismatch proves neither that the definition is missing nor that
        # it changed in a way this notice can diagnose.
        reason = render_resolved(attachment_keys.team_restore_unverified())

    with pytest.raises(TeamIdentityRefused) as refusal:
        _session(tmp_path, registries, directory=directory)
    assert str(refusal.value) == reason
    assert "tool pins" not in str(refusal.value)


def test_local_restore_does_not_reauthorize_manager_pins(tmp_path, registries):
    agents, teams = registries
    manager = agents.create_agent(_role_fields(name="lead", tags=["role", "tools:read"]))
    teams.save_team(_team("ceiling").model_copy(update={"manager": "lead"}))
    _session(tmp_path, registries).attach_team(teams.get_team_by_name("ceiling"))
    agents.update_agent(manager.id, _role_fields(tags=["role", "tools:read,edit"]))

    resumed = _session(tmp_path, registries)
    assert resumed.active_team is None
    assert "edit" not in resumed._deferral_pins
    assert resumed.attachment_restore_notice == render_resolved(
        attachment_keys.team_restore_unverified()
    )
    assert "tool pins" not in resumed.attachment_restore_notice


def _legacy_session_dir(tmp_path: Path, *, team: str = "lopdev", sid: str = "000000000001") -> Path:
    """A team session as a pre-binding build left it: no binding, no markers."""
    from local_operator.resume import TRANSCRIPT_NAME

    directory = tmp_path / "sessions" / sid
    directory.mkdir(parents=True)
    (directory / TRANSCRIPT_NAME).write_text(
        f'{{"id":"head-{sid}","role":"user","content":"hi"}}\n', encoding="utf-8"
    )
    write_session_attachment(directory, team=team, agent="", goal="keep")
    return directory


def _cold_team(tmp_path: Path, directory: Path) -> str:
    from types import SimpleNamespace

    from local_operator.session.attached import AttachedSession

    # The cold-preview path reads only these two attributes, so a namespace
    # stand-in exercises it without booting a session; cast keeps pyright
    # honest about the deliberately partial ``self``.
    return AttachedSession._cold_bound_team(
        cast(
            "AttachedSession",
            SimpleNamespace(_config_dir=tmp_path, _session_id=directory.name),
        )
    )


def _assert_refused(tmp_path, registries, directory: Path, *, team: str = "lopdev") -> None:
    from local_operator.network.move_team import LOCAL_BINDING_NAME

    before = (
        (directory / LOCAL_BINDING_NAME).read_bytes()
        if (directory / LOCAL_BINDING_NAME).exists()
        else None
    )
    assert _cold_team(tmp_path, directory) == ""
    reopened = _session(tmp_path, registries, directory=directory)
    assert reopened.active_team is None
    assert reopened.attachment_restore_notice == render_resolved(
        attachment_keys.team_authority_missing(team=team)
    )
    assert reopened.goal == "keep"
    after = (
        (directory / LOCAL_BINDING_NAME).read_bytes()
        if (directory / LOCAL_BINDING_NAME).exists()
        else None
    )
    assert after == before, "a refused restore must not record authority"


def test_legacy_local_team_session_is_grandfathered_on_first_load(tmp_path, registries):
    # The v0.112.10 regression: every pre-binding team session refused every send.
    from local_operator.network.move_team import (
        LOCAL_BINDING_NAME,
        was_authorized_locally,
    )

    directory = _legacy_session_dir(tmp_path)
    # Cold preview reports what the warm path will do, without writing.
    assert _cold_team(tmp_path, directory) == "lopdev"
    assert not (directory / LOCAL_BINDING_NAME).exists()

    first = _session(tmp_path, registries, directory=directory)
    assert first.active_team_name == "lopdev"
    assert first.attachment_restore_notice == ""
    assert was_authorized_locally(directory)

    # Second load takes the ordinary bound path against the stamped binding.
    second = _session(tmp_path, registries, directory=directory)
    assert second.active_team_name == "lopdev"
    assert _cold_team(tmp_path, directory) == "lopdev"


def test_legacy_local_session_whose_team_is_missing_stays_refused(tmp_path, registries):
    directory = _legacy_session_dir(tmp_path, team="ghost")
    _assert_refused(tmp_path, registries, directory, team="ghost")


def test_mesh_stamp_blocks_grandfathering(tmp_path, registries):
    # A readable stamp without team identity: the session moved here.
    from local_operator.session.placement import MeshStamp, write_stamp_into

    directory = _legacy_session_dir(tmp_path)
    write_stamp_into(directory, MeshStamp(session_id=directory.name, origin={}))
    _assert_refused(tmp_path, registries, directory)


def test_unreadable_mesh_stamp_still_refuses_construction(tmp_path, registries):
    from local_operator.network.move_team import LOCAL_BINDING_NAME, TeamIdentityRefused

    directory = _legacy_session_dir(tmp_path)
    (directory / "mesh.json").write_text("{", encoding="utf-8")
    assert _cold_team(tmp_path, directory) == ""
    with pytest.raises(TeamIdentityRefused):
        _session(tmp_path, registries, directory=directory)
    assert not (directory / LOCAL_BINDING_NAME).exists()


def test_fork_boundary_blocks_grandfathering_durably(tmp_path, registries):
    # The boundary is consumed on first construction; the refusal must outlive it.
    from local_operator.fork import FORK_BOUNDARY_NAME

    directory = _legacy_session_dir(tmp_path)
    (directory / FORK_BOUNDARY_NAME).write_text("{}", encoding="utf-8")
    assert _cold_team(tmp_path, directory) == ""
    first = _session(tmp_path, registries, directory=directory)
    assert first.active_team is None
    assert not (directory / FORK_BOUNDARY_NAME).exists()
    _assert_refused(tmp_path, registries, directory)


def test_reauthorize_binding_blocks_grandfathering(tmp_path, registries):
    from local_operator.network.move_team import require_replica_reauthorization

    directory = _legacy_session_dir(tmp_path)
    require_replica_reauthorization(directory)
    _assert_refused(tmp_path, registries, directory)


@pytest.mark.asyncio
@pytest.mark.parametrize("team", ["lopdev", "../private\nline", "clear"])
async def test_cold_unbound_team_refuses_with_vetted_copy(tmp_path, registries, team):
    import asyncio

    from local_operator.network.move_team import (
        LOCAL_BINDING_NAME,
        require_replica_reauthorization,
    )
    from local_operator.session.errors import AttachmentUnavailable
    from local_operator.session.runtime.serving import ServingSessionHandle

    directory = _legacy_session_dir(tmp_path, team=team)
    require_replica_reauthorization(directory)
    journal = directory / LOCAL_BINDING_NAME
    before = journal.read_bytes()
    stream = ScriptedStream([[]])
    resumed = _session(tmp_path, registries, directory=directory, stream=stream)
    handle = ServingSessionHandle(
        resumed, asyncio.get_running_loop(), cwd=str(tmp_path), config_dir=tmp_path
    )
    try:
        typed = render_resolved(attachment_keys.team_authority_missing(team="lopdev"))
        assert resumed.active_team is None
        assert resumed.attachment_restore_notice == (
            typed
            if team == "lopdev"
            else "This session’s team isn’t active here because its attachment "
            "couldn’t be verified. Only the operator can re-attach it with /team."
        )
        children = handle.subagent_counts()
        entries = resumed.transcript.entries()
        with pytest.raises(AttachmentUnavailable) as refusal:
            await handle.prompt("not admitted", owner_typed=True)
        assert refusal.value.code == "unresolved_attachment"
        assert str(refusal.value) == (typed if team == "lopdev" else str(AttachmentUnavailable()))
        assert not stream.requests
        assert resumed.transcript.entries() == entries
        assert handle.subagent_counts() == children
        assert journal.read_bytes() == before
    finally:
        await handle.dispose()


def test_held_replica_id_blocks_grandfathering(tmp_path, registries):
    from local_operator.network.sync import replica_dir

    directory = _legacy_session_dir(tmp_path)
    replica_dir(tmp_path, directory.name).mkdir(parents=True)
    _assert_refused(tmp_path, registries, directory)


def test_fresh_id_copy_of_a_held_replica_blocks_grandfathering(tmp_path, registries):
    # Pre-0.112.10 recovery copied a replica into a FRESH id; an interrupted run
    # could leave it unmarked. Its transcript head still matches the replica.
    from shutil import copyfile

    from local_operator.network.sync import replica_dir
    from local_operator.resume import TRANSCRIPT_NAME

    replica = replica_dir(tmp_path, "0000000000aa")
    replica.mkdir(parents=True)
    (replica / TRANSCRIPT_NAME).write_text(
        '\n{"id":"replica-head","role":"user","content":"hi"}\n{"id":"r2"}\n', encoding="utf-8"
    )
    directory = _legacy_session_dir(tmp_path, sid="0000000000bb")
    copyfile(replica / TRANSCRIPT_NAME, directory / TRANSCRIPT_NAME)
    _assert_refused(tmp_path, registries, directory)


def test_unreadable_replica_does_not_block_unrelated_legacy_session(tmp_path, registries):
    from local_operator.network.sync import replica_dir
    from local_operator.resume import TRANSCRIPT_NAME

    replica = replica_dir(tmp_path, "0000000000aa")
    replica.mkdir(parents=True)
    (replica / (TRANSCRIPT_NAME + ".zst")).write_bytes(b"not zstd")
    directory = _legacy_session_dir(tmp_path)
    assert _session(tmp_path, registries, directory=directory).active_team_name == "lopdev"


def test_legacy_grandfather_write_failure_authorizes_nothing(tmp_path, registries, monkeypatch):
    from local_operator.network import move_team

    directory = _legacy_session_dir(tmp_path)

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(move_team, "_write_local_binding", fail)
    reopened = _session(tmp_path, registries, directory=directory)
    assert reopened.active_team is None
    assert reopened.attachment_restore_notice == render_resolved(
        attachment_keys.team_authority_missing(team="lopdev")
    )
    assert not (directory / move_team.LOCAL_BINDING_NAME).exists()


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX mode bits, non-root")
def test_unwritable_legacy_session_refuses_warm_and_cold(tmp_path, registries):
    # The real write failure: the cold preview must not advertise a team the
    # warm restore cannot stamp.
    directory = _legacy_session_dir(tmp_path)
    directory.chmod(0o555)
    try:
        _assert_refused(tmp_path, registries, directory)
    finally:
        directory.chmod(0o755)


def test_fork_of_legacy_parent_inherits_the_team(tmp_path, registries):
    from local_operator.fork import fork_session
    from local_operator.network.move_team import LOCAL_BINDING_NAME

    parent = _legacy_session_dir(tmp_path)
    child = parent.parent / fork_session(tmp_path, parent.name)
    assert not (parent / LOCAL_BINDING_NAME).exists(), "forking must not write the parent"
    assert _session(tmp_path, registries, directory=child).active_team_name == "lopdev"


def test_fork_of_unresolvable_legacy_parent_stays_refused(tmp_path, registries):
    from local_operator.fork import fork_session

    parent = _legacy_session_dir(tmp_path, team="ghost")
    child = parent.parent / fork_session(tmp_path, parent.name)
    reopened = _session(tmp_path, registries, directory=child)
    assert reopened.active_team is None
    assert reopened.attachment_restore_notice == render_resolved(
        attachment_keys.team_authority_missing(team="ghost")
    )


def _write_origin(directory: Path, **payload: Any) -> None:
    # Written directly, not via mark_session_origin: these fixtures model what
    # OLD builds left on disk, and the marker writer also touches lineage state.
    from local_operator.resume import ORIGIN_NAME

    (directory / ORIGIN_NAME).write_text(json.dumps(payload), encoding="utf-8")


def test_keep_copy_stamp_with_team_identity_survives_its_fork_boundary(tmp_path, registries):
    # R1: a mesh keep-copy carries authority in mesh.json, not a binding file,
    # beside a fork boundary. The seal must not turn it into a refusal.
    from local_operator.fork import FORK_BOUNDARY_NAME
    from local_operator.network.move_team import (
        KEY,
        LOCAL_BINDING_NAME,
        check_arrival,
        source_offer,
    )
    from local_operator.session.placement import MeshStamp, write_stamp_into

    source = _session(tmp_path, registries)
    source.attach_team(registries[1].get_team_by_name("lopdev"))
    directory = _legacy_session_dir(tmp_path, sid="0000000000cc")
    offer = source_offer(tmp_path, tmp_path / "sess", supported=True)
    binding = check_arrival(tmp_path, directory, offer)
    assert binding is not None
    write_stamp_into(
        directory, MeshStamp(session_id=directory.name, origin={"kind": "fork", KEY: binding})
    )
    (directory / FORK_BOUNDARY_NAME).write_text("{}", encoding="utf-8")

    first = _session(tmp_path, registries, directory=directory)
    assert first.active_team_name == "lopdev"
    assert first.attachment_restore_notice == ""
    record = json.loads((directory / LOCAL_BINDING_NAME).read_text("utf-8"))
    assert "reauthorize" not in record[KEY]
    assert _session(tmp_path, registries, directory=directory).active_team_name == "lopdev"


def test_failed_seal_keeps_the_fork_boundary(tmp_path, registries, monkeypatch):
    # S2: a transient seal failure must not consume the only arrival marker.
    from local_operator.fork import FORK_BOUNDARY_NAME
    from local_operator.network import move_team

    directory = _legacy_session_dir(tmp_path)
    (directory / FORK_BOUNDARY_NAME).write_text("{}", encoding="utf-8")

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(move_team, "_write_local_binding", fail)
        assert _session(tmp_path, registries, directory=directory).active_team is None
    assert (directory / FORK_BOUNDARY_NAME).exists(), "the boundary is the only refusal left"
    # The failure cleared: the next load seals instead of grandfathering.
    assert _session(tmp_path, registries, directory=directory).active_team is None
    _assert_refused(tmp_path, registries, directory)


def test_old_build_fork_of_a_moved_parent_is_refused(tmp_path, registries):
    # S1: forks from de83a610ac47..v0.112.10 dropped mesh.json and wrote no
    # binding; origin.json naming the moved parent is the only evidence.
    from local_operator.session.placement import MeshStamp, write_stamp_into

    parent = _legacy_session_dir(tmp_path, sid="0000000000a1")
    write_stamp_into(parent, MeshStamp(session_id=parent.name, origin={"kind": "moved"}))
    child = _legacy_session_dir(tmp_path, sid="0000000000a2")
    _write_origin(child, origin="fork", parent=parent.name)
    _assert_refused(tmp_path, registries, child)


def test_fork_chain_reaching_a_moved_ancestor_is_refused(tmp_path, registries):
    from local_operator.fork import FORK_BOUNDARY_NAME

    grandparent = _legacy_session_dir(tmp_path, sid="0000000000b1")
    (grandparent / FORK_BOUNDARY_NAME).write_text("{}", encoding="utf-8")
    parent = _legacy_session_dir(tmp_path, sid="0000000000b2")
    _write_origin(parent, origin="fork", parent=grandparent.name)
    child = _legacy_session_dir(tmp_path, sid="0000000000b3")
    _write_origin(child, origin="fork", parent=parent.name)
    _assert_refused(tmp_path, registries, child)


@pytest.mark.parametrize(
    "origin",
    [
        {"origin": "fork", "parent": "0000000000c0", "source_device": "peer"},
        "malformed",
        {"origin": "fork", "parent": "../escape"},
        "cycle",
    ],
)
def test_arrival_or_unreadable_origin_is_refused(tmp_path, registries, origin):
    from local_operator.resume import ORIGIN_NAME

    child = _legacy_session_dir(tmp_path, sid="0000000000c1")
    if origin == "malformed":
        (child / ORIGIN_NAME).write_text("{", encoding="utf-8")
    elif origin == "cycle":
        other = _legacy_session_dir(tmp_path, sid="0000000000c2")
        _write_origin(other, origin="fork", parent=child.name)
        _write_origin(child, origin="fork", parent=other.name)
    else:
        _write_origin(child, **origin)
    _assert_refused(tmp_path, registries, child)


def test_legacy_local_fork_chain_still_grandfathers(tmp_path, registries):
    # A local chain, including a fork whose original was deleted (an ordinary
    # gesture), carries no arrival evidence and must keep working.
    grandparent = _legacy_session_dir(tmp_path, sid="0000000000d1")
    parent = _legacy_session_dir(tmp_path, sid="0000000000d2")
    _write_origin(parent, origin="fork", parent=grandparent.name)
    child = _legacy_session_dir(tmp_path, sid="0000000000d3")
    _write_origin(child, origin="fork", parent=parent.name)
    orphan = _legacy_session_dir(tmp_path, sid="0000000000d4")
    _write_origin(orphan, origin="fork", parent="0000000000ff")  # parent deleted
    for directory in (child, orphan):
        assert _cold_team(tmp_path, directory) == "lopdev"
        assert _session(tmp_path, registries, directory=directory).active_team_name == "lopdev"


def test_incomplete_registry_previews_no_legacy_team_cold(tmp_path, registries, monkeypatch):
    # S4/R2: the cold preview must refuse where the warm grandfather refuses.
    from local_operator.session.errors import ProfileRegistryUnavailable

    directory = _legacy_session_dir(tmp_path)
    assert _cold_team(tmp_path, directory) == "lopdev"

    def incomplete(_self: Any) -> None:
        raise ProfileRegistryUnavailable()

    monkeypatch.setattr(AgentRegistry, "require_complete_metadata", incomplete)
    assert _cold_team(tmp_path, directory) == ""


def test_fork_of_legacy_parent_on_incomplete_registry_is_not_grandfathered(
    tmp_path, registries, monkeypatch
):
    # R3: the fork grandfather runs the same completeness guard.
    from local_operator.fork import fork_session
    from local_operator.network.move_team import KEY, LOCAL_BINDING_NAME
    from local_operator.session.errors import ProfileRegistryUnavailable

    def incomplete(_self: Any) -> None:
        raise ProfileRegistryUnavailable()

    from local_operator.network import move_team

    authorized: list[str] = []
    real_authorize = move_team.authorize_named_team

    def spy(*args: Any, **kwargs: Any) -> str:
        authorized.append(args[-1])
        return real_authorize(*args, **kwargs)

    parent = _legacy_session_dir(tmp_path)
    monkeypatch.setattr(AgentRegistry, "require_complete_metadata", incomplete)
    monkeypatch.setattr(move_team, "authorize_named_team", spy)
    child = parent.parent / fork_session(tmp_path, parent.name)
    record = json.loads((child / LOCAL_BINDING_NAME).read_text("utf-8"))
    assert record == {KEY: {"reauthorize": True}}
    # The guard refuses BEFORE any authorization is attempted, not by a
    # downstream resolution failure that happens to look the same.
    assert authorized == []


def test_undecodable_transcript_is_judged_only_against_held_replicas(tmp_path):
    # Q1: with nothing held there is nothing to be a copy of, so a transcript
    # this runtime cannot decode (zstd on 3.12/3.13) is not refused for it.
    # Once a replica IS held, an undecodable head fails closed.
    from local_operator.network.move_team import is_legacy_local_attachment
    from local_operator.network.sync import (
        NETWORK_DIRNAME,
        REPLICA_DIRNAME,
        replica_dir,
    )
    from local_operator.resume import TRANSCRIPT_NAME

    directory = _legacy_session_dir(tmp_path)
    (directory / TRANSCRIPT_NAME).unlink()
    (directory / (TRANSCRIPT_NAME + ".zst")).write_bytes(b"not zstd")
    assert is_legacy_local_attachment(directory)
    (tmp_path / NETWORK_DIRNAME / REPLICA_DIRNAME).mkdir(parents=True)
    assert is_legacy_local_attachment(directory), "an empty replica store holds nothing"
    replica = replica_dir(tmp_path, "0000000000aa")
    replica.mkdir()
    (replica / TRANSCRIPT_NAME).write_text('{"id":"r"}\n', encoding="utf-8")
    assert not is_legacy_local_attachment(directory)


@pytest.mark.asyncio
async def test_generic_child_of_moved_team_cannot_gain_tools_or_pins(tmp_path, registries):
    from local_operator.harness.subagent import (
        TeamLaunchError,
        _build_child_session,
        resolve_launch_target,
    )
    from local_operator.harness.types import AgentTool
    from local_operator.network.move_team import KEY, check_arrival, source_offer
    from local_operator.session.placement import MeshStamp, write_stamp_into

    agents, teams = registries
    agents.create_agent(_role_fields(name="lead", tags=["role", "tools:read"]))
    teams.save_team(_team("ceiling").model_copy(update={"manager": "lead"}))
    _session(tmp_path, registries).attach_team(teams.get_team_by_name("ceiling"))
    directory = tmp_path / "arrived"
    write_session_attachment(directory, team="ceiling", agent="", goal="")
    offer = source_offer(tmp_path, tmp_path / "sess", supported=True)
    binding = check_arrival(tmp_path, directory, offer)
    write_stamp_into(directory, MeshStamp(session_id="000000000000", origin={KEY: binding}))
    moved = _session(tmp_path, registries, directory=directory)

    async def not_called(*args, **kwargs):
        raise AssertionError("no tools are executed")

    moved.refresh_tools([AgentTool(name="read", execute=not_called)])
    child = await _build_child_session(
        label="bound",
        prompt="inspect",
        parent_session=moved,
        model_spec=None,
        job_id="job-generic",
        target=resolve_launch_target("task", moved),
    )
    try:
        assert {tool.name for tool in child._tools} == {"read"}
        child.set_tool_deferral(pins={"edit"})
        assert child._deferral_pins <= moved._deferral_pins == {"read"}
        with pytest.raises(TeamLaunchError, match="must inherit its parent's model"):
            moved._launch_subagent("bound", "inspect", effort="hi")
        assert not moved.jobs.list()
    finally:
        await child.dispose()
        await moved.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "packaged",
        "repaired",
        "rollback",
        "scoped-rollback",
        "brief-late",
        "brief-repaired",
        "unreadable",
        "unreadable-brief",
        "missing",
        "seed-only",
        "arrival",
    ],
)
async def test_cold_standalone_agent_admission(tmp_path: Path, case: str) -> None:
    from local_operator.agent_profiles import load_seed
    from local_operator.profile_scope import scope_dir_for, scope_session_registries
    from local_operator.resume import ORIGIN_FORK, mark_session_origin
    from local_operator.session.errors import AttachmentUnavailable
    from local_operator.session.runtime.server import RuntimeServer
    from local_operator.session.runtime.serving import ServingSessionHandle

    directory = tmp_path / "sessions" / "51a1da10ae00"
    name = "missing-role" if case == "missing" else "manager"
    brief = "Use the operator's saved standalone manager brief."
    registry = AgentRegistry(scope_dir_for(directory) if case == "scoped-rollback" else tmp_path)
    metadata = None
    brief_path = None
    if case != "packaged":
        role = registry.create_agent(_role_fields(name=name, tags=["role", "tools:read"]))
        registry.set_agent_system_prompt(role.id, brief)
        metadata = registry.agent_dir(role.id) / "agent.yml"
        brief_path = metadata.with_name("system_prompt.md")
    else:
        seed = load_seed(name)
        assert seed is not None
        brief = seed.instructions.splitlines()[0]

    def open_session() -> tuple[Session, ScriptedStream]:
        agents, teams = scope_session_registries(
            AgentRegistry(tmp_path), TeamRegistry(tmp_path), directory
        )
        goal_state = GoalState()
        stream = ScriptedStream(
            [[StreamTextDelta(delta="synthetic reply"), StreamEndEvent(stop_reason="stop")]]
        )
        session = Session(
            model=MODEL,
            tools=[],
            stream_fn=stream,
            transcript=Transcript(directory),
            cwd=str(tmp_path),
            agent_registry=agents,
            team_registry=teams,
            goal_state=goal_state,
            system_blocks_provider=lambda: ["fixture prefix", goal_state.agent_brief],
        )
        return session, stream

    first, _ = open_session()
    try:
        first.set_conversation_name("Standalone attachment fixture")
        assert first.attach_agent_profile(name) == name
        await first.prompt("Earlier answered turn")
    finally:
        await first.dispose()
    journal = directory / ATTACHMENT_SIDECAR_NAME
    saved_attachment = journal.read_bytes()
    original = None

    def break_brief() -> None:
        assert brief_path is not None
        brief_path.unlink()
        brief_path.mkdir()  # read fails even as the file's owner

    if metadata is not None:
        original = metadata.read_bytes()
        if case == "missing":
            metadata.parent.rename(tmp_path / "removed-role")
        elif case in {"unreadable-brief", "brief-repaired"}:
            break_brief()
        else:
            metadata.write_text("[invalid metadata", encoding="utf-8")
    if case == "arrival":
        mark_session_origin(directory, ORIGIN_FORK, source_device="synthetic-source")

    resumed, stream = open_session()
    owner = ServingSessionHandle(resumed, asyncio.get_running_loop(), cwd=str(tmp_path))
    server = RuntimeServer(owner, kind="daemon")
    followup = "Unique standalone Desktop follow-up"
    command_id = str(uuid.uuid4())

    async def send(*, command_id: str, locality: str = "local") -> dict[str, Any]:
        record = server._record
        assert record is not None
        reader, writer = await asyncio.open_connection("127.0.0.1", record.control_port)
        try:
            auth = dict(
                key=record.control_key, client="attach", surface="desktop", locality=locality
            )
            request = dict(
                op="prompt", req=1, text=followup, command_id=command_id, wait_complete=True
            )
            for frame in (auth, request):
                writer.write(json.dumps(frame).encode() + b"\n")
            await writer.drain()
            async with asyncio.timeout(10):
                while line := await reader.readline():
                    reply = cast(dict[str, Any], json.loads(line))
                    if reply.get("req") == 1:
                        return reply
            raise AssertionError("owner closed the connection before replying")
        finally:
            writer.close()
            await writer.wait_closed()

    def user_rows() -> int:
        return sum(
            entry.payload.get("role") == "user" and followup in json.dumps(entry.payload)
            for entry in Transcript(directory).entries()
        )

    def assert_refused(reply: dict[str, Any], code: str) -> None:
        assert reply.get("op") == "error" and reply.get("error_code") == code, reply
        assert not resumed.active_agent and not stream.requests and user_rows() == 0
        assert journal.read_bytes() == saved_attachment

    try:
        await server.start_in_process()
        assert resumed.active_team is None
        assert resumed._transcript_has_assistant_message()
        if case == "packaged":
            assert resumed.active_agent == name
        else:
            assert not resumed.active_agent
            assert resumed._unresolved_agent == name
        rollback = case in {"rollback", "scoped-rollback"}
        repair_metadata = rollback or case in {"repaired", "arrival", "brief-late"}
        if repair_metadata:
            assert metadata is not None and original is not None
            root_mtime = registry.agents_dir.stat().st_mtime_ns
            metadata.write_bytes(original)
            assert registry.agents_dir.stat().st_mtime_ns == root_mtime
        if case == "seed-only":
            assert metadata is not None
            metadata.parent.rename(tmp_path / "removed-role")
        if rollback or case == "repaired":
            # The refused relay does a read-only completeness check, warming
            # the success cache; it must not recover or spend the local signal.
            assert_refused(
                await send(command_id=str(uuid.uuid4()), locality="remote"), "unresolved_attachment"
            )
        if rollback:
            assert metadata is not None and original is not None
            metadata.write_text("[invalid again", encoding="utf-8")
            assert_refused(await send(command_id=command_id), "profile_registry_unavailable")
            metadata.write_bytes(original)
        if case in {"brief-late", "brief-repaired"}:
            assert brief_path is not None
            if case == "brief-late":
                break_brief()
            assert_refused(await send(command_id=command_id), "unresolved_attachment")
            brief_path.rmdir()
            brief = "Current registered manager brief after both files became readable."
            brief_path.write_text(brief, encoding="utf-8")
        if case in {"brief-late", "brief-repaired"}:
            # Provider-side re-resolution has no local admission provenance.
            resumed._reresolve_unresolved_attachment()
            assert not resumed.active_agent
            with pytest.raises(AttachmentUnavailable):
                await resumed.prompt(followup)
            assert not stream.requests and user_rows() == 0
        if rollback or case in {"packaged", "repaired", "brief-late", "brief-repaired"}:
            receipt = await send(command_id=command_id)
            assert receipt.get("op") == "ack" and receipt.get("settled") is True, receipt
            replay = await send(command_id=command_id)
            assert replay.get("op") == "ack" and replay.get("duplicate") is True, replay
            assert resumed.active_agent == name and resumed.active_team is None
            assert resumed._unresolved_agent == "" and resumed.attachment_restore_notice == ""
            assert len(stream.requests) == 1 and brief in stream.requests[0].model_dump_json()
            assert user_rows() == 1
        else:
            refusal = (
                "profile_registry_unavailable" if case == "unreadable" else "unresolved_attachment"
            )
            assert_refused(await send(command_id=command_id), refusal)
            if case == "seed-only":
                # The readable registry proved the exact registered role was
                # missing. Neither provider fallback nor a later send gets
                # to start recovery again without an explicit reattach.
                resumed._reresolve_unresolved_attachment()
                assert not resumed.active_agent
                assert metadata is not None and original is not None
                (tmp_path / "removed-role").rename(metadata.parent)
                metadata.write_bytes(original)
                assert_refused(await send(command_id=command_id), refusal)
        assert journal.read_bytes() == saved_attachment
    finally:
        await server.aclose()
        await owner.dispose()


def test_attachment_unavailable_names_the_reattach_remedy_and_keeps_its_code() -> None:
    """The admission refusal named no real cure ("choose an available profile").

    It is rebuilt viewer-side from ``code`` (``admission_error``), so both the
    owner's raise and the decoded copy must carry the same keyed remedy.
    """
    from local_operator.session.errors import AttachmentUnavailable, admission_error

    raised = AttachmentUnavailable()
    assert raised.code == "unresolved_attachment"
    text = str(raised)
    assert "could not be restored, so the message was not sent" in text
    assert "/team <name>" in text and "/agent <name>" in text and "/team clear" in text
    assert "Choose an available profile" not in text
    decoded = admission_error(raised.code)
    assert isinstance(decoded, AttachmentUnavailable) and str(decoded) == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("contraction", "team_definition_changed"),
        ("absent-definition", "team_definition_missing"),
        ("absent-authority", "team_authority_missing"),
        ("corrupt-authority", "team_authority_missing"),
        ("corrupt-ceiling", "team_authority_missing"),
        ("replacement", "team_authority_missing"),
        ("registry-error", None),
        ("intact-move", None),
        ("changed-after-move", "team_definition_changed"),
    ],
)
async def test_bound_team_restore_reason(tmp_path, registries, monkeypatch, case, reason):
    from shutil import copyfile

    from local_operator.network.move_team import (
        KEY,
        LOCAL_BINDING_NAME,
        TeamIdentityRefused,
        check_arrival,
        restore_bound,
        source_offer,
    )
    from local_operator.session.placement import MeshStamp, write_stamp_into
    from local_operator.teams import TeamMember

    _, teams = registries
    team = teams.save_team(
        _team("lopdev").model_copy(update={"members": [TeamMember(role="auditor")]})
    )
    stream = ScriptedStream([[]])
    source = _session(tmp_path, registries, stream=stream)
    source.attach_team(teams.get_team_by_name("lopdev"))
    directory = tmp_path / "sess"
    journal = directory / LOCAL_BINDING_NAME

    try:
        if case in {"intact-move", "changed-after-move"}:
            offer = source_offer(tmp_path, directory, supported=True)
            arrival = tmp_path / "arrived"
            arrival.mkdir()
            copyfile(directory / ATTACHMENT_SIDECAR_NAME, arrival / ATTACHMENT_SIDECAR_NAME)
            binding = check_arrival(tmp_path, arrival, offer)
            assert binding is not None
            write_stamp_into(arrival, MeshStamp(session_id="000000000000", origin={KEY: binding}))
            if case == "changed-after-move":
                teams.save_team(team.model_copy(update={"members": []}))
                with pytest.raises(TeamIdentityRefused) as refused:
                    _session(tmp_path, registries, directory=arrival)
                assert refused.value.restore_reason == reason
                assert str(refused.value) == (
                    "Team lopdev changed and isn’t active here — review it, "
                    "then run /team lopdev to re-attach."
                )
                assert not (arrival / LOCAL_BINDING_NAME).exists()
            else:
                resumed = _session(tmp_path, registries, directory=arrival)
                try:
                    assert resumed.active_team_name == "lopdev"
                    assert resumed.attachment_restore_notice == ""
                finally:
                    await resumed.dispose()
            return
        if case == "contraction":
            teams.save_team(team.model_copy(update={"members": []}))
        elif case in {"absent-definition", "replacement"}:
            teams.delete_team(team.id)
            if case == "replacement":
                teams.save_team(team.model_copy(update={"id": "t-replacement"}))
        elif case == "absent-authority":
            journal.unlink()
        elif case == "corrupt-authority":
            journal.write_text("{", encoding="utf-8")
        elif case == "corrupt-ceiling":
            binding = json.loads(journal.read_text(encoding="utf-8"))
            binding[KEY]["delegation"]["roles"]["auditor"]["digest"] = "invalid"
            journal.write_text(json.dumps(binding), encoding="utf-8")
            teams.save_team(team.model_copy(update={"members": []}))
        elif case == "registry-error":

            def unavailable(*_args, **_kwargs):
                raise RuntimeError("private/registry-detail")

            monkeypatch.setattr(teams, "get_team_by_name", unavailable)

        before = journal.read_bytes() if journal.exists() else None
        with pytest.raises(TeamIdentityRefused) as raised:
            resolved = restore_bound(directory, "lopdev", teams)
            source.attach_team(resolved, _verified_bound=True)
        assert raised.value.restore_reason == reason
        assert (journal.read_bytes() if journal.exists() else None) == before
        assert not stream.requests
        assert source.active_team_name == "lopdev", "a refusal did not invent a warm detach"
    finally:
        await source.dispose()


@pytest.mark.asyncio
async def test_changed_team_owner_refusal_does_not_dispatch(tmp_path, registries):
    import asyncio

    from local_operator.network.move_team import LOCAL_BINDING_NAME
    from local_operator.session.errors import AttachmentUnavailable, admission_error
    from local_operator.session.runtime.serving import ServingSessionHandle
    from local_operator.teams import TeamMember

    _, teams = registries
    original = teams.save_team(
        _team("lopdev").model_copy(update={"members": [TeamMember(role="auditor")]})
    )
    source = _session(tmp_path, registries)
    source.attach_team(teams.get_team_by_name("lopdev"))
    await source.dispose()
    teams.save_team(original.model_copy(update={"members": []}))

    stream = ScriptedStream([[]])
    resumed = _session(tmp_path, registries, stream=stream)
    journal = tmp_path / "sess" / LOCAL_BINDING_NAME
    before = journal.read_bytes()
    handle = ServingSessionHandle(
        resumed, asyncio.get_running_loop(), cwd=str(tmp_path), config_dir=tmp_path
    )
    try:
        expected = (
            "Team lopdev changed and isn’t active here — review it, "
            "then run /team lopdev to re-attach."
        )
        children = handle.subagent_counts()
        entries = resumed.transcript.entries()
        assert resumed.attachment_restore_notice == expected
        assert resumed.active_team is None
        assert "Only the operator can re-attach" in resumed._attachment_state_notice()
        with pytest.raises(AttachmentUnavailable) as refusal:
            await handle.prompt("not admitted", owner_typed=True)
        assert str(refusal.value) == expected
        assert refusal.value.code == "unresolved_attachment"
        assert str(admission_error(refusal.value.code)) == str(AttachmentUnavailable())
        assert not stream.requests
        assert resumed.transcript.entries() == entries
        assert handle.subagent_counts() == children
        assert journal.read_bytes() == before
    finally:
        await handle.dispose()


def _notice_reply() -> list[Any]:
    return [StreamTextDelta(delta="notice test reply"), StreamEndEvent(stop_reason="stop")]


async def _bound_notice_fork(tmp_path, registries):
    from local_operator.fork import fork_session
    from local_operator.teams import TeamMember

    teams = registries[1]
    team = teams.save_team(
        _team("lopdev").model_copy(update={"members": [TeamMember(role="auditor")]})
    )
    parent = tmp_path / "sessions" / "aabbccddeeff"
    source = _session(
        tmp_path, registries, directory=parent, stream=ScriptedStream([_notice_reply()])
    )
    try:
        source.attach_team(teams.get_team(team.id))
        await source.prompt("establish fork history")
    finally:
        await source.dispose()
    return parent.parent / fork_session(tmp_path, parent.name), team


async def _drive_notice_opening(session: Session, stream: ScriptedStream, trigger: str) -> None:
    from local_operator.harness.wake import DueWake, WakeSchedule
    from local_operator.monitors.delivery import MonitorDelivery

    from .test_session import wait_for

    if trigger == "interactive":
        await session.prompt("direct operator prompt")
    elif trigger == "peer":
        await session.receive_peer_message("peer opening", wake=True)
    elif trigger == "monitor":
        await session._deliver_monitor(
            MonitorDelivery(
                monitor_id="m1",
                name="watch",
                tool="bash",
                changes=1,
                checks=2,
                skipped=0,
                delta_text="monitor opening",
                at_ms=1_756_000_000_000,
            )
        )
    else:
        wake = WakeSchedule(id="w1", message="wake opening", next_due_at=0, created_at=0)
        await session._deliver_wake(
            DueWake(schedule=wake, occurrence=1, planned_total=1, final=True)
        )
    # Exercise the real opening and provider request, not just the notice hook.
    await wait_for(lambda: bool(stream.requests) and not session._turn_lock.locked())
    assert len(stream.requests) == 1
    assert session._transcript_has_assistant_message()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "trigger", "count"),
    [
        ("held", "wake", 1),
        ("held", "monitor", 1),
        ("held", "peer", 1),
        ("held", "interactive", 0),
        ("intact", "wake", 0),
        ("subagent", "wake", 0),
        ("agent-started-peer", "wake", 1),
        ("pre-authority", "wake", 1),
    ],
)
async def test_unattended_team_restore_inbox(
    tmp_path, registries, monkeypatch, case, trigger, count
):
    from local_operator.network.identity import load_or_mint
    from local_operator.notification_claims import TEAM_NOT_ATTACHED_FIELD
    from local_operator.notifications.remote_attention import (
        stamp_rows_for_viewer,
        stamp_team_restore_claims,
    )
    from local_operator.notifications.store import NotificationStore
    from local_operator.resume import ORIGIN_SUBAGENT, mark_session_origin
    from local_operator.session.placement import (
        MeshStamp,
        SessionPlacement,
        write_stamp,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    directory, team = await _bound_notice_fork(tmp_path, registries)
    peer_stamp: MeshStamp | None = None
    if case == "pre-authority":
        directory = _legacy_session_dir(tmp_path, team=team.name, sid="1234567890ab")
    elif case != "intact":
        registries[1].save_team(team.model_copy(update={"members": []}))
    if case in {"agent-started-peer", "pre-authority"}:
        owner_id = load_or_mint(tmp_path).device_id
        origin = {
            "kind": "agent" if case == "agent-started-peer" else "user",
            "source_device": "d_origin",
            "source_session_id": "",
        }
        origin["started_by"] = "agent" if case == "agent-started-peer" else "operator"
        placement = SessionPlacement(mode="peer", home_device=owner_id)
        peer_stamp = MeshStamp(
            directory.name, home_device=owner_id, placement=placement, origin=origin
        )
        write_stamp(tmp_path, peer_stamp)
    if case == "subagent":
        mark_session_origin(directory, ORIGIN_SUBAGENT, parent="111111111111")

    stream = ScriptedStream([_notice_reply()])
    resumed = _session(tmp_path, registries, directory=directory, stream=stream)
    try:
        assert bool(resumed.active_team) == (case == "intact")
        await _drive_notice_opening(resumed, stream, trigger)
        assert bool(resumed.active_team) == (case == "intact")  # No auto-attach.
    finally:
        await resumed.dispose()
    store = NotificationStore(tmp_path)
    items, _ = store.list_items(session_id=directory.name)
    assert len(items) == count
    if count:
        item = items[0]
        assert item["team_id"] == ""  # Transport identity isn't display data.
        message = (
            attachment_keys.team_restore_unverified()
            if case == "pre-authority"
            else attachment_keys.team_definition_changed(team=team.name)
        )
        assert render_resolved(message) == (item["body_md"] or item["title"])
    if peer_stamp is not None:
        row = {
            "session_id": directory.name,
            "origin": peer_stamp.origin,
            "placement": peer_stamp.placement.to_json(),
        }
        stamp_rows_for_viewer(
            tmp_path,
            [row],
            "d_origin",
            self_device_id=peer_stamp.home_device,
        )
        assert "notices" not in row  # Ordinary notice/ask rules did not widen.
        stamp_team_restore_claims(tmp_path, [row], owner_device=peer_stamp.home_device)
        if case == "agent-started-peer":
            assert row[TEAM_NOT_ATTACHED_FIELD] == {
                "kind": "team_not_attached",
                "code": "changed",
                "team_id": team.id,
            }
        else:
            assert TEAM_NOT_ATTACHED_FIELD not in row  # No provable stable ID.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "matched",
        "unchanged",
        "authority",
        "missing-definition",
        "role-only",
        "local-edit",
        "stale-row",
        "stale-time",
        "wrong-id",
        "missing-row",
        "legacy-no-at",
        "invalid-at",
    ],
)
async def test_mirrored_team_restore_notice_uses_only_causal_node_time(tmp_path, monkeypatch, case):
    from local_operator.network import definitions
    from local_operator.network.move_team import (
        KEY,
        LOCAL_BINDING_NAME,
        MEMBER_TIERS_KEY,
    )
    from local_operator.notification_claims import (
        TEAM_NOT_ATTACHED_FIELD,
        TeamNotAttached,
    )
    from local_operator.notifications.remote_attention import stamp_team_restore_claims
    from local_operator.notifications.store import TITLE_MAX, NotificationStore
    from local_operator.notifications.team_restore import render_notice
    from local_operator.session.errors import AttachmentUnavailable
    from local_operator.session.runtime.serving import ServingSessionHandle
    from local_operator.teams import TeamEditFields, TeamMember

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    author = tmp_path / "author"
    authored = TeamRegistry(author)
    original = authored.save_team(
        _team("lopdev").model_copy(update={"members": [TeamMember(role="auditor")]})
    )
    agents = AgentRegistry(tmp_path)
    role = agents.create_agent(_role_fields(name="auditor", tags=["role"]))
    directory = tmp_path / "sessions" / "aa1122334455"
    journal = directory / LOCAL_BINDING_NAME

    def apply() -> dict[str, Any]:
        bundle = definitions.local_bundle(author, names={"teams": [original.name]})
        result = definitions.apply_bundle(tmp_path, bundle, origin_device=bundle["origin_device"])
        assert not result["conflicts"] and not result["refused"], result
        return result

    def reopen(stream: ScriptedStream) -> Session:
        goal = GoalState()
        return Session(
            model=MODEL,
            stream_fn=stream,
            tools=[],
            transcript=Transcript(directory),
            cwd=str(tmp_path),
            agent_registry=agents,
            team_registry=TeamRegistry(tmp_path),
            goal_state=goal,
            system_blocks_provider=lambda: ["stable", "", "", goal.team_brief],
        )

    assert apply()["installed"] == [{"kind": "team", "name": original.name, "id": original.id}]
    old_index = definitions.read_index(tmp_path)
    first = reopen(ScriptedStream([_notice_reply()]))
    try:
        assert first.team_registry is not None
        team = first.team_registry.get_team(original.id)
        assert team is not None
        first.attach_team(team)
        await first.prompt("Establish history with the mirrored team attached.")
    finally:
        await first.dispose()
    if case == "authority":
        binding = json.loads(journal.read_text(encoding="utf-8"))
        binding[KEY][MEMBER_TIERS_KEY][original.name] = [[None, None]] * 3
        journal.write_text(json.dumps(binding), encoding="utf-8")
    if case != "unchanged":
        edit = (
            TeamEditFields(instructions="An unrelated mirrored brief edit.")
            if case == "role-only"
            else TeamEditFields(members=[TeamMember(role="auditor", count=2)])
        )
        authored.update_team(original.id, edit)
        assert apply()["updated"] == [{"kind": "team", "name": original.name, "id": original.id}]
    index = definitions.read_index(tmp_path)
    row = index["teams"][original.name]
    stamp = datetime.fromtimestamp(row["at"], timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if case == "missing-definition":
        TeamRegistry(tmp_path).delete_team(original.id)
    elif case == "role-only":
        agents.update_agent(role.id, _role_fields(model="elsewhere/far-model"))
    elif case == "local-edit":
        # The native saver edit is invisible to the transport digest.
        TeamRegistry(tmp_path).update_team(
            original.id, TeamEditFields(members=[TeamMember(role="auditor", count=2, saver=True)])
        )
    elif case in {
        "stale-row",
        "stale-time",
        "wrong-id",
        "missing-row",
        "legacy-no-at",
        "invalid-at",
    }:
        if case == "stale-row":
            row["digest"] = old_index["teams"][original.name]["digest"]
        elif case == "stale-time":
            row["at"] = journal.stat().st_mtime - 1
        elif case == "wrong-id":
            row["id"] = "t-not-lopdev"
        elif case == "missing-row":
            index["teams"].pop(original.name)
        elif case == "legacy-no-at":
            row.pop("at")
        else:
            row["at"] = "</attachment-notice>"
        definitions.write_index(tmp_path, index)

    before = journal.read_bytes()
    stream = ScriptedStream([_notice_reply(), _notice_reply()])
    resumed = reopen(stream)
    handle: ServingSessionHandle | None = None
    try:
        assert bool(resumed.active_team) == (case == "unchanged")
        if case == "matched":
            handle = ServingSessionHandle(
                resumed, asyncio.get_running_loop(), cwd=str(tmp_path), config_dir=tmp_path
            )
            with pytest.raises(AttachmentUnavailable) as held:
                await handle.prompt("Not admitted before explicit reattachment", owner_typed=True)
            assert stamp not in str(held.value) and not stream.requests
        await _drive_notice_opening(resumed, stream, "wake")
        sent = stream.requests[0].model_dump_json()
        if case == "unchanged":
            assert "<attachment-notice>" not in sent and "[team: lopdev]" in sent
            return
        assert sent.count("<attachment-notice>") == sent.count("</attachment-notice>") == 1
        assert "Team lopdev is not attached:" in sent and "[team: lopdev]" not in sent
        assert "Only the operator can re-attach it, by running /team lopdev" in sent
        expected = attachment_keys.team_definition_changed(team="lopdev")
        if case == "matched":
            assert f"its definition changed (updated here on {stamp})." in sent
            expected = attachment_keys.team_definition_changed_here(team="lopdev", updated_at=stamp)
        elif case == "authority":
            assert "its recorded authority could not be verified on this device." in sent
            expected = attachment_keys.team_authority_missing(team="lopdev")
        elif case == "missing-definition":
            assert "its definition is not available on this device." in sent
            expected = attachment_keys.team_definition_missing(team="lopdev")
        else:
            assert "its definition changed." in sent
        assert ("updated here on" in sent) == (case == "matched")
        assert journal.read_bytes() == before and resumed.active_team is None
        # The typed cause leads. A definition-changed widening then keeps WHAT
        # widened as the exact, undated admission detail (PR #5032 M1). Any
        # other cause ends at its sentence (M2): an authority fault must not
        # also claim the roster changed, even when this fixture did edit it.
        cause, _, detail = resumed.attachment_restore_notice.partition("\n")
        assert cause == render_resolved(expected)
        if case in {"authority", "missing-definition"}:
            assert detail == ""
            assert "changed its roster" not in resumed.attachment_restore_notice
        else:
            assert detail == resumed.attachment_refusal_detail
            assert stamp not in detail
            assert detail.endswith(
                "run /team lopdev in this session to accept the current definition"
            )
        await resumed._flush_team_restore_updates()
        [item], _ = NotificationStore(tmp_path).list_items(session_id=directory.name)
        assert (item["body_md"] or item["title"]) == render_resolved(expected)
        if case == "matched":
            assert len(item["title"]) <= TITLE_MAX and stamp in item["body_md"]
            # The relayed claim stays code and ID only: the local date is
            # never projected onto the wire.
            rows = [{"session_id": directory.name}]
            stamp_team_restore_claims(tmp_path, rows, owner_device="d_owner")
            assert rows[0][TEAM_NOT_ATTACHED_FIELD] == {
                "kind": "team_not_attached",
                "code": "changed",
                "team_id": original.id,
            }
            # A peer-rendered claim carries only code and ID, so it must never
            # borrow this node's local revision time.
            remote_copy = render_notice(tmp_path, TeamNotAttached("changed", original.id))
            assert stamp not in " ".join(remote_copy)
            assert handle is not None
            result = await handle.run_slash_authoritative("team", "lopdev", locality="local")
            assert result["data"]["type"] == "team_attached"
            assert resumed.active_team_name == "lopdev" and journal.read_bytes() != before
            await resumed.prompt("After the operator accepted the current revision")
            sent = stream.requests[-1].model_dump_json()
            assert "<attachment-notice>" not in sent and "[team: lopdev]" in sent
    finally:
        await resumed.dispose()


@pytest.mark.asyncio
async def test_unattended_team_notice_tracks_current_cause_and_true_reattach(
    tmp_path, registries, monkeypatch
):
    from threading import Event

    from local_operator.network.identity import load_or_mint
    from local_operator.notifications import team_restore
    from local_operator.notifications.store import NotificationStore
    from local_operator.session.placement import (
        MeshStamp,
        SessionPlacement,
        write_stamp,
    )
    from local_operator.teams import TeamMember

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    directory, team = await _bound_notice_fork(tmp_path, registries)
    owner = load_or_mint(tmp_path).device_id
    # Exact comparison on a peer placement: an explicitly attached local
    # fork would otherwise adopt the compatible contraction on cold reopen.
    placement = SessionPlacement(mode="peer", home_device=owner)
    write_stamp(tmp_path, MeshStamp(directory.name, home_device=owner, placement=placement))
    teams = registries[1]
    changed = team.model_copy(update={"members": []})
    store = NotificationStore(tmp_path)
    entered, released = Event(), Event()
    owner_write = team_restore.write_owner_notice

    def held_write(*args, **kwargs):
        entered.set()
        if not released.wait(timeout=5):
            raise AssertionError("never released the notice writer")
        return owner_write(*args, **kwargs)

    async def wake_and_close(*, reattach: bool = False) -> list[dict[str, Any]]:
        stream = ScriptedStream([_notice_reply()])
        resumed = _session(tmp_path, registries, directory=directory, stream=stream)
        try:
            assert resumed.active_team is None
            await _drive_notice_opening(resumed, stream, "wake")
            if reattach:
                # Provider finished while SQLite work is held; a successful
                # attach then detach can't borrow the worker's mutable slot.
                assert await asyncio.to_thread(entered.wait, 5)
                teams.save_team(team)
                resumed.attach_team(teams.get_team(team.id))
                assert resumed.active_team_name == team.name
                resumed.attach_team(None)
                assert resumed.active_team is None
        finally:
            if reattach:
                released.set()
            await resumed.dispose()
        items, _ = store.list_items(state="all", session_id=directory.name)
        return items

    teams.save_team(changed)
    [first] = await wake_and_close()
    store.apply("read", ids=[(first["id"], first["revision"])], via="explicit")
    [repeat] = await wake_and_close()
    assert repeat["id"] == first["id"] and repeat["read"]
    teams.delete_team(team.id)
    assert len(await wake_and_close()) == 2
    teams.save_team(changed)
    monkeypatch.setattr(team_restore, "write_owner_notice", held_write)
    assert len(await wake_and_close(reattach=True)) == 3
    # Restore the held hint as a cold reader would see it if the compatible
    # binding were subsequently lost. The same changed cause is now a new episode.
    # The explicit reattach chose the team in THIS session, so it now follows a
    # contraction; an added role still widens, and still refuses.
    write_session_attachment(directory, team=team.name, agent="", goal="")
    teams.save_team(
        team.model_copy(update={"members": [*team.members, TeamMember(role="reviewer")]})
    )
    assert len(await wake_and_close()) == 4


@pytest.mark.asyncio
async def test_unattended_team_notice_ignores_peer_steering(tmp_path, registries, monkeypatch):
    from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE
    from local_operator.notifications.store import NotificationStore

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    directory, team = await _bound_notice_fork(tmp_path, registries)
    registries[1].save_team(team.model_copy(update={"members": []}))
    dispatched, release = asyncio.Event(), asyncio.Event()

    class HeldReply(ScriptedStream):
        def __call__(self, request, signal):
            events = super().__call__(request, signal)

            async def stream():
                dispatched.set()
                await release.wait()
                async for event in events:
                    yield event

            return stream()

    resumed = _session(
        tmp_path, registries, directory=directory, stream=HeldReply([_notice_reply()] * 2)
    )
    user_turn = asyncio.create_task(resumed.prompt("interactive opening"))
    try:
        assert resumed.active_team is None
        await asyncio.wait_for(dispatched.wait(), timeout=5)
        await resumed.receive_peer_message("peer steer", mode="steer")
        release.set()
        await user_turn
        assert PEER_MESSAGE_MESSAGE_TYPE in resumed._run_input_types
    finally:
        release.set()
        await resumed.dispose()
    assert NotificationStore(tmp_path).list_items(session_id=directory.name)[0] == []


@pytest.mark.asyncio
async def test_team_state_records_detach_on_refusal_and_attached_on_reattach(tmp_path, registries):
    """The owner journals whether the NAMED team is in force (remote team-follow).

    ``attachment.json`` keeps ``lopdev`` after a refused restore (the recovery
    hint), which is why a remote listing said ``team: lopdev`` for a detached
    worker. ``team-state.json`` is the runtime's verdict beside it: attached on
    an admitted attach, detached on the refusal, attached again on an explicit
    ``/team lopdev``, and erased by ``/team clear``.
    """
    from local_operator.resume import (
        TeamState,
        read_session_attachment,
        read_team_state,
    )
    from local_operator.teams import TeamMember

    _, teams = registries
    directory = tmp_path / "sess"
    original = teams.save_team(
        _team("lopdev").model_copy(update={"members": [TeamMember(role="auditor")]})
    )
    source = _session(tmp_path, registries)
    source.attach_team(teams.get_team_by_name("lopdev"))
    assert read_team_state(directory) == TeamState("lopdev", True)
    await source.dispose()

    # The head edits the definition; the resumed session refuses the restore.
    teams.save_team(original.model_copy(update={"members": []}))
    resumed = _session(tmp_path, registries)
    try:
        assert resumed.active_team is None
        stored = read_session_attachment(directory)
        assert stored is not None and stored.team == "lopdev", "the name is still the hint"
        assert read_team_state(directory) == TeamState("lopdev", False)

        resumed.attach_team(teams.get_team_by_name("lopdev"))
        assert resumed.active_team_name == "lopdev"
        assert read_team_state(directory) == TeamState("lopdev", True)

        resumed.attach_team(None)
        assert read_team_state(directory) is None
        # Withdrawn by overwrite, not deleted (no file removal inside a session
        # directory): a nameless record is no claim to every reader.
        assert json.loads((directory / "team-state.json").read_text("utf-8")) == {
            "team": "",
            "attached": False,
        }
    finally:
        await resumed.dispose()
    # A withdrawal with nothing on record writes nothing (change-only).
    from local_operator.resume import write_team_state

    bare = tmp_path / "bare"
    bare.mkdir()
    write_team_state(bare, "", attached=False)
    assert not (bare / "team-state.json").exists()


@pytest.mark.parametrize("refusal", ["widened", "evidence-unreadable"])
@pytest.mark.asyncio
async def test_a_raised_restore_refusal_never_leaves_an_attached_claim(
    tmp_path, registries, refusal
):
    """PR #5040 review R1 MAJOR 1: a refusal that RAISES must withdraw ``attached``.

    An arrived session's bound refusal (``explicit_local: false``) raises
    instead of going through ``_remember_team_restore_refusal``, and so does a
    bound attachment whose evidence became unreadable. Both used to leave the
    last successful run's ``{"attached": true}`` in place, so the owner's
    relay told a remote head ``(attached)`` about a session that could not
    even reopen. The claim is now withdrawn as every restore starts.
    """
    from types import SimpleNamespace

    from local_operator.network.move_team import (
        KEY,
        LOCAL_BINDING_NAME,
        TeamIdentityRefused,
    )
    from local_operator.network.relay import RelayServer
    from local_operator.resume import TeamState, read_team_state
    from local_operator.teams import TeamMember

    _, teams = registries
    session_id = "aa11bb22cc06"
    directory = tmp_path / "sessions" / session_id
    original = teams.save_team(
        _team("lopdev").model_copy(update={"members": [TeamMember(role="auditor")]})
    )
    source = _session(tmp_path, registries, directory=directory)
    source.attach_team(teams.get_team_by_name("lopdev"))
    await source.dispose()
    # The arrived shape: the binding was not authorised by a local /team here.
    journal = directory / LOCAL_BINDING_NAME
    record = json.loads(journal.read_text("utf-8"))
    record[KEY]["explicit_local"] = False
    journal.write_text(json.dumps(record), encoding="utf-8")
    arrived = _session(tmp_path, registries, directory=directory)
    assert arrived.active_team_name == "lopdev", "an unchanged definition still restores"
    await arrived.dispose()
    assert read_team_state(directory) == TeamState("lopdev", True)

    if refusal == "widened":
        teams.save_team(
            original.model_copy(
                update={"members": [TeamMember(role="auditor"), TeamMember(role="reviewer")]}
            )
        )
    else:
        (directory / ATTACHMENT_SIDECAR_NAME).write_text("{", encoding="utf-8")
    with pytest.raises(TeamIdentityRefused):
        _session(tmp_path, registries, directory=directory)

    state = read_team_state(directory)
    assert state is None or state.attached is False, state
    # What the owner's relay publishes for the row: never ``team_attached: True``.
    # ``_row_binding`` reads only ``self.root``, so a bare namespace stands in for
    # a whole relay server.
    binding = RelayServer._row_binding(cast(Any, SimpleNamespace(root=tmp_path)), session_id)
    assert binding.get("team_attached") is not True, binding


#: Deep enough to overflow ``json``'s recursive decoder on any interpreter
#: (code+QA review of #5063, MINOR-1: 200,000 nested ``[`` raised
#: ``RecursionError``). Only a crafted file can look like this; the runtime's
#: own writers never nest.
_DEEPLY_NESTED = "[" * 200_000


class TestADeeplyNestedRecordIsNoClaim:
    """A ``RecursionError`` from ``json`` reads exactly like invalid JSON.

    One crafted sidecar must cost its own row's claim, never the whole local
    ``sessions`` listing or the owner relay's listing that read it per row.
    """

    def test_a_deeply_nested_team_state_reads_as_no_record(self, tmp_path):
        from local_operator.resume import TEAM_STATE_SIDECAR_NAME, read_team_state

        nested, invalid = tmp_path / "nested", tmp_path / "invalid"
        for directory in (nested, invalid):
            directory.mkdir()
        (nested / TEAM_STATE_SIDECAR_NAME).write_text(_DEEPLY_NESTED, encoding="utf-8")
        (invalid / TEAM_STATE_SIDECAR_NAME).write_text("{", encoding="utf-8")

        assert read_team_state(invalid) is None
        assert read_team_state(nested) is None

    def test_a_deeply_nested_attachment_reads_like_invalid_json(self, tmp_path):
        from local_operator.resume import (
            SessionAttachmentUnreadable,
            read_session_attachment_evidence,
        )

        nested, invalid = tmp_path / "nested", tmp_path / "invalid"
        for directory in (nested, invalid):
            directory.mkdir()
        (nested / ATTACHMENT_SIDECAR_NAME).write_text(_DEEPLY_NESTED, encoding="utf-8")
        (invalid / ATTACHMENT_SIDECAR_NAME).write_text("{", encoding="utf-8")

        # The tolerant presentation reader: absent/unusable is ``None``.
        assert read_session_attachment(invalid) is None
        assert read_session_attachment(nested) is None
        # The strict authority reader: unreadable is not evidence, raised as the
        # one typed refusal its callers handle, never a bare RecursionError.
        with pytest.raises(SessionAttachmentUnreadable):
            read_session_attachment_evidence(invalid)
        with pytest.raises(SessionAttachmentUnreadable):
            read_session_attachment_evidence(nested)
