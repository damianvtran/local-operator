"""Issue #2014: a team OWNS the session's agent slot, and says so.

The bug was a session that could carry BOTH a team and an agent: the model was
told it was the team's manager ("you coordinate; you do not implement") and then
handed an unrelated profile's brief, with prompt ORDER as the only precedence
rule, no membership check anywhere, and no way for a user or a client to tell
which of the two was answering.

The rule these tests pin is option (i) from the issue, the one the teams guide
already promised ("the current agent becomes the manager of that roster"):

* attaching a team claims the agent slot for that team's MANAGER, replacing
  whatever profile was adopted before it;
* ``/agent`` (attach or clear) is refused while a team is attached, with the
  reason and the way out (``/team clear``);
* ``/team clear`` detaches the team and frees the slot again;
* the resulting identity is published as ``effective_identity`` so a client
  never has to infer it.

Every cell here drives the REAL ``Session`` (or the real routed handler over
one) against real registries — none of them assert on a double's bookkeeping.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import aclosing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest
import pytest_asyncio

from local_operator.agent_profiles import install_seed
from local_operator.agents import AgentRegistry
from local_operator.prompts_api import build_system_blocks
from local_operator.resume import write_session_attachment
from local_operator.session.errors import AgentSlotOwnedByTeam
from local_operator.session.runtime.serving import ServingSessionHandle
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.teams import Team, TeamMember, TeamRegistry
from tests.discovery_record import record_settled

from .test_session import MODEL, ScriptedStream

if TYPE_CHECKING:
    from local_operator.session.protocol import SessionProtocol
    from local_operator.tui.app import OperatorApp

MANAGER = "manager"


def _team(name: str = "lopdev", *, manager: str = MANAGER) -> Team:
    return Team(
        id=f"t-{name}",
        name=name,
        created_date=datetime.now(timezone.utc),
        manager=manager,
        members=[TeamMember(role="coder")],
        instructions="Ship reviewed work.",
        project="local-operator",
    )


@pytest.fixture
def registries(tmp_path: Path) -> tuple[AgentRegistry, TeamRegistry]:
    agents = AgentRegistry(tmp_path)
    # The PACKAGED seed, not a hand-made role row: a seed carries a real
    # preamble, and a role with an empty one is the A2 "hollow" profile the
    # front end reports separately — not the shape this file is about.
    installed = install_seed("scout", registry=agents, scope="global")
    assert installed is not None
    teams = TeamRegistry(tmp_path)
    teams.save_team(_team())
    return agents, teams


def _session(
    tmp_path: Path,
    registries: tuple[AgentRegistry, TeamRegistry],
    session_cls: type[Session] = Session,
    *,
    session_id: str = "sess",
) -> Session:
    """A session over ``tmp_path/sess``; making a second one RESUMES it.

    ``session_cls`` is how the refusal cells reach the no-seam branch a real
    ``Session`` cannot: a SUBCLASS with ``attach_team`` stripped, built on a
    fresh transcript — a stored attachment would be restored THROUGH the
    missing seam and raise at construction (Q-NIT-2 in #2072's thread).
    """
    agents, teams = registries
    return session_cls(
        model=MODEL,
        stream_fn=ScriptedStream([[]]),
        tools=[],
        transcript=Transcript(tmp_path / session_id),
        system_blocks_provider=lambda: [],
        agent_registry=agents,
        team_registry=teams,
    )


def _tail(session: Session) -> str:
    """The volatile tail exactly as the model receives it (one persona, or two)."""
    return build_system_blocks(
        [],
        "",
        "",
        "",
        team_brief=session._goal_state.team_brief,
        agent_brief=session._goal_state.agent_brief,
    )[-1]


class TestTheTeamClaimsTheSlot:
    def test_attaching_a_team_names_its_manager_as_the_speaker(self, tmp_path, registries):
        """One attach, one speaker — and it is the team's manager, not an empty
        slot the model has to guess about."""
        _, teams = registries
        session = _session(tmp_path, registries)

        session.attach_team(teams.get_team_by_name("lopdev"))

        assert session.active_team_name == "lopdev"
        assert session.active_agent == MANAGER
        # The manager's instructions live in the TEAM brief (the attach lays its
        # profile in front of the roster), so the slot holds the name and no
        # second copy of the same persona.
        assert session.agent_brief == ""
        assert "You are the manager of this team." in session._goal_state.team_brief

    def test_the_tail_carries_exactly_one_persona(self, tmp_path, registries):
        """The bug was TWO briefs on the tail with order as the rule. There is
        now one: ``<team>`` and no ``<agent>`` element at all."""
        _, teams = registries
        session = _session(tmp_path, registries)

        session.attach_team(teams.get_team_by_name("lopdev"))
        tail = _tail(session)

        assert "<team>" in tail and "</team>" in tail
        assert "<agent>" not in tail

    def test_attaching_a_team_replaces_a_profile_attached_before_it(self, tmp_path, registries):
        """The team wins the slot outright, so the mixed state cannot be reached
        by attaching in the other order either."""
        _, teams = registries
        session = _session(tmp_path, registries)
        assert session.attach_agent_profile("scout") == "scout"
        assert session.agent_brief != ""

        session.attach_team(teams.get_team_by_name("lopdev"))

        assert session.active_agent == MANAGER
        assert session.agent_brief == ""
        assert "scout" not in session.agent_brief
        assert "<agent>" not in _tail(session)

    def test_the_managers_identity_survives_a_resume(self, tmp_path, registries):
        """Claimed at attach time, restored with the team: a resumed session
        must not come back with the roster but no speaker."""
        _, teams = registries
        first = _session(tmp_path, registries)
        first.attach_team(teams.get_team_by_name("lopdev"))

        resumed = _session(tmp_path, registries)

        assert resumed.active_team_name == "lopdev"
        assert resumed.active_agent == MANAGER
        assert resumed.attachment_restore_notice == ""


class TestTheSlotIsClosed:
    def test_agent_attach_is_refused_and_names_the_way_out(self, tmp_path, registries):
        _, teams = registries
        session = _session(tmp_path, registries)
        session.attach_team(teams.get_team_by_name("lopdev"))

        with pytest.raises(AgentSlotOwnedByTeam) as refusal:
            session.attach_agent_profile("scout")

        message = str(refusal.value)
        assert message == (
            "team lopdev owns this session: manager is the speaker, so /agent is "
            "closed. Run /team clear to detach the team first."
        )
        # Refused BEFORE resolution and before any mutation: the slot still holds
        # the manager, and no scout brief reached the tail.
        assert session.active_agent == MANAGER
        assert session.agent_brief == ""
        assert "<agent>" not in _tail(session)

    def test_an_unknown_name_is_refused_as_the_rule_not_as_a_typo(self, tmp_path, registries):
        """With a team attached the reason is the team, whatever was typed:
        reporting "no agent named 'nonsense'" would bury the actual rule."""
        _, teams = registries
        session = _session(tmp_path, registries)
        session.attach_team(teams.get_team_by_name("lopdev"))

        with pytest.raises(AgentSlotOwnedByTeam) as refusal:
            session.attach_agent_profile("nonsense")

        assert "no agent named" not in str(refusal.value)
        assert "/team clear" in str(refusal.value)

    def test_agent_clear_is_refused_for_the_same_reason(self, tmp_path, registries):
        """Clearing would leave the team attached with nobody named as the
        speaker, so the detach verb for that state is ``/team clear``.

        The sentence is pinned VERBATIM: it is the copy a user reads, and it has
        to name the team, the manager and the verb that actually moves the state
        in one grammatical line.
        """
        _, teams = registries
        session = _session(tmp_path, registries)
        session.attach_team(teams.get_team_by_name("lopdev"))

        with pytest.raises(AgentSlotOwnedByTeam) as refusal:
            session.clear_agent_profile()

        assert str(refusal.value) == (
            "team lopdev owns this session's profile (manager is the speaker), so "
            "there is nothing to detach here. Run /team clear to detach the team."
        )
        # Refused BEFORE mutating: the manager is still the speaker.
        assert session.active_agent == MANAGER

    def test_detaching_the_team_frees_the_slot(self, tmp_path, registries):
        """ "Detaching the team frees the agent slot" — the issue's own words,
        and the reason it cannot live only in the mutators that refuse."""
        _, teams = registries
        session = _session(tmp_path, registries)
        session.attach_team(teams.get_team_by_name("lopdev"))

        session.attach_team(None)

        assert session.active_team_name == ""
        assert session.active_agent == ""
        assert session.agent_brief == ""
        assert _tail(session) == "<skills/>"
        # And the ordinary verb works again.
        assert session.attach_agent_profile("scout") == "scout"
        assert "<agent>" in _tail(session)

    def test_clearing_a_team_that_is_not_attached_keeps_the_profile(self, tmp_path, registries):
        """Agent review + design round 1, D1: the detach verb is a TRUE no-op
        when no team is attached.

        It released the agent slot unconditionally, so a bare ``/team clear`` —
        the very command the refusal copy tells a user to run, and the
        counterpart of ``/agent clear`` — quietly dropped the profile they had
        attached, under a receipt that then read as if nothing had happened.
        The slot is released only when a team owned it.
        """
        session = _session(tmp_path, registries)
        assert session.attach_agent_profile("scout") == "scout"
        brief = session.agent_brief
        assert brief

        session.attach_team(None)

        assert session.active_agent == "scout"
        assert session.agent_brief == brief
        assert session.active_team_name == ""
        # The identity follows the slot: this is still scout's session.
        assert session.effective_identity["speaker"] == "scout"


class TestTheIdentityIsPublished:
    def test_no_attachment_is_an_empty_statement(self, tmp_path, registries):
        session = _session(tmp_path, registries)

        assert session.effective_identity == {"speaker": "", "team": "", "role_of_speaker": ""}

    def test_a_profile_is_the_speaker(self, tmp_path, registries):
        session = _session(tmp_path, registries)

        session.attach_agent_profile("scout")

        assert session.effective_identity == {
            "speaker": "scout",
            "team": "",
            "role_of_speaker": "",
        }

    def test_a_team_publishes_its_manager_as_the_speaker(self, tmp_path, registries):
        _, teams = registries
        session = _session(tmp_path, registries)

        session.attach_team(teams.get_team_by_name("lopdev"))

        assert session.effective_identity == {
            "speaker": MANAGER,
            "team": "lopdev",
            "role_of_speaker": "manager",
        }

    def test_a_nameless_team_is_still_a_team_in_force(self, tmp_path, registries):
        """Design round 1, D7: the rule is decided on a team being IN FORCE, not
        on its name resolving to something.

        A team whose name reads ``""`` (a reduced double, a malformed row) used
        to fall through to the profile branch, so a client could not tell it from
        a plain ``/agent`` attach while ``/agent`` was still refused. The
        authority is the bool, and the team name is only what it is painted as.
        """
        session = _session(tmp_path, registries)
        assert session.attach_agent_profile("scout") == "scout"

        session.attach_team(SimpleNamespace(name="", manager="manager"))

        identity = session.effective_identity
        assert identity["team"] == ""
        assert identity["role_of_speaker"] == "manager"
        assert identity["speaker"] == "manager"
        # The slot is still closed, which is the fact the triple must express.
        with pytest.raises(AgentSlotOwnedByTeam):
            session.attach_agent_profile("scout")

    def test_a_nameless_team_still_names_a_speaker(self, tmp_path, registries):
        """A reduced double must not produce a field that reads as "nobody":
        the team name is the fallback, and it is a true statement."""
        session = _session(tmp_path, registries)

        # A raw double, because the real ``Team`` model defaults ``manager`` to
        # a name — this is the reduced-facade case the fallback exists for.
        session.attach_team(SimpleNamespace(name="bare", manager=""))

        assert session.effective_identity["speaker"] == "bare"
        assert session.effective_identity["role_of_speaker"] == "manager"
        # And the slot is still the team's, so no profile can layer over it.
        with pytest.raises(AgentSlotOwnedByTeam):
            session.attach_agent_profile("scout")

    def test_the_frontend_state_carries_it_verbatim(self, tmp_path, registries):
        """The field clients read, not the session property: this is the surface
        the companion UI issue paints, so it is asserted on the wire model."""
        _, teams = registries
        session = _session(tmp_path, registries)
        session.attach_team(teams.get_team_by_name("lopdev"))

        session.refresh_frontend_state()
        state = session._frontend_state_store.state

        assert state.effective_identity == {
            "speaker": MANAGER,
            "team": "lopdev",
            "role_of_speaker": "manager",
        }
        assert state.active_agent == MANAGER
        assert state.active_team == "lopdev"


class TestTheLegacyPairMigrates:
    def test_a_stored_team_and_agent_resumes_as_the_team_manager(self, tmp_path, registries):
        """A sidecar written before this rule named both slots (the reporter's
        own session did). It must come back as ONE identity — the team's manager
        — with no "agent did not come back" notice, because nothing failed: the
        rule superseded the stored profile."""
        (tmp_path / "sess").mkdir(parents=True, exist_ok=True)
        write_session_attachment(tmp_path / "sess", team="lopdev", agent="scout", goal="")
        # The team was attached on THIS machine, so it carries the completed
        # local binding an explicit attach writes. This cell is about the
        # team/agent PAIR migrating to one identity, which still holds for a
        # bound session; a pair with NO binding is a name-only hint the restore
        # refuses with a notice (no name-only recovery), pinned in
        # test_remote_cold.py's name-only cell.
        from local_operator.network.move_team import authorize_named_team

        authorize_named_team(tmp_path, tmp_path / "sess", "lopdev")

        resumed = _session(tmp_path, registries)

        assert resumed.active_team_name == "lopdev"
        assert resumed.active_agent == MANAGER
        assert resumed.agent_brief == ""
        assert resumed.attachment_restore_notice == ""
        assert resumed._unresolved_agent == ""

    def test_a_live_profile_is_not_replaced_by_a_stale_stored_team(self, tmp_path, registries):
        """A sidecar left by the LAST life must not claim this one's slot.

        The live attach journals its own state, so the stale pair is gone from
        disk before any restore can read it: the property is that the ordinary
        verb stays ordinary, and no restore path can reach in and install a
        manager over a profile the operator just chose.
        """
        session = _session(tmp_path, registries)
        # The previous life left a pair on disk (the journal write below is the
        # ordinary one an attach makes, so nothing here is a special case)...
        write_session_attachment(tmp_path / "sess", team="lopdev", agent="scout", goal="")
        # ...and this life attaches a profile instead.
        session.attach_agent_profile("scout")

        assert session.active_team_name == ""
        assert session.active_agent == "scout"
        resumed = _session(tmp_path, registries)
        assert resumed.active_team_name == ""
        assert resumed.active_agent == "scout"


@pytest_asyncio.fixture
async def routed(tmp_path: Path, registries) -> Any:
    """The ROUTED handler over a REAL session — the seam a live terminal uses.

    ``/team`` and ``/agent`` are authoritative-session commands, so on every
    attached session the user's words reach ``ServingSessionHandle`` rather than
    the TUI-local handler. Driving the handle is therefore the difference
    between "the rule is implemented" and "the command the user types obeys it".
    """
    session = _session(tmp_path, registries)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        yield handle, session
    finally:
        await session.dispose()


@pytest_asyncio.fixture
async def routed_without_a_team_seam(tmp_path: Path, registries: Any) -> Any:
    """The ROUTED handler over a session that cannot attach — the viewer's shape.

    Same construction as ``routed``, with the attach seam REMOVED: the refusal
    cells below drive the one branch a real ``Session`` (LOCAL and fully
    equipped) can never reach. ``test_resumed_attachment.py``'s
    ``NoRunTeamSession`` is the follower-seam twin of this shape.
    """

    class NoRunTeamSession(Session):
        attach_team = None  # type: ignore[assignment]

    session = _session(tmp_path, registries, session_cls=NoRunTeamSession)
    handle = ServingSessionHandle(session, asyncio.get_running_loop(), cwd=str(tmp_path))
    try:
        yield handle, session
    finally:
        await session.dispose()


def _tui_owner(session: Session) -> SessionProtocol:
    # The headless owner exercises the real idle dispatch and bridge, not the
    # viewer-only methods (such as takeover) in the full frontend protocol.
    return cast("SessionProtocol", session)


def _headless_tui(session: Session, teams: TeamRegistry) -> OperatorApp:
    from local_operator.tui.app import OperatorApp

    # No Textual screen is mounted: only the two band paints are stubbed.
    # Routed dispatch and the owner session remain the production code.
    class HeadlessTui(OperatorApp):
        def _sync_team_band(self) -> None:
            pass

        def _sync_agent_band(self) -> None:
            pass

        def _team_registry(self) -> TeamRegistry:
            return teams

    owner = _tui_owner(session)

    async def factory() -> SessionProtocol:
        return owner

    app = HeadlessTui(factory, warm_session_imports=False)
    app._session = owner
    app._loop = asyncio.get_running_loop()
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["serving", "tui"])
async def test_phone_projection_tracks_idle_team_commands(host, routed, registries) -> None:
    from local_operator.mobile.daemon import _slash_receipt
    from local_operator.mobile.tui_handle import TuiSessionHandle
    from local_operator.mobile.types import (
        SessionProjection,
        SessionRecord,
        _projection_from_json,
    )

    serving, session = routed
    _, teams = registries
    # A reserved verb must be reachable as a literal without running promotion.
    teams.save_team(_team("promote"))
    app = _headless_tui(session, teams)
    handle = serving if host == "serving" else TuiSessionHandle(app)
    frames = []

    def push() -> None:
        frames.append(handle.session_projection_seed.to_json())

    async def run(args: str) -> tuple[str, str, bool]:
        if host == "serving":
            outcome = await serving.run_slash_authoritative("team", args, [])
        else:
            outcome = await app.run_slash_authoritative("team", args, [])
        return _slash_receipt(outcome, "team")

    unbound = {"speaker": "", "team": "", "role_of_speaker": ""}
    assert handle.session_projection_seed.to_json()["effective_identity"] == unbound
    unsubscribe = handle.subscribe(push)
    try:
        history = session.history()
        for args, expected in [("=lopdev", "lopdev"), ("=promote", "promote"), ("clear", "")]:
            assert (await run(args))[1:] == ("success", False)
            assert frames[-1]["effective_identity"] == (
                {"speaker": MANAGER, "team": expected, "role_of_speaker": "manager"}
                if expected
                else unbound
            )
            assert frames[-1]["session_id"] == session.session_id
            if expected:
                seen = frames[-1]["effective_identity"]
                assert (await run("=missing"))[1:] == ("neutral", True)
                assert frames[-1]["effective_identity"] == seen
        assert session.history() == history
        record = SessionRecord(17, "tui", session.session_id, "", "", "", 0, "")
        assert _projection_from_json(frames[-1], record).effective_identity == unbound
        older = SessionProjection(session_id=session.session_id, pid=0, kind="tui").to_json()
        assert "effective_identity" not in older
        assert "effective_identity" not in _projection_from_json(older, record).to_json()
    finally:
        unsubscribe()


@pytest.mark.asyncio
async def test_phone_rebind_keeps_history_but_not_the_former_owners_identity(registries) -> None:
    from local_operator.harness.types import Message
    from local_operator.mobile.auth import COOKIE_NAME, sign_cookie
    from local_operator.mobile.daemon import MobileDaemon, build_app
    from local_operator.mobile.tui_handle import TuiSessionHandle
    from local_operator.paths import config_dir
    from local_operator.session.runtime.server import RuntimeServer

    from ..mobile.test_phone_startup import session_stream_response

    _, teams = registries
    teams.save_team(_team("promote"))
    root = config_dir() / "sessions"
    old = _session(root, registries, session_id="previous")
    new = _session(root, registries, session_id="replacement")
    old_row = Message.user("Previous conversation", id="previous-user")
    await old._transcript.append_message(old_row)
    await new._transcript.append_message(Message.user("Replacement conversation", id="new-user"))
    app = _headless_tui(old, teams)
    handle = TuiSessionHandle(app)
    runtime = RuntimeServer(handle, kind="tui")
    daemon = MobileDaemon(port=0, password="pw")
    relay = build_app(daemon)

    async def seed(session: Session) -> dict[str, Any]:
        response = await session_stream_response(relay, session.session_id)
        assert response.status_code == 200
        async with aclosing(response.body_iterator) as stream:
            event = await anext(stream)
        data = next(line[6:] for line in event.splitlines() if line.startswith("data: "))
        return json.loads(data)

    async def command(client: httpx.AsyncClient, session: Session, args: str) -> httpx.Response:
        return await client.post(
            f"/api/sessions/{session.session_id}/command",
            json={"op": "slash_result", "command": "team", "args": args, "images": []},
        )

    await runtime.start_in_process()
    try:
        async with (
            asyncio.timeout(10),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=relay),
                base_url="http://fixture",
                cookies={COOKIE_NAME: sign_cookie("pw")},
            ) as client,
        ):
            await daemon._scan_once()
            entry = daemon.table.entries[runtime.record.pid]
            await entry.ready.wait()
            # Idle attachment changes bump the live epoch without adding rows,
            # so the former route will hit the retained payload after rebind.
            for args in ("=promote", "clear", "=lopdev"):
                receipt = await command(client, old, args)
                assert receipt.status_code == 200, receipt.text
                assert (receipt.json()["tone"], receipt.json()["refused"]) == ("success", False)
            # The snapshot ack follows the repaint on the same control socket.
            await daemon.request(entry.record.pid, "snapshot")
            live = await seed(old)
            assert live["session_id"] == old.session_id
            assert live["effective_identity"]["team"] == "lopdev"
            assert live["transcript"][0]["id"] == old_row.id
            assert "effective_identity" not in await seed(new)

            app._session = _tui_owner(new)
            handle.rebind()
            await daemon.request(entry.record.pid, "snapshot")
            # The scan reads the discovery FILE, which the runtime writes from its
            # own thread: the snapshot reply does not mean it is on disk yet.
            await record_settled(runtime)
            await daemon._scan_once()
            assert entry.record.session_id == new.session_id
            assert entry.record.pid == live["pid"]
            receipt = await command(client, new, "=promote")
            assert receipt.status_code == 200, receipt.text
            assert (receipt.json()["tone"], receipt.json()["refused"]) == ("success", False)
            await daemon.request(entry.record.pid, "snapshot")
            replacement = await seed(new)
            assert replacement["session_id"] == new.session_id
            assert replacement["effective_identity"] == {
                "speaker": MANAGER,
                "team": "promote",
                "role_of_speaker": "manager",
            }

            cached = daemon.session_projections[old.session_id]
            former = await seed(old)
            assert former["session_id"] == old.session_id
            assert "effective_identity" not in former
            assert former["version"] == cached.version >= live["version"]
            assert former["transcript"] == cached.to_json()["transcript"]
            assert cached.effective_identity == live["effective_identity"]
            assert daemon.session_projections[old.session_id] is cached
            history = await client.get(f"/api/sessions/{old.session_id}/history")
            assert history.status_code == 200, history.text
            assert [row["id"] for row in history.json()["entries"]] == [old_row.id]
            refused = await command(client, old, "clear")
            assert refused.status_code == 409, refused.text
            assert new.effective_identity == replacement["effective_identity"]
    finally:
        await daemon.close_phone_views()
        for task in daemon._dial_tasks.values():
            task.cancel()
        await asyncio.gather(*daemon._dial_tasks.values(), return_exceptions=True)
        await runtime.aclose()
        await new.dispose()
        await old.dispose()


@pytest.mark.asyncio
async def test_runtime_close_disposes_the_rebound_identity_observer(tmp_path, registries) -> None:
    from local_operator.mobile.tui_handle import TuiSessionHandle
    from local_operator.session.runtime.server import RuntimeServer

    _, teams = registries
    teams.save_team(_team("promote"))
    old = _session(tmp_path, registries, session_id="previous")
    new = _session(tmp_path, registries, session_id="replacement")
    app = _headless_tui(old, teams)
    handle = TuiSessionHandle(app)
    runtime = RuntimeServer(handle, kind="tui")
    old_observers = old._frontend_state_store._internal_subscribers
    new_observers = new._frontend_state_store._internal_subscribers
    old_baseline, new_baseline = set(old_observers), set(new_observers)
    try:
        await runtime.start_in_process()
        assert old_observers > old_baseline
        app._session = _tui_owner(new)
        handle.rebind()
        assert old_observers == old_baseline
        assert new_observers > new_baseline
        await app.run_slash_authoritative("team", "=promote", [])
        projection = handle.session_projection_seed
        assert projection.effective_identity == {
            "speaker": MANAGER,
            "team": "promote",
            "role_of_speaker": "manager",
        }
        version, identity = projection.version, projection.effective_identity
        await runtime.aclose_remote()
        await app.run_slash_authoritative("team", "=lopdev", [])
        assert new.effective_identity["team"] == "lopdev"
        assert (new_observers, projection.version, projection.effective_identity) == (
            new_baseline,
            version,
            identity,
        )
    finally:
        await runtime.aclose()
        await new.dispose()
        await old.dispose()


class TestTheRoutedCommands:
    @pytest.mark.asyncio
    async def test_slash_team_claims_the_slot(self, routed) -> None:
        handle, session = routed

        outcome = await handle.run_slash_authoritative("team", "lopdev", [])

        assert outcome["kind"] == "notice"
        assert "lopdev" in outcome["text"]
        assert session.active_agent == MANAGER

    @pytest.mark.asyncio
    async def test_slash_agent_is_refused_with_the_teams_sentence(self, routed) -> None:
        handle, session = routed
        await handle.run_slash_authoritative("team", "lopdev", [])

        outcome = await handle.run_slash_authoritative("agent", "scout", [])

        assert outcome["kind"] == "notice"
        assert outcome["style"] == "warning"
        assert "team lopdev" in outcome["text"]
        assert "/team clear" in outcome["text"]
        assert session.active_agent == MANAGER

    @pytest.mark.asyncio
    async def test_slash_agent_refusal_degrades_with_no_manager_to_name(self, routed) -> None:
        """The middle clause the contract comment labels unpinned, pinned here.

        A reduced team double cannot name a manager, and the refusal states the
        rule without claiming a speaker this device cannot know — the fallback
        arm of ``team_owns_the_agent_slot_message``. Driven through the ROUTED
        seam, so the copy a live terminal prints is pinned, not only the
        exception the session raised.
        """
        handle, session = routed
        # A raw double, because the real ``Team`` model rejects an empty manager
        # — the reduced-facade case the fallback exists for.
        session.attach_team(SimpleNamespace(name="bare", manager=""))

        outcome = await handle.run_slash_authoritative("agent", "scout", [])

        assert outcome["kind"] == "notice"
        assert outcome["style"] == "warning"
        assert outcome["text"] == (
            "team bare owns this session: its manager is the speaker, so /agent is "
            "closed. Run /team clear to detach the team first."
        )

    @pytest.mark.asyncio
    async def test_slash_agent_clear_is_refused_the_same_way(self, routed) -> None:
        handle, session = routed
        await handle.run_slash_authoritative("team", "lopdev", [])

        outcome = await handle.run_slash_authoritative("agent", "clear", [])

        assert outcome["style"] == "warning"
        assert "/team clear" in outcome["text"]
        assert session.active_agent == MANAGER

    @pytest.mark.asyncio
    async def test_slash_team_clear_detaches_and_frees_the_slot(self, routed) -> None:
        handle, session = routed
        await handle.run_slash_authoritative("team", "lopdev", [])

        outcome = await handle.run_slash_authoritative("team", "clear", [])

        assert outcome["kind"] == "notice"
        # The EXACT routed literal, not a substring (agent review round 3,
        # NIT-1): this sentence has two producers (here and the TUI-local
        # ``notice``), and a drift in this half was invisible while only the TUI
        # producer was pinned.
        assert outcome["text"] == "no team active; this session uses its base instructions."
        assert session.active_team_name == ""
        assert session.active_agent == ""
        # And the slot is genuinely usable again through the same seam.
        outcome = await handle.run_slash_authoritative("agent", "scout", [])
        assert session.active_agent == "scout"
        assert outcome["kind"] == "notice"

    @pytest.mark.asyncio
    async def test_slash_team_clear_with_no_team_keeps_the_profile(self, routed) -> None:
        """The routed half of D1: the receipt names what happened and the profile
        survives — ``/team clear`` is the verb the refusal copy teaches, so it may
        not be the one that silently drops the profile."""
        handle, session = routed
        await handle.run_slash_authoritative("agent", "scout", [])

        outcome = await handle.run_slash_authoritative("team", "clear", [])

        assert outcome["kind"] == "notice"
        assert outcome["text"] == (
            "no team is attached; scout is still this session's speaker, so nothing "
            "was detached. Run /agent clear to drop it."
        )
        assert session.active_agent == "scout"

    @pytest.mark.asyncio
    async def test_slash_team_clear_with_nothing_attached_is_the_bare_no_op(self, routed) -> None:
        """The contract's bare no-op receipt, pinned on the routed host.

        No team and no profile: the verb moved nothing, and the sentence says
        exactly that — no clause about a surviving speaker because there is
        nobody to name — and the ``team_attached`` data rides it so the follower
        host's band keys stay in agreement with this one.
        """
        handle, _ = routed

        outcome = await handle.run_slash_authoritative("team", "clear", [])

        assert outcome["kind"] == "notice"
        assert outcome["style"] == "info"
        assert outcome["text"] == "no team is attached, so nothing was detached."
        assert outcome["data"] == {
            "type": "team_attached",
            "team": "",
            "manager": "",
            "request": "",
        }

    @pytest.mark.asyncio
    async def test_slash_agent_clear_receipt_is_pinned_on_the_routed_host(self, routed) -> None:
        """The other two-producer mirror this change touches (agent review round 3,
        NIT-1): the agent-clear sentence was pinned on neither host, so a drift
        between the TUI-local ``notice`` and the routed ``SlashResult`` was
        invisible.

        Both copies live in different files (``tui/app.py``, ``serving.py``) and
        say the same words; this cell owns the routed one so the two cannot
        disagree silently.
        """
        handle, session = routed
        assert session.attach_agent_profile("scout") == "scout"

        outcome = await handle.run_slash_authoritative("agent", "clear", [])

        assert outcome["kind"] == "notice"
        assert outcome["text"] == "no agent active; this session uses its base instructions"
        assert session.active_agent == ""

    @pytest.mark.asyncio
    async def test_slash_team_switch_names_the_displaced_team(self, routed, registries) -> None:
        """Design round 1, D5: switching teams displaces a TEAM's manager, not a
        profile, and the clause must not name a profile that never existed."""
        handle, session = routed
        agents, teams = registries
        # The manager must be a real definition: an attach now snapshots the
        # manager's profile and refuses a team whose manager is unavailable
        # ("manager definition 'lead' is unavailable"), rather than attaching a
        # team that cannot say who speaks for it.
        from local_operator.agents import AgentEditFields

        agents.create_agent(AgentEditFields(**{"name": "lead", "tags": ["role"]}))
        teams.save_team(_team("pod", manager="lead"))
        await handle.run_slash_authoritative("team", "lopdev", [])

        outcome = await handle.run_slash_authoritative("team", "pod", [])

        assert outcome["text"].endswith(" Replaced team lopdev's manager; lead now speaks.")
        assert session.active_agent == "lead"
        assert session.active_team_name == "pod"

    @pytest.mark.asyncio
    async def test_slash_team_clear_with_a_request_is_a_mistyped_attach(self, routed) -> None:
        """Only the bare verb detaches — ``/team clear <text>`` stays a lookup
        of a team named ``clear``, exactly as ``/agent clear <text>`` does."""
        handle, session = routed
        await handle.run_slash_authoritative("team", "lopdev", [])

        outcome = await handle.run_slash_authoritative("team", "clear fix this", [])

        assert "no team named" in outcome["text"]
        assert session.active_team_name == "lopdev"

    @pytest.mark.asyncio
    async def test_slash_team_announces_the_profile_it_replaced(self, routed) -> None:
        """Issue #2014 + the UI lane (companion #866): the drop is ANNOUNCED.

        Attaching a team claims the agent slot, so a profile the user chose is
        replaced. A persona that vanishes without a word is the confusion this
        rule exists to remove, and the desktop half of this change tells users the
        runtime says so — so the clause is pinned BYTE FOR BYTE here, and built by
        the one shared builder (``teams.replaced_profile_clause``) in all three
        seams that paint a team receipt.
        """
        handle, session = routed
        await handle.run_slash_authoritative("agent", "scout", [])
        assert session.active_agent == "scout"

        outcome = await handle.run_slash_authoritative("team", "lopdev", [])

        assert outcome["text"].endswith(" Replaced profile scout; manager now speaks.")
        assert session.active_agent == MANAGER

    @pytest.mark.asyncio
    async def test_slash_team_with_no_manager_omits_the_speaker_tail(
        self, routed, registries, monkeypatch
    ) -> None:
        """The clause's no-manager half the contract labels unpinned, pinned here.

        A team that cannot name a manager (a reduced double) still replaces the
        profile, and the clause names what was displaced without claiming a
        speaker — the ``; … now speaks`` half is OMITTED, not emptied, so the
        receipt ends on the bare statement about the profile.
        """
        handle, session = routed
        await handle.run_slash_authoritative("agent", "scout", [])
        assert session.active_agent == "scout"

        # The reduced-facade case ``teams.replaced_profile_clause`` documents:
        # the real ``Team`` model rejects an empty manager, so the registry
        # answers a raw double for this one lookup.
        _, teams = registries
        monkeypatch.setattr(
            teams,
            "get_team_by_name",
            lambda name: SimpleNamespace(name="pod", manager="", label=""),
        )

        outcome = await handle.run_slash_authoritative("team", "pod", [])

        assert outcome["kind"] == "notice"
        assert outcome["text"].endswith(" Replaced profile scout.")
        # OMITTED entirely — the emptied half (``; .``) would be a different,
        # broken receipt.
        assert "now speaks" not in outcome["text"]
        assert session.active_team_name == "pod"

    @pytest.mark.asyncio
    async def test_slash_team_announces_nothing_when_nothing_was_replaced(self, routed) -> None:
        """No clause when there was no profile to replace — a notice that fires
        on every attach is noise, and noise is how a real replacement gets read
        as boilerplate."""
        handle, _ = routed

        outcome = await handle.run_slash_authoritative("team", "lopdev", [])

        assert "Replaced profile" not in outcome["text"]

    @pytest.mark.asyncio
    async def test_slash_team_clear_refusal_names_what_the_session_can_do(
        self, routed_without_a_team_seam
    ) -> None:
        """The routed half of the no-team detach refusal, byte-pinned.

        M12 follow-up (#2072/#2078): this copy had drifted to "this session
        cannot run a team" while the CONTRACT sentence — held by
        ``tui/app.py::_team_detach_receipt`` and shared by the TUI-local
        handler and the follower seam (whose half is pinned in
        ``test_resumed_attachment.py``) — states what the session CAN do. A
        mutation of this routed copy reddened NOTHING across #2072's sweep, so
        this cell owns the routed half and the two cannot drift apart silently.
        """
        handle, _ = routed_without_a_team_seam

        outcome = await handle.run_slash_authoritative("team", "clear", [])

        assert outcome["kind"] == "notice"
        assert outcome["style"] == "warning"
        assert outcome["text"] == (
            "this session can list and chart teams, but not run one, "
            "so there is no team to detach"
        )
        # A refusal must not be published as a detach: no ``data`` rides it.
        assert outcome["data"] == {}

    @pytest.mark.asyncio
    async def test_slash_team_attach_refusal_names_what_the_session_can_do(
        self, routed_without_a_team_seam
    ) -> None:
        """The routed attach refusal, aligned to the TUI-local sentence (M12).

        The attach-half twin of the cell above: this copy and the follower seam
        in ``tui/app.py`` said "this session cannot run a team. /team chart …"
        where the local handler says what the session can do — the same drift
        shape, routed for this follow-up's scope in #2072's thread. The
        follower half is pinned in ``test_resumed_attachment.py``.
        """
        handle, _ = routed_without_a_team_seam

        outcome = await handle.run_slash_authoritative("team", "lopdev", [])

        assert outcome["kind"] == "notice"
        assert outcome["style"] == "warning"
        assert outcome["text"] == (
            "this session can list and chart teams, but not run one. "
            "/team chart <name> shows a roster"
        )
        assert outcome["data"] == {}
