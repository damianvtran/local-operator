"""Canonical catalogue and authoring parity without a runtime or legacy chat row."""

import json
import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.agent_profiles import resolve_profile_or_specialist
from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.config import ConfigManager
from local_operator.env import EnvConfig
from local_operator.resume import SessionRow, read_session_attachment
from local_operator.server.routes import (
    capabilities,
    desktop_profiles,
    desktop_sessions,
)
from local_operator.session.catalog import CatalogEntry, load_catalog
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry

pytestmark = pytest.mark.asyncio


def mutation(**fields):
    return {"request_id": str(uuid.uuid4()), **fields}


@pytest_asyncio.fixture
async def api(tmp_path: Path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("CMUX_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOP_LANG", "en")
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", "canonical-profile-test")
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    # The real app sets this at startup (server/app.py) and the sync route's
    # hub arm reads it for the API root, so the fixture mirrors production
    # rather than leaving one dependency to blow up only on that route.
    app.state.env_config = EnvConfig()
    app.include_router(desktop_profiles.router)
    app.include_router(desktop_sessions.router)
    app.include_router(capabilities.router)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": "Bearer canonical-profile-test"},
    ) as client:
        yield client, tmp_path
    if hasattr(app.state, "desktop_sessions"):
        await app.state.desktop_sessions.close()


async def test_role_suggestion_is_read_only_in_desktop_and_projects_effective_model(
    api, monkeypatch
):
    from local_operator.harness.types import ModelSpec
    from local_operator.model.configure import ModelSelectionRefused
    from local_operator.tools.agent_tool import execute_agent
    from tests.unit.session.test_account_profile_consent import Gate, _context, _session

    client, root = api
    refused_create = await client.post(
        "/v1/desktop/profiles",
        json=mutation(name="blocked", description="No.", instructions="No.", suggested_model=None),
    )
    assert refused_create.status_code == 422
    assert AgentRegistry(root).get_agent_by_name("blocked") is None
    created = await client.post(
        "/v1/desktop/profiles",
        json=mutation(name="role-test", description="Reviews.", instructions="Review."),
    )
    assert created.status_code == 200, created.text
    path = "/v1/desktop/profiles/role-test"
    denied = await client.patch(
        path,
        json=mutation(suggested_model="test/not-authorized"),
        headers={"Authorization": "Bearer wrong"},
    )
    assert denied.status_code == 401
    original = (await client.get(path)).json()["result"]
    revision = original["definition_revision"]
    for expected_revision in ({}, {"expected_definition_revision": revision}):
        refused = await client.patch(
            path,
            json=mutation(
                description="Must not apply.",
                suggested_model={"input": "DO-NOT-ECHO"},
                suggested_effort="high",
                **expected_revision,
            ),
        )
        assert refused.status_code == 422 and "DO-NOT-ECHO" not in refused.text
        assert refused.json()["detail"] == {
            "code": "profile_routing_read_only",
            "tool": "agent",
            "operation": "update",
            "approval_required": True,
        }
        assert (await client.get(path)).json()["result"] == original

    agents = AgentRegistry(root)
    stores = {
        "agents": agents,
        "teams": TeamRegistry(root),
        "session_dir": root / "sessions" / "edit",
    }
    gate = Gate()
    session = _session(stores, gate=gate)
    try:
        ctx = _context(session, stores)
        args = dict(
            op="update",
            name="role-test",
            scope="global",
            suggested_model="noop/local-route",
            suggested_effort="high",
        )
        saved = await execute_agent("save", args, None, None, ctx)
        assert not saved.is_error and saved.details is not None, saved.content
        backup_id = saved.details["backup_id"]
        stored = (await client.get(path)).json()["result"]
        assert (stored["suggested_model"], stored["suggested_effort"]) == (
            "test/local-route",
            "high",
        )
        reverted = await execute_agent(
            "revert", {"op": "revert", "backup_id": backup_id}, None, None, ctx
        )
        assert not reverted.is_error, reverted.content
        assert (await client.get(path)).json()["result"]["definition_revision"] == revision
        again = await execute_agent("save-again", args, None, None, ctx)
        assert not again.is_error, again.content
        assert len(gate.cards) == 3
    finally:
        await session.dispose()
    omitted = await client.patch(path, json=mutation(description="New description."))
    assert omitted.status_code == 200
    stored = (await client.get(path)).json()["result"]
    assert (stored["suggested_model"], stored["suggested_effort"]) == ("test/local-route", "high")

    teams = TeamRegistry(root)
    teams.create_team(
        TeamEditFields(
            name="team-suggest", manager="manager", members=[TeamMember(role="role-test")]
        )
    )
    spec = ModelSpec(provider="test", model_id="local-route", reasoning_efforts=("low", "high"))
    monkeypatch.setattr(
        "local_operator.mobile.peer_model.validate_peer_selection", lambda *args: spec
    )
    report = "/v1/desktop/teams/team-suggest/effective"
    response = await client.get(report)
    assert response.status_code == 200, response.text
    member = response.json()["result"]["members"][0]
    assert member["model"] == {
        "value": "test/local-route",
        "source": "session",
        "selection_source": "role_suggestion",
    }
    assert member["effort"] == {
        "value": "high",
        "requested": "high",
        "source": "model_default",
        "selection_source": "role_suggestion",
    }

    def unavailable(*args):
        raise ModelSelectionRefused(
            "provider_unusable", "do not put raw exception text on the wire"
        )

    monkeypatch.setattr("local_operator.mobile.peer_model.validate_peer_selection", unavailable)
    member = (await client.get(report)).json()["result"]["members"][0]
    assert member["available"] and member["model"]["value"] is None
    assert member["suggestion_status"] == "provider_unusable" and member["effort"]["value"] is None
    refused_clear = await client.patch(path, json=mutation(suggested_model="inherit"))
    assert refused_clear.status_code == 422
    assert (await client.get(path)).json()["result"]["suggested_model"] == "test/local-route"


async def test_corrupt_installed_profile_cannot_fall_back_during_read_or_start(api):
    from local_operator.agent_profiles import install_seed
    from local_operator.resume import write_session_attachment
    from local_operator.session.errors import ProfileRegistryUnavailable
    from tests.unit.session.test_attachment_persistence import _session

    client, root = api
    registry = AgentRegistry(root)
    installed = install_seed("reviewer", registry=registry, scope="global")
    assert installed is not None and installed[0].agent_id is not None
    path = root / "agents" / installed[0].agent_id / "agent.yml"
    original = path.read_text()
    path.write_text("invalid: [")
    result = await client.get("/v1/desktop/profiles/reviewer")
    assert result.status_code == 409
    assert result.json()["detail"]["code"] == ProfileRegistryUnavailable.code
    create = await client.post(
        "/v1/desktop/sessions",
        json=mutation(cwd=str(root), target={"kind": "agent", "name": "reviewer"}),
    )
    assert create.status_code == 409
    write_session_attachment(root / "sess", agent="reviewer", team="", goal="")
    resumed = _session(root, (AgentRegistry(root), TeamRegistry(root)))
    assert resumed.active_agent == "" and resumed._unresolved_agent == "reviewer"
    assert "No packaged profile was substituted" in resumed.attachment_restore_notice
    path.write_text(original)
    assert resumed.attach_agent_profile("reviewer") == "reviewer"
    await resumed.dispose()


async def test_repair_resolves_edited_definition_and_keeps_the_durable_goal(api):
    """The prescribed recovery must not stamp packaged text nor erase the goal.

    Both halves are one user story: corruption is repaired on disk, the user runs
    ``/agent``, and the very next turn must carry THEIR instructions while the
    goal they authored survives the round trip.
    """
    from local_operator.agent_profiles import install_seed
    from local_operator.resume import read_session_attachment, write_session_attachment
    from tests.unit.session.test_attachment_persistence import _session

    client, root = api
    registry = AgentRegistry(root)
    installed = install_seed("reviewer", registry=registry, scope="global")
    assert installed is not None and installed[0].agent_id is not None
    # Edited through the real PATCH route, so the fixture cannot diverge from
    # how an operator actually customises an installed role.
    edited = await client.patch(
        "/v1/desktop/profiles/reviewer", json=mutation(instructions="EDITED_ONLY_MARKER")
    )
    assert edited.status_code == 200
    path = root / "agents" / installed[0].agent_id / "agent.yml"
    original = path.read_text()
    write_session_attachment(root / "sess", agent="reviewer", team="", goal="Keep this goal")
    path.write_text("invalid: [")

    resumed = _session(root, (AgentRegistry(root), TeamRegistry(root)))
    # R4: the goal is independent of the profile slot, so a rejected profile
    # restore must not discard it (the repair below would then journal "").
    assert resumed.goal == "Keep this goal"
    assert resumed.active_agent == ""

    path.write_text(original)
    assert resumed.attach_agent_profile("reviewer") == "reviewer"
    # R1: resolution after repair must use the INSTALLED definition, never the
    # same-named packaged seed reached through a stale tolerant snapshot.
    assert "EDITED_ONLY_MARKER" in resumed._goal_state.agent_brief
    durable = read_session_attachment(root / "sess")
    assert durable is not None and durable.goal == "Keep this goal"
    await resumed.dispose()


async def test_ranked_page_prefix_preserves_old_unseen_title_and_mtime(api):
    from local_operator.harness.types import Message
    from local_operator.session.attention import AttentionStore
    from local_operator.session.transcript import Transcript

    client, root = api
    for number in range(1, 5):
        path = root / "sessions" / f"{number:012x}"
        transcript = Transcript(path)
        await transcript.append_message(Message.user(f"Conversation {number}"))
        transcript_path = path / "transcript.jsonl"
        os.utime(transcript_path, (1000 + number, 1000 + number))
    AttentionStore(root / "attention.db").publish(
        "session/000000000001", str(uuid.uuid4()), "anchor", "complete"
    )
    marker = root / "sessions" / "000000000001" / "desktop.json"
    marker.write_text('{"cwd":"/tmp","version":1}')
    os.utime(marker, (100, 100))
    full = (await client.get("/v1/desktop/sessions")).json()["result"]["sessions"]
    page = (await client.get("/v1/desktop/sessions?limit=1")).json()["result"]
    assert page["truncated"] and page["sessions"] == full[:1]
    assert page["sessions"][0]["id"] == "000000000001"
    assert page["sessions"][0]["name"] == "Conversation 1"
    assert page["sessions"][0]["mtime"] == 1001


async def test_known_admission_rejection_survives_attach_decoder_and_http_boundary():
    from fastapi import HTTPException

    from local_operator.mobile.attach_client import AttachClient
    from local_operator.server.routes.desktop_sessions import errors
    from local_operator.session.errors import AttachmentUnavailable

    client = object.__new__(AttachClient)
    # The ladder takes its request now: it logs the route and the volume the
    # store lives on when it refuses.
    request = cast(
        Any,
        SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace()),
            method="POST",
            url=SimpleNamespace(path="/v1/desktop/sessions/abc/messages"),
            path_params={"session_id": "abc"},
        ),
    )

    async def frame(*args, **kwargs):
        return {
            "op": "error",
            "error_code": AttachmentUnavailable.code,
            "message": "never expose owner-supplied prose",
        }

    client._request_frame = frame
    with pytest.raises(HTTPException) as caught:
        async with errors(request):
            await client.request_ack_with_duplicate("prompt")
    assert caught.value.status_code == 409
    assert caught.value.detail == {
        "code": AttachmentUnavailable.code,
        "params": {"error": str(AttachmentUnavailable())},
        "text": str(AttachmentUnavailable()),
    }


async def test_install_specialist_name_collision_is_actionable_conflict(api):
    client, _ = api
    result = await client.post(
        "/v1/desktop/profiles",
        json=mutation(
            name="scout",
            kind="specialist",
            description="Custom scout",
            instructions="Keep my instructions.",
        ),
    )
    assert result.status_code == 200
    conflict = await client.post("/v1/desktop/profiles/install", json=mutation(name="scout"))
    assert conflict.status_code == 409
    # E2a: the refusal is the message envelope; the sentence rides `text`.
    assert "name belongs to another agent" in conflict.json()["detail"]["text"]
    assert (await client.get("/v1/desktop/profiles/scout")).json()["result"][
        "instructions"
    ] == "Keep my instructions."


async def test_install_reports_whether_it_wrote_or_found_the_profile(api):
    """One field, and the install-all shortcut cannot be written without it.

    ``install_seed`` knows whether it wrote a row or found one, and the route
    used to throw that away, so a loop over the built-ins could not report
    "6 installed, 2 already present" honestly (contract §5.6). The read routes
    deliberately do NOT carry the field: a GET is not an install, and a client
    that saw it there would eventually read it as meaning something.
    """

    client, _ = api
    first = await client.post("/v1/desktop/profiles/install", json=mutation(name="reviewer"))
    assert first.status_code == 200, first.text
    assert first.json()["result"]["already_installed"] is False

    # The second call is the idempotent branch: the SAME row, untouched, and
    # honest about having written nothing. Reporting "installed" here is the
    # misreport a user acts on ("I re-installed it, so the packaged guidance is
    # back") even though their own edited prompt is what a launch will run.
    second = await client.post("/v1/desktop/profiles/install", json=mutation(name="reviewer"))
    assert second.status_code == 200, second.text
    assert second.json()["result"]["already_installed"] is True
    assert second.json()["result"]["agent_id"] == first.json()["result"]["agent_id"]

    detail = await client.get("/v1/desktop/profiles/reviewer")
    assert "already_installed" not in detail.json()["result"]
    catalogue = await client.get("/v1/desktop/profiles")
    rows = catalogue.json()["result"]["profiles"]
    assert rows and all("already_installed" not in row for row in rows)


async def test_catalogue_is_authenticated_and_never_allocates(api):
    client, root = api
    denied = await client.get("/v1/desktop/profiles", headers={"Authorization": "Bearer wrong"})
    assert denied.status_code == 401
    response = await client.get("/v1/desktop/profiles")
    assert response.status_code == 200, response.text
    rows = response.json()["result"]["profiles"]
    assert any(row["name"] == "reviewer" and row["source"] == "builtin" for row in rows)
    assert all("instructions" not in row for row in rows)
    assert not list((root / "sessions").glob("*"))
    features = (await client.get("/v1/capabilities")).json()["result"]["features"]
    # 3 advertises the /warm route. The renderer reads this exact number to
    # decide whether to warm at all, so a bump that forgets to land here is a
    # feature no client can ever discover.
    assert features["session_catalogue"] == 3
    # Content search is advertised as its OWN version rather than a bump of the
    # catalogue: a client can render a catalogue perfectly well against a
    # backend without the search route, so gating the list on it would hide a
    # working surface because a newer one is missing.
    assert features["session_search"] == 1
    # The run sidebar's child reader (design § 9.2): its own key because the
    # roster and the to-dos ship with the renderer and work against any
    # backend, so only the reader may be gated on the capability.
    assert features["subagent_transcript"] == 1


async def test_install_edit_preserves_policy_and_provenance(api):
    client, root = api
    installed = await client.post("/v1/desktop/profiles/install", json=mutation(name="reviewer"))
    assert installed.status_code == 200, installed.text
    before = installed.json()["result"]
    edited = await client.patch(
        "/v1/desktop/profiles/reviewer", json=mutation(instructions="Review carefully.")
    )
    assert edited.status_code == 200, edited.text
    current = edited.json()["result"]
    assert current["source"] == "installed"
    assert current["tools"] == before["tools"]
    assert current["delegate"] == before["delegate"]
    assert "instructions" in current["divergent_fields"]
    again = await client.post("/v1/desktop/profiles/install", json=mutation(name="reviewer"))
    assert again.json()["result"]["instructions"] == "Review carefully."
    kind, profile, _, _ = resolve_profile_or_specialist("reviewer", registry=AgentRegistry(root))
    assert kind == "role" and profile is not None and profile.instructions == "Review carefully."


async def test_desktop_prompt_edit_proves_a_cold_team_continuation(api):
    from local_operator.definition_transaction import agent_image
    from local_operator.profile_proposals import desktop_prose_preimages
    from tests.unit.network.test_move_parity import _session_with_stored_attachment

    client, root = api
    # Older role rows are recognized by their tags and can have no categories.
    agents = AgentRegistry(root)
    lead = agents.create_agent(
        AgentEditFields.model_validate(
            {"name": "receipt-lead", "tags": ["role", "tools:read"], "categories": []}
        )
    )
    agents.set_agent_system_prompt(lead.id, "Original briefing.")
    before = agent_image(agents, lead.name)
    assert before is not None
    team = TeamRegistry(root).create_team(
        TeamEditFields(
            name="receipt-team", manager="receipt-lead", members=[TeamMember(role="receipt-lead")]
        )
    )
    owner, _ = _session_with_stored_attachment(root, scoped_profiles=True)
    owner.attach_team(team)
    await owner.dispose()
    path = "/v1/desktop/profiles/receipt-lead"
    rejected = await client.patch(
        path,
        json=mutation(instructions="Unauthorized text."),
        headers={"Authorization": "Bearer wrong"},
    )
    assert rejected.status_code == 401
    assert agent_image(agents, lead.name) == before
    revision = (await client.get(path)).json()["result"]["definition_revision"]
    saved = await client.patch(
        path,
        json=mutation(
            instructions="Approved editor briefing.", expected_definition_revision=revision
        ),
    )
    assert saved.status_code == 200, saved.text
    current = agent_image(agents, lead.name)
    assert current == {**before, "instructions": "Approved editor briefing."}
    assert list(desktop_prose_preimages(root, current)) == [("Original briefing.", "")]
    (journal,) = (root / "profile-transactions").glob("desktop-instructions-*.json")
    complete = journal.read_bytes()
    incomplete = json.loads(complete)
    incomplete["state"] = "prepared"
    journal.write_text(json.dumps(incomplete))
    assert not list(desktop_prose_preimages(root, current))
    journal.write_bytes(complete)
    resumed, stream = _session_with_stored_attachment(root, team=team.name, scoped_profiles=True)
    try:
        assert resumed.active_team_name == team.name, resumed.attachment_restore_notice
        await resumed.prompt("Continue existing team")
        assert "Approved editor briefing." in stream.requests[0].model_dump_json()
    finally:
        await resumed.dispose()
    broader = await client.patch(
        path,
        json=mutation(
            instructions="Broader edit.", description="Also changed tools.", tools=["grep"]
        ),
    )
    assert broader.status_code == 200, broader.text
    current = agent_image(agents, "receipt-lead")
    assert current is not None and not list(desktop_prose_preimages(root, current))
    refused, stream = _session_with_stored_attachment(root, team=team.name, scoped_profiles=True)
    try:
        assert refused.active_team is None and refused.attachment_restore_notice
        assert not stream.requests
    finally:
        await refused.dispose()


@pytest.mark.parametrize(
    "case",
    [
        "intact",
        "missing",
        "modified",
        "autonomous",
        "unattributed",
        "widened-peer",
        "proposal-first",
        "proposal-last",
    ],
)
@pytest.mark.parametrize("change_prompt", [False, True], ids=["description", "both"])
async def test_desktop_prose_edits_chain_only_across_exact_receipts(api, case, change_prompt):
    from local_operator import profile_approval, profile_proposals
    from local_operator.definition_transaction import agent_image
    from local_operator.network.move_team import LOCAL_BINDING_NAME
    from tests.unit.network.test_move_parity import _session_with_stored_attachment

    client, root = api
    agents = AgentRegistry(root)
    lead = agents.create_agent(
        AgentEditFields.model_validate(
            {
                "name": "chain-lead",
                "description": "Original routing text.",
                "tags": ["role", "tools:read"],
                "categories": [],
            }
        )
    )
    agents.set_agent_system_prompt(lead.id, "Original chain briefing.")
    original = agent_image(agents, lead.name)
    assert original is not None
    peer = agents.create_agent(
        AgentEditFields.model_validate({"name": "chain-reviewer", "tags": ["role", "tools:read"]})
    )
    agents.set_agent_system_prompt(peer.id, "Review only.")
    teams = TeamRegistry(root)
    remaining = [TeamMember(role=name) for name in (lead.name, peer.name)]
    team = teams.create_team(
        TeamEditFields(
            name="chain-team", manager=lead.name, members=[*remaining, TeamMember(role="retired")]
        )
    )
    owner, stream = _session_with_stored_attachment(root, scoped_profiles=True)
    owner.attach_team(team)
    await owner.prompt("An earlier turn")
    assert "Original chain briefing." in stream.requests[0].model_dump_json()
    await owner.dispose()
    binding = root / "sessions" / owner.session_id / LOCAL_BINDING_NAME
    saved_binding = binding.read_bytes()
    if change_prompt:
        # A proven local roster contraction already composes with prompt
        # receipts. It must neither drop the proof nor widen the surviving slot.
        teams.update_team(team.id, TeamEditFields(members=remaining))
    if case == "widened-peer":
        agents.update_agent(
            peer.id, AgentEditFields.model_validate({"tags": ["role", "tools:read,browser"]})
        )

    path = "/v1/desktop/profiles/chain-lead"
    revision = (await client.get(path)).json()["result"]["definition_revision"]
    middle = "Intermediate briefing."

    def apply_instruction_proposal(text: str, actor: str) -> None:
        before = profile_approval.snapshot(root, "agent", lead.id)
        assert before is not None
        proposal = profile_proposals.file(
            root,
            profile_kind="agent",
            operation="update",
            target_id=lead.id,
            name=lead.name,
            before=before,
            after={**before, "instructions": text},
            session_id="test-owner",
        )
        profile_proposals.apply(root, proposal["id"], actor=actor)

    if case in {"autonomous", "proposal-first"}:
        apply_instruction_proposal(
            middle, "desktop" if case == "proposal-first" else "agent:test-owner"
        )
    elif case == "unattributed":
        # Keep the original instructions: a valid later receipt must still
        # prove the actual historical description, not just a matching prompt.
        agents.update_agent(
            lead.id, AgentEditFields.model_validate({"description": "Unattributed routing text."})
        )
        middle = original["instructions"]
    else:
        first = await client.patch(
            path, json=mutation(instructions=middle, expected_definition_revision=revision)
        )
        assert first.status_code == 200, first.text
        assert agent_image(agents, lead.name) == {**original, "instructions": middle}
        (journal,) = (root / "profile-transactions").glob("desktop-instructions-*.json")
        # The old on-disk receipt remains usable in the middle of a newer chain.
        assert json.loads(journal.read_bytes())["binding"]["kind"] == "agent-instructions"
        if case == "missing":
            journal.unlink()
        elif case == "modified":
            record = json.loads(journal.read_bytes())
            record["before_image"]["row"]["description"] = "Wrong historical routing text."
            journal.write_text(json.dumps(record))

    stale = await client.patch(
        path, json=mutation(instructions="Stale write.", expected_definition_revision=revision)
    )
    assert stale.status_code == 409, stale.text
    payload = {"description": "Intermediate routing text."}
    if change_prompt:
        payload["instructions"] = "Final operator briefing."
    saved = await client.patch(path, json=mutation(**payload))
    assert saved.status_code == 200, saved.text
    final = await client.patch(path, json=mutation(description="Current routing text."))
    assert final.status_code == 200, final.text
    expected_instructions = payload.get("instructions", middle)
    if case == "proposal-last":
        expected_instructions = "Accepted after the Desktop saves."
        apply_instruction_proposal(expected_instructions, "desktop")
    current = agent_image(agents, lead.name)
    assert current == {
        "row": {**original["row"], "description": "Current routing text."},
        "instructions": expected_instructions,
    }
    resumed, stream = _session_with_stored_attachment(root, team=team.name, scoped_profiles=True)
    try:
        if case in {"intact", "proposal-first", "proposal-last"} or (
            case == "widened-peer" and change_prompt
        ):
            assert resumed.active_team_name == team.name, resumed.attachment_restore_notice
            assert resumed.session_id == owner.session_id
            assert binding.read_bytes() != saved_binding
            authority = resumed._team_authority
            assert authority is not None
            expected_roles = [lead.name, peer.name]
            if not change_prompt:
                expected_roles.append("retired")
            assert list(authority.roles) == expected_roles
            peer_profile = authority.roles[peer.name][1]
            assert peer_profile is not None and peer_profile.tools == ("read",)
            profile = authority.roles[lead.name][1]
            assert profile is not None and profile.tools == ("read",)
            assert profile.description == profile.when_to_use == "Current routing text."
            await resumed.prompt("Continue existing team")
            (request,) = stream.requests
            # The frozen prefix may contain the old team brief. The trusted
            # session-state replacement must carry only the current one.
            states = [message.model_dump_json() for message in request.messages]
            assert any(
                "[session-state]" in state
                and "## Team" in state
                and expected_instructions in state
                and "Original chain briefing." not in state
                for state in states
            )
        elif case == "widened-peer":
            # A tool gained on a surviving role is a widening: still refused,
            # now naming it and the one-step repair.
            notice = resumed.attachment_restore_notice
            assert resumed.active_team is None and "gained tool pins: browser" in notice, notice
            assert not stream.requests and binding.read_bytes() == saved_binding
        else:
            # Unproved (missing/modified/autonomous/unattributed receipt) but
            # prose-only or narrowing: a local binding re-derives from the
            # current definition, journals it and says so once (move_team
            # "Local re-derivation"). No permission moved.
            from local_operator.network.move_team import REDERIVATION_JOURNAL_NAME

            assert resumed.active_team_name == team.name, resumed.attachment_restore_notice
            # The one-time notice is queued for ``async_init`` to journal.
            assert resumed._pending_team_rederivation is not None
            assert not resumed.attachment_restore_notice
            assert binding.read_bytes() != saved_binding
            journal = binding.parent / REDERIVATION_JOURNAL_NAME
            assert len(journal.read_text().splitlines()) == 1
            authority = resumed._team_authority
            assert authority is not None
            profile = authority.roles[lead.name][1]
            assert profile is not None and profile.tools == ("read",)
    finally:
        await resumed.dispose()


@pytest.mark.parametrize("with_proposal", [False, True], ids=["no-proposals", "unrelated-proposal"])
async def test_desktop_prose_receipts_accept_description_beyond_proposal_limit(api, with_proposal):
    from local_operator import profile_approval, profile_proposals
    from local_operator.definition_transaction import agent_image
    from tests.unit.network.test_move_parity import _session_with_stored_attachment

    client, root = api
    agents = AgentRegistry(root)
    # The registry can already hold prose that the narrower proposal schema cannot represent.
    description = "x" * 16_001
    original = "Original long-description briefing."
    lead = agents.create_agent(
        AgentEditFields.model_validate(
            {"name": "long-lead", "tags": ["role", "tools:read"], "description": description}
        )
    )
    agents.set_agent_system_prompt(lead.id, original)
    team = TeamRegistry(root).create_team(TeamEditFields(name="long-team", manager=lead.name))
    owner, _ = _session_with_stored_attachment(root, scoped_profiles=True)
    owner.attach_team(team)
    await owner.prompt("Start existing team")
    await owner.dispose()

    if with_proposal:
        peer = agents.create_agent(
            AgentEditFields.model_validate({"name": "other-role", "tags": ["role"]})
        )
        before = profile_approval.snapshot(root, "agent", peer.id)
        assert before is not None
        proposal = profile_proposals.file(
            root,
            profile_kind="agent",
            operation="update",
            target_id=peer.id,
            name=peer.name,
            before=before,
            after={**before, "instructions": "An unrelated approved briefing."},
            session_id=owner.session_id,
        )
        profile_proposals.apply(root, proposal["id"], actor="desktop")

    # Leave an oversized intermediate image with its own exact Desktop predecessor.
    path = f"/v1/desktop/profiles/{lead.name}"
    middle = "Intermediate long-description briefing."
    first = await client.patch(path, json=mutation(instructions=middle))
    assert first.status_code == 200, first.text
    current = "Current short-description briefing."
    saved = await client.patch(path, json=mutation(description="Shorter.", instructions=current))
    assert saved.status_code == 200, saved.text
    preimages = profile_proposals.desktop_prose_preimages(root, agent_image(agents, lead.name))
    assert list(preimages) == [(middle, description), (original, description)]

    resumed, stream = _session_with_stored_attachment(root, team=team.name, scoped_profiles=True)
    try:
        assert resumed.active_team_name == team.name, resumed.attachment_restore_notice
        assert resumed.session_id == owner.session_id
        await resumed.prompt("Continue existing team")
        (request,) = stream.requests
        assert any(
            "[session-state]" in state and current in state and original not in state
            for state in (message.model_dump_json() for message in request.messages)
        )
    finally:
        await resumed.dispose()


async def test_desktop_receipt_cannot_authorize_a_different_already_resolved_prompt(
    api, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor

    from local_operator import profile_proposals
    from local_operator.definition_transaction import (
        DefinitionTransactionConflict,
        definition_lock,
    )
    from tests.unit.network.test_move_parity import _session_with_stored_attachment

    client, root = api
    created = await client.post(
        "/v1/desktop/profiles",
        json=mutation(name="race-lead", description="Leads.", instructions="Original briefing."),
    )
    assert created.status_code == 200, created.text
    agents = AgentRegistry(root)
    lead = agents.get_agent_by_name("race-lead")
    assert lead is not None
    team = TeamRegistry(root).create_team(TeamEditFields(name="race-team", manager=lead.name))
    owner, _ = _session_with_stored_attachment(root, scoped_profiles=True)
    owner.attach_team(team)
    await owner.dispose()

    approved = "Authorized alternate briefing."
    saved = await client.patch(
        "/v1/desktop/profiles/race-lead", json=mutation(instructions=approved)
    )
    assert saved.status_code == 200, saved.text
    unapproved = "Unapproved already resolved briefing."
    agents.set_agent_system_prompt(lead.id, unapproved)

    def compete_for_definition_write():
        try:
            with definition_lock(root, timeout=0):
                AgentRegistry(root).set_agent_system_prompt(lead.id, approved)
        except DefinitionTransactionConflict:
            return "blocked"
        return "published"

    comparisons = []
    original = profile_proposals.LocalRoleProseReceipts.preimages

    def interleave(receipts, image, *, include_proposals=False):
        # The canonical image already describes the unapproved snapshot. Try
        # switching to the approved alternate before traversing any proofs.
        assert image["instructions"] == unapproved
        with ThreadPoolExecutor(max_workers=1) as executor:
            comparisons.append(executor.submit(compete_for_definition_write).result(timeout=5))
        return original(receipts, image, include_proposals=include_proposals)

    monkeypatch.setattr(profile_proposals.LocalRoleProseReceipts, "preimages", interleave)
    # This pins the RECEIPT proof's lock discipline; keep the local
    # re-derivation (which would adopt this prose-only drift) out of the way.
    from local_operator.network import move_team

    monkeypatch.setattr(
        move_team,
        "_rederivation_widening",
        lambda *_args, **_kwargs: ("re-derivation refused by this fixture", []),
    )
    resumed, _ = _session_with_stored_attachment(root, team=team.name, scoped_profiles=True)
    try:
        assert not resumed.active_team_name and resumed.attachment_restore_notice
        assert comparisons == ["blocked"]
        assert agents.get_agent_system_prompt(lead.id) == unapproved
    finally:
        await resumed.dispose()


async def test_specialist_metadata_and_independent_extension(api):
    client, root = api
    payload = mutation(
        name="researcher",
        kind="specialist",
        description="Research contracts",
        instructions="Use primary sources.",
    )
    created = await client.post("/v1/desktop/profiles", json=payload)
    assert created.status_code == 200, created.text
    row = created.json()["result"]
    assert row["kind"] == "specialist" and row["agent_id"]
    assert row["description"] == "Research contracts"
    retry = await client.post("/v1/desktop/profiles", json=payload)
    assert retry.json()["result"]["agent_id"] == row["agent_id"]
    assert len(AgentRegistry(root).list_agents()) == 1
    conflict = await client.patch("/v1/desktop/profiles/researcher", json=mutation(kind="role"))
    assert conflict.status_code == 409
    extended = await client.post(
        "/v1/desktop/profiles",
        json=mutation(
            name="research-copy",
            kind=row["kind"],
            description=row["description"],
            instructions=row["instructions"],
        ),
    )
    assert extended.status_code == 200, extended.text
    await client.patch(
        "/v1/desktop/profiles/researcher", json=mutation(instructions="Changed source.")
    )
    copy = (await client.get("/v1/desktop/profiles/research-copy")).json()["result"]
    assert copy["instructions"] == "Use primary sources."


async def test_team_patch_preserves_unloaded_briefs(api):
    client, root = api
    created = await client.post(
        "/v1/desktop/teams",
        json=mutation(
            name="audit",
            manager="manager",
            members=[{"role": "reviewer", "count": 2, "kind": "agent"}],
            instructions="Coordinate reviews.",
            project="Canonical chat.",
        ),
    )
    assert created.status_code == 200, created.text
    listed = (await client.get("/v1/desktop/teams")).json()["result"]["teams"]
    assert "instructions" not in listed[0]
    edited = await client.patch(
        "/v1/desktop/teams/audit", json=mutation(description="Audit contracts")
    )
    assert edited.status_code == 200, edited.text
    team = TeamRegistry(root).get_team_by_name("audit")
    assert team is not None
    assert team.instructions == "Coordinate reviews." and team.project == "Canonical chat."
    await client.patch("/v1/desktop/teams/audit", json=mutation(instructions=""))
    team = TeamRegistry(root).get_team_by_name("audit")
    assert team is not None
    assert team.instructions == "" and team.project == "Canonical chat."
    invalid = await client.patch(
        "/v1/desktop/teams/audit", json=mutation(members=[{"role": "reviewer", "count": 17}])
    )
    assert invalid.status_code == 422


async def test_team_create_and_patch_carry_label_and_aliases(api):
    """The desktop route can set the display metadata, and the catalogue carries it."""
    client, root = api
    created = await client.post(
        "/v1/desktop/teams",
        json=mutation(name="audit", manager="manager", label="Audit Crew", aliases=["ac"]),
    )
    assert created.status_code == 200, created.text

    listed = (await client.get("/v1/desktop/teams")).json()["result"]["teams"]
    row = next(t for t in listed if t["name"] == "audit")
    assert row["label"] == "Audit Crew"  # via model_dump, like the rest
    assert row["aliases"] == ["ac"]
    assert "instructions" not in row  # ... and still withholds the briefs

    # A label of "" resets to the derived default; aliases replace wholesale.
    patched = await client.patch("/v1/desktop/teams/audit", json=mutation(label="", aliases=[]))
    assert patched.status_code == 200, patched.text
    team = TeamRegistry(root).get_team_by_name("audit")
    assert team is not None
    assert team.label == "Audit" and team.aliases == []


async def test_many_chats_same_profile_and_replayed_creation(api):
    client, root = api
    body = mutation(cwd=str(root), target={"kind": "agent", "name": "reviewer"})
    response = await client.post("/v1/desktop/sessions", json=body)
    assert response.status_code == 200, response.text
    first = response.json()["result"]
    repeat = (await client.post("/v1/desktop/sessions", json=body)).json()["result"]
    assert repeat["session_id"] == first["session_id"] and repeat["replayed"]
    second = (
        await client.post(
            "/v1/desktop/sessions", json=mutation(cwd=str(root), target=body["target"])
        )
    ).json()["result"]
    assert second["session_id"] != first["session_id"]
    for item in (first, second):
        attachment = read_session_attachment(root / "sessions" / item["session_id"])
        assert attachment is not None
        assert attachment.agent == "reviewer" and attachment.team == ""
        assert item["binding"] == {"agent": "reviewer", "team": None}
    rows = (await client.get("/v1/desktop/sessions")).json()["result"]["sessions"]
    catalog = load_catalog(root)
    assert [row["id"] for row in rows] == [entry.id for entry in catalog]
    assert all(row["status"]["code"] == "recent" and not row["active"] for row in rows)
    assert {row["id"] for row in rows} == {first["session_id"], second["session_id"]}


async def test_unresolved_owner_rejects_before_model_work_and_allows_same_id_retry():
    from typing import Any, cast

    from tests.unit.session.runtime.test_serving import make_handle

    handle, session = make_handle()
    cast(Any, session)._unresolved_agent = "deleted-profile"
    with pytest.raises(ValueError, match="could not be restored"):
        await handle.prompt("Verify the contract", command_id="same-admission")
    assert session.prompt_calls == []
    assert not handle.has_admitted_command("same-admission")
    cast(Any, session)._unresolved_agent = ""
    session.prompt_release.set()
    await handle.prompt("Verify the contract", command_id="same-admission", wait_complete=True)
    assert session.prompt_calls == ["Verify the contract"]


async def test_invalid_target_or_cwd_never_publishes_session(api):
    client, root = api
    for fields in (
        {"cwd": str(root), "target": {"kind": "agent", "name": "missing"}},
        {"cwd": str(root / "absent"), "target": {"kind": "agent", "name": "reviewer"}},
    ):
        result = await client.post("/v1/desktop/sessions", json=mutation(**fields))
        assert result.status_code in (404, 409), result.text
    assert not list((root / "sessions").glob("*"))


async def test_failed_binding_write_does_not_publish_false_success(api, monkeypatch):
    client, root = api
    # The write now goes through the shared ``resume.bind_session_attachment``
    # (the relay's start route calls it too), so the silent no-op writer is
    # patched where that helper resolves it.
    monkeypatch.setattr("local_operator.resume.write_session_attachment", lambda *a, **kw: None)
    result = await client.post(
        "/v1/desktop/sessions",
        json=mutation(cwd=str(root), target={"kind": "agent", "name": "reviewer"}),
    )
    assert result.status_code == 409
    assert not list((root / "sessions").glob("*/desktop.json"))
    assert load_catalog(root) == []


@pytest.mark.parametrize(
    "live,pending,unseen,kind,expected",
    [
        ("busy", None, True, "error", "busy"),
        ("busy", "approval", True, "error", "approval"),
        ("wedged", None, True, "completed", "wedged"),
        ("", None, False, "error", "error"),
        ("", None, False, "interrupted", "interrupted"),
        ("", None, False, "completed", "complete"),
    ],
)
async def test_shared_status_precedence(live, pending, unseen, kind, expected):
    entry = CatalogEntry(
        SessionRow("123456789abc", 1, "test", live_state=live, pending=pending),
        unseen,
        kind,
        "token",
        "anchor",
    )
    assert entry.status_code == expected
    # Section membership is deliberately INDEPENDENT of the ordering category
    # (#800): a busy row with an unread outcome ranks below unviewed completions
    # while still belonging to Active, so tying this to a rank threshold would
    # re-couple what that change separated.
    assert entry.active == bool(live or pending or unseen)
    assert CatalogEntry(SessionRow("123456789abc", 1, "unknown")).status_code == "recent"


# -- POST /v1/desktop/profiles/sync --------------------------------------------


def _profile_row(**overrides: Any) -> AgentEditFields:
    """``AgentEditFields`` with every field spelled out, overridden per test."""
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


async def test_sync_route_reports_seed_and_hub_verdicts(api, monkeypatch) -> None:
    """One request, both arms: the seed row is current, the hub row degrades.

    The seed arm keeps its ``entries``/``summary`` shape; the hub arm now reports
    through the merge service under ``hub`` (design B5.2). A hub failure is a
    per-row verdict, never a failed request — using local updates must not depend
    on a marketplace login or the network.
    """

    from local_operator.agent_profiles import install_seed

    client, root = api
    monkeypatch.delenv("RADIENT_API_KEY", raising=False)

    def unreachable(*_args, **_kwargs):
        raise RuntimeError("connection refused")

    monkeypatch.setattr("local_operator.agents._fetch_hub_profile", unreachable)
    registry = AgentRegistry(root)
    assert install_seed("reviewer", registry=registry, scope="global") is not None
    registry.create_agent(
        _profile_row(name="hunter", description="d", tags=["role", "hub:abc-123"])
    )

    result = await client.post("/v1/desktop/profiles/sync", json=mutation())

    assert result.status_code == 200
    payload = result.json()["result"]
    entries = {entry["name"]: entry for entry in payload["entries"]}
    assert entries["reviewer"]["kind"] == "seed"
    assert entries["reviewer"]["verdict"] == "up-to-date"
    (hunter,) = payload["hub"]["reports"]
    assert hunter["name"] == "hunter"
    assert hunter["outcome"] == "unavailable"
    assert "could not reach the hub" in hunter["message"]


async def test_sync_route_refuses_force_without_confirm_replace(api) -> None:
    """`force` on the hub arm is `replace`: it discards the user's copy, so it is confirmed."""

    client, root = api
    AgentRegistry(root).create_agent(
        _profile_row(name="hunter", description="d", tags=["role", "hub:abc-123"])
    )

    refused = await client.post("/v1/desktop/profiles/sync", json=mutation(all=True, force=True))
    assert refused.status_code == 422
    assert "confirm_replace" in refused.json()["detail"]["text"]

    confirmed = await client.post(
        "/v1/desktop/profiles/sync", json=mutation(all=True, force=True, confirm_replace=True)
    )
    assert confirmed.status_code == 200


async def test_sync_route_keeps_an_old_seed_only_force_client_working(api) -> None:
    """R13: `force` used to mean only "overwrite an edited starter". With no hub-pulled
    agent for the hub arm to act on, an unconfirmed `force` must not turn into a 422."""

    client, _root = api

    result = await client.post("/v1/desktop/profiles/sync", json=mutation(all=True, force=True))

    assert result.status_code == 200
    assert result.json()["result"]["hub"]["reports"] == []


async def test_sync_route_refuses_name_and_all_together(api) -> None:
    client, _root = api

    result = await client.post(
        "/v1/desktop/profiles/sync", json=mutation(name="reviewer", all=True)
    )

    assert result.status_code == 422
    assert "not both" in result.json()["detail"]["text"]


async def test_sync_route_answers_a_name_that_is_not_installed(api) -> None:
    client, _root = api

    result = await client.post("/v1/desktop/profiles/sync", json=mutation(name="reviewer"))

    assert result.status_code == 200
    (entry,) = result.json()["result"]["entries"]
    assert entry["verdict"] == "not-installed"
    assert "op='install'" in entry["detail"]


async def test_profile_payloads_carry_the_class_in_its_effective_spelling(api):
    """The switch's desktop surface must be able to READ what it can WRITE.

    ``PATCH`` accepted ``action_class`` and ``divergent_fields`` could already
    report ``class``, while neither the detail nor the catalogue carried the
    value — so a client could not show the control's current state and a
    payload could name a field no reader could find (QA round 1, Q2). Both
    payloads ride one projection; this pins both, before and after a flip.
    """
    from local_operator.agent_profiles import install_seed

    client, root = api
    registry = AgentRegistry(root)
    install_seed("reviewer", registry=registry, scope="global")

    detail = await client.get("/v1/desktop/profiles/reviewer")
    assert detail.status_code == 200, detail.text
    # Absence reads REACTIVE, the effective spelling, not missing.
    assert detail.json()["result"]["action_class"] == "reactive"

    flipped = await client.patch(
        "/v1/desktop/profiles/reviewer", json=mutation(action_class="proactive")
    )
    assert flipped.status_code == 200, flipped.text
    assert flipped.json()["result"]["action_class"] == "proactive"

    rows = (await client.get("/v1/desktop/profiles")).json()["result"]["profiles"]
    row = next(candidate for candidate in rows if candidate["name"] == "reviewer")
    assert row["action_class"] == "proactive"


async def test_team_detail_exposes_definition_revision_and_stale_write_is_409(api):
    """The editor round-trips the token; a stale token is refused, not applied."""
    client, root = api
    created = await client.post("/v1/desktop/teams", json=mutation(name="audit", manager="manager"))
    assert created.status_code == 200, created.text
    detail = (await client.get("/v1/desktop/teams/audit")).json()["result"]
    token = detail["definition_revision"]
    assert isinstance(token, str) and token.startswith("definition-revision:v1:")

    # A write carrying the CURRENT token succeeds.
    ok = await client.patch(
        "/v1/desktop/teams/audit",
        json=mutation(description="Audit contracts", expected_definition_revision=token),
    )
    assert ok.status_code == 200, ok.text

    # The same token is now STALE (description changed) -> 409, row untouched.
    audit = TeamRegistry(root).get_team_by_name("audit")
    assert audit is not None
    before = audit.description
    stale = await client.patch(
        "/v1/desktop/teams/audit",
        json=mutation(description="Overwrite", expected_definition_revision=token),
    )
    assert stale.status_code == 409, stale.text
    assert stale.json()["detail"]["code"] == "local-concurrent-edit"
    after = TeamRegistry(root).get_team_by_name("audit")
    assert after is not None and after.description == before


async def test_profile_detail_exposes_definition_revision_and_stale_write_is_409(api):
    client, root = api
    from local_operator.agent_profiles import install_seed

    install_seed("reviewer", registry=AgentRegistry(root), scope="global")
    detail = (await client.get("/v1/desktop/profiles/reviewer")).json()["result"]
    token = detail["definition_revision"]
    assert isinstance(token, str) and token.startswith("definition-revision:v1:")

    ok = await client.patch(
        "/v1/desktop/profiles/reviewer",
        json=mutation(description="Reviews carefully", expected_definition_revision=token),
    )
    assert ok.status_code == 200, ok.text

    stale = await client.patch(
        "/v1/desktop/profiles/reviewer",
        json=mutation(description="Overwrite", expected_definition_revision=token),
    )
    assert stale.status_code == 409, stale.text
    assert stale.json()["detail"]["code"] == "local-concurrent-edit"


async def test_a_specialist_save_refuses_role_fields_instead_of_dropping_them(api):
    """#2509 through the route the desktop editor writes to.

    ``write_profile`` raises ``ValueError`` for a specialist that is handed a
    role field; the control plane's failure ladder turns that into a 409 whose
    ``detail`` is the sentence itself, which a client reads as the refusal's
    message (``desktopResult`` takes a string ``detail`` as ``message``). So the
    operator is told what is wrong instead of being shown a write that reported
    success and stored nothing.
    """
    client, root = api
    # A tier a launch WOULD honour, so the refusal under test is the specialist
    # gate rather than the tier validator's own "unavailable tier" (which the
    # issue notes already fires on the specialist path and is not the defect).
    ConfigManager(root).set_config_value(
        "subagents",
        {"model_choice": "model", "models": {"hi": "anthropic/claude-opus-5"}},
    )
    created = await client.post(
        "/v1/desktop/profiles",
        json=mutation(
            name="solution-architect",
            kind="specialist",
            description="Designs systems",
            instructions="Design systems.",
        ),
    )
    assert created.status_code == 200, created.text

    for fields in ({"effort": "hi"}, {"tools": ["read"]}, {"delegate": True}):
        refused = await client.patch(
            "/v1/desktop/profiles/solution-architect", json=mutation(**fields)
        )
        assert refused.status_code == 409, refused.text
        assert "specialists carry no role fields" in str(refused.json()["detail"])

    kept = (await client.get("/v1/desktop/profiles/solution-architect")).json()["result"]
    assert kept["kind"] == "specialist"
    assert kept["effort"] is None and kept["tools"] is None and kept["delegate"] is False


async def test_the_editors_defaults_on_a_specialist_save_are_not_refused(api):
    """The values those controls START at are legal payloads, so a routine
    specialist save must stay a 200: ``tools: []`` is the wire's "every tool",
    ``'inherit'`` is the no-pin sentinel, and ``delegate: false`` asks for the
    state a specialist is already in."""
    client, _ = api
    created = await client.post(
        "/v1/desktop/profiles",
        json=mutation(
            name="scout", kind="specialist", description="Surveys far", instructions="Survey."
        ),
    )
    assert created.status_code == 200, created.text

    saved = await client.patch(
        "/v1/desktop/profiles/scout",
        json=mutation(effort="inherit", tools=[], delegate=False),
    )

    assert saved.status_code == 200, saved.text
    result = saved.json()["result"]
    assert result["kind"] == "specialist" and result["description"] == "Surveys far"


def _write_tiers(root: Path, **tiers: Any) -> None:
    """``values.subagents.models`` verbatim, through the real config writer."""
    ConfigManager(root).set_config_value("subagents", {"models": tiers})


def _effective(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    members = result["result"]["members"]
    return {row["role"]: row for row in members}


async def test_team_members_carry_tier_and_effort_over_the_wire(api):
    """The frozen member keys survive POST → GET, and an omitted key stays absent.

    The editor sends ``members`` WHOLE (it replaces the roster), so the wire has
    to echo ``tier``/``effort`` back or the next save from an open editor would
    erase them -- and "absent" has to stay absent, because a ``null`` in the
    dump would move every team's ``definition_revision`` and 409 every open
    editor for no user-visible change (``teams.TeamMember``'s dump rule).
    """
    client, root = api
    created = await client.post(
        "/v1/desktop/teams",
        json=mutation(
            name="teamwork",
            manager="manager",
            members=[
                {"role": "coder", "kind": "agent", "count": 1, "tier": "HI", "effort": "xhigh"},
                {"role": "reviewer", "kind": "agent", "count": 1},
            ],
        ),
    )
    assert created.status_code == 200, created.text
    row = (await client.get("/v1/desktop/teams/teamwork")).json()["result"]
    members = {m["role"]: m for m in row["members"]}
    # Stripped and lowercased on the way in: the data layer owns the vocabulary.
    assert members["coder"]["tier"] == "hi" and members["coder"]["effort"] == "xhigh"
    assert "tier" not in members["reviewer"] and "effort" not in members["reviewer"]

    # A roster edit that echoes the override back keeps it.
    kept = await client.patch(
        "/v1/desktop/teams/teamwork",
        json=mutation(
            description="Audit contracts",
            members=[
                {"role": "coder", "kind": "agent", "count": 1, "tier": "hi", "effort": "xhigh"},
                {"role": "reviewer", "kind": "agent", "count": 1},
            ],
        ),
    )
    assert kept.status_code == 200, kept.text
    row = (await client.get("/v1/desktop/teams/teamwork")).json()["result"]
    assert {m["role"]: m for m in row["members"]}["coder"]["tier"] == "hi"

    # A bad word is the route's ordinary validation refusal, and a roster whose
    # duplicate slots disagree is refused with the save-choke-point ValueError.
    bad = await client.post(
        "/v1/desktop/teams",
        json=mutation(name="bad", manager="m", members=[{"role": "coder", "tier": "high"}]),
    )
    assert bad.status_code == 422, bad.text
    clash = await client.post(
        "/v1/desktop/teams",
        json=mutation(
            name="clash",
            manager="m",
            members=[
                {"role": "coder", "kind": "agent", "count": 1, "tier": "hi"},
                {"role": "Coder", "kind": "agent", "count": 1, "tier": "lo"},
            ],
        ),
    )
    assert clash.status_code == 409, clash.text
    assert "a launch reads the first match" in clash.json()["detail"]


async def test_the_effective_endpoint_names_every_layer_and_its_source(api):
    """Plan A.10: one row per slot, each field with the layer that decided it.

    The four layers the design note names, plus the two "nothing was chosen"
    shapes: no tier anywhere (the child inherits the SESSION's model, which a
    server cannot name, so ``null`` is the honest value) and a tier that is not
    configured (``available: false`` with the launch's own reason text, so the
    editor can say "tier lo is not configured" before a launch fails on it).
    """
    from local_operator.tools.agent_tool import AgentParams, write_profile

    client, root = api
    # hi's ladder stops at ``high``, so the member's ``xhigh`` must CLAMP; med
    # carries its effort in the mapping form, so tier-only effort is visible.
    _write_tiers(
        root,
        hi={"model": "anthropic/claude-opus-4-5", "effort": "max"},
        med={"model": "anthropic/claude-sonnet-5-5", "effort": "low"},
    )
    write_profile(
        AgentRegistry(root),
        AgentParams(
            op="create",
            name="reviewer",
            description="Reviews a diff",
            instructions="Review it.",
            effort="med",
        ),
        creating=True,
        scope="global",
    )
    created = await client.post(
        "/v1/desktop/teams",
        json=mutation(
            name="teamwork",
            manager="manager",
            members=[
                {"role": "worker", "kind": "agent", "count": 1, "tier": "hi", "effort": "xhigh"},
                {"role": "reviewer", "kind": "agent", "count": 1},
                {"role": "greeter", "kind": "agent", "count": 1},
                {"role": "scout", "kind": "agent", "count": 1, "tier": "lo"},
            ],
        ),
    )
    assert created.status_code == 200, created.text

    report = await client.get("/v1/desktop/teams/teamwork/effective")
    assert report.status_code == 200, report.text
    assert report.json()["result"]["team"] == "teamwork"
    rows = _effective(report.json())

    # The slot's role is one that pins NOTHING: the packaged ``coder`` seed
    # carries the inherit sentinel ("always run on the launching session's
    # model"), and that pin outranks a roster slot's tier, so a slot that
    # exercises the TEAM layer has to name a role with no pin of its own. The
    # interaction between the two has its own test below.
    assert rows["worker"]["tier"] == {"value": "hi", "source": "team"}
    assert rows["worker"]["model"] == {"value": "anthropic/claude-opus-4-5", "source": "tier"}
    # requested is what the member asked for; value is what the model will run.
    assert rows["worker"]["effort"] == {"value": "high", "requested": "xhigh", "source": "team"}
    assert rows["worker"]["available"] is True and rows["worker"]["reason"] == ""

    assert rows["reviewer"]["tier"] == {"value": "med", "source": "row"}
    assert rows["reviewer"]["model"] == {"value": "anthropic/claude-sonnet-5-5", "source": "tier"}
    assert rows["reviewer"]["effort"] == {"value": "low", "requested": "low", "source": "tier"}

    assert rows["greeter"]["tier"] == {"value": None, "source": "none"}
    assert rows["greeter"]["model"] == {"value": None, "source": "session"}
    assert rows["greeter"]["effort"] == {
        "value": None,
        "requested": None,
        "source": "model_default",
    }

    assert rows["scout"]["tier"] == {"value": "lo", "source": "team"}
    assert rows["scout"]["available"] is False
    assert rows["scout"]["reason"] == "No model is configured at subagents.models.lo."

    missing = await client.get("/v1/desktop/teams/nope/effective")
    assert missing.status_code == 404, missing.text


async def test_the_effective_endpoint_reports_the_sentinel_the_unconfigured_tier_and_the_session(
    api,
):
    """I3 + M3/I4. ``model.source`` names the layer that CHOSE the model, and
    ``effort.value`` is the requested level whenever there is no ladder to clamp
    against -- the frozen §1 rule: "clamped against the model's ladder only when
    the model is known; otherwise it equals ``requested``".

    Three of these shapes have no model to name (the sentinel resolves to the
    launching SESSION's model, which a server cannot know; an unconfigured tier
    has none; a slot with no tier inherits), and all three still report the level
    the operator asked for rather than a null that reads as "no effort at all".
    """
    client, root = api
    ConfigManager(root).set_config_value(
        "subagents",
        {
            "models": {
                "lo": "default",  # the sentinel: "run it on the session's model"
                "hi": "anthropic/claude-opus-4-5",  # a real ladder, stops at ``high``
                # ``med`` deliberately absent: the unconfigured tier.
            }
        },
    )
    created = await client.post(
        "/v1/desktop/teams",
        json=mutation(
            name="teamwork",
            manager="manager",
            members=[
                {"role": "sentinel", "kind": "agent", "count": 1, "tier": "lo", "effort": "xhigh"},
                {"role": "unset", "kind": "agent", "count": 1, "tier": "med", "effort": "xhigh"},
                {"role": "session", "kind": "agent", "count": 1, "effort": "high"},
                {"role": "ladder", "kind": "agent", "count": 1, "tier": "hi", "effort": "xhigh"},
            ],
        ),
    )
    assert created.status_code == 200, created.text

    report = await client.get("/v1/desktop/teams/teamwork/effective")
    assert report.status_code == 200, report.text
    rows = _effective(report.json())

    # I3: a tier chose it, so the source is ``tier`` even though the value is null.
    assert rows["sentinel"]["model"] == {"value": None, "source": "tier"}
    assert rows["sentinel"]["effort"] == {
        "value": "xhigh",
        "requested": "xhigh",
        "source": "team",
    }
    assert rows["sentinel"]["available"] is True

    assert rows["unset"]["available"] is False
    assert rows["unset"]["reason"] == "No model is configured at subagents.models.med."
    assert rows["unset"]["reason_message"] == {
        "code": "wire.teams.effective.tier_unconfigured",
        "params": {"tier": "med"},
        "text": rows["unset"]["reason"],
    }
    assert rows["sentinel"]["reason"] == ""
    assert "reason_message" not in rows["sentinel"]
    assert rows["unset"]["model"] == {"value": None, "source": "tier"}
    assert rows["unset"]["effort"]["value"] == "xhigh"

    # No tier anywhere: the model really does come from the launching session.
    assert rows["session"]["model"] == {"value": None, "source": "session"}
    assert rows["session"]["effort"]["value"] == "high"

    # A known ladder still clamps, and keeps the requested word beside it.
    assert rows["ladder"]["model"] == {"value": "anthropic/claude-opus-4-5", "source": "tier"}
    assert rows["ladder"]["effort"] == {
        "value": "high",
        "requested": "xhigh",
        "source": "team",
    }


async def test_effective_reasons_use_one_fresh_request_language_snapshot(api, monkeypatch):
    from local_operator.i18n import resolve
    from local_operator.i18n.text import active_locale
    from local_operator.server.utils import desktop_profiles as projection

    client, root = api
    manager = ConfigManager(root)
    manager.set_config_value("subagents", {"models": {}})
    made = await client.post(
        "/v1/desktop/teams",
        json=mutation(
            name="language-snapshot",
            manager="manager",
            members=[
                {"role": "synthetic-one", "tier": "hi"},
                {"role": "synthetic-two", "tier": "med"},
            ],
        ),
    )
    assert made.status_code == 200, made.text
    seen = []
    original = projection._effective_member

    def record(*args, **kwargs):
        seen.append(kwargs["locale"])
        return original(*args, **kwargs)

    def no_global_config():
        raise AssertionError("request language must not read the process-global config")

    monkeypatch.setattr(projection, "_effective_member", record)
    monkeypatch.setattr(resolve, "config_value", no_global_config)
    monkeypatch.setenv("LOP_LANG", "ur")
    active = active_locale()
    # These assert resolution/provenance, not untranslated French/Urdu copy.
    for configured, expected in [("en", "en"), ("fr", "fr"), ("auto", "ur")]:
        ConfigManager(root).set_config_value("language", configured)
        seen.clear()
        response = await client.get("/v1/desktop/teams/language-snapshot/effective")
        assert response.status_code == 200, response.text
        assert seen == [expected, expected]
        assert active_locale() == active
        for row in response.json()["result"]["members"]:
            assert row["reason"] == row["reason_message"]["text"]
            assert row["reason_message"]["code"] == "wire.teams.effective.tier_unconfigured"


async def test_the_effective_endpoint_does_not_clamp_against_a_model_with_no_ladder(api):
    """Q2/M3: a tier pointing at a model the catalogue has no reasoning ladder
    for cannot be clamped, so ``effort.value`` is the requested level.

    This is the case QA measured as ``null`` against the frozen text, and the
    reason the rule is written per-model rather than per-tier: the tier IS
    configured and the model IS named -- there is simply nothing to clamp into.
    """
    client, root = api
    ConfigManager(root).set_config_value("subagents", {"models": {"hi": "test/no-ladder-model"}})
    created = await client.post(
        "/v1/desktop/teams",
        json=mutation(
            name="teamwork",
            manager="manager",
            members=[
                {"role": "worker", "kind": "agent", "count": 1, "tier": "hi", "effort": "max"}
            ],
        ),
    )
    assert created.status_code == 200, created.text

    report = await client.get("/v1/desktop/teams/teamwork/effective")
    assert report.status_code == 200, report.text
    worker = _effective(report.json())["worker"]
    assert worker["available"] is True
    assert worker["model"] == {"value": "test/no-ladder-model", "source": "tier"}
    assert worker["effort"] == {"value": "max", "requested": "max", "source": "team"}


async def test_a_slot_whose_role_pins_the_session_model_reports_the_session_model(api):
    """The desktop editor must show a slot running on the session's model, even
    when the slot itself names a tier.

    A role that carries the inherit sentinel ("always run on the launching
    session's model") outranks a roster slot's tier, so the slot's own tier
    does not decide the model. The effective row is where the operator SEES
    which model a slot will really use, and it must not claim a tier the
    launch will not use — the row says the model comes from the session, and
    the server cannot name the session's model, so the value is null.
    """
    from local_operator.agent_profiles import install_seed

    client, root = api
    _write_tiers(root, hi={"model": "anthropic/claude-opus-4-5", "effort": "max"})
    assert install_seed("coder", registry=AgentRegistry(root), scope="global") is not None
    created = await client.post(
        "/v1/desktop/teams",
        json=mutation(
            name="teamwork",
            manager="manager",
            members=[{"role": "coder", "kind": "agent", "count": 1, "tier": "hi"}],
        ),
    )
    assert created.status_code == 200, created.text

    report = await client.get("/v1/desktop/teams/teamwork/effective")
    assert report.status_code == 200, report.text
    row = _effective(report.json())["coder"]
    # No tier was chosen, and the model comes from the session — which a
    # server cannot name, so the value is null rather than a guess.
    assert row["tier"] == {"value": None, "source": "row"}
    assert row["model"] == {"value": None, "source": "session"}
    assert row["available"] is True and row["reason"] == ""


async def test_team_catalogue_and_detail_carry_the_additive_scope(api) -> None:
    """Design §3.3 (LOH-9 S2): the team catalogue and detail rows carry ``scope``.

    These routes stay ACCOUNT-ONLY — they are handed the plain global registry,
    and the session composite is only behind ``/command-entities`` — so the fact
    here is always ``global``. The field rides the shared projection so a client
    renders a team badge without a second row shape.
    """
    client, _root = api
    created = await client.post("/v1/desktop/teams", json=mutation(name="audit", manager="manager"))
    assert created.status_code == 200, created.text

    listed = (await client.get("/v1/desktop/teams")).json()["result"]["teams"]
    assert [row["scope"] for row in listed if row.get("name") == "audit"] == ["global"]

    detail = (await client.get("/v1/desktop/teams/audit")).json()["result"]
    assert detail["scope"] == "global"
