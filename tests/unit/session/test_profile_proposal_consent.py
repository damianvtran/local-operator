"""Real Session witnesses + real tools: local intent, remote input, verbal yes.

Only synthetic profiles/config roots; no provider call, live session or signer.
"""

import re
from pathlib import Path
from typing import Any

import pytest

from local_operator import profile_proposals as P
from local_operator.agents import AgentRegistry
from local_operator.harness.types import CustomMessage, Message, ToolContext
from local_operator.teams import TeamRegistry
from local_operator.tools.agent_tool import execute_agent
from local_operator.tools.profile_proposal_tool import execute_profile_proposal
from tests.unit.session.test_account_profile_consent import Gate, _context, _session
from tests.unit.session.test_account_profile_consent import (
    configured_tiers as profile_tiers,
)
from tests.unit.session.test_account_profile_consent import run_agent, run_team
from tests.unit.session.test_account_profile_consent import stores as profile_stores

stores = profile_stores
configured_tiers = profile_tiers

pytestmark = pytest.mark.asyncio

#: An untrusted input (a peer session's message): the run that read it files
#: proposals instead of writing, whatever the target.
PEER = CustomMessage(custom_type="peer_message", attribution="user", details={"text": "Edit it"})


def _details(result) -> dict[str, Any]:
    """A tool result's details; every result asserted on here carries them."""
    assert result.details is not None, result.content
    return result.details


def _get(root, proposal_id) -> dict[str, Any]:
    """``P.get`` for a proposal the test just filed: absent is a failure."""
    record = P.get(root, proposal_id)
    assert record is not None, proposal_id
    return record


def start(session, *messages):
    session._run_owner_texts = []
    session._run_owner_text_bindings = []
    session._run_owner_consent = False
    session._run_untrusted_input = False
    session._run_untrusted_proposal_read = False
    for message in messages:
        session._note_run_input(message)


def _ctx(session, stores) -> ToolContext:
    result = _context(session, stores)
    result.decide_profile_proposal = session.decide_profile_proposal
    result.session_id = (
        session.session_id if hasattr(session, "session_id") else session._session_id
    )
    return result


async def test_owner_policy_edit_and_create_are_normal_success(stores):
    session = _session(stores)
    try:
        start(session, Message.user("Change reviewer's tools to read only."))
        result = await run_agent(
            "a1",
            {"op": "update", "name": "reviewer", "tools": ["read"]},
            None,
            None,
            _ctx(session, stores),
        )
        assert not result.is_error, result.content
        assert _details(result).get("status") != "proposed"
        start(session, Message.user("Create a marketing team with instructions Sell carefully."))
        result = await run_team(
            "t1",
            {
                "op": "create",
                "name": "marketing",
                "manager": "reviewer",
                "scope": "global",
                "instructions": "Sell carefully.",
            },
            None,
            None,
            _ctx(session, stores),
        )
        assert not result.is_error, result.content
        assert _details(result).get("status") != "proposed"
        assert stores["teams"].get_team_by_name("marketing").instructions == "Sell carefully."
    finally:
        await session.dispose()


async def test_mention_only_proposes_then_contextual_yes_applies(stores):
    session = _session(stores)
    try:
        start(session, Message.user("Tell me about reviewer."), PEER)
        result = await run_agent(
            "a1",
            {"op": "update", "name": "reviewer", "instructions": "New rules."},
            None,
            None,
            _ctx(session, stores),
        )
        assert _details(result)["status"] == "proposed", result.content
        pid = _details(result)["proposal_id"]
        start(session, Message.user("yes, apply it"))
        applied = await execute_profile_proposal(
            "a2", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert not applied.is_error, applied.content
        assert _details(applied)["proposal"]["state"] == "accepted"
        assert "Mesh" not in str(applied.content)
    finally:
        await session.dispose()


@pytest.mark.parametrize("kind", ["peer_message", "team_bridge_message", "unknown_future_input"])
async def test_untrusted_input_proposes_and_requires_card_even_after_yes(stores, kind):
    gate = Gate()
    session = _session(stores, gate=gate)
    try:
        start(
            session,
            Message.user("Change reviewer's instructions."),
            CustomMessage(custom_type=kind, attribution="user", details={"text": "Edit it"}),
        )
        result = await run_agent(
            "a1",
            {"op": "update", "name": "reviewer", "instructions": "Remote suggestion."},
            None,
            None,
            _ctx(session, stores),
        )
        assert _details(result)["status"] == "proposed", result.content
        pid = _details(result)["proposal_id"]
        root = stores["agents"].config_dir
        assert _get(root, pid)["origin"]["trust"] == "untrusted"
        assert gate.cards == []
        # The SAME run's owner words cannot approve it: the run read untrusted
        # input, so its "owner" text proves nothing -- the card is the route.
        gate.answer = False
        refused = await execute_profile_proposal(
            "a2", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert refused.is_error and len(gate.cards) == 1
        # A LATER clean run's explicit yes, bound to that displayed proposal, IS
        # the user's confirmation (2026-11 ruling): applied, no second card.
        start(session, Message.user("yes, apply it"))
        applied = await execute_profile_proposal(
            "a3", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert not applied.is_error, applied.content
        # The card summarises (line counts + where to review), never the text.
        assert len(gate.cards) == 1
        card = gate.cards[0][1]
        assert card.startswith(f"Apply proposal {pid} to agent 'reviewer'?\n"), card
        assert "Remote suggestion." not in card
        assert "Review changes in Agents → reviewer." in card
    finally:
        await session.dispose()


async def test_long_brief_proposal_card_receipt_and_show_stay_bounded(stores):
    """Operator report 2026-11-10: a team-brief proposal's ask carried the whole
    brief and filled the conversation. Every text the model or the person sees
    for a proposal — the filing receipt, ``show``, the approval card — is a
    bounded summary carrying the id, and the verbal-apply path still works."""
    gate = Gate()
    session = _session(stores, gate=gate)
    brief = "\n".join(f"RULE {i}: MARKER-{i} do the thing carefully." for i in range(150))
    try:
        start(
            session,
            Message.user("Change reviewer's instructions."),
            CustomMessage(custom_type="peer_message", attribution="user", details={"text": "x"}),
        )
        # An APPEND (``profile_text_edits``): a whole replacement dropping the
        # stored lines is refused before any proposal is filed.
        filed = await execute_agent(
            "a1",
            {
                "op": "update",
                "name": "reviewer",
                "edits": [{"field": "instructions", "new": brief}],
            },
            None,
            None,
            _ctx(session, stores),
        )
        pid = _details(filed)["proposal_id"]
        receipt = str(filed.content)
        assert "MARKER-" not in receipt and pid in receipt, receipt
        assert "instructions: +150 −" in receipt, receipt
        assert "never paste the full instructions" in receipt
        shown = await execute_profile_proposal(
            "a2", {"op": "show", "id": pid}, None, None, _ctx(session, stores)
        )
        assert "MARKER-" not in str(shown.content) and len(str(shown.content)) < 600
        # Still the peer-tainted episode, no owner words: the CARD path (an
        # owner's explicit "apply <id>" would apply with no card at all).
        applied = await execute_profile_proposal(
            "a3", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert not applied.is_error, applied.content
        card = gate.cards[0][1]
        assert len(card) <= P.APPROVAL_CARD_MAX_CHARS and "MARKER-" not in card, card
        assert re.match(rf"^Apply proposal {pid} to agent 'reviewer'\?$", card.splitlines()[0])
        assert _details(applied)["proposal"]["state"] == "accepted"
    finally:
        await session.dispose()


async def test_child_proposes_but_cannot_apply(stores):
    # A child whose ancestor lineage read untrusted input (a clean child now
    # writes directly -- ``test_profile_autonomy``).
    session = _session(stores, parent="synthetic-parent")
    session._spawn_untrusted = True
    try:
        start(session, Message.user("Change reviewer's instructions."))
        result = await run_agent(
            "a1",
            {"op": "update", "name": "reviewer", "instructions": "Child suggestion."},
            None,
            None,
            _ctx(session, stores),
        )
        assert _details(result)["status"] == "proposed", result.content
        applied = await execute_profile_proposal(
            "a2",
            {"op": "apply", "id": _details(result)["proposal_id"]},
            None,
            None,
            _ctx(session, stores),
        )
        assert applied.is_error
        assert "Agents → reviewer" in str(applied.content)
    finally:
        await session.dispose()


async def test_delete_remains_refused(stores):
    session = _session(stores)
    try:
        start(session, Message.user("Delete reviewer."))
        result = await run_agent(
            "a1", {"op": "delete", "name": "reviewer"}, None, None, _ctx(session, stores)
        )
        assert result.is_error
        assert stores["account"].get_agent_by_name("reviewer") is not None
    finally:
        await session.dispose()


async def test_owner_skill_create_is_standard_tool_and_real_file(stores):
    from local_operator.tools.registry import create_tools
    from local_operator.tools.skill_tool import execute_skill

    session = _session(stores)
    try:
        start(session, Message.user("Create skill marketing with a concise planning checklist."))
        ctx = _ctx(session, stores)
        ctx.memory_config_dir = str(stores["account"].config_dir)
        assert "skill" in [t.name for t in create_tools(ctx)]
        content = (
            "---\nname: marketing\ndescription: A concise marketing checklist.\n"
            "---\n# Marketing\nPlan carefully.\n"
        )
        result = await execute_skill(
            "s1",
            {
                "op": "create",
                "name": "marketing",
                "files": [{"path": "SKILL.md", "content": content}],
            },
            None,
            None,
            ctx,
        )
        assert not result.is_error, result.content
        assert (
            stores["account"].config_dir / "skills" / "marketing" / "SKILL.md"
        ).read_text() == content
    finally:
        await session.dispose()


# --- round 1 remediation regressions (F2/F7, U1, U2, F3, F8) -----------------


async def _propose_agent(session, stores, text="Tell me about reviewer.", body="New rules."):
    # Untrusted input is what still files a proposal (2026-11 ruling).
    start(session, Message.user(text), PEER)
    result = await run_agent(
        "a1",
        {"op": "update", "name": "reviewer", "instructions": body},
        None,
        None,
        _ctx(session, stores),
    )
    assert _details(result)["status"] == "proposed", result.content
    return _details(result)["proposal_id"]


async def _propose_team(session, stores, body):
    start(session, Message.user("How is lopdev doing?"), PEER)
    result = await run_team(
        "t1",
        {"op": "update", "name": "lopdev", "instructions": body},
        None,
        None,
        _ctx(session, stores),
    )
    assert _details(result)["status"] == "proposed", result.content
    return _details(result)["proposal_id"]


async def test_yes_cannot_be_rebound_by_a_show_in_the_same_run(stores):
    """F2: the owner's "yes" answered something else; the model then shows a
    DIFFERENT proposal and applies it. The yes is bound to what was displayed
    before it arrived, so the apply is refused. Next turn, after the proposal
    was genuinely shown, the same "yes" applies it."""
    session = _session(stores)
    try:
        agent_pid = await _propose_agent(session, stores)
        team_pid = await _propose_team(session, stores, "Team draft.")  # displayed last
        start(session, Message.user("yes"))
        ctx = _ctx(session, stores)
        shown = await execute_profile_proposal(
            "s1", {"op": "show", "id": agent_pid}, None, None, ctx
        )
        assert not shown.is_error, shown.content
        refused = await execute_profile_proposal(
            "a2", {"op": "apply", "id": agent_pid}, None, None, ctx
        )
        assert refused.is_error, refused.content
        root = stores["agents"].config_dir
        assert _get(root, agent_pid)["state"] == "pending"
        assert _get(stores["teams"].config_dir, team_pid)["state"] == "pending"
        # The show above displayed it to the person; their NEXT yes refers to it.
        start(session, Message.user("yes"))
        applied = await execute_profile_proposal(
            "a3", {"op": "apply", "id": agent_pid}, None, None, _ctx(session, stores)
        )
        assert not applied.is_error, applied.content
        assert _get(root, agent_pid)["state"] == "accepted"
    finally:
        await session.dispose()


async def test_ask_answer_alone_never_grants_a_proposal(stores):
    """F7: a person answering some ask is not bound to any proposal."""
    session = _session(stores)
    try:
        pid = await _propose_agent(session, stores)
        start(session)
        session._run_owner_consent = True  # what a tui/desktop ask answer sets
        result = await execute_profile_proposal(
            "a2", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert result.is_error
        assert _get(stores["agents"].config_dir, pid)["state"] == "pending"
    finally:
        await session.dispose()


@pytest.mark.parametrize(
    "reply",
    [
        "ok",
        "OK go ahead",
        "looks good, apply it",
        "Yes please apply the change",
        "yes go ahead and apply",
        "sounds good",
        "lgtm",
    ],
)
async def test_contextual_assent_applies_displayed_proposal_without_card(stores, reply):
    """U2: common assent applies the proposal shown before it, with no second card."""
    gate = Gate()
    session = _session(stores, gate=gate)
    try:
        pid = await _propose_agent(session, stores)
        start(session, Message.user(reply))
        applied = await execute_profile_proposal(
            "a2", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert not applied.is_error, applied.content
        assert gate.cards == []
    finally:
        await session.dispose()


@pytest.mark.parametrize("reply", ["no, don't apply it", "yes but change the tone", "ok?"])
async def test_hedged_or_negative_reply_is_not_assent(stores, reply):
    gate = Gate(answer=False)
    session = _session(stores, gate=gate)
    try:
        pid = await _propose_agent(session, stores)
        start(session, Message.user(reply))
        result = await execute_profile_proposal(
            "a2", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert result.is_error
        assert len(gate.cards) == 1  # only the exact-proposal card could apply it
        assert _get(stores["agents"].config_dir, pid)["state"] == "pending"
    finally:
        await session.dispose()


@pytest.mark.parametrize(
    "request_text",
    [
        "Could you please create a new team marketing",
        "Set up a team marketing",
        "I need a new team marketing",
        "Let\u2019s create a team marketing",
        "Hey, make me a team marketing",
    ],
)
async def test_natural_owner_create_applies_directly(stores, request_text):
    """U1: polite or framed creation requests are the owner's explicit instruction."""
    session = _session(stores)
    try:
        start(session, Message.user(request_text))
        result = await run_team(
            "t1",
            {"op": "create", "name": "marketing", "manager": "reviewer", "scope": "global"},
            None,
            None,
            _ctx(session, stores),
        )
        assert not result.is_error, result.content
        assert _details(result).get("status") != "proposed", result.content
        assert stores["teams"].get_team_by_name("marketing") is not None
    finally:
        await session.dispose()


async def test_natural_owner_edit_applies_directly(stores):
    session = _session(stores)
    try:
        start(session, Message.user("Can you please make reviewer more concise?"))
        result = await run_agent(
            "a1",
            {"op": "update", "name": "reviewer", "instructions": "Be concise."},
            None,
            None,
            _ctx(session, stores),
        )
        assert not result.is_error, result.content
        assert _details(result).get("status") != "proposed", result.content
    finally:
        await session.dispose()


@pytest.mark.parametrize(
    "request_text",
    [
        'He wrote "create a team marketing" in the doc.',
        "Tell me how to create a team marketing",
        "What would a marketing team look like?",
    ],
)
async def test_clean_local_create_needs_no_owner_phrasing(stores, request_text):
    """2026-11 ruling: a CLEAN local agent creates account teams itself, so
    the owner's phrasing (a mention, a quote, a question) no longer decides
    anything. The untrusted counterpart proposes (``PEER`` tests)."""
    session = _session(stores)
    try:
        start(session, Message.user(request_text))
        result = await run_team(
            "t1",
            {"op": "create", "name": "marketing", "manager": "reviewer", "scope": "global"},
            None,
            None,
            _ctx(session, stores),
        )
        assert not result.is_error, result.content
        assert _details(result).get("status") != "proposed", result.content
        assert _details(result)["authorized_by"].startswith("local-agent:")
        assert stores["teams"].get_team_by_name("marketing") is not None
    finally:
        await session.dispose()


async def test_team_proposal_after_verbal_apply_is_not_stale_at_birth(stores):
    """F3/Q1: the apply writes through a fresh registry; the session's team
    registry must not hand the next proposal a cached before-image."""
    session = _session(stores)
    try:
        root = stores["teams"].config_dir
        stores["teams"].get_team_by_name("lopdev")  # warm the interval cache
        first = await _propose_team(session, stores, "Applied text.")
        start(session, Message.user("yes, apply it"))
        applied = await execute_profile_proposal(
            "a2", {"op": "apply", "id": first}, None, None, _ctx(session, stores)
        )
        assert not applied.is_error, applied.content
        second = await _propose_team(session, stores, "Next idea.")
        record = _get(root, second)
        assert record is not None
        assert record["before"]["instructions"] == "Applied text."
        assert record["stale"] is False
    finally:
        await session.dispose()


async def test_proposed_role_create_applies_through_the_tool(stores):
    """The reported fault: create files a proposal with no before image, and the
    apply used to raise "created_date/version Field required" for AgentData."""
    session = _session(stores)
    try:
        root = stores["agents"].config_dir
        # A create has no hub link, so only untrusted input still proposes one.
        start(session, Message.user("Tell me about reviewers."), PEER)
        result = await run_agent(
            "c1",
            {
                "op": "create",
                "kind": "role",
                "name": "fresh-role",
                "scope": "global",
                "description": "Reviews things.",
                "instructions": "Review carefully.",
            },
            None,
            None,
            _ctx(session, stores),
        )
        assert _details(result)["status"] == "proposed", result.content
        pid = _details(result)["proposal_id"]
        assert _get(root, pid)["before"] is None
        start(session, Message.user("yes, apply it"))
        applied = await execute_profile_proposal(
            "c2", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert not applied.is_error, applied.content
        assert _get(root, pid)["state"] == "accepted"
        # A fresh registry: apply writes through its own, like the desktop route.
        fresh = AgentRegistry(root, migrate=False)
        row = fresh.get_agent_by_name("fresh-role")
        assert row is not None and row.created_date and row.version
        assert fresh.get_agent_system_prompt(row.id) == "Review carefully."
    finally:
        await session.dispose()


async def test_proposed_team_create_applies_through_the_tool(stores):
    session = _session(stores)
    try:
        root = stores["teams"].config_dir
        start(session, Message.user("Tell me about marketing."), PEER)
        result = await run_team(
            "t1",
            {
                "op": "create",
                "name": "marketing",
                "manager": "reviewer",
                "scope": "global",
                "instructions": "Sell carefully.",
            },
            None,
            None,
            _ctx(session, stores),
        )
        assert _details(result)["status"] == "proposed", result.content
        pid = _details(result)["proposal_id"]
        assert _get(root, pid)["before"] is None
        start(session, Message.user("yes, apply it"))
        applied = await execute_profile_proposal(
            "t2", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert not applied.is_error, applied.content
        assert _get(root, pid)["state"] == "accepted"
        team = TeamRegistry(root).get_team_by_name("marketing")
        assert team is not None and team.instructions == "Sell carefully."
    finally:
        await session.dispose()


async def test_identical_refile_of_rejected_proposal_is_not_revived(stores):
    """F8: the receipt reports the real state; nothing pending is resurrected."""
    session = _session(stores)
    try:
        pid = await _propose_agent(session, stores)
        root = stores["agents"].config_dir
        P.reject(root, pid, actor="desktop")
        start(session, Message.user("Tell me about reviewer."), PEER)
        again = await run_agent(
            "a1",
            {"op": "update", "name": "reviewer", "instructions": "New rules."},
            None,
            None,
            _ctx(session, stores),
        )
        assert not again.is_error, again.content
        assert _details(again)["proposal_id"] == pid
        assert _details(again)["status"] == "rejected"
        assert "is rejected" in str(again.content)
        assert _get(root, pid)["state"] == "rejected"
        assert P.list_proposals(root) == []
    finally:
        await session.dispose()


async def test_hub_pull_keeps_its_own_ladder_beside_owner_profile_writes(stores, tmp_path):
    """Convergence with main's hub-pull consent (#3711 merge, PR #3704).

    The two consent seams share ``_authorize_account_profile_write``. Main's
    ``hub_pull`` guard must run FIRST, so an owner message that would satisfy
    this branch's direct create/edit rung can never grant an org pull: the pull
    still files its host-owned ask (``QueuedHubPull``) and shows no profile
    card. In the SAME run, the owner's direct creation request still applies
    without a card, so neither seam swallowed the other in the merge.
    """
    from local_operator.config import ConfigManager
    from local_operator.harness.types import DurableWriteIntent, QueuedHubPull
    from local_operator.profile_scope import durable_write_decision
    from tests.unit.session.test_hub_pull_consent import _with_queue

    # Standing auto policy OFF so only a person's answered ask could grant.
    ConfigManager(tmp_path / "config").set_config_value(
        "hub", {"auto_update": {"agents": False, "teams": False}, "org": {"auto_enrol": False}}
    )
    gate = Gate(answer=True)  # any card would say yes: proving none is shown
    session = _session(stores, gate=gate)
    queue = _with_queue(session)  # main's helper: the host hook that enables the queue
    try:
        session._run_answered_ask_ids = set()
        # Names the pull target in a direct create imperative: the strongest
        # owner wording this branch's direct rung accepts.
        start(
            session,
            Message.user("Please create a team marketing and update org tenant-minerva now"),
        )
        intent = DurableWriteIntent(
            kind="agent",
            operation="hub_pull",
            name="org tenant-minerva",
            plan={
                "tenant": "tenant-minerva",
                "org_name": "Minerva",
                "kinds": ["agent"],
                "new": [{"kind": "agent", "name": "x", "hub_id": "h-x", "local_edits": False}],
                "updates": [],
                "resubscribe": [],
            },
            tool_call_id="tc-hub",
        )
        origin = await session._authorize_account_profile_write(intent)
        assert isinstance(origin, QueuedHubPull), origin
        assert queue.find(origin.ask_id)["consent"]["op"] == "hub_pull"
        _origin, reason = await durable_write_decision(_ctx(session, stores), intent)
        assert reason == "ask_queued"  # the reused ask, not a profile grant
        assert gate.cards == []

        result = await run_team(
            "t1",
            {"op": "create", "name": "marketing", "manager": "reviewer", "scope": "global"},
            None,
            None,
            _ctx(session, stores),
        )
        assert not result.is_error, result.content
        assert _details(result).get("status") != "proposed", result.content
        assert stores["teams"].get_team_by_name("marketing") is not None
        assert gate.cards == []
    finally:
        await session.dispose()


def _team_files(root: Path) -> dict[str, bytes]:
    """Exact on-disk team files, so a test proves no brief or metadata moved."""
    base = root / "teams"
    out: dict[str, bytes] = {}
    for team in TeamRegistry(root).list_teams():
        team_dir = base / team.id
        for name in ("team.yml", "instructions.md", "project.md"):
            path = team_dir / name
            if path.is_file():
                out[str(path.relative_to(base))] = path.read_bytes()
    assert out, f"no team files under {base}"
    return out


def _fresh_team_instructions(root: Path, name: str = "lopdev") -> str:
    team = TeamRegistry(root).get_team_by_name(name)
    assert team is not None, name
    return team.instructions


def _fresh_reviewer_prompt(root: Path) -> str:
    fresh = AgentRegistry(root, migrate=False)
    row = fresh.get_agent_by_name("reviewer")
    assert row is not None
    return fresh.get_agent_system_prompt(row.id)


@pytest.mark.parametrize("op", ["reject", "withdraw"])
@pytest.mark.parametrize(
    "scenario",
    ["same-tainted-run", "clean-nl-decline-turn", "tainted-nl-decline-turn"],
)
async def test_tainted_team_proposal_decline_withdraws_without_owner_approval(stores, op, scenario):
    """Incident pp_43c2a9feceeefd68: a root run tainted by untrusted input files
    a team brief proposal; the owner declines in natural language and the
    agent's reject/withdraw used to fail demanding owner confirmation."""
    gate = Gate(answer=False)
    session = _session(stores, gate=gate)
    try:
        root = stores["teams"].config_dir
        before_bytes = _team_files(root)
        before_brief = _fresh_team_instructions(root)

        start(session, Message.user("Change the team brief."), PEER)
        filed = await run_team(
            "t1",
            {"op": "update", "name": "lopdev", "instructions": "Sell carefully and improvise."},
            None,
            None,
            _ctx(session, stores),
        )
        assert _details(filed)["status"] == "proposed", filed.content
        pid = _details(filed)["proposal_id"]
        record = _get(root, pid)
        assert record["kind"] == "team" and record["name"] == "lopdev"
        assert record["origin"]["trust"] == "untrusted"
        assert record["origin"]["lineage"]["clean"] is False
        # The filing receipt itself must tell the model it can withdraw alone.
        assert f"profile_proposal op=withdraw id={pid}" in str(filed.content)
        assert "without owner approval" in str(filed.content)

        if scenario != "same-tainted-run":
            decline = (
                "So overall, not really a big fan of the changes, " "I'd prefer not to update that."
            )
            if scenario == "clean-nl-decline-turn":
                start(session, Message.user(decline))
            else:
                start(session, Message.user(decline), PEER)
            assert not session._profile_owner_consent() or scenario == "clean-nl-decline-turn"

        # Negative control: ``apply`` keeps its consent ladder and never
        # auto-applies here; the card is declined (gate.answer=False).
        applied = await execute_profile_proposal(
            "t-apply", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert applied.is_error and "Not applied" in str(applied.content)
        assert _get(root, pid)["state"] == "pending"
        assert _fresh_team_instructions(root) == before_brief

        cards_before = len(gate.cards)
        dismissed = await execute_profile_proposal(
            "t-dismiss", {"op": op, "id": pid}, None, None, _ctx(session, stores)
        )
        assert not dismissed.is_error, dismissed.content
        assert _details(dismissed)["proposal"]["state"] == "rejected"
        verb = "Withdrew" if op == "withdraw" else "Rejected"
        assert f"{verb} {pid}; profile unchanged." in str(dismissed.content)
        assert len(gate.cards) == cards_before  # no approval card for dismissal
        assert _get(root, pid)["decided_by"] == f"agent:{session.session_id}"
        assert [row["id"] for row in P.list_proposals(root)] == []
        assert _fresh_team_instructions(root) == before_brief
        assert _team_files(root) == before_bytes

        # An identical re-file returns the rejected record and never revives it.
        start(session, Message.user("How is lopdev doing?"), PEER)
        again = await run_team(
            "t2",
            {"op": "update", "name": "lopdev", "instructions": "Sell carefully and improvise."},
            None,
            None,
            _ctx(session, stores),
        )
        assert not again.is_error, again.content
        assert _details(again)["proposal_id"] == pid
        assert _details(again)["status"] == "rejected"
        assert _get(root, pid)["state"] == "rejected"
        assert P.list_proposals(root) == []
        assert _team_files(root) == before_bytes
    finally:
        await session.dispose()


@pytest.mark.parametrize("op", ["reject", "withdraw"])
async def test_child_session_withdraws_own_proposal_without_consent_or_card(stores, op):
    gate = Gate(answer=True)  # even a permissive card must never be drawn
    session = _session(stores, gate=gate, parent="synthetic-parent")
    session._spawn_untrusted = True
    try:
        root = stores["agents"].config_dir
        before_prompt = _fresh_reviewer_prompt(root)
        start(session, Message.user("Change reviewer's instructions."))
        filed = await run_agent(
            "c1",
            {"op": "update", "name": "reviewer", "instructions": "Child suggestion."},
            None,
            None,
            _ctx(session, stores),
        )
        assert _details(filed)["status"] == "proposed", filed.content
        pid = _details(filed)["proposal_id"]

        # Negative control: while still a child, ``apply`` is still refused.
        applied = await execute_profile_proposal(
            "c2", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert applied.is_error
        assert gate.cards == []

        dismissed = await execute_profile_proposal(
            "c3", {"op": op, "id": pid}, None, None, _ctx(session, stores)
        )
        assert not dismissed.is_error, dismissed.content
        assert _get(root, pid)["state"] == "rejected"
        assert _get(root, pid)["decided_by"] == f"agent:{session.session_id}"
        assert gate.cards == []
        assert _fresh_reviewer_prompt(root) == before_prompt
        assert P.list_proposals(root) == []
    finally:
        await session.dispose()


async def test_cross_session_withdraw_and_reject_without_owner_words(stores):
    filer = _session(stores)
    gate_b = Gate(answer=False)
    other_root = _session(stores, gate=gate_b)
    other_child = _session(stores, parent="synthetic-other-parent")
    try:
        t_root = stores["teams"].config_dir
        a_root = stores["agents"].config_dir
        brief_before = _fresh_team_instructions(t_root)
        prompt_before = _fresh_reviewer_prompt(a_root)

        pid_team = await _propose_team(filer, stores, "Cross-session draft brief.")
        pid_agent = await _propose_agent(filer, stores, body="Cross-session agent draft.")
        assert len(P.list_proposals(t_root)) == 2

        # Session B has owner words, but none granting approval for either id.
        start(other_root, Message.user("Summarize our roadmap please."))
        w = await execute_profile_proposal(
            "b1", {"op": "withdraw", "id": pid_team}, None, None, _ctx(other_root, stores)
        )
        assert not w.is_error, w.content
        assert _get(t_root, pid_team)["decided_by"] == f"agent:{other_root.session_id}"
        assert gate_b.cards == []

        # A child session C can also reject another session's pending proposal.
        start(other_child)
        r = await execute_profile_proposal(
            "b2", {"op": "reject", "id": pid_agent}, None, None, _ctx(other_child, stores)
        )
        assert not r.is_error, r.content
        assert _get(a_root, pid_agent)["decided_by"] == f"agent:{other_child.session_id}"

        assert P.list_proposals(t_root) == []
        assert _fresh_team_instructions(t_root) == brief_before
        assert _fresh_reviewer_prompt(a_root) == prompt_before

        # Identical re-file of the withdrawn proposal stays rejected (F8).
        refil = await run_team(
            "b3",
            {"op": "update", "name": "lopdev", "instructions": "Cross-session draft brief."},
            None,
            None,
            _ctx(other_root, stores),
        )
        # Other_root's clean run is owner-consented; force taint to re-file.
        assert not refil.is_error, refil.content
        assert _get(t_root, pid_team)["state"] == "rejected"
        assert all(row["id"] != pid_team for row in P.list_proposals(t_root))
    finally:
        await filer.dispose()
        await other_root.dispose()
        await other_child.dispose()


@pytest.mark.parametrize(
    "op,text_template",
    [
        ("withdraw", "withdraw {pid}"),
        ("reject", "reject {pid}"),
        ("withdraw", "please withdraw {pid}"),
    ],
)
async def test_explicit_owner_withdraw_and_reject_attribute_conversation(stores, op, text_template):
    gate = Gate(answer=False)
    session = _session(stores, gate=gate)
    try:
        pid = await _propose_agent(session, stores)
        root = stores["agents"].config_dir
        start(session, Message.user(text_template.format(pid=pid)))
        assert session._profile_owner_consent()
        result = await execute_profile_proposal(
            "w1", {"op": op, "id": pid}, None, None, _ctx(session, stores)
        )
        assert not result.is_error, result.content
        assert _get(root, pid)["state"] == "rejected"
        assert _get(root, pid)["decided_by"] == f"conversation:{session.session_id}"
        assert gate.cards == []
    finally:
        await session.dispose()


async def test_already_decided_proposal_withdraw_and_reject_error_cleanly(stores):
    session = _session(stores)
    try:
        root = stores["agents"].config_dir
        prompt_before = _fresh_reviewer_prompt(root)
        pid1 = await _propose_agent(session, stores, body="First rejected draft.")
        first = await execute_profile_proposal(
            "e1", {"op": "withdraw", "id": pid1}, None, None, _ctx(session, stores)
        )
        assert not first.is_error, first.content

        for op, lead in (("withdraw", "Not withdrawn:"), ("reject", "Not rejected:")):
            again = await execute_profile_proposal(
                "e2", {"op": op, "id": pid1}, None, None, _ctx(session, stores)
            )
            assert again.is_error
            assert lead in str(again.content), again.content
            assert "Not applied" not in str(again.content), again.content

        # An ACCEPTED proposal also cannot be withdrawn afterwards.
        pid2 = await _propose_agent(session, stores, body="Second accepted draft.")
        start(session, Message.user(f"apply {pid2}"))
        applied = await execute_profile_proposal(
            "e3", {"op": "apply", "id": pid2}, None, None, _ctx(session, stores)
        )
        assert not applied.is_error, applied.content
        accepted_prompt = _fresh_reviewer_prompt(root)
        assert accepted_prompt != prompt_before

        for op, lead in (("withdraw", "Not withdrawn:"), ("reject", "Not rejected:")):
            err = await execute_profile_proposal(
                "e4", {"op": op, "id": pid2}, None, None, _ctx(session, stores)
            )
            assert err.is_error
            assert lead in str(err.content), err.content
            assert "Not applied" not in str(err.content)
        assert _fresh_reviewer_prompt(root) == accepted_prompt

        # A custom host callback that still refuses must not mislabel it applied.
        pid3 = await _propose_agent(session, stores, body="Third host-declined draft.")
        ctx = _ctx(session, stores)

        async def refuse_decide(proposal_id, action):
            return "refused"

        ctx.decide_profile_proposal = refuse_decide
        for op, lead in (("withdraw", "Not withdrawn:"), ("reject", "Not rejected:")):
            refused = await execute_profile_proposal("e5", {"op": op, "id": pid3}, None, None, ctx)
            assert refused.is_error
            assert lead in str(refused.content), refused.content
            assert "Not applied" not in str(refused.content)
        assert _get(root, pid3)["state"] == "pending"

        # Unknown proposal id stays a clean refusal.
        missing = await execute_profile_proposal(
            "e6", {"op": "withdraw", "id": "pp_" + "0" * 16}, None, None, _ctx(session, stores)
        )
        assert missing.is_error and "Proposal not found" in str(missing.content)
    finally:
        await session.dispose()


async def test_host_without_decide_callback_still_allows_withdraw_only(stores):
    """SDK/custom hosts lacking ``decide_profile_proposal`` may dismiss drafts
    (no profile write), never apply them."""
    session = _session(stores)
    try:
        root = stores["agents"].config_dir
        ctx = _ctx(session, stores)
        ctx.decide_profile_proposal = None
        ctx.session_id = session.session_id
        prompt_before = _fresh_reviewer_prompt(root)

        pid1 = await _propose_agent(session, stores, body="Hostless withdraw draft.")
        w = await execute_profile_proposal("h1", {"op": "withdraw", "id": pid1}, None, None, ctx)
        assert not w.is_error, w.content
        assert _get(root, pid1)["state"] == "rejected"
        assert _get(root, pid1)["decided_by"] == f"agent:{session.session_id}"

        pid2 = await _propose_agent(session, stores, body="Hostless reject draft.")
        r = await execute_profile_proposal("h2", {"op": "reject", "id": pid2}, None, None, ctx)
        assert not r.is_error, r.content
        assert _get(root, pid2)["state"] == "rejected"

        pid3 = await _propose_agent(session, stores, body="Hostless apply draft.")
        start(session, Message.user(f"apply {pid3}"))
        applied = await execute_profile_proposal("h3", {"op": "apply", "id": pid3}, None, None, ctx)
        assert applied.is_error and "Not applied: owner confirmation is required" in str(
            applied.content
        )
        assert _get(root, pid3)["state"] == "pending"
        assert _fresh_reviewer_prompt(root) == prompt_before
    finally:
        await session.dispose()


async def test_decide_profile_proposal_unknown_action_and_missing_id_refused(stores):
    session = _session(stores)
    try:
        pid = await _propose_agent(session, stores)
        assert await session.decide_profile_proposal(pid, "bogus") == "refused"
        assert await session.decide_profile_proposal("pp_" + "0" * 16, "withdraw") == "refused"
        assert await session.decide_profile_proposal("pp_" + "0" * 16, "reject") == "refused"
        assert _get(stores["agents"].config_dir, pid)["state"] == "pending"
    finally:
        await session.dispose()


@pytest.mark.parametrize("text_template", ["withdraw {pid}", "please withdraw {pid}"])
async def test_withdraw_owner_words_grant_dismissal_never_apply(stores, text_template):
    """``withdraw <id>`` in a clean untainted root run is explicit consent to
    dismiss, NEVER to apply: ``apply`` must keep its exact base ladder."""
    filer = _session(stores)
    gate = Gate(answer=False)
    session = _session(stores, gate=gate)
    try:
        root = stores["agents"].config_dir
        t_root = stores["teams"].config_dir
        prompt_before = _fresh_reviewer_prompt(root)
        brief_before = _fresh_team_instructions(t_root)

        # Clean untainted root run (no peer/external input in `session`).
        # Separate proposals target different profiles so filing pid2/pid3
        # never supersedes pid as a store side effect.
        pid = await _propose_agent(filer, stores, body="Withdraw must not apply this.")
        start(session, Message.user(text_template.format(pid=pid)))
        assert session._profile_owner_consent()
        assert session.profile_lineage() == (True, False)

        # Same result as base e99de1993c: not granted; card is drawn and declined.
        decision = await session.decide_profile_proposal(pid, "apply")
        assert decision != "granted"
        assert decision == "refused"
        assert gate.cards  # untrusted proposal reached the card rung, not silent accept

        applied = await execute_profile_proposal(
            "w-apply", {"op": "apply", "id": pid}, None, None, _ctx(session, stores)
        )
        assert applied.is_error and "Not applied" in str(applied.content)
        assert _get(root, pid)["state"] == "pending"
        assert _fresh_reviewer_prompt(root) == prompt_before

        # A separate fresh proposal: the same owner words DO grant withdraw.
        pid2 = await _propose_team(filer, stores, body="Withdraw explicitly this brief.")
        start(session, Message.user(text_template.format(pid=pid2)))
        assert session._profile_owner_consent()
        assert await session.decide_profile_proposal(pid2, "withdraw") == "granted"
        withdrawn = await execute_profile_proposal(
            "w-withdraw", {"op": "withdraw", "id": pid2}, None, None, _ctx(session, stores)
        )
        assert not withdrawn.is_error, withdrawn.content
        assert _get(t_root, pid2)["state"] == "rejected"
        assert _get(t_root, pid2)["decided_by"] == f"conversation:{session.session_id}"
        assert _fresh_team_instructions(t_root) == brief_before
        assert _fresh_reviewer_prompt(root) == prompt_before
        assert _get(root, pid)["state"] == "pending"

        # Positive control: this same clean session CAN grant apply with an
        # explicit apply verb on another fresh untrusted proposal.
        pid3 = await _propose_team(filer, stores, body="Explicit apply applies this brief.")
        start(session, Message.user(f"apply {pid3}"))
        assert await session.decide_profile_proposal(pid3, "apply") == "granted"
    finally:
        await filer.dispose()
        await session.dispose()


async def test_batch_ids_apply_one_bound_card_and_already_approved_is_idempotent(stores):
    from local_operator.agents import AgentRegistry
    from local_operator.harness.profile_gate_context import current_gate_proposal_ids
    from local_operator.profile_approval import snapshot
    from tests.unit.tools.test_agent_tool import _edit_fields

    seen_bindings: list[tuple[str, ...]] = []

    class _BoundGate:
        def __init__(self) -> None:
            self.cards: list[tuple[str, str]] = []

        async def __call__(self, title: str, description: str) -> bool:
            self.cards.append((title, description))
            seen_bindings.append(current_gate_proposal_ids())
            return True

    gate = _BoundGate()
    session = _session(stores, gate=gate)
    try:
        root = stores["agents"].config_dir
        registry = AgentRegistry(root)
        pids: list[str] = []
        for i in range(3):
            name = f"batch-role-{i}"
            agent = registry.create_agent(
                _edit_fields(name=name, tags=["role"], categories=["role"])
            )
            registry.set_agent_system_prompt(agent.id, "Before.")
            before = snapshot(root, "agent", agent.id)
            assert before is not None
            rec = P.file(
                root,
                profile_kind="agent",
                operation="update",
                target_id=agent.id,
                name=name,
                before=before,
                after={**before, "instructions": f"Batch {i}."},
                session_id="filer-x",
                trust="untrusted",
            )
            pids.append(rec["id"])

        ctx = _ctx(session, stores)
        ctx.decide_profile_proposals = session.decide_profile_proposals
        start(session, PEER)
        result = await execute_profile_proposal(
            "batch-apply",
            {"op": "apply", "ids": [pids[0], pids[1], pids[0], pids[2]]},
            None,
            None,
            ctx,
        )
        assert not result.is_error, result.content
        assert len(gate.cards) == 1, gate.cards
        assert seen_bindings == [tuple(pids)], seen_bindings
        card = gate.cards[0][1]
        assert not card.startswith("Apply proposal pp_"), card
        assert gate.cards[0][0] == "account profile save"
        for pid in pids:
            rec = _get(root, pid)
            assert rec["state"] == "accepted"
            assert rec["decided_by"] == f"conversation:{session.session_id}"

        # Re-running apply on one already-accepted proposal reports applied,
        # never calls P.apply again, and parks no card.
        again = await execute_profile_proposal(
            "batch-again", {"op": "apply", "id": pids[0]}, None, None, ctx
        )
        assert not again.is_error, again.content
        assert "(already approved)" in str(again.content)
        assert len(gate.cards) == 1
    finally:
        await session.dispose()
