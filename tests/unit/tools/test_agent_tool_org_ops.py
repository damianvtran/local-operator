"""The ``agent`` tool's org ops: absent from the wire unless the Radient Team gate is open."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.agents import AgentRegistry
from local_operator.config import ConfigManager
from local_operator.harness.types import (
    DurableWriteIntent,
    QueuedHubPull,
    TextContent,
    ToolContext,
)
from local_operator.hub_org import eligibility
from local_operator.providers.radient_credentials import configured_radient_base_url
from local_operator.tools.agent_tool import build_agent_tool, execute_agent
from local_operator.tools.tool_docs import render_tool_doc

TENANT = "tenant-minerva"


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / ".local-operator"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    return root


def _seed(root: Path, orgs: list[dict[str, str]]) -> None:
    base = configured_radient_base_url(ConfigManager(root))

    def write(data: dict[str, Any]) -> None:
        data.update(base_url=base, checked_at=time.time(), orgs=orgs, account_id="acct")

    eligibility.update_record(root, write)


def _context(root: Path) -> ToolContext:
    return ToolContext(cwd=".", agent_registry=AgentRegistry(root))


def _tool(root: Path) -> Any:
    tool = build_agent_tool(_context(root))
    assert tool is not None
    return tool


def _run(root: Path, args: dict[str, Any]) -> str:
    async def go() -> Any:
        return await execute_agent("call", args, None, None, _context(root))

    result = asyncio.run(go())
    return " ".join(getattr(block, "text", "") for block in result.content)


def _ops(tool: Any) -> list[str]:
    return tool.parameters["properties"]["op"]["enum"]


def test_schema_omits_org_ops_when_signed_out(_isolated: Path) -> None:
    tool = _tool(_isolated)
    assert not {"org_list", "org_pull", "org_subscribe"} & set(_ops(tool))
    for prop in ("org", "kinds", "on_conflict", "uninstalled_only"):
        assert prop not in tool.parameters["properties"]
    doc = render_tool_doc(tool)
    assert "org_list" not in doc and "Radient Team" not in doc


def test_schema_omits_org_ops_with_no_team_plan(_isolated: Path) -> None:
    _seed(_isolated, [])
    assert "org_pull" not in _ops(_tool(_isolated))


def test_schema_carries_org_ops_for_a_member(_isolated: Path) -> None:
    _seed(_isolated, [{"tenant_id": TENANT, "tenant_name": "Minerva", "role": "member"}])
    tool = _tool(_isolated)
    assert {"org_list", "org_pull", "org_subscribe"} <= set(_ops(tool))
    assert {"on_conflict", "uninstalled_only"} <= set(tool.parameters["properties"])
    assert "org_subscribe" in render_tool_doc(tool)


def test_executor_refuses_org_ops_when_ineligible(_isolated: Path) -> None:
    assert "Radient Team feature" in _run(_isolated, {"op": "org_list"})


def test_uninstalled_lookup_only_accepts_team_listing(_isolated: Path) -> None:
    _seed(_isolated, [{"tenant_id": TENANT, "tenant_name": "Minerva", "role": "member"}])
    assert "requires op='org_list', kinds='team'" in _run(
        _isolated, {"op": "org_list", "kinds": "agent", "uninstalled_only": True}
    )


def test_hub_wins_needs_confirmation(_isolated: Path) -> None:
    _seed(_isolated, [{"tenant_id": TENANT, "tenant_name": "Minerva", "role": "member"}])
    text = _run(_isolated, {"op": "org_pull", "on_conflict": "adopt"})
    assert "confirm_replace=true" in text


# -- U2/Q1: org_pull resolves name= exactly as the CLI does --------------------------------


@pytest.fixture
def member_hub(_isolated: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from tests.unit.hub_org.test_pull import FakeOrgHub, _local_member

    _local_member(_isolated)
    _seed(_isolated, [{"tenant_id": TENANT, "tenant_name": "Minerva", "role": "member"}])
    hub = FakeOrgHub(configured_radient_base_url(ConfigManager(_isolated)))
    monkeypatch.setattr(eligibility, "person_client", lambda *_: (hub, "acct"))
    monkeypatch.setattr(
        "local_operator.hub_org.client.build_org_client",
        lambda _m: type("B", (), {"client": hub})(),
    )
    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync",
        lambda _m: ((lambda _t: hub), "ok"),
    )
    monkeypatch.setattr(
        "local_operator.hub_org.eligibility.eligible_orgs",
        lambda _cfg: [eligibility.OrgRef(TENANT, "Minerva", "member")],
    )
    return hub


SKILL_A = "33333333-3333-4333-8333-333333333333"
SKILL_B = "55555555-5555-4555-8555-555555555555"


@pytest.fixture
def standing_subscription(_isolated, member_hub):
    from local_operator.hub_org.settings import TeamSubscription

    pref = TeamSubscription(member_hub.base_url, "acct", TENANT)
    pref.set_selection(_isolated, {**pref.selection(_isolated), "subscribe": True})
    return pref


@pytest.mark.usefixtures("standing_subscription")
def test_org_pull_resolves_a_unique_prefix_and_names_the_id(_isolated: Path, member_hub) -> None:
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "x\n")
    member_hub.skills[SKILL_B] = _skill_doc("support-triage", "y\n")
    text = _run(_isolated, {"op": "org_pull", "kinds": "skill", "name": "acme-sty"})
    assert f"resolved 'acme-sty' → skill acme-style (id {SKILL_A})" in text
    assert f"skill acme-style id={SKILL_A}: pulled" in text
    assert "support-triage" not in text
    assert (_isolated / "skills" / "acme-style" / "SKILL.md").is_file()


def test_org_pull_refuses_an_ambiguous_prefix_with_candidates(_isolated: Path, member_hub) -> None:
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("support-triage", "x\n")
    member_hub.skills[SKILL_B] = _skill_doc("support-writer", "y\n")
    text = _run(_isolated, {"op": "org_pull", "name": "support"})
    assert "ambiguous" in text
    assert f"skill support-triage (id {SKILL_A})" in text
    assert f"skill support-writer (id {SKILL_B})" in text
    assert not (_isolated / "skills").exists()


@pytest.mark.usefixtures("standing_subscription")
def test_org_pull_exact_name_and_id_still_resolve(_isolated: Path, member_hub) -> None:
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("support", "x\n")
    member_hub.skills[SKILL_B] = _skill_doc("support-writer", "y\n")
    # Exact name beats the prefix it also is.
    assert f"skill support id={SKILL_A}: pulled" in _run(
        _isolated, {"op": "org_pull", "name": "support"}
    )
    assert f"skill support-writer id={SKILL_B}: pulled" in _run(
        _isolated, {"op": "org_pull", "name": SKILL_B}
    )
    assert "matches 'zzz'" in _run(_isolated, {"op": "org_pull", "name": "zzz"})


# -- agent-performable pulls/updates (hub_pull consent, 2026-11-09) -------------------
#
# The operator's request: agents must be able to pull from the org hub and update
# already-pulled items without sending non-technical users to a CLI. The linked
# arm applies available updates through the hub-sync merge (no LLM, conflicts
# reported, never forced); the safe class asks consent as ``hub_pull`` with a
# HOST-built plan; hub-wins adopt/reconcile stay ``sync`` + confirm_replace.

TEAM_ID = "22222222-2222-4222-8222-222222222222"


def _skill_body(root: Path, name: str) -> str:
    return (root / "skills" / name / "SKILL.md").read_text()


@pytest.mark.usefixtures("standing_subscription")
def test_org_pull_updates_linked_items_and_org_list_says_whether_current(
    _isolated: Path, member_hub
) -> None:
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "v1\n")
    first = _run(_isolated, {"op": "org_pull", "kinds": "skill"})
    assert f"skill acme-style id={SKILL_A}: pulled" in first
    assert "[linked as acme-style, current]" in _run(
        _isolated, {"op": "org_list", "kinds": "skill"}
    )
    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "v2\n")
    listed = _run(_isolated, {"op": "org_list", "kinds": "skill"})
    assert "[linked as acme-style, update-available]" in listed
    assert "op='org_pull' updates them" in listed
    text = _run(_isolated, {"op": "org_pull", "kinds": "skill"})
    # Previously: "already-linked" and nothing applied (the Victor incident).
    assert "already-linked" not in text
    assert "skill acme-style: updated to revision skill-rev-1" in text, text
    assert "v2" in _skill_body(_isolated, "acme-style")
    assert "[linked as acme-style, current]" in _run(
        _isolated, {"op": "org_list", "kinds": "skill"}
    )


@pytest.mark.usefixtures("standing_subscription")
def test_org_pull_update_keeps_local_edits_and_never_forces(
    _isolated: Path, member_hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.hub_sync import service as svc
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "line one\n")
    _run(_isolated, {"op": "org_pull", "kinds": "skill"})
    path = _isolated / "skills" / "acme-style" / "SKILL.md"
    path.write_text(path.read_text().replace("line one", "my own edit"))
    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "hub rewrite\n")
    calls: list[dict[str, Any]] = []
    real = svc.apply_items

    def spy(ctx: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return real(ctx, **kwargs)

    monkeypatch.setattr(svc, "apply_items", spy)
    listed = _run(_isolated, {"op": "org_list", "kinds": "skill"})
    assert "update-available" in listed
    _run(_isolated, {"op": "org_pull", "kinds": "skill"})
    # The update-all door: prefer/replace are ignored there, and no LLM merge.
    (call,) = calls
    assert call["all_available"] is True and call["allow_llm"] is False
    assert call.get("replace") is None and call.get("prefer", "none") == "none"
    assert "my own edit" in path.read_text()


def test_needs_review_is_reported_not_forced() -> None:
    from local_operator.hub_org.consent import PullPlan, apply_linked
    from local_operator.hub_sync.report import ApplyReport, ItemMergeReport

    plan = PullPlan(tenant=TENANT, org_name="Minerva", kinds=("agent",))
    plan.checks = [type("C", (), {"kind": "agent", "hub_id": "h", "remote_revision": '"r2"'})()]
    report = ApplyReport(
        (ItemMergeReport("agent", "id", "writer", "h", "needs-review", message="instructions"),)
    )
    import local_operator.hub_sync.service as svc

    original = svc.apply_items, svc.sync_context
    svc.apply_items = lambda _ctx, **_k: report  # type: ignore[assignment]
    svc.sync_context = lambda _m: type("Ctx", (), {})()  # type: ignore[assignment]
    try:
        lines = apply_linked(object(), plan, client=None)
    finally:
        svc.apply_items, svc.sync_context = original
    assert lines == [
        "agent writer: needs-review (local edits conflict with the hub; kept, not forced)"
        " (instructions)"
    ]


class _Scoped:
    """A conversation-scoped registry: the shape that makes account writes need consent."""

    def __init__(self, account: AgentRegistry) -> None:
        self.global_registry = account
        self.session_registry = object()
        self.config_dir = account.config_dir

    def __getattr__(self, name: str) -> Any:
        return getattr(self.global_registry, name)


def _scoped_run(root: Path, args: dict[str, Any], decide) -> tuple[Any, list[Any]]:
    seen: list[Any] = []

    async def authorize(intent: Any) -> Any:
        seen.append(intent)
        return decide(intent)

    context = ToolContext(
        cwd=".",
        agent_registry=_Scoped(AgentRegistry(root)),
        authorize_durable_write=authorize,
    )

    async def go() -> Any:
        return await execute_agent("call", args, None, None, context)

    return asyncio.run(go()), seen


def test_safe_pull_asks_as_hub_pull_with_a_host_plan_and_queues(
    _isolated: Path, member_hub
) -> None:
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "x\n")
    member_hub.teams[TEAM_ID] = {
        "id": TEAM_ID,
        "tenant_id": TENANT,
        "name": "lopdev",
        "description": "org",
        "manager": "manager",
        "members": [],
        "instructions": "Org brief.",
        "project": "",
    }
    result, seen = _scoped_run(
        _isolated,
        {"op": "org_pull"},
        lambda intent: QueuedHubPull(ask_id="a-9", tenant=TENANT),
    )
    text = " ".join(block.text for block in result.content)
    assert not result.is_error and result.details["status"] == "ask_queued"
    assert "ask a-9" in text and "End your turn" in text and "`lop " not in text
    (intent,) = seen
    assert intent.operation == "hub_pull" and intent.plan["tenant"] == TENANT
    assert {(r["kind"], r["name"]) for r in intent.plan["new"]} == {
        ("skill", "acme-style"),
        ("team", "lopdev"),
    }
    # Nothing was written before the answer.
    assert not (_isolated / "skills" / "acme-style").exists()


@pytest.mark.parametrize("reason", [None, "declined"])
def test_unconsented_safe_pull_writes_nothing_and_names_no_cli(
    _isolated: Path, member_hub, reason
) -> None:
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "x\n")
    result, _ = _scoped_run(_isolated, {"op": "org_pull", "kinds": "skill"}, lambda _i: None)
    text = " ".join(block.text for block in result.content)
    assert result.is_error and "`lop " not in text and "lop agents sync" not in text
    assert not (_isolated / "skills" / "acme-style").exists()


@pytest.mark.parametrize("inherited,selected", [(True, False), (False, True)])
@pytest.mark.parametrize("subscribe", [True, False])
def test_private_skill_manual_pull_matches_its_own_policy(
    _isolated, member_hub, inherited, selected, subscribe
):
    from local_operator.hub_org.consent import standing_policy_covers
    from local_operator.hub_org.settings import TeamSubscription
    from tests.unit.hub_org.test_pull import _skill_doc

    ConfigManager(_isolated).set_config_value("hub", {"org": {"auto_enrol": inherited}})
    pref = TeamSubscription(member_hub.base_url, "acct", TENANT)
    pref.set_selection(
        _isolated,
        {"agent": inherited, "skill": selected, "team": inherited, "subscribe": subscribe},
    )
    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "private\n")

    def authorize(intent):
        return (
            f"auto-policy:hub_pull:{TENANT}"
            if standing_policy_covers(_isolated, intent.plan)
            else None
        )

    args = {"op": "org_pull", "kinds": "skill", "name": SKILL_A}
    result, seen = _scoped_run(_isolated, args, authorize)
    allowed = selected and subscribe
    assert len(seen) == 1 and bool(result.is_error) is not allowed
    assert (_isolated / "skills" / "acme-style" / "SKILL.md").is_file() is allowed
    if not allowed:
        # Missing a host ask channel cannot turn an explicit opt-out into a grant.
        _run(_isolated, args)
        assert not (_isolated / "skills" / "acme-style").exists()


@pytest.mark.usefixtures("standing_subscription")
def test_manual_pull_of_previously_seen_skill_needs_consent(_isolated, member_hub):
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "private\n")
    eligibility.update_record(
        _isolated, lambda record: record.update(seen={TENANT: {"skill": [SKILL_A]}})
    )
    args = {"op": "org_pull", "kinds": "skill", "name": SKILL_A}
    _run(_isolated, args)
    assert not (_isolated / "skills" / "acme-style").exists()
    result, _ = _scoped_run(_isolated, args, lambda _: "ask:confirmed")
    assert not result.is_error and (_isolated / "skills" / "acme-style" / "SKILL.md").is_file()


@pytest.mark.parametrize("field", ["skill", "subscribe"])
def test_stale_manual_grant_cannot_write_after_choice_changes(
    _isolated, member_hub, standing_subscription, field
):
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "private\n")

    def disable(intent):
        assert intent.plan["auto_sync"][field] is True
        standing_subscription.set_selection(_isolated, {**intent.plan["auto_sync"], field: False})
        return f"auto-policy:hub_pull:{TENANT}"

    args = {"op": "org_pull", "kinds": "skill"}
    _, old = _scoped_run(_isolated, args, disable)
    _, new = _scoped_run(_isolated, args, lambda _: None)
    assert old[0].plan["binding"] != new[0].plan["binding"]
    assert not (_isolated / "skills" / "acme-style").exists()


def test_granted_safe_pull_applies(_isolated: Path, member_hub) -> None:
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "x\n")
    result, seen = _scoped_run(
        _isolated, {"op": "org_pull", "kinds": "skill"}, lambda _i: "ask:a-1"
    )
    assert not result.is_error and seen[0].operation == "hub_pull"
    assert (_isolated / "skills" / "acme-style" / "SKILL.md").is_file()


def test_a_granted_pull_writes_under_the_hosts_authorization(
    _isolated: Path, member_hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every hub write of an agent's org pull is journaled as ``org_pull`` with
    the HOST's ``authorized_by`` (here an answered ask), the evidence a bound
    session reads before adopting a team roster addition the pull applied
    (network/move_team.py, "Hub roster additions")."""
    from local_operator.hub_org import pull as pull_mod
    from local_operator.hub_sync import apply_origin
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "x\n")
    seen: list[Any] = []
    real = pull_mod.pull_all

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(apply_origin.current())
        return real(*args, **kwargs)

    monkeypatch.setattr(pull_mod, "pull_all", spy)
    result, _ = _scoped_run(_isolated, {"op": "org_pull", "kinds": "skill"}, lambda _i: "ask:a-1")
    assert not result.is_error
    assert seen == [apply_origin.ApplyOrigin("org_pull", "ask:a-1")]
    assert apply_origin.current() is None  # Nothing leaks past the call.


def _flaky_skill_list(hub: Any, first: str) -> list[str]:
    """Make the hub's FIRST skill list fail (``"error"``) or return nothing
    (``"empty"``), and every later one succeed with ``acme-style``: the
    catalogue changing between the plan's read and any later read."""
    from tests.unit.hub_org.test_pull import _skill_doc

    calls: list[str] = []
    real = hub.list_org_skills

    def listing(tenant: str) -> list[dict[str, Any]]:
        calls.append("skill")
        if len(calls) == 1:
            if first == "error":
                raise RuntimeError("synthetic transient list failure")
            return []
        hub.skills.setdefault(SKILL_A, _skill_doc("acme-style", "x\n"))
        return real(tenant)

    hub.list_org_skills = listing
    return calls


@pytest.mark.parametrize("first", ["error", "empty"])
def test_empty_or_failed_plan_never_pulls_without_consent(
    _isolated: Path, member_hub, first
) -> None:
    """Review R2: an empty/failed plan used to skip consent and then run a fresh
    all-catalogue pull that found (and installed) work nobody was asked about."""
    calls = _flaky_skill_list(member_hub, first)
    result, seen = _scoped_run(_isolated, {"op": "org_pull", "kinds": "skill"}, lambda _i: None)
    text = " ".join(block.text for block in result.content)
    assert seen == [] and calls == ["skill"], (seen, calls)  # no second, unapproved read
    assert not (_isolated / "skills" / "acme-style").exists()
    assert ("check failed" in text) is (first == "error"), text


def test_granted_pull_is_pinned_to_the_planned_items(_isolated: Path, member_hub) -> None:
    """Review R2: the run writes exactly the plan the grant covered; an item the
    hub publishes after planning is not pulled on the old yes."""
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "x\n")

    def decide(intent: Any) -> str:
        assert [r["hub_id"] for r in intent.plan["new"]] == [SKILL_A]
        member_hub.skills[SKILL_B] = _skill_doc("late-arrival", "y\n")  # published meanwhile
        return "ask:a-1"

    result, _ = _scoped_run(_isolated, {"op": "org_pull", "kinds": "skill"}, decide)
    assert not result.is_error
    assert (_isolated / "skills" / "acme-style" / "SKILL.md").is_file()
    assert not (_isolated / "skills" / "late-arrival").exists()


def test_hub_wins_adopt_stays_a_sync_intent_not_hub_pull(_isolated: Path, member_hub) -> None:
    from tests.unit.hub_org.test_pull import _skill_doc

    member_hub.skills[SKILL_A] = _skill_doc("acme-style", "x\n")
    result, seen = _scoped_run(
        _isolated,
        {"op": "org_pull", "kinds": "skill", "on_conflict": "adopt", "confirm_replace": True},
        lambda _i: None,
    )
    assert result.is_error and [i.operation for i in seen] == ["sync"]
    assert seen[0].plan is None


@pytest.mark.asyncio
async def test_subscription_changes_only_after_the_host_ask(_isolated, member_hub, monkeypatch):
    from local_operator.hub_org import enrol
    from local_operator.hub_org.settings import TeamSubscription

    ConfigManager(_isolated).set_config_value("hub", {"org": {"auto_enrol": False}})
    pref = TeamSubscription(member_hub.base_url, "acct", TENANT)
    monkeypatch.setattr(eligibility, "person_client", lambda *_: (member_hub, "acct"))
    monkeypatch.setattr(
        member_hub,
        "list_memberships",
        lambda: [
            {
                "tenant_id": TENANT,
                "role": "member",
                "status": "active",
                "plan": {"status": "active"},
            }
        ],
        raising=False,
    )
    synced = []
    monkeypatch.setattr(enrol, "prompt_team_sync", synced.append)
    answers = iter(["auto-policy:hub_pull", QueuedHubPull("a1", TENANT), "ask:a1"])

    async def authorize(intent: DurableWriteIntent) -> str | QueuedHubPull:
        assert intent.operation == "org_subscribe" and intent.operator_only
        assert intent.plan is not None and intent.plan["binding"] == pref.binding_key()
        return next(answers)

    context = ToolContext(
        cwd=".", agent_registry=AgentRegistry(_isolated), authorize_durable_write=authorize
    )
    args = {"op": "org_subscribe", "org": TENANT, "confirm_replace": True}
    await execute_agent("untrusted", args, None, None, context)
    assert not pref.enabled(_isolated) and not synced
    queued = await execute_agent("queue", args, None, None, context)
    assert queued.details is not None and queued.details["status"] == "ask_queued"
    assert not pref.enabled(_isolated)
    await execute_agent("affirmed", args, None, None, context)
    assert pref.enabled(_isolated) and synced == [_isolated]
    again = await execute_agent("same", args, None, None, context)
    assert "already on" in " ".join(b.text for b in again.content if isinstance(b, TextContent))
    assert synced == [_isolated]


@pytest.mark.asyncio
async def test_exact_team_pull_obeys_grant_and_refreshes_session_registry(
    _isolated: Path, member_hub, monkeypatch
) -> None:
    from local_operator.teams import TeamRegistry

    member_hub.teams[TEAM_ID] = {
        "id": TEAM_ID,
        "name": "release-crew",
        "tenant_id": TENANT,
        "instructions": "Team brief",
        "manager": "manager",
    }
    monkeypatch.setattr(eligibility, "person_client", lambda *_: (member_hub, "acct"))
    registry = TeamRegistry(_isolated)
    grants = []

    async def authorize(intent):
        grants.append(intent)
        return "ask:a1" if len(grants) == 2 else None

    context = ToolContext(
        cwd=".",
        agent_registry=AgentRegistry(_isolated),
        team_registry=registry,
        authorize_durable_write=authorize,
    )
    args = {"op": "org_pull", "name": TEAM_ID, "org": TENANT, "kinds": "team"}
    await execute_agent("deny", args, None, None, context)
    assert registry.get_team_by_name("release-crew") is None
    result = await execute_agent("allow", args, None, None, context)
    assert "pulled" in " ".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )
    assert registry.get_team_by_name("release-crew") is not None
    assert [(r["kind"], r["hub_id"]) for r in grants[1].plan["new"]] == [("team", TEAM_ID)]


def test_cross_org_pull_is_refused(_isolated: Path, member_hub) -> None:
    result, seen = _scoped_run(
        _isolated, {"op": "org_pull", "org": "tenant-elsewhere"}, lambda _i: "ask:a-1"
    )
    assert result.is_error and seen == []
    assert "no eligible organization" in " ".join(b.text for b in result.content)
