"""Desktop auth, the daemon Team pass and tool discovery over actual tenant HTTP."""

from __future__ import annotations

import asyncio
import io
import json
import secrets
import time
import zipfile
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from local_operator.agents import AgentRegistry
from local_operator.harness.types import TextContent, ToolContext
from local_operator.hub_org import eligibility as el
from local_operator.hub_org.settings import TeamSubscription
from local_operator.server.app import app
from local_operator.server.routes import desktop_radient
from local_operator.teams import TeamRegistry
from local_operator.tools.agent_tool import execute_agent
from tests.e2e.test_desktop_controls import request_id
from tests.e2e.test_desktop_radient import serve

pytestmark = [pytest.mark.e2e, pytest.mark.asyncio]
T1 = "org-one"
TEAM_ONE = "11111111-1111-4111-8111-111111111111"
TEAM_TWO = "22222222-2222-4222-8222-222222222222"
ROLE_ONE = "33333333-3333-4333-8333-333333333333"
LIST = f"tenants/{T1}/teams"


class TeamHub:
    def __init__(self) -> None:
        self.app = FastAPI()
        self.calls: list[str] = []
        self.team_reads: list[tuple[str, str]] = []
        self.agent_reads: list[str] = []
        self.agent_archives: list[str] = []
        self.agents: dict[str, dict[str, Any]] = {}
        self.fail_membership_at: set[int] = set()
        self.detail_pause: dict[str, tuple[asyncio.Event, asyncio.Event]] = {}
        self.teams: dict[str, dict[str, Any]] = {}
        self.add(TEAM_ONE, "release-crew")

        @self.app.get("/v1/{path:path}")
        async def hub(path: str, request: Request):
            bearer = request.headers.get("authorization")
            if bearer is None or bearer not in {"Bearer member-a", "Bearer member-b"}:
                return JSONResponse({"code": "unauthenticated"}, status_code=401)
            self.calls.append(path)
            if path == "me/memberships":
                if self.calls.count(path) in self.fail_membership_at:
                    return JSONResponse({"code": "temporarily_unavailable"}, status_code=503)
                return {
                    "result": {
                        "memberships": [
                            self.member(T1, "member", "active"),
                            self.member("org-free", "owner", "inactive"),
                            self.member("org-invalid-role", "guest", "active"),
                        ]
                    }
                }
            if path == LIST:
                return {
                    "result": {
                        "teams": [
                            {k: doc[k] for k in ("id", "name", "description", "revision")}
                            for doc in self.teams.values()
                        ]
                    }
                }
            if path == f"tenants/{T1}/agents":
                return {
                    "result": {
                        "records": [
                            {k: doc[k] for k in ("id", "name", "revision")}
                            for doc in self.agents.values()
                        ],
                        "total_pages": 1,
                    }
                }
            if path.startswith("agents/") and path.endswith("/download"):
                agent_id = path.split("/")[1]
                if agent_id in self.agents:
                    self.agent_archives.append(agent_id)
                    blob = io.BytesIO()
                    with zipfile.ZipFile(blob, "w") as archive:
                        archive.writestr("agent.yml", json.dumps(self.agents[agent_id]))
                        archive.writestr("system_prompt.md", "Coordinate the synthetic release.")
                    return Response(blob.getvalue(), media_type="application/zip")
            if path.startswith("agents/") and (agent_id := path.split("/", 1)[1]) in self.agents:
                self.agent_reads.append(agent_id)
                return {"result": self.agents[agent_id]}
            if path.startswith("teams/") and (team_id := path.split("/", 1)[1]) in self.teams:
                self.team_reads.append((team_id, bearer))
                if team_id in self.detail_pause:
                    entered, release = self.detail_pause[team_id]
                    entered.set()
                    await release.wait()
                return {"result": self.teams[team_id]}
            return JSONResponse({"code": "not_found"}, status_code=404)

    @staticmethod
    def member(tenant: str, role: str, plan: str) -> dict[str, Any]:
        return {
            "tenant_id": tenant,
            "tenant_name": tenant,
            "status": "active",
            "role": role,
            "plan": {"status": plan},
        }

    def add(self, hub_id: str, name: str) -> None:
        self.teams[hub_id] = {
            "id": hub_id,
            "tenant_id": T1,
            "name": name,
            "visibility": "org",
            "description": f"Runs delivery for {name}",
            "instructions": "Original brief.",
            "revision": '"one"',
            "content_revision": 1,
            "manager": "manager",
            "members": [],
        }


def _get(tenant: str = T1, *, account: str = "a") -> dict[str, Any]:
    return {
        "operation": "org_team_subscription.get",
        "tenant_id": tenant,
        "account_id": account,
    }


def _set(enabled: Any, tenant: str = T1, *, account: str = "a") -> dict[str, Any]:
    return {
        "operation": "org_team_subscription.set",
        "tenant_id": tenant,
        "account_id": account,
        "request_id": request_id(),
        "payload": {"enabled": enabled},
    }


def _login(store: Any, account: str):
    return store.upsert_credential(
        "radient",
        {
            "type": "oauth",
            "account_id": account,
            "access": f"member-{account}",
            "refresh": "synthetic-refresh",
            "expires": int(time.time() * 1000) + 3_600_000,
        },
    )


async def test_desktop_first_sync_and_cached_absent_lookup(headless_tui_env, monkeypatch) -> None:
    from local_operator.hub_org import enrol

    root = headless_tui_env
    token = secrets.token_hex(32)
    stub = TeamHub()
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    (root / "config.yml").write_text("version: 0.0.0\nvalues: {hub: {org: {auto_enrol: false}}}\n")
    loop = asyncio.get_running_loop()
    completed: asyncio.Queue[None] = asyncio.Queue()
    real_sync = enrol.sync_new_teams

    def observed_sync(config_dir):
        try:
            return real_sync(config_dir)
        finally:
            loop.call_soon_threadsafe(completed.put_nowait, None)

    def expire_list(data):
        data["team_catalogue"][T1]["next_check"] = time.time() - 1

    async def poll_again() -> None:
        while not completed.empty():
            completed.get_nowait()
        # Wake the same scheduled worker, not the 15-minute full update check.
        app.state.hub_sync._team_wake.set()
        await asyncio.wait_for(completed.get(), 5)

    monkeypatch.setattr(enrol, "sync_new_teams", observed_sync)
    async with serve(stub.app) as upstream:
        hub = upstream + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", hub)
        monkeypatch.setattr(desktop_radient, "base_url", lambda: hub)
        async with serve(app) as desktop, httpx.AsyncClient(base_url=desktop) as client:
            path = "/v1/desktop/radient"
            assert (await client.post(path, json=_get())).status_code == 401
            client.headers["Authorization"] = "Bearer " + token
            await client.get("/v1/auth/status")
            capabilities = (await client.get("/v1/capabilities")).json()["result"]
            assert capabilities["features"]["org_team_subscription"] == 1
            no_person = await client.post(path, json=_get())
            assert (
                no_person.status_code == 409
                and no_person.json()["detail"]["code"] == "radient_no_credential"
            )
            assert stub.calls == []
            store = app.state.desktop_auth.store
            a = _login(store, "a")
            for tenant, code in (
                ("wrong-tenant", "not_a_member"),
                ("org-free", "team_plan_required"),
                ("org-invalid-role", "not_a_member"),
            ):
                denied = await client.post(path, json=_set(True, tenant))
                assert denied.status_code == 403 and denied.json()["detail"]["code"] == code
            before = list(stub.calls)
            for invalid in (_set("true"), _set(1), {**_set(True), "request_id": None}):
                assert (await client.post(path, json=invalid)).status_code == 422
            assert stub.calls == before
            assert (await client.post(path, json=_get())).json()["result"]["data"] == {
                "enabled": False
            }
            await poll_again()
            assert LIST not in stub.calls  # inherited opt-out; no fast GET
            assert el.eligible_orgs(root) == []  # stale/absent gate at enable time

            on = _set(True)
            response = await client.post(path, json=on)
            assert response.status_code == 200, response.text
            assert response.json()["result"]["data"] == {"enabled": True}
            await asyncio.wait_for(completed.get(), 5)
            teams = TeamRegistry(root)
            assert teams.get_team_by_name("release-crew") is not None
            assert [p for p in stub.calls if p.startswith(("tenants/", "teams/"))] == [
                LIST,
                f"teams/{TEAM_ONE}",
            ]
            assert (await client.post(path, json=on)).status_code == 200
            assert (await client.post(path, json=_set(True))).status_code == 200

            stub.add(TEAM_TWO, "build-crew")
            el.update_record(root, expire_list)
            await poll_again()
            # Cross-registry snapshots intentionally retain a short read TTL.
            teams = TeamRegistry(root)
            assert teams.get_team_by_name("build-crew") is not None
            assert stub.calls.count(LIST) == 2 and stub.calls.count(f"teams/{TEAM_ONE}") == 1

            off = await client.post(path, json=_set(False))
            assert off.json()["result"]["data"] == {"enabled": False}
            stub.add("33333333-3333-4333-8333-333333333333", "private-new")
            el.update_record(root, expire_list)
            await poll_again()
            assert stub.calls.count(LIST) == 2
            before = list(stub.calls)
            args = {"op": "org_list", "org": T1, "kinds": "team", "uninstalled_only": True}
            context = ToolContext(cwd=str(root), agent_registry=AgentRegistry(root))
            for query in ("delivery", "private-new"):
                found = await execute_agent(
                    "discover", {**args, "query": query}, None, None, context
                )
                text = " ".join(
                    block.text for block in found.content if isinstance(block, TextContent)
                )
                assert "private-new [absent]" in text and "release-crew" not in text
            assert stub.calls[len(before) :] == [LIST]  # no linked checks, docs or installs
            assert teams.get_team_by_name("private-new") is None

            from local_operator.config import ConfigManager, read_config_values
            from local_operator.hub_sync import policies, provenance

            # Linked revision updates have their own runner and policy. The
            # first elapsed tick is its existing upgrade grace, not part of discovery.
            runner = app.state.hub_sync
            await runner.tick(reason="startup")
            stub.teams[TEAM_ONE].update(
                instructions="Linked revision two.", revision='"two"', content_revision=2
            )
            linked = await runner.tick(reason="timer")
            assert linked.applied == 1, linked
            team = TeamRegistry(root).get_team_by_name("release-crew")
            assert team is not None and team.instructions == "Linked revision two."
            assert teams.get_team_by_name("private-new") is None
            baseline = provenance.read_baseline(root, "team", team.id)
            assert baseline is not None and baseline.identity is not None
            policy = policies.read_policy(read_config_values(root) or {}, baseline.identity)
            assert policy.policy.subscribe
            policies.update_policy(
                ConfigManager(root),
                baseline.identity,
                expected_revision=policy.revision,
                subscribe=False,
            )
            before = stub.calls.count(f"teams/{TEAM_ONE}")
            stub.teams[TEAM_ONE].update(
                instructions="Blocked by link policy.", revision='"three"', content_revision=3
            )
            await runner.tick(reason="timer")
            assert stub.calls.count(f"teams/{TEAM_ONE}") == before
            after = TeamRegistry(root).get_team_by_name("release-crew")
            assert after is not None and after.instructions == "Linked revision two."

            # A different account cannot spend A's live cache, even if it is
            # also a member of T1. A's stored preference is not B's preference.
            store.delete_credential(a.id)
            _login(store, "b")
            distinct = TeamSubscription(hub, "b", T1)
            distinct.set_enabled(root, True)
            answer = await client.post(path, json=_get(account="b"))
            assert answer.status_code == 200
            assert answer.json()["result"]["data"] == {"enabled": True}
            found = await execute_agent("discover", args, None, None, context)
            text = " ".join(block.text for block in found.content if isinstance(block, TextContent))
            assert "Team member is required" in text and "private-new" not in text
            assert TeamSubscription(hub, "a", T1).enabled(root) is False


async def test_first_sync_retries_one_membership_failure_on_its_own_cadence(
    headless_tui_env, monkeypatch
) -> None:
    from local_operator.hub_org import enrol, team_catalogue

    root = headless_tui_env
    stub = TeamHub()
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    (root / "config.yml").write_text("values: {hub: {org: {auto_enrol: false}}}\n")
    # Only the existing cadence is shortened. The actual daemon loop must do
    # the retry without a second manual wake or a slow eligibility refresh.
    monkeypatch.setattr(team_catalogue, "POLL_SECONDS", 0.15)
    imported = asyncio.Event()
    loop = asyncio.get_running_loop()
    sync = enrol.sync_new_teams

    def observe(config_dir):
        delay = sync(config_dir)
        if TeamRegistry(config_dir).get_team_by_name("release-crew") is not None:
            loop.call_soon_threadsafe(imported.set)
        return delay

    monkeypatch.setattr(enrol, "sync_new_teams", observe)
    async with serve(stub.app) as upstream:
        hub = upstream + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", hub)
        monkeypatch.setattr(desktop_radient, "base_url", lambda: hub)
        el.update_record(
            root, lambda row: row.update(base_url=hub, checked_at=time.time(), orgs=[])
        )
        async with (
            serve(app) as desktop,
            httpx.AsyncClient(
                base_url=desktop, headers={"Authorization": "Bearer " + token}
            ) as client,
        ):
            await client.get("/v1/auth/status")
            _login(app.state.desktop_auth.store, "a")
            before = stub.calls.count("me/memberships")
            stub.fail_membership_at.add(before + 2)  # click succeeds, first sync GET hiccups
            response = await client.post("/v1/desktop/radient", json=_set(True))
            assert response.status_code == 200, response.text
            await asyncio.wait_for(imported.wait(), 5)
            assert stub.calls.count("me/memberships") == before + 3
            assert stub.team_reads == [(TEAM_ONE, "Bearer member-a")]
            assert not app.state.hub_sync._team_gate_refreshes


@pytest.mark.parametrize("lane", ["fast", "bulk"])
@pytest.mark.parametrize("move", ["account", "off"])
async def test_authority_change_during_private_detail_cannot_import_or_spend_old_policy(
    headless_tui_env, monkeypatch, lane, move
) -> None:
    from local_operator.harness.types import Message
    from local_operator.hub_org import enrol
    from local_operator.profile_scope import scope_agent_registry, scope_team_registry
    from local_operator.providers.auth_store import AuthStore
    from tests.unit.session.test_account_profile_consent import (
        _context,
        _session,
        _start_run,
    )

    root = headless_tui_env
    stub = TeamHub()
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    (root / "config.yml").write_text("values: {hub: {org: {auto_enrol: false}}}\n")
    async with serve(stub.app) as upstream:
        hub = upstream + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", hub)
        store = AuthStore(db_path=root / "auth.db", config_dir=root)
        session_dir = root / "sessions" / "001122334455"
        stores = {
            "session_dir": session_dir,
            "agents": scope_agent_registry(AgentRegistry(root), session_dir),
            "teams": scope_team_registry(TeamRegistry(root), session_dir),
        }
        session = _session(stores)
        ctx = _context(session, stores)
        args = {"op": "org_pull", "org": T1, "kinds": "agent,team"}

        async def run_bulk():
            return await execute_agent("bulk", args, None, None, ctx)

        try:
            a, b = _login(store, "a"), _login(store, "b")
            store.deprioritize_credential("radient", b.id)
            assert len(await asyncio.to_thread(el.refresh, root, boundary="test", force=True)) == 1
            pref_a = TeamSubscription(hub, "a", T1)
            assert pref_a.set_enabled(root, True)
            TeamSubscription(hub, "b", T1).set_enabled(root, False)
            entered, release = stub.detail_pause[TEAM_ONE] = asyncio.Event(), asyncio.Event()
            _start_run(session, Message.user("Review the team's new publications."))
            worker = asyncio.ensure_future(
                asyncio.to_thread(enrol.sync_new_teams, root) if lane == "fast" else run_bulk()
            )
            try:
                await asyncio.wait_for(entered.wait(), 5)
                if move == "account":
                    store.disable_credential(a.id, "invalid_grant")
                else:
                    pref_a.set_enabled(root, False)
                active = await asyncio.to_thread(el.person_client, root)
                assert active is not None and active[1] == ("b" if move == "account" else "a")
            finally:
                release.set()
                await asyncio.wait_for(worker, 5)
            assert TeamRegistry(root).get_team_by_name("release-crew") is None
            if move == "account":
                before = list(stub.calls)
                stale = await run_bulk()
                text = " ".join(b.text for b in stale.content if isinstance(b, TextContent))
                assert "membership changed" in text
                assert stub.calls == before  # B did not make any catalogue or detail requests
            else:
                assert not pref_a.enabled(root)
            assert stub.team_reads == [(TEAM_ONE, "Bearer member-a")]
        finally:
            await session.dispose()
            store.close()


async def _queued_only(_questions) -> None:
    raise AssertionError("private approval must take the queued door")


def _script_ask_continuation(session, ctx, monkeypatch):
    """Supply a model decision, but let the real queue open and run the answer turn."""
    from local_operator.harness.types import ToolExecutionEndEvent
    from local_operator.tools.agent_tool import build_agent_tool
    from tests.e2e.harness import ScriptedStream, text_turn, tool_call_turn

    stream = ScriptedStream([])
    monkeypatch.setattr(session, "_stream_fn", stream)
    agent = build_agent_tool(ctx)
    assert agent is not None
    session.refresh_tools([agent])
    finished: asyncio.Queue[list[str]] = asyncio.Queue()
    results = {}
    prompt = session._prompt_messages

    async def observe_prompt(messages, **kwargs):
        await prompt(messages, **kwargs)
        if kwargs.get("opener") == "ask":
            finished.put_nowait([m.details["ask_id"] for m in messages])

    def observe_result(event):
        if isinstance(event, ToolExecutionEndEvent):
            results[event.tool_call_id] = event.result

    monkeypatch.setattr(session, "_prompt_messages", observe_prompt)
    session.subscribe(observe_result)

    def script(args, call):
        stream.turns.extend(
            [
                tool_call_turn(
                    text="Checking the answer.",
                    tool_name="agent",
                    tool_call_id=call,
                    arguments=args,
                ),
                text_turn("Done."),
            ]
        )

    async def wait(ask_id, call):
        # Waiting for the entire scheduled turn keeps its run flags from racing
        # the next prompt. Never construct or re-admit an answer row by hand.
        assert await asyncio.wait_for(finished.get(), 5) == [ask_id]
        assert session.ask_queue().find(ask_id)["delivered"]
        assert stream.exhausted_at is None and len(stream.requests) == len(stream.turns)
        return results.pop(call)

    return script, wait


@pytest.mark.parametrize("agent_variant", ["revisioned", "legacy"])
async def test_exact_private_pull_rejects_chat_settlement_and_accepts_actual_local_answer(
    headless_tui_env, monkeypatch, agent_variant
) -> None:
    from argparse import Namespace

    from local_operator.exec_startup import apply_startup, resolve_startup
    from local_operator.harness.message_types import TEAM_BRIDGE_MESSAGE_TYPE
    from local_operator.harness.types import CustomMessage, Message
    from local_operator.hub_org import enrol
    from local_operator.profile_scope import scope_agent_registry, scope_team_registry
    from local_operator.providers.auth_store import AuthStore
    from local_operator.tools.builtin import execute_ask_withdraw
    from tests.unit.session.test_account_profile_consent import (
        _context,
        _session,
        _start_run,
    )

    root = headless_tui_env
    stub = TeamHub()
    role = "private-manager"
    stub.teams[TEAM_ONE]["manager"] = role
    stub.agents[ROLE_ONE] = {
        "id": ROLE_ONE,
        "tenant_id": T1,
        "visibility": "org",
        "name": role,
        "revision": '"agent-one"',
        "kind": "role",
        "created_date": "2026-12-10T00:00:00Z",
        "version": "1.0.0",
    }
    if agent_variant == "revisioned":
        stub.agents[ROLE_ONE]["instructions"] = "Coordinate the synthetic release."
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    (root / "config.yml").write_text("values: {hub: {org: {auto_enrol: false}}}\n")
    async with serve(stub.app) as upstream:
        hub = upstream + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", hub)
        store = AuthStore(db_path=root / "auth.db", config_dir=root)
        session_dir = root / "sessions" / "112233445566"
        team_registry = TeamRegistry(root)
        stores = {
            "session_dir": session_dir,
            "agents": scope_agent_registry(AgentRegistry(root), session_dir),
            "teams": scope_team_registry(team_registry, session_dir),
        }
        session = _session(stores)

        session._ask_user = _queued_only
        queue = session.ask_queue()
        ctx = _context(session, stores)
        ctx.withdraw_ask = session.withdraw_ask
        args = {"op": "org_pull", "org": T1, "kinds": "team", "name": TEAM_ONE}

        def start(message):
            session._run_answered_ask_ids.clear()
            _start_run(session, message)

        async def pull(call: str):
            return await execute_agent(call, args, None, None, ctx)

        try:
            _login(store, "a")
            assert len(await asyncio.to_thread(el.refresh, root, boundary="test", force=True)) == 1
            script, wait = _script_ask_continuation(session, ctx, monkeypatch)
            start(CustomMessage(custom_type=TEAM_BRIDGE_MESSAGE_TYPE, attribution="user"))
            refusal = await pull("peer")
            assert refusal.is_error and not queue.open_records()
            for answer in ("agent", "decline", "stale", "affirm"):
                start(Message.user("Review the proposed release team import."))
                issued = await pull(f"ask-{answer}")
                assert issued.details is not None and issued.details["status"] == "ask_queued"
                ask_id = issued.details["ask_id"]
                row = queue.find(ask_id)
                answers = {
                    "hub_pull": [row["consent"]["decline" if answer == "decline" else "affirm"]]
                }
                call = f"answer-{answer}"
                script(args, call)
                if answer == "agent":
                    result = await execute_ask_withdraw(
                        "settle",
                        {"ask_id": ask_id, "reason": "answered_in_chat", "answers": answers},
                        None,
                        None,
                        ctx,
                    )
                    assert not result.is_error
                    assert queue.find(ask_id)["answered_by"]["surface"] == "chat"
                else:
                    assert session.respond_ask(ask_id, answers, by="desktop")["ok"]
                if answer == "stale":
                    stub.teams[TEAM_ONE].update(revision='"newer"', instructions="A new revision.")
                spent = await wait(ask_id, call)
                assert bool(spent.is_error) == (answer != "affirm")
                should_install = answer == "affirm" and agent_variant == "revisioned"
                assert (
                    team_registry.get_team_by_name("release-crew") is not None
                ) == should_install
                assert (AgentRegistry(root).get_agent_by_name(role) is not None) == should_install
                assert queue.find(ask_id)["consent_used"] == (answer == "affirm")
                assert not queue.open_records()
            assert stub.agent_reads == [ROLE_ONE] and not stub.agent_archives
            if agent_variant == "legacy":
                text = " ".join(b.text for b in spent.content if isinstance(b, TextContent))
                assert (
                    "agent has no revisioned instructions" in text
                    and "missing agent dependency" in text
                )
            pref = TeamSubscription(hub, "a", T1)
            assert not pref.enabled(root)  # one exact answer is not standing consent

            fast_done = asyncio.Event()
            loop = asyncio.get_running_loop()
            sync = enrol.sync_new_teams

            def observe_fast(config_dir):
                try:
                    return sync(config_dir)
                finally:
                    loop.call_soon_threadsafe(fast_done.set)

            monkeypatch.setattr(enrol, "sync_new_teams", observe_fast)
            subscribe_args = {"op": "org_subscribe", "org": T1}
            for pick in ("decline", "affirm"):
                start(Message.user("Review whether to enable prompt team imports."))
                issued = await execute_agent("subscribe-ask", subscribe_args, None, None, ctx)
                assert issued.details is not None and issued.details["status"] == "ask_queued"
                ask_id = issued.details["ask_id"]
                label = queue.find(ask_id)["consent"][pick]
                call = f"subscribe-{pick}"
                script(subscribe_args, call)
                assert session.respond_ask(ask_id, {"org_subscribe": [label]}, by="desktop")["ok"]
                receipt = await wait(ask_id, call)
                assert not receipt.is_error
                assert pref.enabled(root) == (pick == "affirm")
                if pick == "decline":
                    assert receipt.details is not None and receipt.details["status"] == "declined"
            await asyncio.wait_for(fast_done.wait(), 5)
            assert stub.agent_reads == [ROLE_ONE]
            assert stub.agent_archives == ([ROLE_ONE] if agent_variant == "legacy" else [])
            launch = Namespace(team="release-crew")

            def assert_launch(target):
                apply_startup(target, launch, resolve_startup(launch))
                assert target.active_team_name == "release-crew" and target.active_agent == role
                assert "Coordinate the synthetic release." in target._goal_state.team_brief

            if agent_variant == "revisioned":
                assert_launch(session)  # the explicit pull updates its own registries
            else:
                # Fast import uses independent registries, as it does across
                # daemon/session processes. A new launch sees the durable rows.
                worker_dir = root / "sessions" / "112233445577"
                worker = _session(
                    {
                        "session_dir": worker_dir,
                        "agents": scope_agent_registry(AgentRegistry(root), worker_dir),
                        "teams": scope_team_registry(TeamRegistry(root), worker_dir),
                    }
                )
                try:
                    assert_launch(worker)
                finally:
                    await worker.dispose()
        finally:
            await session.dispose()
            store.close()


@pytest.mark.parametrize("move", ["unchanged", "unchanged-off", "account", "off", "refresh"])
async def test_exact_private_resubscribe_rechecks_authority_after_waiting_for_config_lock(
    headless_tui_env, monkeypatch, move
) -> None:
    from contextlib import contextmanager

    from local_operator.config import ConfigManager, read_config_values
    from local_operator.config_writer import config_write_lock
    from local_operator.harness.types import Message
    from local_operator.hub_org import enrol
    from local_operator.hub_sync import policies, provenance
    from local_operator.profile_scope import scope_agent_registry, scope_team_registry
    from local_operator.providers import radient_credentials
    from local_operator.providers.auth_store import AuthStore
    from tests.unit.session.test_account_profile_consent import (
        _context,
        _session,
        _start_run,
    )

    root = headless_tui_env
    stub = TeamHub()
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    (root / "config.yml").write_text("values: {hub: {org: {auto_enrol: false}}}\n")
    async with serve(stub.app) as upstream:
        hub = upstream + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", hub)
        store = AuthStore(db_path=root / "auth.db", config_dir=root)
        session_dir = root / "sessions" / "112233445588"
        stores = {
            "session_dir": session_dir,
            "agents": scope_agent_registry(AgentRegistry(root), session_dir),
            "teams": scope_team_registry(TeamRegistry(root), session_dir),
        }
        session = _session(stores)

        session._ask_user = _queued_only
        ctx = _context(session, stores)
        queue = session.ask_queue()
        args = {"op": "org_pull", "org": T1, "kinds": "team", "name": TEAM_ONE}
        try:
            a, b = _login(store, "a"), _login(store, "b")
            store.deprioritize_credential("radient", b.id)
            pref_a = TeamSubscription(hub, "a", T1)
            pref_a.set_enabled(root, True)
            TeamSubscription(hub, "b", T1).set_enabled(root, False)
            await asyncio.to_thread(el.refresh, root, boundary="test", force=True)
            await asyncio.to_thread(enrol.sync_new_teams, root)
            if move == "unchanged-off":
                pref_a.set_enabled(root, False)  # explicit link consent is independent of standing
            team = TeamRegistry(root).get_team_by_name("release-crew")
            assert team is not None
            baseline = provenance.read_baseline(root, "team", team.id)
            assert baseline is not None and baseline.identity is not None
            identity = baseline.identity
            manager = ConfigManager(root)

            def saved():
                values = read_config_values(root)
                assert values is not None
                return policies.read_policy(values, identity)

            before = policies.update_policy(
                manager, identity, expected_revision=saved().revision, subscribe=False
            )
            script, wait = _script_ask_continuation(session, ctx, monkeypatch)
            _start_run(session, Message.user("Re-subscribe to the release team."))
            issued = await execute_agent("issue", args, None, None, ctx)
            assert issued.details is not None and issued.details["status"] == "ask_queued"
            ask_id = issued.details["ask_id"]
            answers = {"hub_pull": [queue.find(ask_id)["consent"]["affirm"]]}
            script(args, "resubscribe")

            waiting = asyncio.Event()
            loop = asyncio.get_running_loop()
            link_writes: list[bool] = []
            set_value = ConfigManager.set_config_value
            resolve_oauth = radient_credentials.resolve_radient_oauth_access
            inside_policy_lock = False
            auth_io_under_lock: list[bool] = []

            async def observe_oauth(*args, **kwargs):
                if inside_policy_lock:
                    auth_io_under_lock.append(True)
                    raise AssertionError("policy commit must not try to refresh or borrow OAuth")
                return await resolve_oauth(*args, **kwargs)

            @contextmanager
            def observe_policy_lock(config_dir):
                # Signal precisely at the policy writer's lock boundary, after
                # the tool's preliminary admission. Do not stand in for the lock.
                nonlocal inside_policy_lock
                loop.call_soon_threadsafe(waiting.set)
                with config_write_lock(config_dir):
                    inside_policy_lock = True
                    try:
                        yield
                    finally:
                        inside_policy_lock = False

            def observe_write(self, key, value, **kwargs):
                set_value(self, key, value, **kwargs)
                if self.config_dir == root and key == "hub":
                    links = value.get("links", {})
                    if identity.link_id in links:
                        link_writes.append(links[identity.link_id]["subscribe"])

            monkeypatch.setattr(policies, "config_write_lock", observe_policy_lock)
            monkeypatch.setattr(ConfigManager, "set_config_value", observe_write)
            monkeypatch.setattr(radient_credentials, "resolve_radient_oauth_access", observe_oauth)
            with config_write_lock(root):
                assert session.respond_ask(ask_id, answers, by="desktop")["ok"]
                await asyncio.wait_for(waiting.wait(), 5)
                assert saved() == before and link_writes == []
                if move == "account":
                    store.disable_credential(a.id, "invalid_grant")
                    active = await asyncio.to_thread(el.person_client, root)
                    assert active is not None and active[1] == "b"
                    assert not TeamSubscription(hub, "b", T1).enabled(root)
                elif move == "off":
                    pref_a.set_enabled(root, False)
                    assert not pref_a.enabled(root)
                elif move == "refresh":
                    # A once-valid login now requires an IdP round trip. The
                    # locked recheck must refuse rather than attempt one.
                    def expire(row):
                        row["expires"] = 0
                        return True

                    assert store.update_credential_payload(a.id, expire)
            receipt = await wait(ask_id, "resubscribe")
            assert not auth_io_under_lock
            text = " ".join(b.text for b in receipt.content if isinstance(b, TextContent))
            assert queue.find(ask_id)["consent_used"]
            if move in ("unchanged", "unchanged-off"):
                assert link_writes == [True] and saved().policy.subscribe
                assert text.count("release-crew: re-subscribed") == 1
            else:
                assert saved() == before and link_writes == [], text
                assert "not re-subscribed" in text and "account or subscription changed" in text
                assert "release-crew: re-subscribed" not in text
                # The link's ordinary writer is independent of new-Team consent.
                updated = policies.update_policy(
                    manager, identity, expected_revision=before.revision, subscribe=True
                )
                assert link_writes == [True] and saved() == updated
        finally:
            await session.dispose()
            store.close()


async def test_desktop_subscription_refuses_stale_displayed_account(
    headless_tui_env, monkeypatch
) -> None:
    root = headless_tui_env
    token = secrets.token_hex(32)
    stub = TeamHub()
    wakes: list[TeamSubscription] = []
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    (root / "config.yml").write_text("version: 0.0.0\nvalues: {hub: {org: {auto_enrol: false}}}\n")
    path = "/v1/desktop/radient"
    async with serve(stub.app) as upstream:
        hub = upstream + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", hub)
        monkeypatch.setattr(desktop_radient, "base_url", lambda: hub)
        async with (
            serve(app) as desktop,
            httpx.AsyncClient(
                base_url=desktop, headers={"Authorization": "Bearer " + token}
            ) as client,
        ):
            monkeypatch.setattr(app.state.hub_sync, "wake_org_teams", wakes.append)
            await client.get("/v1/auth/status")
            store = app.state.desktop_auth.store
            a = _login(store, "a")
            b = _login(store, "b")
            # Control the real store's ordering, not its answer: both logins stay present
            # and the upstream stub grants both exactly the same membership for T1.
            store.deprioritize_credential("radient", b.id)
            pref_a = TeamSubscription(hub, "a", T1)
            pref_b = TeamSubscription(hub, "b", T1)
            displayed = await client.post(path, json=_get())
            assert displayed.status_code == 200
            assert displayed.json()["result"]["data"] == {"enabled": False}
            old_a = _set(False)
            recorded = await client.post(path, json=old_a)
            assert recorded.status_code == 200
            journal = app.state.desktop_receipts
            assert journal.recorded("radient:" + old_a["request_id"])

            store.clear_deprioritized("radient", b.id)
            store.deprioritize_credential("radient", a.id)
            selected = await store.get_oauth_access("radient", read_only=True)
            assert selected is not None and selected.account_id == "b"
            before = list(stub.calls)
            stale_click = _set(True)
            assert not pref_a.enabled(root) and not pref_b.enabled(root)
            for intent in (_get(), stale_click, old_a):
                denied = await client.post(path, json=intent)
                assert denied.status_code == 409, denied.text
                # No selected account id is disclosed in the refusal envelope.
                assert denied.json()["detail"] == {
                    "code": "radient_credential_refused",
                    "params": {"error": desktop_radient.REFUSAL_MESSAGE},
                    "text": desktop_radient.REFUSAL_MESSAGE,
                    "details": {},
                }
            assert stub.calls == before  # no membership, list, or document request
            assert wakes == []
            assert not pref_a.enabled(root) and not pref_b.enabled(root)
            assert not journal.recorded("radient:" + stale_click["request_id"])

            for intent in (_get(), _set(True)):
                missing = {key: value for key, value in intent.items() if key != "account_id"}
                for bad in (missing, {**intent, "account_id": "../b"}):
                    assert (await client.post(path, json=bad)).status_code == 422
            assert stub.calls == before
            # After refreshing the displayed account, a matching GET and SET work.
            # The mismatched click did not consume the UUID, but A's real receipt still
            # cannot be used by B, even with the newly matching displayed account.
            confirmed = await client.post(path, json=_get(account="b"))
            assert confirmed.status_code == 200
            assert confirmed.json()["result"]["data"] == {"enabled": False}
            conflict = await client.post(path, json={**old_a, "account_id": "b"})
            assert conflict.status_code == 409
            assert conflict.json()["detail"] == "Request ID was already used with different input"
            on_b = {**stale_click, "account_id": "b"}
            changed = await client.post(path, json=on_b)
            assert changed.status_code == 200
            assert changed.json()["result"]["data"] == {"enabled": True}
            replayed = await client.post(path, json=on_b)
            assert replayed.status_code == 200
            assert replayed.json()["result"]["data"] == {"enabled": True, "replayed": True}
            assert not pref_a.enabled(root) and pref_b.enabled(root)
            assert wakes == [pref_b]
