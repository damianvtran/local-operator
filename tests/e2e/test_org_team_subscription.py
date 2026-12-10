"""Desktop auth, the daemon Team pass and tool discovery over actual tenant HTTP."""

from __future__ import annotations

import asyncio
import secrets
import time
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from local_operator.agents import AgentRegistry
from local_operator.harness.types import ToolContext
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
LIST = f"tenants/{T1}/teams"


class TeamHub:
    def __init__(self) -> None:
        self.app = FastAPI()
        self.calls: list[str] = []
        self.teams: dict[str, dict[str, Any]] = {}
        self.add(TEAM_ONE, "release-crew")

        @self.app.get("/v1/{path:path}")
        async def hub(path: str, request: Request):
            if request.headers.get("authorization") not in {"Bearer member-a", "Bearer member-b"}:
                return JSONResponse({"code": "unauthenticated"}, status_code=401)
            self.calls.append(path)
            if path == "me/memberships":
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
            if path.startswith("teams/") and path.split("/", 1)[1] in self.teams:
                return {"result": self.teams[path.split("/", 1)[1]]}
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
                text = " ".join(block.text for block in found.content if hasattr(block, "text"))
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
            text = " ".join(block.text for block in found.content if hasattr(block, "text"))
            assert "Team member is required" in text and "private-new" not in text
            assert TeamSubscription(hub, "a", T1).enabled(root) is False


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
