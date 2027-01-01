"""Desktop auth, the daemon Team pass and tool discovery over actual tenant HTTP."""

from __future__ import annotations

import asyncio
import io
import json
import secrets
import threading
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
SKILL_ONE = "44444444-4444-4444-8444-444444444444"
SKILL_TWO = "55555555-5555-4555-8555-555555555555"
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
        self.nonmembers: set[str] = set()
        self.skill_downloads: list[tuple[str, str]] = []
        self.detail_pause: dict[str, tuple[asyncio.Event, asyncio.Event]] = {}
        self.skills: dict[str, dict[str, Any]] = {}
        self.teams: dict[str, dict[str, Any]] = {}
        self.add(TEAM_ONE, "release-crew")

        @self.app.get("/v1/{path:path}")
        async def hub(path: str, request: Request):
            bearer = request.headers.get("authorization")
            if bearer is None or bearer not in {"Bearer member-a", "Bearer member-b"}:
                return JSONResponse({"code": "unauthenticated"}, status_code=401)
            self.calls.append(path)
            if path == "me":
                return {"result": {"account": {"id": bearer[-1]}}}
            if path == "me/memberships":
                if path in self.detail_pause:
                    entered, release = self.detail_pause[path]
                    entered.set()
                    await release.wait()
                if bearer[-1] in self.nonmembers:
                    return {"result": {"memberships": []}}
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
            if path == f"tenants/{T1}/skills":
                return {
                    "result": {
                        "skills": [
                            {k: doc[k] for k in ("id", "name", "description", "revision")}
                            for doc in self.skills.values()
                        ]
                    }
                }
            if path.startswith("skills/") and (skill_id := path.split("/", 1)[1]) in self.skills:
                self.skill_downloads.append((skill_id, bearer))
                if skill_id in self.detail_pause:
                    entered, release = self.detail_pause[skill_id]
                    entered.set()
                    await release.wait()
                return {"result": self.skills[skill_id]}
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
                            {k: doc[k] for k in ("id", "name", "revision") if k in doc}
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

    def add_skill(self, hub_id: str, name: str) -> None:
        content = (
            f"---\nname: {name}\ndescription: {name} guidance\n---\n\n"
            "Check the synthetic release.\n"
        )
        self.skills[hub_id] = {
            "id": hub_id,
            "name": name,
            "tenant_id": T1,
            "visibility": "org",
            "revision": '"skill-one"',
            "description": f"{name} guidance",
            "document_version": 1,
            "content_revision": 1,
            "sync_contract": {"revision_cas": 1, "skills": 1},
            "moderation": {"flagged": False},
            "files": [{"path": "SKILL.md", "content": content}],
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


async def test_auto_sync_selection_is_private_strict_and_legacy_compatible(
    headless_tui_env, monkeypatch
) -> None:
    root = headless_tui_env
    token = secrets.token_hex(32)
    stub = TeamHub()
    wakes: list[TeamSubscription] = []
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    path = "/v1/desktop/radient"
    get = {**_get(), "operation": "org_auto_sync.get"}
    defaults = {"team": True, "agent": True, "skill": True, "subscribe": False}
    off = dict.fromkeys(defaults, False)
    skills = {**off, "skill": True, "subscribe": True}
    change = {
        **_set(False),
        "operation": "org_auto_sync.set",
        "payload": {**skills, "expected": off},
    }
    async with serve(stub.app) as upstream:
        hub = upstream + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", hub)
        monkeypatch.setattr(desktop_radient, "base_url", lambda: hub)
        async with serve(app) as desktop, httpx.AsyncClient(base_url=desktop) as client:
            assert (await client.post(path, json=get)).status_code == 401
            client.headers["Authorization"] = "Bearer " + token
            await client.get("/v1/auth/status")
            flags = (await client.get("/v1/capabilities")).json()["result"]["features"]
            assert flags.get("org_auto_sync") == flags["org_team_subscription"] == 1
            monkeypatch.setattr(app.state.hub_sync, "wake_org_teams", wakes.append)
            _login(app.state.desktop_auth.store, "a")
            for intent in (
                {**get, "payload": skills},
                {**change, "request_id": None},
                {**change, "account_id": None},
                {**get, "tenant_id": None},
                *(
                    {**change, "payload": bad}
                    for bad in (
                        skills,
                        {"team": True, "expected": off},
                        {**change["payload"], "skill": 1},
                        {**change["payload"], "agent": "true"},
                        {**change["payload"], "subscribe": 0},
                        {**change["payload"], "enabled": True},
                        *(
                            {**skills, "expected": bad}
                            for bad in (None, [], {}, {**off, "enabled": True}, {**off, "team": 0})
                        ),
                    )
                ),
            ):
                assert (await client.post(path, json=intent)).status_code == 422
            for intent in (get, change):
                assert (
                    await client.post(path, json={**intent, "account_id": "b"})
                ).status_code == 409
                assert (
                    await client.post(path, json={**intent, "tenant_id": "org-free"})
                ).status_code == 403

            async def data(body):
                response = await client.post(path, json=body)
                assert response.status_code == 200, response.text
                return response.json()["result"]["data"]

            assert await data(get) == defaults
            assert await data(_set(False)) == {"enabled": False}
            assert await data(get) == {**defaults, "team": False}
            # Legacy writes never freeze the other two inherited choices.
            (root / "config.yml").write_text(
                "version: 0.0.0\nvalues: {hub: {org: {auto_enrol: false}}}\n"
            )
            assert await data(get) == off
            remembered = {**off, "subscribe": True}
            for old, new in ((off, remembered), (remembered, off)):
                assert (
                    await data(
                        {
                            **change,
                            "request_id": request_id(),
                            "payload": {**new, "expected": old},
                        }
                    )
                    == await data(get)
                    == new
                )
                assert not wakes
            assert await data(change) == await data(get) == skills
            assert await data(change) == skills
            assert wakes == [TeamSubscription(hub, "a", T1)]
            assert await data(_set(True)) == await data(_get()) == {"enabled": True}
            assert await data(get) == {**skills, "team": True}
            assert len(wakes) == 2
            # A lost response is replayable, but cannot reapply the pre-legacy state.
            assert await data(change) == skills
            conflict = await client.post(
                path, json={**change, "payload": {**change["payload"], "agent": True}}
            )
            assert conflict.status_code == 409
            stale = {
                **change,
                "request_id": request_id(),
                "payload": {**skills, "agent": True, "expected": skills},
            }

            async def assert_changed():
                response = await client.post(path, json=stale)
                assert response.status_code == 409
                assert response.json()["detail"]["code"] == "org_auto_sync_changed"

            await assert_changed()
            await assert_changed()  # Lost 409: replay the refusal, not an unresolved claim.
            assert await data(get) == {**skills, "team": True}
            assert len(wakes) == 2
            # The request is spent even if another writer restores its expected values.
            await data(_set(False))
            await assert_changed()
            assert await data(get) == skills and len(wakes) == 2
            await data(_set(True))

            # The displayed account can change while the network verdict is in flight.
            entered, release = stub.detail_pause["me/memberships"] = (
                asyncio.Event(),
                asyncio.Event(),
            )
            blocked = asyncio.create_task(
                client.post(path, json={**change, "request_id": request_id()})
            )
            try:
                await asyncio.wait_for(entered.wait(), 5)
                app.state.desktop_auth.store.delete_credentials_for_provider("radient")
            finally:
                release.set()
            denied = await blocked
            assert denied.status_code == 409
            assert denied.json()["detail"]["code"] == "radient_credential_refused"
            assert TeamSubscription(hub, "a", T1).selection(root) == {**skills, "team": True}


async def test_auto_sync_delivers_new_skills_and_agents_on_fast_pass(
    headless_tui_env, monkeypatch
) -> None:
    from local_operator.config import read_config_values
    from local_operator.hub_org import enrol
    from local_operator.hub_sync import policies, provenance

    root = headless_tui_env
    token = secrets.token_hex(32)
    stub = TeamHub()
    stub.add_skill(SKILL_ONE, "release-guide")
    stub.agents[ROLE_ONE] = {
        "id": ROLE_ONE,
        "name": "release-pilot",
        "tenant_id": T1,
        "visibility": "org",
        # Older Hub agent rows have no revision; automatic import still gets the archive.
        "kind": "role",
        "created_date": "2026-12-10T00:00:00Z",
        "version": "1.0.0",
        "instructions": "Coordinate the synthetic release.",
    }
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    (root / "config.yml").write_text("version: 0.0.0\nvalues: {hub: {org: {auto_enrol: false}}}\n")
    loop = asyncio.get_running_loop()
    completed: asyncio.Queue[None] = asyncio.Queue()
    published: dict[str, asyncio.Queue[None]] = {
        hub_id: asyncio.Queue() for hub_id in (SKILL_ONE, ROLE_ONE, SKILL_TWO)
    }
    run = enrol.sync_new_teams

    def observed(config_dir):
        try:
            return run(config_dir)
        finally:
            loop.call_soon_threadsafe(completed.put_nowait, None)
            if threading.current_thread().name == "hub-org-enrol-daemon-start":
                boot_sync_finished.set()

    monkeypatch.setattr(enrol, "sync_new_teams", observed)

    # Force the daemon-start pass to hold the eligibility lock while the enabled
    # wake loses it. Events make assertion-before-delivery deterministic.
    boot_release = threading.Event()
    boot_sync_finished = threading.Event()
    delivery_started = threading.Event()
    release_delivery = threading.Event()
    pause_delivery = threading.Event()
    race_armed = False
    real_boundary = enrol.run_boundary
    real_enrol_kind = enrol._enrol_kind
    real_set_selection = TeamSubscription.set_selection

    def controlled_boundary(config_dir, boundary, **kwargs):
        if boundary == "daemon-start" and not boot_release.wait(5):
            raise RuntimeError("timed out waiting to start the daemon boundary")
        return real_boundary(config_dir, boundary, **kwargs)

    def controlled_enrol_kind(config_dir, ref, client, kind, summary, choices):
        def seen() -> set[str]:
            record = el.read_record(config_dir) or {}
            return set(((record.get("seen") or {}).get(ref.tenant_id) or {}).get(kind) or ())

        before = seen()
        if pause_delivery.is_set() and kind == "skill":
            pause_delivery.clear()
            delivery_started.set()
            if not release_delivery.wait(5):
                raise RuntimeError("timed out waiting to release skill delivery")
        result = real_enrol_kind(config_dir, ref, client, kind, summary, choices)
        # _enrol_kind returns only after its atomic seen-record publication. Wait
        # on that delivery, not on an unrelated single-flight loser returning.
        for hub_id in seen() - before:
            if hub_id in published:
                loop.call_soon_threadsafe(published[hub_id].put_nowait, None)
        return result

    def controlled_set_selection(self, *args, **kwargs):
        nonlocal race_armed
        result = real_set_selection(self, *args, **kwargs)
        if race_armed:
            race_armed = False
            boot_release.set()
            if not delivery_started.wait(5):
                raise RuntimeError("timed out waiting for the daemon delivery")
        return result

    monkeypatch.setattr(enrol, "run_boundary", controlled_boundary)
    monkeypatch.setattr(enrol, "_enrol_kind", controlled_enrol_kind)
    monkeypatch.setattr(TeamSubscription, "set_selection", controlled_set_selection)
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
            await client.get("/v1/auth/status")
            _login(app.state.desktop_auth.store, "a")
            app.state.hub_sync._team_wake.set()
            await asyncio.wait_for(completed.get(), 5)
            assert not el.eligible_orgs(root)
            selected = {"skill": True, "agent": False, "team": False, "subscribe": False}
            snapshot = dict.fromkeys(selected, False)

            async def save(*, wake: bool, delivery: str | None = None):
                nonlocal snapshot
                while not completed.empty():
                    completed.get_nowait()
                response = await client.post(
                    "/v1/desktop/radient",
                    json={
                        **_set(False),
                        "operation": "org_auto_sync.set",
                        "payload": {**selected, "expected": snapshot},
                    },
                )
                assert response.status_code == 200, response.text
                snapshot = response.json()["result"]["data"]
                assert snapshot == selected
                if wake:
                    await asyncio.wait_for(completed.get(), 5)
                    if delivery == SKILL_ONE:
                        assert await asyncio.to_thread(delivery_started.wait, 5)
                        assert not (root / "skills" / "release-guide" / "SKILL.md").is_file()
                        release_delivery.set()
                    if delivery is not None:
                        await asyncio.wait_for(published[delivery].get(), 5)
                    if delivery == SKILL_ONE:
                        # Let the holder finish before the next enabled wake.
                        assert await asyncio.to_thread(boot_sync_finished.wait, 5)

            pause_delivery.set()
            race_armed = True
            try:
                await save(wake=True, delivery=SKILL_ONE)
                skill = root / "skills" / "release-guide" / "SKILL.md"
                assert skill.is_file(), stub.calls
            finally:
                boot_release.set()
                release_delivery.set()
            assert skill.read_text().endswith("Check the synthetic release.\n")
            assert stub.calls.count(f"skills/{SKILL_ONE}") == 1
            assert LIST not in stub.calls and f"tenants/{T1}/agents" not in stub.calls
            selected["agent"] = True
            await save(wake=True, delivery=ROLE_ONE)
            assert any(
                a.name == "release-pilot" for a in AgentRegistry(root).list_agents()
            ), stub.calls
            assert stub.agent_archives == [ROLE_ONE]
            records = list(provenance.iter_baselines(root))
            assert {row.hub_id for row in records} == {SKILL_ONE, ROLE_ONE}

            def durable_choices():
                values = read_config_values(root) or {}
                choices: dict[str, bool] = {}
                for row in provenance.iter_baselines(root):
                    assert row.identity and row.identity.tenant_id == T1
                    choice = policies.read_policy(values, row.identity).policy
                    # The host defaults to subscribed when this row is missing.
                    assert values["hub"]["links"][row.identity.link_id] == choice.to_json()
                    assert not choice.auto_push
                    choices[row.hub_id] = choice.subscribe
                return choices

            first = {SKILL_ONE: False, ROLE_ONE: False}
            assert durable_choices() == first
            selected["subscribe"] = True
            await save(wake=False)
            assert durable_choices() == first

            # A publication after initial enrolment arrives on the same minute
            # tick; neither linked items nor an intervening boundary fetch it twice.
            before = list(stub.calls)
            stub.add_skill(SKILL_TWO, "next-guide")
            await asyncio.to_thread(run, root)
            assert stub.calls == before
            el.update_record(root, lambda data: data["skill_catalogue"][T1].update(next_check=0))
            await asyncio.to_thread(run, root)
            assert (root / "skills" / "next-guide" / "SKILL.md").is_file(), stub.calls
            assert stub.calls[len(before) :] == [f"tenants/{T1}/skills", f"skills/{SKILL_TWO}"]
            selected["subscribe"] = False
            await save(wake=False)
            assert durable_choices() == {**first, SKILL_TWO: True}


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

            # Legacy enable downloaded the first team without following it.
            # Following future downloads must not change that team's policy.
            current = {"team": True, "agent": False, "skill": False, "subscribe": False}
            follow = {
                **_set(True),
                "operation": "org_auto_sync.set",
                "payload": {**current, "subscribe": True, "expected": current},
            }
            assert (await client.post(path, json=follow)).status_code == 200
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
            for doc in (stub.teams[TEAM_ONE], stub.teams[TEAM_TWO]):
                doc.update(
                    instructions="Linked revision two.", revision='"two"', content_revision=2
                )
            linked = await runner.tick(reason="timer")
            assert linked.applied == 1, linked
            first = TeamRegistry(root).get_team_by_name("release-crew")
            assert first is not None and first.instructions == "Original brief."
            assert stub.calls.count(f"teams/{TEAM_ONE}") == 1
            team = TeamRegistry(root).get_team_by_name("build-crew")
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
            before = stub.calls.count(f"teams/{TEAM_TWO}")
            stub.teams[TEAM_TWO].update(
                instructions="Blocked by link policy.", revision='"three"', content_revision=3
            )
            await runner.tick(reason="timer")
            assert stub.calls.count(f"teams/{TEAM_TWO}") == before
            after = TeamRegistry(root).get_team_by_name("build-crew")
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
            assert stub.calls.count("guard/status") == 1  # only after the verified retry
            assert stub.team_reads == [(TEAM_ONE, "Bearer member-a")]
            assert not app.state.hub_sync._team_gate_refreshes


@pytest.mark.parametrize("lane", ["fast", "bulk", "skill", "manual-skill"])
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
        skill = lane in {"skill", "manual-skill"}
        if skill:
            stub.add_skill(SKILL_ONE, "release-guide")
        args = {"op": "org_pull", "org": T1, "kinds": "skill" if skill else "agent,team"}

        async def run_bulk():
            return await execute_agent("bulk", args, None, None, ctx)

        try:
            a, b = _login(store, "a"), _login(store, "b")
            store.deprioritize_credential("radient", b.id)
            assert len(await asyncio.to_thread(el.refresh, root, boundary="test", force=True)) == 1
            pref_a = TeamSubscription(hub, "a", T1)
            # Manual org_pull also subscribes; give the bulk and manual-skill
            # cases both halves of standing consent to reach their detail race.
            assert pref_a.set_selection(
                root,
                {
                    "team": not skill,
                    "agent": False,
                    "skill": skill,
                    "subscribe": lane in {"bulk", "manual-skill"},
                },
            )
            TeamSubscription(hub, "b", T1).set_enabled(root, False)
            entered, release = stub.detail_pause[SKILL_ONE if skill else TEAM_ONE] = (
                asyncio.Event(),
                asyncio.Event(),
            )
            _start_run(session, Message.user("Review the team's new publications."))
            worker = asyncio.ensure_future(
                asyncio.to_thread(enrol.sync_new_teams, root)
                if lane in {"fast", "skill"}
                else run_bulk()
            )
            try:
                await asyncio.wait_for(entered.wait(), 5)
                if move == "account":
                    store.disable_credential(a.id, "invalid_grant")
                else:
                    pref_a.set_selection(root, {"team": False, "agent": False, "skill": False})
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
            if skill:
                assert not (root / "skills" / "release-guide").exists()
                assert stub.calls.count(f"skills/{SKILL_ONE}") == 1
            else:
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


@pytest.mark.parametrize(
    "case", ["member", "empty", "empty-timer", "off", "switched-back", "transient"]
)
async def test_displayed_login_change_refreshes_fresh_gate_without_an_edit(
    headless_tui_env, monkeypatch, case
) -> None:
    from local_operator.hub_org import enrol
    from local_operator.hub_sync import runner as runner_mod

    root = headless_tui_env
    stub = TeamHub()
    stub.teams.clear()
    if case.startswith("empty"):
        stub.nonmembers.add("a")
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    loop = asyncio.get_running_loop()
    completed = asyncio.Event()
    sync = enrol.sync_new_teams

    def observe(config_dir):
        try:
            return sync(config_dir)
        finally:
            loop.call_soon_threadsafe(completed.set)

    monkeypatch.setattr(enrol, "sync_new_teams", observe)
    # Run the first Team poll while signed out. Even a forced refresh returns
    # the cached gate if either startup worker holds the membership lock.
    monkeypatch.setattr(runner_mod, "STARTUP_JITTER_S", 0.0)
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
            boot = app.state.org_hub_boot_thread
            assert boot is not None
            await asyncio.to_thread(boot.join, 5)
            assert not boot.is_alive()
            await asyncio.wait_for(completed.wait(), 5)
            await client.get("/v1/auth/status")
            store = app.state.desktop_auth.store
            _login(store, "a")
            _login(store, "b")
            runner = app.state.hub_sync

            async def show(account):
                response = await client.post("/v1/desktop/radient", json={"operation": "account"})
                assert response.json()["result"]["data"]["result"]["account"]["id"] == account

            async def poll():
                completed.clear()
                runner._team_wake.set()
                await asyncio.wait_for(completed.wait(), 5)

            await show("a")
            orgs = await asyncio.to_thread(el.refresh, root, boundary="test", force=True)
            assert bool(orgs) == (not case.startswith("empty"))
            await poll()
            assert (el.read_record(root) or {})["account_id"] == "a"
            off = {"team": False, "agent": False, "skill": False, "subscribe": True}
            if case == "off":
                TeamSubscription(hub, "b", T1).set_selection(root, off)
            await show("b")
            stub.add_skill(SKILL_ONE, "only-after-switch")
            stub.calls.clear()
            if case == "transient":
                stub.fail_membership_at.add(1)
                await poll()
                await poll()
                assert stub.calls == ["me/memberships"]
                assert not el.eligible_orgs(root)  # A's prior grant is not B's fallback.
                return
            if case == "switched-back":
                entered, release = stub.detail_pause["me/memberships"] = (
                    asyncio.Event(),
                    asyncio.Event(),
                )
                checking = asyncio.create_task(poll())
                try:
                    await asyncio.wait_for(entered.wait(), 5)
                    await show("a")
                finally:
                    release.set()
                    await checking
                assert (el.read_record(root) or {})["account_id"] == "a"
                assert not stub.skill_downloads
                return
            # Both the minute check and the slow timer must notice the switch,
            # including a previous empty gate. Only the first needs a new GET.
            if case == "empty-timer":
                await runner.tick(reason="timer")
            else:
                await poll()
            assert (el.read_record(root) or {})["account_id"] == "b"
            await poll()
            assert stub.calls.count("me/memberships") == 1
            assert stub.calls.count("guard/status") == 1  # even on a slow tick, never twice
            if case == "off":
                assert not any(path.startswith("tenants/") for path in stub.calls)
                assert not stub.skill_downloads
            else:
                assert stub.skill_downloads == [(SKILL_ONE, "Bearer member-b")]
                assert (root / "skills" / "only-after-switch" / "SKILL.md").is_file()


async def test_dual_login_tracks_displayed_person_through_worker_and_lock(
    headless_tui_env, monkeypatch
) -> None:
    from local_operator.config_writer import config_write_lock
    from local_operator.hub_org import enrol

    root = headless_tui_env
    stub = TeamHub()
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    (root / "config.yml").write_text("values: {hub: {org: {auto_enrol: false}}}\n")
    path = "/v1/desktop/radient"
    loop = asyncio.get_running_loop()
    completed = asyncio.Event()
    sync = enrol.sync_new_teams

    def observe(config_dir):
        try:
            return sync(config_dir)
        finally:
            loop.call_soon_threadsafe(completed.set)

    monkeypatch.setattr(enrol, "sync_new_teams", observe)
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
            await client.get("/v1/auth/status")
            store = app.state.desktop_auth.store
            a, b = _login(store, "a"), _login(store, "b")
            app.state.hub_sync._team_wake.set()
            await asyncio.wait_for(completed.wait(), 5)
            # Two healthy accounts: the real /me establishes the displayed person,
            # not a preference request, a fresh store, or the next anonymous call.
            for account in ("a", "b"):
                me = await client.post(path, json={"operation": "account"})
                assert me.json()["result"]["data"]["result"]["account"]["id"] == account
                for intent in (_get(account=account), _set(False, account=account)):
                    response = await client.post(path, json=intent)
                    assert response.status_code == 200, response.text
                other = "b" if account == "a" else "a"
                before = list(stub.calls)
                assert (await client.post(path, json=_get(account=other))).status_code == 409
                assert stub.calls == before

            active = await asyncio.to_thread(el.person_client, root)
            assert active is not None and active[1] == "a"
            get = {**_get(account="b"), "operation": "org_auto_sync.get"}
            off = {"team": False, "agent": False, "skill": False, "subscribe": False}
            assert (await client.post(path, json=get)).json()["result"]["data"] == off
            on = {**off, "team": True}
            change = {
                **_set(True, account="b"),
                "operation": "org_auto_sync.set",
                "payload": {**on, "expected": off},
            }
            completed.clear()
            assert (await client.post(path, json=change)).status_code == 200
            await asyncio.wait_for(completed.wait(), 5)
            assert stub.team_reads == [(TEAM_ONE, "Bearer member-b")]
            assert TeamRegistry(root).get_team_by_name("release-crew") is not None
            assert (el.read_record(root) or {})["account_id"] == "b"
            assert not TeamSubscription(hub, "a", T1).enabled(root)
            assert (await client.post(path, json=change)).status_code == 200

            # Expire the slow membership TTL as well as the fast list. The
            # daemon timer must not replace B's gate with fresh-store A.
            stub.add(TEAM_TWO, "next-crew")

            def expire(data):
                data["checked_at"] = 0
                data["team_catalogue"][T1]["next_check"] = 0

            el.update_record(root, expire)
            await app.state.hub_sync.tick(reason="timer")
            assert (el.read_record(root) or {})["account_id"] == "b"
            assert stub.team_reads[-1] == (TEAM_TWO, "Bearer member-b")
            assert TeamRegistry(root).get_team_by_name("next-crew") is not None
            active = await asyncio.to_thread(el.person_client, root)
            assert active is not None and active[1] == "a"

            # A demotion while the writer queues changes authority without deleting
            # either login. A stale preference must not land even in that gap.
            writing = asyncio.Event()
            save = TeamSubscription.set_selection

            def queued(self, *args, **kwargs):
                loop.call_soon_threadsafe(writing.set)
                return save(self, *args, **kwargs)

            monkeypatch.setattr(TeamSubscription, "set_selection", queued)
            with config_write_lock(root):
                pending = asyncio.create_task(client.post(path, json=_set(False, account="b")))
                await asyncio.wait_for(writing.wait(), 5)
                store.deprioritize_credential("radient", b.id)
            assert (await pending).status_code == 409
            assert TeamSubscription(hub, "b", T1).selection(root) == on
            assert (await client.post(path, json=change)).status_code == 409
            assert (await client.post(path, json=_get())).status_code == 200
            store.clear_deprioritized("radient", b.id)
            store.deprioritize_credential("radient", a.id)
            assert (await client.post(path, json=get)).status_code == 200

            # Also change the choice itself after the route received it but
            # before the queued writer owns the lock, as a legacy client can.
            writing.clear()
            update = {
                **change,
                "request_id": request_id(),
                "payload": {**on, "subscribe": True, "expected": on},
            }
            pref = TeamSubscription(hub, "b", T1)
            with config_write_lock(root):
                pending = asyncio.create_task(client.post(path, json=update))
                await asyncio.wait_for(writing.wait(), 5)
                pref.set_enabled(root, False)
            stale = await pending
            assert stale.status_code == 409
            assert stale.json()["detail"]["code"] == "org_auto_sync_changed"
            assert pref.selection(root) == off

            # Desktop can run without a HubSyncRunner. The fallback thread
            # must still import under B, not the first login on disk.
            another = "66666666-6666-4666-8666-666666666666"
            stub.add(another, "fallback-crew")
            completed.clear()
            # Starlette stores this dynamic attribute outside vars(app.state);
            # restore it explicitly so lifespan shutdown still stops its runner.
            runner = app.state.hub_sync
            try:
                app.state.hub_sync = None
                assert (await client.post(path, json=_set(True, account="b"))).status_code == 200
                await asyncio.wait_for(completed.wait(), 5)
            finally:
                app.state.hub_sync = runner
            assert stub.team_reads[-1] == (another, "Bearer member-b")
            assert TeamRegistry(root).get_team_by_name("fallback-crew") is not None
        assert store.closed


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
            assert displayed.status_code == 200, displayed.text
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
