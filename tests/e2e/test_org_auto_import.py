"""Private Hub new-item imports through real loopback HTTP and isolated disk state."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import requests
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from local_operator.config import read_config_values
from local_operator.hub_org import eligibility as el
from local_operator.hub_org import enrol, team_dependencies
from local_operator.hub_org.settings import TeamSubscription
from local_operator.hub_sync import (
    policies,
    provenance,
    skill_bundle_storage,
    skill_storage,
)
from local_operator.hub_sync.skill_bundle import build_bundle
from local_operator.providers.auth_store import AuthStore
from tests.e2e.test_desktop_radient import serve
from tests.e2e.test_org_team_subscription import (
    ROLE_ONE,
    SKILL_ONE,
    SKILL_TWO,
    T1,
    TEAM_ONE,
    TeamHub,
    _login,
)

pytestmark = [pytest.mark.e2e, pytest.mark.asyncio]


async def _member(root, monkeypatch, upstream):
    base = upstream + "/v1"
    monkeypatch.setenv("RADIENT_API_BASE_URL", base)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    store = AuthStore(db_path=root / "auth.db", config_dir=root)
    try:
        _login(store, "a")
    finally:
        store.close()
    orgs = await asyncio.to_thread(el.refresh, root, boundary="test", force=True)
    assert [org.tenant_id for org in orgs] == [T1]
    return TeamSubscription(base, "a", T1)


def _stored(root: Path, row: provenance.BaselineRecord):
    assert row.identity is not None
    policy = policies.stored_link_policy(read_config_values(root) or {}, row.identity.link_id)
    assert policy is not None
    return policy


def _add_role(stub):
    stub.agents[ROLE_ONE] = {
        "id": ROLE_ONE,
        "name": "review-pilot",
        "tenant_id": T1,
        "visibility": "org",
        "kind": "role",
        "created_date": "2026-12-10T00:00:00Z",
        "version": "1.0.0",
        "instructions": "Coordinate the synthetic release.",
    }


def _bundle(folder: Path, body: str):
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {folder.name}\ndescription: Check builds.\n---\n\n{body}\n"
    )
    return build_bundle(folder)


def _detail(bundle, revision):
    return {
        "id": SKILL_ONE,
        "name": bundle.name,
        "description": bundle.description,
        "tenant_id": T1,
        "visibility": "org",
        "revision": f'"v{revision}"',
        "document_version": 1,
        "content_revision": revision,
        "sync_contract": {"revision_cas": 1, "skills": 1, "skill_bundles": 1},
        "moderation": {"flagged": False},
        "bundle": bundle.bundle.to_json(),
    }


@pytest.mark.parametrize("mode", ["stop", "retry", "adopt", "roster", "removed"])
async def test_interrupted_agent_stamp_is_recovered_only_while_pending(
    headless_tui_env, monkeypatch, mode
):
    from local_operator.agents import AgentRegistry, hub_origin
    from local_operator.hub_sync.check import list_links
    from tests.unit.hub_org.test_pull import _local_agent

    class Stop(BaseException):
        pass

    root = headless_tui_env
    stub = TeamHub()
    _add_role(stub)
    roster = mode == "roster"
    if roster:
        stub.teams[TEAM_ONE]["manager"] = "review-pilot"
    else:
        stub.teams.clear()
    if mode == "adopt":
        _local_agent(AgentRegistry(root), "review-pilot", "My original instructions.")
    original = AgentRegistry._stamp_hub_provenance

    def fail(self, agent, hub_id):
        if mode == "removed":
            original(self, agent, hub_id)
        if mode == "retry":
            raise OSError("transient metadata error")
        raise Stop

    async with serve(stub.app) as upstream:
        ref = await _member(root, monkeypatch, upstream)
        subscribe = mode != "retry"
        choices = {"team": roster, "agent": not roster, "skill": False, "subscribe": subscribe}
        ref.set_selection(root, choices)
        with monkeypatch.context() as m:
            m.setattr(AgentRegistry, "_stamp_hub_provenance", fail)
            if mode == "retry":
                await asyncio.to_thread(enrol.sync_new_teams, root)
                # Even a second failed attempt must not promote the mere
                # existence of a baseline to a completed installation.
                for failures in (1, 2):
                    retry = (el.read_record(root) or {})["agent_pull_retries"][T1][ROLE_ONE]
                    assert retry["failures"] == failures
                    el.update_record(
                        root, lambda data: data["agent_pull_retries"][T1][ROLE_ONE].update(after=0)
                    )
                    if failures == 1:
                        await asyncio.to_thread(enrol.sync_new_teams, root)
            else:
                with pytest.raises(Stop):
                    await asyncio.to_thread(enrol.sync_new_teams, root)
        [record] = provenance.iter_baselines(root)
        assert _stored(root, record).subscribe is subscribe
        assert ROLE_ONE not in (el.read_record(root) or {}).get("seen", {}).get(T1, {}).get(
            "agent", []
        )
        agents = AgentRegistry(root)
        agent = agents.get_agent(record.local_id)
        if mode == "removed":
            assert hub_origin(agent) == ROLE_ONE
            agents.save_agent(agent.model_copy(update={"tags": []}))
        else:
            assert hub_origin(agent) is None
        agents.set_agent_system_prompt(agent.id, "Edited while interrupted.")
        ref.set_selection(root, {**choices, "subscribe": not subscribe})
        await asyncio.to_thread(enrol.sync_new_teams, root)
        agents = AgentRegistry(root)
        assert agents.get_agent_system_prompt(agent.id) == "Edited while interrupted."
        assert _stored(root, record).subscribe is subscribe
        assert hub_origin(agents.get_agent(agent.id)) == (None if mode == "removed" else ROLE_ONE)
        assert [link.hub_id for link in list_links(agents, None)] == (
            [] if mode == "removed" else [ROLE_ONE]
        )
        assert stub.agent_archives == [ROLE_ONE]
        if not roster:
            assert ROLE_ONE in (el.read_record(root) or {})["seen"][T1]["agent"]
        assert not list((root / "hub" / "pending-agent-stamps").glob("*.json"))


@pytest.mark.parametrize("subscribe", [False, True])
async def test_policy_precedes_link_even_for_exact_roster(headless_tui_env, monkeypatch, subscribe):
    root = headless_tui_env
    stub = TeamHub()
    _add_role(stub)
    stub.teams[TEAM_ONE]["members"] = [{"role": "review-pilot", "kind": "agent", "count": 1}]
    stub.add_skill(SKILL_ONE, "review-guide")
    # Observe the interruption boundary, not just the final status. The runner
    # may see a link as soon as that first baseline is visible on disk.
    initial = {}
    original = provenance.write_baseline

    def observe(config_dir, record, **kwargs):
        original(config_dir, record, **kwargs)
        values = read_config_values(config_dir) or {}
        policy = policies.stored_link_policy(values, record.identity.link_id)
        initial.setdefault(record.hub_id, policy.to_json() if policy else None)

    for module in (provenance, skill_storage, skill_bundle_storage):
        monkeypatch.setattr(module, "write_baseline", observe)
    async with serve(stub.app) as upstream:
        ref = await _member(root, monkeypatch, upstream)
        selection = {"team": True, "agent": False, "skill": True, "subscribe": subscribe}
        ref.set_selection(root, selection)
        await asyncio.to_thread(enrol.sync_new_teams, root)
        expected = {"subscribe": subscribe, "auto_push": False}
        assert initial == dict.fromkeys([TEAM_ONE, ROLE_ONE, SKILL_ONE], expected)
        ref.set_selection(root, {**selection, "subscribe": not subscribe})
        stub.add_skill(SKILL_TWO, "next-guide")
        el.update_record(root, lambda r: r["skill_catalogue"][T1].update(next_check=0))
        await asyncio.to_thread(enrol.sync_new_teams, root)
        assert initial[SKILL_TWO] == {**expected, "subscribe": not subscribe}
        assert {
            r.hub_id: _stored(root, r).to_json() for r in provenance.iter_baselines(root)
        } == initial


async def test_subscription_change_while_staging_stops_the_write(headless_tui_env, monkeypatch):
    root = headless_tui_env
    stub = TeamHub()
    stub.teams.clear()
    stub.add_skill(SKILL_ONE, "review-guide")
    async with serve(stub.app) as upstream:
        ref = await _member(root, monkeypatch, upstream)
        choices = {**ref.selection(root), "subscribe": True}
        ref.set_selection(root, choices)
        stage = skill_storage.ManagedSkillStorage._stage

        def change_choice(self, *args, **kwargs):
            result = stage(self, *args, **kwargs)
            ref.set_selection(root, {**choices, "subscribe": False})
            return result

        with monkeypatch.context() as m:
            m.setattr(skill_storage.ManagedSkillStorage, "_stage", change_choice)
            await asyncio.to_thread(enrol.sync_new_teams, root)
        assert not ref.selection(root)["subscribe"]
        assert not (root / "skills" / "review-guide").exists()
        assert not list(provenance.iter_baselines(root))
        await asyncio.to_thread(enrol.sync_new_teams, root)
        [row] = list(provenance.iter_baselines(root))
        assert row.hub_id == SKILL_ONE
        assert not _stored(root, row).subscribe


@pytest.mark.parametrize(
    "change", ["republished", "restart", "staged-stop", "local-edit", "unchanged"]
)
async def test_identical_bundle_adoption_never_swaps_authored_folder(
    headless_tui_env, monkeypatch, change
):
    root = headless_tui_env
    stub = TeamHub()
    stub.teams.clear()
    folder = root / "skills" / "review-bundle"
    local = _bundle(folder, "Local content")
    doc = folder / "SKILL.md"
    before, inode = doc.read_bytes(), doc.stat().st_ino
    replacement = _bundle(root / "publish" / folder.name, "Published after listing")
    revision = 1
    lists = 0

    @stub.app.middleware("http")
    async def bundle(req: Request, call_next):
        nonlocal lists, revision
        path = req.url.path
        if path.endswith("/skills"):
            lists += 1
            if change == "republished":
                revision = 2
            return JSONResponse({"result": {"skills": [_detail(local, 1)]}})
        current = local if revision == 1 else replacement
        if path.endswith("/" + SKILL_ONE):
            return JSONResponse({"result": _detail(current, revision)})
        if path.endswith("/bundle"):
            if change == "local-edit":
                doc.write_bytes(b"Edited during download")
            return Response(current.data, media_type="application/zip")
        return await call_next(req)

    async with serve(stub.app) as upstream:
        await _member(root, monkeypatch, upstream)
        if change in ("restart", "staged-stop"):

            class Interrupted(BaseException):
                pass

            send = requests.Session.send

            def interrupt(self, request, **kwargs):
                if request.url.endswith("/" + SKILL_ONE):
                    raise Interrupted
                return send(self, request, **kwargs)

            def stop_before_validation(*args):
                raise Interrupted

            with monkeypatch.context() as m, pytest.raises(Interrupted):
                if change == "restart":
                    m.setattr(requests.Session, "send", interrupt)
                else:
                    m.setattr(
                        skill_bundle_storage.ManagedBundleStorage, "_stage", stop_before_validation
                    )
                await asyncio.to_thread(enrol.sync_new_teams, root)
            # A pre-existing equal tree cannot prove that validation ran.
            skill_bundle_storage.ManagedBundleStorage(root).recover()
            assert not list(provenance.iter_baselines(root))
            revision = 2
        await asyncio.to_thread(enrol.sync_new_teams, root)
        assert lists == 1
        assert doc.read_bytes() == (b"Edited during download" if change == "local-edit" else before)
        assert doc.stat().st_ino == inode
        record = el.read_record(root) or {}
        rows = list(provenance.iter_baselines(root))
        if change == "unchanged":
            [row] = rows
            assert row.hub_id == SKILL_ONE and row.remote_revision == '"v1"'
            assert not _stored(root, row).subscribe
        else:
            assert not rows and SKILL_ONE in record["skill_pull_retries"][T1]
            assert SKILL_ONE not in record["seen"][T1]["skill"]


@pytest.mark.parametrize("conflict", [False, True])
async def test_archive_timeout_does_not_starve_other_imports(
    headless_tui_env, monkeypatch, conflict
):
    from local_operator.agents import AgentRegistry
    from tests.unit.hub_org.test_pull import _local_agent

    root = headless_tui_env
    stub = TeamHub()
    _add_role(stub)
    if conflict:
        _local_agent(AgentRegistry(root), "review-pilot", "Local instructions.")
    bundle = _bundle(root / "publish" / "review-bundle", "Check my builds")
    stub.skills[SKILL_ONE] = _detail(bundle, 1)
    budgets = []
    send = requests.Session.send

    def observe(self, request, **kwargs):
        if request.url.endswith(("/download", "/bundle")):
            budgets.append(kwargs.get("timeout"))
        return send(self, request, **kwargs)

    release = asyncio.Event()

    @stub.app.middleware("http")
    async def pause(req: Request, call_next):
        path = req.url.path
        if path.endswith(("/download", "/bundle")):
            await release.wait()
        if path.endswith("/skills"):
            return JSONResponse({"result": {"skills": [stub.skills[SKILL_ONE]]}})
        return await call_next(req)

    async with serve(stub.app) as upstream:
        await _member(root, monkeypatch, upstream)
        monkeypatch.setattr(requests.Session, "send", observe)
        monkeypatch.setattr(team_dependencies, "REQUEST_TIMEOUT", 0.5)
        worker = asyncio.create_task(asyncio.to_thread(enrol.sync_new_teams, root))
        try:
            done, _ = await asyncio.wait({worker}, timeout=8)
            assert done and budgets == [0.5, 0.5]
            assert {r.hub_id for r in provenance.iter_baselines(root)} == {TEAM_ONE}
            record = el.read_record(root) or {}
            assert ROLE_ONE in record["agent_pull_retries"][T1]
            assert SKILL_ONE in record["skill_pull_retries"][T1]
        finally:
            release.set()
            await worker
