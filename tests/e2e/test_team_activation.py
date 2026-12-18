"""Activation under contention and with a committed Bridge owner, over loopback."""

import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from local_operator.clients.radient import RadientClient
from local_operator.hub_org import eligibility as el
from local_operator.hub_org import enrol
from local_operator.server.routes.vault_onboarding import _local_device_state
from local_operator.team_bridge.store import OwnerReceipt, Store
from local_operator.team_bridge.types import OwnerSnapshot
from local_operator.vault_agent import eligibility as vault
from tests.e2e.test_desktop_radient import serve
from tests.unit.server.test_desktop_vault_onboarding import (
    ACCOUNT,
    TENANT,
    membership,
    native_status,
)

pytestmark = [pytest.mark.e2e, pytest.mark.asyncio]


@asynccontextmanager
async def _provider(root, app, monkeypatch):
    # Inject the row and person resolver, not a live login or credential store.
    # Both real HTTP clients are pinned to this loopback provider.
    class Desktop:
        db_path = (root / "auth.db").resolve()
        row = SimpleNamespace(id=1, created_at=1, data={"account_id": ACCOUNT})

        def current_local_oauth_credential(self, *_args, **_kwargs):
            return self.row

    async with serve(app) as url:
        base = url + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", base)
        monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
        client = RadientClient(SecretStr("synthetic"), base)
        monkeypatch.setattr(el, "person_client", lambda *_: (client, ACCOUNT))
        yield Desktop(), base


@pytest.mark.parametrize(
    "mode", ["corrupt", "endpoint", "orphan", "legacy", "linked", "clean", "idle"]
)
async def test_gen2_status_with_bridge_owner_preserves_device_evidence(tmp_path, monkeypatch, mode):
    app = FastAPI()
    statuses = []

    @app.get("/v1/me/memberships")
    async def memberships():
        return {"result": {"memberships": [membership(TENANT)]}}

    @app.get("/v1/vaults/status")
    async def status(tenant_id: str):
        statuses.append(tenant_id)
        return native_status(tenant_id)

    async with _provider(tmp_path, app, monkeypatch) as (store, base):
        owner = OwnerSnapshot(1, ACCOUNT, TENANT, "bep_fixture", base, 1)
        Store(tmp_path).commit_enrollment(owner, OwnerReceipt("bridge_consent_v1", "fixture"))
        assert vault._owner(tmp_path) == owner
        assert await asyncio.to_thread(el.refresh, tmp_path, boundary="desktop-team")
        read = el.TeamRead.capture(el.DesktopLogin.capture(store, base))
        assert read is not None and read.current()
        path = vault.vault_dir(tmp_path) / vault.ELIGIBILITY_NAME
        if mode == "corrupt":
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"{")
        elif mode == "endpoint":
            vault._write_closed(tmp_path, endpoint_id="vep_existing", tenant_id=TENANT)
        elif mode == "orphan":
            assert vault.grant_cache_revision(tmp_path) == 0
        elif mode == "idle":
            vault._write_closed(tmp_path, closed_by="old")
            assert vault.grant_cache_revision(tmp_path) == 0
        elif mode in {"legacy", "linked"}:
            vault._write_json(
                path,
                dict(
                    base_url=base,
                    checked_at=time.time(),
                    tenant_id=TENANT,
                    endpoint_id=owner.endpoint_id,
                    delegations_available=True,
                    eligible=True,
                    tenant_state="enabled",
                    principal_state="approved",
                ),
            )
            if mode == "linked":
                (tmp_path / "other").hardlink_to(path)
            else:
                assert vault.is_open(tmp_path)
        before = path.read_bytes() if path.exists() else None
        result = await asyncio.to_thread(
            vault.refresh, tmp_path, boundary="desktop-team", force=True, read=read
        )
        assert statuses == [TENANT] and result.state == "enroll_required"
        assert not vault.is_open(tmp_path)
        assert _local_device_state(tmp_path) == (
            "absent" if mode in {"clean", "idle"} else "unavailable"
        )
        if mode == "legacy":
            assert before is not None
            assert json.loads(path.read_bytes()) == dict(
                json.loads(before), eligible=False, delegations_available=False
            )
        elif mode == "idle":
            assert "closed_by" not in json.loads(path.read_bytes())
        else:
            assert (path.read_bytes() if path.exists() else None) == before


@pytest.mark.parametrize("origin", ["desktop-team", "team-bridge", "team-trial"])
@pytest.mark.parametrize(
    "outcome", ["late", "satisfied", "switched", "replaced", "upgrade", "combined"]
)
async def test_change_waits_behind_earlier_memberships(tmp_path, monkeypatch, origin, outcome):
    app = FastAPI()
    entered, release = asyncio.Event(), asyncio.Event()
    attempted = threading.Event()
    reads, tools = [], []
    lock = el.refresh_lock

    @app.get("/v1/me/memberships")
    async def memberships():
        reads.append("GET")
        rows = [membership(TENANT)]
        if len(reads) == 1:
            entered.set()
            await release.wait()
            if outcome not in {"satisfied", "upgrade"}:
                rows = []
        return {"result": {"memberships": rows}}

    @contextmanager
    def observe_lock(root, *, wait=False):
        # Hold the old GET until the contender has either lost or committed
        # to waiting, not just until its background thread has started.
        if wait:
            attempted.set()
        with lock(root, wait=wait) as held:
            if not held:
                attempted.set()
            yield held

    monkeypatch.setattr(el, "refresh_lock", observe_lock)
    monkeypatch.setattr(enrol, "refresh_team_tools", lambda *a, read: tools.append(read.current()))
    monkeypatch.setattr(enrol, "sync_new_teams", lambda *_: None)
    async with _provider(tmp_path, app, monkeypatch) as (store, base):
        el.update_record(tmp_path, lambda d: d.update(base_url=base, account_id=ACCOUNT, orgs=[]))
        old = asyncio.create_task(asyncio.to_thread(el.refresh, tmp_path, boundary="timer"))

        def hint(boundary, tenant=TENANT):
            return enrol.on_desktop_team_change(
                tmp_path, store, base=base, boundary=boundary, tenants={tenant}, account_id=ACCOUNT
            )

        workers = []
        try:
            await asyncio.wait_for(entered.wait(), 5)
            # A second origin can add a new tenant, or promote a mere hint
            # to a trial mutation that requires its own post-mutation read.
            workers.append(hint(origin, "other" if outcome == "combined" else TENANT))
            assert await asyncio.to_thread(attempted.wait, 5)
            workers.extend(
                hint(b)
                for b in (
                    "team-trial" if outcome == "upgrade" else origin,
                    "desktop-team",
                    "team-bridge",
                )
            )
            if outcome == "switched":
                store.row.data["account_id"] = "other-account"
            elif outcome == "replaced":
                store.row.id += 1  # same account, new login
            assert await asyncio.to_thread(el.refresh, tmp_path, boundary="timer") == []
        finally:
            release.set()
            await old
            for worker in workers:
                if worker is not None:
                    await asyncio.to_thread(worker.join, 5)
                    assert not worker.is_alive()
        expected = outcome in {"late", "upgrade", "combined"} or (
            origin == "team-trial" and outcome == "satisfied"
        )
        cached = await asyncio.to_thread(el.refresh, tmp_path, boundary="timer")
        assert [o.tenant_id for o in cached] == (
            [] if outcome in {"switched", "replaced"} else [TENANT]
        )
        assert reads == (["GET", "GET"] if expected else ["GET"])
        assert tools == ([True] if expected else [])
        assert workers[0] is not None and workers[1:] == [None, None, None]
