"""``team_trial.*`` on the Radient proxy, over real loopback HTTP.

WHY THIS EXISTS. The trial start is a mutation with legal weight -- it records
the user's Terms acceptance and renames their home organization -- so the
properties that matter are ones only the real route shows: the upstream sees
EXACTLY the designed body with ``source`` pinned to ``lop`` (never the
renderer's), a replay under the same request id is answered from the receipt
without a second upstream call, and each designed refusal arrives at the
renderer under its own ``code`` with its ``details`` intact instead of being
folded into ``radient_credential_refused`` ("sign in again"), which is the wrong
remedy for every one of them.

Nothing contacts Radient: the host is a stub on loopback and the credential is
fabricated in the test's own isolated config dir.
"""

import asyncio
import json
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from tests.e2e.test_desktop_controls import request_id
from tests.e2e.test_desktop_radient_resend import BEARER, ResendStub, proxy

pytestmark = [pytest.mark.e2e, pytest.mark.asyncio]

TENANT = "ten_home1"
TERMS = {"terms_version": "2026-07-29", "terms_accepted": True}
TRIAL = {
    "state": "active",
    "trial_start": "2026-11-03T14:05:00Z",
    "trial_end": "2026-12-03T14:05:00Z",
    "days_left": 30,
}


class TrialStub(ResendStub):
    """The three designed routes; records every call with its JSON body.

    A ``ResendStub`` only so the shared ``proxy`` fixture (typed on it) serves
    it unchanged: the fixture reads nothing but ``.app``, which is replaced.
    """

    def __init__(self, status: int = 201, body: dict[str, Any] | None = None) -> None:
        self.status = status
        self.body = (
            body if body is not None else {"trial": TRIAL, "tenant": {"id": TENANT, "name": "Acme"}}
        )
        self.requests: list[tuple[str, str, str, Any]] = []
        self.app = FastAPI()

        @self.app.get("/v1/team-trial/eligibility")
        async def eligibility(request: Request) -> JSONResponse:
            self.requests.append(
                ("GET", request.url.path, request.headers.get("authorization", ""), None)
            )
            return JSONResponse(
                {
                    "eligible": True,
                    "reason": None,
                    "tenant_id": TENANT,
                    "tenant_name": "Ada's Organization",
                    "trial_days": 30,
                    "would_end_at": TRIAL["trial_end"],
                    "trial": None,
                    "terms_version": "2026-07-29",
                    "terms_url": "https://radienthq.com/terms",
                    "subscribe_url": "https://console.radienthq.com/dashboard/team",
                }
            )

        @self.app.api_route("/v1/tenants/{tenant}/team-trial", methods=["GET", "POST"])
        async def trial(tenant: str, request: Request) -> JSONResponse:
            raw = await request.body()
            self.requests.append(
                (
                    request.method,
                    request.url.path,
                    request.headers.get("authorization", ""),
                    json.loads(raw) if raw else None,
                )
            )
            return JSONResponse(self.body, status_code=self.status)


def _start(payload: dict[str, Any] | None = None, rid: str | None = None) -> dict[str, Any]:
    return {
        "operation": "team_trial.start",
        "tenant_id": TENANT,
        "request_id": rid or request_id(),
        "payload": payload or {**TERMS, "org_name": "Acme"},
    }


async def test_eligibility_reads_the_home_tenant_with_the_stored_bearer(
    headless_tui_env, monkeypatch
) -> None:
    stub = TrialStub()
    async with proxy(headless_tui_env, monkeypatch, stub) as client:
        response = await client.post(
            "/v1/desktop/radient", json={"operation": "team_trial.eligibility"}
        )
        assert response.status_code == 200, response.text
        data = response.json()["result"]["data"]
        assert data["eligible"] is True and data["trial"] is None
        assert stub.requests == [("GET", "/v1/team-trial/eligibility", "Bearer " + BEARER, None)]


async def test_start_sends_the_designed_body_once_and_replays_from_the_receipt(
    headless_tui_env, monkeypatch
) -> None:
    stub = TrialStub()
    async with proxy(headless_tui_env, monkeypatch, stub) as client:
        body = _start()
        response = await client.post("/v1/desktop/radient", json=body)
        assert response.status_code == 200, response.text
        assert response.json()["result"]["data"]["trial"]["trial_end"] == TRIAL["trial_end"]
        assert stub.requests == [
            (
                "POST",
                f"/v1/tenants/{TENANT}/team-trial",
                "Bearer " + BEARER,
                {**TERMS, "org_name": "Acme", "source": "lop"},
            )
        ]
        again = await client.post("/v1/desktop/radient", json=body)
        assert again.status_code == 200
        assert len(stub.requests) == 1  # a lost response never re-submits consent


async def test_a_start_drops_the_cached_team_bridge_status(headless_tui_env, monkeypatch) -> None:
    """The renderer's post-start status refetch must not be served the stale A.

    The discipline caches one answer for 5 minutes; a start is exactly the event
    that makes the cached "no eligible organization" false, so the proxy drops it
    and the next status read (the one whose discipline auto-enrolls) is fresh.
    A refused start keeps the cache: nothing changed upstream.
    """
    from local_operator.team_bridge import client as tb_client

    dropped: list[str] = []
    monkeypatch.setattr(
        tb_client.StatusDiscipline, "invalidate", lambda self: dropped.append("invalidate")
    )
    refused = TrialStub(403, {"code": "trial_not_eligible", "details": {"reason": "trial_used"}})
    async with proxy(headless_tui_env, monkeypatch, refused) as client:
        response = await client.post("/v1/desktop/radient", json=_start())
        assert response.status_code == 403
    assert dropped == []

    stub = TrialStub()
    async with proxy(headless_tui_env, monkeypatch, stub) as client:
        response = await client.post("/v1/desktop/radient", json=_start())
        assert response.status_code == 200, response.text
    assert dropped == ["invalidate"]


@pytest.mark.parametrize(
    "trigger", ["team_trial.start", "account", "memberships.list", "window_focus"]
)
async def test_activation_rechecks_fresh_negative_gate_once(
    headless_tui_env, monkeypatch, trigger
) -> None:
    """A trial, or an externally accepted invite/subscription, beats the 6 h TTL."""
    from local_operator.hub_org import eligibility as el
    from local_operator.hub_org import enrol
    from local_operator.server.app import app
    from local_operator.server.routes import desktop_radient
    from local_operator.team_bridge import client as bridge
    from local_operator.vault_agent import eligibility as vault
    from tests.e2e.test_desktop_radient import serve
    from tests.e2e.test_org_team_subscription import TeamHub, _login
    from tests.unit.server.test_desktop_team_bridge import _status_check

    root = headless_tui_env
    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    (root / "config.yml").write_text("values: {hub: {org: {auto_enrol: false}}}\n")
    stub = TrialStub()
    member = TeamHub.member(TENANT, "member", "active")
    entered, release = asyncio.Event(), asyncio.Event()
    reads = []
    workers = []
    activate = enrol.on_desktop_team_change

    def observe(*args, **kwargs):
        worker = activate(*args, **kwargs)
        if worker is not None:
            workers.append(worker)
        return worker

    monkeypatch.setattr(enrol, "on_desktop_team_change", observe)

    @stub.app.get("/v1/me")
    async def profile():
        return {"result": {"account": {"id": "a"}, "memberships": [member]}}

    @stub.app.get("/v1/me/memberships")
    async def memberships(request: Request):
        assert request.headers["Authorization"] == "Bearer member-a"
        reads.append("memberships")
        if trigger == "team_trial.start" and not entered.is_set():
            entered.set()
            await release.wait()
            return {"result": {"memberships": []}}
        return {"result": {"memberships": [member]}}

    @stub.app.get("/v1/guard/status")
    async def guard(request: Request, tenant: str):
        assert request.headers["Authorization"] == "Bearer member-a" and tenant == TENANT
        reads.append("guard")
        return {"status": "org_off"}

    cached = True

    async def status(self, boundary):
        return _status_check(
            account_id="a",
            boundary=boundary,
            from_cache=cached,
            payload={"tenants": [{"tenant_id": TENANT, "eligible": True}]},
        )

    monkeypatch.setattr(bridge.StatusDiscipline, "check", status)
    async with serve(stub.app) as upstream:
        hub = upstream + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", hub)
        monkeypatch.setattr(desktop_radient, "base_url", lambda: hub)
        el.update_record(
            root, lambda r: r.update(base_url=hub, account_id="a", orgs=[], checked_at=time.time())
        )
        vault._write_closed(root, closed_by="stale")
        async with (
            serve(app) as desktop,
            httpx.AsyncClient(
                base_url=desktop, headers={"Authorization": "Bearer " + token}
            ) as client,
        ):
            # On a cold start the stored login exists before /auth/status or
            # any other route has initialized the in-process desktop host.
            from local_operator.providers.auth_store import AuthStore

            store = AuthStore(root / "auth.db", config_dir=root)
            try:
                _login(store, "a")
            finally:
                store.close()
            body = _start() if trigger == "team_trial.start" else {"operation": trigger}

            async def request():
                if trigger == "window_focus":
                    return await client.get("/v1/desktop/team-bridge/status?boundary=window_focus")
                return await client.post("/v1/desktop/radient", json=body)

            if trigger == "window_focus":
                assert (await request()).status_code == 200
                assert not workers  # a cached positive is not an activation event
                assert getattr(app.state, "desktop_auth", None) is None
                cached = False
            if trigger == "team_trial.start":
                # The timer already holds refresh_lock, with a pre-trial [] in
                # flight. A receipt replay never starts a second worker.
                old = asyncio.create_task(
                    asyncio.to_thread(el.refresh, root, boundary="timer", force=True)
                )
                try:
                    await asyncio.wait_for(entered.wait(), 5)
                    response = await request()
                    assert response.status_code == 200, response.text
                    assert (await request()).status_code == 200
                    assert len(workers) == 1 and workers[0].is_alive()
                    assert (
                        enrol.on_desktop_team_change(
                            root,
                            app.state.desktop_auth.store,
                            base=hub,
                            boundary="team-trial",
                            tenants={TENANT},
                            account_id="a",
                        )
                        is None
                    )
                finally:
                    release.set()
                    await old
            else:
                response = await request()
                assert response.status_code == 200, response.text
            assert len(workers) == 1
            await asyncio.to_thread(workers[0].join, 5)
            assert not workers[0].is_alive()
            assert [org.tenant_id for org in el.eligible_orgs(root)] == [TENANT]
            record = json.loads((vault.vault_dir(root) / vault.ELIGIBILITY_NAME).read_text())
            assert record["eligible"] is False and "closed_by" not in record
            assert not (vault.vault_dir(root) / vault.GRANT_NAME).exists()
            assert (await request()).status_code == 200
            # No repeat activation for a replay or a matching foreground read.
            assert len(workers) == 1
            proxy_reads = ["memberships"] if trigger == "memberships.list" else []
            timer_reads = ["memberships"] if trigger == "team_trial.start" else []
            assert reads == timer_reads + proxy_reads + ["memberships", "guard"] + proxy_reads
            assert len(stub.requests) == int(trigger == "team_trial.start")


@asynccontextmanager
async def _vault_trial(root, monkeypatch, stub):
    """Use an isolated synthetic provider for both activation and guided reads."""
    from types import SimpleNamespace

    from local_operator import env
    from local_operator.hub_org import enrol
    from local_operator.providers import radient_credentials
    from local_operator.server.app import app
    from local_operator.server.routes import desktop_radient
    from tests.e2e.test_desktop_radient import serve
    from tests.e2e.test_org_team_subscription import _login
    from tests.unit.server.test_desktop_vault_onboarding import ACCOUNT
    from tests.unit.server.test_desktop_vault_onboarding import TENANT as team
    from tests.unit.server.test_desktop_vault_onboarding import membership

    token = secrets.token_hex(32)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    (root / "config.yml").write_text("values: {hub: {org: {auto_enrol: false}}}\n")
    workers = []
    activate = enrol.on_desktop_team_change

    def observe(*args, **kwargs):
        worker = activate(*args, **kwargs)
        if worker is not None:
            workers.append(worker)
        return worker

    monkeypatch.setattr(enrol, "on_desktop_team_change", observe)

    @stub.app.get("/v1/me/memberships")
    async def memberships():
        return {"result": {"memberships": [membership(team)]}}

    async with serve(stub.app) as upstream:
        base = upstream + "/v1"
        monkeypatch.setenv("RADIENT_API_BASE_URL", base)
        monkeypatch.setattr(env, "DEFAULT_RADIENT_API_BASE_URL", base)
        monkeypatch.setattr(
            radient_credentials, "get_provider_definition", lambda _: SimpleNamespace(base_url=base)
        )
        monkeypatch.setattr(desktop_radient, "base_url", lambda: base)
        async with (
            serve(app) as desktop,
            httpx.AsyncClient(
                base_url=desktop, headers={"Authorization": "Bearer " + token}
            ) as client,
        ):
            assert (await client.get("/v1/auth/status")).status_code == 200
            store = app.state.desktop_auth.store
            _login(store, ACCOUNT)

            async def start(*, switch=False):
                before = len(workers)
                body = {"operation": "account"} if switch else {**_start(), "tenant_id": team}
                response = await client.post("/v1/desktop/radient", json=body)
                assert response.status_code == 200, response.text
                assert len(workers) == before + 1
                return workers[-1]

            try:
                yield client, store, start
            finally:
                for worker in workers:
                    await asyncio.to_thread(worker.join, 5)
                    assert not worker.is_alive()


@pytest.mark.parametrize("change", ["login", "same_login", "base", "none"])
async def test_late_vault_status_cannot_publish(headless_tui_env, monkeypatch, change):
    """A's delayed positive cannot replace a newer denial on the same device."""
    from local_operator.vault_agent import eligibility as vault
    from local_operator.vault_agent.trust import TrustHWM
    from tests.e2e.test_org_team_subscription import _login
    from tests.unit.server.test_desktop_vault_onboarding import ACCOUNT
    from tests.unit.server.test_desktop_vault_onboarding import TENANT as team
    from tests.unit.server.test_desktop_vault_onboarding import native_status

    root = headless_tui_env
    # This test needs only the public enrollment metadata, never a signer.
    eid = "vep_" + "1" * 32
    enrollment = vault.Enrollment(eid, team, 1, 1, 1, 2, "f" * 64)
    hwm = TrustHWM(generation=2, endpoint_row_revs={eid: 1}, endpoint_ae={eid: 1})
    monkeypatch.setattr(vault, "_read_enrollment_state", lambda _: (hwm, enrollment, True))
    entered, release = asyncio.Event(), asyncio.Event()
    stub = TrialStub()
    reads = []

    @stub.app.get("/v1/me")
    async def switch(request: Request):
        from tests.unit.server.test_desktop_vault_onboarding import membership

        assert request.headers["authorization"] == "Bearer member-b"
        return {"result": {"account": {"id": "b"}, "memberships": [membership(team)]}}

    @stub.app.get("/v1/vaults/status")
    async def status(request: Request, tenant_id: str):
        assert tenant_id == team
        reads.append(request.headers["authorization"])
        if len(reads) == 1:
            entered.set()
            await release.wait()
            return native_status(team)
        return native_status(team, eligible=False)

    path = vault.vault_dir(root) / vault.ELIGIBILITY_NAME
    before = None
    async with _vault_trial(root, monkeypatch, stub) as (_, store, start):
        if change == "login":
            _login(store, "b")
        await start()
        try:
            await asyncio.wait_for(entered.wait(), 5)
            if change in {"login", "same_login"}:
                newer = await start(switch=change == "login")
                await asyncio.to_thread(newer.join, 5)
                assert not newer.is_alive()
                before = path.read_bytes()
                assert json.loads(before)["eligible"] is False
            elif change == "base":
                monkeypatch.setenv("RADIENT_API_BASE_URL", "https://other.invalid/v1")
        finally:
            release.set()
    assert reads[0] == "Bearer member-" + ACCOUNT
    if change in {"login", "same_login"}:
        assert reads[1:] == ["Bearer member-" + ("b" if change == "login" else ACCOUNT)]
        assert path.read_bytes() == before
    elif change == "base":
        assert not path.exists()
    assert vault.is_open(root) is (change == "none")


@pytest.mark.parametrize("mode", ["corrupt", "endpoint", "orphan", "clean", "0.130.19"])
async def test_activation_preserves_ambiguous_device_state(headless_tui_env, monkeypatch, mode):
    from fastapi.responses import Response

    from local_operator.hub_org import eligibility as el
    from local_operator.vault_agent import auto
    from local_operator.vault_agent import eligibility as vault
    from tests.unit.server.test_desktop_vault_onboarding import ACCOUNT, GUIDED, PATH
    from tests.unit.server.test_desktop_vault_onboarding import TENANT as team
    from tests.unit.server.test_desktop_vault_onboarding import membership, readiness

    root = headless_tui_env
    stub = TrialStub()
    calls = []

    @stub.app.get("/v1/me")
    async def profile():
        calls.append("profile")
        return {
            "result": {
                "identity": {"account_id": ACCOUNT},
                "account": {"id": ACCOUNT},
                "memberships": [membership(team)],
            }
        }

    @stub.app.get("/v1" + GUIDED)
    async def guided():
        calls.append("guided")
        return Response(readiness(), media_type="application/json")

    async with _vault_trial(root, monkeypatch, stub) as (client, _, start):
        directory = vault.vault_dir(root)
        directory.mkdir(parents=True, exist_ok=True)
        if mode == "corrupt":
            (directory / vault.ELIGIBILITY_NAME).write_bytes(b"{")
        elif mode == "endpoint":
            vault._write_closed(root, endpoint_id="vep_existing", tenant_id=team)
        elif mode in ("orphan", "0.130.19"):
            assert vault.grant_cache_revision(root) == 0
        if mode == "0.130.19":  # What that version left when it could not add a device.
            for name in (auto.LOCK_NAME, auto.STATE_LOCK_NAME):
                (directory / name).touch()
            row = {"failures": 1, "refusal": "", "retry_at": time.time() + 3600, "sign_in": ""}
            vault._write_json(directory / auto.STATE_NAME, {"teams": {team: row}})

        def device_files():
            return {
                p.name: p.read_bytes()
                for p in directory.iterdir()
                if p.name not in auto.SETUP_FILES
            }

        before = device_files()
        worker = await start()
        await asyncio.to_thread(worker.join, 5)
        assert not worker.is_alive() and [org.tenant_id for org in el.eligible_orgs(root)] == [team]
        # Automatic setup really tried, and today's server has no route for it.
        assert auto.SETUP_FILES <= {p.name for p in directory.iterdir()}
        result = await client.get(PATH, params={"view": "guided", "expected_account_id": ACCOUNT})
        assert result.status_code == 200, result.text
        state = result.json()["result"]
        # An empty lock alone is unknown, but setup has since found no device here. That is
        # also exactly what 0.130.19 left behind, so the two can't be told apart.
        opens = mode in ("orphan", "clean", "0.130.19")
        assert state["state"] == ("guided_readiness" if opens else "unavailable")
        assert state["guided_admissible"] is opens
        assert calls == ["profile"] + (["guided"] if opens else [])
        assert device_files() == before


async def test_status_reads_the_trial_block(headless_tui_env, monkeypatch) -> None:
    stub = TrialStub(
        200,
        {
            "state": "ended",
            "trial_end": TRIAL["trial_end"],
            "ended_at": TRIAL["trial_end"],
            "days_left": 0,
            "entitlement_source": "none",
        },
    )
    async with proxy(headless_tui_env, monkeypatch, stub) as client:
        response = await client.post(
            "/v1/desktop/radient", json={"operation": "team_trial.status", "tenant_id": TENANT}
        )
        assert response.status_code == 200, response.text
        assert response.json()["result"]["data"]["state"] == "ended"
        assert stub.requests[0][:2] == ("GET", f"/v1/tenants/{TENANT}/team-trial")


@pytest.mark.parametrize(
    "status,envelope,http,code,detail_key",
    [
        (
            403,
            {"code": "trial_not_eligible", "details": {"reason": "trial_used"}},
            403,
            "trial_not_eligible",
            "reason",
        ),
        (
            409,
            {"code": "terms_outdated", "details": {"terms_version": "2026-12-01"}},
            409,
            "terms_outdated",
            "terms_version",
        ),
        (400, {"code": "terms_required"}, 400, "terms_required", None),
        # The bug the scoped carry exists for: NOT radient_credential_refused.
        (429, {"code": "rate_limited"}, 429, "rate_limited", None),
        (403, {"code": "not_a_member"}, 403, "not_a_member", None),
        (
            403,
            {
                "code": "team_trial_ended",
                "details": {
                    "trial_ended_at": "2026-12-03T14:05:00Z",
                    "subscribe_url": "https://console.radienthq.com/dashboard/team",
                },
            },
            403,
            "team_trial_ended",
            "trial_ended_at",
        ),
        # An uncoded 401 keeps its sign-in-again meaning.
        (401, {"error": "unauthorized"}, 401, "radient_credential_refused", None),
    ],
)
async def test_start_refusals_reach_the_renderer_under_their_own_code(
    headless_tui_env, monkeypatch, status, envelope, http, code, detail_key
) -> None:
    stub = TrialStub(status, envelope)
    async with proxy(headless_tui_env, monkeypatch, stub) as client:
        response = await client.post("/v1/desktop/radient", json=_start())
        assert response.status_code == http, response.text
        detail = response.json()["detail"]
        assert detail["code"] == code
        assert detail["details"]["upstream_status"] == status
        if detail_key:
            assert detail["details"][detail_key] == envelope["details"][detail_key]
        assert len(stub.requests) == 1


@pytest.mark.parametrize(
    "payload",
    [{"terms_version": "2026-07-29", "terms_accepted": False}, {**TERMS, "source": "site"}],
)
async def test_an_invalid_start_is_refused_before_any_upstream_call(
    headless_tui_env, monkeypatch, payload
) -> None:
    stub = TrialStub()
    async with proxy(headless_tui_env, monkeypatch, stub) as client:
        response = await client.post("/v1/desktop/radient", json=_start(payload))
        assert response.status_code == 422, response.text
        assert stub.requests == []
