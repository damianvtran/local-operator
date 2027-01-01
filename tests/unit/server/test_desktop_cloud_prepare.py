"""Exercise the mounted desktop routes and real Cloud wire, with no credentials or VMs."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from local_operator.remote_compute import cloud_client as cloud
from local_operator.server import desktop
from local_operator.server.routes import desktop_cloud_sessions as bff
from local_operator.server.utils import cloud_facade as cf
from local_operator.server.utils.lazy_routes import include_lazy_router

pytestmark = pytest.mark.asyncio
BASE = "/v1/desktop/cloud-prepare/v1"
ACCOUNT = "fixture-owner"
MODEL = "vendor/pass-text"
SID = "ab" * 16
STEER = f"/sessions/{SID}/steer"
TEXT = "  exact first prompt\n"
GENERATION = 2**53 + 1
POLICY = dict(
    version=1, draft_idle_seconds=300, minimum_billable_seconds=60, hold_horizon_seconds=7200
)
RATE = {"cheap": "0.011700000000000001", "fast": "0.103500000000000003"}


@pytest_asyncio.fixture
async def host(monkeypatch):
    host = SimpleNamespace(
        login=cf.CloudLogin(17, ACCOUNT, "first", "https://api.invalid"),
        policy=POLICY.copy(),
        rates=RATE.copy(),
        model=MODEL,
        reads=[],
        writes=[],
        committed={},
        lose=False,
        failure=None,
        after_dispatch=None,
        bad_reply={},
    )
    auth = uuid.uuid4().hex
    monkeypatch.setenv(desktop.TOKEN_ENV, auth)
    monkeypatch.setenv(desktop.ORIGINS_ENV, "https://desktop.invalid")
    monkeypatch.setattr(bff, "cloud_login", lambda: host.login)
    monkeypatch.setattr(cf, "cloud_login", lambda: host.login)
    cache = cf.CloudListingCache()
    monkeypatch.setattr(bff, "cloud_listing_cache", lambda: cache)

    async def synthetic_headers(self):
        return {}

    async def upstream(req):
        path = req.url.path.removeprefix(cloud.CLOUD_BASE_PATH)
        if req.method == "GET":
            host.reads.append(path)
            if path == "/v1/models":
                arch = dict(input_modalities=["text"], output_modalities=["text"])
                return httpx.Response(200, json={"data": [dict(id=host.model, architecture=arch)]})
            if path != "/capacity":
                pytest.fail(f"unexpected read: {path}")
            rows = [
                dict(
                    id=mode,
                    pool=pool,
                    price_usd_per_hour=host.rates[mode],
                    display_price="$0.10",
                    idle_timeout_seconds=idle,
                    ready=True,
                )
                for mode, pool, idle in [("cheap", "spot", 600), ("fast", "on_demand", 1800)]
            ]
            return httpx.Response(
                200,
                json=dict(
                    enabled=True,
                    eligible=True,
                    funded=True,
                    size="m",
                    compute_modes=rows,
                    prepare_policy=host.policy,
                ),
            )
        payload = json.loads(req.content)
        host.writes.append((path, payload))
        if host.after_dispatch:
            host.login = host.after_dispatch
        if host.failure:
            return httpx.Response(host.failure, json={"message": "private upstream text"})
        if path == "/prepare" and "accepted_prepare" in payload:
            key = payload["client_request_id"]
            data = dict(
                session_id=SID,
                status="provisioning",
                compute_mode=payload["compute_mode"],
                model=MODEL,
                active_generation=GENERATION,
                is_prewarm_draft=True,
            )
        elif path == STEER and "prepared" in payload:
            key = payload["request_id"]
            data = dict(
                accepted=True, queued=True, status="provisioning", command_id=str(uuid.uuid4())
            )
        else:
            pytest.fail(f"unexpected or unguarded write: {path}")
        # Upstream dedups before adoption/wake, including when its ACK was lost.
        original, result = host.committed.setdefault(key, (payload, data))
        if original != payload:
            return httpx.Response(409, json={"code": "idempotency_conflict"})
        if host.lose:
            host.lose = False
            raise httpx.ReadError("private upstream text")
        return httpx.Response(202, json={**result, **host.bad_reply, "private": "never relay"})

    monkeypatch.setattr(cloud.RemoteComputeClient, "_headers", synthetic_headers)
    monkeypatch.setattr(cloud, "tls_options", lambda: {"transport": httpx.MockTransport(upstream)})
    app = FastAPI()
    include_lazy_router(app, "desktop_cloud_sessions")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://desktop.invalid",
        headers={"Authorization": f"Bearer {auth}"},
    ) as client:
        host.client = client
        yield host


async def post(host, action, body, status=200):
    r = await host.client.post(f"{BASE}/{action}", json=body)
    assert r.status_code == status, r.text
    assert r.headers["cache-control"] == "no-store"
    assert "private" not in r.text and "never relay" not in r.text and TEXT.strip() not in r.text
    return r.json()


async def quote(host, mode="fast"):
    selection = dict(account_id=ACCOUNT, compute_mode=mode, model=MODEL)
    offer = await post(host, "quote", selection)
    assert offer == dict(
        **selection,
        version=1,
        price_usd_per_hour=RATE[mode],
        idle_timeout_seconds=600 if mode == "cheap" else 1800,
        prepare_policy=POLICY,
        approval=offer["approval"],
    )
    return {"quote": offer, "confirmed": True}


async def test_support_probe_and_read_only_selection(host):
    assert (await host.client.get(BASE, headers={"Authorization": ""})).status_code == 401
    assert (
        await host.client.get(BASE, headers={"Origin": "https://other.invalid"})
    ).status_code == 403
    login, host.login = host.login, None
    assert (await host.client.get(BASE)).json() == {"version": 1}
    await post(host, "quote", dict(account_id=ACCOUNT, compute_mode="fast", model=MODEL), 401)
    host.login = login
    await post(host, "quote", dict(compute_mode="fast", model=MODEL), 400)
    await post(host, "quote", dict(account_id="stale", compute_mode="fast", model=MODEL), 409)
    for model in ["auto", "default", "radient/" + MODEL, " "]:
        await post(host, "quote", dict(account_id=ACCOUNT, compute_mode="fast", model=model), 400)
    assert not host.reads
    host.model = "different"
    await post(host, "quote", dict(account_id=ACCOUNT, compute_mode="cheap", model=MODEL), 409)
    assert sorted(host.reads) == ["/capacity", "/v1/models"] and not host.writes


@pytest.mark.parametrize("mode", ["cheap", "fast"])
async def test_lost_acks_and_concurrent_retries_keep_exact_wire_ids(host, mode):
    reserve = await quote(host, mode)
    assert not host.writes
    host.lose = True
    await post(host, "reserve", reserve, 502)
    draft, retry = await asyncio.gather(*(post(host, "reserve", reserve, 202) for _ in range(2)))
    assert (
        draft
        == retry
        == dict(
            version=1,
            account_id=ACCOUNT,
            compute_mode=mode,
            model=MODEL,
            session_id=SID,
            status="provisioning",
            receipt=draft["receipt"],
        )
    )
    rid = reserve["quote"]["approval"].split(".")[0]
    expected = dict(
        compute_mode=mode,
        model=MODEL,
        client_request_id=rid,
        accepted_prepare=dict(version=1, price_usd_per_hour=RATE[mode]),
    )
    assert host.writes == [("/prepare", expected)] * 3
    assert len(host.committed) == 1
    reads = list(host.reads)
    send = dict(draft=draft, text=TEXT)
    host.lose = True
    await post(host, "send", send, 502)
    ack, replay = await asyncio.gather(*(post(host, "send", send) for _ in range(2)))
    request_id = str(uuid.uuid5(uuid.UUID(rid), SID))
    guarded = dict(
        version=1,
        client_request_id=rid,
        active_generation=GENERATION,
        compute_mode=mode,
        model=MODEL,
    )
    assert ack == replay == dict(version=1, session_id=SID, **host.committed[request_id][1])
    assert (
        host.writes[3:] == [(STEER, dict(request_id=request_id, text=TEXT, prepared=guarded))] * 3
    )
    # Prior acceptance remains recoverable even after the draft has slept.
    host.bad_reply = {"status": "hibernated", "queued": False}
    assert await post(host, "send", send) == dict(ack, **host.bad_reply)
    await post(host, "send", dict(send, text=TEXT.strip()), 409)
    assert host.writes[-1][1]["request_id"] == request_id and len(host.committed) == 2
    assert host.reads == reads  # replay does not preflight or rely on mutable session details


async def test_no_implicit_consent_or_changed_offer(host):
    reserve = await quote(host)
    q = reserve["quote"]
    for bad in [
        dict(quote=q),
        dict(reserve, confirmed=False),
        dict(reserve, confirmed=1),
        dict(reserve, fallback=True),
        dict(reserve, tenant_id="other"),
        dict(reserve, quote=dict(q, version=True)),
    ]:
        await post(host, "reserve", bad, 400)
    duplicate = json.dumps(reserve).replace(
        '"confirmed": true', '"confirmed": false, "confirmed": true'
    )
    r = await host.client.post(
        BASE + "/reserve", content=duplicate, headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 400
    for changes in [
        dict(account_id="other"),
        dict(compute_mode="cheap"),
        dict(model="other"),
        dict(approval="x"),
        dict(price_usd_per_hour="0.1"),
        dict(prepare_policy=dict(POLICY, draft_idle_seconds=600)),
    ]:
        await post(host, "reserve", dict(reserve, quote=dict(q, **changes)), 409)
    host.policy = None  # Legacy capacity without the paid prepare contract.
    await post(host, "reserve", reserve, 409)
    host.policy = POLICY.copy()
    host.rates["fast"] += "1"
    await post(host, "reserve", reserve, 409)
    host.rates = RATE.copy()
    host.model = "withdrawn"
    await post(host, "reserve", reserve, 409)
    host.model = MODEL
    for key in POLICY:
        host.policy = dict(POLICY, **{key: POLICY[key] + 1})
        await post(host, "reserve", reserve, 409)
    assert not host.writes


async def test_receipts_cannot_cross_login_environment_or_draft(host):
    reserve = await quote(host)
    draft = await post(host, "reserve", reserve, 202)
    send = dict(draft=draft, text=TEXT)
    login = host.login
    for change in [
        dict(owner="other"),
        dict(incarnation="again"),
        dict(credential_id=42),
        dict(api_url="https://other.invalid"),
    ]:
        host.login = replace(login, **change)
        await post(host, "reserve", reserve, 409)
        await post(host, "send", send, 409)
    host.login = login
    for changes in [
        dict(account_id="other"),
        dict(receipt=draft["receipt"].replace(f".{GENERATION}.", f".{GENERATION - 1}.")),
        dict(compute_mode="cheap"),
        dict(model="other"),
        dict(session_id="0" * 32),
        dict(receipt="missing"),
        dict(status="running"),
    ]:
        await post(host, "send", dict(send, draft=dict(draft, **changes)), 409)
    for bad in [dict(send, images=[]), dict(send, text="  "), dict(send, text="é" * 16385)]:
        await post(host, "send", bad, 400)
    assert len(host.writes) == 1
    host.after_dispatch = replace(login, incarnation="again")
    await post(host, "send", send, 401)
    assert len(host.writes) == 2


@pytest.mark.parametrize("mode", ["fast", "cheap"])
async def test_refused_admission_never_falls_back(host, mode):
    reserve = await quote(host, mode)
    host.failure = 402
    await post(host, "reserve", reserve, 402)
    assert len(host.writes) == 1
    path, payload = host.writes[0]
    assert path == "/prepare" and payload["compute_mode"] == mode
    assert not host.committed


async def test_legacy_or_ambiguous_replies_and_expiry_never_downgrade(host):
    reserve = await quote(host, "cheap")
    host.bad_reply = {"active_generation": None}
    await post(host, "reserve", reserve, 502)
    host.bad_reply = {}
    draft = await post(host, "reserve", reserve, 202)
    send = dict(draft=draft, text=TEXT)
    host.failure = 409
    await post(host, "send", send, 409)
    host.failure = None
    host.bad_reply = {"accepted": 1}
    await post(host, "send", send, 502)
    assert [path for path, _ in host.writes] == ["/prepare", "/prepare", STEER, STEER]
