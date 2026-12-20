"""O(1) single-message lookup (``team_bridge_message_lookup``) desktop wire and client tests.

Exercises the real FastAPI routers, ``managed_desktop_boundary`` middleware,
``TeamBridgeClient``, and ``StatusDiscipline`` against a mocked HTTP hub. No live
account or network is used.
"""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from local_operator.config import ConfigManager
from local_operator.server.app import managed_desktop_boundary
from local_operator.server.features import static_feature_flags
from local_operator.server.routes import capabilities, desktop_team_bridge
from local_operator.team_bridge import client as bridge

pytestmark = pytest.mark.asyncio

TOKEN = "message-lookup-test-desktop-token"
CID = "bcv_abc12345"
ROOT_ID = "bcmsg_root0001"
REPLY_ID = "bcmsg_rep00001"
OWNER = "acc_1"
TENANT = "tnt_1"
MEMBER_BASE = f"/v1/desktop/team-bridge/conversations/{CID}/messages"
AUDIT_BASE = f"/v1/desktop/team-bridge/owner-audit/conversations/{CID}/messages"


def _msg(mid: str, seq: int, body: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": mid,
        "conversation_id": CID,
        "seq": seq,
        "sender": {"account_id": "acc_b", "kind": "human", "display_label": "Ben"},
        "body": body,
        "body_hash": "sha256:" + "0" * 64,
        "origin": "human",
        "created_at": "2026-10-26T15:04:05Z",
        **extra,
    }


ROOT_VIEW = _msg(
    ROOT_ID,
    4,
    "Root discussion message",
    reply_count=62,
    alert_meta={"kind": "info"},
)
REPLY_VIEW = _msg(
    REPLY_ID,
    66,
    "Deep reply past the first 50",
    thread_root_id=ROOT_ID,
    agent_delivery_status="rejected",
    agent_verdict_at="2026-10-26T15:06:00Z",
)
ROOT_LOOKUP = {"root": ROOT_VIEW, "message": ROOT_VIEW}
REPLY_LOOKUP = {"root": ROOT_VIEW, "message": REPLY_VIEW}


class Credentials:
    """Only the credential row surface; all transport/auth logic stays real."""

    def __init__(self) -> None:
        self.rows = [
            SimpleNamespace(
                id=1,
                provider="radient",
                credential_type="oauth",
                data={"access": "mock-hub-bearer", "account_id": OWNER},
            )
        ]
        self.refreshes = 0

    def list_credentials(self, provider=None, include_disabled=False):
        return self.rows

    def get_credential(self, credential_id):
        return next((row for row in self.rows if row.id == credential_id), None)

    async def ensure_oauth_fresh_or_raise(self, credential_id, *, force=False):
        self.refreshes += 1
        row = self.get_credential(credential_id)
        return dict(row.data) if row else None


@pytest_asyncio.fixture
async def proxy(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith(("CMUX_", "LOP_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_ORIGINS", "https://desktop.example")
    monkeypatch.setattr(bridge, "org_oauth_destination_allowed", lambda base: True)
    store = Credentials()
    seen: list[httpx.Request] = []
    hub: dict[str, Any] = {
        "status": {
            "api_version": "1",
            "available": True,
            "tenants": [{"tenant_id": TENANT, "eligible": True, "endpoint": None}],
            "features": {"team_bridge_message_lookup": 1},
        },
        "result": REPLY_LOOKUP,
        "error": None,
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v1/messaging/status":
            return httpx.Response(200, json={"result": hub["status"]})
        if hub["error"] is not None:
            status, code = hub["error"]
            return httpx.Response(status, json={"code": code, "error": "refused"})
        return httpx.Response(200, json={"result": hub["result"]})

    discipline = bridge.StatusDiscipline(
        tmp_path / "config",
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(upstream),
        store=store,
        read_only=True,
    )
    monkeypatch.setattr(bridge, "get_status_discipline", lambda *args, **kwargs: discipline)
    monkeypatch.setattr(desktop_team_bridge, "_conversation_client", lambda cm: discipline._client)
    app = FastAPI()
    app.middleware("http")(managed_desktop_boundary)
    app.state.config_manager = ConfigManager(tmp_path / "config")
    app.include_router(desktop_team_bridge.router)
    app.include_router(capabilities.router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield SimpleNamespace(
            client=client,
            hub_client=discipline._client,
            discipline=discipline,
            seen=seen,
            hub=hub,
            store=store,
        )


# -- Client methods -----------------------------------------------------------


async def test_client_conversation_message_root_reply_endpoint_and_transfer_strip(proxy):
    transfer_pill = {"v": 1, "id": "vix_" + "a" * 32, "receipt_digest": "sha256:" + "1" * 64}
    proxy.hub["result"] = {
        "root": {**ROOT_VIEW, "transfer": transfer_pill},
        "message": {**REPLY_VIEW, "transfer": transfer_pill},
    }
    got = await proxy.hub_client.conversation_message(
        CID,
        REPLY_ID,
        tenant_id=TENANT,
        endpoint_id="bep_1",
        expected_account_id=OWNER,
    )
    assert got == REPLY_LOOKUP
    assert "transfer" not in got["root"] and "transfer" not in got["message"]
    assert len(proxy.seen) == 1
    req = proxy.seen[0]
    assert req.method == "GET"
    assert req.url.path == f"/v1/messaging/conversations/{CID}/messages/{REPLY_ID}"
    assert dict(req.url.params) == {"tenant_id": TENANT, "endpoint_id": "bep_1"}

    # Root lookup without endpoint_id omits endpoint_id from query params.
    proxy.hub["result"] = ROOT_LOOKUP
    root_got = await proxy.hub_client.conversation_message(
        CID, ROOT_ID, tenant_id=TENANT, expected_account_id=OWNER
    )
    assert root_got == ROOT_LOOKUP
    assert dict(proxy.seen[-1].url.params) == {"tenant_id": TENANT}


async def test_client_conversation_message_validates_ids_and_owner_guard(proxy):
    for bad_cid, bad_mid, bad_ep in (
        ("not_a_cid", ROOT_ID, None),
        (f"{CID}/../x", ROOT_ID, None),
        (CID, "not_a_mid", None),
        (CID, f"{ROOT_ID}/replies", None),
        (CID, ROOT_ID, ""),
        (CID, ROOT_ID, "../evil"),
    ):
        with pytest.raises(ValueError):
            await proxy.hub_client.conversation_message(
                bad_cid,
                bad_mid,
                tenant_id=TENANT,
                endpoint_id=bad_ep,
                expected_account_id=OWNER,
            )
    assert proxy.seen == []

    with pytest.raises(bridge.BridgeRefusal) as exc:
        await proxy.hub_client.conversation_message(
            CID, ROOT_ID, tenant_id=TENANT, expected_account_id="acc_other"
        )
    assert exc.value.http_status == 409
    assert exc.value.code == bridge.ACCOUNT_MISMATCH_CODE
    assert proxy.seen == []


async def test_client_owner_audit_message_wire_scope_and_transfer_strip(proxy):
    transfer_pill = {"v": 1, "id": "vix_" + "b" * 32, "receipt_digest": "sha256:" + "2" * 64}
    proxy.hub["result"] = {
        "root": {**ROOT_VIEW, "transfer": transfer_pill},
        "message": {**REPLY_VIEW, "transfer": transfer_pill},
    }
    got = await proxy.hub_client.owner_audit_message(
        CID, REPLY_ID, tenant_id=TENANT, expected_account_id=OWNER
    )
    assert got == REPLY_LOOKUP
    assert "transfer" not in got["root"] and "transfer" not in got["message"]
    assert len(proxy.seen) == 1
    req = proxy.seen[0]
    assert req.method == "GET"
    assert req.url.path == f"/v1/messaging/agents/owned/conversations/{CID}/messages/{REPLY_ID}"
    assert dict(req.url.params) == {"tenant_id": TENANT}

    # Unscoped direct _send to the owner-audit lookup path is refused before I/O.
    with pytest.raises(bridge.BridgeRefusal) as exc:
        await proxy.hub_client._send(
            "GET",
            f"/messaging/agents/owned/conversations/{CID}/messages/{REPLY_ID}",
            params={"tenant_id": TENANT},
            expected_account_id=OWNER,
        )
    assert exc.value.code == "owner_audit_not_in_scope"
    assert len(proxy.seen) == 1


async def test_client_owner_audit_message_validates_ids_and_owner_guard(proxy):
    for bad_cid, bad_mid, bad_owner in (
        ("bad_cid", REPLY_ID, OWNER),
        (CID, "bad_mid", OWNER),
        (CID, REPLY_ID, ""),
    ):
        with pytest.raises(ValueError):
            await proxy.hub_client.owner_audit_message(
                bad_cid, bad_mid, tenant_id=TENANT, expected_account_id=bad_owner
            )
    assert proxy.seen == []

    with pytest.raises(bridge.BridgeRefusal) as exc:
        await proxy.hub_client.owner_audit_message(
            CID, REPLY_ID, tenant_id=TENANT, expected_account_id="acc_other"
        )
    assert exc.value.http_status == 409
    assert exc.value.code == bridge.ACCOUNT_MISMATCH_CODE
    assert proxy.seen == []


# -- Member desktop route -----------------------------------------------------


@pytest.mark.parametrize(
    ("message_id", "payload", "endpoint_id"),
    [
        (ROOT_ID, ROOT_LOOKUP, None),
        (REPLY_ID, REPLY_LOOKUP, None),
        (REPLY_ID, REPLY_LOOKUP, "bep_agent1"),
    ],
    ids=["root", "reply", "reply-with-endpoint"],
)
async def test_member_message_lookup_happy_path(proxy, message_id, payload, endpoint_id):
    proxy.hub["result"] = payload
    params = {"expected_account_id": OWNER, "tenant_id": TENANT}
    if endpoint_id is not None:
        params["endpoint_id"] = endpoint_id
    response = await proxy.client.get(f"{MEMBER_BASE}/{message_id}", params=params)
    assert response.status_code == 200, response.text
    assert response.json()["result"] == payload
    assert len(proxy.seen) == 1
    req = proxy.seen[0]
    assert req.method == "GET"
    assert req.url.path == f"/v1/messaging/conversations/{CID}/messages/{message_id}"
    expected_params = {"tenant_id": TENANT}
    if endpoint_id is not None:
        expected_params["endpoint_id"] = endpoint_id
    assert dict(req.url.params) == expected_params
    assert "expected_account_id" not in req.url.params


async def test_member_message_lookup_owner_mismatch_returns_409_before_io(proxy):
    response = await proxy.client.get(
        f"{MEMBER_BASE}/{REPLY_ID}",
        params={"expected_account_id": "acc_other", "tenant_id": TENANT},
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == bridge.ACCOUNT_MISMATCH_CODE
    assert proxy.seen == []


@pytest.mark.parametrize(
    "url",
    [
        # Missing required receipt fields
        f"{MEMBER_BASE}/{REPLY_ID}",
        f"{MEMBER_BASE}/{REPLY_ID}?tenant_id={TENANT}",
        f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id={OWNER}",
        f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id=%20&tenant_id={TENANT}",
        f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id={OWNER}&tenant_id=%20",
        f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id=bad/owner&tenant_id={TENANT}",
        # Unknown or repeated query keys
        f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id={OWNER}&tenant_id={TENANT}&scope=account",
        f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id={OWNER}&tenant_id={TENANT}&limit=10",
        f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id={OWNER}&tenant_id={TENANT}&unknown=1",
        (
            f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id={OWNER}&tenant_id={TENANT}"
            "&endpoint_id=bep_1&endpoint_id=bep_2"
        ),
        # Invalid endpoint_id
        f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id={OWNER}&tenant_id={TENANT}&endpoint_id=",
        (
            f"{MEMBER_BASE}/{REPLY_ID}?expected_account_id={OWNER}&tenant_id={TENANT}"
            "&endpoint_id=../evil"
        ),
        # Invalid path IDs
        (
            f"/v1/desktop/team-bridge/conversations/invalid/messages/{REPLY_ID}"
            f"?expected_account_id={OWNER}&tenant_id={TENANT}"
        ),
        f"{MEMBER_BASE}/invalid?expected_account_id={OWNER}&tenant_id={TENANT}",
    ],
)
async def test_member_message_lookup_invalid_inputs_return_422_before_io(proxy, url):
    response = await proxy.client.get(url)
    assert response.status_code == 422, (url, response.text)
    assert proxy.seen == []


@pytest.mark.parametrize(
    ("headers", "status"),
    [({"Authorization": ""}, 401), ({"Origin": "https://evil.example"}, 403)],
)
async def test_member_message_lookup_preserves_desktop_auth_and_origin(proxy, headers, status):
    response = await proxy.client.get(
        f"{MEMBER_BASE}/{REPLY_ID}",
        params={"expected_account_id": OWNER, "tenant_id": TENANT},
        headers=headers,
    )
    assert response.status_code == status, response.text
    assert proxy.seen == []


@pytest.mark.parametrize(
    ("status", "code"),
    [(404, "conversation_not_found"), (404, "message_not_found"), (422, "invalid_tenant")],
)
async def test_member_message_lookup_preserves_upstream_refusals(proxy, status, code):
    proxy.hub["error"] = (status, code)
    response = await proxy.client.get(
        f"{MEMBER_BASE}/{REPLY_ID}",
        params={"expected_account_id": OWNER, "tenant_id": TENANT},
    )
    assert response.status_code == status, response.text
    assert response.json()["detail"]["code"] == code
    assert len(proxy.seen) == 1


async def test_route_ordering_does_not_shadow_replies_or_body(proxy):
    # Member lookup vs /replies vs /body each route to their distinct upstream path.
    proxy.hub["result"] = REPLY_LOOKUP
    r_lookup = await proxy.client.get(
        f"{MEMBER_BASE}/{REPLY_ID}",
        params={"expected_account_id": OWNER, "tenant_id": TENANT},
    )
    assert r_lookup.status_code == 200, r_lookup.text

    proxy.hub["error"] = (404, "message_not_found")
    r_replies_on_reply = await proxy.client.get(
        f"{MEMBER_BASE}/{REPLY_ID}/replies",
        params={"expected_account_id": OWNER, "tenant_id": TENANT},
    )
    assert r_replies_on_reply.status_code == 404
    assert r_replies_on_reply.json()["detail"]["code"] == "message_not_found"

    proxy.hub["error"] = None
    proxy.hub["result"] = {"body": "classified", "body_hash": "sha256:" + "0" * 64}
    r_body = await proxy.client.get(
        f"{MEMBER_BASE}/{REPLY_ID}/body",
        params={"tenant_id": TENANT},
    )
    assert r_body.status_code == 200, r_body.text

    # Owner-audit lookup vs /replies also stay distinct.
    proxy.hub["result"] = REPLY_LOOKUP
    r_audit_lookup = await proxy.client.get(
        f"{AUDIT_BASE}/{REPLY_ID}",
        params={"expected_account_id": OWNER, "tenant_id": TENANT},
    )
    assert r_audit_lookup.status_code == 200, r_audit_lookup.text

    proxy.hub["result"] = {"root": ROOT_VIEW, "replies": [REPLY_VIEW], "has_more": False}
    r_audit_replies = await proxy.client.get(
        f"{AUDIT_BASE}/{ROOT_ID}/replies",
        params={"expected_account_id": OWNER, "tenant_id": TENANT},
    )
    assert r_audit_replies.status_code == 200, r_audit_replies.text

    assert [req.url.path for req in proxy.seen] == [
        f"/v1/messaging/conversations/{CID}/messages/{REPLY_ID}",
        f"/v1/messaging/conversations/{CID}/messages/{REPLY_ID}/replies",
        f"/v1/messaging/conversations/{CID}/messages/{REPLY_ID}/body",
        f"/v1/messaging/agents/owned/conversations/{CID}/messages/{REPLY_ID}",
        f"/v1/messaging/agents/owned/conversations/{CID}/messages/{ROOT_ID}/replies",
    ]


# -- Owner-audit desktop route ------------------------------------------------


@pytest.mark.parametrize(
    ("message_id", "payload"),
    [(ROOT_ID, ROOT_LOOKUP), (REPLY_ID, REPLY_LOOKUP)],
    ids=["root", "reply"],
)
async def test_owner_audit_message_lookup_happy_path_and_no_store(proxy, message_id, payload):
    proxy.hub["result"] = payload
    response = await proxy.client.get(
        f"{AUDIT_BASE}/{message_id}",
        params={"expected_account_id": OWNER, "tenant_id": TENANT},
    )
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["result"] == payload
    # Omitted fields stay omitted (exclude_unset=True); additive fields survive.
    assert "attachments" not in response.json()["result"]["message"]
    assert response.json()["result"]["root"]["alert_meta"] == {"kind": "info"}
    assert len(proxy.seen) == 1
    req = proxy.seen[0]
    assert req.url.path == f"/v1/messaging/agents/owned/conversations/{CID}/messages/{message_id}"
    assert dict(req.url.params) == {"tenant_id": TENANT}


async def test_owner_audit_message_lookup_sets_private_no_store_on_router_mount(
    tmp_path, monkeypatch
):
    """Without managed_desktop_boundary, the route itself stamps ``private, no-store``."""
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setattr(bridge, "org_oauth_destination_allowed", lambda base: True)
    store = Credentials()
    client = bridge.TeamBridgeClient(
        tmp_path / "config",
        base_url="https://hub.example/v1",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"result": ROOT_LOOKUP})
        ),
        store=store,
    )
    monkeypatch.setattr(desktop_team_bridge, "_conversation_client", lambda cm: client)
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path / "config")
    app.include_router(desktop_team_bridge.router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as http:
        ok = await http.get(
            f"{AUDIT_BASE}/{ROOT_ID}",
            params={"expected_account_id": OWNER, "tenant_id": TENANT},
        )
        assert ok.status_code == 200
        assert ok.headers["cache-control"] == desktop_team_bridge.OWNER_AUDIT_CACHE_CONTROL
        refused = await http.get(
            f"{AUDIT_BASE}/{ROOT_ID}",
            params={"expected_account_id": "acc_other", "tenant_id": TENANT},
        )
        assert refused.status_code == 409
        assert refused.headers["cache-control"] == desktop_team_bridge.OWNER_AUDIT_CACHE_CONTROL


async def test_owner_audit_message_lookup_negatives_and_malformed_page(proxy):
    # Mismatched expected_account_id -> 409 account_mismatch + no-store + 0 I/O
    mismatch = await proxy.client.get(
        f"{AUDIT_BASE}/{REPLY_ID}",
        params={"expected_account_id": "acc_other", "tenant_id": TENANT},
    )
    assert mismatch.status_code == 409
    assert mismatch.json()["detail"]["code"] == bridge.ACCOUNT_MISMATCH_CODE
    assert mismatch.headers["cache-control"] == "no-store"

    # Missing expected_account_id, unknown query keys, invalid IDs -> 422 + no-store + 0 I/O
    for url in (
        f"{AUDIT_BASE}/{REPLY_ID}?tenant_id={TENANT}",
        f"{AUDIT_BASE}/{REPLY_ID}?expected_account_id={OWNER}&tenant_id={TENANT}&endpoint_id=bep_1",
        f"{AUDIT_BASE}/{REPLY_ID}?expected_account_id={OWNER}&tenant_id={TENANT}&unknown=1",
        (
            f"/v1/desktop/team-bridge/owner-audit/conversations/invalid/messages/{REPLY_ID}"
            f"?expected_account_id={OWNER}&tenant_id={TENANT}"
        ),
        f"{AUDIT_BASE}/invalid?expected_account_id={OWNER}&tenant_id={TENANT}",
    ):
        response = await proxy.client.get(url)
        assert response.status_code == 422, (url, response.text)
        assert response.headers["cache-control"] == "no-store"
    assert proxy.seen == []

    # Invalid hub shape -> 502 malformed_page + no-store
    for bad_payload in (
        {"root": ROOT_VIEW},  # missing message
        {"message": REPLY_VIEW},  # missing root
        {"root": {"id": ROOT_ID}, "message": REPLY_VIEW},  # incomplete OwnerAuditMessage
    ):
        proxy.hub["result"] = bad_payload
        bad = await proxy.client.get(
            f"{AUDIT_BASE}/{REPLY_ID}",
            params={"expected_account_id": OWNER, "tenant_id": TENANT},
        )
        assert bad.status_code == 502, (bad_payload, bad.text)
        assert bad.json()["detail"]["code"] == "malformed_page"
        assert bad.headers["cache-control"] == "no-store"


# -- Hub capability allowlist propagation -------------------------------------


async def test_message_lookup_capability_is_not_statically_advertised():
    assert "team_bridge_message_lookup" not in static_feature_flags()


@pytest.mark.parametrize("version", [None, False, True, 0, -1, "1", 1.5, 1, 2])
async def test_message_lookup_capability_only_propagates_from_fresh_current_owner_status(
    proxy, version
):
    def flags(response: httpx.Response) -> dict[str, Any]:
        assert response.status_code == 200, response.text
        return response.json()["result"]["features"]

    # Cold cache: absent and polling capabilities triggers zero hub I/O.
    cold = flags(await proxy.client.get("/v1/capabilities"))
    assert "team_bridge_message_lookup" not in cold
    assert proxy.seen == []

    proxy.hub["status"]["features"] = (
        {} if version is None else {"team_bridge_message_lookup": version}
    )
    await proxy.discipline.check("surface_open")
    assert len(proxy.seen) == 1
    refreshes = proxy.store.refreshes

    actual = flags(await proxy.client.get("/v1/capabilities"))
    if type(version) is int and version >= 1:
        assert actual["team_bridge_message_lookup"] == version
    else:
        assert "team_bridge_message_lookup" not in actual
    assert "team_bridge_thread_reads" not in actual
    assert len(proxy.seen) == 1
    assert proxy.store.refreshes == refreshes

    # Public / unauthorized / bad-origin requests never receive account-scoped hub flags.
    for headers in ({"Authorization": ""}, {"Origin": "https://evil.example"}):
        assert "team_bridge_message_lookup" not in flags(
            await proxy.client.get("/v1/capabilities", headers=headers)
        )

    # Cleared on account switch / mismatch.
    proxy.store.rows[0].data["account_id"] = "acc_2"
    assert "team_bridge_message_lookup" not in flags(await proxy.client.get("/v1/capabilities"))

    # Cleared on sign-out.
    proxy.store.rows = []
    assert "team_bridge_message_lookup" not in flags(await proxy.client.get("/v1/capabilities"))

    # Restoring account_1 and expiring TTL clears it too.
    proxy.store.rows = [
        SimpleNamespace(
            id=1,
            provider="radient",
            credential_type="oauth",
            data={"access": "mock-hub-bearer", "account_id": OWNER},
        )
    ]
    proxy.discipline._states[OWNER].last_attempt -= bridge.STATUS_CACHE_TTL_S
    assert "team_bridge_message_lookup" not in flags(await proxy.client.get("/v1/capabilities"))
    assert len(proxy.seen) == 1


async def test_failed_status_clears_message_lookup_capability(proxy):
    await proxy.discipline.check("surface_open")
    assert (await proxy.client.get("/v1/capabilities")).json()["result"]["features"][
        "team_bridge_message_lookup"
    ] == 1
    state = proxy.discipline._states[OWNER]
    state.check = replace(
        state.check,
        state=bridge.STATE_UNAVAILABLE,
        error=bridge.BridgeRefusal("bridge_unreachable", "mock failure", http_status=503),
    )
    features = (await proxy.client.get("/v1/capabilities")).json()["result"]["features"]
    assert "team_bridge_message_lookup" not in features
    assert len(proxy.seen) == 1


@pytest.mark.parametrize("version", [None, True, 0, "1", 2, 1])
async def test_transfer_inbox_feature_propagates_only_as_exact_version_one(proxy, version):
    """``team_bridge_transfer_inbox`` (transfers live on this hub) rides the same
    allow-list as the other hub flags: only version 1, only from a fresh status
    for the current owner. Absent means no client ever prompts a sign-in."""
    key = "team_bridge_transfer_inbox"
    proxy.hub["status"]["features"] = {} if version is None else {key: version}
    await proxy.discipline.check("surface_open")
    features = proxy.discipline.cached_conversation_features()
    if type(version) is int and version == 1:
        assert features[key] == 1
    else:
        assert key not in features
    proxy.store.rows = []  # signed out: the receipt is withheld
    assert key not in proxy.discipline.cached_conversation_features()
