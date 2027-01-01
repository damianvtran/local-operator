"""Desktop daemon HTTP route tests for Team Bridge Crossing (PR 5).

Exercises all 20 canonical ``/v1/desktop/team-bridge/crossing/*`` routes end-to-end
through FastAPI + the real ``TeamBridgeClient`` against an ``httpx.MockTransport``
hub, verifying:
* exact upstream methods, paths, query params, JSON payloads, and ``Idempotency-Key``
* live ``DesktopFeed`` SSE ``team_bridge_crossing`` refreshes on mutating routes
* structured ``BridgeRefusal`` mapping for 403/404/409/422/429 (``Retry-After``)/503
* strict validation (422) on malformed IDs, enums, empty update bodies, unknown query keys
* ``feature_flags()["team_bridge_crossing"] == 1`` and ``status.crossing_enabled``
* cross-tenant ``notification-avatar?conversation_id=...`` support
* import discipline: ``server.app`` includes the router lazily (boot graph
  stays light); the route module import pre-imports its handler dependency
  closure so no request pays a module import on the event loop
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from PIL import Image

from local_operator.config import ConfigManager
from local_operator.server.features import feature_flags
from local_operator.server.routes import desktop_team_bridge
from local_operator.server.utils.desktop_feed import DesktopFeed
from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge.client import (
    STATE_READY,
    AcceptedText,
    StatusCheck,
    TeamBridgeClient,
)
from tests.unit.team_bridge.test_client import FakeStore

TOKEN = "test-desktop-crossing-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
TENANT = "org_host_001"
EXT_TENANT = "org_partner_002"
CONV_ID = "bcv_1234567890ab"
REQ_ID = "bcr_1234567890abcdef"
OUT_APP_ID = "boa_1234567890abcdef"
IN_APP_ID = "bia_1234567890abcdef"
EXT_ENDPOINT_ID = "bep_extagent12345678"
AVATAR_VER = "0123456789abcdef"
BASE_URL = "https://hub.example/v1"


class _AvatarFakeStore(FakeStore):
    def native_login_incarnation(self, base_url: str = "") -> int:
        return 1


def _tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (8, 8), (30, 120, 220, 255)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeDiscipline:
    def __init__(self, crossing_enabled: bool = True) -> None:
        self._crossing_enabled = crossing_enabled

    async def check(self, boundary: Any) -> StatusCheck:
        return StatusCheck(
            state=STATE_READY,
            boundary=str(boundary),
            payload={
                "api_version": "1",
                "available": True,
                "crossing_enabled": self._crossing_enabled,
                "tenants": [],
                "consent": {"version": "v1", "text": "ok"},
            },
            from_cache=False,
            fetched_at=1.0,
            checked_at=1.0,
            error=None,
            account_id="acc_1",
            texts={"consent": AcceptedText(version="v1", text="ok", sha256="x", accepted_at=1.0)},
        )


@pytest_asyncio.fixture
async def crossing_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / ".local-operator"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)

    recorded: list[tuple[str, str, dict[str, str], Any, dict[str, str]]] = []
    override_response: dict[str, httpx.Response | None] = {"resp": None}
    member_state: dict[str, str] = {"state": "active"}

    def hub_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        recorded.append(
            (
                request.method,
                request.url.path,
                dict(request.url.params),
                body,
                dict(request.headers),
            )
        )
        if override_response["resp"] is not None:
            resp = override_response["resp"]
            override_response["resp"] = None
            return resp
        if request.url.path == f"/v1/messaging/endpoints/{EXT_ENDPOINT_ID}/avatar":
            return httpx.Response(
                200,
                content=_tiny_png(),
                headers={"content-type": "image/png", "etag": '"ext-v1"'},
            )
        if request.url.path == "/v1/messaging/directory":
            return httpx.Response(200, json={"msg": "ok", "result": {"members": []}})
        if request.url.path == f"/v1/messaging/conversations/{CONV_ID}":
            return httpx.Response(
                200,
                json={
                    "msg": "ok",
                    "result": {
                        "id": CONV_ID,
                        "external": True,
                        "members": [
                            {
                                "account_id": "acc_ext_1",
                                "kind": "agent",
                                "endpoint_id": EXT_ENDPOINT_ID,
                                "state": member_state["state"],
                                "avatar_url": (
                                    f"/v1/messaging/endpoints/{EXT_ENDPOINT_ID}/avatar"
                                    f"?v={AVATAR_VER}"
                                ),
                            }
                        ],
                    },
                },
            )
        return httpx.Response(200, json={"msg": "ok", "result": {"ok": True}})

    real_client = TeamBridgeClient(
        root,
        base_url=BASE_URL,
        credential_id=1,
        store=_AvatarFakeStore(),
        transport=httpx.MockTransport(hub_handler),
    )
    monkeypatch.setattr(
        desktop_team_bridge,
        "_conversation_client",
        lambda config_manager: real_client,
    )
    monkeypatch.setattr(
        tb_client,
        "get_status_discipline",
        lambda config_dir=None, base_url=None: _FakeDiscipline(crossing_enabled=True),
    )

    app = FastAPI()
    feed = DesktopFeed(root)
    app.state.desktop_feed = feed
    config_manager = ConfigManager(root)
    app.dependency_overrides[desktop_team_bridge.get_config_manager] = lambda: config_manager
    app.include_router(desktop_team_bridge.router)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client, recorded, override_response, feed, member_state


@pytest.mark.asyncio
async def test_all_20_desktop_crossing_routes_and_live_feed(crossing_api: Any) -> None:
    http, recorded, _override, feed, _state = crossing_api
    sub = feed.subscribe()
    try:
        responses = [
            await http.get(
                "/v1/desktop/team-bridge/crossing/summary?expected_account_id=acc_1",
                headers=AUTH,
            ),
            await http.get(
                f"/v1/desktop/team-bridge/crossing/requests"
                f"?direction=incoming&tenant_id={TENANT}&limit=10",
                headers=AUTH,
            ),
            await http.post(
                "/v1/desktop/team-bridge/crossing/requests",
                headers={**AUTH, "Idempotency-Key": "idem-desktop-1"},
                json={
                    "tenant_id": TENANT,
                    "mode": "new_channel",
                    "target_email": "partner@acme.io",
                    "proposed_channel_name": "partner-acme",
                },
            ),
            await http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/accept",
                headers=AUTH,
                json={"tenant_id": TENANT, "channel_name": "acme"},
            ),
            await http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline",
                headers=AUTH,
            ),
            await http.delete(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}?tenant_id={TENANT}",
                headers=AUTH,
            ),
            await http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/resend",
                headers=AUTH,
                json={"tenant_id": TENANT},
            ),
            await http.get(
                f"/v1/desktop/team-bridge/crossing/channels"
                f"?tenant_id={TENANT}&status=open&limit=20",
                headers=AUTH,
            ),
            await http.get(
                f"/v1/desktop/team-bridge/crossing/channels/{CONV_ID}?tenant_id={TENANT}",
                headers=AUTH,
            ),
            await http.patch(
                f"/v1/desktop/team-bridge/crossing/channels/{CONV_ID}",
                headers=AUTH,
                json={"tenant_id": TENANT, "local_name": "acme-local", "topic": "Shared"},
            ),
            await http.patch(
                f"/v1/desktop/team-bridge/crossing/channels/{CONV_ID}/policy",
                headers=AUTH,
                json={
                    "tenant_id": TENANT,
                    "agent_outbound_policy": "approval_required",
                    "agent_inbound_policy": "auto_engage",
                },
            ),
            await http.post(
                f"/v1/desktop/team-bridge/crossing/channels/{CONV_ID}/members",
                headers=AUTH,
                json={
                    "tenant_id": TENANT,
                    "members": [{"account_id": "acc_2", "kind": "human", "display_label": "Alice"}],
                },
            ),
            await http.delete(
                f"/v1/desktop/team-bridge/crossing/channels/{CONV_ID}/members/acc_2"
                f"?tenant_id={TENANT}&endpoint_id=bep_2",
                headers=AUTH,
            ),
            await http.post(
                f"/v1/desktop/team-bridge/crossing/channels/{CONV_ID}/disconnect",
                headers=AUTH,
                json={"tenant_id": TENANT, "target_tenant_id": EXT_TENANT},
            ),
            await http.get(
                f"/v1/desktop/team-bridge/crossing/outbound-approvals?tenant_id={TENANT}"
                f"&conversation_id={CONV_ID}&status=pending&limit=10",
                headers=AUTH,
            ),
            await http.post(
                f"/v1/desktop/team-bridge/crossing/outbound-approvals/{OUT_APP_ID}/approve",
                headers=AUTH,
                json={"body": "Approved copy"},
            ),
            await http.post(
                f"/v1/desktop/team-bridge/crossing/outbound-approvals/{OUT_APP_ID}/reject",
                headers=AUTH,
            ),
            await http.get(
                f"/v1/desktop/team-bridge/crossing/inbound-approvals?tenant_id={TENANT}"
                f"&conversation_id={CONV_ID}&status=pending&limit=10",
                headers=AUTH,
            ),
            await http.post(
                f"/v1/desktop/team-bridge/crossing/inbound-approvals/{IN_APP_ID}/release",
                headers=AUTH,
            ),
            await http.post(
                f"/v1/desktop/team-bridge/crossing/inbound-approvals/{IN_APP_ID}/discard",
                headers=AUTH,
            ),
        ]
        for idx, resp in enumerate(responses):
            assert resp.status_code == 200, f"route {idx} failed: {resp.status_code} {resp.text}"

        assert len(recorded) == 20
        assert recorded[2][4].get("idempotency-key") == "idem-desktop-1"
        assert recorded[13][0] == "POST"
        assert recorded[13][1] == f"/v1/messaging/conversations/{CONV_ID}/disconnect"
        assert recorded[13][3] == {"tenant_id": TENANT, "target_tenant_id": EXT_TENANT}

        # Mutating Crossing routes publish canonical event-typed SSE frames to DesktopFeed (B1).
        frame = await asyncio.wait_for(sub.queue.get(), timeout=1.0)
        assert isinstance(frame, dict)
        assert frame["type"] == "crossing_request_changed"
        assert frame["payload"]["revision"] >= 1
    finally:
        feed.unsubscribe(sub)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("http_status", "code", "retry_after"),
    [
        (403, "crossing_team_plan_required", None),
        (404, "crossing_request_not_found", None),
        (409, "crossing_request_already_decided", None),
        (422, "invalid_request", None),
        (429, "rate_limited", "37"),
        (503, "crossing_unavailable", None),
    ],
)
async def test_desktop_crossing_surfaces_structured_refusals_and_retry_after(
    crossing_api: Any, http_status: int, code: str, retry_after: str | None
) -> None:
    http, _recorded, override, _feed, _state = crossing_api
    headers = {"Retry-After": retry_after} if retry_after else {}
    override["resp"] = httpx.Response(
        http_status,
        headers=headers,
        json={"code": code, "msg": f"upstream {code}"},
    )
    resp = await http.post(
        f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/accept",
        headers=AUTH,
        json={"tenant_id": TENANT},
    )
    assert resp.status_code == http_status
    detail = resp.json()["detail"]
    assert detail["code"] == code
    if retry_after:
        assert resp.headers.get("retry-after") == retry_after
        assert detail.get("retry_after_seconds") == int(retry_after)


@pytest.mark.asyncio
async def test_desktop_crossing_validation_rejects_malformed_inputs(crossing_api: Any) -> None:
    http, recorded, _override, _feed, _state = crossing_api

    bad_req = await http.post(
        "/v1/desktop/team-bridge/crossing/requests/not_a_request_id/decline",
        headers=AUTH,
    )
    assert bad_req.status_code == 422

    bad_conv = await http.patch(
        "/v1/desktop/team-bridge/crossing/channels/not_a_conv_id",
        headers=AUTH,
        json={"local_name": "ok"},
    )
    assert bad_conv.status_code == 422

    empty_patch = await http.patch(
        f"/v1/desktop/team-bridge/crossing/channels/{CONV_ID}",
        headers=AUTH,
        json={"tenant_id": TENANT},
    )
    assert empty_patch.status_code == 422

    bad_policy = await http.patch(
        f"/v1/desktop/team-bridge/crossing/channels/{CONV_ID}/policy",
        headers=AUTH,
        json={"agent_outbound_policy": "allow_anything"},
    )
    assert bad_policy.status_code == 422

    bad_approval = await http.post(
        "/v1/desktop/team-bridge/crossing/outbound-approvals/not_boa/approve",
        headers=AUTH,
    )
    assert bad_approval.status_code == 422

    unknown_q = await http.get(
        "/v1/desktop/team-bridge/crossing/summary?bogus=1",
        headers=AUTH,
    )
    assert unknown_q.status_code == 422

    # S-8: malformed tenant_id, unknown status, and invalid Idempotency-Key header refuse 422.
    bad_tenant = await http.get(
        "/v1/desktop/team-bridge/crossing/channels?tenant_id=../bad",
        headers=AUTH,
    )
    assert bad_tenant.status_code == 422

    bad_status = await http.get(
        f"/v1/desktop/team-bridge/crossing/channels?tenant_id={TENANT}&status=pending",
        headers=AUTH,
    )
    assert bad_status.status_code == 422

    bad_idem = await http.post(
        "/v1/desktop/team-bridge/crossing/requests",
        headers={**AUTH, "Idempotency-Key": "bad key with spaces"},
        json={
            "tenant_id": TENANT,
            "mode": "new_channel",
            "target_email": "partner@acme.io",
            "proposed_channel_name": "partner-acme",
        },
    )
    assert bad_idem.status_code == 422

    # None of these invalid inputs may reach the hub client!
    assert recorded == []


@pytest.mark.asyncio
async def test_desktop_crossing_decline_supports_empty_body_and_optional_tenant_id(
    crossing_api: Any,
) -> None:
    http, recorded, _override, feed, _state = crossing_api
    sub = feed.subscribe()
    try:
        # 1. Empty body remains 100% valid and sends no upstream JSON body.
        empty_resp = await http.post(
            f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline",
            headers=AUTH,
        )
        assert empty_resp.status_code == 200, empty_resp.text
        assert recorded[-1][0] == "POST"
        assert recorded[-1][1] == f"/v1/messaging/crossing/requests/{REQ_ID}/decline"
        assert recorded[-1][3] is None

        frame = await asyncio.wait_for(sub.queue.get(), timeout=1.0)
        assert frame["type"] == "crossing_request_changed"

        # 2. Empty JSON object also sends no upstream body.
        empty_obj_resp = await http.post(
            f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline",
            headers=AUTH,
            json={},
        )
        assert empty_obj_resp.status_code == 200, empty_obj_resp.text
        assert recorded[-1][3] is None

        # 3. JSON body {"tenant_id": "ten_123"} forwards tenant_id to agent-server.
        body_resp = await http.post(
            f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline",
            headers=AUTH,
            json={"tenant_id": "ten_123"},
        )
        assert body_resp.status_code == 200, body_resp.text
        assert recorded[-1][0] == "POST"
        assert recorded[-1][1] == f"/v1/messaging/crossing/requests/{REQ_ID}/decline"
        assert recorded[-1][3] == {"tenant_id": "ten_123"}

        # 4. Query param ?tenant_id=ten_123 with empty body also forwards tenant_id.
        query_resp = await http.post(
            f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline?tenant_id=ten_123",
            headers=AUTH,
        )
        assert query_resp.status_code == 200, query_resp.text
        assert recorded[-1][3] == {"tenant_id": "ten_123"}

        # 5. Matching body + query tenant_id succeeds.
        same_resp = await http.post(
            f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline?tenant_id=ten_123",
            headers=AUTH,
            json={"tenant_id": "ten_123"},
        )
        assert same_resp.status_code == 200, same_resp.text
        assert recorded[-1][3] == {"tenant_id": "ten_123"}

        # 6. Malformed, unknown, or conflicting parameters refuse 422 before hitting the hub.
        before_bad = len(recorded)
        for bad_call in (
            http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline",
                headers=AUTH,
                json={"tenant_id": "../bad"},
            ),
            http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline",
                headers=AUTH,
                json={"tenant_id": ""},
            ),
            http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline?tenant_id=../bad",
                headers=AUTH,
            ),
            http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline?bogus=1",
                headers=AUTH,
            ),
            http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline",
                headers=AUTH,
                json={"bogus": "1"},
            ),
            http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline?tenant_id=ten_123",
                headers=AUTH,
                json={"tenant_id": "ten_999"},
            ),
            http.post(
                f"/v1/desktop/team-bridge/crossing/requests/{REQ_ID}/decline"
                "?expected_account_id=acc_1",
                headers=AUTH,
                json={"expected_account_id": "acc_2"},
            ),
        ):
            bad_resp = await bad_call
            assert bad_resp.status_code == 422, bad_resp.text
        assert len(recorded) == before_bad
    finally:
        feed.unsubscribe(sub)


@pytest.mark.asyncio
async def test_desktop_crossing_list_requests_preserves_admin_escalation_fields(
    crossing_api: Any,
) -> None:
    http, _recorded, override, _feed, _state = crossing_api
    escalated_row = {
        "id": REQ_ID,
        "direction": "incoming",
        "mode": "new_channel",
        "status": "pending",
        "review_role": "admin_escalation",
        "escalated_tenant_id": "ten_123",
        "escalated_tenant_name": "Acme Corp",
        "escalated_for_recipient_label": "Jamie Rivera",
        "escalated_for_recipient_email": "jamie@acme.io",
        "escalated_orgs": [
            {"tenant_id": "ten_123", "tenant_name": "Acme Corp", "status": "pending"},
            {"tenant_id": "ten_456", "tenant_name": "Beta Labs", "status": "declined"},
        ],
    }
    override["resp"] = httpx.Response(
        200,
        json={
            "msg": "ok",
            "result": {
                "requests": [escalated_row],
                "candidate_tenants": [
                    {"tenant_id": "ten_123", "tenant_name": "Acme Corp", "role": "admin"}
                ],
            },
        },
    )

    resp = await http.get(
        "/v1/desktop/team-bridge/crossing/requests?direction=incoming",
        headers=AUTH,
    )
    assert resp.status_code == 200, resp.text
    result = resp.json()["result"]
    assert len(result["requests"]) == 1
    row = result["requests"][0]
    assert row["review_role"] == "admin_escalation"
    assert row["escalated_tenant_id"] == "ten_123"
    assert row["escalated_tenant_name"] == "Acme Corp"
    assert row["escalated_for_recipient_label"] == "Jamie Rivera"
    assert row["escalated_for_recipient_email"] == "jamie@acme.io"
    assert row["escalated_orgs"] == escalated_row["escalated_orgs"]


@pytest.mark.asyncio
async def test_feature_flag_status_crossing_enabled_and_cross_tenant_avatar(
    crossing_api: Any,
) -> None:
    http, _recorded, _override, _feed, member_state = crossing_api

    assert feature_flags()["team_bridge_crossing"] == 1

    status_resp = await http.get("/v1/desktop/team-bridge/status", headers=AUTH)
    assert status_resp.status_code == 200
    assert status_resp.json()["result"]["crossing_enabled"] is True

    # Cross-tenant active agent notification-avatar renders the agent's picture (no fallback).
    av_resp = await http.get(
        "/v1/desktop/team-bridge/accounts/acc_ext_1/notification-avatar"
        f"?tenant_id={TENANT}&kind=person_agent&theme=dark&size=64&initials=PA"
        f"&expected_account_id=acc_1&v={AVATAR_VER}&avatar_endpoint_id={EXT_ENDPOINT_ID}"
        f"&conversation_id={CONV_ID}",
        headers=AUTH,
    )
    assert av_resp.status_code == 200, av_resp.text
    assert av_resp.headers["content-type"].startswith("image/png")
    assert av_resp.headers.get("x-avatar-fallback") is None

    # M3: removed external agent fails the binding fence and falls back to the glyph.
    member_state["state"] = "removed"
    removed_resp = await http.get(
        "/v1/desktop/team-bridge/accounts/acc_ext_1/notification-avatar"
        f"?tenant_id={TENANT}&kind=person_agent&theme=dark&size=64&initials=PA"
        f"&expected_account_id=acc_1&v={AVATAR_VER}&avatar_endpoint_id={EXT_ENDPOINT_ID}"
        f"&conversation_id={CONV_ID}",
        headers=AUTH,
    )
    assert removed_resp.status_code == 200, removed_resp.text
    assert removed_resp.headers.get("x-avatar-fallback") == "glyph"


def test_desktop_team_bridge_boot_graph_stays_lazy() -> None:
    """``server.app`` includes the router lazily: its closure is never on boot.

    Superseded the eager-import invariant: ``desktop_team_bridge`` is now
    lazy-included and pre-imports its handler closure at module scope (off-loop
    hydration), so the light graph to protect is ``import server.app``.
    """
    code = (
        "import sys; "
        "import local_operator.server.app; "
        "assert 'httpx' not in sys.modules, 'httpx on the boot graph'; "
        "assert 'local_operator.team_bridge.client' not in sys.modules, "
        "'team_bridge.client on the boot graph'; "
        "assert 'local_operator.server.routes.desktop_team_bridge' not in sys.modules, "
        "'the route module is back on the boot graph'"
    )
    env = dict(os.environ)
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
