"""Desktop ``vault_items`` send/schedule forwarding and metadata-only Vault proxy routes (S-10).

Verifies:
- ``POST /v1/desktop/team-bridge/conversations/{id}/messages``,
  ``POST /v1/desktop/team-bridge/scheduled``, and
  ``PATCH /v1/desktop/team-bridge/scheduled/{id}`` forward validated ``vault_items``,
  allow empty ``body`` when ``vault_items`` is non-empty, omit ``vault_items`` when
  absent, and reject malformed ``vault_items``;
- The three desktop metadata-only Vault proxy routes:
  - ``GET /v1/desktop/vault/items/{vault_id}/{item_id}/status``
  - ``GET /v1/desktop/vault/vaults?tenant_id=...``
  - ``GET /v1/desktop/vault/vaults/{vault_id}/items``
- ``require_desktop`` authentication enforcement (401/403 without desktop bearer),
- Strict regex validation rejecting path traversal, malformed ids, uppercase hex,
  stray/duplicate query parameters, and out-of-range limits BEFORE touching ``VaultClient``,
- Upstream ``APIError`` status/code forwarding without leaking bearer tokens,
- Route-table invariant: NO desktop Vault route exposes ``reveal`` or item writes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from httpx import ASGITransport, AsyncClient

from local_operator.clients._http import APIError
from local_operator.config import ConfigManager
from local_operator.server.dependencies import get_config_manager
from local_operator.server.routes import desktop_team_bridge as routes

TOKEN = "desktop-secret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
CID = "bcv_" + "b" * 32
SCH_ID = "bsch_" + "1" * 32
VLT = "vlt_" + "a" * 24
VIT = "vit_" + "1" * 24
TENANT_UUID = "00000000-0000-4000-8000-00000000000a"


class FakeVaultClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.error: Exception | None = None

    def status(self, tenant_id: str) -> dict[str, Any]:
        self.calls.append(("status", {"tenant_id": tenant_id}))
        if self.error is not None:
            raise self.error
        return {
            "api_version": "radient-vault-api-v1",
            "delegations_available": True,
            "organizations": [
                {
                    "tenant_id": tenant_id,
                    "eligible": True,
                    "tenant_state": "enabled",
                    "role": "admin",
                }
            ],
        }

    def item_status(self, *, vault_id: str, item_id: str) -> dict[str, Any]:
        self.calls.append(("item_status", {"vault_id": vault_id, "item_id": item_id}))
        if self.error is not None:
            raise self.error
        return {
            "vault_id": vault_id,
            "item_id": item_id,
            "name": "Deploy Token",
            "kind": "login",
            "state": "active",
            "expires_at": "2026-12-01T12:00:00Z",
        }

    def list_vaults(
        self, *, tenant_id: str, cursor: str | None = None, limit: int | None = None
    ) -> dict[str, Any]:
        self.calls.append(
            ("list_vaults", {"tenant_id": tenant_id, "cursor": cursor, "limit": limit})
        )
        if self.error is not None:
            raise self.error
        return {"vaults": [{"id": VLT, "name": "Ops"}], "next_cursor": None}

    def list_items(
        self, *, vault_id: str, cursor: str | None = None, limit: int | None = None
    ) -> dict[str, Any]:
        self.calls.append(("list_items", {"vault_id": vault_id, "cursor": cursor, "limit": limit}))
        if self.error is not None:
            raise self.error
        return {
            "items": [{"id": VIT, "name": "Deploy Token", "kind": "login"}],
            "next_cursor": None,
        }

    def freeze_card(self, *, vault_id: str, item_id: str) -> dict[str, Any]:
        self.calls.append(("freeze_card", {"vault_id": vault_id, "item_id": item_id}))
        if self.error is not None:
            raise self.error
        return {
            "card_status": "frozen",
            "frozen_at": "2026-12-09T01:00:00Z",
            "stripe_issuing_card_id": "ic_1QsecretStripeId12345",
            "stripe_connect_account_id": "acct_1QsecretConnect123",
            "payment_card": {
                "brand": "visa",
                "last4": "4242",
                "exp_month": 12,
                "exp_year": 2028,
                "currency": "usd",
                "card_status": "frozen",
                "single_use": False,
                "spending_limit_minor": 50000,
                "spending_interval": "monthly",
                "spending_remaining_minor": 34200,
                "allowed_sites_label": "vercel.com",
                "card_id": "ic_nested_must_strip",
                "number": "4111111111114242",
                "cvc": "999",
            },
        }


class FakeConversationClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def conversation_send(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("conversation_send", {"conversation_id": conversation_id, **kwargs}))
        return {"id": "bcmsg_1", "seq": 1}

    async def scheduled_create(
        self, body: dict[str, Any], *, expected_account_id: str | None = None
    ) -> dict[str, Any]:
        self.calls.append(
            ("scheduled_create", {"body": body, "expected_account_id": expected_account_id})
        )
        return {"id": "bsch_1", "status": "scheduled"}

    async def scheduled_update(
        self, scheduled_id: str, *, tenant_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "scheduled_update",
                {"scheduled_id": scheduled_id, "tenant_id": tenant_id, "body": body},
            )
        )
        return {"id": scheduled_id, "status": "scheduled"}


@pytest.fixture
def desktop_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = ConfigManager(config_dir=tmp_path)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_config_manager] = lambda: cfg
    vault_client = FakeVaultClient()
    conv_client = FakeConversationClient()
    monkeypatch.setattr(routes, "_desktop_vault_client", lambda _cm: vault_client)
    monkeypatch.setattr(routes, "_conversation_client", lambda _cm: conv_client)
    # Enable managed desktop bearer via the real env channel read by require_desktop.
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    return app, vault_client, conv_client


@pytest.mark.asyncio
async def test_desktop_vault_proxy_happy_paths(desktop_app) -> None:
    app, vault_client, _conv = desktop_app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        r_org_status = await http.get(
            "/v1/desktop/vault/status",
            params={"tenant_id": TENANT_UUID},
            headers=AUTH,
        )
        assert r_org_status.status_code == 200, r_org_status.text
        assert r_org_status.json()["result"]["organizations"][0]["eligible"] is True

        r_status = await http.get(f"/v1/desktop/vault/items/{VLT}/{VIT}/status", headers=AUTH)
        assert r_status.status_code == 200, r_status.text
        assert r_status.json()["result"]["state"] == "active"

        r_vaults = await http.get(
            "/v1/desktop/vault/vaults",
            params={"tenant_id": TENANT_UUID, "cursor": "cur_1", "limit": "25"},
            headers=AUTH,
        )
        assert r_vaults.status_code == 200, r_vaults.text
        assert r_vaults.json()["result"]["vaults"][0]["id"] == VLT

        r_items = await http.get(
            f"/v1/desktop/vault/vaults/{VLT}/items",
            params={"cursor": "cur_2", "limit": "10"},
            headers=AUTH,
        )
        assert r_items.status_code == 200, r_items.text
        assert r_items.json()["result"]["items"][0]["id"] == VIT

    assert vault_client.calls == [
        ("status", {"tenant_id": TENANT_UUID}),
        ("item_status", {"vault_id": VLT, "item_id": VIT}),
        ("list_vaults", {"tenant_id": TENANT_UUID, "cursor": "cur_1", "limit": 25}),
        ("list_items", {"vault_id": VLT, "cursor": "cur_2", "limit": 10}),
    ]


@pytest.mark.asyncio
async def test_vault_onboarding_rejects_ambiguous_query_before_reading(
    desktop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unexpected_read(*args: Any) -> None:
        pytest.fail("Invalid query or desktop bearer reached the discovery reader")

    monkeypatch.setattr(routes.vault_onboarding, "read_onboarding", unexpected_read)
    app, vault_client, _conv = desktop_app
    path = "/v1/desktop/vault/onboarding"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        for headers in ({}, {"Authorization": "Bearer wrong-desktop-proof"}):
            denied = await http.get(path, params={"expected_account_id": "acc_1"}, headers=headers)
            assert denied.status_code in (401, 403), denied.text
        for query in (
            "",
            "expected_account_id=",
            "expected_account_id=acc%2F1",
            "expected_account_id=acc_1&expected_account_id=acc_2",
            "expected_account_id=acc_1&expected_account_id=acc_1",
            "expected_account_id=acc_1&tenant_id=bad",
            "expected_account_id=acc_1&tenant_id=",
            f"expected_account_id=acc_1&tenant_id={TENANT_UUID}&tenant_id={TENANT_UUID}",
            "expected_account_id=acc_1&unknown=true",
        ):
            response = await http.get(f"{path}?{query}", headers=AUTH)
            assert response.status_code == 422, (query, response.text)
            assert response.headers["Cache-Control"] == "no-store"
    assert vault_client.calls == []


@pytest.mark.asyncio
async def test_desktop_vault_proxy_enforces_require_desktop_auth(desktop_app) -> None:
    app, vault_client, _conv = desktop_app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        for path in (
            f"/v1/desktop/vault/status?tenant_id={TENANT_UUID}",
            f"/v1/desktop/vault/items/{VLT}/{VIT}/status",
            f"/v1/desktop/vault/vaults?tenant_id={TENANT_UUID}",
            f"/v1/desktop/vault/vaults/{VLT}/items",
        ):
            missing = await http.get(path)
            wrong = await http.get(path, headers={"Authorization": "Bearer wrong-token"})
            assert missing.status_code in (401, 403), (path, missing.status_code)
            assert wrong.status_code in (401, 403), (path, wrong.status_code)
    assert vault_client.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        # Wrong prefix / uppercase hex / bad length / traversal / stray query params
        "/v1/desktop/vault/status",
        "/v1/desktop/vault/status?tenant_id=not-a-uuid",
        f"/v1/desktop/vault/status?tenant_id={TENANT_UUID}&extra=1",
        f"/v1/desktop/vault/status?tenant_id={TENANT_UUID}&tenant_id={TENANT_UUID}",
        f"/v1/desktop/vault/items/vlt_{'A' * 24}/{VIT}/status",
        f"/v1/desktop/vault/items/{VLT}/vit_short/status",
        f"/v1/desktop/vault/items/..%2fvlt_{'a' * 24}/{VIT}/status",
        f"/v1/desktop/vault/items/{VLT}/{VIT}/status?extra=1",
        "/v1/desktop/vault/vaults",
        "/v1/desktop/vault/vaults?tenant_id=not-a-uuid",
        f"/v1/desktop/vault/vaults?tenant_id={TENANT_UUID}&limit=101",
        f"/v1/desktop/vault/vaults?tenant_id={TENANT_UUID}&extra=1",
        f"/v1/desktop/vault/vaults/vlt_{'A' * 24}/items",
        f"/v1/desktop/vault/vaults/{VLT}/items?limit=0",
        f"/v1/desktop/vault/vaults/{VLT}/items?unknown=1",
    ],
)
async def test_desktop_vault_proxy_rejects_traversal_and_malformed_inputs(
    desktop_app, path: str
) -> None:
    app, vault_client, _conv = desktop_app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        res = await http.get(path, headers=AUTH)
        assert res.status_code in (400, 404), (path, res.status_code, res.text)
    assert vault_client.calls == []


@pytest.mark.asyncio
async def test_desktop_vault_proxy_forwards_upstream_api_error_cleanly(desktop_app) -> None:
    app, vault_client, _conv = desktop_app
    vault_client.error = APIError(
        "Vaults are disabled for conversations",
        status_code=403,
        code="conversation_vaults_disabled",
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        res = await http.get(f"/v1/desktop/vault/items/{VLT}/{VIT}/status", headers=AUTH)
        assert res.status_code == 403
        assert res.json()["detail"]["code"] == "conversation_vaults_disabled"


@pytest.mark.asyncio
async def test_desktop_vault_proxy_signed_out_returns_401(
    desktop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.vault_agent import resolve as vault_resolve

    app, _vault_client, _conv = desktop_app
    monkeypatch.undo()
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setattr(vault_resolve, "default_client_factory", lambda _root: None)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        res = await http.get(f"/v1/desktop/vault/items/{VLT}/{VIT}/status", headers=AUTH)
        assert res.status_code == 401
        assert res.json()["detail"]["code"] == "signin_required"


def test_desktop_vault_proxy_never_exposes_reveal_or_write_routes() -> None:
    vault_routes = [
        route
        for route in routes.router.routes
        if isinstance(route, APIRoute) and route.path.startswith("/v1/desktop/vault/")
    ]
    methods_by_path = {route.path: route.methods for route in vault_routes}
    assert methods_by_path == {
        "/v1/desktop/vault/status": {"GET"},
        "/v1/desktop/vault/onboarding": {"GET"},
        "/v1/desktop/vault/items/{vault_id}/{item_id}/status": {"GET"},
        "/v1/desktop/vault/items/{vault_id}/{item_id}/freeze-card": {"POST"},
        "/v1/desktop/vault/vaults": {"GET"},
        "/v1/desktop/vault/vaults/{vault_id}/items": {"GET"},
    }
    for route in vault_routes:
        assert "reveal" not in route.path
        assert "unfreeze" not in route.path
        assert "cancel" not in route.path
        assert "ephemeral" not in route.path


@pytest.mark.asyncio
async def test_desktop_send_and_scheduled_routes_forward_vault_items(desktop_app) -> None:
    app, _vault, conv_client = desktop_app
    pills = [{"vault_id": VLT, "item_id": VIT}]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        # 1. Immediate send with empty body + vault_items succeeds and forwards vault_items.
        r1 = await http.post(
            f"/v1/desktop/team-bridge/conversations/{CID}/messages",
            headers=AUTH,
            json={"client_ref": "ref-1", "body": "", "vault_items": pills},
        )
        assert r1.status_code == 200, r1.text
        assert conv_client.calls[-1][1]["vault_items"] == pills

        # 2. Immediate send without vault_items omits vault_items.
        r2 = await http.post(
            f"/v1/desktop/team-bridge/conversations/{CID}/messages",
            headers=AUTH,
            json={"client_ref": "ref-2", "body": "hello"},
        )
        assert r2.status_code == 200, r2.text
        assert "vault_items" not in conv_client.calls[-1][1]

        # 3. Malformed vault_items is rejected before reaching client.
        r3 = await http.post(
            f"/v1/desktop/team-bridge/conversations/{CID}/messages",
            headers=AUTH,
            json={
                "client_ref": "ref-3",
                "body": "",
                "vault_items": [{"vault_id": "bad", "item_id": VIT}],
            },
        )
        assert r3.status_code == 422

        # 4. Scheduled create with empty body + vault_items succeeds.
        r4 = await http.post(
            "/v1/desktop/team-bridge/scheduled",
            headers=AUTH,
            json={
                "tenant_id": TENANT_UUID,
                "conversation_id": CID,
                "client_ref": "ref-4",
                "body": "",
                "send_at": "2026-12-01T15:00:00Z",
                "vault_items": pills,
            },
        )
        assert r4.status_code == 200, r4.text
        assert conv_client.calls[-1][1]["body"]["vault_items"] == pills
        assert conv_client.calls[-1][1]["expected_account_id"] is None

        # 5. Scheduled update can update vault_items cleanly.
        r5 = await http.patch(
            f"/v1/desktop/team-bridge/scheduled/{SCH_ID}?tenant_id={TENANT_UUID}",
            headers=AUTH,
            json={"vault_items": pills},
        )
        assert r5.status_code == 200, r5.text
        assert conv_client.calls[-1][1]["body"]["vault_items"] == pills


@pytest.mark.asyncio
async def test_desktop_vault_proxy_all_four_routes_work_on_real_async_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BLOCKER-1 regression: do NOT mock ``_desktop_vault_client`` or
    ``default_client_factory``. All 4 routes must run ``person_client``
    (which uses ``asyncio.run`` internally) off FastAPI's running event loop
    without raising ``RuntimeError: asyncio.run() cannot be called from a
    running event loop``."""

    from types import SimpleNamespace

    from local_operator.hub_org import eligibility as hub_elig

    cfg = ConfigManager(config_dir=tmp_path)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_config_manager] = lambda: cfg
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)

    paths = (
        f"/v1/desktop/vault/status?tenant_id={TENANT_UUID}",
        f"/v1/desktop/vault/items/{VLT}/{VIT}/status",
        f"/v1/desktop/vault/vaults?tenant_id={TENANT_UUID}",
        f"/v1/desktop/vault/vaults/{VLT}/items",
    )

    # Case A: empty isolated config dir (unauthenticated) -> real person_client
    # runs on worker thread via asyncio.to_thread and returns 401, never 500.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        for path in paths:
            res = await http.get(path, headers=AUTH)
            assert res.status_code == 401, (path, res.status_code, res.text)
            assert res.json()["detail"]["code"] == "signin_required"

    # Case B: signed-in person via stubbed OAuth + stubbed requests.request ->
    # real _desktop_vault_client -> default_client_factory -> person_client ->
    # VaultClient.for_person runs cleanly on a live async loop and returns 200!
    class _StubResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self.status_code = 200
            self._body = body
            self.content = b"{}"

        def json(self) -> dict[str, Any]:
            return self._body

    recorded_urls: list[str] = []

    def _stub_request(method: str, url: str, **kwargs: Any) -> _StubResp:
        recorded_urls.append(f"{method} {url}")
        if url.endswith("/vaults/status"):
            return _StubResp({"organizations": [{"tenant_id": TENANT_UUID, "eligible": True}]})
        if url.endswith(f"/vaults/{VLT}/items/{VIT}/status"):
            return _StubResp({"vault_id": VLT, "item_id": VIT, "state": "active"})
        if url.endswith("/vaults"):
            return _StubResp({"vaults": [{"id": VLT, "name": "Ops"}], "next_cursor": None})
        if url.endswith(f"/vaults/{VLT}/items"):
            return _StubResp({"items": [{"id": VIT, "name": "Deploy"}], "next_cursor": None})
        if method == "POST" and url.endswith(f"/vaults/{VLT}/cards/{VIT}/freeze"):
            return _StubResp({"card_status": "frozen"})
        raise AssertionError(f"unexpected upstream request {method} {url}")

    async def _fake_resolve_oauth(_store: Any, _base: str, **_kw: Any) -> Any:
        return SimpleNamespace(access_token="person-oauth-token", account_id="acc_1")

    monkeypatch.setattr(
        hub_elig, "_configured_base_url", lambda _root: "https://api.example.test/v1"
    )
    monkeypatch.setattr(
        "local_operator.providers.radient_credentials.resolve_radient_oauth_access",
        _fake_resolve_oauth,
    )
    monkeypatch.setattr("requests.request", _stub_request)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        for path in paths:
            res = await http.get(path, headers=AUTH)
            assert res.status_code == 200, (path, res.status_code, res.text)
        freeze_res = await http.post(
            f"/v1/desktop/vault/items/{VLT}/{VIT}/freeze-card", headers=AUTH
        )
        assert freeze_res.status_code == 200, freeze_res.text
        assert freeze_res.json()["result"]["card_status"] == "frozen"
    assert len(recorded_urls) == 5


@pytest.mark.asyncio
async def test_desktop_vault_proxy_tolerates_null_or_omitted_name_on_agent_shared_items(
    desktop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agent Delegate v2.1: agent-shared items classify name as secret and return name: null."""

    app, vault_client, _conv = desktop_app
    vit2 = "vit_" + "2" * 24

    monkeypatch.setattr(
        vault_client,
        "item_status",
        lambda *, vault_id, item_id: {
            "vault_id": vault_id,
            "item_id": item_id,
            "name": None,
            "kind": "api_key",
            "origin": "agent",
            "state": "active",
            "expires_at": "2026-12-07T00:00:00Z",
            "value": "must-be-stripped-if-ever-present",
        },
    )
    monkeypatch.setattr(
        vault_client,
        "list_items",
        lambda *, vault_id, cursor=None, limit=None: {
            "items": [
                {"id": VIT, "name": None, "kind": "api_key", "origin": "agent"},
                {"id": vit2, "kind": "login", "origin": "agent", "sealed": "strip-me"},
                {"id": "vit_" + "3" * 24, "name": "   ", "kind": "token"},
                {"id": "vit_" + "4" * 24, "name": "Human Named", "kind": "login"},
            ],
            "next_cursor": None,
        },
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        r_status = await http.get(f"/v1/desktop/vault/items/{VLT}/{VIT}/status", headers=AUTH)
        assert r_status.status_code == 200, r_status.text
        status_res = r_status.json()["result"]
        assert status_res["name"] is None
        assert status_res["origin"] == "agent"
        assert status_res["kind"] == "api_key"
        assert "value" not in status_res

        r_list = await http.get(f"/v1/desktop/vault/vaults/{VLT}/items", headers=AUTH)
        assert r_list.status_code == 200, r_list.text
        items = r_list.json()["result"]["items"]
        assert items[0]["name"] is None
        assert items[0]["origin"] == "agent"
        assert items[1]["name"] is None
        assert "sealed" not in items[1]
        assert items[2]["name"] is None
        assert items[3]["name"] == "Human Named"


@pytest.mark.asyncio
async def test_desktop_vault_payment_card_closed_11_field_allowlist_and_stripping(
    desktop_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RFC v2 §3.2.6 (R-7): strictly project the closed 11-field payment_card allowlist
    and strip all Stripe IDs, PAN/CVC, and billing PII on both status and list_items."""

    app, vault_client, _conv = desktop_app
    expected_11_keys = {
        "brand",
        "last4",
        "exp_month",
        "exp_year",
        "currency",
        "card_status",
        "single_use",
        "spending_limit_minor",
        "spending_interval",
        "spending_remaining_minor",
        "allowed_sites_label",
    }

    raw_card = {
        "brand": "visa",
        "last4": "4242",
        "exp_month": 12,
        "exp_year": 2028,
        "currency": "USD",
        "card_status": "active",
        "single_use": False,
        "spending_limit_minor": 50000,
        "spending_interval": "monthly",
        "spending_remaining_minor": 34200,
        "allowed_sites_label": "vercel.com, aws.amazon.com",
        # Must ALL be stripped:
        "stripe_issuing_card_id": "ic_1Qsecret12345678",
        "card_id": "ic_1Qsecret12345678",
        "stripe_connect_account_id": "acct_1Qsecret12345678",
        "stripe_account_id": "acct_1Qsecret12345678",
        "stripe_cardholder_id": "ich_1Qsecret12345678",
        "number": "4111111111114242",
        "cvc": "123",
        "billing_address": {"line1": "123 Secret St"},
        "cardholder_name": "Jane Doe",
        "ephemeral_key_secret": "ek_live_secret",
    }

    monkeypatch.setattr(
        vault_client,
        "item_status",
        lambda *, vault_id, item_id: {
            "state": "available",
            "name": "Cloud Infra Card",
            "kind": "payment_card",
            "scope": "manual",
            "expires_at": None,
            "stripe_issuing_card_id": "ic_outer_must_strip",
            "card_id": "ic_outer_card_id_must_strip",
            "stripe_account_id": "acct_outer_must_strip",
            "stripe_custom_key": "stripe_prefix_must_strip",
            "billing_address": {"line1": "123 Outer Secret St"},
            "cardholder_name": "Outer Cardholder",
            "payment_card": dict(raw_card),
        },
    )
    monkeypatch.setattr(
        vault_client,
        "list_items",
        lambda *, vault_id, cursor=None, limit=None: {
            "items": [
                {
                    "id": VIT,
                    "vault_id": vault_id,
                    "name": "Single-use Checkout",
                    "kind": "payment_card",
                    "availability": "available",
                    "payment_card": {
                        **raw_card,
                        "single_use": True,
                        "spending_interval": "all_time",
                        "spending_remaining_minor": 4900,
                    },
                },
                {
                    "id": "vit_" + "2" * 24,
                    "vault_id": vault_id,
                    "name": "Per-Tx Card",
                    "kind": "payment_card",
                    "availability": "available",
                    "payment_card": {
                        **raw_card,
                        "single_use": False,
                        "spending_interval": "per_authorization",
                        "spending_remaining_minor": 1000,
                    },
                },
                {
                    "id": "vit_" + "3" * 24,
                    "vault_id": vault_id,
                    "name": "Regular Login",
                    "kind": "login",
                    "availability": "available",
                    "payment_card": dict(raw_card),  # stripped because kind != payment_card
                },
            ],
            "next_cursor": None,
        },
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        r_status = await http.get(f"/v1/desktop/vault/items/{VLT}/{VIT}/status", headers=AUTH)
        assert r_status.status_code == 200, r_status.text
        res = r_status.json()["result"]
        for forbidden_outer in (
            "stripe_issuing_card_id",
            "card_id",
            "stripe_account_id",
            "stripe_custom_key",
            "billing_address",
            "cardholder_name",
        ):
            assert forbidden_outer not in res, forbidden_outer
        card = res["payment_card"]
        assert set(card.keys()) == expected_11_keys
        assert card == {
            "brand": "visa",
            "last4": "4242",
            "exp_month": 12,
            "exp_year": 2028,
            "currency": "usd",
            "card_status": "active",
            "single_use": False,
            "spending_limit_minor": 50000,
            "spending_interval": "monthly",
            "spending_remaining_minor": 34200,
            "allowed_sites_label": "vercel.com, aws.amazon.com",
        }

        r_list = await http.get(f"/v1/desktop/vault/vaults/{VLT}/items", headers=AUTH)
        assert r_list.status_code == 200, r_list.text
        items = r_list.json()["result"]["items"]
        # single_use omits spending_remaining_minor (RFC v2 §3.2.6)
        assert "spending_remaining_minor" not in items[0]["payment_card"]
        assert "stripe_issuing_card_id" not in items[0]["payment_card"]
        # per_authorization omits spending_remaining_minor (RFC v2 §3.2.6)
        assert "spending_remaining_minor" not in items[1]["payment_card"]
        # non-payment_card items never carry payment_card
        assert "payment_card" not in items[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["no_access", "not_found", "frozen", "vault_frozen", "paused"])
async def test_desktop_vault_omits_payment_card_on_non_disclosing_states(
    desktop_app, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """RFC v2 §3.2.6: payment_card is omitted completely on no_access/not_found/vault_frozen."""

    app, vault_client, _conv = desktop_app
    monkeypatch.setattr(
        vault_client,
        "item_status",
        lambda *, vault_id, item_id: {
            "state": state,
            "kind": "payment_card",
            "payment_card": {
                "brand": "visa",
                "last4": "4242",
                "exp_month": 12,
                "exp_year": 2028,
                "currency": "usd",
                "card_status": "active",
                "single_use": False,
            },
        },
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        res = await http.get(f"/v1/desktop/vault/items/{VLT}/{VIT}/status", headers=AUTH)
        assert res.status_code == 200, res.text
        assert "payment_card" not in res.json()["result"]


@pytest.mark.asyncio
async def test_desktop_vault_freeze_card_route_happy_auth_validation_and_error(
    desktop_app,
) -> None:
    """RFC v2 §3.5: POST /v1/desktop/vault/items/{v}/{i}/freeze-card enforces auth,
    strict ID regexes, strips Stripe IDs/PAN/CVC, and forwards upstream errors."""

    app, vault_client, _conv = desktop_app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        # 1. Auth required
        unauth = await http.post(f"/v1/desktop/vault/items/{VLT}/{VIT}/freeze-card")
        assert unauth.status_code in (401, 403)
        wrong = await http.post(
            f"/v1/desktop/vault/items/{VLT}/{VIT}/freeze-card",
            headers={"Authorization": "Bearer wrong"},
        )
        assert wrong.status_code in (401, 403)

        # 2. Malformed IDs and stray query params refused before calling VaultClient
        for bad_path in (
            f"/v1/desktop/vault/items/vlt_{'A' * 24}/{VIT}/freeze-card",
            f"/v1/desktop/vault/items/{VLT}/vit_short/freeze-card",
            f"/v1/desktop/vault/items/{VLT}/{VIT}/freeze-card?extra=1",
        ):
            bad = await http.post(bad_path, headers=AUTH)
            assert bad.status_code in (400, 404), (bad_path, bad.status_code)
        assert vault_client.calls == []

        # 3. Happy path strips Stripe IDs and PAN/CVC from top-level and nested payment_card
        ok = await http.post(f"/v1/desktop/vault/items/{VLT}/{VIT}/freeze-card", headers=AUTH)
        assert ok.status_code == 200, ok.text
        body = ok.json()["result"]
        assert body["card_status"] == "frozen"
        assert body["frozen_at"] == "2026-12-09T01:00:00Z"
        assert "stripe_issuing_card_id" not in body
        assert "stripe_connect_account_id" not in body
        assert body["payment_card"]["card_status"] == "frozen"
        assert body["payment_card"]["last4"] == "4242"
        assert "card_id" not in body["payment_card"]
        assert "number" not in body["payment_card"]
        assert "cvc" not in body["payment_card"]
        assert vault_client.calls == [("freeze_card", {"vault_id": VLT, "item_id": VIT})]

        # 4. Upstream error forwards cleanly
        vault_client.error = APIError(
            "Card is permanently canceled",
            status_code=409,
            code="card_canceled",
        )
        err = await http.post(f"/v1/desktop/vault/items/{VLT}/{VIT}/freeze-card", headers=AUTH)
        assert err.status_code == 409
        assert err.json()["detail"]["code"] == "card_canceled"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "availability", ["no_access", "not_found", "frozen", "vault_frozen", "paused"]
)
async def test_desktop_vault_list_items_omits_payment_card_on_non_disclosing_availability(
    desktop_app, monkeypatch: pytest.MonkeyPatch, availability: str
) -> None:
    """MAJOR-3: list_items rows report state via `availability`; non-disclosing
    availability values MUST strip `payment_card` and top-level Stripe/PII keys."""

    app, vault_client, _conv = desktop_app
    monkeypatch.setattr(
        vault_client,
        "list_items",
        lambda *, vault_id, cursor=None, limit=None: {
            "items": [
                {
                    "id": VIT,
                    "vault_id": vault_id,
                    "name": "Hidden Card",
                    "kind": "payment_card",
                    "availability": availability,
                    "card_id": "ic_strip_from_list",
                    "stripe_account_id": "acct_strip_from_list",
                    "billing_address": {"line1": "Secret"},
                    "cardholder_name": "Jane",
                    "payment_card": {
                        "brand": "visa",
                        "last4": "4242",
                        "exp_month": 12,
                        "exp_year": 2028,
                        "currency": "usd",
                        "card_status": "active",
                        "single_use": False,
                    },
                }
            ],
            "next_cursor": None,
        },
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        res = await http.get(f"/v1/desktop/vault/vaults/{VLT}/items", headers=AUTH)
        assert res.status_code == 200, res.text
        item = res.json()["result"]["items"][0]
        assert "payment_card" not in item
        for forbidden in ("card_id", "stripe_account_id", "billing_address", "cardholder_name"):
            assert forbidden not in item


def test_normalize_payment_card_metadata_returns_none_when_all_retained_values_are_null() -> None:
    """MINOR-2: all-null optional allowlisted fields normalize to None rather than truthy dict."""

    assert routes._normalize_payment_card_metadata({"allowed_sites_label": None}) is None
    assert (
        routes._normalize_payment_card_metadata(
            {
                "spending_limit_minor": None,
                "spending_interval": None,
                "spending_remaining_minor": None,
                "allowed_sites_label": "   ",
            }
        )
        is None
    )
    normalized = routes._normalize_vault_item_metadata(
        {
            "state": "available",
            "kind": "payment_card",
            "name": "Partial Card",
            "payment_card": {"allowed_sites_label": None},
        }
    )
    assert "payment_card" not in normalized
