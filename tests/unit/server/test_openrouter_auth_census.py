"""Desktop Settings -> Providers wire contract for OpenRouter sign-in and multi-login.

Pins the exact `/v1/auth/providers` census and `/v1/auth/status` + per-account
removal wire shapes shared with the `local-operator-ui` Settings and onboarding
surfaces. All requests run over in-process ASGI against a temp `AuthStore`.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.controller import ProviderController
from local_operator.server.routes import auth, desktop_catalogues
from local_operator.server.utils.desktop_auth import DesktopAuth

TOKEN = "openrouter-census-test-token"

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def client_fixture(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("KIMI_API_KEY", raising=False)

    store = AuthStore(tmp_path / "auth.db")
    monkeypatch.setattr(
        DesktopAuth,
        "controller",
        lambda self: ProviderController(store, login_callbacks=None),
    )
    app = FastAPI()
    app.include_router(auth.router)
    app.include_router(desktop_catalogues.router)
    app.state.config_manager = ConfigManager(tmp_path)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, store
    if getattr(app.state, "desktop_auth", None):
        await app.state.desktop_auth.close()
    store.close()


async def test_first_run_census_openrouter_auth_methods_and_kimi_aliases(
    client_fixture,
) -> None:
    client, store = client_fixture
    resp = await client.get("/v1/auth/providers")
    assert resp.status_code == 200, resp.text
    rows = resp.json()["result"]["providers"]

    # Canonical `openrouter` row only: `openrouter-key` is folded into auth_methods.
    or_rows = [r for r in rows if r["id"] == "openrouter"]
    assert len(or_rows) == 1
    assert not any(r["id"] == "openrouter-key" for r in rows)
    or_row = or_rows[0]
    assert or_row["login_kind"] == "browser"
    assert or_row["brand"] == "OpenRouter"
    assert or_row["storage_id"] == "openrouter"
    assert "open router" in or_row["search_aliases"]
    assert or_row["has_credential"] is False

    methods = or_row["auth_methods"]
    by_method_id = {m["method_id"]: m for m in methods}
    assert len(methods) == 2, methods
    assert set(by_method_id) == {"openrouter", "openrouter-key"}
    assert len({m["method_id"] for m in methods}) == len(methods)

    browser = by_method_id["openrouter"]
    assert browser["id"] == "openrouter"
    assert browser["kind"] == "browser"
    assert browser["requires_secret_input"] is False
    assert browser["suggested_model"] is not None
    assert browser["suggested_model"]["id"]
    assert browser["suggested_model"]["name"]

    key_method = by_method_id["openrouter-key"]
    assert key_method["id"] == "openrouter-key"
    assert key_method["kind"] == "api_key"
    assert key_method["requires_secret_input"] is True
    assert key_method["suggested_model"] is not None
    assert key_method["suggested_model"]["id"]
    assert key_method["suggested_model"]["name"]

    # Kimi OAuth coding-plan row carries Kimi Code search terms on the wire too.
    kimi_row = next(r for r in rows if r["id"] == "kimi")
    assert "kimi code" in kimi_row["search_aliases"]
    assert "kimi-code" in kimi_row["search_aliases"]


async def test_multi_account_status_and_individual_removal_over_routes(
    client_fixture,
) -> None:
    client, store = client_fixture
    k1 = "sk-or-v1-" + "1" * 64
    k2 = "sk-or-v1-" + "2" * 64
    k3 = "sk-or-v1-" + "3" * 64
    r1 = store.upsert_credential(
        "openrouter",
        {"type": "oauth", "access": k1, "expires": None, "account_id": "user_alpha"},
    )
    r2 = store.upsert_credential(
        "openrouter",
        {"type": "oauth", "access": k2, "expires": None, "account_id": "user_beta"},
    )
    r3 = store.upsert_credential(
        "openrouter",
        {"type": "api_key", "key": k3, "source": "login"},
    )

    # Settings census still shows ONE canonical row with both methods.
    census = await client.get("/v1/auth/providers")
    or_row = next(r for r in census.json()["result"]["providers"] if r["id"] == "openrouter")
    assert or_row["account_count"] == 3
    assert {m["method_id"] for m in or_row["auth_methods"]} == {
        "openrouter",
        "openrouter-key",
    }
    assert not any(r["id"] == "openrouter-key" for r in census.json()["result"]["providers"])

    # Status lists all three accounts with distinguishable non-secret labels.
    status = await client.get("/v1/auth/status")
    assert status.status_code == 200, status.text
    for secret in (k1, k2, k3):
        assert secret not in status.text
    or_accounts = [a for a in status.json()["result"]["accounts"] if a["provider"] == "openrouter"]
    assert {a["id"] for a in or_accounts} == {r1.id, r2.id, r3.id}
    labels = {a["id"]: a["identity_label"] for a in or_accounts}
    assert labels[r1.id] == "user_alpha"
    assert labels[r2.id] == "user_beta"
    assert len(set(labels.values())) == 3

    # Removing ONE stored account leaves the other OpenRouter logins intact.
    removed = await client.delete(f"/v1/auth/accounts/{r2.id}")
    assert removed.status_code == 200, removed.text
    assert store.get_credential(r2.id) is None
    assert store.get_credential(r1.id) is not None
    assert store.get_credential(r3.id) is not None

    status_after = await client.get("/v1/auth/status")
    remaining_ids = {
        a["id"] for a in status_after.json()["result"]["accounts"] if a["provider"] == "openrouter"
    }
    assert remaining_ids == {r1.id, r3.id}
