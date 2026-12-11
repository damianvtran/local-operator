"""The desktop census and key-save route for the pay-as-you-go ``meta`` provider.

The desktop app renders its provider list from ``GET /v1/auth/providers`` (the
renderer's ``provider-catalog.ts`` reads the server-owned ``brand`` first), so a
new paste-a-key provider needs no desktop change -- provided the census row is
right and the key-save route keeps the two Meta products apart. Both are pinned
here against the real FastAPI app; no request leaves the process (the only key
saved is a subscription key, refused before any network check).
"""

from __future__ import annotations

import json

import httpx
import pytest

from local_operator.providers import key_check
from tests.unit.server.test_desktop_controls import desktop as _desktop_fixture

# Captured at import, before ``conftest._no_live_api_key_check`` stubs the route's
# check for every server test: the refusal under test lives INSIDE the real
# check, so the stub would hide exactly the behaviour this file pins.
_REAL_CHECK = key_check.check_api_key

desktop = _desktop_fixture
SUBSCRIPTION_KEY = "LLM|1234|fixture_subscription_key"


@pytest.mark.asyncio
async def test_census_lists_meta_as_its_own_paste_key_provider(desktop):
    client, _app = desktop
    reply = await client.get("/v1/auth/providers")
    assert reply.status_code == 200
    rows = {row["id"]: row for row in reply.json()["result"]["providers"]}
    meta, muse = rows["meta"], rows["meta-muse"]
    assert meta["brand"] == "Meta Model API" != muse["brand"]
    assert meta["storage_id"] == "meta" and muse["storage_id"] == "meta-muse"
    assert meta["accepts_api_key"] and meta["paste_required"]
    assert meta["credential_name"] == "META_API_KEY"
    # The subscription route still reads no ambient key at all.
    assert muse["credential_name"] is None
    assert not set(meta["search_aliases"]) & set(muse["search_aliases"])
    assert meta["suggested_model"]["id"] == "muse-spark-1.3"


@pytest.mark.asyncio
async def test_key_save_refuses_a_subscription_key_on_meta_and_stores_nothing(desktop, monkeypatch):
    client, app = desktop

    def offline(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("a subscription key must be refused before any request")

    async def real_check_without_network(provider_id, key, **_kwargs):
        async with httpx.AsyncClient(transport=httpx.MockTransport(offline)) as http:
            return await _REAL_CHECK(provider_id, key, client=http)

    monkeypatch.setattr(key_check, "check_api_key", real_check_without_network)
    refused = await client.put("/v1/auth/providers/meta/key", json={"value": SUBSCRIPTION_KEY})
    assert refused.status_code == 422
    assert "/login meta-muse" in json.dumps(refused.json())
    assert SUBSCRIPTION_KEY not in json.dumps(refused.json())
    store = app.state.desktop_auth.store
    assert store.list_credentials("meta") == []
    assert store.list_credentials("meta-muse") == []
