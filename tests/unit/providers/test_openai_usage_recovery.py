"""Exercise the real usage controller, credential store and cache; fake only HTTP.

A ChatGPT upgrade can reject an access token long before its local expiry.
The resulting 401 is neither evidence of exhausted quota nor a dead grant.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from local_operator.providers.auth_store import AuthStore
from local_operator.providers.controller import ProviderController
from local_operator.providers.oauth.openai import TOKEN_URL
from local_operator.providers.usage import OPENAI_WHAM_USAGE_URL, usage_health

pytestmark = pytest.mark.asyncio


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    store = AuthStore(tmp_path / "auth.db")
    for account in ("one", "two"):
        store.upsert_credential(
            "openai",
            {
                "access": account,
                "refresh": f"renew-{account}",
                "expires": 10**15,
                "account_id": account,
                "email": f"{account}@example.test",
                "authorized_at": 1,
                "org_name": "pro",
            },
        )
    panel = ProviderController(store)
    try:
        yield panel
    finally:
        panel.close()
        store.close()


def _usage(account: str, *, upgraded: bool = False) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "account_id": account,
            "plan_type": "promax" if upgraded else "pro",
            "rate_limit": {
                "primary_window": {
                    "used_percent": 0 if upgraded else 100,
                    "limit_window_seconds": 604800,
                    "reset_after_seconds": 604800,
                }
            },
        },
    )


def _intercept(monkeypatch, handler):
    # Include the store's separately constructed OAuth client in the same
    # trace. A stray refresh of a healthy sibling must fail this test too.
    client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw))


@pytest.mark.parametrize("manual", [True, False])
async def test_rejected_usage_recovers_the_same_login_and_cache(controller, monkeypatch, manual):
    calls = []
    upgraded = False

    def respond(request):
        if str(request.url) == TOKEN_URL:
            calls.append((request.method, json.loads(request.content)["refresh_token"]))
            return httpx.Response(200, json={"access_token": "new", "refresh_token": "rotated"})
        account = request.headers["ChatGPT-Account-Id"]
        bearer = request.headers["Authorization"]
        calls.append((request.method, account, bearer))
        assert str(request.url) == OPENAI_WHAM_USAGE_URL
        if account == "one" and upgraded and bearer == "Bearer one":
            return httpx.Response(401)
        return _usage(account, upgraded=bearer == "Bearer new")

    _intercept(monkeypatch, respond)
    if manual:
        old = await controller.fetch_usage(["openai"])
        assert [r.limits[0].amount.remaining for r in old] == [0, 0]
        assert len(calls) == 2  # A valid, depleted report is not a reason to renew.
        calls.clear()
    upgraded = True
    one, two = await controller.fetch_usage(["openai"], force_refresh=manual)
    assert calls == [
        ("GET", "one", "Bearer one"),
        ("POST", "renew-one"),
        ("GET", "one", "Bearer new"),
        ("GET", "two", "Bearer two"),
    ]
    assert one.identity == "one@example.test" and one.notes == "plan: promax"
    assert one.limits[0].amount.remaining == 100 and one.consecutive_failures == 0
    assert two.identity == "two@example.test" and two.limits[0].amount.remaining == 0
    assert usage_health(one, "gpt-6.3-astra").state == "healthy"
    assert controller.cached_usage_reports("openai") == [one, two]
    rows = controller.auth_store.list_credentials("openai")
    assert [r.data["refresh"] for r in rows] == ["rotated", "renew-two"]


@pytest.mark.parametrize("failure", [403, 429, 503, "network", "mismatch", "401-again", "revoked"])
async def test_only_bearer_rejection_renews_and_only_a_dead_grant_requires_login(
    controller, monkeypatch, failure
):
    calls = []

    def respond(request):
        calls.append(request.method)
        if request.method == "POST":
            if failure == "revoked":
                return httpx.Response(400, json={"error": "invalid_grant"})
            return httpx.Response(200, json={"access_token": "new"})
        if request.headers["ChatGPT-Account-Id"] == "two":
            return _usage("two")
        if failure == "network":
            raise httpx.ConnectError("offline")
        if failure == "mismatch":
            return _usage("two", upgraded=True)
        return httpx.Response(failure if isinstance(failure, int) else 401)

    _intercept(monkeypatch, respond)
    one, two = await controller.fetch_usage(["openai"], force_refresh=True)
    assert calls == {
        "401-again": ["GET", "POST", "GET", "GET"],
        "revoked": ["GET", "POST", "GET"],
    }.get(failure, ["GET", "GET"])
    assert one.credential_invalid is (failure == "revoked")
    assert not one.limits and not two.credential_invalid and two.consecutive_failures == 0


async def test_concurrent_rejections_share_one_renewal(controller, monkeypatch):
    store = controller.auth_store
    access, _ = await store.list_oauth_accesses("openai")
    posts = []

    async def respond(request):
        posts.append(request.method)
        await asyncio.sleep(0)  # Let the other rejection reach the refresh lock.
        return httpx.Response(200, json={"access_token": "new", "refresh_token": "rotated"})

    _intercept(monkeypatch, respond)
    results = await asyncio.gather(*(store.renew_rejected_openai_access(access) for _ in range(2)))
    assert results == ["new", "new"] and posts == ["POST"]


async def test_logout_during_renewal_prevents_the_usage_replay(controller, monkeypatch):
    calls = []

    async def respond(request):
        calls.append(request.method)
        if request.method == "POST":
            await controller.logout("openai")
            return httpx.Response(200, json={"access_token": "new"})
        if request.headers["ChatGPT-Account-Id"] == "one":
            return _usage("one")
        if request.headers["Authorization"] == "Bearer new":
            return _usage("two", upgraded=True)
        return httpx.Response(401)

    _intercept(monkeypatch, respond)
    _, two = await controller.fetch_usage(["openai"], force_refresh=True)
    assert controller.auth_store.list_credentials("openai") == []
    assert calls == ["GET", "GET", "POST"]
    assert not two.limits


async def test_relogin_during_401_does_not_refresh_the_replacement(controller, monkeypatch):
    store = controller.auth_store
    calls = []

    def respond(request):
        calls.append(request.method)
        if request.headers["ChatGPT-Account-Id"] == "two":
            return _usage("two")
        row = store.list_credentials("openai")[0]
        store.upsert_credential("openai", {**row.data, "access": "replacement", "authorized_at": 2})
        return httpx.Response(401)

    _intercept(monkeypatch, respond)
    one, two = await controller.fetch_usage(["openai"])
    assert calls == ["GET", "GET"]
    assert not one.limits and not one.credential_invalid and two.consecutive_failures == 0
    assert store.list_credentials("openai")[0].data["access"] == "replacement"
