"""Unit tests for the owner-device refresh_custody consumer (S3).

Covers: the bearer/handback/list client contract; the metadata-only custody
registry; single-refresher bearer resolution + in-memory cache; handback
atomic local rewrite (MCP auth.db row, GitHub App secret) with the
no-material/still-active refusals; expired-while-offline reconcile; publisher
custody recording and the re-publish-without-custody guard; and the
CustodyBearerAuth seam.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.remote_compute.cloud_client import CLOUD_BASE_PATH, CloudComputeClient
from local_operator.remote_compute.credential_lease_custody import (
    CUSTODY_REGISTRY_NAME,
    CustodyHandbackError,
    CustodyNotActive,
    apply_handback_material,
    clear_custody_bearer_cache,
    custody_active_for_key,
    custody_entry_for_key,
    custody_registry_path,
    extract_handback_material,
    handback_custody_lease,
    reconcile_custody_leases,
    record_custody_lease,
    resolve_custody_bearer,
)
from local_operator.remote_compute.credential_lease_publish import (
    KIND_BEARER,
    KIND_REFRESH_CUSTODY,
    LeaseCandidate,
    sync_credential_leases,
)
from local_operator.remote_compute.errors import InvalidRequest


def _client(handler) -> CloudComputeClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    c = CloudComputeClient(client=http_client, base_url="https://api.radienthq.com")

    async def headers():
        return {"Authorization": "Bearer access-token", "Accept": "application/json"}

    c._headers = headers  # type: ignore[method-assign]
    return c


class FakeLeaseClient:
    """Async stub mirroring the CloudComputeClient lease methods."""

    def __init__(self, *, bearer=None, handback=None, leases=None):
        self.bearer_payload = bearer or {}
        self.handback_payload = handback or {}
        self.leases_payload = leases or {"leases": []}
        self.bearer_calls: list[str] = []
        self.handback_calls: list[str] = []
        self.list_calls: list[bool] = []

    async def credential_lease_bearer(self, lease_id: str) -> dict[str, Any]:
        self.bearer_calls.append(lease_id)
        return dict(self.bearer_payload)

    async def handback_credential_lease(self, lease_id: str) -> dict[str, Any]:
        self.handback_calls.append(lease_id)
        return dict(self.handback_payload)

    async def list_credential_leases(self, *, include_returned_custody: bool = False):
        self.list_calls.append(include_returned_custody)
        return dict(self.leases_payload)

    async def aclose(self) -> None:
        return None


# -- owner client contract ---------------------------------------------------


def test_lease_bearer_method_path_and_body():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["body"] = request.content.decode()
        return httpx.Response(
            200, json={"access_token": "tok", "expires_at": "2027-01-01T00:00:00Z"}
        )

    res = asyncio.run(_client(handler).credential_lease_bearer("cl_1"))
    assert seen["method"] == "POST"
    assert seen["path"] == f"{CLOUD_BASE_PATH}/credential-leases/cl_1/bearer"
    assert res["access_token"] == "tok"


def test_handback_method_path_and_validation():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        return httpx.Response(200, json={"lease_id": "cl_9", "material": {"access_token": "a"}})

    res = asyncio.run(_client(handler).handback_credential_lease("cl_9"))
    assert seen["method"] == "POST"
    assert seen["path"] == f"{CLOUD_BASE_PATH}/credential-leases/cl_9/handback"
    assert res["material"]["access_token"] == "a"
    with pytest.raises(InvalidRequest):
        asyncio.run(_client(handler).handback_credential_lease("  "))


def test_list_credential_leases_include_returned_custody_query():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.query.decode())
        return httpx.Response(200, json={"leases": []})

    c = _client(handler)
    asyncio.run(c.list_credential_leases())
    asyncio.run(c.list_credential_leases(include_returned_custody=True))
    assert seen == ["", "include=returned_custody"]


# -- registry ----------------------------------------------------------------


def test_registry_records_metadata_only_atomic_0600(tmp_path: Path):
    record_custody_lease(
        "mcp:https://a.example/mcp",
        "cl_abc",
        kind=KIND_REFRESH_CUSTODY,
        label="A (MCP OAuth)",
        expires_at="2027-01-01T00:00:00Z",
        material_version=3,
        root=tmp_path,
    )
    path = custody_registry_path(tmp_path)
    doc = json.loads(path.read_text())
    assert doc["leases"]["mcp:https://a.example/mcp"]["lease_id"] == "cl_abc"
    assert "access_token" not in path.read_text()
    assert path.stat().st_mode & 0o777 == 0o600
    assert custody_active_for_key("mcp:https://a.example/mcp", tmp_path)
    assert not custody_active_for_key("github", tmp_path)


# -- single refresher: bearer resolution ------------------------------------


def test_bearer_uses_bearer_route_caches_in_memory_and_never_writes_material(tmp_path: Path):
    clear_custody_bearer_cache()
    record_custody_lease("mcp:https://x/mcp", "cl_x", root=tmp_path)
    fake = FakeLeaseClient(
        bearer={
            "lease_id": "cl_x",
            "access_token": "tok-super-secret",
            "expires_at": "2099-01-01T00:00:00Z",
            "material_version": 4,
        }
    )
    first = asyncio.run(
        resolve_custody_bearer("mcp:https://x/mcp", config_dir=tmp_path, client=fake)
    )
    second = asyncio.run(
        resolve_custody_bearer("mcp:https://x/mcp", config_dir=tmp_path, client=fake)
    )
    assert first.access_token == "tok-super-secret"
    assert second.access_token == "tok-super-secret"
    assert fake.bearer_calls == ["cl_x"]  # cached: one network call
    assert "tok-super-secret" not in custody_registry_path(tmp_path).read_text()
    forced = asyncio.run(
        resolve_custody_bearer("mcp:https://x/mcp", config_dir=tmp_path, client=fake, force=True)
    )
    assert forced.access_token == "tok-super-secret"
    assert fake.bearer_calls == ["cl_x", "cl_x"]
    assert "tok-super-secret" not in repr(first)
    updated = custody_entry_for_key("mcp:https://x/mcp", tmp_path)
    assert updated is not None and updated.material_version == 4


def test_bearer_requires_active_custody_entry(tmp_path: Path):
    with pytest.raises(CustodyNotActive):
        asyncio.run(resolve_custody_bearer("github", config_dir=tmp_path, client=FakeLeaseClient()))


def test_bearer_auth_sets_header_and_retries_once_on_401(tmp_path: Path):
    clear_custody_bearer_cache()
    record_custody_lease("mcp:https://y/mcp", "cl_y", root=tmp_path)
    fake = FakeLeaseClient(
        bearer={"access_token": "tok1", "expires_at": "2099-01-01T00:00:00Z"}
    )
    from local_operator.remote_compute.custody_bearer import CustodyBearerAuth

    auth = CustodyBearerAuth(key="mcp:https://y/mcp", config_dir=tmp_path, client=fake)

    async def run() -> list[str]:
        seen: list[str] = []
        request = SimpleNamespace(headers={})
        gen = auth.async_auth_flow(request)  # type: ignore[arg-type]
        req = await gen.__anext__()
        seen.append(req.headers.get("Authorization", ""))
        try:
            await gen.asend(SimpleNamespace(status_code=401))  # type: ignore[arg-type]
        except StopAsyncIteration:
            pass
        return seen

    seen = asyncio.run(run())
    assert seen == ["Bearer tok1"]


# -- handback ----------------------------------------------------------------


def _seed_mcp_row(root: Path, url: str, *, access: str, refresh: str) -> None:
    from local_operator.providers.auth_store import AuthStore

    store = AuthStore(db_path=root / "auth.db", config_dir=root)
    # Seed the row through the store's own credential write (no SDK needed).
    store.upsert_credential(
        "mcp-oauth",
        {
            "project_id": url,
            "tokens": {
                "access_token": access,
                "refresh_token": refresh,
                "token_type": "Bearer",
            },
            "tokens_obtained_at": 1.0,
        },
    )


def _mcp_tokens(root: Path, url: str) -> dict[str, Any]:
    from local_operator.providers.auth_store import AuthStore

    store = AuthStore(db_path=root / "auth.db", config_dir=root)
    row = next(r for r in store.list_credentials("mcp-oauth") if r.identity_key == url)
    return dict(row.data["tokens"])


@pytest.mark.usefixtures("tmp_path")
def test_handback_rewrites_mcp_row_atomically_and_forgets_entry(tmp_path: Path):
    url = "https://mcp.example/sse"
    key = f"mcp:{url}"
    _seed_mcp_row(tmp_path, url, access="old-acc", refresh="old-ref")
    record_custody_lease(key, "cl_m", root=tmp_path)
    payload_material = {
        "access_token": "new-acc",
        "refresh_token": "new-ref",
        "expires_at": "2099-01-01T00:00:00Z",
        "client": {"id": "cid", "secret": "csecret", "scope": "mcp"},
        "scope": "mcp",
    }
    fake = FakeLeaseClient(
        handback={"lease_id": "cl_m", "key": key, "kind": KIND_REFRESH_CUSTODY,
                  "state": "returned", "material": payload_material}
    )
    row = asyncio.run(handback_custody_lease(key=key, config_dir=tmp_path, client=fake))
    assert fake.handback_calls == ["cl_m"]
    assert row["action"] == "handed_back"
    assert "new-acc" not in json.dumps(row)
    tokens = _mcp_tokens(tmp_path, url)
    assert tokens["access_token"] == "new-acc"
    assert tokens["refresh_token"] == "new-ref"
    assert tokens["scope"] == "mcp"
    assert custody_entry_for_key(key, tmp_path) is None
    # local refresh may resume now
    assert not custody_active_for_key(key, tmp_path)


def test_handback_without_material_keeps_custody_entry(tmp_path: Path):
    record_custody_lease("github", "cl_g", root=tmp_path)
    fake = FakeLeaseClient(handback={"lease_id": "cl_g", "state": "returned"})
    with pytest.raises(CustodyHandbackError):
        asyncio.run(handback_custody_lease(key="github", config_dir=tmp_path, client=fake))
    assert custody_active_for_key("github", tmp_path)  # still blocked from local refresh


def test_handback_still_active_is_refused(tmp_path: Path):
    record_custody_lease("github", "cl_g", root=tmp_path)
    fake = FakeLeaseClient(
        handback={"lease_id": "cl_g", "state": "active", "material": {"app": {"app_id": "1"}}}
    )
    with pytest.raises(CustodyHandbackError):
        asyncio.run(handback_custody_lease(key="github", config_dir=tmp_path, client=fake))
    assert custody_active_for_key("github", tmp_path)


def test_handback_github_app_rewrites_secret_and_reads_back(tmp_path: Path):
    # Built by concatenation so no scanner reads the fixture as a real key.
    fake_pem = "-----BEGIN " + "PRIVATE KEY-----\nMIIBfake\n-----END " + "PRIVATE KEY-----"
    material = {
        "app": {
            "app_id": "123",
            "installation_id": "456",
            "pem": fake_pem,
        }
    }
    result = apply_handback_material("github", material, config_dir=tmp_path)
    assert result["storage"] == "secret:GITHUB_APP"
    from local_operator.network.credentials import github

    app = github.read_app_key(tmp_path)
    assert app.app_id == "123"
    assert app.installation_id == "456"
    assert app.private_key == fake_pem


def test_extract_handback_material_shapes():
    assert extract_handback_material({"material": {"access_token": "a"}}) == {"access_token": "a"}
    assert extract_handback_material({"lease": {"material": {"refresh_token": "r"}}}) == {
        "refresh_token": "r"
    }
    assert extract_handback_material({"access_token": "top", "expires_at": "x"}) == {
        "access_token": "top",
        "expires_at": "x",
    }
    assert extract_handback_material({"state": "returned"}) is None


# -- expired while offline ---------------------------------------------------


def test_reconcile_restores_returned_custody_then_purges(tmp_path: Path):
    url = "https://mcp.off/sse"
    key = f"mcp:{url}"
    _seed_mcp_row(tmp_path, url, access="stale", refresh="stale-ref")
    record_custody_lease(key, "cl_off", root=tmp_path)
    fake = FakeLeaseClient(
        leases={
            "leases": [
                {
                    "lease_id": "cl_off",
                    "key": key,
                    "state": "returned",
                    "material": {"access_token": "rot-acc", "refresh_token": "rot-ref"},
                }
            ]
        }
    )
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert fake.list_calls == [True]
    assert rows[0]["action"] == "restored"
    assert _mcp_tokens(tmp_path, url)["refresh_token"] == "rot-ref"
    assert custody_entry_for_key(key, tmp_path) is None
    assert "rot-acc" not in json.dumps(rows)


def test_reconcile_purges_when_no_material_within_retention(tmp_path: Path):
    record_custody_lease("github", "cl_old", root=tmp_path)
    fake = FakeLeaseClient(leases={"leases": []})
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert rows[0]["action"] == "purged"
    assert custody_entry_for_key("github", tmp_path) is None


def test_reconcile_keeps_active_lease_metadata(tmp_path: Path):
    record_custody_lease("github", "cl_a", root=tmp_path)
    fake = FakeLeaseClient(
        leases={"leases": [{"lease_id": "cl_a", "key": "github", "state": "active",
                            "expires_at": "2099-01-01T00:00:00Z", "material_version": 2}]}
    )
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert rows[0]["action"] == "active"
    entry = custody_entry_for_key("github", tmp_path)
    assert entry is not None and entry.material_version == 2


# -- publisher ---------------------------------------------------------------


class _FakeAuth:
    def list_credentials(self, provider):
        return []


def test_sync_records_custody_and_guards_republish_without_custody(tmp_path: Path):
    clear_custody_bearer_cache()
    candidate = LeaseCandidate(
        key="mcp:https://c/mcp",
        kind=KIND_BEARER,
        label="C",
        material={"access_token": "acc"},
        custody_material={"refresh_token": "ref", "client": {"id": "cid"}},
    )

    calls: list[dict[str, Any]] = []

    class FakePutClient:
        async def put_credential_lease(self, **kwargs):
            calls.append(kwargs)
            return {"lease_id": "cl_c", "expires_at": "2099-01-01T00:00:00Z"}

    async def _run():
        return await sync_credential_leases(
            FakePutClient(),  # type: ignore[arg-type]
            config_dir=tmp_path,
            keys=["mcp:https://c/mcp"],
            custody_keys=["mcp:https://c/mcp"],
            auth_store=_FakeAuth(),
            secret_names_fn=lambda root: [],
            github_candidates_fn=lambda root: [candidate],
        )

    rows = asyncio.run(_run())
    assert rows[0]["lease_id"] == "cl_c"
    assert calls[0]["kind"] == KIND_REFRESH_CUSTODY
    assert custody_active_for_key("mcp:https://c/mcp", tmp_path)

    with pytest.raises(InvalidRequest) as excinfo:
        asyncio.run(
            sync_credential_leases(
                FakePutClient(),  # type: ignore[arg-type]
                config_dir=tmp_path,
                keys=["mcp:https://c/mcp"],
                auth_store=_FakeAuth(),
                secret_names_fn=lambda root: [],
                github_candidates_fn=lambda root: [candidate],
            )
        )
    assert getattr(excinfo.value, "code", "") == "custody_handback_required"


# -- logs carry no material --------------------------------------------------


def test_no_material_in_logs_during_bearer_and_handback(tmp_path: Path, caplog):
    caplog.set_level(logging.DEBUG)
    url = "https://mcp.logs/sse"
    key = f"mcp:{url}"
    _seed_mcp_row(tmp_path, url, access="old-a", refresh="old-r")
    record_custody_lease(key, "cl_l", root=tmp_path)
    clear_custody_bearer_cache()
    fake = FakeLeaseClient(
        bearer={"access_token": "SECRET-BEARER-VALUE", "expires_at": "2099-01-01T00:00:00Z"},
        handback={"lease_id": "cl_l", "key": key, "state": "returned",
                  "material": {"access_token": "SECRET-NEW-ACCESS",
                               "refresh_token": "SECRET-NEW-REFRESH"}},
    )
    asyncio.run(resolve_custody_bearer(key, config_dir=tmp_path, client=fake))
    asyncio.run(handback_custody_lease(key=key, config_dir=tmp_path, client=fake))
    text = caplog.text
    for secret in ("SECRET-BEARER-VALUE", "SECRET-NEW-ACCESS", "SECRET-NEW-REFRESH"):
        assert secret not in text
    assert CUSTODY_REGISTRY_NAME in custody_registry_path(tmp_path).name


def test_ensure_mcp_oauth_fresh_skips_local_refresh_under_custody(tmp_path: Path, monkeypatch):
    from local_operator.mcp import auth as mcp_auth
    from local_operator.mcp.config import MCPHttpServerConfig

    url = "https://mcp.cust/sse"
    record_custody_lease(f"mcp:{url}", "cl_cust", root=tmp_path)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)

    async def fake_discover(*args, **kwargs):
        return SimpleNamespace(oauth_metadata=None)

    async def must_not_refresh(*args, **kwargs):
        raise AssertionError("local refresh must not run while custody is active")

    monkeypatch.setattr(mcp_auth, "discover_oauth_endpoints", fake_discover)
    monkeypatch.setattr(mcp_auth, "_refresh_oauth_token_locked", must_not_refresh)

    class EmptyStore:
        def list_credentials(self, provider=None, include_disabled=False):
            return []

    endpoints = asyncio.run(
        mcp_auth.ensure_mcp_oauth_fresh(
            url, MCPHttpServerConfig(url=url), store=EmptyStore()  # type: ignore[arg-type]
        )
    )
    assert endpoints is not None
