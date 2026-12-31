"""Unit tests for the owner-device refresh_custody consumer (S3).

Covers: the bearer/handback/list client contract; the metadata-only custody
registry (atomic 0600, fail-closed on corrupt JSON); single-refresher bearer
resolution + in-memory cache; handback atomic local rewrite (MCP auth.db row,
GitHub App secret) with the no-material/still-active/unknown-state refusals;
expired-while-offline reconcile against the server's refresh_state/revoked_at
shape; publisher custody recording + the re-publish-in-custody guard; the
CustodyBearerAuth 401 retry; the MCP provider custody gate; the GitHub custody
serve arm; and the web-search custody gate.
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

from local_operator.remote_compute.cloud_client import (
    CLOUD_BASE_PATH,
    CloudComputeClient,
)
from local_operator.remote_compute.credential_lease_custody import (
    CUSTODY_REGISTRY_NAME,
    CustodyHandbackError,
    CustodyNotActive,
    CustodyRegistryBusy,
    CustodyRegistryUnavailable,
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
from local_operator.remote_compute.errors import InvalidRequest, RemoteComputeError


def _client(handler) -> CloudComputeClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    c = CloudComputeClient(client=http_client, base_url="https://api.radienthq.com")

    async def headers():
        return {"Authorization": "Bearer oauth", "Accept": "application/json"}

    c._headers = headers  # type: ignore[method-assign]
    return c


class FakeLeaseClient:
    """Async stub mirroring the CloudComputeClient lease methods."""

    def __init__(self, *, bearer=None, bearer_sequence=None, handback=None, leases=None):
        self.bearer_payload = bearer or {}
        self.bearer_sequence = list(bearer_sequence or [])
        self.handback_payload = handback or {}
        self.leases_payload = leases or {"leases": []}
        self.bearer_calls: list[str] = []
        self.handback_calls: list[str] = []
        self.list_calls: list[bool] = []

    async def credential_lease_bearer(self, lease_id: str) -> dict[str, Any]:
        self.bearer_calls.append(lease_id)
        if self.bearer_sequence:
            return dict(self.bearer_sequence.pop(0))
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
        return httpx.Response(200, json={"lease_id": "cl_9", "access_token": "a"})

    res = asyncio.run(_client(handler).handback_credential_lease("cl_9"))
    assert seen["method"] == "POST"
    assert seen["path"] == f"{CLOUD_BASE_PATH}/credential-leases/cl_9/handback"
    assert res["lease_id"] == "cl_9"


def test_put_credential_lease_409_maps_to_custody_handback_required():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"error": {"code": "custody_handback_required"}})

    with pytest.raises(RemoteComputeError) as excinfo:
        asyncio.run(_client(handler).put_credential_lease(key="github", kind="bearer", material={}))
    assert getattr(excinfo.value, "code", "") == "custody_handback_required"
    assert getattr(excinfo.value, "status", None) == 409


def test_list_credential_leases_include_returned_custody_query():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["query"] = request.url.params.get("include")
        return httpx.Response(200, json={"leases": []})

    asyncio.run(_client(handler).list_credential_leases(include_returned_custody=True))
    assert seen["path"] == f"{CLOUD_BASE_PATH}/credential-leases"
    assert seen["query"] == "returned_custody"
    seen.clear()
    asyncio.run(_client(handler).list_credential_leases())
    assert seen["query"] is None


# -- registry ----------------------------------------------------------------


def test_registry_records_metadata_only_atomic_0600(tmp_path: Path):
    entry = record_custody_lease(
        "mcp:https://a/mcp",
        "cl_a",
        label="A",
        expires_at="2099-01-01T00:00:00Z",
        material_version=2,
        root=tmp_path,
    )
    assert entry.lease_id == "cl_a"
    path = custody_registry_path(tmp_path)
    assert path.name == CUSTODY_REGISTRY_NAME
    assert (path.stat().st_mode & 0o777) == 0o600
    doc = json.loads(path.read_text())
    assert doc["leases"]["mcp:https://a/mcp"]["state"] == "active"
    assert "access_token" not in path.read_text()
    assert custody_active_for_key("mcp:https://a/mcp", tmp_path)
    assert not custody_active_for_key("github", tmp_path)


def test_registry_corrupt_json_fails_closed(tmp_path: Path):
    path = custody_registry_path(tmp_path)
    path.write_text("{not json")
    # Fail closed: unknown custody state blocks local refresh.
    assert custody_active_for_key("mcp:https://a/mcp", tmp_path) is True
    with pytest.raises(CustodyRegistryUnavailable):
        custody_entry_for_key("mcp:https://a/mcp", tmp_path)


# -- bearer ------------------------------------------------------------------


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
        bearer_sequence=[
            {"access_token": "tok1", "expires_at": "2099-01-01T00:00:00Z"},
            {"access_token": "tok2", "expires_at": "2099-01-01T00:00:00Z"},
        ]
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
            req2 = await gen.asend(SimpleNamespace(status_code=401))  # type: ignore[arg-type]
            seen.append(req2.headers.get("Authorization", ""))
            try:
                await gen.asend(SimpleNamespace(status_code=200))  # type: ignore[arg-type]
            except StopAsyncIteration:
                pass
        except StopAsyncIteration:
            pass
        return seen

    seen = asyncio.run(run())
    assert seen == ["Bearer tok1", "Bearer tok2"]
    assert fake.bearer_calls == ["cl_y", "cl_y"]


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


def _mcp_client_info(root: Path, url: str) -> dict[str, Any]:
    from local_operator.providers.auth_store import AuthStore

    store = AuthStore(db_path=root / "auth.db", config_dir=root)
    row = next(r for r in store.list_credentials("mcp-oauth") if r.identity_key == url)
    info = row.data.get("client_info")
    return dict(info) if isinstance(info, dict) else {}


def _server_handback(key: str, **fields: Any) -> dict[str, Any]:
    """The agent-server CloudCredentialLeaseHandbackResult shape."""
    payload: dict[str, Any] = {
        "lease_id": "cl_m",
        "key": key,
        "kind": KIND_REFRESH_CUSTODY,
        "material_version": 2,
        "refresh_state": "returned",
        "revoked_at": "2026-12-31T00:00:00Z",
        "handback_retention_ends_at": "2027-01-07T00:00:00Z",
    }
    payload.update(fields)
    return payload


def test_handback_rewrites_mcp_row_atomically_and_forgets_entry(tmp_path: Path):
    url = "https://mcp.example/sse"
    key = f"mcp:{url}"
    _seed_mcp_row(tmp_path, url, access="old-acc", refresh="old-ref")
    record_custody_lease(key, "cl_m", root=tmp_path)
    fake = FakeLeaseClient(
        handback=_server_handback(
            key,
            access_token="new-acc",
            refresh_token="new-ref",
            expires_at="2099-01-01T00:00:00Z",
            scope="mcp",
            client={"id": "cid", "secret": "csecret", "scope": "mcp"},
        )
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


def test_handback_mcp_requires_refresh_token(tmp_path: Path):
    url = "https://mcp.norefresh/sse"
    key = f"mcp:{url}"
    _seed_mcp_row(tmp_path, url, access="old-acc", refresh="old-ref")
    record_custody_lease(key, "cl_m", root=tmp_path)
    fake = FakeLeaseClient(
        handback=_server_handback(key, access_token="only-acc", refresh_token="")
    )
    with pytest.raises(CustodyHandbackError) as excinfo:
        asyncio.run(handback_custody_lease(key=key, config_dir=tmp_path, client=fake))
    assert getattr(excinfo.value, "code", "") == "custody_handback_invalid_material"
    assert custody_active_for_key(key, tmp_path)  # still blocked from local refresh
    assert _mcp_tokens(tmp_path, url)["refresh_token"] == "old-ref"


def test_handback_without_material_keeps_custody_entry(tmp_path: Path):
    record_custody_lease("github", "cl_g", root=tmp_path)
    fake = FakeLeaseClient(
        handback={"lease_id": "cl_g", "key": "github", "refresh_state": "returned"}
    )
    with pytest.raises(CustodyHandbackError):
        asyncio.run(handback_custody_lease(key="github", config_dir=tmp_path, client=fake))
    assert custody_active_for_key("github", tmp_path)


def test_handback_still_active_is_refused(tmp_path: Path):
    record_custody_lease("github", "cl_g", root=tmp_path)
    fake = FakeLeaseClient(
        handback={"lease_id": "cl_g", "refresh_state": "active", "access_token": "t"}
    )
    with pytest.raises(CustodyHandbackError) as excinfo:
        asyncio.run(handback_custody_lease(key="github", config_dir=tmp_path, client=fake))
    assert getattr(excinfo.value, "code", "") == "custody_handback_not_ended"
    assert custody_active_for_key("github", tmp_path)


def test_handback_missing_state_fails_closed(tmp_path: Path):
    record_custody_lease("github", "cl_g", root=tmp_path)
    fake = FakeLeaseClient(handback={"lease_id": "cl_g", "access_token": "t", "refresh_token": "r"})
    with pytest.raises(CustodyHandbackError) as excinfo:
        asyncio.run(handback_custody_lease(key="github", config_dir=tmp_path, client=fake))
    assert getattr(excinfo.value, "code", "") == "custody_handback_state_unknown"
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


def test_handback_github_app_full_server_shape_returns_app_block(tmp_path: Path):
    fake_pem = "-----BEGIN " + "PRIVATE KEY-----\nMIIBfake\n-----END " + "PRIVATE KEY-----"
    record_custody_lease("github", "cl_m", root=tmp_path)
    fake = FakeLeaseClient(
        handback=_server_handback(
            "github",
            access_token="inst-token",
            app={"app_id": "7", "installation_id": "8", "pem": fake_pem},
        )
    )
    row = asyncio.run(handback_custody_lease(key="github", config_dir=tmp_path, client=fake))
    assert row["action"] == "handed_back"
    assert "inst-token" not in json.dumps(row)
    from local_operator.network.credentials import github

    app = github.read_app_key(tmp_path)
    assert (app.app_id, app.installation_id) == ("7", "8")
    assert custody_entry_for_key("github", tmp_path) is None


def test_extract_handback_material_shapes():
    assert extract_handback_material({"material": {"access_token": "a"}}) == {"access_token": "a"}
    assert extract_handback_material({"lease": {"material": {"refresh_token": "r"}}}) == {
        "refresh_token": "r"
    }
    assert extract_handback_material({"access_token": "top", "expires_at": "x"}) == {
        "access_token": "top",
        "expires_at": "x",
    }
    assert extract_handback_material(
        {
            "access_token": "top",
            "refresh_token": "r",
            "account_label": "lbl",
            "token_type": "Bearer",
            "refresh_state": "returned",
        }
    ) == {
        "access_token": "top",
        "refresh_token": "r",
        "account_label": "lbl",
        "token_type": "Bearer",
    }
    assert extract_handback_material({"state": "returned"}) is None


def test_handback_mcp_client_endpoint_must_match_origin(tmp_path: Path):
    url = "https://mcp.origin/sse"
    key = f"mcp:{url}"
    _seed_mcp_row(tmp_path, url, access="old", refresh="old-ref")
    apply_handback_material(
        key,
        {
            "access_token": "acc",
            "refresh_token": "ref",
            "client": {
                "id": "cid",
                "token_endpoint": "https://evil.example/token",
                "revocation_endpoint": "http://evil.example/revoke",
            },
        },
        config_dir=tmp_path,
    )
    info = _mcp_client_info(tmp_path, url)
    assert info.get("client_id") == "cid"
    assert info.get("token_endpoint") is None
    assert info.get("revocation_endpoint") is None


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
                    "kind": KIND_REFRESH_CUSTODY,
                    "refresh_state": "returned",
                    "revoked_at": "2026-12-31T00:00:00Z",
                    "access_token": "rot-acc",
                    "refresh_token": "rot-ref",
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


def test_reconcile_recognises_returned_state_with_future_expiry(tmp_path: Path):
    """MAJOR 3: returned + future expires_at must not classify active."""
    record_custody_lease("github", "cl_r", root=tmp_path)
    fake = FakeLeaseClient(
        leases={
            "leases": [
                {
                    "lease_id": "cl_r",
                    "key": "github",
                    "refresh_state": "returned",
                    "revoked_at": "2026-12-31T00:00:00Z",
                    "expires_at": "2099-01-01T00:00:00Z",
                    "access_token": "inst",
                    "app": {"app_id": "1", "installation_id": "2", "pem": "pem"},
                }
            ]
        }
    )
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert rows[0]["action"] == "restored"
    assert custody_entry_for_key("github", tmp_path) is None


def test_reconcile_recognises_revoked_lease(tmp_path: Path):
    record_custody_lease("github", "cl_v", root=tmp_path)
    fake = FakeLeaseClient(
        leases={
            "leases": [
                {
                    "lease_id": "cl_v",
                    "key": "github",
                    "revoked_at": "2026-12-31T00:00:00Z",
                    "expires_at": "2099-01-01T00:00:00Z",
                }
            ]
        }
    )
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert rows[0]["action"] == "purged"
    assert custody_entry_for_key("github", tmp_path) is None


def test_reconcile_unknown_state_keeps_entry(tmp_path: Path):
    record_custody_lease("github", "cl_u", root=tmp_path)
    fake = FakeLeaseClient(
        leases={
            "leases": [
                {
                    "lease_id": "cl_u",
                    "key": "github",
                    "expires_at": "2099-01-01T00:00:00Z",
                    "refresh_state": "",
                }
            ]
        }
    )
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert rows[0]["action"] == "unknown"
    assert custody_active_for_key("github", tmp_path)


def test_reconcile_ignores_row_with_mismatched_key(tmp_path: Path):
    record_custody_lease("github", "cl_shared", root=tmp_path)
    fake = FakeLeaseClient(
        leases={
            "leases": [
                {
                    "lease_id": "cl_shared",
                    "key": "mcp:https://other/sse",
                    "refresh_state": "returned",
                    "access_token": "a",
                    "refresh_token": "r",
                }
            ]
        }
    )
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert rows[0]["action"] == "unknown"
    assert custody_active_for_key("github", tmp_path)


def test_reconcile_purges_when_no_material_within_retention(tmp_path: Path):
    record_custody_lease("github", "cl_old", root=tmp_path)
    fake = FakeLeaseClient(leases={"leases": []})
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert rows[0]["action"] == "purged"
    assert custody_entry_for_key("github", tmp_path) is None


def test_reconcile_keeps_active_lease_metadata(tmp_path: Path):
    record_custody_lease("github", "cl_a", root=tmp_path)
    fake = FakeLeaseClient(
        leases={
            "leases": [
                {
                    "lease_id": "cl_a",
                    "key": "github",
                    "refresh_state": "active",
                    "expires_at": "2099-01-01T00:00:00Z",
                    "material_version": 2,
                }
            ]
        }
    )
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert rows[0]["action"] == "active"
    entry = custody_entry_for_key("github", tmp_path)
    assert entry is not None and entry.material_version == 2


# -- publisher ---------------------------------------------------------------


class _FakeAuth:
    def list_credentials(self, provider):
        return []


def test_sync_records_custody_and_refuses_any_republish_while_active(tmp_path: Path):
    clear_custody_bearer_cache()
    candidate = LeaseCandidate(
        "mcp:https://c/mcp",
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

    async def _run(**kwargs):
        return await sync_credential_leases(
            FakePutClient(),  # type: ignore[arg-type]
            config_dir=tmp_path,
            keys=["mcp:https://c/mcp"],
            auth_store=_FakeAuth(),
            secret_names_fn=lambda root: [],
            github_candidates_fn=lambda root: [candidate],
            **kwargs,
        )

    rows = asyncio.run(_run(custody_keys=["mcp:https://c/mcp"]))
    assert rows[0]["lease_id"] == "cl_c"
    assert calls[0]["kind"] == KIND_REFRESH_CUSTODY
    assert custody_active_for_key("mcp:https://c/mcp", tmp_path)

    # BLOCKER 1 / S-1: a second material-bearing publish — WITH OR WITHOUT
    # --custody — must be refused while custody is active.
    with pytest.raises(InvalidRequest) as excinfo:
        asyncio.run(_run(custody_keys=["mcp:https://c/mcp"]))
    assert getattr(excinfo.value, "code", "") == "custody_handback_required"
    with pytest.raises(InvalidRequest) as excinfo:
        asyncio.run(_run())
    assert getattr(excinfo.value, "code", "") == "custody_handback_required"
    assert len(calls) == 1  # no second PUT carried the stale material


# -- single-refresher gates --------------------------------------------------


def test_mcp_provider_custody_gate_strips_refresh_token(tmp_path: Path, monkeypatch):
    from local_operator.mcp import auth as mcp_auth
    from local_operator.mcp.config import MCPHttpServerConfig

    url = "https://mcp.gate/mcp"
    record_custody_lease(f"mcp:{url}", "cl_gate", root=tmp_path)
    monkeypatch.setattr("local_operator.paths.config_dir", lambda: tmp_path)

    class EmptyStore:
        def list_credentials(self, provider=None, include_disabled=False):
            return []

    provider = mcp_auth.build_oauth_provider(
        url, MCPHttpServerConfig(url=url), store=EmptyStore(), interactive=False  # type: ignore
    )
    provider.context.current_tokens = SimpleNamespace(refresh_token="ref-keep", access_token="acc")
    calls = {"n": 0}

    async def must_not_exchange(*a, **k):
        calls["n"] += 1
        raise AssertionError("local refresh must not run under custody")

    monkeypatch.setattr(mcp_auth, "_refresh_oauth_token_locked", must_not_exchange)
    asyncio.run(provider._coordinate_refresh_attempt(None))
    assert calls["n"] == 0
    assert provider.context.current_tokens.refresh_token is None
    tokens2 = SimpleNamespace(refresh_token="ref-keep2", access_token="acc")
    provider.context.current_tokens = tokens2
    result = asyncio.run(provider._recover_from_401_once(SimpleNamespace(headers={})))
    assert result is None
    assert calls["n"] == 0
    assert tokens2.refresh_token is None


def test_web_search_exchange_under_custody_uses_lease_bearer(tmp_path: Path, monkeypatch):
    from local_operator.remote_compute import credential_lease_custody as custody
    from local_operator.web_search import oauth as search_oauth

    monkeypatch.setattr(custody, "custody_active_for_key", lambda key, root=None: True)

    def must_not_build(*a, **k):
        raise AssertionError("local OAuth provider must not be built under custody")

    import local_operator.mcp.auth as mcp_auth

    monkeypatch.setattr(mcp_auth, "build_oauth_provider", must_not_build)
    with pytest.raises(RuntimeError, match="search_oauth_custody_active"):
        asyncio.run(search_oauth._exchange("exa", tmp_path, None))


def test_web_search_exchange_refuses_interactive_login_under_custody(tmp_path: Path, monkeypatch):
    from local_operator.remote_compute import credential_lease_custody as custody
    from local_operator.web_search import oauth as search_oauth

    monkeypatch.setattr(custody, "custody_active_for_key", lambda key, root=None: True)

    def must_not_build(*args, **kwargs):
        raise AssertionError("local OAuth provider must not be built under custody")

    monkeypatch.setattr("local_operator.mcp.auth.build_oauth_provider", must_not_build)
    with pytest.raises(RuntimeError, match="search_oauth_custody_active"):
        asyncio.run(search_oauth._exchange("exa", tmp_path, None))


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


# -- GitHub custody serve arm ------------------------------------------------


def test_serve_github_custody_applies_designation_and_narrowing(tmp_path: Path, monkeypatch):
    """MAJOR 5: the custody arm must still honor the repository designation."""
    from local_operator.network.credentials import owner as owner_mod

    fake_pem = "-----BEGIN " + "PRIVATE KEY-----\nMIIBfake\n-----END " + "PRIVATE KEY-----"
    from local_operator.secrets.access import open_store

    open_store(tmp_path, create=True).set(
        "GITHUB_APP",
        json.dumps({"app_id": "1", "installation_id": "2", "private_key": fake_pem}).encode(),
    )

    class FakeLender:
        minter = object()

        def __init__(self):
            self.registered: list[dict[str, Any]] = []

        def register(self, **kwargs):
            self.registered.append(kwargs)

    lender = FakeLender()

    class FakeOwner:
        root = tmp_path
        self_device = "d_owner"
        self_device_name = "owner"

        def _lender(self):
            return lender

        def _github_scope_refusal(self, key, by):
            return None

    FakeOwner._github_designation_refusal = (  # type: ignore[attr-defined]
        owner_mod.MeshCredentialBroker._github_designation_refusal
    )

    def fake_designation(root, *, source, token="", app=None, minter=None, **kwargs):
        return SimpleNamespace(
            repositories=("o/one", "o/two"),
            origin="explicit",
            listed=("o/one", "o/two"),
            refusal=lambda: "none",
        )

    monkeypatch.setattr(owner_mod.github_app, "designation", fake_designation)
    monkeypatch.setattr(
        owner_mod,
        "_app_arm_narrowing",
        lambda root, repos: {"repositories": list(repos), "explicit": True},
    )

    async def fake_resolve(key, *, config_dir=None, **kwargs):
        return SimpleNamespace(
            access_token="server-minted-token", expires_at="2099-01-01T00:00:00Z"
        )

    from local_operator.remote_compute import credential_lease_custody as custody

    monkeypatch.setattr(custody, "resolve_custody_bearer", fake_resolve)

    common = {"key": "github", "owner_device": "d_owner", "owner_device_name": "owner"}
    grant = asyncio.run(
        owner_mod.MeshCredentialBroker._serve_github_custody(
            FakeOwner(),  # type: ignore[arg-type]
            key="github",
            provider="github",
            by="d_holder",
            common=common,
        )
    )
    assert getattr(grant, "access_token", None) == "server-minted-token"
    assert getattr(grant, "narrowing", None) == {
        "repositories": ["o/one", "o/two"],
        "explicit": True,
    }
    assert lender.registered and lender.registered[0]["token"] == "server-minted-token"


def test_serve_github_custody_refuses_empty_designation(tmp_path: Path, monkeypatch):
    from local_operator.network.credentials import owner as owner_mod
    from local_operator.secrets.access import open_store

    open_store(tmp_path, create=True).set(
        "GITHUB_APP",
        json.dumps({"app_id": "1", "installation_id": "2", "private_key": "p"}).encode(),
    )

    class FakeOwner:
        root = tmp_path
        self_device = "d_owner"
        self_device_name = "owner"

        def _lender(self):
            return SimpleNamespace(minter=object(), register=lambda **k: None)

        def _github_scope_refusal(self, key, by):
            return None

    FakeOwner._github_designation_refusal = (  # type: ignore[attr-defined]
        owner_mod.MeshCredentialBroker._github_designation_refusal
    )

    monkeypatch.setattr(
        owner_mod.github_app,
        "designation",
        lambda *a, **k: SimpleNamespace(
            repositories=(), origin="explicit", listed=(), refusal=lambda: "no repositories"
        ),
    )
    from local_operator.remote_compute import credential_lease_custody as custody

    async def must_not_resolve(*a, **k):
        raise AssertionError("no bearer resolution when the designation refuses")

    monkeypatch.setattr(custody, "resolve_custody_bearer", must_not_resolve)
    common = {"key": "github", "owner_device": "d_owner", "owner_device_name": "owner"}
    result = asyncio.run(
        owner_mod.MeshCredentialBroker._serve_github_custody(
            FakeOwner(),  # type: ignore[arg-type]
            key="github",
            provider="github",
            by="d_holder",
            common=common,
        )
    )
    assert getattr(result, "code", "") == "github_repositories_unset"


# -- logs carry no material --------------------------------------------------


def test_no_material_in_logs_during_bearer_and_handback(tmp_path: Path, caplog):
    caplog.set_level(logging.DEBUG)
    url = "https://mcp.logs/sse"
    key = f"mcp:{url}"
    _seed_mcp_row(tmp_path, url, access="old-a", refresh="old-r")
    record_custody_lease(key, "cl_l", root=tmp_path)
    clear_custody_bearer_cache()
    fake = FakeLeaseClient(
        bearer={"access_token": "value-b1", "expires_at": "2099-01-01T00:00:00Z"},
        handback=_server_handback(key, access_token="value-a2", refresh_token="value-r2"),
    )
    asyncio.run(resolve_custody_bearer(key, config_dir=tmp_path, client=fake))
    asyncio.run(handback_custody_lease(key=key, config_dir=tmp_path, client=fake))
    text = caplog.text
    for value in ("value-b1", "value-a2", "value-r2"):
        assert value not in text
    assert CUSTODY_REGISTRY_NAME in custody_registry_path(tmp_path).name


def test_module_imports_and_gate_works_without_fcntl(tmp_path: Path, monkeypatch):
    """Windows has no fcntl: a fresh import of the module and the custody gate still work."""
    import builtins
    import importlib.util
    import sys

    real_import = builtins.__import__

    def no_fcntl_import(name, *args, **kwargs):
        if name == "fcntl":
            raise ImportError("No module named 'fcntl'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_fcntl_import)
    monkeypatch.delitem(sys.modules, "fcntl", raising=False)
    import local_operator.remote_compute.credential_lease_custody as custody_mod

    # Load a FRESH module instance (not importlib.reload, which would replace the
    # live module's class objects under the rest of this test file).
    spec = importlib.util.spec_from_file_location("_custody_fcntl_free_probe", custody_mod.__file__)
    assert spec is not None and spec.loader is not None
    probe = importlib.util.module_from_spec(spec)
    # dataclasses resolve the defining module through sys.modules during exec.
    sys.modules[probe.__name__] = probe
    try:
        spec.loader.exec_module(probe)
    finally:
        sys.modules.pop(probe.__name__, None)
    assert probe.custody_active_for_key("mcp:https://win.example/mcp", tmp_path) is False


def test_registry_lock_windows_bootstraps_nonzero_lock_file(tmp_path: Path, monkeypatch):
    """Windows branch: a zero-length lock file cannot be locked; a NUL byte is written."""
    import errno
    import os as real_os
    import sys

    from local_operator.wakes import lock as wake_lock

    state: dict[str, Any] = {"locked": 0, "unlocked": 0, "sizes": []}

    def locking(fd: int, mode: int, count: int) -> None:
        size = real_os.fstat(fd).st_size
        state["sizes"].append((mode, size))
        if size == 0:
            # Real msvcrt.locking refuses a zero-length file: never stub this.
            raise OSError(errno.EACCES, "zero-length lock file cannot be locked")
        if mode == 1:  # LK_NBLCK
            state["locked"] += 1
        elif mode == 2:  # LK_UNLCK
            state["unlocked"] += 1

    fake_msvcrt = SimpleNamespace(LK_NBLCK=1, LK_UNLCK=2, locking=locking)
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    monkeypatch.delitem(sys.modules, "fcntl", raising=False)
    monkeypatch.setitem(sys.modules, "fcntl", None)  # fcntl-free: any import fails
    nt_shim = SimpleNamespace(
        name="nt",
        fstat=real_os.fstat,
        write=real_os.write,
        lseek=real_os.lseek,
        SEEK_SET=real_os.SEEK_SET,
    )
    monkeypatch.setattr(wake_lock, "os", nt_shim)

    record_custody_lease("github", "cl_win", root=tmp_path)
    entry = custody_entry_for_key("github", tmp_path)
    assert entry is not None and entry.lease_id == "cl_win"
    assert state["locked"] == 1 and state["unlocked"] == 1
    # The bootstrap byte was written BEFORE the first locking attempt.
    assert state["sizes"][0] == (1, 1)
    lock_file = custody_registry_path(tmp_path).with_name(CUSTODY_REGISTRY_NAME + ".lock")
    assert lock_file.stat().st_size == 1


def test_acquire_file_lock_bounded_wait_times_out(monkeypatch):
    """A held lock past REGISTRY_LOCK_TIMEOUT_S raises the retryable busy error."""
    from local_operator.remote_compute import credential_lease_custody as custody_mod

    monkeypatch.setattr(custody_mod, "_try_lock", lambda fd: False)
    monkeypatch.setattr(custody_mod, "REGISTRY_LOCK_TIMEOUT_S", 0.05)
    with pytest.raises(CustodyRegistryBusy):
        custody_mod._acquire_file_lock(-1)  # fd never touched by the stub


def test_put_409_only_rewrites_the_custody_code():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={"error": {"code": "custody_handback_required", "message": "custody"}},
        )

    with pytest.raises(RemoteComputeError) as excinfo:
        asyncio.run(
            _client(handler).put_credential_lease(
                key="mcp:https://a.example/mcp", kind=KIND_REFRESH_CUSTODY, material={}
            )
        )
    assert getattr(excinfo.value, "code", "") == "custody_handback_required"

    def busy_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"error": {"code": "run_busy", "message": "busy"}})

    with pytest.raises(RemoteComputeError) as busy_exc:
        asyncio.run(
            _client(busy_handler).put_credential_lease(
                key="mcp:https://a.example/mcp", kind=KIND_REFRESH_CUSTODY, material={}
            )
        )
    assert getattr(busy_exc.value, "code", "") != "custody_handback_required"
    assert "handback" not in str(busy_exc.value)


def test_search_auth_helper_non_interactive_returns_custody_bearer(tmp_path: Path, monkeypatch):
    from local_operator.remote_compute import credential_lease_custody as custody
    from local_operator.remote_compute.custody_bearer import CustodyBearerAuth
    from local_operator.web_search import oauth as search_oauth

    monkeypatch.setattr(custody, "custody_active_for_key", lambda key, root=None: True)
    auth, is_custody = search_oauth._build_search_auth(
        "https://mcp.exa.ai/mcp",
        None,
        None,
        base=tmp_path,
        interactive=False,
        endpoints=None,
        custody_active=True,
    )
    assert isinstance(auth, CustodyBearerAuth)
    assert is_custody is True
    assert auth.key == "mcp:https://mcp.exa.ai/mcp"
    with pytest.raises(RuntimeError, match="search_oauth_custody_active"):
        search_oauth._build_search_auth(
            "https://mcp.exa.ai/mcp",
            None,
            None,
            base=tmp_path,
            interactive=True,
            endpoints=None,
            custody_active=True,
        )


def test_reconcile_treats_revoked_at_as_ended_even_if_refresh_state_active(tmp_path: Path):
    record_custody_lease("github", "cl_rev", root=tmp_path)
    fake = FakeLeaseClient(
        leases={
            "leases": [
                {
                    "lease_id": "cl_rev",
                    "key": "github",
                    "refresh_state": "active",
                    "revoked_at": "2026-12-31T00:00:00Z",
                    "expires_at": "2099-01-01T00:00:00Z",
                }
            ]
        }
    )
    rows = asyncio.run(reconcile_custody_leases(config_dir=tmp_path, client=fake))
    assert rows[0]["action"] == "purged"
    assert custody_entry_for_key("github", tmp_path) is None
