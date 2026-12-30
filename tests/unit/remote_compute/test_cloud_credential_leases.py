"""Unit tests for the owner-side credential lease client + publisher (S2).

Covers the four owner routes (`PUT/GET/revoke/revoke-all` `/credential-leases`),
the 404 => feature-off mapping, candidate building from an `auth.db` mcp-oauth
row / fake secret refs / fake github source, and `sync_credential_leases`
metadata mapping without material.
"""

from __future__ import annotations

import asyncio
import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from local_operator.remote_compute.cloud_client import CloudComputeClient, CLOUD_BASE_PATH
from local_operator.remote_compute.credential_lease_publish import (
    GITHUB_KEY,
    KIND_BEARER,
    KIND_REFRESH_CUSTODY,
    KIND_STATIC,
    LeaseCandidate,
    _github_candidates,
    build_candidates,
    format_lease_row,
    sync_credential_leases,
)
from local_operator.remote_compute.errors import RemoteComputeError


def _client(handler, *, token: str = "oauth-bearer-secret") -> CloudComputeClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    c = CloudComputeClient(client=http_client, base_url="https://api.radienthq.com")

    async def headers():
        return {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    c._headers = headers  # type: ignore[method-assign]
    return c


# -- owner client -----------------------------------------------------------


def test_put_credential_lease_method_path_body_and_omits_none_fields():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "lease_id": "cl_1",
                "key": "github",
                "kind": "static",
                "expires_at": "2027-01-01T00:00:00Z",
                "status": "synced",
            },
        )

    c = _client(handler)
    res = asyncio.run(
        c.put_credential_lease(
            key="github",
            kind="static",
            material={"access_token": "tok"},
            ttl_seconds=3600,
        )
    )
    assert seen["method"] == "PUT"
    assert seen["path"] == f"{CLOUD_BASE_PATH}/credential-leases"
    assert seen["body"] == {
        "key": "github",
        "kind": "static",
        "material": {"access_token": "tok"},
        "ttl_seconds": 3600,
    }
    for absent in ("label", "generation", "session_id", "source"):
        assert absent not in seen["body"]
    assert res["lease_id"] == "cl_1"


def test_put_credential_lease_sends_every_optional_field_when_set():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(200, json={"lease_id": "cl_2"})

    c = _client(handler)
    asyncio.run(
        c.put_credential_lease(
            key="secret:MY_TOKEN",
            kind="static",
            material={"access_token": "v"},
            ttl_seconds=900,
            label="Secret MY_TOKEN",
            generation=7,
            session_id="cloud-sess-1",
            source={"device_id": "d_abc", "device_name": "host", "app_version": "0.136"},
        )
    )
    body = seen["body"]
    assert body["label"] == "Secret MY_TOKEN"
    assert body["generation"] == 7
    assert body["session_id"] == "cloud-sess-1"
    assert body["source"]["device_id"] == "d_abc"


def test_list_revoke_and_revoke_all_use_expected_routes():
    calls: list[tuple[str, str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode() if request.content else ""
        calls.append((request.method, request.url.path, body))
        return httpx.Response(200, json={"leases": [], "ok": True})

    c = _client(handler)
    asyncio.run(c.list_credential_leases())
    asyncio.run(c.revoke_credential_lease("cl_9"))
    asyncio.run(c.revoke_all_credential_leases())
    assert calls[0] == ("GET", f"{CLOUD_BASE_PATH}/credential-leases", "")
    assert calls[1] == ("POST", f"{CLOUD_BASE_PATH}/credential-leases/cl_9/revoke", "{}")
    assert calls[2] == ("POST", f"{CLOUD_BASE_PATH}/credential-leases/revoke-all", "{}")


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.list_credential_leases(),
        lambda c: c.put_credential_lease(key="github", kind="static", material={}),
        lambda c: c.revoke_credential_lease("cl_9"),
        lambda c: c.revoke_all_credential_leases(),
    ],
)
def test_lease_routes_404_maps_to_feature_off(call):
    c = _client(lambda req: httpx.Response(404, json={"code": "not_found"}))
    with pytest.raises(RemoteComputeError) as ei:
        asyncio.run(call(c))
    assert ei.value.status == 404
    assert "credential leases are not enabled" in str(ei.value)


# -- publisher candidates -----------------------------------------------------


class _FakeStore:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def list_credentials(self, provider: str | None = None) -> list[Any]:
        return [r for r in self._rows if provider in (None, "mcp-oauth")]


def _mcp_row(url: str, data: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(identity_key=url, data=data)


def _discover(endpoint: str | None, revocation: str | None = None):
    async def discover(url: str):
        if endpoint is None:
            return None
        meta = SimpleNamespace(token_endpoint=endpoint, revocation_endpoint=revocation)
        return SimpleNamespace(oauth_metadata=meta)

    return discover


def _iso(moment: float) -> str:
    return (
        datetime.datetime.fromtimestamp(moment, tz=datetime.timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%SZ")
    )


def test_mcp_oauth_bearer_candidate_without_refresh_token(tmp_path: Path):
    url = "https://mcp.example.com/mcp"
    row = _mcp_row(
        url,
        {
            "tokens": {"access_token": "at-1", "token_type": "Bearer", "expires_in": 3600},
            "tokens_obtained_at": 1_700_000_000.0,
            "project_id": url,
        },
    )
    candidates = asyncio.run(
        build_candidates(
            config_dir=tmp_path,
            auth_store=_FakeStore([row]),
            discover=_discover("https://auth.example.com/token"),
            secret_names_fn=lambda root: [],
            read_secret_fn=lambda name, root: None,
            github_candidates_fn=lambda root: [],
        )
    )
    assert len(candidates) == 1
    c = candidates[0]
    assert c.key == f"mcp:{url}"
    assert c.kind == KIND_BEARER
    assert c.material["access_token"] == "at-1"
    assert c.material["expires_at"] == _iso(1_700_003_600.0)


def test_mcp_oauth_refresh_custody_candidate_when_client_registration_present(tmp_path: Path):
    url = "https://mcp.example.com/mcp"
    row = _mcp_row(
        url,
        {
            "tokens": {
                "access_token": "at-2",
                "refresh_token": "rt-2",
                "token_type": "Bearer",
                "scope": "read write",
                "expires_in": 600,
            },
            "tokens_obtained_at": 1_700_000_000.0,
            "client_info": {"client_id": "cid-1", "client_secret": "csec-1"},
            "project_id": url,
        },
    )
    candidates = asyncio.run(
        build_candidates(
            config_dir=tmp_path,
            auth_store=_FakeStore([row]),
            discover=_discover(
                "https://auth.example.com/token", "https://auth.example.com/revoke"
            ),
            secret_names_fn=lambda root: [],
            read_secret_fn=lambda name, root: None,
            github_candidates_fn=lambda root: [],
        )
    )
    assert len(candidates) == 1
    c = candidates[0]
    assert c.key == f"mcp:{url}"
    assert c.kind == KIND_REFRESH_CUSTODY
    assert c.material["refresh_token"] == "rt-2"
    assert c.material["access_token"] == "at-2"
    client = c.material["client"]
    assert client["id"] == "cid-1"
    assert client["secret"] == "csec-1"
    assert client["token_endpoint"] == "https://auth.example.com/token"
    assert client["revocation_endpoint"] == "https://auth.example.com/revoke"
    assert client["scope"] == "read write"


def test_mcp_oauth_without_discovered_endpoint_degrades_to_bearer(tmp_path: Path):
    url = "https://mcp.example.com/mcp"
    row = _mcp_row(
        url,
        {
            "tokens": {
                "access_token": "at-3",
                "refresh_token": "rt-3",
                "token_type": "Bearer",
            },
            "client_info": {"client_id": "cid-1"},
            "project_id": url,
        },
    )
    candidates = asyncio.run(
        build_candidates(
            config_dir=tmp_path,
            auth_store=_FakeStore([row]),
            discover=_discover(None),
            secret_names_fn=lambda root: [],
            read_secret_fn=lambda name, root: None,
            github_candidates_fn=lambda root: [],
        )
    )
    assert [c.kind for c in candidates] == [KIND_BEARER]
    assert candidates[0].material == {"access_token": "at-3"}


def test_mcp_oauth_row_without_usable_access_token_is_skipped(tmp_path: Path):
    url = "https://mcp.example.com/mcp"
    row = _mcp_row(
        url,
        {"tokens": {"token_type": "Bearer"}, "client_info": {"client_id": "cid-1"}},
    )
    candidates = asyncio.run(
        build_candidates(
            config_dir=tmp_path,
            auth_store=_FakeStore([row]),
            discover=_discover("https://auth.example.com/token"),
            secret_names_fn=lambda root: [],
            read_secret_fn=lambda name, root: None,
            github_candidates_fn=lambda root: [],
        )
    )
    assert candidates == []


def test_secret_refs_read_from_local_store_and_missing_skipped(tmp_path: Path):
    values = {"MY_TOKEN": "sekret-value"}
    candidates = asyncio.run(
        build_candidates(
            config_dir=tmp_path,
            auth_store=_FakeStore([]),
            discover=_discover(None),
            secret_names_fn=lambda root: ["MY_TOKEN", "MISSING"],
            read_secret_fn=lambda name, root: values.get(name),
            github_candidates_fn=lambda root: [],
        )
    )
    assert [c.key for c in candidates] == ["secret:MY_TOKEN"]
    assert candidates[0].kind == KIND_STATIC
    assert candidates[0].material == {"access_token": "sekret-value"}


def test_secret_refs_use_real_mcpdefs_enumeration_on_user_scope_mcp_json(tmp_path: Path):
    (tmp_path / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "demo": {
                        "command": "node",
                        "args": ["server.js"],
                        "env": {"API_TOKEN": "${DEMO_TOKEN}"},
                        "headers": {"Authorization": "Bearer ${DEMO_BEARER}"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    candidates = asyncio.run(
        build_candidates(
            config_dir=tmp_path,
            auth_store=_FakeStore([]),
            discover=_discover(None),
            read_secret_fn=lambda name, root: f"value-{name}",
            github_candidates_fn=lambda root: [],
        )
    )
    assert sorted(c.key for c in candidates) == ["secret:DEMO_BEARER", "secret:DEMO_TOKEN"]


def test_github_ladder_app_token_and_gh_candidates(tmp_path: Path, monkeypatch):
    from local_operator.network.credentials import github

    # GitHub App => refresh_custody with the app block.
    monkeypatch.setattr(github, "resolve_source", lambda root=None, *, home=None: github.SOURCE_APP)
    monkeypatch.setattr(
        github,
        "read_app_key",
        lambda root=None: SimpleNamespace(
            app_id="111", installation_id="222", private_key="-----BEGIN KEY-----"
        ),
    )
    app_candidates = _github_candidates(tmp_path)
    assert len(app_candidates) == 1
    assert app_candidates[0].key == GITHUB_KEY
    assert app_candidates[0].kind == KIND_REFRESH_CUSTODY
    assert app_candidates[0].material == {
        "app": {"app_id": "111", "installation_id": "222", "pem": "-----BEGIN KEY-----"}
    }

    # GITHUB_TOKEN-class PAT => static access token; expiry from token_check.
    monkeypatch.setattr(
        github, "resolve_source", lambda root=None, *, home=None: github.SOURCE_TOKEN
    )
    monkeypatch.setattr(github, "read_token_secret", lambda root=None, **kw: "ghp_pat")
    monkeypatch.setattr(
        github, "token_check", lambda root=None: {"result": "limited", "expires": "none"}
    )
    token_candidates = _github_candidates(tmp_path)
    assert [c.kind for c in token_candidates] == [KIND_STATIC]
    assert token_candidates[0].material == {"access_token": "ghp_pat"}

    # gh CLI login => static.
    monkeypatch.setattr(github, "resolve_source", lambda root=None, *, home=None: github.SOURCE_GH)
    monkeypatch.setattr(github, "read_gh_token", lambda home=None: "gho_cli")
    gh_candidates = _github_candidates(tmp_path)
    assert [c.kind for c in gh_candidates] == [KIND_STATIC]
    assert gh_candidates[0].material == {"access_token": "gho_cli"}

    # Nothing configured => no candidate.
    monkeypatch.setattr(github, "resolve_source", lambda root=None, *, home=None: "")
    assert _github_candidates(tmp_path) == []


# -- sync --------------------------------------------------------------------


class _RecordingClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def put_credential_lease(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        n = len(self.calls)
        return {
            "lease_id": f"cl_{n}",
            "key": kwargs["key"],
            "kind": kwargs["kind"],
            "expires_at": "2027-01-01T00:00:00Z",
            "material_version": 1,
            "status": "synced",
        }


def test_sync_puts_each_candidate_and_returns_metadata_rows_only(tmp_path: Path):
    url = "https://mcp.example.com/mcp"
    store = _FakeStore(
        [
            _mcp_row(
                url,
                {
                    "tokens": {"access_token": "at-sync", "token_type": "Bearer"},
                    "project_id": url,
                },
            )
        ]
    )
    client = _RecordingClient()
    rows = asyncio.run(
        sync_credential_leases(
            client,  # type: ignore[arg-type]
            config_dir=tmp_path,
            auth_store=store,
            discover=_discover(None),
            secret_names_fn=lambda root: ["MY_TOKEN"],
            read_secret_fn=lambda name, root: "secret-value",
            github_candidates_fn=lambda root: [
                LeaseCandidate(
                    key="github",
                    kind=KIND_STATIC,
                    label="GitHub token",
                    material={"access_token": "ghp_x"},
                )
            ],
            ttl_seconds=3600,
        )
    )
    assert [c["key"] for c in client.calls] == [f"mcp:{url}", "secret:MY_TOKEN", "github"]
    for call in client.calls:
        assert call["ttl_seconds"] == 3600
        assert call["source"]["device_name"]
        assert call["source"]["device_id"]
        assert "app_version" in call["source"]
    assert [r["action"] for r in rows] == ["published", "published", "published"]
    assert [r["lease_id"] for r in rows] == ["cl_1", "cl_2", "cl_3"]
    blob = json.dumps(rows)
    assert "secret-value" not in blob
    assert "at-sync" not in blob
    assert "ghp_x" not in blob
    assert "material" not in rows[0]


def test_sync_keys_filter_and_missing_key_row(tmp_path: Path):
    client = _RecordingClient()
    rows = asyncio.run(
        sync_credential_leases(
            client,  # type: ignore[arg-type]
            config_dir=tmp_path,
            keys=["github", "secret:MISSING"],
            auth_store=_FakeStore([]),
            discover=_discover(None),
            secret_names_fn=lambda root: [],
            read_secret_fn=lambda name, root: None,
            github_candidates_fn=lambda root: [
                LeaseCandidate(
                    key="github",
                    kind=KIND_STATIC,
                    label="GitHub token",
                    material={"access_token": "ghp_x"},
                )
            ],
        )
    )
    assert [c["key"] for c in client.calls] == ["github"]
    assert {"key": "secret:MISSING", "kind": "", "action": "no_local_credential"} in rows
    assert any(r["key"] == "github" and r["action"] == "published" for r in rows)


def test_sync_404_raises_credential_leases_not_enabled(tmp_path: Path):
    c = _client(lambda req: httpx.Response(404, json={"code": "not_found"}))

    def github_fn(root: Path) -> list[LeaseCandidate]:
        return [
            LeaseCandidate(
                key="github",
                kind=KIND_STATIC,
                label="GitHub token",
                material={"access_token": "ghp_x"},
            )
        ]

    with pytest.raises(RemoteComputeError) as ei:
        asyncio.run(
            sync_credential_leases(
                c,
                config_dir=tmp_path,
                auth_store=_FakeStore([]),
                discover=_discover(None),
                secret_names_fn=lambda root: [],
                read_secret_fn=lambda name, root: None,
                github_candidates_fn=github_fn,
            )
        )
    assert ei.value.status == 404
    assert "credential leases are not enabled" in str(ei.value)


def test_candidate_repr_and_row_line_never_carry_material():
    candidate = LeaseCandidate(
        key="secret:MY_TOKEN",
        kind=KIND_STATIC,
        label="Secret MY_TOKEN",
        material={"access_token": "sekret-value"},
    )
    assert "sekret-value" not in repr(candidate)
    line = format_lease_row(
        {
            "key": "secret:MY_TOKEN",
            "kind": KIND_STATIC,
            "action": "published",
            "lease_id": "cl_1",
            "expires_at": "2027-01-01T00:00:00Z",
        }
    )
    assert "key=secret:MY_TOKEN" in line
    assert "kind=static" in line
    assert "action=published" in line
    assert "lease_id=cl_1" in line
    assert "expires_at=2027-01-01T00:00:00Z" in line
