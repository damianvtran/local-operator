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

from local_operator.remote_compute.cloud_client import (
    CLOUD_BASE_PATH,
    CloudComputeClient,
)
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
from local_operator.remote_compute.errors import (
    InvalidRequest,
    RemoteComputeError,
    RunNotFound,
)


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
def test_lease_routes_404_unavailable_code_maps_to_feature_off(call):
    c = _client(lambda req: httpx.Response(404, json={"code": "credential_lease_unavailable"}))
    with pytest.raises(RemoteComputeError) as ei:
        asyncio.run(call(c))
    assert ei.value.status == 404
    assert "credential leases are not enabled" in str(ei.value)
    assert ei.value.code == "credential_lease_unavailable"


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.list_credential_leases(),
        lambda c: c.put_credential_lease(key="github", kind="static", material={}),
        lambda c: c.revoke_credential_lease("cl_9"),
        lambda c: c.revoke_all_credential_leases(),
    ],
)
def test_lease_routes_plain_404_stays_not_found(call):
    # S-5: a 404 for an unknown/cross-account lease id is NOT the feature-off
    # answer; only code `credential_lease_unavailable` is.
    c = _client(lambda req: httpx.Response(404, json={"code": "not_found"}))
    with pytest.raises(RemoteComputeError) as ei:
        asyncio.run(call(c))
    assert isinstance(ei.value, RunNotFound)
    assert ei.value.status == 404
    assert "credential leases are not enabled" not in str(ei.value)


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
    return datetime.datetime.fromtimestamp(moment, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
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
            discover=_discover("https://auth.example.com/token", "https://auth.example.com/revoke"),
            secret_names_fn=lambda root: [],
            read_secret_fn=lambda name, root: None,
            github_candidates_fn=lambda root: [],
        )
    )
    assert len(candidates) == 1
    c = candidates[0]
    assert c.key == f"mcp:{url}"
    # Without --custody only the bearer payload is publishable: the refresh
    # token and client secret never leave the device in a plain sync.
    assert c.kind == KIND_BEARER
    assert c.material["access_token"] == "at-2"
    assert c.material["scope"] == "read write"
    assert "refresh_token" not in c.material
    assert "client" not in c.material
    assert c.for_publish(custody=False) == (KIND_BEARER, c.material)
    # Custody is an explicit per-key opt-in; the full payload lives apart.
    published = c.for_publish(custody=True)
    assert published is not None
    kind, material = published
    assert kind == KIND_REFRESH_CUSTODY
    assert material is c.custody_material
    assert material["refresh_token"] == "rt-2"
    assert material["access_token"] == "at-2"
    client = material["client"]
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
    # A GitHub App has only custodial material: not publishable without --custody.
    assert app_candidates[0].material == {}
    assert app_candidates[0].for_publish(custody=False) is None
    app_custody = app_candidates[0].custody_material
    assert isinstance(app_custody, dict)
    app_block = app_custody["app"]
    assert app_block["app_id"] == "111"
    assert app_block["installation_id"] == "222"
    assert app_block["pem"]
    assert app_candidates[0].for_publish(custody=True) == (
        KIND_REFRESH_CUSTODY,
        app_custody,
    )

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
            select_all=True,
            ttl_seconds=3600,
        )
    )
    assert [c["key"] for c in client.calls] == [f"mcp:{url}", "secret:MY_TOKEN", "github"]
    assert [c["kind"] for c in client.calls] == [KIND_BEARER, KIND_STATIC, KIND_STATIC]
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
    c = _client(lambda req: httpx.Response(404, json={"code": "credential_lease_unavailable"}))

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
                keys=["github"],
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


def test_mcp_oauth_refresh_without_access_token_is_custody_only(tmp_path: Path):
    url = "https://mcp.example.com/mcp"
    row = _mcp_row(
        url,
        {
            "tokens": {"refresh_token": "rt-only", "token_type": "Bearer"},
            "client_info": {"client_id": "cid-1"},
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
    assert c.kind == KIND_BEARER
    assert c.material == {}
    assert c.for_publish(custody=False) is None
    published = c.for_publish(custody=True)
    assert published is not None
    kind, material = published
    assert kind == KIND_REFRESH_CUSTODY
    assert material["refresh_token"] == "rt-only"


# -- S-1: explicit selection + custody opt-in ---------------------------------


class _RecordingAuthStore(_FakeStore):
    """Fake auth store that records each `list_credentials` call's argument."""

    def __init__(self, rows: list[Any]) -> None:
        super().__init__(rows)
        self.requested: list[str | None] = []

    def list_credentials(self, provider: str | None = None) -> list[Any]:
        self.requested.append(provider)
        return super().list_credentials(provider)


def _sync_seams(candidates: list[LeaseCandidate]):
    """Seams that ignore the host stores and return exactly ``candidates``."""
    return {
        "auth_store": _FakeStore([]),
        "discover": _discover(None),
        "secret_names_fn": lambda root: [],
        "read_secret_fn": lambda name, root: None,
        "github_candidates_fn": lambda root: list(candidates),
    }


def test_sync_without_selection_puts_nothing(tmp_path: Path):
    client = _RecordingClient()
    candidates = [
        LeaseCandidate(
            key="github",
            kind=KIND_STATIC,
            label="GitHub token",
            material={"access_token": "ghp_x"},
        )
    ]
    rows = asyncio.run(
        sync_credential_leases(
            client,  # type: ignore[arg-type]
            config_dir=tmp_path,
            **_sync_seams(candidates),
        )
    )
    assert rows == []
    assert client.calls == []


def test_sync_key_only_publishes_only_the_selected_key(tmp_path: Path):
    client = _RecordingClient()
    candidates = [
        LeaseCandidate(
            key="github",
            kind=KIND_STATIC,
            label="GitHub token",
            material={"access_token": "ghp_x"},
        ),
        LeaseCandidate(
            key="secret:OTHER",
            kind=KIND_STATIC,
            label="Secret OTHER",
            material={"access_token": "other-value"},
        ),
    ]
    rows = asyncio.run(
        sync_credential_leases(
            client,  # type: ignore[arg-type]
            config_dir=tmp_path,
            keys=["github"],
            **_sync_seams(candidates),
        )
    )
    assert [c["key"] for c in client.calls] == ["github"]
    assert [r["key"] for r in rows] == ["github"]


def test_sync_custody_opt_in_only_for_named_key(tmp_path: Path):
    url = "https://mcp.example.com/mcp"
    row = _mcp_row(
        url,
        {
            "tokens": {
                "access_token": "at-cust",
                "refresh_token": "rt-cust",
                "token_type": "Bearer",
                "expires_in": 600,
            },
            "tokens_obtained_at": 1_700_000_000.0,
            "client_info": {"client_id": "cid-1", "client_secret": "csec-1"},
            "project_id": url,
        },
    )
    key = f"mcp:{url}"

    # Without --custody: bearer only; refresh token / client secret absent.
    client = _RecordingClient()
    asyncio.run(
        sync_credential_leases(
            client,  # type: ignore[arg-type]
            config_dir=tmp_path,
            keys=[key],
            auth_store=_RecordingAuthStore([row]),
            discover=_discover("https://auth.example.com/token"),
            secret_names_fn=lambda root: [],
            read_secret_fn=lambda name, root: None,
            github_candidates_fn=lambda root: [],
        )
    )
    assert len(client.calls) == 1
    assert client.calls[0]["kind"] == KIND_BEARER
    assert "refresh_token" not in client.calls[0]["material"]
    assert "client" not in client.calls[0]["material"]
    assert "csec-1" not in json.dumps(client.calls[0]["material"])
    assert "rt-cust" not in json.dumps(client.calls[0]["material"])

    # With --custody <key>: full refresh_custody payload.
    client2 = _RecordingClient()
    asyncio.run(
        sync_credential_leases(
            client2,  # type: ignore[arg-type]
            config_dir=tmp_path,
            keys=[key],
            custody_keys=[key],
            auth_store=_RecordingAuthStore([row]),
            discover=_discover("https://auth.example.com/token"),
            secret_names_fn=lambda root: [],
            read_secret_fn=lambda name, root: None,
            github_candidates_fn=lambda root: [],
        )
    )
    assert len(client2.calls) == 1
    assert client2.calls[0]["kind"] == KIND_REFRESH_CUSTODY
    mat = client2.calls[0]["material"]
    assert mat["refresh_token"] == "rt-cust"
    assert mat["client"]["id"] == "cid-1"
    assert mat["client"]["secret"] == "csec-1"
    assert mat["client"]["token_endpoint"] == "https://auth.example.com/token"


def test_sync_custody_on_key_without_refresh_material_errors_naming_key(tmp_path: Path):
    client = _RecordingClient()
    candidates = [
        LeaseCandidate(
            key="github",
            kind=KIND_STATIC,
            label="GitHub token",
            material={"access_token": "ghp_x"},
        )
    ]
    with pytest.raises(InvalidRequest) as ei:
        asyncio.run(
            sync_credential_leases(
                client,  # type: ignore[arg-type]
                config_dir=tmp_path,
                keys=["github"],
                custody_keys=["github"],
                **_sync_seams(candidates),
            )
        )
    assert "github" in str(ei.value)
    assert client.calls == []


def test_sync_github_app_skipped_without_custody_and_published_with_custody(tmp_path: Path):
    app = LeaseCandidate(
        key=GITHUB_KEY,
        kind=KIND_REFRESH_CUSTODY,
        label="GitHub App",
        material={},
        custody_material={"app": {"app_id": "111", "installation_id": "222", "pem": "fake-pem"}},
    )
    client = _RecordingClient()
    rows = asyncio.run(
        sync_credential_leases(
            client,  # type: ignore[arg-type]
            config_dir=tmp_path,
            keys=[GITHUB_KEY],
            **_sync_seams([app]),
        )
    )
    assert client.calls == []
    assert rows == [
        {
            "key": GITHUB_KEY,
            "kind": KIND_REFRESH_CUSTODY,
            "label": "GitHub App",
            "action": "skipped_requires_custody",
        }
    ]

    client2 = _RecordingClient()
    rows2 = asyncio.run(
        sync_credential_leases(
            client2,  # type: ignore[arg-type]
            config_dir=tmp_path,
            keys=[GITHUB_KEY],
            custody_keys=[GITHUB_KEY],
            **_sync_seams([app]),
        )
    )
    assert len(client2.calls) == 1
    assert client2.calls[0]["kind"] == KIND_REFRESH_CUSTODY
    assert client2.calls[0]["material"] == app.custody_material
    assert rows2[0]["action"] == "published"


# -- REV-2: CLI command dispatch ----------------------------------------------


class _FakeCliCloudClient:
    instance: "_FakeCliCloudClient | None" = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        type(self).instance = self
        self.calls: list[tuple[str, Any]] = []
        self.list_payload: dict[str, Any] = {
            "leases": [
                {
                    "lease_id": "cl_list_1",
                    "key": "github",
                    "kind": KIND_STATIC,
                    "status": "synced",
                    "expires_at": "2027-01-01T00:00:00Z",
                }
            ]
        }
        self.revoke_payload: dict[str, Any] = {
            "lease_id": "cl_rev_1",
            "key": "github",
            "kind": KIND_STATIC,
            "status": "revoked",
            "expires_at": "2027-01-01T00:00:00Z",
        }
        self.revoke_all_payload: dict[str, Any] = {"revoked": 2}

    async def list_credential_leases(self) -> dict[str, Any]:
        self.calls.append(("list", None))
        return self.list_payload

    async def revoke_credential_lease(self, lease_id: str) -> dict[str, Any]:
        self.calls.append(("revoke", lease_id))
        return self.revoke_payload

    async def revoke_all_credential_leases(self) -> dict[str, Any]:
        self.calls.append(("revoke_all", None))
        return self.revoke_all_payload

    async def put_credential_lease(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("put", kwargs))
        return {"lease_id": "cl_put", "key": kwargs["key"], "kind": kwargs["kind"]}

    async def aclose(self) -> None:
        self.calls.append(("aclose", None))


def _patch_cli(monkeypatch: pytest.MonkeyPatch, *, login: bool = True) -> None:
    from local_operator.remote_compute import cloud_client as cloud_client_mod
    from local_operator.remote_compute import credential_lease_publish as publish_mod

    _FakeCliCloudClient.instance = None
    # The command imports the class at module scope in the publish module and
    # has_radient_login from cloud_client at call time: patch both seams.
    monkeypatch.setattr(cloud_client_mod, "CloudComputeClient", _FakeCliCloudClient)
    monkeypatch.setattr(publish_mod, "CloudComputeClient", _FakeCliCloudClient)
    monkeypatch.setattr(cloud_client_mod, "has_radient_login", lambda *a, **k: login)


def _cli_args(**kwargs: Any) -> SimpleNamespace:
    base = {
        "cloud_credentials_command": None,
        "keys": None,
        "all_candidates": False,
        "custody_keys": None,
        "ttl_seconds": None,
        "lease_id": "",
    }
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_cli_no_radient_login_path(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from local_operator.remote_compute.credential_lease_publish import (
        cloud_credentials_command,
    )

    _patch_cli(monkeypatch, login=False)
    rc = cloud_credentials_command(_cli_args(cloud_credentials_command="list"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "Sign in with Radient" in err


def test_cli_list_prints_lease_rows(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from local_operator.remote_compute.credential_lease_publish import (
        cloud_credentials_command,
    )

    _patch_cli(monkeypatch)
    rc = cloud_credentials_command(_cli_args(cloud_credentials_command="list"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "key=github" in out
    assert "action=synced" in out
    assert "lease_id=cl_list_1" in out
    assert _FakeCliCloudClient.instance is not None
    assert ("list", None) in _FakeCliCloudClient.instance.calls
    assert ("aclose", None) in _FakeCliCloudClient.instance.calls


def test_cli_sync_requires_selection_and_puts_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from local_operator.remote_compute import credential_lease_publish as publish_mod
    from local_operator.remote_compute.credential_lease_publish import (
        cloud_credentials_command,
    )

    _patch_cli(monkeypatch)
    called: list[Any] = []

    async def fake_sync(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        called.append((args, kwargs))
        return []

    async def fake_build(**kwargs: Any) -> list[LeaseCandidate]:
        return [
            LeaseCandidate(
                key="github",
                kind=KIND_STATIC,
                label="GitHub token",
                material={"access_token": "ghp_never_printed"},
            )
        ]

    monkeypatch.setattr(publish_mod, "sync_credential_leases", fake_sync)
    monkeypatch.setattr(publish_mod, "build_candidates", fake_build)

    rc = cloud_credentials_command(_cli_args(cloud_credentials_command="sync"))
    captured = capsys.readouterr()
    assert rc == 2
    assert called == []
    # No API client was even constructed: a bare sync PUTs nothing.
    assert _FakeCliCloudClient.instance is None
    assert "key=github kind=static label=GitHub token" in captured.out
    assert "ghp_never_printed" not in captured.out
    assert "ghp_never_printed" not in captured.err
    assert "--key" in captured.err and "--all" in captured.err


def test_cli_sync_key_and_all_and_custody_dispatch(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from local_operator.remote_compute import credential_lease_publish as publish_mod
    from local_operator.remote_compute.credential_lease_publish import (
        cloud_credentials_command,
    )

    _patch_cli(monkeypatch)
    calls: list[dict[str, Any]] = []

    async def fake_sync(client: Any, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append(kwargs)
        rows = []
        for key in kwargs.get("keys") or ["github", "secret:MY_TOKEN"]:
            rows.append(
                {
                    "key": key,
                    "kind": KIND_STATIC,
                    "action": "published",
                    "lease_id": "cl_put",
                    "expires_at": "2027-01-01T00:00:00Z",
                }
            )
        if kwargs.get("keys") == ["github"] and kwargs.get("custody_keys") == ["github"]:
            pass
        return rows

    monkeypatch.setattr(publish_mod, "sync_credential_leases", fake_sync)

    rc = cloud_credentials_command(
        _cli_args(
            cloud_credentials_command="sync",
            keys=["github"],
            custody_keys=["github"],
            ttl_seconds=1800,
        )
    )
    assert rc == 0
    assert calls[-1] == {
        "keys": ["github"],
        "select_all": False,
        "custody_keys": ["github"],
        "ttl_seconds": 1800,
    }
    assert "key=github" in capsys.readouterr().out

    rc = cloud_credentials_command(_cli_args(cloud_credentials_command="sync", all_candidates=True))
    assert rc == 0
    assert calls[-1] == {
        "keys": None,
        "select_all": True,
        "custody_keys": None,
        "ttl_seconds": None,
    }
    out = capsys.readouterr().out
    assert "key=github" in out and "key=secret:MY_TOKEN" in out


def test_cli_sync_reports_skipped_custody_candidate_on_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from local_operator.remote_compute import credential_lease_publish as publish_mod
    from local_operator.remote_compute.credential_lease_publish import (
        cloud_credentials_command,
    )

    _patch_cli(monkeypatch)

    async def fake_sync(client: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "key": GITHUB_KEY,
                "kind": KIND_REFRESH_CUSTODY,
                "label": "GitHub App",
                "action": "skipped_requires_custody",
            }
        ]

    monkeypatch.setattr(publish_mod, "sync_credential_leases", fake_sync)
    rc = cloud_credentials_command(_cli_args(cloud_credentials_command="sync", keys=[GITHUB_KEY]))
    captured = capsys.readouterr()
    assert rc == 0
    assert "action=skipped_requires_custody" in captured.out
    assert "--custody github" in captured.err


def test_cli_revoke_and_revoke_all_dispatch(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from local_operator.remote_compute.credential_lease_publish import (
        cloud_credentials_command,
    )

    _patch_cli(monkeypatch)
    rc = cloud_credentials_command(
        _cli_args(cloud_credentials_command="revoke", lease_id="cl_rev_1")
    )
    assert rc == 0
    instance = _FakeCliCloudClient.instance
    assert instance is not None
    assert ("revoke", "cl_rev_1") in instance.calls
    assert "action=revoked" in capsys.readouterr().out

    rc = cloud_credentials_command(_cli_args(cloud_credentials_command="revoke-all"))
    assert rc == 0
    # Each command builds its own client, so re-read the latest instance.
    instance_all = _FakeCliCloudClient.instance
    assert instance_all is not None
    assert ("revoke_all", None) in instance_all.calls
    assert "action=revoked_all" in capsys.readouterr().out


def test_cli_parser_custody_and_selection_flags() -> None:
    from local_operator.cli import build_cli_parser

    parser = build_cli_parser()
    args = parser.parse_args(
        ["cloud", "credentials", "sync", "--key", "github", "--custody", "github"]
    )
    assert args.keys == ["github"]
    assert args.custody_keys == ["github"]
    assert args.all_candidates is False
    bare = parser.parse_args(["cloud", "credentials", "sync"])
    assert bare.keys is None and bare.custody_keys is None and bare.all_candidates is False
    all_args = parser.parse_args(["cloud", "credentials", "sync", "--all"])
    assert all_args.all_candidates is True
