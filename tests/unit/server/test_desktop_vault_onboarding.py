"""Exercise the actual Desktop route and OAuth store with a synthetic Radient wire."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
import requests
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from local_operator.config import ConfigManager
from local_operator.env import DEFAULT_RADIENT_API_BASE_URL
from local_operator.providers.auth_store import AuthStore
from local_operator.server.dependencies import get_config_manager
from local_operator.server.routes import desktop_team_bridge, vault_onboarding
from local_operator.team_bridge.store import Store
from local_operator.vault_agent import auto
from local_operator.vault_agent import eligibility as vault
from local_operator.vault_agent import native_grants, trust
from tests.unit.vault_agent._v21_harness import TENANT_V2, FixtureAuthority
from tests.unit.vault_agent.test_eligibility import _enroll_fixture_device
from tests.unit.vault_agent.test_native_grants import _commit, _grant

PATH = "/v1/desktop/vault/onboarding"
GUIDED = "/vaults/status/guided-readiness"
ACCOUNT = "fa000000-0000-4000-8000-000000000001"
OTHER_ACCOUNT = "acc_someone_else"
TENANT = TENANT_V2
OTHER_TENANT = "00000000-0000-4000-8000-000000000002"
FOREIGN_TENANT = "00000000-0000-4000-8000-000000000003"
BEARER = "synthetic-vault-person-token"
DESKTOP = "synthetic-desktop-bearer"


def membership(tenant: str, *, plan="active", source="paid", state="active") -> dict[str, Any]:
    return {
        "tenant_id": tenant,
        "tenant_name": "Engineering" if tenant == TENANT else "Design",
        "role": "member",
        "is_home": tenant == TENANT,
        "status": state,
        "plan": {"status": plan, "entitlement_source": source},
    }


def native_status(tenant: str, state="enabled", eligible: Any = True) -> dict[str, Any]:
    # This is the tenant-scoped production status shape: custody need not repeat
    # the tenant, since the exact one organization row supplies that binding.
    return {
        "api_version": "radient-vault-api-v1",
        "organizations": [{"tenant_id": tenant, "eligible": eligible, "tenant_state": state}],
        "custody": {
            "generation": 2,
            "human_auth_mode": "console_session",
            "assertion_required": False,
        },
        "delegations_available": False,
        "private_upstream_metadata": "not in the Desktop contract",
    }


class RadientWire:
    def __init__(self) -> None:
        self.profile: dict[str, Any] = {
            "account": {"id": ACCOUNT, "email": "not-in-the-response@example.test"},
            "identity": {"account_id": ACCOUNT},
            "memberships": [membership(TENANT)],
        }
        self.profile_status = 200
        self.status: dict[str, Any] = native_status(TENANT)
        self.status_error: int | Exception | None = None
        self.guided: bytes | None = None
        self.retry_after: str | None = None
        self.calls: list[tuple[str, str | None]] = []

    def request(self, session: requests.Session, method: str, url: str, **kwargs: Any):
        assert method == "GET" and kwargs["allow_redirects"] is False
        assert session.trust_env is False
        assert kwargs["headers"]["Authorization"] == f"Bearer {BEARER}"
        assert "no-cache" in kwargs["headers"]["Cache-Control"]
        assert url.startswith(DEFAULT_RADIENT_API_BASE_URL + "/")
        path = url.removeprefix(DEFAULT_RADIENT_API_BASE_URL)
        tenant = (kwargs.get("params") or {}).get("tenant_id")
        self.calls.append((path, tenant))
        response = requests.Response()
        response.url = url
        assert kwargs.get("json") is None and kwargs.get("data") is None
        if self.retry_after is not None:
            response.headers["Retry-After"] = self.retry_after
        if path == "/me":
            assert tenant is None
            # A response cookie is not an allowed authentication input for status.
            session.cookies.set("console-session", "must-not-be-forwarded")
            response.status_code = self.profile_status
            response._content = json.dumps({"result": self.profile}).encode()
        else:
            assert path == (GUIDED if self.guided is not None else "/vaults/status")
            assert tenant is not None and kwargs["params"] == {"tenant_id": tenant}
            assert not session.cookies
            if isinstance(self.status_error, Exception):
                raise self.status_error
            response.status_code = self.status_error or 200
            response._content = (
                self.guided if self.guided is not None else json.dumps(self.status).encode()
            )
        return response


def _do_not_use(*args: Any, **kwargs: Any) -> None:
    pytest.fail("Onboarding touched a legacy, mutation, refresh or mesh path")


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> RadientWire:
    wire = RadientWire()

    def dispatch(session: requests.Session, method: str, url: str, **kwargs: Any):
        return wire.request(session, method, url, **kwargs)

    monkeypatch.setattr(requests.Session, "request", dispatch)
    monkeypatch.setattr(Store, "active_owner_readonly", _do_not_use)
    monkeypatch.setattr(desktop_team_bridge, "_desktop_vault_client", _do_not_use)
    monkeypatch.setattr(AuthStore, "_ensure_oauth_fresh", _do_not_use)
    # The fixture writes synthetic rows before the GET; keep that WRITE from
    # waking tunnel services, while the assertions below guard the actual read.
    monkeypatch.setattr(AuthStore, "_rearm_parked_tunnel_login", lambda *args, **kwargs: None)
    monkeypatch.setenv("RADIENT_API_KEY", "synthetic-env-key")
    monkeypatch.setenv("RADIENT_API_BASE_URL", DEFAULT_RADIENT_API_BASE_URL)
    return wire


@pytest_asyncio.fixture
async def desktop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[AsyncClient]:
    cfg = ConfigManager(config_dir=tmp_path)
    app = FastAPI()
    app.include_router(desktop_team_bridge.router)
    app.dependency_overrides[get_config_manager] = lambda: cfg
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", DESKTOP)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {DESKTOP}"},
    ) as client:
        yield client


def save_login(tmp_path: Path, **changes: Any) -> None:
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": BEARER,
                "refresh": "synthetic-rotating-token",
                "expires": int(time.time() * 1000) + 3_600_000,
                "account_id": ACCOUNT,
                "api_endpoint": DEFAULT_RADIENT_API_BASE_URL,
                **changes,
            },
        )
    finally:
        store.close()


@pytest.fixture
def signed_in(wire: RadientWire, tmp_path: Path) -> None:
    save_login(tmp_path)


async def read(client: AsyncClient, tenant: str | None = None, account: str = ACCOUNT) -> Response:
    params = {"expected_account_id": account}
    if tenant is not None:
        params["tenant_id"] = tenant
    response = await client.get(PATH, params=params)
    assert response.headers["Cache-Control"] == "no-store"
    return response


def files(root: Path) -> dict[Path, bytes | Path | None]:
    # A byte-only snapshot misses changes to broken links and empty directories.
    return {
        p.relative_to(root): (
            p.readlink() if p.is_symlink() else p.read_bytes() if p.is_file() else None
        )
        for p in root.rglob("*")
    }


def test_onboarding_access_log_omits_even_rejected_query_data() -> None:
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        "",
        0,
        '%s - "%s %s HTTP/%s" %d',
        (
            "127.0.0.1",
            "GET",
            f"{PATH}?expected_account_id={ACCOUNT}&bad={OTHER_TENANT}",
            "1.1",
            422,
        ),
        None,
    )
    assert logging.getLogger("uvicorn.access").filter(record)
    assert record.getMessage() == f'127.0.0.1 - "GET {PATH} HTTP/1.1" 422'


def test_documented_onboarding_contract_matches_the_generated_route() -> None:
    app = FastAPI()
    app.include_router(desktop_team_bridge.router)
    live = app.openapi()
    path = Path(__file__).resolve().parents[3] / "docs" / "openapi.json"
    documented = json.loads(path.read_text(encoding="utf-8"))
    assert documented["paths"][PATH] == live["paths"][PATH]
    result = vault_onboarding.VaultOnboardingResult.__name__
    guided_result = vault_onboarding.VaultGuidedOnboardingResult.__name__
    for key in (
        f"CRUDResponse_{result}_",
        result,
        "VaultOnboardingWorkspace",
        f"CRUDResponse_{guided_result}_",
        guided_result,
    ):
        assert documented["components"]["schemas"][key] == live["components"]["schemas"][key]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("plan", "source"), [("active", "paid"), ("past_due", "paid"), ("active", "trial")]
)
async def test_sole_verified_team_does_not_need_bridge_or_enroll(
    desktop: AsyncClient,
    wire: RadientWire,
    signed_in: None,
    tmp_path: Path,
    plan: str,
    source: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire.profile["memberships"] = [membership(TENANT, plan=plan, source=source)]
    select = AuthStore.get_oauth_access
    selections = []

    async def count_selection(store, provider, **kwargs):
        selections.append((provider, kwargs))
        return await select(store, provider, **kwargs)

    monkeypatch.setattr(AuthStore, "get_oauth_access", count_selection)
    before = files(tmp_path)
    response = await read(desktop)
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {
        "version": 1,
        "account_id": ACCOUNT,
        "workspaces": [{"tenant_id": TENANT, "name": "Engineering"}],
        "tenant_id": TENANT,
        "state": "enroll_required",
        "setup": "identity_binding_unavailable",
    }
    assert wire.calls == [("/me", None), ("/vaults/status", TENANT)]
    assert selections == [("radient", {"local_oauth_only": True})]
    assert files(tmp_path) == before
    assert not vault.vault_dir(tmp_path).exists()


@pytest.mark.asyncio
async def test_browser_trial_return_uses_fresh_effective_memberships(
    desktop: AsyncClient,
    wire: RadientWire,
    signed_in: None,
    tmp_path: Path,
) -> None:
    wire.profile["memberships"] = [membership(TENANT, plan="none", source="none")]
    before = files(tmp_path)
    not_started = (await read(desktop)).json()["result"]
    assert not_started["state"] == "unavailable" and not_started["workspaces"] == []
    assert wire.calls == [("/me", None)]

    # The browser has completed the trial on the service. A second foreground
    # read must use the new effective plan, not refresh or consult a local cache.
    wire.profile["memberships"] = [membership(TENANT, source="trial")]
    assert (await read(desktop)).json()["result"]["state"] == "enroll_required"
    assert wire.calls == [("/me", None), ("/me", None), ("/vaults/status", TENANT)]
    assert files(tmp_path) == before


@pytest.mark.asyncio
async def test_multiple_teams_require_verified_selection_and_foreign_is_opaque(
    desktop: AsyncClient,
    wire: RadientWire,
    signed_in: None,
) -> None:
    wire.profile["memberships"] = [
        membership(TENANT, source="trial"),
        membership(OTHER_TENANT),
        membership(FOREIGN_TENANT, plan="canceled", source="none"),
    ]
    select = (await read(desktop)).json()["result"]
    assert select["state"] == "select_workspace" and select["tenant_id"] is None
    assert [row["tenant_id"] for row in select["workspaces"]] == [TENANT, OTHER_TENANT]
    denied = await read(desktop, FOREIGN_TENANT)
    outsider = await read(desktop, "10000000-0000-4000-8000-000000000003")
    assert denied.status_code == outsider.status_code == 404
    assert (
        denied.json()
        == outsider.json()
        == {"detail": {"code": "not_found", "message": "Workspace not found"}}
    )
    assert wire.calls == [("/me", None)] * 3

    wire.status = native_status(OTHER_TENANT)
    selected = (await read(desktop, OTHER_TENANT)).json()["result"]
    assert selected["state"] == "enroll_required" and selected["tenant_id"] == OTHER_TENANT
    assert wire.calls[-2:] == [("/me", None), ("/vaults/status", OTHER_TENANT)]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["missing", "api_key", "expired", "borrowed", "foreign_issuer"])
async def test_requires_current_local_oauth_without_fallback(
    desktop: AsyncClient,
    wire: RadientWire,
    tmp_path: Path,
    kind: str,
) -> None:
    if kind == "api_key":
        save_login(tmp_path, type="api_key", key="synthetic-application-key")
    elif kind == "expired":
        save_login(tmp_path, expires=1)
    elif kind == "borrowed":
        save_login(tmp_path, mesh_origin={"owner": "other-device"})
    elif kind == "foreign_issuer":
        save_login(tmp_path, api_endpoint="https://noncanonical.example.test/v1")
    before = files(tmp_path)
    response = await read(desktop)
    assert response.status_code == 401 and response.json()["detail"]["code"] == "signin_required"
    assert wire.calls == [] and files(tmp_path) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("on_wire_mismatch", [False, True])
async def test_account_must_match_both_verified_ids(
    desktop: AsyncClient,
    wire: RadientWire,
    signed_in: None,
    on_wire_mismatch: bool,
) -> None:
    if on_wire_mismatch:
        wire.profile["account"]["id"] = OTHER_ACCOUNT
    response = await read(desktop, account=ACCOUNT if on_wire_mismatch else OTHER_ACCOUNT)
    assert response.status_code == 409 and response.json()["detail"]["code"] == "account_changed"
    assert OTHER_ACCOUNT not in response.text and ACCOUNT not in response.text
    assert wire.calls == [("/me", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["401", "302", "503", "missing", "duplicate", "malformed"])
async def test_unverified_entitlement_never_reaches_vault(
    desktop: AsyncClient,
    wire: RadientWire,
    signed_in: None,
    failure: str,
) -> None:
    if failure.isdigit():
        wire.profile_status = int(failure)
    elif failure == "missing":
        del wire.profile["memberships"]
    elif failure == "duplicate":
        wire.profile["memberships"] *= 2
    else:
        wire.profile["memberships"][0]["plan"]["status"] = ["active"]
    response = await read(desktop)
    assert response.status_code == (401 if failure == "401" else 502), response.text
    assert "result" not in response.json() and wire.calls == [("/me", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["non_team", "trial_ended", "membership_disabled"])
async def test_known_ineligible_account_makes_no_vault_request(
    desktop: AsyncClient,
    wire: RadientWire,
    signed_in: None,
    reason: str,
) -> None:
    wire.profile["memberships"] = {
        "non_team": [membership(TENANT, plan="none", source="none")],
        "trial_ended": [membership(TENANT, plan="canceled", source="none")],
        "membership_disabled": [membership(TENANT, state="disabled")],
    }[reason]
    result = (await read(desktop)).json()["result"]
    assert (result["state"], result["tenant_id"], result["workspaces"]) == ("unavailable", None, [])
    assert wire.calls == [("/me", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("condition", "state", "setup"),
    [
        ("paused", "paused", "not_applicable"),
        ("frozen", "paused", "not_applicable"),
        ("local_stop", "paused", "not_applicable"),
        ("non_directory", "unavailable", "not_applicable"),
        ("null_stop", "unavailable", "not_applicable"),
        ("bad_stop", "unavailable", "not_applicable"),
        ("legacy", "unavailable", "unsupported"),
        ("ineligible", "unavailable", "not_applicable"),
        ("foreign", "unavailable", "not_applicable"),
        ("duplicate", "unavailable", "not_applicable"),
        ("malformed", "unavailable", "not_applicable"),
        ("transport", "unavailable", "not_applicable"),
        ("forbidden", "unavailable", "not_applicable"),
    ],
)
async def test_selected_team_status_fails_closed(
    desktop: AsyncClient,
    wire: RadientWire,
    signed_in: None,
    tmp_path: Path,
    condition: str,
    state: str,
    setup: str,
) -> None:
    if condition in {"paused", "frozen"}:
        wire.status = native_status(TENANT, condition, eligible=False)
        wire.status["custody"] = {"mode": "anchored", "assertion_required": True}
    elif condition == "local_stop":
        vault.set_local_stop(tmp_path, True)
    elif condition == "non_directory":
        vault.vault_dir(tmp_path).write_text("not a Vault directory", encoding="utf-8")
    elif condition == "null_stop":
        vault._write_json(vault.vault_dir(tmp_path) / vault.LOCAL_STOP_NAME, {"stopped": None})
    elif condition == "bad_stop":
        vault.vault_dir(tmp_path).mkdir()
        (vault.vault_dir(tmp_path) / vault.LOCAL_STOP_NAME).write_text("{", encoding="utf-8")
    elif condition == "legacy":
        wire.status["custody"].update(
            generation=1, human_auth_mode="popup_assertion", assertion_required=True
        )
    elif condition == "ineligible":
        wire.status = native_status(TENANT, eligible=False)
    elif condition == "foreign":
        wire.status = native_status(OTHER_TENANT)
    elif condition == "duplicate":
        wire.status["organizations"] *= 2
    elif condition == "malformed":
        wire.status = native_status(TENANT, eligible="true")
    elif condition == "transport":
        wire.status_error = requests.ConnectionError(
            "synthetic upstream detail not to be reflected"
        )
    elif condition == "forbidden":
        wire.status_error = 403
    before = files(tmp_path)
    response = await read(desktop)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert (result["state"], result["setup"], result["tenant_id"]) == (state, setup, TENANT)
    assert wire.calls == [("/me", None), ("/vaults/status", TENANT)]
    assert files(tmp_path) == before


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="symlinks require elevated privileges on Windows")
@pytest.mark.parametrize(
    "entry", [".", vault.LOCAL_STOP_NAME, vault.ENROLLMENT_NAME, vault.GRANT_NAME, trust.HWM_NAME]
)
async def test_dangling_vault_entry_is_not_absent(
    desktop: AsyncClient, signed_in: None, tmp_path: Path, entry: str
) -> None:
    link = vault.vault_dir(tmp_path) / entry
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(tmp_path / "missing", target_is_directory=entry == ".")
    before = files(tmp_path)
    response = await read(desktop)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert (result["state"], result["setup"]) == ("unavailable", "not_applicable")
    assert files(tmp_path) == before


@pytest.mark.asyncio
async def test_unreadable_vault_directory_is_not_absent(
    desktop: AsyncClient, signed_in: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = vault.vault_dir(tmp_path)
    directory.mkdir()
    before = files(tmp_path)
    scandir = os.scandir

    def deny_vault_scan(path):
        if path == directory:
            raise PermissionError(directory)
        return scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", deny_vault_scan)
        response = await read(desktop)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert (result["state"], result["setup"]) == ("unavailable", "not_applicable")
    assert files(tmp_path) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["empty", "closed_cache", "checked_cache", "device_cache"])
async def test_existing_directory_only_allows_absent_device_state(
    desktop: AsyncClient, signed_in: None, tmp_path: Path, mode: str
) -> None:
    directory = vault.vault_dir(tmp_path)
    directory.mkdir()
    if mode in {"closed_cache", "checked_cache"}:
        vault._write_closed(tmp_path)
    elif mode == "device_cache":
        vault._write_closed(tmp_path, endpoint_id="vep_synthetic")
    if mode in {"checked_cache", "device_cache"}:
        # A read-only CAS snapshot leaves an empty grant lock, not a revision.
        assert vault.grant_cache_revision(tmp_path) == 0
    before = files(tmp_path)
    response = await read(desktop)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    expected = (
        ("unavailable", "not_applicable")
        if mode == "device_cache"
        else ("enroll_required", "identity_binding_unavailable")
    )
    assert (result["state"], result["setup"]) == expected
    assert files(tmp_path) == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["busy", "missing_cache", "nonempty", "directory", "extra", "denied", "swapped", "written"],
)
async def test_closed_cache_requires_an_idle_unchanged_lock(
    desktop: AsyncClient,
    signed_in: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    vault._write_closed(tmp_path)
    assert vault.grant_cache_revision(tmp_path) == 0
    directory = vault.vault_dir(tmp_path)
    lock = directory / vault._GRANT_LOCK_NAME
    if case == "busy":
        with vault._grant_lock(tmp_path):
            response = await read(desktop)
    else:
        if case == "missing_cache":
            (directory / vault.ELIGIBILITY_NAME).unlink()
        elif case == "nonempty":
            lock.write_bytes(b"unknown")
        elif case == "directory":
            lock.unlink()
            lock.mkdir()
        elif case == "extra":
            (directory / "other").touch()
        elif case == "denied":
            real_open = os.open

            def deny_lock(path, *args, **kwargs):
                if path == lock:
                    raise PermissionError(lock)
                return real_open(path, *args, **kwargs)

            monkeypatch.setattr(os, "open", deny_lock)
        else:
            original = vault_onboarding._read_local_record

            def race(path, schema):
                if case == "swapped":
                    lock.unlink()
                    lock.touch()
                else:
                    lock.write_bytes(b"changed")
                return original(path, schema)

            monkeypatch.setattr(vault_onboarding, "_read_local_record", race)
        response = await read(desktop)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["state"] == "unavailable"


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="symlinks require elevated privileges on Windows")
@pytest.mark.parametrize("name", [vault.ELIGIBILITY_NAME, vault._GRANT_LOCK_NAME])
@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
async def test_linked_first_run_files_are_not_absence(
    desktop: AsyncClient, signed_in: None, tmp_path: Path, name: str, kind: str
) -> None:
    vault._write_closed(tmp_path)
    assert vault.grant_cache_revision(tmp_path) == 0
    path = vault.vault_dir(tmp_path) / name
    outside = path.rename(tmp_path / name)
    if kind == "symlink":
        path.symlink_to(outside)
    else:
        path.hardlink_to(outside)
    before = files(tmp_path)
    response = await read(desktop)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["state"] == "unavailable"
    assert files(tmp_path) == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "view", ["empty", "live", "stale", "foreign", "malformed", "corrupt_enrollment"]
)
async def test_signed_device_receipt_and_grant_views_do_not_prove_the_person(
    desktop: AsyncClient,
    wire: RadientWire,
    signed_in: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    view: str,
) -> None:
    _enroll_fixture_device(tmp_path, "active")
    enr = vault.read_enrollment(tmp_path)
    assert enr is not None and enr.tenant_id == TENANT
    vault._write_json(
        vault.vault_dir(tmp_path) / vault.ELIGIBILITY_NAME,
        {
            **vault._native_binding(enr),
            "base_url": DEFAULT_RADIENT_API_BASE_URL,
            "checked_at": time.time(),
            "native_custody": True,
            "eligible": True,
            "tenant_state": "enabled",
        },
    )
    # This is a real open Gen 2 gate for the old operation-time path. It still
    # doesn't say which browser account confirmed that device key.
    from local_operator.hub_org import eligibility as hub

    monkeypatch.setattr(
        hub, "eligible_orgs", lambda _: [hub.OrgRef(TENANT, "Engineering", "member")]
    )
    gate = vault.gate(tmp_path)
    assert gate is not None and gate.is_gen2
    if view == "live":
        now = int(time.time())
        grant = _grant(gate, 1, now + 600)
        assert _commit(tmp_path, gate, FixtureAuthority(), [grant], now=now) == [grant]
        assert native_grants.read_views(tmp_path, gate).current == [grant]
    elif view == "stale":
        vault.write_grant(tmp_path, _grant(gate, 2, int(time.time()) - 1))
    elif view == "foreign":
        vault.write_grant(
            tmp_path, _grant(replace(gate, tenant_id=OTHER_TENANT), 3, int(time.time()) + 600)
        )
    elif view == "malformed":
        (vault.vault_dir(tmp_path) / vault.GRANT_NAME).write_text("{", encoding="utf-8")
    elif view == "corrupt_enrollment":
        (vault.vault_dir(tmp_path) / vault.ENROLLMENT_NAME).write_text("{", encoding="utf-8")
    before = files(tmp_path)
    response = await read(desktop)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["state"] == "unavailable"
    assert wire.calls == [("/me", None), ("/vaults/status", TENANT)]
    assert files(tmp_path) == before


def readiness(**fields: Any) -> bytes:
    return json.dumps(
        {
            "version": 1,
            "tenant_id": TENANT,
            "guided_admissible": True,
            "starts_enabled": True,
            **fields,
        }
    ).encode()


@pytest.fixture
def guided(wire: RadientWire, signed_in: None, monkeypatch: pytest.MonkeyPatch) -> RadientWire:
    wire.guided = readiness()
    for name in ("gate", "refresh", "close"):
        monkeypatch.setattr(vault, name, _do_not_use)
    return wire


async def read_guided(desktop: AsyncClient, tenant: str | None = None) -> Response:
    params = {"expected_account_id": ACCOUNT, "view": "guided"}
    if tenant is not None:
        params["tenant_id"] = tenant
    response = await desktop.get(PATH, params=params)
    assert response.headers["Cache-Control"] == "no-store"
    assert "upstream-private" not in response.text and BEARER not in response.text
    return response


@pytest.mark.asyncio
async def test_only_one_explicit_guided_view(desktop: AsyncClient, wire: RadientWire) -> None:
    for view in ("", "Guided", "guided%20", "v1", "guided&view=guided", "guided&view=legacy"):
        response = await desktop.get(f"{PATH}?expected_account_id={ACCOUNT}&view={view}")
        assert response.status_code == 422 and response.headers["Cache-Control"] == "no-store"
    assert (await read_guided(desktop)).status_code == 401  # No local person.
    desktop.headers.pop("Authorization")
    denied = await desktop.get(PATH, params={"expected_account_id": ACCOUNT, "view": "guided"})
    assert denied.status_code in (401, 403) and not wire.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["paid", "trial", "internal"])
@pytest.mark.parametrize("enabled", [False, True])
async def test_guided_switch_is_display_only(
    desktop: AsyncClient, guided: RadientWire, tmp_path: Path, source: str, enabled: bool
) -> None:
    guided.profile["memberships"] = [membership(TENANT, source=source)]
    guided.guided = readiness(starts_enabled=enabled)
    before = files(tmp_path)
    response = await read_guided(desktop)
    assert response.status_code == 200, response.text
    assert response.json()["result"] == {
        "version": 2,
        "account_id": ACCOUNT,
        "workspaces": [{"tenant_id": TENANT, "name": "Engineering"}],
        "tenant_id": TENANT,
        "state": "guided_readiness",
        "setup": "unavailable",
        "guided_admissible": True,
        "starts_enabled": enabled,
    }
    assert guided.calls == [("/me", None), (GUIDED, TENANT)]
    assert files(tmp_path) == before and not vault.vault_dir(tmp_path).exists()


@pytest.mark.asyncio
async def test_guided_rechecks_memberships_and_exact_team(
    desktop: AsyncClient, guided: RadientWire
) -> None:
    team = "abcdefaa-2222-4333-8444-555555555555"
    guided.profile["memberships"] = [membership(FOREIGN_TENANT, plan="canceled", source="trial")]
    empty = (await read_guided(desktop)).json()["result"]
    assert empty["state"] == "unavailable" and empty["workspaces"] == []
    guided.profile["memberships"] += [membership(TENANT), membership(team.upper(), source="trial")]
    picker = (await read_guided(desktop)).json()["result"]
    assert picker["state"] == "select_workspace" and picker["tenant_id"] is None
    assert [org["tenant_id"] for org in picker["workspaces"]] == [TENANT, team]
    assert not picker["guided_admissible"] and not picker["starts_enabled"]
    denied = await read_guided(desktop, FOREIGN_TENANT)
    outsider = await read_guided(desktop, OTHER_TENANT)
    assert denied.status_code == outsider.status_code == 404 and denied.json() == outsider.json()
    guided.guided = readiness(tenant_id=team)
    selected = (await read_guided(desktop, team)).json()["result"]
    assert selected["tenant_id"] == team and selected["guided_admissible"]
    assert guided.calls == [("/me", None)] * 5 + [(GUIDED, team)]


@pytest.mark.asyncio
@pytest.mark.parametrize("section,field", [("identity", "account_id"), ("account", "id")])
async def test_guided_requires_both_person_ids(
    desktop: AsyncClient, guided: RadientWire, section: str, field: str
) -> None:
    guided.profile[section][field] = OTHER_ACCOUNT
    response = await read_guided(desktop)
    assert response.status_code == 409 and response.json()["detail"]["code"] == "account_changed"
    assert guided.calls == [("/me", None)] and OTHER_ACCOUNT not in response.text


@pytest.mark.asyncio
async def test_guided_rejects_duplicate_identity_before_readiness(
    desktop: AsyncClient, guided: RadientWire, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = guided.request

    def duplicate_identity(session, method, url, **kwargs):
        response = request(session, method, url, **kwargs)
        response._content = response.content.replace(
            b'"identity":', b'"identity":{"account_id":"upstream-private"},"identity":'
        )
        return response

    monkeypatch.setattr(guided, "request", duplicate_identity)
    response = await read_guided(desktop)
    assert response.status_code == 502 and guided.calls == [("/me", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        201,
        204,
        302,
        304,
        403,
        404,
        503,
        requests.Timeout("upstream-private"),
        b"{",
        b"[]",
        b'{"starts_enabled":false,' + readiness()[1:],
        b'{"tenant_id":"upstream-private",' + readiness()[1:],
        json.dumps(native_status(TENANT)).encode(),
        readiness(version=0),
        readiness(version=True),
        readiness(version=1.0),
        readiness(tenant_id=OTHER_TENANT),
        readiness(guided_admissible=1),
        readiness(guided_admissible=False),
        readiness(starts_enabled=1),
        readiness(starts_enabled="true"),
        readiness(starts_enabled=None),
        readiness(unexpected="upstream-private"),
        readiness().replace(b', "starts_enabled": true', b""),
    ],
)
async def test_guided_never_reuses_previous_positive_or_falls_back(
    desktop: AsyncClient, guided: RadientWire, tmp_path: Path, invalid: int | Exception | bytes
) -> None:
    before = files(tmp_path)
    assert (await read_guided(desktop)).json()["result"]["starts_enabled"]
    if isinstance(invalid, bytes):
        guided.guided = invalid
    else:
        guided.status_error = invalid
    response = await read_guided(desktop)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["state"] == result["setup"] == "unavailable"
    assert result["guided_admissible"] is result["starts_enabled"] is False
    assert guided.calls == [("/me", None), (GUIDED, TENANT)] * 2 and files(tmp_path) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", [True, False])
@pytest.mark.parametrize(
    "code,retry",
    [(401, None), (429, "17"), (429, "Sun, 06 Nov 1994 08:49:37 GMT"), (429, "upstream-private")],
)
async def test_guided_preserves_typed_refusals_only(
    desktop: AsyncClient, guided: RadientWire, profile: bool, code: int, retry: str | None
) -> None:
    guided.retry_after = retry
    if profile:
        guided.profile_status = code
        guided.profile["error"] = "upstream-private"
    else:
        guided.status_error = code
        guided.guided = b'{"message":"upstream-private"}'
    response = await read_guided(desktop)
    assert response.status_code == code
    expected = "rate_limited" if code == 429 else "signin_required"
    assert response.json()["detail"]["code"] == expected
    assert response.headers.get("Retry-After") == (None if retry == "upstream-private" else retry)
    assert guided.calls == [("/me", None)] + ([] if profile else [(GUIDED, TENANT)])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stopped", "bad_stop", "occupied", "unknown"])
async def test_guided_honors_local_holds_before_status(
    desktop: AsyncClient, guided: RadientWire, tmp_path: Path, mode: str
) -> None:
    directory = vault.vault_dir(tmp_path)
    if mode == "stopped":
        vault.set_local_stop(tmp_path, True)
    elif mode == "bad_stop":
        vault._write_json(directory / vault.LOCAL_STOP_NAME, {"stopped": None})
    elif mode == "occupied":
        _enroll_fixture_device(tmp_path, "active")
    else:
        directory.write_text("not a directory", encoding="utf-8")
    before = files(tmp_path)
    result = (await read_guided(desktop)).json()["result"]
    assert result["state"] == ("paused" if mode == "stopped" else "unavailable")
    assert result["guided_admissible"] is result["starts_enabled"] is False
    assert guided.calls == [("/me", None)] and files(tmp_path) == before


def _setup_left(root: Path, *, old: bool = False) -> Path:
    """The Vault folder after automatic setup added no device; ``old`` is 0.130.19's."""

    auto._remember(root, TENANT, failures=1, retry_at=0, refusal="", sign_in="")
    (vault.vault_dir(root) / auto.LOCK_NAME).touch()
    if old:
        assert vault.grant_cache_revision(root) == 0
    return vault.vault_dir(root)


@pytest.mark.asyncio
@pytest.mark.parametrize("old", [False, True])
async def test_guided_opens_beside_automatic_setups_own_files(
    desktop: AsyncClient, guided: RadientWire, tmp_path: Path, old: bool
) -> None:
    directory = _setup_left(tmp_path, old=old)
    lock = {vault._GRANT_LOCK_NAME} if old else set()
    assert {path.name for path in directory.iterdir()} == auto.SETUP_FILES | lock
    before = files(tmp_path)
    result = (await read_guided(desktop)).json()["result"]
    assert (result["state"], result["guided_admissible"]) == ("guided_readiness", True)
    assert files(tmp_path) == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "unknown_name",
        "torn_record",
        "trust_pin",
        "half_finished",
        "lock_with_content",
        "lone_lock",
        "device_cache",
        "failed_check_of_a_device",
    ],
)
async def test_automatic_setups_files_excuse_nothing_else(
    desktop: AsyncClient, guided: RadientWire, tmp_path: Path, case: str
) -> None:
    directory = _setup_left(tmp_path, old=case in ("lock_with_content", "lone_lock"))
    if case == "unknown_name":
        (directory / "auto_setup.json.bak").touch()
    elif case == "torn_record":
        (directory / f".{auto.STATE_NAME}.abcdefgh.tmp").touch()
    elif case == "trust_pin":
        (directory / "trust_hwm.json").write_text("{}", encoding="utf-8")
    elif case == "half_finished":
        (directory / vault.ENROLLMENT_NAME).symlink_to(directory / "gone")
    elif case == "lock_with_content":
        (directory / vault._GRANT_LOCK_NAME).write_bytes(b"x")
    elif case == "lone_lock":
        for name in auto.SETUP_FILES:
            (directory / name).unlink()
    elif case == "device_cache":
        vault._write_closed(tmp_path, endpoint_id="vep_synthetic")
    else:
        record = {"endpoint_id": "vep_synthetic", "last_error_at": 1.0}
        vault._write_json(directory / vault.ELIGIBILITY_NAME, record)
    before = files(tmp_path)
    result = (await read_guided(desktop)).json()["result"]
    assert (result["state"], result["guided_admissible"]) == ("unavailable", False)
    assert files(tmp_path) == before


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="symlinks require elevated privileges on Windows")
@pytest.mark.parametrize("name", sorted(auto.SETUP_FILES))
@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory"])
async def test_only_plain_setup_files_are_ignored(
    desktop: AsyncClient, guided: RadientWire, tmp_path: Path, name: str, kind: str
) -> None:
    path = _setup_left(tmp_path) / name
    outside = path.rename(tmp_path / "outside")
    if kind == "symlink":
        path.symlink_to(outside)
    elif kind == "hardlink":
        path.hardlink_to(outside)
    else:
        path.mkdir()
    result = (await read_guided(desktop)).json()["result"]
    assert (result["state"], result["guided_admissible"]) == ("unavailable", False)


@pytest.mark.asyncio
@pytest.mark.parametrize("moment", ["half_written", "just_replaced"])
async def test_setup_writing_its_record_right_now_is_not_unavailable(
    desktop: AsyncClient,
    guided: RadientWire,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
) -> None:
    directory = _setup_left(tmp_path)
    torn = directory / f".{auto.STATE_NAME}.abcdefgh.tmp"
    looks: list[str] = []
    look = vault_onboarding._look_at_device
    unchanged = vault_onboarding._unchanged

    def counted(root: Path) -> Any:
        looks.append(look(root))
        return looks[-1]

    def replaced(before: os.stat_result, after: os.stat_result) -> bool:
        if moment == "just_replaced" and not looks:
            auto._remember(tmp_path, TENANT, failures=2)
            return unchanged(before, directory.lstat())
        return unchanged(before, after)

    if moment == "half_written":
        torn.touch()
    monkeypatch.setattr(vault_onboarding, "_look_at_device", counted)
    monkeypatch.setattr(vault_onboarding, "_unchanged", replaced)
    monkeypatch.setattr(
        vault_onboarding, "time", SimpleNamespace(sleep=lambda _: torn.unlink(missing_ok=True))
    )
    result = (await read_guided(desktop)).json()["result"]
    assert looks[:2] == ["unavailable", "absent"]
    assert (result["state"], result["guided_admissible"]) == ("guided_readiness", True)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["logout", "switch", "pause", "device", "unreadable"])
async def test_guided_discards_inflight_result_on_local_change(
    desktop: AsyncClient,
    guided: RadientWire,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    request = guided.request

    def change_before_reply(session, method, url, **kwargs):
        response = request(session, method, url, **kwargs)
        if url.endswith(GUIDED):
            if change in {"logout", "switch"}:
                (tmp_path / "auth.db").rename(tmp_path / "previous.db")
                if change == "switch":
                    save_login(tmp_path, account_id=OTHER_ACCOUNT, access="synthetic-next-person")
            elif change == "pause":
                vault.set_local_stop(tmp_path, True)
            elif change == "device":
                vault._write_closed(tmp_path, endpoint_id="vep_synthetic")
            else:
                (tmp_path / "auth.db-wal").write_bytes(b"unknown")
        return response

    monkeypatch.setattr(guided, "request", change_before_reply)
    response = await read_guided(desktop)
    assert guided.calls == [("/me", None), (GUIDED, TENANT)]
    if change in {"logout", "switch", "unreadable"}:
        assert response.status_code == {"logout": 401, "switch": 409, "unreadable": 502}[change]
        assert "result" not in response.json() and OTHER_ACCOUNT not in response.text
    else:
        result = response.json()["result"]
        assert result["state"] == ("paused" if change == "pause" else "unavailable")
        assert result["guided_admissible"] is result["starts_enabled"] is False
