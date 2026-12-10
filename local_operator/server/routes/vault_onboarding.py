"""Person-bound Vault discovery; not a device, grant, or enrollment authority."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal, NoReturn
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict

from local_operator.team_bridge.types import is_account_id

NO_STORE = {"Cache-Control": "no-store"}


class VaultOnboardingWorkspace(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tenant_id: str
    name: str


class VaultOnboardingResult(BaseModel):
    """Discovery only; device confirmation and approval require a separate person-bound proof."""

    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1]
    account_id: str
    workspaces: list[VaultOnboardingWorkspace]
    tenant_id: str | None
    state: Literal[
        "select_workspace",
        "enroll_required",
        "device_confirmed_no_access",
        "access_approved",
        "paused",
        "unavailable",
    ]
    setup: Literal["available", "identity_binding_unavailable", "unsupported", "not_applicable"]


def refuse(status: int, code: str, message: str) -> NoReturn:
    raise HTTPException(status, {"code": code, "message": message}, headers=NO_STORE) from None


def _unknown_profile() -> NoReturn:
    refuse(502, "vault_onboarding_unavailable", "Could not verify Radient Vault onboarding")


def _signin_required() -> NoReturn:
    refuse(401, "signin_required", "Sign in to Radient to read Vault onboarding")


def _workspaces(memberships: Any) -> list[VaultOnboardingWorkspace]:
    from local_operator.hub_org.eligibility import membership_entitles

    if not isinstance(memberships, list):
        _unknown_profile()
    result = []
    seen: set[UUID] = set()
    for row in memberships:
        if not isinstance(row, dict):
            _unknown_profile()
        tenant, plan = row.get("tenant_id"), row.get("plan")
        if (
            not isinstance(tenant, str)
            or not isinstance(row.get("status"), str)
            or not isinstance(plan, dict)
            or not isinstance(plan.get("status"), str)
        ):
            _unknown_profile()
        try:
            parsed = UUID(tenant)
        except ValueError:
            _unknown_profile()
        if tenant.lower() != str(parsed) or parsed in seen:
            _unknown_profile()
        seen.add(parsed)
        if membership_entitles(row):
            name = row.get("tenant_name")
            if not isinstance(name, str) or not name.strip():
                _unknown_profile()
            result.append(VaultOnboardingWorkspace(tenant_id=tenant, name=name))
    return result


async def _local_bearer(config_dir: Path) -> str:
    from local_operator.hub_org.eligibility import _configured_base_url
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.radient_credentials import (
        canonical_radient_destination,
    )

    def open_store() -> AuthStore:
        if not canonical_radient_destination(_configured_base_url(config_dir)):
            _unknown_profile()
        # The normal person resolver can borrow or rotate a token, and opening its
        # writable store can create files. Discovery can only spend a live local login.
        return AuthStore.open_read_only(config_dir / "auth.db")

    store = await asyncio.to_thread(open_store)
    try:

        def check_snapshot() -> None:
            if store.read_only_unavailable() or store.read_only_sidecar_present():
                _unknown_profile()

        await asyncio.to_thread(check_snapshot)
        access = await store.get_oauth_access("radient", local_oauth_only=True)
        if await asyncio.to_thread(store.read_only_sidecar_present):
            _unknown_profile()
    finally:
        store.close()
    if access is None or access.kind != "oauth" or access.credential_invalid:
        _signin_required()
    token = access.access_token
    if not isinstance(token, str) or not token or any(ch.isspace() for ch in token):
        _signin_required()
    if access.api_endpoint is not None and not canonical_radient_destination(access.api_endpoint):
        _signin_required()
    return token


def _read(
    config_dir: Path, bearer: str, expected_account_id: str, tenant_id: str | None
) -> VaultOnboardingResult:
    import requests

    from local_operator.clients._http import APIError
    from local_operator.env import DEFAULT_RADIENT_API_BASE_URL
    from local_operator.vault_agent.client import VaultClient

    base = DEFAULT_RADIENT_API_BASE_URL
    headers = {"Authorization": f"Bearer {bearer}", "Cache-Control": "no-cache, no-store"}
    with requests.Session() as session:
        # Do not follow redirects or let .netrc select a different principal for
        # either read. One bearer snapshot binds the profile and status together.
        session.trust_env = False
        profile = session.get(f"{base}/me", headers=headers, timeout=10.0, allow_redirects=False)
        if profile.status_code == 401:
            _signin_required()
        if profile.status_code != 200:
            _unknown_profile()
        # Bind identity AND effective memberships to this one /me snapshot;
        # cached account labels or a second credential selection can disagree.
        body = profile.json()
        result = body.get("result") if isinstance(body, dict) else None
        if not isinstance(result, dict):
            _unknown_profile()
        identity, account = result.get("identity"), result.get("account")
        identity_id = identity.get("account_id") if isinstance(identity, dict) else None
        account_id = account.get("id") if isinstance(account, dict) else None
        if not is_account_id(identity_id) or not is_account_id(account_id):
            _unknown_profile()
        if identity_id != expected_account_id or account_id != expected_account_id:
            refuse(409, "account_changed", "The signed-in Radient account changed")

        workspaces = _workspaces(result.get("memberships"))
        if tenant_id is None:
            if len(workspaces) != 1:
                return VaultOnboardingResult(
                    version=1,
                    account_id=expected_account_id,
                    workspaces=workspaces,
                    tenant_id=None,
                    state="select_workspace" if workspaces else "unavailable",
                    setup="not_applicable",
                )
            tenant_id = workspaces[0].tenant_id
        elif not any(org.tenant_id == tenant_id for org in workspaces):
            refuse(404, "not_found", "Workspace not found")

        receipt = VaultOnboardingResult(
            version=1,
            account_id=expected_account_id,
            workspaces=workspaces,
            tenant_id=tenant_id,
            state="unavailable",
            setup="not_applicable",
        )
        # /me is not a Console session bootstrap. Even an unexpected Set-Cookie
        # must never supplement or replace the protected person bearer.
        session.cookies.clear()
        try:
            status = VaultClient(
                base_url=base, bearer_headers=headers, secrets=[bearer], request=session.request
            ).status(tenant_id)
        except APIError as exc:
            if exc.status_code == 401:
                _signin_required()
            # No cached positive result or upstream refusal text on an unknown status.
            return receipt
        return _project_status(config_dir, receipt, status)


def _project_status(
    config_dir: Path, receipt: VaultOnboardingResult, status: dict[str, Any]
) -> VaultOnboardingResult:
    from local_operator.vault_agent import eligibility as vault

    tenant = receipt.tenant_id
    assert tenant is not None
    rows = status.get("organizations")
    if (
        status.get("api_version") != "radient-vault-api-v1"
        or not isinstance(rows, list)
        or len(rows) != 1
        or not isinstance(row := rows[0], dict)
        or row.get("tenant_id") != tenant
        or type(row.get("eligible")) is not bool
    ):
        return receipt
    tenant_state = row.get("tenant_state")
    if tenant_state in ("paused", "frozen") or vault.is_locally_stopped(config_dir):
        return receipt.model_copy(update={"state": "paused"})
    if tenant_state != "enabled" or row["eligible"] is not True:
        return receipt
    if not vault._reports_native_custody(status, tenant):
        custody = status.get("custody")
        if (
            isinstance(custody, dict)
            and type(custody.get("generation")) is int
            and custody["generation"] == 1
            and custody.get("human_auth_mode") == "popup_assertion"
            and custody.get("assertion_required") is True
            and custody.get("tenant_id", tenant) == tenant
        ):
            return receipt.model_copy(update={"setup": "unsupported"})
        return receipt

    # Native endpoint receipts and their local high-water marks bind a tenant,
    # device key and epochs, but not the Radient account. The grant document is
    # a lookup hint, not a live approval or proof of no grants. Never classify an
    # existing/pinned device as this person's device (or invite its replacement).
    if (
        vault.is_floor_pinned_gen2(config_dir)
        or (vault.vault_dir(config_dir) / vault.GRANT_NAME).exists()
    ):
        return receipt
    return receipt.model_copy(
        update={"state": "enroll_required", "setup": "identity_binding_unavailable"}
    )


async def read_onboarding(
    config_dir: Path, expected_account_id: str, tenant_id: str | None
) -> VaultOnboardingResult:
    try:
        bearer = await _local_bearer(config_dir)
        return await asyncio.to_thread(_read, config_dir, bearer, expected_account_id, tenant_id)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001 - storage/wire faults never disclose private input
        _unknown_profile()
