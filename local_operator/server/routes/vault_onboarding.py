"""Person-bound Vault discovery; not a device, grant, or enrollment authority."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, NoReturn
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict

from local_operator.team_bridge.types import is_account_id

NO_STORE = {"Cache-Control": "no-store"}
#: Long enough for one small file to be written and put in place.
_SECOND_LOOK_SECONDS = 0.05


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


class VaultGuidedOnboardingResult(BaseModel):
    """Display-only snapshot. Neither flag authorizes setup, device trust or access."""

    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[2]
    account_id: str
    workspaces: list[VaultOnboardingWorkspace]
    tenant_id: str | None
    state: Literal["select_workspace", "paused", "unavailable", "guided_readiness"]
    setup: Literal["unavailable"]
    guided_admissible: bool
    starts_enabled: bool


def refuse(status: int, code: str, message: str) -> NoReturn:
    raise HTTPException(status, {"code": code, "message": message}, headers=NO_STORE) from None


def _unknown_profile() -> NoReturn:
    refuse(502, "vault_onboarding_unavailable", "Could not verify Radient Vault onboarding")


def _signin_required() -> NoReturn:
    refuse(401, "signin_required", "Sign in to Radient to read Vault onboarding")


def _account_changed() -> NoReturn:
    refuse(409, "account_changed", "The signed-in Radient account changed")


def _rate_limited(retry_after: str | None) -> NoReturn:
    headers = NO_STORE.copy()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    raise HTTPException(429, {"code": "rate_limited"}, headers=headers) from None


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
    config_dir: Path,
    bearer: str,
    expected_account_id: str,
    tenant_id: str | None,
    *,
    guided: bool = False,
) -> VaultOnboardingResult | VaultGuidedOnboardingResult:
    import requests

    from local_operator.clients._http import APIError
    from local_operator.env import DEFAULT_RADIENT_API_BASE_URL
    from local_operator.vault_agent.client import (
        VaultClient,
        guided_retry_after,
        unique_object,
    )

    base = DEFAULT_RADIENT_API_BASE_URL
    headers = {"Authorization": f"Bearer {bearer}", "Cache-Control": "no-cache, no-store"}
    with requests.Session() as session:
        # Do not follow redirects or let .netrc select a different principal for
        # either read. One bearer snapshot binds the profile and status together.
        session.trust_env = False
        profile = session.get(f"{base}/me", headers=headers, timeout=10.0, allow_redirects=False)
        if profile.status_code == 401:
            _signin_required()
        if guided and profile.status_code == 429:
            _rate_limited(guided_retry_after(profile.headers.get("Retry-After")))
        if profile.status_code != 200:
            _unknown_profile()
        # Bind identity AND effective memberships to this one /me snapshot;
        # cached account labels or a second credential selection can disagree.
        body = profile.json(object_pairs_hook=unique_object) if guided else profile.json()
        result = body.get("result") if isinstance(body, dict) else None
        if not isinstance(result, dict):
            _unknown_profile()
        identity, account = result.get("identity"), result.get("account")
        identity_id = identity.get("account_id") if isinstance(identity, dict) else None
        account_id = account.get("id") if isinstance(account, dict) else None
        if not is_account_id(identity_id) or not is_account_id(account_id):
            _unknown_profile()
        if identity_id != expected_account_id or account_id != expected_account_id:
            _account_changed()

        workspaces = _workspaces(result.get("memberships"))
        if guided:
            # /me can supply uppercase UUIDs; the guided wire accepts only the
            # canonical spelling. Keep legacy selection and receipt bytes intact.
            for org in workspaces:
                org.tenant_id = org.tenant_id.lower()
            if tenant_id is not None:
                tenant_id = tenant_id.lower()
        if tenant_id is None and len(workspaces) == 1:
            tenant_id = workspaces[0].tenant_id
        elif tenant_id is not None and not any(org.tenant_id == tenant_id for org in workspaces):
            refuse(404, "not_found", "Workspace not found")

        # /me is not a Console session bootstrap. Even an unexpected Set-Cookie
        # must never supplement or replace the protected person bearer.
        session.cookies.clear()
        client = VaultClient(
            base_url=base, bearer_headers=headers, secrets=[bearer], request=session.request
        )
        picker = tenant_id is None and bool(workspaces)
        if guided:
            # Ordinary status may write a freeze. Never probe it, even on an
            # older server, an ambiguous workspace or a refused readiness read.
            snapshot = VaultGuidedOnboardingResult(
                version=2,
                account_id=expected_account_id,
                workspaces=workspaces,
                tenant_id=tenant_id,
                state="select_workspace" if picker else "unavailable",
                setup="unavailable",
                guided_admissible=False,
                starts_enabled=False,
            )
            if tenant_id is None:
                return snapshot
            local = _local_device_state(config_dir)
            if local != "absent":
                return snapshot.model_copy(update={"state": local})
            try:
                starts = client.guided_readiness(tenant_id)
            except APIError as exc:
                if exc.status_code == 401:
                    _signin_required()
                if exc.status_code == 429:
                    _rate_limited(exc.details.get("retry_after"))
                return snapshot
            return snapshot.model_copy(
                update={
                    "state": "guided_readiness",
                    "guided_admissible": True,
                    "starts_enabled": starts,
                }
            )

        receipt = VaultOnboardingResult(
            version=1,
            account_id=expected_account_id,
            workspaces=workspaces,
            tenant_id=tenant_id,
            state="select_workspace" if picker else "unavailable",
            setup="not_applicable",
        )
        if tenant_id is None:
            return receipt
        try:
            status = client.status(tenant_id)
        except APIError as exc:
            if exc.status_code == 401:
                _signin_required()
            # No cached positive result or upstream refusal text on an unknown status.
            return receipt
        return _project_status(config_dir, receipt, status)


def _read_local_record(path: Path, schema: int) -> dict[str, Any] | None:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return None
    # Do not follow a replacement link or block on a FIFO swapped in after lstat.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), encoding="utf-8") as handle:
        if not os.path.samestat(info, os.fstat(handle.fileno())):
            return None
        data = json.load(handle)
        if not _unchanged(info, os.fstat(handle.fileno())):
            return None
    if isinstance(data, dict) and type(data.get("schema")) is int and data["schema"] == schema:
        return data
    return None


def _unchanged(before: os.stat_result, after: os.stat_result) -> bool:
    return (
        os.path.samestat(before, after)
        and before.st_ctime_ns == after.st_ctime_ns
        and before.st_mtime_ns == after.st_mtime_ns
        and before.st_size == after.st_size
        and before.st_nlink == after.st_nlink
    )


def _is_plain(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


@contextlib.contextmanager
def _idle_lock(lock: Path) -> Iterator[bool]:
    """Hold an existing, empty, unshared lock file. ``False`` if it is anything else.

    A CAS read leaves this inode behind. Never use _grant_lock here: it creates missing
    files and waits for writers on a read-only status route.
    """

    before = lock.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size:
        yield False
        return
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(lock, flags)
    try:
        if not _unchanged(before, os.fstat(fd)):
            yield False
            return
        if os.name == "nt":  # pragma: no cover - Windows xplat lock
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBRLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield True
    finally:
        os.close(fd)  # also releases the nonblocking lock


def _is_idle_lock(lock: Path) -> bool:
    before = lock.lstat()
    with _idle_lock(lock) as idle:
        return idle and _unchanged(before, lock.lstat())


def _read_cache_with_idle_lock(cache: Path, schema: int, lock: Path) -> dict[str, Any] | None:
    before = lock.lstat()
    with _idle_lock(lock) as idle:
        data = _read_local_record(cache, schema) if idle else None
        return data if _unchanged(before, lock.lstat()) else None


def _local_device_state(config_dir: Path) -> Literal["absent", "paused", "unavailable"]:
    state = _look_at_device(config_dir)
    if state == "unavailable":
        # Automatic setup may have been writing its record just then. The second look is as
        # strict as the first, so it can't excuse anything that is really there.
        time.sleep(_SECOND_LOOK_SECONDS)
        state = _look_at_device(config_dir)
    return state


def _look_at_device(config_dir: Path) -> Literal["absent", "paused", "unavailable"]:
    from local_operator.vault_agent import auto
    from local_operator.vault_agent import eligibility as vault

    directory = vault.vault_dir(config_dir)
    try:
        before = directory.lstat()
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unavailable"
    if not stat.S_ISDIR(before.st_mode):
        return "unavailable"

    try:
        with os.scandir(directory) as entries:
            names = {entry.name for entry in entries}
        state: Literal["absent", "paused"] = "absent"
        # Automatic setup's own files hold no device. A link or folder under one of those
        # names is not something it writes, so it stays unknown.
        setup_ran = _is_plain(directory / auto.LOCK_NAME) if auto.LOCK_NAME in names else False
        names -= {name for name in names & auto.SETUP_FILES if _is_plain(directory / name)}
        if vault.LOCAL_STOP_NAME in names:
            marker = _read_local_record(directory / vault.LOCAL_STOP_NAME, vault.SCHEMA)
            # Resume removes the marker. Only the writer's explicit stop is
            # a pause; a null, false, unreadable or malformed marker is unknown.
            if marker is None or marker.get("stopped") is not True:
                return "unavailable"
            state = "paused"
        elif names in ({vault.ELIGIBILITY_NAME}, {vault.ELIGIBILITY_NAME, vault._GRANT_LOCK_NAME}):
            # The old background refresh writes a closed cache even on a clean
            # Team device. Recognize only a cache without any device binding.
            path = directory / vault.ELIGIBILITY_NAME
            cache = (
                _read_cache_with_idle_lock(path, vault.SCHEMA, directory / vault._GRANT_LOCK_NAME)
                if vault._GRANT_LOCK_NAME in names
                else _read_local_record(path, vault.SCHEMA)
            )
            if not (vault.is_unbound_closed_cache(cache) or vault.is_failed_first_check(cache)):
                return "unavailable"
        elif names == {vault._GRANT_LOCK_NAME} and setup_ran:
            # 0.130.19's automatic setup also left this lock when it added no device. Setup
            # runs only after finding no device here. By itself the lock stays unknown.
            if not _is_idle_lock(directory / vault._GRANT_LOCK_NAME):
                return "unavailable"
        elif names:
            # Any other entry, including a broken link, could be an enrollment,
            # trust pin, grant or incomplete setup. No content can prove a person.
            return "unavailable"
        if not _unchanged(before, directory.lstat()):
            return "unavailable"
        return state
    except (OSError, ValueError, RecursionError):
        return "unavailable"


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
    if tenant_state in ("paused", "frozen"):
        return receipt.model_copy(update={"state": "paused"})
    local_state = _local_device_state(config_dir)
    if local_state == "paused":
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

    # Native receipts and local pins do not bind the signed-in person. Only a
    # verified native Team and an absent local device may see the setup prompt.
    if local_state != "absent":
        return receipt
    return receipt.model_copy(
        update={"state": "enroll_required", "setup": "identity_binding_unavailable"}
    )


async def read_onboarding(
    config_dir: Path, expected_account_id: str, tenant_id: str | None, *, guided: bool = False
) -> VaultOnboardingResult | VaultGuidedOnboardingResult:
    try:
        bearer = await _local_bearer(config_dir)
        result = await asyncio.to_thread(
            _read, config_dir, bearer, expected_account_id, tenant_id, guided=guided
        )
        if isinstance(result, VaultGuidedOnboardingResult):
            # A logout, account switch or local pause while awaiting the wire
            # invalidates that display snapshot. Never rotate or retry a login.
            if await _local_bearer(config_dir) != bearer:
                _account_changed()
            if result.guided_admissible:
                local = await asyncio.to_thread(_local_device_state, config_dir)
                if local != "absent":
                    return result.model_copy(
                        update={"state": local, "guided_admissible": False, "starts_enabled": False}
                    )
        return result
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001 - storage/wire faults never disclose private input
        _unknown_profile()
